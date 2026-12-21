---
id: compact-variable-extent-kv-dms
name: Compact variable-extent KV with dynamic memory sparsification
category: kv-cache
secondary_categories:
  - attention-kernels
  - serving-system
  - prefill-batching
summary: Replace uniform dense KV rows with per-layer/per-head compact extents addressed by variable live spans, pack surviving rows directly into compact storage with no persistent dense shadow, and compose codecs over the same topology; a trained per-head eviction sidecar reached 1.88x live-cell compression at 128K with matched dense c1 decode parity and 3.75 GiB less BF16 KV payload.
hardware:
  - Radeon 8060S / Strix Halo (gfx1151)
  - AMD Radeon RX 7900 XTX (gfx1100, 24 GB)
  - AMD Radeon Pro W7900 (gfx1100, 48 GB)
hardware_features:
  - variable per-head `KVLiveSpans` (base_offsets, live_counts, max_live_count, token_positions, evict_mask)
  - DMS backend metadata carrying per-head `range_capacity` alongside `KVLiveSpans`
  - compact payload/position/eviction extents and stable metadata tables
  - streaming pack/scatter and grouped split-K compact attention
model_features:
  - hybrid GDN + full-attention models with a subset of full-attention layers
  - external per-layer/per-head learned eviction sidecar
  - exact-budget and threshold retention policies with protected recent window
models:
  - Qwen3.8-27B Q4_K_M
bottleneck: VRAM capacity
related:
  - global-arbitrary-page-kv-pool-generation-radix
  - paged-kv-16-token-blocks-refcounted
  - hybrid-prefix-cache-periodic-state-anchors
  - hadamard-lloyd-max-3bit-kv-codec
  - kivi-asymmetric-2bit-kv-cache
  - compressed-window-kv-speculative-rewind
projects:
  - project: hipengine
    status: experimental
    date: 2026-08-24
    result: "gfx1151 Qwen3.8-27B Q4_K_M frozen W8192 policy: 128K max/mean KL 0.002899/0.000321, 100% top-1, 1.882225x live compression ratio, 3.750 GiB less BF16 KV payload; c1 decode 136.27 ms/token versus dense 137.43 ms/token (parity); 32K max KL 0.003784, 100% top-1, 1.599688x CR"
  - project: hipengine
    status: experimental
    date: 2026-08-23
    result: "trained CR2 external sidecar on 768-token heldouts: max KL 0.009691, 100% top-1, 1.54293x total live-cell compression; CR4/CR8 rejected at max KL 0.08908/0.24993"
lineage:
  origin: Ported in hipEngine from FastDMS compact-KV semantics (count/rank/scatter, streaming pack, compact grouped attention) into a torch-free KVCacheBackend composition; hipEngine adds an external learned linear decision sidecar, schema-v2 metadata/geometry validation (with model-hash provenance recorded and warned on mismatch), exact-budget selection, and a shared resource/ledger/lifecycle contract.
  credit:
    - FastDMS contributors (compact-KV semantics and original design)
    - shisa-ai/hipEngine contributors (torch-free backend, sidecar and serving integration)
  confidence: medium
  source_urls:
    - https://github.com/shisa-ai/hipEngine
    - https://github.com/shisa-ai/hipEngine/blob/main/docs/reference/DMS.md
    - https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kvcache/dms.py
---

## What it does

Dense KV allocates every token position for every layer and head, even when many historical keys contribute little attention mass. Dynamic Memory Sparsification (DMS) keeps a protected recent window exact and evicts a learned, per-layer/per-head subset of older history. The backend stores only surviving rows in compact extents, with variable live counts per layer/head, and compact attention scans those live rows. Unlike a quantized dense cache, DMS reduces the number of live KV cells, not just bytes per cell.

## How it works

1. **External decision sidecar.** For compact full-attention layer `l`, KV head `h` and normalized hidden row `x`, a small linear sidecar produces an eviction score; a protected window of the newest tokens is never discarded. Schema-v2 metadata validates schema fields, sidecar shape/hash, physical compact-layer map, hidden-stage `input_stage` and trainer provenance, failing closed on metadata/geometry mismatch. A model `artifact_fingerprint` mismatch currently records `artifact_fingerprint_verified=False` and warns when geometry fits, treating the model hash as provenance rather than capability (the design doc's exact-file fail-closed wording is stale). Ordinary Q channels are preserved.
2. **Variable-span ABI.** `KVLiveSpans` carries `base_offsets`, `live_counts`, `max_live_count`, `token_positions`, `evict_mask` (plus storage dtype, spans mode, request/row ids, span role and scale metadata); DMS backend metadata separately carries per-head `range_capacity`. Decode append/expiry updates canonical live counts and metadata transactionally; a row can be compacted for one head and retained for another.
3. **No-shadow streaming pack.** Prefill count/rank/scatter packs surviving K/V rows directly into compact BF16 storage; the implementation does not retain a second dense BF16 arena after pack. Exact-budget prefill can reserve the score-independent retained count before compute and pack each completed layer in the same trunk pass that captured its scores.
4. **Allocator and admission.** `CompactExtentPool` provides atomic per-layer/head best-fit extent allocation, rollback, deterministic coalescing, fragmentation telemetry and conservation. Admission uses actual and projected physical live rows, fragmentation and near-term growth rather than logical context length. All planes and metadata are reserved atomically through the common resource ledger; the scheduler and request lifecycle are unchanged.
5. **Compact attention and codec composition.** Grouped-GQA compact split-K attention reads variable live counts; a wave-cooperative decode owner shares KV scans across query heads. A codec changes payload planes, scales and store/attention kernels through the same topology/backend contract, so BF16 and qualified INT8 compositions share scheduler, transactions and lifecycle.
6. **Prefix rule.** Initial production rule is one global compact pool with private per-sequence/head ranges and prefix lookup off. Per-head eviction decisions make naive dense-page sharing unsound; a future prefix cache needs immutable no-evict snapshots plus private overlays or private cloning.

## Why it fits the hardware and the model

At long context, the KV payload and attention scan both grow with live tokens. A hybrid model has only a subset of full-attention layers holding KV, so compacting those layers gives a direct allocator-visible capacity win and a reduction in attention rows to scan. On a 24 GB or integrated-memory GPU, cutting BF16 KV payload from 8.000 to 4.250 GiB at 128K removes 3.750 GiB of payload; full production capacity qualification remains open because prefill still has a dense peak and bounded streaming prefill is not yet qualified, so do not claim a session fits solely from this reduction. The compact layout also preserves exact BF16 arithmetic in the protected window and lets the decision policy trade quality against compression separately from codec quantization.

## Results

| Workload (Qwen3.8-27B Q4_K_M, gfx1151) | Quality | Compression / capacity | Speed |
| --- | --- | --- | --- |
| Frozen W8192, source-disjoint 128K final suite | max/mean KL 0.002899/0.000321, 100% top-1 | 1.882225x live CR; 3.750 GiB less BF16 payload | c1 decode 136.27 ms/token vs dense 137.43 ms/token (parity) |
| Frozen W8192, 32K final suite | max KL 0.003784, 100% top-1 | 1.599688x live CR | 104.62 vs 99.96 ms/token (4.67% slower) |
| CR2 trained candidate, 768-token heldouts | max KL 0.009691, 100% top-1 | 1.54293x total live-cell compression | quality/capacity gate only |
| CR4 / CR8 trained candidates | max KL 0.08908 / 0.24993 | higher target CR | rejected by quality floor |

The fixture-qualified INT8 codec composition passes the same scheduler/lifecycle suite, and the device c1/c2/c4/c8/c16/c32 pack/append/attention/reclaim path recovered exact tracked memory in the device qualification. These are candidate/serving experiments, not a promoted product default.

## Tradeoffs and pitfalls

- **Learned eviction is model-artifact-specific.** The current evidence binds one exact GGUF and sidecar; another quant, revision or model requires its own calibration and quality gate. CR4/CR8 failed the quality floor on this model.
- **Protected window makes total compression context-dependent.** At short context most tokens are protected, so total CR is far below the target historical ratio; report eligible-history CR and total live CR separately.
- **Dense shadow defeats the capacity claim.** Correctness-first prefill may use a temporary dense buffer, but product serving must release it after pack and prove allocator-visible savings plus bounded peak memory.
- **Changing compact extents break fixed-address dense graphs.** Decode must use the compact attention path and metadata indirection; do not reuse a dense fixed-extent graph.
- **Prefix and speculative reuse need their own proofs.** Per-head eviction means a dense shared prefix page cannot simply be labelled compact. Keep prefix off or use owned snapshots/overlays; speculative transactions must journal compact extents and restore bytes/counters.
- **Product serving remains open.** Current evidence covers quality, explicit c1 long-context capacity/decode and device/fixture lifecycle; c1-c32 public serving, long soak, bounded prefill peak and final SLO admission remain gates.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine>), [Citation 2](<https://github.com/shisa-ai/hipEngine/blob/main/docs/reference/DMS.md>), [Citation 3](<https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kvcache/dms.py>)

## Related techniques

- [Global arbitrary-page KV pool with generation-checked radix snapshots](<./global-arbitrary-page-kv-pool-generation-radix.md>)
- [Paged KV in immutable 16-token pages with a device page table and refcounted shared blocks](<./paged-kv-16-token-blocks-refcounted.md>)
- [Hybrid-model prefix cache with recurrent-state snapshots at periodic block boundaries](<./hybrid-prefix-cache-periodic-state-anchors.md>)
- [3-bit KV codec: signed Hadamard rotation + Lloyd-Max centroids with BF16 recent-token ring](<./hadamard-lloyd-max-3bit-kv-codec.md>)
- [KIVI: 2-bit KV cache, keys per-channel and values per-token](<./kivi-asymmetric-2bit-kv-cache.md>)
- [In-place rewind of windowed/compressed attention state after verify](<./compressed-window-kv-speculative-rewind.md>)

<!-- END GENERATED REFERENCES -->
