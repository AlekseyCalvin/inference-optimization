---
id: batched-kv-only-mtp-prompt-priming
name: Batched KV-only MTP prompt priming
category: speculative
secondary_categories:
  - prefill-batching
  - serving-system
summary: Prime a model-attached MTP target over prompt chunks with KV-only work on historical rows and compute the draft predictor only on the final row; batch bounded historical rows through shared normalization/MTP-KV writes, cutting 4K first-token latency from 6.021 to 5.094 s after the earlier full-predictor-to-KV-only drop of 22.304 -> 6.021 s, while preserving exact MTP KV/cursor, IDs and acceptance.
hardware:
  - Radeon 8060S / Strix Halo (gfx1151)
hardware_features:
  - target-hidden chunk sink and bounded bulk workspace
  - device KV cache writes without full draft prediction on historical chunks
  - single final-row predictor invocation
model_features:
  - packed Qwen3.6-35B-A3B ParoQuant W4 target with native MTP
  - hybrid GDN + full-attention prompt priming
models:
  - Qwen3.6-35B-A3B PARO
bottleneck: compute
related:
  - reusable-target-verify-graph-device-accept-commit
  - speculative-rollback-journal-copy-minimization
  - hybrid-prefill-stage-chunking
  - compact-multirequest-prefill-slab
  - hybrid-prefix-cache-periodic-state-anchors
  - speculative-state-in-prefix-cache
projects:
  - project: hipengine
    status: default
    date: 2026-10-24
    result: "gfx1151 packed Qwen3.6-35B-A3B ParoQuant W4 BF16 KV, 128 EOS-ignored greedy outputs: 4K first-token latency 6.021 -> 5.094 s; natural whole-call 59.575 -> 59.818 tok/s (+0.41%, confirmed +0.40%); decode effectively flat; 16-length/64-call device oracle and 294 paired timing calls preserve KV/state/IDs/acceptance"
  - project: hipengine
    status: default
    date: 2026-10-24
    result: "KV-only historical priming stops after cache writes and computes the full predictor only on the final row; paired measurements confirm lower prompt latency with flat decode, and 11-length oracle plus 294 category/heldout/control calls preserve KV/state/IDs/acceptance"
lineage:
  origin: Implemented in hipEngine's shared speculative prompt-priming path and PARO adapter; historical prompt chunks feed the target hidden sink for KV/state priming only, while the final row performs the predictor step needed for drafting.
  credit:
    - shisa-ai/hipEngine contributors
  confidence: high
  source_urls:
    - https://github.com/shisa-ai/hipEngine
    - https://github.com/shisa-ai/hipEngine/blob/main/docs/reference/SHARED-SPECULATIVE-OPTIMIZATION.md
---

## What it does

A model-attached MTP head needs target hidden rows and its own KV cache over the whole prompt, but it does not need a full draft prediction at every prompt token. Running the predictor on every historical row wastes prompt work. The priming path splits the prompt into bounded historical chunks and a final row: historical chunks run target normalization and MTP KV/cursor writes (KV-only priming; target recurrent state is computed by target prefill), while the final row runs the full target forward and draft predictor that seeds the first speculative cycle.

## How it works

- **Chunked target-hidden sink.** A shared prompt-priming contract validates bounded hidden chunks, splits a prompt into historical chunks plus a final row, and publishes the final hidden row/state to the provider. The PARO adapter batches up to 16 historical rows into a bulk workspace with preflight capacity checks, partial-allocation cleanup and final predictor preservation.
- **KV-only historical rows.** Historical chunks run row-batched target output normalization and MTP KV/cursor writes, then stop before attention/experts/head without computing the MTP predictor. This preserves the exact MTP KV cache and cursor while skipping draft-only work; target recurrent state is already computed by target prefill.
- **Final predictor row.** The last prompt row computes the full target output and predictor state once, providing the seed for the first proposal/verify cycle.
- **Ownership and cleanup.** The bulk workspace is bounded and checked before use; partial allocation failure cleans up, and the final predictor state is preserved across the bulk/final split. The public route counters expose bulk rows/chunks so the route can be verified rather than inferred.

## Why it fits the hardware and the model

On a memory/compute-bound integrated GPU, a 4K prompt in MTP mode spent 22.304 s to first token with the full predictor run on historical rows; serial KV-only priming cut that to 6.021 s, and batching historical normalization/KV writes cut it to 5.094 s. Batched historical priming amortizes normalization and MTP KV writes across rows, and KV-only priming removes predictor work that does not affect the final draft seed. Decode is unchanged because the committed MTP KV/cursor and final predictor row are identical.

## Results

| Measurement (gfx1151, Qwen3.6-35B-A3B ParoQuant W4, BF16 KV, 128 greedy outputs) | Before | After | Change |
| --- | ---: | ---: | --- |
| 4K first-token latency, full predictor -> serial KV-only | 22.304 s | 6.021 s | -16.283 s |
| 4K first-token latency, serial KV-only -> bulk KV-only | 6.021 s | 5.094 s | -0.927 s |
| Natural whole-call throughput | 59.575 tok/s | 59.818 tok/s | +0.41% (confirmed +0.40%) |
| Decode | — | effectively flat | no regression |
| Correctness | — | 16-length/64-call device oracle, 294 paired calls | exact KV, state, IDs and acceptance |

The comparison is within MTP prompt implementations, not MTP against AR; the 6.021 -> 5.094 s headline is bulk over serial KV-only, while the earlier cache-only unit produced the 22.304 -> 6.021 s drop. The retained artifact also records that output sanity is not a task-completion quality claim.

## Tradeoffs and pitfalls

- **Only historical rows may be KV-only.** The final prompt row must compute the predictor; omitting it changes draft seed state. Target recurrent state is computed by target prefill, not by the MTP proposer.
- **Bulk capacity is bounded.** Preflight the bulk workspace, clean up partial allocations and preserve the final predictor row; do not allocate unbounded per-request workspace.
- **Do not reuse a cached wider scratch view blindly.** Repeated one-token prompts exposed stale full-attention scratch views when a wider view read K at an old offset; exact-row scratch rebinding is required for live KV/state/output agreement.
- **Chunk boundaries are tested.** Use lengths on both sides of the chunk boundary and unrelated values; the device oracle compares full, serial KV-only, bulk and repeated-bulk priming.
- **This is a prompt-latency optimization, not an MTP speedup over AR.** Report first-token latency and within-MTP throughput separately, and keep the true AR baseline for economics.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine>), [Citation 2](<https://github.com/shisa-ai/hipEngine/blob/main/docs/reference/SHARED-SPECULATIVE-OPTIMIZATION.md>)

## Related techniques

- [Reusable target-verification graph with device-side accept and selected-state commit](<./reusable-target-verify-graph-device-accept-commit.md>)
- [Speculative rollback journal: omit append-only KV and fold mutable snapshots into producers](<./speculative-rollback-journal-copy-minimization.md>)
- [Hybrid prefill stage chunking with append-then-attend cached attention](<../prefill-batching/hybrid-prefill-stage-chunking.md>)
- [Compact multi-request prefill slab with bucketed block tables](<../prefill-batching/compact-multirequest-prefill-slab.md>)
- [Hybrid-model prefix cache with recurrent-state snapshots at periodic block boundaries](<../kv-cache/hybrid-prefix-cache-periodic-state-anchors.md>)
- [Saving drafter/MTP state in prefix-cache entries and keeping positions exact after speculative stops](<../kv-cache/speculative-state-in-prefix-cache.md>)

<!-- END GENERATED REFERENCES -->
