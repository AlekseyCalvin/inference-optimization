---
id: compact-multirequest-prefill-slab
name: Compact multi-request prefill slab with bucketed block tables
category: prefill-batching
secondary_categories:
  - serving-system
  - kv-cache
summary: Pack multiple compatible same-length full prompts into one prompt slab with varlen `cu_seqlens_q/k`, row-to-request maps and bucketized block-table lengths, then run one native prefill pass whose segment-aware linear-attention conv/GDN and varlen causal full-attention kernels respect per-request boundaries; gfx1151 c17 streaming improved 13.27% over scalar per-request prefill.
hardware:
  - Radeon 8060S / Strix Halo (gfx1151)
  - AMD Radeon Pro W7900 (gfx1100, 48 GB)
  - AMD Radeon RX 7900 XTX (gfx1100, 24 GB)
hardware_features:
  - varlen block-diagonal causal attention
  - segment-aware GDN/conv prefill kernels
  - per-row block tables and KVLiveSpans
model_features:
  - hybrid GDN + full-attention models
  - native bulk prefill and compact c>N prompt batching
models:
  - Qwen3.8-27B Q4_K_M
  - Qwen3.5-35B-A3B PARO
bottleneck: compute
related:
  - flat-token-budget-continuous-batching
  - shared-prefix-dedup-in-prefill-cohort
  - varlen-block-sequence-lookup-prefix-sum
  - merged-decode-left-padded-kv
  - layer-major-whole-prompt-moe-prefill
  - prefill-dense-sub-batch-matches-chunk
projects:
  - project: hipengine
    status: default
    date: 2026-08-22
    result: "gfx1151 Qwen3.8-27B Q4_K_S c17/fair:256 packed prefill (up to eight compatible same-length full prompts): streaming 9.673 -> 10.956 tok/s (+13.27%), TTFT 11.030 -> 9.406 s, ITL 0.525 -> 0.509 s, E2E 14.059 -> 12.412 s over three repeats; c17 remains 9 ms outside ITL SLO"
  - project: hipengine
    status: default
    date: 2026-05-15
    result: "Qwen3.5-35B-A3B PARO compact c>N prompt slab correctness accepted for c2/c4/c8 prompt8 with segment-aware conv/GDN and varlen block-diagonal full attention; per-request invocation retained only as oracle/fallback"
lineage:
  origin: Specified and implemented in hipEngine's native prefill plan as `CompactPromptSlab` and `prefill_native_packed`; it replaces per-request serial prefill with one slab while preserving request ownership and segment boundaries.
  credit:
    - shisa-ai/hipEngine contributors
  confidence: high
  source_urls:
    - https://github.com/shisa-ai/hipEngine
    - https://github.com/shisa-ai/hipEngine/blob/main/docs/reference/CONCURRENCY2.md
    - https://github.com/shisa-ai/hipEngine/blob/main/hipengine/runtime/qwen35_gguf_runner.py
---

## What it does

A serving burst often contains several requests ready to prefill at once. Running them one request at a time repeats launch and weight-read overhead and leaves rows underfilled. A compact prompt slab concatenates compatible prompts into one row slab and runs the same native layer logic over all rows in one pass. Each request still owns its own KV region, recurrent state and final-row commit; the kernel sees a varlen block-diagonal problem rather than one long sequence.

## How it works

- **Slab descriptor.** The scheduler builds token IDs `[T_total]`, absolute per-row positions, `cu_seqlens_q/k`, `row_to_request`, request IDs, row-shaped block tables (`KVLiveSpans.base_offsets`), 0-based append positions and 1-based visible context counts. `cu_seqlens` defines the attention segments; `row_to_request` is ownership/debug metadata, not the mask input.
- **Bucket by block-table length.** The batch KV writer requires one uniform `blocks_per_request` per call, so the scheduler first bucketizes ready requests by common block-table length and emits one slab per bucket. Incompatible requests run as separate slabs rather than falling back to a serial per-request loop inside one slab.
- **Segment-aware hybrid prefill.** Linear-attention conv and GDN prefill consume segments plus state slots and commit each request's recurrent tail independently. Full-attention prefill appends each request's K/V rows to its own paged cache and runs a varlen causal GQA attention over the segment, using per-row positions and context counts.
- **Grouped/compact MoE.** Prompt rows are routed by expert and run through grouped compact expert kernels, not the c1 selected-row MoE path. Final-layer/LM-head work is computed only for consumed final rows, one seed per request.
- **Commit and decode handoff.** The slab commits canonical KV inline for admitted prompt rows and commits each segment tail hidden row, position and context metadata; decode then continues on the normal resident path. Packed prefill is non-speculative, so speculative transaction hooks remain for verify/draft paths.
- **Bounded fallback.** The gfx1151 packed owner accepts up to eight compatible same-length full prompts; incompatible lengths, prefix reuse, incremental prefill or sampled cases fall back before mutation. gfx1100 retains its own registered scalar route until a separate packed owner is qualified.

## Why it fits the hardware and the model

Prefill is compute- and weight-read-bound, and a batch of short/medium prompts has the same dense matrix shapes as one longer prompt. Packing them into one slab amortizes projections, MoE weight reads and launch overhead while varlen attention and segment-aware recurrence keep request semantics exact. Bucketing by block-table length avoids padding every row to the longest request's block table and keeps the existing writer ABI unchanged.

## Results

On Radeon 8060S / gfx1151 with Qwen3.8-27B Q4_K_S at c17/fair:256, the exact gfx1151 packed-prefill owner (up to eight compatible same-length full prompts) improved three-repeat medians:

| Metric | Scalar per-request prefill | Packed prefill slab | Change |
| --- | ---: | ---: | --- |
| Exact generated tok/s aggregate | 9.673 | 10.956 | +13.27% |
| TTFT p95 | 11.030 s | 9.406 s | -1.624 s |
| ITL p99 | 0.525 s | 0.509 s | -0.016 s |
| End-to-end p95 | 14.059 s | 12.412 s | -1.647 s |

c17 remained 9 ms outside its ITL SLO, so production closure stayed blocked even though packed prefill improved all four metrics. Earlier Qwen3.5 PARO compact c2/c4/c8 prompt-slab correctness gates passed with segment-aware conv/GDN and varlen block-diagonal attention.

## Tradeoffs and pitfalls

- **Uniform block-table length is a real ABI constraint.** Bucket by `blocks_per_request`; do not pad every request to the longest context or silently run a serial fallback inside a packed claim.
- **Ownership stays per request.** `cu_seqlens` must keep attention block-diagonal, and linear-attention state commits must update each request's tail independently.
- **No prefix reuse by default in the packed owner.** Prefix hits and incremental prefill need separate compatibility checks; fall back before mutation when they do not match the packed contract.
- **Packed owner is backend/geometry-specific.** A gfx1151 packed result does not register an owner for gfx1100; each backend needs its own shape, fallback and correctness evidence.
- **Still bounded by SLO.** A throughput/TTFT gain that leaves p99 ITL outside target does not close production; report both.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine>), [Citation 2](<https://github.com/shisa-ai/hipEngine/blob/main/docs/reference/CONCURRENCY2.md>), [Citation 3](<https://github.com/shisa-ai/hipEngine/blob/main/hipengine/runtime/qwen35_gguf_runner.py>)

## Related techniques

- [Flat token-budget continuous batching step](<./flat-token-budget-continuous-batching.md>)
- [Shared-prefix dedup inside a prefill batch](<./shared-prefix-dedup-in-prefill-cohort.md>)
- [Block-wide prefix sum to map blocks to sequences in varlen prefill](<../linear-attention-ssm/varlen-block-sequence-lookup-prefix-sum.md>)
- [Merge varied-length prefills into one decode batch with left-padded KV](<./merged-decode-left-padded-kv.md>)
- [Layer-major whole-prompt MoE prefill](<./layer-major-whole-prompt-moe-prefill.md>)
- [One dense sub-batch per prefill chunk (halve the weight reads of the dequantized prompt projections)](<./prefill-dense-sub-batch-matches-chunk.md>)

<!-- END GENERATED REFERENCES -->
