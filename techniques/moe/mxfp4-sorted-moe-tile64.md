---
id: mxfp4-sorted-moe-tile64
name: Sorted MXFP4 MoE prefill with 64-row WMMA expert chunks
category: moe
secondary_categories:
  - gemm-gemv
  - prefill-batching
  - numerics
summary: Group routed token-expert pairs by expert into 64-row chunks, decode each expert's MXFP4
  weights once into shared memory per chunk, stage up to 64 activation rows with vectorized uint4
  loads, run four 16-row WMMA groups with dead-row skipping, and keep 16-row chunks plus a scalar
  path for exact MTP verification; gfx1151 NemoChonk prefill improved 36-47% with bitwise-identical
  logits.
hardware:
  - Radeon 8060S (gfx1151, Strix Halo RDNA3.5 APU)
hardware_features:
  - WMMA with FP16/BF16 operands and FP32 accumulation
  - uint4 activation staging
  - per-expert weight decode into LDS
  - 64-row expert chunks (four 16-row WMMA groups)
model_features:
  - MXFP4 routed experts with per-block scales
  - sorted token-expert pair grouping
  - production prefill and exact speculative verification
models:
  - NemoChonk-Nano-95B-A7B-Preview (gfx1151)
bottleneck: compute
related:
  - gfx1151-moe-tile64-live-row-gating
  - gfx1151-selected-t16-chunk8-decode
  - w8a16-rowtile-trunk-and-lm-head
  - per-format-kernel-specialization
  - match-reference-rounding-points
  - tensor-core-prefill-dense-projections
projects:
  - project: hipengine
    status: default
    date: 2026-12-19
    result: "gfx1151 NemoChonk real checkpoint, scripts/nemochonk_bench.py --prefill-lengths 512,1024,4096 --repeats 3: 512 636.7 -> 466.9 ms (804.1 -> 1096.6 tok/s, +36.4%); 1024 1129.7 -> 769.0 ms (906.4 -> 1331.7 tok/s, +46.9%); 4096 4721.5 -> 3214.8 ms (867.5 -> 1274.1 tok/s, +46.9%); root logits bitwise identical (max abs diff 0.0), AR/MTP generated IDs unchanged"
lineage:
  origin: Original to shisa-ai/hipEngine's NemoChonk gfx1151 prefill work; it widens the sorted
    MXFP4 WMMA owner from 16-row to 64-row expert chunks while retaining the exact 16-row scalar
    path for verification.
  credit:
    - shisa-ai/hipEngine contributors
  confidence: high
  source_urls:
    - https://github.com/shisa-ai/hipEngine
    - https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kernels/hip_gfx1151/nemochonk.hip
    - https://github.com/shisa-ai/hipEngine/blob/main/hipengine/runtime/nemochonk_device.py
    - https://github.com/shisa-ai/hipEngine/blob/main/docs/model-cards/MODEL-NEMOCHONK.md
---

## What it does

A sorted MoE prefill groups token-expert pairs by expert so each expert's weights are read once
per chunk. With 16-row chunks, the grouped WMMA owner still decodes weights and sets up WMMA for
small groups and pays repeated per-chunk overhead on long prompts. Widening production chunks to
64 rows lets each block decode an expert's MXFP4 weights once into LDS and reuse them across four
16-row WMMA groups. The exact scalar path keeps 16-row chunks for MTP verification, and every
skipped or padded row group is handled explicitly so logits remain bitwise identical to the
previous production path.

## How it works

- **Expert chunk size.** `sort_pairs_by_expert` takes `chunk_rows_max`: 16 for exact
  verification, 64 for production WMMA (including the MTP runner). Routed pairs are sorted by
  expert and packed into chunks up to that row cap.
- **One weight decode per chunk.** A block decodes the expert's MXFP4 weights into LDS once per
  64-row chunk, then runs four 16-row WMMA row groups with eight accumulators per lane. Weight
  bandwidth is amortized over the full chunk instead of repeated per 16 rows.
- **Activation staging.** Up to 64 activation rows are staged with vectorized `uint4` loads into
  the shared activation buffer. Rows beyond the chunk's valid count are zeroed.
- **Dead-row skip.** Row groups whose valid row count is zero are skipped, so the last partial
  chunk does not execute empty WMMA groups. Both BK=32 and BK=64 paths are covered by the direct
  chunk-row test at 64 and 18 rows.
- **Exact fallback.** The scalar sorted path keeps 16-row chunks and exact arithmetic; the
  production WMMA path is compared bitwise against the baseline production WMMA logits, not only
  against a loose tolerance.

## Why it fits the hardware and the model

MXFP4 weights are small per expert but still bandwidth-heavy when each chunk decodes them for
only a few rows. On gfx1151, a 64-row chunk fills the WMMA row groups and amortizes the decode
and shared-memory setup over four groups, while the sorted grouping keeps one expert's weights
resident across all rows routed to it. The row-group skip avoids charging full WMMA work to tail
chunks. Keeping a 16-row exact path means verification does not inherit the production chunk
geometry or its arithmetic.

## Results

| Prefill length (gfx1151, NemoChonk, repeats 3) | Before | After | Change |
|---|---:|---:|---:|
| 512 tokens | 636.7 ms (804.1 tok/s) | 466.9 ms (1096.6 tok/s) | +36.4% |
| 1024 tokens | 1129.7 ms (906.4 tok/s) | 769.0 ms (1331.7 tok/s) | +46.9% |
| 4096 tokens | 4721.5 ms (867.5 tok/s) | 3214.8 ms (1274.1 tok/s) | +46.9% |

Real-checkpoint root logits at 512, 1024 and 4096 tokens were bitwise identical to the baseline
production WMMA path (max abs diff 0.0, same argmax), and all 24-token AR/MTP generated IDs
matched the retained baseline. Tiny-model GPU sorted-MoE tests at 65 and 127 tokens matched the
reference within the BF16 precision class.

## Tradeoffs and pitfalls

- **Do not reuse the 64-row production chunk for exact verification.** The scalar 16-row path is
  the exact fallback; changing its chunking changes verification arithmetic.
- **Chunk width is shape- and memory-dependent.** A wider chunk needs more activation staging and
  can increase padding when few rows route to an expert; dead-row skipping mitigates but does not
  eliminate tail cost.
- **Bitwise equality is against the production WMMA baseline.** The test checks baseline WMMA
  logits and a BF16-class NumPy reference; it is not a claim of bitwise equality to float64.
- **Pair sorting remains part of the cost.** Keep the chunk-row parameter on the same sort pass;
  do not add a second sort per chunk.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine>), [Citation 2](<https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kernels/hip_gfx1151/nemochonk.hip>), [Citation 3](<https://github.com/shisa-ai/hipEngine/blob/main/hipengine/runtime/nemochonk_device.py>), [Citation 4](<https://github.com/shisa-ai/hipEngine/blob/main/docs/model-cards/MODEL-NEMOCHONK.md>)

## Related techniques

- [LDS-staged 64-row selected-MoE prefill with live 16-row group gating, unroll-1 VGPR cut, and next-K prefetch](<./gfx1151-moe-tile64-live-row-gating.md>)
- [gfx1151 T16 selected/dense decode owners with 8-consecutive-K chunks and 16 output columns per wave](<../quant-weights/gfx1151-selected-t16-chunk8-decode.md>)
- [Per-channel W8A16 dense trunk and LM head with bitwise rowtile verification](<../quant-weights/w8a16-rowtile-trunk-and-lm-head.md>)
- [Compile the expert GEMV body separately per weight format](<../gemm-gemv/per-format-kernel-specialization.md>)
- [Matching the reference engine's rounding points (SGLang/FA3/Marlin)](<../numerics/match-reference-rounding-points.md>)
- [Tensor-core GEMMs (INT8 or bf16) for prefill dense projections](<../gemm-gemv/tensor-core-prefill-dense-projections.md>)

<!-- END GENERATED REFERENCES -->
