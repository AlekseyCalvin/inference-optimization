---
id: gfx1151-dense-prefill-wmma-schedules
name: "gfx1151 dense prefill WMMA schedules: 128/256-row Q5_K/Q6_K tiles and 256x64 NemoChonk tiles"
category: gemm-gemv
secondary_categories:
  - prefill-batching
  - low-level-gpu
  - quant-weights
summary: Reuse raw quantized weights across 128-256 token rows with BF16/FP16 WMMA operands,
  FP32 accumulation and shared-memory staging; Ornith raw Q5_K uses a 128-row x 64-column BF16
  WMMA tile (+20.4% live prefill), Loom-shaped Q6_K 64/128/256-row schedules split 64-column slabs
  into 32-column wave groups with two M16x16 accumulators per wave (35% faster at 128 rows, 2.5x
  on 5120x10240 at 256 rows), and NemoChonk adds 256x64 BF16/W8 tiles with vectorized staging and a
  coalesced epilogue.
hardware:
  - Radeon 8060S (gfx1151, Strix Halo RDNA3.5 APU)
hardware_features:
  - BF16/FP16 WMMA with FP32 accumulation
  - 128/256-row x 64-column tiles
  - 32-column wave groups with two M16x16 accumulators per wave
  - vectorized uint4 staging and coalesced epilogues
model_features:
  - raw Q5_K/Q6_K dense prefill projections
  - W8A16 and BF16 dense prefill projections
  - single-request prefill chunks
models:
  - Ornith-1.5-35B-A3B Q4_K_M (Qwen3.5-MoE family, gfx1151)
  - NemoChonk-Nano-95B-A7B-Preview (gfx1151)
bottleneck: compute
related:
  - tensor-core-prefill-dense-projections
  - loom-compiled-hsaco-kernels-in-hip-graphs
  - gfx1151-moe-tile64-live-row-gating
  - w8a16-rowtile-trunk-and-lm-head
  - mxfp4-sorted-moe-tile64
  - gfx1151-selected-t16-chunk8-decode
  - taller-tiles-amortize-activation-reads
projects:
  - project: hipengine
    status: default
    date: 2026-12-17
    result: "gfx1151 Ornith Q4_K_M raw Q5_K attention output projection (256x4096x2048): production live prefill 458.45 -> 552.00 tok/s (+20.4%); HTTP PP512 414.6 -> 509.8, PP4096 453.1 -> 546.8 tok/s, TG128 44.39 -> 44.37; quality delta NLL -0.00126 over 3,358 tokens, retrieval 15/15; operator relative L2 < 0.00242 vs float64"
  - project: hipengine
    status: default
    date: 2026-12-18
    result: "gfx1151 Ornith Q6_K Loom-shaped 64/128/256-row schedules: 35% faster Q6_K prefill at 128 rows and 2.5x faster on (5120,10240) at 256 rows than the previous shared schedule; production selects by row band and shape, strict keeps retained path"
  - project: hipengine
    status: default
    date: 2026-12-19
    result: "gfx1151 NemoChonk 256x64 BF16 and W8 prefill tiles with uint4 staging and coalesced epilogue: 512 466.9 -> 457.7 ms (1096.6 -> 1118.5 tok/s, +2.0%), 1024 769.0 -> 753.7 ms (1331.7 -> 1358.5 tok/s, +2.0%), 4096 3214.8 -> 3162.3 ms (1274.1 -> 1295.3 tok/s, +1.6%); AR/MTP generated IDs identical; rejected 128x128 and 256x128 BF16 tiles were slower"
lineage:
  origin: Original to shisa-ai/hipEngine's gfx1151 dense prefill work; the Q5_K reuse schedule
    adapted the Loom Ornith projection to native BF16 WMMA, the Q6_K schedule mirrored Loom's
    64/128/256-row layout in native HIP, and NemoChonk added its own 256x64 BF16/W8 tiles.
  credit:
    - shisa-ai/hipEngine contributors
    - Loom / HRX kernel project (loom-fun) for the reuse-schedule reference
  confidence: high
  source_urls:
    - https://github.com/shisa-ai/hipEngine
    - https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kernels/hip_gfx1100/quant/gguf_k_gemv.hip
    - https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kernels/hip_gfx1100/quant/gguf_q6_k_t16_gemv.hip
    - https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kernels/hip_gfx1100/linear/dense_gemv.hip
    - https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kernels/hip_gfx1100/quant/w8a16_linear.hip
---

## What it does

Dense prefill projections on gfx1151 are compute-bound once a prompt chunk reaches hundreds of
rows, but decode-style GEMV or narrow rowtile kernels still stream each weight for a small row
group. These schedules stage 128-256 token rows and 64 output columns in shared memory, reuse
decoded weights across the whole row tile, and run BF16/FP16 WMMA with FP32 accumulation. Ornith
uses a 128-row x 64-column BF16 WMMA tile for raw Q5_K prefill and Loom-shaped 64/128/256-row
shared schedules for raw Q6_K; NemoChonk uses 256x64 BF16 and W8 tiles with vectorized staging
and a coalesced epilogue. Strict and partial-chunk paths retain the existing kernels.

## How it works

- **Raw Q5_K 128x64 BF16 WMMA (Ornith).** `wmma128_bf16_bf16_out` stages 128 token rows and 64
  output channels in 32-element K groups. Four waves use BF16 operands with FP32 accumulation, so
  raw Q5_K weights are decoded once per row tile and reused across all 128 rows. It needs no
  global scratch or new flag; only the single-request raw 256x4096x2048 attention output shape is
  routed to it, while strict, explicit slab overrides, partial chunks and multi-request prefill
  retain their paths.
- **Loom-shaped Q6_K 64/128/256-row schedules (Ornith).** Each 64-column output slab is split into
  32-column wave groups with two M16x16 accumulators per wave, cutting VGPR pressure while keeping
  the weight reuse across 64/128/256 rows. Production selects by row band and shape; strict keeps
  the retained path.
- **NemoChonk 256x64 BF16/W8 tiles.** Wide BF16 projections add a 256x64 (BK=32) WMMA kernel with
  vectorized `uint4` activation/weight staging and a shared reuse epilogue. The existing 128x64
  BF16 tile also gets `uint4` staging and a coalesced 16-byte shared-memory epilogue (row halves in
  the activation buffer). W8 adds a 256x64 prefill tile with int8 vector staging, hoisted
  per-output scales and a coalesced epilogue; wide outputs where the 128x64 scalar epilogue's
  two-block occupancy hides barriers keep that kernel.
- **Shape-aware dispatch.** NemoChonk uses 32x64 only for tiny or short narrow outputs, W8 prefill
  for out>=8192 and 1024-2048 (or tall 640-1023 outputs), BF16 128x64 for 2048-8192 outputs, and
  BF16 256x64 when no W8 copy exists and out>=8192 with rows>=256. The MTP runner shares the BF16
  tile choices.
- **Rejected tiles stay rejected.** 128x128 and 256x128 BF16 tiles and a coalesced W8 128x64
  epilogue were slower in A/B and are recorded as negative evidence rather than kept as flags.

## Why it fits the hardware and the model

On gfx1151, a 256-row tile amortizes weight decode over four times as many rows as a 64-row
schedule, while splitting 64 output columns into two 32-column wave groups keeps per-wave VGPR
pressure and LDS staging within budget. The coalesced epilogue writes 16-byte chunks and avoids
scalar store overhead. For raw Q5_K, native BF16 WMMA avoids the FP16 conversion buffers and
overflow risk of the external Loom contract while keeping its weight-reuse idea. Small or partial
chunks keep the old paths because padding a 256-row tile wastes more work than it saves.

## Results

| Measurement (gfx1151) | Before | After |
|---|---:|---:|
| Ornith Q4_K_M live prefill (raw Q5_K 256x4096x2048) | 458.45 tok/s | 552.00 tok/s (+20.4%) |
| Ornith production HTTP PP512 | 414.6 tok/s | 509.8 tok/s |
| Ornith production HTTP PP4096 | 453.1 tok/s | 546.8 tok/s |
| Ornith Q6_K prefill at 128 rows | baseline | +35% |
| Ornith Q6_K wide (5120,10240) at 256 rows | baseline | 2.5x |
| NemoChonk prefill 512 tokens | 466.9 ms (1096.6 tok/s) | 457.7 ms (1118.5 tok/s, +2.0%) |
| NemoChonk prefill 1024 tokens | 769.0 ms (1331.7 tok/s) | 753.7 ms (1358.5 tok/s, +2.0%) |
| NemoChonk prefill 4096 tokens | 3214.8 ms (1274.1 tok/s) | 3162.3 ms (1295.3 tok/s, +1.6%) |

Ornith Q5_K operator tests stayed below relative L2 0.00242 against float64 (BF16 bound 0.008)
and quality delta NLL was -0.00126 over 3,358 tokens with retrieval 15/15. NemoChonk's 256x64
kernels matched the 128x64 kernels bitwise across edge and padded shapes, and AR/MTP generated
IDs were identical before and after.

## Tradeoffs and pitfalls

- **Wider tiles need enough rows.** A 256-row tile pads partial chunks; keep the old path for
  small rows, partial slabs and strict arithmetic.
- **The external Loom storage contract is not required.** The native BF16 adaptation keeps the
  reuse schedule without FP16 conversion/overflow risk and module lifetime.
- **Rejected tiles are evidence.** Do not revive 128x128 or 256x128 BF16 without a new A/B; they
  were slower on the measured shapes.
- **Bitwise operator parity does not replace quality gates.** The NemoChonk tiles matched the
  prior kernels bitwise, but the model-level quality gate and generated-ID check are still needed
  for each route change.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine>), [Citation 2](<https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kernels/hip_gfx1100/quant/gguf_k_gemv.hip>), [Citation 3](<https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kernels/hip_gfx1100/quant/gguf_q6_k_t16_gemv.hip>), [Citation 4](<https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kernels/hip_gfx1100/linear/dense_gemv.hip>), [Citation 5](<https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kernels/hip_gfx1100/quant/w8a16_linear.hip>)

## Related techniques

- [Tensor-core GEMMs (INT8 or bf16) for prefill dense projections](<./tensor-core-prefill-dense-projections.md>)
- [Load Loom-compiled HSACO kernels as registry variants in HIP streams and graphs](<../low-level-gpu/loom-compiled-hsaco-kernels-in-hip-graphs.md>)
- [LDS-staged 64-row selected-MoE prefill with live 16-row group gating, unroll-1 VGPR cut, and next-K prefetch](<../moe/gfx1151-moe-tile64-live-row-gating.md>)
- [Per-channel W8A16 dense trunk and LM head with bitwise rowtile verification](<../quant-weights/w8a16-rowtile-trunk-and-lm-head.md>)
- [Sorted MXFP4 MoE prefill with 64-row WMMA expert chunks](<../moe/mxfp4-sorted-moe-tile64.md>)
- [gfx1151 T16 selected/dense decode owners with 8-consecutive-K chunks and 16 output columns per wave](<../quant-weights/gfx1151-selected-t16-chunk8-decode.md>)
- [Taller weight tiles / multi-tile waves to amortize activation reads in grouped expert GEMM](<./taller-tiles-amortize-activation-reads.md>)

<!-- END GENERATED REFERENCES -->
