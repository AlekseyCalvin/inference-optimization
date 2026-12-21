---
id: gfx1151-selected-t16-chunk8-decode
name: gfx1151 T16 selected/dense decode owners with 8-consecutive-K chunks and 16 output columns per wave
category: quant-weights
secondary_categories:
  - gemm-gemv
  - low-level-gpu
summary: "A wave32 block owns one output tile of 16 columns and processes K in chunks of 8
  consecutive values per thread (32 units per 256-block), loading vectorized T16 metadata (d/dmin
  uint4, scales/mins uint4/uint2) and 8 BF16 activations once per chunk, scaling once per eight K
  values. On gfx1151 the isolated selected Q4 down tile runs 20.7 us min / 23.5 us median vs
  41.7 us strict direct (~1.8x); combined with vectorized metadata loads, warm Ornith decode rises
  50.76 -> 54.71 tok/s and then 56.71 tok/s after load trim, with ΔNLL +0.00126/+0.00039/+0.00020
  and strict owners retained."
hardware:
  - Radeon 8060S (gfx1151, Strix Halo RDNA3.5 APU)
hardware_features:
  - wave32
  - T16 quantized layout (Q4_K/Q5_K/Q6_K)
  - 8-consecutive-K chunk ownership
  - 16 output columns per block
  - vectorized uint4 metadata loads
  - hoisted FP16 conversion
  - one wave per output tile
models:
  - Qwen3.5-35B-A3B (Ornith Q4_K_M)
model_features:
  - quantized T16 weights
  - batch-1 decode
  - output tile shapes 16 columns
  - 256-value K blocks
  - rows=1
  - dual-SiLU gate/up splits 16 columns into two 8-column halves
  - production arithmetic may differ in K ownership/reduction order from strict direct owner
  - dense Q6 T16 lm_head 2048->248320, dense Q6 2048->8192, selected Q6 down 512->2048, selected Q4 dual-SiLU gate/up 2048->512
  - raw Q4_K/Q5_K/Q6_K pack8 rows=1 decode aliases
bottleneck: memory bandwidth
related:
  - tiled-gguf-mma-layout
  - q6k-q5k-plane-reorder-gemv
  - q6k-wave4-gate-by-n-out
  - sm52-in-place-per-row-planar-q6k-q8-0
  - q8-0-planar-dp4a-gemv
  - gfx906-quant-decode-instruction-budget
  - two-rows-per-wave-drafter-body-gemv
  - warp-per-row-full-k-skinny-gemv
projects:
  - project: hipengine
    status: default
    date: 2026-12-19
    result: "gfx1151 Ornith Q4_K_M: isolated selected Q4 T16 down 512x2048 rows8 E256 chunk8 leaf
      20.7 us min / 23.5 us median vs 41.7 us median strict direct (~1.8x); combined with
      vectorized metadata loads warm decode 50.76 -> 54.71 tok/s (18.28 ms/token), quality ΔNLL
      +0.00039 over 3235 tokens; after load trim graph decode 17.63 ms/token (56.71 tok/s) vs
      18.12 ms/token (55.18 tok/s), ΔNLL +0.00020 over 3358 tokens; chunk8 owners routed to
      production summed decode GPU kernel time 15.327 -> 14.333 ms/token (10 tokens, 655
      kernels/token), wall 16.105 ms/token (62.09 tok/s), ΔNLL +0.00126 over 3358 tokens; strict
      direct owners retained for exact mode; isolated leaf ~1.8x is not an end-to-end decode
      speedup"
lineage:
  origin: Original to shisa-ai/hipEngine's gfx1151 T16 decode-owner work; it extends the T16
    16-output-column layout with wave32 chunk8 owners that assign each lane eight consecutive K
    values and scale metadata once per chunk across dense, selected, and raw-pack8 decode routes.
  credit:
    - shisa-ai/hipEngine contributors
  confidence: high
  source_urls:
    - https://github.com/shisa-ai/hipEngine
    - https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kernels/hip_gfx1100/quant/gguf_t16_selected_gemv.hip
    - https://github.com/shisa-ai/hipEngine/blob/main/docs/KERNELS.md
---

## What it does

The T16 layout stores quantized weights in 16-output-column slabs with hoisted metadata so one
contiguous weight copy can serve coalesced decode GEMV and later WMMA prefill. The chunk8 decode
owners target batch-1 decode: a wave32 block owns one 16-column output tile (or one 8-column half
of a dual-SiLU tile), each lane owns 8 consecutive K values per chunk (32 units per 256-value K
block), metadata is loaded with vectorized `uint4`/`uint2` loads, and dequantization scales once
per eight K values instead of per element.

The owners cover dense Q6T16 c1 (2048x8192), selected Q6T16 down (512x2048), and selected Q4T16
dual-SiLU gate/up (2048x512), routed through the gfx1151 production profile while strict direct
owners remain registered for exact mode. Raw Q4_K pack8 rows=1 decode routes to a
preload-scales/min owner; raw Q5_K/Q6_K pack8 decode routes to wave32x2 fixed-meta siblings, and
the Q6 local32 standalone alias is enabled on gfx1151.

## How it works

- **Ownership and accumulator layout.** Each block owns one output tile. For single-output
  owners, the tile is 16 output columns and each lane keeps 16 FP32 accumulators. For dual-SiLU
  gate/up, each 16-column T16 tile splits into two 8-column half-tiles, one block per half, with
  eight gate and eight up accumulators per lane. Each lane owns 8 consecutive K values per chunk,
  giving 32 units per 256-value block; the block loops over K blocks.
- **Load once per chunk, scale once per chunk.** For each unit the lane loads 8 quantized codes
  and 8 BF16 activations, computes the dot product for its 8 K values, and accumulates into the
  output-column accumulators. T16 metadata (`d`, `dmin`, scales, mins) is loaded with aligned
  vector loads (`uint4` for `d`/`dmin`, `uint4` or `uint2` for scales/mins), and the block scale
  is applied once per eight K values with FP16 conversions hoisted out of the inner loop.
- **Arithmetic order is a production choice.** The eight-K chunk ownership changes K ownership and
  reduction order relative to the strict direct owner, so chunk8 is not bit-identical to strict.
  The production quality gate passed, and strict direct owners stay registered for exact mode.
- **Dense, selected, and raw-pack8 routes.** Chunk8 owners were added for dense Q6T16 c1
  (2048x8192), selected Q6T16 down (512x2048), and selected Q4T16 dual-SiLU gate/up (2048x512);
  raw Q4_K pack8 rows=1 decode routes to a preload-scales/min owner and raw Q5_K/Q6_K pack8
  decode routes to wave32x2 fixed-meta siblings.

## Why it fits the hardware and the model

Batch-1 decode on gfx1151 is memory-bandwidth, metadata, and instruction bound. T16 lays the
weights out for 16-column tiles; assigning each lane a contiguous 8-K chunk and a 16-column
output tile lets one activation load and one metadata load amortize over many output columns, and
scaling once per eight K values removes per-element metadata work. Vector loads and hoisted FP16
conversion reduce the instruction path around the weight stream. The dual-SiLU split into two
8-column halves fits the gate/up pair without doubling the accumulator footprint.

Qwen3.5-35B-A3B (Ornith Q4_K_M) decode exercises these shapes: the Q6T16 lm-head is a large dense
projection, selected Q4T16 gate/up and selected Q6T16 down dominate routed-expert stages, and raw
pack8 projections cover the remaining decode shapes. The isolated leaf speedup is much larger
than the end-to-end decode gain because non-chunk8 stages, graph overhead, and other GEMVs share
the step; the quality gate and retained strict owners make the arithmetic-order change safe for
the production profile.

## Results

Isolated kernels on gfx1151 (measured 2026-12-19):

| Kernel / shape | Before | After | Notes |
|---|---:|---:|---|
| Selected Q4 T16 down, 512x2048 rows8 E256, chunk8 leaf | 41.7 us median strict direct | 20.7 us min / 23.5 us median | ~1.8x isolated; production geometry |
| Q6 T16 lm_head, 2048->248320 f32 | 2.19 ms median | 1.88 ms median | Vectorized metadata loads |
| Dense Q6 T16, 2048->8192 bf16 | 75.7 us | 49.4 us | Second alternating pass; vectorized loads |
| Selected Q6 down, 512->2048 rows8 E256 | 46.2 us | 43.2 us | Vectorized loads |

End-to-end Ornith decode and production routing:

| Configuration | Before | After | Quality / notes |
|---|---:|---:|---|
| Vectorized metadata loads + chunk8 Q4 selected-down route, warm decode | 50.76 tok/s | 54.71 tok/s (18.28 ms/token) | ΔNLL +0.00039 over 3,235 tokens |
| After load trim (graph decode) | 18.12 ms/token (55.18 tok/s) | 17.63 ms/token (56.71 tok/s) | ΔNLL +0.00020 over 3,358 tokens; measurement also includes the prefix-telemetry fix |
| Chunk8 owners routed to production, summed decode GPU kernel time | 15.327 ms/token | 14.333 ms/token | 10 measured tokens, 655 kernels/token; wall 16.105 ms/token (62.09 tok/s); ΔNLL +0.00126 over 3,358 tokens |

Production status: gfx1151 production routes use the chunk8 owners; strict direct owners remain
registered for exact mode. The production-profile arithmetic order change is not bit-exact to
strict, and the quality gate passed. The isolated leaf ~1.8x is not an end-to-end decode speedup;
the measured warm-decode gains were about 8-12%.

## Tradeoffs and pitfalls

- **Arithmetic order changes.** K ownership and reduction order differ from the strict direct
  owner, so chunk8 is a production-quality variant, not an exact one. Keep strict owners
  registered and gate any new shape on the model-quality metric.
- **Isolated leaf speedups overstate the step gain.** The selected Q4 down leaf is ~1.8x faster in
  isolation, while warm decode rose from 50.76 to 54.71 tok/s (then 56.71 tok/s after load trim)
  because other decode stages and graph overhead remain. Judge with end-to-end decode A/B.
- **Vector loads do not help every branch.** Vectorizing the Q4 selected-down direct branch
  regressed its isolated median (42.8 -> 45.2 us), and a PACK=4 split for Q6 pack8 decode at
  `out_features <= 2048` was neutral to worse; keep the exact/direct branches as measured.
- **Bundled measurement.** The 56.71 tok/s graph-decode result includes both the load trim and a
  prefix-telemetry fix; attribute the gain only with a clean A/B if that matters.
- **Shape-specific routing.** Production bindings target the measured shapes (512x2048 selected
  down, 2048x512 dual-SiLU, dense/selected Q6 shapes); other shapes and backends retain their
  registered fallbacks.
- **Preserve BF16 boundaries in dual-SiLU.** The dual-SiLU owner rounds gate and up to BF16
  before the sigmoid/product, matching the standalone arithmetic; changing that rounding point
  changes outputs even though the kernel is already a production-order variant.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine>), [Citation 2](<https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kernels/hip_gfx1100/quant/gguf_t16_selected_gemv.hip>), [Citation 3](<https://github.com/shisa-ai/hipEngine/blob/main/docs/KERNELS.md>)

## Related techniques

- [Tiled GGUF k-quant layouts reordered at load for mma consumption](<./tiled-gguf-mma-layout.md>)
- [Q6_K/Q5_K GEMV with lossless bit-plane reorder and byte-permute int-to-float](<../gemm-gemv/q6k-q5k-plane-reorder-gemv.md>)
- [Q6_K decode GEMV gated by output-block count (four-row LDS variant from n_out 4096)](<../gemm-gemv/q6k-wave4-gate-by-n-out.md>)
- [In-place per-row planar Q6_K and Q8_0 repacking with lock-free seqlock buffer registry](<./sm52-in-place-per-row-planar-q6k-q8-0.md>)
- [Planar repacked Q8_0 decode GEMV with int8 activations and dp4a](<../gemm-gemv/q8-0-planar-dp4a-gemv.md>)
- [Quant format choice on gfx906 by its decode instruction path (no int8 dot, LUT decode over budget)](<./gfx906-quant-decode-instruction-budget.md>)
- [Two weight rows per wave in a small-batch drafter-body GEMV, dispatched per quant format](<../gemm-gemv/two-rows-per-wave-drafter-body-gemv.md>)
- [Warp/wave owns whole weight rows over full K with many nontemporal loads in flight](<../gemm-gemv/warp-per-row-full-k-skinny-gemv.md>)

<!-- END GENERATED REFERENCES -->
