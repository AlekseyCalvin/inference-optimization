---
id: gfx1151-moe-tile64-live-row-gating
name: LDS-staged 64-row selected-MoE prefill with live 16-row group gating, unroll-1 VGPR cut, and next-K prefetch
category: moe
secondary_categories:
  - low-level-gpu
  - quant-weights
summary: "A 64-row-tile LDS-staged selected-MoE prefill with fused gate+up+SiLU and 64-row down
  owners, vectorized T16 staging from row-major tiles, a `#pragma unroll 1` compute K-tile loop
  that halves gate+up VGPRs (187 -> 93), dead 16-row wave-group skipping
  (`wave_row_group * 16 < valid_rows`), and next-K raw activation/weight prefetch. On gfx1151, the
  steady 4K Ornith trace wall drops 3227.7 -> 2968.4 ms (-8.0%) vs pair32, then 2968.4 -> 2773.2
  ms (-6.6%) with row-skip/prefetch, gate+up 599.5 -> 469.6 ms (-21.7%), down 358.7 -> 283.9 ms
  (-20.9%), with identical IDs."
hardware:
  - Radeon 8060S (gfx1151, Strix Halo RDNA3.5 APU)
hardware_features:
  - BF16 WMMA
  - 64-row tiles
  - LDS-staged quantized weights
  - 16-row wave groups
  - "#pragma unroll 1 K-tile loop"
  - register prefetch
  - vectorized T16 staging
  - BF16 bit-extract staging
models:
  - Qwen3.5-35B-A3B (Ornith Q4_K_M)
  - NemoChonk Nano 95B-A7B (Mistral Large 5)
model_features:
  - selected-MoE prefill with row-major expert tiles
  - 64-row tile with up to four 16-row wave groups
  - many experts have fewer than 64 routed rows so tail groups are dead
  - fused gate+up+SiLU and 64-row down
  - T16 quantized weights (Q4/Q5/Q6 experts)
  - production arithmetic must be bit-exact to compact baseline
  - 1024-row prefill chunks, 256 experts, K2048, gate/up N512 + down
  - NemoChonk sorted MXFP4 64-row chunk sibling
bottleneck: compute
related:
  - fused-dequant-tiled-prefill-gemm
  - decode-once-rs-wgmma-expert-weights
  - per-expert-token-tile-selection
  - taller-tiles-amortize-activation-reads
  - route-tail-skip-missed-experts
  - launch-bounds-register-cap-occupancy
  - waves-per-eu-vgpr-ceiling-gfx906
  - force-unroll-keep-arrays-in-registers
  - unrolled-strided-vocab-loops-batched-loads
projects:
  - project: hipengine
    status: default
    date: 2026-12-19
    result: "gfx1151 Qwen3.5-35B-A3B Ornith Q4_K_M warm 4K production trace (1024-row chunks):
      tile64 vs pair32 steady third-call wall 3227.7 -> 2968.4 ms (-8.0%); gateup 599.5 vs 613.2
      ms, down 358.7 vs 475.0 ms; tile64 is gfx1151 auto mode, gfx1100 keeps
      shared_x/pair32/baseline rollbacks; 387 tests passed, bit-exact to compact baseline;
      row-skip/prefetch follow-up on the same trace: gate+up 599.5 -> 469.6 ms (-21.7%), down
      358.7 -> 283.9 ms (-20.9%), steady wall 2968.4 -> 2773.2 ms (-6.6%), identical IDs;
      gate+up VGPR 187 -> 93 with #pragma unroll 1"
  - project: hipengine
    status: default
    date: 2026-12-19
    result: "gfx1151 NemoChonk sorted MXFP4 64-row chunk sibling: 512-token prefill 636.7 -> 466.9
      ms (804.1 -> 1096.6 tok/s, +36.4%); 1024 tokens 1129.7 -> 769.0 ms (906.4 -> 1331.7 tok/s,
      +46.9%); 4096 tokens 4721.5 -> 3214.8 ms (867.5 -> 1274.1 tok/s, +46.9%); real-checkpoint
      root logits bitwise identical at 512/1024/4096 and 24-token AR/MTP generated IDs match the
      baseline; exact scalar path keeps 16-row chunks for MTP verification"
lineage:
  origin: Original to shisa-ai/hipEngine's gfx1151 selected-MoE prefill work; it widens the T16
    selected-MoE prefill tile to 64 rows with LDS weight staging, dead 16-row wave-group skipping,
    an unroll-1 compute loop to cut VGPRs, and next-K register prefetch, and applies the same
    64-row LDS reuse and dead-row-group pattern to the NemoChonk sorted MXFP4 chunk.
  credit:
    - shisa-ai/hipEngine contributors
    - Loom kernel project (wave_live row-group guard)
  confidence: high
  source_urls:
    - https://github.com/shisa-ai/hipEngine
    - https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kernels/hip_gfx1100/quant/gguf_q4_k_t16_selected_prefill.hip
    - https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kernels/hip_gfx1100/quant/gguf_k_t16_selected_prefill.hip
    - https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kernels/hip_gfx1151/nemochonk.hip
    - https://github.com/shisa-ai/hipEngine/blob/main/docs/KERNELS.md
---

## What it does

Selected-MoE prefill on gfx1151 routes variable numbers of tokens to 256 experts and runs T16
Q4/Q5/Q6 expert projections in row-major tiles. The previous route processed 16- or 32-row chunks,
re-decoding the weight slab for each chunk and running WMMA work for padded rows of experts that
received fewer than 64 tokens.

This technique uses 64-row LDS-staged selected-MoE prefill owners for both the fused
gate+up+SiLU projection and the down projection. The quantized T16 weight slab is decoded once
per 64-row tile into LDS and shared by four 16-row wave groups. An unroll-1 compute loop cuts
gate+up VGPRs from 187 to 93, dead 16-row wave groups are skipped, next-K raw activations and
weights are prefetched into registers, and BF16 activations are staged with vector bit extraction.
The arithmetic remains bit-exact to the compact baseline.

## How it works

1. **64-row LDS-staged tile.** The fused gate+up+SiLU and 64-row down owners stage the quantized
   T16 weight slab into LDS from the row-major tile layout using vectorized loads with exact
   per-element dequantization arithmetic (scalar fallback for Q5/qmicro shapes). The tile is
   shared across the four 16-row wave groups instead of being re-decoded per 16-row chunk.
   Activation rows are staged into LDS as well, using vector bit-extract (`half16`) loads for BF16
   instead of scalar per-element conversion.
2. **Unroll-1 compute loop.** The inner compute K-tile loop is marked `#pragma unroll 1`,
   deliberately preventing full unrolling of the register arrays. This cuts gate+up VGPR use from
   187 to 93 and raises occupancy without changing the arithmetic per element. The initial stage
   is performed before the loop with the same two barriers per step.
3. **Dead wave-group skip.** Each wave pair owns a 16-row group (`wave_row_group = wave >> 1`).
   When `wave_row_group * 16 >= valid_rows`, that wave group skips its WMMA work entirely and
   padded rows are zeroed. This is the same live-row-group guard as Loom's `wave_live` and matches
   how many selected experts have fewer than 64 routed rows.
4. **Next-K prefetch and bit-extract staging.** Raw activations and Q4 chunk weights for the next
   K step are prefetched into registers while the current step computes, hiding load latency.
   BF16 activation staging uses vector bit extraction rather than scalar unpacking.

Reusable ideas: widen the quantized MoE prefill tile to 64 rows and decode/stage weights once
into LDS; use an unroll-1 compute loop when register pressure limits occupancy; skip dead 16-row
wave groups based on the live row count; prefetch next-K raw activations and weights in registers;
stage BF16 activations via bit extraction; keep exact per-element dequant arithmetic and
bit-exact fallbacks. This complements [fused-dequant-tiled-prefill-gemm](<../gemm-gemv/fused-dequant-tiled-prefill-gemm.md>) (generic slab) and
[decode-once-rs-wgmma-expert-weights](<./decode-once-rs-wgmma-expert-weights.md>) (CDNA/RS WGMMA weight reuse).

## Why it fits the hardware and the model

On gfx1151 (wave32, 16x16x16 WMMA), a 64-row tile is four 16-row wave groups sharing one LDS
weight slab. Selected-MoE prefill is dequantization, instruction, and LDS bound; widening the tile
amortizes weight decode across more rows, while the unroll-1 loop reduces VGPR pressure and
raises occupancy without changing per-element arithmetic. Many routed experts receive fewer than
64 tokens, so the tail 16-row groups are dead; skipping them removes WMMA work and padding cost.
The next-K prefetch hides load latency, and vectorized T16 staging plus BF16 bit extraction cuts
staging instructions.

Qwen3.5-35B-A3B (Ornith Q4_K_M) has 256 experts, K2048, gate/up N512 plus down, and 1024-row
prefill chunks, so the 64-row tile and live-row guard match the distribution of routed rows.
The production requirement is bit-exactness to the compact baseline, which the new owners preserve
across Q4/Q5/Q5-qmicro/Q6 and partial/empty experts. The NemoChonk sorted MXFP4 64-row chunk is a
sibling instance: it decodes expert weights once per 64-row chunk into LDS, uses four 16-row row
groups with eight accumulators per lane, skips dead row groups, zeroes padded rows, stages
activations with `uint4` loads, and produced bitwise-identical logits.

## Results

Warm 4K Ornith Q4_K_M production trace on gfx1151 (1024-row chunks, steady third-call wall, 160
gateup/down calls, measured 2026-12-19):

| Stage / wall | pair32 | tile64 (first) | tile64 + row-skip/prefetch |
|---|---:|---:|---:|
| gate+up | 613.2 ms | 599.5 ms | 469.6 ms |
| down | 475.0 ms | 358.7 ms | 283.9 ms |
| Steady wall | 3227.7 ms | 2968.4 ms (-8.0% vs pair32) | 2773.2 ms (-6.6% vs tile64 first) |

The row-skip/prefetch follow-up cut gate+up by 21.7% and down by 20.9% on the same trace, with
identical generated token IDs. The VGPR cut (gate+up 187 -> 93) is part of the tile64 owner.
Tile64 is the gfx1151 auto mode; gfx1100 keeps `shared_x`/pair32/baseline rollbacks. 387 tests
passed, and the owners are bit-exact to the compact baseline.

NemoChonk sorted MXFP4 64-row chunk sibling on gfx1151 (measured 2026-12-19):

| Prompt tokens | Baseline | 64-row chunk | Speedup | Logits |
|---:|---:|---:|---:|---|
| 512 | 636.7 ms (804.1 tok/s) | 466.9 ms (1096.6 tok/s) | +36.4% | Bitwise identical |
| 1024 | 1129.7 ms (906.4 tok/s) | 769.0 ms (1331.7 tok/s) | +46.9% | Bitwise identical |
| 4096 | 4721.5 ms (867.5 tok/s) | 3214.8 ms (1274.1 tok/s) | +46.9% | Bitwise identical |

NemoChonk AR was 0.8834 -> 0.8806 s (27.25 tok/s), MTP depths were unchanged within noise, and
24-token AR/MTP generated IDs matched the baseline. The exact scalar sorted path keeps 16-row
chunks for MTP verification.

## Tradeoffs and pitfalls

- **Bit-exactness is the contract.** The VGPR cut, row-skip, prefetch, and staging changes must
  preserve the compact baseline's per-element arithmetic. Verify parity across Q4/Q5/Q5-qmicro/Q6
  and partial/empty experts, including 48/64-column outputs.
- **Skipping groups is only safe with padded-row zeroing.** The `wave_row_group * 16 < valid_rows`
  guard must leave padded rows zeroed and mask output writes; a wrong `valid_rows` or tile map can
  skip live rows or publish padding.
- **Unroll 1 trades ILP for occupancy.** Full unrolling can win on kernels with spare registers;
  here it blew gate+up VGPRs (187 vs 93). Re-tune per kernel and measure the real trace.
- **64-row tiles need scheduler and scratch support.** The gfx1151 tile map, fused gate/up output
  selection, skipped standalone SiLU, and static WMMA scratch row pad (enlarged to 64) must agree
  with the kernel; other modes remain explicit rollbacks.
- **Measure on the production trace.** The gains are from warm 4K traces with 1024-row chunks;
  remaining gap to the comparator is mostly activation staging (activation re-reads across eight
  output-column blocks), LDS store/barrier overhead, and the scalar T16 row-major dequant path.
  Do not generalize to decode or other quant shapes without measurement.
- **Keep the exact sibling path.** NemoChonk's exact scalar sorted path retains 16-row chunks for
  MTP verification while production prefill uses 64-row chunks; do not force one chunk size on
  both paths.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine>), [Citation 2](<https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kernels/hip_gfx1100/quant/gguf_q4_k_t16_selected_prefill.hip>), [Citation 3](<https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kernels/hip_gfx1100/quant/gguf_k_t16_selected_prefill.hip>), [Citation 4](<https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kernels/hip_gfx1151/nemochonk.hip>), [Citation 5](<https://github.com/shisa-ai/hipEngine/blob/main/docs/KERNELS.md>)

## Related techniques

- [Tiled prefill GEMM that decodes quantized weights into shared-memory tiles](<../gemm-gemv/fused-dequant-tiled-prefill-gemm.md>)
- [Decode-once register-sourced wgmma for expert weights](<./decode-once-rs-wgmma-expert-weights.md>)
- [Per-expert token-tile width selection in grouped MoE](<./per-expert-token-tile-selection.md>)
- [Taller weight tiles / multi-tile waves to amortize activation reads in grouped expert GEMM](<../gemm-gemv/taller-tiles-amortize-activation-reads.md>)
- [Route tail skip for missed low-rank experts](<./route-tail-skip-missed-experts.md>)
- [Register caps and smaller per-warp work to raise occupancy class](<../low-level-gpu/launch-bounds-register-cap-occupancy.md>)
- [waves_per_eu is a VGPR ceiling: when a wave-count declaration buys occupancy and when it buys spill](<../low-level-gpu/waves-per-eu-vgpr-ceiling-gfx906.md>)
- [Force loop unrolling so per-step arrays stay in registers (Rust/LLVM GPU kernels)](<../low-level-gpu/force-unroll-keep-arrays-in-registers.md>)
- [Hand-unroll strided vocabulary loops by 4 with batched loads in inline-PTX kernels](<../low-level-gpu/unrolled-strided-vocab-loops-batched-loads.md>)

<!-- END GENERATED REFERENCES -->
