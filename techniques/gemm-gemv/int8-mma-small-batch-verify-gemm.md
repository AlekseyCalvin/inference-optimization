---
id: int8-mma-small-batch-verify-gemm
name: INT8 mma.sync tensor-core kernels for 2-8 token verify/short batches
category: gemm-gemv
secondary_categories:
  - moe
  - speculative
  - quant-weights
  - low-level-gpu
summary: When 2-8 tokens share a matrix or an expert (speculative verify, MTP drafts, short prefill
  groups), decode each quantized weight once into an int8 tile and run mma.sync m16n8k32 with the
  tokens as the 8 MMA columns and int8 activations, so weight decode and weight reads stop growing
  with the token count; dsx repacks GGUF experts at upload into fragment layouts for this, q4x uses
  it for Q8 dense projections, and Strata does the same on Intel XMX DPAS.
hardware:
  - RTX 3090 (sm_86)
  - RTX 5090 (sm_120)
  - Intel Arc Pro B70 (Battlemage, Xe2)
hardware_features:
  - mma.sync m16n8k32 s8 INT8 tensor cores
  - mma.sync m16n8k16
  - cp.async.cg
  - ldmatrix
  - XMX DPAS s8 8x16x32 (ESIMD)
model_features:
  - MoE top-6 of 384 experts (DeepSeek-V4.1)
  - MoE experts at mixed low-bit tiers (Q2_0, PTQ1_0 ternary, Q3_K, Q8_0)
  - Q8_0 dense projections
  - speculative verify widths 2-8
models:
  - DeepSeek-V4.1-Flash-1017
  - Qwen4-35B-A3B
  - Qwen3.8-Flash-Next
  - Nanbeige4.3-3B
bottleneck: memory bandwidth
related:
  - multi-token-gemv-weight-reuse
  - swap-ab-mma-sync-tiny-token-tiles
  - interleaved-small-batch-mmvq-per-arch-tables
  - dp4a-int8-expert-kernels
  - q8-0-planar-dp4a-gemv
  - unique-expert-dedup-token-grouping
  - verify-pass-expert-gemv-tuning
  - cuda-graphs-per-verify-width
  - fused-dequant-tiled-prefill-gemm
  - int8-imma-q8-0-prefill-gemm
  - mmq-int8-tensor-core-gguf-gemm
  - cp-async-cg-ldmatrix-small-m-gemv
  - token-count-kernel-dispatch
projects:
  - project: dsx
    status: default
    date: 2026-10-17
    result: "RTX 5090, 6 resident experts gate+up+down per layer: Q2_0 136 -> 49 us (T=1), 842 -> 51 us
      (T=6); PTQ1_0 489 -> 42, 2892 -> 46; Q3_K 316 -> 69, 1812 -> 72; 1.0-1.3 TB/s (60-75% of
      peak), up from 100-170 GB/s"
  - project: q4x
    status: default
    date: 2026-12-04
    result: Folded into the 8-token verify step 14.95 -> 12.4 ms (v0.1.2 -> v0.1.3, 2x RTX 3090);
      trellis MoE T8 kernel (6231236) GPU0 gate_up 54.0 -> 37.8 us, down 31.0 -> 22.3 us. Small-row
      and huge-vocab Q8 matrices later moved back to coalesced dp4a (MMA t8 reached only 345-375
      GB/s there)
  - project: nbx
    status: default
    date: 2026-12-10
    result: "NVIDIA GeForce RTX 3090 (230 W cap, CUDA 13.5, Nanbeige4.3-3B, 707 rows vs FP32): small-M INT8 GEMM v2 (piece-major [piece][lane][16B] tile-units, TF32 hi/lo MMA for K-quant mins/Q6_K offsets, quantized-activation chunk sums d*sum(q_i), 2-instr Q4_0 nibble sign-ext) cut Q4_K loop instructions 2.1x (605 -> 283 per 16x256 tile-unit), layer-3 M=8 254 -> 149 us, plain decode Q4_K_M 91.4 -> 138.1 tok/s (p=512) / 116.7 (p=4096), Q6_K 105.2 tok/s, Q8_0 91.3 tok/s, max rel error <= 7.93e-7. Negative results on same kernel: deterministic split-K, atomic split-K, prefetch.global.L1, cp.async smem Q4_K staging, and 4-tile SwiGLU all regressed"
  - project: other:strata
    status: default
    date: unknown
    result: "Intel B70: replaces a dequant-to-FP16 + oneMKL chain of ~38 us per expert (23% of a 4K
      prompt), reading 2.1 MB per expert instead of 9.8 MB written and read back; KL vs FP16 path
      mean 0.0002 nats. CUDA: Strata reports ~3,000 tok/s 4K prefill on one 3090 (UD-IQ4_XS)"
lineage:
  origin: dsx's fast VRAM expert kernels and q4x's t8 kernels are original to the project's projects
    (dsx's record credits reuse of pocket-engine's int8 quant kernels). Strata's fused INT8 expert
    kernels (CUDA and Intel DPAS) are Niko1221's and contributors'. q4x's trellis T8 decode pipeline
    follows sfumato-ai's seppia persistent cp.async MoE kernels.
  credit:
    - dsx sessions (project contributors, expert-kernels worktree sub-agent)
    - q4x agents
    - Niko1221 and Strata contributors
    - sfumato-ai (seppia)
    - pocket-engine
  confidence: high
  source_urls:
    - https://github.com/Niko1221/Strata
    - https://github.com/sfumato-ai/seppia.git
---

## What it does

Speculative verify passes, MTP draft steps and short prefill groups put 2-8 tokens through the same matrix. A
decode GEMV built for one token (dp4a over int8 activations) handles T tokens either by looping, which reads and
decodes each weight T times, or by keeping T accumulators per thread, which runs out of registers and ALU at T = 8.
Low-bit formats make this worse because their decode is many integer ops per weight.

The int8 tensor-core version makes the tokens the N dimension of `mma.sync m16n8k32`: a warp owns 16 weight rows,
the 8 MMA columns are the (up to) 8 tokens, and K advances 32 at a time. Each weight is decoded once into an int8 A
fragment and multiplied with all tokens in one instruction. Decode cost and weight bytes read no longer grow with
T, so T = 6 costs about the same as T = 1.

## How it works

**dsx (`expert_fast.cuh`, [revision omitted]).** Routed experts in VRAM are repacked on the GPU at upload into layouts built
around the int8 mma fragment, at the same bytes per weight as the GGUF source:

- Q2_0 (2.25 bpw) as bit-planes; PTQ1_0 ternary (1.75 bpw) re-encoded base-3 per lane with a SWAR trit decode;
  Q3_K (3.44 bpw) as low-2-bit plane plus an inverted high plane, signed 3-bit via `nh * 0xfc`, one k16 MMA per
  sub-block; Q8_0 (8.5 bpw).
- Each call runs four launches per layer: quantize x to int8 (per-256 scale, per-64 sums) and build the call's
  plan, the list of distinct resident experts with each token's pick, so an expert picked by several tokens is read
  once; gate + up; quantize h; down. `moe_down_fast` adds per-entry partials in entry order by the last block.
- Per-group scales apply in the epilogue. For Hadamard-rotated layers, `quant_act` does the 128-wide FWHT in shared
  memory before quantizing.
- `DS41_OLD_MOE=1` keeps the old GGUF-block kernels (`moe_gu`, `moe_down`) for A/B.

**q4x (`gemv.cuh` t8 kernels, [revision omitted]).** Dense Q8 projections at T = 2-8 load Q8 weight rows with `cp.async` into
shared memory (`s_w[4][2][16][80]`, rows padded to 80 bytes), `ldmatrix` them, and multiply against an 8-row Q8
activation tile (tokens padded to 8), applying the per-32 weight and activation scales in FP32 after each k32 MMA.

**nbx (`kernels/qgemm.cuh` v2, 2026-12-10).** Under a 230 W RTX 3090 power cap where SM clocks throttle to ~1,005–1,095 MHz while HBM stays at 9,501 MHz (`889.5 GB/s`), instructions per weight byte become the binding ceiling. `nbx` repacks native GGUF weights (`Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, `Q4_0`) on load into `16 × 256` piece-major tile-units (`[piece][lane][16 B]` for contiguous 512 B warp `__ldg(uint4*)` loads), stages activations (`M <= 8`) straight into MMA B-fragment layout with a 448-float side block (`xd, xs, xs16`), replaces per-chunk K-quant min / Q6_K offset FMAs with one exact `mma.sync.aligned.m16n8k8.f32.tf32.tf32.f32` hi/lo pair per tile-unit, uses a 2-instruction `Q4_0` nibble sign-extension (`a = u | ((u & 0x08080808u) * 0x1Eu)`), and computes chunk sums from the *quantized* activations `d * sum(q_i)` rather than exact FP32 `sum(x_i)` (preventing activation rounding error from amplifying through biased unsigned Q6_K codes `0..63` and K-quant mins). This cut Q4_K instructions **2.1× (`605 → 283` per tile-unit)**, sped up layer-3 `M=8` `254 → 149 µs`, and lifted plain Q4_K_M decode from `91.4` (BF16-MMA) to **`138.1 tok/s`** (`<= 7.93e-7` max rel error vs FP32 reference). Five follow-ups on the same kernel were measured and rejected: deterministic split-K (`30.9 → 34.5 µs` qkv, `51.7 → 74.7 µs` gate_up), atomic split-K (`10.21 → 10.26 ms/step`, broke determinism), `prefetch.global.L1` (`42.8 → 47.1–48.7 µs` down), `cp.async` smem Q4_K staging (`148.4 → 165.3 µs`), and 4-tile SwiGLU (`140.3 → 131.8 tok/s`).
There are dual and triple variants for matrices sharing an input, a shared-expert gate_up + SwiGLU kernel moved from
2 warps to 4/8-warp `cp.async.cg` INT8 MMA, and a draft-head GEMM fused with a per-CTA exact top-16 per token
(`gemv_q8r_mma_topk16_t8`), which removed a 2.24 MB logits write and read plus a ~38 us sampler kernel. For the EXL3
trellis experts (FP16 `mma.sync.m16n8k16`, not int8), `moe_trellis_inner_mma_mul1_t8` (6231236) pipelines weight tiles
through a 3-stage `cp.async.cg` ring with contiguous 320-384 B bursts per pair of N tiles and reuses each activation
load across two N tiles. Before it, `moe_trellis_inner_mma_mul1` was the top kernel at 2.22 ms per GPU per step
against ~1.2 ms of pure weight bandwidth; after it GPU0 and GPU1 MoE time balanced within 1.8% (the decode PCIe
exchange stayed BF16 by default, `Q4X_XCH_Q8=1` opt-in). The shared gate_up + SwiGLU kernel had been an nsys top-3
target at 0.84 ms per step before the INT8 MMA rewrite.

**Strata (Intel Battlemage).** The same idea on XMX: one ESIMD hardware thread (sub-group 16, 256 GRF) owns 16
output rows of one expert over all of K and `MT x 8` activation rows (MT = 2, 4 or 8 from the group's mean 8-row
tiles per expert). Each K step of 32 decodes the 16 rows' 32 values once and issues one s8 DPAS 8x16x32 per row
tile. A work group of 8 threads covers 128 outputs and stages activation tiles through double-buffered local memory.
Activations use llama.cpp's q8_1 grid (per row and 32 of K, `d = amax / 127`); each 32-block's int32 dot is exact,
scaled by the weight and activation scales, and added to a float accumulator in ascending K. With
`STRATA_PREFILL_MMQ=auto`, the engine times both the int8 chain and the FP16 dequant + oneMKL chain on synthetic
experts at 16-256 mean rows per expert at the first layer of each format, interpolates the crossover, caches it
per device / driver / types / shape, and picks per group. Strata's CUDA prefill (`moe_fused_iq.cu`) does the same
with `mma.sync.m16n8k32`, a 4-stage `cp.async` activation pipeline, 2-stage L2 weight prefetch, and SwiGLU + int8
requantization fused in the epilogue; `tq_lut_i8.cuh` runs trellis weights through an int8 codebook LUT.

## Why it fits the hardware and the model

The tensor core does 8 tokens' worth of multiply-adds per weight in one instruction, so at T = 2-8 the kernel is
bounded by weight bytes, not by decode ALU or registers. That is what verify passes need: the weights dominate and
should be read once. Int8 tensor cores need sm_75+ (Volta has none), and the activation must be quantized to int8,
which costs at most 1.3-1.6% of output rms in dsx's measurement. Ternary and 2-bit formats benefit most, because
their per-weight decode is the most expensive to repeat (dsx PTQ1_0 at T = 6: 2892 -> 46 us).

It does not help on matrices where the MMA tile shape wastes bandwidth: q4x found the t8 MMA kernel reached only
345-375 GB/s on small-row matrices and the huge-vocab lm_head because of 16-byte half-sector loads, against
~800 GB/s for a fully coalesced int4 dp4a kernel.

## Results

| Project | Hardware | Condition | Before -> after |
|---|---|---|---|
| dsx | RTX 5090 | Q2_0, 6 experts gate+up+down, T = 1 / T = 6 | 136 -> 49 us / 842 -> 51 us |
| dsx | RTX 5090 | PTQ1_0, T = 1 / T = 6 | 489 -> 42 us / 2892 -> 46 us |
| dsx | RTX 5090 | Q3_K, T = 1 / T = 6 | 316 -> 69 us / 1812 -> 72 us |
| dsx | RTX 5090 | effective bandwidth | 100-170 GB/s -> 1.0-1.3 TB/s (60-75% of peak) |
| q4x | 2x RTX 3090 | 8-token verify step, all wins of v0.1.3 together | 14.95 -> 12.4 ms |
| q4x | RTX 3090 GPU0 | trellis MoE T8, gate_up / down | 54.0 -> 37.8 us / 31.0 -> 22.3 us; step 14.95 -> 12.39-12.45 ms, live code_python 296 tok/s |
| q4x | RTX 3090 | lm_head and out_proj / o_proj / shared_expert under t8 MMA | 1.35 ms + 2.50 ms per verify step at 345-375 GB/s; rerouted to dp4a t8 |
| Strata | Arc Pro B70 | per expert, IQ3_S pack, 4K prompt | dequant chain ~38 us (25.6 dequant + ~12 GEMM/SwiGLU) replaced; 2.1 MB read vs 9.8 MB written and read |
| Strata | 1x RTX 3090 / RTX 5090 | 4K prefill, UD-IQ4_XS (Strata's own report) | ~3,000 tok/s / 7,136 tok/s |

dsx's T = 6 test picks the same experts for every token, so it is the best case for weight sharing; real verify
batches pick partly different experts, and the per-call expert plan handles that by reading each distinct expert
once.

## Tradeoffs and pitfalls

- dsx: upload copies from pageable memory on the NULL stream were not ordered with the engine's stream, so a kernel
  could read stale buffer tails. `Gpu::upload` now copies in stream order.
- dsx: the repack happens at load time, and CPU and GPU int8 activation rounding differ slightly, so CPU-tier and
  GPU-tier experts are not bit-identical.
- dsx: tests compare the kernels exactly against an int8-x reference (~1.3e-2 max, 4e-3 rms against f32) and the
  MoE kernels exactly against a CPU emulation (~1e-2 rms against the old moe_gu / moe_down).
- q4x: choose MMA or dp4a per matrix shape. Small-row matrices and the lm_head lost to coalesced dp4a and were
  routed to `gemv_q8r_dp4a_t8` and `shared_gu_swiglu_q8_t8`.
- Strata Intel: MT 12 or two output tiles per thread spilled 3-15 KB and ran 2-5x slower. IQ2_S gate/up keeps the
  plain kernel because copying its 8 KB codebook per work group costs more than the gathers save (35 vs 16 us).
  Unaligned 110-byte IQ3_S rows are read as dwords with funnel shifts; the first version read up to 3 bytes past the
  end of an allocation and faulted the GPU.
- Strata Intel, oneAPI 2026.1 ESIMD bugs: a dynamic index into a kernel-argument array returned garbage (GPU page
  faults); `t % n` and `t / n` with run-time `n` gave `t % n == t`, so the kernels use 2-D grids.
- Volta (sm_70) has no int8 tensor cores; this path needs sm_75+.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Niko1221/Strata](<https://github.com/Niko1221/Strata>)
- [sfumato-ai/seppia](<https://github.com/sfumato-ai/seppia.git>)

## Related techniques

- [Multi-token GEMV that reads each weight once for all verify tokens](<./multi-token-gemv-weight-reuse.md>)
- [Swap-AB mma.sync tiles for tiny token counts (weights on M, tokens on N=8)](<./swap-ab-mma-sync-tiny-token-tiles.md>)
- [Interleaved q8_1 small-batch matvec with per-architecture rows-per-warp tables](<./interleaved-small-batch-mmvq-per-arch-tables.md>)
- [dp4a INT8 expert GEMV kernels with staged q8 activations](<../moe/dp4a-int8-expert-kernels.md>)
- [Planar repacked Q8_0 decode GEMV with int8 activations and dp4a](<./q8-0-planar-dp4a-gemv.md>)
- [Unique-expert dedup: group tokens by expert, load each expert once](<../moe/unique-expert-dedup-token-grouping.md>)
- [Multi-position expert GEMV prologue and occupancy tuning](<../moe/verify-pass-expert-gemv-tuning.md>)
- [CUDA graphs per speculative verify width (dual-GPU decode + verify)](<../launch-fusion/cuda-graphs-per-verify-width.md>)
- [Tiled prefill GEMM that decodes quantized weights into shared-memory tiles](<./fused-dequant-tiled-prefill-gemm.md>)
- [INT8 IMMA prefill GEMM directly on Q8_0 weights with magic-number accumulator seed](<./int8-imma-q8-0-prefill-gemm.md>)
- [llama.cpp-MMQ-style W4A8 int8 tensor-core GEMM for GGUF batches](<./mmq-int8-tensor-core-gguf-gemm.md>)
- [cp.async.cg 16-byte double-buffered staging with ldmatrix for small-M tensor-core GEMV](<./cp-async-cg-ldmatrix-small-m-gemv.md>)
- [Row-count-based kernel dispatch for quantized matmuls (GEMV / decode-in-MMA / dequant+cuBLAS)](<./token-count-kernel-dispatch.md>)

<!-- END GENERATED REFERENCES -->
