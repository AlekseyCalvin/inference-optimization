---
id: metal4-nax-int8-convrot-dit-gemm-and-lowrank-h64
name: Apple10 NAX INT8xINT8->INT32 DiT GEMMs with fused ConvRot-256, coalesced gated-residual epilogues, and absorbed-H64 low-rank quantization
category: gemm-gemv
secondary_categories:
  - quant-weights
  - launch-fusion
  - low-level-gpu
summary: "On Apple M5 Ultra Metal 4.1 Neural Accelerators (NAX), int8xint8->int32 matmul2d peaks at ~250 TOPS (~2x BF16/FP8 ~125-129 TFLOPS, faster than 4-bit). Combining 128x64 4-SG threadgroup-scope tiles with row-tile swizzling and K-step barriers (224-239 TOPS isolated, 201-217 TOPS power-limited), coalesced TG-staged gated-residual / 4-class ref2va epilogues, and absorbed 64x64 Hadamard low-rank INT8 factorization (down' = R @ down @ H256, up' = up @ R) accelerated MiniMax H3 31B DiT steps from 17.4 -> 5.19 s/step and HyperFlow H3 Flash 14B from 4.63 -> 4.10 s/step (56.68 dB PSNR)."
hardware:
  - Apple M5 Ultra
hardware_features:
  - Apple10 Neural Accelerators (NAX)
  - Metal 4.1 matmul2d int8xint8->int32
  - threadgroup-scope cooperative matmul2d (4 simdgroups)
  - 2D row-tile SLC swizzling
model_features:
  - ConvRot 256-wide Hadamard INT8 DiT weights (MiniMax H3 31B)
  - pruned low-rank DiT blocks (HyperFlow H3 Flash 14B, 19 low-rank blocks)
  - multi-class AdaLN gated residuals (video, audio, text, reference tokens)
  - runtime LoRA adapters on low-rank projections
models:
  - MiniMax-H3-31B
  - HyperFlow-H3-Flash-14B
bottleneck: compute
projects:
  - project: h3rs
    status: default
    date: 2026-12-15
    result: "Apple M5 Ultra (80-core GPU, Metal 4.1, 896x672 124f 0.6 MP, 22,177 tokens): BF16 dense 17.4 -> W8A8 INT8 dense 11.8 s/step; 128x64 4-SG TG-scope int8 GEMM (BK=256, 2-3 row-tile swizzle, K-barrier for K=7168) lifted qkv 209 -> 237 TOPS, fc1 208 -> 239 TOPS, out 207 -> 224 TOPS (sustained 6s power-limited 183 -> 208 TOPS, steady step 6.0 -> 5.87 s); bit-exact token-major attn + gated-residual epilogue 5.85 -> 5.74 s; TG-staged coalesced bfloat2 gate epilogue + cached scales + TG-scope fc2 (swz=6, bar=1) lifted fc1+SwiGLU 216 -> 219.1 T/s, fc2+gate 201.5 -> 204.1 T/s, steady step 5.23 -> 5.19 s; HyperFlow H3 Flash 14B absorbed-H64 INT8 low-rank GEMMs + RMS-balanced LoRA concatenation cut steady step 4.63 -> 4.10 s (-0.53 s/step, 6-step denoise 29.5 -> 26.4 s, prompt-to-mp4 38.2 -> 35.1 s, peak mem 57.2 -> 55.3 GB, 56.68 dB PSNR vs BF16 low-rank); fused 4-class gemm_i8_gate_idx eliminated separate ref2va residual passes (~280 GB/step DRAM saved at 134K tokens)"
lineage:
  origin: "Combines Apple M5 Metal 4.1 matmul2d INT8 roofline profiling and 128x64 4-SG threadgroup-scope tiling (corroborating Anemll's fp8-mlp-metal41-bench tile sweep and arXiv:2611.00486) with fused ConvRot-256 quantization, coalesced gated-residual epilogues, and absorbed-H64 INT8 low-rank factorization developed in h3rs on top of MLX/mlx-c."
  credit:
    - Anemll (fp8-mlp-metal41-bench M5 128x64 tile autotune)
    - MLX contributors
    - antirez (h3.c Metal M5 DiT epilogue fusion patterns)
    - h3rs contributors
  source_urls:
    - https://github.com/Anemll/fp8-mlp-metal41-bench
    - https://github.com/ml-explore/mlx
    - https://github.com/antirez/h3.c
    - https://arxiv.org/abs/2611.00486
  confidence: high
related:
  - metal4-nax-cooperative-matmul2d-prefill
  - metal4-nax-single-cb-bf16-vit-vision-encoder
  - fused-qkv-gemm-norm-rope-block-means-int8-q
  - metal4-msl-cooperative-tensor-compiler-pitfalls
  - hadamard-in-register-gemv-input
---

## What it does

Saturates Apple M5 Ultra's Neural Accelerators (`~224-239 TOPS` isolated, `~201-225 TOPS` sustained under thermal/power limits) for compute-bound large-M (`22K-134K` tokens) DiT video/audio diffusion GEMMs using native `int8xint8->int32` `matmul2d`, fuses ConvRot-256 quantization and coalesced AdaLN gated-residual epilogues (including 4-class `ref2va` token routing), and quantizes pruned low-rank DiT blocks to INT8 without runtime Hadamard overhead by algebraically absorbing a block-diagonal `64x64` Hadamard matrix into both low-rank factors at load time.

## How it works

1. **Apple10 NAX dtype roofline (`naxpeak`):**
   - Microbenchmarking `MetalPerformancePrimitives::matmul2d` on Apple M5 Ultra confirmed that `int8 x int8 -> int32` reaches **~250 TOPS peak** (~201–225 TOPS power-limited sustained across a full DiT step), roughly **2x** the throughput of BF16 or FP8 (~125–129 TFLOPS, where FP8 runs at 1x BF16).
   - Packed 4-bit (`int8 x int4`, `fp4`, `mxfp4`) executes slower than native `int8 x int8` in compute-bound large-M DiT regimes (`M = 22K..134K`), making W8A8 INT8 the optimal compute format on M5 Ultra.
2. **Threadgroup-scope `128x64` 4-SG tiles with SLC swizzling and K-step barriers:**
   - Four simdgroups cooperate on a `128x64` output tile with `BK = 256` (relaxed to `BK = 256/128/64` for low-rank bottleneck dimensions) and 2–6 row-tile swizzling (`swz = 2..3` for `qkv`/`fc1`, `swz = 4` for `out`, `swz = 6` for `fc2`).
   - Adding a threadgroup barrier per K-step on wide `K` (`K = 7168` and `fc2`) keeps the four simdgroups synchronized on shared-cache tiles, raising sustained 6-second power-limited throughput from `183` to `208 TOPS`.
3. **Coalesced TG-staged SwiGLU and multi-class gated-residual epilogues:**
   - Instead of writing raw GEMM outputs to DRAM and running separate `gate * y + resid` passes, `out` and `fc2` stage output tiles through threadgroup memory with cached `xs`/`ws`/`gsc` scales and coalesced `bfloat2` reads/writes of `resid` and `out`.
   - For `ref2va` workflows with four distinct token classes (video, audio, text, reference images), `gemm_i8_gate_idx` (`EPI_GATE_IDX_TG`) looks up the per-token class gate directly in the GEMM epilogue, avoiding separate `gate_residual_idx` passes that otherwise add ~280 GB/step of DRAM traffic at 134K tokens.
   - Rounding points match the unfused reference (`bf16(y) * gate[seg] + resid`), keeping latents bit-identical to `H3_NO_EPI_FUSE=1`.
4. **Absorbed-`H64` INT8 low-rank GEMMs (for HyperFlow H3 Flash):**
   - Low-rank DiT blocks factor `W = up @ down` through an intermediate bottleneck whose rank is a multiple of 64 (not 256). Quantizing `down` and `up` naively in BF16 leaves 19 blocks running at half NAX throughput, while applying a runtime rotation to `mid` adds extra launches.
   - At load time, absorb a block-diagonal 64-point orthonormal Hadamard matrix `R = blockdiag(H64)` into both factors:
     - `down' = R @ down @ H256` (per-row INT8 quantized)
     - `up' = up @ R` (per-row INT8 quantized)
   - Because `R^T R = I`, the bottleneck activation `mid = (x H256) @ down'^T` emerges **already H64-rotated**. Plain per-token quantization (`quant_rows_64` / `quant_rows_64_split3`) then feeds `up'` straight into INT8 NAX tensor cores with fused SwiGLU (`fc1`) and gated-residual (`out`, `fc2`) epilogues and zero runtime Hadamard cost.
   - **RMS-balanced LoRA concatenation:** When applying style/turbo LoRAs to low-rank projections without dense materialization, rescale concatenated LoRA factors so `rms(A') == rms(down)` while preserving `B' @ A' == B @ A` before H64-absorbed INT8 quantization, preventing dynamic-range mismatch across the concatenated rank.

## Why it fits the hardware and the model

Unlike batch-1 LLM token decode (which is memory-bandwidth-bound on M5 Ultra's 1.2 TB/s unified memory), video diffusion at 22K–134K tokens has massive arithmetic intensity: reading all 14 GB of HyperFlow Flash INT8 weights takes only ~12 ms at 1.2 TB/s, whereas matrix math requires ~3,650 TOPS/step at 134K tokens. Maximizing sustained INT8 NAX TOPS—and keeping low-rank projections and fused epilogues inside the INT8 NAX pipeline rather than falling back to BF16 or extra DRAM passes—directly determines wall-clock step time.

## Results

Measured on Apple M5 Ultra (80-core GPU, 512 GiB unified memory, Metal 4.1) in `h3rs` (5-second 124-frame clip with 32 kHz stereo audio, 0.6 MP `896x672` = 22,177 tokens; plus 15-second 1.23 MP `1280x960` = 134,232 tokens):

| Optimization / Milestone | Measured Throughput / Latency | Quality / Notes |
|---|---|---|
| Base 31B BF16 dense -> INT8 W8A8 dense | `17.4 -> 11.8 s/step` (`37.5 -> 27.7 s/step` at 1 MP) | 2x NAX arithmetic rate |
| `128x64` 4-SG TG-scope INT8 GEMM (`BK=256`, swizzle + K-barrier) | `qkv 209 -> 237`, `fc1 208 -> 239`, `out 207 -> 224` TOPS; sustained 6s `183 -> 208` TOPS; step `6.0 -> 5.87 s` | Bit-identical to per-SG kernel |
| Token-major attn out + gated-residual GEMM epilogue | Steady 0.6 MP step `5.85 -> 5.74 s` | Bit-identical to unfused |
| TG-staged coalesced `bfloat2` gate epilogue + cached scales + TG-scope `fc2` (`swz=6, bar=1`) | `fc1+SwiGLU 216 -> 219.1`, `fc2+gate 201.5 -> 204.1` T/s; steady step `5.23 -> 5.19 s` | Bit-exact |
| HyperFlow H3 Flash 14B: absorbed-`H64` INT8 low-rank GEMMs + fused QKV pre-stats | Steady step `4.63 -> 4.10 s` (`-0.53 s/step`), step 0 `6.34 -> 5.83 s`, 6-step denoise `29.5 -> 26.4 s`, prompt-to-mp4 `38.2 -> 35.1 s`, peak RAM `57.2 -> 55.3 GB` | Video latent rel L2 `0.0136`, TAEH3 PSNR `56.68 dB` vs BF16 low-rank |
| HyperFlow Flash + RMS-balanced LoRA concatenation (204 module deltas) | `+0.02 s/step` (`3.4 s` merge) | `0` non-finite values |

## Tradeoffs and pitfalls

- **Sustained thermal/power throttling gap:** Isolated cache-resident INT8 GEMMs hit `237-250 TOPS`, but full multi-second diffusion steps settle at `201-225 TOPS` due to M5 Ultra power limits. Always benchmark sustained multi-second runs, not only short microbenchmarks.
- **Keep `BK` alignment flexible for low-rank bottlenecks:** Requiring `K % 256 == 0` forces low-rank bottleneck dimensions (multiples of 64) off the fast TG-scope path; relaxing `BK` to `256/128/64` recovers full NAX utilization.
- **Balance LoRA factor norms before low-rank INT8 quantization:** Concatenating unscaled LoRA `(A, B)` factors onto `down`/`up` can blow up per-row quantization error if `rms(A) != rms(down)`; rescaling `A'` and `B'` inversely preserves `B @ A` exactly while matching quantization dynamic range.
- **Unfused `ref2va` gated residuals hurt most at long sequences:** Skipping `gemm_i8_gate_idx` in `forward_refs_step` was minor at 22K tokens but cost ~280 GB/step of DRAM traffic at 134K tokens.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Anemll/fp8-mlp-metal41-bench](<https://github.com/Anemll/fp8-mlp-metal41-bench>)
- [ml-explore/mlx](<https://github.com/ml-explore/mlx>)
- [antirez/h3.c](<https://github.com/antirez/h3.c>)
- [Integer-Exact Microscaling: Accurate 4-Bit Weight Formats for INT8 Matrix Units](<https://arxiv.org/abs/2611.00486>)

## Related techniques

- [Metal 4.1 NAX matmul2d cooperative-tensor prefill GEMMs, grouped MoE, and CSA2 attention on Apple M5 Ultra](<./metal4-nax-cooperative-matmul2d-prefill.md>)
- [Single-CB Metal 4.1 NAX 50-layer BF16 ViT vision encoder with 128x128 dynamic_extent GEMMs and single-call head_dim=96 FlashAttention](<../model-specific/metal4-nax-single-cb-bf16-vit-vision-encoder.md>)
- [Single-pass 64x128 QKV INT8 GEMM fusing Q/K RMSNorm, RoPE, Sol block means, INT8 Q quantization, and V min/max](<../launch-fusion/fused-qkv-gemm-norm-rope-block-means-int8-q.md>)
- [Metal 4.1 MSL cooperative_tensor / matmul2d compiler & fast-math pitfalls on Apple10](<../low-level-gpu/metal4-msl-cooperative-tensor-compiler-pitfalls.md>)
- [In-register had128 Walsh-Hadamard fused with FP32-to-FP16 cast for rotated-basis GEMV](<./hadamard-in-register-gemv-input.md>)

<!-- END GENERATED REFERENCES -->
