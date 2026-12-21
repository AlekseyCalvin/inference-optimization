---
id: metal4-nax-mean-centered-uint8-pv8u-sparse-attention
name: Mean-centered uint8xuint8 P*V (PV8U) block-sparse NAX attention with exact row-sum cancellation
category: attention-kernels
secondary_categories:
  - low-level-gpu
  - numerics
summary: "On Apple M5 Ultra Metal 4.1 NAX, naive signed int8 P*V holding the O accumulator in int32 across key tiles regressed vs BF16 (29.7-31.1 ms vs 27.4 ms) due to 128-int32-register pressure and had 5x worse accuracy (3.0e-2 vs 5.8e-3). Removing Otile from the inner exact-block loop (64 int32 regs instead of 128) and quantizing P to unsigned uint8 (0..255) and mean-centered V + 128 to uint8 with exact integer row-sum cancellation (PV8U) jumped flash attention throughput from 96.8 to 131.6 T/s (-0.30 s/step steady, -0.86 s on Step 0 Sol-tail, 59.18 dB PSNR)."
hardware:
  - Apple M5 Ultra
hardware_features:
  - Apple10 Neural Accelerators (NAX)
  - Metal 4.1 matmul2d uint8xuint8->int32 and int8xint8->int32
model_features:
  - block-sparse bidirectional DiT attention (Sol and Spark tails, 64-token blocks, head_dim=128)
  - Sage-style per-token INT8 Q and smoothed INT8 K
models:
  - MiniMax-H3-31B
  - HyperFlow-H3-Flash-14B
bottleneck: compute
projects:
  - project: h3rs
    status: default
    date: 2026-12-15
    result: "Apple M5 Ultra (0.6 MP 896x672, 124f, 22,177 tokens): PV8U mean-centered uint8xuint8 P*V lifted sparse flash kernel 1.195 s (96.8 T/s) -> 0.883 s (131.1-131.6 T/s), dense block 0 0.120 -> 0.087 s, steady 31B step 5.53 -> 5.23 s (-0.30 s/step; 37.44 dB PSNR, rel L2 0.0015); extending PV8U to Sol-tail Step 0 cut Step 0 7.86 -> 7.00 s (-0.86 s), 8-step denoise 44.8 -> 43.8 s (59.18 dB TAEH3 PSNR, rel L2 0.0036)"
  - project: h3rs
    status: rejected
    date: 2026-12-14
    result: "NEGATIVE RESULT (signed int8 P*V): mode 1 (dequant int8 P*V into float O every 32-key tile) ran 31.1 ms vs 27.4 ms BF16; mode 2 (holding O in int32 across key tiles with V register prefetch) ran 29.7 ms vs 27.4 ms BF16 due to 128-int32-register pressure and suffered 5x higher relative error (3.0e-2 vs 5.8e-3)"
lineage:
  origin: "Evaluated SageAttention-style 8-bit P*V (arXiv:2410.02367) and uint8 P*V with mean-centered V on Apple10 Metal 4.1 NAX in h3rs, diagnosing the signed-int8 register-pressure failure via an attention inner-loop stage ladder microbenchmark (attnpeak) and fixing it with 64-reg uint8xuint8 PV8U."
  credit:
    - Zhang et al. (SageAttention)
    - h3rs contributors
  source_urls:
    - https://arxiv.org/abs/2410.02367
    - https://github.com/ml-explore/mlx
  confidence: high
related:
  - int8-qk-sageattention-prefill
  - metal4-nax-zero-smem-kv-lazy-rescale-flash-attention
  - fused-qkv-gemm-norm-rope-block-means-int8-q
  - fused-streaming-sol-route-tail-and-linear-long-seq-sparse-scaling
  - metal4-msl-cooperative-tensor-compiler-pitfalls
---

## What it does

Doubles the arithmetic rate of the `P·V` stage inside Apple10 Metal 4.1 NAX FlashAttention (moving from BF16 `P·V` to native `uint8 x uint8 -> int32` `matmul2d`) while avoiding both the register-spill slowdown and 5x accuracy loss of naive signed-`int8` `P·V`. It achieves this by (1) dropping `Otile` from the exact-block inner loop to halve int32 accumulator register pressure (`128 -> 64` regs), (2) quantizing non-negative softmax probabilities `P` to full-range `uint8` (`0..255`, gaining an extra precision bit over signed `0..127`), and (3) quantizing mean-centered `V` to `uint8` (`V_u8 = round((V - v_mean) / v_scale) + 128`) with exact integer row-sum cancellation.

## How it works

1. **Why naive signed `int8` `P·V` failed on Apple10 NAX (`attnpeak` diagnosis):**
   - **Mode 1** (signed `int8 P·V` dequantized into FP32 `O` every 32-key tile) spent too much time in per-tile `int32 -> float` conversion and rescaling, running **31.1 ms vs 27.4 ms BF16**.
   - **Mode 2** (holding `O` in `int32` across key tiles with `V` prefetched in registers) held 128 `int32` registers live alongside the `QK^T` and softmax state, spilling registers (**29.7 ms vs 27.4 ms BF16**), while signed `int8` wasted the negative half of `P`'s 8-bit range and forced coarse quantization of `O`, increasing relative error **5x** (`3.0e-2` vs `5.8e-3`).
2. **Mean-centered `uint8 x uint8` `PV8U` math:**
   - Softmax weights `P_ij = exp(S_ij - m_i) in [0, 1]` are strictly non-negative, so `P_u8 = round(255 * P_ij)` uses all 256 levels instead of 128.
   - Each `V` block has its per-channel mean `v_mean` subtracted (already computed for Sol/Spark routing) and is quantized using block `vmin`/`vmax` (pre-emitted in the fused QKV epilogue so no extra `V` scan is needed): `V_u8 = clamp(round((V - v_mean) / v_scale) + 128, 0, 255)`.
   - The `uint8 x uint8 -> int32` NAX tile computes `sum_j P_u8[i, j] * V_u8[j, d]`. Because `+128` is a constant offset on `V_u8`, subtracting `128 * row_sum(P_u8[i, :])` cancels the zero-point bias **exactly in integer arithmetic**, and adding `row_sum(P) * v_mean` restores the true mean in FP32 without accuracy loss.
3. **Halving register pressure (`128 -> 64` int32 regs):**
   - Removing `Otile` from the exact-block inner loop and structuring accumulation around 64 `int32` registers eliminates the register spills that defeated Mode 2.
4. **Unified support for both Spark tail and Sol-tail Step 0 (`kernel_q_sol_sd_pv8u`):**
   - For Step 0 (which runs Sol pooled tail at ~50% density), the same `PV8U` kernel merges the precomputed block-level Sol tail `(tail_m, tail_s, tail_o)` into `(max_score, sum_score, Otile)` immediately after the `int32 -> float` conversion, reusing `QkvPre` (`qi, qs, vm, vmin, vmax`) from `quant_kv_pt_u8_pre`.

## Why it fits the hardware and the model

On Apple M5 Ultra, `int8`/`uint8` `matmul2d` runs at ~2x the rate of BF16 `matmul2d`, so leaving `P·V` in BF16 while running `QK^T` in INT8 leaves half of attention's matmul FLOPs at 1x speed. Because video diffusion attention (`S = 22K..134K`) is heavily compute-bound even under block sparsity, doubling `P·V` throughput—once register pressure is kept at 64 int32 regs and `P` gets full 8-bit unsigned precision—delivers an immediate end-to-end speedup with negligible quality loss.

## Results

Measured on Apple M5 Ultra (Metal 4.1) in `h3rs` on MiniMax H3 31B (0.6 MP `896x672`, 124 frames, 22,177 tokens):

| Attention `P·V` Variant | Kernel Time / Rate | End-to-End Step Impact | Accuracy vs BF16 `P·V` |
|---|---:|---|---|
| BF16 `P·V` baseline (with INT8 `QK^T`) | 27.4 ms (dump) / 1.195 s/step (`96.8 T/s`) | 5.53 s steady, 7.86 s step 0 | Reference |
| Signed INT8 `P·V` Mode 1 (per-tile dequant, **rejected**) | 31.1 ms (**slower**) | Regressed | `5.8e-3` rel L2 |
| Signed INT8 `P·V` Mode 2 (`int32`-held `O`, **rejected**) | 29.7 ms (**slower**) | Regressed | `3.0e-2` rel L2 (**5x worse**) |
| **`PV8U` mean-centered `uint8 x uint8` (Spark + dense block 0)** | **0.883 s/step (`131.1-131.6 T/s`)**, dense blk 0 `0.120 -> 0.087 s` | **5.53 -> 5.23 s/step (`-0.30 s`)** | `0.0015` rel L2, **37.44 dB PSNR** |
| **`PV8U` on Sol-tail Step 0 (`kernel_q_sol_sd_pv8u`)** | Step 0 `7.86 -> 7.00 s` | **`-0.86 s` on Step 0**; 8-step denoise `44.8 -> 43.8 s` (wall `52.6 s` vs `59.4 s`) | `0.0036` video latent rel L2, **59.18 dB TAEH3 PSNR** |

## Tradeoffs and pitfalls

- **Register count makes or breaks 8-bit `P·V` on Apple Silicon:** Holding 128 `int32` accumulator registers live across the key-tile loop caused spills that made `int8 P·V` slower than BF16. Always profile stage-by-stage with a cache-resident microbenchmark (`attnpeak`) to separate arithmetic rate from register spill overhead.
- **Avoid scanning `V` twice for quantization scales:** Computing `vmin`/`vmax` inside the preceding fused QKV epilogue (`QkvPre`) keeps `quant_kv_pt_u8` single-pass.
- **Mean centering is essential for 8-bit `V`:** Without subtracting per-block `v_mean` before `uint8` quantization, DC offsets in video/audio value vectors waste quantization dynamic range and visibly degrade diffusion latents.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [SageAttention: Accurate 8-Bit Attention for Plug-and-play Inference Acceleration](<https://arxiv.org/abs/2410.02367>)
- [ml-explore/mlx](<https://github.com/ml-explore/mlx>)

## Related techniques

- [SageAttention-style INT8 QK prefill attention](<./int8-qk-sageattention-prefill.md>)
- [Zero-SMEM-KV Metal 4.1 NAX FlashAttention with base-2 lazy softmax rescaling and multi-token GQA-16 Q packing](<./metal4-nax-zero-smem-kv-lazy-rescale-flash-attention.md>)
- [Single-pass 64x128 QKV INT8 GEMM fusing Q/K RMSNorm, RoPE, Sol block means, INT8 Q quantization, and V min/max](<../launch-fusion/fused-qkv-gemm-norm-rope-block-means-int8-q.md>)
- [Fused streaming block-sparse Sol routing + pooled tail kernel and O(S) long-sequence diffusion attention scaling](<./fused-streaming-sol-route-tail-and-linear-long-seq-sparse-scaling.md>)
- [Metal 4.1 MSL cooperative_tensor / matmul2d compiler & fast-math pitfalls on Apple10](<../low-level-gpu/metal4-msl-cooperative-tensor-compiler-pitfalls.md>)

<!-- END GENERATED REFERENCES -->
