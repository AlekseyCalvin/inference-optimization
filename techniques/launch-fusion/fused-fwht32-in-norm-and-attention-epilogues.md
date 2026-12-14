---
id: fused-fwht32-in-norm-and-attention-epilogues
name: "Fused unnormalized 32-point Walsh-Hadamard epilogues inside RMSNorm, hyper-connection, and attention kernels"
category: launch-fusion
secondary_categories:
  - quant-weights
  - attention-kernels
  - model-specific
summary: "Hoisting 32-point Walsh-Hadamard transforms out of rotated-weight GEMV inner K-loops and fusing zero-smem register/shuffle fwht32_lane4 and fwht32_lane16 directly into RMSNorm, hyper-connection combine+norm, and CSA2 attention output stores eliminates 160 full-GPU barriers and 160 standalone hadamard32 dispatches per step on 40-layer DeepSeek-V4.1-Flash-1214."
hardware:
  - "Apple M5 Ultra (80-core GPU"
  - 512 GiB unified memory
  - "Metal 4.1)"
hardware_features:
  - simd_shuffle_xor warp shuffles
  - zero-shared-memory register butterflies
  - Metal concurrent compute encoder barriers
model_features:
  - "Hadamard-32 rotated weights (QH4 / QH2 / QH3)"
  - DeepSeek V4.1 4-stream hyper-connections
  - "64-head CSA2 attention (D_h=512)"
models:
  - DeepSeek-V4.1-Flash-1214
bottleneck: latency/launch
projects:
  - project: dsx-metal
    status: default
    date: 2026-12-14
    result: "Hoisting fwht32 out of M>1 GEMV inner K-loops cut M=5 verify from 41 ms to 22.5 ms; fusing fwht32_lane4 into 4 norm/HC kernels eliminated 120 barriers/step, and fusing fwht32_lane16 into csa2_sparse_attn_decode eliminated another 40 barriers and 40 x 32,768-element hadamard32 dispatches (160 total barriers removed per step)"
lineage:
  origin: "Follows the register-shuffle FWHT epilogue fusion pattern (cf. hadamard-in-register-gemv-input in q4x/q38x); the 32-point unnormalized fwht32_lane4 (8 lanes x 4 elems) and fwht32_lane16 (2 lanes x 16 elems) fusions into HC+RMSNorm and CSA2 attention stores are original to dsx-metal."
  credit:
    - dsx-metal contributors
  source_urls: []
  confidence: high
related:
  - hadamard-in-register-gemv-input
  - on-gpu-hadamard-lloyd-max-load-quant
  - hyper-connection-fusion
---

## What it does

When weights are quantized in a 32-point Hadamard-rotated basis (`QH4`, `QH2`, `QH3`), every projection input must be transformed by `H32(x)` before the dot product. Computing `fwht32` inside the GEMV K-loop makes multi-token verify (`M = 2..12`) shuffle-bound (recomputing the same activation rotation for every output row), while launching a separate `hadamard32_bf16` kernel before every linear layer injects 4–5 full-GPU barriers per layer (~160–200 barriers per step across 40 layers). Fusing zero-shared-memory register/shuffle `fwht32` directly into the producer kernels — RMSNorm, fused HC post+RMS+pre-norm, fused MoE reduce+HC+norm, and CSA2 attention output stores — computes `H32(x)` once per activation at effectively zero memory cost and removes 160 full-GPU barriers per step.

## How it works

1. **Hoist FWHT out of all GEMV/dedup/head K-loops:** Every rotated GEMV consumes an already-rotated `bfloat` buffer (`b_h32_tmp`, `b_qr_norm`, or `b_attn_o`), never shuffling activations inside the `K` loop.
2. **4-element-per-lane `fwht32_lane4` in norm & HC kernels (8 consecutive lanes = 32 elements):**
   - Two in-register butterfly stages on `float4 v` (strides 1 and 2).
   - Three `simd_shuffle_xor(v, s)` stages (`s = 1, 2, 4`), returning unnormalized `v` (since `1/32` is folded into weight scales).
   - Fused directly into the store loops of `rmsnorm_bf16_h32` (`q_norm` -> `wq_b`), `hc_pre_rmsnorm_h32`, `hc_post_rms_pre_norm_h32`, and `moe_reduce_hc_post_rms_pre_norm_h32` (writes both plain `out_x` for lossless/gate ops and `out_x_h` for `QH4`/`QH2` consumers in one pass).
3. **16-element-per-lane `fwht32_lane16` in `csa2_sparse_attn_decode` (2 consecutive lanes = 32 elements):**
   - Each lane already holds `o0..o3` (16 contiguous elements of the 512-dim attention head output at `lane * 16u`).
   - Gated by bit 1 of `AttnParams.is_prefill` (`do_h32 = (P.is_prefill & 2u) != 0u`, zero extra PSOs, lossless path untouched).
   - Rounds `o0..o3` to `bfloat4` (matching standalone `hadamard32_bf16` input precision), runs 4 in-register butterfly stages (`h4`, `t0..t3`, `u0..u3`), then a single `simd_shuffle_xor(u_k, 1u)` across `(lane, lane ^ 1)` and writes directly to `b_attn_o` — feeding `qh4_wo_a` directly with zero intermediate buffer and zero barrier.

## Why it fits the hardware and the model

Because each Metal concurrent compute encoder barrier drains the 80-core M5 Ultra GPU across all wave slots, removing 160 barriers and 160 small memory-bound passes (`32,768`-element `b_attn_o` and `5,120`-element `b_x` round-trips) directly reduces per-token fixed latency at both `M = 1` and `M = 5`. Both `fwht32_lane4` and `fwht32_lane16` use zero threadgroup memory and zero threadgroup barriers.

## Results

40-layer `DeepSeek-V4.1-Flash-1214` on Apple M5 Ultra (`--turbo`):
- **Negative baseline (inner-loop `fwht32_lane8` inside `M > 1` GEMVs):** `M = 5` verify stalled at `41 ms` due to repeated shuffle pressure across every output row.
- **Hoisted + 4 fused `*_h32` norm/HC kernels (`-120` barriers/step):** `M = 5` verify dropped to `~22.5–28 ms`, `M = 1` coding to `11.64 ms` (`85.9 tok/s`).
- **Adding fused `fwht32_lane16` in `csa2_sparse_attn_decode` (`-40` barriers + `-40` `32,768`-element dispatches, paired with `Q2G_PAIR_H`/`Q3G_PAIR_H`):** Direct Coding DSpark rose from `136.1 -> 145.6 tok/s`, Verify DSpark `138.3 -> 149.4 tok/s`, Coding `M = 1` `85.9 -> 87.5 tok/s` (`11.43 ms/tok`).

## Tradeoffs and pitfalls

- **Critical pitfall — unnormalized vs `1/sqrt(32)` scale mismatch:** Because `dsx-metal` folds `1/32` into the quantized weight scales, activation-side FWHT32 must be unnormalized (`* 1.0f`). An initial version of `fwht32_lane16` inside `csa2_sparse_attn_decode` multiplied by `0.1767766953f` (`1/sqrt(32)`), shrinking every attention output by 5.66x and collapsing 40-layer text generation into repetitive fragments (`"We should include a space..."`). Crucially, the 3-layer batch-invariance selftest (`M=1x16 = M=4x4 = M=16x1 = 49194`) did **not** catch it because at `pos = 0..15` (`topk_comp == 0`), `M = 1`, `M = 4`, and `M = 16` all took the decode CSA2 path with the same bug! Running a 40-layer greedy coherence `verify` test caught it immediately. Always pair invariance tests with a full-depth generation coherence gate.
- **Dual output when consumers mix rotated and unrotated weights:** `hc_post_rms_pre_norm_h32` writes both `out_x` (needed by BF16 MoE gate / indexer / compressor) and `out_x_h` (needed by `QH4` / `QH2` projections) so unrotated consumers never need an inverse transform.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [In-register had128 Walsh-Hadamard fused with FP32-to-FP16 cast for rotated-basis GEMV](<../gemm-gemv/hadamard-in-register-gemv-input.md>)
- [On-GPU load-time Hadamard-32 Lloyd-Max quantization with asymmetric MoE w13/w2 precision (QH4 / QH25)](<../quant-weights/on-gpu-hadamard-lloyd-max-load-quant.md>)
- [Hyper-connection (HC) mix and combine fusion](<../model-specific/hyper-connection-fusion.md>)

<!-- END GENERATED REFERENCES -->
