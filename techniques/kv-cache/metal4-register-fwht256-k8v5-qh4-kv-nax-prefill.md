---
id: metal4-register-fwht256-k8v5-qh4-kv-nax-prefill
name: Zero-barrier register-resident Hadamard-256 K8V5 / QH4 KV cache with compressed-KV Metal 4.1 NAX prefill
category: kv-cache
secondary_categories:
  - attention-kernels
  - numerics
  - quant-weights
summary: "On Apple Silicon with head_dim=256 and n_kv_heads=1, a 256-point Walsh-Hadamard transform fits inside one 32-lane SIMD group (8 floats/lane) with zero shared memory and zero barriers (fwht256_lane8). Rotating both K and V into asymmetric K8V5 (Q8_0 K + Q5_1 V, 464 B/tok, 2.21x smaller than BF16) or Gaussian Lloyd-Max 4-bit QH4 (288 B/tok, 3.56x smaller), rotating Q once before the loop and inverse-rotating O once at split-KV merge, and adding Metal 4.1 NAX tensor-core prefill for all compressed KV formats cut pure-KV 262K logit RMSE by 2.32x below unrotated INT8 (0.1081 vs 0.2511) on Mistral-5-Nano-95B with zero M=1 decode penalty on Mistral-5-Flash-422B (54.2 tok/s)."
hardware:
  - Apple M5 Ultra
hardware_features:
  - Apple10 Neural Accelerators (NAX)
  - Metal 4.1 matmul2d
  - simd_shuffle_xor register-resident 256-point FWHT
model_features:
  - MQA / DSA sparse attention (n_kv_heads=1, head_dim=256, NoPE)
  - 262K vocabulary logits
  - wide M<=128 speculative verify and long-context prefill
models:
  - Mistral-5-Nano-95B-A7B
  - Mistral-5-Flash-422B-A24B
bottleneck: memory bandwidth
projects:
  - project: m5x
    status: opt-in
    date: 2026-12-17
    result: "Apple M5 Ultra (80-core GPU, 512 GiB unified memory, Metal 4.1), Mistral-5-Nano-95B pure-KV 262K FP32 logits (lossless BF16 weights): --kv k8v5 (464 B/tok, 2.21x vs BF16) RMSE=0.1081 (2.32x lower than unrotated --kv int8 0.2511), MaxE=0.633 (vs 1.540), cos=0.9982, KLD=0.000000, Gate 2 95/96 exact parity, 3.6K needle PASS at 3,942 tok/s NAX prefill / 262.7 tok/s decode; --kv qh4 (288 B/tok, 3.56x vs BF16) RMSE=0.3439, MaxE=1.518, cos=0.9838, Gate 2 74/96 (vs 61/96 int8), Nano --turbo 2K bench 192.4 tok/s (4,308 tok/s NAX prefill); Flash-422B --turbo --kv k8v5 hits 87.3 tok/s 2K MTP (1,423 tok/s NAX prefill, 54.2 tok/s M=1 = 0% M=1 slowdown vs BF16)"
lineage:
  origin: "Adapted Hadamard-256 K8V5 and Gaussian 4-bit KV quantization from jesdga95/basalt (which uses an 18-barrier shared-memory FWHT on CUDA) and redesigned the transform for Apple Silicon Metal 4.1 as a zero-SMEM, zero-barrier single-SIMD-group register kernel paired with compressed-KV NAX tensor-core prefill in m5x."
  credit:
    - jesdga95 (Basalt Hadamard-256 K8V5 / KV4 design)
    - Ashkboos et al. (QuaRot Hadamard incoherence)
    - m5x contributors
  source_urls:
    - https://github.com/lxe/m5x
    - https://github.com/jesdga95/basalt
    - https://arxiv.org/abs/2404.00456
  confidence: high
related:
  - hadamard-q4-and-k8v4-kv-formats
  - hadamard-lloyd-max-3bit-kv-codec
  - int8-per-token-head-kv-cache
  - metal4-nax-cooperative-matmul2d-prefill
  - fused-fwht32-in-norm-and-attention-epilogues
  - split-kv-flash-decoding
---

## What it does

Compresses `head_dim = 256` MQA/DSA KV caches by **2.21x (`K8V5`)** to **3.56x (`QH4`)** relative to BF16 while achieving **2.32x lower 262K-vocab logit RMSE than unrotated INT8** (`0.1081` vs `0.2511`), without losing Metal 4.1 NAX tensor-core prefill speed or adding shared-memory synchronization overhead. Instead of staging 256-float rows through shared memory with multi-barrier Walsh-Hadamard butterflies, the entire 256-point transform runs in registers inside a single 32-lane SIMD group (`fwht256_lane8`), and compressed KV tiles dequantize straight into NAX `matmul2d` prefill and `M <= 128` speculative verify tiles.

## How it works

1. **Zero-SMEM, zero-barrier `fwht256_lane8`:**
   - With `head_dim = 256` and Apple Silicon's 32-wide SIMD group, each lane holds `8` consecutive floats (`32 * 8 = 256`).
   - An in-register 8-point FWHT runs locally per lane (3 butterfly stages, zero communication), followed by 5 `simd_shuffle_xor` butterfly stages across the 32 lanes (`mask = 1, 2, 4, 8, 16`) with `1/16` orthonormal scaling.
   - Total shared memory: **0 bytes**. Total threadgroup barriers: **0** (compared to 18 shared-memory barriers in CUDA block-wide 256-point FWHT implementations).
2. **Two rotated KV encodings (per token, per layer, `n_kv_heads = 1`, `head_dim = 256`):**
   - **`--kv k8v5` (`464 B/tok/layer`, 2.21x vs 1,024 B BF16, 10% smaller than 516 B INT8):** Both `K` and `V` undergo `fwht256_lane8`; `K` is stored in block-32 `Q8_0` (`272 B`) and `V` in asymmetric block-32 `Q5_1` (`192 B` with scale + min). Rotating `K` spreads channel outliers before `Q8_0` rounding, explaining why `K8V5` beats unrotated `INT8` by 2.32x in logit RMSE despite using fewer bytes.
   - **`--kv qh4` (`288 B/tok/layer`, 3.56x vs BF16, 1.79x smaller than INT8):** Both rotated `K` and rotated `V` use 4-bit Gaussian Lloyd-Max codebooks (`144 B` each, 32-weight blocks with `half` scale).
3. **Amortized `Q` rotation and single inverse-`O` rotation at merge:**
   - Because `H` is orthogonal (`(Hq)^T (Hk) = q^T k`), `Q` is rotated once via `fwht256_lane8` before entering the Split-KV attention loop.
   - Partial outputs stay in the rotated domain across all KV splits; `O` is inverse-rotated **once** in `dsa_attn_splitkv_merge_rot` after final split-KV reduction.
4. **Compressed-KV Metal 4.1 NAX tensor-core prefill (`dsa_attn_nax_prefill_kv`):**
   - Prefill and wide BurstEdit verify (`M >= 13`, up to `M = 128`) dequantize compressed `int8`, `k8v5`, and `qh4` KV blocks into tiled `half` fragments consumed by Metal 4.1 NAX `16x32x32` `matmul2d`, preserving both dense and top-2048 sparse DSA prefill throughput.

## Why it fits the hardware and the model

Mistral 5's DSA sparse attention uses `n_kv_heads = 1` and `head_dim = 256` (power of two, NoPE). On Apple M5 Ultra's 80-core GPU, register-only `fwht256_lane8` costs only a few SIMD shuffles per query/output and zero barriers, while keeping 64K-context KV caches compact enough to leave maximum headroom for 422B model weights in unified memory. Supporting all compressed KV formats inside the NAX prefill kernel prevents the common trap where enabling KV quantization silently falls back to scalar prefill and breaks both prompt TTFT and wide `M <= 128` BurstEdit speed.

## Results

Measured on Apple M5 Ultra (80-core GPU, 512 GiB unified memory, Metal 4.1) in `m5x`:

### Pure KV accuracy (Mistral-5-Nano-95B lossless BF16 weights, 262,144 FP32 logits vs BF16 KV)

| KV mode | Bytes/tok/layer | Compression vs BF16 | Logit RMSE | Max abs error | Cosine sim | KLD | Gate 2 parity (96 tok) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `--kv bf16` | 1,024 B | 1.00x | 0.0000 | 0.000 | 1.0000 | 0.000000 | 96/96 |
| `--kv int8` (unrotated) | 516 B | 1.98x | 0.2511 | 1.540 | 0.9903 | 0.000000 | 61/96 |
| **`--kv k8v5`** (Hadamard-256) | **464 B** | **2.21x** | **0.1081** | **0.633** | **0.9982** | **0.000000** | **95/96** |
| **`--kv qh4`** (Hadamard-256) | **288 B** | **3.56x** | **0.3439** | **1.518** | **0.9838** | **0.000000** | **74/96** |

### End-to-end throughput (`--turbo`, 2K bench & 3.6K sparse DSA needle retrieval)

| Model & workload | `--kv bf16` | `--kv k8v5` | `--kv qh4` |
|---|---:|---:|---:|
| Mistral-5-Nano-95B 2K NAX prefill | 4,397 tok/s | ~4,315 tok/s | 4,308 tok/s |
| Mistral-5-Nano-95B 2K MTP decode | 189.6 tok/s | 191.5 tok/s (`--fast` verify) | **192.4 tok/s** |
| Mistral-5-Nano-95B 3.6K sparse DSA needle | PASS | PASS (`3,942 tok/s` prefill, `262.7 tok/s` decode) | PASS (`3,942 tok/s` prefill, `202.6 tok/s` decode) |
| Mistral-5-Flash-422B 2K NAX prefill | 1,449 tok/s | **1,423 tok/s** | 1,422 tok/s |
| Mistral-5-Flash-422B M=1 decode | 54.2 tok/s | **54.2 tok/s** (0% penalty) | — |
| Mistral-5-Flash-422B 2K MTP decode | 89.4 tok/s | **87.3 tok/s** | 79.9 tok/s |

Gate 1 batch invariance (`M=1x16` vs `M=4x4` vs `M=16x1` NAX prefill) matched exact top-1 tokens (`max_diff = 0.172` on `k8v5`, `0.252` on `qh4`).

## Tradeoffs and pitfalls

- **Keep `Q` rotation and `O` inverse-rotation outside the KV loop:** Rotating per-block or inside split-KV partials wastes SIMD shuffles and introduces rounding drift across splits; only rotate `Q` once on entry and `O` once in the merge kernel.
- **Unrotated `int8` is strictly dominated by rotated `k8v5`:** Even though `k8v5` uses 10% fewer bytes than unrotated `int8` (`464` vs `516` B/tok), rotating `K` eliminates outlier-channel clipping and cuts logit RMSE by 2.32x (`0.2511 -> 0.1081`) while raising 96-token greedy parity from `61/96` to `95/96`.
- **`qh4` throughput vs acceptance tradeoff on 422B:** While `qh4` ran slightly faster than BF16 on Nano-95B (`192.4` vs `189.6 tok/s`), on Flash-422B MTP decode dropped from `89.4` to `79.9 tok/s` due to slightly lower speculative draft acceptance under 4-bit KV noise; prefer `k8v5` when accuracy and MTP acceptance matter, and `qh4` only when 3.56x KV memory savings are required.
- **Power-of-two `head_dim` requirement:** Single-SIMD-group `fwht256_lane8` requires `head_dim = 256` (or `128` with 4 floats/lane); non-power-of-two head dimensions need padded or block-structured rotations.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [lxe/m5x](<https://github.com/lxe/m5x>)
- [jesdga95/basalt](<https://github.com/jesdga95/basalt>)
- [QuaRot: Outlier-Free 4-Bit Inference in Rotated LLMs](<https://arxiv.org/abs/2404.00456>)

## Related techniques

- [Hadamard-rotated 4-bit KV (q4_0) and asymmetric K8V4 (8-bit keys, rotated 4-bit values)](<./hadamard-q4-and-k8v4-kv-formats.md>)
- [3-bit KV codec: signed Hadamard rotation + Lloyd-Max centroids with BF16 recent-token ring](<./hadamard-lloyd-max-3bit-kv-codec.md>)
- [INT8 KV cache with one scale per (position, head), chosen over NVFP4 by teacher KL](<./int8-per-token-head-kv-cache.md>)
- [Metal 4.1 NAX matmul2d cooperative-tensor prefill GEMMs, grouped MoE, and CSA2 attention on Apple M5 Ultra](<../gemm-gemv/metal4-nax-cooperative-matmul2d-prefill.md>)
- [Fused unnormalized 32-point Walsh-Hadamard epilogues inside RMSNorm, hyper-connection, and attention kernels](<../launch-fusion/fused-fwht32-in-norm-and-attention-epilogues.md>)
- [Split-KV (flash-decoding) decode attention](<../attention-kernels/split-kv-flash-decoding.md>)

<!-- END GENERATED REFERENCES -->
