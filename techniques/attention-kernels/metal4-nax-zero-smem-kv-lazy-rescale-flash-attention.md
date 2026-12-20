---
id: metal4-nax-zero-smem-kv-lazy-rescale-flash-attention
name: Zero-SMEM-KV Metal 4.1 NAX FlashAttention with base-2 lazy softmax rescaling and multi-token GQA-16 Q packing
category: attention-kernels
secondary_categories:
  - low-level-gpu
  - numerics
summary: "Combining contiguous [n_kv, M, G=16, D=128] q_rot packing (2 tokens = 32 contiguous Q rows), direct device-tensor Q/K/V matmul2d loads (zero SMEM staging for K/V), persistent register-resident FP32 O accumulators, base-2 lazy softmax rescaling (kLazyThreshold = 8.0f), and finite -1e20f masking (NaN-safe under MTLMathModeFast) cuts barriers per 64-key tile 26x (52 -> 2) and speeds up Apple M5 Ultra attention 1.4x-3.8x across all batch sizes (M=1: 1.91->1.35 ms, M=16: 3.44->1.88 ms, M=32: 6.02->2.29 ms, M=64: 10.87->2.88 ms, M=512: 39.24->13.66 ms)."
hardware:
  - Apple M5 Ultra
hardware_features:
  - Apple10 Neural Accelerators (NAX)
  - Metal 4.1 matmul2d device-tensor Q/K/V loads
  - register-resident FP32 cooperative_tensor O
  - MTLMathModeFast exp2 pipeline
model_features:
  - GQA-16 (32 Q heads, 2 KV heads, D=128)
  - Hybrid SWA-2048 (39L) + Global NoPE (13L)
  - M=1..512 decode, verify, and prefill
models:
  - Muse-Glimmer-1.5-30B
bottleneck: latency
projects:
  - project: mgx
    status: default
    date: 2026-12-19
    result: "Apple M5 Ultra (80-core GPU, Metal 4.1, 52L Muse-Glimmer-1.5-30B): attention latency dropped across every regime — M=1: 1.91 -> 1.35 ms (-29%), M=16: 3.44 -> 1.88 ms (-45%), M=32: 6.02 -> 2.29 ms (-62%), M=64: 10.87 -> 2.88 ms (-74%), M=512: 39.24 -> 13.66 ms (-65%), with exact golden parity (0.0898 logit diff)."
lineage:
  origin: "Base-2 lazy softmax rescaling (kLazyThreshold = 8.0f) and Apple10 NAX FlashAttention structure informed by rioq0w0p/splax; contiguous [n_kv, M, G=16, D] multi-token GQA-16 Q packing, zero-SMEM-KV device-tensor NAX QK^T/PV, and finite -1e20f fast-math NaN protection implemented in mgx."
  credit:
    - rioq0w0p/splax
    - FlashAttention-2/3 authors
    - mgx contributors
  source_urls:
    - https://github.com/lxe/mgx
    - https://github.com/rioq0w0p/splax
  confidence: high
related:
  - apple10-nax-lane-quad-weight-repack-fp16-pipe-register-gemm
  - fold-softmax-scale-log2e-into-scores
  - split-kv-multi-query-verify-attention
  - metal4-msl-cooperative-tensor-compiler-pitfalls
---

## What it does

Eliminates threadgroup K/V staging, cuts threadgroup barriers **26x** (from `52` to `2` per 64-key tile), and skips redundant `O` rescaling on most KV tiles in Metal 4.1 NAX FlashAttention, reducing 52-layer attention time on Apple M5 Ultra by **1.4x–3.8x** across every batch size from `M = 1` through `M = 512`.

## How it works

1. **Multi-token GQA-16 contiguous Q packing (`[n_kv = 2, M, 16, 128]`):**
   - Standard `[M, n_q = 32, 128]` layout scatters the 16 Q heads belonging to KV head `0` and KV head `1` across strided rows for consecutive tokens.
   - Writing post-RoPE/QK-norm queries in `[n_kv, M, 16, 128]` layout makes **2 consecutive tokens (`2 x 16 = 32` Q rows)** a single contiguous `32 x 128` device slice for NAX `matmul2d`, maximizing reuse of every loaded K/V block across both tokens and all 16 GQA heads simultaneously.
2. **Zero-SMEM-KV `device`-tensor `matmul2d` + register-resident FP32 `O`:**
   - Pass `Q`, `K`, and `V` directly as `tensor<device bfloat, ...>` operands to `matmul2d` instead of copying K/V tiles into threadgroup memory (`tensor_inline`). Apple10's L1/L2 caches handle tile broadcast while freeing shared memory and dropping barrier count from `52 -> 2` per 64-key tile.
   - Keep the output accumulator `O` persistently in FP32 `cooperative_tensor` registers across the entire KV loop rather than bouncing partial `O` through threadgroup memory.
3. **Base-2 lazy softmax rescaling (`kLazyThreshold = 8.0f`):**
   - Pre-multiply `scale` by `log2(e)` so exponentiation uses Apple10's fast native `exp2`.
   - Track a working max `m_work` separately from the true running max `m_new`. Only rescale `O` and `l` (`O *= exp2(m_work - m_new)`) when `m_new - m_work > 8.0f` (a `256x` jump in unnormalized probability); otherwise leave `O` untouched and compute `exp2(s - m_work)` directly. Because `exp2(8.0f) = 256` stays safely within FP16/FP32 range while skipping >90% of `O` register vector rescales, both throughput and numerical stability improve.
4. **Finite `-1e20f` masking for `MTLMathModeFast` safety:**
   - Under `MTLMathModeFast`, masking causal or sliding-window scores with `-INFINITY` produces `NaN` when a tile is completely masked (`-INFINITY - (-INFINITY)`). Replacing `-INFINITY` with `-1e20f` guarantees exact zero weights (`exp2(-1e20f) = 0`) without `NaN` propagation.

## Results

52-layer `Muse-Glimmer-1.5-30B` (`39L SWA-2048 + 13L Global NoPE`, `G = 16`, `D = 128`) on Apple M5 Ultra (80-core GPU, Metal 4.1) in `mgx`:

| Batch `M` | SMEM-KV, eager rescale | Zero-SMEM-KV, lazy rescale | Speedup |
|---|---:|---:|---:|
| `M=1` Decode | 1.91 ms | **1.35 ms** | **1.41x** |
| `M=16` Verify | 3.44 ms | **1.88 ms** | **1.83x** |
| `M=32` BurstEdit | 6.02 ms | **2.29 ms** | **2.63x** |
| `M=64` Verify | 10.87 ms | **2.88 ms** | **3.77x** |
| `M=512` Prefill | 39.24 ms | **13.66 ms** | **2.87x** |

## Tradeoffs and pitfalls

- **Keep `kLazyThreshold <= 8.0f` when casting `P` to `half`/`bfloat`:** `exp2(8.0) = 256` leaves ample headroom inside FP16 (`65504`) for 64-way `PV` summation; larger thresholds risk FP16 overflow before the final normalization.
- **Zero-pad device KV tails when slicing `extents<int, 128, 64>()`:** If `seq_len` is not a multiple of 64, trailing KV slots must be zero-initialized so uninitialized `V` memory never yields `0 * NaN = NaN`.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [lxe/mgx](<https://github.com/lxe/mgx>)
- [rioq0w0p/splax](<https://github.com/rioq0w0p/splax>)

## Related techniques

- [Apple10 MatmulLaneQuads load-time weight repack + FP16-pipe zero-SMEM register-direct NAX GEMM](<../gemm-gemv/apple10-nax-lane-quad-weight-repack-fp16-pipe-register-gemm.md>)
- [Folding sm_scale and log2(e) into Q or scores for ex2-based softmax](<../numerics/fold-softmax-scale-log2e-into-scores.md>)
- [Split-KV tensor-core attention for multi-query speculative verify](<./split-kv-multi-query-verify-attention.md>)
- [Metal 4.1 MSL cooperative_tensor / matmul2d compiler & fast-math pitfalls on Apple10](<../low-level-gpu/metal4-msl-cooperative-tensor-compiler-pitfalls.md>)

<!-- END GENERATED REFERENCES -->
