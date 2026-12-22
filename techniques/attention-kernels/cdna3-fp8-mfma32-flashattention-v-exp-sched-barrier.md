---
id: cdna3-fp8-mfma32-flashattention-v-exp-sched-barrier
name: "CDNA 3 (gfx942) 32x32x16 FP8 FlashAttention (953 TFLOPS) with hardware v_exp_f32, sched_group_barrier, direct head-major Q8, and XCD-swizzled sparse MFMA tail"
category: attention-kernels
secondary_categories:
  - low-level-gpu
  - numerics
  - launch-fusion
summary: "On AMD MI325X (gfx942), moving transposed-score FlashAttention from 16x16x16 BF16 MFMA (~145 TFLOPS) to 32x32x16 FP8 e4m3fnuz MFMA (128Q x 64KV, 159 VGPRs, 3 waves/SIMD, 0 spills), inline single-instruction v_exp_f32 with POFF=7.0 range scaling, explicit sched_group_barrier LDS/MFMA interleaving, and direct head-major Q8 emission reaches 953 TFLOPS dense (cos=0.9997) while documenting why ungrouped Sol-Attn tau=1.20 degrades long high-motion video diffusion."
hardware:
  - AMD Instinct MI325X (gfx942, CDNA3, 304 CUs, 256 GiB HBM3E)
hardware_features:
  - MFMA 32x32x16 FP8 e4m3fnuz (v_mfma_f32_32x32x16_fp8_fp8)
  - inline v_exp_f32 (2^x)
  - __builtin_amdgcn_sched_group_barrier
  - 64-lane wavefronts (3 waves/SIMD, 159 VGPRs, 0 spills)
  - XCD head-swizzled workgroup dispatch
model_features:
  - head dim 128
  - long bidirectional 3D audio-video diffusion self-attention (22K to 131K tokens)
  - 56 attention heads (MiniMax-H3-31B)
models:
  - MiniMax-H3-31B
  - Krea-2-14B
bottleneck: compute
related:
  - amd-mfma-attention-transposed-scores
  - fp8-ocp-e4m3-vs-fnuz-on-amd
  - fp8-softmax-probabilities-for-pv-mma
  - fold-softmax-scale-log2e-into-scores
  - fused-streaming-sol-route-tail-and-linear-long-seq-sparse-scaling
  - amd-xcd-l2-coherence-and-fence-cost
projects:
  - project: difx
    status: default
    date: 2026-12-21
    result: "MI325X (gfx942), D=128 FP8 FlashAttention: 907 TFLOPS -> 953 TFLOPS after inline v_exp_f32 + FMA + sched_group_barrier (0 VGPR spills, cos=0.9997 vs FP32); dense 131K-token 15s 1440x832 8-step video denoise runs at 32.1 s/step with zero shifting/smearing; ungrouped Sol-Attn tau=1.20 sped up 5s/15s draft steps (~1.3-1.5x) but caused visible temporal shifting on 15s-60s high-motion video and was disabled by default"
lineage:
  origin: "Original pure-HIP CDNA 3 kernel design in difx, building on transposed-score MFMA attention, SageAttention-style K-mean smoothing and per-channel V scaling, and Sol-Attn pooled-tail compensation."
  credit:
    - difx contributors
    - AMD ROCm CDNA 3 ISA documentation
  confidence: high
  source_urls: []
---

## What it does

Prior BF16 `16x16x16` MFMA prompt attention on MI325X (`gfx942`) reached roughly 145 TFLOPS (~11% of peak) due to scalar LDS loads, element-wise V transposes, and lower arithmetic intensity per tile. For long bidirectional diffusion sequences (`22K–131K` tokens, `D = 128`, `56` heads), attention at 145 TFLOPS dominates step time.

This kernel moves both `QK^T` and `PV` to native CDNA 3 `32x32x16` FP8 `e4m3fnuz` MFMA (`v_mfma_f32_32x32x16_fp8_fp8`) with transposed scores (`S^T = K Q^T`), `128Q x 64KV` tiles, single-instruction hardware `v_exp_f32`, explicit LDS/MFMA schedule barriers, and fused head-major `Q8` emission, sustaining **953 TFLOPS** dense with `0` VGPR spills and `cos = 0.9997` against FP32 reference.

## How it works

1. **Direct head-major Q8 + K/V emission (`split_qkv_qk_norm_rope_q8_hm_d128_bf16`):**
   - One wave64 handles one `(token, head)` slice immediately after QKV projection: applies Q/K RMSNorm and partial 3D RoPE in registers, computes the per-token Q max across lanes, quantizes Q directly to head-major FP8 `Q8[h, s, 128]` using packed 32-bit `cvt_fp8x4` stores (`32 lanes x 4 elems`), and writes contiguous head-major `K_hm` and `V_hm`.
   - Eliminates a full `Q` BF16 write/read round-trip (~660 MB/block at 15s) and lets the downstream KV stats/quantizer stream `K_hm`/`V_hm` contiguously at ~4.8 TB/s.
2. **Smooth-K + per-channel V FP8 quantization (`sage_quant_kv_hm_d128_bf16`):**
   - Subtracts the per-head key mean `k_mean[h, d]` (softmax-invariant shift) before per-64-token-tile FP8 `e4m3fnuz` quantization (`max / 240.0`).
   - Scales V per-channel (`v_scale[h, d]`) and writes pre-transposed `V8t[h, tile, 128, 64]` with packed 32-bit writes so the attention kernel loads `sVt` with 128-bit `u32x4` vector copies.
3. **`32x32x16` FP8 MFMA attention (`flash_attn_m32_fp8_d128`, `__launch_bounds__(256, 3)`):**
   - Four wave64s per block cover `128` queries (`32` queries per wave) across `64`-key tiles (`sK[64][144]`, `sVt[128][72]` bank-staggered LDS).
   - Keeping `S^T = K Q^T` lets `o_acc[4]` stay in 159 VGPRs (`3 waves/SIMD`, `0` spills) and packs FP8 probabilities directly into the MFMA B-operand via one `__shfl_xor(..., 32, 64)` pair exchange.
   - **Range scaling for `e4m3fnuz`:** Unlike OCP E4M3 (max `448`, `POFF = 8.0`), CDNA 3 `e4m3fnuz` has max `240`, so `POFF = 7.0` maps probabilities into `[0, 128]` with `INV_P = 1 / 128.0` folded into the row sum `l_acc` and final normalization (`INV_P / l_acc`).
4. **Inline hardware `v_exp_f32` + FMA + `sched_group_barrier`:**
   - Standard `exp2f` lowers to ~10 instructions with IEEE NaN/subnormal checks. Replacing it with single-instruction inline assembly `v_exp_f32` (`2^x`) fed by `fmaf(s, sc, POFF - m_new)` cuts softmax VALU latency sharply.
   - Interleaving `__builtin_amdgcn_sched_group_barrier(0x008, 2, 0)` (DS_READ) and `(0x100, 2, 0)` (MFMA) inside the `kd = 0..7` and `ks = 0..3` loops prevents the compiler from clumping LDS loads ahead of MFMA pipelines, pushing sustained throughput from **907 -> 953 TFLOPS**.
5. **Dispatch topology (2D dense vs XCD-swizzled sparse) & MFMA pooled-tail:**
   - Dense attention uses contiguous 2D `(qb, h)` blocks; block-sparse Sol-Attn (`SPARSE=true`) uses XCD head-swizzling (`xcd = wg & 7; h = (slot / num_q_blocks) * 8 + xcd`) to pin hot sparse KV tiles of head `h` inside each XCD's 4 MB L2 cache, and quantizes up to 64 skipped `(K_bar, V_bar)` summaries into `sK`/`sVt` to run the same `mfma32_fp8` with a `+6.0` (`log2(64)`) pooled mass bias and zero extra VGPRs.

## Why it fits the hardware and the model

CDNA 3 (`gfx942`) doubles matrix throughput in FP8 (`e4m3fnuz`) over BF16 and exposes `32x32x16` MFMAs that amortize each LDS operand load across 32 rows/columns instead of 16. At `159 VGPRs` (`__launch_bounds__(256, 3)`), 3 wave64s per SIMD fit without spilling, giving the hardware enough active waves to hide global HBM fetches behind MFMA + `v_exp_f32` execution. Bidirectional audio-video diffusion layers have no causal mask and 22K–131K tokens per step, so interior tiles run 100% branchless without masking overhead.

## Results

Measured on 1x AMD Instinct MI325X (`gfx942`, 304 CUs, 256 GiB HBM3E) in `difx`:

| Workload / Variant | Throughput / Timing | Notes |
|---|---|---|
| Microbenchmark `64K` tokens, `D=128`, `minBlk=2` | `16.85 ms` (`900 TFLOPS`) | 0 VGPR spills |
| Microbenchmark `64K` tokens, `D=128`, `minBlk=3` | `16.70 ms` (`907 TFLOPS`) | `3 waves/SIMD`, `159 VGPRs` |
| + inline `v_exp_f32` + FMA + `sched_group_barrier` | **`953 TFLOPS`** | `cos = 0.9997` vs FP32 |
| MiniMax-H3 `5.17 s` (`1024x576`, `124f`, 8 steps, Sol-Attn `tau=1.20`) | `13.25 s` total inf (`11.57 s` DiT; `1.31 s` sparse step / `1.85 s` dense step) | `14.55 s` E2E with Krea 2 |
| MiniMax-H3 `15.08 s` (`1440x832`, `362f`, `131K` tokens, 8 steps, **100% Dense FP8**) | `256.7 s` denoise (`32.1 s/step` total DiT incl. FP8+LoRA GEMMs) | Zero shifting/smearing across 61.8 s film |

## Tradeoffs and pitfalls

- **Negative quality result — ungrouped Sol-Attn at `tau = 1.20` on long high-motion video:** Running Sol-Attn with `tau = 1.20` (keeping ~11% of video tiles, only `self0`/`self1` local tiles, no diagonal `+-1` band, and no per-head key-similarity grouping) sped up middle steps by ~1.4x, but produced severe frame-to-frame spatiotemporal shifting and face smearing on 15s–60s high-motion `ref2va` video (especially at `832x480`, where a 64-token tile is ~1/6 of a frame). Disabling Sol-Attn (`DIFX_SOL_TAU=0`, 100% dense 953-TFLOPS FP8 FlashAttention) completely eliminated the shifting and smearing. If sparse attention is desired for long video diffusion, use key-grouped top-20% selection (Spark-Attn) with exact diagonal `+-1` bands and conditioning sinks rather than ungrouped `tau = 1.20`.
- **FNUZ exponent bias and max (`240` vs `448`):** Using `POFF = 8.0` (Hopper OCP E4M3) overflows `e4m3fnuz`'s finite ceiling of `240` into NaN. Always use `POFF = 7.0` (`[0, 128]`) on `gfx942`.
- **Keep 2D contiguous dispatch for dense attention:** XCD head-swizzling helps sparse attention by keeping each head's hot KV subset resident in per-XCD L2, whereas dense attention scans the full KV sequence and ran cleaner with standard 2D `(qb, h)` grids.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [MFMA attention on AMD with transposed scores (S^T = K Q^T)](<./amd-mfma-attention-transposed-scores.md>)
- [OCP e4m3 vs FNUZ FP8 conversion across AMD generations](<../numerics/fp8-ocp-e4m3-vs-fnuz-on-amd.md>)
- [FP8 (E4M3) softmax probabilities for the PV MMA: range scaling and packing](<../numerics/fp8-softmax-probabilities-for-pv-mma.md>)
- [Folding sm_scale and log2(e) into Q or scores for ex2-based softmax](<../numerics/fold-softmax-scale-log2e-into-scores.md>)
- [Fused streaming block-sparse Sol routing + pooled tail kernel and O(S) long-sequence diffusion attention scaling](<./fused-streaming-sol-route-tail-and-linear-long-seq-sparse-scaling.md>)
- [MI300-class XCD L2 non-coherence and agent-scope fence cost](<../low-level-gpu/amd-xcd-l2-coherence-and-fence-cost.md>)

<!-- END GENERATED REFERENCES -->
