---
id: q8-0-planar-dp4a-gemv
name: Planar repacked Q8_0 decode GEMV with int8 activations and dp4a
category: gemm-gemv
secondary_categories:
  - quant-weights
  - low-level-gpu
summary: "Repack ggml Q8_0 blocks (34 B: fp16 scale + 32 int8) at load into two planes, int8 quants
  [N, K] and fp16 scales [N, K/32], so each lane streams aligned 16-byte loads; then either dot
  against FP32 activations (dsx) or quantize activations to int8 per 32 and use four dp4a per 16
  weights with one scale multiply per block (q4x, qfnx, q38x), running batch-1 dense GEMVs at
  roughly 750-850 GB/s on a 936 GB/s RTX 3090."
hardware:
  - RTX 3090 (sm_86)
  - RTX 5090 (sm_120)
  - V100-SXM2-32GB (sm_70, planned only)
hardware_features:
  - dp4a
  - 128-bit coalesced global loads (int4)
  - warp shuffles
  - cp.async.cg
  - mma.sync m16n8k32 s8 (for T = 2-8 siblings)
model_features:
  - Q8_0 dense weights (attention, shared expert, hyper-connections, GDN in_proj / out_proj, QSA
    projections, LM head)
  - large vocab (129K-248K) LM heads
  - truncated draft heads
models:
  - DeepSeek-V4.1-Flash-1017
  - Qwen4-35B-A3B
  - Qwen3.8-Flash-Next
  - Qwen3.8-27B
  - Twin-Turbo-709 (Qwen3.8-27B fine-tune)
bottleneck: memory bandwidth
related:
  - q6k-q5k-plane-reorder-gemv
  - int8-mma-small-batch-verify-gemm
  - multi-token-gemv-weight-reuse
  - decode-gemv-split-k-sizing
  - deterministic-fixed-order-reductions
  - batch-invariant-gemm-numerics
  - truncated-draft-vocabulary-head
  - producer-epilogue-activation-quant
  - coarse-block-int8-activation-quant
  - launch-bounds-register-cap-occupancy
  - gpu-power-cap-throttles-microbenchmarks
  - dp4a-int8-expert-kernels
  - nvfp4-dp4a-integer-gemv
  - volta-m8n8k4-register-dequant-gemm
  - dequant-then-cublas-prefill
  - gemv-activation-smem-staging
projects:
  - project: dsx
    status: default
    date: 2026-10-17
    result: Q8 dense GEMVs 22.6 -> 10.6 ms per token (FINDINGS section 5); gemv_q8r1 (40 instead of 62
      registers) +0.4% decode
  - project: q4x
    status: default
    date: 2026-12-03
    result: Baseline Q8 path (I2F-bound) 70.5 tok/s at M=1; after dp4a and other fixes ~103-118 tok/s at
      M=1 in later runs; LM head at 844 GB/s; Q8R MMA LM head 662 us at 768 GB/s
  - project: qfnx
    status: default
    date: 2026-12-08
    result: "3090: deterministic 4-way split-K INT8 MMA 26.95 us vs 34.8-36.8 us for mma / dp4a on
      [2560, 6144] at T = 4-8; dense + int8 expert integration on a local 5090 16-layer model:
      decode T=1 3.40 -> 3.19 ms, verify T=5 6.50 -> 5.92 ms"
  - project: q38x
    status: default
    date: 2026-12-07
    result: ~800 GB/s on RTX 3090 per the kernel comment (not re-measured here)
  - project: volta
    status: planned
    date: 2026-10-21
    result: int8 activations + dp4a planned to double small-batch math on CUDA cores (4 MACs per
      instruction vs 2 for HFMA2) for a 2-bit GEMV math-bound at batch 4-8 (124-212 GB/s); never
      built, the fp16 m8n8k4 tensor-core path removed the limit first
  - project: "other:sm52-llama-cpp"
    status: adopted
    date: 2026-12-12
    result: "2x RTX 3090 (sm_86), Qwen4-35B-A3B UD-Q4_K_XL and UD-Q8_K_XL: half-warp K=256 kernel
      (16 lanes/row, 2 rows/warp) + 4-warp K-split for (4096, 2048) + keeping dense Q8_0 on planar
      MMVQ through n=8 (avoiding ~228 quantize_mmq_few_q8_1 launches at pp6) lifted speculative
      verify pp5 +5.13% (458.33 -> 481.82 tok/s) and pp6 +4.47% (521.83 -> 545.18 tok/s), raw tg32
      147.92 -> 149.92 tok/s; 3D in-place planar Q8_0 MoE repack paired with uint4 BF16 MMVF and
      Q8_0 output sharding lifted UD-Q8_K_XL +10.55% (104.88 -> 115.95 tok/s). Negative results:
      2x K-unroll regressed due to register pressure, and K-split on small-N shapes regressed from
      atomic/reduction overhead."
lineage:
  origin: The planar repack and the 16-byte-load GEMV are original to dsx (the project's DeepSeek
    engine, the tested revision, 2026-10-17; no outside source cited). q4x reused the dsx design
    (its greenfield research doc recommended it) and added int8 activations with dp4a, the same
    activation scheme as llama.cpp's q8_1; qfnx and q38x ported q4x's gemv.cuh. The Q8_0 block
    format is ggml's. The 40K-row vocab-truncated draft head (gemv_q8r_subset) is credited in q38x's
    source to HyperQwen's DFlash2 draft head (syv-ai).
  credit:
    - project contributors (dsx engine)
    - q4x / qfnx / q38x agent sessions (the project team)
    - ggml-org llama.cpp (Georgi Gerganov; Q8_0 format and the q8_1 activation scheme)
    - syv-ai HyperQwen (DFlash2 40K draft head)
    - Aviv Sinai (@avivsinai, llama.cpp sm_86 half-warp K=256 / 4-warp K-split / 3D planar MoE)
  confidence: high
  source_urls:
    - https://github.com/ggml-org/llama.cpp
    - https://github.com/avivsinai/llama.cpp
    - https://github.com/syv-ai/HyperQwen
    - https://inco.ai/blog/dflash2
---

## What it does

GGUF stores Q8_0 as 34-byte blocks: a 2-byte fp16 scale followed by 32 int8 quants. Blocks of 34 bytes break
16-byte alignment, so a GPU kernel reading them directly issues narrow or misaligned loads and interleaves scale
loads with quant loads. At batch 1, a dense GEMV should run at DRAM bandwidth, and that layout keeps it well
below. The technique splits the tensor at load time into two planes, contiguous int8 quants `qs [N, K]` and fp16
scales `d [N, K/32]`, and writes GEMVs that stream the quants with 16-byte loads. The later engines also quantize
the activations to int8 per 32 so the inner product is integer `dp4a` instead of int-to-float conversion plus FMA.

## How it works

**Repack (once, at upload).** `repack_q8_0_to_planar` (grid of 256-thread blocks, one thread per block) copies each
block's 32 quants to `qs[row][32*b ..]` and its scale to `d[row][b]`. All rows must have K % 32 == 0 and 16-byte
aligned rows (qfnx uses K % 256 == 0). For prefill, `dequant_q8r_f16` expands the planes to fp16 for cuBLAS.

**dsx's FP32-activation GEMV (`gemv_q8r`).** One warp per row, 4 rows per 128-thread block, T <= 8 tokens. Each lane
loads 16 int8 quants as one `int4` per step and steps by 512 elements, converts them with the block scale to 16
floats, and multiplies by four float4 activation loads per token. Lane sums reduce with a warp shuffle. Siblings in
the same commit:

| Kernel | Change | Why |
|---|---|---|
| `gemv_q8r4` | 4 rows per warp | at 1 row per warp, FP32 x traffic was 4x the weight traffic |
| `gemv_q8u` | 4 independent 16-byte loads in flight per lane | latency hiding |
| `gemv_q8g` | grouped input, row r reads `x + (r / rpg) * xgs` | the block-diagonal wo_a in one launch |
| `gemv_q8r1` | specialized for exactly 1 token, 40 registers instead of 62 | more warps per SM, more loads in flight |

**q4x's int8-activation GEMV (`gemv_q8r_dp4a_impl<MT>`).** Activations are first quantized by
`quantize_f32_to_q8`: one warp per 32-element block, `amax` by warp max, `d = amax/127`, round-to-nearest and clamp to
±127, giving `xq [T, K]` int8 and `xd [T, K/32]` f32. In the GEMV each lane loads one `int4` of weights (16 int8) and
one `int4` of activations, runs four `__dp4a` into an int32, and does a single
`acc = fmaf(w_scale * x_scale, (float)isum, acc)` per 16 weights. For MT > 1 (verify with 8 or 16 tokens), the 4
warps of a CTA first stage the 512-byte activation tile and 16 scales for all tokens into shared memory once per
K step, cutting activation load traffic by 4x. The template is instantiated per MT (1, 8, 16) so `acc[MT]` stays in
registers. The q4x session counted the inner loop at 6 instructions per 16 weights against 36 for the I2F path.

**qfnx's dispatch (`ops/dense.rs gemv_q8`).** qfnx keeps several kernels and chooses by architecture and T from a
real 3090 bench (`QFNX_DENSE_BENCH=1`): `dp4a_t1` at T = 1; at T >= 2 a "rows" family that reads each weight row once
for all T <= 16 tokens with the same op order as T = 1, so results are bit-identical across T (batch invariant);
INT8 `mma.m16n8k32` for small K or mid-size row counts at T = 4-8; and a deterministic 4-way split-K INT8 MMA for
few-row, long-K matrices (out_proj / o_proj `[2560, 6144]`). Dual and triple variants fuse 2-3 projections that
share one input. An atomics-based split-K (`gemv_q8r_mma_splitk_t8`) exists but is never auto-selected because it is
not run-to-run reproducible.

**Draft heads (q4x, q38x).** `gemv_q8r_subset(_dp4a)` reads only a list of row ids (a 40K-row slice of a 248K vocab)
for a DFlash2 draft head and maps the local argmax back to full-vocab ids. q38x's kernel comment credits the 40K draft
head to HyperQwen's DFlash2 setup ([syv-ai/HyperQwen](https://github.com/syv-ai/HyperQwen); DFlash2:
[inco.ai/blog/dflash2](https://inco.ai/blog/dflash2)).

**llama.cpp `sm_86` shape-specialized planar v2 and 3D in-place MoE repack (`avivsinai/llama.cpp`).** On `Qwen4-35B-A3B` on dual RTX 3090 (`sm_86`), three shape and dispatch gaps showed up when profiling planar `Q8_0` in `llama.cpp`:

- **Half-warp `K=256` (`hc_attn_up`/`hc_ffn_up`, `[256, 8192]`, 80 calls/token):** With 16 int8 per `int4` load, a 32-lane warp covers 512 elements per iteration, so lanes `16..31` sit permanently idle on `K=256`. Switching `K=256` to 16 lanes per row (2 rows per warp, 0-bit-diff reduction) eliminates 50% dead warp lanes.
- **4-warp K-split for `(4096, 2048)` (`ssm_out` / `attn_output`):** 2,048 rows at 4 rows/block yields only 512 blocks; splitting K across 4 warps per row improves wave balance on 82 SMs, whereas K-splitting smaller-`N` shapes regressed from extra reduction overhead and 2x K-unrolling regressed from register pressure (both rejected).
- **Verify-width dispatch (`MMQ_FEW_MIN=9`) and 3D planar MoE:** Keeping dense `Q8_0` on planar `MMVQ` through `n <= 8` instead of handing `n = 5..8` to `mmq-few` avoided ~228 `quantize_mmq_few_q8_1` launches at `pp6`, lifting speculative verify `pp5 +5.13%` (`458.33 -> 481.82 tok/s`) and `pp6 +4.47%` (`521.83 -> 545.18 tok/s`). Extending the same planar repack in-place to 3D routed MoE weight tensors (`[K, N, n_experts]`) accelerated `UD-Q8_K_XL` routed experts without extra VRAM allocation.

## Why it fits the hardware and the model

A 3090 reads 936 GB/s, and a batch-1 dense GEMV moves one byte per weight at Q8_0, so the kernel has to issue wide
aligned loads with many in flight and spend few instructions per byte. Planar layout gives the wide loads; dp4a gives
4 int8 multiply-adds per instruction on sm_61 and later with no conversions. Per-32 activation scales match the
weight block size, so one scale product per block is exact up to the activation rounding. On sm_86 `I2F` is quarter
rate, which is why the FP32-activation path was instruction-bound in q4x's baseline even though dsx's version
reached similar bandwidth by keeping activations FP32 and the weight conversion in registers.

## Results

| Project | Measurement | Conditions |
|---|---|---|
| dsx | Q8 dense GEMVs 22.6 -> 10.6 ms per token | DeepSeek-V4.1-Flash on 2x3090 + i7-12700K, FINDINGS section 5 |
| dsx | gemv_q8r1: +0.4% decode (window 31), exact | teacher-forced eval --decode on the test machine, 1 seq x 1023 steps, defer 3, adapt 8, 2 interleaved rounds; the isolated GEMV bench showed -10 to -30% and overstated it |
| q4x | Q8 baseline 70.5 tok/s M=1, 76.4 with DFlash2, 474 tok/s prefill; ~103-118 tok/s at M=1 after dp4a and other fixes | Qwen4-35B-A3B on 2x3090 |
| q4x | LM head 844 GB/s; Q8R MMA LM head 662 us at 768 GB/s | 3090 |
| qfnx | split-K INT8 MMA 26.95 us vs 34.8-36.8 us (mma / dp4a), [2560, 6144], T = 4-8 | 3090 cold L2 |
| qfnx | MMA 7.9-8.3 us vs rows 9.2-17.7 us for [2560, 640] at T >= 4; split-K 8.3-11.5 vs 9.1-14.2 us for [512-1280, 2560] at T = 4-8 | 3090 cold L2 (the dispatch rules) |
| qfnx | decode T=1 3.40 -> 3.19 ms, draft x4 1.81 -> 1.52 ms, verify T=5 6.50 -> 5.92 ms | local 5090, 16-layer model; integration that also included int8 T16 expert kernels |
| q38x | ~800 GB/s | 3090, from the kernel comment |
| sm52-llama-cpp (`sm_86`) | `pp5` 458.33 -> 481.82 (+5.13%), `pp6` 521.83 -> 545.18 (+4.47%), `tg32` 147.92 -> 149.92 tok/s (`UD-Q4_K_XL`); `UD-Q8_K_XL` `tg32` 104.88 -> 115.95 tok/s (+10.55% w/ BF16 MMVF + Q8 output shard) | 2x RTX 3090 (370 W, PCIe 3.0 x16), Qwen4-35B-A3B, CUDA graphs ON, 0 changed bits across 32.28M logits |
| volta | not built | V100; superseded by fp16 m8n8k4 tensor cores |

The qfnx harvest also quotes 710-780 GB/s for T = 1 Q8 GEMVs on the real 3090; that number was not found in the
current repo docs.

## Tradeoffs and pitfalls

- int8 activations add a quantize launch and a small activation error. q4x later cut `quantize_f32_to_q8` from 151
  to 54 calls per step by emitting int8 activations inline from the producing kernel; dsx's Q6_K work found an
  int8-activation variant only ~3% faster once the kernel was bandwidth-bound.
- Register spills: q4x's T = 16 template spilled `acc[16]` to local memory; keep one register-clean template per M.
- Float-atomic split-K is not reproducible run to run; never auto-select it where determinism matters (qfnx).
- Isolated micro-benchmarks lie on power-capped cards: dsx's GEMV bench hit the 3090's 250 W limit and showed a
  10-30% gain that was +0.4% in real decode. Measure in the engine with interleaved rounds.
- Rows must be 16-byte aligned with K % 32 == 0; odd shapes need padding.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [ggml-org/llama.cpp](<https://github.com/ggml-org/llama.cpp>)
- [avivsinai/llama.cpp](<https://github.com/avivsinai/llama.cpp>)
- [syv-ai/HyperQwen](<https://github.com/syv-ai/HyperQwen>)
- [DFlash 2: Keep drafting parallel](<https://inco.ai/blog/dflash2>)

## Related techniques

- [Q6_K/Q5_K GEMV with lossless bit-plane reorder and byte-permute int-to-float](<./q6k-q5k-plane-reorder-gemv.md>)
- [INT8 mma.sync tensor-core kernels for 2-8 token verify/short batches](<./int8-mma-small-batch-verify-gemm.md>)
- [Multi-token GEMV that reads each weight once for all verify tokens](<./multi-token-gemv-weight-reuse.md>)
- [Split-K factor sizing for decode GEMVs (per architecture, per launch wave count)](<./decode-gemv-split-k-sizing.md>)
- [Deterministic fixed-order reductions instead of float atomics](<../numerics/deterministic-fixed-order-reductions.md>)
- [Batch-invariant GEMM numerics (fixed shapes, pinned algorithms)](<../numerics/batch-invariant-gemm-numerics.md>)
- [Calibrated truncated draft vocabulary head](<../speculative/truncated-draft-vocabulary-head.md>)
- [Producer kernels emit the next GEMV's quantized activations](<../launch-fusion/producer-epilogue-activation-quant.md>)
- [Int8 decode activations with one scale per 256 values](<../numerics/coarse-block-int8-activation-quant.md>)
- [Register caps and smaller per-warp work to raise occupancy class](<../low-level-gpu/launch-bounds-register-cap-occupancy.md>)
- [GPU power cap throttles back-to-back microbenchmarks](<../methodology/gpu-power-cap-throttles-microbenchmarks.md>)
- [dp4a INT8 expert GEMV kernels with staged q8 activations](<../moe/dp4a-int8-expert-kernels.md>)
- [NVFP4 decode GEMV via integer dp4a (E2M1 x 2 as exact int8)](<./nvfp4-dp4a-integer-gemv.md>)
- [Register-dequant grouped expert GEMM on Volta mma.m8n8k4](<./volta-m8n8k4-register-dequant-gemm.md>)
- [Dequantize to F16 then run cuBLAS GEMM for large prefill chunks](<./dequant-then-cublas-prefill.md>)
- [Stage GEMV activations in shared memory vs reading them from global](<./gemv-activation-smem-staging.md>)

<!-- END GENERATED REFERENCES -->
