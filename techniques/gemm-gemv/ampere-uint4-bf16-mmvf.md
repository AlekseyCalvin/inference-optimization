---
id: ampere-uint4-bf16-mmvf
name: Vectorized 128-bit uint4 BF16 MMVF with 2-rows-per-warp reuse on Ampere (sm_86)
category: gemm-gemv
secondary_categories:
  - low-level-gpu
  - quant-weights
summary: Generic BF16xF32 mat-vec kernels in llama.cpp issue 32-bit nv_bfloat162 loads with one
  256-thread block per row and shared-memory barriers, leaving Ampere GDDR6X bandwidth underutilized
  on BF16-heavy quants like UD-Q8_K_XL (where 70.6% of active weights are BF16). Replacing the
  Ampere+ path with 128-bit uint4 loads (8 BF16 elements per __ldg unpacked via shift/mask),
  4 warps per block (1 or 4 warps per row by grid fill), and a 2-rows-per-warp kernel for n=2..3
  (extending MMVF over Ampere MMA MMF for small verify widths) lifts Qwen4-35B-A3B UD-Q8_K_XL by
  +5.5% standalone and +10.55% combined with planar Q8_0 MoE and Q8_0 output sharding (104.88 ->
  115.95 tok/s raw; 149-175 tok/s live).
hardware:
  - RTX 3090 (sm_86)
  - 2x RTX 3090 (sm_86)
hardware_features:
  - 128-bit coalesced global loads (uint4 / float4)
  - read-only texture cache (__ldg)
  - warp-level shuffle reduction without shared memory
model_features:
  - BF16 dense projections (attention QKV/O, GDN, hyper-connections) in mixed-precision quants
  - small-batch decode and speculative verify widths (n = 1..3)
  - fused GLU (SwiGLU/GeGLU) and bias epilogues
models:
  - Qwen4-35B-A3B
bottleneck: memory bandwidth
related:
  - q8-0-planar-dp4a-gemv
  - vector-width-global-accesses
  - multi-token-gemv-weight-reuse
  - decode-gemv-split-k-sizing
  - small-n-bf16-mma-gemv
  - exact-fp32-router-ffma-tiny-m
projects:
  - project: "other:sm52-llama-cpp"
    status: adopted
    date: 2026-12-12
    result: "2x RTX 3090 (sm_86), Qwen4-35B-A3B UD-Q8_K_XL (70.6% BF16 dense / 23.5% Q8_0 MoE):
      128-bit uint4 BF16 MMVF + rpw=2 for n=2..3 lifted tg32 +5.48% and pp3 +3.11% standalone;
      combined with 3D in-place planar Q8_0 MoE and Q8_0 LM-head row sharding lifted raw tg32
      +10.55% (104.88 -> 115.95 tok/s), pp6 +7.5% (384.73 -> 413.66 tok/s), and live SAM+MTP
      serving to 149.3-175.4 tok/s (65K ctx, vision); 0 changed bits across 32.28M logits and
      241/241 test-backend-ops PASS. Applying the same float4 path to F32 MoE router GEMVs was
      rejected for Q4_K_XL due to occasional top-k tie flips from FP32 summation re-ordering."
lineage:
  origin: Original Ampere (sm_86) BF16 MMVF kernel and n=1..3 dispatch heuristic developed and
    verified on 2x RTX 3090 in a llama.cpp fork.
  credit:
    - "Aviv Sinai (@avivsinai)"
  confidence: high
  source_urls:
    - https://github.com/ggml-org/llama.cpp
    - https://github.com/avivsinai/llama.cpp
---

## What it does

In mixed-precision dynamic quants such as `UD-Q8_K_XL` for `Qwen4-35B-A3B`, a weight-type audit shows that **70.6%** of active per-token weight traffic (`3.214 GB`) is `BF16` dense projections (`attn`, `gdn`, `hc`), while routed `Q8_0` experts are `23.5%` (`1.070 GB`) and the `Q8_0` LM head is `540.3 MB`. Yet `llama.cpp`'s generic `mul_mat_vec_f` kernel loads `BF16` weights as 32-bit `nv_bfloat162` pairs, assigns one 256-thread block per output row with a shared-memory barrier reduction, and hands `n >= 2` off to Tensor-Core `MMF` on Ampere even when `n = 2..3` is still strictly memory-bandwidth bound.

This technique introduces a dedicated 128-bit vectorized `BF16 x F32` MMVF kernel family for NVIDIA Ampere+ (`sm_80+`):

- **128-bit `uint4` weight loads + bit-shift FP32 unpack:** Each lane loads 8 `BF16` weights per `__ldg(uint4)` and unpacks them to FP32 via `__uint_as_float(u << 16)` and `__uint_as_float(u & 0xFFFF0000u)`, paired with two `float4` loads of the FP32 activation vector.
- **Adaptive warp mapping (`wpr=1`, `wpr=4`, `rpw=2`):**
  - Default `n = 1` (and large grids): 1 warp per row, 4 warps per 128-thread block, warp-shuffle reduction with **zero shared memory and zero `__syncthreads()`**.
  - Low-row, long-K shapes (`total_rows < 16 * nsm && ncols >= 1024`, e.g., `ssm_out` / `attn_output`): 4 warps per row (`wpr=4`) to keep all 82 SMs on an RTX 3090 occupied.
  - Small batches (`n = 2..3`, unfused, full grids): 2 rows per warp (`rpw=2`) sharing each `float4` activation load across 2 rows with zero shared memory, beating Ampere MMA `MMF` on `sm_86`.

## How it works

1. **Alignment and eligibility checks:** Require `ncols >= 128`, `ncols % 8 == 0`, 16-byte alignment on `x` (and `fusion.gate` if present), `y`, and row/channel/sample strides (via `ggml_cuda_is_aligned(src0, 16)`), and `ids == nullptr`. Non-matching shapes fall back cleanly to the generic `mul_mat_vec_f` kernel.
2. **Vectorized inner loop:** Each lane strides across `ncols / 8` `uint4` chunks by `32 * wpr`, issuing one 128-bit weight read and two 128-bit activation reads per output column `j in [0, ncols_dst)`, accumulating with `fmaf`.
3. **Fused GLU and bias epilogues:** For `ncols_dst == 1`, an instantiated `has_fusion = true` path fuses `x_bias`, `gate` mat-vec (`uint4`), `gate_bias`, and `SwiGLU` / `GeGLU` / `SwiGLU_OAI` / `SwiGLU_CLAMP` directly into the warp reduction epilogue.
4. **Ampere dispatch threshold (`ne11 <= 3`):** In `ggml_cuda_should_use_mmvf`, extend the `GGML_TYPE_BF16` Ampere MMA cutoff from `ne11 == 1` to `ne11 <= 3` (scoped to `cc < GGML_CUDA_CC_ADA_LOVELACE` so Ada/Hopper/Blackwell MMA cutoffs remain untouched unless separately measured).

## Why it fits the hardware and the model

On RTX 3090 (`sm_86`, 82 SMs, 936 GB/s peak GDDR6X, ~795-802 GB/s sustained), 128-bit `LDG.E.128` transactions cut load instruction count by 4x compared to 32-bit `nv_bfloat162` loads, while eliminating 256-thread block barriers removes tail-sync bubbles across thousands of narrow dense rows (`hc_attn_up`, `attn_qkv_gate`, `ssm_in`). Unpacking `BF16` via integer shift/mask avoids extra conversion stalls and feeds Ampere's dual-issue FP32 FMA pipes directly.

## Results

Measured on 2x RTX 3090 (`sm_86`, PCIe 3.0 x16 CPU root ports, 370 W power limit, `-sm layer -ts 1/1 -fa 1`, CUDA graphs ON) running `Qwen4-35B-A3B` (`UD-Q8_K_XL`, `r = 5` reps):

| Config | `pp3` (tok/s) | `pp6` (tok/s) | `pp512` (tok/s) | `tg32` (tok/s) | Delta (`tg32`) |
|---|---:|---:|---:|---:|---:|
| Baseline (`r24`, generic `mmvf.cu`) | 239.69 | 384.73 | 3,741.0 | 104.88 | — |
| + `uint4` BF16 MMVF (`wpr=1/4`, `rpw=2` for `n=2..3`) + 3D planar `Q8_0` MoE | 245.55 | 404.74 | 3,832.6 | 111.85 ± 0.45 | **+6.65%** |
| + `Q8_0` LM head row-sharding across 2 GPUs | **253.50** | **413.66** (+7.5%) | **3,846.2** | **115.95 ± 0.54** | **+10.55%** |

Standalone ablation of `uint4` BF16 MMVF (`n=1..3` with `rpw=2`) on `UD-Q8_K_XL` measured **+5.48% `tg32`** and **+3.11% `pp3`**, with **241/241 `test-backend-ops` PASS**, **0 `compute-sanitizer` memcheck errors**, and **0 changed bits** across 32,281,600 full-vocab logits (graphs OFF and ON). Live speculative serving (`SAM+MTP`, 65K ctx, vision) reached **149.30 tok/s** (`cpp_algo`), **175.37 tok/s** (`code_edit_json`), and **157.94 tok/s** (`hebrew`) at full 8-bit weights.

## Tradeoffs and pitfalls

- **Do not apply the same `float4` summation order to `F32` MoE router GEMVs without verifying router stability (negative result):** Extending the 128-bit `float4` kernel to `GGML_TYPE_F32` changed floating-point reduction order on the tiny 256-expert `F32` MoE router (`ne01 = 256`), causing occasional top-k tie flips on `Qwen4-35B-A3B` `UD-Q4_K_XL` that slightly altered greedy speculative trajectories without improving `Q4` throughput. Restricting the kernel to `BF16` preserves exact router decisions (see also [exact-fp32-router-ffma-tiny-m](<./exact-fp32-router-ffma-tiny-m.md>)).
- **Scope `ne11 <= 3` to Ampere (`sm_80`/`sm_86`) unless measured on newer architectures:** Ada (`sm_89`), Hopper (`sm_90`), and Blackwell (`sm_120`) have higher Tensor-Core-to-bandwidth ratios where `MMF` may already win at `n = 2..3`.
- **16-byte alignment requirement:** Sub-tensors or views with non-16-byte-aligned row strides must fall back to the generic 32-bit `nv_bfloat162` path.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [ggml-org/llama.cpp](<https://github.com/ggml-org/llama.cpp>)
- [avivsinai/llama.cpp](<https://github.com/avivsinai/llama.cpp>)

## Related techniques

- [Planar repacked Q8_0 decode GEMV with int8 activations and dp4a](<./q8-0-planar-dp4a-gemv.md>)
- [Vector-width global loads and stores (LDG.128 / st.global.v4)](<../low-level-gpu/vector-width-global-accesses.md>)
- [Multi-token GEMV that reads each weight once for all verify tokens](<./multi-token-gemv-weight-reuse.md>)
- [Split-K factor sizing for decode GEMVs (per architecture, per launch wave count)](<./decode-gemv-split-k-sizing.md>)
- [Small-N BF16 tensor-core GEMVs (8-warp, coalesced, zero-atomic split-K)](<./small-n-bf16-mma-gemv.md>)
- [FP32 CUDA-core FFMA router GEMV for tiny batches](<./exact-fp32-router-ffma-tiny-m.md>)

<!-- END GENERATED REFERENCES -->
