---
id: sm52-ptx-dp4a-and-hybrid-mmq
name: 8-instruction inline PTX dp4a emulation and hybrid MMQ/cuBLAS dispatch on sm_52
category: low-level-gpu
secondary_categories:
  - gemm-gemv
  - moe
  - prefill-batching
summary: Replace pre-Pascal (sm_52/sm_60) 12-instruction software dp4a emulation (which hits
  half-rate BFE/SHR units on GM200) with 8-instruction inline PTX using PRMT + mov.b32 {h,h} +
  mad.wide.s16 (XMAD.S16.S16 .H1), achieving 1.613x microbench speedup (268.4M exhaustive
  bit-exact checks) and lower register pressure across Q8_0/Q4_K/Q6_K kernels. Pairing it with
  shape-dispatched hybrid MMQ (routed MoE + small dense ne11<=64 via PTX-dp4a MMQ; large dense
  ne11>64 via cuBLAS FP32 SGEMM) lifts Qwen4-35B-A3B pp512 2.12x on GTX TITAN X.
hardware:
  - "GTX TITAN X (Maxwell, sm_52)"
  - "3x GTX TITAN X (Maxwell, sm_52)"
  - "4x GTX TITAN X (Maxwell, sm_52)"
  - "Tesla P100 (sm_60)"
hardware_features:
  - inline PTX prmt.b32 + mad.wide.s16 (XMAD.S16.S16 .H1)
  - no hardware dp4a (pre-sm_61)
  - half-rate BFE and SHR units on GM200
  - cuBLAS FP32 SGEMM fallback for large dense GEMMs
model_features:
  - quantized MoE routed experts (Q4_K / Q5_K / Q6_K / Q8_0)
  - small-batch verify and prefill GEMMs (ne11 <= 64)
models:
  - Qwen4-35B-A3B
  - Qwen3.8-27B
  - Qwen3-Coder-30B-A3B
bottleneck: compute
related:
  - q8-0-planar-dp4a-gemv
  - dp4a-int8-expert-kernels
  - dequant-then-cublas-prefill
  - sm70-volta-port-without-cp-async
  - volta-m8n8k4-register-dequant-gemm
projects:
  - project: "other:sm52-llama-cpp"
    status: adopted
    date: 2026-12-07
    result: "GTX TITAN X (sm_52): 8-inst PTX dp4a microbench 8.744 -> 5.420 ms (1.613x; 1.657x
      4-row hoist), 268,435,456/268,435,456 bit-exact, ptxas CSE reaches 5.37 insts/dp4a (0 BFE,
      0 SHR), regs Q8_0 95->79, Q4_K 122->96, Q6_K 126->98 (STACK:0); hybrid MMQ=4 on Qwen4-35B-A3B
      UD-Q4_K_XL lifted pp512 2.12x to 447.7-450.2 tok/s, 3.5K prefill 408.7-409.0 tok/s, 53K
      prefill +50% (228.7-235.7 tok/s); piecewise 3-regime GEMM on Qwen3.8-27B TP hit 2.42x vs
      cuBLAS at pp16 (69.9 vs 29.0 tok/s) and 1.60x at pp32 (85.2 vs 53.2 tok/s)"
  - project: "other:project-maya-sm52"
    status: measured
    date: 2026-12-11
    result: "3x GTX TITAN X (sm_52), Qwen4-35B-A3B FITQ 4.0 bpw (16.85 GiB VRAM, 4.8 s load,
      token-for-token CPU match): porting Project Maya v1.2.10 to sm_52 with the 8-inst PTX dp4a
      compiled cleanly (--Werror=all-warnings, 0 errors) and measured 31.95 tok/s decode
      (drafting off) / 28.54-29.50 tok/s (mtp+lookup) / 311.8 tok/s pp4k. Crossover negative
      finding: even with 8-inst PTX dp4a, FITQ's dense dp4a inner loop becomes ALU-bound on
      Maxwell (8 insts vs 1 hardware dp4a on sm_61+), so Planar Q8_0/Q6_K llama.cpp ran
      1.71x-2.28x faster (54.54-67.13 tok/s) on the exact same 3x TITAN X hardware"
lineage:
  origin: "Original inline-PTX dp4a lowering and piecewise MMQ/cuBLAS router built and verified on
    GTX TITAN X (GM200, sm_52) in llama.cpp."
  credit:
    - "Aviv Sinai (@avivsinai)"
  confidence: high
  source_urls:
    - "https://github.com/ggml-org/llama.cpp"
    - "https://github.com/avivsinai/llama.cpp"
---

## What it does

Pre-Pascal NVIDIA GPUs (`sm_52` Maxwell and `sm_60` Tesla P100) lack the hardware `__dp4a` instruction introduced in `sm_61`. Standard software emulation in `llama.cpp` unpacks four signed 8-bit lanes with `2 SHR + 6 BFE + 4 XMAD` (12 instructions, ~16 cycles on GM200 because `BFE` and `SHR` execute at half rate), which makes quantized `MMQ` slower than dequant-then-cuBLAS and leaves decode kernels ALU-bound.

This technique replaces software `dp4a` with an 8-instruction inline-PTX sequence (`prmt.b32` sign-extending byte pairs into 16-bit halves, `mov.b32 {h,h}`, and `mad.wide.s16` compiling directly to full-rate `XMAD.S16.S16 .H1`), and pairs it with a three-regime GEMM dispatcher:

- `ne11 <= 6..7`: multi-warp-per-row quantized MMVQ (decode / speculative verify)
- `n_experts > 0 || ne11 <= 64`: PTX-`dp4a` quantized MMQ (routed MoE and small dense prefill)
- large dense `ne11 > 64`: dequantize + cuBLAS FP32 SGEMM (where GM200's full-rate FP32 FMAs beat emulated integer dot products)

## How it works

1. **8-instruction inline-PTX `dp4a`:** Given two packed `int32_t` words `a` and `b` holding four signed bytes each, emit two `prmt.b32` instructions with sign-extension selectors (`0x9180` for bytes 0/1 and `0xb3a2` for bytes 2/3) on each operand to produce two pairs of packed `int16_t` lanes. Split each pair with `mov.b32 {h0, h1}` and accumulate four products into `int32_t c` via `mad.wide.s16`. When `a` is reused across multiple rows in a tiled or hoisted GEMV/MMQ loop, `ptxas` CSE hoists `a`'s two `prmt`s out of the row loop, dropping amortized cost to **5.37 instructions per `dp4a`** with `0 BFE` and `0 SHR`.
2. **Shape-dispatched hybrid MMQ (`MMQ=4`):** Routing *all* matrix multiplies through emulated MMQ regresses large dense `Q8_0` prefill (`pp512` regressed from `277.47` to `264.37 tok/s` when applied unconditionally on `Qwen3-Coder-30B-A3B`), because GM200 has full-rate FP32 `FFMA` throughput that cuBLAS saturates on large dense shapes. Restricting MMQ to routed MoE (`n_experts > 0`, where per-expert token counts are small and dequantizing all active experts wastes bandwidth) and small dense batches (`ne11 <= 64`) captures the full MoE and small-batch win without regressing large dense prefill.

## Why it fits the hardware and the model

GM200 (`sm_52`) executes `PRMT` and `XMAD.S16.S16` at full integer throughput while throttling `BFE`/`SHR` to half rate. Eliminating `BFE`/`SHR` also shrinks live temporaries, cutting register usage across every quantized kernel (`Q8_0` `95 -> 79`, `Q4_K` `122 -> 96`, `Q6_K` `126 -> 98`, `STACK:0`). On MoE models like `Qwen4-35B-A3B`, routed experts have tiny effective batch sizes even during `pp512` prefill, so fused PTX-`dp4a` MMQ avoids materializing dequantized FP32 expert weights in GDDR5.

## Results

Measured on GTX TITAN X (`GM200`, `sm_52`):

| Benchmark | Before | After | Delta |
|---|---:|---:|---:|
| Standalone `dp4a` microbench (`sm_52`) | 8.744 ms | **5.420 ms** | **1.613x** (1.657x 4-row hoist) |
| Exhaustive correctness (`sm_52` HW) | — | **268,435,456 / 268,435,456** | 0 errors (bit-exact) |
| `Qwen4-35B-A3B` `pp512` (hybrid `MMQ=4`) | ~212 tok/s | **447.7-450.2 tok/s** | **2.12x** |
| `Qwen4-35B-A3B` 53K prefill (`MMQ=4`) | ~153 tok/s | **228.7-235.7 tok/s** | **+50%** |
| `Qwen3.8-27B` 3-GPU TP `pp16` vs cuBLAS | 29.0 tok/s | **69.9 tok/s** | **2.42x** |
| `Qwen3.8-27B` 3-GPU TP `pp32` vs cuBLAS | 53.2 tok/s | **85.2 tok/s** | **1.60x** |

Profiling (`nvprof`) on `Qwen4-35B-A3B` `pp512` after `MMQ=4` confirmed a balanced split: **43.7%** MoE `mul_mat_q` and **35.6%** dense cuBLAS.

## Tradeoffs and pitfalls

- **Doubled ALU density exposes marginal Core overclocks:** Because `MMQ=4` raises sustained ALU utilization ~2x during long prefill, a Core overclock (`+115/+100/+125 MHz`) that previously passed 53K verification under lower-ALU kernels hit a voltage/frequency thermal wall at 78 C and produced silent NaNs (`/////` output corruption). Dropping to stock clocks confirmed the kernel was clean (`compute-sanitizer` 0 memcheck / 0 racecheck errors), and re-binning per card (`+85/+75/+100 MHz`) restored 17-digit bit-exact parity across 3-GPU and 4-GPU hosts at 80-81 C.
- **Do not apply emulated MMQ to large dense `Q8_0` prefill:** Always keep `ne11 > 64` dense GEMMs on cuBLAS FP32 SGEMM on `sm_52`.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [ggml-org/llama.cpp](<https://github.com/ggml-org/llama.cpp>)
- [avivsinai/llama.cpp](<https://github.com/avivsinai/llama.cpp>)

## Related techniques

- [Planar repacked Q8_0 decode GEMV with int8 activations and dp4a](<../gemm-gemv/q8-0-planar-dp4a-gemv.md>)
- [dp4a INT8 expert GEMV kernels with staged q8 activations](<../moe/dp4a-int8-expert-kernels.md>)
- [Dequantize to F16 then run cuBLAS GEMM for large prefill chunks](<../gemm-gemv/dequant-then-cublas-prefill.md>)
- [Porting sm_80 kernels to Volta sm_70 (dp4a, no cp.async/bf16)](<./sm70-volta-port-without-cp-async.md>)
- [Register-dequant grouped expert GEMM on Volta mma.m8n8k4](<../gemm-gemv/volta-m8n8k4-register-dequant-gemm.md>)

<!-- END GENERATED REFERENCES -->
