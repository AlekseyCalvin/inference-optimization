---
id: metal4-msl-cooperative-tensor-compiler-pitfalls
name: Metal 4.1 MSL cooperative_tensor / matmul2d compiler & fast-math pitfalls on Apple10
category: low-level-gpu
secondary_categories:
  - gemm-gemv
  - attention-kernels
summary: "Five concrete Metal 4.1 (Apple10 / MPPTensorOpsTraits.h) shader pitfalls and fixes encountered while building 45 NAX PSOs in mgx: (1) decltype(local_var) fails inside get_destination_cooperative_tensor in non-kernel templates because thread address space is not stripped — use explicit unqualified tensor aliases; (2) threadgroup arrays cannot be declared inside non-kernel inline helpers — declare in the kernel entrypoint and pass down; (3) -INFINITY softmax masks produce NaN under MTLMathModeFast — use finite -1e20f; (4) bfloat4(0.0f) and auto parameters fail MSL compilation — use bfloat4(float4(0.0f)) and template<typename T>; (5) slicing short device buffers into 64-row NAX extents silently reads garbage/NaN (0/15 DFlash-2 acceptance) — zero-pad device buffers to full NAX tile multiples."
hardware:
  - Apple M5 Ultra
hardware_features:
  - Metal 4.1 TensorOps / MPPTensorOpsTraits.h
  - MTLMathModeFast
  - Apple10 NAX matmul2d
model_features:
  - Register-direct NAX GEMMs
  - NAX FlashAttention
  - DFlash-2 bidirectional cross-attention
models:
  - Muse-Glimmer-1.5-30B
bottleneck: correctness
projects:
  - project: mgx
    status: default
    date: 2026-12-19
    result: "Apple M5 Ultra (80-core GPU, Metal 4.1): all 45 Metal 4.1 NAX PSOs compile cleanly and pass golden target parity (0.0898 logit diff), golden DFlash-2 parity (10/15 accepted), and 6/6 live coding/rendering gauntlet."
lineage:
  origin: "Direct compiler and numerical debugging notes from implementing 45 Metal 4.1 NAX kernels (register-direct GEMMs, zero-SMEM FlashAttention, and DFlash-2) in mgx on Apple M5 Ultra."
  credit:
    - mgx contributors
  source_urls:
    - https://github.com/lxe/mgx
  confidence: high
related:
  - apple10-nax-lane-quad-weight-repack-fp16-pipe-register-gemm
  - metal4-nax-zero-smem-kv-lazy-rescale-flash-attention
  - dflash2-splitk-nax-kproj-and-grouped-bidir-attention
  - metal4-nax-cooperative-matmul2d-prefill
---

## What it does

Catalogs five subtle **Metal 4.1 (`air64` / `MPPTensorOpsTraits.h`)** compile-time and runtime numerical pitfalls encountered when authoring templated `matmul2d` / `cooperative_tensor` NAX kernels under `MTLMathModeFast`, together with their verified fixes.

## How it works (Pitfalls & Fixes)

1. **`get_destination_cooperative_tensor<decltype(var)>` fails inside non-kernel templates:**
   - *Symptom:* `MPPTensorOpsTraits.h` fails to instantiate when passing `decltype(a_tensor)` of a local variable inside a templated `inline` helper, because MSL preserves the implicit `thread` address-space qualifier on `decltype` of local variables and the trait specialization does not strip it.
   - *Fix:* Construct explicit unqualified type aliases instead of `decltype` on locals:
     ```metal
     using LeftT  = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>;
     using RightT = decltype(op.template get_right_input_cooperative_tensor<LeftT, half>());
     auto acc = op.template get_destination_cooperative_tensor<LeftT, RightT, float>();
     ```
2. **No `threadgroup` array declarations inside non-kernel `inline` helpers:**
   - *Symptom:* Declaring `threadgroup float smem[...];` inside a shared `template <...> inline void gemm_impl(...)` fails MSL compilation.
   - *Fix:* Declare `threadgroup` arrays in each `kernel void` entrypoint and pass `threadgroup float* smem` as a parameter to the templated helper.
3. **`-INFINITY` softmax masks produce `NaN` under `MTLMathModeFast`:**
   - *Symptom:* In online or lazy-rescaled FlashAttention compiled with `MTLMathModeFast`, a fully masked tile yields `m_new = -INFINITY` and `s - m_new = -INFINITY - (-INFINITY) = NaN`, poisoning the entire output head.
   - *Fix:* Use a finite large negative sentinel (`-1e20f`) for all causal, sliding-window, and padding masks (`exp2(-1e20f) == 0.0f` without `-inf - (-inf)` NaNs).
4. **MSL syntax quirks (`bfloat4(0.0f)` and `auto` parameters):**
   - *Symptom:* `bfloat4(0.0f)` fails to construct a splatted `bfloat4`, and `auto` is rejected in MSL function parameter lists.
   - *Fix:* Use `bfloat4(float4(0.0f))` for zero-splat initialization and `template <typename T>` for generic helper arguments.
5. **Unpadded NAX device tensor extents silently poison attention (`10/15 -> 0/15` acceptance):**
   - *Symptom:* Binding a 16-row `k_blk`/`v_blk` device buffer to a 64-row NAX `extents<int, 128, 64>()` tensor causes `matmul2d` to load uninitialized memory from rows `16..63`. Even when `QK^T` masks those keys to `0`, `0 * NaN` in `V` corrupts `PV`, dropping `verify-dflash` acceptance from `10/15` to `0/15`.
   - *Fix:* Allocate and zero-fill NAX KV scratch buffers to full 64-row multiples (`64` rows for DFlash-2 `k_blk`/`v_blk`, `MAX_CHUNK_M + 48` rows for activation scratch) at engine initialization.

## Results

Applying all five fixes across the Metal 4.1 NAX shader suite in `mgx` enabled clean compilation of all **45 NAX PSOs**, exact target golden parity (`0.0898` max logit diff, Top-1 match), `10/15` golden DFlash-2 acceptance, and **6/6 PASS** on the live coding and rendering gauntlet.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [lxe/mgx](<https://github.com/lxe/mgx>)

## Related techniques

- [Apple10 MatmulLaneQuads load-time weight repack + FP16-pipe zero-SMEM register-direct NAX GEMM](<../gemm-gemv/apple10-nax-lane-quad-weight-repack-fp16-pipe-register-gemm.md>)
- [Zero-SMEM-KV Metal 4.1 NAX FlashAttention with base-2 lazy softmax rescaling and multi-token GQA-16 Q packing](<../attention-kernels/metal4-nax-zero-smem-kv-lazy-rescale-flash-attention.md>)
- [8-SG Split-K NAX kproj and 32x64x128 grouped bidirectional FlashAttention for DFlash-2 drafting](<../speculative/dflash2-splitk-nax-kproj-and-grouped-bidir-attention.md>)
- [Metal 4.1 NAX matmul2d cooperative-tensor prefill GEMMs, grouped MoE, and CSA2 attention on Apple M5 Ultra](<../gemm-gemv/metal4-nax-cooperative-matmul2d-prefill.md>)

<!-- END GENERATED REFERENCES -->
