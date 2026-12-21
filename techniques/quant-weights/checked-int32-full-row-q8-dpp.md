---
id: checked-int32-full-row-q8-dpp
name: Checked int32 / full-four-row dense Q8_0 DPP specialization with complete-range admission
category: quant-weights
secondary_categories:
  - gemm-gemv
  - low-level-gpu
summary: Register a dense Q8_0 DPP sibling that narrows weight, activation and output address
  intermediates to int32 and removes per-row validity control for complete four-row groups, only
  after host-side division-first signed-int32 admission proves every byte range and grid product
  fits; keep generic DPP for tails/overflow/decode. On gfx1151 Qwen4Exp rows 512-4096, the checked
  owner improved 1.188-1.506x (geomean 1.414x) with bit-identical outputs, while a checked-int32
  Q4_K selected-WMMA narrow sibling lost to its wide parent.
hardware:
  - Radeon 8060S (gfx1151, Strix Halo RDNA3.5 APU)
hardware_features:
  - 32-bit address intermediates
  - complete four-row groups
  - DPP wave reductions
  - host-side signed-int32 range admission
model_features:
  - dense Q8_0 GGUF projections
  - rows 512-4096 prefill
  - Qwen4Exp UD-Q4_K_XL
models:
  - Qwen4Exp / Qwen3.8-Flash-Next UD-Q4_K_XL (gfx1151)
bottleneck: compute
related:
  - 32-bit-index-and-address-arithmetic
  - q8-0-planar-dp4a-gemv
  - hy4-single-plane-int8-activation-panel
  - rounding-risk-gated-wmma-sparse-repair
  - gfx1151-selected-t16-chunk8-decode
  - gfx1151-dense-prefill-wmma-schedules
projects:
  - project: hipengine
    status: default
    date: 2026-09-01
    result: "gfx1151 Qwen4Exp UD-Q4_K_XL, layers 0/22, eight dense projection tensors, rows 512/1024/4096, 20 counterbalanced synchronized pairs: all 48 medians and both order strata improved 1.188-1.506x, geomean 1.414x (29.2% less operation time); static instructions 872 -> 703, DPP publication unchanged, outputs matched; natural-input owner screen 594 captures: complete-owner ratios 1.454x/1.458x at p512/p1024 and 1.466-1.467x at p4096 (geomean 1.463x), bit-for-bit identical; complete-engine prefill 322.442 -> 336.954 tok/s (+4.50%), decode 16.211 -> 16.409 (+1.22%), client wall 493.845 -> 481.402 s; cooled production wall 457.017 -> 447.633 s (-2.05%)"
lineage:
  origin: Original to shisa-ai/hipEngine's Qwen4Exp dense-Q8 prefill work; the checked leaf
    narrows address math and skips per-row validity control only after host admission proves the
    complete four-row ranges fit signed int32.
  credit:
    - shisa-ai/hipEngine contributors
  confidence: high
  source_urls:
    - https://github.com/shisa-ai/hipEngine
    - https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kernels/hip_gfx1100/quant/gguf_k_gemv.py
    - https://github.com/shisa-ai/hipEngine/blob/main/hipengine/runtime/gguf_linear.py
    - https://github.com/shisa-ai/hipEngine/blob/main/docs/QWEN4EXP-OPTIMIZATION-LEDGER.md
---

## What it does

A dense Q8_0 DPP projection on gfx1151 is address/instruction-heavy: 64-bit index arithmetic and
per-row validity checks cost instructions on every prefill row. For complete four-row groups whose
byte ranges and grid products fit signed int32, a separately registered checked sibling narrows
weight, activation and output address intermediates to int32 and removes the per-row validity
control. It is admitted only after host-side, division-first signed-int32 checks prove the complete
range; generic DPP remains the tail, overflow and decode parent. The same narrowing did not help a
Q4_K selected-WMMA kernel, where surrounding packing/scatter/repair/SiLU dominated.

## How it works

- **Division-first range admission.** `q8_0_coltile_checked_int32_admissible` checks the complete
  byte ranges and grid products before dispatch using division-first bounds, so an overflow cannot
  be hidden by a multiplication that wraps. The checked leaf is selected only for declared dense
  Q8_0 geometries and rows 512-4096.
- **Full-four-row specialization.** Complete four-row groups need no per-row validity control; the
  kernel narrows weight, activation and output address intermediates to int32 and keeps DPP wave
  publication unchanged. Tails, overflow cases and decode use the plain DPP parent.
- **Registration and fallback.** The checked variant is a separate registry entry with its own
  declared shapes; `gguf_linear.py` prefers it only when qualified and falls back to plain DPP.
  Static instructions fell 872 -> 703, with outputs bit-identical before/after each timing loop.
- **Measure with a balanced harness.** Four consecutive full-load canonical runs degraded
  monotonically regardless of arm; cross-process single-arm comparisons could not resolve sub-3%
  effects. Use idle-settled runs, a same-session reference arm or a same-residency balanced A/B
  harness.

## Why it fits the hardware and the model

On gfx1151, prefill rows 512-4096 are compute-bound enough that instruction count and address math
matter, while decode is bandwidth-bound and small-row/tail paths need generic checks. Narrowing to
int32 cuts static instructions and speeds the complete four-row owner without changing arithmetic
or output bits. The negative Q4_K contrast is equally important: the Q4_K narrow-index kernel kept
the same 24-VGPR allocation bucket (207 vs 211 VGPR), saved only ~52 static instructions, and lost
in every natural median because surrounding packing/scatter/repair/SiLU dominated the operation.

## Results

| Measurement | Result |
|---|---|
| Qwen4Exp eight dense Q8_0 tensors, rows 512/1024/4096, 20 balanced pairs | all 48 medians and both order strata improved 1.188-1.506x; geomean 1.414x (29.2% less operation time) |
| Static instructions / DPP publication | 872 -> 703; DPP publication unchanged; outputs matched |
| Natural-input owner screen, 594 captures | complete-owner ratios 1.454x/1.458x at p512/p1024, 1.466-1.467x at p4096; geomean 1.463x; bit-for-bit identical |
| State gate | 12 canonical cases, 16 decode steps, 3,564 candidate calls; exact prefill/decode logits, recurrent/layout state, full KV bytes, token IDs, repeat determinism, zero teardown allocations |
| Complete-engine diagnostic | prefill 322.442 -> 336.954 tok/s (+4.50%), decode 16.211 -> 16.409 (+1.22%), client wall 493.845 -> 481.402 s |
| Cooled production path | wall 457.017 -> 447.633 s (-2.05%); prefill 294.68 -> 308.43 / 320.15 -> 335.63 / 327.42 -> 340.24 tok/s at p512/p1024/p4096; decode flat |
| Negative Q4_K selected dual-WMMA narrow sibling | lost all 18 natural medians by +0.089% to +0.474% (aggregate +0.276%); complete operation 15.793952 -> 15.819134 ms (+0.159%) because packing/scatter/repair/SiLU dominate; wide parent kept |

## Tradeoffs and pitfalls

- **Admission must be complete-range and overflow-safe.** A multiplication-first check can wrap;
  division-first bounds prove the whole range before dispatch. Keep the generic parent for tails,
  overflow and decode.
- **Narrowing only helps when the owner is instruction/address-bound.** In the Q4_K contrast the
  resource bucket did not change and surrounding work dominated; do not apply the pattern blindly.
- **Measure under balanced conditions.** Host drifts 1.5-3% per run under sustained load; use
  idle-settled runs or a same-residency reference arm.
- **Keep bit identity.** The checked leaf must match the parent outputs bit-for-bit; this is not a
  relaxed-precision route.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine>), [Citation 2](<https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kernels/hip_gfx1100/quant/gguf_k_gemv.py>), [Citation 3](<https://github.com/shisa-ai/hipEngine/blob/main/hipengine/runtime/gguf_linear.py>), [Citation 4](<https://github.com/shisa-ai/hipEngine/blob/main/docs/QWEN4EXP-OPTIMIZATION-LEDGER.md>)

## Related techniques

- [32-bit index and address arithmetic with host-checked bounds](<../low-level-gpu/32-bit-index-and-address-arithmetic.md>)
- [Planar repacked Q8_0 decode GEMV with int8 activations and dp4a](<../gemm-gemv/q8-0-planar-dp4a-gemv.md>)
- [Hy4 single-plane int8 activation quantization and shared 16-column Q8 panel layout for WMMA prefill and decode](<./hy4-single-plane-int8-activation-panel.md>)
- [Raw-code WMMA with rounding-risk gating and sparse exact-order GEMV repair](<../gemm-gemv/rounding-risk-gated-wmma-sparse-repair.md>)
- [gfx1151 T16 selected/dense decode owners with 8-consecutive-K chunks and 16 output columns per wave](<./gfx1151-selected-t16-chunk8-decode.md>)
- [gfx1151 dense prefill WMMA schedules: 128/256-row Q5_K/Q6_K tiles and 256x64 NemoChonk tiles](<../gemm-gemv/gfx1151-dense-prefill-wmma-schedules.md>)

<!-- END GENERATED REFERENCES -->
