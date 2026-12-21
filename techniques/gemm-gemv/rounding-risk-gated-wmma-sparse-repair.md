---
id: rounding-risk-gated-wmma-sparse-repair
name: Raw-code WMMA with rounding-risk gating and sparse exact-order GEMV repair
category: gemm-gemv
secondary_categories:
  - numerics
  - quant-weights
  - moe
summary: >-
  Use a fast quantized-WMMA bulk path with a cheap rounding-risk screen and sparse exact-order
  repair: Q8_0 runs raw integer codes times BF16 activations in BF16 WMMA with FP32 block scales
  and repairs flagged outputs in strict 128-lane GEMV order; Q4_K iu8 gate/up uses a Kahan probe
  and grouped-pair2 exact repair. Q8_0 prefill owners improve 2.15-4.29x at 64-1024 rows with
  ~3.9% of elements repaired and parent-equivalent outputs; Q4_K iu8-WMMA gate/up flips 0.03% of
  outputs and wins 1.50-1.82x at m=4, with a measured failure floor at m=0.5.
hardware:
  - Radeon 8060S (gfx1151, Strix Halo RDNA3.5 APU)
  - Radeon Pro W7900 (gfx1100) shared kernel target
hardware_features:
  - BF16 WMMA (__builtin_amdgcn_wmma_bf16_16x16x16_bf16_w32_gfx11) and int8/iu8 WMMA
  - raw Q8/Q4 integer weight operands
  - FP32 block scale/min application
  - Kahan-compensated error probe
  - exact-order sparse repair
models:
  - Qwen4Exp / Qwen3.8-Flash-Next (UD-Q4_K_XL, gfx1151)
  - GGUF Q8_0 selected-down and Q4_K selected dual+SiLU gate/up shapes
model_features:
  - quantized prefill GEMV/GEMM at small-to-moderate row counts (64/512/1024 rows)
  - Q8_0 block-32 scales
  - Q4_K block-256 scales/mins
  - output tolerances require strict/parent arithmetic parity on most elements
bottleneck: compute
related:
  - coded-weight-exception-correction
  - tf32-error-bound-rescore-topk
  - int8-mma-small-batch-verify-gemm
  - mmq-int8-tensor-core-gguf-gemm
  - fused-dequant-tiled-prefill-gemm
  - deterministic-fixed-order-reductions
  - match-reference-rounding-points
projects:
  - project: hipengine
    status: default
    date: 2026-09-14
    result: >-
      gfx1151 Q8_0 raw-code BF16 WMMA + rounding-risk-gated sparse repair: selected-down owner at
      64/512/1024 rows 6.522/32.129/61.084 -> 3.034/9.174/14.225 ms (2.15x/3.50x/4.29x), ~3.9% of
      outputs repaired, guarded outputs match the strict parent; 594/594 strict-exact short
      logits/top-1, 780 canonical-base rows exact with exact four-head QSA-prefill grouping,
      516/516 ordered-only 4K rows strict-exact; end-to-end Qwen3.8-Flash-Next UD-Q4_K_XL/BF16 KV
      PP 170.108/177.803/128.991 -> 177.488/186.219/178.630 tok/s (+4.34/+4.73/+38.48%) and TG
      17.505/16.748/10.710 -> 17.497/16.731/10.861 (4K prefill combined with exact QSA-prefill
      grouping, not Q8 alone); dense MMQ not restored
  - project: hipengine
    status: experimental
    date: 2026-09-14
    result: >-
      gfx1151 Q8_0 raw-code BF16 WMMA unguarded block scaling: cuts real-weight owner MSE ~1500x
      but fails the focused model gate (max KL 0.03805); initial worst-case screen repaired 34% of
      outputs and lost the speedup. Diagnostic only, not promoted.
  - project: hipengine
    status: default
    date: 2026-09-07
    result: >-
      gfx1151 Q4_K iu8-WMMA gate/up with Kahan probe + sparse exact repair: risk fraction stable at
      0.25%*m/1 with ~1% repaired at m=4; wins 1.50-1.82x across shapes (1024-row
      2.00/1.91/1.76/1.53x at m=1/2/4/8; 512-row 1.86/1.77/1.67/1.47x; 24/24 safety cases bit-exact
      at m=2/4; 1024-row 1.81-1.97x at m=4 across layers/skewed and 512-row 1.50-1.67x); failure
      floor at layer3 uniform m=0.5, m=1 passes, recommended default multiplier 4; production state
      gate five cases off/on/off exact with 26 calls at p512 and 104 at p4096 and zero decode calls;
      canonical 12-case chunk1024 A/B 72/72 trajectories exact, per-case prefill +7.54%..+9.06%,
      aggregate PP512/1024/4096 +7.602/+8.842/+8.361%, decode neutral, request wall 629.839 ->
      602.595 s (0.95674x); production binds HIPENGINE_QWEN4_EXP_Q4_IU8_EXACT=1
  - project: hipengine
    status: default
    date: 2026-09-08
    result: >-
      Hardened Q4_K iu8 criterion adds a row-level at-risk guard for nonfinite activations and raw
      32-element subblock amax below 2^-80; 20/20 focused tests, 42-row scale sweep zero mismatches
      at m=4, 12/12 full-state cases bit-identical, 72/72 canonical trajectories exact, prefill
      +7.0-8.8% per case
lineage:
  origin: >-
    Original to hipEngine's gfx1151 quantized prefill paths. The raw-code WMMA bulk path, empirical
    rounding-risk screen, Kahan probe and sparse exact-order repair kernels were developed in
    hipEngine for Q8_0 selected-down and Q4_K selected dual+SiLU gate/up; the repair recomputes
    flagged outputs with the existing strict GEMV or grouped-pair2 parent arithmetic rather than
    introducing a new numerical reference.
  credit:
    - shisa-ai/hipEngine contributors
  confidence: high
  source_urls:
    - https://github.com/shisa-ai/hipEngine
    - https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kernels/hip_gfx1100/quant/gguf_q8_0_prefill.hip
    - https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kernels/hip_gfx1100/quant/gguf_q4_k_selected_prefill.hip
    - https://github.com/shisa-ai/hipEngine/blob/main/docs/KERNELS.md
---

## What it does

Exact dequantization to BF16 before WMMA is the reference path, but it spends extra conversions and
instructions on every weight. Keeping raw quantized codes as WMMA operands is faster, yet rounding
the resulting product at a different point can occasionally cross a BF16 output boundary relative
to the strict dequantized product. The idea here is a two-level arithmetic guard: run the fast
quantized WMMA for the bulk, apply a cheap per-element rounding-risk test, and recompute only
flagged outputs in the strict parent's exact reduction order.

Two instances are measured on gfx1151:

- **Q8_0 raw-code BF16 WMMA (selected-down).** Raw Q8 integer codes and original BF16 activations
  feed BF16 WMMA, with the FP32 per-block scale applied after the MMA. An empirical risk screen
  queues vulnerable output indices; those are recomputed with the strict 128-lane GEMV order over
  the same weight row and activations. Unflagged outputs keep the raw-WMMA value.
- **Q4_K iu8-WMMA gate/up (selected dual+SiLU).** Raw Q4_K nibbles are the int8 weight operand and
  activations are split into three int8 residual planes per 32-element block with FP32 scale/min.
  A Kahan-compensated error probe collects at-risk outputs, and a repair kernel recomputes each
  queued index with the grouped pair2 parent's exact arithmetic.

This differs from [coded-weight-exception-correction](<./coded-weight-exception-correction.md>), which corrects exceptional coded-weight
values, and from [tf32-error-bound-rescore-topk](<../numerics/tf32-error-bound-rescore-topk.md>), which rescores top-k logits under a TF32 error
bound. Here the cost scales with the flagged fraction, not with the whole matrix.

## How it works

The shared recipe is: (1) compute the fast WMMA output; (2) run a cheap per-element risk test that
may over-repair but aims not to miss true flips; (3) recompute only flagged elements in the
parent's exact order.

**Q8_0 raw-code BF16 WMMA.** Raw Q8 integer codes and original BF16 activations feed the BF16 WMMA
tile; the FP32 scale of each 32-value block is applied after the MMA. A screen over the product's
distance to the nearest BF16 rounding boundary queues vulnerable output indices, and non-finite
estimates force repair. The repair pass recomputes each queued index with the strict 128-lane GEMV
order over the same weight row and activations, overwriting the published value; unflagged outputs
retain the raw-WMMA result. The unguarded version cuts real-weight owner MSE by roughly 1500x but
still fails the focused model gate (max KL 0.03805), so it is diagnostic only. The first worst-case
screen repaired 34% of outputs and lost the speedup; the retained screen repairs about 3.9% and
keeps the guarded outputs parent-equivalent.

**Q4_K iu8-WMMA gate/up.** Raw Q4_K nibbles form the int8 weight operand. Activations are split
into three int8 residual planes per 32-element block, with FP32 scale/min application; a
Kahan-compensated error probe collects at-risk output indices. The repair kernel recomputes each
queued index with the grouped pair2 parent's exact arithmetic: per-thread K ownership
`k = tid / tid + 128` per 256-block, a 16 -> 1 shuffle wave tree, and a serial wave-0 -> 3
publication sum, overwriting the published BF16 value. A hardened row guard marks a row at risk if
any activation is non-finite or a raw 32-element subblock amax falls below `2^-80`, queueing every
output in that row for exact repair. The risk fraction scales as about `0.25% * m`, and repair cost
grows with row count until it reaches a floor.

A Q5_K sibling uses the same repair pattern in the selected-prefill kernel family, but the measured
evidence here is Q8_0 selected-down and Q4_K selected dual+SiLU gate/up.

## Why it fits the hardware and the model

- **WMMA wants raw integer operands.** On gfx11, BF16 WMMA and int8/iu8 WMMA consume the stored
  integer codes directly and apply block scales in FP32 after the tile, avoiding the conversion and
  instruction overhead of dequantizing every weight to BF16 first. Small-row prefill is
  dequantization/instruction bound, so removing those conversions is the main win.
- **Parent parity is cheap to restore sparsely.** Only outputs whose fast-path rounding lands near
  a BF16 boundary can differ from the strict parent. When that fraction is small (about 3.9% for
  Q8_0; about 1% repaired at the Q4_K default multiplier), recomputing those elements in the
  parent's exact order costs far less than running the exact path for the whole matrix.
- **Exact repair order is already defined by the parent.** The Q8_0 repair follows the strict
  128-lane GEMV order; the Q4_K repair follows the grouped pair2 ownership, wave tree and serial
  publication sum. Reusing those orders means guarded outputs match the strict parent without
  inventing a second numerical contract.
- **The Q4_K risk multiplier trades repair cost against missed flips.** The Kahan probe is empirical
  and its failure floor was located at `m = 0.5`; `m = 1` passes and the default multiplier is 4,
  leaving margin for skewed routing and layer variation. Repair cost still grows with the number of
  rows because the flagged fraction grows with `m` and rows.

## Results

Measured on gfx1151 (Radeon 8060S), Qwen3.8-Flash-Next UD-Q4_K_XL with BF16 KV unless noted.

**Q8_0 raw-code BF16 WMMA + risk-gated repair (selected-down owner):**

| Prompt rows | Recovery GEMV | Guarded raw-code WMMA + repair | Speedup |
| ---: | ---: | ---: | ---: |
| 64 | 6.522 ms | 3.034 ms | 2.15x |
| 512 | 32.129 ms | 9.174 ms | 3.50x |
| 1024 | 61.084 ms | 14.225 ms | 4.29x |

About 3.9% of outputs are repaired. The unguarded version cuts real-weight owner MSE by roughly
1500x but fails the focused model gate with max KL 0.03805; the initial worst-case screen repaired
34% and lost the speedup. Guarded outputs match the strict parent.

| Gate / measurement | Result |
| --- | --- |
| Short numerical gate | 594/594 strict-exact logits/top-1, three repeats, 450 counted guarded dispatches, state/lifecycle pass, 18/18 short free trajectories |
| Canonical base | 780 canonical-base rows exact when combined with exact four-head QSA-prefill grouping |
| Ordered-only 4K gate | 516/516 logits/top-1 strict-exact, three repeats, state gate pass, 240 guarded Q8 dispatches |
| Final timing packet | 108 unique samples / 36 warmups across 12 canonical cases; end-to-end PP 170.108/177.803/128.991 -> 177.488/186.219/178.630 tok/s (+4.34%/+4.73%/+38.48%); TG 17.505/16.748/10.710 -> 17.497/16.731/10.861 |

The 4K prefill gain is the combined guarded-Q8 + exact QSA-prefill grouping result, not Q8 alone;
ordered QSA decode adds +16.09% weighted 4K decode versus the same optimized prefill without
ordered decode. Dense MMQ is not restored: its canonical-depth gate fails at 771/780 top-1.

**Q4_K iu8-WMMA gate/up with Kahan probe + exact repair:**

| Screen / validation | Result |
| --- | --- |
| Risk fraction | Stable at `0.25% * m / 1`; about 1% repaired at `m = 4` |
| Speed at m=4 | 1.50-1.82x across shapes; 1024-row 1.81-1.97x and 512-row 1.50-1.67x in the safety sweep |
| Multiplier sweep, 1024-row | 2.00x / 1.91x / 1.76x / 1.53x at m = 1 / 2 / 4 / 8 |
| Multiplier sweep, 512-row | 1.86x / 1.77x / 1.67x / 1.47x at m = 1 / 2 / 4 / 8 |
| Safety cases | 24/24 bit-exact at m = 2/4 across layers 3/10/26, uniform/skewed routing and rows 512/1024 |
| Failure floor | Layer 3 uniform m = 0.5 misses flips; m = 1 passes; default multiplier 4 |
| Production route | State gate five cases off/on/off exact (full logits, four decode steps, state, full KV; 26 calls at p512 and 104 at p4096, zero decode calls); canonical 12-case chunk1024 A/B 72/72 trajectories exact; per-case prefill +7.54%..+9.06%, aggregate PP512/1024/4096 +7.602%/+8.842%/+8.361%, decode neutral, request wall 629.839 -> 602.595 s (0.95674x) |
| Hardened criterion | Row-level nonfinite/amax<2^-80 guard: 20/20 focused tests, 42-row scale sweep zero mismatches at m=4, 12/12 full-state cases bit-identical, 72/72 canonical trajectories exact, prefill +7.0-8.8% per case |

Production binds `HIPENGINE_QWEN4_EXP_Q4_IU8_EXACT=1` and selects
`selected_dual_wmma_iu8_risk_prefill_bf16_bf16_out` with the strict fallback chain unchanged.
Guarded raw-Q8 WMMA is the production path on gfx1151 for Q8_0; strict mode retains the
dequantize-then-WMMA owner.

## Tradeoffs and pitfalls

- **The rounding-risk screen is empirical, not a universal error bound.** It is validated on the
  tested shapes and models. New quant types or shapes need a risk-screen calibration (risk
  fraction and missed-flip checks against the parent) before enabling, and non-finite/extreme-
  cancellation cases need explicit forcing into repair.
- **A tight screen loses the speedup; a loose one misses flips.** Repairing 34% of outputs erased
  the Q8_0 gain, while the Q4_K chain missed flips at m = 0.5. Keep the default margin and re-check
  the failure floor when changing row counts, routing skew or shapes.
- **End-to-end prefill attribution needs care.** The 4K Q8 end-to-end number is combined with exact
  QSA-prefill grouping (and ordered decode adds a further 16.09% weighted 4K decode). Do not
  attribute the full +38.48% to Q8 alone, and do not infer qualification of dense MMQ or other
  arithmetic families from this guarded leaf.
- **Repair requires keeping the original operands.** Flagged outputs are recomputed from the
  original activations and weights in the parent's order, so the kernel must keep those inputs
  available (or re-read them) and reserve full worst-case risk-queue capacity in request-owned
  scratch.
- **Strict fallback stays.** Q8 strict mode retains dequantize-then-WMMA and Q4_K keeps the strict
  fallback chain. The repaired path is production arithmetic for the qualified profiles, not a
  universal bitwise contract.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine>), [Citation 2](<https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kernels/hip_gfx1100/quant/gguf_q8_0_prefill.hip>), [Citation 3](<https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kernels/hip_gfx1100/quant/gguf_q4_k_selected_prefill.hip>), [Citation 4](<https://github.com/shisa-ai/hipEngine/blob/main/docs/KERNELS.md>)

## Related techniques

- [Handling 12-bit code exceptions: in-fragment patching vs fixer warps vs epilogue](<./coded-weight-exception-correction.md>)
- [Two-pass TF32 block scoring with error-bound rescoring near the top-k cutoff](<../numerics/tf32-error-bound-rescore-topk.md>)
- [INT8 mma.sync tensor-core kernels for 2-8 token verify/short batches](<./int8-mma-small-batch-verify-gemm.md>)
- [llama.cpp-MMQ-style W4A8 int8 tensor-core GEMM for GGUF batches](<./mmq-int8-tensor-core-gguf-gemm.md>)
- [Tiled prefill GEMM that decodes quantized weights into shared-memory tiles](<./fused-dequant-tiled-prefill-gemm.md>)
- [Deterministic fixed-order reductions instead of float atomics](<../numerics/deterministic-fixed-order-reductions.md>)
- [Matching the reference engine's rounding points (SGLang/FA3/Marlin)](<../numerics/match-reference-rounding-points.md>)

<!-- END GENERATED REFERENCES -->
