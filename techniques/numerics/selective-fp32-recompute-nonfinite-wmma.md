---
id: selective-fp32-recompute-nonfinite-wmma
name: Selective FP32 recomputation of non-finite WMMA accumulators
category: numerics
secondary_categories:
  - gemm-gemv
  - quant-weights
summary: "When finite BF16 inputs overflow during FP16 conversion, recompute only the non-finite
  WMMA outputs in FP32. This avoids clipping large activations or changing the rounding of
  unaffected outputs."
hardware:
  - Radeon 8060S (gfx1151, Strix Halo RDNA3.5 APU)
  - AMD Radeon Pro W7900 (gfx1100)
hardware_features:
  - BF16 WMMA
  - FP16 activation narrowing for WMMA operands
  - FP32 fallback path
  - non-finite classification
  - raw Q8 weight dequantization
models:
  - Gemma 4 26B-A4B
  - Qwen3.5-35B-A3B (Ornith Q4_K_M)
model_features:
  - quantized prefill with GeGLU activations
  - BF16 activations can exceed FP16 max (~65504) after GeGLU
  - output must stay finite without changing arithmetic for in-range values
  - raw Q8 weights
  - shapes rows 4/17/33, width 24, dual outputs with opposite-sign scales
  - gfx1151 Q5_K pipelined prefill owner repairs non-finite FP16 operands through the BF16 path
bottleneck: quality
related:
  - fp32-precision-sensitive-intermediates
  - periodic-fp32-fold-low-precision-accumulator
  - match-reference-rounding-points
  - reduced-precision-partials-and-attention-accumulation
  - emulate-reference-precision-without-native-format
  - coded-weight-exception-correction
projects:
  - project: hipengine
    status: default
    date: 2026-10-03
    result: "gfx11 raw-Q8 WMMA prefill: six recorded runner failures reproduced before repair;
      Gemma 4 tiny fixture had finite BF16 GeGLU activations up to ~1.55e7, FP16 narrowing
      produced infinities/NaN accumulators and non-finite logits; post-WMMA finiteness check with
      FP32 recomputation from original activations and raw Q8 weights fixed it with no input clamp
      or fixture scaling and finite accumulators keep prior arithmetic; nine GPU range regressions
      over BF16/F32 inputs and rows 4/17/33, single-output width 24, dual outputs with
      opposite-sign Q8 scales against an independent CPU dequantized oracle (18 passed with the
      runner tests); broader raw-Q8/Gemma suite 163 passed; public LLM.generate() finite-logit test
      passed; kernel identity trace gguf_q8_0_prefill_wmma_kernel<unsigned short, unsigned short,
      16, 16>; labeled a finite-range correctness repair, not a performance claim"
  - project: hipengine
    status: default
    date: 2026-12-19
    result: "gfx1151 raw Q5_K pipelined prefill owner retains the exponent-range test and repairs
      non-finite FP16 operands through the BF16 activation path (production route)"
lineage:
  origin: Original to shisa-ai/hipEngine's gfx11 quantized WMMA prefill work; the repair detects
    non-finite accumulators after narrowed-operand WMMA and recomputes only those outputs in FP32
    from the original operands.
  credit:
    - shisa-ai/hipEngine contributors
  confidence: high
  source_urls:
    - https://github.com/shisa-ai/hipEngine
    - https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kernels/hip_gfx1100/quant/gguf_q8_0_prefill.hip
    - https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kernels/hip_gfx1100/quant/gguf_q4_k_prefill.hip
    - https://github.com/shisa-ai/hipEngine/blob/main/docs/KERNELS.md
---

## What it does

The raw-Q8 BF16 WMMA prefill path converts finite BF16 activations to FP16 so it can use the
WMMA instruction variant. GeGLU outputs can be much larger than FP16's maximum; when an activation
exceeds FP16 range the conversion produces infinity, the WMMA accumulator becomes infinity/NaN,
and the output logits become non-finite.

Two tempting fixes were rejected: clamping the activation changes all results, and scaling the
fixture changes the problem rather than fixing it. The implemented repair leaves the fast path
alone and uses a selective slow path: classify each WMMA accumulator as finite or non-finite,
keep finite results untouched, and recompute only the non-finite outputs in FP32 directly from the
original BF16 activations and raw Q8 weights.

## How it works

1. Run the WMMA path as before, keeping the original BF16 activation vector and raw Q8 weights
   available (or re-reading them for flagged rows).
2. After the WMMA tile, classify each output accumulator as finite or non-finite.
3. For finite accumulators, keep the WMMA result untouched. Their arithmetic is identical to the
   fast path, so in-range values do not change.
4. For non-finite accumulators, recompute that output element or tile in FP32 directly from the
   original BF16 activations and dequantized raw Q8 weights, matching the reference's FP32
   accumulation. The recomputation is rare and runs only on overflowed elements, so the common
   path stays fast and finite outputs keep their prior bits.
5. In the gfx1151 Q5_K pipelined prefill owner, the same idea handles non-finite FP16 operands:
   repair through the BF16 activation path while retaining the exponent-range test.

Reusable ideas: use a post-MMA finiteness classifier as a sparse slow-path trigger, recompute
only non-finite outputs from original operands in FP32 rather than clamping or scaling all
inputs, keep the fast path's finite results untouched, share the repair with other
narrow-operand WMMA owners, and test exponent-range boundaries rather than only random data. This
differs from [fp32-precision-sensitive-intermediates](<./fp32-precision-sensitive-intermediates.md>), which chooses FP32 for specific
intermediates up front, and from [coded-weight-exception-correction](<../gemm-gemv/coded-weight-exception-correction.md>), which corrects coded-weight
representation exceptions.

## Why it fits the hardware and the model

On gfx11, BF16 WMMA with FP16 operand narrowing is faster than the FP32 fallback and produces
reference-close results for in-range activations. Gemma 4 26B-A4B's GeGLU activations can reach
about 1.55e7 in the recorded tiny fixture, far beyond FP16's maximum of 65504, so rare large
activations poison the WMMA accumulators with infinity/NaN. Clamping or rescaling would change
every output and break reference parity; falling back to FP32 for the whole matrix is slow.

The selective repair pays FP32 recomputation only for overflowed output elements while leaving
all finite accumulators bit-identical to the fast path. It also composes with the gfx1151 Q5_K
pipelined owner, where non-finite FP16 operands are repaired through the BF16 activation path
while keeping the exponent-range test. This is a finite-range correctness repair, not a
performance claim.

## Results

| Check | Result |
|---|---|
| Failure reproduction | Six recorded runner failures reproduced before repair |
| Overflow trigger | Gemma 4 tiny fixture had finite BF16 GeGLU activations up to ~1.55e7; FP16 narrowing produced infinities/NaN accumulators and non-finite logits |
| Repair mechanism | Post-WMMA finiteness classification; non-finite accumulators recomputed in FP32 from original BF16 activations and raw Q8 weights; finite accumulators keep prior arithmetic; no input clamp or fixture scaling |
| GPU range regressions | Nine regressions over BF16/F32 inputs, rows 4/17/33, single-output width 24, and dual outputs with opposite-sign Q8 scales against an independent CPU dequantized oracle; 18 passed together with the runner tests |
| Broader suite | 163 passed in the raw-Q8/Gemma GPU kernel regression suite |
| Public generation | `LLM.generate()` test checks finite device logits after native greedy forwards, including four-token prefill |
| Kernel identity trace | `gguf_q8_0_prefill_wmma_kernel<unsigned short, unsigned short, 16, 16>` (identity check, not a timing comparison) |
| Reuse | gfx1151 dense Q8/Q5 pipelined prefill owner retains the exponent-range test and repairs non-finite FP16 operands through the BF16 activation path |

The recorded Gemma 4 runner failures were on the gfx11 raw-Q8 path; the Q5_K reuse is measured on
gfx1151. Production status: kept as the repair path for the raw-Q8 WMMA prefill owner and the
gfx1151 Q5_K pipelined owner. The change is a finite-range correctness repair; no throughput
claim is made.

## Tradeoffs and pitfalls

- **Do not clamp or rescale inputs.** Both change all outputs and break reference parity; the
  repair must recompute only non-finite outputs from the original operands in FP32.
- **Keep finite accumulators untouched.** Recomputing the whole tile in FP32 defeats the fast
  path; the finiteness classifier must gate only the affected outputs.
- **Test exponent-range boundaries.** Random data does not reliably produce activations above
  FP16 range; cover BF16/F32 inputs, rows 4/17/33, non-tile-aligned width 24, and dual outputs
  with opposite-sign scales against an independent CPU oracle.
- **Original operands must remain available.** The repair needs the original activations and raw
  Q8 weights (or a way to re-read them); buffer lifetime and register/shared-memory pressure must
  allow the slow path without changing the fast path's arithmetic.
- **The slow path is rare but must be finite-safe.** Keep classification and recomputation local
  to flagged outputs and ensure no NaN propagates through reductions or epilogues.
- **Reuse needs the same range test.** Other narrow-operand WMMA owners (for example the gfx1151
  Q5_K FP16 path) must retain their exponent-range test and verify the BF16 repair path before
  relying on it.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine>), [Citation 2](<https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kernels/hip_gfx1100/quant/gguf_q8_0_prefill.hip>), [Citation 3](<https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kernels/hip_gfx1100/quant/gguf_q4_k_prefill.hip>), [Citation 4](<https://github.com/shisa-ai/hipEngine/blob/main/docs/KERNELS.md>)

## Related techniques

- [Keeping precision-sensitive intermediates in FP32 in a BF16 engine](<./fp32-precision-sensitive-intermediates.md>)
- [Periodic FP32 fold of a reduced-precision accumulator](<./periodic-fp32-fold-low-precision-accumulator.md>)
- [Matching the reference engine's rounding points (SGLang/FA3/Marlin)](<./match-reference-rounding-points.md>)
- [BF16/FP16 partial sums and FP16 attention accumulation under precision rules](<./reduced-precision-partials-and-attention-accumulation.md>)
- [Emulating the reference model's FP8/bf16 rounding on GPUs that lack the format](<./emulate-reference-precision-without-native-format.md>)
- [Handling 12-bit code exceptions: in-fragment patching vs fixer warps vs epilogue](<../gemm-gemv/coded-weight-exception-correction.md>)

<!-- END GENERATED REFERENCES -->
