---
id: w8a16-rowtile-trunk-and-lm-head
name: Per-channel W8A16 dense trunk and LM head with bitwise rowtile verification
category: quant-weights
secondary_categories:
  - gemm-gemv
  - speculative
  - numerics
summary: Quantize dense BF16 trunk projections and the large draft LM head to per-output-channel
  symmetric INT8 weights with BF16 activations, route 1-4 rows through a W8 lowp kernel and its
  bitwise rowtile4 sibling, keep BF16 above four rows, and match the one-row reduction order so
  greedy AR and exact MTP verification stay token-identical; on gfx1151 NemoChonk AR decode rose
  18.2 -> 25.5 tok/s and quality stayed inside the NLL gate.
hardware:
  - Radeon 8060S (gfx1151, Strix Halo RDNA3.5 APU)
hardware_features:
  - per-output-channel INT8 weight storage with BF16 activations
  - 128-thread per-row reduction order
  - uint4/uint2 vector loads with scalar fallbacks
  - 128x64 and 256x64 WMMA prefill tiles
model_features:
  - BF16 dense trunk projections
  - 262K-vocabulary BF16 LM head used for greedy AR and MTP draft argmax
  - 1-4 row decode and exact speculative verification
  - strict profile retains the BF16 trunk
models:
  - NemoChonk-Nano-95B-A7B-Preview (gfx1151)
bottleneck: memory bandwidth
related:
  - qad-fractional-q4-g256-w4a8-unpack
  - screened-lm-head-exact-argmax
  - deterministic-multiblock-argmax-lowest-index
  - match-reference-rounding-points
  - decode-gemv-split-k-sizing
  - per-format-kernel-specialization
  - gfx1151-dense-prefill-wmma-schedules
projects:
  - project: hipengine
    status: default
    date: 2026-12-17
    result: "gfx1151 NemoChonk real checkpoint (59.8 GB loaded, 24 greedy tokens, prompt 'The capital of France is'): W8 dense trunk default raised AR 1.321 -> 0.941 s (18.2 -> 25.5 tok/s); MTP adaptive 30.1 -> 28.1 tok/s on that prompt while matching AR token-for-token at every depth; four prompts AR 22.4-25.5 tok/s, adaptive MTP 24.9-31.7 tok/s (1.10x-1.35x over AR); model load 57.7 -> 71.6 s including 9.9 s one-time quantization"
  - project: hipengine
    status: default
    date: 2026-12-17
    result: "Quality vs BF16 strict on gfx1151: gold-text mean NLL 0.815505 -> 0.817183 (+0.001677, limit +0.005), worst category mixed_ja_en +0.007742 (limit +0.02); long retrieval 16/16 both arms, delta NLL -0.000026; combined 3,267 tokens delta NLL +0.001630, top-1 agreement 98.56%"
lineage:
  origin: Original to shisa-ai/hipEngine's NemoChonk gfx1151 work; the dense trunk and draft
    LM head share a per-output-channel symmetric W8A16 layout with a rowtile4 kernel that preserves
    the single-row reduction order for exact MTP verification.
  credit:
    - shisa-ai/hipEngine contributors
  confidence: high
  source_urls:
    - https://github.com/shisa-ai/hipEngine
    - https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kernels/hip_gfx1100/quant/w8a16_linear.hip
    - https://github.com/shisa-ai/hipEngine/blob/main/hipengine/runtime/nemochonk_device.py
    - https://github.com/shisa-ai/hipEngine/blob/main/docs/model-cards/MODEL-NEMOCHONK.md
---

## What it does

NemoChonk's dense trunk projections and 262K-vocabulary LM head are stored in BF16, but decode
and exact MTP verification touch only one to four token rows at a time. Streaming BF16 weights
for those rows is bandwidth-bound and leaves the GPU reading twice the bytes needed. Quantizing
the dense trunk and a draft LM-head copy to per-output-channel symmetric INT8 (W8A16) halves
those reads while keeping BF16 activations and FP32 accumulation. A rowtile4 kernel computes four
rows with the same per-row accumulation and reduction order as the one-row lowp kernel, so AR
decode and exact speculative verification remain token-identical. Rows above four keep the BF16
fallback; the direct `strict` profile retains the BF16 trunk for comparison and quality gates.

## How it works

- **Per-output-channel symmetric INT8 weights.** At load, each dense BF16 projection and the
  draft LM head are converted to one signed INT8 row plus a per-output-channel scale. The LM
  head is kept as a separate W8 copy for MTP draft argmax; the full-precision head remains for
  sampled rows and strict execution.
- **One-row lowp and bitwise rowtile4.** `w8a16_linear_bf16_lowp_out` owns one row with a
  128-thread reduction. `w8a16_rowtile4_out_bf16` extends that ownership to four rows with the
  same per-row K order and tree, so rows 1-4 are bitwise identical to the lowp kernel on ragged
  and aligned shapes. The operator gate bounds relative L2 against float64-dequantized weights at
  `<= 8e-3`, the BF16-operand precision class.
- **Vectorized loads without changing the tree.** Hidden BF16 rows load through `uint4` vectors
  and INT8 weights through `uint2` vectors where aligned, with scalar fallbacks for widths not
  divisible by eight. Each thread's K ownership, FMA order and reduction tree are preserved.
- **Prefill tiles.** Wide outputs use W8 128x64 or 256x64 WMMA prefill tiles with int8 vector
  staging, hoisted per-output scales and a coalesced epilogue; narrow or short outputs keep the
  32x64 tile. BF16 dense projections use 128x64 and 256x64 tiles when no W8 copy exists.
- **Route selection.** The generator builds weights with `use_w8_trunk=True` by default; the
  direct `execution_profile="strict"` keeps BF16. Rows 1-4 use the W8 lowp/rowtile route, and
  wider rows use the W8 prefill tile or BF16 fallback according to shape.

## Why it fits the hardware and the model

On gfx1151, decode is bandwidth-bound on the 59.8 GB checkpoint's dense weights and 1.61 GB LM
head. W8 halves the bytes for the dense trunk and draft head without changing activation
precision; the rowtile4 kernel keeps the exact reduction order needed because MTP verifies
against AR token-for-token. The same layout feeds prefill WMMA tiles, so the quantized copy is
not a decode-only island. Quality evidence is checked against the retained BF16 strict artifact
on the gold corpus and long-retrieval prompts rather than assumed from the format.

## Results

| Measurement (gfx1151, NemoChonk real checkpoint) | Result |
|---|---|
| AR decode, 24 greedy tokens, prompt "The capital of France is" | 1.321 -> 0.941 s (18.2 -> 25.5 tok/s) |
| MTP adaptive, same prompt | 30.1 -> 28.1 tok/s; matched AR token-for-token at every depth |
| Four 24-token prompts | AR 22.4-25.5 tok/s; adaptive MTP 24.9-31.7 tok/s (1.10x-1.35x over AR) |
| Model load | 57.7 s strict BF16 -> 71.6 s W8 default (9.9 s one-time quantization) |
| Gold-text mean NLL vs BF16 strict | 0.815505 -> 0.817183 (+0.001677, limit +0.005) |
| Combined quality corpus (3,267 tokens) | delta NLL +0.001630; top-1 agreement 98.56% (diagnostic) |
| Long retrieval (4 prompts, 91 gold tokens) | 16/16 both arms; delta NLL -0.000026 |

Operator tests match rowtile4 to lowp bitwise and stay within the BF16 relative-L2 bound against
float64. The default W8 prefill tiles later improved real-checkpoint prefill by another 1.6-2.0%
at 512/1024/4096 tokens with identical AR and MTP token IDs.

## Tradeoffs and pitfalls

- **The W8 greedy continuation differs from BF16 strict.** W8 is a production quality class, not
  an exact copy; MTP matched AR within W8, while strict BF16 remains the oracle. Do not claim
  cross-precision token identity.
- **Rowtile4 must preserve the one-row reduction order.** A faster four-row tree that reassociates
  the sum breaks exact MTP verification even if its average error is smaller.
- **Rows above four fall back to BF16.** The trunk quantizes only the decode band; do not read a
  W8 prefill tile as evidence that the BF16 trunk was removed.
- **Loading cost.** Quantization adds roughly 10 s of one-time load work; measure it when
  comparing startup or small-model serving.
- **Vector alignment.** Keep scalar fallbacks and test unaligned hidden sizes; the vector path is
  an optimization over the same per-thread ownership, not a new arithmetic contract.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine>), [Citation 2](<https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kernels/hip_gfx1100/quant/w8a16_linear.hip>), [Citation 3](<https://github.com/shisa-ai/hipEngine/blob/main/hipengine/runtime/nemochonk_device.py>), [Citation 4](<https://github.com/shisa-ai/hipEngine/blob/main/docs/model-cards/MODEL-NEMOCHONK.md>)

## Related techniques

- [Meta QAD FRAC_Q4_G256 W4A8 unpack with precomputed group-256 activation sums](<./qad-fractional-q4-g256-w4a8-unpack.md>)
- [Low-precision screened lm_head with exact rescoring of survivors (Q80P bit-planes, INT8 screen)](<../sampling/screened-lm-head-exact-argmax.md>)
- [Multi-block vocabulary argmax with (value, lowest index) total order](<../sampling/deterministic-multiblock-argmax-lowest-index.md>)
- [Matching the reference engine's rounding points (SGLang/FA3/Marlin)](<../numerics/match-reference-rounding-points.md>)
- [Split-K factor sizing for decode GEMVs (per architecture, per launch wave count)](<../gemm-gemv/decode-gemv-split-k-sizing.md>)
- [Compile the expert GEMV body separately per weight format](<../gemm-gemv/per-format-kernel-specialization.md>)
- [gfx1151 dense prefill WMMA schedules: 128/256-row Q5_K/Q6_K tiles and 256x64 NemoChonk tiles](<../gemm-gemv/gfx1151-dense-prefill-wmma-schedules.md>)

<!-- END GENERATED REFERENCES -->
