---
id: hy4-single-plane-int8-activation-panel
name: Hy4 single-plane int8 activation quantization and shared 16-column Q8 panel layout for WMMA prefill and decode
category: quant-weights
secondary_categories:
  - gemm-gemv
  - numerics
summary: "Quantize each group of 32 activations to one INT8 plane with an FP32 scale. Store Q8
  weights in 16-column panels so WMMA prefill and integer dot-product decode can use the same
  layout. Check quality against the three-plane reference."
hardware:
  - Radeon 8060S (gfx1151, Strix Halo RDNA3.5 APU)
hardware_features:
  - BF16 WMMA
  - group-16 signed integer dot-product decode with FP32 scales
  - packed 16-column Q8 weight panels
  - shared panel loads
  - paired-projection staging
models:
  - Nace Hy4 Flash (Q8_0 dense/per-head projections, Q4_K_M base with Q8_0 panels; gfx1151)
model_features:
  - Q8_0 block-32 weights
  - dense projections and per-head projections at prefill row counts and batch-1 decode
  - paired projections sharing the same input activations
  - production quality budget allows small ΔNLL (mean +0.005, category +0.02) with retrieval/consistency checks
bottleneck: memory bandwidth
related:
  - q8-0-planar-dp4a-gemv
  - coarse-block-int8-activation-quant
  - tiled-gguf-mma-layout
  - int8-mma-small-batch-verify-gemm
  - packed-int8-sign-flip-xor-add
  - q6k-single-dp4a-offset-fold
  - magic-number-byte-perm-dequant
  - nvfp4-dp4a-integer-gemv
projects:
  - project: hipengine
    status: default
    date: 2026-12-13
    result: >-
      gfx1151 Nace Hy4 Flash Q4_K_M single-plane Q8_0 dense prefill: strict 172.72 -> fast 213.37
      tok/s (+23.5%), saving 565 ms per 512-token prompt; decode 13.65 -> 13.64 tok/s; geometric
      means across prompt/depth cases fast 213.96 versus pinned llama.cpp 247.36 tok/s (first
      comparison; reverse-order llama.cpp/fast/strict 243.15/213.37/172.72 was overlapped by
      concurrent CPU checks). Per-head single-plane: fast 213.96 -> 220.07 tok/s (+2.86%), decode
      13.64 versus llama.cpp 11.20 tok/s. Production quality gate: mean ΔNLL +0.001956 nats/token
      (limit +0.005), largest category +0.008803 (mixed JA/EN, limit +0.02), retrieval 16/16,
      finite outputs, three candidate runs bit-for-bit identical, fast perplexity 0.107% above
      llama.cpp; production registered with the same arithmetic as fast, strict retains
      three-plane path
  - project: hipengine
    status: default
    date: 2026-12-14
    result: >-
      gfx1151 Nace Hy4 Flash Q4_K_M shared 16-column Q8 panel layout and paired-projection
      staging: panel experiment 73.38 -> 67.18 ms/token; paired public 512-token prompts decode
      13.63 -> 14.89 tok/s (+9.2%), prefill 263.19 -> 263.34 tok/s; moving scales to end of each
      panel 15.210 -> 15.343 tok/s (reverse 15.347 versus 15.237); paired-projection activation
      staging 15.318 -> 15.483 tok/s, 168 GPU launches cut (84 pairs), 296 Q8 calls instead of 380;
      short 512-token run does not establish a long-context win
lineage:
  origin: >-
    Original to hipEngine's gfx1151 Hy4 fast/production plan. The single-plane int8 activation
    quantization for packed Q8_0 WMMA, the 16-column Q8 panel layout with codes followed by FP16
    scales shared by WMMA prefill and group-16 signed-dot decode, and paired-projection activation
    staging were developed in hipEngine for Hy4; strict keeps the three-plane activation path.
  credit:
    - shisa-ai/hipEngine contributors
  confidence: high
  source_urls:
    - https://github.com/shisa-ai/hipEngine
    - https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kernels/hip_gfx1151/hy4_expert_i8.hip
    - https://github.com/shisa-ai/hipEngine/blob/main/docs/KERNELS.md
---

## What it does

This is a set of three linked changes for Hy4's Q8_0 dense and per-head projections on gfx1151:

1. Replace strict three-plane residual activation quantization in Q8_0 WMMA prefill with one int8
   activation plane per 32 inputs plus an FP32 scale.
2. Lay out packed 16-column Q8 weight panels as 512-byte code blocks followed by their FP16 scales
   in input order, so WMMA prefill and group-16 signed integer dot-product decode share the same
   panel buffer and addressing.
3. Stage a shared input activation once for paired projections (for example gate/up or QKV pairs)
   and project both matrices, cutting activation loads and launch count.

The tradeoff is arithmetic quality: the single-plane path is not bit-exact to the strict three-plane
path, but it passes the Hy4 production model-quality gate while strict remains available. The panel
layout and paired staging are separate decode-side improvements; their percentages should not be
added to the prefill gain.

## How it works

**Single-plane activation quantization for Q8_0 WMMA.** The strict path represents activations with
three int8 planes (residual refinement) to approach reference precision. The fast/production path
quantizes each 32-input block to one int8 plane plus an FP32 scale, then feeds BF16 WMMA with the
packed Q8 weights and applies the block scale. This removes the two residual planes' conversion,
load and MMA work at the cost of a small quantization error; it is an execution-profile arithmetic
change, not a bug fix. On Hy4, single-plane dense prefill gains +23.5%, and per-head single-plane
gains a further +2.86% on top.

**Shared 16-column Q8 panel layout.** A packed Q8 panel holds 16 output columns. For each 512-byte
code block (16 columns x 32 int8 codes = 512 bytes), the panel stores the codes first, then the
FP16 scales for those 16 columns in input-block order. WMMA prefill reads the code block for its
matrix tile and the trailing scales; dot-product decode quantizes each 16-input group once and
reads the same panel layout, computing signed integer dot products with FP32 scales and
accumulation without repacking. Thus one weight buffer serves both engines and each panel is loaded
once per projection.

**Paired-projection staging.** When two projections share the same input activation vector, stage
the quantized activation once and feed both projections, cutting activation loads and launch count.
In the measured case this removed 168 GPU launches (84 pairs) and reduced public generation from
380 Q8 calls to 296.

Reusable ideas: relax residual-plane activation quantization when the model-quality gate permits
and strict remains available; co-design one packed weight layout for tensor-core prefill and
integer-dot decode; store scales after the code block in input order so both consumers can address
them without shuffling; fuse or pair projections that share activations to reuse staged activation
loads and cut launches.

## Why it fits the hardware and the model

- **gfx1151 has both BF16 WMMA and group-16 integer dot-product decode.** One packed 16-column
  panel can feed the tensor-core prefill tile and the batch-1 integer-dot decode kernel, avoiding a
  second resident layout or a repack between phases.
- **Q8_0 block-32 weights map cleanly to 16-column panels.** Each 512-byte code block holds 16
  columns x 32 int8 codes, and the trailing FP16 scales are in the input-block order both consumers
  need. Storing scales at the end also keeps each panel's code blocks contiguous.
- **Hy4's quality budget permits the single-plane tradeoff.** The production gate limits mean ΔNLL
  to +0.005 and the largest category to +0.02; the measured fast/production path passed at
  +0.001956 mean and +0.008803 worst category with retrieval 16/16, while strict keeps the
  three-plane path for exact-reference comparisons.
- **Paired projections are common in Hy4's attention and feed-forward blocks.** Query/gate and
  feed-forward gate/up pairs share the same activation vector, so staging it once and launching
  both projections together cuts activation work and launch overhead without changing the panel
  layout.

## Results

Measured on gfx1151 (Radeon 8060S), Nace Hy4 Flash Q4_K_M, concurrency 1, greedy, 33 outputs.

**Single-plane activation quantization:**

| Measurement | Strict | Fast / production | Change |
| --- | ---: | ---: | ---: |
| Dense Q8 prefill | 172.72 tok/s | 213.37 tok/s | +23.5% |
| Dense Q8 decode | 13.65 tok/s | 13.64 tok/s | unchanged |
| Per-head Q8 prefill | 213.96 tok/s | 220.07 tok/s | +2.86% |
| Per-head decode | - | 13.64 tok/s (llama.cpp 11.20) | - |

Dense single-plane saves 565 ms per 512-token prompt. Geometric means across prompt/depth cases
measured fast 213.96 versus pinned llama.cpp 247.36 tok/s in the first comparison; the reverse-order
run (llama.cpp/fast/strict 243.15/213.37/172.72) was overlapped by concurrent CPU checks, so use
the first comparison for the gap.

**Panel layout and paired-projection staging:**

| Change | Before | After | Notes |
| --- | ---: | ---: | --- |
| Decode panel experiment | 73.38 ms/token | 67.18 ms/token | panel layout trial |
| Paired public 512-token prompts, decode | 13.63 tok/s | 14.89 tok/s | +9.2% |
| Paired public 512-token prompts, prefill | 263.19 tok/s | 263.34 tok/s | neutral |
| Scales moved to end of each panel | 15.210 tok/s | 15.343 tok/s | reverse 15.347 vs 15.237 |
| Paired-projection activation staging | 15.318 tok/s | 15.483 tok/s | 168 launches cut (84 pairs); 296 Q8 calls instead of 380 |

**Production quality gate:** mean ΔNLL +0.001956 nats/token (limit +0.005); largest category
+0.008803 (mixed JA/EN, limit +0.02); retrieval 16/16; finite outputs; three candidate runs
bit-for-bit identical; fast perplexity 0.107% above llama.cpp. Production is registered with the
same arithmetic as fast; strict retains the three-plane path.

## Tradeoffs and pitfalls

- **This is an arithmetic quality tradeoff, not bit-exact to strict.** Single-plane activation
  quantization passes the Hy4 gate on the measured model, but strict retains the three-plane path
  for reference comparisons. Re-run the quality gate before extending the profile to another model,
  quant or workload.
- **Do not add the percentages.** The panel decode gain is separate from the prefill gain, and the
  220.07 tok/s per-head figure is incremental over the 213.37 tok/s single-plane dense result.
  Report each change against its own baseline.
- **The decode panel result is short-context.** The panel and paired-projection experiments used
  short 512-token public prompts; the short run does not establish a long-context win. Re-measure
  long context before generalizing the decode gain.
- **Both consumers must agree with the packer.** The WMMA prefill reader and the dot-product decode
  reader must both use the codes-then-FP16-scales layout in input-block order; a packer change
  requires byte-comparison and projection checks on both sides.
- **Paired staging has fallbacks.** Prompt tails, missing panels and insufficient scratch use
  independent projections. Keep those fallbacks when changing the panel layout or pairing rules.
- **Quality allowance is small.** The production gate allows mean ΔNLL +0.005 and category +0.02;
  the measured fast perplexity was 0.107% above llama.cpp. Treat the single-plane path as a
  gated fast/production arithmetic choice, not a universal replacement for strict.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine>), [Citation 2](<https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kernels/hip_gfx1151/hy4_expert_i8.hip>), [Citation 3](<https://github.com/shisa-ai/hipEngine/blob/main/docs/KERNELS.md>)

## Related techniques

- [Planar repacked Q8_0 decode GEMV with int8 activations and dp4a](<../gemm-gemv/q8-0-planar-dp4a-gemv.md>)
- [Int8 decode activations with one scale per 256 values](<../numerics/coarse-block-int8-activation-quant.md>)
- [Tiled GGUF k-quant layouts reordered at load for mma consumption](<./tiled-gguf-mma-layout.md>)
- [INT8 mma.sync tensor-core kernels for 2-8 token verify/short batches](<../gemm-gemv/int8-mma-small-batch-verify-gemm.md>)
- [Packed int8 sign application by XOR plus add-one](<./packed-int8-sign-flip-xor-add.md>)
- [Folding Q6_K's -32 offset into the code byte for a single dp4a (llama.cpp mmvq)](<../gemm-gemv/q6k-single-dp4a-offset-fold.md>)
- [Magic-number / byte-permute low-bit dequant to float](<./magic-number-byte-perm-dequant.md>)
- [NVFP4 decode GEMV via integer dp4a (E2M1 x 2 as exact int8)](<../gemm-gemv/nvfp4-dp4a-integer-gemv.md>)

<!-- END GENERATED REFERENCES -->
