---
id: qwen4-logical-wave-reconstruction-physical64
name: Logical-wave reconstruction on 64 physical threads for bit-exact quantized decode reductions
category: low-level-gpu
secondary_categories:
  - numerics
  - moe
  - gemm-gemv
summary: "Preserve a strict reduction tree while shrinking the physical block: a Q4_K logical-128
  owner maps logical lanes `tid` and `tid+64` onto 64 physical threads and publishes the same
  four strict wave sums; a Q5_1 logical-256 t64 owner materializes all 256 logical partials on
  64 threads and reconstructs the stride-128 stage as two 64-lane additions before the original
  stride-64/32/wave32 tail. Both are BF16 bit-identical to the 128/256-thread parents. On
  gfx1151, Q4 decode rises 12.003 -> 13.167 tok/s (+8.84%) and Q5 13.077 -> 13.302 (+1.69%),
  with cycle-wall down 24.32% and 18.48%."
hardware:
  - Radeon 8060S (gfx1151, Strix Halo RDNA3.5 APU)
hardware_features:
  - wave32
  - 64-thread blocks
  - logical lane emulation
  - LDS/register partial materialization
  - warp shuffle reduction
  - ordered BF16 boundaries
models:
  - Qwen4Exp / Qwen3.8-Flash-Next (UD-Q4_K_XL mixed quant)
model_features:
  - quantized decode owners with 128 or 256 logical threads
  - strict BF16 reduction tree must remain bit-identical
  - selected-Q4_K dual+SiLU gate/up and Q5_1 projections
  - four logical wave sums in Q4
  - 256 logical partials in Q5
bottleneck: latency/launch
related:
  - deterministic-fixed-order-reductions
  - waves-per-eu-vgpr-ceiling-gfx906
  - launch-bounds-register-cap-occupancy
  - decode-gemv-split-k-sizing
  - warp-per-row-full-k-skinny-gemv
  - gfx906-quant-decode-instruction-budget
  - match-reference-rounding-points
projects:
  - project: hipengine
    status: default
    date: 2026-08-28
    result: "gfx1151 Q4_K logical-128 physical-64 selected dual+SiLU default: counterbalanced
      S/C/C/S/S/C p1+8 warm+32 measured median 2.665936 -> 2.430239 s, decode 12.003287 ->
      13.167431 tok/s (+8.84%); every full-logit SHA and generated ID exact; 1,974-launch Q4
      cycle-wall 1,076.766582 -> 814.905530 ms (-24.32%)"
  - project: hipengine
    status: default
    date: 2026-08-28
    result: "gfx1151 Q5_1 logical-256 physical-64 exact Q5 owner: median 2.446997 -> 2.405650 s,
      decode 13.077253 -> 13.302016 tok/s (+1.69%); every full-logit SHA and generated ID exact;
      1,806-launch Q5 cycle-wall 444.698654 -> 362.525158 ms (-18.48%); 3 passed CPU-oracle/t128/t256
      BF16-bit-identity checks"
lineage:
  origin: Original to shisa-ai/hipEngine's Qwen3.8-Flash-Next / Qwen4Exp gfx1151 quantized decode
    work; it treats the strict BF16 reduction tree as a logical structure independent of physical
    block size and reconstructs cross-wave stages on 64 physical threads.
  credit:
    - shisa-ai/hipEngine contributors
  confidence: high
  source_urls:
    - https://github.com/shisa-ai/hipEngine
    - https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kernels/hip_gfx1100/quant/gguf_q4_k_gemv.hip
    - https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kernels/hip_gfx1100/quant/qwen4_exp_q5_1.hip
    - https://github.com/shisa-ai/hipEngine/blob/main/docs/KERNELS.md
---

## What it does

Strict quantized decode owners for selected Q4_K dual+SiLU and Q5_1 projections define their
reduction over logical lanes spanning four waves (128 logical threads) or eight waves (256
logical threads). Shrinking the physical block to 64 threads (two waves) would normally change the
cross-wave reduction tree and therefore the BF16 rounding points, so strict mode keeps the larger
block even when it underfills or adds scheduling overhead on small decode rows.

This technique keeps the strict reduction order while running 64 physical threads. Each physical
thread emulates multiple logical lanes, materializes their partials, and reconstructs the original
cross-wave stages with the same operand pairing. The resulting outputs are BF16 bit-identical to
the 128/256-thread parents and pass the same full-logit SHA/ID checks.

## How it works

- **Q4_K logical-128 on 64 physical threads.** Each of the 64 physical threads owns logical lanes
  `tid` and `tid + 64`. It computes both partial chains using the same per-lane quantization,
  dequantization, and multiplication sequence as the 128-thread parent. After the warp shuffle
  reductions, each physical wave publishes two logical wave sums per projection into the shared
  wave-sum array (eight slots for gate and up together). One thread then sums the four logical
  wave sums per projection in the original order, rounds gate and up to BF16 at the same
  projection boundaries, and applies the SiLU product. The physical-128 owner and singleton chain
  remain registered as fallbacks.
- **Q5_1 logical-256 on 64 physical threads.** Each of the 64 physical threads computes four
  logical partials (`tid + 0/64/128/192`) and writes all 256 partials to shared memory. The
  parent's reduction has a stride-128 stage across the eight logical waves. On 64 threads that
  stage is reconstructed as two independent 64-lane additions
  (`partial[tid] += partial[tid + 128]` and `partial[tid + 64] += partial[tid + 192]`), followed
  by the original stride-64 and stride-32 stages and the wave32 shuffle tail. Every BF16 addition
  happens between the same operands in the same order as the parent, so the result is
  bit-identical to the 128/256-thread GPU owners and the CPU oracle.
- **Selection and repair reuse.** The selected-Q4_K dual+SiLU production path uses the logical-128
  physical-64 owner; the exact repair path uses one physical wave to reconstruct the original four
  logical wave sums per correction. Larger/singleton owners stay available for other shapes and
  fallback paths.

Reusable ideas: treat a strict reduction tree as a logical structure independent of physical
block size, emulate logical lanes per physical thread, reconstruct cross-wave stages with the
same operand pairing, validate bit-identity against a CPU oracle at BF16 boundaries, and keep the
larger/singleton fallbacks. This differs from generic fixed-order partial combination because it
reconstructs a specific logical-wave tree on fewer physical threads to improve wave scheduling and
block efficiency.

## Why it fits the hardware and the model

On gfx1151 (wave32, 40 CUs) a 64-thread block is two waves. The strict selected-Q4_K and Q5_1
decode owners are small-row batch-1 GEMV operations where 128- or 256-thread blocks add block
overhead and limit wave scheduling; 64 physical threads reduce that overhead while preserving the
exact-mode arithmetic. The cost is that each physical thread executes multiple logical chains
(sequential loops for two Q4 lanes or four Q5 partial groups) and uses shared memory to
reconstruct the cross-wave sums.

The model's strict mode is a debugging and bisection oracle, and the selected Q4/Q5 production
owners are required to be bit-exact: Qwen3.8-Flash-Next / Qwen4Exp UD-Q4_K_XL decode relies on
full-logit and generated-ID identity, not only a tolerance gate. Keeping the BF16 projection
boundaries and the ordered four-wave/eight-wave sums is therefore the constraint that makes the
smaller block usable. The measured cycle-wall reductions (24.32% for Q4 and 18.48% for Q5) show
the block-size/scheduling win, while the larger Q4 gain reflects how much more that path was
paying for the 128-thread geometry.

## Results

Measured on gfx1151 on 2026-08-28:

| Owner | Measurement | Before | After | Delta |
|---|---|---:|---:|---:|
| Q4_K logical-128 physical-64 (selected dual+SiLU, default) | Counterbalanced `S/C/C/S/S/C`, p1 + 8 warm + 32 measured median | 2.665936 s | 2.430239 s | decode 12.003287 -> 13.167431 tok/s (+8.84%) |
| Q4_K logical-128 physical-64 | rocprof 1,974-launch Q4 cycle-wall | 1,076.766582 ms | 814.905530 ms | -24.32% |
| Q5_1 logical-256 physical-64 (exact Q5 owner) | Counterbalanced `S/C/C/S/S/C`, p1 + 8 warm + 32 measured median | 2.446997 s | 2.405650 s | decode 13.077253 -> 13.302016 tok/s (+1.69%) |
| Q5_1 logical-256 physical-64 | rocprof 1,806-launch Q5 cycle-wall | 444.698654 ms | 362.525158 ms | -18.48% |

Exactness checks: every full-logit SHA and generated ID matched in both counterbalanced runs; the
Q4 BF16-boundary test passed; Q5 passed 3 CPU-oracle/t128/t256 BF16-bit-identity checks.

Production status: Q4 logical-128 physical-64 is the unconditional selected-Q4_K dual+SiLU
production owner; Q5 logical-256 physical-64 is registered as the exact Q5 owner. Both keep
larger/singleton fallbacks and are bit-exact.

## Tradeoffs and pitfalls

- **This is an exact-mode mechanism, not a precision reduction.** Every BF16 rounding point and
  operand pairing is preserved; the gain comes from smaller blocks and wave scheduling. Do not
  present it as relaxing strict numerics.
- **Q5 gains much less than Q4.** The same reconstruction works for both, but Q5 measured +1.69%
  decode versus Q4 +8.84%; check the block-size overhead on the target shape before assuming a
  similar win.
- **Per-thread work and shared memory grow.** Q4 threads run two logical chains; Q5 threads
  compute four logical partials and materialize 256 floats in shared memory before the
  reconstructed reductions. This trades register/issue pressure for fewer blocks and waves.
- **Validate at BF16 boundaries.** A test that only compares final token IDs can miss rare ulp
  differences; compare full logits or BF16-bit identity against the CPU oracle and both larger
  owners.
- **Keep fallbacks.** The physical-128/256 and singleton owners remain necessary for shapes,
  kernels, or debugging paths not covered by the 64-thread owners.
- **Wave geometry is architecture-specific.** The mapping assumes wave32 and 64-thread blocks on
  gfx1151; a wave64 or different physical-block design needs the logical mapping and cross-wave
  reconstruction re-derived and re-verified.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine>), [Citation 2](<https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kernels/hip_gfx1100/quant/gguf_q4_k_gemv.hip>), [Citation 3](<https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kernels/hip_gfx1100/quant/qwen4_exp_q5_1.hip>), [Citation 4](<https://github.com/shisa-ai/hipEngine/blob/main/docs/KERNELS.md>)

## Related techniques

- [Deterministic fixed-order reductions instead of float atomics](<../numerics/deterministic-fixed-order-reductions.md>)
- [waves_per_eu is a VGPR ceiling: when a wave-count declaration buys occupancy and when it buys spill](<./waves-per-eu-vgpr-ceiling-gfx906.md>)
- [Register caps and smaller per-warp work to raise occupancy class](<./launch-bounds-register-cap-occupancy.md>)
- [Split-K factor sizing for decode GEMVs (per architecture, per launch wave count)](<../gemm-gemv/decode-gemv-split-k-sizing.md>)
- [Warp/wave owns whole weight rows over full K with many nontemporal loads in flight](<../gemm-gemv/warp-per-row-full-k-skinny-gemv.md>)
- [Quant format choice on gfx906 by its decode instruction path (no int8 dot, LUT decode over budget)](<../quant-weights/gfx906-quant-decode-instruction-budget.md>)
- [Matching the reference engine's rounding points (SGLang/FA3/Marlin)](<../numerics/match-reference-rounding-points.md>)

<!-- END GENERATED REFERENCES -->
