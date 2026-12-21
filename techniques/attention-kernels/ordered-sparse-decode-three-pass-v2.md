---
id: ordered-sparse-decode-three-pass-v2
name: "Three-pass ordered sparse decode: warp-tree scores, associative max-scan coefficients, staged-tile values"
category: attention-kernels
secondary_categories:
  - numerics
  - low-level-gpu
summary: >-
  Rewrite an exact ordered online-softmax sparse decode into three passes that preserve the
  parent's operand and reduction order while exposing parallelism: a warp-tree score pass, an
  associative max-scan coefficient pass with pointwise exp and prefetched denominator, and a
  32-deep staged value pass with clamped unconditional loads. On gfx1151 the Qwen3.8-Flash-Next
  QSA decode owner drops from 1.154 to 0.179 ms/layer (6.45x), bit-exact, and p4096 decode improves
  ~16.5% end to end.
hardware:
  - Radeon 8060S (gfx1151, Strix Halo RDNA3.5 APU)
hardware_features:
  - wave32
  - warp shuffle tree
  - shared-memory prefix scan
  - 32-deep register tiles
  - LDS token staging
  - clamped unconditional loads
  - fmaf chains
models:
  - Qwen3.8-Flash-Next (UD-Q4_K_XL, BF16 KV, QSA layers)
model_features:
  - sparse attention over selected KV positions
  - 24 query heads / 2 KV heads / head_dim 256
  - paged BF16 KV with block size 256
  - selected count up to 2051 of a 4097 context
  - per-query-head ordered softmax
  - shared QSA kernel also serves Qwen4Exp QSA geometry (16Q/2KV/D256)
bottleneck: latency/launch
related:
  - branch-free-loads-before-branches
  - deterministic-fixed-order-reductions
  - sparse-indexer-topk-selection
  - qwen-sparse-attention-qsa
  - gqa-packed-decode-attention
  - attention-output-gate-fused-epilogue
projects:
  - project: hipengine
    status: default
    date: 2026-09-07
    result: >-
      gfx1151 QSA decode owner 1.154 -> 0.179 ms/layer (6.45x), bit-exact; pass breakdown scores
      ~32-33.5 us / coefficients ~14-14.3 us / values ~100.7-110 us versus parent 399.7 / 176.1 /
      533.0 us, VGPR 32/40/96 and zero scratch; p4096 decode aggregate +16.5% (weighted TG +14.705%,
      arithmetic-mean-rate ratio +16.516%) and request wall -4.5%; all 72 A/B trajectories exact;
      14 focused tests bitwise versus parent; six-case off/on/off state gate exact with 48 sparse
      decode calls per enabled p4096 arm and zero in prefill and short contexts
lineage:
  origin: >-
    Original to hipEngine's gfx1151 Qwen4Exp/Qwen3.8-Flash-Next QSA ordered decode path. The
    three-pass rewrite was developed against the existing exact ordered three-pass parent and
    validated on the same geometry; it keeps the parent's operand and reduction order while
    splitting scores, coefficients and values into separate launches.
  credit:
    - shisa-ai/hipEngine contributors
  confidence: high
  source_urls:
    - https://github.com/shisa-ai/hipEngine
    - https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kernels/hip_gfx1100/attention/qwen4_exp_qsa.hip
    - https://github.com/shisa-ai/hipEngine/blob/main/docs/KERNELS.md
---

## What it does

Exact ordered sparse decode for Qwen Sparse Attention (QSA) must reproduce the parent's softmax
and weighted-value arithmetic in a fixed operand and reduction order, because any reassociation
changes BF16 logits and breaks bit-exact state and trajectory checks. The production parent did
scores, softmax and the weighted value sum as one long serial sequence per query head. At batch 1
on gfx1151 that serial dependence, not arithmetic throughput, dominates the layer: the QSA decode
owner measured 1.154 ms/layer at 24 query heads / 2 KV heads / D256 with 2,051 selected positions
out of a 4,097-token context.

This technique rewrites the same exact recurrence into three kernels - scores, coefficients and
values - that expose parallelism while preserving every operand order and reduction point of the
parent. The QSA decode owner falls to 0.179 ms/layer (6.45x) with bit-identical outputs, and the
full 12-case p4096 A/B improves decode by an aggregate 16.5%.

## How it works

1. **Warp-tree scores.** One block handles one query head. Selected token addresses are resolved
   through the block table into LDS, with invalid positions marked `-1`. Warps stride over the
   selected positions; each lane loads eight query and key elements, multiplies them, and reduces
   with a fixed 16 -> 8 -> 4 -> 2 -> 1 shuffle tree. Invalid positions produce `NaN` scores, and
   lane 0 writes the score plane. The lane layout is chosen so this warp tree reproduces the
   parent 256-thread reduction tree's products and order.
2. **Associative max-scan coefficients.** One 256-thread block per query head reads the score plane
   into LDS and runs an associative inclusive max scan in chunks of 2,048 positions (eight elements
   per thread). Warp-level `shfl_up` scans plus per-warp totals produce the exclusive prefix max and
   carry it across chunks. Each thread then computes `alpha = exp(m_prev - m)` and
   `beta = exp(s - m)` pointwise; `NaN` positions get `alpha = 1`, `beta = 0`. The denominator is
   accumulated serially in the original order by thread 0 over 32-wide prefetched packets and
   written to the score plane. The scan is exact because `fmaxf` is associative and the pointwise
   exponentials receive the same inputs as the parent, including the NaN and infinity special
   cases.
3. **Staged-tile values.** One block handles one query head and its head-dimension thread
   (`head_dim = 256` threads). Token addresses, `alpha` and `beta` are staged in LDS. The value
   accumulation is the ordered `acc = acc * alpha + v * beta` chain (or `fmaf(acc, alpha, v * beta)`)
   in the parent's order. Invalid tokens load from a safe clamped address and substitute zero, so
   loads are unconditional and branches disappear from the inner loop. The loop is unrolled 32
   deep; the batched path uses 16-wide prefetched packets and `__builtin_amdgcn_readfirstlane` for
   token indices.

The reusable pattern is to keep exact ordered arithmetic but split its dependence into
independently parallelizable scans and dot products: use a warp tree whose order matches the
parent, recover exclusive maxima with an associative prefix scan, compute `exp` only at the final
pointwise step, prefetch the serial denominator in wide packets, clamp invalid gather addresses
and mask values instead of branching, and stage token indices in LDS with a lane broadcast.

## Why it fits the hardware and the model

- **Latency-bound batch-1 sparse decode on wave32.** With 24 query heads, 2 KV heads, D256 and up
  to 2,051 selected positions, the work per pass is small enough that serial dependence and launch
  latency dominate. Splitting the recurrence into three passes lets each pass fill waves with
  independent dot products or scan elements instead of carrying one long exp-dependent chain.
- **Exactness is a production requirement.** QSA state and trajectory gates require bit-identical
  logits and KV/state updates. The three passes are designed around the parent's operand and
  reduction order rather than around a numerically "close" alternative; the coefficient pass uses
  an associative max scan only where no rounding occurs, and keeps the serial denominator in the
  parent's order.
- **Memory-level parallelism matters in the value pass.** The 32-deep register tile and 16-wide
  prefetched packets keep enough V loads in flight to hide latency, while staging `alpha`/`beta`
  and token indices in LDS avoids reloading them on the serial value chain. Clamping invalid
  addresses is essential: a per-load select (`token < 0 ? 0.0f : load`) was measured to defeat
  memory-level parallelism (406 versus 122 us in the pass probe), whereas clamped unconditional
  loads with a post-load select restore it.
- **Paged BF16 KV and small pass footprints.** The geometry fits a 256-thread block per query head
  with zero scratch: the three v2 kernels use 32, 40 and 96 VGPR respectively. Keeping token
  addressing through the paged block table in the score pass and staging the resolved indices in
  LDS keeps the value pass a simple ordered recurrence.

## Results

Measured on gfx1151 (Radeon 8060S), Qwen3.8-Flash-Next UD-Q4_K_XL with BF16 KV, production QSA
decode geometry (c1, 24 query heads / 2 KV heads / D256, paged BF16 block 256, 2,051 selected of
context 4,097):

| Measurement | Parent ordered decode | v2 three-pass | Change |
| --- | ---: | ---: | ---: |
| Scores pass | 399.7 us | 32-33.5 us | ~12x faster |
| Coefficients pass | 176.1 us | 14-14.3 us | ~12x faster |
| Values pass | 533.0 us | 100.7-110 us | ~5x faster |
| QSA decode layer owner | 1.154 ms/layer | 0.179 ms/layer | 6.45x faster |

The v2 kernels use 32/40/96 VGPR and zero scratch. Qualification and end-to-end evidence:

| Check | Result |
| --- | --- |
| Focused parity tests | 14 tests bitwise versus parent across selected counts 1..4096, including invalid positions, tail counts and extreme query scales, plus registration guards |
| State gate | Six-case off/on/off at chunk 1024 with full logits, four decode steps, state and full KV all bit-identical; 48 sparse decode calls per enabled p4096 arm, zero in prefill and at short contexts |
| Existing suite | 138 existing QSA/ordered tests pass |
| Full 12-case chunk-1024 A/B | All 72 trajectories exact; p4096 decode +7.1% / +11.0% / +11.4% / +24.8% per case, aggregate +16.5% (weighted TG +14.705%, arithmetic-mean-rate ratio +16.516%), request wall -4.5% |
| Neutral cases | Prefill and p512/p1024 decode neutral because the route is not engaged |

Production status: promoted. Production binds `HIPENGINE_QWEN4_EXP_QSA_ORDERED_DECODE_V2=1` and
strict keeps it at 0. A separate ordered prefill grouping variant was evaluated and rejected as a
tradeoff; do not generalize this decode rewrite to prefill without re-measuring.

## Tradeoffs and pitfalls

- **The 6.45x is the QSA decode layer owner, not end-to-end speedup.** Other stages remain, so the
  p4096 end-to-end decode gain is 16.5%, and prefill or shorter contexts do not engage the route.
- **Bit-exactness depends on preserving every rounding and special-case point.** The warp tree must
  reproduce the parent reduction tree, the max scan must feed pointwise `exp` with identical
  inputs, the denominator must stay in the original serial order, and the value chain must keep
  the parent's `acc * alpha + v * beta` order. The NaN -> `alpha = 1`, `beta = 0` and infinity
  cases are part of the contract.
- **Clamped unconditional loads are not cosmetic.** A per-load select around each V load defeated
  memory-level parallelism (406 versus 122 us); moving the select after an unconditional clamped
  load is what recovered the value-pass speed. Keep that load form when changing the tile or
  prefetch depth.
- **Do not reuse the decode split for prefill.** The ordered prefill grouping variant was measured
  separately and rejected as a tradeoff. Prefill grouping has different parallelism and quality
  costs and needs its own measurement.
- **Shape and route guards remain.** The launcher guards `head_dim = 256` and
  `selected_count <= 4096`, and the strict owner remains the fallback. Measurements here cover
  gfx1151 and the Qwen3.8-Flash-Next/Qwen4Exp QSA geometry; other backends, head dimensions or
  batched verify shapes are unmeasured.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine>), [Citation 2](<https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kernels/hip_gfx1100/attention/qwen4_exp_qsa.hip>), [Citation 3](<https://github.com/shisa-ai/hipEngine/blob/main/docs/KERNELS.md>)

## Related techniques

- [Issue loads before any branch; branch-free selects](<../low-level-gpu/branch-free-loads-before-branches.md>)
- [Deterministic fixed-order reductions instead of float atomics](<../numerics/deterministic-fixed-order-reductions.md>)
- [GPU top-k selection for the sparse-attention indexer](<./sparse-indexer-topk-selection.md>)
- [Qwen Sparse Attention (QSA): pooled-key indexer plus split-KV attention over selected cells](<../model-specific/qwen-sparse-attention-qsa.md>)
- [GQA row packing in decode/verify attention so each KV row is read once](<./gqa-packed-decode-attention.md>)
- [Gated attention: sigmoid(gate) * O fused into every attention kernel's epilogue](<./attention-output-gate-fused-epilogue.md>)

<!-- END GENERATED REFERENCES -->
