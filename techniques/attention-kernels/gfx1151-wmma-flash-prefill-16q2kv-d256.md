---
id: gfx1151-wmma-flash-prefill-16q2kv-d256
name: gfx11 WMMA causal flash prefill for 16Q/2KV/D256 with two-wave D256 split and LDS QK partial exchange
category: attention-kernels
secondary_categories:
  - low-level-gpu
summary: "Use two waves per query pair to split a 256-element attention head in half. Exchange
  partial scores in shared memory before online softmax. The layout targets 16 query heads sharing
  two KV heads."
hardware:
  - Radeon 8060S (gfx1151, Strix Halo RDNA3.5 APU)
hardware_features:
  - F16 WMMA (BF16 operands converted to F16)
  - wave32
  - 256-thread workgroups (8 waves / 4 wave pairs)
  - D256 split into two 128-dim wave halves
  - LDS partial exchange
  - contiguous head-major KV scratch
  - FP32 online softmax/PV accumulation
models:
  - Ornith-1.5-35B-A3B (Qwen3.5-MoE family) Q4_K_M
model_features:
  - causal prefill
  - 16 query heads, 2 KV heads, head_dim 256
  - 8 GQA heads per KV head
  - contiguous head-major BF16 KV scratch
  - 8 query tokens per workgroup
  - long chunks plus short prompt-tail rows
  - 4096/4097-token prompts and short tail rows
bottleneck: compute
related:
  - gqa-shared-flash-prefill-mma-sync
  - two-token-per-cta-longest-tiles-first-prefill-gqa
  - gqa-packed-decode-attention
  - amd-mfma-attention-transposed-scores
  - query-in-registers-mma-fragments
  - attention-prologue-load-hoisting
  - fa3-intra-warpgroup-pipelining-pingpong
projects:
  - project: hipengine
    status: default
    date: 2026-12-19
    result: "gfx1151 Qwen3.5-35B-A3B Ornith Q4_K_M warm 4097-token prompts (one process,
      alternating AOTriton vs WMMA): prefill_full_attn_core_gate 315 -> 180 ms, wall median 2575 ->
      2467 ms (-108 ms, wall -4.2%, +4.4% throughput); attention ~16 ms/layer vs 21.8 ms/layer AOTriton v3 at 4096 tokens;
      1-row prompt tail 8 -> 0.7 ms/layer; 4096-token prompt wall 2424 -> 2396 ms; 20 WMMA launches
      per prefill (10 prefill + 10 tail rows); quality ΔNLL +0.00102 nats/token over 3235 tokens,
      retrieval passes, production absolute NLL vs prior AOTriton differs by +0.00019 over 3235
      tokens; production route for 16/2/256 single-sequence prefill geometry including short tail
      rows, AOTriton/native fallbacks remain"
lineage:
  origin: Original to shisa-ai/hipEngine's gfx11 WMMA attention work for the Qwen3.5 16Q/2KV/D256
    geometry; it builds on the Muse Glimmer GQA-packed WMMA flash prefill structure and splits
    D256 across a wave pair with LDS QK partial exchange.
  credit:
    - shisa-ai/hipEngine contributors
    - Loom kernel project (RDNA4 flash2 two-wave head-dim split)
  confidence: high
  source_urls:
    - https://github.com/shisa-ai/hipEngine
    - https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kernels/hip_gfx1100/attention/flash_prefill_wmma.hip
    - https://github.com/shisa-ai/hipEngine/blob/main/docs/KERNELS.md
---

## What it does

Prefill attention on gfx11 previously had no native WMMA flash owner for the Qwen3.5-35B-A3B
16-query-head / 2-KV-head / D256 geometry. AOTriton cost about 21.8 ms/layer at 4096 tokens, the
native scalar path paid about 8 ms/layer even for a 1-row prompt tail, and the inner loop read K/V
through the paged table.

This kernel maps the geometry onto gfx11 WMMA tiles: a 256-thread workgroup owns 8 query tokens
and one KV head; four wave pairs pack two query tokens and all eight GQA heads of that KV head
into the 16 WMMA rows; each pair's two waves split D256 into 128-dim halves, exchange QK partials
through LDS, run FP32 online softmax, and accumulate FP32 PV output from contiguous head-major
BF16 KV scratch. The same kernel serves long prefill chunks and short prompt-tail rows.

## How it works

1. **Workgroup assignment.** A 256-thread workgroup (eight waves, grouped into four wave pairs)
   owns 8 query tokens and one KV head. Each wave pair handles two query tokens and all eight GQA
   query heads of that KV head: 2 tokens x 8 heads = 16 WMMA rows, matching the 16-row MMA tile.
   Every staged 16-key K/V tile therefore serves all 16 rows at once.
2. **Two-wave D256 split.** D256 is too wide for one 16x16x16 WMMA pass per wave pair. The two
   waves in a pair split the head dimension into two 128-dim halves. Each wave computes its half
   of the QK dot products, exchanges the partial scores through LDS, and sums them to form the
   score. The pair runs FP32 online softmax with causal masking, then each wave accumulates its
   128-dim half of the FP32 PV output and writes its own output half. Q/K/V are BF16 converted
   exactly to F16 for the WMMA operands; scores, softmax state, and output accumulators stay
   FP32, and only probabilities and the final output round to F16/BF16.
3. **Contiguous KV scratch.** K/V are read from a contiguous head-major BF16 scratch buffer
   rather than through the paged table in the inner loop, avoiding paged-table reads and
   indirection from the hot loop. The same kernel serves long prefill chunks and short prompt-tail
   rows, avoiding a separate slow scalar tail path.
4. **Production routing.** Admission checks select the native WMMA owner for the 16/2/256
   single-sequence geometry, including short tail rows; AOTriton and native fallbacks remain. The
   measured production run used 20 WMMA launches per prefill (10 prefill + 10 tail rows).

Reusable ideas: pack 2 query tokens x 8 GQA heads into the 16-row WMMA tile; split D256 across a
wave pair with LDS partial exchange instead of widening one wave's register footprint; stage K/V
in contiguous head-major scratch to avoid paged indirection; use the same kernel for long chunks
and tail rows; keep FP32 online softmax and PV accumulation. This is distinct from
[two-token-per-cta-longest-tiles-first-prefill-gqa](<./two-token-per-cta-longest-tiles-first-prefill-gqa.md>) and [gqa-shared-flash-prefill-mma-sync](<./gqa-shared-flash-prefill-mma-sync.md>), which
do not split D256 across two waves with LDS QK partial exchange for this geometry.

## Why it fits the hardware and the model

On gfx1151 (wave32, 16x16x16 WMMA), the geometry's 8 GQA heads per KV head times 2 query tokens
exactly fills the 16-row WMMA tile. D256 would exceed a single wave's comfortable width and
register footprint, so the pair splits the head dimension into two 128-dim halves and exchanges
QK partials through LDS. Four wave pairs cover the 8 query tokens of the workgroup, keeping the
16-key K/V tiles shared across all rows.

Reading K/V from contiguous head-major BF16 scratch removes paged-table indirection from the
inner loop and makes the same kernel suitable for both long prefill chunks and short tail rows;
the tail-row path falls from about 8 ms/layer to 0.7 ms/layer instead of falling back to the
scalar kernel. FP32 online softmax and PV accumulation keep quality close to the prior route
(ΔNLL +0.00102, retrieval passes). The production admission checks keep the kernel on the
measured 16/2/256 single-sequence geometry while AOTriton and native fallbacks cover other shapes.

## Results

Warm 4097-token Ornith prompts on gfx1151 (one process, alternating AOTriton vs WMMA, measured
2026-12-19):

| Metric | Before / AOTriton | After / WMMA | Change |
|---|---:|---:|---|
| `prefill_full_attn_core_gate` | 315 ms | 180 ms | -135 ms |
| Wall median | 2575 ms | 2467 ms | -108 ms (wall -4.2%, +4.4% throughput) |
| Attention kernel at 4096 tokens | ~21.8 ms/layer (AOTriton v3) | ~16 ms/layer | -5.8 ms/layer |
| 1-row prompt tail | ~8 ms/layer (native scalar) | 0.7 ms/layer | ~11x |
| 4096-token prompt wall median | 2424 ms | 2396 ms | -28 ms |
| WMMA launches per prefill | — | 20 (10 prefill + 10 tail rows) | — |

Quality: ΔNLL +0.00102 nats/token over 3,235 tokens; gold categories, retrieval, determinism, and
finite checks passed. Production absolute NLL versus the prior AOTriton run differs by +0.00019
nats/token over the same 3,235 tokens.

Production status: the native WMMA owner is the production route for the 16/2/256
single-sequence prefill geometry including short tail rows; AOTriton and native fallbacks remain.
The 4.2% wall-time reduction (4.4% throughput gain) is on the measured Ornith prompt workload, while the kernel-level attention
gate drop is 315 -> 180 ms; do not generalize to other geometries without admission checks.

## Tradeoffs and pitfalls

- **Geometry-specific admission.** The kernel is built for 16 query heads, 2 KV heads, head_dim
  256, 8 GQA heads per KV head, and causal single-sequence prefill. Keep admission checks and the
  AOTriton/native fallbacks for other geometries; do not assume the 4.2% wall-time reduction transfers.
- **Two-wave split adds LDS exchange and synchronization.** Splitting D256 across a wave pair
  requires an LDS partial exchange and synchronization for each 16-key tile; it avoids widening a
  single wave's register footprint but adds shared-memory traffic. Verify the exchange and
  softmax association with the operator gate.
- **Contiguous scratch is a shared preparation step.** K/V are copied into contiguous head-major
  BF16 scratch shared with the AOTriton route; the inner loop gains no paged-table reads, but the
  scratch must be built and valid for both long chunks and tail rows.
- **Tail rows still cost launches.** Sharing the kernel removes the slow scalar tail path
  (8 -> 0.7 ms/layer), but the measured prefill still issued 20 WMMA launches (10 prefill + 10
  tail rows); launch overhead is not eliminated.
- **Precision is close, not bit-identical.** WMMA operands are F16 with FP32 accumulators and
  only probabilities/final outputs round; quality passes (ΔNLL +0.00102) but the production NLL
  differs from prior AOTriton by +0.00019 over 3,235 tokens. Do not treat this as an exact-mode
  replacement.
- **Kernel-level versus end-to-end gap.** The attention gate falls 315 -> 180 ms while the wall
  median falls 108 ms (wall -4.2%); profile the whole prompt workload and short-prompt/tail cases
  before extrapolating.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine>), [Citation 2](<https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kernels/hip_gfx1100/attention/flash_prefill_wmma.hip>), [Citation 3](<https://github.com/shisa-ai/hipEngine/blob/main/docs/KERNELS.md>)

## Related techniques

- [FlashAttention-2-style mma.sync prompt attention sharing K/V tiles across the GQA group](<./gqa-shared-flash-prefill-mma-sync.md>)
- [2-token-per-CTA GQA=16 prefill attention with longest-tiles-first CTA scheduling](<./two-token-per-cta-longest-tiles-first-prefill-gqa.md>)
- [GQA row packing in decode/verify attention so each KV row is read once](<./gqa-packed-decode-attention.md>)
- [MFMA attention on AMD with transposed scores (S^T = K Q^T)](<./amd-mfma-attention-transposed-scores.md>)
- [Keep the attention query resident in registers as MMA fragments](<./query-in-registers-mma-fragments.md>)
- [One-pass attention prologue: issue every sequence-independent load at kernel entry](<./attention-prologue-load-hoisting.md>)
- [FA3 intra-warpgroup pipelining and warpgroup ping-pong](<./fa3-intra-warpgroup-pipelining-pingpong.md>)

<!-- END GENERATED REFERENCES -->
