---
id: muse-glimmer-shared-row-wmma-decode-verify
name: Shared-row WMMA decode/verify attention with absolute 64-key splits for exact AR parity
category: attention-kernels
secondary_categories:
  - speculative
  - numerics
summary: "Share each key/value tile across 16 query heads and multiple verification rows. Split the
  history at absolute 64-key boundaries so each row follows the same reduction order as single-token
  decode. Mask partially visible tiles per row."
hardware:
  - Radeon 8060S (gfx1151, Strix Halo RDNA3.5 APU)
hardware_features:
  - F16 WMMA (BF16 K/V converted to F16)
  - wave32
  - 16x16x16 WMMA tiles
  - shared K/V tile staging
  - 64-key absolute splits
  - 64 blocks per KV head round-robin (sticky adaptive fewer for short live ranges)
  - gated split combine
models:
  - Muse Glimmer
model_features:
  - 16 query heads per KV head (32Q/2KV/D128)
  - absolute key positions
  - long context up to 262K
  - sliding-window layers (2048)
  - speculative verify rows 1-5
  - decode and verify share one split geometry
  - exact AR parity required for verification
bottleneck: memory bandwidth
related:
  - gqa-packed-decode-attention
  - gqa-shared-flash-prefill-mma-sync
  - fixed-reference-max-atomic-split-merge
  - deterministic-fixed-order-reductions
  - batch-invariant-gemm-numerics
  - decode-attention-instruction-diet
  - attention-output-gate-fused-epilogue
  - narrow-query-cluster-verify-attention
  - wmma-masked-v-zeroing-batch-invariance
projects:
  - project: hipengine
    status: default
    date: 2026-11-08
    result: "gfx1151 Muse Glimmer BF16 isolated full-attention layer 131K/262K 1 row: 2.24/10.02
      -> 0.74/1.36 ms and 4.44/22.51 -> 1.45/2.62 ms (1.19x K/V read floor at 262K, 1 row);
      end-to-end coding prompt 256 greedy tokens, 126K: AR 9.14 -> 10.91 tok/s, DFlash 10.38 ->
      17.74 tok/s (235.9 -> 122.7 ms/cycle), IDs equal AR; 32K AR 11.13 -> 11.77 tok/s, DFlash
      15.82 -> 18.99 tok/s (139.4 -> 110.0 ms/cycle)"
lineage:
  origin: Original to shisa-ai/hipEngine's Muse Glimmer gfx1151 attention work; it combines GQA
    head packing in the WMMA row dimension with absolute 64-key splits shared by AR decode and
    speculative verify so verify rows are bit-identical to decode.
  credit:
    - shisa-ai/hipEngine contributors
  confidence: high
  source_urls:
    - https://github.com/shisa-ai/hipEngine
    - https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kernels/hip_gfx1100/attention/muse_glimmer_decode_attention.hip
    - https://github.com/shisa-ai/hipEngine/blob/main/docs/KERNELS.md
    - https://github.com/shisa-ai/hipEngine/blob/main/docs/LESSONS-LEARNED.md
---

## What it does

At long context, autoregressive decode attention and speculative verify attention both stream a
large KV history. Running a separate per-row decode kernel for every verify row multiplies the
K/V reads by the row count, while row-relative key splits would give a verify row different split
boundaries than an autoregressive (AR) decode row at the same position and break bitwise
verification.

Muse Glimmer's shared attention kernel serves both call shapes with one code path. One wave owns
one query row and packs the KV head's 16 Q heads into the WMMA row dimension, so each staged
16-key K/V tile is reused by all 16 heads and by every verify row staged in the block. Keys are
cut into absolute 64-key splits assigned round-robin to 64 blocks per KV head and merged by the
existing optionally gated combine. Because the splits are absolute, a verify row is bit-identical
to the AR decode step at its position.

## How it works

- **Pack the GQA group into WMMA rows.** Muse Glimmer has 32 query heads and 2 KV heads
  (16 query heads per KV head, head dimension 128). A wave maps the 16 Q heads of one KV head onto
  the 16 WMMA rows. Each 16x16x16 F16 WMMA tile then computes all heads' scores for 16 keys at
  once, and the same packed layout is used for the value accumulation. In verify mode the block
  stages multiple query rows and every staged K/V tile serves all of them as well.
- **Cut absolute 64-key splits.** The key range is divided into absolute splits
  `[s * 64, (s + 1) * 64)` rather than splits relative to each query's causal position. Block `b`
  owns splits `b, b + 64, ...` in ascending order and walks each split in absolute 16-key tiles.
  A token's partial depends only on its own position and window, never on the other rows in the
  block or on the live extent. The combine merges the 64 partials in ascending block order and
  optionally applies the sigmoid attention gate in the same epilogue.
- **One geometry for decode and verify.** Both AR decode (one row) and speculative verify
  (multiple rows) launch 64 blocks per KV head with 64-key splits at the measured long contexts.
  Short live ranges <= 2048 use a sticky adaptive config with fewer blocks (minimum 16, capped at
  64) while preserving the shared decode/verify config. A 128-block setting was about
  8% faster for a single row at 262K (1.34 ms), but it would make decode and verify use different
  split boundaries, so it was not adopted. Sliding-window layers (window 2048) use the same
  scheme over their window.
- **Skip unseen tiles and zero partially visible tiles.** A wave skips tiles it cannot see at all
  and zeroes the K/V entries it cannot see inside tiles it sees only partly; fully visible tiles
  are left untouched. This is required for the bitwise AR parity described in
  [wmma-masked-v-zeroing-batch-invariance](<../numerics/wmma-masked-v-zeroing-batch-invariance.md>).

## Why it fits the hardware and the model

On gfx1151 (RDNA3.5, wave32, 16x16x16 WMMA), 16 query heads per KV head exactly fill the WMMA row
dimension, so the head packing adds no padding and every staged K/V tile serves the whole GQA
group. Long-context decode attention is K/V read-bandwidth bound; staging each 16-key tile once
for all 16 heads and all verify rows removes the per-head and per-row re-reads, and the 262K
one-row result is 1.19x the K/V read floor.

Exact speculative verification needs a verify row to produce the same bits as AR decode at the
same position. Absolute splits and a shared kernel/geometry give that parity without a separate
verify path, so DFlash can compare generated IDs directly. The same packing and split scheme also
serves the 2048-token sliding-window layers.

## Results

Isolated one full-attention layer, Muse Glimmer BF16 on gfx1151 (measured 2026-11-08):

| Case | Before (ms) | After (ms) |
|---|---:|---:|
| 131K context, 1 / 5 query rows | 2.24 / 10.02 | 0.74 / 1.36 |
| 262K context, 1 / 5 query rows | 4.44 / 22.51 | 1.45 / 2.62 |
| SWA window 2048 at 32K, 1 / 5 query rows | 0.071 / 0.178 | 0.038 / 0.057 |

The 262K one-row result is 1.19x the K/V read floor. The 64-key x 64-block geometry was the best
verify setting at every context and on sliding-window layers; 128 blocks was about 8% faster for a
single row at 262K (1.34 ms) but rejected to keep decode and verify on one geometry.

End-to-end coding prompt, 256 greedy tokens, 1 repeat, DFlash + Muse Glimmer on gfx1151:

| Context | AR tok/s (old -> new) | DFlash tok/s (old -> new) | Verify ms/cycle (old -> new) |
|---|---:|---:|---:|
| 512 | 12.27 -> 12.20 | 30.72 -> 30.79 | 104.8 -> 104.5 |
| 32K | 11.13 -> 11.77 | 15.82 -> 18.99 | 139.4 -> 110.0 |
| 126K | 9.14 -> 10.91 | 10.38 -> 17.74 | 235.9 -> 122.7 |

All generated IDs equal AR output. At 32K and 126K, DFlash reached 1.61x and 1.63x AR
throughput, with verify cycles falling from 139.4 to 110.0 ms and from 235.9 to 122.7 ms.

Production status: kept as the shared decode/verify attention kernel for Muse Glimmer. The
isolated numbers are kernel-level; end-to-end gains depend on speculative acceptance length (the
126K DFlash gain is much larger than AR because verify cost dominates).

## Tradeoffs and pitfalls

- **Decode and verify must share the split geometry.** Tuning `split_keys` or the block count for
  decode alone (for example, 128 blocks for one row at 262K) breaks the shared geometry and the
  bitwise AR parity.
- **Masked K/V content is not free under WMMA.** Partially visible tiles must zero the K/V entries
  a row cannot see and unseen tiles must be skipped; see
  [wmma-masked-v-zeroing-batch-invariance](<../numerics/wmma-masked-v-zeroing-batch-invariance.md>). Zeroing every tile instead of only partial tiles
  doubled the five-row cost.
- **Parity is with this kernel's AR decode.** Absolute splits make a verify row bit-identical to
  the one-row call of the same shared kernel, not necessarily to the older scalar strict kernel or
  to a different attention association.
- **Check that graph decode replays the shared kernel.** A stale kernel reference in the graph
  body once caused silent eager fallback (about 9 ms/step slower at 512 context) while correctness
  gates still passed; assert graph engagement in addition to output parity.
- **End-to-end payoff depends on the speculative workload.** At 512 context the change was
  neutral; the large gains appeared when verify cost dominated at 32K-126K.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine>), [Citation 2](<https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kernels/hip_gfx1100/attention/muse_glimmer_decode_attention.hip>), [Citation 3](<https://github.com/shisa-ai/hipEngine/blob/main/docs/KERNELS.md>), [Citation 4](<https://github.com/shisa-ai/hipEngine/blob/main/docs/LESSONS-LEARNED.md>)

## Related techniques

- [GQA row packing in decode/verify attention so each KV row is read once](<./gqa-packed-decode-attention.md>)
- [FlashAttention-2-style mma.sync prompt attention sharing K/V tiles across the GQA group](<./gqa-shared-flash-prefill-mma-sync.md>)
- [Split-KV merge by FP32 atomics in a fixed reference-max frame](<./fixed-reference-max-atomic-split-merge.md>)
- [Deterministic fixed-order reductions instead of float atomics](<../numerics/deterministic-fixed-order-reductions.md>)
- [Batch-invariant GEMM numerics (fixed shapes, pinned algorithms)](<../numerics/batch-invariant-gemm-numerics.md>)
- [Decode attention instruction diet: single-MUFU ex2 and no softmax on padding rows](<./decode-attention-instruction-diet.md>)
- [Gated attention: sigmoid(gate) * O fused into every attention kernel's epilogue](<./attention-output-gate-fused-epilogue.md>)
- [Narrow 16-query-row verify attention with an 8-CTA cluster reduction (m16 mma.sync or N16 wgmma), rejected](<./narrow-query-cluster-verify-attention.md>)
- [Zero masked K/V in partially visible WMMA attention tiles to keep verify rows batch-invariant](<../numerics/wmma-masked-v-zeroing-batch-invariance.md>)

<!-- END GENERATED REFERENCES -->
