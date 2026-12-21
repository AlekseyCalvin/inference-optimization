---
id: hy4-positive-group-sparse-history
name: Hy4 sparse history with top-511 four-token groups and a live tail
category: attention-kernels
secondary_categories:
  - low-level-gpu
  - model-specific
summary: "Score completed four-token groups with a weighted sum of positive query-key dot products.
  Keep the 511 highest-scoring groups plus the ungrouped tail. Prefill masks excluded tokens; decode
  gathers the selected keys."
hardware:
  - Radeon 8060S (gfx1151, Strix Halo RDNA3.5 APU)
hardware_features:
  - wave32
  - shared-memory bitonic sort
  - shared keep bitmap
  - templated group-count sort (N=512/1024/2048/4096)
  - compact gather
  - FP32 attention kernels with FP16 WMMA prefill operands
models:
  - Nace Hy4 Flash (Q4_K_M, gfx1151)
  - Hy4 family with 4-token compressor groups and 16 attention heads / 128-dim keys
model_features:
  - grouped/compressed KV history; each completed group represents 4 tokens
  - 16 query heads, 128-dim keys
  - history up to 16,384 positions (4,096 groups)
  - top-511 groups = 2044 tokens plus live tail; selected token count is bounded independently of context length
  - queries attend to selected history plus local/recent tail
bottleneck: compute
related:
  - sparse-attention-tensor-core-prefill
  - latent-sparse-attention-clustered-buckets
  - qwen-sparse-attention-qsa
  - sparse-indexer-topk-selection
  - interior-tile-mask-elision
  - sort-free-small-k-topk-multiblock-softmax
  - two-token-per-cta-longest-tiles-first-prefill-gqa
projects:
  - project: hipengine
    status: default
    date: 2026-12-14
    result: >-
      gfx1151 Nace Hy4 Flash Q4_K_M, greedy, FP32 cache, concurrency 1, no speculation, context
      2304, depths 2048, 33 outputs, 3 repeats, execution-profile fast: prefill 26.69 -> 199.47
      tok/s, decode 165.87 -> 69.53 ms/token (6.03 -> 14.38 tok/s); first 30/33 greedy outputs
      matched the reference, differing at output 31; selection/mask/gather tested at boundaries,
      ties and positions 8702 and 16383, with live checks at 2047-2049, reset, repeated public
      generation and all 12 sparse layers; kept as production feature, but end-to-end delta is
      confounded with faster projections and device-side session work and is not isolated to
      sparse history
lineage:
  origin: >-
    Original to hipEngine's gfx1151 Hy4 device session. The sparse-history kernels rank completed
    four-token compressor groups, keep a fixed top-511 group budget plus the live tail, mask
    prefill scores with a shared keep bitmap and gather compact decode keys; the mechanism is
    specific to Hy4's 4-token grouped history and 16-head 128-dim keys.
  credit:
    - shisa-ai/hipEngine contributors
  confidence: high
  source_urls:
    - https://github.com/shisa-ai/hipEngine
    - https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kernels/hip_gfx1151/hy4_glue.hip
    - https://github.com/shisa-ai/hipEngine/blob/main/docs/KERNELS.md
---

## What it does

Hy4's history is organized into 4-token compressor groups. Instead of letting every query attend
to the full compressed history, this technique scores completed groups, keeps a deterministic
top-511 group budget plus the live ungrouped tail, and makes prefill and decode consume the same
selected set. It targets a model-specific sparse-history bottleneck: naive full-history scoring,
sorting or irregular gather grows with context, while the model needs a bounded, deterministic set
of history keys per query.

For a query at position `pos`, only groups fully completed before the query are candidates; the
current or partial group is not scored. The selected token count is bounded by the 511-group budget
plus the live tail and is independent of context length, up to the device path's 16,384-position
(4,096-group) limit.

## How it works

1. **Score completed groups only.** For each completed group `g`, compute a group score from all
   16 heads: `score(g) = sum_h max(dot(q_h, k_g), 0) * w_h`, where `k_g` is the group key and `w_h`
   is a per-query, per-head weight (indexed by token and head). The positive-part ReLU prevents negative head alignments from canceling a
   positive match across heads. The score kernel bounds the group count by the number of groups
   completed before each row's query, so later rows in the same prefill chunk do not leak their
   already-written pooled keys into an earlier row's selection.
2. **Select top groups with a stable tiebreak.** Sort completed groups by descending score; ties
   break by ascending group position (older first). The implementation uses a shared-memory
   bitonic sort templated on the group-count power of two (`N = 512, 1024, 2048, 4096`), supporting
   histories up to 16,384 positions. Keep the top 511 groups (2,044 tokens) plus the live tail;
   the selected set is deterministic and bounded.
3. **Mask prefill, gather decode.** In prefill, compute the group-score matrix and build a shared
   keep bitmap, then mask scores for non-kept completed groups before the sink softmax. In decode,
   gather the selected compact keys (top-511 groups x 4 tokens plus the live tail) into the
   attention sequence; the gather count depends on position within the current 4-token group. The
   attention kernel then operates on the compact key set.

Reusable ideas: score completed compressor blocks rather than individual tokens (4x fewer
candidates); use a positive-part weighted multi-head score with a deterministic
descending-score/ascending-position tiebreak; keep a fixed top-K group budget plus a live tail;
share one keep bitmap between prefill masking and decode gather; template the sort on group count
to avoid dynamic-size shared-memory sort overhead.

## Why it fits the hardware and the model

- **4-token compression cuts the candidate count.** Grouping history into completed 4-token blocks
  means the scorer ranks groups, not tokens, reducing candidates by 4x and making a shared-memory
  sort of at most 4,096 entries practical on gfx1151.
- **The positive-part multi-head score is cheap and stable.** Computing the group score from 16
  heads with a positive-part dot and per-query, per-head weight fits the 16-head/128-dim key geometry, while
  the ascending-position tiebreak gives deterministic selections at equal scores.
- **Prefill and decode share one selection contract.** A shared keep bitmap for prefill masking
  and compact gather for decode keeps the selected history identical across both paths and avoids
  gathering unselected keys during decode.
- **Bounded history work fits a mobile APU.** Keeping 511 groups plus the live tail caps the
  history work independently of context length, and the templated bitonic sort avoids dynamic
  shared-memory sizing. The device path supports histories up to 16,384 positions; longer requests
  use the host implementation.

## Results

Measured on gfx1151 (Radeon 8060S), Nace Hy4 Flash Q4_K_M, greedy, FP32 cache, concurrency 1, no
speculation, context 2304, depths 2048, 33 outputs, 3 repeats, execution-profile fast, same prompt
IDs and one warmup per path:

| Path | Prefill (tok/s) | Decode (ms/token) | Decode (tok/s) |
| --- | ---: | ---: | ---: |
| Host session | 26.69 | 165.87 | 6.03 |
| Device session with sparse history | 199.47 | 69.53 | 14.38 |

The first 30 of 33 greedy outputs agreed with the reference; the paths differed at output 31.

Component validation covered selection, mask and gather at boundaries, tied scores, and positions
8,702 and 16,383; live checks covered finite logits and teacher tokens at 2,047-2,049, reset,
repeated public generation and all 12 sparse layers. The component checks passed and re-ran clean.

Production status: kept as a production feature. The end-to-end multipliers above measure the
whole session change, including faster projections and device-side session work, so they are not
isolated to sparse history; selection, mask and gather were verified independently.

## Tradeoffs and pitfalls

- **The end-to-end speedup is confounded.** The host-to-device session change also includes faster
  projections and device-side session work, so do not attribute the full prefill/decode gain to
  sparse history alone. Keep component-level selection/mask/gather verification separate from the
  session-level result.
- **Greedy agreement is not complete.** The paths matched the first 30 of 33 greedy outputs and
  differed at output 31. This is not a bit-exact claim and does not replace a full model-quality or
  retrieval gate.
- **The device path is bounded at 16,384 positions.** The sort supports 4,096 groups, so longer
  requests fall back to the host implementation. Re-check quality and speed before extending the
  device limit.
- **Sliding-history capacity matters.** Reserve enough sliding history for the first query before
  writing an entire prompt chunk; a window-sized ring can otherwise overwrite keys before that
  query reads them.
- **Keep the deterministic ordering.** Score only completed groups, break ties by earlier group
  position, and keep the 511-group budget plus live tail; changing any of these changes the
  selected set and can alter outputs.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine>), [Citation 2](<https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kernels/hip_gfx1151/hy4_glue.hip>), [Citation 3](<https://github.com/shisa-ai/hipEngine/blob/main/docs/KERNELS.md>)

## Related techniques

- [Tensor-core prefill attention over indexer-selected sparse KV rows](<./sparse-attention-tensor-core-prefill.md>)
- [Latent Sparse Attention with clustered buckets in a learned index space](<./latent-sparse-attention-clustered-buckets.md>)
- [Qwen Sparse Attention (QSA): pooled-key indexer plus split-KV attention over selected cells](<../model-specific/qwen-sparse-attention-qsa.md>)
- [GPU top-k selection for the sparse-attention indexer](<./sparse-indexer-topk-selection.md>)
- [Interior-tile classification and bounds-form masking](<./interior-tile-mask-elision.md>)
- [Sort-free small-k top-k/top-p sampler with multi-block vocabulary softmax](<../sampling/sort-free-small-k-topk-multiblock-softmax.md>)
- [2-token-per-CTA GQA=16 prefill attention with longest-tiles-first CTA scheduling](<./two-token-per-cta-longest-tiles-first-prefill-gqa.md>)

<!-- END GENERATED REFERENCES -->
