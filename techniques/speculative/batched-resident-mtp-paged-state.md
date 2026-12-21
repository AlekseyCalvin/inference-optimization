---
id: batched-resident-mtp-paged-state
name: Batched resident MTP with paged KV, per-slot draft state, and hidden+MTP-KV prefix checkpoints
category: speculative
secondary_categories:
  - serving-system
  - kv-cache
  - prefill-batching
summary: "Batch draft and verification work across up to eight resident requests while keeping draft
  state separate per slot. Cache target hidden rows alongside paged target and draft KV so prefix
  hits need only process the suffix and root token."
hardware:
  - Radeon 8060S (gfx1151, Strix Halo RDNA3.5 APU)
hardware_features:
  - paged KVLiveSpans store with copy-on-write pages and refcounts
  - shared radix prefix entries
  - per-slot MTP state and batched target verify up to 8 rows
model_features:
  - model-attached MTP draft head
  - 8 resident request slots
  - explicit MTP serving (automatic promotion gated on serving evidence)
  - shared-prefix speculative requests
models:
  - NemoChonk-Nano-95B-A7B-Preview (gfx1151)
bottleneck: serving throughput
related:
  - speculative-state-in-prefix-cache
  - global-arbitrary-page-kv-pool-generation-radix
  - batched-kv-only-mtp-prompt-priming
  - hybrid-prefix-cache-periodic-state-anchors
  - width-aware-adaptive-mtp-policy
  - reusable-target-verify-graph-device-accept-commit
  - stable-slots-dense-execution-rows
projects:
  - project: hipengine
    status: default
    date: 2026-12-18
    result: "gfx1151 NemoChonk real checkpoint, W8/FP8 default, 64-token prompts, 32 decode tokens, SubmitPollTextGenerator capacity 8: AR aggregate 26.99 / 41.28 / 62.74 / 81.26 tok/s at capacity 1/2/4/8; adaptive MTP (all drafts accepted) 53.07 / 73.17 / 90.21 / 96.71 tok/s; eight distinct prompts MTP 59.83 vs AR 74.34 tok/s with 179/213 drafts accepted (84.0%), so automatic MTP remains off; batched MTP matched AR IDs at every capacity and variable budget"
  - project: hipengine
    status: default
    date: 2026-12-18
    result: "gfx1151 NemoChonk 520-token prompt: AR prefix reuse 2.241 s fresh -> 0.139 s reusing 512 tokens (16.1x); MTP prefix reuse 2.343 -> 0.158 s (14.8x) with hidden rows and MTP KV pages restored, identical greedy IDs/text, prefilled 8 tokens, tiny-fixture MTP forward tokens 520 -> 9"
lineage:
  origin: Original to shisa-ai/hipEngine's NemoChonk gfx1151 serving work; it combines a paged
    KVLiveSpans target/draft store, per-slot MTP state, batched draft/verify scheduling, and
    speculative prefix checkpoints that retain target hidden rows and MTP KV pages.
  credit:
    - shisa-ai/hipEngine contributors
  confidence: high
  source_urls:
    - https://github.com/shisa-ai/hipEngine
    - https://github.com/shisa-ai/hipEngine/blob/main/hipengine/runtime/nemochonk_device.py
    - https://github.com/shisa-ai/hipEngine/blob/main/hipengine/generation/nemochonk.py
    - https://github.com/shisa-ai/hipEngine/blob/main/docs/model-cards/MODEL-NEMOCHONK.md
---

## What it does

A single-request MTP path keeps one draft state and one flat target KV cache. Serving eight
resident rows with speculative decoding needs per-slot draft state, paged target and draft caches
that can share prefix pages, and batched draft/verify/update work that preserves each row's
history. This implementation puts target and MTP caches on a shared `KVLiveSpans` paged pool with
copy-on-write pages and radix prefix entries, runs explicit MTP across up to eight rows with
per-slot draft state, and extends speculative prefix entries to retain target hidden rows and MTP
KV pages so a reused speculative prefix skips shared prefill and processes only the suffix plus
the root token.

## How it works

- **Paged target and draft KV.** The runtime adds a paged `KVLiveSpans` store with per-slot block
  tables, reference counts, copy-on-write and LRU prefix retention/eviction. Target and MTP
  sparse MQA/indexer kernels consume the paged layout, and shared prefix save/match/restore works
  across slots and sessions without a session key.
- **Per-slot MTP state and batching.** Each resident slot owns its MTP state. Explicit MTP runs a
  batched draft head, update and target-verify path across up to eight rows; exact verification
  batches of eight or more tokens route through sorted MXFP4 experts and 16-row W8 dense chunks,
  while the logit/verify row capacity is raised to 32. The serving declaration advertises
  `max_group_rows=8` under `nemochonk_mtp_bf16_batched_chain`.
- **Speculative prefix checkpoints.** A prefix entry saved by a speculative request stores target
  state, paged KV pages, target hidden rows and MTP KV pages/position. Restoring it skips the
  shared target prefill, lets the drafter be primed from restored hidden rows, and advances MTP
  prefill incrementally over only the suffix. AR-only entries are skipped by speculative rows
  because they have no hidden prefix.
- **Capacity and policy.** Automatic MTP promotion stays off because distinct prompts at width 8
  can make MTP trail AR; explicit MTP is admitted up to eight rows. Counters and observability
  report `hidden_entries` and `mtp_entries` so route use is verified rather than inferred.

## Why it fits the hardware and the model

On gfx1151, eight resident rows share the GPU and the checkpoint's paged KV pool. Copy-on-write
radix pages let concurrent rows reuse a common prefix without duplicating pages, while per-slot
MTP state keeps batched draft/verify independent. Retaining hidden rows and MTP KV pages matters
for speculative serving because re-prefilling the drafter over a shared 512-token prefix costs
more than the suffix itself; the 14.8x reuse reduction came from removing that repeated work.
The negative distinct-prompt result is part of the design: automatic promotion waits for serving
evidence rather than assuming all-accepted capacity throughput generalizes.

## Results

| Measurement (gfx1151, NemoChonk real checkpoint, capacity 8) | Result |
|---|---:|
| AR aggregate at capacity 1/2/4/8 | 26.99 / 41.28 / 62.74 / 81.26 tok/s |
| Adaptive MTP (all drafts accepted) at capacity 1/2/4/8 | 53.07 / 73.17 / 90.21 / 96.71 tok/s |
| Eight distinct prompts | MTP 59.83 vs AR 74.34 tok/s; 179/213 drafts accepted (84.0%) |
| 520-token AR prefix reuse | 2.241 s fresh -> 0.139 s (16.1x) |
| 520-token MTP prefix reuse | 2.343 s fresh -> 0.158 s (14.8x) |
| Tiny-fixture MTP forward tokens on reuse | 520 -> 9 |

Batched MTP matched AR token IDs at every capacity and variable budget. Grouped vs sorted
exact-verify logits on a 32-row batch had max abs diff 0.0 and 32/32 argmax. HTTP width-8 checks
covered startup, non-streaming, streaming, 4/8 concurrent AR, 8 concurrent explicit MTP, sampled
MTP, stateful session prefix reuse and `/v1/models` reporting the batched MTP declaration.

## Tradeoffs and pitfalls

- **All-accepted throughput is not serving throughput.** Distinct prompts at width 8 made MTP
  trail AR; keep automatic promotion gated on retained serving-evidence rows.
- **Prefix entries must preserve hidden and MTP state together.** An AR-only entry has no hidden
  prefix; restoring a partial entry would silently re-prime or corrupt speculative state. Preserve
  an existing hidden entry when an AR request saves the same tokens.
- **Pool reservation and COW.** The MTP runner reserves four slot-widths of pool pages for
  retained prefixes; release/match/restore must free and restore MTP pages together or leaks and
  stale state follow.
- **Close/recreate ordering.** Clear prefix entries before closing or recreating MTP runners so
  retained pages do not point at freed state.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine>), [Citation 2](<https://github.com/shisa-ai/hipEngine/blob/main/hipengine/runtime/nemochonk_device.py>), [Citation 3](<https://github.com/shisa-ai/hipEngine/blob/main/hipengine/generation/nemochonk.py>), [Citation 4](<https://github.com/shisa-ai/hipEngine/blob/main/docs/model-cards/MODEL-NEMOCHONK.md>)

## Related techniques

- [Saving drafter/MTP state in prefix-cache entries and keeping positions exact after speculative stops](<../kv-cache/speculative-state-in-prefix-cache.md>)
- [Global arbitrary-page KV pool with generation-checked radix snapshots](<../kv-cache/global-arbitrary-page-kv-pool-generation-radix.md>)
- [Batched KV-only MTP prompt priming](<./batched-kv-only-mtp-prompt-priming.md>)
- [Hybrid-model prefix cache with recurrent-state snapshots at periodic block boundaries](<../kv-cache/hybrid-prefix-cache-periodic-state-anchors.md>)
- [Width-aware adaptive MTP depth policy with batch synchronization and sticky AR fallback](<./width-aware-adaptive-mtp-policy.md>)
- [Reusable target-verification graph with device-side accept and selected-state commit](<./reusable-target-verify-graph-device-accept-commit.md>)
- [Stable scheduler slots with dense execution rows in certified physical buckets](<../serving-system/stable-slots-dense-execution-rows.md>)

<!-- END GENERATED REFERENCES -->
