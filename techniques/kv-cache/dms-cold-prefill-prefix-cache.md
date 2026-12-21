---
id: dms-cold-prefill-prefix-cache
name: Host prefix cache for compact DMS hits and full-precision extensions
category: kv-cache
secondary_categories:
  - serving-system
  - speculative
summary: Compact decode KV cannot reconstruct prompt attention after pruning. Cache complete-prompt
  compact payloads, scales, positions, eviction flags, Conv/GDN recurrence and sampled-logit state
  on host; for extensions and branches restore cold BF16 pre-compaction KV, recurrence and raw
  predictor scores, compute only the suffix, then reselect retention over the combined prompt and
  rebuild compact decode storage. Reuse state, not generated output.
hardware:
  - AMD Radeon 8060S / Strix Halo (gfx1151)
hardware_features:
  - compact variable-extent DMS KV with BF16 and INT8 codecs
  - host prefix snapshots with separate byte budget
  - MTP speculative serving
model_features:
  - Qwen3.8-27B Q4_K_M with Conv/GDN recurrence and external DMS sidecar
  - natural 256-aligned prefix boundaries
models:
  - Qwen3.8-27B Q4_K_M
bottleneck: other
related:
  - compact-variable-extent-kv-dms
  - dms-bounded-append-tail-undo
  - one-pass-exact-budget-dms-prefill
  - host-staged-compact-dms-prefill
  - hybrid-prefix-cache-periodic-state-anchors
  - multi-session-prefix-cache-host-parking
  - speculative-state-in-prefix-cache
  - prefill-partition-schedule-oracle
projects:
  - project: hipengine
    status: default
    date: 2026-09-27
    result: "Qwen3.8-27B Q4_K_M on gfx1151: complete hits skipped prefill and packing. With a 1 GiB
      host budget, a repeated 12,001-token request reused 8,192 tokens in 941,096,960 bytes. Cached
      IDs matched the controls."
lineage:
  origin: "Built in hipEngine for compact DMS serving after complete-prompt compact snapshots could
    not reconstruct prompt attention; the design stores both compact decode state and cold
    pre-compaction KV for extension/branch reselection."
  credit:
    - shisa-ai/hipEngine contributors
  confidence: high
  source_urls:
    - https://github.com/shisa-ai/hipEngine
    - https://github.com/shisa-ai/hipEngine/blob/main/docs/API.md
    - https://github.com/shisa-ai/hipEngine/blob/main/docs/ENVS.md
    - https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kvcache/dms_prefix.py
---

## What it does

A compact DMS store retains only the rows selected by its learned eviction policy, so its compact
decode payload cannot reconstruct full-prompt attention for a later extension or branch. This
technique adds a cold-prefill host prefix cache for DMS: a complete-prompt hit restores compact
decode KV, scales, positions, eviction flags, Conv/GDN recurrence and sampled-logit state; an
extension or branch restores the cold BF16 pre-compaction KV, recurrence and raw predictor scores,
computes only the suffix, then reselects retention over the combined prompt and rebuilds compact
decode storage. It reuses state, not generated output, and requires complete token equality for a
complete hit.

## How it works

- **Capture complete and partial snapshots.** Store compact payloads, positions, eviction flags
  and INT8 scales without retaining source leases or allocator state; BF16 host-oracle floats are
  transported as their lossless BF16 bits. Capture Conv/GDN and sampled-logit state in the
  runtime wrapper. Admit an owned partial snapshot when the full prompt exceeds the cache budget,
  copying truncated planes so NumPy views cannot retain oversized backing allocations.
- **Restore into an independent destination.** Restore remaps extents to the destination's
  independently reserved ranges and restores state before sampling or ordinary decode. A complete
  token-equality hit requires the whole prompt; a shorter pruned prompt cannot reproduce fresh
  longer-prompt prefill, so an extended prompt misses a complete hit or uses a suffix boundary.
- **Reselect for extensions and branches.** Restore cold BF16 pre-compaction KV, recurrence and
  raw predictor scores, compute the suffix, and reselect retention over the combined prompt before
  rebuilding compact decode storage. The extended prompt's output is compared against an uncached
  control with the same partition, not a fresh one-shot prefill.
- **Use natural recurrent boundaries.** Prioritize actual recurrent chunk ends when selecting
  capture boundaries; block-grid positions can fall between chunk ends and produce no completed
  snapshot. For chunk-outer execution, select the actual scratch width rather than the linear
  layer setting.
- **Keep a separate host budget.** Dense prefix retention stays at 1 GiB; DMS defaults to 4 GiB,
  with Flash-Next using half of free device memory up to 32 GiB. Up to 16 entries are retained;
  an explicit byte override applies to either route.
- **Prime NextN from cached target state.** AR-origin entries prime NextN from cached target
  hidden rows without target replay; MTP branches restore the natural target/NextN checkpoint.
  Keep `natural_ids_equal=false` visible when an extended mixed-language prompt differs from fresh
  whole-prompt execution but matches the same-partition uncached control.

## Why it fits the hardware and the model

Qwen3.8-27B Q4_K_M combines full-attention layers with Conv/GDN recurrence, so a prefix cache
must restore both KV and recurrent state. Its DMS sidecar makes naive dense-page sharing unsound:
eviction decisions depend on the full prompt length and attention precedes compaction. On
gfx1151, the production singleton path serves from a local W256 sidecar and BF16/INT8 codecs; the
host cache lets repeated prompts and natural checkpoints skip target prefill chunks while keeping
device allocations at zero after close. The separate 4 GiB host ceiling avoids forcing long DMS
snapshots into the dense cache's 1 GiB limit.

## Results

| Case | Result |
| --- | --- |
| Complete hits, gfx1151 Qwen3.8-27B Q4_K_M | INT8 lengths 127/256/300, sampled INT8 length 300 and greedy BF16 length 300 passed cache-off/fresh/cached comparisons; zero prefill chunks and zero streaming-pack calls on hits; zero tracked device allocations after close |
| Bounded partial snapshot, 12,001 tokens, 1 GiB budget | repeated request reused 8,192/12,001 tokens; retained host arrays 941,096,960 bytes; six cache-off/radix/matched requests produced exact cached IDs and zero tracked allocations |
| NextN/extensions | BF16/INT8 AR-to-MTP at 127/128/300 matched IDs; 1200-token MTP branch restored natural 1024-token target/NextN checkpoint and matched uncached IDs; AR-origin entries primed NextN without target replay |
| Extended mixed-language prompt | differed from fresh whole-prompt execution but matched uncached same 255/2/256 partition across full-vocab logits, Conv/GDN state, raw predictor scores, retention decisions and IDs; `natural_ids_equal=false` recorded |
| Separate 4 GiB default | six public MTP requests at 12,001 tokens with full reuse, zero target prefill chunks, matched uncached token equality, zero tracked allocations; default path passed at 6,145 and 12,001 tokens |

## Tradeoffs and pitfalls

- **Compact decode KV cannot reconstruct prompt attention.** Do not treat a pruned compact
  snapshot as dense prefix KV; store the cold BF16 pre-compaction state for extensions and
  branches.
- **Full token equality is required for complete hits.** A shorter prompt, changed tokenizer or
  modified configuration must miss or use a suffix boundary; never silently reuse a partial
  snapshot as a complete hit.
- **Natural boundaries matter.** Capturing only block-grid positions can yield no snapshot when
  recurrent chunks end elsewhere; choose actual recurrent chunk ends and the actual chunk-outer
  scratch width.
- **Partition-scoped equality.** An extended prompt can differ from fresh one-shot prefill while
  matching an uncached execution with the same partition; report both rather than claiming
  universal bit equality.
- **Host memory is a separate budget.** DMS snapshots include cold dense prompt KV, predictor
  planes and hidden rows; sharing the dense 1 GiB ceiling forces partial hits, while a separate
  budget trades host RAM for suffix work.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine>), [Citation 2](<https://github.com/shisa-ai/hipEngine/blob/main/docs/API.md>), [Citation 3](<https://github.com/shisa-ai/hipEngine/blob/main/docs/ENVS.md>), [Citation 4](<https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kvcache/dms_prefix.py>)

## Related techniques

- [Compact variable-extent KV with dynamic memory sparsification](<./compact-variable-extent-kv-dms.md>)
- [Shared append-only undo buffer for speculative DMS verification](<./dms-bounded-append-tail-undo.md>)
- [One-pass exact-budget DMS prefill with per-head row reservation](<./one-pass-exact-budget-dms-prefill.md>)
- [Host staging of completed compact DMS layers during prefill](<./host-staged-compact-dms-prefill.md>)
- [Hybrid-model prefix cache with recurrent-state snapshots at periodic block boundaries](<./hybrid-prefix-cache-periodic-state-anchors.md>)
- [Multi-session prefix cache: park idle conversation lineages' KV/state in host RAM and restore on return](<./multi-session-prefix-cache-host-parking.md>)
- [Saving drafter/MTP state in prefix-cache entries and keeping positions exact after speculative stops](<./speculative-state-in-prefix-cache.md>)
- [Matched prefill partitions for prefix-cache correctness checks](<../methodology/prefill-partition-schedule-oracle.md>)

<!-- END GENERATED REFERENCES -->
