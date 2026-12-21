---
id: dms-bounded-append-tail-undo
name: Shared append-only undo buffer for speculative DMS verification
category: kv-cache
secondary_categories:
  - speculative
summary: "Save only the slots that speculative verification can overwrite. Share one undo buffer
  across checkpoints if every head has room and no eviction can occur before verification ends.
  Otherwise snapshot the full store."
hardware:
  - AMD Radeon RX 7900 XTX (gfx1100, 24 GB)
hardware_features:
  - compact variable-extent DMS KV with INT8 payload and FP32 scales
  - speculative MTP verification with transactional rollback
model_features:
  - Qwen3.8-27B Q4_K_M with exact-budget W8192 retention
  - bounded append-only speculative window
models:
  - Qwen3.8-27B Q4_K_M
bottleneck: other
related:
  - compact-variable-extent-kv-dms
  - speculative-rollback-journal-copy-minimization
  - snapshot-recurrent-state-rollback
  - replay-ssm-verify-rollback
  - dms-cold-prefill-prefix-cache
  - one-pass-exact-budget-dms-prefill
projects:
  - project: hipengine
    status: default
    date: 2026-10-21
    result: "RX 7900 XTX, Qwen3.8-27B Q4_K_M, INT8 KV with FP32 scales, W8192, prefix cache off:
      both 16,384-input/64-output requests matched baseline IDs. Each used 20 bounded journals, no
      full snapshots and no evictions."
lineage:
  origin: "Built in hipEngine to avoid full-store transactional snapshots during compact-DMS
    speculative verification when a proof shows only append-tail writes can occur."
  credit:
    - shisa-ai/hipEngine contributors
  confidence: high
  source_urls:
    - https://github.com/shisa-ai/hipEngine
    - https://github.com/shisa-ai/hipEngine/blob/main/docs/reference/KV-DMS-INTEGRATION.md
    - https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kvcache/dms.py
    - https://github.com/shisa-ai/hipEngine/blob/main/tests/test_unit_dms_append_journal.py
---

## What it does

Speculative verification needs rollback so rejected draft rows do not corrupt compact DMS state.
The conservative implementation snapshots the full store per cycle. When every head has reserved
capacity and no existing or new eviction candidate can expire through the full row horizon, only
appended suffix slots can change. This technique takes one host-owned append-tail undo image per
cycle, lets intermediate row checkpoints share that image, and rolls back only the appended
suffix. The initial image stays alive until verifier finalization completes.

## How it works

- **Prove the append-only window.** Check per-head capacity reservation and that no existing or
  new eviction candidate can expire through the full row horizon. If the proof fails, or the store
  has host-reference payloads or noncanonical unused host metadata, fall back to the existing full
  store transaction.
- **Take one host-owned undo image.** Snapshot the append-tail BF16/INT8 payloads, FP32 scales,
  positions, eviction flags and device live counts into host-owned storage. Device helpers
  validate inputs before mutation, require live device planes, allocate no GPU memory and do not
  mutate the shared host snapshot.
- **Share the image across row checkpoints.** Intermediate row checkpoints reference the initial
  undo image instead of copying the store again. Rollback restores only the appended suffix and
  updates live counts/positions transactionally.
- **Keep rollback alive through finalization.** Retain the initial undo image until
  `Qwen35GGUFTransactionalVerifier.finish()` completes: prefix selection must not destroy
  rollback ability before resident restoration, position publication, synchronization and
  scheduler commit finish. Open-journal close restores resident state as well as KV and remains
  retryable after a copy failure.
- **Expose transaction counts.** Report cumulative `append_journal_transactions` and
  `full_journal_transactions` in DMS operation diagnostics so callers can verify the bounded path
  actually ran.

## Why it fits the hardware and the model

On a 24 GB RX 7900 XTX serving Qwen3.8-27B Q4_K_M with MTP, INT8 KV, FP32 scales and exact-budget
W8192 retention, speculative cycles frequently verify short append tails. Copying the full compact
store for every cycle is unnecessary when the retention policy has a protected recent window and
capacity reservations prevent expiry within the row horizon. Bounding undo to one host-owned
append-tail image reduces transaction work without changing retention, codec arithmetic, model
execution or GPU allocation sizes.

## Results

| Validation | Result |
| --- | --- |
| Public serving | RX 7900 XTX, Qwen3.8-27B Q4_K_M, MTP, INT8 KV, FP32 scales, W8192 retention, prefix off: two 16,384-input/64-output requests matched the first 64 committed baseline IDs; each used 20 bounded journals, 0 full journals, 20 speculative cycles, 0 evictions; 42 accepted and 16 rejected draft tokens; readiness passed before/after |

The coverage includes inclusive expiry boundaries, unavailable capacity, ragged live counts,
nonzero extent bases, neighbor slots, both codecs and incomplete device rows.

## Tradeoffs and pitfalls

- **The proof is narrow by design.** If any head lacks reserved capacity, an eviction candidate
  can expire through the horizon, or store ownership/extent layout can move, use the full
  transaction.
- **Do not retire the initial image early.** Prefix selection happens before resident
  restoration, position publication, synchronization and scheduler commit; retiring the undo
  image at selection time leaves selected KV positions unrestorable on a later failure.
- **Host-reference payloads need the full path.** The append-tail helpers assume live device
  planes and fixed ownership; fall back rather than trying to stage host references.
- **No throughput claim.** The public serving run proves correctness and transaction counts, not
  a measured speedup.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine>), [Citation 2](<https://github.com/shisa-ai/hipEngine/blob/main/docs/reference/KV-DMS-INTEGRATION.md>), [Citation 3](<https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kvcache/dms.py>), [Citation 4](<https://github.com/shisa-ai/hipEngine/blob/main/tests/test_unit_dms_append_journal.py>)

## Related techniques

- [Compact variable-extent KV with dynamic memory sparsification](<./compact-variable-extent-kv-dms.md>)
- [Speculative rollback journal: omit append-only KV and fold mutable snapshots into producers](<../speculative/speculative-rollback-journal-copy-minimization.md>)
- [Snapshot-based recurrent/conv state rollback after rejected drafts](<../linear-attention-ssm/snapshot-recurrent-state-rollback.md>)
- [ReplaySSM: read-only recurrent state during verify, replay accepted tokens](<../linear-attention-ssm/replay-ssm-verify-rollback.md>)
- [Host prefix cache for compact DMS hits and full-precision extensions](<./dms-cold-prefill-prefix-cache.md>)
- [One-pass exact-budget DMS prefill with per-head row reservation](<./one-pass-exact-budget-dms-prefill.md>)

<!-- END GENERATED REFERENCES -->
