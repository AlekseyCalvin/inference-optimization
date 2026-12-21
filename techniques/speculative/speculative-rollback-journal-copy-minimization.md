---
id: speculative-rollback-journal-copy-minimization
name: "Speculative rollback journal: omit append-only KV and fold mutable snapshots into producers"
category: speculative
secondary_categories:
  - linear-attention-ssm
  - kv-cache
  - launch-fusion
summary: Reduce rollback state copies to only mutable recurrent/conv/hidden/cursor state, let rejected suffixes be hidden by committed metadata instead of copying the append-only KV prefix, and fold the immutable pre-verify snapshot into the Conv/GDN producers; on gfx1151 this cut a 4K synchronized host target-backup window from 1.5 ms to 0.7 ms and on W7900 removed seven snapshot launches and 635 MB peak bytes.
hardware:
  - AMD Radeon Pro W7900 (gfx1100, 48 GB)
  - Radeon 8060S / Strix Halo (gfx1151)
hardware_features:
  - completed-checkpoint transaction journal
  - pointer-table state snapshot and producer-folded capture
  - KVLiveSpans committed metadata for hiding rejected rows
model_features:
  - hybrid GDN + full-attention targets
  - MTP/NextN speculative chain verification
  - PARO W4 and dense GGUF targets
models:
  - Qwen3.6-35B-A3B PARO
  - Qwen3.6-27B Q4_K_M
bottleneck: VRAM capacity
related:
  - reusable-target-verify-graph-device-accept-commit
  - snapshot-recurrent-state-rollback
  - replay-ssm-verify-rollback
  - compressed-window-kv-speculative-rewind
  - global-arbitrary-page-kv-pool-generation-radix
  - batched-kv-only-mtp-prompt-priming
projects:
  - project: hipengine
    status: default
    date: 2026-10-24
    result: "gfx1151 PARO Qwen3.6-35B-A3B W4 BF16 KV: target backup copies mutable state/cursors with kv_rows=0, omitting append-only KV prefix; natural decode 64.45 -> 64.58 tok/s (+0.20%) and 4K 46.16 -> 47.03 tok/s (+1.88%), confirmed +0.31%/+1.90%; synchronized target-backup windows 748 -> 696 us, 842 -> 694 us, and 1497 -> 691 us at 4K; 21/21 decode medians improve, 294 calls exact"
  - project: hipengine
    status: default
    date: 2026-08-05
    result: "W7900 exact dense Qwen3.6-27B verify: pointer-table snapshot collapsed 96 pre-verify state copies to one launch; folding immutable capture into Conv/GDN producers removed the final seven snapshot launches and 635,437,056 peak bytes, saved 1.593 ms in the direct family, and reduced 10-prompt/24-output (docs natural25) target-verify wall by 0.140%/0.296%/0.506% at B1/B2/B3 (speed +0.14/+0.30/+0.51%)"
lineage:
  origin: hipEngine's shared completed-checkpoint journal and producer-folded rollback snapshot; both units keep the exact accepted-state semantics while eliminating redundant copies of data that is append-only or already available in a producer.
  credit:
    - shisa-ai/hipEngine contributors
  confidence: high
  source_urls:
    - https://github.com/shisa-ai/hipEngine
    - https://github.com/shisa-ai/hipEngine/blob/main/docs/reference/SHARED-SPECULATIVE-OPTIMIZATION.md
    - https://github.com/shisa-ai/hipEngine/blob/main/docs/reference/NATIVE_SPEC_CYCLE.md
---

## What it does

Speculative verification advances recurrent, conv, hidden and KV state through all draft rows; rejection must restore the state after the last accepted row. Naively snapshotting everything before verify copies the whole live KV prefix as well as mutable state, and writing a separate pre-verify snapshot kernel adds launches and peak bytes. Two reductions are safe because they preserve the same restore oracle:

1. **Omit append-only KV from the mutable-state journal.** Target execution captures only mutable recurrent/hidden state and cursor metadata (`kv_rows=0`); it appends KV at the root cursor and hides rejected suffixes through committed metadata. The immutable prefix bytes are never copied for rollback.
2. **Fold the snapshot into producers.** Instead of launching a separate pre-verify state copy, capture the immutable pre-verify state inside the Conv/GDN chain producers that already write those buffers, while preserving post-selected-commit rollback.

## How it works

- **Completed-checkpoint journal.** A restore is published only after capture succeeds; rollback runs restores in reverse order, attempts both target and provider owners even if one restore fails, retains failed restores for retry, and clears completed/committed snapshots. Capture failure cannot recycle a stale spare slot; repeated outer rollback is idempotent.
- **Mutable-only backup.** For PARO target execution, the spare-slot backup copies mutable recurrent state, hidden state and device/host cursors, with `kv_rows=0`. The verifier appends KV at the root cursor; accepted-row metadata advances the visible prefix and rejected suffix rows are never committed, so no live-prefix copy is needed.
- **Producer-folded capture.** The first exact dense implementation collapsed 96 separate pre-verify state copies to one pointer-table snapshot launch per cycle. The next default folds that immutable capture into the Conv/GDN chain producers while preserving the post-selected-commit rollback point, removing the remaining seven snapshot launches and 635,437,056 peak bytes.
- **No second undo owner.** Packed routes that already own a transaction keep their owner-local journal instead of stacking a duplicate adapter undo. Provider and target restores are bounded and validated with failure injection.

## Why it fits the hardware and the model

Hybrid GDN layers have mutable recurrent/conv state that cannot be truncated like attention KV, so some rollback snapshot is necessary. But the live KV prefix is append-only and can be hidden by metadata, and the pre-verify recurrent state is already read/written by the Conv/GDN producers. Removing those redundant bytes and launches cuts both copy bandwidth and graph node count without changing model math. On gfx1151 the 4K synchronized host backup window fell by more than half; on W7900 the producer-folded snapshot reduced peak bytes by 635 MB.

## Results

| Measurement | Before | After | Change |
| --- | ---: | ---: | --- |
| gfx1151 PARO 4K target-backup synchronized window | 1,497 us | 691 us | -54% |
| gfx1151 PARO 512-input target-backup window | 842 us | 694 us | -18% |
| gfx1151 PARO natural decode | 64.45 tok/s | 64.58 tok/s | +0.20% (confirmed +0.31%) |
| gfx1151 PARO 4K decode | 46.16 tok/s | 47.03 tok/s | +1.88% (confirmed +1.90%) |
| W7900 dense pre-verify state copies | 96 launches | 1 pointer-table launch | then producer-folded |
| W7900 producer-folded snapshot | 7 extra launches, 635,437,056 peak bytes | 0 extra launches | -1.593 ms direct family |
| W7900 10-prompt/24-output target-verify wall B1/B2/B3 | — | — | -0.140% / -0.296% / -0.506% wall (speed +0.14/+0.30/+0.51%) |

All 21 PARO paired cases preserved IDs and acceptance, with 294 timing calls validated and zero tracked allocation deltas; failure-injection tests compare mutable state, device/host cursors, provider hidden/KV and live target KV after rollback.

## Tradeoffs and pitfalls

- **Only omit data whose visibility is truly append-only.** Attention KV rows can be hidden by committed metadata; recurrent/conv/hidden/cursor state and provider caches must still be restored or producer-folded.
- **The restore oracle must cover more than tokens.** Compare mutable state, device and host cursors, provider hidden/KV, live target KV and score validity after injected failure; token equality alone can pass while state is stale.
- **Invalidate unsnapshotted scores.** Restoring hidden/cursors without restoring score buffers must mark scores invalid until the next result-producing advance.
- **Keep the right undo owner.** A packed route with its own transaction journal should not acquire a second adapter undo layer.
- **Failure injection is part of the mechanism.** Test failed capture, failed restore, retry, cancellation and reclaim; a restore that fails must remain retryable and must not recycle the proposer.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine>), [Citation 2](<https://github.com/shisa-ai/hipEngine/blob/main/docs/reference/SHARED-SPECULATIVE-OPTIMIZATION.md>), [Citation 3](<https://github.com/shisa-ai/hipEngine/blob/main/docs/reference/NATIVE_SPEC_CYCLE.md>)

## Related techniques

- [Reusable target-verification graph with device-side accept and selected-state commit](<./reusable-target-verify-graph-device-accept-commit.md>)
- [Snapshot-based recurrent/conv state rollback after rejected drafts](<../linear-attention-ssm/snapshot-recurrent-state-rollback.md>)
- [ReplaySSM: read-only recurrent state during verify, replay accepted tokens](<../linear-attention-ssm/replay-ssm-verify-rollback.md>)
- [In-place rewind of windowed/compressed attention state after verify](<../kv-cache/compressed-window-kv-speculative-rewind.md>)
- [Global arbitrary-page KV pool with generation-checked radix snapshots](<../kv-cache/global-arbitrary-page-kv-pool-generation-radix.md>)
- [Batched KV-only MTP prompt priming](<./batched-kv-only-mtp-prompt-priming.md>)

<!-- END GENERATED REFERENCES -->
