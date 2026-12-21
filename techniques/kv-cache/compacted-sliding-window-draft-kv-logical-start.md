---
id: compacted-sliding-window-draft-kv-logical-start
name: Bounded sliding-window draft KV compacted in place with a logical absolute start
category: kv-cache
secondary_categories:
  - speculative
  - serving-system
summary: Keep a sliding-window drafter's KV in a bounded physical buffer whose rows are addressed
  by absolute token position plus a logical start, compacting the live suffix into two disjoint
  spans with a device memcpy when full. On Muse Glimmer 1.5 DFlash2 the 7,168-row buffer uses
  0.137 GiB instead of a dense 2.5 / 20 GiB cache at 131k / 1M tokens, while preserving absolute
  RoPE positions, snapshot import of older dense arrays, and a rewind chunk for prefix reuse.
hardware:
  - Radeon Pro W7900 (gfx1100, 48 GB)
hardware_features:
  - device-to-device memcpy compaction
  - sliding-window attention over absolute positions
  - bounded physical KV allocation
  - HIP graph draft and verify paths
model_features:
  - DFlash2 five-layer sliding-window drafter
  - 2,048-token sliding window, 1,024-token injection chunk, 16-token draft block
  - absolute RoPE positions
  - target-tap KV injection
  - prefix-cache and snapshot restore
models:
  - Muse Glimmer 1.5 30B (UD-Q4_K_XL) + DFlash2 assistant
bottleneck: VRAM capacity
related:
  - draft-kv-in-target-swa-slots
  - compressed-window-kv-speculative-rewind
  - speculative-state-in-prefix-cache
  - dflash-block-diffusion-drafter
  - dflash-greedy-verify-tap-handoff
  - longest-common-token-prefix-reuse
projects:
  - project: hipengine
    status: default
    date: 2026-12-20
    result: "W7900 gfx1100 Muse Glimmer 1.5 + DFlash2: capacity min(context, 2*(window+chunk)+max(chunk,block)) = 7,168 rows for window 2048 / inject chunk 1024 / block 16, 0.137 GiB physical KV versus 2.5 GiB dense at 131k and 20 GiB at 1M tokens (size calculation); device-memcpy compaction preserves absolute positions and RoPE; snapshots save the resident suffix with its logical start and import older dense arrays; unit window tests and live DFlash2/replay tests pass (13 passed, one gfx1151 skip)"
lineage:
  origin: Built in hipEngine for the Muse Glimmer 1.5 DFlash2 drafter to keep draft KV on device while bounding its physical storage. The drafter keeps absolute token positions for RoPE, compacts a sliding-window suffix by device memcpy into two disjoint spans, records a logical start for snapshots, and keeps a prefill chunk of headroom for rewind.
  credit:
    - shisa-ai/hipEngine contributors
  confidence: high
  source_urls:
    - https://github.com/shisa-ai/hipEngine
    - https://github.com/shisa-ai/hipEngine/blob/main/hipengine/runtime/muse_glimmer_dflash.py
    - https://github.com/shisa-ai/hipEngine/blob/main/hipengine/generation/muse_glimmer_dflash.py
    - https://github.com/shisa-ai/hipEngine/blob/main/hipengine/generation/muse_glimmer_gguf.py
    - https://github.com/shisa-ai/hipEngine/blob/main/hipengine/runtime/muse_glimmer_context.py
    - https://github.com/shisa-ai/hipEngine/blob/main/tests/test_unit_muse_draft_window.py
---

## What it does

A DFlash2 drafter keeps its own K/V cache over target hidden-state taps for a sliding window (2,048
tokens on Muse Glimmer 1.5). Allocating that cache for the target's full context is wasteful: at
131,072 and 1,048,576 tokens a dense cache would need 2.5 GiB and 20 GiB even though the drafter only
reads the last 2,048 positions. Shrinking the physical buffer changes the indexing contract, because
attention and RoPE still need absolute token positions and prefix snapshots may be restored at any
offset.

The technique keeps a bounded physical buffer with a logical absolute start (`kv_start`). Append
positions are physical offsets, attention slices are translated by the logical start, and when the
buffer fills the live suffix is copied to the front by device memcpy. The buffer keeps an extra
prefill chunk of headroom so the target can rewind to a prefill boundary after an eviction, and
snapshots store the physical suffix together with its absolute start.

## How it works

- **Capacity formula.** For a sliding-window drafter the physical capacity is
  `min(context, 2 * (window + chunk) + max(chunk, block))`; with `window = 2048`,
  `chunk = 1024` and `block = 16` that is 7,168 rows. A dense drafter (`window = 0`) or a context
  shorter than the bound keeps the full context capacity.
- **Two-span compaction.** `_reserve(tokens)` returns the physical append offset. If the live span
  plus the new tokens fits, it appends normally. Otherwise it keeps `window + chunk` rows, requires
  that the live span is at least twice that (`held >= 2 * keep`, so the source and destination spans
  do not overlap), copies those rows to the front with a device-to-device memcpy, advances
  `kv_start` to `ctx_len - keep`, and returns the new offset. If compaction would overlap live rows
  or leave no room for the tokens, it raises instead of silently corrupting the window.
- **Absolute positions.** Token positions and RoPE stay absolute; the kernel translates a key range
  by subtracting `kv_start` when forming the physical slice. No stored position, rope table or
  attention bound is rewritten during compaction.
- **Resume and truncation.** `can_resume(length)` accepts zero, a drafter with no compaction yet, or
  a length at least `kv_start + sliding_window`. A prefix that would need evicted rows is rejected;
  the provider starts the request over instead of reading stale rows. `truncate` rejects a rollback
  that crosses the evicted boundary. The extra chunk exists specifically so a rollback to a prefill
  boundary remains inside the live window after eviction.
- **Snapshots and older dense arrays.** `save_kv` writes only the resident suffix `[kv_start, rows)`
  and the snapshot metadata records the absolute start (`drafter_kv_start`). `load_kv` accepts older
  dense arrays with `start = 0`, skips rows beyond the bounded capacity, sets
  `kv_start = start + skip`, and rejects a snapshot that does not cover the live sliding window.
- **Unreturned tails.** A verify block can accept rows past EOS or `max_tokens`. Before exposing
  state to prefix reuse or snapshots, the provider truncates both the target session and the drafter
  to `min(drafter.context_length, session.history.size, prompt_tokens + generated_tokens)`, so accepted but
  unreturned block tails are not cached.

## Why it fits the hardware and the model

On a 48 GB W7900 the target model and its contiguous BF16 KV dominate memory; the DFlash2 assistant's
5-layer draft KV is small per row but would grow linearly with context if stored densely. Bounding it
to two sliding windows plus a rewind chunk makes the drafter's KV a fixed 0.137 GiB cost independent
of the target context. Device memcpy of a few MiB is cheap relative to recomputing draft context or
moving it through the host, and keeping absolute positions avoids touching RoPE tables or graph
position buffers when the physical base moves.

The formula also leaves enough room for the two operations that look backward: speculative rollback
after rejected drafts and target rewind to a prefill boundary. The logical-start snapshot field makes
the compact layout interoperable with older dense snapshots instead of forcing a migration.

## Results

Muse Glimmer 1.5 30B + DFlash2 assistant on W7900 (`gfx1100`):

| Quantity | Value |
|---|---|
| Window / injection chunk / draft block | 2,048 / 1,024 / 16 tokens |
| Bounded physical draft KV capacity | 7,168 rows |
| Physical draft KV bytes at that capacity | 0.137 GiB |
| Dense draft KV at 131,072 / 1,048,576 tokens | 2.5 GiB / 20 GiB (size calculation) |

These are size calculations, not measured million-token runs. The unit tests cover compaction on
append, rejection of a rollback across the evicted boundary, dense/small-context no-compaction
behavior, and loading both a dense snapshot and a compact snapshot. Live DFlash2 and replay tests
passed (13 passed, one `gfx1151` skip); greedy and staged feature paths matched the logits path.

## Tradeoffs and pitfalls

- **Compaction is a sliding-window optimization.** A dense drafter (`window = 0`) or a short context
  keeps the full-context allocation; do not apply the formula blindly.
- **Two disjoint spans are required.** The memcpy is only safe when the live span is at least twice
  the kept window-plus-chunk. Guard the source/destination overlap and fail loudly instead of
  compacting in place over live rows.
- **An evicted prefix is not resumable.** `can_resume` rejects lengths below `kv_start + window`;
  prefix reuse must start over from zero rather than assuming the compacted cache still holds the
  prefix. The extra prefill chunk is for rewind, not for arbitrary prefix recovery.
- **Snapshot metadata must include the logical start.** A suffix alone is ambiguous once compaction
  has advanced `kv_start`; restore with the wrong start reads the wrong absolute positions. Older
  dense arrays can be imported with `start = 0`, and a snapshot that does not cover the live window
  must be rejected.
- **Unreturned verify tails are not cacheable.** Truncate to prompt plus generated tokens before
  prefix reuse or snapshots; accepted rows past EOS or `max_tokens` are in KV but were never returned.
- **Target KV is unchanged.** The target still uses contiguous BF16 KV; this bounds the drafter's
  cache only. The `gfx1151` path was not timed for this work.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine>), [Citation 2](<https://github.com/shisa-ai/hipEngine/blob/main/hipengine/runtime/muse_glimmer_dflash.py>), [Citation 3](<https://github.com/shisa-ai/hipEngine/blob/main/hipengine/generation/muse_glimmer_dflash.py>), [Citation 4](<https://github.com/shisa-ai/hipEngine/blob/main/hipengine/generation/muse_glimmer_gguf.py>), [Citation 5](<https://github.com/shisa-ai/hipEngine/blob/main/hipengine/runtime/muse_glimmer_context.py>), [Citation 6](<https://github.com/shisa-ai/hipEngine/blob/main/tests/test_unit_muse_draft_window.py>)

## Related techniques

- [Store the speculative draft model's KV in the target's sliding-window slots](<../speculative/draft-kv-in-target-swa-slots.md>)
- [In-place rewind of windowed/compressed attention state after verify](<./compressed-window-kv-speculative-rewind.md>)
- [Saving drafter/MTP state in prefix-cache entries and keeping positions exact after speculative stops](<./speculative-state-in-prefix-cache.md>)
- [DFlash/DFlash2 block-diffusion drafter](<../speculative/dflash-block-diffusion-drafter.md>)
- [Device-side greedy verification and staged target-tap handoff for DFlash2](<../speculative/dflash-greedy-verify-tap-handoff.md>)
- [Prompt prefix reuse by longest common token-id prefix across sessions](<./longest-common-token-prefix-reuse.md>)

<!-- END GENERATED REFERENCES -->
