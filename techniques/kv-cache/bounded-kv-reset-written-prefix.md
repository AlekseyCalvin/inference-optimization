---
id: bounded-kv-reset-written-prefix
name: Bounded KV reset clearing only the block-rounded written prefix
category: kv-cache
secondary_categories:
  - serving-system
  - methodology
summary: On request reset, clear only `[0, round_up(position, block_size) * bytes_per_position)`
  of each K/V cache instead of the full allocated capacity; allocation zeroes the whole cache and
  KV writes only land below `position`, so the bound is read from host-resident position metadata
  with no device read and scales with work done. On W7900 Qwen3.8-27B 131K context, reset fell
  15.689/15.519 -> 1.133/1.741 ms (11.0x) with byte-identical KV and identical logits.
hardware:
  - AMD Radeon Pro W7900 (gfx1100, 48 GB)
hardware_features:
  - host-resident position metadata
  - block-rounded K/V cache layout
  - HIP memset bandwidth
model_features:
  - hybrid GDN + full-attention models with multiple KV caches
  - Qwen3.8-27B Q4_K_M, 12 attention states
models:
  - Qwen3.8-27B Q4_K_M (gfx1100)
bottleneck: memory bandwidth
related:
  - global-arbitrary-page-kv-pool-generation-radix
  - paged-kv-16-token-blocks-refcounted
  - compacted-sliding-window-draft-kv-logical-start
  - hybrid-prefix-cache-periodic-state-anchors
  - memory-placement-timing-noise
projects:
  - project: hipengine
    status: default
    date: 2026-09-01
    result: "W7900 Qwen3.8-27B Q4_K_M, native capacity 131,072, code-p1024, 64 decode steps, 12 attention states: reset 15.689/15.519 -> 1.133/1.741 ms, saving 14.17 ms per request (11.0x); decode unaffected in both regimes; 3,221,225,472 B over 12 K/V caches predicted 14.64 ms at 220 GB/s vs measured full clear 15.17-15.33 ms; raw K/V byte-identical at all 12 states across three arms, identical candidate logits SHA and strict hashes"
lineage:
  origin: Original to shisa-ai/hipEngine's Qwen4Exp runner reset path; it bounds clearing to the
    block-rounded written prefix under allocation-zero and write-bound invariants.
  credit:
    - shisa-ai/hipEngine contributors
  confidence: high
  source_urls:
    - https://github.com/shisa-ai/hipEngine
    - https://github.com/shisa-ai/hipEngine/blob/main/hipengine/runtime/qwen4_exp_runner.py
    - https://github.com/shisa-ai/hipEngine/blob/main/docs/QWEN4EXP-OPTIMIZATION-LEDGER.md
    - https://github.com/shisa-ai/hipEngine/blob/main/docs/ENVS.md
---

## What it does

A request reset clears K/V state so the next request cannot read stale keys or values. Clearing the
full allocated capacity is correct but costs a `hipMemset` proportional to the configured context,
not to the work the request actually did. A 131K-capacity reset clears gigabytes even for a 1K
prompt. The bounded reset clears only the block-rounded written prefix
`[0, round_up(position, block_size) * bytes_per_position)` of each K/V cache. Two invariants make
it sound: allocation zeroes the entire cache once, and KV writes only ever land below `position`.
The bound comes from host-resident position metadata, so reset needs no device read.

## How it works

- **Block-rounded bound.** `written_cache_bytes` computes `round_up(position, block_size) *
  bytes_per_position` per cache. Rounding is required because the final partial block has written
  bytes; clearing only `position` rows would leave stale bytes in the rest of that block.
- **Host-side position.** The position is already known on the host when reset runs; the reset
  path reads no device metadata and enqueues a bounded clear of each K/V cache.
- **Invariants.** Allocation zeroes the whole cache, and KV writes only occur below `position`.
  Tests include a poison test proving the clear is bounded and a shorter-after-longer stale-KV
  test; `last_nonzero < bound` held at every state. A full-capacity fallback flag restores the old
  behavior (`HIPENGINE_QWEN4_EXP_BOUNDED_KV_RESET=0`).
- **Why not optimize memset itself.** `hipMemset` measured 218.3/220.1/218.7/220.1 GB/s at 64 MiB
  / 768 MiB / 6 GiB / 12 GiB, flat across a 12,000x range; clearing fewer bytes is the lever.

## Why it fits the hardware and the model

On gfx1100 with a large native context, a reset over 12 attention-state caches at 131K capacity
clears 3.07 GiB. At ~220 GB/s that takes ~15 ms per request, large next to short decode steps and
wasted when the request wrote only a fraction of the capacity. Clearing the block-rounded written
prefix scales with work done and leaves the correctness contract unchanged. It is especially useful
for hybrid models with many full-attention layers and short/medium requests.

## Results

| Measurement (W7900 Qwen3.8-27B Q4_K_M, capacity 131,072, code-p1024, 64 decode steps) | Before | After |
|---|---:|---:|
| Reset time (two regimes) | 15.689 / 15.519 ms | 1.133 / 1.741 ms (11.0x) |
| Saved per request | — | 14.17 ms |
| Decode first-eighth | 192.26 / 143.87 tok/s | 194.99 / 143.81 tok/s |
| Decode last-eighth | 51.80 / 49.66 tok/s | 51.98 / 49.73 tok/s |

Traffic model validation: the probe reported 3,221,225,472 B (3,072 MiB) over 12 K/V caches and
predicted 14.64 ms at 220 GB/s; measured full clear was 15.17-15.33 ms, within 5%. Parent parity
under the production profile produced identical `candidate_logits_sha256` and strict hashes, and
raw K/V buffers were byte-identical at all 12 attention states across three arms (flag off/off/on).

## Tradeoffs and pitfalls

- **Block rounding is mandatory.** The final partial block can contain written bytes beyond
  `position`; clear the whole rounded block.
- **Only sound with zeroed allocation and write-below-position.** If a path reuses uninitialized
  memory or writes beyond the tracked position, the bound leaves stale bytes; keep the fallback
  flag and tests.
- **Position must be exact.** The bound is re-derived from `position` on each prefill; stale host
  position metadata under-clears.
- **Not exercised for rollback, cancellation or c2 at the measured point.** Those paths need their
  own correctness check before relying on the bound.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine>), [Citation 2](<https://github.com/shisa-ai/hipEngine/blob/main/hipengine/runtime/qwen4_exp_runner.py>), [Citation 3](<https://github.com/shisa-ai/hipEngine/blob/main/docs/QWEN4EXP-OPTIMIZATION-LEDGER.md>), [Citation 4](<https://github.com/shisa-ai/hipEngine/blob/main/docs/ENVS.md>)

## Related techniques

- [Global arbitrary-page KV pool with generation-checked radix snapshots](<./global-arbitrary-page-kv-pool-generation-radix.md>)
- [Paged KV in immutable 16-token pages with a device page table and refcounted shared blocks](<./paged-kv-16-token-blocks-refcounted.md>)
- [Bounded sliding-window draft KV compacted in place with a logical absolute start](<./compacted-sliding-window-draft-kv-logical-start.md>)
- [Hybrid-model prefix cache with recurrent-state snapshots at periodic block boundaries](<./hybrid-prefix-cache-periodic-state-anchors.md>)
- [Memory-placement (L2 slice / pad) noise model for small-shape timing](<../methodology/memory-placement-timing-noise.md>)

<!-- END GENERATED REFERENCES -->
