---
id: first-token-budget-cold-and-warm-start
name: First-token budget on a 3x MI50 box (RAM-disk pack, parallel member load, state snapshot)
category: serving-system
secondary_categories:
  - kv-cache
  - prefill-batching
  - multi-gpu
summary: Time to first token on a 3x MI50 box is paid three times - engine start, fixed cost before
  any token, and prompt prefill - and each has a measured, separable lever. The pack in a RAM disk
  cut the start from 85.8 to 33.4 s (gate 40 s, 4/4), loading the three tensor-parallel members in
  parallel cut 817 s (3 x 266 s serial) to 266 s of wall time, and a snapshot of the whole prompt
  state cut a repeated 1,251-token prefill from 9,455.4 to 34.8 ms (-99.63%). The negatives are part
  of the budget - reordering the start phases beyond the one poll gained nothing (0.3 s, rejected),
  the fixed 3.7 s before the first token is 45 x (MoE floor + pre-plan floor) with no single owner,
  and a snapshot taken one token too shallow misses (1,271-token transcript, cache_n = 0).
hardware:
  - 3x AMD Instinct MI50 (gfx906, wave64, 32 GB VRAM), no peer-to-peer
  - model pack on NVMe, active pack in a RAM disk
  - host with 256 GB RAM
hardware_features:
  - RAM disk holding the full pack
  - PCIe host-to-device copies, no peer-to-peer
  - per-member layer filter so each card loads only its own layers
model_features:
  - 45-layer MoE with a RAM-resident cold tier
  - Gated DeltaNet recurrent state plus attention KV (state is not prefix-sliceable)
  - greedy serving at temperature 0
models:
  - GLM-5.3-Flash (IQ2_S tier)
bottleneck: latency/launch
related:
  - hybrid-prefix-cache-periodic-state-anchors
  - speculative-state-in-prefix-cache
  - longest-common-token-prefix-reuse
  - fast-load-time-weight-repack
  - direct-io-parallel-pread-pinned-staging-loader
  - ram-tier-fetch-cost-gfx906
  - pipeline-parallel-layer-split
projects:
  - project: other:project-maya
    status: default
    date: 2026-12-02
    result: "pack in the RAM disk instead of on the NVMe: load time 85.8 -> 33.4 s against a 40 s
      gate (4/4 passes), the AR path unchanged at 32.27 against 32.26 ms (+0.03%), tier warm-up
      61 -> 7 s"
  - project: other:project-maya
    status: default
    date: 2026-12-02
    result: "the three tensor-parallel members loaded in parallel instead of one after another:
      817 s = 3 x 266 s serial became 266 s of wall time, with 113.7 GB read for the three members
      of a 116.0 GB model; the per-member layer filter was already in place"
  - project: other:project-maya
    status: default
    date: 2026-12-06
    result: "measurement rule for the fixed cost before the first token: 3.7 s = 45 x (MoE floor +
      pre-plan floor), tokenization 13 ms, a second request in the same process +0.8%, drafter init
      0.0 s - no single item carries the fixed share, so it has to be reported as a per-layer floor
      product and not as one startup item"
  - project: other:project-maya
    status: experimental
    date: 2026-12-07
    result: "snapshot of the whole prompt state, first form: 431 tokens 5,325.4 -> 46.9 ms (-99.1%),
      16,421 tokens 49,018.1 -> 52.7 ms (-99.9%); the entry costs 155.9 / 274.1 MB, and the text hash
      was not used as a gate in this run"
  - project: other:project-maya
    status: default
    date: 2026-12-07
    result: "snapshot at the production pillar: 9,455.4 -> 34.8 ms (-99.63%) on a 1,251-token prompt,
      wall time 9.47 -> 0.09 s; a foreign entry measured 9,505.4 against 9,455.4 ms (+0.53%), so the
      carrier is only the word-identical prompt; 161.9 MB per 1,250-token entry, 24 entries = 3.8 GB,
      about 0.5 s per store"
  - project: other:project-maya
    status: rejected
    date: 2026-12-07
    result: "the snapshot boundary is exact or it is a miss: a transcript extended by one token
      (1,271 tokens) read 9,554.4 ms with cache_n = 0, because the stored snapshot sat one token too
      shallow for the new prompt; the cache does not approximate a near prefix"
lineage:
  origin: This project's own start-path work on 3x MI50, after the engine start (about 86 s from
    NVMe) and a repeated 9.4 s prefill dominated every interactive measurement. The RAM-disk pack and
    the parallel member load are ordinary systems work applied to this pack format; the state
    snapshot builds on the hybrid-model prefix-cache mechanism (recurrent state cannot be truncated
    like KV) and adds the exact-boundary and per-entry cost numbers measured here. The fixed-cost
    decomposition follows the project's rule that a per-token floor product is not an item.
  credit:
    - Bman0815 (@Bman0815, Project Maya MI50 measurements)
    - DeepSeek V4.1 Flash (1017), entry drafting from measured data
  confidence: high
  source_urls:
    - https://github.com/mw00/project-maya
---

## What it does

On a 3x MI50 box the time before the first token is not one number. It is three, and each is paid to a
different mechanism:

1. **Engine start** - read the pack and put it on three cards: 85.8 s from NVMe, 33.4 s from a RAM disk.
2. **Fixed cost before any token** - 3.7 s = 45 x (MoE floor + pre-plan floor), independent of prompt.
3. **Prompt prefill** - 9,455.4 ms for 1,251 tokens on the arithmetic path, 34.8 ms when a state
   snapshot for the word-identical prompt is restored.

The entry is the budget with its failures: the start phases beyond the one adopted poll (port poll
2.2 s saved, pin order 1.9 s lost, prefill setup 0.3 s rejected), the fixed cost that has no single
owner, and a snapshot that misses when it is one token too shallow.

## How it works

### The pack in a RAM disk

The pack is read once from the NVMe into a RAM disk and the engine loads from there. Load time fell
from 85.8 to 33.4 s against a 40 s gate (4/4 passes); the decode path is unchanged (AR 32.27 against
32.26 ms, +0.03%) and the tier warm-up fell from 61 to 7 s. The cost is host RAM equal to the pack,
which on this box is the trade that makes the start fit a restart loop at all.

### Parallel member load

The tensor-parallel load read the three members one after another: 817 s = 3 x 266 s, and 113.7 GB
for the three members of a 116.0 GB model. Loading them in parallel made the wall time 266 s, i.e.
the time of one member, because the read is bandwidth-bound and the three reads do not overlap in
useful work. The per-member layer filter (each card loads only its own layers) was already in place,
so this lever was purely concurrency of the read.

### The fixed 3.7 s before the first token

Six hypotheses were tested for the fixed cost. The decomposition that survived is 3.7 s = 45 x (MoE
floor + pre-plan floor): 45 layers, each paying a floor before its plan exists. Tokenization is 13 ms,
a second request in the same process costs +0.8%, and the drafter init is 0.0 s. No single startup
item carries the fixed share, which is why it is written as a per-layer product - a report that
books it as "startup" would hide 45 separate floors.

### Warm start: snapshot of the whole state

The model is hybrid (Gated DeltaNet recurrent state plus attention KV), so a prefix cannot be
truncated the way KV can. The engine snapshots the whole model state at a prompt boundary and
restores it for the next request with the same prompt.

Two forms were measured. The first, on 431 and 16,421 tokens, cut prefill from 5,325.4 to 46.9 ms
(-99.1%) and from 49,018.1 to 52.7 ms (-99.9%) at 155.9 / 274.1 MB per entry; that run did not use a
text hash as a gate. The production form cut a 1,251-token prompt from 9,455.4 to 34.8 ms (-99.63%),
wall time 9.47 -> 0.09 s, at 161.9 MB per 1,250-token entry - 24 entries fit in 3.8 GB and a store
costs about 0.5 s.

The carrier is the word-identical prompt only. A foreign entry (a different prompt of the same
length) restored in 9,505.4 ms against 9,455.4 ms, +0.53%, i.e. no gain at all. And the boundary is
exact: a transcript extended by one token to 1,271 tokens read 9,554.4 ms with `cache_n = 0`, because
the snapshot sat one token too shallow. The cache is not an approximate-prefix cache.

## Why it fits the hardware and the model

The start is slow because the pack is large and the cards have no peer-to-peer path: every byte goes
host -> card, and a RAM disk removes the NVMe read from that chain without changing the copies. The
parallel member load works because the three reads are independent and the link is shared - the win
is the read, not the compute.

The prefill snapshot is the larger lever because the model is hybrid: a 1,251-token prefill costs 9.4 s
on the arithmetic path, which is more than the whole engine start. Storing the recurrent state and KV
at a boundary makes a repeat request cost a restore plus a store, so the price is host RAM per entry
and an exact-boundary rule, not compute.

## Results

| project | variant | conditions | result |
|---|---|---|---|
| maya | pack in the RAM disk | 3x MI50, GLM-5.3-Flash IQ2_S, layer split, systemd start | 85.8 -> 33.4 s (gate 40 s, 4/4); AR 32.27 against 32.26 ms (+0.03%); tier warm-up 61 -> 7 s |
| maya | parallel member load | 3 members, 116.0 GB model | 817 s = 3 x 266 s serial -> 266 s wall; 113.7 GB read |
| maya | fixed cost before first token | production path, six hypotheses | 3.7 s = 45 x (MoE floor + pre-plan floor); tokenization 13 ms; second request +0.8%; drafter init 0.0 s |
| maya | state snapshot, first form | 431 / 16,421 tokens | 5,325.4 -> 46.9 ms (-99.1%) / 49,018.1 -> 52.7 ms (-99.9%); 155.9 / 274.1 MB per entry |
| maya | state snapshot, production | 1,251 tokens, two independent runs (0.2% apart) | 9,455.4 -> 34.8 ms (-99.63%); wall 9.47 -> 0.09 s; 161.9 MB per entry, 24 entries = 3.8 GB, 0.5 s per store |
| maya | foreign entry | same length, different prompt | 9,505.4 against 9,455.4 ms (+0.53%) - no gain |
| maya | one token deeper transcript | 1,271 tokens | 9,554.4 ms, `cache_n = 0` - snapshot one token too shallow |

## Tradeoffs and pitfalls

- **A RAM disk trades host RAM for start time.** 85.8 -> 33.4 s, paid in host RAM equal to the pack;
  on a box that also holds a RAM expert tier, the two compete for the same memory.
- **Parallel reads help only the read.** The three members went from 817 s to 266 s, but the bytes
  read did not fall (113.7 GB for a 116.0 GB model) - the lever is concurrency, not locality.
- **The fixed cost is 45 floors, not one item.** 3.7 s = 45 x (MoE floor + pre-plan floor). Booking
  it as "startup overhead" hides the only place where it can be attacked.
- **The snapshot is exact-boundary or nothing.** A transcript one token longer read 9,554.4 ms with
  `cache_n = 0`; there is no partial credit for a near prefix, so the store key has to include the
  exact token count.
- **A foreign entry is a full prefill.** 9,505.4 against 9,455.4 ms (+0.53%) means the cache must be
  keyed so that a different prompt cannot hit; a length-based key would have restored nothing and
  looked like a slow cache.
- **The price is per entry, not per byte of prompt.** 161.9 MB for a 1,250-token entry, capped at 24
  entries = 3.8 GB, with about 0.5 s per store. A store on the critical path costs more than the
  restore saves on a short prompt.
- **One form skipped the text gate.** The first snapshot form (155.9 / 274.1 MB per entry) was
  measured without a text hash as the comparison gate; the production form is the one that carries a
  provenance rule, and only its numbers should be compared across arms.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [mw00/project-maya](<https://github.com/mw00/project-maya>)

## Related techniques

- [Hybrid-model prefix cache with recurrent-state snapshots at periodic block boundaries](<../kv-cache/hybrid-prefix-cache-periodic-state-anchors.md>)
- [Saving drafter/MTP state in prefix-cache entries and keeping positions exact after speculative stops](<../kv-cache/speculative-state-in-prefix-cache.md>)
- [Prompt prefix reuse by longest common token-id prefix across sessions](<../kv-cache/longest-common-token-prefix-reuse.md>)
- [Fast load-time weight packing/repack (batched tiles, cached permutations, LUT bit ops)](<./fast-load-time-weight-repack.md>)
- [O_DIRECT / parallel pread weight loading into pinned staging buffers (no mmap)](<./direct-io-parallel-pread-pinned-staging-loader.md>)
- [RAM-tier fetch cost on gfx906 (host-computed misses, per-token round trips, RAM-disk pack)](<../offload-memory/ram-tier-fetch-cost-gfx906.md>)
- [Pipeline-parallel layer split across GPUs (PP2, contiguous layer blocks)](<../multi-gpu/pipeline-parallel-layer-split.md>)

<!-- END GENERATED REFERENCES -->
