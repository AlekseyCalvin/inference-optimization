---
id: background-page-cache-prewarm-mmapped-tables
name: Background page-cache pre-warm of large mmapped tables
category: offload-memory
secondary_categories:
  - hardware-os
  - model-specific
summary: After load, a background thread (pinned to E-cores in qfnx) sequentially touches every 4
  KiB page of a large mmapped n-gram (PLE) embedding table, and until it finishes each step
  announces its rows with MADV_WILLNEED, so the random per-token row gathers hit DRAM instead of
  faulting to NVMe one row at a time.
hardware:
  - RTX 3090 (sm_86) x2 on the test machine
  - i7-12700K (P-cores + E-cores)
  - 128 GB DDR4 host
  - NVMe (SN850X)
  - RX 7900 XTX (gfx1100)
  - 31.25 GiB host RAM
hardware_features:
  - Linux page cache
  - mmap
  - madvise MADV_WILLNEED
  - mlock
  - sequential NVMe reads
  - hybrid P/E cores with sched_setaffinity
model_features:
  - per-layer n-gram embedding (PLE) table read by random row lookup
  - 16 rows per token in Qwen3.8-Flash-Next
models:
  - Qwen4-35B-A3B
  - Qwen3.8-Flash-Next
bottleneck: other
related:
  - ngram-embedding-table-off-gpu-async-row-gather
  - ngram-table-paged-from-ssd
  - ngram-embedding-table-quantization
  - evict-model-file-page-cache-before-arena
  - readahead-tuning-for-mapped-weights
  - filesystem-choice-for-random-preads
  - persistent-pinned-engram-gather-threads
  - mincore-residency-adaptive-stager-threads
projects:
  - project: q4x
    status: default
    date: 2026-12-03
    result: Layer-1 PLE gather during the M=8 verify step 2.03 -> 0.15 ms, 2x RTX 3090 (the test
      machine); M=8 forward 25.3 -> 20.8 ms together with GDN fixes in the same pass
  - project: qfnx
    status: default
    date: 2026-12-08
    result: PLE stage at verify T=5 1.735 -> 0.126 ms, at T=1 0.258 -> 0.078 ms, 2x RTX 3090 (the test
      machine); table warm ~16.7 s after load
  - project: other:rx7900xtx-local-llm
    status: rejected
    date: 2026-12-10
    result: "Qwen4-35B-A3B IQ3_XXS on Avalon, 31.25 GiB host RAM, 21.76 GB Q8_0 PLE table: with the MTP
      draft head embedded in the target GGUF the table stayed resident at 21 and 2,357 steady major faults
      per 259K-token cell; adding a separate -md draft head as an extra resident consumer pushed it out of
      the page cache, to 179,459 and 269,611 faults, and code decode fell 19.0% at 33K and 33.1% at 259K
      tokens against the embedded mean. Cutting that head's own rows to a 62,102-id subset did not bring
      the faults down, so the pre-warm does not hold at this RAM size."
lineage:
  origin: Original to the project's q4x and qfnx engines. Both found the stall with their own step
    profilers (Q4X_PROFILE in q4x, the test machine profile-2a/2b/2c runs in qfnx); no outside
    source is cited in either repo or transcript. Touching a file's pages to load the page cache is
    ordinary Linux practice; the parts specific to these engines are the RAM gate, the E-core
    pinning and the per-step WILLNEED announce.
  credit:
    - the project team
    - q4x Antigravity agents
    - qfnx Claude engine agent
  confidence: high
  source_urls: []
---

## What it does

Qwen4-35B-A3B and Qwen3.8-Flash-Next both carry a per-layer n-gram embedding table (PLE) that is far too big for
VRAM: 40.96 GB in BF16 (or 21.76 GB in Q8_0) in q4x's Qwen4 build, and 50.66 GiB of Q8_0 at 170 bytes per row in
qfnx's Qwen3.8-Flash-Next build. Both engines keep it as a read-only mmap of the model file in host RAM and gather a
handful of rows per token (16 rows per token in qfnx) for the GPU.

An mmap does not put the table in RAM. Right after start, every row a token touches is a page fault that goes to the
NVMe drive, about 50-100 us per row (quoted in qfnx's `advise_rows` doc comment; the qfnx transcript measured
about 70 us per random 170-byte row). With 16 rows per
token and 5 tokens in a speculative verify step, that is milliseconds per step on the critical path. The fix is
to read the whole table into the page cache once, sequentially and in the background, so random gathers find
their pages resident.

## How it works

**Sequential touch.** A background thread (q4x: 4 threads; qfnx: a rayon pool of `threads` workers) walks each
mmapped shard from start to end and does a `read_volatile` of one byte per 4 KiB page, accumulating into a dummy sum
passed to `black_box` so the compiler keeps the loads. Sequential reads run at NVMe streaming speed, unlike the random
row reads they replace. q4x also touches `embed_tokens`. qfnx calls `madvise(MADV_WILLNEED)` on each shard before
touching it and can `mlock` each shard afterwards (`ple_mlock`, off by default because it needs a raised
`ulimit -l`).

**RAM gate (q4x).** `maybe_prewarm_ram` reads `MemAvailable` from `/proc/meminfo` and skips the pre-warm when less
than 48 GiB is free for the BF16 table or 28 GiB for the Q8_0 table. Warming a table that cannot stay resident would
just evict other pages and then get evicted itself. `Q4X_PLE_PREWARM=force` or `=sync` overrides the gate.

**Modes.** `Q4X_PLE_PREWARM=bg` (default) spawns a named thread and returns at once. `=sync` blocks start-up until the
table is warm, which q4x uses for repeatable benchmarks. `=0` disables it. qfnx's `ple_prewarm` config flag is on by
default.

**Core placement (qfnx).** `prewarm_on` pins its reader threads round-robin to a CPU list via `sched_setaffinity`.
qfnx passes the i7-12700K's E-cores, so the warm-up does not steal P-cores from the CPU expert pool that is already
serving tokens.

**Per-step row announce until warm (qfnx).** The pre-warm takes about 16.7 s on the test machine. During that window each decode
step calls `advise_rows(rows)`, which issues `MADV_WILLNEED` on every row's byte range before the gather workers copy
them. The kernel then starts all the reads at once, and the faults overlap instead of running one by one. Once the
`warm` atomic flag is set (Release store after the walk, Acquire load in `is_warm`), `advise_rows` returns
immediately, because each announce cost about 0.6 us per row when the pages were already resident.

**WILLNEED in q4x's prefetch workers.** q4x has a separate hint path: its PLE prefetch workers issue
`MADV_WILLNEED` on the rows they gather (`Q4X_PLE_WILLNEED`, default on, `crates/q4x-core/src/ple.rs:549, 645`).

**Ready signal.** q4x prints `[q4x] PLE RAM pre-warm complete (N shards, X s)`. qfnx's profiler waits until it
reports `PLE table warm: true` before it measures.

## Why it fits the hardware and the model

The PLE table is touched only by lookups, a few rows per token at hashed (effectively random) positions, so no
readahead pattern helps and each cold row is a full NVMe round trip. the test machine host has 128 GB of DDR4, enough to hold
the table next to the expert arena, and NVMe sequential reads are far faster than random 4 KiB reads. One sequential
pass converts the whole table into DRAM-speed lookups. On a box whose RAM cannot hold the table (for example 64 GB
with the 41 GB BF16 table plus experts) the pre-warm does nothing useful; that case belongs to
[ngram-table-paged-from-ssd](ngram-table-paged-from-ssd.md).

The hybrid CPU matters for qfnx: its CPU expert pool uses one thread per P-core, so warm-up threads on P-cores
would slow decode while warming. The E-cores are otherwise idle.

## Results

| Project | Hardware | Measurement | Before | After |
|---|---|---|---|---|
| q4x | 2x RTX 3090, the test machine | Layer-1 PLE gather in the M=8 verify step | 2.03 ms | 0.15 ms |
| q4x | 2x RTX 3090, the test machine | M=8 forward (also includes GDN fixes from the same pass) | 25.3 ms | 20.8 ms |
| q4x | the test machine | Pre-warm of 128 shards when the pages were already cached | | 0.21 s (ncu log), 1.30 s (transcript, step 638) |
| qfnx | 2x RTX 3090, the test machine | PLE stage at verify T=5 | 1.735 ms | 0.126 ms |
| qfnx | 2x RTX 3090, the test machine | PLE stage at T=1 | 0.258 ms | 0.078 ms |
| qfnx | local box, one thread | 80 cold rows, with vs without WILLNEED announce | ~6 ms | ~2.5 ms |

The two q4x "already cached" timings come from different runs and sources and are not reconciled; both show the
pass is cheap once the pages are resident.

## Tradeoffs and pitfalls

- The table occupies page cache equal to its size (41 GB BF16, 21.8 GB Q8_0, 50.7 GiB in qfnx). That RAM is not
  available for the expert arena. Size both together.
- Benchmarks run before the warm-up finishes look slow. Use `Q4X_PLE_PREWARM=sync` in q4x, or wait for
  `PLE table warm: true` in qfnx, before timing.
- Page cache is reclaimable. Anything else that evicts the cache can push the table out again. qfnx's eviction
  of the expert, MTP and vision packs deliberately never touches the PLE mapping (see
  [evict-model-file-page-cache-before-arena](evict-model-file-page-cache-before-arena.md)); `ple_mlock` pins it
  for real if `ulimit -l` allows.
- The WILLNEED announce costs about 0.6 us per row when pages are already resident, so it must switch off once the
  table is warm.
- Warm-up threads compete with the CPU expert pool for cores and DRAM bandwidth. qfnx pins them to E-cores.
- The RAM gate covers the table plus every other resident consumer, not the table alone. A 21.76 GB Q8_0 PLE
  table on 31.25 GiB of host RAM stayed warm while the MTP draft head was embedded in the target GGUF (21 and
  2,357 steady major faults per 259K-token cell), and fell out of the page cache as soon as a separate `-md`
  draft head was loaded beside it: 179,459 and 269,611 faults, 19.0% less code decode at 33K tokens and 33.1%
  less at 259K against the embedded mean. Shrinking that second head's own rows to a 62,102-id vocabulary
  subset did not recover the faults, because the eviction is caused by the extra mapping and its page demand,
  not by the size of the rows it holds. Count the other resident consumers and measure major faults per cell;
  load time does not show this.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [N-gram embedding (Engram/PLE) table kept off-GPU with token-id-triggered row gather overlapping layer 0](<../model-specific/ngram-embedding-table-off-gpu-async-row-gather.md>)
- [N-gram / Engram table left on SSD and read row by row](<./ngram-table-paged-from-ssd.md>)
- [Quantizing the n-gram embedding (Engram / PLE) table to IQ4_NL, Q6_K or Q8_0](<../model-specific/ngram-embedding-table-quantization.md>)
- [Evict model-file page cache before allocating the pinned arena](<./evict-model-file-page-cache-before-arena.md>)
- [Match kernel readahead to the access pattern of mapped weight files](<../hardware-os/readahead-tuning-for-mapped-weights.md>)
- [Put randomly-read embedding tables on ext4/ntfs3 NVMe, not exFAT](<../hardware-os/filesystem-choice-for-random-preads.md>)
- [Persistent pinned gather threads with atomic row claiming and layer-ordered readiness](<../model-specific/persistent-pinned-engram-gather-threads.md>)
- [Stager thread profile chosen by mincore page-cache residency](<./mincore-residency-adaptive-stager-threads.md>)

<!-- END GENERATED REFERENCES -->
