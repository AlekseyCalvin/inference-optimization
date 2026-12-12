---
id: nvme-expert-tier-batched-reads-prefetch
name: NVMe/file-side expert tier with batched reads and prefetch
category: offload-memory
secondary_categories:
  - moe
  - hardware-os
summary: Serve experts that do not fit RAM from the model file or an SSD with whole-expert batched
  reads (direct or mmap), router-predicted prefetch and page-cache warming; it is a last resort,
  since a 6 GB/s drive adds ~30 ms per token for every 10% of a token's expert bytes it serves.
hardware:
  - NVMe SSDs (single and 2x striped)
  - RTX 5090 + 128 GB DDR5
  - 2x RTX 3090 + 128 GB DDR4
  - Linux hosts
  - Apple M3 Ultra (256 GB unified memory, NVMe SSD)
  - Apple Silicon (Apple M5 laptop, 16 GiB unified memory, NVMe SSD)
hardware_features:
  - NVMe queue depth (~8 reads in flight)
  - O_DIRECT
  - pread
  - Linux page cache
  - mincore
  - posix_fadvise / madvise WILLNEED
  - cgroup memory.max
model_features:
  - MoE cold experts with low pick rates
  - router picks predictable one layer ahead
  - contiguous gate/up/down per expert
models:
  - DeepSeek-V4.1-Flash-1017
  - Qwen3.8-Flash-Next
  - Qwen3-Next-80B-A3B
  - Qwen4-35B-A3B
bottleneck: other
related:
  - tiered-expert-placement-vram-ram-nvme
  - online-learned-expert-tiering
  - background-page-cache-prewarm-mmapped-tables
  - mincore-residency-adaptive-stager-threads
  - odirect-disk-overflow-hydration-buffer
  - predictive-expert-prefetch
  - readahead-tuning-for-mapped-weights
  - ngram-table-paged-from-ssd
  - low-ram-expert-modes-resident-complement
  - evict-model-file-page-cache-before-arena
  - direct-io-parallel-pread-pinned-staging-loader
  - metal-mtlio-nvme-moe-expert-streaming
  - dual-size-traffic-proportioned-moe-arena
projects:
  - project: dsx
    status: opt-in
    date: 2026-11-24
    result: "unmeasured: the A/B machine read no expert from the file side (picks.file 0). Decode-time
      page faults measured as a negative: 5090 + 128 GB DDR5 with ~40 GB of experts on disk decoded
      12-15 tok/s"
  - project: dsx
    status: planned
    date: 2026-10-18
    result: "not built; dsx estimate: the coldest 10% of experts carry ~1.3% of traffic, ~3-5 ms per
      token if they sat on SSD; on 2026-10-18 the project team chose to keep the tuned fit-in-RAM
      design instead"
  - project: dsx
    status: rejected
    date: 2026-10
    result: serving 10% of a token's ~2 GB of expert bytes from a 6 GB/s drive adds ~30 ms per token, so
      quants are sized to leave the file side empty
  - project: other:colibri
    status: default
    date: 2026-10-18
    result: 0.2-0.6 tok/s on V4.1, CPU-only, full precision from NVMe; ~8 reads in flight reach 6.8 GB/s
      on two striped SSDs; a mirror copy on a second SSD +37.5%
  - project: other:strata
    status: default
    date: unknown
    result: on by default on Linux when experts are read from GGUF in place; io prefetch with staging
      measured +25.7% on an RTX 3060 32 GB host but -32.6% at 16 GB and -19% on a Radeon 780M 16 GB
      (Strata 0.1.40.2)
  - project: other:undertow
    status: default
    date: 2026-12-12
    result: "Apple Silicon Metal MTLIO + F_GLOBAL_NOCACHE streaming (no mmap, 0 swapouts, page
      cache evicted via msync(MS_INVALIDATE)): Qwen3-Next-80B-A3B (41.76 GiB bundle) decoded
      14.0-19.1 tok/s at 4.87 GiB (2000 slots) and 21.1-24.3 tok/s at 8.83 GiB on M3 Ultra;
      Qwen4-35B-A3B decoded 18.6-29.4 tok/s at 2.44-2.86 GiB on a 16 GiB Apple M5 laptop"
lineage:
  origin: "colibri by JustVugg (batched whole-expert NVMe reads, next-layer prefetch, mirrored SSDs)
    and Strata by Niko1221 (mmap zero-copy compute, routed io prefetch, page-cache-gated decode
    prefetch). dsx's opt-in warming and SSD buffer were contributed by Christian Butterweck in PR
    #32 (the tiering the tested revision). The ~30 ms per 10% cost figure and the decision to avoid
    the tier are dsx's own measurements."
  credit:
    - JustVugg (colibri)
    - Niko1221 / @coldniko and Strata contributors
    - "Christian Butterweck (butterwecksolutions, dsx PR #32)"
    - the project team and the dsx sessions
  confidence: high
  source_urls:
    - https://github.com/JustVugg/colibri
    - https://github.com/Niko1221/Strata
    - https://github.com/nik1t7n/undertow
    - https://github.com/nik1t7n/undertow/blob/main/docs/d32_v1_80b.md
---

## What it does

When VRAM plus host RAM cannot hold every routed expert, the remainder has to be read from the model file (or a copy
on a faster SSD) when the router picks it. A naive implementation lets the CPU touch the mmapped GGUF and take page
faults one 4 KB page at a time. A proper disk tier reads a token's missing experts as whole blobs, several in flight,
predicts the next layer's picks to read ahead, and uses pauses to warm the page cache with the experts the CPU will
want. Even done well this tier is slow: dsx's design goal is to leave it empty.

## How it works

**colibri's design** (as dsx's session read it on 2026-10-18):

- Group each token's missing-expert reads and keep about 8 reads in flight. Two striped SSDs reached 6.8 GB/s.
- Lay out each expert's gate, up and down matrices contiguously so one expert is one read.
- Predict the next layer's experts from router behaviour and prefetch them.
- Optionally keep a mirror copy on a second SSD; that gave colibri +37.5%.
- Update the hot set from each conversation instead of a fixed calibration ranking.

**Strata's Linux file tier** (on by default when experts are read from GGUF files in place):

| Part | Switch | Mechanism |
|---|---|---|
| Zero-copy | `STRATA_COLD_OVERLAP=4` | An expert whose three tensors' pages are all in the page cache (checked with `mincore`) is computed straight from the mapping, no staging copy. |
| io prefetch | `STRATA_IO_PREFETCH=1` | I/O threads `pread` whole expert blobs into the page cache: the current layer's uncached experts and the router-predicted ones of the next layers (`STRATA_LOOKAHEAD_K`, depth 2, 8 threads by default). |
| Decode gate | `STRATA_IO_PF_GATE=1` | Every 16 decode windows the read-ahead is judged. It runs only while the page cache has room for the experts (off below 0.55, on above 0.65 of the need) and while it is measured useful. A closure for low benefit retries after 256 windows. |
| Stager profile | `STRATA_STAGER_SSD` | Copying experts out of a GGUF uses 4 threads when its pages are cached and 32 threads with a 128-deep ring when they are on an SSD, decided by `mincore` at the first prompt. |

Strata also asks for weights and draft files ahead at startup (`madvise` and `posix_fadvise` WILLNEED in 128 KiB steps)
and turns the whole tier off when every expert is held by GPU caches.

**dsx's opt-in extras** (`nvidia/src/tier.rs`, from PR #32):

- `DSX_TIER_WARM=1`: in pauses a background thread touches the hottest experts the CPU still reads from the file side
  into the page cache. Budget: at most 40 GB, never below 16 GB of `MemAvailable`, never within 4 GB of the process's
  cgroup `memory.max`. The warm set is walked again every 10 minutes because the kernel may evict it.
- `DSX_TIER_SSD=1`: when the model's medium is rotational or reads below 300 MB/s (an O_DIRECT probe at startup),
  hot file-side experts are copied into an append-only buffer on another non-rotational device: half its free space,
  at most 512 GB and at most the size of the file-side experts, stopping when the disk has 20 GB left. Entries are
  appended, synced, then published; one process owns the buffer through a file lock. The block device of a path is
  found by device number, or through `/proc/self/mountinfo` on btrfs.
- Both run only in pauses, because they compete with the CPU's in-place expert reads for DRAM bandwidth. Moves of
  file-side experts into the RAM arena (replacing cold arena copies of the same size) also happen only in pauses;
  once every used expert is on GPUs or in the arena, tiering reads nothing from disk.

**What dsx actually ships** is the avoidance: the quant is sized so the file side holds nothing (T16 v1: 0 file-only
experts), or at most the ~530 coldest experts (~4.5 GB, 0.5-2 picks per token), which then come mostly from the page
cache rather than the drive.

## Why it fits the hardware and the model

The tier only works because MoE cold experts are rarely picked. dsx's estimate: the coldest 10% of experts carry
~1.3% of traffic, ~3-5 ms per token if they sit on SSD. Batched whole-expert reads work because an expert is a few MB
of contiguous bytes and NVMe needs queue depth to reach its bandwidth; single page faults get neither. Router
predictability one layer ahead is what makes prefetch possible, but it is imperfect (dsx measured 71% of CPU picks in
a top-8 one layer early), so prefetch wastes reads.

## Results

| Who | Setup | Result |
|---|---|---|
| dsx (cost model) | 6 GB/s NVMe vs ~40 GB/s RAM, ~2 GB of expert bytes per token | ~+30 ms per token for every 10% of expert bytes served from disk |
| dsx | RTX 5090 + 128 GB DDR5, ~40 GB of experts read through page faults | decode 12-15 tok/s; static placement 15.2 vs adaptive 7.8 tok/s on a 3K agent prompt |
| acrogenesis (reported) | patched llama.cpp, one RTX 5090 + 128 GB, IQ2_XXS 360 GB with Engram, batched disk reads | 21.4 tok/s per its model card, as read by DSX Dev 1 on 2026-10-18; not reproduced by us |
| colibri | CPU-only, full precision from NVMe | 0.2-0.6 tok/s on V4.1; mirror SSD +37.5% |
| dsx tiering A/B | RTX 3090 + CMP 170HX, DDR4 | warming was on in the B arm but `picks.file` was 0, so the extras are unmeasured |
| Strata 0.1.40.2 | interleaved A/B, 10 pairs, 200-token greedy, page cache dropped | io prefetch with staging (`STRATA_IO_PF_STAGE=1`) against fill: RTX 3060 32 GB IQ3_XXS +25.7%, 16 GB -32.6%; Radeon 780M 16 GB Q2_0 -19% |
| Undertow | Apple M3 Ultra & 16 GiB M5, Metal `MTLIO` + `F_GLOBAL_NOCACHE`, cold NVMe (`msync(MS_INVALIDATE)`), 0 swapouts | Qwen3-Next-80B-A3B (41.76 GiB) 14.0-19.1 tok/s at 4.87 GiB RAM, 21.1-24.3 tok/s at 8.83 GiB; Qwen4-35B-A3B 18.6-29.4 tok/s at 2.44-2.86 GiB on M5 (see [metal-mtlio-nvme-moe-expert-streaming](<./metal-mtlio-nvme-moe-expert-streaming.md>)) |

## Tradeoffs and pitfalls

- Page-fault access with no batching is what made the 5090 box slow. A real tier needs whole-expert reads with
  queue depth; otherwise buy RAM (dsx estimates ~160 GB for that box) or lower the bit rate.
- Warming and SSD copies steal DRAM bandwidth from the CPU's expert reads, so run them only when no request is in
  flight (dsx counts a request as busy from its first to its last token, prefill included).
- Keep a margin to cgroup limits and `MemAvailable`; page-cache warming in a container can trigger the OOM killer or
  evict the RAM arena's neighbours.
- dsx's SSD buffer has no checksums (a review finding), and a full buffer keeps what it holds instead of following
  later changes in use.
- Strata on a Radeon 780M iGPU: io prefetch together with the adaptive tier under memory pressure reset the GPU in
  most runs; with `--adapt-every 100000` it did not, and the cause was not found.
- dsx measured a "load by pattern" predictor (the four experts most often picked at the next token) and did not
  build it: it guessed 8% of the CPU's picks beyond plain repeats (12%) at 7% precision.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [JustVugg/colibri](<https://github.com/JustVugg/colibri>)
- [Niko1221/Strata](<https://github.com/Niko1221/Strata>)
- [nik1t7n/undertow](<https://github.com/nik1t7n/undertow>) — [Citation 1](<https://github.com/nik1t7n/undertow>), [Citation 2](<https://github.com/nik1t7n/undertow/blob/main/docs/d32_v1_80b.md>)

## Related techniques

- [Tiered MoE expert placement across VRAM, host RAM and NVMe](<./tiered-expert-placement-vram-ram-nvme.md>)
- [Online-learned expert tiering with persisted placement](<../moe/online-learned-expert-tiering.md>)
- [Background page-cache pre-warm of large mmapped tables](<./background-page-cache-prewarm-mmapped-tables.md>)
- [Stager thread profile chosen by mincore page-cache residency](<./mincore-residency-adaptive-stager-threads.md>)
- [O_DIRECT disk overflow instead of tmpfs for hydration buffers](<../serving-system/odirect-disk-overflow-hydration-buffer.md>)
- [Predictive expert prefetch (next-layer pregate, next-token pattern tables)](<../moe/predictive-expert-prefetch.md>)
- [Match kernel readahead to the access pattern of mapped weight files](<../hardware-os/readahead-tuning-for-mapped-weights.md>)
- [N-gram / Engram table left on SSD and read row by row](<./ngram-table-paged-from-ssd.md>)
- [Low-RAM expert modes: mmap, resident complement, ranked RAM budget](<./low-ram-expert-modes-resident-complement.md>)
- [Evict model-file page cache before allocating the pinned arena](<./evict-model-file-page-cache-before-arena.md>)
- [O_DIRECT / parallel pread weight loading into pinned staging buffers (no mmap)](<../serving-system/direct-io-parallel-pread-pinned-staging-loader.md>)
- [Async Metal MTLIO NVMe streaming of cold MoE experts with F_GLOBAL_NOCACHE on Apple Silicon](<./metal-mtlio-nvme-moe-expert-streaming.md>)
- [Dual-size traffic-proportioned MoE expert arena with per-arena LRU/LFU hysteresis](<./dual-size-traffic-proportioned-moe-arena.md>)

<!-- END GENERATED REFERENCES -->
