---
id: metal-mtlio-nvme-moe-expert-streaming
name: Async Metal MTLIO NVMe streaming of cold MoE experts with F_GLOBAL_NOCACHE on Apple Silicon
category: offload-memory
secondary_categories:
  - moe
  - hardware-os
summary: "Stream cold MoE experts straight from NVMe into Metal buffers via MTLIOCommandQueue on
  Apple Silicon with fcntl(F_GLOBAL_NOCACHE) to prevent macOS unified buffer cache bloat (+2.1 GiB
  without it), zero-copy admission directly into cache slots, and LBA-sorted miss reads (+3%); on
  Mac Studio M3 Ultra it streams Qwen3-Next-80B-A3B (41.76 GiB bundle) in 3.55-8.83 GiB RAM with
  zero swap at 11.9-24.3 tok/s, while a pread thread pool won microbenchmarks (6.8 vs 5.0 GB/s)
  but lost every paired real decode run due to CPU wake-up and event-signalling latency."
hardware:
  - Apple M3 Ultra (256 GB unified memory, NVMe SSD)
  - Apple Silicon (Apple M5 laptop, 16 GiB unified memory, NVMe SSD)
  - NVMe SSD (Apple Silicon internal)
hardware_features:
  - Metal MTLIOCommandQueue and MTLIOCommandBuffer
  - MTLSharedEvent GPU-IO synchronization
  - fcntl F_GLOBAL_NOCACHE (macOS)
  - msync MS_INVALIDATE for cold-cache benchmarking
  - 4 KiB / 16 KiB aligned contiguous expert blobs
model_features:
  - Sparse MoE with 256-512 routed experts per layer (top-8 to top-10)
  - Contiguous per-expert gate/up/down blobs (1.06-1.69 MiB, exact 4 KiB multiples)
  - Dense skeleton kept resident in unified memory (1.1-1.4 GiB)
models:
  - Qwen3-Next-80B-A3B
  - Qwen4-35B-A3B
bottleneck: host RAM
related:
  - nvme-expert-tier-batched-reads-prefetch
  - dual-size-traffic-proportioned-moe-arena
  - macos-eviction-probing-memory-governor
  - wide-chunk-expert-grouped-nvme-moe-prefill
  - direct-io-parallel-pread-pinned-staging-loader
  - evict-model-file-page-cache-before-arena
  - online-learned-expert-tiering
  - predictive-expert-prefetch
projects:
  - project: other:undertow
    status: default
    date: 2026-12-12
    result: "Qwen3-Next-80B-A3B (48L, 512E, top-10, 41.76 GiB bundle) cold NVMe after
      msync(MS_INVALIDATE) on M3 Ultra: 1200 slots (3.55 GiB) 11.9-16.2 tok/s; 2000 slots
      (4.87 GiB) 14.0-19.1 tok/s; 4400 slots (8.83 GiB) 21.1-24.3 tok/s; 0 swapouts in every run.
      Qwen4-35B-A3B on 16 GiB Apple M5: 18.6-29.4 tok/s at 2.44-2.86 GiB footprint, 0 swapouts"
  - project: other:undertow
    status: rejected
    date: 2026-12-12
    result: "pread thread pool replacing MTLIO for decode misses: won aligned random-read
      microbenchmark (6.3-6.8 GB/s vs MTLIO 3.9-5.4 GB/s) but lost every paired real decode run
      (18.11/21.64/18.60/21.42 vs MTLIO 19.97/23.24/19.89/22.89 tok/s) because CPU wake-up and
      CPU-signalled GPU events stall the compute pipeline"
lineage:
  origin: "Apple Metal 3 MTLIOCommandQueue provides GPU-synchronized async file loads; direct
    whole-expert NVMe streaming for MoE follows the general pattern of colibri and Strata on Linux.
    The macOS F_GLOBAL_NOCACHE UBC-leak finding, zero-copy prefetch slot admission, LBA-sorted
    MTLIO miss batching, msync(MS_INVALIDATE) cold-cache discipline, and the paired MTLIO vs pread
    decode benchmark on Apple Silicon are Undertow's own measurements."
  credit:
    - Nikita Nosov (@nik1t7n, Undertow)
  confidence: high
  source_urls:
    - https://github.com/nik1t7n/undertow
    - https://github.com/nik1t7n/undertow/blob/main/docs/d32_v1_80b.md
    - https://github.com/nik1t7n/undertow/blob/main/docs/d33_v2_cold_ssd.md
    - https://github.com/nik1t7n/undertow/blob/main/docs/decisions.md
    - https://github.com/nik1t7n/undertow/blob/main/docs/low-ram-and-turbo-playbook.md
---

## What it does

On Apple Silicon unified memory, running a 35B-80B sparse MoE model inside a 2.5-6 GiB RAM budget
without triggering macOS swap requires keeping the dense skeleton resident while streaming missed
routed experts directly from the internal NVMe SSD into Metal buffers. Using `mmap` or default file
I/O floods the macOS unified buffer cache (UBC) until desktop apps and the engine itself start
swapping.

Undertow packs every routed expert (gate, up, down weights plus scales and biases) into a single
contiguous, 4 KiB-aligned blob so each cache miss is one `MTLIOCommandBuffer` load directly into a
pre-allocated cache slot, gated by `MTLSharedEvent` so the Metal compute encoder waits on disk I/O
without blocking the CPU or copying through staging buffers. Setting `fcntl(fd, F_GLOBAL_NOCACHE, 1)`
before opening the `MTLIOFileHandle` holds UBC page-cache growth at `0.000 GiB` with no loss in
throughput.

## How it works

1. **Contiguous 4 KiB-aligned expert blobs.** Each expert's gate, up, and down tensors are
   interleaved into one contiguous record (`1,769,472 B = 432 x 4 KiB` for Q4; `1,114,112 B =
   272 x 4 KiB` for Hadamard-128 Q2/Q3) indexed by a 16-byte `(offset, nbytes, fmt)` table. Every
   missed expert requires one aligned NVMe read.
2. **Preventing macOS UBC growth (`F_GLOBAL_NOCACHE`).** By default, `MTLIOCommandQueue` reads on
   macOS populate the unified buffer cache: `mincore` measured `+2.1 GiB` of cached file pages
   after 60 GB of random reads. Applying `fcntl(fd, F_GLOBAL_NOCACHE, 1)` on the experts descriptor
   before opening the MTLIO handle drops page-cache growth to `0.000 GiB` while preserving
   `6.4-7.0 GB/s` peak throughput at 16-32 loads per command buffer.
3. **Zero-copy prefetch directly into cache slots.** Prefetched `L -> L+1` experts must go through
   the same cache-admission path (`admit_to_cache`) and DMA straight into their target pool slot,
   falling back to transient staging slots only when the policy refuses admission (LFU regime).
   DMA'ing prefetches into staging slots without admitting them collapsed hit rate to `4.9%` and
   dropped decode to `11.4 tok/s` even with a perfect oracle predictor; admitting prefetches
   directly lifted the same 1024-slot oracle run to `16.4 tok/s` and real 2048-slot hit rate from
   `71.7%` to `75.2%`.
4. **Command ordering and LBA sorting inside the IO buffer.** Inside one `MTLIOCommandBuffer`
   (whose commands execute in order), current-layer miss loads are enqueued before waiting on the
   current layer's prefetch event (`13.1 -> 13.65 tok/s`), and the next layer's prefetch chains only
   on the miss-load completion event. Sorting batched miss reads by ascending file offset (LBA)
   before enqueuing cuts IO latency consistently (`304.1 -> 293.7 ms/step`, `+3%` at `B=8`).
5. **Adaptive CPU wait rule on laptops.** While pipelining layers ahead on a 16 GiB laptop, pure
   CPU spinning between layers burned a P-core and cost `3-7%` during IO-bound decode by competing
   with the GPU and SSD for the package power budget, whereas unconditional `10 us` sleep-polling
   gave back half the all-hit speedup. Choosing sleep-poll when the previous layer waited on NVMe
   IO and spinning only when pure GPU work is ahead captures both regimes (`+14-19%` all-hit, no
   IO regression).

## Why it fits the hardware and the model

Apple Silicon's internal NVMe delivers `5.0-6.8 GB/s` on aligned random reads of `1-1.7 MiB` blobs
when several loads are batched into one `MTLIOCommandBuffer`, and unified memory allows Metal to
DMA straight into GPU-visible anonymous VM slots without a PCIe hop or bounce buffer. Because
sparse MoE models activate only 3-4% of routed experts per token (8 of 256 or 10 of 512) with
strong temporal locality, a small resident cache absorbs `50-85%` of picks while `MTLIO` streams
only the remaining `1-4` misses per layer directly into GPU-ready memory.

## Results

### Cold-NVMe decode on Qwen3-Next-80B-A3B (Mac Studio M3 Ultra, 41.76 GiB bundle, 64 tokens, page cache evicted with `msync(MS_INVALIDATE)`, 0 swapouts)

| Expert cache | Footprint | RU decode | EN decode | Code decode | Hit rate |
|---|---:|---:|---:|---:|---:|
| 1200 slots | 3.55 GiB | 16.2 tok/s | 11.9 tok/s | 12.3 tok/s | 54-72% |
| 2000 slots | 4.87 GiB | 19.1 tok/s | 14.9 tok/s | 14.0 tok/s | 63-81% |
| 2600 slots | 5.86 GiB | 21.8 tok/s | 16.9 tok/s | 8.8 tok/s (contended) | 67-85% |
| 4400 slots | 8.83 GiB | 21.1 tok/s | 22.9 tok/s | 24.3 tok/s | 84-92% |
| 24,576 (all in RAM) | 42.1 GiB | 76.6 tok/s | 77.3 tok/s | 79.6 tok/s | 100% |

Reference: `mlx_lm` on the same machine generated the same 32 tokens at `~56 tok/s` with the full
model in RAM.

### Laptop 16 GiB M5 (Qwen4-35B-A3B Turbo bundle, 0 swapouts, thermal nominal)

| Setup | Footprint | Decode | SSD IO/tok | Cache hit |
|---|---:|---:|---:|---:|
| Baseline Full, 256 slots | 2.84 GiB | 12.55 tok/s | 47.2 ms | 25.5% |
| Lite + Hadamard-128 Turbo, 768 slots (exact routing) | 2.81-2.86 GiB | 18.59-23.81 tok/s | 19.7-29.2 ms | 42.0-59.0% |
| Turbo + decode-only tail skip (`rank >= 6`, `renorm=0`) | 2.81-2.85 GiB | 19.79-29.35 tok/s | 11.7-22.9 ms | 43.9-60.8% |
| Ultra-light, 512 slots | 2.44 GiB | 19.43 tok/s | 22.6 ms | 36.7% |

### Negative result: `pread` thread pool vs `MTLIO` (M3 Ultra, `qwen4-turbo`, paired runs)

In isolated `probe_io` random aligned reads, a 4-8 thread `pread` pool outperformed `MTLIO` across
every expert size (`6.31-6.80 GB/s` vs `3.93-5.41 GB/s`). When wired into the real engine feeding
the same shared pool and signalling the same Metal events, `pread` lost every single paired decode
run: `18.11 / 21.64 / 18.60 / 21.42 tok/s` vs `MTLIO` `19.97 / 23.24 / 19.89 / 22.89 tok/s`
(RU/EN, two interleaved rounds). In live decode the GPU stalls on CPU-set shared-event handoffs
and worker thread wake-up latency that hardware-scheduled `MTLIO` avoids.

## Tradeoffs and pitfalls

- **Cold-benchmark page-cache trap (`F_GLOBAL_NOCACHE` does not evict existing pages).** Packing or
  calibration runs read `experts.bin` through the normal cache; on a 256 GB host, 40 GiB stays warm
  in RAM and makes cold NVMe benchmarks report an inflated `37 tok/s` (`~6 ms/tok` IO instead of
  `~50 ms/tok`). Always drop existing pages via `mmap` + `msync(MS_INVALIDATE)` before measuring
  cold SSD runs, and disable Spotlight indexing on freshly packed bundles (Spotlight indexing fresh
  40 GiB files burned `115%` CPU and cost a 4-agent server `~35%`).
- **Split hit/miss overlap lost on M5 (`-4.7%`).** Splitting a layer's MoE into two separate
  encoders (RAM hits first, then in-flight SSD misses with an extra `MTLSharedEvent` wait and
  second `down_accum` launch) added 40 kernel launches per token and unified-fabric contention on
  Apple M5 (`16.38 -> 15.61 tok/s` decode, `+3.8%` prefill); kept opt-in and off by default.
- **Short cold prefill remains IO-bound at small `T`.** Without wide chunking (`T <= 128`), short
  35-40 token prompts on a 512-expert top-10 model prefill at `11-16 tok/s` cold.
- **High-batch NVMe saturation.** At `B >= 8` concurrent sequences, the per-step unique expert
  union reaches `~2,000` experts (`~1.9 GB` of misses/step), saturating the `~7 GB/s` SSD regardless
  of cache eviction policy.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [nik1t7n/undertow](<https://github.com/nik1t7n/undertow>) — [Citation 1](<https://github.com/nik1t7n/undertow>), [Citation 2](<https://github.com/nik1t7n/undertow/blob/main/docs/d32_v1_80b.md>), [Citation 3](<https://github.com/nik1t7n/undertow/blob/main/docs/d33_v2_cold_ssd.md>), [Citation 4](<https://github.com/nik1t7n/undertow/blob/main/docs/decisions.md>), [Citation 5](<https://github.com/nik1t7n/undertow/blob/main/docs/low-ram-and-turbo-playbook.md>)

## Related techniques

- [NVMe/file-side expert tier with batched reads and prefetch](<./nvme-expert-tier-batched-reads-prefetch.md>)
- [Dual-size traffic-proportioned MoE expert arena with per-arena LRU/LFU hysteresis](<./dual-size-traffic-proportioned-moe-arena.md>)
- [macOS eviction-probing memory governor using net compressor growth and MADV_FREE_REUSABLE](<../hardware-os/macos-eviction-probing-memory-governor.md>)
- [Wide-chunk (T<=128) CSR expert-grouped Metal prefill over cold NVMe with scan-resistant LFU](<../prefill-batching/wide-chunk-expert-grouped-nvme-moe-prefill.md>)
- [O_DIRECT / parallel pread weight loading into pinned staging buffers (no mmap)](<../serving-system/direct-io-parallel-pread-pinned-staging-loader.md>)
- [Evict model-file page cache before allocating the pinned arena](<./evict-model-file-page-cache-before-arena.md>)
- [Online-learned expert tiering with persisted placement](<../moe/online-learned-expert-tiering.md>)
- [Predictive expert prefetch (next-layer pregate, next-token pattern tables)](<../moe/predictive-expert-prefetch.md>)

<!-- END GENERATED REFERENCES -->
