---
id: macos-eviction-probing-memory-governor
name: macOS eviction-probing memory governor using net compressor growth and MADV_FREE_REUSABLE
category: hardware-os
secondary_categories:
  - offload-memory
  - serving-system
summary: "Size an Apple Silicon MoE expert cache dynamically by measuring net memory eviction (net
  growth of total_uncompressed_pages_in_compressor plus swapouts over 2 s windows) rather than
  kern.memorystatus_vm_pressure_level or gross compressions, growing in 128-slot probes with
  rollback on eviction spikes and returning released anonymous-VM Metal slots via
  madvise(MADV_FREE_REUSABLE); avoids false 'warn' stalls on 16 GiB laptops (21.7 vs 12.6 tok/s),
  reacts within 6 s to a 4 GiB competing hog, and returns 265-325 MiB immediately on slot release."
hardware:
  - Apple Silicon (Apple M5 laptop, 16 GiB unified memory, NVMe SSD)
  - Apple M3 Ultra (256 GB unified memory, NVMe SSD)
hardware_features:
  - macOS VM compressor statistics (total_uncompressed_pages_in_compressor, swapouts)
  - Anonymous VM wrapped zero-copy via newBufferWithBytesNoCopy
  - madvise(MADV_FREE_REUSABLE)
  - kern.memorystatus_vm_pressure_level
model_features:
  - Resizable MoE expert cache pool
  - Elastic per-request KV/GDN state slots and prefix store
models:
  - Qwen4-35B-A3B
bottleneck: host RAM
related:
  - metal-mtlio-nvme-moe-expert-streaming
  - dual-size-traffic-proportioned-moe-arena
  - never-wedge-host-resource-caps
  - wddm-sysmem-fallback-vram-budget
  - kv-state-forking-parallel-lanes
projects:
  - project: other:undertow
    status: opt-in
    date: 2026-12-10
    result: "16 GiB M5 calm desktop: grew to 2048 slots (21.7 tok/s, 80.8% hit, 0 swap added) vs
      12.6 tok/s when old pressure-flag governor stuck at 128 slots under 'warn' with 0 swapouts;
      under a 4 GiB incompressible hog: shrank 2048 -> 864 within 6 s and regrew to 1632 after exit
      (16.9 tok/s overall); under a clang compile storm (110 MB/s swapouts): shrank 2048 -> 128
      holding 2.6 GiB footprint"
  - project: other:undertow
    status: default
    date: 2026-12-12
    result: "Elastic anonymous-VM slot and prefix-store reclaim via MADV_FREE_REUSABLE (4 slots,
      3.5K ctx): releasing all slots returned 265 MiB (vs 0 MiB before); clearing 5 prefix anchors
      returned 325 MiB (vs 0 MiB before)"
lineage:
  origin: "Using madvise(MADV_FREE_REUSABLE) with zero-copy Metal buffers is standard macOS VM
    mechanics; diagnosing why kern.memorystatus_vm_pressure_level ('warn') and gross VM
    compressions misfire on 16 GiB desktop Macs, and replacing them with net compressor-plus-swap
    eviction probing, is Undertow's own engineering."
  credit:
    - Nikita Nosov (@nik1t7n, Undertow)
  confidence: high
  source_urls:
    - https://github.com/nik1t7n/undertow
    - https://github.com/nik1t7n/undertow/blob/main/docs/decisions.md
---

## What it does

A fixed expert-cache budget on a 16 GiB macOS laptop is either too small on an idle machine (leaving
throughput on the table) or too large once a browser, IDE, or compiler competes for unified memory
(driving hundreds of megabytes of swapouts and system lag).

Naive reactive governors on macOS fail because both obvious OS signals are noisy:
`kern.memorystatus_vm_pressure_level` sits continuously at `"warn"` on a normal 16 GiB desktop even
with zero swapouts, collapsing the cache to its floor, while gross page compressions churn at
`100-650 MB/s` independently of the engine's cache size. Measuring net memory eviction (net change
in `total_uncompressed_pages_in_compressor` plus `swapouts` per 2 s window), probing upward in
bounded steps with rollback, and backing Metal pools and serving slots with zero-copy anonymous VM
released via `madvise(MADV_FREE_REUSABLE)` lets the engine expand into idle RAM and give memory
back to macOS within seconds when other apps need it.

## How it works

1. **Zero-copy reclaimable Metal backing.** Standard `MTLDevice newBufferWithLength:` allocations
   hold physical pages even after logical reset. Allocating the expert cache pool, multi-slot
   serving state buffers, and prefix anchors via `mmap(MAP_ANON)` wrapped with
   `newBufferWithBytesNoCopy` lets the engine release unused tail slots or freed request slots back
   to macOS immediately via `madvise(ptr, len, MADV_FREE_REUSABLE)` (or `munmap` for snapshots).
   Resetting a slot zeroes only the small recurrent states so new KV pages fault only up to the
   actual sequence length used.
2. **Why macOS pressure flags and gross compressions fail.**
   - Under ordinary desktop apps on a 16 GiB M5, `kern.memorystatus_vm_pressure_level` stayed at
     `"warn"` for an entire run with zero swapouts per tick; a governor that shrank on any level
     above `"normal"` drove the cache `507 -> 128` slots (`12.6 tok/s`, `22.6%` hit vs `16-17 tok/s`
     at 1024 slots).
   - Gross compressions churned at `648 / 219 / 0 / 240 MB/s` across `128 / 512 / 1024 / 1536`
     slots as desktop pages compressed and decompressed in equilibrium, carrying no signal about
     whether the engine was causing eviction.
3. **Net eviction metric and step-probing control loop.**
   - Define `eviction = max(0, delta(total_uncompressed_pages_in_compressor)) + delta(swapouts)`
     over a `2 s` window. At rest this sits near `0`.
   - Start at `free + droppable_file_cache - 1 step`.
   - **Probe growth:** expand by 1 step (`128` slots, `~216 MiB`). If eviction during the next
     window exceeds the calm baseline (learned only while holding still, skipping the model-load
     window) by more than 25% of the step size, immediately return the step via
     `MADV_FREE_REUSABLE`, record the previous size as a soft ceiling, and double the retry
     back-off.
   - **Reactive shrink:** if eviction while holding still exceeds 2 steps per window, or
     `memorystatus_vm_pressure_level` hits `"critical"`, shrink by 25% between tokens. Level
     `"warn"` alone never shrinks the pool.
   - **Ceiling reset:** a window where other processes free more than one step clears the ceiling.

## Why it fits the hardware and the model

macOS unified memory is shared across Metal GPU allocations, the VM compressor, file cache, and
desktop apps with no fixed VRAM partition. On a 16 GiB laptop, `3.3 GiB` total process footprint
produces `0` swapouts under normal desktop load, `4.1 GiB` adds `+267 MiB` of swap, and `5.8 GiB`
adds `+680 MiB`. Because the expert cache is purely a performance cache (every evicted expert can
be re-read via `MTLIO`), resizing it between tokens with `MADV_FREE_REUSABLE` is lossless and
keeps desktop responsiveness intact.

## Results

### Dynamic cache governor on 16 GiB Apple M5 (`Qwen4-35B-A3B`, `chat_ru`, MTP, cap 2048)

| Scenario | Old pressure-flag governor | Eviction-probing governor |
|---|---|---|
| Busy desktop sitting at `"warn"` (0 swapouts/tick) | Shrank `507 -> 128` slots, stuck (`12.6 tok/s`, `22.6%` hit) | Ignores bare `"warn"`, holds/grows while net eviction stays near 0 |
| Calm machine | Grew to 2048 slots (`19.9 tok/s`) | Grew to 2048 slots (`21.7 tok/s`, `80.8%` hit, `0` swap added) |
| External 4 GiB incompressible hog launched at t=15 s | - | Shrank `2048 -> 1536 -> 1152 -> 864` in 6 s, probed once, regrew `864 -> 1632` after exit (`16.9 tok/s` overall) |
| Parallel clang compile storm (`110 MB/s` swapouts) | Shrank `2048 -> 128` in seconds, held `2.6 GiB` | Shrank `2048 -> 128` in seconds, held `2.6 GiB` |

### Elastic serving-slot and prefix-store reclaim (Mac Studio, 4 slots, 3.5K context)

| Action | Standard Metal buffers | Anonymous VM + `MADV_FREE_REUSABLE` / `munmap` |
|---|---:|---:|
| Release all 4 serving slots | 0 MiB returned | 265 MiB returned |
| Clear prefix store (5 anchors, 336 MiB) | 0 MiB returned | 325 MiB returned |

## Tradeoffs and pitfalls

- **Never shrink mid-step.** Pool resize must occur strictly at token boundaries after all in-flight
  Metal compute and `MTLIO` command buffers referencing the trimmed tail slots have retired.
- **Skip the model-load window when learning baseline eviction.** Initial model load touches
  resident weights and triggers transient compressor movement that would otherwise poison the calm
  baseline.
- **Dual-arena interaction.** When combined with a dual-size hot/cold arena, shrinking must update
  both sub-arena capacities and re-evaluate per-arena `ws_ema` LRU/LFU thresholds so the smaller
  pool does not drop into Belady thrashing.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [nik1t7n/undertow](<https://github.com/nik1t7n/undertow>) — [Citation 1](<https://github.com/nik1t7n/undertow>), [Citation 2](<https://github.com/nik1t7n/undertow/blob/main/docs/decisions.md>)

## Related techniques

- [Async Metal MTLIO NVMe streaming of cold MoE experts with F_GLOBAL_NOCACHE on Apple Silicon](<../offload-memory/metal-mtlio-nvme-moe-expert-streaming.md>)
- [Dual-size traffic-proportioned MoE expert arena with per-arena LRU/LFU hysteresis](<../offload-memory/dual-size-traffic-proportioned-moe-arena.md>)
- [Never-wedge resource caps for shared and unattended GPU boxes](<./never-wedge-host-resource-caps.md>)
- [Size the VRAM cache below the card under Windows WDDM (sysmem fallback silently pages the excess)](<./wddm-sysmem-fallback-vram-budget.md>)
- [Multi-hole infill and parallel lanes by forking KV and recurrent state (DankAttn /v1/infill, /v1/parallel)](<../serving-system/kv-state-forking-parallel-lanes.md>)

<!-- END GENERATED REFERENCES -->
