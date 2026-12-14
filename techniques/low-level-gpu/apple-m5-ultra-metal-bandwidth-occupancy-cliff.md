---
id: apple-m5-ultra-metal-bandwidth-occupancy-cliff
name: Apple M5 Ultra Metal memory bandwidth ceiling and 18-simdgroup/core occupancy cliff
category: low-level-gpu
secondary_categories:
  - hardware-os
  - methodology
summary: "Bare-metal 2 GiB Metal streaming benchmarks on an 80-core Apple M5 Ultra establish a real GPU bandwidth ceiling of 1,027.1 GB/s (83.6% of 1,228.8 GB/s theoretical pin rate) and uncover a sharp 3.3x bandwidth collapse (1,027 -> 306 GB/s) when low-register streaming kernels exceed ~18 concurrent simdgroups per core (~46,080 active threads)."
hardware:
  - "Apple M5 Ultra (80-core GPU"
  - 512 GiB unified memory
  - "Metal 4.1)"
hardware_features:
  - dual-die UltraFusion unified memory
  - LPDDR5X memory controllers
  - uint4 coalesced streaming reads
  - Metal GPUStartTime/GPUEndTime
model_features:
  - memory-bandwidth-bound batch-1 decode
  - large weight matrices exceeding SLC
models:
  - DeepSeek-V4.1-Flash-1214
bottleneck: memory bandwidth
projects:
  - project: dsx-metal
    status: default
    date: 2026-12-14
    result: "2 GiB private buffer on Apple M5 Ultra: peak read 1,027.1 GB/s (956.5 GiB/s) at 360 TGs x 128 threads (18 SGs/core); STREAM copy 1,006.9 GB/s; >400 TGs x 128 collapses to 402.5 -> 306.0 GB/s (-70%); warmed QH4 LM head reaches 1,001.0 GB/s (97.5% of real ceiling) and BF16 LM head 945 GB/s"
lineage:
  origin: "Measured directly on Apple M5 Ultra hardware during dsx-metal kernel roofline investigation."
  credit:
    - dsx-metal contributors
  source_urls: []
  confidence: high
related:
  - littles-law-bytes-in-flight-weight-streaming
  - launch-bounds-register-cap-occupancy
  - vector-width-global-accesses
  - single-cacheline-half2-pair-lut-metal
---

## What it does

Establishes the actual Metal GPU memory bandwidth roofline and safe concurrency envelope on Apple M5 Ultra (80-core dual-die GPU, 512 GiB unified memory). Knowing the true `1,027 GB/s` ceiling, the `~18 simdgroups/core` streaming congestion cliff, and the cold-clock ramp artifact prevents both wasted micro-optimization chasing the unachievable `1.2 TB/s` pin rate and accidental 3x slowdowns in low-register streaming/copy/quantize kernels.

## How it works

Sweep `threadgroups_per_grid` and `threads_per_threadgroup` on a 2 GiB `MTLResourceStorageModePrivate | MTLResourceHazardTrackingModeUntracked` buffer filled with incompressible GPU pseudo-random data (well beyond SLC capacity), timing `GPUEndTime - GPUStartTime` inside multi-iteration command buffers after explicit boost-clock warmup.

Key hardware behaviors observed on M5 Ultra (80 GPU cores):

1. **True GPU bandwidth roofline (~83.6% of advertised pin rate):** Peak `uint4` read hits **1,027.1 GB/s** (`956.5 GiB/s`) and peak STREAM copy (2 GiB read + 2 GiB write) hits **1,006.9 GB/s** (`937.7 GiB/s`). The ~16% gap below `1,228.8 GB/s` (`2 x 614.4 GB/s` dual M5 Max dies) reflects LPDDR5X refresh/protocol overhead, DRAM row-buffer misses, dual-die UltraFusion cross-die traffic, and active display controllers sharing unified memory.
2. **The `~18 SGs/core` streaming cliff:** For pure `uint4` streaming kernels, bandwidth scales smoothly up to `46,080` active threads (`18 simdgroups/core` across 80 cores) regardless of whether launched as `360 TGs x 128`, `180 TGs x 256`, or `640 TGs x 64`, and then collapses by 2.5–3.3x immediately above that threshold (`~51,200+` threads) as concurrent outstanding load requests thrash memory-controller miss queues and open DRAM pages.
3. **Why real GEMV kernels stay above the cliff:** Compute-bearing GEMV kernels (`QH4`, `BF16` LM head) use ~48–60 registers per thread, which naturally caps hardware simdgroup residency below the cliff even when dispatched with `16,160` threadgroups (`1,001.0 GB/s` warmed on cold 372 MB `QH4` head).
4. **Cold-clock measurement trap:** The first kernel dispatched after idle or after a lightweight fill executes at low GPU clocks (`473–512 GB/s` on a kernel that hits `1,001 GB/s` once warmed). Any Metal bandwidth A/B test requires heavy warmup sweeps (~25 full passes) and bidirectional ordering (`A -> B` and `B -> A`).

## Why it fits the hardware and the model

LLM decode on Apple Silicon unified memory is strictly bandwidth-bound for single-request and small-batch traffic. Accurately distinguishing true hardware bandwidth limits (`1,027 GB/s`) from ALU bottlenecks (`QH2` FP32 unpack at `590 GB/s`) or serial-grid bottlenecks (`QH3` `w2` at `540 GB/s`) directs engineering effort to kernels that actually have headroom rather than kernels already operating at 92–97.5% of silicon peak.

## Results

Bare-metal 2 GiB private buffer (`read_u4_64k`, 64 KiB strided chunks per TG, `uint4` loads) on Apple M5 Ultra (80 GPU cores):

| Dispatch | Active Threads (SGs/core) | Time (2 GiB) | Decimal GB/s | Binary GiB/s |
|---|---:|---:|---:|---:|
| `280 TGs x 128` | 35,840 (14) | 2.618 ms | 820.4 GB/s | 764.1 GiB/s |
| `320 TGs x 128` | 40,960 (16) | 2.121 ms | 1,012.6 GB/s | 943.0 GiB/s |
| **`360 TGs x 128`** | **46,080 (18)** | **2.091 ms** | **1,027.1 GB/s** | **956.5 GiB/s** |
| `400 TGs x 128` | 51,200 (20) | 5.335 ms | **402.5 GB/s** | 374.9 GiB/s |
| `440 TGs x 128` | 56,320 (22) | 7.018 ms | **306.0 GB/s** | 285.0 GiB/s |
| `180 TGs x 256` | 46,080 (18) | 2.101 ms | 1,022.0 GB/s | 951.8 GiB/s |
| `200 TGs x 256` | 51,200 (20) | 5.339 ms | **402.2 GB/s** | 374.6 GiB/s |
| `220 TGs x 256` | 56,320 (22) | 6.946 ms | **309.2 GB/s** | 288.0 GiB/s |
| STREAM Copy `240 TGs x 256` (4 GiB R+W) | 61,440 (24) | 4.266 ms | 1,006.9 GB/s | 937.7 GiB/s |

Also measured on cold 4 x 372 MB `QH4` LM head (`129,280 x 5,120`):
- Cold clock (first dispatch): `0.786 ms` (`473.7 GB/s`) — spurious measurement artifact.
- Warmed `16,160 TGs x 128` (`u4B_r2`): **`0.372 ms` (`1,001.0 GB/s`)**, vs persistent `640 TGs`: `0.726 ms` (cold) / `0.419 ms` (`888.1 GB/s`, warmed). Persistent capping was **rejected** for `QH4` GEMVs because the full `N/8` grid already hits `1,001 GB/s` at `M=1` and `818 GB/s` at `M=5` while persistent grids lost to it (`0.480–0.621 ms` at `M=5`).

## Tradeoffs and pitfalls

- **Do not benchmark Metal without boost warmup and bidirectional ordering:** Unwarmed first runs read ~2x slower and will falsely blame the first kernel in a suite.
- **Unrolling multiplies in-flight requests:** Adding 2x or 4x unrolling inside a pure streaming kernel halves or quarters the safe TG count before hitting the cliff (`u4_2x` at `tgsz=128` peaked at `160 TGs = 947 GB/s` and collapsed at `240 TGs = 422 GB/s`).
- **Distinguish GB/s vs GiB/s:** `1,027 GB/s` decimal equals `956.5 GiB/s` binary — a 7.4% unit discrepancy that often confuses roofline comparisons.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Little's-law bytes-in-flight sizing for HBM weight streaming](<./littles-law-bytes-in-flight-weight-streaming.md>)
- [Register caps and smaller per-warp work to raise occupancy class](<./launch-bounds-register-cap-occupancy.md>)
- [Vector-width global loads and stores (LDG.128 / st.global.v4)](<./vector-width-global-accesses.md>)
- [Single-cacheline constant half2 pair LUT + FP16 dot / FP32 block accumulate on Apple Silicon Metal](<../quant-weights/single-cacheline-half2-pair-lut-metal.md>)

<!-- END GENERATED REFERENCES -->
