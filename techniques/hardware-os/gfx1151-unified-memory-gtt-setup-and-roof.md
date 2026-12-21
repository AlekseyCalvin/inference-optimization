---
id: gfx1151-unified-memory-gtt-setup-and-roof
name: Strix Halo GPU memory capacity and bandwidth limits
category: hardware-os
secondary_categories:
  - offload-memory
  - methodology
summary: On the Radeon 8060S (gfx1151) APU, GPU memory is GPUVM over physically shared system
  memory, so capacity is governed by firmware-reserved VRAM/GART aperture, the TTM pages limit and
  the GTT allocation domain rather than a discrete VRAM number. Record the full system
  configuration as same-host experimental variables, sample whole-device GTT instead of the
  512 MiB visible-VRAM aperture, and reason with 40 CUs, 32 MiB MALL and the 256 GB/s roof
  (~221 GB/s optimistic read reference) instead of API-reported WGP counts or cache-hot streams.
hardware:
  - Radeon 8060S (gfx1151, Ryzen AI MAX+ 395)
hardware_features:
  - GPUVM over unified LPDDR5X system memory
  - GTT and TTM pages_limit
  - 2 MiB L2 and 32 MiB L3/MALL
  - IOMMU mode and platform tuning profiles
model_features:
  - models whose weights exceed the visible VRAM aperture and live in GTT
models:
  - Qwen3.8-Flash-Next (UD-Q4_K_XL)
  - Qwen3.6-35B-A3B (Q4_K_M)
bottleneck: memory bandwidth
related:
  - rocm-host-memory-reclaim-and-queue-pitfalls
  - gfx1100-rocr-scratch-reserve-threshold
  - per-arch-native-build-targets
  - wddm-sysmem-fallback-vram-budget
  - l2-cold-weight-rotation-benchmarks
  - achievable-rate-reference-microbenchmarks
  - gfx1151-long-prefill-queue-stall-containment
  - flight-recorder-intermittent-gpu-stall-localization
  - hardware-fixed-cost-constant-tables
projects:
  - project: hipengine
    status: default
    date: 2026-06-29
    result: "Validated host exposed a 512 MiB VRAM/GART aperture, 120 GiB TTM pages limit,
      117.2 GiB GTT limit and 120 GiB HSA pool; retained roofline uses 256 GB/s theoretical,
      ~221 GB/s optimistic local read and ~200-215 GB/s conservative untuned; gfx1151 prefills and
      long-context work use GTT, not the 512 MiB VRAM aperture"
lineage:
  origin: "hipEngine gfx1151 reference measurements and tuning guide (docs/reference/ROOFLINE-gfx1151.md,
    docs/RDNA3-TUNING-GUIDE.md section 9, docs/reference/BENCHMARK-HARNESS-NOTES.md)"
  credit:
    - shisa-ai/hipEngine contributors
    - strix-halo-testing hardware notes (local/reference measurements)
  confidence: high
  source_urls:
    - https://github.com/shisa-ai/hipEngine
    - https://github.com/shisa-ai/hipEngine/blob/main/docs/reference/ROOFLINE-gfx1151.md
    - https://github.com/shisa-ai/hipEngine/blob/main/docs/RDNA3-TUNING-GUIDE.md
---

## What it does

An integrated GPU presents two misleading numbers to an inference engine. The visible VRAM
aperture is small (512 MiB on the validated host) while the real allocation domain is system-backed
GTT, and the compute-unit count reported by some APIs is in WGP units rather than CUs. Treating
either number like a discrete GPU's VRAM size or SM count mis-sizes models, occupancy and
roofline expectations.

This technique records how to validate capacity and bandwidth on a gfx1151 Strix Halo APU: measure
the complete memory configuration, use the GTT domain for whole-device peaks, and use the
architecture's actual compute, cache and memory roofs with cache-cold workloads.

## How it works

**Record the complete unified-memory configuration.** For a large-model capacity claim, record:

- firmware-reserved GART/VRAM aperture (validated host: 512 MiB total, about 397 MiB used);
- `/sys/module/ttm/parameters/pages_limit` and the GTT limit (validated host: 31,457,280 pages =
  120 GiB TTM limit; 117.2 GiB GTT limit; 120 GiB HSA coarse/fine global pool);
- process-visible allocation limit (an API can report a smaller allocator/runtime limit, for
  example 64,041 MiB, which is not the physical LPDDR size);
- system RAM pressure and swap behavior;
- IOMMU mode and kernel command line;
- power and clock policy.

A small firmware aperture plus a sufficiently large GTT/TTM limit is the normal large-model setup.
GART/GTT are mapping limits and allocation policies, not separate fast and slow physical memories
like dGPU VRAM versus host RAM. Keep the firmware-reserved aperture small and raise the TTM/GTT
limit for models that need it.

**Sample the right memory scope.** The APU exposes a 512 MiB visible-VRAM aperture in
`mem_info_vram_{total,used}` but a 120 GiB system-backed allocation domain in
`mem_info_gtt_{total,used}`. Whole-device llama.cpp peak rows on gfx1151 must sample GTT, not VRAM.
Keep tracked allocator, HIP phase-sampled and whole-device GTT scopes explicitly labeled; none may
be silently presented as another.

**Treat system settings as same-host experimental variables.** `amd_iommu=off` can affect
performance and capacity behavior (local raw GPU read measurements rose from 203.7 to 212.0 GB/s
on AMDVLK), but it also disables IOMMU-dependent devices such as XDNA and is not a universal
recommendation. On the validated host, TuneD `accelerator-performance`, host governor and GPU
`high` performance level were neutral or noisy in retained application tests. Record every setting
in the artifact and do not attribute a result across configurations without a matched comparison.

**Use the gfx1151 hardware facts.** Use 40 CUs, not the 20 WGP-like count reported by some APIs;
compile native `gfx1151` code objects and use wave32. Account for 2 MiB L2 and 32 MiB L3/MALL.
Use 256 GB/s as the theoretical LPDDR5X roof and about 221 GB/s as an optimistic local read
reference (RADV with tuned profile measured 221.0 GB/s read and 234.4 GB/s write) until a
kernel-specific counter run proves otherwise; use about 200-215 GB/s as a conservative sustained
decode expectation on an untuned stack. Cache-hot buffers below 32 MiB do not measure LPDDR5X
streaming, and high-VGPR low-row kernels can remain latency-bound despite low bandwidth use.

## Why it fits the hardware and the model

Models such as a 35B-A3B Q4_K_M or a Qwen4 UD-Q4_K_XL model need tens of GiB, far beyond the
512 MiB visible aperture, so they reside in GTT-backed unified memory. An engine that reads the
VRAM aperture concludes the model cannot fit, while an engine that samples only its own tracked
allocator misses runtime reserves, mapped code and system pressure. The lower bandwidth per unit
of compute makes byte reduction and reuse valuable, and the 32 MiB MALL makes small repeated
matrices look unrealistically fast in microbenchmarks; capacity and roofline claims therefore
need the complete configuration and cache-cold measurement.

## Results

Validated Radeon 8060S host (`rocm-smi`, `rocminfo`, TTM sysfs): 40 CUs, wavefront size 32, 2 MiB
L2, 32 MiB L3/MALL, max clock 2,900 MHz, 512 MiB VRAM/GART aperture, 117.2 GiB GTT limit and
120 GiB TTM pages limit. Local reference bandwidth measurements ranged from 203.7 GB/s read
(AMDVLK default) to 221.0 GB/s read with Mesa RADV plus `tuned accelerator-performance`; the
ROCm peer/copy row measured 212.6 GB/s GPU-side. The retained gfx1151 roofline therefore uses
256 GB/s theoretical, about 221 GB/s optimistic read and about 200-215 GB/s conservative untuned
sustained expectations. In engine measurements, a Qwen3.8-Flash-Next UD-Q4_K_XL prefill workspace
sized at native context peaked at 86.64 GiB (chunk 1024) and 91.95 GiB (chunk 4096) on a 120 GiB
GTT host, with c2 peaks of 96.42 and 107.05 GiB.

## Tradeoffs and pitfalls

- Do not compare `rocm-smi --showmeminfo vram` on gfx1151 to a discrete GPU's VRAM total; the
  comparable large pool is GTT/HSA global memory.
- `amd_iommu=off` is not a universal recommendation: it can disable IOMMU-dependent devices and
  was not a blanket win across application benchmarks.
- The gfx1100 PM4 packet policy and replay thresholds are not portable evidence for gfx1151;
  gfx1151 uses HIP graphs and its own measured crossover.
- Wave64 availability, generic VOPD targeting and blanket non-temporal weight loads all failed
  as default switches on this architecture; availability in LLVM is not a recommendation.
- A cache-hot microbenchmark below the 32 MiB MALL size does not establish a weight-streaming
  bandwidth ceiling.
- gfx1151 also has an open long-prefill no-progress hazard that constrains published long-context
  rows and any proposal to add another low-level queue or transport path; see the related
  containment entry.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine>), [Citation 2](<https://github.com/shisa-ai/hipEngine/blob/main/docs/reference/ROOFLINE-gfx1151.md>), [Citation 3](<https://github.com/shisa-ai/hipEngine/blob/main/docs/RDNA3-TUNING-GUIDE.md>)

## Related techniques

- [ROCm host-memory and queue pitfalls for offload engines on consumer Radeons](<./rocm-host-memory-reclaim-and-queue-pitfalls.md>)
- [Lower HSA_SCRATCH_SINGLE_LIMIT on homogeneous gfx1100 to release ROCr's per-process scratch reserve](<./gfx1100-rocr-scratch-reserve-threshold.md>)
- [Per-architecture native build targets with compatibility keys](<./per-arch-native-build-targets.md>)
- [Size the VRAM cache below the card under Windows WDDM (sysmem fallback silently pages the excess)](<./wddm-sysmem-fallback-vram-budget.md>)
- [L2-cold benchmarking by rotating weight copies larger than L2](<../methodology/l2-cold-weight-rotation-benchmarks.md>)
- [Achievable-rate reference microbenchmarks for the exact access pattern](<../methodology/achievable-rate-reference-microbenchmarks.md>)
- [gfx1151 long-prefill no-progress hazard: queue policy, containment paths and row constraints](<./gfx1151-long-prefill-queue-stall-containment.md>)
- [Same-stream fence-marker flight recorder and elimination matrix for intermittent GPU stalls](<../methodology/flight-recorder-intermittent-gpu-stall-localization.md>)
- [Measured hardware fixed-cost constant tables (launch, graph node, latency, bandwidth)](<../methodology/hardware-fixed-cost-constant-tables.md>)

<!-- END GENERATED REFERENCES -->
