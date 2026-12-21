---
id: analytic-roofline-fallback-when-pmc-broken
name: Analytic roofline fallback and kernel-body duplicate-work audit when hardware PMCs are unavailable
category: methodology
secondary_categories:
  - low-level-gpu
  - hardware-os
summary: When rocprofv3 hardware-counter collection is broken, compute effective bandwidth from
  already-measured complete-profile kernel durations plus shape and resource census, compare it with
  the achievable-band range instead of the raw peak, and audit the kernel body for duplicate encoded
  weight traversal or dequantization before concluding the kernel is latency- or occupancy-bound.
  Also record the profiler hang and the timeout -k fix so later runs fail fast.
hardware:
  - Radeon Pro W7900 (gfx1100)
hardware_features:
  - ROCm rocprofv3 PMC counters
  - GPU kernel traces and peer-role resource census (shape, VGPR, workgroup)
  - Q4_K block-quantized grouped GEMV kernels
model_features:
  - grouped MoE and attention projections with Q4_K weights
models:
  - Qwen3.8-27B (Q4_K_M)
bottleneck: memory bandwidth
related:
  - profile-on-real-hardware-first
  - achievable-rate-reference-microbenchmarks
  - roofline-bytes-per-token-decode-model
  - hardware-fixed-cost-constant-tables
  - ncu-executed-instruction-census
  - mechanical-isolated-cache-rocprof-workflow
  - duodiscover-gap-ranked-optimization-loop
projects:
  - project: hipengine
    status: default
    date: 2026-09-03
    result: "Q4_K grouped owners measured 89-144 GB/s effective bandwidth on W7900 against an
      864 GB/s peak and a llama.cpp back-calculation of about 232-258 GB/s; the kernel-body audit
      found no duplicate weight byte or dequantization, rejecting the already-bandwidth-bound
      screening-closed hypothesis and leaving 1.5-2x headroom to the reference"
lineage:
  origin: hipEngine used this audit to investigate repeated work in eight-request MTP runs on gfx1100.
  credit:
    - shisa-ai/hipEngine contributors
  confidence: medium
  source_urls:
    - https://github.com/shisa-ai/hipEngine
    - https://github.com/shisa-ai/hipEngine/blob/main/docs/KERNELS.md
    - https://github.com/shisa-ai/hipEngine/blob/main/docs/RDNA3-TUNING-GUIDE.md
---

## What it does

When performance counters cannot be collected, the choice is not between guessing and stopping.
A complete profile already contains per-kernel durations, and a role census contains each kernel's
shape and resource use. Together they give an effective-bandwidth estimate that can classify
whether a kernel is near the achievable memory roof, and a short kernel-body audit can show whether
duplicate work or a latency/occupancy limiter explains the remaining gap.

This entry records both the fallback analysis and the profiler failure that forced it, because a
hung profiler can look like a hung GPU workload.

## How it works

**Record the profiler failure first.** On the tested stack, rocprofv3 PMC collection is broken:
under `--pmc` or `-i` input (as `pmc:` lines or `{"jobs":[{"pmc":[...]}]}` JSON) the profiled
application never launches (app time 0.000000 sec), no output is produced and the process hangs
until killed. Plain `timeout` cannot kill a hung rocprofv3 because its error signal handler traps
SIGTERM and then blocks indefinitely waiting for its child. Use `timeout -k 10 <seconds> rocprofv3
...` or `pkill -9 -f rocprofv3`. Verify the GPU is healthy afterward (smoke kernel, idle GPUs, no
kernel faults in the system journal) and kill stray profiler children before the next run.

**Compute effective bandwidth from measured artifacts.** For each role, take the encoded weight
size from the shape and block format (Q4_K uses 144 bytes per 256 elements), divide by the
per-call wall time from the complete-profile artifact (kernel sum divided by calls). This is the
useful-byte rate, not a counter-derived DRAM rate. Compare it with the tuning guide's achievable
band, not the peak: a well-written bandwidth-bound kernel reaches roughly 75-85% of peak for large
sequential streams, while low-occupancy or small-working-set kernels reach 40-60%. A back-calculation
from the comparator's model-level throughput gives a second reference point.

**Audit the kernel body before attributing the gap.** Check whether the tile decomposition reads
each packed weight byte once per call or duplicates traversal across waves; whether scale/min
metadata is read once per block; whether dequantized weights are computed once per block and
reused across the row tile; and whether activations are loaded once per row. If duplicate work
exists, the candidate is to remove it. If none exists and register pressure caps resident waves,
the gap is latency/occupancy-bound and a load-rescheduling-only change cannot close it; the
candidate must cut work or bytes (narrower metadata, lower VGPR pressure).

**Record the reopen condition.** The analytic verdict is tied to missing counters. Name working PMC
collection on this stack as the condition that would reopen the roofline question.

## Why it fits the hardware and the model

Q4 grouped owners on gfx1100 are small-row matrix-vector kernels whose per-call time is short and
whose traffic is dominated by encoded weights. The raw 864 GB/s peak is not a fair bar for a
kernel with a few dozen workgroups and high VGPR use, which is why the achievable-band range and
the comparator back-calculation are both needed. The body audit separates a true bandwidth ceiling
from a latency/occupancy ceiling using the kernel's own tiling and resource census, without
needing hardware counters.

## Results

Sources: a complete-profile artifact of kernel durations and a peer-role census of shapes, VGPR
and workgroup size on W7900, Q4_K_M, 864 GB/s peak. Per-call wall is kernel sum divided by calls.

| Role (variant) | Shape | Encoded MB | Per-call wall (ms) | Effective BW (GB/s) |
| --- | --- | ---: | ---: | ---: |
| recurrent_gate_q4 (rows8) | 6144x5120 | 17.69 | 0.1466-0.1509 | ~117-121 |
| recurrent_qkv_q4 (rows8) | 10240x5120 | 29.49 | 0.2420-0.2520 | ~117-122 |
| full_attention_q_q4 (rows8) | 12288x5120 | 35.39 | 0.2871-0.2959 | ~120-123 |
| attn_k+v_q4 (rows8) | 1024x5120 | 2.95 | 0.0321-0.0332 | ~89-92 |
| ffn_gate_q4 + ffn_up_q4 (rows6, R24 tail) | 17408x5120 | 50.14 | 0.3664 | ~137 |
| recurrent_qkv_q4 (rows6) | 10240x5120 | 29.49 | 0.2067 | ~143 |
| full_attention_q_q4 (rows6) | 12288x5120 | 35.39 | 0.2458 | ~144 |

The llama.cpp HIP reference back-calculates to about 232-258 GB/s at model level, so the measured
89-144 GB/s is not at the bound: the "already bandwidth-bound, screening closed" hypothesis was
rejected, and the grouped owners showed roughly 1.5-2x headroom versus the reference effective
rate. The kernel-body audit of the T16 grouped GEMV found that the two waves own disjoint column
halves (each packed weight byte read once per call), metadata is read once per block, dequantized
weights are computed once per block and reused across all row-tile rows, and activations are
loaded once per row. With no duplicate work to remove and VGPR at 192/224 for a 64-thread
workgroup capping resident waves, the remaining gap was classified latency/occupancy-bound.

## Tradeoffs and pitfalls

- The effective-bandwidth estimate is useful-byte rate; it does not include cache-line waste,
  channel imbalance or address-arithmetic overhead, and it can exceed the achievable DRAM rate on
  a cache-hot call. Use it to classify, not to predict exact DRAM traffic.
- The achievable-band range is hardware- and working-set-dependent; do not apply gfx1100
  percentages to gfx1151 or to a kernel whose working set fits the last-level cache.
- A body audit rules out specific duplicate mechanisms, not every possible inefficiency. State
  which mechanisms were checked and what was inferred.
- If a profiler hangs, check the GPU and kill profiler children before assuming the workload is
  stuck; the two failure signatures look similar at the process level.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine>), [Citation 2](<https://github.com/shisa-ai/hipEngine/blob/main/docs/KERNELS.md>), [Citation 3](<https://github.com/shisa-ai/hipEngine/blob/main/docs/RDNA3-TUNING-GUIDE.md>)

## Related techniques

- [Profile on the real box first: nsys for where, ncu for why, SASS for what](<./profile-on-real-hardware-first.md>)
- [Achievable-rate reference microbenchmarks for the exact access pattern](<./achievable-rate-reference-microbenchmarks.md>)
- [Bytes-per-token roofline model of decode speed](<./roofline-bytes-per-token-decode-model.md>)
- [Measured hardware fixed-cost constant tables (launch, graph node, latency, bandwidth)](<./hardware-fixed-cost-constant-tables.md>)
- [Executed instruction census per source line (ncu SourceCounters)](<./ncu-executed-instruction-census.md>)
- [Mechanical isolated-cache rocprof workflow with compiler-activity and cache-mutation guards](<./mechanical-isolated-cache-rocprof-workflow.md>)
- [Gap-ranked optimization loop with validated replay rankings (DUODISCOVER)](<./duodiscover-gap-ranked-optimization-loop.md>)

<!-- END GENERATED REFERENCES -->
