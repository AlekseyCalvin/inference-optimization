---
id: gfx1100-rocr-scratch-reserve-threshold
name: Lower HSA_SCRATCH_SINGLE_LIMIT on homogeneous gfx1100 to release ROCr's per-process scratch reserve
category: hardware-os
secondary_categories:
  - offload-memory
  - serving-system
summary: ROCr 7.2.4 reserves a 140 MiB single-dispatch scratch threshold per process and GPU even
  when the engine's only scratch-bearing kernel uses a use-once path above it. Setting
  HSA_SCRATCH_SINGLE_LIMIT=8388608 before libamdhip64 loads, only on homogeneous gfx1100 processes
  and without overwriting a user value, releases the 132 MiB runtime reserve (128.6-131.1 MiB lower
  measured whole-device process peaks) with throughput medians moving at most 0.235% and preserves
  the 300 MiB allocate-once path.
hardware:
  - Radeon Pro W7900 (gfx1100)
  - RX 7900 XTX (gfx1100)
hardware_features:
  - ROCr 7.2.4 single-dispatch scratch reserve
  - rocprofv3 kernel trace with scratch-memory trace
  - HIP runtime loaded after process environment setup
model_features: []
models:
  - Qwen3.6-27B (Q4_K_M)
  - Qwen3.6-35B-A3B (UD-Q4_K_M)
bottleneck: VRAM capacity
related:
  - rocm-host-memory-reclaim-and-queue-pitfalls
  - gfx1151-unified-memory-gtt-setup-and-roof
  - per-arch-native-build-targets
  - wddm-sysmem-fallback-vram-budget
  - mechanical-isolated-cache-rocprof-workflow
  - analytic-roofline-fallback-when-pmc-broken
  - hardware-fixed-cost-constant-tables
projects:
  - project: hipengine
    status: default
    date: 2026-08-15
    result: "HSA_SCRATCH_SINGLE_LIMIT=8388608 on gfx1100 removed 128.6-131.1 MiB from clean
      whole-device peaks at 512/1K/4K/8K; every throughput median moved at most 0.235% and IDs stayed
      exact; cached 32-MiB crosscheck tracing showed one AOTriton attn_fwd family with 16 launches and
      16 x 314,572,800-byte allocation/free pairs retained under the lowered threshold"
lineage:
  origin: "hipEngine gfx1100 scratch-reserve retention (commit 2026-08-15), documented in
    docs/ENVS.md, docs/RDNA3-TUNING-GUIDE.md section 7.3 and
    docs/reference/BENCHMARK-HARNESS-NOTES.md"
  credit:
    - shisa-ai/hipEngine contributors
  confidence: high
  source_urls:
    - https://github.com/shisa-ai/hipEngine
    - https://github.com/shisa-ai/hipEngine/blob/main/docs/ENVS.md
    - https://github.com/shisa-ai/hipEngine/blob/main/docs/RDNA3-TUNING-GUIDE.md
---

## What it does

The HIP runtime's single-dispatch scratch threshold can dominate whole-device memory for a large
model even when no hot kernel needs that much scratch. On gfx1100 with ROCm 7.2.4, ROCr reserves
140 MiB of single-dispatch scratch per process and GPU by default; dispatches above the threshold
use a slower allocate-once path instead. hipEngine's only scratch-bearing dispatch is an AOTriton
`attn_fwd` family that needs about 300 MiB of use-once scratch, so the 140 MiB reserve was unused.

Lowering the threshold to 8 MiB before the HIP runtime loads releases the 132 MiB runtime reserve
per process. Measured whole-device process peak deltas fell 128.6-131.1 MiB, with no arithmetic or
tracked-allocation change and throughput medians moving at most 0.235%.

## How it works

**Set the variable before `libamdhip64` loads.** Process setup in the backend metadata applies
`HSA_SCRATCH_SINGLE_LIMIT=8388608` only for homogeneous recognized gfx1100 processes. An explicit
user value always wins, and mixed recognized-architecture processes receive no backend-local
default. For an upstream-default rollback set `146800640` (140 MiB). Artifacts must record the
variable's value, because the reserve changes whole-device memory without changing tracked
allocator bytes.

**Confirm which kernels use scratch.** A cached `rocprofv3 --kernel-trace --scratch-memory-trace`
run identifies the scratch-bearing family and its per-thread request and allocation size. The
retained artifact records a 32-MiB crosscheck trace: it retained the same 16 launches of the
AOTriton `attn_fwd` family, each requesting 3,200 bytes/thread and producing a
314,572,800-byte allocation/free pair. The artifact has no 8-MiB trace record, so label this as
the 32-MiB crosscheck rather than claiming an 8-MiB trace; the 300 MiB request is above both
thresholds, and the retained decision keeps the allocate-once path.

**Measure whole-device memory and throughput together.** Tracked allocator bytes do not include
the runtime reserve, so compare clean process whole-device peaks (and keep tracked, HIP-sampled
and whole-device scopes labeled separately). Run same-host A/B with fresh paired controls because
whole-device deltas can be smaller than run-to-run noise; verify logits are finite and generated
IDs exact.

## Why it fits the hardware and the model

Large quantized models on a 48 GiB W7900 run close to the memory ceiling, and the reserve is
charged per process per GPU regardless of whether the engine uses it. The only large-scratch
dispatch is a prefill attention kernel whose use-once allocation is larger than either threshold,
so a threshold below its request does not change that kernel's allocation strategy. The default
is architecture-scoped because the scratch census and runtime behavior were measured on gfx1100;
applying it to gfx1151 or a mixed-architecture process would be an unmeasured change.

## Results

Clean RX 7900 XTX runs with the final 8 MiB threshold reported prefill
973.457/1008.193/987.573/819.468 tok/s and decode 33.521/34.480/31.382/29.369 tok/s at
512/1K/4K/8K. Relative to the upstream-default controls, every throughput median moved at most
0.235%, tracked bytes were identical, whole-device process deltas fell
130.180/131.070/131.055/128.641 MiB, and all logits were finite with exact IDs. A clean W7900
4K/128 run moved prefill 883.024 to 884.762 tok/s (+0.197%) and decode 26.545 to 26.517 tok/s
(-0.106%), with whole-device process delta falling 16.776783 to 16.648766 GiB (-131.090 MiB) and
exact IDs. The 32-MiB crosscheck trace's kernel sums moved +0.099% versus the upstream-default
control. The retained artifact is `benchmarks/results/2026-08-15-gfx1100-rocr-scratch-reserve-retained.json`.

## Tradeoffs and pitfalls

- This is a whole-device memory win, not a speed win; do not report it as throughput improvement.
- The variable must be set before the HIP runtime loads. Setting it after `libamdhip64` is loaded
  has no effect, and an explicit user value must not be overwritten.
- Keep the setting architecture-scoped. Mixed recognized architectures get no default, and the
  gfx1151 scratch census is different.
- The exact threshold must cover any single-dispatch scratch the engine actually uses; verify with
  a scratch-memory trace after changing kernels rather than assuming 8 MiB stays sufficient.
- Whole-device memory parity with other engines remained open even after this change; the reserve
  was one exact component, not the whole gap.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine>), [Citation 2](<https://github.com/shisa-ai/hipEngine/blob/main/docs/ENVS.md>), [Citation 3](<https://github.com/shisa-ai/hipEngine/blob/main/docs/RDNA3-TUNING-GUIDE.md>)

## Related techniques

- [ROCm host-memory and queue pitfalls for offload engines on consumer Radeons](<./rocm-host-memory-reclaim-and-queue-pitfalls.md>)
- [Strix Halo GPU memory capacity and bandwidth limits](<./gfx1151-unified-memory-gtt-setup-and-roof.md>)
- [Per-architecture native build targets with compatibility keys](<./per-arch-native-build-targets.md>)
- [Size the VRAM cache below the card under Windows WDDM (sysmem fallback silently pages the excess)](<./wddm-sysmem-fallback-vram-budget.md>)
- [Mechanical isolated-cache rocprof workflow with compiler-activity and cache-mutation guards](<../methodology/mechanical-isolated-cache-rocprof-workflow.md>)
- [Analytic roofline fallback and kernel-body duplicate-work audit when hardware PMCs are unavailable](<../methodology/analytic-roofline-fallback-when-pmc-broken.md>)
- [Measured hardware fixed-cost constant tables (launch, graph node, latency, bandwidth)](<../methodology/hardware-fixed-cost-constant-tables.md>)

<!-- END GENERATED REFERENCES -->
