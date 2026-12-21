---
id: mechanical-isolated-cache-rocprof-workflow
name: Mechanical isolated-cache rocprof workflow with compiler-activity and cache-mutation guards
category: methodology
secondary_categories:
  - hardware-os
  - low-level-gpu
summary: Profile a JIT-compiled HIP workload without letting compilation or cache state contaminate
  the trace. Build unprofiled into a new scoped cache, warm unprofiled in cache-only mode with a
  pinned compiler version and a failing hipcc guard, snapshot every cache file's path, content,
  size, mode and mtime, then let rocprofv3 wrap only the final direct child; treat any cache
  mutation or compiler process as a hard failure and record build manifests and code-object hashes
  in the artifact.
hardware:
  - Radeon 8060S (gfx1151)
hardware_features:
  - HIP runtime and ROCm rocprofv3
  - rocprofv3 kernel, marker, HIP-runtime and memory-copy traces
  - lazy JIT compilation and per-call build caches
model_features: []
models:
  - Qwen3.6-35B-A3B
bottleneck: other
related:
  - ab-harness-build-isolation
  - server-reuse-persistent-jit-caches
  - env-toggled-per-phase-engine-profiler
  - profile-on-real-hardware-first
  - analytic-roofline-fallback-when-pmc-broken
  - gfx1151-long-prefill-queue-stall-containment
  - gfx1100-rocr-scratch-reserve-threshold
projects:
  - project: hipengine
    status: default
    date: 2026-08-23
    result: "Queue2 and unset direct children both observed runtime Queue_Id [1] with count 1
      under identical cache hashes; compiler guard never invoked, no
      compiler descendant, child correctness passed, and the trace root resolved nested
      trace/<host>/*_kernel_trace.csv output"
lineage:
  origin: "hipEngine profiler isolation workflow, documented in
    docs/OPTIMIZATION.md section 4 and docs/KERNELS.md"
  credit:
    - shisa-ai/hipEngine contributors
  confidence: high
  source_urls:
    - https://github.com/shisa-ai/hipEngine
    - https://github.com/shisa-ai/hipEngine/blob/main/docs/OPTIMIZATION.md
---

## What it does

A rocprofv3 trace of a workload that JIT-compiles kernels can include `hipcc`/clang children,
compiler cache writes and first-load timing that do not belong to the steady-state kernel stream.
This workflow makes profiling mechanical and fail-closed: the build, the cache-only warmup and
the profiled run are three separate processes, the cache is immutable during the last two, and
only one final direct child is wrapped by the profiler.

It also makes trace interpretation explicit. `GPU_MAX_HW_QUEUES` reports the maximum allocatable
queue count, not the queues a measured child used. The runtime queue IDs come from the profiler's
kernel CSV when the trace exposes a recognized queue column; when it does not, absence stays
recorded rather than being inferred from the environment.

## How it works

**Process-wide cache controls.** A process-wide build-cache root (`HIPENGINE_BUILD_CACHE_ROOT`)
and a cache-only enforcement switch (`HIPENGINE_REQUIRE_CACHED_BUILD`) cover every HIP/CUDA JIT
builder, including lazy libraries without per-call flags; an explicit per-call cache root still
has higher precedence. The resolved cache root is part of the loaded-library cache key, so two
roots cannot silently share one loaded library. In cache-only mode a pinned compiler-version file
(`HIPENGINE_COMPILER_VERSION_FILE`) is required, the selected build environment is exported to the
child, and cache/compiler provenance is recorded in the child JSON.

**Three stages.** The orchestrator (hipEngine's `scripts/gguf_continuous_owner_rocprof.py`) runs:

1. an unprofiled build into a new or empty scoped cache (`--rebuild` refuses to delete an existing
   cache; the shared user build cache is never cleared or modified by policy);
2. an unprofiled cache-only warm with the failing `hipcc` guard and the pinned compiler version;
3. optionally, rocprofv3 wrapping exactly one final direct child that runs with
   `--profile --require-cached-build` and records kernel, marker, HIP-runtime and memory-copy
   traces. Never profile a prompt or economics parent that launches nested children.

**Fail-closed guards.** Cache-only stages prepend a failing `hipcc` executable to `PATH`, poll the
complete descendant tree for `hipcc` or clang processes, and compare immutable cache snapshots
before and after. A snapshot hashes every cache file's relative path, content, size, mode and
mtime; any mutation, missing compiler pin or compiler activity is a hard failure. Parsed build
manifests record family, build profile, full cache key, target architecture, manifest hash and
code-object hashes. The artifact also records source commit and tree, sampled model identity and
compiler-file hash. A profiled process therefore cannot rely on an informal earlier warmup or
spawn a compiler mid-trace.

**Reading the trace.** rocprofv3 writes host-nested output under `trace/<host>/*_kernel_trace.csv`;
the trace scanner walks the declared root recursively. Queue observation extracts actual queue IDs
and count from the kernel CSV when a recognized queue column exists and reports `observed=false`
when it does not.

## Why it fits the hardware and the model

HIP kernels are compiled lazily on first launch, and a profiler that instruments the process can
also instrument compiler children, inflating kernel counts and perturbing timing. On gfx1151 the
difference matters for queue-policy questions: `GPU_MAX_HW_QUEUES=2` versus the unset default is a
production decision, and the trace must show which queues the measured child actually used, not
which queues the runtime could allocate. The guards also protect reproducibility when several
worktrees share one host: the cache root is in the cache key, and an artifact cannot be reported
against a cache that changed between build and trace.

## Results

- Host tests cover environment cache precedence, fail-closed missing artifacts without compiler
  execution, backend-derived architecture, pinned compiler/cache child environment, content and
  mtime mutation detection, parsed build-profile/cache-key/code-object hashes, the compiler guard,
  direct-child-only rocprof commands and rejection of compiler activity.
- With the recursive trace scanner, the clean queue2 and unset workflows both resolved direct
  gfx1151 children to runtime `Queue_Id` `[1]` (count 1). Both profile workflows had identical
  cache hashes; the compiler guard was not invoked, no compiler descendant
  was present, child correctness passed and no KFD process remained.
- The trace removed the queue-observation gap but did not by itself justify changing the queue
  default: the measured single-stream child used one queue in both policies, while complete
  performance and stability evidence retained the two-queue policy for normal work.

## Tradeoffs and pitfalls

- Profiling still perturbs timing-sensitive workloads. A trace that reproduces a stall or shows
  different timing than an unprofiled run is a separate traced-incidence experiment, not a
  performance row.
- On gfx1151, a long-prefill no-progress stall can be suppressed by inline profiler
  instrumentation or fail to finalize its trace; keep the profiler separate from the flight
  recorder and treat the result as unusable for naming a last user kernel.
- The cache-only guard proves no cache mutation and no compiler process, not that the code object
  came from the intended source; record source commit/tree and code-object hashes alongside it.
- Explicit user per-call cache roots win over the process-wide root by design, so an artifact that
  must prove a single cache needs to inspect the recorded build manifest rather than assume the
  environment variable took effect.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine>), [Citation 2](<https://github.com/shisa-ai/hipEngine/blob/main/docs/OPTIMIZATION.md>)

## Related techniques

- [Build isolation for in-process A/B kits](<./ab-harness-build-isolation.md>)
- [Server reuse per build and persistent JIT caches in validation](<./server-reuse-persistent-jit-caches.md>)
- [Env-toggled per-phase engine profiler (events or graph-safe timestamps, zero cost when off)](<./env-toggled-per-phase-engine-profiler.md>)
- [Profile on the real box first: nsys for where, ncu for why, SASS for what](<./profile-on-real-hardware-first.md>)
- [Analytic roofline fallback and kernel-body duplicate-work audit when hardware PMCs are unavailable](<./analytic-roofline-fallback-when-pmc-broken.md>)
- [gfx1151 long-prefill no-progress hazard: queue policy, containment paths and row constraints](<../hardware-os/gfx1151-long-prefill-queue-stall-containment.md>)
- [Lower HSA_SCRATCH_SINGLE_LIMIT on homogeneous gfx1100 to release ROCr's per-process scratch reserve](<../hardware-os/gfx1100-rocr-scratch-reserve-threshold.md>)

<!-- END GENERATED REFERENCES -->
