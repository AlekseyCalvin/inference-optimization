---
id: profiler-injected-compiler-probe-deadlock
name: Cached builds and compiler version pinning under GPU profiling
category: methodology
secondary_categories:
  - hardware-os
summary: A profiler's injected environment and libraries are inherited by child processes. A JIT
  path that spawns a compiler `--version` probe inside a profiled process can hang forever in
  `futex_wait`, leaving orphaned compiler children and a hung client that still holds GPU memory.
  Precompute the compiler version into a file and require cached builds; both levers are needed.
hardware:
  - AMD Radeon 8060S / Strix Halo (gfx1151)
  - AMD Radeon Pro W7900 (gfx1100, 48 GB)
hardware_features:
  - HIP runtime and ROCm rocprofv3
  - lazy JIT compilation and compiler-version cache keys
model_features: []
models:
  - Gemma 4
bottleneck: other
related:
  - mechanical-isolated-cache-rocprof-workflow
  - analytic-roofline-fallback-when-pmc-broken
  - gfx1151-long-prefill-queue-stall-containment
  - env-toggled-per-phase-engine-profiler
projects:
  - project: hipengine
    status: default
    date: 2026-09-24
    result: "Gemma 4 G1 profiling on gfx1151: the first profiled forward spawned <compiler> --version through compiler_version_text (hipengine/core/build.py:417) as a cache-key step; the child inherited rocprofv3 instrumentation and never returned, py-spy showed the client idle in subprocess.communicate at 82% CPU. Precomputing hipcc --version to a file outside the profiler and running with HIPENGINE_COMPILER_VERSION_FILE=<file> plus HIPENGINE_REQUIRE_CACHED_BUILD=1 made both shapes exit rc=0. A hung profiled client ignores TERM and keeps its VRAM; it must be killed with kill -9 before the next run or the next load can OOM. docs/RDNA3-TUNING-GUIDE.md records 77 orphaned clang++ --version processes 11-46 days old on one host, each with profiler libraries mapped and ROCPROF_KERNEL_TRACE=1; REQUIRE_CACHED_BUILD=1 alone still runs hipcc --version to compute the cache key, so the compiler-version file is also required."
lineage:
  origin: "Compiled in hipEngine from a Gemma 4 profiling hang and the rocprofv3 toolchain notes in docs/RDNA3-TUNING-GUIDE.md; the deadlock mechanism is general to any profiler that instruments child processes."
  credit:
    - shisa-ai/hipEngine contributors
  confidence: high
  source_urls:
    - https://github.com/shisa-ai/hipEngine
    - https://github.com/shisa-ai/hipEngine/blob/main/docs/RDNA3-TUNING-GUIDE.md
    - https://github.com/shisa-ai/hipEngine/blob/main/hipengine/core/build.py
    - https://github.com/shisa-ai/hipEngine/blob/main/docs/OPTIMIZATION.md
---

## What it does

Profiling a JIT-compiled HIP workload requires preventing compiler activity inside the profiled
process. A common first attempt is to prebuild the shared object and require a cached build, but
the cache key may still call `<compiler> --version` as a subprocess. Under rocprofv3, that child
inherits the profiler's injected libraries and environment and can deadlock in `futex_wait`
forever. The parent waits in `subprocess.communicate`, the GPU sits idle, and an interrupted run
leaves orphaned compiler processes that retain profiler state and GPU memory. This technique
pins the compiler version from a precomputed file and requires cached builds as a pair.

## How it works

- **Precompute the compiler version outside the profiler.** Run `hipcc --version` (or the active
  compiler's version command) in a clean environment and write its output to a file. Pass that
  file through `HIPENGINE_COMPILER_VERSION_FILE` (or an explicit `compiler_version`) so the JIT
  cache-key path never spawns a compiler probe under the profiler.
- **Require cached builds in the profiled child.** Set `HIPENGINE_REQUIRE_CACHED_BUILD=1` so the
  profiled run refuses to compile instead of silently building mid-trace. The two controls are a
  pair: requiring cached builds alone still invokes the version probe for the cache key, and a
  version file alone does not stop a cache miss from compiling.
- **Prebuild and warm outside the profiler.** Follow the three-stage workflow: build unprofiled
  into a scoped cache, warm unprofiled in cache-only mode, then wrap only the final direct child
  with rocprofv3. Never profile a parent that launches nested compiler children.
- **Kill a hung client with SIGKILL.** A hung profiled client can ignore SIGTERM and continue
  holding VRAM. Check for orphaned compiler processes and kill the hung client with `kill -9`
  before the next run, or the next model load can fail with OOM.
- **Clean up strays outside the profiling session.** If an interrupted profile stranded compiler
  children, inspect their command lines and environment, kill them, and record the incident;
  do not leave them accumulating across runs.

## Why it fits the hardware and the model

hipEngine compiles HIP kernels lazily and computes cache keys from the compiler version. On
gfx1151 the Gemma 4 profiling run hung because the first profiled forward spawned the version
probe and the child inherited rocprofv3 instrumentation. The RDNA3 tuning guide records a wider
footprint on a W7900 host: 77 orphaned `clang++ --version` processes 11-46 days old, each with
profiler libraries mapped and `ROCPROF_KERNEL_TRACE=1`, and a live waiter hanging with the GPU at
0% and no error. The symptom looks like a stale-JIT-cache hang, but it is a different cause.

## Results

- On gfx1151 Gemma 4 G1 profiling, the first profiled forward hung in
  `subprocess.communicate` at 82% CPU; `py-spy` showed the client idle and the child stuck in
  `futex_wait`.
- Precomputing `hipcc --version` to a file and setting `HIPENGINE_COMPILER_VERSION_FILE=<file>` +
  `HIPENGINE_REQUIRE_CACHED_BUILD=1` made both profiling shapes exit `rc=0`.
- A hung profiled client ignored SIGTERM and kept its VRAM; `kill -9` was required before the
  next load could allocate.
- `docs/RDNA3-TUNING-GUIDE.md` records 77 orphaned `clang++ --version` processes 11-46 days old
  and notes that `HIPENGINE_REQUIRE_CACHED_BUILD=1` alone still runs `hipcc --version` to compute
  the cache key.

## Tradeoffs and pitfalls

- **Do not rely on timeout alone.** A profiler-installed SIGTERM handler can block forever
  waiting for children; a timeout may not kill the hung tree.
- **The compiler-version file must match the active toolchain.** A stale version file can make a
  cached build key disagree with the actual compiler; record the compiler path and version hash
  in the artifact.
- **Check for inherited profiler variables.** If a child process is spawned during a profile,
  inspect its environment for `ROCPROF_*` and injected libraries; prebuilding and cached-only
  execution are the structural fix.
- **Cleanup is not part of the measurement.** Kill strays and hung clients between runs; an
  orphaned process can perturb memory and scheduling in the next measurement.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine>), [Citation 2](<https://github.com/shisa-ai/hipEngine/blob/main/docs/RDNA3-TUNING-GUIDE.md>), [Citation 3](<https://github.com/shisa-ai/hipEngine/blob/main/hipengine/core/build.py>), [Citation 4](<https://github.com/shisa-ai/hipEngine/blob/main/docs/OPTIMIZATION.md>)

## Related techniques

- [Mechanical isolated-cache rocprof workflow with compiler-activity and cache-mutation guards](<./mechanical-isolated-cache-rocprof-workflow.md>)
- [Analytic roofline fallback and kernel-body duplicate-work audit when hardware PMCs are unavailable](<./analytic-roofline-fallback-when-pmc-broken.md>)
- [gfx1151 long-prefill no-progress hazard: queue policy, containment paths and row constraints](<../hardware-os/gfx1151-long-prefill-queue-stall-containment.md>)
- [Env-toggled per-phase engine profiler (events or graph-safe timestamps, zero cost when off)](<./env-toggled-per-phase-engine-profiler.md>)

<!-- END GENERATED REFERENCES -->
