---
id: flight-recorder-intermittent-gpu-stall-localization
name: Same-stream fence-marker flight recorder and elimination matrix for intermittent GPU stalls
category: methodology
secondary_categories:
  - hardware-os
  - low-level-gpu
summary: Localize an intermittent device no-progress stall by appending host submission records to
  a fixed mmap and placing a tiny same-stream system-fenced marker at coarse chunk boundaries, then
  reading the last submitted and last retired positions without calling HIP from the observer.
  Pair it with external utilization/clock/power sampling and an explicit evidence table that marks
  hypotheses as not necessary or sufficient under the tested protocol, and keep every conclusion
  bounded to what retirement evidence proves.
hardware:
  - Radeon 8060S (gfx1151)
hardware_features:
  - KFD user compute queues and MES firmware
  - same-stream system-fence marker kernels
  - amdgpu_fence_info debugfs and HQD/MES register state
  - rocprofv3 inline traces and KFD trace
model_features:
  - long-context hybrid MoE prefill
models:
  - Qwen3.6-35B-A3B (Q4_K_M)
bottleneck: other
related:
  - gfx1151-long-prefill-queue-stall-containment
  - mechanical-isolated-cache-rocprof-workflow
  - env-toggled-per-phase-engine-profiler
  - profile-on-real-hardware-first
  - correctness-soak-failure-rate
  - gfx1151-unified-memory-gtt-setup-and-roof
projects:
  - project: hipengine
    status: default
    date: 2026-08-04
    result: "Flight recorder showed host submission ahead of same-stream retirement by two layer
      markers in three failures; stall signature was 100% activity, 2.9 GHz and 41-59 W with no
      timeout/reset; an explicit per-layer host-drain containment completed 12/12 128K prefills at
      -1.79%/-0.24%/-0.86% prefill cost on 512/4K/64K while the underlying stack bug remained open"
lineage:
  origin: "hipEngine debugging of the gfx1151 128K prefill no-progress stall (ROCm/ROCm#6437),
    documented in docs/reference/DEBUG-GFX1151-STALL.md and docs/reference/BENCHMARK-HARNESS-NOTES.md"
  credit:
    - shisa-ai/hipEngine contributors
  confidence: medium
  source_urls:
    - https://github.com/shisa-ai/hipEngine
    - https://github.com/shisa-ai/hipEngine/blob/main/docs/reference/DEBUG-GFX1151-STALL.md
    - https://github.com/ROCm/ROCm/issues/6437
---

## What it does

An intermittent GPU stall that leaves the process alive, the driver quiet and the GPU reporting
high activity is hard to attribute: the host stack is an observation point, not proof of the cause,
and attaching a profiler can suppress or move the failure. This method records host submission
and same-stream retirement to a durable mmap at low perturbation, samples independent device
telemetry, and maintains an explicit table of what each experiment eliminated.

The case study is a single-process Qwen3.6 35B-A3B Q4_K_M 128K bulk prefill on a Radeon 8060S
(`gfx1151`) that stops making device-visible progress. The method applies to any engine debugging
a silent queue-retirement or device no-progress stall.

## How it works

**Flight recorder design.** The recorder is a fixed binary mmap appended at embedding, layer,
finalize and sample boundaries from the host path. It distinguishes `last_submitted` (where the
CPU most recently entered submission) from `last_completed` (a same-stream retirement boundary)
by placing a tiny system-fenced marker after reset and after each outer chunk, without calling
HIP from the observer. A separate process can decode a snapshot or watch cursor changes; on a
stalled run, preserve the external watcher output before terminating the benchmark. Start at
chunk granularity, the least perturbing pass; escalate to layer markers only after a chunk
interval repeats, because one marker per layer is substantially more likely to move a
timing-sensitive bug. Recorder-enabled runs are diagnostics, never retained performance rows.

**Interpretation rules.** A retired marker proves all earlier same-stream work completed. A
submitted next-layer record proves only that the host reached that call. A pending marker does
not prove which preceding dispatch is stuck, because a layer contains many kernels, the marker
itself can perturb timing, and the next layer may already have submitted more work. The common
safe statement from three layer-granularity failures was: retirement stops after the host has
returned from a linear-attention layer and queued its completion marker while the host is inside
the following layer; it was not safe to say a linear-attention kernel is hung.

**Independent telemetry and hardware state.** Sample GPU activity, clock and socket power from
outside the workload. The canonical stall signature was approximately 100% reported activity,
2.9 GHz and only 41-59 W instead of the roughly 120 W working regime, with stable device memory,
no amdgpu/KFD fault, timeout or reset, and immediate return to idle on process termination. Pair
the recorder with an `amdgpu_fence_info` sampler and note that it is blind to KFD user queues;
where possible capture the active compute HQD (read/write pointers, error and dequeue state) and
the MES event log. One captured HQD showed the 1 MiB AQL queue active and non-empty with 32 unread
AQL packets after the gfx11 pointer shift, zero `CP_HQD_ERROR` and zero
`CP_HQD_DEQUEUE_REQUEST`; MES event-log bytes were identical in healthy-active, first-stall and
+30-second snapshots, then changed during teardown. One HQD sample does not prove temporal pointer
immobility, identify an unread packet or prove MES firmware faulty.

**Elimination matrix.** For each hypothesis or proposed workaround, record the probe, outcome and
evidence-bounded conclusion. Define "rejected" as "not a necessary trigger or sufficient
workaround under the tested protocol", not "the component can never affect incidence". Change one
mechanism at a time with matched controls; a passing first gate is not stability evidence.

## Why it fits the hardware and the model

Long-context hybrid MoE prefill submits a long sequence of linear-attention, sparse-attention,
selected-MoE and copy operations on a KFD user queue. On gfx1151 the hardware queue retirement
failure is intermittent and timing-sensitive, and the application cannot see inside the queue:
the host may be ahead of retirement while the driver reports no error. A low-perturbation
same-stream marker is the only application-level signal that distinguishes submitted work from
completed work, and the telemetry signature separates this stall from thermal throttling (stable
low power, high clock, no thermal line), ordinary scheduler timeout (24-30 minute runs with clean
journal) and host deadlock (host stacks and task states move with removed sync points).

## Results

The elimination matrix over the tested protocol rejected, among others: default four-queue policy
as sole cause (one queue affects risk but later one-queue gates failed); MES oversubscription timer
zero; multiple application streams/threads; `sched_policy=2` as a workaround (512 controls pass,
128K faults before prefill in the CPF/code-cache invalidation path); HIP 7.15 as the root cause
(both 7.13 and 7.15 reproduced); SDMA deadlock (`HSA_ENABLE_SDMA=0` still failed); scoped
stream-ordered metadata preparation; router geometry; repeated metadata H2D copies; compact-MoE
scalar D2H reads; layer-marker heartbeats; a fixed chunk or layer; prior graph decode; JIT
compiler/cache stall (prebuild plus cache-only guards reproduced with no compiler child); OOM
(stable 25.493 GiB tracked allocation, memory released on kill); thermal throttling; ordinary DRM
scheduler timeout; a Python thread deadlock; and rocprof inline tracing as a way to name the last
user dispatch (profiler signal stalled and traces did not finalize). The non-HWS boot result could
not answer the original HWS question because 128K never reached prefill.

Leading interpretation supported by elimination and symptom evidence, not root-cause proof:
gfx11 CP/MES/KFD queue-retirement failure. Missing proof remains: only one stalled HQD sample, no
decoded MES event buffer, no last-retired AQL packet or named user dispatch, no minimal standalone
reproducer, and the `sched_policy=2` A/B did not reach prefill.

Two qualified responses were measured while the stack bug stays open. Per-layer host-drain
containment cost -1.79%/-0.24%/-0.86% prefill at 512/4K/64K and completed 12/12 128K warmup+3
prefills with exact IDs, finite logits, normal telemetry, clean logs and full cleanup. Conservative
device-kernel isolation completed 12/12 no-drain 128K prefills at 306.825-307.683 tok/s with clean
logs and full cleanup, narrowing the first-failure-era suspects to exact GDN plus Q4 shared-X.

## Tradeoffs and pitfalls

- Instrumentation perturbs timing. A single completed instrumented run is not stability evidence;
  two independent layer-marker repeats stalled while the first completed.
- `amdgpu_fence_info` is blind to KFD user queues; an empty fence report does not mean the user
  queue is empty. Use HQD/MES state and queue traces where available.
- The MES event log may only change during teardown; unchanged bytes between healthy and stalled
  snapshots do not exonerate firmware.
- A host stack at a synchronous read or copy is where the host waits, not proof of the fault;
  removing sync points moves the host wait location.
- Profiler instrumentation can suppress a timing-sensitive failure or fail to finalize; treat a
  stalled profiler run as ambiguous, not as a last-kernel trace.
- Do not promote a containment path as a fix. Record its measured cost and keep the underlying
  stack bug open with a named reproducer and public issue.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine>), [Citation 2](<https://github.com/shisa-ai/hipEngine/blob/main/docs/reference/DEBUG-GFX1151-STALL.md>)
- [github.com/rocm/rocm/issues/6437](<https://github.com/ROCm/ROCm/issues/6437>)

## Related techniques

- [gfx1151 long-prefill no-progress hazard: queue policy, containment paths and row constraints](<../hardware-os/gfx1151-long-prefill-queue-stall-containment.md>)
- [Mechanical isolated-cache rocprof workflow with compiler-activity and cache-mutation guards](<./mechanical-isolated-cache-rocprof-workflow.md>)
- [Env-toggled per-phase engine profiler (events or graph-safe timestamps, zero cost when off)](<./env-toggled-per-phase-engine-profiler.md>)
- [Profile on the real box first: nsys for where, ncu for why, SASS for what](<./profile-on-real-hardware-first.md>)
- [Correctness soak tests to estimate official failure rate](<./correctness-soak-failure-rate.md>)
- [Strix Halo GPU memory capacity and bandwidth limits](<../hardware-os/gfx1151-unified-memory-gtt-setup-and-roof.md>)

<!-- END GENERATED REFERENCES -->
