---
id: gfx1151-long-prefill-queue-stall-containment
name: "gfx1151 long-prefill no-progress hazard: queue policy, containment paths and row constraints"
category: hardware-os
secondary_categories:
  - serving-system
  - methodology
summary: On Radeon 8060S (gfx1151), a single-process 128K prefill can stop retiring work at about
  100% activity, 2.9 GHz and 41-59 W with no driver timeout or reset. Queue count changes risk
  rather than eliminating it, so keep an explicit queue policy with process-level provenance, use
  the qualified per-layer host-drain or conservative kernel-isolation containment paths only as
  explicit slower options, and constrain published long-context rows while the stack bug is open.
hardware:
  - Radeon 8060S (gfx1151)
hardware_features:
  - KFD user compute queues and GPU_MAX_HW_QUEUES
  - HSA SDMA engine
  - same-stream fence markers and flight recorder
  - rocprofv3 kernel trace queue IDs
model_features:
  - 128K long-context hybrid MoE prefill
models:
  - Qwen3.6-35B-A3B (Q4_K_M)
bottleneck: other
related:
  - flight-recorder-intermittent-gpu-stall-localization
  - rocm-host-memory-reclaim-and-queue-pitfalls
  - gfx1151-unified-memory-gtt-setup-and-roof
  - mechanical-isolated-cache-rocprof-workflow
  - per-arch-native-build-targets
  - gfx1100-rocr-scratch-reserve-threshold
projects:
  - project: hipengine
    status: opt-in
    date: 2026-08-04
    result: "Open intermittent gfx1151 128K prefill stall reproduced with one queue, SDMA off and
      both HIP 7.13/7.15; qualified containment completed 12/12 128K prefills via per-layer
      host-drain (prefill delta -1.79%/-0.24%/-0.86% at 512/4K/64K) and 12/12 no-drain via conservative
      device-kernel isolation at 306.825-307.683 tok/s; published GGUF rows retained through 64K
      while repeated-128K default row remained blocked"
lineage:
  origin: "hipEngine gfx1151 long-prefill stall campaign (ROCm/ROCm#6437), documented in
    docs/reference/DEBUG-GFX1151-STALL.md, docs/reference/BENCHMARK-HARNESS-NOTES.md and
    docs/RDNA3-TUNING-GUIDE.md section 9.4"
  credit:
    - shisa-ai/hipEngine contributors
  confidence: medium
  source_urls:
    - https://github.com/shisa-ai/hipEngine
    - https://github.com/shisa-ai/hipEngine/blob/main/docs/reference/DEBUG-GFX1151-STALL.md
    - https://github.com/shisa-ai/hipEngine/blob/main/docs/reference/BENCHMARK-HARNESS-NOTES.md
    - https://github.com/ROCm/ROCm/issues/6437
---

## What it does

A long-context prefill on gfx1151 can enter a silent no-progress state: the process and machine
stay alive, the GPU reports approximately 100% activity at 2.9 GHz and only 41-59 W instead of the
roughly 120 W working regime, device memory stays allocated, no amdgpu/KFD fault, timeout or reset
is logged, and terminating the process returns the GPU to idle without a reset.

The hazard is open and intermittent on the stack. This entry records the queue-policy facts, the
two measured containment paths, the queue-observation pitfall and the resulting publication
constraints so an engine does not mistake a workaround for a fix or attribute a result across
queue policies.

## How it works

**Queue policy is a risk variable, not a cure.** ROCm's default exposes four hardware queues.
Lowering to one queue (`GPU_MAX_HW_QUEUES=1`) passed an initial matched gate at about 500 tok/s but
later one-queue gates stalled; SDMA disabled (`HSA_ENABLE_SDMA=0`) also failed on a fresh full gate.
hipEngine applies `GPU_MAX_HW_QUEUES=2` before `libamdhip64` loads for gfx1151. The 2026-07-26
exact shared/routed MoE gate superseded the one-queue short-context default: seven queue-matched
complete-state pairs won, repeated load/reset/close gates through 4K completed, and cached tracing
proved the secondary stream overlaps caller work. Neither the one-queue nor the two-queue policy is
a repeated-128K lifecycle guarantee: production, router-rollback and SDMA-disabled gates still
reproduced the low-power measured-pass-1 stall. Use `GPU_MAX_HW_QUEUES=1` for the prior single-queue
rollback and `=4` only for the ROCm-default scheduler diagnostic. Record the value in every
artifact's provenance, and never attribute a result across different queue policies without an
explicit process-level comparison. gfx1100 and mixed recognized architecture sets keep ROCm's
default.

**Observe the queues actually used.** `GPU_MAX_HW_QUEUES` is the maximum allocatable queue count,
not proof that a measured child used that many. A mechanical rocprof workflow with immutable cache
and no compiler activity extracted runtime `Queue_Id` from the kernel trace: both the queue2 and
unset direct single-stream children used one queue (`[1]`, count 1). That removes the observation
gap but does not justify changing the policy, because the stability and performance evidence is
about the complete workload, not the single child.

**Qualified containment paths.** Both are slower or more restrictive than the default and must be
selected explicitly, never silently:

- **Per-layer host drain** synchronizes between layers so the host does not run ahead of device
  retirement. At matched 512/4K/64K it cost 1.79%/0.24%/0.86% prefill (prefill deltas
  -1.79%/-0.24%/-0.86%); three independent 128K
  warmup+3 processes completed 12/12 prefills with exact IDs, finite logits, normal telemetry,
  clean AMDGPU/KFD logs and full cleanup.
- **Conservative device-kernel isolation** keeps the default submission shape but restricts the
  suspect kernel set. Exact 512 warmup+3 and 64K warmup+1 controls passed; three independent
  no-drain 128K warmup+3 processes completed 12/12 prefills at 306.825-307.683 tok/s with exact
  IDs/logits, clean logs and full cleanup. The later split gate completed `gdn_exact` 12/12,
  stalled `q4_shared_x`, and passed production-shaped `q4_baseline` 12/12 at 575.180-580.626 tok/s;
  the gfx1151 package automatic mode then fell back to `baseline`. Current source selects
  `GGUF_Q4_T16_SELECTED_PREFILL_AUTO_MODE = "tile64"` with `shared_x` blocked by the long-context
  gate (`hipengine/kernels/hip_gfx1151/policy_gguf.py`), so exact GDN was re-enabled while shared-X
  remained excluded.

**Publication constraints.** hipEngine retains GGUF rows through 64K; the default repeated-128K
row is blocked while the explicit layer-drain path is a qualified slower containment path. The
open hazard also constrains any proposal to add another low-level queue or transport path on this
architecture.

## Why it fits the hardware and the model

The failure appears during long-context hybrid MoE prefill, where a single process submits a long
sequence of linear-attention, sparse-attention, selected-MoE and copy dispatches. It moves between
chunks, layers, warmup/measured passes and fresh processes, survives user-space HIP stack, SDMA,
metadata, readback and marker changes, and has no ordinary DRM scheduler timeout or reset. Because
queue count affects incidence but no tested queue policy eliminates it, and because the only
reliable containment paths trade speed or kernel coverage for completion, the practical hardware
rule is to keep the default policy explicit and provenance-checked, constrain published long-context
claims, and use the containment path as an explicit operator choice.

## Results

- Reproduction: single-process Qwen3.6 35B-A3B Q4_K_M 128K bulk prefill, gfx1151, fresh first
  prefill or after identical completed prefills; 100% activity, 2.9 GHz, 41-59 W, stable device
  memory, no fault/timeout/reset, immediate idle on termination. Also reproduced with one queue,
  SDMA disabled, HIP 7.13 and HIP 7.15, older router/metadata policies, no repeated metadata H2D
  copies and no compact-MoE scalar D2H reads.
- One stalled HQD snapshot: 1 MiB AQL queue active and non-empty with 32 unread AQL packets,
  `CP_HQD_ERROR` and `CP_HQD_DEQUEUE_REQUEST` both zero; exposed MES event-log bytes identical in
  healthy-active and stalled snapshots, changing only during teardown.
- Per-layer host-drain containment: -1.79%/-0.24%/-0.86% prefill at 512/4K/64K, 12/12 128K
  prefills complete with exact IDs and finite logits.
- Conservative device-kernel isolation: 12/12 no-drain 128K prefills at 306.825-307.683 tok/s.
- Non-HWS `sched_policy=2` boot rejected as a workaround on this stack: 512 controls pass, but a
  matched 128K process faults before prefill in CPF/code-cache invalidation.
- Queue trace: queue2 and unset direct children both observed `Queue_Id` `[1]` / count 1 under the
  same immutable cache SHA; child correctness passed and no compiler activity occurred.

## Tradeoffs and pitfalls

- Do not present the two-queue policy as a fix for 128K. It won normal short/medium-context gates
  and was retained for those; the long-prefill hazard remains open.
- Do not present either containment path as a performance win; one costs prefill throughput and
  the other restricts kernel coverage, with `shared_x` still blocked by the long-context gate
  after the split gate.
- Queue policy must be set before the HIP runtime loads. A post-load change does not apply.
- A single passing queue gate is not stability evidence; the failure is intermittent and moves.
- Profiler instrumentation can suppress this timing-sensitive failure; a traced run that completes
  does not prove the untraced default is stable.
- Upstream references describe the gfx11 queue-retirement class as still under development; check
  the issue and firmware/stack versions before revisiting the hazard or removing containment.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine>), [Citation 2](<https://github.com/shisa-ai/hipEngine/blob/main/docs/reference/DEBUG-GFX1151-STALL.md>), [Citation 3](<https://github.com/shisa-ai/hipEngine/blob/main/docs/reference/BENCHMARK-HARNESS-NOTES.md>)
- [github.com/rocm/rocm/issues/6437](<https://github.com/ROCm/ROCm/issues/6437>)

## Related techniques

- [Same-stream fence-marker flight recorder and elimination matrix for intermittent GPU stalls](<../methodology/flight-recorder-intermittent-gpu-stall-localization.md>)
- [ROCm host-memory and queue pitfalls for offload engines on consumer Radeons](<./rocm-host-memory-reclaim-and-queue-pitfalls.md>)
- [Strix Halo GPU memory capacity and bandwidth limits](<./gfx1151-unified-memory-gtt-setup-and-roof.md>)
- [Mechanical isolated-cache rocprof workflow with compiler-activity and cache-mutation guards](<../methodology/mechanical-isolated-cache-rocprof-workflow.md>)
- [Per-architecture native build targets with compatibility keys](<./per-arch-native-build-targets.md>)
- [Lower HSA_SCRATCH_SINGLE_LIMIT on homogeneous gfx1100 to release ROCr's per-process scratch reserve](<./gfx1100-rocr-scratch-reserve-threshold.md>)

<!-- END GENERATED REFERENCES -->
