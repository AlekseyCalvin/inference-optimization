---
id: environment-anchored-gpu-telemetry
name: GPU telemetry from the active ROCm installation
category: hardware-os
secondary_categories:
  - methodology
  - serving-system
summary: Benchmark provenance is only as good as the GPU telemetry tool that produced it.
  Resolve amd-smi/rocm-smi from the active ROCm root (declared ROCM_PATH/ROCM_HOME, else the
  running interpreter's rocm_sdk path --root), normalize both tools to one shape, and refuse
  rather than borrowing a binary from another stack on PATH.
hardware:
  - AMD ROCm 10.1.0 host (gfx11)
hardware_features:
  - ROCm 10.1.0 toolchain with amd-smi
  - ROCm 10.0.0 / 7.x prefixes with rocm-smi
  - ROCM_PATH / ROCM_HOME environment selection
model_features: []
models: []
bottleneck: other
related:
  - public-route-benchmark-provenance-and-baseline-scoping
  - mechanical-isolated-cache-rocprof-workflow
  - defer-route-provenance-outside-replay
  - vram-budget-planning-and-fit-checks
projects:
  - project: hipengine
    status: default
    date: 2026-10-19
    result: "On ROCm 10.1.0 all four probes used the active installation’s amd-smi. An empty
      ROCM_PATH directory raised GpuToolUnavailable even with a working system binary on PATH. Both
      tools reported 536870912 bytes of VRAM."
lineage:
  origin: "Built in hipEngine after ROCm 10.1.0 dropped rocm-smi from the standard build and scripts could silently borrow a different ROCm stack's binary from PATH."
  credit:
    - shisa-ai/hipEngine contributors
  confidence: high
  source_urls:
    - https://github.com/shisa-ai/hipEngine
    - https://github.com/shisa-ai/hipEngine/blob/main/scripts/gpu_smi.py
    - https://github.com/shisa-ai/hipEngine/blob/main/docs/reference/THEROCK.md
    - https://github.com/shisa-ai/hipEngine/blob/main/tests/test_unit_gpu_smi.py
---

## What it does

GPU telemetry tools record the hardware identity, VRAM, clocks, power and temperature attached to
a benchmark artifact. When a tool is resolved by bare `PATH`, a script running under one ROCm
installation can silently execute a binary from another installation. The artifact then records
tool identity from a different software stack, and the measurement provenance is wrong even if
the command succeeds. This technique resolves telemetry only from the active ROCm root and
refuses rather than falling back to an unrelated binary.

## How it works

- **Find the active ROCm root.** Prefer an explicitly declared `ROCM_PATH` or `ROCM_HOME`; if
  neither is set, ask the running interpreter's ROCm SDK (`python -m rocm_sdk path --root`) for
  its root. Do not search `/opt/rocm` or `PATH` as an implicit fallback.
- **Prefer amd-smi, fall back to rocm-smi.** ROCm 10.1.0 removed `rocm-smi` from the standard
  build; newer stacks ship `amd-smi`. Resolve `amd-smi` from the active root first, then
  `rocm-smi` for older stacks that still have it.
- **Refuse a PATH-only binary.** If the active root lacks both tools, raise a named
  `GpuToolUnavailable` error listing the searched active-root paths. A working system binary on
  `PATH` is not a valid substitute.
- **Normalize both tools to one shape.** Provide common accessors for device identity, product
  name, memory usage, clocks, power and temperature so callers and artifact schemas do not care
  which CLI ran. Validate recorded commands against the tool named in the capture record.
- **Keep schema compatibility explicit.** Preserve historical artifact keys where renaming would
  make old payloads structurally incompatible; add the resolved tool identity alongside them.

## Why it fits the hardware and the model

ROCm 10.1.0 removed ROCm SMI from the standard build while many hosts still had a system ROCm
7.2.3 install on `PATH`. A script that called `rocm-smi` directly would either fail or succeed
with the wrong stack's binary, producing misleading provenance. The same risk applies to any
host with multiple ROCm prefixes or a conda/system mix, and to any benchmark that records GPU
telemetry as part of its evidence.

## Results

| Check | Result |
| --- | --- |
| ROCm 10.1.0 prefix, `benchmarks/micro/collect_env.py` | all four telemetry probes resolved to `<prefix>/_rocm_sdk_devel/bin/amd-smi`, not `/opt/rocm` |
| Empty `ROCM_PATH` + working `/opt/rocm/bin` on `PATH` | raised `GpuToolUnavailable` naming `<root>/bin/amd-smi` and `<root>/bin/rocm-smi` instead of using the system binary |
| Cross-tool memory agreement | `memory_usage()` returned `vram_total_bytes = 536870912` from amd-smi, byte-identical to rocm-smi `--showmeminfo vram --json` from a preserved 10.0.0 prefix |
| Migration and tests | 18 scripts migrated; `test_unit_gpu_smi.py` 17 cases and `test_unit_batch_artifact_schema_telemetry.py` 5 cases passed; targeted suite 288 checks |
| Schema compatibility | 7,156 benchmark payloads compared before/after: 0 outcome differences |

## Tradeoffs and pitfalls

- **An explicit override is still a provenance choice.** `ROCM_PATH`/`ROCM_HOME` selects the
  active root; record which root was used and the resolved binary path in the artifact.
- **Tool capabilities differ.** `amd-smi process` covers process and per-process memory but not
  GPU utilization; use a separate metrics accessor when utilization is required rather than
  assuming exact CLI parity.
- **Do not silently fall back to PATH.** The failure mode is a successful run with wrong
  provenance; a hard refusal is preferable to a plausible artifact.
- **Keep old artifacts readable.** Historical schema keys may name `rocm_smi`; retain backward
  compatibility while recording the new tool identity.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine>), [Citation 2](<https://github.com/shisa-ai/hipEngine/blob/main/scripts/gpu_smi.py>), [Citation 3](<https://github.com/shisa-ai/hipEngine/blob/main/docs/reference/THEROCK.md>), [Citation 4](<https://github.com/shisa-ai/hipEngine/blob/main/tests/test_unit_gpu_smi.py>)

## Related techniques

- [Benchmark through the public route, record resolved provenance, and scope historical baselines](<../methodology/public-route-benchmark-provenance-and-baseline-scoping.md>)
- [Mechanical isolated-cache rocprof workflow with compiler-activity and cache-mutation guards](<../methodology/mechanical-isolated-cache-rocprof-workflow.md>)
- [Deferring route provenance and proof serialization outside replay](<../serving-system/defer-route-provenance-outside-replay.md>)
- [VRAM budget planning: runtime reserve, full-context KV room, ballast tests and fit checks](<../offload-memory/vram-budget-planning-and-fit-checks.md>)

<!-- END GENERATED REFERENCES -->
