---
id: pm4-tape-register-state-elision
name: PM4 tape register-state elision
category: launch-fusion
secondary_categories:
  - low-level-gpu
summary: While encoding a retained PM4 indirect buffer, track each compute SH register's value within the tape and emit only the first write or a byte-identical value change, removing repeated program/resource/LDS state writes between consecutive dispatches; on gfx1100 the 626-node stateful tape fell from 25,707 to 18,100 dwords (-29.6%) and replay improved 10.045 to 9.989 ms/token (-0.55%, 5/5 paired wins) with exact state and logits.
hardware:
  - AMD Radeon Pro W7900 (gfx1100, 48 GB)
  - AMD Radeon RX 7900 XTX (gfx1100, 24 GB)
hardware_features:
  - gfx1100 PM4 SET_SH_REG packet stream
  - retained PM4 indirect buffer replayed through a vendor-AQL packet
model_features:
  - long quantized decode graphs with repeated kernel templates
  - hundreds of graph nodes sharing program/resource state
models:
  - Qwen3.6-35B-A3B UD-Q4_K_M
bottleneck: latency/launch
related:
  - retained-pm4-graph-submission
  - pm4-local-cache-acquire-scope
  - pm4-capture-metadata-kernarg-slab
  - cuda-graph-per-decode-step-shape
projects:
  - project: hipengine
    status: default
    date: 2026-08-08
    result: "626-node gfx1100 p512/d3 gate exact; tape 25,707 -> 18,100 dwords (-29.59%); p512/d128 replay 10.044991 -> 9.989421 ms/token (-0.553%, 5/5 paired wins; -0.611% paired median), identical tokens, recurrent/KV state and logits, zero fallback"
lineage:
  origin: Implemented in hipEngine's native gfx1100 PM4 encoder as the stateful half of the canonical explicit-PM4 path; the correctness-first encoder still emits all required state and serves as the packet golden oracle.
  credit:
    - shisa-ai/hipEngine contributors
  confidence: high
  source_urls:
    - https://github.com/shisa-ai/hipEngine
    - https://github.com/shisa-ai/hipEngine/blob/main/docs/reference/PM4.md
---

## What it does

A retained PM4 tape for a decode graph writes the same compute state for every dispatch: program address, resource registers, temporary-ring size, workgroup dimensions, resource limits and user SGPRs. Consecutive kernels often share most of those values, especially repeated layer templates and same-shape GEMVs. A stateful encoder keeps a small shadow of the SH registers written so far in the tape and elides any later write whose value is byte-identical to the current one. The first value for every register is always emitted; only redundant writes are removed.

On the measured 626-node gfx1100 Qwen3.6 graph, this reduced the tape from 25,707 to 18,100 dwords (-29.6%) and improved synchronized replay from 10.045 to 9.989 ms/token (-0.553%, winning 5/5 paired comparisons), while tokens, recurrent/KV state and final logits stayed exact.

## How it works

- The encoder has two modes over the same packet vocabulary: a conservative correctness-first mode that emits all required state, and a stateful mode that maintains a shadow map from register address to last emitted dword value.
- For each `PACKET3_SET_SH_REG` write, the stateful encoder compares the new dword(s) with the shadow. If the register has not been written in this tape, or any byte differs, it emits the write and updates the shadow; otherwise it drops the write.
- Kernargs and user SGPRs that change per node are not elided unless the actual dwords match. The technique removes repeated *state* writes, not changing arguments.
- The conservative and stateful encoders share packet goldens. Stateful elision is only promoted after the full native-parity gate: exact tokens, recurrent/KV state and final logits against the same graph's HIP execution, followed by the complete server and lifecycle matrix.

## Why it fits the hardware and the model

At hundreds of graph nodes per decode step, the indirect buffer is itself fetched and decoded by the command processor. Removing about 30% of its dwords reduces command-processor traffic without touching kernel math or launch geometry. The benefit is modest per token (about 0.55% on this graph) because the tape is already a single submission, but it is exact and stacks with the larger retained-submission win.

The technique is architecture-keyed: the gfx1100 SH register map and packet encoding are specific to that generation. A new architecture needs its own encoder, packet goldens and GPU parity gate; the fact that gfx1151 also uses a gfx11-family register layout does not authorize reusing gfx1100 admission.

## Results

| Measurement (W7900 / gfx1100, Qwen3.6-35B-A3B UD-Q4_K_M) | Conservative PM4 | Stateful PM4 | Change |
| --- | ---: | ---: | --- |
| 626-node p512/d3 gate tape | 25,707 dwords | 18,100 dwords | -29.59% |
| Tracked-clean p512/d128 synchronized replay | 10.044991 ms/token | 9.989421 ms/token | -0.553% (5/5 paired) |
| Paired median | — | — | -0.611% |
| Correctness | exact | exact tokens, recurrent/KV state, logits | pass |

## Tradeoffs and pitfalls

- **Only byte-identical writes are safe.** Partial-register writes, read-modify-write state, or state whose lifetime crosses a queue submission boundary must not be shadowed across that boundary. The shadow is scoped to one tape.
- **Do not confuse with dependency-scope changes.** Register elision changes only packet encoding. Removing or narrowing memory-ordering packets is a separate correctness-sensitive change; see [pm4-local-cache-acquire-scope](<./pm4-local-cache-acquire-scope.md>).
- **Small standalone gain.** Stateful elision alone is worth about half a percent on the measured graph. Its value is as part of the retained-PM4 path; it is not a reason to adopt PM4 for short replay windows.
- **Always compare against the conservative tape on the GPU.** Packet goldens catch encoding mistakes, but only the native-parity run proves the hardware state is identical across graph generations.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine>), [Citation 2](<https://github.com/shisa-ai/hipEngine/blob/main/docs/reference/PM4.md>)

## Related techniques

- [Retained PM4 indirect-buffer submission for captured HIP decode graphs](<./retained-pm4-graph-submission.md>)
- [Scoped local-cache acquire in retained PM4 dependency barriers](<./pm4-local-cache-acquire-scope.md>)
- [Caching graph inspection metadata, kernargs and DSO identity for PM4 capture](<./pm4-capture-metadata-kernarg-slab.md>)
- [CUDA/HIP graph capture of the whole decode step, one graph per step shape](<./cuda-graph-per-decode-step-shape.md>)

<!-- END GENERATED REFERENCES -->
