---
id: pm4-local-cache-acquire-scope
name: Scoped local-cache acquire in retained PM4 dependency barriers
category: launch-fusion
secondary_categories:
  - low-level-gpu
  - methodology
summary: In a retained PM4 tape, keep the compute-idle event and ACQUIRE_MEM at every producer-consumer edge, but after the completion barrier narrow the acquire from global writeback/invalidate to local GLK/GLV/GL1 invalidation; on gfx1100 this is bit-exact and improves replay 0.88% (5/5 paired wins), while removing the acquire entirely is rejected because recurrent/KV state and logits diverge after three steps.
hardware:
  - AMD Radeon Pro W7900 (gfx1100, 48 GB)
  - AMD Radeon RX 7900 XTX (gfx1100, 24 GB)
hardware_features:
  - gfx1100 ACQUIRE_MEM / GCR control
  - PM4 EVENT_WRITE CS_PARTIAL_FLUSH
  - GLK/GLV/GL1/GL2 cache hierarchy
model_features:
  - decode graphs with recurrent GDN and paged KV state
  - repeated multi-step replay where stale cache lines change results
models:
  - Qwen3.6-35B-A3B UD-Q4_K_M
bottleneck: latency/launch
related:
  - retained-pm4-graph-submission
  - pm4-tape-register-state-elision
  - pm4-capture-metadata-kernarg-slab
  - amd-xcd-l2-coherence-and-fence-cost
projects:
  - project: hipengine
    status: default
    date: 2026-08-08
    result: "W7900 gfx1100 626-node p512/d3 gate exact; p512/d128 replay 10.022598 -> 9.936004 ms/token (-0.864%, 5/5 paired wins), 99.775 -> 100.644 tok/s (1.0087x), identical tokens, recurrent/KV state and all logits"
  - project: hipengine
    status: rejected
    date: 2026-08-08
    result: "wait-only experiment removed ACQUIRE_MEM after the compute-idle EVENT_WRITE: tape 18,079 -> 13,079 dwords (-27.66%) and diagnostic replay -1.39%, but recurrent/KV state and final logits diverged after three steps despite matching token IDs; flag and implementation removed"
lineage:
  origin: Measured in hipEngine's native gfx1100 PM4 encoder after the conservative global acquire path was exact; the local-scope form is retained as the canonical explicit-PM4 dependency barrier while the wait-only form is documented as a correctness rejection.
  credit:
    - shisa-ai/hipEngine contributors
    - AMD GCR cache-control definitions
  confidence: high
  source_urls:
    - https://github.com/shisa-ai/hipEngine
    - https://github.com/shisa-ai/hipEngine/blob/main/docs/reference/PM4.md
---

## What it does

The first retained-PM4 encoder is deliberately conservative: between producer and consumer it waits for compute idle and then performs a full same-agent global acquire/writeback/invalidate before the next dispatch. That is correct but over-scoped. On gfx1100 the compute-idle completion barrier already makes producer writes visible in coherent GL2, while consumers can still hold stale scalar, vector or GL1 lines. Keeping both the event and `ACQUIRE_MEM`, but changing the GCR control from the global `GLK_INV|GLV_INV|GL1_INV|GL2_INV|GL2_WB` set (`0xc380`) to the local `GLK_INV|GLV_INV|GL1_INV` subset (`0x0380`), is bit-exact and reduces replay time by about 0.88%.

The important negative control is stronger: deleting `ACQUIRE_MEM` while keeping only the compute-idle event removes another 27.7% of tape dwords and looks faster in a short diagnostic, but corrupts recurrent/KV state and final logits after three steps even when token IDs happen to match.

## How it works

1. For every producer-consumer edge, emit `EVENT_WRITE` with `CS_PARTIAL_FLUSH` and wait for compute idle.
2. Keep `PACKET3_ACQUIRE_MEM`, but set the GCR control to invalidate local caches only (scalar/vector/GL1) after the completion barrier.
3. Do not remove the acquire, and do not treat matching token IDs as correctness. Compare tokens, recurrent state, KV bytes and final logits against native HIP graph execution across multiple steps and a natural-prompt suite.
4. Re-run the full promotion matrix (natural categories/heldouts, 4K context, cancellation paths, queue/context teardown, memory recovery) before retaining the narrower scope.

## Why it fits the hardware and the model

On RDNA3, the global GCR operation is more expensive than the local invalidation, and a decode graph has hundreds of dependency edges per token. The completion barrier is already required for ordering; narrowing the acquire removes unnecessary global writeback/invalidate work at every edge while preserving the visibility contract for the measured graph. The technique is specific to this architecture and to the proven completion-barrier semantics: it is not a general license to weaken memory ordering on another GPU or a different dependency pattern.

## Results

| Experiment (W7900 / gfx1100, Qwen3.6-35B-A3B UD-Q4_K_M) | Tape dwords | Replay | Correctness |
| --- | ---: | ---: | --- |
| Conservative stateful global acquire (`0xc380`) | 18,079 | 10.022598 ms/token | exact |
| Local-scope acquire (`0x0380`) | 18,079 | 9.936004 ms/token (-0.864%, 5/5 paired) | exact tokens/state/logits |
| Wait-only, acquire removed | 13,079 | 9.809 ms/token diagnostic (-1.39%) | rejected: state/logits diverge after 3 steps |

The local-scope form was also 7.104% faster than HIP graph replay on the same loaded session, and its cold capture-inclusive p512/d128 time was within 0.023% of HIP graph (about 0.33 ms) after setup optimization.

## Tradeoffs and pitfalls

- **Token equality is not state equality.** The wait-only arm matched tokens initially but failed recurrent/KV state and final logits after three steps. Any dependency-scope change must compare full state and logits over multiple steps.
- **Keep the compute-idle event.** The local acquire is only safe in combination with the completion barrier that makes producer writes visible in coherent GL2.
- **Architecture-keyed.** gfx1100 cache-control bits and ordering semantics do not transfer automatically to gfx1151 or another ROCm generation; each architecture needs its own packet goldens and parity gate.
- **Conservative mode remains useful.** The global/acquire-all encoder stays as a benchmark diagnostic and oracle when investigating a suspected ordering defect.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine>), [Citation 2](<https://github.com/shisa-ai/hipEngine/blob/main/docs/reference/PM4.md>)

## Related techniques

- [Retained PM4 indirect-buffer submission for captured HIP decode graphs](<./retained-pm4-graph-submission.md>)
- [PM4 tape register-state elision](<./pm4-tape-register-state-elision.md>)
- [Caching graph inspection metadata, kernargs and DSO identity for PM4 capture](<./pm4-capture-metadata-kernarg-slab.md>)
- [MI300-class XCD L2 non-coherence and agent-scope fence cost](<../low-level-gpu/amd-xcd-l2-coherence-and-fence-cost.md>)

<!-- END GENERATED REFERENCES -->
