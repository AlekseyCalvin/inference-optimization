---
id: stable-slots-dense-execution-rows
name: Stable scheduler slots with dense execution rows in certified physical buckets
category: serving-system
secondary_categories:
  - prefill-batching
  - kv-cache
summary: Keep each admitted request's slot, state and KV pages stable while mapping only the ephemeral model rows densely into the smallest certified physical-width bucket, gathering sparse active slots into dense rows and scattering results back by request ID; this removes fixed-c8 masking at occupancy 1/2 and fixes C>8 tail waste (for example c9 as c8+c1 instead of c8+masked-c8), while occupancy 3 still runs a masked c4 and 5-7 still run a masked c8.
hardware:
  - AMD Radeon Pro W7900 (gfx1100, 48 GB)
  - Radeon 8060S / Strix Halo (gfx1151)
hardware_features:
  - HIP graphs and physical width buckets c1/c2/c4/c8
  - stable device pointer tables and resident metadata slabs
model_features:
  - hybrid GDN + full-attention resident state
  - GGUF quantized decode kernels
models:
  - Qwen3.6-35B-A3B UD-Q4_K_M
  - Qwen3.8-27B Q4_K_M
bottleneck: compute
related:
  - sole-engine-service-independent-children
  - measured-width-cost-maps-and-ceiling-composition
  - paged-kv-16-token-blocks-refcounted
  - slot-slab-batched-decode
  - merged-decode-left-padded-kv
  - graph-capturable-device-side-params
projects:
  - project: hipengine
    status: default
    date: 2026-07-19
    result: "gfx1151 Qwen3.6-35B-A3B UD-Q4_K_M p512/d128: occupancy-1 complete SSE 15.798 -> 43.033 tok/s (+172.40%, 2.72x); c9 57.691 -> 77.302 tok/s (+33.99%) by using c8+c1 instead of c8+masked-c8; c1 scheduler ITL 19.759 ms vs same-process synchronized eager direct c1 18.894 ms (95.625%); all 189/189 prompt/output IDs exact"
  - project: hipengine
    status: default
    date: 2026-08-18
    result: "integration row: W7900 global-native c2/c4/c8/c17/c32 exact; native physical-c8 44.031 versus serial 27.634 tok/s (+59.27%); c17 refill admits before first completion"
lineage:
  origin: Implemented as hipEngine's occupancy-adaptive execution-row policy and later integrated with the Generation-2 global pool and token-budget planner; the scheduler keeps stable slots while the execution planner selects dense rows over certified widths.
  credit:
    - shisa-ai/hipEngine contributors
  confidence: high
  source_urls:
    - https://github.com/shisa-ai/hipEngine
    - https://github.com/shisa-ai/hipEngine/blob/main/docs/reference/CONCURRENCY2.md
---

## What it does

A resident model may have any number of active requests, but its fast kernels are certified only for a small set of physical widths (for example c1/c2/c4/c8). At occupancy 1 a masked c8 is far slower than a true c1, and C>8 remainders can be composed from certified widths instead of padding another masked c8. The policy still uses a masked c4 for occupancy 3 and a masked c8 for 5-7; it does not eliminate masking at those widths. Stable-slot dense compaction separates three identities: request ID, stable resident slot, and ephemeral execution row. Active slots are gathered into dense rows in the smallest truthful certified bucket, results scatter back by slot/request map, and the resident slot's model state and KV pages never move.

## How it works

- **Stable slot.** Each admitted child owns a resident slot with fixed model state, metadata and KV page table. Slot assignment is stable across prefill/decode/verify transitions; moving slots is a separate commit-barrier compaction plan.
- **Execution gather/scatter.** Before a physical decode group, the planner sorts or lists active scheduler slots, maps them densely into the chosen bucket's rows, records the original slot indices, and gathers the corresponding state/metadata into dense execution rows. Results are scattered back to the owning slots by request ID.
- **Truthful width selection.** Occupancy 1 executes exact c1, 2 executes c2, 3-4 execute c4, 5-8 execute c8; c>8 composes certified widths (for example c9 as c8+c1 rather than c8+masked-c8, c13 as c8+masked-c8(5) or another measured composition). The planner never claims a masked bucket is a native wider execution.
- **No state/KV movement.** Gather/scatter is limited to ephemeral execution rows and metadata. KV pages remain addressed through the same stable slot tables; graph captures bind stable slabs and per-step page IDs rather than request-private allocation addresses.
- **Honest accounting.** A true c1 step increments native c1 decode steps and emits a c1 manifest; serial fallback, masked or exact registered routes and dense compaction are labeled separately.

## Why it fits the hardware and the model

Weight-read-bound decode kernels want dense rows up to the point where compute or occupancy saturates, while hybrid recurrent state and paged KV are expensive to move. Keeping slots stable and compacting only execution rows gets the arithmetic efficiency of dense widths without copying state or rebinding KV. It also makes arbitrary logical concurrency smooth on a small physical width set, including sparse slot patterns such as `(0,2,7)` becoming dense physical c4.

## Results

| Case | Before / naive route | Stable-slot dense rows |
| --- | ---: | ---: |
| gfx1151 occupancy-1 complete SSE, p512/d128 | 15.798 tok/s | 43.033 tok/s (+172.40%, 2.72x) |
| gfx1151 logical c9 | 57.691 tok/s (c8+masked-c8) | 77.302 tok/s (c8+c1, +33.99%) |
| gfx1151 c1 scheduler ITL | same-process synchronized eager direct c1 18.894 ms | 19.759 ms (95.625%) |
| W7900 c8 native vs serial | 27.634 tok/s serial | 44.031 tok/s native (+59.27%) |
| W7900 c17 live refill | waits for completion | admits before first completion |

The occupancy-adaptive packet preserved all 189/189 prompt IDs, output IDs, usage and finish metadata, and the live C8->C13 trace preserved 1,664/1,664 IDs at 71.891 tok/s with full ownership drain. C1 graph capture crossed its 128-transition threshold, captured once, replayed 129/129, and retained 95.7% of its same-process eager c1 reference.

## Tradeoffs and pitfalls

- **Compaction is of execution rows, not ownership.** Do not move resident slots or KV pages merely to change physical width; if slot compaction is needed it is a commit-barrier operation with explicit move plans.
- **Masks must be honest.** A masked c4 is a real c4 execution with some inactive rows; it must not be counted as native c2 or c3.
- **Graph ownership follows the physical route.** A graph captured for one width/group cannot be reused for a different group or a multi-group round sharing a workspace; close or bind the correct graph generation before replay.
- **C1 is a separate route.** A masked c8 cannot replace a true c1 at occupancy one; keep an independently measured c1 graph/eager route and graph break-even threshold.
- **Sparse masks still cost.** For a fixed width set, c9 as c8+c1 beats c8+masked-c8; use measured complete-group costs to choose the decomposition rather than a row-count heuristic.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine>), [Citation 2](<https://github.com/shisa-ai/hipEngine/blob/main/docs/reference/CONCURRENCY2.md>)

## Related techniques

- [One model-owning engine service with independent child completion](<./sole-engine-service-independent-children.md>)
- [Measured width cost maps and ceiling composition for arbitrary logical concurrency](<./measured-width-cost-maps-and-ceiling-composition.md>)
- [Paged KV in immutable 16-token pages with a device page table and refcounted shared blocks](<../kv-cache/paged-kv-16-token-blocks-refcounted.md>)
- [Slot-slab batched decode through the prompt path's many-token kernels](<../prefill-batching/slot-slab-batched-decode.md>)
- [Merge varied-length prefills into one decode batch with left-padded KV](<../prefill-batching/merged-decode-left-padded-kv.md>)
- [Graph-capturable kernels: device-side params, fixed grids, no host sync](<../launch-fusion/graph-capturable-device-side-params.md>)

<!-- END GENERATED REFERENCES -->
