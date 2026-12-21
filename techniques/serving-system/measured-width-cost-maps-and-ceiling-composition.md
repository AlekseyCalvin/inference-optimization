---
id: measured-width-cost-maps-and-ceiling-composition
name: Measured width cost maps and ceiling composition for arbitrary logical concurrency
category: serving-system
secondary_categories:
  - methodology
  - prefill-batching
summary: Certify a small set of physical widths and price complete model-step groups, not single kernels; for arbitrary logical concurrency default to deterministic ceiling composition over certified widths (with exact fallbacks), keep an artifact-backed exact-dense DP decomposition explicit until an actual-server gate passes, and rebuild group maps per backend, execution mode and artifact; a primitive-record schema exists but has no selector yet.
hardware:
  - AMD Radeon Pro W7900 (gfx1100, 48 GB)
  - Radeon 8060S / Strix Halo (gfx1151)
hardware_features:
  - HIP graphs and eager execution modes
  - physical width buckets c1-c8
  - stable global KV page tables
model_features:
  - mixed-quant GGUF projections across FFN, GDN and attention
  - hybrid GDN + full-attention models
models:
  - Qwen3.6-35B-A3B UD-Q4_K_M
  - Qwen3.8-27B Q4_K_M
  - Qwen3.8-27B Q4_K_S
bottleneck: compute
related:
  - stable-slots-dense-execution-rows
  - sole-engine-service-independent-children
  - token-count-kernel-dispatch
  - verify-block-length-at-tile-stairs
  - per-expert-token-tile-selection
  - hardware-fixed-cost-constant-tables
  - dead-end-map-of-killed-levers
projects:
  - project: hipengine
    status: default
    date: 2026-08-20
    result: "W7900 Qwen3.8-27B Q4_K_M clean graph c1-c8 direct curve after Q5T16 and planar-Q6T16 rows5-8 promotions: 30.30/53.79/75.47/93.49/105.67/115.30/122.36/127.32 tok/s; native c8 127.32 beats two-c4 chunked c8 91.13 by 39.7%; ceiling composition is production default, D2 explicit-config"
  - project: hipengine
    status: rejected
    date: 2026-08-23
    result: "gfx1151 c17 D2 attempted from captured-replay direct-width costs predicted 8+5+4 (336.40 ms) over ceiling 8+8+1 (351.72 ms), but canonical d8 serving is eager; actual production owner regressed 406.50 -> 409.39 ms and streaming/E2E regressed, so the packet was rejected"
lineage:
  origin: Developed in hipEngine's width-adaptive dispatch policy; it combines a primitive-cost record schema (unconsumed today), measured complete-group cost maps, a certified physical width ladder, a fail-closed ceiling planner and an optional artifact-backed exact-dense dynamic-programming resolver.
  credit:
    - shisa-ai/hipEngine contributors
  confidence: high
  source_urls:
    - https://github.com/shisa-ai/hipEngine
    - https://github.com/shisa-ai/hipEngine/blob/main/docs/reference/CONCURRENCY2.md
---

## What it does

A model with mixed quant/layout families does not have one optimal physical batch width, and a single kernel probe does not price a serving step. The design has two layers: a **D1 primitive-cost schema** (`PrimitiveCostRecord`, stored in `CostTable.primitive_records` but currently with no selector or consumer) that records a four-axis `(backend, layer, quant, variant)` value plus latency, workspace, strict fallback and correctness hash for one operation and shape; and a **D2 complete-group map** pricing an exact dense physical group after all primitive choices, attention, recurrent state, norms, LM head and graph/eager overhead. The scheduler uses the group map to compose arbitrary logical concurrency from certified physical widths.

The production default is deliberately conservative: deterministic **ceiling composition** over the certified width set plus exact registered fallbacks. A measured cost-aware DP resolver is available behind explicit configuration, identity-bound and fail-closed, until it passes an actual-server matrix with route telemetry, goodput, TTFT/ITL, refill/cancel, memory and drain.

## How it works

1. **Certify widths, not a heuristic ladder.** Every advertised width must be a registered native or honestly masked route with strict fallback and correctness/lifecycle coverage. A sparse width set must reject unsupported interior widths rather than silently accepting them.
2. **D1 is a schema, not yet a selector.** `CostTableExpectation` carries hardware identity, artifact/layout fingerprint and execution profile; `PrimitiveCostRecord` carries a four-axis registry value plus latency/workspace/strict fallback/correctness hash, and `CostTable.primitive_records` stores records without any code selecting or consuming them. Describe D1 as a proposed schema rather than a working measured map.
3. **D2 prices exact dense complete groups.** A certified group record includes the complete model-step route and its wall time, not a sum of one-layer probes. `CostTable.__post_init__` currently rejects any record where `active_rows != physical_width` or `mask_class != DENSE_MASK_CLASS`; `d2_partition` optimizes a serial sequence of exact dense physical widths minimizing measured model-step wall under optional `max_workspace_bytes` and `max_group_model_step_ms` caps. Masked groups, variant manifests and per-request SLO/ITL/fairness constraints are not implemented. Serial groups sum measured full-group costs; overlapped groups require a separately measured model.
4. **Execution mode is part of the key.** Captured-replay costs cannot price short eager serving even when host, model and physical widths match. Cost maps record replay count/window and mode; a map measured in replay is invalid for eager.
5. **Ceiling fallback is deterministic.** Without an accepted D2 map, `plan_physical_batch_groups` chunks by the largest certified width and rounds the remainder to a registered width (for example c13 -> c8+c5, sparse sets retain honest masked semantics). Missing, dirty, failed, mismatched, incomplete or non-finite evidence fails closed to the registered strict route.
6. **Artifact evidence is compact.** The retained cost map lives under benchmark artifacts, is keyed to clean source/device/backend/artifact/profile/route hashes, and records measured complete-group wall; bulky raw autotune logs are not the artifact.

## Why it fits the hardware and the model

On W7900 Qwen3.8, the direct c1-c8 curve is not a simple linear curve: mixed Q4/Q5/Q6 projection layouts produced large c5/c7 cliffs until the Q5 and planar-Q6 rowtiles covered rows 5-8. After those promotions, native c8 reached 127.32 tok/s and beat honest two-c4 chunked c8 (91.13 tok/s) by 39.7%. Before the promotion, the same kind of complete-group measurement showed native c8 at 114.72 ms versus 88.74 ms for two c4 groups, reversing the decision. That is why the group map, not a single primitive speedup, selects the scheduler route.

The gfx1151 D2 rejection adds the execution-mode lesson: captured-replay direct-width costs predicted c17 as 8+5+4 (336.40 ms) over ceiling 8+8+1 (351.72 ms), but canonical d8 serving ran eagerly. The real eager owner regressed from 406.50 to 409.39 ms and streaming/E2E also regressed. A replay cost map had been used to rank an eager route. The artifact's model is Qwen3.8-27B Q4_K_S.

## Results

- W7900 / gfx1100 Qwen3.8-27B Q4_K_M clean graph p128/d8 direct c1-c8: **30.30 / 53.79 / 75.47 / 93.49 / 105.67 / 115.30 / 122.36 / 127.32 tok/s**. The Q5/Q6 rowtile promotions raised c5/c6/c7/c8 by about 57%/56%/93%/82% and made native c8 beat two-c4 chunked c8 by 39.7%.
- The strict W7900 Qwen3.8 D2 map recovered c9=5+4, c10=6+4, c11=6+5, c12=6+6, c13=7+6, c14=7+7 and c16=8+8, beating ceiling by up to 5.4 ms/step among the listed c9-c16 compositions on the direct diagnostic (c9 5.384 ms, c10 5.047 ms, c11-c14 within noise; the full c1-c32 diagnostic also shows ~7.8 ms at estimated c25/c26 and ~6.3 ms wall at c26). It remained explicit-config pending actual-server evidence.
- gfx1151 physical c1-c8 and c13 hole/refill/compaction lifecycle passed, but the replay-priced c17 D2 attempt was rejected and eager cost maps remain required for the canonical serving policy.
- Dense c1-c8 direct widths passed numerical/lifecycle gates on W7900; the production default is ceiling composition over that certified set.

## Tradeoffs and pitfalls

- **Do not price a mixed model by multiplying one Q4 probe.** Complete-group measurement exposed both real cliffs and real reversals.
- **Do not transfer constants across backends.** gfx1151 needs its own width ladder, cost maps, graph/eager policy and lifecycle gate; W7900 constants do not transfer.
- **Replay and eager are different cost maps.** Captured-replay timing is not valid evidence for a short eager request or a different replay window.
- **D2 needs actual-server evidence.** Direct eager resident-session diagnostics bypass HTTP, EngineService, scheduler lowering, graph replay, TTFT/ITL, dynamic membership, memory and drain; they cannot promote a default.
- **D2 is exact-dense only today.** Masked groups, variant manifests and per-request SLOs are not implemented in the resolver; do not describe them as supported choices. A group can mix registered variants within that exact-dense model, so do not clamp the whole group to the minimum family width.
- **Coverage is measured regret, not a universal ratio.** Every logical width must resolve to a certified native/masked group or a declared composition; a fixed neighbouring-width bound is not a universal constant.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine>), [Citation 2](<https://github.com/shisa-ai/hipEngine/blob/main/docs/reference/CONCURRENCY2.md>)

## Related techniques

- [Stable scheduler slots with dense execution rows in certified physical buckets](<./stable-slots-dense-execution-rows.md>)
- [One model-owning engine service with independent child completion](<./sole-engine-service-independent-children.md>)
- [Row-count-based kernel dispatch for quantized matmuls (GEMV / decode-in-MMA / dequant+cuBLAS)](<../gemm-gemv/token-count-kernel-dispatch.md>)
- [Pick the verify block length at the kernels' tile stairs (16 and 21 query tokens), and budget its graph memory](<../speculative/verify-block-length-at-tile-stairs.md>)
- [Per-expert token-tile width selection in grouped MoE](<../moe/per-expert-token-tile-selection.md>)
- [Measured hardware fixed-cost constant tables (launch, graph node, latency, bandwidth)](<../methodology/hardware-fixed-cost-constant-tables.md>)
- [Dead-end map of measured and killed levers](<../methodology/dead-end-map-of-killed-levers.md>)

<!-- END GENERATED REFERENCES -->
