---
id: defer-route-provenance-outside-replay
name: Deferring route provenance and proof serialization outside replay
category: serving-system
secondary_categories:
  - launch-fusion
  - methodology
summary: Keep only O(1) counters and compact route proof on the per-token replay path, and defer full dispatch-record JSON/provenance serialization or deep copies to outside timed replay and server output; on gfx1100 packed PM4 replay this removed 2.9-3.8 ms of host-only cost per token and cut one manifest deep-copy microcheck from 5.026 to 0.119 ms, lifting focused server wall from 77.6 to 130.0 tok/s (neutral to HIP graph).
hardware:
  - AMD Radeon Pro W7900 (gfx1100, 48 GB)
  - AMD Radeon RX 7900 XTX (gfx1100, 24 GB)
hardware_features:
  - retained PM4 indirect buffers with hundreds of dispatch records
  - HIP graph replay
model_features:
  - packed physical decode graphs with per-node route records
  - OpenAI-compatible server observability
models:
  - Qwen3.6-35B-A3B UD-Q4_K_M
bottleneck: latency/launch
related:
  - retained-pm4-graph-submission
  - pm4-capture-metadata-kernarg-slab
  - sole-engine-service-independent-children
  - serving-throughput-accounting-rules
projects:
  - project: hipengine
    status: default
    date: 2026-08-08
    result: "gfx1100 packed c2/c4/c8 replay rebuilt full native JSON for 747/748 dispatch records after every token, isolating 2.9-3.8/3.0-3.6/3.1-3.4 ms host-only provenance cost; O(1) counters and deferred full proof removed it. Server runner deep-copy of the complete manifest (17 module and 747/748 dispatch records) after every replay: 200-iteration host microcheck of one copy 5.026 -> 0.119 ms; focused eight-request wall 77.638 -> 130.017 tok/s versus explicit HIP graph 130.040"
lineage:
  origin: Found during hipEngine PM4 full-transport attribution and the subsequent OpenAI audit; the fix keeps compact count proof on the hot path and materializes detailed provenance only outside replay or on demand.
  credit:
    - shisa-ai/hipEngine contributors
  confidence: high
  source_urls:
    - https://github.com/shisa-ai/hipEngine
    - https://github.com/shisa-ai/hipEngine/blob/main/docs/reference/PM4.md
---

## What it does

A fast replay path can be hidden behind observability bookkeeping. In hipEngine's packed PM4 decode, `replay()` rebuilt complete native JSON for all 747 or 748 dispatch records after every token, costing 2.9-3.8 ms at c2, 3.0-3.6 ms at c4 and 3.1-3.4 ms at c8. The server runner separately deep-copied the complete manifest (17 module and 747/748 dispatch records) into live observability after every replay (per token); a 200-iteration host microcheck of one manifest copy measured 5.026 -> 0.119 ms. Both costs are host-only and scale with graph node count, so they masked the transport gain and made PM4 look slower than HIP graph at higher widths.

The technique is to put a compact, O(1)-update proof on the replay path (for example module/dispatch counts 17/747) and defer full dispatch-record JSON or deep copies until outside timing, on demand, or to an explicitly bounded diagnostic path.

## How it works

- **Separate proof from detail.** Replay needs to prove which graph generation/route executed and that expected nodes were covered. That can be represented by compact counters and a small summary, not a full per-node object rebuilt every token.
- **Do not serialize full records in the hot path.** Detailed per-node JSON is useful for attribution or diagnostics, but build it outside the timed replay or only when a diagnostic requests it. Keep bounded counters/histograms in the resident path.
- **Do not deep-copy live telemetry on every server step.** Snapshot compact counters and copy them into observability; do not clone the complete dispatch array into the runner response path.
- **Verify the timing boundary.** Attribute host-only provenance separately from synchronized replay and complete-request wall so a bookkeeping regression is not mistaken for a GPU transport regression.

## Why it fits the hardware and the model

Retained PM4 and other low-level submission paths win by removing per-node submission work. A Python-level rebuild of per-node provenance reintroduces node-proportional host work on every token, which defeats the transport exactly where it is supposed to help. On packed c2/c4/c8, the provenance cost was larger than the transport difference. The same rule applies to CUDA/HIP graph route metadata, per-step timing snapshots and verbose structured logging.

## Results

| Measurement (W7900 / gfx1100, Qwen3.6-35B-A3B UD-Q4_K_M) | Before | After |
| --- | ---: | ---: |
| Packed replay host-only provenance at c2/c4/c8 | 2.9-3.8 / 3.0-3.6 / 3.1-3.4 ms | removed from timed replay |
| Server runner manifest deep-copy (host microcheck, one copy) | 5.026 ms | 0.119 ms |
| Focused eight-request server wall | 77.638 tok/s | 130.017 tok/s |
| Explicit HIP graph control | — | 130.040 tok/s (neutral) |

After the fix, PM4 beat HIP graph in the packed c2/c4/c8 replay packet with exact trajectories and full retirement: c2 14.584 -> 13.618 ms/step, c4 20.235 -> 19.400 ms/step, c8 31.005 -> 30.240 ms/step.

## Tradeoffs and pitfalls

- **Keep enough proof to detect route drift.** Removing all telemetry is not the goal; keep compact route identity, generation, fallback count and bounded counters so a wrong route cannot hide.
- **Diagnostics may be expensive, but must be opt-in.** Full per-node proof is still useful for correctness and promotion gates; it should be built outside the steady-state timed path.
- **Watch other copies.** Context propagation, JSON serialization, deep copies and per-step structured logging can each reintroduce the same node-proportional cost.
- **Do not call a neutral result a transport win.** The corrected server wall was neutral to HIP graph, proving transport was no longer the server blocker; report that honestly rather than attributing the whole change to PM4.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine>), [Citation 2](<https://github.com/shisa-ai/hipEngine/blob/main/docs/reference/PM4.md>)

## Related techniques

- [Retained PM4 indirect-buffer submission for captured HIP decode graphs](<../launch-fusion/retained-pm4-graph-submission.md>)
- [Caching graph inspection metadata, kernargs and DSO identity for PM4 capture](<../launch-fusion/pm4-capture-metadata-kernarg-slab.md>)
- [One model-owning engine service with independent child completion](<./sole-engine-service-independent-children.md>)
- [Serving benchmark accounting: one timing boundary, separate counts, labeled evidence](<../methodology/serving-throughput-accounting-rules.md>)

<!-- END GENERATED REFERENCES -->
