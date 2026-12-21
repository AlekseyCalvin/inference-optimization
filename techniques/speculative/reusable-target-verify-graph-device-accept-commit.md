---
id: reusable-target-verify-graph-device-accept-commit
name: Reusable target-verification graph with device-side accept and selected-state commit
category: speculative
secondary_categories:
  - launch-fusion
  - serving-system
summary: Capture one reusable target-verification graph per verified row bucket with graph-owned fixed scratch, live device positions/context/KVLiveSpans, device-side strict-chain acceptance, selected hidden/recurrent/KV state copy and cursor update, and a bounded visible-ID payload; on W7900 this cut host residual 86.98% and moved the explicit accuracy-traded llama-compat B2 route from 54.9 to 122.7 tok/s with outputs exact to the prior compatibility route (not the exact/default production gate).
hardware:
  - AMD Radeon Pro W7900 (gfx1100, 48 GB)
hardware_features:
  - reusable HIP graph executables per verifier row bucket
  - graph-owned fixed-address scratch and pointer tables
  - device-side acceptance and selected-state copy
model_features:
  - dense Qwen3.6 hybrid GDN + full-attention target
  - model-attached MTP NextN proposal
  - chain verification buckets B1/B2/B3
models:
  - Qwen3.6-27B Q4_K_M
  - Qwen3.6-35B-A3B UD-Q4_K_M
bottleneck: latency/launch
related:
  - on-device-single-graph-spec-accept
  - cuda-graphs-per-verify-width
  - cuda-graph-per-decode-step-shape
  - greedy-accept-sync-elimination
  - speculative-rollback-journal-copy-minimization
  - batched-kv-only-mtp-prompt-priming
  - snapshot-recurrent-state-rollback
projects:
  - project: hipengine
    status: default
    date: 2026-07-19
    result: "W7900 Qwen3.6-35B-A3B UD-Q4_K_M 10-prompt/24-output suite (docs call it natural25) B2 explicit accuracy-traded llama-compat route: retained reusable target graph 122.667 tok/s / 8.186 ms-output versus 96.746 tok/s own AR (1.2679x) and 115.444 tok/s llama.cpp MTP (+6.26%); old compatibility route 54.880 tok/s / 18.259 ms-output; host wall 52.419 -> 18.671 ms (-64.38%), host residual 38.405 -> 5.001 ms (-86.98%), exact 240 IDs/96 cycles relative to the prior compatibility route; not the exact/default production MTP gate"
  - project: hipengine
    status: default
    date: 2026-08-06
    result: "exact dense Qwen3.6-27B natural25 B1/B2/B3 improved 11.41%/12.30%/15.35% to 23.225/24.820/25.193 tok/s; later staged exact linear/full-attn/proposal work reached 28.979/35.826/39.714 tok/s and B3 1.9511x own AR; N2 selected-commit screen 17/17 wins, 42.441 -> 41.490 ms"
lineage:
  origin: hipEngine's NativeSpecCycle milestones N1R/N2; it replaces per-cycle graph recapture and host-side acceptance/commit with a reusable graph that owns the target transaction and selected-state commit, while proposal remains a separate provider stage.
  credit:
    - shisa-ai/hipEngine contributors
  confidence: high
  source_urls:
    - https://github.com/shisa-ai/hipEngine
    - https://github.com/shisa-ai/hipEngine/blob/main/docs/reference/NATIVE_SPEC_CYCLE.md
---

## What it does

A speculative target verifier has two kinds of work: the model forward over draft rows, and the transaction around it (accept the longest strict chain, select the target hidden/recurrent/KV state, advance cursors, publish bounded visible IDs, and keep rollback possible). The initial native attempt captured a position-bound graph per cycle, so recapture made it slower. The retained design captures one reusable executable per verifier row bucket and keeps only changing token IDs, positions, context counts, cursor metadata and `KVLiveSpans` as device inputs. The graph body remains exact target arithmetic; the transaction is graph-owned and synchronized once at retirement.

## How it works

- **Per-bucket reusable graphs.** Independent B1/two-row, B2/three-row and later B3/four-row executables are captured once. Unsupported tails, diagnostic logits, caller streams and capture misses fall back before mutation; a post-launch failure restores the outer journal rather than replaying a fallback.
- **Graph-owned fixed scratch.** The executable owns fixed-address scratch, including exact dense pre-output-norm trunk rows for the BF16 transaction journal. Dynamic inputs are copied into stable device token/position/context/cursor buffers before replay; no request-private page pointer is embedded in the graph.
- **Device-side acceptance and selected commit.** For eligible full-room no-logit cycles, the graph performs strict-chain acceptance, selects the FP32 hidden row, copies selected Conv/GDN recurrent state and target positions/context, and writes a bounded visible-ID result payload. Host transactional `commit()` becomes validation-only after successful graph retirement.
- **Pre-launch fallback, post-launch rollback.** Shape/capability/graph misses choose the exact eager/previous route before target mutation. After launch, failure rolls back the outer transaction and never silently replays a different route and duplicates tokens or RNG consumption.
- **Two-graph proposal chaining.** A proposal graph can stage changing proposal inputs in fixed runner buffers and record a private completion event; the target graph stream waits on that event, copies device top-1 IDs into dynamic metadata columns and appends proposal rows to the bounded target result payload. The target graph then executes and its one synchronization retires both submissions, removing the intermediate host sync. This remains two graph submissions, not one fused cycle.

## Why it fits the hardware and the model

On W7900 the pre-native speculative path was not GPU-bound: a B2 verifier step had 52.4 ms host wall, 14.0 ms GPU kernel time and 38.4 ms host/profiler residual. Reusable graph ownership removed the residual (86.98%) and raised kernel share of host wall from 26.7% to 73.2%. Putting accept/selected commit in the graph also removed per-cycle host copies and extra synchronizations: N2 cut target replay/selected commit from 0.0588 to 0.00677 ms (-88%), draft seed upload by 88% and MTP context replay append by 99%.

This is distinct from capturing the entire draft+verify+accept cycle in one graph: here the target graph owns the transaction and selected-state commit, while proposal remains a separate provider graph that can be event-chained. That separation lets different proposal providers share the same target transaction and keeps provider rollback/repair outside the target graph.

## Results

| Measurement | Before | After |
| --- | ---: | ---: |
| W7900 Qwen3.6-35B-A3B 10-prompt/24-output (docs "natural25") B2 MTP, explicit accuracy-traded llama-compat | 54.880 tok/s / 18.259 ms-output (old compatibility) | 122.667 tok/s / 8.186 ms-output (N1R) |
| Same-loaded-session B2 host wall | 52.419 ms/step | 18.671 ms/step (-64.38%) |
| Host/profiler residual | 38.405 ms/step | 5.001 ms/step (-86.98%) |
| GPU kernel duration | 14.013 ms/step | 13.670 ms/step (-2.45%) |
| Kernel calls | 977 | 940 (-3.79%) |
| N2 target replay/selected commit | 0.0588 ms/output | 0.00677 ms/output (-88%) |
| N3P proposal/target chained pair | 361.138 ms decode median | 359.828 ms (-1.310 ms, 15/17 wins) |

N1R repeated at 123.332 and 122.667 tok/s (0.54% max/min spread) with exact 240 output IDs and 96 cycle semantics across the full 10-prompt category+heldout suite. N2's 17-pair same-loaded-model B3 screen won 17/17 pairs (42.441 -> 41.490 ms). N3P reduced `hipLaunchKernel` calls 3,273 -> 2,731 and synchronous `hipMemcpy` 1,204 -> 1,124 over eight cycles, with one proposal graph added per cycle and neutral aggregate wall.

## Tradeoffs and pitfalls

- **Do not embed positions or request-private pointers in the graph.** The first N1 attempt did and needed per-cycle recapture, which was slower and rejected.
- **Separate API ownership from native ownership.** A complete provider transaction can still be two graph submissions; the scheduler-facing adapter owns proposal, target, acceptance, provider repair and bounded result accounting even when the target graph owns verify+accept+commit.
- **Keep pre-launch fallback and post-launch rollback distinct.** A graph capture miss before mutation may take the strict fallback; after mutation, failure must roll back, not replay.
- **Exactness is target-side, not cross-route promise.** The 122.667 tok/s headline is the explicit accuracy-traded `llama-compat` route; outputs are exact to the prior compatibility route, not the exact/default production MTP gate. Verify rows must match the declared production gate and selected-state oracle; strict B1 on a provider with low acceptance can still be slower than AR. Report economics and correctness separately.
- **N4/provider reuse is explicit and gated.** Shared target transaction code does not automatically qualify a provider or another backend; each provider/backend needs its own capability, proposal/commit and lifecycle gate.
- **Watch adapter overhead.** The first N4 adapter added a synchronization and repeated Python validation, costing 1.6-2.8%; caching the validated state-bound control slab and skipping duplicate sync brought it back to noise.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine>), [Citation 2](<https://github.com/shisa-ai/hipEngine/blob/main/docs/reference/NATIVE_SPEC_CYCLE.md>)

## Related techniques

- [Single-CUDA-graph full speculative step with on-device lossless rejection sampling and KV injection](<./on-device-single-graph-spec-accept.md>)
- [CUDA graphs per speculative verify width (dual-GPU decode + verify)](<../launch-fusion/cuda-graphs-per-verify-width.md>)
- [CUDA/HIP graph capture of the whole decode step, one graph per step shape](<../launch-fusion/cuda-graph-per-decode-step-shape.md>)
- [Remove per-step host sync and broadcast of greedy accept results](<./greedy-accept-sync-elimination.md>)
- [Speculative rollback journal: omit append-only KV and fold mutable snapshots into producers](<./speculative-rollback-journal-copy-minimization.md>)
- [Batched KV-only MTP prompt priming](<./batched-kv-only-mtp-prompt-priming.md>)
- [Snapshot-based recurrent/conv state rollback after rejected drafts](<../linear-attention-ssm/snapshot-recurrent-state-rollback.md>)

<!-- END GENERATED REFERENCES -->
