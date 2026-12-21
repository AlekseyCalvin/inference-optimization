---
id: confirm-work-volume-held-constant
name: Confirm both compared arms execute the same work volume before timing
category: methodology
secondary_categories:
  - numerics
  - speculative
summary: Treat an unexpectedly fast arm as a correctness alarm until both arms prove they did
  the same work; finite logits, generated-sample sanity, active-expert and route counts,
  token-loop and cache-hit counts, and accepted rows. A speed gain produced by skipping real
  computation is not an optimization.
hardware:
  - AMD Radeon 8060S / Strix Halo (gfx1151)
hardware_features:
  - MoE routed-expert prefill
  - finite-logit and generated-sample benchmark gates
model_features:
  - MoE routing whose active-expert count is observable
  - PARO / WMMA and GEMV prefill routes
models:
  - Qwen4-35B-A3B
  - Qwen3.5-35B-A3B
bottleneck: compute
related:
  - golden-reference-kernel-parity-gates
  - verifier-gated-agent-hill-climb-harness
  - public-route-benchmark-provenance-and-baseline-scoping
  - mechanical-isolated-cache-rocprof-workflow
  - gate-arm-distinctness-and-route-engagement
projects:
  - project: hipengine
    status: default
    date: 2026-12-04
    result: "Original WMMA vs GEMV table claimed GEMV won by -44.1% at 1K (4509 vs 2521 tok/s), -35.2% at 4K (4296 vs 2785) and -6.5% at 512 (1300 vs 1216), but WMMA-off rows at 1K+ had finite_prefill_logits false (100% NaN logits) and NaN propagation collapsed MoE routing; corrected finite=true comparison was ~1230 vs ~2185 tok/s at 512 (WMMA +78%), ~2521 vs ~2619 at 1K (+4%) and ~2785 vs ~2521 at 4K (-9%); the 512 GEMV arm was also non-deterministically NaN because bf16 accumulation could overflow. An earlier Qwen RoPE bug produced 3231 tok/s 4K prefill that routed ~24 experts/layer instead of ~213 and repeated tokens; after the fix the prompt activated ~213 experts/layer and slowed down. The harness now warns on non-finite logits and marks validation false when finite_prefill_logits or decode_step_graph_validation is false."
lineage:
  origin: "Compiled in hipEngine from its WMMA/GEMV evaluation audit and Qwen RoPE regression; the lesson generalizes any speed comparison where correctness gates are not part of the timed-arm contract."
  credit:
    - shisa-ai/hipEngine contributors
  confidence: high
  source_urls:
    - https://github.com/shisa-ai/hipEngine
    - https://github.com/shisa-ai/hipEngine/blob/main/docs/LESSONS-LEARNED.md
    - https://github.com/shisa-ai/hipEngine/blob/main/docs/OPTIMIZATION.md
---

## What it does

An unexpectedly fast arm is evidence to investigate, not a win to report. If one arm skips real
work because of NaNs, collapsed routing, a skipped decode loop, or a broken selector, its timing
can look like a large speedup while its output is wrong or missing. This technique makes
work-volume equality an explicit pre-timing gate: both arms must prove finite logits, sane
generated samples, expected route/active-expert counts, the expected token-loop and cache-hit
counts, and comparable accepted rows before their speeds are compared.

## How it works

- **Check correctness before speed.** Treat `finite_prefill_logits`, generated-sample sanity,
  route-diversity sanity, graph/eager validation, peak-memory class and exact command/env as
  gates on every row. A row with non-finite logits or collapsed route diversity is invalid, not a
  fast result.
- **Compare work volume, not just outputs.** For MoE and speculative paths, record active-expert
  counts, route histograms, token-loop counts, cache hits, draft/verify counts and accepted rows
  for each arm. If a candidate arm has fewer active experts or shorter loops than the baseline,
  explain why before timing it.
- **Surface the gate in the harness.** A benchmark that captures a correctness field but leaves
  it out of its summary table can still publish a false comparison. Emit a loud warning and mark
  validation false when the field is false, and include the finite/validation column in every
  retained table.
- **Re-run after a correctness fix.** A speed regression caused by fixing NaNs, RoPE or routing
  is a correctness fix; compare the corrected arms against each other rather than against the
  invalid fast row.

## Why it fits the hardware and the model

MoE prefill speed is dominated by how many experts and rows actually execute. On gfx1151,
NaN propagation in a bf16 accumulator can collapse routing so the kernel processes far fewer
experts and returns an apparently huge prefill rate. The same failure shape appeared when a RoPE
bug changed the active-expert count from roughly 213 per layer to roughly 24: the model did less
work and generated repeated tokens. Because the timing harness only measured elapsed time, both
failures looked like optimizations until finite logits and route counts were inspected.

## Results

| Shape | Invalid GEMV claim | Finite=true GEMV | Finite=true WMMA |
| --- | ---: | ---: | ---: |
| 512/128 | 1300 tok/s (-6.5%) | ~1230 tok/s | ~2185 tok/s (+78%) |
| 1K/128 | 4509 tok/s (-44.1%) | ~2521 tok/s | ~2619 tok/s (+4%) |
| 4K/128 | 4296 tok/s (-35.2%) | ~2785 tok/s | ~2521 tok/s (-9%) |

The WMMA-off rows at 1K and 4K had `finite_prefill_logits: false`; the 512 GEMV row was
non-deterministically finite because bf16 intermediate accumulation could overflow. Separately,
the pre-RoPE-fix Qwen lineage reached about 3231 tok/s at 4K by routing to about 24 experts per
layer instead of about 213 and generating repeated tokens. After the RoPE fix, the same prompt
activated roughly 213 experts per layer and the speed fell. The benchmark harness now emits a
warning for non-finite logits and sets `Validation` false when `finite_prefill_logits` or
`decode_step_graph_validation` is false.

## Tradeoffs and pitfalls

- **A speedup from less work is not always invalid.** A legitimate sparse or speculative route
  may do less work by design; the gate is to prove the work reduction is intended and that
  output/route counters match the declared route, not to forbid all work reduction.
- **Route diversity is workload-dependent.** Record the expected active-expert range for the
  prompt/seed; a short prompt can legitimately activate fewer experts.
- **Do not gate only on token IDs.** A NaN or collapsed route can occasionally produce a
  plausible token while logits and route counts are broken; keep finite logits and route
  diagnostics in the gate.
- **A corrected arm can be slower than the invalid one.** Report the corrected comparison and
  delete the invalid row rather than preserving it as a baseline.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine>), [Citation 2](<https://github.com/shisa-ai/hipEngine/blob/main/docs/LESSONS-LEARNED.md>), [Citation 3](<https://github.com/shisa-ai/hipEngine/blob/main/docs/OPTIMIZATION.md>)

## Related techniques

- [Golden-fixture and CPU-reference parity gates for every kernel](<./golden-reference-kernel-parity-gates.md>)
- [Verifier-gated autonomous agent hill-climb harness](<./verifier-gated-agent-hill-climb-harness.md>)
- [Benchmark through the public route, record resolved provenance, and scope historical baselines](<./public-route-benchmark-provenance-and-baseline-scoping.md>)
- [Mechanical isolated-cache rocprof workflow with compiler-activity and cache-mutation guards](<./mechanical-isolated-cache-rocprof-workflow.md>)
- [Verify that benchmark variants run distinct code paths](<./gate-arm-distinctness-and-route-engagement.md>)

<!-- END GENERATED REFERENCES -->
