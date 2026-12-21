---
id: capability-vs-evidence-speculative-admission
name: Separate speculative decoding support from automatic selection
category: serving-system
secondary_categories:
  - speculative
  - methodology
summary: "Use model capabilities to decide whether an explicit speculative request can run. For
  automatic selection, require an eligible configuration for the requested model, hardware, batch
  width and draft depth."
hardware:
  - AMD Radeon Pro W7900 (gfx1100, 48 GB)
  - AMD Radeon 8060S / Strix Halo (gfx1151)
hardware_features:
  - per-backend speculative cell tables and capability bounds
  - circuit breaker and operator rollback to AR
  - HTTP OpenAI-compatible route diagnostics
model_features:
  - dense Qwen GGUF, MoE Qwen GGUF, PARO W4 and NemoChonk MTP routes
  - greedy and sampled speculative scopes
models:
  - Qwen3.8-27B Q4_K_M
  - NemoChonk Nano 95B-A7B (Mistral Large 5)
  - PARO W4
bottleneck: other
related:
  - width-aware-adaptive-mtp-policy
  - gate-arm-distinctness-and-route-engagement
  - public-route-benchmark-provenance-and-baseline-scoping
  - batched-resident-mtp-paged-state
  - thinking-enforcement-vs-speculative-exactness
  - sole-engine-service-independent-children
projects:
  - project: hipengine
    status: default
    date: 2026-12-19
    result: "Qwen3.8 on gfx1100 retained explicit MTP support but no automatic configurations. On
      gfx1151, strict single-request depth 3 reached 1.6445x AR on natural25."
lineage:
  origin: "Built in hipEngine as its speculative admission contract, separating implementation
    declarations from measured evidence after automatic withdrawal and explicit-only cells
    diverged."
  credit:
    - shisa-ai/hipEngine contributors
  confidence: high
  source_urls:
    - https://github.com/shisa-ai/hipEngine
    - https://github.com/shisa-ai/hipEngine/blob/main/docs/MTP-SERVING.md
    - https://github.com/shisa-ai/hipEngine/blob/main/docs/model-cards/MODEL-NEMOCHONK.md
    - https://github.com/shisa-ai/hipEngine/blob/main/docs/API.md
    - https://github.com/shisa-ai/hipEngine/blob/main/hipengine/server/api.py
---

## What it does

Speculative serving has two different questions: does the implementation support this model,
KV storage, sampling mode and width/depth cell, and has this cell been measured fast enough for
automatic use? This technique separates them. A request is admitted from three ordered inputs:
request mode (`false` forces AR, `true` is explicit and must run or fail with a named capability
error, omitted lets automatic policy decide), model-plugin scope (implementation declarations and
retained evidence rows), and the backend's physical `(width, depth)` cell table. An implementation
contract is not a performance claim; an evidence row never withholds a declared implementation
from an explicit request.

## How it works

- **Request mode first.** `"speculative_mtp": false` always runs AR. `true` is explicit: admit it
  by declaration or evidence for the loaded artifact's cell, or return a named refusal such as
  HTTP 501; never silently downgrade. Omitted uses the automatic policy, which requires an
  `automatic_eligible` evidence row matching the cell.
- **Keep declarations and evidence separate.** `speculative_mtp_serving_implementations` declares
  what kernels implement (backend, KV storage, sampling modes, max depth per width). Explicit
  requests may admit on a declaration alone. `speculative_mtp_serving_evidence` rows are retained
  measured scopes; automatic admission requires a matching `automatic_eligible` row.
- **Bound the physical cell.** The backend package's cell table and resolved capability bound the
  `(width, depth)` pair the adapter will run; a cell nothing lists falls to whole-group AR rather
  than running unmeasured work. Explicit depth/width above declared/evidenced maxima is refused by
  name, not clamped.
- **Report substitutions.** Circuit-breaker or operator rollback resolves to AR and reports
  `mtp_circuit_breaker_open` or `mtp_operator_rollback`; readiness reports the same state instead
  of hiding the substitution.
- **Pin both sides of every threshold.** Test explicit refusals vs automatic AR fallback, both
  sides of width thresholds and every exclusion axis, plus a live HTTP surface that verifies
  token-exact parity and reads nested route diagnostics.

## Why it fits the hardware and the model

On gfx1100, Qwen3.8's better-MTP campaign measured every retained C1-C8 cell losing to current
AR, so automatic policy selects plain AR while explicit cells remain available; W7900 C1 evidence
was withdrawn because those runs used the legacy singleton target. On gfx1151, Qwen3.8 keeps
automatic strict C1/K3 (`1.6445x` AR on natural25), cap4-realized C1 and sampled C1-C4/K3. PARO
is declaration-scoped C1/K1 greedy-only and refuses sampled requests by name. NemoChonk automatic
MTP is off because mixed batches can be slower than AR, while explicit MTP is admitted across
widths 1-8 and depth 1-3. The same distinction keeps explicit requests from being blocked by
missing evidence while letting automatic policy withdraw cells that lost on a host.

## Results

| Backend / model | Declared | Automatic selection | Explicit requests |
| --- | --- | --- | --- |
| Qwen3.8 gfx1100 | C1 K≤7; group C2-C8 K≤3 | no automatic cells (all 20 retained cells lost to AR; W7900 C1 evidence withdrawn) | all declared cells, including C2/K2, C2/K3 and C8/K3 |
| Qwen3.8 gfx1151 | C1 K≤7; group C2-C4 K≤3 | strict C1/K3 (natural25 1.6445x AR), cap4-realized C1, sampled C1-C4/K3 | yes, including production C1/C2 rows |
| PARO gfx1100/gfx1151 | C1, K=1, greedy only | declaration-scoped | yes; sampled refused by name (`mtp_sampling_unsupported`) |
| NemoChonk gfx1151 | widths 1-8, depth 1-3 | no (mixed batches can be slower than AR) | `SamplingParams(speculative_mtp=True)` / HTTP `speculative_mtp: true` |

On gfx1151, adaptive NemoChonk MTP ran at 1.10-1.71x AR throughput when all drafts were
accepted, but only 0.89-1.04x AR on distinct prompts with mixed acceptance at widths 3-8.
An earlier width-8 test reached 60.0 tok/s against 74.5 tok/s for AR at 84.0% acceptance.

Readiness tests pin explicit 400/501 named refusals vs automatic AR fallback, 22 cases on width
thresholds and exclusion axes, and a live HTTP surface that passed 4 cases in 90.8 s with
token-exact parity, MTP `cycles > 0` vs AR 0, JSON/tool parity and nested route diagnostics.

## Tradeoffs and pitfalls

- **An implementation declaration is not a speed claim.** Do not use missing benchmark rows to
  refuse an explicit request; admit it or return a named missing-capability error.
- **Automatic admission needs a matching evidence row.** Withdrawn cells stay explicit-only; do
  not let a declaration silently turn into automatic eligibility.
- **Never silently clamp a named depth or width.** A request above the declared/evidenced maximum
  must fail by name; a circuit breaker or operator rollback must report its substitution reason.
- **Read nested diagnostics.** Live route reasons live under
  `choices[0].hipengine.diagnostics.specdec2_mtp2`; a top-level search can misclassify a reported
  fallback as silent.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine>), [Citation 2](<https://github.com/shisa-ai/hipEngine/blob/main/docs/MTP-SERVING.md>), [Citation 3](<https://github.com/shisa-ai/hipEngine/blob/main/docs/model-cards/MODEL-NEMOCHONK.md>), [Citation 4](<https://github.com/shisa-ai/hipEngine/blob/main/docs/API.md>), [Citation 5](<https://github.com/shisa-ai/hipEngine/blob/main/hipengine/server/api.py>)

## Related techniques

- [Width-aware adaptive MTP depth policy with batch synchronization and sticky AR fallback](<../speculative/width-aware-adaptive-mtp-policy.md>)
- [Verify that benchmark variants run distinct code paths](<../methodology/gate-arm-distinctness-and-route-engagement.md>)
- [Benchmark through the public route, record resolved provenance, and scope historical baselines](<../methodology/public-route-benchmark-provenance-and-baseline-scoping.md>)
- [Batched resident MTP with paged KV, per-slot draft state, and hidden+MTP-KV prefix checkpoints](<../speculative/batched-resident-mtp-paged-state.md>)
- [Greedy speculative decoding with optional reasoning limits](<../speculative/thinking-enforcement-vs-speculative-exactness.md>)
- [One model-owning engine service with independent child completion](<./sole-engine-service-independent-children.md>)

<!-- END GENERATED REFERENCES -->
