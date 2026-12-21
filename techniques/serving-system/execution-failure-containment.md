---
id: execution-failure-containment
name: Contain execution failures by tracking which requests changed state
category: serving-system
secondary_categories:
  - methodology
summary: "Track which rows may have changed before an execution failure. Continue serving unaffected
  requests only after outstanding work finishes and the failed requests’ resources can be reclaimed
  safely. Stop the service if the affected state is unknown."
hardware:
  - AMD Radeon 8060S / Strix Halo (gfx1151)
hardware_features:
  - resident engine service with one driver thread
  - grouped prefill and speculative cycles
model_features:
  - hybrid GGUF models with per-row KV and recurrent state
  - eager speculative commit path
models:
  - Qwen3.5-35B-A3B
  - Qwen3.8-27B
bottleneck: other
related:
  - sole-engine-service-independent-children
  - readiness-driver-thread-bound-and-degradation
  - capability-vs-evidence-speculative-admission
  - gate-arm-distinctness-and-route-engagement
  - fast-readiness-signaling
projects:
  - project: hipengine
    status: default
    date: 2026-09-19
    result: "Tests covered prefill, decode and speculative failures. Only rows with a proven
      recovery path could continue. Unknown mutation or a fatal device error made the service
      unhealthy and blocked new submissions."
lineage:
  origin: "Built in hipEngine as its execution-failure containment and per-request eligibility
    contract after an exception escaping shared model execution closed the whole service."
  credit:
    - shisa-ai/hipEngine contributors
  confidence: high
  source_urls:
    - https://github.com/shisa-ai/hipEngine
    - https://github.com/shisa-ai/hipEngine/blob/main/docs/reference/EXECUTION-OWNERSHIP.md
    - https://github.com/shisa-ai/hipEngine/blob/main/hipengine/generation/engine_service.py
    - https://github.com/shisa-ai/hipEngine/blob/main/tests/test_unit_generation_execution_failure_containment.py
---

## What it does

A resident engine shares one driver thread, model weights and often grouped execution state
across requests. When a step raises, the exception type alone does not prove whether device work
or canonical state changed. Blanket catch-and-continue can retire a request that still has
queued GPU work, or keep serving with corrupted shared state. This technique defines a recovery
contract: prove quiescence and reclaimability for the smallest affected ownership scope, classify
the mutation window, and stop the service with a named fatal report when containment cannot be
proved.

## How it works

- **Establish quiescence and reclaimability.** Quiescence means all outstanding work that can
  access the affected resources has completed, including prior queued work and cross-stream
  dependencies. Reclaimability means the named requests can be retired without invalidating
  survivors, accounting for device buffers, host leases, reference counts, scheduler records,
  provider claims and graph references.
- **Classify the mutation window.**
  - `none`: the step raised before its first device call; host bookkeeping may need cleanup, but
    no device state advanced.
  - `partial`: device work started without a canonical commit; recover only with runner-specific
    evidence of safe rollback, rebuild or retirement.
  - `committed`: a canonical commit happened before the failure; recover only with evidence that
    committed state and emitted output remain consistent or that safe restoration/retirement is
    complete.
  - `unknown`: the runner cannot establish the window; not claimable and stays fatal.
- **Mark rows before device work.** The runner records each row immediately before its first
  device call and marks every row of a grouped prefill call before that call. A `partial` claim
  then names exactly the rows whose device state may have advanced plus the row whose step
  raised; rows the step never reached stay canonical and unnamed.
- **Make fatal a controlled stop.** Report `ok`, `unhealthy` or `closed`; an unhealthy report
  names the failing phase, deepest frame and affected IDs when known. Readiness reports
  `ready: false`; active requests receive a terminal error naming the fatal cause; queued or
  later submissions explain the refusal. Restoring a healthy runtime is required before serving
  resumes.
- **Separate route refusal from runtime fault.** An unsupported-shape refusal from an optional
  packed route is a route decision, not a runtime fault, and must never become the terminal
  outcome of a request that already published output. Re-route affected rows through the
  registered strict per-session route with the same tokens and cursors and record the fallback
  reason; fail closed only when the strict route cannot represent the KV layout.

## Why it fits the hardware and the model

hipEngine's resident GGUF runner shares one driver, grouped prefill calls and a per-request
release path. On gfx1151 and gfx1100, an exception escaping the shared driver previously called
`_fail_all`, aborting every active request and closing the service; subsequent requests failed
with `engine service is closed`. Grouped prefill and speculative cycles make the mutation window
narrower than "all active rows", but proving that requires per-row marking and device
synchronization before reclaiming state. The contract also preserves survivors' committed
output, positions, KV and recurrent state; subsequent group-width changes follow the declared
execution profile's numerical gates rather than requiring ID equality to a differently scheduled
run.

## Results

- The unit coverage has 26 test functions covering contained and refused prefill, grouped-prefill
  failures, decode and speculative failures, a committed cycle, cleanup failure, a simulated fatal
  device error and the service-level unhealthy report.
- `partial` and `committed` are now real claims: `partial` covers prefill/decode device work
  without a canonical commit; `committed` covers an eager speculative cycle that recorded a
  canonical commit before failure and therefore cannot fall back to autoregressive decoding.
- `unknown` remains unclaimable and is reported as a named `GenerationExecutionFailed` with
  `state_mutation: "unknown"`, so `health()` names the phase, affected rows and deepest cause.
- Fatal service states are pinned by tests: `health()` reports `ok`/`unhealthy`/`closed`,
  readiness reports `ready: false`, active requests receive terminal errors and later submissions
  explain the refusal.

## Tradeoffs and pitfalls

- **Do not treat every exception as recoverable.** A `HipError`, a missing or failing runtime, a
  phase that does not mark its device window or an adapter that cannot narrow the mutation window
  must conservatively refuse containment and stay fatal.
- **Naming a narrower scope is a claim.** Naming fewer rows than the failed work item asserts
  every unnamed row still holds valid canonical state; the claim API refuses IDs outside the
  failed work item.
- **Recovery must preserve survivors.** Compare survivors' state and ownership against a control
  with the same committed history and schedule; do not replay a cancelled row and re-prefill its
  peers when a narrower retirement is provable.
- **A route refusal after output is published is not terminal.** Re-route to the registered strict
  route and record the fallback reason; only fail closed when the strict route cannot represent
  the KV layout.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine>), [Citation 2](<https://github.com/shisa-ai/hipEngine/blob/main/docs/reference/EXECUTION-OWNERSHIP.md>), [Citation 3](<https://github.com/shisa-ai/hipEngine/blob/main/hipengine/generation/engine_service.py>), [Citation 4](<https://github.com/shisa-ai/hipEngine/blob/main/tests/test_unit_generation_execution_failure_containment.py>)

## Related techniques

- [One model-owning engine service with independent child completion](<./sole-engine-service-independent-children.md>)
- [Bound readiness checks on a shared engine thread](<./readiness-driver-thread-bound-and-degradation.md>)
- [Separate speculative decoding support from automatic selection](<./capability-vs-evidence-speculative-admission.md>)
- [Verify that benchmark variants run distinct code paths](<../methodology/gate-arm-distinctness-and-route-engagement.md>)
- [Fast readiness signaling: ready file, HTTP availability, front door from container start](<./fast-readiness-signaling.md>)

<!-- END GENERATED REFERENCES -->
