---
id: gate-arm-distinctness-and-route-engagement
name: Verify that benchmark variants run distinct code paths
category: methodology
secondary_categories:
  - serving-system
  - speculative
summary: In an A/B gate whose arms differ only by a route selector, a route that never executes
  produces bit-identical logits, KL exactly 0.0, top-1 1.0 and a green status. Before trusting a
  pass, prove route engagement through the real caller, clear every competing selector in both
  arms, include all selectors in dispatch memoization keys, and read route diagnostics where the
  server actually publishes them.
hardware:
  - AMD Radeon 8060S / Strix Halo (gfx1151)
  - AMD Radeon Pro W7900 (gfx1100, 48 GB)
hardware_features:
  - dispatch memoization by shape and selector environment
  - nested HTTP route diagnostics
model_features:
  - Qwen4Exp staged-f32 and WMMA route selectors
  - MTP and AR route selection over HTTP
models:
  - Qwen4Exp / Qwen3.8-Flash-Next
  - Qwen3.5-35B-A3B
bottleneck: other
related:
  - golden-reference-kernel-parity-gates
  - verifier-gated-agent-hill-climb-harness
  - confirm-work-volume-held-constant
  - public-route-benchmark-provenance-and-baseline-scoping
  - capability-vs-evidence-speculative-admission
projects:
  - project: hipengine
    status: default
    date: 2026-09-29
    result: "Two Qwen4 comparisons reported zero KL because both variants used the same kernel.
      Clearing the competing dense-wide override in the WMMA comparison produced distinct logits and
      mean KL 3.79552e-4."
lineage:
  origin: "Compiled in hipEngine from two route-gate false passes and the live MTP HTTP probe; the mechanism is a general gate-design rule for selector-only A/B tests."
  credit:
    - shisa-ai/hipEngine contributors
  confidence: high
  source_urls:
    - https://github.com/shisa-ai/hipEngine
    - https://github.com/shisa-ai/hipEngine/blob/main/hipengine/runtime/gguf_linear.py
    - https://github.com/shisa-ai/hipEngine/blob/main/docs/reference/INT8-MTP-SERVER-READINESS.md
    - https://github.com/shisa-ai/hipEngine/blob/main/tests/test_live_mtp_http_surface.py
---

## What it does

A selector-only A/B gate compares a candidate route with a teacher route on the same shapes and
weights. If the selector does not actually change dispatch, both arms execute the teacher route
and the gate reports identical logits, zero KL, top-1 1.0 and a green status. The same failure
can occur when a preflight calls the candidate helper directly instead of going through the
caller whose cache or dispatch chain decides which route runs. This technique treats exact
equality as a route-engagement alarm and requires proof that both arms ran the intended distinct
paths.

## How it works

- **Prove engagement through the real caller.** Run a probe through the same entry point as the
  gate (`launch_gguf_linear`, server route or public generation method) and record the resolved
  route or dispatch key the caller actually used. Calling a helper directly tests the helper,
  not the wiring.
- **Put every selector in the memoization key.** A dispatch cache keyed only by shape and a
  boolean can replay the first arm's resolution for the second arm. Include every selector scope
  and owning layer index in the key, and add a regression test that records the key used by the
  real caller.
- **Clear competing selectors in both arms.** A route that clears only its own environment
  variable can still be overridden by a higher-priority route bound to the same window. Clear
  every competing selector in both arms, or make the gate assert the resolved chain rather than
  trusting an environment snapshot.
- **Read diagnostics at the published location.** Server route decisions can be nested under a
  response choice's `hipengine.diagnostics` object. Search the documented nested object for
  `plan_reason`, `plan_ar_only`, `provider_readiness`, `provider_decline_reason`, `cycles` and
  failure counts; a top-level search can falsely report a silent downgrade.
- **Check both sides of the gate.** A false pass can have a real failure in the opposite
  direction: an explicit route can be refused by name rather than silently clamped. Test a
  cleared selector, an engaged selector and a selector outside the supported scope.

## Why it fits the hardware and the model

hipEngine's route dispatch is heavily memoized per shape to keep the hot path cheap, and route
selectors are environment variables or context-local scopes. That design makes a selector-only
gate particularly vulnerable: the teacher arm fills the cache and the candidate arm hits the same
key. The same server publishes MTP route diagnostics inside the response choice rather than at
the top level, so a probe can read the right contract at the wrong depth. Both failures are
harness/contract bugs, not arithmetic bugs, and they appear on every backend and model family.

## Results

| Gate | Symptom | Root cause | Repair / rerun |
| --- | --- | --- | --- |
| Staged-f32 0-47 | identical `logits_sha256`, KL 0.0, top1 1.0, `hard_gates_passed: true` | staged-f32 selector missing from dispatch memo key; direct helper preflight bypassed cache | add `_staged_f32_key` scope/layer term and real-caller key test |
| WMMA 16-47 | identical hashes, KL 0.0, `measurement_valid: true` | route cleared only WMMA and left `HIPENGINE_QWEN4_EXP_Q8_DENSE_WIDE` active; both arms resolved to dense_wide | clear wide in both arms; rerun restored distinct teacher and candidate hashes, mean KL `3.79552e-4`, zero outliers |
| Live MTP HTTP probe | first version reported silent downgrade | diagnostics are nested at `choices[0].hipengine.diagnostics.specdec2_mtp2` | read nested diagnostics; 4 live cases passed in 90.8 s with token-exact parity, MTP `cycles > 0` vs AR 0, JSON/tool parity |

The staged-f32 run's preflight had called `_raw_k_staged_f32_dispatch` directly with a synthetic
weight, so it verified the helper's logic but not whether `launch_gguf_linear` ever reached it.
The WMMA rerun after clearing the competing selector matched the 2026-09-16 certification to four
digits.

## Tradeoffs and pitfalls

- **Do not accept exact zero KL as proof of quality.** If a candidate is supposed to change
  arithmetic or dispatch, exact equality is evidence the candidate did not run. Record route
  counts or kernel names alongside KL.
- **A route can be intentionally bit-identical.** Some routes are bit-preserving rewrites; in
  that case prove engagement through dispatch counters or kernel traces, not through KL alone.
- **Environment clearing must be symmetric.** Clearing a competing selector in only the
  candidate arm can make the arms differ in two ways at once; clear in both arms and assert the
  resolved route for each.
- **Probe the real server response shape.** Route diagnostics are a public contract; read the
  documented nested fields rather than guessing top-level keys.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine>), [Citation 2](<https://github.com/shisa-ai/hipEngine/blob/main/hipengine/runtime/gguf_linear.py>), [Citation 3](<https://github.com/shisa-ai/hipEngine/blob/main/docs/reference/INT8-MTP-SERVER-READINESS.md>), [Citation 4](<https://github.com/shisa-ai/hipEngine/blob/main/tests/test_live_mtp_http_surface.py>)

## Related techniques

- [Golden-fixture and CPU-reference parity gates for every kernel](<./golden-reference-kernel-parity-gates.md>)
- [Verifier-gated autonomous agent hill-climb harness](<./verifier-gated-agent-hill-climb-harness.md>)
- [Confirm both compared arms execute the same work volume before timing](<./confirm-work-volume-held-constant.md>)
- [Benchmark through the public route, record resolved provenance, and scope historical baselines](<./public-route-benchmark-provenance-and-baseline-scoping.md>)
- [Separate speculative decoding support from automatic selection](<../serving-system/capability-vs-evidence-speculative-admission.md>)

<!-- END GENERATED REFERENCES -->
