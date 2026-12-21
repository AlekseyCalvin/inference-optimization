---
id: dflash-fixed-budget-outside-adaptive-range
name: Honor fixed DFlash speculative budgets outside the adaptive search range
category: speculative
secondary_categories:
  - serving-system
  - methodology
summary: "Validate a fixed draft width against the draft block capacity, not the narrower range used
  for adaptive search. Reject an invalid width instead of silently benchmarking a different one."
hardware:
  - AMD Radeon Pro W7900 (gfx1100, 48 GB)
hardware_features:
  - DFlash block-diffusion draft model with configurable candidate depth
  - per-request host-side adaptive depth controller
model_features:
  - Muse Glimmer 1.5 30B + DFlash2 drafter
  - explicit fixed vs adaptive speculative candidate budgets
models:
  - Muse Glimmer 1.5 30B + DFlash2 (W7900 gfx1100)
bottleneck: latency/launch
related:
  - width-aware-adaptive-mtp-policy
  - dflash-greedy-verify-tap-handoff
  - dflash-block-diffusion-drafter
  - compacted-sliding-window-draft-kv-logical-start
  - speculative-state-in-prefix-cache
  - prompt-lookup-ngram-drafting
projects:
  - project: hipengine
    status: default
    date: 2026-12-20
    result: "With adaptation off and capacity 15, widths 1, 4, 7, 8 and 15 kept their requested
      bounds. Widths 0 and 16 raised ValueError. These are controller tests, not GPU timings."
lineage:
  origin: "Fixed in shisa-ai/hipEngine's DFlash adaptive depth controller after a fixed candidate
    budget could be clamped to the adaptive search range and silently test a different draft depth;
    the fix separates fixed-width capacity validation from adaptive bounds."
  credit:
    - shisa-ai/hipEngine contributors
  confidence: high
  source_urls:
    - https://github.com/shisa-ai/hipEngine
    - https://github.com/shisa-ai/hipEngine/blob/main/hipengine/speculative/adaptive_depth.py
    - https://github.com/shisa-ai/hipEngine/blob/main/tests/test_unit_adaptive_depth.py
---

## What it does

DFlash's `AdaptiveDepthController` probes neighboring candidate depths when acceptance is high or
low, with a default search range of 2-7. When adaptation is disabled, the caller has explicitly
asked for a fixed draft width. Clamping that width into the adaptive search range changes the
experiment or serving request: a requested width 1 becomes 2, or width 8 becomes 7, so the run
tests a different draft depth than the one named. The fix makes a fixed width an exact contract:
the controller sets `min_budget = max_budget = fixed`, rejects widths outside the draft block's
capacity, and leaves the adaptive range to enabled mode only.

## How it works

- **Capacity validation, not search-range validation.** With `enabled=False`, the controller
  reads `initial_budget` as a fixed width and rejects it when `fixed < 1` or, when
  `max_budget_cap` is supplied, `fixed > max_budget_cap`. The cap is the draft block capacity, not
  the adaptive search policy. Otherwise it sets `min_budget = max_budget = fixed`.
- **Adaptive mode keeps its clamp.** With `enabled=True`, `max_budget_cap` still caps the
  adaptive upper bound, and `initial_budget` is clamped into the resulting `[min_budget,
  max_budget]` search interval as before.
- **Observable bounds.** `summary()['bounds']` reports `[budget, budget]` for a fixed width, so a
  test or diagnostic can see that the requested depth was honored rather than inferred from cycle
  behavior.
- **Validation covers both sides.** Tests parametrize fixed widths 1, 4, 7, 8 and 15 under
  `max_budget_cap=15` (all pass with `[budget, budget]`) and widths 0 and 16 (both raise
  `ValueError` naming the budget). Widths 1, 8 and 15 are outside the adaptive 2-7 search range and prove
  that the fixed path does not clamp to it.

## Why it fits the hardware and the model

On W7900 with Muse Glimmer 1.5 + DFlash2, candidate budget is a serving choice that trades draft
work against accepted tokens per cycle. Adaptive probing is useful when the caller has not chosen a
depth; when the caller names one (for diagnostics, benchmarking, or a serving policy), silently
clamping it makes the result describe a different configuration. The controller is host-only and
per-request, so the fix costs no device work and keeps the target verify arithmetic unchanged.

## Results

| Case (`max_budget_cap=15`, `enabled=False`) | Result |
|---|---|
| Fixed widths 1, 4, 7, 8, 15 | Accepted exactly; `summary()['bounds'] == [budget, budget]`; adaptive range 2-7 not applied |
| Fixed widths 0, 16 | `ValueError` naming the budget; no silent clamping |

## Tradeoffs and pitfalls

- **Do not treat the draft block capacity as the adaptive search range.** Fixed widths outside the
  adaptive min/max but within the draft block capacity are valid; only `<1` or above the capacity
  is invalid.
- **Keep fixed and adaptive paths separate.** Adaptive mode may clamp an initial budget into its
  search interval; fixed mode must not. Report the bounds so callers can verify which rule ran.
- **This is DFlash's controller, not NemoChonk's MTP depth policy.** NemoChonk uses a separate
  width-aware controller in `hipengine/generation/nemochonk.py`; do not apply DFlash bounds or
  `ValueError` behavior to it.
- **Evidence scope.** The controller tests establish budget handling, not GPU performance or
  end-to-end output equivalence.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine>), [Citation 2](<https://github.com/shisa-ai/hipEngine/blob/main/hipengine/speculative/adaptive_depth.py>), [Citation 3](<https://github.com/shisa-ai/hipEngine/blob/main/tests/test_unit_adaptive_depth.py>)

## Related techniques

- [Width-aware adaptive MTP depth policy with batch synchronization and sticky AR fallback](<./width-aware-adaptive-mtp-policy.md>)
- [Device-side greedy verification and staged target-tap handoff for DFlash2](<./dflash-greedy-verify-tap-handoff.md>)
- [DFlash/DFlash2 block-diffusion drafter](<./dflash-block-diffusion-drafter.md>)
- [Bounded sliding-window draft KV compacted in place with a logical absolute start](<../kv-cache/compacted-sliding-window-draft-kv-logical-start.md>)
- [Saving drafter/MTP state in prefix-cache entries and keeping positions exact after speculative stops](<../kv-cache/speculative-state-in-prefix-cache.md>)
- [Prompt-lookup (n-gram) speculative drafting](<./prompt-lookup-ngram-drafting.md>)

<!-- END GENERATED REFERENCES -->
