---
id: freeze-evaluator-and-three-surfaces
name: Freeze the evaluator and separate discovery, qualification and confirmation surfaces
category: methodology
secondary_categories: []
summary: An optimization loop must not be able to modify both candidate and scorer. Hash and
  freeze the benchmark/profiler scripts, objective extractor, prompt/shape fixtures with a
  train/heldout split, oracles, profile thresholds, baseline commands, timing boundaries and
  route manifest before the first candidate. If the evaluator is wrong, stop exploration, fix
  and commit it as its own unit, refresh the baseline and reopen against the new evaluator
  identity; separate discovery, qualification and confirmation surfaces.
hardware:
  - any AMD or NVIDIA GPU
hardware_features: []
model_features: []
models: []
bottleneck: other
related:
  - verifier-gated-agent-hill-climb-harness
  - aa-calibrated-keep-rule
  - confirm-work-volume-held-constant
  - gate-arm-distinctness-and-route-engagement
  - public-route-benchmark-provenance-and-baseline-scoping
  - disjoint-calibration-heldout-corpora
projects:
  - project: hipengine
    status: default
    date: 2026-12-04
    result: "Documented process guidance in docs/RDNA3-TUNING-GUIDE.md 487-517 and docs/OPTIMIZATION.md 54-60, not a measured performance result: the guide states a set repeatedly tuned against is no longer heldout, a confirmation failure followed by further tuning turns that surface into development evidence, and sampling/speculative/routing/adaptive policies require committed train and heldout suites; the same repo's WMMA NaN and selector-only false-pass incidents show why the evaluator freeze and route-engagement checks are needed."
lineage:
  origin: "Compiled in hipEngine from its optimization-loop and evaluator-separation rules in docs/RDNA3-TUNING-GUIDE.md and docs/OPTIMIZATION.md."
  credit:
    - shisa-ai/hipEngine contributors
  confidence: medium
  source_urls:
    - https://github.com/shisa-ai/hipEngine
    - https://github.com/shisa-ai/hipEngine/blob/main/docs/RDNA3-TUNING-GUIDE.md
    - https://github.com/shisa-ai/hipEngine/blob/main/docs/OPTIMIZATION.md
    - https://github.com/shisa-ai/hipEngine/blob/main/docs/EXECUTION-PROFILES.md
---

## What it does

An optimization loop is most dangerous when it can modify both the candidate and the scorer.
Small evaluator changes, prompt edits or threshold adjustments can make a regression look like a
win or make a tuning set stop being a heldout set. This technique freezes the evaluation surface
before the first candidate and separates three surfaces: discovery for fast iteration,
qualification across production roles and boundary shapes, and confirmation on one frozen
finalist in a fresh process.

## How it works

- **Freeze the evaluator before the first candidate.** Record or hash the benchmark and profiler
  scripts, objective extractor, prompt/shape fixtures with their train/heldout split, oracles,
  profile thresholds, baseline/comparator commands, timing boundaries and required route
  manifest. The loop may read these files but must not edit them while optimizing.
- **Treat evaluator repair as its own unit.** If the evaluator is wrong or missing a field, stop
  exploration, fix and commit the evaluator separately, refresh the baseline, and reopen against
  the new evaluator identity. Never repair the scorer and candidate in one keep-or-revert
  iteration, because the result cannot be attributed to either.
- **Separate discovery, qualification and confirmation.** Discovery uses representative shapes
  to choose what to investigate and never supports publication. Qualification covers all
  production roles, boundary and tail shapes and full suites; a candidate may displace an
  incumbent only after this. Confirmation runs one frozen finalist in a fresh process with
  counterbalanced order and no candidate edits after the run starts.
- **Demote a tuned confirmation set.** If a confirmation failure leads to further tuning, that
  surface becomes development evidence and the modified candidate needs a new clean confirmation.
  A set repeatedly tuned against is no longer heldout, whatever it is called.
- **Commit train and heldout suites for adaptive policies.** Sampling, speculative, routing and
  adaptive policies require committed train and heldout suites; a single prompt or an inline
  sweep cannot qualify them.

## Why it fits the hardware and the model

Kernel and serving performance is noisy and workload-dependent. On a single GPU, host drift,
cache state, prompt content and route selection can all move a result by more than the effect
being measured. Without an evaluator freeze, a loop can accidentally tune the prompt or
threshold instead of the kernel. hipEngine's own incidents show both failure shapes: a fast arm
that skipped work via NaN routing collapse, and a selector-only gate that compared a route
against itself and reported exact-zero KL as a perfect pass.

## Results

This is documented process guidance, not a new measured performance result.

| Surface | Used for | Rule |
| --- | --- | --- |
| Discovery | fast iteration on representative shapes | chooses what to investigate; never supports publication |
| Qualification | all production roles, boundary and tail shapes, full suites | a candidate may displace an incumbent only after this |
| Confirmation | one frozen finalist, fresh process, counterbalanced order | no candidate edits after the run begins |

The RDNA3 tuning guide also records that a set repeatedly tuned against is no longer heldout,
and that sampling, speculative, routing and adaptive policies require committed train and heldout
suites. Not every exact leaf kernel needs three separate files; the principle is separation of
selection from final evidence.

## Tradeoffs and pitfalls

- **Freezing can slow iteration.** Discovery is meant to be fast; freeze the evaluator hash and
  use a scratch surface for exploration, then promote only the frozen qualification and
  confirmation evidence.
- **An evaluator fix invalidates earlier baselines.** Refresh the baseline and reopen the
  comparison after changing the scorer; do not mix results from two evaluator identities.
- **A heldout set is a commitment.** If it is used for repeated tuning, record that it became
  development evidence and create a fresh confirmation set.
- **Three files are not the point.** The requirement is that selection and final evidence are
  separated; small leaf kernels can share infrastructure as long as the final confirmation is
  frozen and independent.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine>), [Citation 2](<https://github.com/shisa-ai/hipEngine/blob/main/docs/RDNA3-TUNING-GUIDE.md>), [Citation 3](<https://github.com/shisa-ai/hipEngine/blob/main/docs/OPTIMIZATION.md>), [Citation 4](<https://github.com/shisa-ai/hipEngine/blob/main/docs/EXECUTION-PROFILES.md>)

## Related techniques

- [Verifier-gated autonomous agent hill-climb harness](<./verifier-gated-agent-hill-climb-harness.md>)
- [A/A-calibrated keep rule with memory-placement pads](<./aa-calibrated-keep-rule.md>)
- [Confirm both compared arms execute the same work volume before timing](<./confirm-work-volume-held-constant.md>)
- [Verify that benchmark variants run distinct code paths](<./gate-arm-distinctness-and-route-engagement.md>)
- [Benchmark through the public route, record resolved provenance, and scope historical baselines](<./public-route-benchmark-provenance-and-baseline-scoping.md>)
- [Disjoint calibration and held-out corpora with contamination checks](<../quant-calibration/disjoint-calibration-heldout-corpora.md>)

<!-- END GENERATED REFERENCES -->
