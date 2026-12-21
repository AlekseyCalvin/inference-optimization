---
id: duodiscover-gap-ranked-optimization-loop
name: Gap-ranked optimization loop with validated replay rankings (DUODISCOVER)
category: methodology
secondary_categories:
  - serving-system
summary: Rank bottleneck stages by measured gap to the comparator or hardware ceiling, change one
  mechanism per iteration, gate every variant on a float64 operator reference before ranking, and
  validate any cheap replay benchmark against full real-workload runs (promising variants plus a
  sampled correct reject, saved seed, same snapshots and execution profile, rank-fidelity recheck)
  before using it to prune; stop a stage after three flat iterations and never spend sub-2% tweaks
  while a stage is more than 20% behind.
hardware:
  - Radeon 8060S (gfx1151)
  - Radeon Pro W7900 (gfx1100)
hardware_features:
  - HIP graphs and PM4 replay
  - GPU kernel traces (rocprofv3)
  - WMMA matrix cores
model_features:
  - hybrid MoE, linear-attention and sparse-attention models
models:
  - Inkling 2 Mini
  - Qwen4-35B-A3B
  - Qwen3.8-27B
bottleneck: other
related:
  - predict-confirm-kill-lever-budget
  - parameter-autotune-search-loop
  - agent-search-diversity-anti-stall
  - dead-end-map-of-killed-levers
  - golden-reference-kernel-parity-gates
  - head-to-head-baseline-engines
  - teacher-forced-ab-decode-timing
  - interleaved-paired-ab-order-swap
  - ab-harness-build-isolation
  - mechanical-isolated-cache-rocprof-workflow
  - gold-text-nll-and-retrieval-model-quality-gate
projects:
  - project: hipengine
    status: default
    date: 2026-12-17
    result: "Inkling 2 Mini paired search on gfx1151: fidelity-checked search delivered 8.96% lower
      decode time than control at 47 tokens and finished 30.85 active minutes earlier; independent
      six-ordering replay measured 8.96% at 47, 11.26% at 575, 13.97% at 2057, 13.52% at 8192,
      13.01% at 16384 and 12.05% at 32768 tokens, with 12.06-14.62% on unseen 1023/15360/31744
      prompts and identical output IDs"
lineage:
  origin: "hipEngine's default search method (lead decision, 2026-12-17), documented in
    docs/OPTIMIZATION.md; the paired two-worker study is in docs/ANALYSIS-DUODISCOVER-RESULTS.md"
  credit:
    - shisa-ai/hipEngine contributors
  confidence: medium
  source_urls:
    - https://github.com/shisa-ai/hipEngine
    - https://github.com/shisa-ai/hipEngine/blob/main/docs/OPTIMIZATION.md
    - https://github.com/shisa-ai/hipEngine/blob/main/docs/ANALYSIS-DUODISCOVER-RESULTS.md
---

## What it does

Optimization work drifts toward easy micro-tweaks and toward cheap proxy benchmarks that rank the
wrong implementation. This loop makes both explicit. It ranks work by the measured gap of each
stage against the best comparator or the hardware ceiling, changes one mechanism at a time, gates
the operator before spending time on end-to-end runs, and treats a replay or reduced benchmark as a
candidate-ranking tool that must itself be validated against the full workload.

The loop is hipEngine's default search method. Its paired study compared a fidelity-checked search
against an unfiltered control on the same task with one worker each; the fidelity-checked branch
finished ahead, although the study cannot isolate which part of the method caused the difference.

## How it works

**1. Measure the real workload, then rank by gap.** Run the actual path (`LLM.generate()` or the
server) at the target shape and take a kernel trace. Bucket GPU time into projections, experts,
attention, recurrence, norms, launches and idle. For each stage write down current milliseconds,
the comparator's milliseconds (llama.cpp, Gufo, or the hardware ceiling), and the gap. Work on the
largest gap, not the easiest one. State the bet in one line before editing: stage, mechanism,
expected milliseconds saved, and that saving as a share of the remaining gap.

**2. Change one mechanism; prefer an algorithmic replacement.** Scalar to WMMA, sequential to
chunked recurrence, many launches to one graph. Variants of one mechanism are swept under a
predeclared legal set, not by changing several mechanisms together. Apply the operator gate to
each variant before ranking it: compare against the float64 CPU reference within its declared
precision class (FP32 reorder `<= 1e-5`, F16 `<= 2e-3`, BF16 `<= 8e-3`, integer MMQ with declared
activation quantization `<= 1e-5` relative L2), and require finite outputs and shapes covering 1,
7, 33 and 4,096 rows plus tile-boundary and ragged tails.

**3. Validate the replay before pruning with it.** Name the target workload and which traffic,
cache state and dispatch costs the replay preserves or omits. Time it against a full run. For a
sweep, record the snapshot or patch hash, replay version, shape, scores and elapsed time. Run the
real workload on promising variants and on one randomly sampled correct reject per sweep, save the
seed, and compare the same snapshots, shape and execution profile, checking which implementation
actually loaded. Use repeated identical runs to estimate noise and a rank test on resolved
comparisons; fewer than six resolved states means untested. If the replay misses a meaningful win
or its ranking fails validation, stop pruning with it, repair and recalibrate it, or evaluate
directly. A replay score never replaces end-to-end A/B or the production quality gate.

**4. End-to-end A/B and decide.** Baseline and candidate run in one process or back-to-back on
the same host, alternating order, at least three measured runs each, median reported. A
microbenchmark gain must survive the full path. A win becomes the default in the fast plan and is
promoted to production at the next model-quality gate run. A loss or no change deletes the code
and adds one row to `benchmarks/EXPERIMENTS.md`.

**5. Confirm the user path selects it.** Check the reported variant and fallback reason through
`LLM.generate()` or the server. A win the default path never selects is not a win.

**Stop rules.** Do not spend iterations on changes whose stated ceiling is under 2% of end-to-end
time while any stage is more than 20% behind its comparator. After three consecutive iterations
under 1% on the same stage, treat that mechanism as exhausted: change mechanism, move to the next
gap, or report the blocker. If a large win is blocked by a rule rather than by physics or
correctness, escalate to the lead with the rule, the measured win and the operator-gate result
instead of routing around it.

**Recording policy.** Rejected or neutral candidates get one `EXPERIMENTS.md` row, no artifact and
no README edit; the code is deleted. Ordinary kept wins get a commit message with stage, before to
after milliseconds and command, plus one `EXPERIMENTS.md` row. A kept win that changes a published
number also updates the benchmark rollup. Decisions, blockers and handoffs get one worklog entry.
Before trying a mechanism, search `EXPERIMENTS.md`; a rejection under a since-replaced gate may be
worth re-running, while a rejection for speed usually is not.

**Output identity is diagnostic during search.** Do not reject arithmetic-changing candidates on
cross-arm token, logit or text differences during screens and held-out comparisons. Record them
for localization, require identity only for strict or explicitly exact comparisons, and keep
same-schedule repeatability, ownership and accounting checks in every mode.

## Why it fits the hardware and the model

Hybrid MoE models with recurrent and sparse-attention layers have several large, uneven stage gaps
at once, and their arithmetic makes strict-relative KL and top-1 gates behave like bit-exactness
tests: a pure-FP32 reorder with `2.9e-7` relative error measured 9.6-nat max KL on
Qwen4-35B-A3B, and llama.cpp's own output agrees with hipEngine strict on only about 95% of top-1
tokens. Ranking stages by measured milliseconds against the comparator keeps effort on the largest
gap, and the operator gate plus model gate let matrix-core kernels compete without hiding a bug.
The replay-validation step matters because the target hardware has a 32 MiB MALL on gfx1151 and a
96 MiB Infinity Cache on gfx1100: a cheap replay that omits real traffic or cache state can invert
variant rankings, and a win that does not survive the full path is not a win.

## Results

Paired Inkling 2 Mini search on Radeon 8060S (`gfx1151`), one worker per method, same base
snapshot and model:

| Measurement | Control | Fidelity-checked (DUODISCOVER) |
| --- | ---: | ---: |
| 47-token decode time saved, independent replay | 12.09% | 20.02% |
| 47-token time saved vs control, search result | 6.23% at 1 h, 9.34% at 2 h | 15.65% at 1 h and 2 h |
| First performance commit, active minutes | 71.04 | 98.67 |
| Final active minutes carried to 4 h | 233.80 | 202.95 |
| Successful model gate runs / minutes | 4 / 124.13 | 2 / 60.40 |
| Saved two-depth / six-depth runs | 41 / 6 | 38 / 7 |

Independent replay of the finalists (six orderings, one warmup and one measured request per depth,
median production decode ms/token): B vs A saved 8.96% (8.94-9.18) at 47 tokens, 11.26% at 575,
13.97% at 2057, 13.52% at 8192, 13.01% at 16384 and 12.05% at 32768; at 47 tokens both beat the
2% minimum and the 0.91% native repeat range. On unseen 1,023, 15,360 and 31,744-token English and
Japanese prompts, B saved 12.06-14.62% over A, no median first-text regression against base
exceeded 0.25%, all three builds reproduced the same output IDs per input, and both finalists
passed all five model checks over 4,030 gold tokens with 16/16 retrieval answers. The comparison
had one worker per method and cannot isolate the effect of checking proxy rankings; W7900 was not
rerun.

## Tradeoffs and pitfalls

- A validated replay is not a quality certificate. The full model gate runs on the exact
  promotion candidate, not on every variant, and must be rerun if the implementation changes.
- Fewer than six resolved states leaves the rank test untested; do not spend runs only to reach
  six, but do not trust the ranking either.
- Check both ends of the ranking: a replay that never rejects a correct reject can still rank
  winners by a biased score.
- The "no sub-2% tweaks while a stage is over 20% behind" and "three flat iterations" rules are
  stage-local, not global permission to stop work on a larger structural lane.
- Record the random-reject seed and snapshot hashes, or a later session cannot reproduce why a
  variant was pruned.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine>), [Citation 2](<https://github.com/shisa-ai/hipEngine/blob/main/docs/OPTIMIZATION.md>), [Citation 3](<https://github.com/shisa-ai/hipEngine/blob/main/docs/ANALYSIS-DUODISCOVER-RESULTS.md>)

## Related techniques

- [Predicted gain, confirming measurement and kill line per lever](<./predict-confirm-kill-lever-budget.md>)
- [Typed parameter autotuning loops over kernel knobs](<./parameter-autotune-search-loop.md>)
- [Search diversity and anti-stall mechanisms for agent kernel search](<./agent-search-diversity-anti-stall.md>)
- [Dead-end map of measured and killed levers](<./dead-end-map-of-killed-levers.md>)
- [Golden-fixture and CPU-reference parity gates for every kernel](<./golden-reference-kernel-parity-gates.md>)
- [Head-to-head benchmarks against baseline engines on the same hardware](<./head-to-head-baseline-engines.md>)
- [Teacher-forced, fixed-placement A/B for numerics-changing changes](<./teacher-forced-ab-decode-timing.md>)
- [Interleaved paired A/B with order swap and drift reporting](<./interleaved-paired-ab-order-swap.md>)
- [Build isolation for in-process A/B kits](<./ab-harness-build-isolation.md>)
- [Mechanical isolated-cache rocprof workflow with compiler-activity and cache-mutation guards](<./mechanical-isolated-cache-rocprof-workflow.md>)
- [Gold-text NLL and retrieval model-quality gate calibrated against the gate's own round-off envelope](<./gold-text-nll-and-retrieval-model-quality-gate.md>)

<!-- END GENERATED REFERENCES -->
