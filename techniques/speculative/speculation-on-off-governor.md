---
id: speculation-on-off-governor
name: Measured speculation governor (on/off by cost and acceptance)
category: speculative
secondary_categories:
  - methodology
  - prefill-batching
summary: "Turn drafting on only where measured speculative ms/token beats plain decode: a one-off
  per-machine calibration (Project Maya, dsx), per-sequence self-gating of n-gram guesses with a
  batch quorum (pocket-engine), or a live governor using a windowed ratio of sums, hysteresis, probe
  bursts and outlier rejection (qfnx); qfnx's first governor averaged per-step ratios and switched
  MTP off for 67% of tokens, which the ratio-of-sums rewrite fixed."
hardware:
  - 2x RTX 3090 (sm_86) + i7-12700K, 128 GB DDR4
  - RTX 5090 (sm_120a)
  - MI325X (gfx942)
  - V100 / RTX 3090 with CPU or SSD experts (Project Maya)
  - Apple M3 Ultra (256 GB unified memory, NVMe SSD)
  - Apple Silicon (Apple M5 laptop, 16 GiB unified memory, NVMe SSD)
  - any
hardware_features: []
model_features:
  - MTP head drafting
  - prompt-lookup n-gram drafting
  - MoE (extra verify rows touch extra experts)
  - recurrent state saved per draft token on hybrid models
models:
  - Qwen3.8-Flash-Next
  - Qwen3.5-9B
  - DeepSeek-V4.1-Flash-1017
  - Qwen4-35B-A3B
  - Muse-Glimmer-1.5-30B
bottleneck: other
related:
  - cost-model-per-step-draft-length
  - verify-rows-in-weight-bound-regime
  - prompt-lookup-ngram-drafting
  - confidence-early-stop-drafting
  - verify-on-multitoken-decode-kernels
  - native-mtp-chained-self-speculation
  - hybrid-lookup-plus-model-drafter
  - teacher-forced-ab-decode-timing
  - bitwise-exact-batched-rows-metal-moe-decode
  - metal-mtlio-nvme-moe-expert-streaming
projects:
  - project: qfnx
    status: default
    date: 2026-12-08
    result: "old per-step-average fallback: 69.97 tok/s median decode (MTP off for 8,072 of 12,095
      tokens) vs 96.19 with --no-spec-fallback; fixed governor kept MTP-4 on for all 3,721 steps
      (3.15 tokens/step); synthetic 0%-acceptance model: 329 tok/s with fallback vs 339 --spec none
      vs 72 always speculating"
  - project: qfnx
    status: reverted
    date: 2026-12-08
    result: paused MTP for 8,072 of 12,095 tokens; 69.97 tok/s median decode vs Strata 82.97; replaced
      by the ratio-of-sums governor in 9fdac81
  - project: pocket-engine
    status: default
    date: 2026-10-13
    result: --ngram stopped costing 9-30% at 8-16 requests on the load test; copy-heavy prompt still
      3.6x; 16 copy-heavy requests 2,500 -> 5,000 tok/s (Qwen3.5-9B Q4_K_M, RTX 5090)
  - project: mgx
    status: default
    date: 2026-12-19
    result: "2x NVIDIA GeForce RTX 3090 (Muse-Glimmer-1.5-30B + DFlash-2): EMA tok/step break-even governor (1.80-1.85 tok/step threshold matching ~29 ms M=16+draft vs ~15 ms M=1 decode, hysteresis reset at 2.2, exponential backoff 24->48->96->128 with 8-step probes); zero false pauses on 6.0-8.8 tok/step streams"
  - project: other:project-maya
    status: default
    date: 2026-10
    result: drafter kept only if >5% faster on that machine; ~1.85x with all experts in GPU memory,
      slower with drafting on V100 + 64 GB RAM and on one RTX 3090 + 64 GB RAM
  - project: dsx
    status: default
    date: 2026-10-23
    result: rule only; dsx's own DSpark on MI325X measured 1.2-1.7x greedy on code/math, ~1.0x on prose
  - project: other:undertow
    status: default
    date: 2026-12-12
    result: "Apple M5 (1024 NVMe slots): coordinate-descent governor with ratio-of-sums + 2*SE
      gate over drafts in {0..3} and prefetch K beat fixed depth-3 default +3/+11/+8% (code/ru/en:
      14.7/15.3/13.9 vs 14.3/13.8/12.8 tok/s). Multi-slot batch crossover on M3 Ultra
      (--spec-max-b 1): MTP wins at B=1 (+12% RAM 75.5 vs 67.5 tok/s, +38% cold NVMe 24.6 vs
      17.8 tok/s), while batched rows win from B>=2 (B=2 NVMe 21.1 vs 18.4, RAM 110.3 vs 68.6)"
lineage:
  origin: "Per-machine calibration gate: Project Maya (mw00 / @PeasantSmith). Live governor with
    ratio-of-sums, probe bursts and outlier rejection: original to qfnx, after the project's
    live-bench analysis showed the old fallback misfiring. Per-sequence self-gating with a verify
    quorum: original to pocket-engine. The general idea of adapting speculation to acceptance is
    widespread (for example SuffixDecoding's adaptive speculation length)."
  credit:
    - mw00 / @PeasantSmith (Project Maya)
    - the project team
    - qfnx Claude agent (qfn-claude)
    - pocket-engine Claude sessions
    - Nikita Nosov (@nik1t7n, Undertow Apple Silicon NVMe governor and batch crossover)
  confidence: high
  source_urls:
    - https://github.com/mw00/project-maya
    - https://github.com/nik1t7n/undertow
    - https://github.com/nik1t7n/undertow/blob/main/docs/decisions.md
---

## What it does

Speculative decoding is a bet: a verify step that feeds 1 + K tokens costs more than a plain decode step, and it
pays only if enough drafts are accepted. Whether the bet wins depends on the machine (where the experts live, how
flat the step-time curve is), the text (code and copying accept far more than fresh prose) and the load (at high
batch the step goes compute-bound). A governor measures both sides and turns drafting on only where it is faster.

Four projects built a version of this, at three levels of granularity:

| Level | Project | Decision | Signal |
|---|---|---|---|
| Per machine, once | Project Maya, dsx | drafter on or off for the install | calibration run: drafter vs none, keep if >5% faster |
| Per sequence and per step | pocket-engine | which sequences' n-gram matches count as guesses; whether the step verifies at all | per-sequence acceptance EMA; batch quorum |
| Per step, live | qfnx | speculative step or plain step | windowed spec ms/token vs plain ms/token, acceptance floor |

## How it works

**Per-machine calibration (Project Maya).** Maya ships with `--dspark none` and only enables DeepSeek's DSpark
drafter after `tools/calibrate_ds4.py` has timed decode with and without it on the actual machine; the drafter is
kept only if it is more than 5% faster (`MIN_GAIN = 0.05` in `tools/calibrate_draft.py`). The stated reason: with
experts on CPU or SSD, "the window's extra experts cost more than the drafts save". dsx adopted the same rule on
2026-10-23 after its own verify-path work showed drafting did not pay with CPU experts.

**Per-sequence self-gating (pocket-engine, `src/sched.rs`).** Prompt lookup proposes drafts whenever the last n-gram
appears earlier in the context. On repetitive text short n-grams match all the time but their continuations rarely
do. Two rules fix that:

1. Each sequence keeps an EMA of how many lookup drafts it gets accepted per verification. Its matches count as real
   guesses only while that EMA is at least 0.5 tokens per step; a sequence that has fallen below retries after 16
   steps.
2. A step verifies only when `2 * guessed >= drafting`, that is, at least half the drafting sequences have a real
   guess. Otherwise the whole batch decodes plainly. One sequence's guess used to force the entire step to verify,
   and verification saves a recurrent state per draft token (about 24 MB per draft token on 9B).

**Live governor (qfnx, `spec_policy.rs`).** Per step the engine chooses `Spec` or `Plain`:

- Speculative cost = `sum(ms) / sum(tokens)` over a decaying window (decay 15/16 per step, about 16 steps).
  Acceptance = `sum(accepted) / sum(drafted)` over the same window.
- Plain cost = EWMA of plain step times, alpha 0.1.
- Pause speculation when spec cost > 1.05x plain; resume below 0.97x (hysteresis). Timing may pause speculation
  only after at least 6 timed speculative steps.
- Fall back to plain while windowed acceptance is below `--spec-min-accept` (default 0.3).
- While plain, re-probe with a burst of `probe_steps = 4` speculative steps after `probe_every = 32` tokens; the gap
  doubles after each probe that does not resume speculation, up to `probe_max = 512`, and resets at every new
  request, because acceptance depends on the text. The burst's totals replace the speculative estimates.
- While speculating, take one plain step every `plain_refresh = 512` tokens to keep the plain timing current.
- Ignore the first 2 samples of each kind (graph capture, cache warm-up) and any step slower than 4x the expected
  time (graph capture of a new shape, a stall).
- The MTP cache is updated on plain steps too, so switching kinds at any token is exact.
- `--no-spec-fallback` (`adaptive: false`) speculates on every step, for benchmarking raw speculation.

## Why it fits the hardware and the model

The cost of a verify row is what varies. On a dense model fully in VRAM a 5-token verify reads the same weights as
one token, so drafting nearly always wins. On an MoE with experts on the CPU or SSD each extra row touches more
distinct experts (about 1.8x for two tokens on DeepSeek-V4.1 in dsx), and those experts are paid at host RAM or
NVMe speed. On a hybrid (Gated DeltaNet) model, verification also has to save or replay recurrent state per draft.
The model and the text decide acceptance: qfnx's MTP-1 head accepts 89% teacher-forced on Qwen3.8-Flash-Next, while
pocket-engine's lookup drafts on a 20-word-vocabulary load test accept almost nothing.

## Results

**qfnx, Qwen3.8-Flash-Next 177B on 2x RTX 3090 + i7-12700K (live 21-request suite on the test machine, q8 KV, 131K context).**
The first governor averaged each step's ms/token. It paused MTP for 8,072 of 12,095 tokens (67%), giving 69.97
tok/s median decode, below Strata's 82.97. With `--no-spec-fallback` the same build reached 96.19 tok/s median (peak
92.32 tok/s at 3.43 tokens/step in the v1 run). After the ratio-of-sums rewrite, the v2 live run kept MTP-4 on for
all 3,721 speculative steps at 3.15 tokens/step (that run's engine decode was 142.95 tok/s, with other changes in
the same release). On a synthetic model with 0% acceptance, bench gave 329 tok/s with the governor, 339 with
`--spec none` and 72 always speculating, so the governor costs about 3% when drafting is useless.

**pocket-engine, Qwen3.5-9B Q4_K_M on an RTX 5090.** Before the fix `--ngram` cost 9-30% at 8-16 requests on the
load test. After it, the load test runs as without `--ngram`, a single copy-heavy prompt is still 3.6x faster, and
16 copy-heavy requests at once doubled from 2,500 to 5,000 tok/s (figures from the [revision omitted] commit message; the
transcript shows the 16-request case first measured flat and fixed in the same commit after the verify-row cap was
examined).

**Project Maya** reports about 1.85x decode on one GPU with every expert in GPU memory (Maya-S on a Ryzen AI Max),
drafting slower than none on a V100 with 64 GB RAM, and one RTX 3090 with 64 GB RAM at 4-5 tok/s faster with
`--dspark none`. dsx's own DSpark on MI325X measured 1.2-1.7x greedy on code and math and about 1.0x on prose.

**Undertow (Apple Silicon NVMe-bound MoE, Qwen4-35B-A3B).** On an Apple M5 (1024 SSD cache slots), fixed draft depth 3 was the slowest setting across every domain (`14.3 / 13.8 / 12.8 tok/s` on code / RU / EN) because verifying 4 tokens expanded unique experts per step from `449-535` to `550-710` and disabled `L -> L+1` prefetch. An online coordinate-descent tuner over `drafts in {0..3}` and prefetch depth `K` using paired 8-step blocks, ratio-of-sums `ms/tok`, and a `2*SE` significance gate (keeping MTP KV synced via a MoE-free pass when `drafts = 0`) reached `14.7 / 15.3 / 13.9 tok/s` (`+3% / +11% / +8%` vs fixed depth 3, within `1-4%` of hand-tuned per-machine optima). In multi-slot serving on M3 Ultra (`--spec-max-b 1`), MTP beats batched rows only for a lone request (`+12%` in RAM `75.5 vs 67.5 tok/s`, `+38%` at 1024 cold NVMe slots `24.6 vs 17.8 tok/s`), while batched rows win from `B >= 2` (`B=2` RAM `110.3 vs 68.6 tok/s`, NVMe `21.1 vs 18.4 tok/s`; `B=4` RAM `103.7 vs 58.0`, NVMe `19.6 vs 14.4`).

## Tradeoffs and pitfalls

- **Average ratios, not ratios of averages.** A step that accepts nothing costs the same time for 1 token as a good
  step does for 5. Averaging per-step ms/token lets those steps dominate and switches speculation off while it is
  clearly winning. Use `sum(ms) / sum(tokens)` over a window.
- **Validate auto-fallback against live acceptance.** qfnx's misfire was invisible in offline numbers (89% MTP-1
  acceptance); it showed up only as a median decode below the competitor. Always A/B the governor against
  always-on (`--no-spec-fallback`) on real traffic.
- **Exclude graph-capture steps.** The first steps of a new shape include CUDA graph capture and look like
  catastrophic speculation; drop warm-up samples and outliers.
- **Reset probes per request.** Acceptance belongs to the text, so a backoff learned on one prompt should not
  suppress drafting on the next.
- **One sequence must not force a batch to verify.** In a continuous batch the verify decision is per step;
  pocket-engine needs a quorum so that a single guess does not make every sequence pay the verify cost.
- **Check the other caps.** After the pocket-engine gate went in, 16 concurrent copy requests still showed no gain
  (2,011 vs 2,015 tok/s) because the verify-row cap had been tuned for MTP acceptance; see
  [verify-rows-in-weight-bound-regime](<./verify-rows-in-weight-bound-regime.md>).
- **A static calibration goes stale.** Maya's and dsx's per-machine gate ignores text and load; it is the right
  tool when the machine dominates (CPU or SSD experts), not when acceptance swings within a conversation.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [mw00/project-maya](<https://github.com/mw00/project-maya>)
- [nik1t7n/undertow](<https://github.com/nik1t7n/undertow>) — [Citation 1](<https://github.com/nik1t7n/undertow>), [Citation 2](<https://github.com/nik1t7n/undertow/blob/main/docs/decisions.md>)

## Related techniques

- [Per-step draft/verify length from acceptance estimate and profiled cost curve](<./cost-model-per-step-draft-length.md>)
- [Spend spare weight-bound step capacity on verify rows](<./verify-rows-in-weight-bound-regime.md>)
- [Prompt-lookup (n-gram) speculative drafting](<./prompt-lookup-ngram-drafting.md>)
- [Confidence-based early stop of drafting](<./confidence-early-stop-drafting.md>)
- [Speculative verify through multi-token decode kernels with a cost gate](<./verify-on-multitoken-decode-kernels.md>)
- [Native MTP-layer self-speculation chained for multiple drafts](<./native-mtp-chained-self-speculation.md>)
- [Combining context-lookup drafts with a model drafter](<./hybrid-lookup-plus-model-drafter.md>)
- [Teacher-forced, fixed-placement A/B for numerics-changing changes](<../methodology/teacher-forced-ab-decode-timing.md>)
- [Bitwise-exact multi-slot Metal MoE decode with scalar function-constant 8-row kernels](<../prefill-batching/bitwise-exact-batched-rows-metal-moe-decode.md>)
- [Async Metal MTLIO NVMe streaming of cold MoE experts with F_GLOBAL_NOCACHE on Apple Silicon](<../offload-memory/metal-mtlio-nvme-moe-expert-streaming.md>)

<!-- END GENERATED REFERENCES -->
