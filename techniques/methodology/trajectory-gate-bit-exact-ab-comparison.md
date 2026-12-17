---
id: trajectory-gate-bit-exact-ab-comparison
name: Trajectory gate (compare only A/B arms that produced the same answer text)
category: methodology
secondary_categories:
  - numerics
  - serving-system
summary: A greedy serving path at temperature 0 is not deterministic across processes - on 3x AMD
  Instinct MI50 the same 84-token prompt produced 62 different answer texts over 80 requests, and the
  time per token followed the text, not the clock. The technique is a gate that makes an A/B
  comparison valid - both arms must produce the identical answer text (matched by a text hash), and
  a pair whose texts differ is reported as not comparable instead of being averaged. Measured spread
  inside one text trajectory is 1.02% median, across trajectories 17.28% (19.12-22.68 ms per token),
  while the arithmetic-pillar reference path varies by 0.08%. Pinning the continuation at the source
  made 24 of 24 requests produce one text hash and cut the block effect to 0.0202 ms (0.09%), which
  is what made a -0.647% gain readable.
hardware:
  - 3x AMD Instinct MI50 (gfx906, wave64, 32 GB VRAM)
  - host with 256 GB RAM, NVMe for the model pack, RAM disk for the active pack
  - PCIe host-to-device copies, no peer-to-peer
hardware_features:
  - wave64 execution model without packed byte arithmetic
  - RAM tier that computes cold experts on the host
  - cross-device copies behind a host all-reduce mailbox
model_features:
  - greedy serving at temperature 0 with top_p 1
  - MoE expert routing with a RAM-resident cold tier
  - promoted experts that stay resident after first use
models:
  - GLM-5.3-Flash (IQ2_S tier)
bottleneck: measurement
related:
  - deterministic-fixed-order-reductions
  - batch-invariance-score-test
  - bitwise-exact-switch-sets
  - ab-harness-build-isolation
  - judge-faithful-timing-replica
  - serving-throughput-accounting-rules
  - interleaved-paired-ab-order-swap
  - latency-budget-atom-balance
projects:
  - project: other:project-maya
    status: default
    date: 2026-12-05
    result: "Text fixation at the source: 6 requests with the same binary, prompt and temperature 0
      produced 5 different answer-text hashes and 20.80-24.62 ms per token (CV 4.27%). With the
      continuation pinned by a flag, 24 of 24 requests produced one text hash, the within-process
      spread fell to 0.10-0.47% and the between-start spread to 0.51%; the ABBA block effect was
      0.0202 ms = 0.09%, and gates read 12/12 and 24/24 valid. One block is 7 min at an MDE of 0.26%"
  - project: other:project-maya
    status: default
    date: 2026-12-05
    result: "Counter-check on the same protocol: a candidate read -0.692/-0.544/-0.710% in three
      blocks, pooled -0.1406 ms = -0.647% with a 95% interval of [-0.817, -0.476]. The number was
      only reportable because both arms carried the same pinned text"
  - project: other:project-maya
    status: default
    date: 2026-12-09
    result: "8 processes x 10 requests (4 discarded, 6 measured) with one 84-token prompt at
      temperature 0, top_p 1, 200 answer tokens on the arithmetic pillar path - 80 requests produced
      62 distinct answer texts. Time per token grouped by answer text - median spread 1.02% inside
      one text trajectory (max 1.78%), 17.28% across trajectories (19.123-22.681 ms per token).
      Per-process medians 20.093-22.015 ms per token, spread over processes 8.92%"
  - project: other:project-maya
    status: rejected
    date: 2026-12-09
    result: "Treating the spread as measurement noise - an A/A sweep across 8 processes was read as
      8.6-17% noise and would have cancelled every later gain below that band. Correlating the slow
      texts against the hardware counters did not identify a hardware cause either - over the 8
      processes host time -0.122, RAM fetches -0.334, promotions -0.216, sclk +0.232 (925-1485 MHz),
      memory clock constant, so the text itself remained the only predictor"
  - project: other:project-maya
    status: default
    date: 2026-12-09
    result: "Where the non-determinism sits: with the host lane off (DEFER_CPU=0) 85% of requests
      follow one trajectory; the remaining ~15% come from the RAM-fetched expert path, whose CPU lane
      computes with a different rounding (LOSSY, defer_post) - ULP-different logits, and the argmax
      flips. Switching the lane off is what makes a measurement arm stable, not a longer warm-up"
  - project: other:project-maya
    status: default
    date: 2026-12-09
    result: "Deterministic anchor on the same path: 3 processes x 6 requests on the TP3 arithmetic
      pillar gave the same text in 18/18 requests, identical fetches per index
      (10.51/6.64/6.05/5.17/7.23/6.64) and a bit-identical placement state - 6/6 requests, 8/8
      fields, 3,889 boundaries, zero differences. The two process pairs read 28.627/28.6735 ms per
      token = 0.16% and 28.003/27.9675 = 0.13%. The trace flag costs 2.8% (27.223 against 28.003)"
  - project: other:project-maya
    status: experimental
    date: 2026-12-09
    result: "Instrument cost paid out of the measured budget: the TP3 profiler alone costs 4.0 ms per
      token (about 470 event records; the profiling arm reads ~35.5 instead of ~29.5 ms), so a 4%
      claim and the profiler cannot be in the same arm. The corrected phase sum put the collective at
      9.236/9.129/5.106 ms per token (102.6/101.4/56.7 us per sync), not the 25 ms that the earlier
      reading implied, and member 0 was the one that set the token clock - it waited least in the
      collective (57 against 102 us) and paid it in fetch wait (6.5 against 4.0 ms)"
  - project: other:project-maya
    status: experimental
    date: 2026-12-09
    result: "Window profiler epilogue: the host checkpoints and event harvest per member cost +3.5 ms
      and stay behind a flag, off by default; a window measurement that is not paying that price is
      not measuring the same window"
  - project: other:project-maya
    status: default
    date: 2026-12-10
    result: "The gate itself is adopted - a comparison is only reported when both arms produced the
      same answer text, otherwise the pair is labelled not comparable (trajectory). The host lane
      was switched off for the measurement arm so that a text trajectory cannot change underneath
      the measurement"
lineage:
  origin: The trajectory effect was found in this project's own measurement chain - an A/A sweep on
    the arithmetic pillar path was meant to establish the noise floor and instead showed that the
    answer text changes between processes. The gate follows from that finding and from the same
    project's rule that an A/B pair needs equal text to be comparable. The fixation flag, the
    deterministic anchor and the profiler cost were measured on the same path afterwards; the general
    observation that batch-invariant and process-invariant kernels are a separate research field is
    noted in the related entries, the text-hash gate itself is this project's own.
  credit:
    - Bman0815 (@Bman0815, Project Maya MI50 measurements)
    - DeepSeek V4.1 Flash (1017), entry drafting from measured data
  confidence: high
  source_urls:
    - https://github.com/mw00/project-maya
---

## What it does

A serving engine that answers greedily at temperature 0 is often assumed to be deterministic - same
prompt, same model, same output. On this project's GLM-5.3-Flash path on 3x MI50 it is not. Over
80 requests with one fixed prompt the engine produced **62 different answer texts**, and the time
per token tracked the text rather than the machine state - inside one text trajectory the spread was
1.02% (median), across trajectories 17.28% (19.12-22.68 ms per token).

The consequence for measurement is worse than a noisy floor. If an A/B pair compares two arms whose
answers differ, the difference in time per token mixes the change under test with the trajectory the
text happened to land in, and the resulting number is meaningless - but it looks like a number. The
technique is a gate - **both arms must produce the identical answer text (matched by a text hash);
a pair whose texts differ is reported as not comparable instead of being averaged into a result.**

The gate is cheap - hash the answer text, group the requests by hash, report medians per group. It
also turns a nuisance into information, because the per-text spread is itself a small, usable noise
floor (1.02% median, 1.78% max) - much smaller than the cross-trajectory band that a naive A/A
sweep would have produced.

There is a second half: a gate that is only applied after the fact throws most of its pairs away.
Pinning the continuation at the source - a flag that makes the served path continue a fixed text -
turned 24 of 24 requests into one text hash and cut the block effect to 0.0202 ms (0.09%), which is
the difference between a measurement that can resolve 0.3% and one that cannot.

## How it works

### The measurement that produced the rule

8 processes, 10 requests each (the first 4 discarded, 6 measured), one 84-token prompt,
`temperature=0`, `top_p=1`, 200 answer tokens, on the arithmetic pillar path (no drafter). For
every request the answer text was hashed and the token time recorded.

```
process medians (ms per token): 21.665  22.015  20.833  21.646  21.512  21.486  21.595  20.093
median of process medians 21.554, spread over processes 8.92%
by answer text: 5bf0d455e7 (8 requests) median 21.880, spread 1.1%
                bcef8388f1 (6 requests) median 20.833, spread 0.9%
                aacf584675 (2 requests) median 22.681, spread 1.78%
                62 distinct texts over 80 requests
inside one trajectory: median spread 1.02%, max 1.78%
across trajectories:  17.28% (19.123-22.681 ms per token)
```

The position medians inside a process drift as well (19.93 at the first position to 21.86 at the
fourth), so there is no stable process mean - there are two operating states, and which one a process
lands in depends on the text it produces.

### The gate

Every A/B pair carries the answer-text hash of both arms. The pair is comparable only if the two
hashes are equal; otherwise the report says *not comparable (trajectory)* and names the two texts.
For the measurement arms the host lane was switched off so that the text trajectory cannot move
underneath the run, and the arithmetic pillar path (spread 0.08%) stays the reference for the
resolution of every comparison.

### Pinning the text instead of hoping

The gate rejects pairs; it does not create them. On the production path (drafter and MTP) the fix is
to pin the continuation: a serve flag saves the continuation of the first request and replays it as
the forced continuation in every later request. Measured on the same binary and prompt:

```
without the flag:  6 requests -> 5 distinct text hashes, 20.80-24.62 ms/token = CV 4.27%
with the flag:     24/24 requests -> 1 text hash
                   within-process spread 0.10-0.47%
                   between process starts 0.51%
                   ABBA block effect 0.0202 ms = 0.09%
                   gate 12/12 and 24/24 valid, 1 block = 7 min, MDE 0.26%
```

The counter-check on the same protocol read -0.692/-0.544/-0.710% over three blocks, pooled
-0.1406 ms = -0.647% with a 95% interval of [-0.817, -0.476]. Before the fixation the same candidate
would have been inside the 4.27% band.

### Where the non-determinism sits

The divergence at temperature 0 is not spread evenly. With the host lane off (`DEFER_CPU=0`) 85% of
requests follow one trajectory; the remaining ~15% come through the RAM-fetched expert path, whose
CPU lane computes with a different rounding (`LOSSY`, `defer_post`). The logits differ in the last
ULP and the argmax flips. That is why "same prompt, same weights" is not enough: the *path* through
the cold tier is part of the model's input.

The same distinction shows up in the size of the band: requests that stay on one trajectory spread
about 1%, requests on different trajectories 17%.

### An anchor that is deterministic

A gate is only useful if some arm is stable enough to be the reference. On the TP3 arithmetic pillar
the text was deterministic in 18/18 requests over 3 processes x 6 requests, with identical fetches
per index (10.51/6.64/6.05/5.17/7.23/6.64) and a bit-identical placement state (6/6 requests, 8/8
fields, 3,889 boundaries, zero differences). The process pairs read 28.627/28.6735 ms per token
(0.16%) and 28.003/27.9675 (0.13%) - a 0.1-0.2% resolution without any gate.

The trace flag that proves this costs 2.8% (27.223 against 28.003 ms per token), so it is used to
validate an anchor, not to measure candidates.

### What the instrument costs

A profiler on this path is not free, and the cost is larger than most of the effect under test. The
TP3 profiler alone costs **4.0 ms per token** - about 470 event records, with the profiling arm
reading ~35.5 instead of ~29.5 ms. A 4% claim cannot be measured in the same arm as the profiler.

The phase sum also corrected two numbers: the collective costs 9.236/9.129/5.106 ms per token
(102.6/101.4/56.7 us per sync), not the 25 ms an earlier reading implied; and member 0 sets the token
clock - it waits least inside the collective (57 against 102 us) and pays for it in fetch wait
(6.5 against 4.0 ms), so a faster collective would only enlarge the idle time of the two faster
cards. The window profiler epilogue (host checkpoints plus per-member event harvest) costs +3.5 ms
and stays behind a flag, off by default.

### What the counters said, and did not say

The slow trajectories were correlated against the hardware counters over the 8 processes - host time
-0.122, RAM fetches -0.334, promotions -0.216, sclk +0.232 (925-1485 MHz), memory clock constant.
With 8 points none of these is significant, and the memory clock never moved - so the text remained
the only predictor and no hardware explanation replaced it.

## Why it fits the hardware and the model

The effect needs three ingredients, and the project has all three - a greedy decode path (so the
answer is decided by the model, not by sampling), MoE routing with a RAM-resident cold tier (so the
work per token depends on which experts the text happens to select), and a host lane that copies
and computes off-card (so copy order and promotions can differ between processes). On a card
without a peer-to-peer path the copies cross the host, which makes the order of cross-device work
part of the trajectory.

## Results

| project | variant | conditions | result |
|---|---|---|---|
| maya | A/A sweep, one prompt | 3x MI50, pillar path, T=0, 200 tokens, 8 processes | 62 distinct answer texts over 80 requests; time per token 19.12-22.68 ms |
| maya | spread grouped by answer text | same data | 1.02% median inside a trajectory (max 1.78%), 17.28% across trajectories |
| maya | per-process medians | same data | 20.093-22.015 ms per token; spread over processes 8.92% |
| maya | arithmetic pillar reference | same binary | 0.08% spread - the resolution a comparison can claim |
| maya | counters vs slow text | 8 processes | host -0.122, RAM fetches -0.334, promotions -0.216, sclk +0.232, mclk constant |
| maya | unpinned production A/B | same binary, prompt, T=0, 6 requests | 5 text hashes; 20.80-24.62 ms per token, CV 4.27% |
| maya | pinned production A/B | same, 24 requests | 1 text hash in 24/24; 0.10-0.47% within, 0.51% between starts, block effect 0.09% |
| maya | counter-check, pinned | 3 blocks | -0.692/-0.544/-0.710%, pooled -0.647% (-0.817 to -0.476) |
| maya | host lane off (DEFER_CPU=0) | production path, T=0 | 85% one trajectory; remaining ~15% from the RAM expert path |
| maya | deterministic anchor | TP3, AR, 3 processes x 6 requests | 18/18 same text; 3,889 boundaries zero diff; 0.16% and 0.13% between processes |
| maya | TP3 profiler | 2 rounds, 1,075 tokens | 4.0 ms per token over ~29.5 ms; collective 9.236/9.129/5.106 ms per token |
| maya | window profiler epilogue | TP3 window | +3.5 ms, default off |
| maya | text-hash gate adopted | all later A/B arms | pairs with unequal answer texts reported as not comparable (trajectory) |

## Tradeoffs and pitfalls

- **A naive A/A sweep hides the effect.** Read as process noise, the band was 8.6-17%, and every
  later gain below it would have been cancelled. The band was not noise - it was the difference
  between two text trajectories.
- **"Temperature 0" is not a determinism guarantee.** The same prompt at `temperature=0` and
  `top_p=1` produced 62 different texts. Determinism has to be checked on the served path, not
  assumed from the sampling parameters.
- **The per-trajectory spread is the usable floor, not the per-process spread.** Grouping by answer
  text turns a 17% band into 1.02% median (1.78% max) - which is what makes small gains measurable
  at all.
- **Gate first, then pin.** A gate alone throws pairs away; pinning alone can hide a real regression
  behind a frozen text. The order that worked was: pin the continuation, then keep the hash gate to
  prove the pin held in both arms.
- **The counter-check must run on the same protocol.** The -0.647% number is only meaningful against
  the pinned block effect of 0.09%; on the unpinned path the same delta is inside the 4.27% band.
- **The anchor's trace costs money.** The trace flag that proves determinism costs 2.8%, and the TP3
  profiler 4.0 ms per token - both are validation instruments, not measurement settings.
- **The counters do not explain it.** Host time, RAM fetches, promotions and the core clock did not
  separate the trajectories, and the memory clock never moved. A plausible hardware story is not
  evidence.
- **Discards must be declared.** The 4 discarded requests per process are part of the protocol;
  without stating them the medians are not reproducible.
- **Two texts can be equal while the paths differ.** The gate compares texts, not states - it makes
  an A/B comparison valid, it does not make the engine deterministic.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [mw00/project-maya](<https://github.com/mw00/project-maya>)

## Related techniques

- [Deterministic fixed-order reductions instead of float atomics](<../numerics/deterministic-fixed-order-reductions.md>)
- [Batching tests compare log-probs alone vs in a batch](<./batch-invariance-score-test.md>)
- [Per-architecture bitwise-exact default switch sets with identity gate](<./bitwise-exact-switch-sets.md>)
- [Build isolation for in-process A/B kits](<./ab-harness-build-isolation.md>)
- [Judge-faithful timing: read-only L2 flush, 2*one - two subtraction, back-to-back replays](<./judge-faithful-timing-replica.md>)
- [Serving benchmark accounting: one timing boundary, separate counts, labeled evidence](<./serving-throughput-accounting-rules.md>)
- [Interleaved paired A/B with order swap and drift reporting](<./interleaved-paired-ab-order-swap.md>)
- [Latency-budget atoms: one card, one window and one name per millisecond](<./latency-budget-atom-balance.md>)

<!-- END GENERATED REFERENCES -->
