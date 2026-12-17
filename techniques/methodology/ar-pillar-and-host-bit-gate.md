---
id: ar-pillar-and-host-bit-gate
name: Compare on the undrafted anchor path, with a host bit gate, sequential arms and a rotated order
category: methodology
secondary_categories:
  - numerics
  - serving-system
summary: On a three-card box the served path is not reproducible at temperature 0 - 80 requests with
  one prompt produced 62 different answer texts, and the time per token followed the text (1.02%
  median spread inside one trajectory, 17.28% across trajectories) - so the anchor for every
  comparison is the undrafted decode path, whose spread is a 0.08% resolution class (sd 0.17%). The
  practice is four things together - anchor on that path, gate the pair on bit-identical output
  (element-wise exact comparison on the host, or an identical answer-text hash on the served path),
  run the arms as sequential process starts with the order rotated instead of in parallel, and
  report the median plus the modes. It is what separates an undecidable patch from an adoptable one
  - an upstream batching change with an expected 0.5-2.2% effect read +7.7% and -6.6% in two pairs
  against an 8.6% spread of one arm against itself, while a -3.10% arm survived 2/2 rounds.
hardware:
  - 3x AMD Instinct MI50 (gfx906, wave64, 32 GB VRAM)
  - host with 256 GB RAM and a RAM disk for the active pack
  - PCIe host-to-device copies, no peer-to-peer between the cards
hardware_features:
  - wave64 execution model
  - one engine process occupies all three cards, so two arms cannot be up at the same time
  - a RAM tier that computes cold MoE experts on the host
  - host all-reduce mailbox instead of a device collective
model_features:
  - MoE routing with 288 routed experts per layer and top-8 selection
  - greedy decode at temperature 0, top_p 1
  - two decode paths in one engine - an undrafted path and a served path with a drafter
models:
  - GLM-5.3-Flash (IQ2_S tier)
bottleneck: measurement
related:
  - trajectory-gate-bit-exact-ab-comparison
  - interleaved-paired-ab-order-swap
  - steady-state-median-step-reporting
  - exclusive-gpu-lock-idle-check
  - golden-reference-kernel-parity-gates
  - bitwise-exact-switch-sets
  - ab-harness-build-isolation
  - serving-throughput-accounting-rules
  - dead-end-map-of-killed-levers
projects:
  - project: other:project-maya
    status: default
    date: 2026-12-11
    result: "Undrafted decode path as the anchor - 29.458 ms per token (33.9 t/s) at a short prompt
      with sd 0.17% inside a 0.08% resolution class, 45.222 ms per token at a 131,053-token prompt;
      the served path on the same box measured 19.559 and 33.641 ms per token on the same two prompts
      and is reported separately, never as the anchor"
  - project: other:project-maya
    status: default
    date: 2026-12-09
    result: "Why the served path is not the anchor - 8 processes x 10 requests (4 discarded, 6
      measured) with one 84-token prompt at temperature 0 and top_p 1 produced 62 distinct answer
      texts over 80 requests; grouped by text, the spread is 1.02% median inside one trajectory (max
      1.78%) and 17.28% across trajectories (19.123-22.681 ms per token), per-process medians
      20.093-22.015 ms (8.92% over processes)"
  - project: other:project-maya
    status: default
    date: 2026-12-09
    result: "Modal values next to the median - the distribution is bimodal (fast ~19.6 ms, slow
      ~21.9 ms per token) and the position medians drift from 19.93 to 21.86 ms inside a process, so
      a single mean describes neither operating state; the rule is to report the median and the two
      modes, and to call an arm slower only when both modes move"
  - project: other:project-maya
    status: rejected
    date: 2026-12-09
    result: "Upstream patch that batches two window kernels per layer, expected 0.1-0.5 ms per token
      (0.5-2.2%): pair 1 -1.55 ms (-6.6%), pair 2 +1.67 ms (+7.7%), and two processes of the same
      reference arm 1.86 ms (8.6%) apart - the sign of the effect is not decidable at this spread, so
      the patch stayed out of production; the expected size is smaller than the spread of one arm
      against itself"
  - project: other:project-maya
    status: default
    date: 2026-12-09
    result: "A -3.10% arm is above the band and survives - 27.920 -> 27.056 ms per token (-0.865 ms)
      on the undrafted pillar, 2/2 rounds, all five request positions -0.82 to -0.87 ms, answer-text
      hash identical in 10/10 requests, 6 process starts per arm with the order rotated"
  - project: other:project-maya
    status: default
    date: 2026-12-04
    result: "Three candidate arms of ~0.1% at the anchor - 32.541 -> 32.533 ms (-0.025%), 32.530 ->
      32.502 ms (-0.086%), 32.531 -> 32.507 ms (-0.074%, 6/6 without overlap of the two ranges); the
      third was adoptable, the first two were not separable, and the same protocol produced both
      verdicts"
  - project: other:project-maya
    status: default
    date: 2026-12-09
    result: "Kernel-level arms in one binary - five variants, three interleaved rounds, 60 calls per
      arm per graph, per-arm parity against its own baseline: 15/15 bit-identical, and the rank
      holds on a loaded card (-2.9% and -31.6% in 3/3 rounds with the same sign) while the absolute
      times do not - they are indicative only"
lineage:
  origin: The anchor discipline, the discard counts and the rotation are this project's own
    operating protocol on gfx906; it was tightened after an A/A sweep on the served path showed that
    the spread is an answer-content effect and not system noise. The bit gate follows from the same
    project's rule that two arms must produce the same values before their times may be compared.
    The general ideas of interleaved A/B with order swap, of reporting a steady-state median and of
    an exclusive GPU lock are prior art in the related entries; the combination used here - a
    drafter-free anchor path plus a host-side exact-comparison gate plus sequential rotated process
    starts - is this project's own.
  credit:
    - Bman0815 (@Bman0815, Project Maya MI50 measurements)
    - DeepSeek V4.1 Flash (1017), entry drafting from measured data
  confidence: high
  source_urls:
    - https://github.com/mw00/project-maya
---

> Drafted by an AI agent (DeepSeek V4.1 Flash, build 1017) from measured results; every number
> is traceable to the source data, and a human reviewed the text before submission.

## What it does

An engine that serves with a drafter has two decode paths in one binary: the served path (drafter
plus verify window) and a plain, undrafted path that walks one row through all layers. Both are
correct, both are fast enough to look like the same machine, and only one of them is reproducible.
On a three-card GLM-5.3-Flash box the served path answered the same prompt at `temperature=0` and
`top_p=1` with **62 different answer texts over 80 requests**, and the time per token followed the
text: **1.02% median spread inside one trajectory** (max 1.78%), **17.28% across trajectories**
(19.123-22.681 ms per token). The undrafted path on the same box has a **0.08% resolution class**
(sd 0.17%).

The technique is to make that difference part of the protocol rather than a surprise:

1. **Anchor on the undrafted path.** Every change is judged against it; the served path is reported
   next to it as a second, labelled number, never as the anchor.
2. **Gate the pair on values, not on time.** Both arms must produce bit-identical output - an
   element-wise exact comparison on the host for a kernel, an identical answer-text hash for the
   served path. A pair whose values differ is reported as not comparable, whatever the clock says.
3. **Sequence the arms, rotate the order.** One engine process occupies all three cards, so two arms
   cannot be up at the same time; the arms are separate process starts and the order is rotated
   between rounds so that drift cannot sit on one arm.
4. **Report the median and the modes.** The distribution is bimodal; a single mean describes
   neither operating state.

What it buys, measured on the same box: an upstream batching patch with an expected effect of
0.5-2.2% read **-6.6% in one pair and +7.7% in the next**, with two processes of the same reference
arm 8.6% apart - not decidable, and it stayed out of production. A **-3.10%** arm survived 2/2
rounds with an identical text hash in 10/10 requests and was adopted. The protocol did not make the
engine faster; it decided which of two patches was real.

## How it works

### The anchor: the undrafted path, with its own number

The anchor is the same model read end to end without the drafter: one row through every layer, 200
answer tokens, `temperature=0`, gate checked per process. On the current build it measures **29.458
ms per token (33.9 t/s) at a short prompt**, sd 0.17%, resolution class 0.08%, and **45.222 ms per
token at a 131,053-token prompt**; the served path measures 19.559 and 33.641 ms per token on the
same two prompts. Both paths carry their name in every row of a result table, because a table that
says only "ms per token" mixes two different machines.

The anchor is not chosen for speed - it is chosen because the drafter's acceptance depends on the
text, and the text is what varies between processes on this box. A change that only exists after
the verify window cannot be measured against the undrafted path at all, and the report has to say
so instead of quietly switching paths between before and after.

### The gate: exact values, computed on the host

Two forms, one rule - a pair is comparable only when the values match:

```
kernel change        both arms write their output arrays; the harness compares them element-wise
                     on the host, exact equality, no tolerance, and reports "differing=0"
                     16 positions x 154,880 logits was the logit gate of the served arm;
                     a 4,096 / 1,365 / 2,731-value tensor gate was used for the kernels
served path          both arms must produce the same answer-text hash; otherwise the pair is
                     reported as "not comparable (trajectory)" and no number is published
```

The exact comparison is cheap and it is the only thing that makes a fast arm meaningful: a kernel
that wins 3% while changing one ULP is a different computation, and the difference has to be paid
for in a quality gate (KL) before it counts. A text hash is weaker than a logit dump - two texts can
be equal while the arithmetic differs - so it is used as a validity gate for the served path, not as
a quality proof.

### Sequential arms with a rotated order

The start guard of the box takes a file lock, checks for a foreign engine's VRAM, asserts the slot
count and only then starts. That is what makes the arms sequential by construction: a second engine
would either be refused or silently share the cards, and a shared card makes both numbers worthless.
Within that constraint the arms are started in **rotated order** - round 1 A then B, round 2 B then
A - so a drift of the machine over the session cannot sit permanently on one arm.

Two discard rules go with it, and both must be declared:

```
engine-level arm    6 process starts per arm, 4 discarded requests and 1 measured request
                    per process, 200 tokens, temperature 0
kernel-level arm    all variants in ONE binary, 3 rounds with rotated order, 60 calls per arm
                    per graph, the first call of a process discarded, per-arm parity against
                    its own baseline line
```

The single binary matters for the kernel case: rebuilding between arms moves the comparison into
the build, and the per-arm control line catches the case where a rebuild changed the baseline more
than the patch changed the arm.

### The canon band as a health window

Before the first arm, the fresh process must answer a fixed short prompt with the answer text that
belongs to that configuration - the canon of that path. A stale server answers `/health` with 200
and a correct slot count and still returns the canon of the *other* configuration, which happened on
this box and invalidated a whole run's premise. A run whose canon differs from the recorded one for
its path is unhealthy: restart, do not measure.

The band has a second use. Because the same prompt on the served path lands in one of two
trajectories, the *set* of texts a path produces is itself the health signal - a run that suddenly
lands in a text family the build never produced before is telling you that something changed that
was not in the patch.

### Median and modes

Grouping 80 requests by answer text showed 62 groups: fast (~19.6 ms per token), slow (~21.9), and a
stable middle (20.69-20.88, spread 0.92%). Inside a group the spread is about 1%. So the useful
report is a median per group, and the decision rule that follows from the data is: **if both modes
move in the same direction, the arm is slower; if only the median moves, the arm changed the mix of
trajectories, not the speed of a token.**

The position medians inside a process drift as well (19.93 ms at the first measured position, 21.86
at the third), so there is no stable process mean to report either.

## Why it fits the hardware and the model

Three properties of this box produce the effect, and the protocol follows from them:

- **A drafter in front of the decode step** turns a kernel-level change into a change in what is
  drafted, and the draft acceptance then depends on the text. The undrafted path has no such loop.
- **A RAM tier that computes cold experts on the host** makes the work per token depend on which
  experts the text happens to route to, so two different texts are two different workloads.
- **No peer-to-peer between the cards**, so cross-device work crosses the host and the order of that
  work is part of the trajectory rather than a fixed cost.

None of this is specific to gfx906 - it is specific to any engine whose answer text changes the work
per token. What *is* specific here is the size: the resolution class of the anchor (0.08%) is one to
two orders of magnitude smaller than the spread of the served path (8.6-17.28%), and that ratio is
the reason the anchor exists.

## Results

| project | variant | conditions | result |
|---|---|---|---|
| maya | undrafted anchor, short prompt | 3x MI50, T=0, 200 tokens, 6 starts per arm | 29.458 ms/token (33.9 t/s), sd 0.17%, class 0.08%; canon text hash per process |
| maya | undrafted anchor, long prompt | 131,053-token prompt, T=0 | 45.222 ms/token; served path 33.641 ms/token; same answer text in 12/12 |
| maya | served path determinism | one 84-token prompt, 80 requests, T=0, top_p 1 | 62 distinct answer texts; 1.02% inside a trajectory (max 1.78%), 17.28% across (19.123-22.681 ms); bit-exact no - that is the finding |
| maya | per-process medians | same data, 8 processes | 20.093-22.015 ms/token, 8.92% over processes; position medians drift 19.93 -> 21.86 |
| maya | three arms at ~0.1% | 6 starts per arm, order rotated | 32.541 -> 32.533 ms (-0.025%), 32.530 -> 32.502 (-0.086%), 32.531 -> 32.507 (-0.074%, 6/6 non-overlapping); text hash identical per arm |
| maya | upstream batching patch, expected 0.5-2.2% | 2 pairs, 2 processes per arm | pair 1 -1.55 ms (-6.6%), pair 2 +1.67 ms (+7.7%); same arm against itself 1.86 ms (8.6%) -> not decidable, rejected; text hash not used as a gate in this run |
| maya | -3.10% arm at the pillar | 2 rounds x 5 positions, text hash gate | 27.920 -> 27.056 ms/token, 10/10 identical text (bit gate passed), adopted |
| maya | kernel arms in one binary | 5 variants, 3 interleaved rounds, 60 calls per arm | 15/15 parity bit-identical; rank stable on a loaded card (-2.9%, -31.6% in 3/3), absolute times indicative |

## Tradeoffs and pitfalls

- **A process-level A/A is not a noise floor.** Read as noise it was an 8.6-17% band, and every
  later gain below it would have been cancelled as "inside the noise". The band was content, not
  measurement - which is why the anchor had to move to the path where content is constant.
- **`/health` 200 is not readiness.** A stale server passed the health check and the slot assertion
  and returned another configuration's canon. The canon comparison before the first arm is the
  check that catches it.
- **Two pairs are not enough for a small effect.** The upstream patch flipped sign between pair 1 and
  pair 2. Below roughly 1% an arm needs several pairs with the same sign, not one pair with a small
  difference.
- **Discards must be stated.** Four discarded requests per process for an engine arm, the first call
  of a process for a kernel arm - without the count the medians are not reproducible.
- **The gate is a validity gate, not a quality gate.** It says nothing about which arm is more
  accurate; a bit-exact change is a special case of "same computation", and a change that is not
  bit-exact needs its own KL measurement.
- **The rank survives a busy card, the absolute times do not.** Interleaved rounds on a loaded box
  give a usable ordering; quoting the microseconds from such a run as a kernel time does not.
- **The anchor is a moving number.** It is re-measured on the current build before it is used
  (29.458 ms today against 32.5 ms earlier in the month); an anchor copied from an older report is a
  build comparison in disguise.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [mw00/project-maya](<https://github.com/mw00/project-maya>)

## Related techniques

- [Trajectory gate (compare only A/B arms that produced the same answer text)](<./trajectory-gate-bit-exact-ab-comparison.md>)
- [Interleaved paired A/B with order swap and drift reporting](<./interleaved-paired-ab-order-swap.md>)
- [Report steady-state median step, excluding graph-capture steps](<./steady-state-median-step-reporting.md>)
- [Exclusive GPU lock and idle check before benchmarks](<./exclusive-gpu-lock-idle-check.md>)
- [Golden-fixture and CPU-reference parity gates for every kernel](<./golden-reference-kernel-parity-gates.md>)
- [Per-architecture bitwise-exact default switch sets with identity gate](<./bitwise-exact-switch-sets.md>)
- [Build isolation for in-process A/B kits](<./ab-harness-build-isolation.md>)
- [Serving benchmark accounting: one timing boundary, separate counts, labeled evidence](<./serving-throughput-accounting-rules.md>)
- [Dead-end map of measured and killed levers](<./dead-end-map-of-killed-levers.md>)

<!-- END GENERATED REFERENCES -->
