---
id: drafter-choice-and-draft-depth
name: Drafter choice before draft width - a heavier drafter, MTP and per-type caps all lose
category: speculative
secondary_categories:
  - serving-system
  - methodology
summary: On 3x AMD Instinct MI50 the drafter's payoff is decided before any width tuning - by which
  drafter runs and how deep it drafts. A heavier 16-row block drafter reached 85.7% acceptance against
  75.4% and cost 31.11 against 20.77 ms per token (+49.8%), because its draft round was 48.4 against
  13.3-15.7 ms. MTP in a second engine gave 1.184x decode at 55.0% acceptance but 60.6 -> 68.4 s end to
  end (+12.9%) on a long prompt with a short answer. Per-request draft caps by text type moved the win
  between cells with a paired mean of +0.010 ms (+0.044 median, 12 of 24 negative) and per-type width
  policy lost 0.85 and 2.54 ms per token in prose; a forced 16-row window lost 18.1%. The block drafter
  at three drafts is the only configuration that pays, and prefilling it is free (+0.07 to +0.23%).
hardware:
  - 3x AMD Instinct MI50 (gfx906, wave64, 32 GB VRAM)
  - host with 256 GB RAM, RAM disk for the active pack, NVMe for the pack
  - PCIe host-to-device copies, no peer-to-peer
hardware_features:
  - wave64 execution model without matrix cores
  - three-stage layer split with the handoff across the host
  - RAM tier for cold experts
model_features:
  - GLM-5.3-Flash (IQ2_S tier), 45 layers, MoE routing
  - DFlash2 block drafter with a confidence head and a three-draft ceiling
  - MTP head available in a second engine
  - greedy serving at temperature 0, top_p 1
models:
  - GLM-5.3-Flash (IQ2_S tier)
bottleneck: latency
related:
  - dflash-block-diffusion-drafter
  - native-mtp-chained-self-speculation
  - cost-model-per-step-draft-length
  - verify-window-by-batch-size
  - speculation-on-off-governor
  - fused-sharded-draft-head-topk
  - two-rows-per-wave-drafter-body-gemv
  - pipeline-parallel-layer-split
  - trajectory-gate-bit-exact-ab-comparison
projects:
  - project: other:project-maya
    status: rejected
    date: 2026-12-08
    result: "a second, heavier 16-row block drafter at 85.7% acceptance: 31.11 ms per token against
      20.77 ms for the production drafter at 75.4% - +49.8% time for +10.3 points of acceptance, better
      in 7 of 8 domains but never at the token level; its draft round was 48.4 ms against 13.3-15.7 ms,
      52% of the round, and moved 2,578 MB at 53.3 GB/s, 6.9% of the 775 GB/s deck, at 0.36-0.91
      drafts per token"
  - project: other:project-maya
    status: rejected
    date: 2026-12-08
    result: "forced 16-row window on that drafter (minimum 15 kept drafts), ABBA against the default:
      31.68 -> 37.42 ms per token (+18.1%), 8 of 8 domains worse (prose_de 43.80 -> 60.53, +38.2%);
      verify 44.4 -> 83.8 ms for +0.61 tokens per round, i.e. 64.6 ms per additional token against a
      31.7 ms average, because the block's usable depth is 5-6 rows"
  - project: other:project-maya
    status: rejected
    date: 2026-12-08
    result: "per-request draft ceiling by text type (prose 2, code/math/agent 3, summarize/refactor 4),
      8 domains x 3 runs: 21.19 (fixed 3), 21.45 (second fixed arm), 21.47 (policy) ms per token;
      paired policy minus fixed 3 median +0.044, mean +0.010, 12 of 24 cells negative, against an A/A
      floor of +0.179 median and +0.151 mean - a redistribution between cells, not a gain"
  - project: other:project-maya
    status: rejected
    date: 2026-12-10
    result: "width policy per text type (prose 2, code 4) on the pipelined production path, 4 domains x
      4 widths x 6 runs in one process: against fixed 3, code_python -0.95 (6/6) and code_cpp -1.19
      (5/6) but prose_de +0.85 (0/6) and prose_en +2.54 (0/6); against the default width 4 the code
      cells moved +0.00 and the prose cells +0.74 and +1.80 - the expected prose gain had the wrong sign"
  - project: other:project-maya
    status: experimental
    date: 2026-12-10
    result: "draft round of the heavier drafter as a function of the window: draft_ms = 1.88 + 3.02 *
      n_max, 48.05 / 20.41 / 17.30 / 13.88 / 12.53 ms at 15 / 7 / 5 / 4 / 3 drafts; width 16 -> 8 -> 6
      -> 5/4 gave 33.77 -> 23.78 -> 23.45 -> 22.70 ms per token (paired -9.98 to -11.07 ms, -29.6 to
      -32.8%) at acceptance 83.6 -> 88.5% and 2.90 -> 2.66 tokens per step; the production path already
      ran 3,656 of 3,656 rounds at exactly 3 drafts, 8.05 ms draft and 20.27 ms per token"
  - project: other:project-maya
    status: rejected
    date: 2026-12-08
    result: "the same window width tuned under tensor-parallel-3: width 4 gave a median -4.96 ms per
      token (-12.8%) over three runs (3/3), the best of five settings (34.33 against 38.83 ms for the
      default, 37.55 at cut 0.95, 38.02 at cut 0.85, 39.49 at width 5, 45.23 at width 6), and the draft
      cost 6.9 ms per round at 3 or fewer drafts against 12.5 ms at 5-7 - but it was not adopted because
      the production layout is layer-split, where the same width already runs"
  - project: other:project-maya
    status: default
    date: 2026-12-06
    result: "prefill price of the drafter at 439, 16,430 and 82,032 prompt tokens: prefill 5,361.2 against
      5,357.6 ms, 49,079.1 against 49,120.2 ms and 233,346.1 against 232,812.5 ms, i.e. +0.07, -0.08 and
      +0.23%; decode 24.49 against 33.40, 34.21 against 41.34 and 35.99 against 45.63 ms per token at
      acceptance 48.4, 35.1 and 38.6% - nothing is paid in prefill, 8-10 ms per token is won in decode"
  - project: other:project-maya
    status: rejected
    date: 2026-11-23
    result: "MTP multiplier in a second engine (32k salt, 248 decode tokens, temperature 0): 29.11-29.38
      t/s plain against 34.68 and 34.65 t/s with MTP = 1.184x at 55.0% acceptance and mean length 2.65,
      but 60.6 -> 68.4 s end to end (+12.9% wall time) on a long prompt with a short answer, and a
      drafter on the CPU fell to 11.6-11.75 t/s - MTP is a short-prompt lever"
  - project: other:project-maya
    status: experimental
    date: 2026-11-23
    result: "acceptance time series from the production log: 12,016-token prompt 41.0 t/s with 22 of 51
      drafts accepted (43.1%), 32,520-token prompt 48.9 t/s with 139 of 298 (46.6%), suffix drafts 25 of
      31 (80.6%) over 11 windows; the same production window moved 50,296.5 MB of file-tier reads and
      55,941.7 MB from the OS with 747 major faults, about 1.56 GB/s over 35.8 s"
  - project: other:project-maya
    status: experimental
    date: 2026-12-07
    result: "acceptance per domain over 8 domains x 4 arms x 3 runs, 200 tokens, T=0: the Q4 drafter
      measured 74.7% (61.7 prose_de to 84.5 refactor) and 18.95-26.03 ms per token, a 37% span; Q8 moved
      the result by -1.7%; MTP reached 93.4% acceptance but 24.46 ms per token at 1.93 tokens per step,
      54.5 t/s at best; Q8 against Q4 ranged +5.6% (agent_loop) to -2.5% (prose_en)"
lineage:
  origin: This entry is the project's own measurement chain on three MI50 cards. It exists because the
    drafter on this rig was first improved by adding accuracy - a heavier block drafter, more verified
    rows, per-text-type caps - and every one of those lost to the smaller drafter at three drafts. The
    MTP comparison comes from a second engine in the same fleet where a native MTP head was the only
    drafter available.
  credit:
    - Bman0815 (@Bman0815, Project Maya MI50 measurements)
    - DeepSeek V4.1 Flash (1017), entry drafting from measured data
  confidence: high
  source_urls:
    - https://github.com/mw00/project-maya
---

## What it does

Speculative decoding is usually tuned at the window: how many rows to verify, where to cut. On this rig
that tuning is nearly exhausted - the production path runs a four-row window with a confidence cut and a
floor of one kept draft, and the whole policy change was worth 20.230 -> 19.769 ms per token. What
actually decides whether the drafter pays is the choice made before the window exists: **which drafter
runs and how deep it drafts.**

The measurements point one way. A heavier, more accurate drafter is slower at the token level even when
it is right more often; MTP in a second engine multiplies decode throughput but loses on wall time for
long prompts with short answers; and policies that size the draft per request or per text type move the
win between cells without adding any. The configuration that survives is the small block drafter capped
at three drafts - which is also what the production path already runs - and its prefill price is zero.

The decisive numbers: the heavier 16-row drafter reached **85.7% acceptance against 75.4%** and cost
**31.11 against 20.77 ms per token (+49.8%)**, because its draft round was **48.4 against 13.3-15.7 ms**
and it moved 2,578 MB at 53.3 GB/s, **6.9% of the 775 GB/s deck**. Forcing its window to 16 rows cost
another **+18.1%**. The per-request cap by text type was neutral at the mean (**+0.010 ms**, 12 of 24
cells negative) and the per-type width policy lost **0.85 and 2.54 ms per token** in prose.

## How it works

### Why a more accurate drafter loses

Acceptance is not the objective; accepted tokens per millisecond is. The heavier drafter buys 10.3
points of acceptance with a draft round nearly four times as long, and the round is already the dominant
term. Measured over 8 domains, 3 runs each:

```
                             production drafter    heavier 16-row drafter
acceptance                   75.4%                 85.7%
ms per token                 20.77                 31.11
draft round                  13.3-15.7 ms          48.4 ms
draft round share            -                     52% of the round
draft bytes moved            -                     2,578 MB at 53.3 GB/s (6.9% of 775 GB/s)
drafts per token             -                     0.36-0.91
```

It won in 7 of 8 domains and still lost 49.8% of time, because a draft round that costs 48.4 ms cannot
be repaid by ten points of acceptance when each verified row costs about a decode step. For reference,
plain decode on the same rig measured 32.38 ms per token, so the heavier drafter's 31.11 ms is barely
ahead of not drafting at all.

The same drafter's round scales linearly with the number of drafts offered:

```
draft_ms = 1.88 + 3.02 * n_max
n_max        15      7       5       4       3
draft_ms     48.05   20.41   17.30   13.88   12.53
```

Narrowing it from 16 to 8, 6 and 5/4 rows gave 33.77 -> 23.78 -> 23.45 -> 22.70 ms per token (paired
-9.98 to -11.07 ms, -29.6 to -32.8%) at acceptance 83.6 -> 88.5%, with tokens per step falling 2.90 ->
2.66. But the production path already ran **3,656 of 3,656 rounds at exactly 3 drafts**, 8.05 ms of
draft and 20.27 ms per token, so the curve only confirms the ceiling that is already in place.

### Forcing the window open

If the drafter's usable depth is 5-6 rows, a minimum-draft setting that forces 15 cannot help. Measured
ABBA against the default: **31.68 -> 37.42 ms per token (+18.1%)**, 8 of 8 domains worse, prose_de
43.80 -> 60.53 (+38.2%). The phase split explains it - the draft round barely moved (48.5 -> 47.6 ms)
while verify went 44.4 -> 83.8 ms for **+0.61 tokens per round**, i.e. **64.6 ms per additional token**
against a 31.7 ms average. The fitted verify cost was `14.0 + 2.36*kept + 13.56*acc`.

### Sizing the draft per request or per text type

Two attempts, both neutral or negative:

- **Per-request ceiling** (prose 2, code/math/agent 3, summarize/refactor 4), 8 domains x 3 runs:
  21.19, 21.45 and 21.47 ms per token for fixed 3, a second fixed arm and the policy. Paired policy
  minus fixed 3: median +0.044, mean +0.010 ms, 12 of 24 cells negative, against an A/A floor of +0.179
  median and +0.151 mean. Per cell: prose_de -0.82, summarize -0.66, refactor -0.22, agent_loop -0.74,
  code_python -0.25, code_cpp +0.37, math_step +0.11, prose_en +0.93.
- **Width policy on the pipelined path** (prose 2, code 4), 4 domains x 4 widths x 6 runs: against
  fixed 3, code_python -0.95 (6/6) and code_cpp -1.19 (5/6), but prose_de +0.85 (0/6) and prose_en
  +2.54 (0/6). Against the default width 4 the code cells moved +0.00 and the prose cells +0.74 and
  +1.80.

Both policies need a text-type decision before decoding, and both fail because the effect is smaller
than the per-cell spread. The reason is visible in the acceptance data: over 8 domains the same Q4
drafter measured **74.7% (61.7 prose_de to 84.5 refactor)** and **18.95-26.03 ms per token**, a 37%
span, while Q8 against Q4 ranged **+5.6% (agent_loop) to -2.5% (prose_en)**.

### MTP in a second engine

The same fleet runs a second engine whose only drafter is a native MTP head. It multiplies decode
throughput - **29.11-29.38 t/s plain against 34.68 and 34.65 t/s, 1.184x**, at 55.0% acceptance and mean
length 2.65 - and loses on wall time for the workload that matters: **60.6 -> 68.4 s (+12.9%)** on a
long prompt with a short answer. The step accounting is the reason: 77.2 ms per speculative step for
2.68 tokens against 34.2 ms for a plain step, a factor of 2.26, which leaves a 1.184x multiplier. A
CPU-side drafter in the same engine fell to 11.6-11.75 t/s, and the speculative path itself cost 14.9%
of prefill. Energy per token improved by 4.9% (6.42 against 6.75 W·s).

MTP is therefore a short-prompt lever, not a replacement for the block drafter.

### The one width win that did not transfer

On the tensor-parallel-3 layout, width 4 with the cut was worth **-4.96 ms per token (-12.8%)** over
three runs (3/3), the best of five settings: 34.33 against 38.83 ms for the default, 37.55 at cut 0.95,
38.02 at cut 0.85, 39.49 at width 5 and 45.23 at width 6. The draft cost 6.9 ms per round at 3 or
fewer drafts against 12.5 ms at 5-7. It was not adopted, because the production layout is layer-split
and the same width already runs there; the tensor-parallel number is a pillar result, not a serving
configuration.

### Prefill pays nothing

At 439, 16,430 and 82,032 prompt tokens the drafter's prefill was within noise of plain decode -
5,361.2 against 5,357.6 ms, 49,079.1 against 49,120.2 ms and 233,346.1 against 232,812.5 ms, i.e.
**+0.07, -0.08 and +0.23%** - while decode gained 24.49 against 33.40, 34.21 against 41.34 and 35.99
against 45.63 ms per token at acceptance 48.4, 35.1 and 38.6%. The drafter is a decode-only lever on
this path, and it costs nothing to keep it loaded for long prompts.

## Why it fits the hardware and the model

Three properties of this box make drafter choice dominate drafter tuning. There is no matrix core on
gfx906, so every extra verified row is CUDA-core work on all three cards rather than a tensor-core
formality. The cards have no peer-to-peer path, so a longer draft round adds cross-device handoffs that
cannot overlap with the window. And the model is MoE-routed, so a verified row wakes experts and costs
close to a decode step - which caps how much acceptance a wider window can buy back.

The model offers a small, cheap drafter that gets 75% of the first position right and a confidence head
that lets the engine stop early; on this hardware that combination beats a bigger drafter, because the
draft round is latency-bound rather than accuracy-bound. The same reasoning explains why the engine with
the MTP head behaves differently: its drafter is free at the margin (the head is part of the model), so
its decode multiplier is real, but its step is 2.26x the cost of a plain step, which is what makes it
lose on wall time when the answer is short relative to the prompt.

## Results

| project | variant | conditions | result |
|---|---|---|---|
| maya | heavier 16-row drafter | 8 domains x 3 runs, 200 tokens, T=0 | 31.11 vs 20.77 ms/token at 85.7% vs 75.4% acceptance (+49.8%) |
| maya | forced 16-row window | 8 domains, ABBA | 31.68 -> 37.42 ms/token (+18.1%), 8/8 worse |
| maya | draft round vs drafts offered | 5 widths, one process | draft_ms = 1.88 + 3.02 * n_max; 48.05 ms at 15, 12.53 ms at 3 |
| maya | width 16 -> 4 on that drafter | 8 domains | 33.77 -> 22.70 ms/token; acceptance 83.6 -> 88.5% |
| maya | production ceiling | 3,656 rounds | 3,656 of 3,656 rounds at 3 drafts; 20.27 ms/token |
| maya | per-request cap by text type | 8 domains x 3 runs | 21.47 vs 21.19 ms/token; paired mean +0.010, 12/24 negative |
| maya | width policy prose 2 / code 4 | 4 domains x 4 widths x 6 runs | prose +0.85 and +2.54 ms vs fixed 3, 0/6 |
| maya | width 4 under TP3 | 5 settings x 3 runs | -4.96 ms/token (-12.8%), 3/3; not adopted (layout) |
| maya | prefill at three lengths | 439 / 16,430 / 82,032 tokens | +0.07 / -0.08 / +0.23%; decode 8-10 ms/token cheaper |
| maya | MTP in a second engine | 32k salt, 248 tokens, T=0 | 29.11-29.38 -> 34.68/34.65 t/s = 1.184x; E2E 60.6 -> 68.4 s |
| maya | acceptance per domain | 8 domains x 4 arms x 3 runs | 74.7% (61.7-84.5), 18.95-26.03 ms/token, 37% span |
| maya | acceptance time series | production log, 11 windows | 43.1% at 12k, 46.6% at 32k, 80.6% for suffix drafts |

## Tradeoffs and pitfalls

- **Acceptance is not the objective.** +10.3 points of acceptance cost +49.8% time. Price a drafter in
  ms per token, and compare it against plain decode on the same rig (32.38 ms here), not against the
  previous drafter alone.
- **A deeper drafter scales its round linearly.** `1.88 + 3.02 * n_max` means 15 drafts is a 48 ms
  round. If the serving path already caps at three drafts, extra accuracy has nowhere to go.
- **A minimum-draft setting cannot create depth that the block does not have.** Forcing 15 kept drafts
  cost +18.1% with 8 of 8 domains worse; the usable depth was 5-6 rows and verify went 44.4 -> 83.8 ms
  for +0.61 tokens per round.
- **Per-text-type policies redistribute rather than win.** +0.010 ms mean over 24 cells with 12
  negative, against an A/A floor of +0.151 mean; and the width policy lost 0.85 and 2.54 ms in prose
  where it was supposed to gain. They also need a text-type detector that does not exist before the
  answer starts.
- **A win on another layout is not a win.** Width 4 under tensor-parallel-3 measured -12.8%, but the
  production layout is layer-split and already runs that width. Pillar wins have to be checked against
  the serving layout before they are called adoptions.
- **MTP is a different trade, not a better drafter.** 1.184x on decode, but a 2.26x step cost turns into
  +12.9% wall time on a long prompt with a short answer, and 14.9% of prefill is lost to the speculative
  path.
- **Prefill is not where the drafter costs.** +0.07, -0.08 and +0.23% at three prompt lengths, while
  decode gained 8-10 ms per token. Do not budget the drafter as a prefill cost.
- **Read the log before tuning.** The production acceptance series was 43.1% at 12k and 46.6% at 32k,
  with suffix drafts at 80.6% - a very different picture from the 75% first-position figure, and the
  reason a single acceptance number is a bad target.
- **Compare only arms that produced the same text.** The same arm spread 19.41 to 21.60 ms per token
  across processes (5.4%) because placement changed the text; see
  [trajectory-gate-bit-exact-ab-comparison](../methodology/trajectory-gate-bit-exact-ab-comparison.md).

<!-- BEGIN GENERATED REFERENCES -->

## References

- [mw00/project-maya](<https://github.com/mw00/project-maya>)

## Related techniques

- [DFlash/DFlash2 block-diffusion drafter](<./dflash-block-diffusion-drafter.md>)
- [Native MTP-layer self-speculation chained for multiple drafts](<./native-mtp-chained-self-speculation.md>)
- [Per-step draft/verify length from acceptance estimate and profiled cost curve](<./cost-model-per-step-draft-length.md>)
- [Verify block width chosen by running batch size](<./verify-window-by-batch-size.md>)
- [Measured speculation governor (on/off by cost and acceptance)](<./speculation-on-off-governor.md>)
- [Fused and vocab-sharded draft-head argmax/top-k reduction](<./fused-sharded-draft-head-topk.md>)
- [Two weight rows per wave in a small-batch drafter-body GEMV, dispatched per quant format](<../gemm-gemv/two-rows-per-wave-drafter-body-gemv.md>)
- [Pipeline-parallel layer split across GPUs (PP2, contiguous layer blocks)](<../multi-gpu/pipeline-parallel-layer-split.md>)
- [Trajectory gate (compare only A/B arms that produced the same answer text)](<../methodology/trajectory-gate-bit-exact-ab-comparison.md>)

<!-- END GENERATED REFERENCES -->
