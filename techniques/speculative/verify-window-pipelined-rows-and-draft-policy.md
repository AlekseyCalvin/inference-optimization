---
id: verify-window-pipelined-rows-and-draft-policy
name: Pipelined verify window (stage the rows through the split, then size the window from the marginal row)
category: speculative
secondary_categories:
  - multi-gpu
  - launch-fusion
summary: A speculative verify window can either push its whole token block through the layer split
  one part after another, or stage the block's rows across the parts so every part is busy on a
  different row; on 3x AMD Instinct MI50 the batched form cost 39.877 against 23.181 ms per token
  (+72.0%), and the pipelined form won on both rounds. Sizing the window then turned out to be a
  second, much smaller lever - the window's cost per row is flat at 2.30-2.35 for T=3-6 while the
  draft stretch grows from 8.4 to 13.7 ms and acceptance falls from 0.73 to 0.20, so the gains came
  from a draft policy cap (20.230 -> 19.769 ms per token, -2.28%) and a third draft (-0.95 ms per
  token, -4.8%), not from a wider window. On the tensor-parallel layout the same window was
  arithmetically dead - a row cost 19.39 ms against 20.86 ms for a plain token.
hardware:
  - 3x AMD Instinct MI50 (gfx906, wave64, 32 GB VRAM), no peer-to-peer
  - host with 256 GB RAM, RAM disk for the active model pack
hardware_features:
  - three-stage layer split with the handoff across the host
  - CPU lane as a second answer source beside the GPU verify window
  - gfx906 wave64 execution without matrix cores
model_features:
  - GLM-5.3-Flash MoE, 45 layers, 288 routed experts per layer, expert width 2048
  - DFlash2 block drafter on the last card, taps read from the target model's KV ring
  - greedy decode at temperature 0
models:
  - GLM-5.3-Flash (IQ2_S tier)
bottleneck: latency
related:
  - dflash-block-diffusion-drafter
  - verify-window-by-batch-size
  - cost-model-per-step-draft-length
  - verify-rows-in-weight-bound-regime
  - pipeline-parallel-layer-split
  - tensor-parallel-expert-split-without-p2p
  - unique-expert-dedup-token-grouping
projects:
  - project: other:project-maya
    status: rejected
    date: 2026-12-03
    result: "Batched window (WIN_PIPE=0) against the pipelined default (WIN_PIPE=1) on a three-part
      layer split, production path with the DFlash2 drafter, 71-token prompt, 200 answer tokens,
      temperature 0, 4 discarded + 6 measured runs per arm, two rounds: 39.877 vs 23.181 ms per
      token = batched +72.0% slower (round 1 +69.9%, round 2 +73.8%). The AR control arm moved
      +0.05% because the switch has no binding site on a path without a drafter"
  - project: other:project-maya
    status: default
    date: 2026-12-09
    result: "Window width T swept 2..8: cost per window row c_win 2.30-2.35 for T=3..6 (+0.02 per
      row), draft stretch 8.4 -> 13.7 ms, acceptance per draft 0.73 -> 0.20. Window width is not the
      bottleneck; T=4 stayed the default"
  - project: other:project-maya
    status: default
    date: 2026-12-09
    result: "T=4 as a fixed default over three prompt lengths, A = stock policy: 84 tokens 23.448 ->
      22.087 ms, 4,784 tokens 26.398 -> 26.279 ms, 15,914 tokens 27.840 -> 26.505 ms"
  - project: other:project-maya
    status: default
    date: 2026-12-10
    result: "Draft policy capped at SPEC=4 with SPEC_MIN_P=0.5 and at least one draft per round
      (DFLASH_MIN=1): 20.230 -> 19.769 ms per token = -2.28%, 12 of 12 interleaved rounds below the
      default, answer text unchanged"
  - project: other:project-maya
    status: default
    date: 2026-12-10
    result: "Three drafts offered per round instead of two: -0.95 ms per token (-4.8%) over 45 of 48
      pairs, 5x above the 0.18 ms A/A floor, one process"
  - project: other:project-maya
    status: experimental
    date: 2026-12-10
    result: "Round decomposition over 9,005 rounds: draft 8.2 ms + first row 23.7 ms + 12.37 ms per
      further accepted row, while an offered row costs 0.16 ms (ratio 1:77), R^2 0.978. Offering rows
      is nearly free; accepting them is not"
  - project: other:project-maya
    status: experimental
    date: 2026-12-10
    result: "Acceptance per window position at T=4: marginal 0.756 / 0.518 / 0.328 (conditional
      0.756 / 0.686 / 0.632), the edge sits between position 3 and 4; position 3 is the cheapest row
      at 12.18 ms and dropping it costs +1.27..1.40 ms per token; T=3 with another p_min +6.5%.
      1,154 rounds, 3 processes"
  - project: other:project-maya
    status: rejected
    date: 2026-12-10
    result: "Same window on the tensor-parallel layout: a verify row cost 19.39 ms against 20.86 ms
      for a token without a drafter (only 7% cheaper), the window was 89.6% of the round with 31%
      of it discarded, and a fully accepted window still cost 21.65 ms per token"
  - project: other:project-maya
    status: rejected
    date: 2026-12-10
    result: "Staggering plus early abort inside the tensor-parallel window: +22.95 ms per round =
      +9.4 ms per token; the best form in its own fit gave -0.94 ms per token but lost under the
      production fit. No queued rows and no split_next_ on that path"
  - project: other:project-maya
    status: experimental
    date: 2026-12-10
    result: "90 collectives per round priced one by one on the tensor-parallel window: 2.68-3.28 ms
      per window (3.4-4.6%), of which 1.27 ms driver sum (1.7%); fixed share 21.81 ms (27.2%) at
      245 GB/s; sum > wait in 0 of 90, so no collective could be removed"
  - project: other:project-maya
    status: rejected
    date: 2026-12-08
    result: "Union of the window's experts per layer on the tensor-parallel layout: 71.4% at T=3
      (71-73% at T=4, 65% at T=5), 27-29% of expert bytes saved at T=4, but the path ran 118-142
      GB/s against 775 - bytes were 15-18% utilised and hidden, so the union is not a width lever"
lineage:
  origin: The window forms are the engine's own two code paths for the same verify block - a batched
    pass that walks the block through the split part by part and a pipelined one that keeps the parts
    on different rows. The pricing of a window row, the per-position acceptance measurement and the
    tensor-parallel counter-results are this project's own measurements on 3x MI50; the window
    staging idea itself is the same family as Strata's pipelined speculative window, which the
    layer-split entry documents.
  credit:
    - "@Bman0815 (Project Maya MI50 measurements)"
    - DeepSeek V4.1 Flash (1017), entry drafting from measured data
  confidence: high
  source_urls:
    - https://github.com/mw00/project-maya
---

## What it does

A speculative verify window is a block of candidate tokens that the target model checks in one round. On a
layer-split deployment the block still has to travel through all the stages, and there are two ways to do that.
The **batched** form pushes the whole block through stage 0, then stage 1, then stage 2, so every stage sees the
same rows one after another. The **pipelined** form stages the block's rows across the stages, so stage 1 works
on row k while stage 0 already works on row k+1, and the draft for the next round runs beside them.

The difference is not subtle on hardware without peer-to-peer. On 3x MI50 the batched window measured **39.877 ms
per token against 23.181 ms for the pipelined one (+72.0%)**, with both rounds pointing the same way (+69.9% and
+73.8%), while the control arm without a drafter - where the switch has no binding site at all - moved +0.05%.

That settled the form. The second half of the work was sizing the window and the draft policy on the pipelined
path, and there the measurements went the other way: the window is **not** where the time is. Cost per row stays
flat at **c_win 2.30-2.35 for T=3..6** (+0.02 per row), while the draft stretch grows **8.4 -> 13.7 ms** and
acceptance per draft falls **0.73 -> 0.20**. The gains that survived were a draft-policy cap (**20.230 -> 19.769
ms per token, -2.28%**) and one more offered draft (**-0.95 ms per token, -4.8%**), not a wider window.

## How it works

### The two window forms

`MAYA_GLM_WIN_PIPE` selects the form. In the batched branch the window calls the split once per token and walks
the stages inside that call; in the pipelined branch the rows are pushed into the stage pipeline
(`win_pipe_begin` / `push` / `pick`) and each stage picks the next row that is ready. The batched branch also
switches the draft policy of the round, so that arm measures the window form and the policy together - the
production comparison above is therefore a comparison of the default configuration against the upstream
batched configuration, not of a single flag.

Two details make the measurement readable. The AR path (drafter off) never reads the switch, so its arm is an
empty control that shows the noise floor of the box rather than an effect - it moved +0.05%. And the answer text
differs between the arms, which is expected because the batched window changes the order of the partial passes;
the metric for this axis was time per token, not text equality, and that is stated rather than hidden.

### What a window row costs

Nine thousand and five rounds were decomposed into three terms: **8.2 ms of draft, 23.7 ms for row 0, and 12.37 ms
for every further accepted row**, with **R^2 0.978**. An *offered* row costs **0.16 ms**, a ratio of **1:77**
against an accepted one. That single number explains why every "offer more drafts" idea looks free in the
scheduler and is not free in the round: the price is paid on acceptance, not on the offer.

The marginal acceptance at T=4 is **0.756 / 0.518 / 0.328** (conditional 0.756 / 0.686 / 0.632), so the edge sits
between position 3 and position 4. Position 3 is the cheapest row of the window at **12.18 ms**, and dropping it
costs **+1.27..1.40 ms per token** - which is why the window is four rows and not three.

### Sizing the window and the policy

The width sweep (T=2..8) produced a flat cost curve for the row itself and a rising price for the draft:
**c_win 2.30-2.35** for T=3..6, draft stretch **8.4 -> 13.7 ms**, acceptance **0.73 -> 0.20** per draft. A wider
window therefore buys fewer accepted tokens per offered row at a higher draft cost. T=4 stayed the default, and
it held over three prompt lengths (**84 tokens: 23.448 -> 22.087 ms; 4,784 tokens: 26.398 -> 26.279 ms; 15,914
tokens: 27.840 -> 26.505 ms**).

**What the draft stretch actually is.** Re-measured per round inside one process (four caps as request parameters,
1318 rounds), the draft time does **not** follow the number of rows the window verified: at a cap of four drafts,
rounds that verified one row paid **10.69 ms** and rounds that verified four paid **10.79 ms** (span 0.42 ms over
all four caps). Rounds that kept **no** draft at all still paid the full pass - **12.72 ms in 946 of 969 rounds**
with a cut at 1.0. The cause is in the code: the drafter runs **one batched pass of the block width**
(`B = min(n_max, block-1) + 1` rows) and the confidence cut happens **after** it, so the ladder
**5.08 / 8.33 / 8.08 / 10.95 / 13.68 ms** for one to five drafts is a **cap curve, not a per-row curve** -
reproducible across eight processes, non-monotone between two and three drafts, and saturating (five to seven
drafts cost **+0.24 ms** in-process). The decision-relevant step, three to four drafts, is **+2.87 ms per round**
(median over four processes; **+3.87** in-process) and is paid in every round. Against a break-even hit rate of
**0.342** (0.461 with the in-process step) the fourth row hits at **0.078-0.143**: dead, and already off by the
`SPEC=4` default. The only lever that would reach this cost is a cut **inside** the drafter, ending the block pass
before its full width.

The lever that did pay was the policy at the head of the window: cap the draft width at **SPEC=4**, cut below
**SPEC_MIN_P=0.5**, and force at least one draft per round (**DFLASH_MIN=1**). That gave **20.230 -> 19.769 ms per
token (-2.28%)** with 12 of 12 interleaved rounds below the default and the answer text unchanged. Offering a
third draft instead of two gave **-0.95 ms per token (-4.8%)** over 45 of 48 pairs, five times the 0.18 ms A/A
floor.

### The same window under tensor parallelism

On the TP3 layout - all 45 layers on every card, expert width split - the window has no pipeline to overlap and
no queue to cancel. A row cost **19.39 ms against 20.86 ms** for a token without a drafter, only 7% cheaper, and
the window was **89.6% of the round with 31% of it discarded**; even a fully accepted window cost **21.65 ms per
token**. Staggering the second pass and aborting after the first failure made it worse (**+22.95 ms per round =
+9.4 ms per token**). The decomposition of the round found **90 collectives at 2.68-3.28 ms per window (3.4-4.6%)**
and a fixed share of **21.81 ms (27.2%) at 245 GB/s**, but sum exceeded wait in **0 of 90**, so there was nothing
to remove. Collapsing the union of the window's experts per layer saved **27-29% of expert bytes at T=4** while
the path ran **118-142 GB/s against 775** - the bytes were 15-18% utilised and already hidden.

## Why it fits the hardware and the model

The pipelined form exists because of the box, not the model: three stages with a host-staged handoff, so a
batched pass pays the handoff three times per row and leaves two of three cards idle during each part's pass. The
pipelined form keeps the stages on different rows, which is the only way to overlap anything at batch 1 on a
no-P2P split.

The window width, by contrast, is set by the drafter: acceptance falls with position, so the fourth row is worth
less than the third and costs the same 12.37 ms. On a GPU with matrix cores and a single stage the same window
would be priced differently - the tensor-parallel measurement on this box shows exactly that, where a row is only
7% cheaper than a plain token and the window cannot pay for itself at all.

## Results

| project | variant | conditions | result |
|---|---|---|---|
| maya | batched vs pipelined window | 3-part layer split, DFlash2, 71-token prompt, 200 tokens, T=0, 6 runs per arm, 2 rounds | 39.877 vs 23.181 ms/token; batched +72.0% (R1 +69.9%, R2 +73.8%) |
| maya | AR control (no drafter) | same arms, drafter off | +0.05% - the switch has no binding site |
| maya | width sweep T=2..8 | pipelined window, one binary | c_win 2.30-2.35 for T=3..6 (+0.02/row); draft 8.4 -> 13.7 ms; acceptance 0.73 -> 0.20 |
| maya | T=4 default, 3 prompt lengths | 84 / 4,784 / 15,914 tokens, A = stock | 23.448 -> 22.087 / 26.398 -> 26.279 / 27.840 -> 26.505 ms |
| maya | SPEC=4 + SPEC_MIN_P=0.5 + DFLASH_MIN=1 | production path, one pillar prompt, 12 rounds | 20.230 -> 19.769 ms/token (-2.28%), text unchanged |
| maya | 3 drafts instead of 2 | 8 domains x 6 pairs, one process | -0.95 ms/token (-4.8%), 45/48 pairs |
| maya | round decomposition | 9,005 rounds | 8.2 + 23.7 + 12.37 ms per accepted row; offered row 0.16 ms (1:77), R^2 0.978 |
| maya | acceptance per position, T=4 | 1,154 rounds, 3 processes | marginal 0.756 / 0.518 / 0.328; position 3 cheapest (12.18 ms) |
| maya | draft cost vs rows verified | 4 caps as request parameters, 1,318 rounds, one process | draft 10.69 / 10.59 / 11.02 / 10.79 ms for 1-4 verified rows (span 0.42); 12.72 ms in 946/969 rounds that kept none; cap step 3->4 drafts +3.87 ms/round |
| maya | window under TP3 | all layers on every card, DFlash2 | row 19.39 vs 20.86 ms; window 89.6% of round, 31% discarded; 21.65 ms/token at 100% acceptance |
| maya | stagger + abort under TP3 | production profile | +22.95 ms/round = +9.4 ms/token |
| maya | collectives per round, TP3 | 713 windows | 2.68-3.28 ms (3.4-4.6%); driver 1.27 ms; fixed share 21.81 ms (27.2%) |
| maya | expert union per layer, TP3 | all three members identical | 71.4% at T=3; 27-29% of bytes saved at T=4; path 118-142 GB/s against 775 |

## Tradeoffs and pitfalls

- **The window form is worth more than the window size.** The same engineering effort spent on width bought
  about 1% (T=4 across three contexts, and c_win is flat), while the form bought 72%. Price the schedule before
  tuning the width.
- **An offered row is not an accepted row.** 0.16 ms against 12.37 ms (1:77). Any argument that starts from
  "more drafts are nearly free" is measuring the offer.
- **The batched arm also changes the policy.** The upstream batched branch rewrites the draft policy of the
  round, so the +72.0% is the price of the upstream configuration as a whole, not of the row order alone.
- **The control arm can be empty.** Without a drafter the switch has no binding site, so the AR arm measures
  noise (+0.05%). A gate written against the AR path can never fire, and a report that presents the AR delta as
  the effect is measuring nothing.
- **Under tensor parallelism the window is arithmetically dead.** A row at 19.39 ms against a 20.86 ms token,
  89.6% of the round in the window, 31% discarded - there is no ordering trick that fixes that. Staggering made
  it worse (+22.95 ms per round).
- **Bytes are not the lever either.** The expert union saved 27-29% of bytes at T=4, but the path was 15-18%
  utilised at 118-142 GB/s against 775 and the bytes were hidden.
- **Collective removal needs sum > wait.** 0 of 90 collectives had wait exceeding their own sum, and the driver
  share was 1.27 ms of a 2.68-3.28 ms collective budget - a fusion pass there has nothing to collect.
- **Position 3 is the last row that pays.** Marginal acceptance drops from 0.518 to 0.328 across that edge, and
  dropping the row costs 1.27-1.40 ms per token. Below that, width is a loss.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [mw00/project-maya](<https://github.com/mw00/project-maya>)

## Related techniques

- [DFlash/DFlash2 block-diffusion drafter](<./dflash-block-diffusion-drafter.md>)
- [Verify block width chosen by running batch size](<./verify-window-by-batch-size.md>)
- [Per-step draft/verify length from acceptance estimate and profiled cost curve](<./cost-model-per-step-draft-length.md>)
- [Spend spare weight-bound step capacity on verify rows](<./verify-rows-in-weight-bound-regime.md>)
- [Pipeline-parallel layer split across GPUs (PP2, contiguous layer blocks)](<../multi-gpu/pipeline-parallel-layer-split.md>)
- [Tensor-parallel expert split across three GPUs without peer-to-peer (TP3, width-split experts)](<../multi-gpu/tensor-parallel-expert-split-without-p2p.md>)
- [Unique-expert dedup: group tokens by expert, load each expert once](<../moe/unique-expert-dedup-token-grouping.md>)

<!-- END GENERATED REFERENCES -->
