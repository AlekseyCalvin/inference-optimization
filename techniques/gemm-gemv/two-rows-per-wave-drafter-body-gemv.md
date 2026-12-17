---
id: two-rows-per-wave-drafter-body-gemv
name: Two weight rows per wave in a small-batch drafter-body GEMV, dispatched per quant format
category: gemm-gemv
secondary_categories:
  - low-level-gpu
  - speculative
summary: A block drafter's body is not sixty tiny launches but six to seven grouped GEMVs per layer,
  and on 3x AMD Instinct MI50 it runs at 161 GB/s - 21% of the 775 GB/s deck - because the kernel
  gives each wave four weight rows, which needs 155 VGPR for Q4_K (118 in the production tree form)
  and leaves one to two waves per SIMD. Dropping to two rows per wave takes 83 VGPR, doubles the block count and measured 3,682.2 ->
  3,119.9 us of body time (-15.2%) and 4.82 -> 4.06 ms per draft round, bit-exact; at the serving
  pillar the draft round fell 7.317 -> 6.443 ms (-11.9%) under tensor-parallel-3 and 1.12 ms (-14.0%)
  under layer-split, 1.4% per token. Splitting the dispatch per weight format (+102 us per round),
  unrolling the K loop (888 B spill, 18.8 ms), an f16 body, an n-gram substitute and moving the shared
  expert to a third card all lost.
hardware:
  - 3x AMD Instinct MI50 (gfx906, wave64, 32 GB VRAM, 64 KiB LDS per CU)
  - host with 256 GB RAM, RAM disk for the active pack
  - PCIe host-to-device copies, no peer-to-peer
hardware_features:
  - wave64 with DPP reductions and no packed byte arithmetic
  - 64 KiB LDS per CU, the limit that sets blocks per CU here
  - register file that decides waves per SIMD at 155 VGPR
model_features:
  - GLM-5.3-Flash (IQ2_S tier), 45 layers, MoE routing
  - DFlash2-style five-layer block drafter with four activation columns (three drafts plus one)
  - Q4_K and Q6_K weights in the body, Q6_K on the output head
models:
  - GLM-5.3-Flash (IQ2_S tier)
bottleneck: latency
related:
  - warp-per-row-full-k-skinny-gemv
  - fused-sharded-draft-head-topk
  - dflash-block-diffusion-drafter
  - cost-model-per-step-draft-length
  - prompt-lookup-ngram-drafting
  - per-format-kernel-specialization
  - force-unroll-keep-arrays-in-registers
  - fixed-cost-decomposition-streaming-kernel
  - pipeline-parallel-layer-split
projects:
  - project: other:project-maya
    status: experimental
    date: 2026-12-09
    result: "synthetic bench of the real body kernel on empty cards, 10 shapes x 8 arms x 3 passes,
      16 interleaved repetitions: four rows per wave 3,682.2 us of body time and 4.82 ms per round
      with fc and selector, two rows per wave 3,119.9 us and 4.06 ms (-15.2%, -0.76 ms), all 90 rows
      bit-exact against the production path; the kernel went from 155 to 83 VGPR for Q4_K and from
      127 to 84 for Q6_K"
  - project: other:project-maya
    status: default
    date: 2026-12-10
    result: "at the serving pillar, 200 tokens, T=0, width 4: draft round 7.317 -> 6.443 and 6.457 ms
      (-0.87 ms, -11.9%) under tensor-parallel-3 with 2 processes per arm, and 8.027 -> 6.912 ms
      (-1.12 ms, -14.0%) under layer-split 15/15/15; round 74.906 -> 73.776 ms (-1.13 ms, -1.5%),
      32.072 -> 31.610 ms per token (-1.4%), answer text 18/18 byte-identical, no spill in any
      instantiation"
  - project: other:project-maya
    status: rejected
    date: 2026-12-10
    result: "one batch per weight format so each shape gets its own row count: 3,725 against 3,623 us
      per round = +102 us worse, although the two 1,024-wide projections each gained 1.0 us; splitting
      a format into three batches cost +15.4 us on qkv and +12.6 us on the Q6_K down projection, more
      than the smaller grids returned"
  - project: other:project-maya
    status: rejected
    date: 2026-12-09
    result: "unrolling the K loop so both loads issue before the first dot product: body 3.56 -> 3.89 ms
      at unroll 2 and 18.8 ms at unroll 4, from 252-256 VGPR and an 888 B scratch spill; the body is
      short of waves, not of loads in flight"
  - project: other:project-maya
    status: rejected
    date: 2026-12-09
    result: "one row per wave: 3,809.4 us of body time against 3,682.2 us for four rows and 3,119.9 us
      for two; it won only the two 1,024x4,096 projections (19.7 against 21.6 us) and lost gate/up
      badly (359.8 against 287.4 us) because no row-level parallelism is left"
  - project: other:project-maya
    status: rejected
    date: 2026-12-09
    result: "the same 16-row block drafter with f16 weights and a half-size LDS tile: draft round -22.0%,
      -11.3% per token (-3.6 ms), 24 of 24 pairs the same sign, acceptance unchanged and KL bit-identical
      - but the arm in absolute terms was 28.3 against 20.93 ms per token for the production drafter, so
      the production drafter stayed"
  - project: other:project-maya
    status: rejected
    date: 2026-12-08
    result: "f16 injection projections of the same alternative drafter: the injection is 132.1 MB of
      2,314 MB = 5.7% of the draft round, so even an injection at 0 us saves only 2.5-4 ms of the
      48.4 ms round - the requested 20 ms was arithmetically impossible"
  - project: other:project-maya
    status: rejected
    date: 2026-12-10
    result: "n-gram matcher with a chooser replacing the learned drafter: acceptance per position -2.6
      to -7.6 points in every domain where it drafted at all, throughput +0.19 to +2.34% time (a loss)
      on three domains under layer-split and inside the noise under tensor-parallel-3, over 1,841 and
      1,886 rounds with 0 errors; the chooser's 8 forced drafts and the fact that it swaps only the
      token, not the draft pass, explain it"
  - project: other:project-maya
    status: rejected
    date: 2026-12-08
    result: "moving the shared expert to the third card, which idles during the draft: the whole ceiling
      was 2.271 ms (2.79 ms including the down projection), 6.5-8.0% of the wall, against a hop price of
      1.34 ms best case and 5.12 ms normally, plus 9.562 ms measured to free the card"
lineage:
  origin: This is the project's own kernel work on the drafter body. The starting observation - that
    the body is "about sixty small GEMVs" - was checked against the source and replaced by six to seven
    grouped launches per layer at 161 GB/s; the lever that followed was rows per wave, not launch
    count or grouping. The per-format dispatch and the unroll were built as the two remaining
    candidates from that analysis and rejected on measurement.
  credit:
    - Bman0815 (@Bman0815, Project Maya MI50 measurements)
    - DeepSeek V4.1 Flash (1017), entry drafting from measured data
  confidence: high
  source_urls:
    - https://github.com/mw00/project-maya
---

## What it does

A five-layer block drafter looks like a launch-bound workload: dozens of small matrix-vector products,
each reading a few megabytes of weights. On this engine it is not. The body is **six to seven grouped
launches per layer** - attention conv, q/k/v, o, ffn conv, gate/up, down - because every job of one
weight type goes into a single launch and each job already computes all four activation columns
(three drafts plus the current token). The cost is not the number of launches but the rate:
**594.2 MB of body weights in five layers in 3.68 ms = 161 GB/s, 21% of the 775 GB/s deck**, while the
output head, one large GEMV, reaches 605 GB/s.

The reason is occupancy. With four activation columns the kernel gives each wave four weight rows,
which needs **155 VGPR** for Q4_K in the measured form (118 in the production tree kernel) and **127**
for Q6_K, so only one or two waves fit per SIMD and the memory pipeline is never full. The technique
is to give each wave **two rows**: 83 VGPR for Q4_K and 84
for Q6_K, twice the blocks, the same arithmetic per (row, column) and therefore the same bits.
Measured **3,682.2 -> 3,119.9 us** of body time (-15.2%) and **4.82 -> 4.06 ms** per draft round with
the fixed per-round work included.

At the serving pillar the draft round fell **7.317 -> 6.443 ms (-11.9%)** under tensor-parallel-3 and
**8.027 -> 6.912 ms (-14.0%)** under layer-split, with the answer text byte-identical in 18 of 18
requests. Per token the gain is **1.4%** - small, because the draft is only part of a round, and the
honest accounting is that 59% of the synthetic kernel gain does not appear on the wall (see the
pitfalls).

Everything else that was tried on this body lost: a dispatch split per weight format (+102 us per
round), a deeper unroll (an 888 B spill and 18.8 ms), one row per wave (3,809.4 us), f16 body weights
(faster round, slower arm), an n-gram matcher instead of the drafter (lower acceptance), and moving the
shared expert to the idle third card (ceiling smaller than the hop).

## How it works

### The body, measured

Ten shapes cover every launch group of the body in production form. Median of three interleaved passes,
microseconds per launch group, on empty cards:

```
shape                        production   R=4      R=2     R=1     bytes
attn_conv 1024x4096              38.32    25.04    21.62   19.74    2.36 MB
qkv (4096+1024+1024)x4096        93.68    88.80    70.40   87.24   14.16 MB
o 4096x4096                      79.26    66.74    46.46   54.58    9.44 MB
ffn_conv 1024x4096               38.28    25.04    21.62   19.68    2.36 MB
gate_up 2x12288x4096            288.18   338.14   287.44  359.80   56.62 MB
down 4096x12288 Q4_K            219.50   158.16   153.66  169.98   28.31 MB
down 4096x12288 Q6_K            140.20   154.38   186.50  263.88   41.29 MB
v 1024x4096 Q6_K                 27.36    27.20    24.10   33.26    3.44 MB
fc 4096x20480                   355.56   275.12   249.24  291.78   47.19 MB
selector                        785.96  1184.84   686.18  778.00   45.20 MB
body, 5 layers (3x L0 + 2x L2) 3,682.2  3,556.4  3,119.9 3,809.4
```

The register counts come from the compiled objects (`amdhsa_next_free_vgpr`): 155 for the Q4_K
four-row replica, 118 for the production tree kernel, 83 for the two-row instantiation, 127 and 84 for
the Q6_K pair. A block fits once per CU in both arms (42,496 of 65,536 VGPR), so the gain is not more
resident blocks but half the register pressure per wave with twice the block count.

### Why two rows and not one or four

Two rows is the point where the wave still has row-level instruction parallelism and the grid has twice
the blocks. One row leaves nothing to overlap: `gate/up` went from 287.4 to 359.8 us, and the body
to 3,809.4 us. Four rows leaves a single wave per SIMD. The per-shape table also shows where the rule
is wrong: the Q6_K down projection is faster with four rows (154.4 us) than with two (186.5 us),
because Q6_K has fewer accumulators per row.

### The per-format dispatch, and why it lost

The obvious refinement is to give each shape its own row count: one row for the two 1,024-wide Q4_K
projections, four for the Q6_K down projection, two elsewhere. It requires splitting one weight type
into three batches, because the rows per block and the kernel instantiation are tied together. Measured
against the flat two-row arm:

```
flat two rows        3,623 us per round
per-format table     3,725 us per round   (+102 us)
  of which qkv       +15.4 us   (three batches instead of one)
  of which down Q6_K +12.6 us
```

The two small projections gained 1.0 us each; the extra batches and smaller grids cost more than that.
On the real kernel the flat two-row arm also turned out better than the synthetic replica had predicted
(down Q4_K 111.2 against 153.7 us, fc 187.4 against 249.2 us), which is why the per-shape table had
nothing left to win.

### The unroll, and why it lost

The other candidate was to unroll the K loop so that both weight loads issue before the first dot
product. It costs registers: 155 -> 252 VGPR at unroll 2 and 256 VGPR plus an **888 B scratch spill**
at unroll 4. The body went 3.56 -> 3.89 -> 18.8 ms. The kernel is short of waves, not of loads in
flight; deeper prefetch cannot help a wave that is not resident.

### What the pillar showed, and what it did not

Under tensor-parallel-3, two processes per arm with a paired control and six requests per process:

```
arm                          rounds   draft_ms   win_ms   tokens/round   round_ms   ms/token
production (4 rows), control  1509     7.317    67.560      2.384         74.906     32.072
two rows                      1509     6.443    67.217      2.384         73.777     31.610
two rows, second run          1509     6.457    67.320      2.384         73.776     31.645
```

Draft -0.87 ms (-11.9%), round -1.13 ms (-1.5%), per token -0.46 ms (-1.4%), window unchanged within
noise (-0.24 ms), answer text identical in 18 of 18 requests. The synthetic bench had promised -2,096 us
per round and the engine delivered -874 us; **59% of the kernel gain does not show on the wall.** The
plausible explanation, marked as a hypothesis and not as a measurement: part of the draft runs in the
shadow of the verify window, and about 1.45 ms per round of rms, conv, quantize, attention and top-k
work is untouched by the row count.

## Why it fits the hardware and the model

The body is a set of skinny GEMVs whose weight bytes are read once per round, so the kernel's speed is
set by how many independent weight streams a CU can keep in flight. With four activation columns the
natural mapping is four rows per wave - one row per column - which is exactly what makes the weight
streams serial: one wave per SIMD at 155 VGPR. gfx906 has 64 KiB of LDS and a 65,536-entry register
file per CU; at two rows a block needs 42,496 of those registers, so it is still one block per CU, but
the grid has twice the blocks and each wave carries half the registers.

It also fits the model's arithmetic: each (row, column) reduction keeps the same k order and the same
warp reduction, so the row count can change without changing a single output bit. That is why the
change could be adopted on a serving path where every other arm is gated on identical answer text.

## Results

| project | variant | conditions | result |
|---|---|---|---|
| maya | body GEMV, 4 -> 2 rows per wave | 3x MI50, synthetic, 10 shapes x 8 arms x 3 passes | 3,682.2 -> 3,119.9 us (-15.2%); 4.82 -> 4.06 ms/round; 155 -> 83 VGPR; 90/90 rows bit-exact |
| maya | same, at the pillar | TP3, 200 tokens, T=0, 2 processes per arm | draft 7.317 -> 6.443 ms (-11.9%); round -1.13 ms (-1.5%); -1.4% per token; 18/18 texts equal |
| maya | same, layer-split | 1 process per arm | draft 8.027 -> 6.912 ms (-14.0%) |
| maya | per-format dispatch | 3 batches per weight type | 3,725 vs 3,623 us/round (+102 us) |
| maya | K-loop unroll 2 / 4 | same bench | 3.56 -> 3.89 -> 18.8 ms; 252-256 VGPR; 888 B spill |
| maya | one row per wave | same bench | 3,809.4 us body; gate/up 359.8 vs 287.4 us |
| maya | f16 body + half LDS tile | 16-row block drafter, pillar | round -22.0%, -11.3% per token, 24/24; absolute 28.3 vs 20.93 ms/token |
| maya | f16 injection only | same drafter, 48.4 ms round | injection 132.1 MB of 2,314 MB = 5.7%; ceiling 2.5-4 ms |
| maya | n-gram instead of the drafter | layer-split and TP3, 1,841/1,886 rounds | acceptance -2.6 to -7.6 points; +0.19 to +2.34% time |
| maya | shared expert on the third card | layer-split, no P2P | ceiling 2.271 ms (2.79 with down) vs 1.34 ms best hop / 5.12 ms normal |

## Tradeoffs and pitfalls

- **Count launches before optimizing them.** The body was assumed to be about sixty small GEMVs per
  round. It is six to seven grouped launches per layer; the loss was rate (161 GB/s, 21% of the deck),
  not launch overhead. Grouping and multi-row computation were already in the source.
- **Rows per wave is shape-dependent, and the exception is measurable.** Q6_K with a wide output wants
  four rows (154.4 against 186.5 us at two) because it has fewer accumulators per row. A per-shape
  dispatch is the obvious answer and it lost (+102 us per round) because the extra batches cost more
  than the two small wins.
- **Deeper unroll trades waves for registers.** 155 -> 252 -> 256 VGPR and an 888 B spill took the body
  from 3.56 to 18.8 ms. On a latency-bound kernel, check the occupancy limit before adding prefetch.
- **A kernel win is not a token win.** -15.2% of body time became -11.9% of the draft round and -1.4%
  per token, and 59% of the synthetic gain never reached the wall. Report all three numbers, and do not
  price a draft-round change without the acceptance and the round.
- **The head is a separate, smaller story.** The output head is one large GEMV at 605 GB/s and a small
  share of the round; splitting it across cards buys draft milliseconds but changes the reduction and
  costs acceptance. It has its own entry
  ([fused-sharded-draft-head-topk](<../speculative/fused-sharded-draft-head-topk.md>)).
- **A faster body does not rescue a slower drafter.** f16 weights and a half-size LDS tile took 22.0%
  off that drafter's round and 11.3% off its token time, but the arm was still 28.3 against 20.93 ms per
  token, so the production drafter stayed.
- **Some levers are arithmetically closed.** The injection is 5.7% of that draft round, so a 20 ms
  saving was impossible before any measurement; the shared-expert move had a 2.271 ms ceiling against a
  1.34 ms best-case hop plus 9.562 ms to free the card. Do the ceiling arithmetic first.
- **A cheaper drafter is not an n-gram matcher.** The n-gram arm ran on both layouts without errors and
  lost acceptance per position in every domain (-2.6 to -7.6 points) while costing time (+0.19 to
  +2.34%); it replaces the token, not the draft pass (see
  [prompt-lookup-ngram-drafting](../speculative/prompt-lookup-ngram-drafting.md)).

<!-- BEGIN GENERATED REFERENCES -->

## References

- [mw00/project-maya](<https://github.com/mw00/project-maya>)

## Related techniques

- [Warp/wave owns whole weight rows over full K with many nontemporal loads in flight](<./warp-per-row-full-k-skinny-gemv.md>)
- [Fused and vocab-sharded draft-head argmax/top-k reduction](<../speculative/fused-sharded-draft-head-topk.md>)
- [DFlash/DFlash2 block-diffusion drafter](<../speculative/dflash-block-diffusion-drafter.md>)
- [Per-step draft/verify length from acceptance estimate and profiled cost curve](<../speculative/cost-model-per-step-draft-length.md>)
- [Prompt-lookup (n-gram) speculative drafting](<../speculative/prompt-lookup-ngram-drafting.md>)
- [Compile the expert GEMV body separately per weight format](<./per-format-kernel-specialization.md>)
- [Force loop unrolling so per-step arrays stay in registers (Rust/LLVM GPU kernels)](<../low-level-gpu/force-unroll-keep-arrays-in-registers.md>)
- [Fixed-cost decomposition model of bandwidth-bound kernels](<../methodology/fixed-cost-decomposition-streaming-kernel.md>)
- [Pipeline-parallel layer split across GPUs (PP2, contiguous layer blocks)](<../multi-gpu/pipeline-parallel-layer-split.md>)

<!-- END GENERATED REFERENCES -->
