---
id: dead-end-map-of-killed-levers
name: Dead-end map of measured and killed levers
category: methodology
secondary_categories:
  - gemm-gemv
  - launch-fusion
  - moe
summary: Keep one consolidated, capped list of levers that were measured below their bar, each with
  its numbers, the base it was measured on, and the reason it died, so agents and engineers don't
  retry them unless they can say why that reason no longer holds. One project's gfx906 map holds
  fourteen expert-GEMV levers, all but one a loss in the kernel or at the token, and the one that
  reached the token was worth -3.10%; a foreign kernel kit's transferable gains summed to 0 ms/token, and two candidates
  that were bit-exact and looked tuned measured -0.31% and +3.34% because neither was the kernel the
  engine actually dispatched.
hardware:
  - AMD MI325X (gfx942)
  - H200 SXM (sm_90a) 8x NVLink
  - 2x and 3x AMD Instinct MI50 (gfx906, wave64, 32 GB VRAM)
hardware_features:
  - PDL
  - L2 prefetch
  - instruction cache
  - __grid_constant__
  - HIP graphs
  - VGPR pressure
  - 65536 VGPR per CU and 60 CUs per card (gfx906)
model_features:
  - MoE expert GEMV at one token, one expert group per row
  - IQ2_S and IQ3_S quantised expert rows
models:
  - DeepSeek-V4.1-Flash-1017
  - Muse Spark Open 816B-A42B NVFP4 + DFlash2 drafter
  - GLM-5.3-Flash (IQ2_S tier)
  - Qwen3.8-Flash-Next (IQ3_S tier)
bottleneck: other
related:
  - predict-confirm-kill-lever-budget
  - retro-prediction-ledger-assumption-citations
  - ledger-audit-against-receipts
  - agent-team-organization
  - agent-search-diversity-anti-stall
  - lab-to-engine-transfer-pitfalls
  - gate-up-minimum-waves-gfx906
  - verify-emitted-code-before-inferring
projects:
  - project: dsx
    status: default
    date: 2026-10-23
    result: "dense-GEMV restructurings killed: best 2.94 TB/s (q_b) and 2.53 TB/s (wo_b) at 8 tokens vs
      3.5 TB/s kill line; most AMD runner levers below their 1-3% whole-step bars"
  - project: muse-kernel
    status: default
    date: 2026-11-02
    result: decode-layer traps list distilled from ~789 measured leads; e.g. side streams 2.1-35 us
      slower, route-node deletion lost 13-22 us
  - project: muse-serving
    status: default
    date: 2026-11-18
    result: "Nov 17-19 component kills on the AF base: router cast+top8 -8.448/-24.880 us vs >=3 us bar;
      FlashInfer 0.7.2 BF16 QKV slower (M16 20.576 -> 29.120 us)"
  - project: other:project-maya
    status: rejected
    date: 2026-12-07
    result: "A foreign gfx906 kernel kit audited against the project's own path: large shapes
      +13.8% (lm_head) to +73.3% (Q8_0 4096x8192) slower, small n=512 shapes -16.0% (Q6K) to -65.6%
      (IQ4XS) faster, MoE down -23.6/-26.0%; the reducers were bit-exact, the IQ4NL arm was not
      (maxabs 1.47e-3) and Q4_0 differed semantically (maxabs 1.601); summed over the shapes actually
      served the transferable gain was 0 ms per token and the one end-to-end arm lost 0.09%"
  - project: other:project-maya
    status: rejected
    date: 2026-12-09
    result: "Three occupancy arms on the gate/up expert kernel at 181/200 GB/s: 256 threads and 88
      VGPR -31.6%, twice the blocks +7%, a 32-VGPR occupancy form -480% with 184 B of spill; the
      kernel was waiting inside each wave, not for waves"
  - project: other:project-maya
    status: rejected
    date: 2026-12-07
    result: "Prefetching the next stage's weights as a last group per row bought -3.02% at
      one-third width in the kernel and nothing at the token; doing all four passes at once needs 80
      extra words per lane, which does not fit"
  - project: other:project-maya
    status: rejected
    date: 2026-12-07
    result: "An LDS sign table in place of the arithmetic sign expansion measured 0 to -2.5% (193.7
      against 194.1 us at k=8, 83.3 against 81.2 us at k=3) against a -17.9% wall-time target; the
      global-memory variant lost 44.2 / 49.1% while carrying 17 instead of 13 spill slots"
  - project: other:project-maya
    status: rejected
    date: 2026-12-09
    result: "Preloading the next iteration's activation before the weight loop (one wait moved) won
      15.1 / 20.6% on the down kernel (22.32 us against 26.40/28.68 us) and lost at the pillar:
      +0.39 / +0.14%, with gate/up +5.6% and attention +8.7% in the kernel as well"
  - project: other:project-maya
    status: rejected
    date: 2026-12-09
    result: "A 49-VGPR cap that ran five waves per SIMD spill-free measured 37.0-37.9 us against a
      37.4-38.0 us control (-1.0%, spread 1.5%) and 94.0 -> 89.0 us (-5.4%) on the layer-split form -
      a kernel win under the project's release bar"
  - project: other:project-maya
    status: rejected
    date: 2026-12-03
    result: "Decoding Q6_K as float instead of the existing variant took 0.695 -> 0.62 ms (-0.07 ms),
      under the 0.2 ms bar: the 2.9x byte saving was eaten by 2.26x more instructions. A dp4a arm
      measured 0.29-0.33 ms (-0.37 to -0.40 ms) but needed a new numeric contract"
  - project: other:project-maya
    status: rejected
    date: 2026-11-29
    result: "Two bit-exact candidates at the live gate/up paste point: the tuned form -0.31% on
      decode / +0.68% on the window, the hoisted-codebook form +3.34% / +5.68%; the kernel the engine
      actually dispatched was not the tuned one (181.26 us over 8,476 calls against 157.66 us
      standalone), and the prefill path did not contain it at all (+/-0.6% in all eight arms)"
lineage:
  origin: Original to the project's projects. The traps/leads files and their retry rule were written
    by the project's Muse kernel team; the dsx kill lines come from the predict-then-confirm budget
    practice in dsx's AMD runner notes and a Codex six-hour optimization session. The gfx906 expert
    map is this project's own audit of its low-bit expert kernels, measured on MI50 cards.
  credit:
    - the project team
    - Muse kernel team agents
    - Muse serving team agents
    - Codex dsx AMD session
    - Bman0815 (@Bman0815, Project Maya MI50 measurements)
  confidence: high
  source_urls:
    - https://github.com/mw00/project-maya
---

## What it does

When many agents (or engineers) optimize the same code for weeks, the same tempting ideas come back: fuse the router,
add a side stream, prefetch into L2, deepen the ring. Each one was already measured and lost. A dead-end map is the
file that stops the rerun. Every entry names the lever, the base it was measured on, the measured cost against its
bar, and why it died. The map is read before each attempt.

## How it works

The Muse kernel team's version is the most developed. `hj/knowledge/muse_decode_layer-traps.md` is headed
"mechanism-level dead ends with their measured cost; at most 30". Its rules:

- Each line gives the base file it was measured on (a SHA prefix, attempt or candidate name) and the source line.
- "A trap can be retried only by naming the reason it died and why that reason no longer holds."
- Per-entry evidence is audited (`hj/research/traps-audit-1102.md`).
- The companion `-leads.md` file holds open leads, ranked. Agents claim a lead by adding "(claimed: <family> <date
  time>)" and replace the claim with the measured result. When a lead is built and kept, or measured dead, it moves
  out of leads and into traps.

The cap at 30 entries forces consolidation: entries describe mechanisms ("side streams of any kind"), not single
candidates.

dsx's version lives in its runner notes as budget items. Each item states the measured cost, the bottleneck, a
predicted gain, a confirming microbenchmark and a kill line, then records the result in place. The Codex AMD session
wrote each experiment (E5-E25) with its prediction and a reject threshold before running it.

### A gfx906 expert-GEMV map

The third version is a per-kernel map on 2x and 3x MI50: every lever that was tried on the low-bit expert gate/up
and down kernels, with the kernel delta and the token delta side by side. Fourteen levers, one adopted:

```
lever                        kernel                        token          verdict
---------------------------  ----------------------------  -------------  ----------
dead-branch split            128->61 VGPR, 1->2 blocks     -3.10%         ADOPTED
register cap to 64 VGPR      -16.7% full / -11.4% largest  not run        kernel-only
  same lever, cap 84 VGPR    +14.7%                        not run        -
next-stage prefetch group    -3.02% at 1/3 width           none           dead
LDS sign table               0 to -2.5%                    none           dead
  global-memory variant      -44.2 / -49.1%                none           dead
foreign kit, large shapes    +13.8% to +73.3%              -0.09% (DPP)   dead
foreign kit, n=512 shapes    -16.0% to -65.6%              0 ms/token     dead
256 threads / 88 VGPR        -31.6%                        none           dead
twice the blocks             +7%                           none           dead
32-VGPR occupancy form       -480% (184 B spill)           none           dead
activation preload           -15.1 / -20.6% (down)         +0.39/+0.14%   dead
49-VGPR cap                  -1.0% / -5.4% layer split     not run        under bar
Q6_K as float                0.695 -> 0.62 ms              not run        under bar
tuned kernel, paste point    measured on the opt-in path   -0.31%         dead
hoisted-codebook kernel      bit-exact, same path          +3.34%         dead
```

Two things make this map worth keeping in this form. The kernel column and the token column disagree in both
directions: a 15-20% kernel win can be worth nothing at the step (activation preload), and a lever can lose in the
kernel and still be the only one that reaches the token (the split, whose kernel win was -14.9% and whose token win
was -3.10%). A map that records only kernel numbers would have adopted four more levers and missed the one that
worked.

The audit that produced the foreign-kit row is the other reusable part. Both sides compute the same dot product, the
kit stages the activation once per block in LDS and sets 32 rows per block where the project's path reads the
activation per row and launches one block per output row. That wins at n=512 (8.5 blocks per CU, lattice full) and
loses at large shapes. Summing the per-shape gains over the shapes actually served gave **0 ms per token** - the
per-shape wins and losses cancel, which is why "it is faster on this shape" is not an adoption argument.

## Why it fits the hardware and the model

The map is hardware-specific by design: a trap measured on H200 with PDL and 132 SMs does not transfer to an MI325X.
Each entry therefore carries its base and machine. The method pays off most where many small levers each promise
under 1-3% and noise is close to that size, which is the late stage of every decode-optimization campaign here.

On gfx906 the entries cluster by resource, not by code: VGPR ceiling (register caps, occupancy forms), instruction
issue (sign tables, float decode), and dependency depth (preload, prefetch groups). Once one lever in a cluster has
died for a stated reason, the others in the same cluster usually die for the same reason - which is why the map is
grouped that way rather than by date.

## Results

**dsx on MI325X (2026-10-23).** Dense products for 1-16 tokens took 4.75 ms of a 22.1 ms B=8 step (~8.0 GB at
~1.7 TB/s; floor at 5 TB/s 1.6 ms). The budget predicted 2.5-3 ms/step (~12%) from a kernel that keeps >= 40 KB per
CU in flight, and set the kill line at 3.5 TB/s on a standalone wo_b microbenchmark (5120 x 8192 FP8, 8 tokens).
Result: killed. At 8 tokens the best variants reached 2.94 TB/s (q_b, 2 tiles per wave sharing activation loads) and
2.53 TB/s (wo_b), against 2.77 / 2.41 for the current structure. Loading whole k-slices first or partial sums without
atomics did no better. wo_b fell to 3.78 / 2.41 / 1.47 TB/s at 1 / 8 / 16 tokens, and small products (wq_a 6.5 MB,
sh_w1 11.8 MB) stayed at 1-1.7 TB/s, which only fusing products would fix.

**dsx AMD six-hour session (Codex, 2026-10-24/25).** B4 baseline ~16.1 ms/step (expert gate/up 2.89 ms, down
1.72 ms). Rejected: BF16 BLAS at 4 tokens (E5, `DSXA_BBLAS_MIN=4`), batch graph replay (E6, regressed the speculative
workload), expert k-split sweep (E7), separate single-token expert entry (E8, `DSXA_XG_SPLIT=1`, adds 80 launches per
step), the performance governor (E10: clocks already ~2042 of 2100 MHz, at most ~3% possible), dense prefetch U1/U4/U8
(65.7 / 64.4 / 62.1 vs 65.6 / 65.4 TPS), and CPU sampling micro-tweaks (preallocation ~778 vs ~780 us native exp;
degree-9 exp approximation ~888 us). Later screens the same night also died: higher native-FP4 target placement
(5186 native / 10174 CB3 experts) gave 377.90 / 360.17 aggregate TPS with TTFT 6.83 / 6.74 s against the baseline
placement's ~365-424 and ~5.3-5.9 s, so more FP4 was rejected for the prefill loss; a BF16 draft observe boundary
(altered draft rounding) replayed at 374.31 aggregate vs 393.37 / 379.36 baseline; MTP graph capture regressed to
148.12; and a longer trained draft block (K7) fell to 119.21 aggregate TPS against native K5's 390.06. One budgeted
item was a bound, not a loss: `batch_verify` cloned every slot's whole Engram history to use only its last n-gram
tokens (~16 MB per verify step at B=8 x 256K, estimated 0.3-1 ms CPU), and E3 bounded the copy to the n-gram tail.

**Muse kernel decode-layer traps (H200).** Measured losses include deleting the route node with a serial top-8 in a
neighbour (13-22 us, 5.5-7.5% at d1), native top-8 replacement (0.5-8% worse), static cyclic MoE items (-2.09%),
head-owned decode1 without split merge (7.2-35.2 us worse), row-TMA KV gathers (+26.5-74.1 us), entry-PDL O32 prewait
(QKV end 8.86 -> 9.30 us), prewait deeper than 2 stages (+0.5-8 us), side streams (2.1-35 us slower, each join >= 2
us; the harness also forbids them), L2 prefetch from inside attention (2.6-5.1 us slower), stream-K saturating near
96 CTAs, an unfenced one-kernel layer that crashed, and persistent-kernel edges within 1.4-2.7% (a last-arriver
global edge costs 1.35 us against 0.56 us for an empty PDL boundary). Early PDL triggers at T<=8 saved <=0.74 us, and
running the T1 unpooler co-resident with the MoE tail lost (.948-.990). The same map records
small keeps: post-QKV attention PDL (+0.746% sliding v1), an evict-last 6 MiB unpooler prefetch (+0.557% d1),
`__grid_constant__` cutting the route stub 4.2 -> 0.6 us, and an instruction-cache cold-start cost of ~18 ns per line
(38.6 KB of dead code cost +7.4 / +8.6 us on big kernels). Exp throughput was not the limit at small T (XU 1.74-17.34%
active).

**Muse serving (Nov 17-19, H200 TP8, exact AF base).** Router004642 cast+top8 fusion saved -8.448 / -24.880 us at
16 / 32 rows against a >= 3 us requirement (kill). Plain-BF16 QKV via FlashInfer 0.7.2 was slower at every pair (M16
20.576 -> 29.120 us, M32 21.168 -> 41.120 us). QKV prefetch saved 1.568 / 1.840 and 2.128 / 1.552 us against a 2.5 us
bar. The independent KV-head graph failed raw BF16 output checks. Original-prefix prefetch moved walls +2.25 / -0.06 /
-0.71 / +0.31% (excluded). Normalization fusion saved a fraction of a millisecond per layer as a component but regressed the stack at
every load (parked). Astra's seven-case skinny GEMM saved 1.312 / 1.520 us (M24 pooler / unpooler), below its 0.200 ms and +0.5%
release gates. An unpooler-only replacement was held: even a complete 5 us replacement modeled only 0.137 / 0.143 ms,
below the 0.200 ms gate. Stopping the WGS sync was also measured below its bar.

**gfx906 expert map (2x and 3x MI50, Nov-Dec 2026).** The table above is the map; three rows carry the lesson.
The dead-branch split is the only lever of the fourteen that reached the token: 128 -> 61 VGPR, 44 B private -> 0,
13 spills -> 0, one to two blocks per CU, -0.845 ms per token (-3.10%) at the tensor-parallel pillar of 27.876 ms,
bit-exact in 10/10 arm requests against a same-tree control at -0.11%. The activation preload won 15.1 / 20.6% in
the down kernel (22.32 us against 26.40/28.68 us) and +0.39 / +0.14% at the pillar, with the gate/up and attention
kernels 5.6% and 8.7% slower in the same sweep. The paste-point row is the strongest warning: two candidates were
bit-exact (KL 0.000000, max absolute logit difference 0, top-1 900/900) and measured -0.31% and +3.34%, because the
engine dispatched a different gate/up instantiation (181.26 us over 8,476 calls) than the one that had been tuned
(157.66 us standalone), and the prefill path did not contain the kernel at all - eight arms all within +/-0.6%.

A fourth row is not a lever but a budget: the decode passes were inventoried by bytes, blocks and time, and three
small passes with 8/32/64 blocks account for 3.68, 1.00 and 0.77 ms of a 5.5 ms per-token block (17%). The rule the
project took from that is "the router and the shared mix are the lever, not more blocks everywhere" - filling empty
block slots in a pass that is already waiting does not pay.

## Tradeoffs and pitfalls

- Component savings are not additive. Matched whole-stack walls after each landing are the arbiter (Muse serving
  normalization: component win, stack loss at every load).
- Kernel microbenchmark gains rarely matched end-to-end coding replays on the AMD runner.
- An entry without its base goes stale silently: a trap measured before a big restructure may no longer hold, which is
  why the retry rule asks for the reason it died, not a ban.
- An uncapped list stops being read. The 30-entry cap keeps it to mechanisms.
- **Record the kernel delta and the token delta in the same row.** Of fourteen gfx906 levers, four looked like wins of
  10% or more in the kernel and one of those transferred; a map with only kernel numbers would have adopted the wrong
  four.
- **The base must include the kernel identity, not just the file.** The paste-point candidates were measured on an
  instantiation the engine never dispatched; the row says "tuned form", not "the gate/up kernel", or it will be
  retried by the next agent against the live one.
- **A lever that dies in one path may be blind in the other.** The same kernel was absent from the prefill path
  entirely, so a prefill reading of the lever was structurally impossible - the measurement had to say so before the
  arm was run.
- **A win at one shape is not a win.** The foreign kit's per-shape gains summed to zero over the shapes actually
  served; sum over the served mix before writing a row.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [mw00/project-maya](<https://github.com/mw00/project-maya>)

## Related techniques

- [Predicted gain, confirming measurement and kill line per lever](<./predict-confirm-kill-lever-budget.md>)
- [Retro-prediction ledger, cited assumptions and realized/predicted discounts](<./retro-prediction-ledger-assumption-citations.md>)
- [Audit the experiment ledger against primary result receipts](<./ledger-audit-against-receipts.md>)
- [Agent team organization by owned measured gap](<./agent-team-organization.md>)
- [Search diversity and anti-stall mechanisms for agent kernel search](<./agent-search-diversity-anti-stall.md>)
- [Lab-to-engine gain transfer pitfalls](<./lab-to-engine-transfer-pitfalls.md>)
- [Two blocks per CU on the gate/up expert kernel by moving a cold branch out, not by a declared wave count](<../moe/gate-up-minimum-waves-gfx906.md>)
- [Verify emitted code identity before inferring mechanisms](<./verify-emitted-code-before-inferring.md>)

<!-- END GENERATED REFERENCES -->
