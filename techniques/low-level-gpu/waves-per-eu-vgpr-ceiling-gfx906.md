---
id: waves-per-eu-vgpr-ceiling-gfx906
name: "waves_per_eu is a VGPR ceiling: when a wave-count declaration buys occupancy and when it buys spill"
category: low-level-gpu
secondary_categories:
  - moe
  - gemm-gemv
  - hardware-os
summary: Declaring `amdgpu_waves_per_eu(N)` caps a kernel at 256/N VGPR per lane, so it is an
  occupancy lever only for a kernel whose body sits at that cap. On 2x MI50 (gfx906) declaring 3 -> 2
  waves on the low-bit expert gate/up kernel removed spill slots (84 -> 39) and cut kernel time
  80.66 -> 59.56 us (-26.2%), token 27.88 -> 27.45 ms, bit-exact. Swept over the whole production
  binary the same lever found only two kernels at a cap and changed nothing (21.008 ms / 47.60 t/s,
  0.00 ms deviation), made a 116-VGPR state kernel 2.1x slower at three waves and 3.5x at four, and
  an ILP scheduling build that raised the VGPR sum 24.4% lost 3.4% of decode throughput.
hardware:
  - 2x AMD Instinct MI50 (gfx906, wave64, 32 GB VRAM)
  - 3x AMD Instinct MI50 (gfx906, wave64, 32 GB VRAM)
  - 60 compute units per card, 65536 VGPR per CU (256 KiB), 64 KiB LDS per CU
  - 4 MiB L2 per card, PCIe host links, no peer-to-peer
hardware_features:
  - wave64 execution model
  - 256 VGPR per lane hard cap, 256/N under a waves-per-EU attribute
  - one block of 512 threads at 128 VGPR fills the register file exactly
  - scratch (spill) memory in global memory, counted per kernel in the ELF notes
model_features:
  - MoE with top-10 routing and quantised expert rows (IQ3_S, 256-value groups)
  - MoE with 288 routed experts and top-8 routing (IQ2_S)
  - a state-space/norm step whose dependency chain is long and not occupancy-bound
models:
  - Qwen3.8-Flash-Next (IQ3_S tier)
  - GLM-5.3-Flash (IQ2_S tier)
bottleneck: latency
related:
  - gate-up-minimum-waves-gfx906
  - launch-bounds-register-cap-occupancy
  - move-thread-arrays-to-lds-to-avoid-spill
  - pick-list-split-k4-gfx906
  - warp-owned-k-slice-gemv-moe-t1
  - littles-law-bytes-in-flight-weight-streaming
  - sass-resource-build-gate
  - instruction-cache-hot-code-budget
projects:
  - project: other:project-maya
    status: default
    date: 2026-11-19
    result: "Declaring 3 -> 2 waves per EU on the IQ3_S expert gate/up kernel cut the spill
      declaration from 84 to 39 slots; gate/up 80.66 -> 59.56 us (-26.2%), the expert step -17.2%,
      the token 27.88 -> 27.45 ms, bit-exact (the whole-binary hash matched across arms), 2x MI50
      layer split, 100% resident, 32k context"
  - project: other:project-maya
    status: rejected
    date: 2026-11-24
    result: "Sweep of the attribute over every production kernel (2/3/4 waves): only two kernels sit
      at a cap - gate/up at 61 VGPR / 3 waves and down at 83 VGPR, where 3 and 4 waves tied at
      26.7/26.8 us; with every best value set as default the sum arm measured 21.008 ms / 47.60 t/s,
      exactly the existing anchor, 0.00 ms deviation, so the lever was closed"
  - project: other:project-maya
    status: rejected
    date: 2026-11-24
    result: "A 116-VGPR state/norm kernel at 2 waves became 2.1x slower at 3 waves (84 VGPR + 196 B
      scratch) and 3.5x slower at 4 waves (64 VGPR + 308 B); the dependency chain, not occupancy,
      sets its time"
  - project: other:project-maya
    status: rejected
    date: 2026-11-24
    result: "Halving the waves per row group (WAVE_R=2, VGPR 27 -> 52, 9 -> 4 waves in flight) lost
      3.8 / 4.7% on the first variant and 0.5-4.7% on the other four, all the same sign; the one
      positive detail was a four-wave Q6_K variant at -10.6 / -13.7% for n_out >= 6144, which turned
      into +7.0% at n_out 2560"
  - project: other:project-maya
    status: rejected
    date: 2026-11-22
    result: "Building with the ILP scheduling strategy raised the VGPR sum 146,721 -> 182,475
      (+24.4%), spill kernels 163 -> 226, spill sum 8,510 -> 11,565 and kernels at the 256-VGPR cap
      25 -> 55; decode 42.95 -> 41.50 t/s (-3.4%, 2/2 rounds negative), prefill 963.4 -> 962.1 ms
      (+/-0.1%)"
  - project: other:project-maya
    status: rejected
    date: 2026-11-24
    result: "Spill scan over the top-20 decode kernels: 19 of 20 had 0 B scratch and 0 spills; the
      single hit carried 128 VGPR + 172 B scratch / 42 spills and is only reachable through a
      reduction-group change that reorders the summation (not bit-exact, blocked); prefill spills
      accounted for 1.879 s = 2.7% of kernel time and 0% at the decode rate, over 10,551 ms of
      kernel time and 657,411 dispatches"
  - project: other:project-maya
    status: experimental
    date: 2026-11-24
    result: "Four rows per lane and two groups per block lost 43% and 2.6% (120 -> 200 VGPR = 1
      wave per SIMD); the inversion - one row per 16-lane half, 61 VGPR = 3 waves - won 50.5 -> 48.2
      us (L17) and 51.6 -> 49.3 us (L40), 278 -> 292 GB/s, MoE step 82.9 -> 74.2 us; with the same
      body and the same 61 VGPR, waves 2/3/4 measured 51.5 / 48.2 / 51.5 us, so 3.3 us of it is the
      declaration alone. Kept on the kernel rule only: both end-to-end rounds had the opposite sign
      (+0.045 / +0.314 ms)"
  - project: other:project-maya
    status: rejected
    date: 2026-12-09
    result: "Register caps on the expert down kernel: VGPR 60/60/48/40/36 with spill 0/0/64/112/140 B
      gave 37.7/37.6/77.0/112.9/140.1 us (+104 / +199 / +271%); the spill-free 49-VGPR form measured
      37.0-37.9 us against a 37.4-38.0 us control (-1.0%) and 94.0 -> 89.0 us (-5.4%) on the
      layer-split form, with 438/438 bit-gate positions at 0 ULP"
  - project: other:project-maya
    status: rejected
    date: 2026-12-09
    result: "Rows-per-block sweep on the IQ3_S down kernel: production 118.94/118.60 us (244.7 GB/s),
      4 rows 117.73/118.65 (+1.0 / -0.1%), 2 rows 122.30/123.49 (-3.2 / -3.6%), 8 rows
      150.04/150.06 (-31.6%), 16 rows 209.20/210.63 (-90.3 / -88.4%); the 3-wave form carries 949
      instructions and 77 VGPR against 683 and 64 for the 4-wave form, 342 against 257 instructions
      per row"
  - project: other:project-maya
    status: rejected
    date: 2026-12-09
    result: "A serial-row-chain body with a 49-VGPR cap reached 89.42 us (-6.8%, 6/6) at k=8 against
      95.98 us (224.0 GB/s, 28.9%), but the same cap without the chain measured 323.22 us (+237%) and
      the 6- and 7-block caps 398.99 and 415.67 us; at k=3 the chain form was 37.15 us (-1.0%, spread
      1.88%) against 63.71 us"
lineage:
  origin: The wave-count attribute, the register-cap variants and the whole-binary sweep are this
    project's own measurements on gfx906. The mechanism - a waves-per-EU attribute that caps VGPR at
    256/N - is documented AMD compiler behaviour; the finding that the declaration is a VGPR budget
    rather than an accelerator, and the map of which kernels sit at a cap, come from this project's
    ledger. The gate/up block-residency case that shares this attribute is a separate entry
    (gate-up-minimum-waves-gfx906).
  credit:
    - Bman0815 (@Bman0815, Project Maya MI50 measurements)
    - DeepSeek V4.1 Flash (1017), entry drafting from measured data
  confidence: high
  source_urls:
    - https://github.com/mw00/project-maya
---

## What it does

`amdgpu_waves_per_eu(N)` is a per-kernel attribute that tells the compiler how many waves per SIMD
must stay resident. On gfx906 it works as a register ceiling: the register file holds 256 VGPR per
lane, so N waves means **256/N VGPR**, i.e. 128 at N=2, 85 at N=3 and 64 at N=4. Declaring more
waves is therefore the same act as declaring fewer registers, and the compiler pays for it in spill.

That makes the attribute a budget decision, not a speed switch. It changes a kernel only if the body
sits at or above the new cap. Where it does, two things happen at once: the block gains wave slots,
and the values that no longer fit go to scratch memory in global memory. Which of the two wins is
measurable per kernel and is not predictable from the wave count alone.

The measurements below cover both outcomes on the same two cards. The declaration won once, by a
lot: 84 -> 39 spill slots and 80.66 -> 59.56 us of kernel time on the IQ3_S expert gate/up kernel,
which carried through to 27.88 -> 27.45 ms per token. Swept over the whole production binary it then
found nothing left to win (21.008 ms / 47.60 t/s, 0.00 ms deviation), made one 116-VGPR kernel 2.1x
and 3.5x slower at three and four waves, and could not rescue a build whose VGPR sum grew 24.4%.

## How it works

### The arithmetic

```
256 VGPR per lane / N waves  ->  cap
N=2 -> 128      512 threads x 128 = 65536 = the whole file = 1 block per CU
N=3 ->  85      (the compiler rounds to 84)
N=4 ->  64      2 blocks per CU
```

A kernel at 61 VGPR is under every one of these caps and the attribute cannot touch it. A kernel
sitting at 84 VGPR has 85 registers at N=3 but only 64 at N=4, so the fourth wave has to be bought
with spill. A kernel at 116 VGPR fits only two waves and any higher declaration forces it to give
up registers.

### The case that won: 84 -> 39 spill slots

On the low-bit (IQ3_S) expert gate/up kernel of a top-10 MoE, declaring 2 waves instead of 3 cut the
spill declaration from 84 to 39 slots. The kernel went from 80.66 to **59.56 us** (-26.2%), the
expert step of the layer fell 17.2%, and the token from 27.88 to **27.45 ms**. The whole-binary hash
was identical across arms, so the arithmetic did not move.

The direction is the opposite of the intuition that "more waves is more parallelism": here *fewer*
declared waves (3 -> 2 is a *higher* VGPR ceiling, 85 -> 128) is what removed the spill. That is the
whole point of the arithmetic above - the declaration names waves, the compiler hears registers.

### The case that lost: a 116-VGPR state kernel

The same sweep hit a state/norm kernel at 116 VGPR, 2 waves, 0 B scratch. Declared at 3 waves it
had to fit 84 VGPR and spilled 196 B: **2.1x slower**. At 4 waves it fit 64 VGPR and spilled 308 B:
**3.5x slower**. Its time is set by one long dependency chain, so the extra resident waves had
nothing to hide - the kernel was never waiting for occupancy.

This is the diagnostic value of the sweep: a kernel that gets dramatically slower when you give it
more waves is telling you it is latency-bound, not occupancy-bound.

### The sweep over the production binary

Sweeping N=2/3/4 over every kernel in the production set found exactly two kernels sitting at a cap:

```
gate/up      61 VGPR, 3 waves    - already optimal (the winning case above)
down         83 VGPR             - 3 and 4 waves tied at 26.7 / 26.8 us
everything else                  - 20-54 VGPR, below every cap
```

Two arms at the top-k kernel produced the *same instruction image*, bit for bit, which is the
cleanest possible statement that the attribute did nothing there. A third kernel under the same
three-wave declaration measured 36.35/36.80 against 36.65/36.40 t/s - neutral, with 2-13 VGPR of
spill; the cap was already a deliberate choice there and the declaration only confirmed it. Setting
every best value as the default and measuring the whole step gave **21.008 ms / 47.60 t/s**,
exactly the existing anchor, with **0.00 ms** deviation. The lever is closed on this binary:
production already sat at its optimum.

### The negative arms that share the axis

**Halving waves in flight.** A row-group switch that halves the waves per row group (VGPR 27 -> 52,
i.e. 9 -> 4 waves in flight) lost on all five variants: +3.8 / +4.7%, +4.7 / +4.6%, +4.1 / +4.1%,
+2.4 / +2.2%, +0.5 / +2.3%. The one detail with a positive sign - a four-wave Q6_K variant at
-10.6 / -13.7% for n_out >= 6144 - inverted to +7.0% at n_out 2560, because the block count falls as
n_out/(4 x warps per block). An empty arm in the same round exposed a -1.85% ghost gain: the
reference happened to draw the slow state twice, and only the byte-identical clone showed it.

**Raising the VGPR sum with a build flag.** The ILP scheduling strategy is the same trade at build
level: it keeps more values live. VGPR sum 146,721 -> 182,475 (+24.4%), spill kernels 163 -> 226,
spill sum 8,510 -> 11,565, kernels at the 256 cap 25 -> 55. Decode 42.95 -> 41.50 t/s (-3.4%, 2/2
rounds negative) while prefill stayed flat (963.4 -> 962.1 ms, +/-0.1%). Small 36-50-VGPR kernels
were inflated to the 256 cap and spilled - the opposite of what the attribute is for.

**Caps on the down kernel.** Forcing 4, 5, 6 and 7 resident blocks (VGPR 48/40/36 and spill
64/112/140 B) cost +104 / +199 / +271% (77.0 / 112.9 / 140.1 us against 37.7 / 37.6 us). A
spill-free 49-VGPR form was flat at 37.0-37.9 us against a 37.4-38.0 us control (-1.0%) and won
5.4% only on the layer-split form (94.0 -> 89.0 us). A rows-per-block sweep around the same kernel
lost monotonically: 2 rows -3.2 / -3.6%, 8 rows -31.6%, 16 rows -90.3 / -88.4%, against
118.94/118.60 us production at 244.7 GB/s. The 3-wave form needs 949 instructions and 77 VGPR where
the 4-wave form needs 683 and 64 - 342 against 257 instructions per row - so the extra wave was
bought with instruction issue, not with parallelism.

**Where the spill actually is.** A scan of the top-20 decode kernels by "scratch size > 0" found 19
of 20 clean: 0 B scratch, 0 spills. The one hit (128 VGPR, 172 B, 42 spills) can only be capped by
changing the reduction group, which reorders the summation and is therefore not bit-exact - blocked
by the project's exactness rule. Prefill spills existed (1.879 s = 2.7% of kernel time) but bought
nothing at the decode rate. At that point the binary spent 10,551 ms of kernel time in 657,411
dispatches and the spill inventory was empty: the axis was exhausted, not unexplored.

## Why it fits the hardware and the model

gfx906 has 256 VGPR per lane and 60 CUs, and its 512-thread blocks make the register file the
occupancy unit: 128 VGPR is exactly one block per CU, 64 is two. There is no async copy path for
weight tiles, so instruction issue and load latency are what the kernel waits on, and a wave that
gains a slot but loses registers to scratch has traded a cheap resource for an expensive one.

The MoE shape supplies the case where it works: an expert gate/up row is a handful of small scalar
loads feeding a dot chain, and at small batch the body is compact enough that 84 -> 39 spill slots
is a real fraction of its work. It also supplies the case where it fails: the state/norm step of the
same layer is one long chain, and no amount of resident waves shortens it.

## Results

| project | variant | conditions | result |
|---|---|---|---|
| maya | waves 3 -> 2, IQ3_S gate/up | 2x MI50, layer split, 32k, 100% resident | 80.66 -> 59.56 us (-26.2%), step -17.2%, token 27.88 -> 27.45 ms, bit-exact |
| maya | sweep 2/3/4 over the production set | same box | only gate/up (61 VGPR) and down (83 VGPR) at a cap; 3 vs 4 waves tied at 26.7 / 26.8 us |
| maya | sum arm, all best values as default | same box | 21.008 ms / 47.60 t/s, 0.00 ms deviation from the anchor |
| maya | 116-VGPR state kernel at 3 / 4 waves | same box | +196 B / +308 B scratch, 2.1x / 3.5x slower |
| maya | WAVE_R=2 (27 -> 52 VGPR, 9 -> 4 waves) | 5 variants, 2 rounds each | -3.8 to -4.7% on V1, negative on all five |
| maya | four-wave Q6_K variant | n_out 2560 / 6144 | +7.0% at 2560, -10.6 / -13.7% at >= 6144 |
| maya | ILP scheduling build | 2 rounds | 42.95 -> 41.50 t/s (-3.4%), VGPR sum +24.4% |
| maya | down kernel caps 4/5/6/7 blocks | 3x MI50, IQ2_S | +104 / +199 / +271% |
| maya | down rows 2/8/16 | IQ3_S, 6 cases x 8 arms | -3.2 / -31.6 / -90.3% |
| maya | spill scan top-20 decode kernels | 10,551 ms kernel time, 657,411 dispatches | 19/20 at 0 B scratch; the one hit needs a non-bit-exact reduction change |

## Tradeoffs and pitfalls

- **A declared wave count is a register cap.** Read N as 256/N VGPR before reading it as occupancy.
  On this binary the winning move was to *lower* N (raise the ceiling) and remove spill.
- **It only moves kernels at a cap.** 19 of the 20 decode kernels sat at 20-54 VGPR and could not be
  touched; two arms at the same kernel produced the same instruction image. Check the VGPR count of
  the built object first, not the source.
- **Spill is the price, and it is per thread.** 64 B of scratch at 512 threads is 32 KiB per block
  and lands in global memory; at 140 B the kernel was 3.7x slower.
- **A big slowdown when you add waves is a diagnosis, not a failure.** The 116-VGPR kernel at 2.1x
  and 3.5x identified itself as latency-bound.
- **Build flags move the same number.** The ILP strategy raised the VGPR sum 24.4% and cost 3.4% of
  decode while leaving prefill flat - a build-wide lever that trades exactly like the per-kernel one.
- **One block per CU on a 60-CU grid is not automatically right.** When the grid is exactly the CU
  count, the wave count equals the CU count and the last block loses a wave; block count +/-1 has to
  be measured rather than assumed.
- **Small wins below the noise floor need the kernel rule.** The 3.3 us that the declaration alone
  was worth on the gate/up body disappeared end-to-end (+0.045 / +0.314 ms, both against the
  candidate), so it was kept on the kernel rule and not claimed as a token gain.
- **An empty arm is part of this axis.** The -1.85% ghost gain in the wave-halving round came from a
  reference that drew the slow state twice; only a byte-identical clone arm exposed it.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [mw00/project-maya](<https://github.com/mw00/project-maya>)

## Related techniques

- [Two blocks per CU on the gate/up expert kernel by moving a cold branch out, not by a declared wave count](<../moe/gate-up-minimum-waves-gfx906.md>)
- [Register caps and smaller per-warp work to raise occupancy class](<./launch-bounds-register-cap-occupancy.md>)
- [Move per-thread solve state into shared memory to stop VGPR spills](<./move-thread-arrays-to-lds-to-avoid-spill.md>)
- [Two row slots per expert on the MoE down projection (half the grid, half the table chains)](<./pick-list-split-k4-gfx906.md>)
- [Warp-owned K-slice GEMV MoE at one token (lee101 g1 / gk paths)](<../moe/warp-owned-k-slice-gemv-moe-t1.md>)
- [Little's-law bytes-in-flight sizing for HBM weight streaming](<./littles-law-bytes-in-flight-weight-streaming.md>)
- [Zero-spill / register build gate before timing](<../methodology/sass-resource-build-gate.md>)
- [Instruction-cache budget: dead, cold and run-once code slows tuned kernels](<./instruction-cache-hot-code-budget.md>)

<!-- END GENERATED REFERENCES -->
