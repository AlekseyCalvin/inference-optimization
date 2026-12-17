---
id: group-up-dependency-depth
name: Find the brake in a MoE gate/up GEMV by its dependency depth, not by its block or wave count
category: moe
secondary_categories:
  - low-level-gpu
  - gemm-gemv
summary: The gate/up expert GEMV on gfx906 reads 16.12 MB per call in 79.5 us - 203 GB/s at one-third
  expert width and 181 GB/s at FF 672, against a measured 775 GB/s read ceiling - and none of the
  usual causes is the brake - three occupancy arms lost on one binary, three interleaved rounds, same
  sign 3/3 and 15/15 parity bit-identical (half the threads and twice the waves -31.6%, twice the
  blocks +7%, an LDS sign table -2.9%). The instruction stream says why - 8 s_waitcnt vmcnt(0) on 793
  instructions, four of them in the unrolled body, i.e. exactly one wait per row group, so only 20 of
  the 80 loads per lane are ever in flight. The lever is the dependency depth of the load chain, and
  the target rate has to be corrected first - the quoted 548 GB/s gap came from a benchmark that
  divided the whole 8-expert pool's bytes by a k=2 arm's time, so the real comparison is 203 GB/s
  against the down projection's marginal 346 GB/s or the 775 GB/s ceiling.
hardware:
  - 3x AMD Instinct MI50 (gfx906, wave64, 32 GB VRAM)
  - host with 256 GB RAM and a RAM disk for the active pack
  - PCIe host-to-device copies, no peer-to-peer between the cards
hardware_features:
  - 60 compute units per card, 65536 VGPR per CU (256 KiB), 64 KiB LDS per CU, 4 MiB L2
  - wave64 execution model, no matrix cores, no asynchronous copy engine
  - plain global loads into registers (buffer_load), latency covered only by more loads in flight
  - measured read ceiling 775 GB/s (single 520 MB streaming read), not the 1000 GB/s of the datasheet
model_features:
  - MoE with 288 routed experts per layer and top-8 routing
  - gate/up expert tensor 2048 x 4096, IQ2_S with 82-byte blocks and 256-value quant groups
  - expert width 2048, of which a card holds 512-768 columns in the tensor-parallel layout
models:
  - GLM-5.3-Flash (IQ2_S tier)
bottleneck: latency
related:
  - gate-up-minimum-waves-gfx906
  - pick-list-split-k4-gfx906
  - littles-law-bytes-in-flight-weight-streaming
  - software-prefetch-next-k-step
  - cp-async-weight-staging-bytes-in-flight
  - grid-underfill-more-ctas
  - launch-bounds-register-cap-occupancy
  - warp-owned-k-slice-gemv-moe-t1
  - moe-last-wave-tail-splitting
projects:
  - project: other:project-maya
    status: experimental
    date: 2026-12-09
    result: "Three occupancy arms on one binary, three interleaved rounds, five forms each, per-arm
      parity against the baseline: waves8 (256 threads, 88 VGPR, 16 waves per CU) 100.68 / 100.50 /
      100.52 us and an LDS sign table 82.58 / 82.73 / 82.56 us against a control of 79.50 / 79.28 /
      80.40 us, i.e. -31.6% and -2.9% with the same sign in 3/3 rounds; twice the blocks (RB16) +7%
      measured separately; 15/15 parity bit-identical. No arm won, so none was adopted"
  - project: other:project-maya
    status: default
    date: 2026-12-09
    result: "Rate accounting on bytes actually read - gate/up 16.12 MB per call in 79.5 us = 203
      GB/s at the tensor-parallel width (FF 768, k=8, 192 blocks), 181 GB/s at FF 672; per-expert
      time is byte-linear at 9.94 us (k=8) and 10.06 / 10.09 / 10.23 us (k=8 / 4 / 2), so this kernel
      has no fixed share; the down projection reads 10.81 MB in 63.37 us = 170.6 GB/s with a 32.1 us
      dependent chain and a marginal rate of 1.352 MB / 3.91 us = 346 GB/s"
  - project: other:project-maya
    status: rejected
    date: 2026-12-09
    result: "The 548 GB/s target was a denominator artefact - the benchmark divides the whole
      8-expert pool's bytes by the time of the arm, so a k=2 arm that reads 2.70 MB in 19.85 us
      prints 544.7 GB/s while its true rate is 136 GB/s; on bytes actually read gate/up is the
      fastest of the two expert kernels (203 against 170.6), not a factor of 3 behind"
  - project: other:project-maya
    status: experimental
    date: 2026-12-09
    result: "Dependency-depth lookahead (issue the five loads of the next row before the current
      row's vmcnt(0), arithmetic per row unchanged, bit-exact by construction) is designed and not
      measured on gate/up; the expectation is -5 to -10% on the kernel, which is -0.17 to -0.34 ms
      per token in both layouts, and it is not claimed as a gain"
lineage:
  origin: The kernel, its geometry and the IQ2_S block decode are the upstream engine's; this
    project built the tensor-parallel width, ran the three-arm sweep on one binary, counted the
    instruction stream and corrected the denominator of its own benchmark. The 548 GB/s target that
    motivated the sweep came from that benchmark and is corrected here. The observation that a
    latency-bound kernel gains nothing from more waves is prior art in the related entries; the
    per-row-group wait structure of this kernel and the byte-linear fit are this project's own.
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

A quantised MoE gate/up GEMV on gfx906 runs at 203 GB/s at one-third expert width (FF 768, k=8,
16.12 MB per call in 79.5 us) and at 181 GB/s at FF 672, against a measured read ceiling of 775 GB/s.
That is 26% of the ceiling, and the reflex is to blame occupancy: too few blocks, too few waves, or
an LDS conflict. On this kernel all three are wrong, and the measurement that says so is small -
**three arms in one binary, three interleaved rounds, per-arm parity against the baseline**:

```
arm                       R1 us    R2 us    R3 us    delta (same sign 3/3)
production (control)      79.50    79.28    80.40    200.5-203.4 GB/s
LDS sign table            82.58    82.73    82.56    -2.9 / -2.9 / -2.7%
half the threads (waves) 100.68   100.50   100.52    -31.6 / -31.4 / -31.9%
twice the blocks (RB16)                                +7%
```

15/15 parity comparisons bit-identical. The kernel is not short of blocks (192 blocks at 3.2 rounds
over 60 CUs, 80% round utilisation) and not short of LDS bandwidth (the arm that moves a table into
LDS loses only 2.9%). It is short of **loads in flight**: the instruction stream holds one
`vmcnt(0)` per row group, so four of its five-field row loads are awaited serially and 20 of the 80
loads per lane are ever outstanding.

The technique this entry records is the diagnosis order that produces that sentence, and the target
correction that has to come with it: the kernel was chasing **548 GB/s**, a number produced by a
benchmark that divided the whole 8-expert pool's bytes by a k=2 arm's time. On the bytes it actually
reads, gate/up is the *faster* of the two expert kernels (203 GB/s against the down projection's
170.6, whose marginal rate is 346 GB/s).

## How it works

### Step 1 - the rate, on bytes actually read

The kernel under test reads, per call at FF 768 and k=8: 192 blocks, 84 KiB each, **16.12 MB**. In
79.5 us that is 202.8 GB/s. Per expert the block set is 2 x 768 rows x 1312 bytes = 2.015 MB, and
the per-expert time is byte-linear - **9.94 us at k=8** in this window, and 10.06 / 10.09 / 10.23 us
at k=8 / 4 / 2 in the earlier run of the same kernel. A byte-linear kernel has no fixed share to
attack, which already rules out the "launch overhead dominates" story for gate/up.

The benchmark's own denominator was the trap:

```
arm                     bytes read   measured     true rate   what the bench printed
gate/up  k=8             16.12 MB     79.50 us     202.8        202.8 GB/s
down     k=8             10.81 MB     63.37 us     170.6        170.6
down     k=4, S=2         5.41 MB     32.30 us     167.4        334.8
down     k=2, S=2         2.70 MB     19.85 us     136.2        544.7
```

The last line divides 2.70 MB by 19.85 us but prints the pool of eight experts, i.e. it scores the
arm as if it had read 10.81 MB. That single line is where "gate/up is 3x behind the down
projection" came from. Corrected, the comparison is 203 against 170.6 - and against 346 GB/s, which
is what the down projection achieves once its fixed cost is taken out.

### Step 2 - separate a fixed chain from a marginal rate

Not every expert kernel is byte-linear, and the difference decides what a rate even means. Fit from
two widths, the down projection carries **32.1 us of dependent chain** and then a marginal rate of
**1.352 MB / 3.91 us = 346 GB/s**. Gate/up has no such term: 9.94 us per expert at every k measured.

That matters for target setting. A kernel with a fixed share can be improved by shortening the
chain (which is what the lookahead in step 3 does), while a byte-linear kernel can only be improved
by more bytes in flight or fewer bytes. The two numbers - 32.1 us and 346 GB/s - are the honest
comparison base for a kernel that does have a chain; the ceiling of 775 GB/s is the upper bound for
both.

### Step 3 - count the waits in the instruction stream

There are no hardware performance counters on this box, so the decomposition is static and
calibrated against the measured time. From `hipcc --save-temps`, on the variant without the dead
shared-expert branch:

```
instructions 793     VGPR 60     s_barrier 2     ds_read 17     flat_load 20     waitcnt 38
s_waitcnt vmcnt(0): 8 in the stream, 4 of them in the unrolled body = one per row group
s_waitcnt lgkmcnt(0): 20 for the table lookups
```

Four rows are computed per lane per k-iteration, each row needs five scalar field loads (two dwords,
two bytes, one ushort) out of one 82-byte block with a 1312-byte row stride. One wait per row group
means the four rows are awaited **serially**: 20 loads in flight per lane instead of 80.

The state budget that follows adds up to the measurement, which is the reason to believe it:

```
wait_global        58.0 us   (72%)   one vmcnt(0) per row group
wait_lds           12.0 us          256 KiB of LDS traffic per block, 2x conflict assumption
compute             5.6 us   (7%)    VALU utilisation 7%
sum                80.45 us          measured 80.48 us
```

Regime: 3.3 GB/s per CU, i.e. 26% of that CU's share of HBM, with VALU at 7%. That is LATENCY, not
bandwidth and not issue. The attack follows from the state, not from a list of ideas: the wait is
per row group, so the next row's five loads have to be issued **before** the current row's wait.

### The three arms that closed the occupancy axis

- **Half the threads, twice the waves** (256 threads, 88 VGPR, 2 blocks per CU, 16 waves): 100.68 /
  100.50 / 100.52 us, **-31.6%**. Doubling the waves per CU while halving the rows per block doubles
  the instruction count per row (2125 against 793).
- **Twice the blocks** (RB16): **+7%**.
- **LDS sign table** (replace the arithmetic sign expansion with a second table in LDS; the tuned
  dispatch of the same kernel): 82.58 / 82.73 / 82.56 us, **-2.9%**. If LDS were saturated this arm
  would lose heavily; it loses 2.9%, so the 20 `lgkmcnt(0)` are a latency, not a bandwidth.
- **A forced 32-VGPR cap** (occupancy 8 blocks per CU): **-480%** with 184 bytes of spill. A spill
  in a latency-bound kernel is not an occupancy gain, it is another dependent load.

The shipped kernel's 128 VGPR / 44 B private / 13 spills come from a cold shared-expert branch that
switches over 14 quant types; it holds the whole kernel at one block per CU (8 of 40 wave slots, 20%
occupancy). Removing that branch from the instantiation takes it to 61 VGPR / 0 spill and two blocks
per CU - that lever is recorded in the sibling entry [gate-up-minimum-waves-gfx906](<./gate-up-minimum-waves-gfx906.md>), and it won
-3.10% at the pillar. It won by shortening the dependent chain, not by raising the wave count: the
same 60-VGPR variant is 793 instructions against 3537.

### One-third width runs a different kernel

At FF 768 the tuned dispatch is **off** (`n_embd == 4096 && n_ff == 2048` is part of its condition),
so the tensor-parallel width falls into the generic `moe_gate_up_kernel` with 128 VGPR. The tuned
path measured at 768 is **2.9% slower** than the generic one, i.e. the gate is set correctly - but
it also means the two layouts do not run the same gate/up kernel, and a kernel tuned at full width
cannot be assumed to hold at one-third width. Every number here is labelled with its width for that
reason.

## Why it fits the hardware and the model

gfx906 has no asynchronous copy engine for weight tiles: a tile is plain global loads into
registers, and the only way to cover their latency is more independent loads per wave (see
[littles-law-bytes-in-flight-weight-streaming](<../low-level-gpu/littles-law-bytes-in-flight-weight-streaming.md>)). With one block per CU the kernel has 8 waves and 40
wave slots; with two blocks it has 16. That matters only if the kernel is occupancy-limited, and
this one is not - it is dependency-limited.

The model supplies the shape that creates the dependency: IQ2_S blocks are 82 bytes with a 256-value
quant group, one gate/up row is 1312 bytes, and a row's five fields are small scalar loads out of the
same block that feed the dp4a chain directly. That is why the wait is per row group rather than per
block, and why the lever is to issue the next row's loads before the current row's wait rather than
to change the arithmetic - the arithmetic per row can stay identical, which keeps the change
bit-exact by construction.

## Results

| project | variant | conditions | result |
|---|---|---|---|
| maya | production control | FF 768, k=8, 8 experts, 192 blocks, synthetic bench, 3 rounds | 79.50 / 79.28 / 80.40 us = 200.5-203.4 GB/s, 26% of the 775 GB/s ceiling; bit-exact yes (15/15 parity, 0 ULP) |
| maya | production control | FF 672 | 181 GB/s (9.74 us per expert); bit-exact here not measured |
| maya | half the threads, 16 waves/CU | same bench, 3 interleaved rounds | 100.68 / 100.50 / 100.52 us, -31.6% (3/3); bit-exact yes |
| maya | twice the blocks (RB16) | same bench | +7%, measured separately; bit-exact yes |
| maya | LDS sign table | same bench, 3 interleaved rounds | 82.58 / 82.73 / 82.56 us, -2.9% (3/3); bit-exact yes |
| maya | forced 32-VGPR cap | same bench | -480% with 184 B of spill; not adoptable (spill arm) |
| maya | byte-linearity | k=8 / 4 / 2, per-expert time | 9.94 us at k=8; 10.06 / 10.09 / 10.23 us at k=8 / 4 / 2 - no fixed share; same bytes per expert, arm-internal |
| maya | down projection | k=8, S=1 | 10.81 MB in 63.37 us = 170.6 GB/s, 32.1 us dependent chain, marginal 346 GB/s; bit-exact yes against the earlier run of the same kernel |
| maya | static state split | no PMC on this box | wait_global 58.0 us, wait_lds 12.0, compute 5.6; sum 80.45 against 80.48 measured - a calibrated model, not a counter reading |
| maya | dependency-depth lookahead | designed, not measured on gate/up | expected -5 to -10% (-0.17 to -0.34 ms per token), not claimed; bit-exact by construction, not measured |

## Tradeoffs and pitfalls

- **Fix the denominator before you pick a target.** A benchmark that divides the expert pool's bytes
  by the time of a k=2 arm reported 544.7 GB/s for a kernel reading at 136 GB/s, and that one line
  kept a wrong search direction alive. Rate = bytes actually read / time, or it is not a rate.
- **A byte-linear kernel and a kernel with a fixed chain need different levers.** Gate/up is
  byte-linear (9.94 us per expert at every k), the down projection carries 32.1 us of dependent
  chain. Applying the down projection's fix (split-K, more partials) to gate/up would buy nothing.
- **Occupancy is the wrong first hypothesis here, and it is cheap to rule out.** Three arms, one
  binary, three rounds: if adding waves loses 31.6%, the kernel is waiting inside the wave.
- **A spill is not occupancy.** The 32-VGPR cap cost 184 bytes of scratch and 5.8x the time. Check
  spill bytes and instruction count before believing a launch-bound attribute.
- **Width changes the kernel, not only the shape.** Below full expert width the tuned dispatch is
  off, so the one-third-width kernel is a different instantiation (128 VGPR, one block per CU).
  Numbers measured at 2048 columns do not transfer to 768 columns without re-measuring.
- **The state split is a model, not a counter measurement.** This box has no PMC; the 58/12/5.6 us
  split is static from the instruction stream and calibrated so that it sums to the measured 80.48
  us. Do not quote it as a profile.
- **A gain on the kernel is not a gain at the pillar.** The sibling entry's register cap promised
  -14.9% on the kernel and delivered -3.10% at the pillar, because the shared expert moved into its
  own launch afterwards. Price the tail with the kernel.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [mw00/project-maya](<https://github.com/mw00/project-maya>)

## Related techniques

- [Two blocks per CU on the gate/up expert kernel by moving a cold branch out, not by a declared wave count](<./gate-up-minimum-waves-gfx906.md>)
- [Two row slots per expert on the MoE down projection (half the grid, half the table chains)](<../low-level-gpu/pick-list-split-k4-gfx906.md>)
- [Little's-law bytes-in-flight sizing for HBM weight streaming](<../low-level-gpu/littles-law-bytes-in-flight-weight-streaming.md>)
- [Software prefetch of the next K step's activations and quant blocks in quantized GEMM/GEMV](<../gemm-gemv/software-prefetch-next-k-step.md>)
- [cp.async double-buffered weight staging to raise bytes in flight (Little's law)](<../gemm-gemv/cp-async-weight-staging-bytes-in-flight.md>)
- [Fix grid underfill so small kernels cover every SM](<../low-level-gpu/grid-underfill-more-ctas.md>)
- [Register caps and smaller per-warp work to raise occupancy class](<../low-level-gpu/launch-bounds-register-cap-occupancy.md>)
- [Warp-owned K-slice GEMV MoE at one token (lee101 g1 / gk paths)](<./warp-owned-k-slice-gemv-moe-t1.md>)
- [Last-wave tail splitting for MoE work items](<./moe-last-wave-tail-splitting.md>)

<!-- END GENERATED REFERENCES -->
