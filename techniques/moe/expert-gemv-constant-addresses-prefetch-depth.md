---
id: expert-gemv-constant-addresses-prefetch-depth
name: Constant row addresses plus a two-row lookahead in the low-bit expert GEMV
category: moe
secondary_categories:
  - gemm-gemv
  - low-level-gpu
  - quant-weights
summary: In the IQ3_S expert gate/up kernel every row rebuilt its weight address from the row index
  and then waited for that row's five loads before issuing the next row. Making the address a
  constant block stride alone made the kernel 3.1% slower (48.1 -> 49.6 us); running two rows ahead
  took it 48.1/48.3 -> 43.5/43.8 us (-9.6%) and 42.6 -> 35.2 us (-17.4%) at 8 expert groups, 0
  spills, bit-exact in gate/up. The token did not follow - 0.00%/+0.63% in four rounds, mean -0.30%
  with sd 1.46% - because production runs 10 groups, where the same kernel gain is worth 0.22 ms, and
  the end-to-end noise floor on this box was larger than that - a byte-identical empty arm measured
  1.2% faster than the reference.
hardware:
  - 2x AMD Instinct MI50 (gfx906, wave64, 32 GB VRAM)
  - 3x AMD Instinct MI50 (gfx906, wave64, 32 GB VRAM)
  - 60 compute units per card, 65536 VGPR per CU, 64 KiB LDS per CU
  - 4 MiB L2 per card, no peer-to-peer
hardware_features:
  - wave64 execution model
  - 220-byte quant block stride, 256-value groups
  - plain global loads into registers, no async copy path for weight tiles
  - one vmcnt wait per row group is the dependent edge
model_features:
  - MoE top-10 routing, one expert group per row in the decode path
  - IQ3_S expert rows of 1312 bytes in five scalar fields
  - the gate/up launch sits behind attention and is serial with the rest of the token path (TF 1.01-1.14)
models:
  - Qwen3.8-Flash-Next (IQ3_S tier)
  - GLM-5.3-Flash (IQ2_S tier)
bottleneck: latency
related:
  - loop-invariant-address-hoisting
  - gate-up-minimum-waves-gfx906
  - per-weight-instruction-budget
  - littles-law-bytes-in-flight-weight-streaming
  - warp-owned-k-slice-gemv-moe-t1
  - pick-list-split-k4-gfx906
  - lab-to-engine-transfer-pitfalls
projects:
  - project: other:project-maya
    status: rejected
    date: 2026-11-25
    result: "Constant row addresses alone (one lookahead round, DEPTH=1, 83 VGPR): 49.6 us against
      48.1/48.3 us, +3.1%; the same body at DEPTH=2 with the prefetch distance measured 43.5/43.8 us,
      so the address saving by itself is a loss and the distance is the carrier"
  - project: other:project-maya
    status: experimental
    date: 2026-11-25
    result: "DEPTH=2 lookahead in the gate/up kernel: 48.1/48.3 -> 43.5/43.8 us (-9.6%), DEPTH=5
      44.5 us (-7.5%), and at 8 groups - 42.6 -> 35.2 us (-17.4%); 75 VGPR, 3
      waves, 0 spill, memcmp 0 differing; end-to-end 0.00% / +0.63% over four valid rounds, not
      adopted"
  - project: other:project-maya
    status: opt-in
    date: 2026-11-25
    result: "Same kernel with an explicit prefetch distance: 61 VGPR / 3 waves -> 75 VGPR / 3 waves /
      0 spill, 10 groups 48.1 -> 43.5 us (-9.6%), 8 groups 42.5 -> 35.2 us (-17.4%), TF
      1.01 (2.112 ms / 48 = 44.0 us per launch against 43.5 us of kernel); end-to-end mean -0.30%,
      sd 1.46%, 2/4 rounds the same sign, min/min -0.53%, so no token gain is claimed"
  - project: other:project-maya
    status: default
    date: 2026-11-24
    result: "Two expert-kernel geometries side by side: 89.5 -> 76.6 us per layer (-14.4%) in the
      kernel (gate/up 57.4 -> 51.6, down 33.5 -> 27.0), bitwise equal in all four arms, but the
      token only 22.0252 -> 22.0204 ms (-0.02%) and the sign flips between rounds - the micro gain
      is real and the step does not see it"
  - project: other:project-maya
    status: rejected
    date: 2026-11-26
    result: "Expert read measured against the wall: 7.22 ms of wall against 7.50 ms busy, so no gap
      to reclaim (-0.28 ms); 2.357 GB of expert bytes over 7 families (mean 2.0464 MB) at 327 GB/s
      against a 292 GB/s service rate, and the asymptotic ceiling of 416 GB/s at 512 groups would
      buy +4.8% of rate, of which only 0.3% (down) and 1.0% (gate/up) are reachable"
lineage:
  origin: The constant-address form, the DEPTH parameter and the lookahead variants were built and
    measured in this project on gfx906; the starting point was the project's own finding that the
    expert path is instruction-bound rather than byte-bound (row counts 16-640 left the time
    unchanged). The separate idea of hoisting loop-invariant addresses out of a hot loop is a
    standard practice with its own entry; here the address is constant across *rows* and only pays
    when a prefetch distance is added.
  credit:
    - Bman0815 (@Bman0815, Project Maya MI50 measurements)
    - DeepSeek V4.1 Flash (1017), entry drafting from measured data
  confidence: high
  source_urls:
    - https://github.com/mw00/project-maya
---

## What it does

The low-bit expert gate/up kernel reads one expert row per lane group and multiplies it against the
activation. Two costs sit in that loop. The row address is rebuilt from the row index every
iteration - five 64-bit additions and five bounds checks per row - and each row's five scalar loads
are awaited (`vmcnt`) before the next row is issued, so the four rows of a k-iteration run one after
another instead of overlapping.

The technique is to attack both at once: map the row index onto a **constant block stride** so a
lane's fields are a lane constant plus `m x stride`, and run **DEPTH rows ahead**, issuing row
`i+DEPTH`'s loads before waiting on row `i`. DEPTH is how many rounds of weight loads stay live in
registers; at 5 the kernel becomes VGPR-bound.

The split between the two matters. Address hoisting alone is negative here (49.6 us against
48.1/48.3, +3.1%), because it costs registers without shortening the dependency chain. The lookahead
is what pays: 48.1/48.3 -> **43.5/43.8 us (-9.6%)**, and at the production group count of 8,
42.6 -> **35.2 us (-17.4%)**, bit-exact in gate/up with 0 spills. At the token it disappears
(0.00%/+0.63% in four rounds; mean -0.30%, sd 1.46% in the later run) because production runs 10 groups, not 8, and the
step's resolution is 1.46% while the gain is 1.05%.

## How it works

### The premise: instruction-bound, not byte-bound

Before touching the code, the path was tested for bandwidth sensitivity. Sweeping rows per block from
16 to 640 left the kernel time at **85.4-85.7 us**, flat. Switching to a format that reads **11% fewer
bytes** (IQ3_XXS) made it **27% faster**. Fewer bytes per row and less time is not a bandwidth
signature - it is an instruction and dependency signature. That is what justified spending the effort
on address arithmetic and load scheduling instead of on layout or block count.

The shape confirms it. An IQ3_S gate/up row is 1312 bytes in five scalar loads from one 82-byte
block, and the blocks advance by a constant 220-byte stride. The dependent edge is one wait per row
group, so the machine waits inside each wave rather than for more waves.

### Variant A: constant addresses only (rejected)

The row index maps to the block layout as `k = 16*m + q`, hence `kbx = 2*m + (q>>3)` and
`iqs = 2*(q&7)`: every field of a lane sits at a lane constant plus `m x 220 B`. Applied alone, with
one lookahead round (DEPTH=1, 83 VGPR), the kernel measured **49.6 us against 48.1/48.3 us, +3.1%**.
The bounds checks and address adds are gone, and the kernel is slower, because the registers that
hold the precomputed base are registers the row pipeline no longer has.

That result is the reason the entry exists: the address work was the visible cost, but it was not the
binding constraint.

### Variant B: DEPTH=2 lookahead (kernel win, token flat)

With two rounds of loads in registers the same body measures:

```
H1 baseline      48.1 / 48.3 us
DEPTH=2          43.5 / 43.8 us   -9.6%
DEPTH=5          44.5 us          -7.5%
DEPTH=1          49.6 us          +3.1%
G=8, DEPTH=2     42.6 -> 35.2 us  -17.4%
registers        75 VGPR, 3 waves, 0 spill
parity           memcmp 0 differing (H1, D1, D2, D5, also through the runtime switch)
```

The end-to-end result over four valid rounds was **0.00% / +0.63%** - not adopted. The reason is in
the accounting below, not in the kernel.

DEPTH=5 is slower than DEPTH=2 because five live rounds cross the VGPR ceiling and the kernel starts
paying for registers again, which is the same trade as the wave-count ceiling in the neighbouring
entry.

### Variant C: explicit prefetch distance (adopted on the kernel rule)

The second build separates the two halves explicitly: the base address stays as in H1 (61 VGPR,
3 waves) and a distance parameter controls how far ahead the loads are issued.

```
registers        61 VGPR / 3 waves  ->  75 VGPR / 3 waves / 0 spill
10 groups        48.1 -> 43.5 us     -9.6%
8 groups         42.5 -> 35.2 us     -17.4%
DEPTH=5          44.3 us
DEPTH=1          49.4 us             (addresses alone, +3%)
TF               2.112 ms / 48 = 44.0 us per launch against 43.5 us of kernel -> 1.01
end-to-end       mean -0.30%, sd 1.46%, 2/4 rounds the same sign, min/min -0.53%
```

It was adopted as a default on the project's micro rule (bit-exact, deterministic, 0 spill, TF
1.01) and not claimed as a token gain. The expectation was corrected in the same measurement:
production runs **G=10**, where 4.6 us x 48 = **0.22 ms = -1.05%**, not the -1.7% that held at G=8.

One defect is worth recording because it is easy to repeat: the down-projection half of the same
patch was **not bit-equal** - 20480/20480 values differing, worst relative error 1.7e10 - because
the `+2` of a scale field was missing. With the `+2` it got faster (19.6-21.3 us against
27.6-29.2 us) and was still wrong. The patch was therefore kept gate/up-only. A faster wrong kernel
is the most expensive kind.

## What the token does with a 9.6% kernel win

Four measurements on the same box explain why a kernel gain of this size can vanish:

**The kernel is serial, and a 5 us gain is still invisible.** Repeating the gate/up launch twice per
layer (bit-exact second run) cost **+2.395/+2.414/+2.420/+2.439 ms**, mean +2.417 ms, i.e. **50 us per
launch** for 44 us of kernel time plus a ~6 us gap; removing the launch entirely cost 65 us per
launch. So the launch sits on the critical path with TF 1.01-1.14 - it is not overlapped - and the
lever is still only 4.6 us of a 21 ms step. At 10 groups the kernel gain is 4.6 us per launch, 0.22 ms
per token, -1.05%, while the measured end-to-end sd was 1.46% and a byte-identical empty arm came out
1.2% faster than the reference. The kernel won and the harness could not see it.

**The benchmark group count was wrong.** The 17.4% headline belonged to 8 groups; the serving path
ran 10. Pricing a kernel win at a group count the serving path does not use is the cheapest mistake
in the family.

**A second geometry change showed the same ceiling.** Swapping in a variant expert-kernel geometry
took the layer from 89.5 to **76.6 us (-14.4%)** in the kernel (gate/up 57.4 -> 51.6, down
33.5 -> 27.0), bitwise equal in all four arms - and the token from 22.0252 to **22.0204 ms
(-0.02%)**, with the sign flipping between rounds. Two independent kernel levers of 10-14%, both
invisible at the step.

The down projection was calibrated the same way: 28.0 us per layer, which is **1.344 ms per token =
6.4%** of the 21.008 ms step at TF 0.98 (0.92 clock-normalised), with window deltas
+1.342/+1.044/+1.344 ms in 3/3 rounds. Its time scales linearly with the number of groups -
24.0 / 28.7 / 51.9 us at 8 / 10 / 20 groups - so it is a byte-and-address limit, not an occupancy
limit, and there is no 10% post to find there either.

## Why it fits the hardware and the model

gfx906 has no async copy path for weight tiles: a tile arrives through ordinary global loads into
registers, and the only lever over their latency is how many independent loads are in flight per
lane. With one row per lane group and one wait per row, the kernel has 20 loads in flight (4 rows x 5
fields), not 80. Issuing the next row before waiting doubles that without adding a second block.

The model supplies both the shape and the ceiling. The IQ3_S block layout makes the row address a
linear function of a single index, which is what makes a constant stride possible at all; the
top-10 routing with one entry per group at decode is what makes the group count small enough that
the byte ceiling is far away (327 GB/s against a 292 GB/s service rate, with an asymptotic 416 GB/s
at 512 groups that would buy +4.8% of rate, of which 0.3% and 1.0% are reachable in the two expert
kernels). A kernel this far from its byte ceiling has to be won on instructions.

## Results

| project | variant | conditions | result |
|---|---|---|---|
| maya | rows per block 16-640 | IQ3_S gate/up microbenchmark | 85.4-85.7 us, flat - not bandwidth-bound |
| maya | IQ3_XXS instead of IQ3_S | same | 11% fewer bytes, 27% faster - instruction-bound |
| maya | constant addresses, DEPTH=1 | 83 VGPR | 49.6 us against 48.1/48.3 (+3.1%) |
| maya | DEPTH=2 | 75 VGPR, 3 waves, 0 spill | 48.1/48.3 -> 43.5/43.8 us (-9.6%), G=8 -17.4%, bit-exact |
| maya | DEPTH=2 token | 4 valid rounds | 0.00% / +0.63% |
| maya | prefetch distance | 75 VGPR, 3 waves, 0 spill | 10 groups -9.6%, 8 groups -17.4%, TF 1.01 |
| maya | prefetch distance token | 4 rounds | mean -0.30%, sd 1.46%, 2/4 same sign |
| maya | gate/up repeat probe | 2 runs | 50 us per launch for 44 us of kernel, +~6 us gap |
| maya | second kernel geometry | 4 arms, bitwise equal | layer 89.5 -> 76.6 us (-14.4%), token -0.02% |
| maya | down calibration | 3 rounds | 28.0 us per layer = 1.344 ms per token = 6.4%, TF 0.98 |
| maya | expert read vs wall | 7 families | 7.22 ms wall vs 7.50 ms busy, 327 GB/s against 292 |

## Tradeoffs and pitfalls

- **The address is the visible cost, not the binding one.** Hoisting it alone cost 3.1%. Measure the
  dependency chain before the instruction count.
- **Depth is a register budget.** DEPTH=2 is the sweet spot at 75 VGPR; DEPTH=5 crosses the ceiling
  and gives back part of the gain (44.5 vs 43.5 us).
- **Benchmark at the serving group count.** 8 groups gave -17.4%, production uses 10 and gets
  -9.6%; the token expectation then has to be computed at G=10 (0.22 ms, -1.05%).
- **A serial kernel is not automatically a visible one.** At TF 1.01-1.14 the gate/up kernel is on
  the critical path, yet its 5 us per launch is a 1.05% token gain against a 1.46% sd - and a
  byte-identical empty arm measured 1.2% faster than the reference. Kernel deltas have to be priced
  against the step's resolution before they are called adoptable.
- **A faster wrong kernel is not a result.** The down half of the patch was 6-8 us faster and not
  bit-equal; it was excluded rather than fixed in place.
- **Two 10-14% kernel wins are not two 10-14% token wins.** The geometry swap and the lookahead both
  measured in the double digits in the kernel and inside the noise at the step. The step is the
  arbiter.
- **The byte ceiling was not the limit either.** 327 GB/s against 292 GB/s of service, with a 416
  GB/s asymptote, leaves at most 1.0% (gate/up) and 0.3% (down) reachable - so a bandwidth story
  cannot explain the remaining time.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [mw00/project-maya](<https://github.com/mw00/project-maya>)

## Related techniques

- [SASS audit: hoist address math out of the hot loop's back-edge](<../low-level-gpu/loop-invariant-address-hoisting.md>)
- [Two blocks per CU on the gate/up expert kernel by moving a cold branch out, not by a declared wave count](<./gate-up-minimum-waves-gfx906.md>)
- [Free-math-per-weight-byte instruction budget for low-bit formats](<../methodology/per-weight-instruction-budget.md>)
- [Little's-law bytes-in-flight sizing for HBM weight streaming](<../low-level-gpu/littles-law-bytes-in-flight-weight-streaming.md>)
- [Warp-owned K-slice GEMV MoE at one token (lee101 g1 / gk paths)](<./warp-owned-k-slice-gemv-moe-t1.md>)
- [Two row slots per expert on the MoE down projection (half the grid, half the table chains)](<../low-level-gpu/pick-list-split-k4-gfx906.md>)
- [Lab-to-engine gain transfer pitfalls](<../methodology/lab-to-engine-transfer-pitfalls.md>)

<!-- END GENERATED REFERENCES -->
