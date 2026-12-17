---
id: expert-nr-sweep-gfx906
name: "Rows per wave in a low-bit expert GEMV: a width sweep closed at both ends"
category: numerics
secondary_categories:
  - gemm-gemv
  - moe
  - low-level-gpu
summary: On 2-3x AMD Instinct MI50 (gfx906) the routed-expert down projection is a quantised
  matrix-vector product whose rows per block is a template parameter, so it can be swept without
  touching the arithmetic. Four rows per wave is the production point at 118.94/118.60 us for a
  4096x2048 IQ3_S projection at 8 picks. Two rows per wave buys a fourth wave per SIMD (77 -> 64
  VGPR) but needs 33% more instructions per row and loses 3.2%/3.6% (two interleaved rounds,
  bit-identical); eight and sixteen rows per wave halve and quarter the wave count (110 and 182
  VGPR) and lose 31.5% and 88.4%. On the third-width form the spill-free serialised variant is
  -1.0% inside a 1.88% spread, so it is not adoptable either.
hardware:
  - 3x and 2x AMD Instinct MI50 (gfx906, wave64, 32 GB VRAM)
  - 60 compute units per card, 4 MiB L2, 64 KiB LDS
  - PCIe host links, no peer-to-peer
hardware_features:
  - wave64 execution model, no matrix cores and no native fp8
  - 256 VGPR per lane, waves per SIMD = floor(256 / VGPR) for a 256-thread block
  - v_dot4_i32_i8 (dp4a) and v_dot2_f32_f16 for the codebook decode
  - 64 KiB LDS used as the codebook table copy per block
model_features:
  - MoE with 288 routed experts per layer and top-8 routing
  - down projection 4096 x 2048, IQ3_S with 110-byte blocks, 8 blocks per row
  - a second layer set with the same shape in IQ2_S, used as the sister type for the control
  - 8 experts per call on the production path, so k is 8, not 3
models:
  - GLM-5.3-Flash (IQ3_S tier)
bottleneck: latency
related:
  - pick-list-split-k4-gfx906
  - gate-up-minimum-waves-gfx906
  - deterministic-fixed-order-reductions
  - warp-per-row-full-k-skinny-gemv
  - ggml-iq-codebook-expert-kernels
  - per-weight-instruction-budget
  - gemv-activation-smem-staging
projects:
  - project: other:project-maya
    status: default
    date: 2026-12-09
    result: "Synthetic kernel bench, one card, graph timing 60 calls x 7 rounds, alternating arms:
      the production arm of the down projection (4 rows per wave, 256 threads, 1024 blocks) measured
      118.94 and 118.60 us in two rounds at 242.4 GB/s, bit-identical in 6 cases x 9 arms
      with max_abs 0.000e+00"
  - project: other:project-maya
    status: rejected
    date: 2026-12-09
    result: "2 rows per wave, grid doubled to 2048 blocks: 122.30 and 123.49 us, i.e. 3.2% and 3.6%
      slower on the paired medians in the two rounds, same sign in both, bit-identical. The ISA shows
      the trade - VGPR 77 -> 64 (3 -> 4 waves per SIMD), instructions 949 -> 683, but instructions per
      row 237.3 -> 341.5, which is the 33% that pays for the extra wave"
  - project: other:project-maya
    status: rejected
    date: 2026-12-09
    result: "8 and 16 rows per wave: 150.04/150.06 us and 209.20/210.63 us against a production
      reference of 114.0/114.1 and 109.9/111.8 us in the same blocks (-31.6/-31.5% and -90.3/-88.4%
      on the paired medians). VGPR 110 and 182 put 2 and 1 waves per SIMD; instructions per row fall
      to 209.1 and 188.2, and the kernel still loses, so the wave count dominates the instruction
      count on this shape"
  - project: other:project-maya
    status: experimental
    date: 2026-12-09
    result: "Sister type IQ2_S at 8 picks, 4 rows per wave: production 95.98 us, vgpr-transfer arm
      93.69 us, serialised row chain 91.81 us, serialised row chain under a 5-block launch bound
      (44 VGPR, 0 spill) 89.42 us = -6.8% against production, 6/6 blocks in 3 rounds, bit-exact -
      but this type is not the one the engine calls for the down projection, so no end-to-end arm was
      run. Without the serialisation the same launch bound spills 64 bytes per lane and costs +237%
      (323.22 us)"
  - project: other:project-maya
    status: rejected
    date: 2026-12-09
    result: "Third-width form (3 picks, 192-thread blocks, 512 blocks): 37.52 us at 4 rows per wave
      against 63.71 us for the same kernel at full width. The spill-free serialised variant measured
      37.15 us, 1.0% faster and inside the 1.88% spread of the control, so the width axis yields
      nothing there; the 39% between the two geometries comes from the block shape, not from the
      reduction width, and the engine does not call the kernel with 3 picks"
lineage:
  origin: The kernel, its 4-rows-per-wave schedule and the template parameter for the row count are
    the engine's own. This project swept the parameter on its cards, counted the ISA per
    instantiation, and gated every arm against the reference bit for bit. The sister type and the
    third-width form are controls for transfer, not production configurations.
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

The routed-expert down projection on this stack is a quantised matrix-vector product: 4096 output
rows, 2048 inputs, codebook blocks of 110 bytes, 8 experts per call. Each block of 256 threads owns a
set of output rows, and the number of rows a wave reduces is a scheduling choice, not an arithmetic
one. Lower it and the grid grows, each block reads less, and the register budget per lane changes
because fewer row accumulators are live at once. Raise it and the opposite happens.

That makes the row count look like a free occupancy knob: fewer rows per wave, more waves resident,
better latency hiding. On gfx906 the knob is not free, and the sweep below measures both directions
until the axis is closed. What it costs is instruction issue per row: the codebook copy, the block
loop and the reduction are per-row overhead that a wider wave amortises and a narrower one pays
again.

## How it works

The kernel is instantiated per row count, so all arms share one binary path and one arithmetic
order; only the row-to-block mapping and the grid change:

```
rows per wave NR:  4 (production)  2          8           16
grid (blocks):     1024           2048       512         256
VGPR per lane:     77             64         110         182
waves per SIMD:    3              4          2           1
instructions:      949            683        1673        3011
s_waitcnt:         71             45         125         220
instructions/row:  237.3          341.5      209.1       188.2
```

Waves per SIMD is `floor(256 / VGPR)` for a 256-thread block, which is two waves per SIMD per block,
so 3 waves means the register file holds one and a half blocks per CU. `s_waitcnt` counts come from
the assembly of each instantiation, not from a profiler: this box exposes no performance counters, so
the state decomposition of the kernel is static and the split of the runtime between global-load
waits and compute is not measured.

**Why the narrow arm wins the occupancy and loses the time.** At two rows per wave the live
accumulators drop from 77 to 64 VGPR, which buys the fourth wave per SIMD. But each row now carries
its own codebook copy, block loop and reduction, so instructions per row rise from 237.3 to 341.5.
The measured result is a loss of 3.2% and 3.6% in two interleaved rounds - the occupancy gain is
smaller than the issue cost it buys. At eight and sixteen rows the reverse runs: instructions per row
fall, but so does the wave count, and the kernel loses 31.5% and 88.4%.

**Why the three deltas do not share a denominator.** The reference arm is measured inside each block,
next to the arm it is compared with, and it drifted across those blocks from 109.9 to 119.3 us. The
paired median is therefore the only comparable figure per arm, and the absolute time is the only
figure comparable across arms. Both are reported; neither is converted into the other.

**The register cap is a different lever.** Putting a 5-block launch bound on the sister type without
serialising the row chain spills 64 bytes per lane (48 VGPR declared, scratch in global memory) and
costs 323.22 us against 95.98 us - a 237% regression. Serialising the row chain first (`#pragma
unroll 1`, 44 VGPR, zero spill) is what makes the fifth wave reachable, and then it pays 6.8% on that
type. The lesson is not that the wave count is worthless but that a register cap buys occupancy with
spill unless the dependency chain is shortened in the same step.

## Why it fits the hardware and the model

The shape is a matrix-vector product at batch 1 with eight calls per layer, so there is no reuse
across rows and the kernel is loaded-byte bound in principle. In practice it runs at 242.4 GB/s against
a measured 775 GB/s pure-read ceiling on this card, which is 31% of the class rate - far below the
bandwidth regime, so a bytes-only argument would be wrong here. The instruction stream shows the
regime: 71 `s_waitcnt` against 949 instructions at four rows per wave, three waves per SIMD, and no
spill. That is issue- and latency-bound territory, where the row count changes two things at once
(how many rows share the fixed per-row overhead, and how many waves the register file can hold) and
the measurement says the second cannot compensate for the first.

The numerics side is what makes the sweep cheap to run. Changing the row count changes which block
handles which output row; the reduction order inside a row is untouched, so every arm is
bit-identical to the reference - 6 cases across 9 arms, `max_abs` 0.000e+00. That is the opposite of
what a split-K or atomic reduction does, where the same experiment changes the sum order and the
near-ties in the router can flip (see
[deterministic-fixed-order-reductions](deterministic-fixed-order-reductions.md)). A width change can
therefore be gated on bit-identity, which is why nine arms were affordable in one window.

## Results

Kernel bench on one card, graph timing, 60 calls per block, 7 rounds, arms alternated; IQ3_S at 8
picks, 4096 x 2048, 28,835,840 bytes per call.

| arm | us, round 1 | us, round 2 | GB/s, round 1 | paired delta vs reference |
|---|---:|---:|---:|---|
| production, 4 rows per wave | 118.94 | 118.60 | 242.4 | reference |
| 4 rows per wave, four table loads in flight | 117.73 | 118.65 | 244.9 | +0.1% / +0.5% |
| 2 rows per wave | 122.30 | 123.49 | 235.8 | -3.2% / -3.6% |
| 8 rows per wave | 150.04 | 150.06 | 192.2 | -31.6% / -31.5% |
| 16 rows per wave | 209.20 | 210.63 | 137.8 | -90.3% / -88.4% |
| control, production against itself | 118.94 | 117.85 | - | -0.9% / +0.4% |

Sister type IQ2_S at 8 picks, medians over 6 blocks from 3 rounds:

| arm | us | GB/s | delta |
|---|---:|---:|---|
| production | 95.98 | 224.0 | - |
| 4 rows per wave, four table loads in flight | 93.69 | 229.4 | -2.4% |
| serialised row chain | 91.81 | 234.1 | -4.3% |
| serialised row chain, 5-block launch bound, 44 VGPR, 0 spill | 89.42 | 240.4 | -6.8% |
| 5-block launch bound without serialisation, 64 bytes spill | 323.22 | 66.5 | +237% |

Third-width form, 3 picks, 192-thread blocks, 512 blocks: 37.52 us at four rows per wave, 37.15 us
for the spill-free serialised variant (1.0% faster, inside the 1.88% spread of the control), against
63.71 us for the same kernel at full width.

None of these arms ran end to end. The 6.8% arm belongs to a type the engine does not use for this
kernel, and the 39% between the two block geometries exists only when the kernel is called with 3
picks, which the engine does not do. Both are stated as what they are: measurements of a mechanism on
a shape, not a token time.

## Tradeoffs and pitfalls

- **A paired delta needs the reference in the same block, and that reference drifts.** Here it moved
  between 109.9 and 119.3 us across the blocks of one binary. Report the absolute times next to every
  delta, or the drift becomes somebody else's attribution error.
- **Occupancy and instruction count are not two dials, they are one trade.** Every row added
  amortises the per-row overhead and costs waves; every row removed buys waves and duplicates
  overhead. The optimum sits at the production value on this shape.
- **A launch bound is not a free occupancy knob.** Setting a 5-block bound without shortening the row
  chain spills 64 bytes per lane and costs 237%; the serialisation has to come first.
- **A width change is bit-exact, a reduction-order change is not.** Sweep width against a bit gate;
  do not use it as an excuse to reorder the sum.
- **Do not transfer the number without the type.** The 6.8% arm was measured on IQ2_S while the
  production down projection of that layer set runs IQ3_S. The transfer between the two types was
  queued as its own measurement and is not claimed here.
- **Do not transfer without the pick count.** The kernel's dispatch chooses a different block shape
  below full expert width, and the engine calls with 8 picks. A 39% geometry gain measured at 3 picks
  is a statement about a future engine, not about today's.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [mw00/project-maya](<https://github.com/mw00/project-maya>)

## Related techniques

- [Two row slots per expert on the MoE down projection (half the grid, half the table chains)](<../low-level-gpu/pick-list-split-k4-gfx906.md>)
- [Two blocks per CU on the gate/up expert kernel by moving a cold branch out, not by a declared wave count](<../moe/gate-up-minimum-waves-gfx906.md>)
- [Deterministic fixed-order reductions instead of float atomics](<./deterministic-fixed-order-reductions.md>)
- [Warp/wave owns whole weight rows over full K with many nontemporal loads in flight](<../gemm-gemv/warp-per-row-full-k-skinny-gemv.md>)
- [ggml IQ1_S/IQ2 lattice codebook expert formats and decode kernels](<../quant-weights/ggml-iq-codebook-expert-kernels.md>)
- [Free-math-per-weight-byte instruction budget for low-bit formats](<../methodology/per-weight-instruction-budget.md>)
- [Stage GEMV activations in shared memory vs reading them from global](<../gemm-gemv/gemv-activation-smem-staging.md>)

<!-- END GENERATED REFERENCES -->
