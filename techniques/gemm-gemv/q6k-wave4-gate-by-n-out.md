---
id: q6k-wave4-gate-by-n-out
name: Q6_K decode GEMV gated by output-block count (four-row LDS variant from n_out 4096)
category: gemm-gemv
secondary_categories:
  - low-level-gpu
  - quant-weights
  - launch-fusion
summary: On gfx906 a Q6_K decode matvec has two shapes - the plain wave kernel with one output row
  per warp and a four-row variant that keeps the shared weights in LDS - and which one wins is a
  block-count question, not an occupancy question, so the switch is computed as n_out/(4*wpb) and
  gated at n_out >= 4096. Gated, the head (n_out 248,320) went 1.260,6 -> 946,6 us (-24,9%, 404 ->
  550 GB/s) and the 8k token -0,204 ms (-1,046%), bit-exact in 0 of 90 output hashes differing. The
  same gate does nothing at n_out 2560 - nine arms on the 6144x2560 out-projection all lost, the
  measured Q6_K class ceiling is 551 GB/s, and that projection already runs at 70% of it.
hardware:
  - 2x AMD Instinct MI50 (gfx906, wave64, 32 GB VRAM, 150 W cap)
  - 60 compute units per card
hardware_features:
  - wave64 execution model
  - LDS staging of decoded weight blocks
  - 34 VGPR / 7 waves per CU (four-row kernel) against 24 VGPR / 10 waves (wave kernel)
model_features:
  - Q6_K and Q5_K dense projections with per-layer mixed quant types
  - 31 distinct attention-path shapes (type x shape)
  - head over a 248,320-row vocabulary
  - out-projection 6144x2560, qkv 44,0 us (Q6_K) / 50,2 us (Q5_K)
models:
  - Qwen3.8-Flash-Next (IQ3_S tier)
bottleneck: memory bandwidth
related:
  - token-count-kernel-dispatch
  - per-shape-dense-projection-partitioning
  - q6k-q5k-plane-reorder-gemv
  - warp-per-row-full-k-skinny-gemv
  - decode-gemv-split-k-sizing
  - activation-before-weight-flood
projects:
  - project: other:project-maya
    status: default
    date: 2026-11-24
    result: "Gate n_out >= 4096 selecting the four-row LDS kernel: head Q6_K 1.260,6 -> 946,6 us
      (-24,9%), 404 -> 550 GB/s; qkv -6,07%, gate -5,30%, qsa q -7,72%; out Q6_K (2.560) stays on
      the wave kernel; token -0,204 ms (-1,046%) at 8k and -1,25% at 32k; 0 of 90 output hashes
      differ"
  - project: other:project-maya
    status: default
    date: 2026-11-24
    result: "Reproduction over 3 process starts per config: head 1,2663 -> 0,9528 ms (-24,76%, device
      0) and 1,2424 -> 0,9940 ms (-19,99%, device 1); qkv -11,95/-11,59%, qsa -12,37/-13,39%, gate
      -10,19/-9,78%, out Q6_K +0,2/0,0%; token faster in 14/14 interleaved rounds, 4 valid rounds
      +2,551/+0,906/+0,512/+1,637% (mean +1,401%, empty-corrected +1,535%); 0 of 1152 micro
      comparisons differ; transfer about 51%"
  - project: other:project-maya
    status: rejected
    date: 2026-11-24
    result: "Nine arms on the 6144x2560 Q6_K out-projection (33,30 us, 384 GB/s): LDS staging off
      +1,5%, 8 rows per block +4,2%, 4-lane +9,0%, two-row reuse +18,6%, unroll 2 +-0,0%, unroll 4
      +38,4%, 1-deep prefetch +23,1%; the projection is at 70% of the measured 551 GB/s Q6_K class
      ceiling"
  - project: other:project-maya
    status: rejected
    date: 2026-11-24
    result: "Fusing the up and gate launches into one kernel: the group got -17,9 to -28,3% faster
      but the token +0,072 ms (+0,34%), 4/4 A/A pairs positive - transfer 0; marginal launch cost
      5,62 us and 12,0 us intercept put the fusion ceiling at 144 x 5,62 = 0,81 ms = 3,9%, and the
      320-block pair grid is 2,7 waves on 120 CUs against 1,3"
  - project: other:project-maya
    status: rejected
    date: 2026-11-24
    result: "Row padding to 212/216/224 bytes against the address-unit limit: 212 B neutral
      (+1,0/-0,7/0,0%), 216 B +6,2/+13,8/+10,7%, 224 B +9,2/+4,9/+3,9%; bit-identical over 6 runs x 3
      shapes x 5 arms"
lineage:
  origin: The kernel pair and the gate are this project's own work on the MI50 port of a
    Qwen3.8-Flash-Next engine; the four-row reuse follows the general idea of serving several rows
    per weight read, and the wave kernel is the engine's existing one-row-per-warp matvec. The
    out-projection audit, the padding audit and the launch-fusion null test were run afterwards to
    find the ceiling of the same class.
  credit:
    - Bman0815 (@Bman0815, Project Maya MI50 measurements)
    - DeepSeek V4.1 Flash (1017), entry drafting from measured data
  confidence: high
  source_urls:
    - https://github.com/mw00/project-maya
---

## What it does

A Q6_K decode matvec on gfx906 is bandwidth-bound in theory (a 248,320-row head is 521 MB per
token) and in practice sits far below the theoretical byte ceiling, because the kernel has to
decode 6-bit blocks and feed wave64 lanes. Two shapes exist in the engine:

- the **wave kernel**: one output row per warp, 24 VGPR, 10 waves per CU - the default that every
  shape used before this work;
- the **four-row kernel** (`q6k_wave4`): four output rows are served from the same pass over the
  weights, which are staged through LDS, 34 VGPR and 7 waves per CU, 0 B scratch.

The four-row kernel is not universally better. It only pays when the output width produces enough
blocks to fill the card at 7 waves per CU, so the selection is written as a **block count** -
`blocks4 = n_out / (4 * wpb)` - and gated at **n_out >= 4096**. In production the gate fires at
10240, 12288, 248320 and 6144 and skips 2560, 512 and 640; nothing below 4096 is allowed to take it.

Gated, the effect on the biggest single shape was large: **head Q6_K 1.260,6 -> 946,6 us (-24,9%),
404 -> 550 GB/s**, and the whole token **-0,204 ms (-1,046%)** at 8k context, -1,25% at 32k, with 0
of 90 output hashes differing. The same gate is a no-op at 2560: the out-projection keeps the wave
kernel, and the nine-arm audit that tried to move it found no winner at all. That is the second
half of the result - the gate is worth about a quarter of the head, and the class it belongs to has
a measured ceiling of **551 GB/s**, not the theoretical 1,024, so the 6144x2560 projection already
runs at **70% of what is reachable**.

## How it works

### The gate

`blocks4 = n_out / (4 * wpb)` is computed from the shape at launch selection; the switch is the
output width, default 4096, with 0 restoring the old single-kernel behaviour. The reason it is a
block count and not an occupancy decision: at 7 waves per CU the four-row kernel needs enough
blocks to cover 60 CUs, and below 4096 output columns the row count no longer does that, so the
extra LDS staging is paid without being amortised. The 2560-wide out-projection is exactly that
case, and the profile shows the gate skipping it.

### What the four-row kernel buys, shape by shape

| shape | change | note |
|---|---|---|
| head Q6_K (n_out 248,320) | 1.260,6 -> 946,6 us (-24,9%), 404 -> 550 GB/s | the largest single shape of the AR path, 521 MB per token |
| qkv Q6_K | -6,07% | |
| gate | -5,30% | |
| qsa q | -7,72% | |
| out Q6_K (n_out 2,560) | stays on the wave kernel | LDS staging alone -2,52%; 4 lanes +4,10% |
| qkv (Q6_K / Q5_K) | 44,0 us (Q6_K) / 50,2 us (Q5_K) across the 31 shapes | the quant type is mixed per layer: 22x Q6_K, 10x Q5_K, 2x Q4_K, 2x IQ4_XS |

The end-to-end accounting is the part that keeps the claim honest. The head win is 314 us of kernel
time; the token moved 204 us in one measurement block and the reproduced transfer was **about 51%**
of the modelled effect. Block 2 (8k, four rounds, empty arm valid 4/4) gave **-0,204 ms = -1,046%**;
Block 3 (32k, two rounds) gave **-1,25%**; Block 1 was not evaluable because its empty reference
moved by 0,13/0,08 ms and the sign flipped - the case the eight-start rule exists for.

The reproduction over three process starts per config confirmed the kernel side independently:
head **1,2663 -> 0,9528 ms (-24,76%)** on device 0 and **1,2424 -> 0,9940 ms (-19,99%)** on device 1,
qkv -11,95/-11,59%, qsa -12,37/-13,39%, gate -10,19/-9,78%, out Q6_K +0,2/0,0%, and 0 of 1152
micro comparisons differing. The token was faster in 14/14 interleaved rounds; the four rounds whose
empty arm passed gave +2,551 / +0,906 / +0,512 / +1,637% (mean **+1,401%**, empty-corrected
**+1,535%**).

### Where it stops: the 6144x2560 out-projection

The out-projection is the second-largest dense shape and looks like the next candidate. It is not.
Nine arms, one binary family, minimum of three processes x two cards, all bit-exact:

```
current (wave, 4 rows/block, LDS on)   33,30 us   384 GB/s
LDS staging off                        +1,5%
8 rows per block                       +4,2%
4 lanes per row                        +9,0%
two-row reuse                          +18,6%   (51 VGPR = 4 waves, block count halved)
unroll 2                               +-0,0%
unroll 4                               +38,4%
1-deep prefetch                        +23,1%
```

The mechanism is visible in the instruction mix: 21,3 waves per CU serialise on the address unit,
and each additional superblock iteration costs **1,93 us** (a 512-wide shape with one iteration
takes 12,4 us, the 6144-wide with twelve takes 33,6 us). Every arm that adds registers or
instructions loses, and the ones that only rearrange the existing work break even at best.

The ceiling explains why. Measured per shape, the Q6_K class tops out at **551 GB/s** (head 551,
qsa q 542, qkv 514, attn gate 451) - not the 1,024 GB/s the part number suggests. At 384 GB/s the
out-projection is therefore at **70% of the achievable**, not at 38%; the remaining gap is about a
10 us launch constant, not a bandwidth deficit. The byte ceiling was never the target the kernel
was missing.

### Two more attempts that priced the same class

**Launch fusion (up + gate).** Fusing the two launches is bit-exact and makes the group **-17,9 to
-28,3%** faster, and the token **+0,072 ms (+0,34%)** slower, with 4/4 A/A pairs positive. Transfer
zero. The null test explains it: marginal launch cost **5,62 us** with a **12,0 us** intercept, so
the fusion ceiling is 144 x 5,62 = **0,81 ms = 3,9%** of the token - and the 320-block pair grid is
**2,7 waves on 120 CUs against 1,3**, so the tail of the wider grid eats the launch saving. The 144
launches can be counted but not added up: they overlap in the graph.

**Row padding.** Padding GGUF rows to 212, 216 or 224 bytes to move the address-unit limit: 212 B
is neutral (+1,0/-0,7/0,0%), 216 B costs +6,2/+13,8/+10,7% and 224 B +9,2/+4,9/+3,9%, bit-identical
over 6 runs x 3 shapes x 5 arms. A layout change cannot buy back a limit that is per-instruction.

## Why it fits the hardware and the model

gfx906 has 60 CUs per card and a wave64 model, and Q6_K decoding is ALU- and LDS-heavy relative to
the bytes it moves, so a kernel's win comes from reusing one decoded weight pass across several
output rows. The four-row kernel does that and needs 34 VGPR - still 7 waves per CU, but fewer
waves than the 10 of the wave kernel, which is why it needs enough blocks: the shape must be wide
enough that the block count covers the card at the lower residency. That is exactly the
`n_out >= 4096` condition, and it is why a head at 248,320 rows gains a quarter while a 2,560-wide
projection gains nothing.

The model provides both cases in one engine: 31 distinct attention-path shapes with the quant type
mixed per layer (22 Q6_K, 10 Q5_K, 2 Q4_K, 2 IQ4_XS), a 248,320-row head that dominates the dense
read, and a 6,144x2,560 out-projection that is wide enough to look promising and narrow enough to
sit on the wrong side of the gate. The dense path itself is only 22-23% of the byte ceiling
(4,776 ms on card 0, 4,858 ms on card 1, head 0,962 ms), because most of the per-token time is
launch-bound small shapes - 144 shared-expert launches around 1,7 ms, out-projection 48 x 33,6 us = 1,61 ms,
qkv 1,58 ms, gate 1,11 ms.

## Results

| project | variant | conditions | result |
|---|---|---|---|
| maya | four-row kernel, gated at n_out >= 4096 | 2x MI50, 150 W, Qwen3.8-Flash-Next IQ3_S, layer split, 100% resident, 32k | head 1.260,6 -> 946,6 us (-24,9%), 404 -> 550 GB/s; qkv -6,07%, gate -5,30%, qsa q -7,72% |
| maya | end to end | 8k, 4 rounds, empty arm valid 4/4; 32k, 2 rounds | -0,204 ms (-1,046%) at 8k; -1,25% at 32k |
| maya | reproduction | 3 process starts per config, 14 interleaved rounds | head -24,76% (device 0) / -19,99% (device 1); token faster 14/14, mean +1,401% (empty-corrected +1,535%); 0/1152 micro differences |
| maya | shape inventory | 31 shapes, mixed quant per layer | qkv 44,0 us (Q6_K) / 50,2 us (Q5_K); 22x Q6_K, 10x Q5_K, 2x Q4_K, 2x IQ4_XS |
| maya | eight rows per block | gate, qkv, qsa, head | loses everywhere: gate +11,1%, qkv +4,8%, qsa +2,8%, head +1,5% |
| maya | out-projection, nine arms | 6144x2560 Q6_K, minimum of 3 processes x 2 cards | 33,30 us / 384 GB/s; best arm 4,2% slower; the rest +1,5 to +38,4% |
| maya | class ceiling | measured per shape | 551 GB/s (head 551, qsa q 542, qkv 514, attn gate 451); out-projection at 70% of it |
| maya | launch fusion, up + gate | one binary, 4/4 A/A pairs | group -17,9 to -28,3%, token +0,072 ms (+0,34%); 5,62 us marginal launch, 12,0 us intercept |
| maya | row padding | 6 runs x 3 shapes x 5 arms | 212 B neutral, 216 B +6,2/+13,8/+10,7%, 224 B +9,2/+4,9/+3,9% |

## Tradeoffs and pitfalls

- **The gate is a block count, not a bandwidth threshold.** `n_out >= 4096` works because at that
  width the four-row kernel still covers the CUs at 7 waves; writing the condition as "large
  matrices are faster" would put the 2,560-wide out-projection on a kernel that loses.
- **A kernel win does not arrive whole at the token.** 314 us of head kernel time produced 204 us of
  token time in one block, and the reproduced transfer was about 51% of the modelled effect. Report
  the end-to-end number next to the kernel number, and keep an empty arm.
- **The empty arm has to pass.** Block 1 was unreadable because its empty reference moved by
  0,13/0,08 ms and the sign flipped; the rule is at least eight starts and a declared empty gate,
  not "the direction looked right".
- **Counting launches is not costing them.** 144 launches look like 1,7 ms (8% of the token), but
  they overlap in the graph; fusing them made the token 0,34% slower. The marginal launch cost
  (5,62 us) times the count (0,81 ms) is a ceiling, not a saving.
- **The measured class ceiling is not the datasheet ceiling.** 551 GB/s against a theoretical 1,024
  means the out-projection is at 70% of reachable, not 38%. Optimising against the wrong ceiling is
  how a shape gets nine arms and no winner.
- **Padding does not move a per-instruction limit.** 212 B is neutral; 216 and 224 B lose. The
  address unit is busy per vector instruction, not per row start.
- **Eight rows per block always loses.** On this class, gate +11,1%, qkv +4,8%, qsa +2,8%, head
  +1,5% - the register pressure costs more waves than the reuse saves.
- **Bit-exactness is the entry ticket.** 0 of 90 output hashes, 0 of 1152 micro comparisons, and the
  gate-off shapes keep their hashes across all binaries - so a shape that the gate skips cannot
  change, which is what makes the mixed-quant inventory safe to ship.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [mw00/project-maya](<https://github.com/mw00/project-maya>)

## Related techniques

- [Row-count-based kernel dispatch for quantized matmuls (GEMV / decode-in-MMA / dequant+cuBLAS)](<./token-count-kernel-dispatch.md>)
- [Hand-partitioned per-shape dense decode projection kernels (row blocks x K thirds, token/row owners)](<./per-shape-dense-projection-partitioning.md>)
- [Q6_K/Q5_K GEMV with lossless bit-plane reorder and byte-permute int-to-float](<./q6k-q5k-plane-reorder-gemv.md>)
- [Warp/wave owns whole weight rows over full K with many nontemporal loads in flight](<./warp-per-row-full-k-skinny-gemv.md>)
- [Split-K factor sizing for decode GEMVs (per architecture, per launch wave count)](<./decode-gemv-split-k-sizing.md>)
- [Issue the activation load before the weight ring flood](<../low-level-gpu/activation-before-weight-flood.md>)

<!-- END GENERATED REFERENCES -->
