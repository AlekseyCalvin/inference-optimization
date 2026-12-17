---
id: prefill-prompt-gemm-path-f16-table
name: Prefill prompt GEMM on gfx906 - f16 with a tuned solution table, not MMQ, wmma or host overlap
category: prefill-batching
secondary_categories:
  - gemm-gemv
  - hardware-os
summary: On 2x MI50 the prefill projection path is a library path, and the win is in the format plus
  the solution table - the f16 prompt GEMM with a tuned rocBLAS table took 642.5 -> 796.2 t/s
  (+23.9%, output hash changes, KL 0.0295 on the ledger probe and 0.00733 on the quality probe), and a
  13-shape null probe puts the library at 18.4 TF f16 against 10.5 TF f32 and 4.0 TF bf16 (4.60x
  slower). Every structural alternative failed - MMQ is not compiled for this card (two mutually
  exclusive guards), the hand-written wmma dense GEMM is gfx11-only and returns false, host pipelining
  of prefill lost 3-5% (641.9/631.5 against 663.8 t/s) because prefill is GPU-bound, and splitting the
  handoff into 1/4/8 pieces left 32k at 965.3/964.4/964.2 t/s while the copy-lane ceiling was 94 ms =
  0.28% of the window.
hardware:
  - 2x AMD Instinct MI50 (gfx906, wave64, 32 GB VRAM), layer-split across the two cards, no peer-to-peer
  - 125 W board cap, 32K context, 100% expert residency
hardware_features:
  - gfx906 has no MMQ path in the engine build (the HIP_GFX906 guard closes it)
  - no wmma on gfx906 - the wmma path is gfx11-only and returns false for this architecture
  - rocBLAS/Tensile for the dense shapes, 26.5 TF peak for packed f16 FMA and 53.6 TOPS for dot2 int8
model_features:
  - MoE top-8 with the expert weights dequantized in the model's own prefill kernel
  - dense prompt projections (attention, gate/up, down) as GEMMs over the prompt rows
  - a prompt path separate from the decode path, with its own format switch and solution table
models:
  - Qwen3.8-Flash-Next (IQ3_S tier)
  - GLM-5.3-Flash (IQ2_S tier, for the copy-lane boundary)
bottleneck: compute
related:
  - large-prefill-chunk-size
  - hipblaslt-tuning-override-table
  - single-source-cuda-on-hip
  - prefill-tail-balanced-chunk-split
  - prefill-expert-streaming-staging-buffers
  - serving-throughput-accounting-rules
projects:
  - project: other:project-maya
    status: default
    date: 2026-11-23
    result: "f16 prompt GEMM with its own rocBLAS solution table: 642.5 -> 796.2 t/s (+23.9%);
      output hash changes and KL 0.0295 on the ledger probe (KL 0.00733 on the separate quality probe,
      FAIR class) - the only deliberate, KL-gated numerical change of the baseline; 2x MI50, 125 W"
  - project: other:project-maya
    status: rejected
    date: 2026-11-23
    result: "Host work overlapped with prefill (350-token pipe): 641.9/631.5 against 663.8 t/s
      (-3 to 5%); prefill is GPU-bound, GPU timeline 46.43 against 46.82 of wall in the log's own
      accounting, so there is no host slice to hide"
  - project: other:project-maya
    status: rejected
    date: 2026-11-23
    result: "Enabling MMQ for gfx906 through two guards (ENABLE_HIP vs HIP_GFX906): the guards are
      mutually exclusive and the path does not exist for this card, so the measurement is not a zero
      but an absence - the foreign fork's 682 -> 960 t/s cannot be borrowed this way"
  - project: other:project-maya
    status: rejected
    date: 2026-11-23
    result: "Own wmma dense GEMM as a rocBLAS replacement: the path is gfx11-only and returns false on
      gfx906; dense work runs through Tensile, so the kernel would have had no shape to run on"
  - project: other:project-maya
    status: experimental
    date: 2026-11-23
    result: "rocBLAS null probe, 13 shapes x f16/f32/bf16 (f32 compute) x 2 runs x 20 iterations:
      large shapes FLOP-weighted f16 18.4 TF, f32 10.5 TF, bf16 4.0 TF = f32/f16 1.75x and bf16/f16
      4.60x; f16 is 69% of the 26.5 TF packed-FMA peak (34% of the 53.6 dot2 figure) and f32 is 79% of
      13.25; narrow shapes f16 wins N=512 1.49x, N=48 1.16x, N=4 1.31x and loses N=128 0.79x and
      N=320/K=10240 0.94x"
  - project: other:project-maya
    status: rejected
    date: unknown
    result: "Handoff split into 1/4/8 pieces per chunk: host wait 20.6 ms (P=1) -> 8.86/8.51 ms (P=4)
      -> 8.81/8.65 ms (P=8) while the copy stayed 11.10 -> 10.76/10.81 ms; 32k prefill 965.3/964.4/
      964.2 t/s and 8k 722.4/719.3/718.4, decode +0.07/-0.39% with mixed signs, all 12 arms bit-equal
      per round; the ceiling was 94 ms = 0.28% of the 32k window, not the 13.2% the drain number
      suggested"
  - project: other:project-maya
    status: rejected
    date: 2026-12-07
    result: "Copy lane accounting on the three-card rig: 11.8 GB/s on the x16 links and 5.9 GB/s on
      the x8 link, 226 ms (2.67 GB) / 188 ms / 94 ms per 2,048-token chunk, lane span 4,591 ms =
      copies 226 + ring wait 1,028 + gaps 1 + mixer windows 3,336; compute is 4,364 of 4,735 ms = 92%,
      so any copy optimization is capped at 4.8% (2,048-token chunks) or 18.8% (438-token chunks) and
      bundling at 0.2% - the earlier number had a denominator error"
lineage:
  origin: Found in this project's own prefill series on 2x MI50, starting from the observation that
    prefill sat at about half of the library's measured throughput. The entry keeps the negative map -
    which paths do not exist on this card - because each of them was tried as a build or a guard
    change before the format and the solution table turned out to be the whole gain.
  credit:
    - Bman0815 (@Bman0815, Project Maya MI50 measurements)
    - DeepSeek V4.1 Flash (1017), entry drafting from measured data
  confidence: high
  source_urls:
    - https://github.com/mw00/project-maya
---

## What it does

Prefill on gfx906 runs its projections through rocBLAS/Tensile, and the format that path is asked to
use decides most of the throughput. Switching the prompt GEMM to **f16 with a tuned solution table**
took the same model from 642.5 to 796.2 t/s (**+23.9%**), at the price of a changed output hash and a
measured KL of 0.0295 (0.00733 on the separate quality probe) - the one deliberate numerical change of
this baseline, kept because the loss is small and the gain is 24%.

The rest of the entry is the map of what does **not** work on this card, because each alternative was
tried first: MMQ is not compiled for gfx906 (two mutually exclusive guards), a hand-written wmma dense
GEMM exists only for gfx11 and returns false, host pipelining of prefill loses 3-5% because prefill is
GPU-bound, splitting the handoff into more pieces changes nothing (965.3/964.4/964.2 t/s at 32k), and
copy-lane work is capped at 4.8% of the stage because 92% of that lane is compute.

## How it works

### The f16 prompt GEMM and the tuned table

The prompt path keeps its own GEMM entry point, and that entry point can be asked for f16 input with a
solution table tuned per shape. The switch is numerically visible - the output hash changes - so it was
gated with KL rather than waved through:

```
without f16 prompt path   642.5 t/s
with f16 + table          796.2 t/s      +23.9%
KL 0.0295 in the ledger row / 0.00733 on the quality probe (FAIR class)
```

The table is the smaller half, and that is measured: the shape tuner alone had been worth 1.00-1.06x,
so most of the 23.9% is the format switch. Its job is to keep the shape distribution on the fast f16
solutions, not to add a second large factor.

### The library is already the fast path

A null probe (no model, 13 shapes, f16 / f32 / bf16 with f32 compute, 2 runs x 20 iterations, called
exactly like the production entry point) asked whether the loss was in the library or in the model:

| format | large shapes, FLOP-weighted | vs f16 |
|---|---|---|
| f16 | 18.4 TF | 1.00x |
| f32 | 10.5 TF | 1.75x slower |
| bf16 | 4.0 TF | 4.60x slower |

f16 reaches 69% of the 26.5 TF packed-FMA peak (34% of the 53.6 dot2 figure), f32 reaches 79% of
13.25. That is a healthy library path, which closed the "the library is leaving a large factor on the
table" thesis and pointed at the format instead. bf16 was the actual fault: 4.0 TF, a 64x32x8 tile,
4.60x slower than f16 - the earlier "this card cannot do dense prefill" reading was a bf16 path, and it
disappeared when the prompt path was forced to f16.

The probe also shows where f16 is not automatically right. On narrow shapes f16 wins at N=512 (1.49x),
N=48 (1.16x) and N=4 (1.31x), but **loses** at N=128 (0.79x) and N=320/K=10240 (0.94x). A single
"use f16" flag is therefore not the technique - the per-shape table is.

### MMQ cannot be reached on gfx906

Two build guards close the quantized GEMM path for this architecture - `ENABLE_HIP` and
`HIP_GFX906` are mutually exclusive - so the path does not exist for the card. This is an absence, not
a zero: the foreign fork's 682 -> 960 t/s on a different card cannot be borrowed by flipping a guard,
and a later measurement of the MMQ threshold switch (0.0%, KL 1e-6) confirmed the same conclusion from
the other side - the switch addressed the generic prompt path, not the model's own prefill kernel.

### A hand-written wmma dense GEMM cannot be reached either

The gfx11 wmma path compiles out on gfx906 and returns false, and dense work runs through Tensile. A
kernel written for it would have had no shape to run on: the projection shapes are already served by
the library at 69% of the packed-FMA peak, so the headroom a hand-written kernel could win is small and
the port would have to reproduce the solution table first.

### The rest of prefill is not overhead

Three campaigns tried to find host-side slack and all came back empty:

- **Pipelining host work with prefill** (350-token pipe): 641.9/631.5 against 663.8 t/s (-3 to 5%). The
  GPU timeline covers 46.43 of 46.82 of wall time (the log counts these in GB), so there is no host
  slice to overlap.
- **Splitting the handoff into 1/4/8 pieces**: the host wait fell from 20.6 ms to 8.86/8.51 ms (P=4) and
  8.81/8.65 ms (P=8), but the copy stayed at 11.10 -> 10.76/10.81 ms and prefill did not move - 965.3/
  964.4/964.2 t/s at 32k, 722.4/719.3/718.4 at 8k. The pieces take time out of the wait, not out of the
  transfer, and the wait was already hidden behind the next queued chunk. The ceiling of the whole idea
  was 94 ms = 0.28% of the 32k window; the 13.2% figure that motivated it was a tail, not a copy.
- **Copy lane**: 11.8 GB/s on the x16 links, 5.9 GB/s on the x8 link, 226 ms (2.67 GB) / 188 ms / 94 ms
  per 2,048-token chunk, lane span 4,591 ms = copies 226 + ring wait 1,028 + gaps 1 + mixer windows
  3,336. Compute is 4,364 of 4,735 ms = 92% of the lane, so any copy optimization is capped at 4.8%
  (2,048-token chunks) or 18.8% (438-token chunks), and bundling the copies at 0.2% (calculated, not
  built). The larger number this campaign started from was a denominator error.

## Why it fits the hardware and the model

gfx906 has no tensor cores: packed f16 FMA (26.5 TF) and dot2 int8 (53.6 TOPS) are the peaks, and the
dense path is a library path with a per-shape solution table. f16 at 18.4 TF is 69% of that peak, so the format change is the largest single move available
without writing a kernel, and the table is what makes the shape distribution land on the fast
solutions.

The model side fits because prefill is a dense projection workload over prompt rows: the MoE block keeps
its own dequantizing path (that is why the MMQ switch does nothing here), while the dense projections -
attention projections, gate/up, down - are exactly the shapes the library serves. At the same time
prefill is GPU-bound (46.43 of 46.82 of wall time), so the host-side levers that help decode, such as
overlapping host work or splitting a handoff, have nothing to work with.

## Results

Conditions unless stated otherwise: Qwen3.8-Flash-Next IQ3_S, 2x MI50 gfx906 wave64, layer-split, 100%
resident, 32K context, 125 W cap, temperature 0. The copy-lane rows are the three-card GLM-5.3-Flash
IQ2_S rig at 32k.

| project | variant | conditions | result |
|---|---|---|---|
| maya | f16 prompt GEMM + solution table | prefill A/B | 642.5 -> 796.2 t/s (+23.9%), hash changes, KL 0.0295 / 0.00733 |
| maya | host pipelining | 350-token pipe vs reference | 641.9/631.5 vs 663.8 t/s (-3 to 5%), GPU-bound |
| maya | MMQ guards for gfx906 | build analysis | guards mutually exclusive, path absent for the card |
| maya | own wmma dense GEMM | compile | gfx11-only, returns false on gfx906, dense runs via Tensile |
| maya | rocBLAS null probe | 13 shapes x 3 formats x 2 x 20 | f16 18.4 TF, f32 10.5, bf16 4.0; 1.75x and 4.60x |
| maya | narrow shapes | same probe | f16 1.49x at N=512, 1.16x at N=48, 1.31x at N=4, 0.79x at N=128, 0.94x at N=320/K=10240 |
| maya | handoff pieces P=1/4/8 | 32k and 8k, 12 arms | prefill 965.3/964.4/964.2 and 722.4/719.3/718.4 t/s; wait 20.6 -> 8.86 ms; copy 11.10 -> 10.76 ms |
| maya | copy-lane budget | 2,048-token chunks, 3 cards | 92% compute; ceiling 4.8% (2,048) / 18.8% (438-token chunks); bundling 0.2% |

## Tradeoffs and pitfalls

- **bf16 looks like a hardware limit and is a path choice.** bf16 ran at 4.0 TF against 18.4 TF for
  f16 (4.60x), which reads as "this card cannot do dense prefill". The fault was the format the prompt
  path requested; a null probe of the library, not a kernel, found it.
- **f16 is not uniformly faster.** It loses at N=128 (0.79x) and N=320/K=10240 (0.94x). Per-shape
  table entries are part of the technique, not a refinement.
- **The f16 arm is numerically visible.** The output hash changes and two KL numbers are on record in
  different documents, 0.0295 in the ledger row and 0.00733 in the quality note. Both are kept here;
  averaging them or quoting one as "the" KL would hide which probe the number belongs to.
- **Prefill is GPU-bound, so host overlap cannot pay.** Pipelining lost 3-5% and the GPU timeline
  covers 46.43 of 46.82 of wall time. Any lever that only rearranges host work is dead on arrival.
- **A hidden wait is not a bottleneck.** Cutting the handoff wait from 20.6 to 8.86 ms left throughput
  unchanged, because the wait was already covered by the next queued chunk. The ceiling of that whole
  idea was 94 ms = 0.28% of the window.
- **A copy lane that is 92% compute cannot be optimized as a copy lane.** The upper bound is 4.8% for
  2,048-token chunks and 18.8% for 438-token chunks, and bundling is worth 0.2%. Check the denominator
  before starting: the 13.2% that motivated this campaign was a tail.
- **Guards are not switches.** Two guards that exclude each other mean the path does not exist for the
  architecture; measuring it produces an absence, and reporting that as 0.0% would be wrong.
- **Not measured here:** trimming the stage weights (an upstream change claiming +5% on prompt) was
  queued but never run, so this entry makes no claim about it.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [mw00/project-maya](<https://github.com/mw00/project-maya>)

## Related techniques

- [Larger prefill chunks to amortize per-chunk costs](<./large-prefill-chunk-size.md>)
- [hipBLASLt per-shape tuning override table for decode batch sizes](<../gemm-gemv/hipblaslt-tuning-override-table.md>)
- [Single-source CUDA kernels on AMD via a hip_compat layer and per-backend primitive headers](<../hardware-os/single-source-cuda-on-hip.md>)
- [Tail-balanced prefill chunk plan (equal chunks, runt rule, knee clause)](<./prefill-tail-balanced-chunk-split.md>)
- [Prefill expert streaming from host RAM through rotating VRAM staging buffers](<./prefill-expert-streaming-staging-buffers.md>)
- [Serving benchmark accounting: one timing boundary, separate counts, labeled evidence](<../methodology/serving-throughput-accounting-rules.md>)

<!-- END GENERATED REFERENCES -->
