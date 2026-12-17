---
id: mla-selected-latent-split-vectorized-staging
name: Split MLA decode with the selected latents staged as 8-element vectors and scored without masks
category: attention-kernels
secondary_categories:
  - low-level-gpu
  - kv-cache
summary: The MLA decode of GLM-5.3-Flash splits into two kernels - one scores a set of selected
  latent rows against the query, the next multiplies the winning rows against the value latents.
  On 3x AMD Instinct MI50 that pair was 1.42 ms of a 28.44 ms token (4.7%), and its inner loop was
  written for one row at a time with per-cell out-of-bounds masks. Staging the selected rows into
  LDS in 8-element vector writes (one `uint2` block plus its scale, then `uint4`), scoring without
  the masks, reading the PV latents through 128-bit LDS loads, unrolling PV by four and skipping
  the lanes whose cell is out of range took the kernel **-57.9 to -60.1%** across four shapes with
  **0 of 4,802,816** values differing, and the pillar from **28.4447 to 27.6472 ms per token
  (-2.80%, 6/6 pairs)**, production with the drafter **23.1337 to 22.3874 ms (-3.23%, 4/4)**. The
  negative result that makes the entry is that the same kernel had already been driven -16.6% by an
  unvectorised staging and came out **neutral end to end**, and the fastest arithmetic variant
  (fp16 dot product, -1.65% at the pillar) was rejected for a KL of **3.7952e-02**. Only the
  vectorised staging reached the token.
hardware:
  - 3x AMD Instinct MI50 (gfx906, wave64, 32 GB VRAM), no peer-to-peer
  - host with 256 GB RAM and a RAM disk for the active pack
hardware_features:
  - wave64 execution model, 60 compute units per card, 64 KiB LDS per CU
  - 34.8 KiB of dynamic LDS per block pins the kernel at one block per compute unit
  - LDS supports 128-bit vector writes and reads (`ds_write_b128`, `ds_read_b128`)
model_features:
  - GLM-5.3-Flash MoE, 45 layers, 288 routed experts per layer
  - MLA attention with a 512-wide latent KV (`kv_lora = 512`) and per-token int8 KV cache
  - sparse MLA decode that scores `n_sel` selected latent rows per query, 11 calls per token
  - DFlash2 block drafter on the last card
models:
  - GLM-5.3-Flash (IQ2_S tier)
bottleneck: latency
related:
  - verify-attention-negative-results
  - qsa-block-topk-register-width-dispatch
  - pipeline-parallel-layer-split
  - verify-window-pipelined-rows-and-draft-policy
  - amd-dpp-wave-reductions
  - shared-memory-bank-conflict-avoidance
  - int8-per-token-head-kv-cache
projects:
  - project: other:project-maya
    status: default
    date: 2026-12-13
    result: "Split MLA kernel with vectorised staging, mask-free scoring, 128-bit PV reads and an
      unroll of four: microbench -57.9 to -60.1% on four shapes (n_sel 64 / 512 / 2048 q8 / 2048
      unquantised), 0 of 4,802,816 values differ; pillar 28.4447 -> 27.6472 ms per token (-0.7975 ms,
      -2.80%, 6/6 pairs, median delta -0.8042, answer text identical in 12/12 + 12/12 discarded
      runs); production with the drafter 23.1337 -> 22.3874 ms (-0.7462 ms, -3.23%, 4/4 pairs,
      median delta -0.8944, text identical in 24/24, draft acceptance 1.355-1.398 in both arms)"
  - project: other:project-maya
    status: rejected
    date: 2026-12-02
    result: "fp16 dot product in the same split kernel: microbench 110.61 -> 36.38 us at n_sel 32 and
      the pillar -1.65%, but KL 3.7952e-02 reproducible - the rounding of the scale to fp16 changes
      the arithmetic, so the faster arm was rejected on quality"
  - project: other:project-maya
    status: rejected
    date: unknown
    result: "Unvectorised 4-element staging in the same kernel: microbench 136.16 -> 113.60 us
      (-16.6%, bit-exact), end to end neutral (0%) - the kernel gain did not reach the token, which
      is why the vectorised staging above was built"
  - project: other:project-maya
    status: experimental
    date: 2026-12-03
    result: "Block-form MLA patch: kernel 144.5 -> 59.7 us per layer (-58.7%, bit-exact) and 0.00% at
      the pillar (32.478 -> 32.465 ms) because the engine timed on the host at that point; the
      kernel gain was real and invisible"
lineage:
  origin: This project's own split MLA decode path on 3x MI50. The kernel pair and its 4.7% share
    came from a per-kernel trace of the whole layer-split decode, and the four steps were priced
    separately on the empty cards before the paired token measurement. The earlier rounds in the
    same kernel (fp16 dot product, unvectorised staging, a block-form patch) are this project's own
    and are what fixed the order of the work - the staging had to be vectorised, not just added.
    The staging pattern itself (vector LDS writes for a packed quantised row) is standard practice
    in this engine's GEMV kernels; the mask-free scoring and the out-of-cell skip are this
    project's.
  credit:
    - Bman0815 (@Bman0815, Project Maya MI50 measurements)
    - DeepSeek V4.1 Flash (1017), entry drafting from measured data
  confidence: high
  source_urls:
    - https://github.com/mw00/project-maya
---

## What it does

GLM-5.3-Flash's attention is MLA with a compressed latent KV: each cached position holds a
`kv_lora`-wide latent, and decode scores a **selected subset** of positions (`n_sel`) before it
multiplies the winners against the value latents. In the layer-split layout of the project that
runs here, that work is a pair of kernels - a score pass and a PV pass - called 11 times per token
across the three cards (3/4/4 per card). A per-kernel trace on the undrafted pillar put the pair at
**1.42 ms of 28.44 ms per token, 4.7%**.

The shipped inner loop is written for one row at a time: it walks the selected rows, stages each
row into LDS element by element, and guards every cell against the selection's edge with a mask.
On gfx906 - wave64, no matrix cores, and a 64 KiB LDS that a 34,816-byte dynamic allocation uses
half of - none of that is free. The entry is about turning the loop into four mechanical steps and
pricing each one **at the token**, not at the kernel.

## How it works

All four changes live in one kernel, `mla_split_kernel` in the engine's
`src/kernels/cuda/glm_fast.cu` (lines 4103-4175, dispatched at 8222 on the layer-split path). The
new kernel is `mla_split_vopt_kernel`; a single switch `MAYA_GLM_MLA_VOPT` selects it (`0` = the
shipped kernel, `1` = new, default on when `kv_lora == 512`), and a trace line
(`MAYA_GLM_MLA_VOPT_TRACE=1`) prints device, `n_sel`, `kv_lora` and the quantisation flag once per
process so the arm can be proven live before it is measured.

### The four steps, and what each one bought

| Step | What changes | Microbench gain |
|---|---|---:|
| mask-free scoring (`NG`) | the selection's edge is handled by the loop bounds instead of a per-cell mask; the score pass no longer carries the compare/select on every cell | -28.0 to -31.1% |
| vectorised PV reads (`VEC`) | the PV stage reads the staged latents through `ds_read_b128` instead of four 32-bit reads | -38.3 to -41.0% cumulative |
| 8-element staging (`VStage`) | the selected rows are written to LDS as `uint2` + one scale per group and `uint4` blocks via `ds_write_b128`, which cuts the staging iterations by 87.5% | -57.2 to -60.0% cumulative |
| PV unroll 4 and out-of-cell skip (`U4`) | the PV loop is unrolled four times and lanes whose cell lies outside the selection are skipped instead of masked | -57.9 to -60.1% cumulative |

The staging step is the one that matters: LDS staging was already there, but element by element. In
a block whose whole job is to move `n_sel` rows of a 512-wide latent into shared memory, the
addressing arithmetic per element, not the bytes, is the loop. Writing eight elements per
instruction removes most of it.

### Measured on the empty card first

Microbenchmark on the three cards with no model loaded, `hipcc -O3 -ffp-contract=off
--offload-arch=gfx906`, five interleaved rounds, median, all four variants bit-exact against the
reference (`0 / 4,802,816` values):

| Variant | n_sel 64 | n_sel 512 | n_sel 2048, q8 | n_sel 2048, unquantised |
|---|---:|---:|---:|---:|
| shipped kernel | 124.13 us | 246.14 us | 630.05 us | 620.96 us |
| mask-free scoring | 86.24 (-30.52%) | 169.68 (-31.06%) | 453.55 (-28.01%) | 445.30 (-28.29%) |
| + vectorised PV | 73.90 (-40.46%) | 145.12 (-41.04%) | 388.67 (-38.31%) | 379.26 (-38.92%) |
| + 8-element staging | 49.74 (-59.93%) | 98.46 (-60.00%) | 263.66 (-58.15%) | 266.11 (-57.15%) |
| + unroll 4, cell skip | **50.03 (-59.69%)** | **98.27 (-60.08%)** | **260.88 (-58.59%)** | **261.49 (-57.89%)** |

Resources: the shipped kernel needs 31 VGPR, the vectorised variants 38, the unrolled one 47, all
with zero spill and one block per compute unit (the dynamic LDS allocation sets that ceiling, not
the register file).

### Then at the token, on one binary

Both arms are the **same binary**; the only difference is the environment switch, so no rebuild
sits between them and the comparison is paired. Each arm is one process, four runs discarded and
six (pillar) or six (production) measured, alternating which arm goes first.

- **Undrafted pillar** (`DFLASH=` , no drafter, 6 pairs): 28.4447 -> **27.6472 ms per token**,
  **-0.7975 ms (-2.80%)**, 6/6 pairs negative, median delta -0.8042 ms. The answer text hashes to
  the same value in 12 of 12 measured and 12 of 12 discarded runs.
- **Production** (DFlash2 drafter, `SPEC=4` with a forced-follow answer stream, 4 pairs after a
  warm-up): 23.1337 -> **22.3874 ms per token**, **-0.7462 ms (-3.23%)**, 4/4 pairs negative,
  median delta -0.8944 ms, text identical in 24 of 24 runs. Draft acceptance is 1.355-1.398 in
  **both** arms, so the gain is not the drafter moving.

The -0.79 ms is 59% of the 1.34 ms that the pair occupies in the trace, which is the arithmetic
check that the kernel gain arrived whole. Clock and junction temperature stayed in the same band
in both arms and the VRAM hit rate was identical (98.75% in the pillar window), so no thermal or
cache artefact explains the difference.

## Why it fits the hardware and the model

- **The staged rows are the only working set.** `n_sel` selected latents of a 512-wide latent fit
  in the block's 34.8 KiB LDS; once they are there the score and PV passes read LDS, not HBM. The
  lever is therefore the *cost of getting them in and out*, which is exactly what eight-element
  vector instructions cut on a machine that has no matrix cores to hide scalar addressing behind.
- **No masks needed at the edge.** The selection is a sparse top-k; the shipped kernel masks each
  cell because the selected indices are irregular. Iterating the selection as a list and clamping
  the bounds removes that from the inner loop, and on gfx906 a compare/select per cell in a
  latency-bound loop is a real instruction, not a free predicate.
- **Bit-exactness is possible because the change is in the packaging, not the arithmetic.** The
  staged values, the multiply order and the reduction tree are unchanged, which is why 0 of
  4,802,816 values differ and the answer text is identical - and why the entry can be a default
  rather than a flag.

## Results

| Project | Variant | Conditions | Result |
|---|---|---|---|
| other:project-maya | split MLA, vectorised staging + mask-free score + 128-bit PV + unroll 4 | 3x MI50 layer split 15/15/15, 125 W, DPM high, one binary, switch only, 6 pairs, 200 tokens, temperature 0 | pillar 28.4447 -> 27.6472 ms/token, -2.80%, 6/6 pairs, bit-exact |
| other:project-maya | same, with the drafter | production path, `SPEC=4` + forced follow, 4 pairs after warm-up | 23.1337 -> 22.3874 ms/token, -3.23%, 4/4 pairs, text identical 24/24, acceptance unchanged |
| other:project-maya | kernel alone, four variants | empty cards, five interleaved rounds, median | -30.5 / -40.5 / -59.9 / -59.7% at n_sel 64, same ladder at 512 and 2048 |
| other:project-maya | fp16 dot product form | same kernel, earlier round | kernel 110.61 -> 36.38 us but KL 3.7952e-02 - rejected on quality |
| other:project-maya | unvectorised 4-element staging | same kernel, earlier round | kernel -16.6% bit-exact, end to end 0% - rejected |
| other:project-maya | block-form MLA patch | 03.12., host-timed engine | kernel -58.7% (144.5 -> 59.7 us per layer), pillar 0.00% - the gain was invisible |

## Tradeoffs and pitfalls

- **A kernel gain of -60% is not a token gain until it is measured at the token.** Three earlier
  attempts in this same kernel produced between -16.6% and -58.7% on the component and 0.00% to a
  neutral result at the pillar. The 4.7% share of the pair is the ceiling; -59% of it is -2.8% and
  no more, and the measurement has to reproduce that arithmetic.
- **The fastest arithmetic is not adoptable.** The fp16 dot-product form was both faster on the
  microbenchmark and faster at the pillar (-1.65%) and was rejected for a KL of 3.7952e-02 that
  reproduced: rounding the scale to fp16 changes the arithmetic. A bit-exact packaging change is
  what makes a kernel like this a default.
- **Liveness has to be proven, not assumed.** The kernel sits behind a shape gate
  (`kv_lora == 512`) and the trace line is the only evidence that the arm ran. A previous kernel in
  this project was built, measured on synthetic data, and turned out to be unreachable in the live
  path because its gate tested a quantisation type the pack never dispatches - the numbers were
  real and applied to nothing.
- **One block per compute unit is the ceiling and it is set by LDS, not by registers.** The 47
  VGPR of the unrolled variant would allow more blocks; the 34.8 KiB dynamic allocation does not.
  Any further unrolling trades registers that are not the constraint.
- **Not measured:** the same kernel on the tensor-parallel layout, and the split between the score
  and PV passes inside the pair. Both are open.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [mw00/project-maya](<https://github.com/mw00/project-maya>)

## Related techniques

- [Rejected verify-attention mechanisms on the Muse H200 attention board](<./verify-attention-negative-results.md>)
- [QSA block top-k on gfx906 - dispatch the narrowest register width, after a per-stage budget](<./qsa-block-topk-register-width-dispatch.md>)
- [Pipeline-parallel layer split across GPUs (PP2, contiguous layer blocks)](<../multi-gpu/pipeline-parallel-layer-split.md>)
- [Pipelined verify window (stage the rows through the split, then size the window from the marginal row)](<../speculative/verify-window-pipelined-rows-and-draft-policy.md>)
- [DPP lane permutes for wave reductions on CDNA](<../low-level-gpu/amd-dpp-wave-reductions.md>)
- [Shared-memory bank-conflict removal by padding or per-bank replication](<../low-level-gpu/shared-memory-bank-conflict-avoidance.md>)
- [INT8 KV cache with one scale per (position, head), chosen over NVFP4 by teacher KL](<../kv-cache/int8-per-token-head-kv-cache.md>)

<!-- END GENERATED REFERENCES -->
