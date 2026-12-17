---
id: qsa-block-topk-register-width-dispatch
name: QSA block top-k on gfx906 - dispatch the narrowest register width, after a per-stage budget
category: attention-kernels
secondary_categories:
  - low-level-gpu
  - model-specific
summary: The block top-k of a QSA sparse-attention decode ran 49.0 us per call because the kernel was
  instantiated at a fixed 33 blocks per thread - a template bound, not a need - which spilled 416 B
  per thread against a 64-VGPR launch cap; dispatching the narrowest ladder rung that fits (9/17/33/
  66) took it to 28.2 us (-42.5%) and the window from 21.918 to 21.482 ms (-1.99%), bit-exact. The
  stage budget says why nothing else there paid - of the 1.07 ms "scores+topk" stage the selection is
  about 15 us (1.4%) and the score kernel is the rest, so a wide top-k kernel (+45% slower), a
  register-block sweep (-0.5 to -0.9% prefill, no decode change) and a lane-cell rewrite (attention
  -21%, prefill -1.75%) all failed to move the window.
hardware:
  - 2x AMD Instinct MI50 (gfx906, wave64, 32 GB VRAM), 60 CUs per card, 120 across the pair
  - layer-split across the two cards, 125 W board cap, 32K context
hardware_features:
  - 64 VGPR per lane as the ceiling under a 1024-thread launch bound
  - scratch (spill) memory as a separate, per-thread allocation
  - wave64 reductions, LDS histograms
  - grid of n_q blocks, so a single query row leaves the card almost empty
model_features:
  - Qwen QSA indexer, 4 query heads / 1 key head, keys pooled in 4-token blocks
  - top-512 blocks per query (2048-token budget)
  - 12 QSA layers, 6 per card, n=2 query rows in an autoregressive window
models:
  - Qwen3.8-Flash-Next (IQ3_S)
bottleneck: latency/launch
related:
  - sparse-indexer-topk-selection
  - sparse-indexer-tensor-core-scoring
  - indexer-block-scorer-queries-in-registers
  - sparse-attention-tensor-core-prefill
  - radix-select-topk-topp-threshold
  - sort-free-small-k-topk-multiblock-softmax
  - launch-bounds-register-cap-occupancy
  - move-thread-arrays-to-lds-to-avoid-spill
  - qwen-sparse-attention-qsa
projects:
  - project: other:project-maya
    status: default
    date: 2026-11-24
    result: "Scores kernel multi-row -> rows: 35.1 -> 18.9 us per call (T=2, -46.2%), window 22.002 ->
      21.906 ms (-0.44%, both rounds), 45.40 -> 45.65 t/s, parity 8/8 with 0 differing ids, bit-exact;
      removal transfer factor 0.56, i.e. only 56% of a removed kernel's time reaches the window"
  - project: other:project-maya
    status: default
    date: 2026-11-24
    result: "Top-k register-width ladder: 49.0 -> 28.2 us (-42.5%), 64 VGPR + 416 B scratch -> 56 VGPR
      + 0 B, parity 20/20 identical ids, window 21.918 -> 21.482 ms (-1.99% - -1.72 and -2.25 in the
      two rounds), 46.50 t/s, bit-exact in all 8 arms"
  - project: other:project-maya
    status: rejected
    date: 2026-11-24
    result: "The existing wide top-k kernel at the production point: 71.3 vs 49.0 us (+45%), because
      it re-reads the keys in every radix pass; the candidate two-stage threshold pre-selection was
      then not built, since 28.2 us against 29.3 us of pure kernel time leaves no launch share to win"
  - project: other:project-maya
    status: rejected
    date: 2026-11-23
    result: "Register-block count sweep 1024/2048/4096/8192/unset: 44.1 / 44.8 / 44.7 / 44.5 / 44.3
      t/s, all inside +-1% noise, prefill 967-971 against 975.6 (-0.5 to -0.9%), the 1.07 ms stage
      unchanged; the switch only acts on the prompt path (the decode call sites pass no block count,
      so they always take the register path) and the selection is about 15 us (1.4%) of the stage"
  - project: other:project-maya
    status: experimental
    date: 2026-11-23
    result: "Lane-cell scores without the shuffle reduction: decode 44.45 -> 44.78 t/s (+0.73%, 3/4
      positive, not significant), prefill 964.8 -> 947.9 (-1.75%, 4/4 negative), attention 1.20 ->
      0.95 ms (-21%), scores+topk unchanged at 1.07 ms, QSA core 4.36 -> 4.29 ms; not stacked, the
      stage also sits under VRAM-hit (1.86 ms) and q8-gemv (0.99 ms) ceilings"
  - project: other:project-maya
    status: rejected
    date: 2026-11-23
    result: "Query swizzle from upstream, which claimed +14.65% on the component: 44.25 -> 44.45 t/s
      (+0.45%, per-round signs +1.59 / -0.68 = noise), prefill 967.6 -> 962.8 (-0.5%, the upstream
      +1.19% not reproduced); dead end because the swizzle path requires a quantized-KV mode and our
      pools deliver FP16 KV, so the branch is never entered"
  - project: other:project-maya
    status: rejected
    date: 2026-11-23
    result: "Small-Q FATTN port: Q-pad 0.00%, the foreign +34% does not transfer because the foreign
      kernel pads Q into the M dimension of its MMA tiles (Q=5 = 85% waste there) while ours addresses
      Q rows as blockIdx.z; the only real redundancy is K/V reuse across rows, 2.79x, union
      2898/8204, bounded at 0.1-0.2 ms per row at cap 2051 for T<=4 - not built"
  - project: other:project-maya
    status: rejected
    date: 2026-11-21
    result: "Pipeline gate at 0.05 instead of 0.20: +0.91% median over 6 flipped pairs (+-17% per
      pair), and the chain boundary was 23/93 windows, not at the gate"
  - project: other:project-maya
    status: opt-in
    date: unknown
    result: "Own bit-exact GR-norm kernel: -0.51% kernel time, full_sha identical; the 32K A/B/A was
      never run, so the window effect is unmeasured"
lineage:
  origin: This project's own QSA decode path on 2x MI50. The stage map came first (a per-kernel trace
    of the 2.28 ms chain), then the resource census that found the spill - a scratch size above zero in
    a kernel whose template parameter only bounds an array. The ladder is the obvious consequence -
    instantiate the same template at several widths and dispatch the smallest that covers the row -
    but the finding worth keeping is that the fixed width was read as a parallelism problem for a
    whole round. Radix/histogram select itself is standard and is described in the related indexer
    entry; the ladder, the stage budget and the rejected levers are this project's.
  credit:
    - Bman0815 (@Bman0815, Project Maya MI50 measurements)
    - DeepSeek V4.1 Flash (1017), entry drafting from measured data
  confidence: high
  source_urls:
    - https://github.com/mw00/project-maya
---

## What it does

A QSA decode step scores every pooled key block against the query and keeps the top 512. On this box
the whole sparse-attention chain is 2.28 ms per window, and the top-k kernel was 0.59 ms of it
(49.1 us per call, flat over T=1..4) with a grid of n_q blocks - two resident CTAs on 120 CUs. That
looks like a parallelism problem, and a round was spent treating it as one. It was a **register
spill**: the kernel is templated on the maximum number of blocks one thread may hold, the dispatch
passed a fixed 33, and the array that the template parameter sizes reserves its registers whether or
not the loop fills it. Under a 1024-thread launch bound the ceiling is 64 VGPR per lane, so the wide
instantiation spilled 416 B per thread into scratch.

Dispatching the narrowest rung of a 9/17/33/66 ladder that still covers the row took the kernel from
49.0 to 28.2 us (-42.5%) and the window from 21.918 to 21.482 ms (-1.99%), bit-exact with 20/20
identical id sets.

The second half of the entry is the budget that explains the failures. The stage labelled
"scores+topk 1.07 ms" is almost entirely the **score** kernel; the selection is about 15 us (1.4%) of
it. Every later candidate aimed at the selection - a wider kernel (+45%), a register-block count
sweep, a lane-cell rewrite that did cut attention by 21% - either had nothing to win or lost
somewhere else.

## How it works

### The kernel, and what the template parameter is

Each lane owns a slice of the candidate blocks and keeps the best of them in a small insertion-sorted
array whose length is the template parameter (`key[PER]`); `b` is the fill count and the loops stop at
`b1`, the number of candidates that lane actually has. So PER is an upper bound on what a lane may
hold, and on a 32K row most lanes hold far less than 33.

### Count the chain per stage first

The window's sparse-attention chain decomposes as:

```
scores        0.42 ms   35.1 us per call
topk          0.59 ms   49.1 us per call
attention     1.20 ms  105.5 us per call
kv-resolve    0.02 ms
total         2.28 ms   over 12 QSA layers, 6 per card, n = 2 query rows
```

The score kernel moves 12.7 MB per call and reaches 48 GB/s, attention 87 GB/s, against 827 GB/s
available - 6% and 10%. Both are CTA- and latency-bound, not byte-bound, which is the reason a
top-k kernel that looks under-occupied can still be limited by something else entirely.

### Why the fixed width spilled

The kernel keeps the candidate keys of a thread in a fixed-size array sized by its template parameter.
The parameter is an upper bound: the loop stops at the real per-thread count (`b >= b1`). The array,
however, is allocated at the full parameter width. At a fixed 33:

```
width 33: 64 VGPR (the launch-bound ceiling) + 416 B scratch per thread   51.4 us
width  9: 56 VGPR                            +   0 B scratch             29.3 us
```

The monotone ladder is the signature: widths 9 / 17 / 33 / 66 give 28.2 / 38.5 / 49.0 / 288.1 us for
identical arithmetic and identical output ids. A kernel that goes from 28.2 to 288.1 us at 66 while
doing the same work is not short of parallelism - it is spilling.

### The dispatch

The dispatch computes how many blocks a thread must hold for the real row length and picks the
smallest rung that covers it, so the common case (a 32K context, i.e. a few thousand pooled blocks)
never instantiates the wide form. Results: 49.0 -> 28.2 us per call, window 21.918 -> 21.482 ms
(-1.99%, signs -1.72 and -2.25 in the two rounds), 46.50 t/s, parity 20/20 "identical ids", canonical
output in all 8 arms.

### The scores stage: multi-row to rows

The score kernel was launched in a multi-row form; switching it to the row form took 35.1 -> 18.9 us
per call (T=2, -46.2%) and the window 22.002 -> 21.906 ms (-0.44% in both rounds), 45.40 -> 45.65 t/s,
parity 8/8 with 0 differing ids. The instructive number is the transfer factor: 0.56. Only 56% of a
removed kernel's time reaches the window, because the next dependency in the chain absorbs the rest -
so a saved microsecond is not a saved microsecond, and the factor has to be measured per stage (for
the small top-k kernel at the end of the chain it was 1.7, above one).

### The candidates that failed

**The wide kernel (null build).** The existing wide top-k kernel, run at the production point before
anything was built: 71.3 vs 49.0 us (+45%), because it re-reads the keys in every radix pass. That
null build was read as "parallelism does not help", which was true and beside the point - the 49 us
was a spill, not a parallelism limit.

**Register-block count sweep.** The switch that trades register blocks against prompt-path occupancy
moved nothing: 44.1 / 44.8 / 44.7 / 44.5 / 44.3 t/s, all inside +-1% noise, prefill 967-971 against
975.6 (-0.5 to -0.9%), the 1.07 ms stage unchanged. Two reasons: the switch is only consulted when a
block count is passed in (the decode call sites pass none, so they always take the register path), and
even the prompt path only stands to win the 15 us selection inside a 1.07 ms stage. The microbenchmark
was real - crossover at 4096 blocks, 2.5-3.3x faster above 14k cells, 2-5x slower below 12k - but it
optimised 1.4% of a stage.

**Lane cell.** Removing the shuffle reduction from the score path is bit-identical and does cut
attention: 1.20 -> 0.95 ms (-21%), QSA core 4.36 -> 4.29 ms, scores+topk unchanged at 1.07 ms. At the
window it gave +0.73% decode (3/4 pairs positive, not significant) and cost 1.75% prefill (4/4
negative), so it was not stacked. The stage also sits under other ceilings - VRAM hits 1.86 ms,
q8-gemv 0.99 ms - which bounds what an attention-only win can return.

**Query swizzle.** An upstream change claimed +14.65% on the component; measured here 44.25 -> 44.45
t/s (+0.45%, per-round signs +1.59 / -0.68) and prefill 967.6 -> 962.8 (-0.5%, the upstream +1.19% not
reproduced), with identical output. The reason is structural: the swizzle path requires a quantized-KV
mode and the pools deliver FP16 KV, so the branch never executes. Nothing was wrong with the
measurement; the code was unreachable.

**Small-Q FATTN.** A foreign stack reported +34% by padding Q to the MMA tile height. Our kernel
addresses Q rows as `blockIdx.z` and has no Q tile, so Q-pad is 0.00% and the gain does not transfer
(the foreign kernel's 85% waste at Q=5 is a property of its tiling, not of the problem). What does
exist is K/V reuse across query rows, 2.79x with a union of 2898/8204, bounded at 0.1-0.2 ms per row
at cap 2051 for T<=4 - a candidate, not a win.

**Pipeline gate.** Lowering the chain switch from 0.20 to 0.05 cost +0.91% median over 6 flipped pairs
(+-17% per pair); the chain boundary sat at 23/93 windows, not at the gate.

## Why it fits the hardware and the model

gfx906 gives 64 VGPR per lane at a 1024-thread launch bound, and the top-k kernel needs one lane per
candidate group, so the width of the per-thread array is the whole register budget. Templating the
width is the natural way to serve both a 32K prompt and a 2-row decode with one kernel; the trap is
that the template parameter is a bound while the array is an allocation. And with a grid of n_q blocks
the kernel fills two CTAs of the 120 the pair offers, so it has no occupancy to hide a spill behind - a
scratch round trip per element is fully exposed.

The stage budget is a property of the model side: QSA's 12 layers with 6 per card put a fixed amount
of work per window, and the selection is a tiny fraction of it because k=512 over a few thousand
pooled blocks is cheap while scoring every block is not. Any optimisation of the selector is therefore
bounded at about 1.4% before it starts.

## Results

Conditions unless stated otherwise: Qwen3.8-Flash-Next IQ3_S, 2x MI50 gfx906 wave64, layer-split,
32K context, 125 W cap, top-512 of pooled 4-token blocks.

| project | variant | conditions | result |
|---|---|---|---|
| maya | stage map of the chain | one AR window | 2.28 ms = scores 0.42 + topk 0.59 + attention 1.20 + kv-resolve 0.02 ms |
| maya | scores multi-row -> rows | T=2 | 35.1 -> 18.9 us per call (-46.2%), window -0.44%, 45.40 -> 45.65 t/s, parity 8/8 |
| maya | top-k width ladder 9/17/33/66 | micro, same ids | 28.2 / 38.5 / 49.0 / 288.1 us |
| maya | dispatch narrowest width | 2 window rounds | 49.0 -> 28.2 us (-42.5%), 21.918 -> 21.482 ms (-1.99%), 46.50 t/s, parity 20/20 |
| maya | wide kernel at the production point | null build | 71.3 vs 49.0 us (+45%) |
| maya | register-block sweep 1024-8192 | 5 arms | 44.1-44.8 t/s (+-1%), prefill -0.5 to -0.9%, stage unchanged |
| maya | lane-cell scores | 4 pairs | attention 1.20 -> 0.95 ms, decode +0.73%, prefill -1.75% (4/4) |
| maya | query swizzle | 2 rounds | +0.45% decode, prefill -0.5%, branch unreachable on FP16 KV |
| maya | small-Q FATTN | verify n_q=4, cap 2051 | Q-pad 0.00%, K/V reuse 2.79x, union 2898/8204 |
| maya | pipeline gate 0.05 | 6 flipped pairs | +0.91% median, boundary 23/93 windows |
| maya | own GR-norm kernel | full_sha comparison | -0.51% kernel time, bit-exact, window unmeasured |

## Tradeoffs and pitfalls

- **A template bound is an allocation.** The array is sized by the parameter even when the loop stops
  early, so an over-parameterised instantiation costs registers on every launch. When a kernel gets
  several times slower for the same arithmetic, read the scratch size before the occupancy.
- **"Only 2 CTAs on 120 CUs" can be a symptom, not the cause.** The wide-kernel null build (+45%) was
  taken as evidence that parallelism would not help. It was correct and useless: the kernel was
  spilling, and the fix was fewer registers, not more blocks.
- **A switch that is never reached reads as a null result.** The register-block sweep looked like a
  dead end on the decode path because that path never passes the block count the switch needs. Check
  reachability before believing a flat sweep.
- **Transfer is per stage and can exceed one.** 0.56 for the wide score kernel, 1.7 for the small
  top-k kernel at the end of the chain. Measuring one stage's transfer and applying it to another
  would have under- or over-predicted both.
- **Optimise the stage, not the word.** The stage was called "scores+topk 1.07 ms"; the selection in
  it was about 15 us. Three candidates were built against the label before the split was known.
- **Bit-exactness has to be checked on ids, not on timing.** Every variant here was required to
  produce the identical id set (20/20 and 8/8) before its timing was read; the ladder is the same code
  at another width, which is why the output cannot move - but that argument was verified, not assumed.
- **The spill was a one-off.** A follow-up scan over the top 20 decode kernels found 0 B scratch on 19
  of 20. The lesson is the census, not a claim that the decode is full of spills.
- **Not measured:** a two-stage threshold pre-selection for the selector (deliberately not built after
  the ladder, since 28.2 us against 29.3 us of pure kernel time leaves no launch share), and the
  counted block path at 32.5K context - the wiring fix was never made, so that test reached the slow
  path and is a bug, not a null result.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [mw00/project-maya](<https://github.com/mw00/project-maya>)

## Related techniques

- [GPU top-k selection for the sparse-attention indexer](<./sparse-indexer-topk-selection.md>)
- [Sparse-attention indexer scoring on tensor cores](<./sparse-indexer-tensor-core-scoring.md>)
- [Indexer block scorer with verify-window queries held in registers](<./indexer-block-scorer-queries-in-registers.md>)
- [Tensor-core prefill attention over indexer-selected sparse KV rows](<./sparse-attention-tensor-core-prefill.md>)
- [Radix-select top-k/top-p/min-p thresholds in one GPU pass, then Gumbel-max](<../sampling/radix-select-topk-topp-threshold.md>)
- [Sort-free small-k top-k/top-p sampler with multi-block vocabulary softmax](<../sampling/sort-free-small-k-topk-multiblock-softmax.md>)
- [Register caps and smaller per-warp work to raise occupancy class](<../low-level-gpu/launch-bounds-register-cap-occupancy.md>)
- [Move per-thread solve state into shared memory to stop VGPR spills](<../low-level-gpu/move-thread-arrays-to-lds-to-avoid-spill.md>)
- [Qwen Sparse Attention (QSA): pooled-key indexer plus split-KV attention over selected cells](<../model-specific/qwen-sparse-attention-qsa.md>)

<!-- END GENERATED REFERENCES -->
