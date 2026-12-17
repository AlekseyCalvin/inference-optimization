---
id: pick-list-split-k4-gfx906
name: Two row slots per expert on the MoE down projection (half the grid, half the table chains)
category: low-level-gpu
secondary_categories:
  - moe
  - gemm-gemv
  - methodology
summary: The MoE down projection at one token runs one block per row group, and every block first
  copies the quant codebook into its own LDS - a chain of dependent loads. Giving each expert two
  row slots (S=2) doubles the rows per block and halves the grid, which halves the number of chains
  per call; measured 38.98 -> 19.74 us at k=2 (-50%) and 50.47 -> 32.30 us at k=4 (-36%),
  bit-identical in 27/27 parity checks. At k=8 the split cannot fire (k x 2 > 8 warp slots) and the
  arm measures the same kernel twice; splitting the picks into two separate calls is worse, because
  two calls pay the fixed chain twice. The widely quoted 278 -> 548 GB/s from the same run is a
  denominator artefact and is withdrawn - on bytes actually read the arm goes 67.7 -> 136.2 GB/s.
hardware:
  - 3x AMD Instinct MI50 (gfx906, wave64, 32 GB VRAM)
  - 4 MiB L2 and 64 KiB LDS per card, 60 compute units
hardware_features:
  - wave64 execution model without packed byte arithmetic
  - 64 KiB LDS per CU, used as a codebook table per block
  - 4 MiB L2, smaller than one expert blob
model_features:
  - MoE with 288 routed experts per layer and top-8 routing
  - down projection 4096 x 2048, IQ3_S with 110-byte blocks
  - 4 rows per block in the shipped schedule, k = 2 to 8 picks per token
models:
  - GLM-5.3-Flash (IQ2_S tier, mixed down-projection type)
bottleneck: latency
related:
  - per-block-partials-instead-of-contended-atomics
  - warp-owned-k-slice-gemv-moe-t1
  - split-i-fused-moe
  - littles-law-bytes-in-flight-weight-streaming
  - grid-underfill-more-ctas
  - gate-up-minimum-waves-gfx906
projects:
  - project: other:project-maya
    status: experimental
    date: 2026-12-09
    result: "k=2 down projection 39.90 / 39.97 / 38.98 -> 19.85 / 20.16 / 19.74 us (-50%, 6/6
      rounds), 27/27 parity bit-identical; k=4 50.47 / 50.01 / 49.82 -> 32.30 / 31.82 / 32.69 us
      (-36%, 6/6); synthetic kernel bench at the real shape, end-to-end effect not measured"
  - project: other:project-maya
    status: rejected
    date: 2026-12-09
    result: "k=8 with the same mapping 63.38 / 63.36 / 63.40 us against 63.39 / 63.33 / 63.40 for
      the unsplit kernel - 0.0% in 3/3, because the mapping needs k x 2 <= 8 warp slots and does not
      fire; the gain saturates at k=4"
  - project: other:project-maya
    status: rejected
    date: 2026-12-09
    result: "The 278 -> 548 GB/s claim from the same measurement is withdrawn - the benchmark
      divided the 8-expert pool's 10.81 MB by the time of an arm that read 2.70 MB, so both figures
      are 4.0x too high; on bytes actually read the arm goes 67.7 -> 136.2 GB/s (k=4 107.1 ->
      167.4, k=8 170.6), and the 2.0x ratio survives"
  - project: other:project-maya
    status: rejected
    date: 2026-12-09
    result: "Two separate calls over half the picks each (the obvious way to 'split the pick list')
      are worse, not better - at a form where one k=8 call costs 96.04 us, two k=4 calls cost
      2 x 67.94 = 135.9 us, because the fixed chain is paid twice; the doubling has to happen inside
      one launch, which is what the row-slot mapping does"
lineage:
  origin: The S=2 row-slot mapping is this project's own kernel variant on gfx906; it reuses the
    same codebook dot body and the same rows-per-block schedule as the shipped down kernel. The
    bandwidth claim that motivated it came from this project's own benchmark, and this project
    corrected the benchmark's denominator afterwards. An earlier description of the arm as a
    'pick-list split into two passes' was corrected against the kernel source, which maps row
    slots per expert and does not divide the picks.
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

The MoE down projection at one token runs one block group per row tile: with 4 output rows per
block and 4096 rows, that is **1024 blocks** per call, and the warps inside a block are assigned one
per pick (warp = expert). At k = 8 all eight warps carry a pick, but at the small k values that a
per-card ownership split produces the remaining warps sit at the barrier, and every one of the 1024
blocks begins by copying the 8 KiB IQ3_S codebook table into its own LDS: eight dependent global
loads, a `vmcnt(0)`, then the copy.

The technique is the kernel's row-slot parameter (S). Instead of one row slot per expert, each
expert gets **two** row slots, so a block covers 8 output rows instead of 4 and the grid halves from
1024 to 512 blocks - half the codebook chains per call. It works while the warp slots hold the
mapping, i.e. while `k x 2 <= 8`; at k = 8 the kernel refuses and stays on S = 1.

Measured at the real GLM expert shape (n_embd 4096, FF 768, 8 experts, 60 calls per graph, three
interleaved rounds, 27/27 parity):

```
k=2  39.90 / 39.97 / 38.98 us  ->  19.85 / 20.16 / 19.74 us   -50%, 6/6
k=4  50.47 / 50.01 / 49.82 us  ->  32.30 / 31.82 / 32.69 us   -36%, 6/6
k=8  63.39 / 63.33 / 63.40 us  ->  63.38 / 63.36 / 63.40 us    0.0%, does not fire
```

The gain is real and bit-identical, but it **saturates at k=4** and the end-to-end effect on the
served path was **not measured** - this is a synthetic kernel bench.

The same run also produced a bandwidth number that travelled further than the time number, and it
was wrong. The next section is about that.

## How it works

### The row-slot mapping

```
S = 1   warp == expert, 4 rows per block, grid = 4096 / 4   = 1024 blocks
S = 2   expert = warp / 2, 8 rows per block, grid = 4096 / 8 =  512 blocks   (k x 2 <= 8)
```

At S = 2, warp w belongs to expert w/2 and the two warps of an expert split its eight rows between
them; the combine still runs over all k picks in plan order, so the rows and the arithmetic of the
result are untouched. What changes is the number of blocks, and with it the number of codebook
copies: one table per block, 1024 copies per call before, 512 after.

The fixed cost is a **chain per block**, not a bandwidth term. Fitted on the unsplit arm at this
shape the cost is `t = 32.1 us + 3.9 us x k` (from k=1 and k=8, k=4 predicts 47.7 us against 50.0
measured, 5%). Halving the number of chains halves the first term - a model, not a measurement, and
it predicts 16.0 + 4 x 3.9 = 31.7 us at k=4 against **32.3 us measured** (2%). At k=2 the arm is
faster than the halved-chain model predicts (19.9 against 23.9 us), which fits the fact that only
four of the eight warps carry loads there.

Splitting the picks into two **separate calls** is the variant that does not work: two calls pay the
fixed chain twice. At a form where one k=8 call costs 96.04 us, two k=4 calls cost
2 x 67.94 = 135.9 us. The doubling has to happen inside one launch, and it has to happen on rows,
not on picks.

### Why the table copy is a chain, not a bandwidth cost

An earlier attempt vectorised the table copy (512 `uint4`, one wait) and measured **-2.7%** at k=8.
If the copy were 41 us of wallclock it would have to win double digits. It does not, so the fixed
cost is the dependency chain - eight serial loads, a `vmcnt(0)`, a `ds_write` per block - not the
bytes moved. That is also why halving the number of blocks helps: it halves the number of chains,
not the bytes per chain.

### The denominator that made the number look four times better

The benchmark divided by `n_experts x bytes_per_expert`, i.e. by the bytes of the whole 8-expert
pool, even when the arm only read k experts. For the k=2 arm that is 10.81 MB of denominator for
2.70 MB of actual reads. So the quoted pair

```
quoted     10.81 MB / 38.98 us = 277 GB/s   ->   10.81 MB / 19.74 us = 548 GB/s
actual      2.70 MB / 39.90 us =  67.7 GB/s  ->    2.70 MB / 19.85 us = 136.2 GB/s
```

is wrong in both absolute values by a factor of 4.0 (10.81 / 2.70), while the ratio - and therefore
the -50% - is right. The same correction applies to the other arms: k=4 S=2 is 167.4 GB/s (not 334.8),
k=8 S=1 is 170.6 GB/s. After the correction, gate/up is the fastest expert kernel (203 GB/s), not the
slowest, and the "factor 3 backlog" that motivated the split search does not exist.

The old 548 GB/s figure should be treated as **withdrawn**. The measured bandwidth of this kernel on
bytes actually read is 136.2 GB/s at k=2 S=2, 167.4 at k=4 S=2 and 170.6 at k=8 S=1; the marginal
rate after the chain is 346 GB/s (1.352 MB per expert in 3.91 us). A bandwidth number for the
served path (including the launch and the tail) is **not measured**.

## Why it fits the hardware and the model

gfx906 has 4 MiB of L2 and 64 KiB of LDS per CU. One down-projection block copies an 8 KiB table
into LDS, so 1024 blocks copy 8 MiB of table per call - twice the L2's capacity and 128 times the
LDS of one CU. That is why the table, not the weights, sets the floor at small k: the weights per
expert are 1.352 MB, but the chain to fill the table is 32.1 us.

The model supplies the k range. Routing picks 8 experts per layer, and a per-card ownership split
puts a mean of 3.98 picks on the wall card, with 77.4% of layer events at k <= 4 and 22.6% above
that. k=4 is therefore the shape the mapping can serve most of the time, and k=8 - the shape where
the kernel is most expensive - is structurally unavailable. The gain helps the cheap calls most and
the expensive call not at all.

## Results

| project | variant | conditions | result |
|---|---|---|---|
| maya | k=2, S=2 | FF 768, 8 experts, 60 calls per graph, 3 rounds | 39.90 / 39.97 / 38.98 -> 19.85 / 20.16 / 19.74 us, -50% in 6/6 |
| maya | k=4, S=2 | same | 50.47 / 50.01 / 49.82 -> 32.30 / 31.82 / 32.69 us, -36% in 6/6 |
| maya | k=8, S=2 | same | 63.38 / 63.36 / 63.40 against 63.39 / 63.33 / 63.40 us, 0.0% - gate does not fire |
| maya | parity | 27 checks, value by value | 27/27 PASS, 0 ULP |
| maya | vectorised table copy | k=8 | -2.7% - the copy is a chain, not bandwidth |
| maya | two separate k/2 calls | full-width form | 2 x 67.94 = 135.9 us against 96.04 us for one k=8 call |
| maya | bandwidth, corrected | bytes actually read | 67.7 -> 136.2 GB/s at k=2; 167.4 at k=4; 170.6 at k=8 |
| maya | bandwidth, quoted | pool bytes as denominator | 278 -> 548 GB/s, withdrawn - 4.0x too high |
| maya | end-to-end at the pillar | served path | not measured |

## Tradeoffs and pitfalls

- **The mapping has a hard gate.** `k x 2 <= 8` means k=8 cannot use it; the arm then measures the
  same kernel twice and reports 0.0%. A table with a missing row is how a "gain saturates" story
  gets invented.
- **Splitting the picks is not splitting the work.** Two launches over half the picks each are the
  obvious reading and the wrong implementation - they double the fixed chain. The doubling has to
  be on rows inside one launch.
- **A denominator can hide a wrong target for months.** The 548 GB/s figure was 4.0x too high
  because the benchmark divided by the 8-expert pool while the arm read 2 experts. The ratio was
  right, so the error survived review; only the absolute number was nonsense.
- **Kernel gains are not token gains.** This is a synthetic bench with parity, not a served run.
  The end-to-end effect of the down projection's -36% was not measured, and the down projection is
  only part of the MoE step.
- **Bit-exactness here is cheap to check and was checked.** Same rows, same order, same codebook,
  so value-by-value parity over 27 checks is the right gate; a text hash would be weaker.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [mw00/project-maya](<https://github.com/mw00/project-maya>)

## Related techniques

- [Per-block / per-warpgroup partial buffers instead of contended float atomics](<./per-block-partials-instead-of-contended-atomics.md>)
- [Warp-owned K-slice GEMV MoE at one token (lee101 g1 / gk paths)](<../moe/warp-owned-k-slice-gemv-moe-t1.md>)
- [Split-I fused MoE: CTA owns an intermediate slice end to end](<../moe/split-i-fused-moe.md>)
- [Little's-law bytes-in-flight sizing for HBM weight streaming](<./littles-law-bytes-in-flight-weight-streaming.md>)
- [Fix grid underfill so small kernels cover every SM](<./grid-underfill-more-ctas.md>)
- [Two blocks per CU on the gate/up expert kernel by moving a cold branch out, not by a declared wave count](<../moe/gate-up-minimum-waves-gfx906.md>)

<!-- END GENERATED REFERENCES -->
