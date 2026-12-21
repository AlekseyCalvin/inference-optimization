---
id: inkling-long-kv-query-head-grid-schedule
name: Long-KV query-head grid scheduling and 3:1 grouped K/lag/V sharing for relative-bias attention
category: attention-kernels
secondary_categories:
  - low-level-gpu
summary: >-
  For FP32 relative-bias/sink decode attention with a 64-slot partial layout, swap grid axes above
  a 1,024-slot capacity so adjacent query heads sharing the same 64 slots run close in time, then
  group three heads per 128-thread workgroup to share each staged K/lag/value load while each head
  still normalizes in its own wave with the original reduction order. On gfx1100, the grid swap
  alone gives paired gains up to +22.18% at 16K and +106.58% at 32K (32K 19.884 -> 41.186 tok/s;
  attention 33.671 -> 6.309 ms/token); 3:1 sharing adds +6.27% at 32K (41.28 -> 43.84 tok/s),
  exact IDs 24/24, and cuts long partial launches 4.490 -> 3.341 ms/token.
hardware:
  - Radeon Pro W7900 (gfx1100, RDNA3)
hardware_features:
  - wave32
  - 64-slot partial attention layout
  - block-grid axis ordering
  - 128-thread workgroups (4 waves)
  - shared K/lag/V staging
  - per-wave normalization
models:
  - Inkling 2 Mini (gfx1100, long-context 8K-32K decode, FP32 relative-bias/sink attention with 3:1 grouped KV banks)
model_features:
  - long KV decode
  - query heads share KV banks in 3:1 groups
  - relative-position lag coefficients per slot
  - sink/relative-bias normalization
  - 64-slot partial layout
  - capacity threshold of 1,024 slots for axis swap
  - split count must fit grid Y
bottleneck: memory bandwidth
related:
  - gqa-packed-decode-attention
  - split-kv-flash-decoding
  - fixed-reference-max-atomic-split-merge
  - split-partial-layout
  - deterministic-fixed-order-reductions
  - attention-prologue-load-hoisting
  - paged-kv-page-table-ring-lookahead
projects:
  - project: hipengine
    status: default
    date: 2026-12-14
    result: >-
      gfx1100 Inkling 2 Mini mainline UD-Q4_K_M long-KV decode, grid-axis swap: paired throughput
      +2.73% / +22.18% / +106.58% at 8K/16K/32K; attention time 3.431 -> 2.681, 9.214 -> 3.884,
      33.671 -> 6.309 ms/token; throughput across 47/575/2057/8192/16384/32768 tokens 53.988 ->
      53.988, 52.780 -> 52.770, 51.782 -> 51.724, 47.774 -> 49.092, 37.677 -> 46.210, 19.884 ->
      41.186 tok/s; all IDs matched; prefill 35.321 -> 35.317 s
  - project: hipengine
    status: default
    date: 2026-12-14
    result: >-
      gfx1100 Inkling 2 Mini 3:1 grouped K/lag/V sharing on top of swapped grid: paired medians
      -0.14%, +0.07%, +0.73%, +1.77%, +3.26%, +6.27% at 47/575/2057/8192/16384/32768 tokens; 32K
      41.28 -> 43.84 tok/s; long partial launches 4.490 -> 3.341 ms/token; grid X 3,072 -> 1,024
      threads; 24/24 pairs IDs matched; bitwise float64 screen passed
lineage:
  origin: >-
    Original to hipEngine's gfx1100 Inkling 2 Mini FP32 relative-bias/sink decode attention. The
    grid-axis swap and 3:1 grouped K/lag/V sharing were developed on the 64-slot partial layout
    and fixed-order combine; both changes preserve the per-head partial layout, reduction order
    and outputs.
  credit:
    - shisa-ai/hipEngine contributors
  confidence: high
  source_urls:
    - https://github.com/shisa-ai/hipEngine
    - https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kernels/hip_gfx1100/attention/inkling2_flash_decode.hip
    - https://github.com/shisa-ai/hipEngine/blob/main/docs/KERNELS.md
---

## What it does

Inkling 2 Mini's decode attention is FP32 relative-bias/sink attention with 3:1 grouped KV banks
and a 64-slot partial layout. The kernel splits each head's KV range into 64-key partial blocks
and combines them in a fixed order. Two scheduling-level changes improve reuse without changing
the partial layout or reduction order:

1. **Grid-axis swap for long KV.** Above 1,024 slots of capacity, swap the partial grid axes so
   adjacent query heads that map to the same 64 slots execute near each other in time.
2. **3:1 grouped K/lag/V sharing.** Group three query heads per 128-thread workgroup (four waves)
   so each staged K, lag coefficient and V tile is loaded once for all three heads, while each head
   still normalizes in its own wave with the original reduction order.

Both changes are bit-exact at the output-ID level. On gfx1100 the grid swap gives up to +106.58%
paired throughput at 32K and the 3:1 sharing adds +6.27% at 32K, with 24/24 paired IDs matched.

## How it works

1. **Grid-axis swap.** The partial grid has axes for query head and split. At short context the
   original ordering (heads fast, splits slow) is fine. Above 1,024 slots of capacity, the kernel
   swaps the grid axes so adjacent query heads mapping to the same 64 slots (the 3:1 grouped KV
   banks) execute near each other in time, improving L2/clock locality of the shared K, lag and V
   slots across blocks. The original order is retained for shorter windows and larger split
   counts; the swap applies only when the split count fits grid Y. It is a pure launch-order
   change: outputs and IDs are identical.
2. **3:1 grouped K/lag/V sharing.** Three query heads share one KV bank. A 128-thread workgroup
   (four waves) loads each staged K, lag coefficient and V tile once into shared/register storage
   and serves all three heads; each head has its own wave for normalization, so the per-head
   64-slot partial layout and reduction order stay unchanged. Grid X drops from 3,072 to 1,024
   threads at 32K. The sharing is load-side only; arithmetic per head is unchanged, so IDs remain
   bit-identical.

Reusable ideas: make block scheduling respect which query heads share KV storage by swapping grid
axes above a capacity threshold; stage a shared KV/lag tile once per workgroup for multiple heads
and give each head its own wave for normalization rather than packing heads into one wave's
reduction; keep the partial layout and reduction order fixed so the optimization stays bit-exact.

## Why it fits the hardware and the model

- **Inkling 2 Mini uses 3:1 grouped KV banks.** Three query heads share one KV bank, so scheduling
  those heads close in time and sharing one staged K/lag/V tile per workgroup directly targets the
  repeated reads that otherwise hit the same slots from independent blocks.
- **Long-context decode is read/locality bound on gfx1100.** At 32K the grid swap cuts attention
  time from 33.671 to 6.309 ms/token by improving reuse of the shared slots across SMs; the 3:1
  sharing then reduces the remaining long partial launches from 4.490 to 3.341 ms/token and grid X
  from 3,072 to 1,024 threads.
- **Wave32 and a 128-thread workgroup fit the sharing split.** Four waves per workgroup let each
  head normalize in its own wave while sharing the staged K/lag/V loads, without changing the
  per-head 64-slot partial layout or fixed-order combine.
- **The threshold protects short contexts.** The axis swap is gated above 1,024 slots of capacity
  and requires the split count to fit grid Y; shorter windows and larger split counts keep the
  original order. At 47/575/2,057 tokens the paired change is near zero, while the gain grows with
  context and peaks at 32K.

## Results

Measured on Radeon Pro W7900 (gfx1100, RDNA3), Inkling 2 Mini mainline UD-Q4_K_M, production with
prompt reuse and drafting off, 128 greedy outputs:

**Grid-axis swap:**

| Context | Paired throughput change | Attention time (ms/token) |
| ---: | ---: | --- |
| 8K | +2.73% | 3.431 -> 2.681 |
| 16K | +22.18% | 9.214 -> 3.884 |
| 32K | +106.58% | 33.671 -> 6.309 |

Throughput across 47/575/2057/8192/16384/32768 tokens: 53.988 -> 53.988, 52.780 -> 52.770,
51.782 -> 51.724, 47.774 -> 49.092, 37.677 -> 46.210, 19.884 -> 41.186 tok/s. All IDs matched;
prefill moved 35.321 -> 35.317 s.

**3:1 grouped K/lag/V sharing (incremental on top of the swapped grid):**

| Context | Paired median change |
| ---: | ---: |
| 47 | -0.14% |
| 575 | +0.07% |
| 2,057 | +0.73% |
| 8,192 | +1.77% |
| 16,384 | +3.26% |
| 32,768 | +6.27% |

At 32K the medians were 41.28 and 43.84 tok/s; long partial launches fell from 4.490 to 3.341
ms/token and grid X fell from 3,072 to 1,024 threads. All 24 pairs matched IDs and the bitwise
float64 screen passed.

Production status: kept for the long-KV Inkling 2 Mini path; both changes are bit-exact (IDs
matched).

## Tradeoffs and pitfalls

- **The grid swap is a long-context optimization.** Its short-context effect is neutral; the gain
  is specifically long-context (at least 8K, largest at 32K). Keep the 1,024-slot threshold and the
  grid-Y fit check so short windows and large split counts retain the original order.
- **The 3:1 sharing gain is incremental.** Report it against the swapped-grid baseline, not against
  the original schedule: 41.28 -> 43.84 tok/s at 32K, with near-zero paired medians at 47/575
  tokens. Do not present it as a standalone short-context win.
- **Bit-exactness depends on the layout and reduction contract.** Keep the 64-slot partial layout,
  per-head normalization wave and fixed-order combine; sharing is load-side only. Packing heads
  into one wave's reduction or changing the partial order would change arithmetic.
- **Model and bank geometry are specific.** The sharing assumes 3:1 grouped KV banks; other layouts
  schedule adjacent blocks by head. Measurements cover Inkling 2 Mini on gfx1100 at 47-32,768
  tokens; re-measure other models, contexts or backends.
- **No arithmetic change means IDs match, not that every shape improves.** The paired medians show
  small negative values at 47 tokens (-0.14%), so keep the original schedule where the gain does
  not materialize.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine>), [Citation 2](<https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kernels/hip_gfx1100/attention/inkling2_flash_decode.hip>), [Citation 3](<https://github.com/shisa-ai/hipEngine/blob/main/docs/KERNELS.md>)

## Related techniques

- [GQA row packing in decode/verify attention so each KV row is read once](<./gqa-packed-decode-attention.md>)
- [Split-KV (flash-decoding) decode attention](<./split-kv-flash-decoding.md>)
- [Split-KV merge by FP32 atomics in a fixed reference-max frame](<./fixed-reference-max-atomic-split-merge.md>)
- [Split-partial memory layout and publication for the attention reducer](<./split-partial-layout.md>)
- [Deterministic fixed-order reductions instead of float atomics](<../numerics/deterministic-fixed-order-reductions.md>)
- [One-pass attention prologue: issue every sequence-independent load at kernel entry](<./attention-prologue-load-hoisting.md>)
- [Page-table rings with lookahead for page-size-1 paged KV](<./paged-kv-page-table-ring-lookahead.md>)

<!-- END GENERATED REFERENCES -->
