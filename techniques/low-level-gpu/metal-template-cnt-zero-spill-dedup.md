---
id: metal-template-cnt-zero-spill-dedup
name: Compile-time template<CNT> (1..6) specialization to eliminate Metal thread-local accumulator spills
category: low-level-gpu
secondary_categories:
  - moe
  - gemm-gemv
summary: "In Metal M=2..12 MoE deduplication kernels, indexing a fixed local array (float acc[12]) by a runtime loop variable (for c = 0..cnt) forces thread-local stack spills on every K-loop iteration. Dispatching compile-time template<uint CNT> instances for cnt = 1..6 (with a chunk-of-4 fallback) plus 2-row/SG 128B coalesced loads and 4-SG Split-K w2_reduce_m1 cut M=4 ffn+moe latency by 27% (10.24 -> 7.49 ms) and boosted Nano --turbo MTP by +43% on Apple M5 Ultra."
hardware:
  - Apple M5 Ultra
hardware_features:
  - Metal 4.1 compiler register allocator
  - 128-byte coalesced loads per simdgroup (8 weights/lane)
  - 2 rows per simdgroup (8 rows/TG)
  - 4-SG Split-K threadgroup reduction
model_features:
  - MoE speculative verification M=2..12
  - unique-expert deduplication with skewed token counts per expert (cnt = 1..6)
  - MXFP4 / QH3 / QH2 routed experts
models:
  - Mistral-5-Nano-95B-A7B
  - Mistral-5-Flash-422B-A24B
bottleneck: memory bandwidth
projects:
  - project: m5x
    status: default
    date: 2026-12-17
    result: "Apple M5 Ultra (80-core GPU, 512 GiB unified memory, Metal 4.1): Mistral-5-Nano Q8_0 M=4 ffn+moe 10.24 -> 7.49 ms (-26.9%), verify MTP 134.9 -> 161.5 tok/s (96/96 exact); Nano --turbo M=1 9.89 -> 7.02 ms, M=4 13.33 -> 10.26 ms, 2K bench MTP 125.2 -> 178.7 tok/s (+42.7%); adding cnt=5,6 eliminated 2x expert DRAM re-reads at M=5..6 verify on Flash-422B"
lineage:
  origin: "Applies compile-time loop-bound specialization (cf. token-count-bucketed expert kernels and register-array spill elimination) specifically to Apple Metal's runtime-indexed thread-local array spill behavior in M=2..12 MoE dedup kernels; developed and verified in m5x."
  credit:
    - m5x contributors
  source_urls: []
  confidence: high
related:
  - move-thread-arrays-to-lds-to-avoid-spill
  - token-count-bucketed-expert-kernels
  - unique-expert-dedup-token-grouping
  - shortcut-moe-mixer-concurrency-metal
---

## What it does

In `M = 2..12` unique-expert deduplication kernels, each threadgroup processes one unique expert `de = dedup[tg.y]` shared by `cnt = de.count` tokens (`1 <= cnt <= M`). Writing a generic inner loop `float acc0[12], acc1[12]; for (uint c = 0; c < cnt; ++c) acc0[c] += ...;` causes the Apple Metal compiler to place `acc0`/`acc1` in **thread-local stack memory** because the array index `c` has a runtime upper bound. That emits load/store stack traffic inside the hottest `K` loop, slashing effective bandwidth and occupancy.

Replacing the runtime loop with `template<uint CNT>` helpers (`#pragma unroll` over `0..CNT`) dispatched for `cnt = 1, 2, 3, 4, 5, 6` plus a chunk-of-4 fallback for `cnt > 6` keeps every accumulator strictly in scalar registers with zero spills, while extending specialization from `1..4` to `1..6` avoids double-reading popular experts during `M = 5..6` speculative verification.

## How it works

1. **Compile-time `template<uint CNT>` dedup tile (`mxfp4`, `qh2`, `qh3`):**
   - Declare `float a0[CNT], a1[CNT]; uint tids[CNT];` and annotate both initialization and the inner `K` loop with `#pragma unroll`.
   - In the kernel entry point (`grid = ((N+7)/8, n_uniq)`), branch once on `cnt`:
     - `cnt == 1..6`: call `tile<1>` .. `tile<6>` (single DRAM pass over the expert weights).
     - `cnt > 6`: loop in chunks of `tile<4>` followed by remainder `tile<3>/<2>/<1>`.
2. **2 rows/SG + 128B/SG coalesced loads:** Each of the 4 simdgroups in a 128-thread TG processes 2 output rows (`8 rows/TG`), with each lane loading 8 weights (`uint` 4B in `QH4`/`MXFP4`, `char4`×2 in `Q8_0`, `uchar4` = 16 weights in `QH2`), amortizing input loads across 2 rows and issuing full 128B coalesced requests per simdgroup.
3. **4-SG Split-K `M = 1` `w2` reduction:** For `M = 1` `w2_reduce_m1` (`latent = 768` on Nano, `1536` on Flash), dispatch `grid = moe_latent` (1 row/TG) and split `K` across all 4 simdgroups (`k_start = (sg * 32 + lane) * 8`, stride `1024`), reducing the 4 partial sums once in threadgroup memory before storing `Y_out[row]`. This fills all 80 M5 Ultra GPU cores cleanly.
4. **1-cycle `bfloat -> float4` + post-scale:** In `Q8_0` and `QH4` GEMV/head kernels, keep `float4(*bfloat4*)` (a 1-cycle shift on M5) and factor the block scale `sc` outside the 8-element dot product: `acc[m] += (dot(x0, w0a) + dot(x1, w0b)) * sc`, cutting 8 vector multiplies to 1 scalar multiply per row without introducing `bfloat -> float -> half` conversion overhead.

## Why it fits the hardware and the model

Apple Silicon GPUs lack register-indexed GPR addressing for dynamic array subscripts; any local array indexed by a runtime-bounded loop variable spills to threadgroup-external scratch memory. During `M = 2..6` speculative verification on 512-expert top-10 MoE models, >95% of unique experts have `cnt` in `1..6` (mostly `1` or `2`, with hot shared experts hitting `4..6`). Specializing `1..6` covers essentially every verify expert in a single zero-spill weight pass without exploding compiled PSO count (all 6 instances live inside one indirect-dispatched kernel).

## Results

Apple M5 Ultra (80-core GPU, 512 GiB unified memory, Metal 4.1):

| Model & Mode | Metric | Before (runtime `acc[12]`) | After (`template<CNT>` + 128B/SG + Split-K) | Improvement |
|---|---|---:|---:|---:|
| Mistral-5-Nano `Q8_0 + MXFP4` | `M = 4` `ffn+moe` latency | 10.24 ms | **7.49 ms** | **-26.9%** |
| Mistral-5-Nano `Q8_0 + MXFP4` | `verify` MTP (96/96 exact) | 134.9 tok/s | **161.5 tok/s** | **+19.7%** |
| Mistral-5-Nano `QH4 + QH25` | `M = 1` forward latency | 9.89 ms | **7.02 ms** | **-29.0%** |
| Mistral-5-Nano `QH4 + QH25` | `M = 4` forward latency | 13.33 ms | **10.26 ms** | **-23.0%** |
| Mistral-5-Nano `QH4 + QH25` | 2K bench MTP | 125.2 tok/s | **178.7 tok/s** | **+42.7%** |
| Mistral-5-Flash `--turbo` (`QH4 + QH25`) | 2K bench M=1 / MTP (combined v2) | 36.9 / 49.6 tok/s | **53.0 / 89.8 tok/s** | **+43.6% / +81.0%** |

## Tradeoffs and pitfalls

- **Stopping at `CNT = 4` double-reads hot experts at `M = 5..6`:** With adaptive MTP horizons of `5` drafts (`M = 6` verify), popular experts frequently reach `cnt = 5` or `6`. Falling back to `tile<4>` + `tile<1>/<2>` reads the entire expert weight matrix from DRAM twice; adding `cnt == 5` and `cnt == 6` (only 12 float accumulators per thread) eliminates that 2x read cleanly.
- **Avoid `half4(bfloat4)` inside `QH4`/`Q8_0` GEMV:** Converting `bfloat4 -> half4` emits a multi-instruction `bf16 -> f32 -> f16` conversion on M5 and regressed Flash `M = 1` by `+0.43 ms` (`18.71 -> 19.14 ms`); keep `float4(*bfloat4*)` whenever activations are stored in `bfloat`.
- **Inspect register pressure above `CNT = 6`:** Beyond `CNT = 6`, `a0[CNT]` + `a1[CNT]` + `tids[CNT]` exceed ~24 scalar registers and can begin spilling again, so keep the chunk-of-4 fallback for `cnt >= 7`.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Move per-thread solve state into shared memory to stop VGPR spills](<./move-thread-arrays-to-lds-to-avoid-spill.md>)
- [Token-count-bucketed expert kernel specializations](<../moe/token-count-bucketed-expert-kernels.md>)
- [Unique-expert dedup: group tokens by expert, load each expert once](<../moe/unique-expert-dedup-token-grouping.md>)
- [Shortcut Latent MoE and mixer concurrency inside MTLDispatchTypeConcurrent](<../moe/shortcut-moe-mixer-concurrency-metal.md>)

<!-- END GENERATED REFERENCES -->
