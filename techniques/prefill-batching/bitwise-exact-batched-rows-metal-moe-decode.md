---
id: bitwise-exact-batched-rows-metal-moe-decode
name: Bitwise-exact multi-slot Metal MoE decode with scalar function-constant 8-row kernels
category: prefill-batching
secondary_categories:
  - moe
  - gemm-gemv
  - numerics
summary: "Serve up to B=16 independent sequences in one Metal MoE decode forward with bitwise-exact
  logits against solo B=1 runs by replacing 4-row float4 kernels (whose .z/.w lanes diverged after
  23-33 tokens) with unconditional scalar rows kernels specialized via Metal function constants
  for 1, 2, 4, or 8 rows per weight read (58 ms vs 145 ms for 32x32 MMA at B=8), running GPU-side
  grouped routing and parallel uncached pread for embed/PLE rows (14.5 -> 2-4 ms); reaches
  121.7-133.2 tok/s aggregate in RAM (2.0x solo MTP) and matches solo runs 6/6 bitwise across RAM
  and cold NVMe."
hardware:
  - Apple M3 Ultra (256 GB unified memory, NVMe SSD)
  - Apple Silicon (Apple M5 laptop, 16 GiB unified memory, NVMe SSD)
hardware_features:
  - Metal function constants (1/2/4/8-row kernel specialization)
  - Single-command-buffer GPU routing (all-hit path)
  - Parallel pread for uncached embedding / PLE table rows
model_features:
  - Sparse MoE (256-512 experts) with hybrid Gated DeltaNet + full attention
  - Per-slot isolated state (34.3 MiB/slot including 30 MiB FP16 GDN state)
  - Expert deduplication across concurrent sequences
models:
  - Qwen4-35B-A3B
  - Qwen3-Next-80B-A3B
bottleneck: memory bandwidth
related:
  - metal-mtlio-nvme-moe-expert-streaming
  - wide-chunk-expert-grouped-nvme-moe-prefill
  - kv-state-forking-parallel-lanes
  - speculation-on-off-governor
  - slot-slab-batched-decode
  - deterministic-fixed-order-reductions
  - verify-window-by-batch-size
projects:
  - project: other:undertow
    status: default
    date: 2026-12-12
    result: "Mac Studio M3 Ultra (Qwen4-35B-A3B turbo, GPU shared with 94-98% background training
      job): bitwise-identical logits alone vs together at B=3, 8, 10 on RAM and cold NVMe (6/6
      greedy streams identical); in RAM B=10 reached 121.7 tok/s (B=16 133.2 tok/s, 2.0x solo MTP
      and 2.7x legacy T=1) at 34.3 MiB/slot and 0 swapouts; Qwen3-Next-80B-A3B 4 agents reached
      145 tok/s decode in RAM and 13.2-20.7 tok/s off cold SSD"
  - project: other:undertow
    status: rejected
    date: 2026-12-12
    result: "Reusing 4-row float4 tn kernels: lanes .x/.y matched solo bitwise, but .z/.w diverged
      at tokens 23-33 across all of Q4, Q6, Q8, and BF16 (71 ms at B=8). Reusing 32x32 MMA
      prefill kernels for small B: bitwise exact but 145 ms at B=8 (and 131 ms at B=1) vs 58 ms
      for 8-row scalar rows kernels"
lineage:
  origin: "Continuous batching with shared weights and expert deduplication is standard serving
    practice; isolating the Metal float4 .z/.w lane-divergence failure in 4-row quantized GEMV
    kernels, replacing them with bitwise batch-invariant 1/2/4/8-row function-constant scalar
    kernels, parallelizing uncached embed/PLE preads, and measuring the RAM vs cold-NVMe batching
    behavior on Apple Silicon are Undertow's own measurements."
  credit:
    - Nikita Nosov (@nik1t7n, Undertow)
  confidence: high
  source_urls:
    - https://github.com/nik1t7n/undertow
    - https://github.com/nik1t7n/undertow/blob/main/docs/d32_v1_80b.md
    - https://github.com/nik1t7n/undertow/blob/main/docs/decisions.md
---

## What it does

Serving multiple local agents from separate processes duplicates resident weights and thrashes the
NVMe expert cache, while naive multi-token kernels can subtly change a sequence's logits depending
on which batch lane it occupies.

Undertow runs up to `B <= 16` independent sequences in one batched Metal forward where every slot
produces bitwise-identical logits whether decoded alone (`B=1`) or alongside 9 other sequences,
both in RAM and off cold NVMe. Stateless projections use scalar function-constant kernels reading
weights once per 8 rows (`58 ms` vs `145 ms` for 32x32 MMA), routed experts deduplicate across the
batch through CSR expert-grouped kernels, stateful kernels (PLE, GDN, RoPE, attention) dispatch
the exact `T=1` shader per slot, and uncached embedding/PLE `pread`s run in parallel across rows.

## How it works

1. **Isolating and fixing the Metal `float4` lane divergence.** Reusing the existing 4-row `tn`
   kernels for batched decode caused rows placed in `float4` lanes `.x`/`.y` to match solo `B=1`
   bitwise while lanes `.z`/`.w` differed and diverged in greedy output after `23-33` tokens.
   Forcing each projection type (Q4, Q6, Q8, BF16) individually to single-row passes proved all
   four reproduced the divergence independently while the expert-grouped MoE kernels were already
   lane-invariant. Replacing them with dedicated `qmv_q4/q6/q8_rows` and `mv_bf16_rows` kernels
   that execute identical unconditional scalar accumulation per row and specialize via a Metal
   function constant for `1, 2, 4, or 8` rows makes every specialization bitwise identical to
   `B=1` while reading weights once per 8 rows (`58 ms` GPU busy at `B=8`, faster than both the
   buggy 4-row `tn` at `71 ms` and 32x32 MMA at `145 ms`).
2. **Exact per-slot stateful dispatches.** Each slot owns `34.3 MiB` of isolated state (`30 MiB`
   FP16 GDN state plus PLE conv, GDN conv, KV cache, and MTP KV). Stateless ops run once across
   all `B` rows; stateful ops bind each row's slice to the exact `T=1` kernel. Skipping per-row
   stateful dispatches at `B=8` produced no measurable step-time drop, confirming dispatch cost is
   negligible compared to dense and MoE memory traffic.
3. **GPU-side grouped routing and single-command-buffer all-hit path.** `gpu_rows_route` computes
   top-k routing, CSR expert-grouped pair lists, and indirect MoE dispatch grids on the GPU. When
   all experts are resident, all 40 layers plus routing run in a single Metal command buffer
   (`forward_rows_allhit`), making even `B=1` faster than the legacy per-layer `T=1` path (`50.7`
   vs `44.3 tok/s`). On cold NVMe, the per-layer path reads back the exact same GPU routing output
   so slot tokens never depend on cache residency, and miss loads are sorted by ascending file
   offset (`+3%`).
4. **Parallel uncached `pread` for embedding and PLE rows.** Reading 17 uncached token-embedding
   and PLE rows serially per sequence cost `14.5 ms/step` at `B=8`; issuing all rows' reads in
   parallel cut this to `2-4 ms/step`.

## Why it fits the hardware and the model

At `B <= 8` in unified RAM, decode is memory-bandwidth bound, so reading dense and shared-expert
weights once per 8 rows turns `1` token of memory traffic into `8` tokens of output with minimal
extra GPU time (`58 ms` at `B=8`). On cold NVMe, batching helps primarily through cross-slot
expert deduplication (`8 slots x 8 experts = 64` picks collapse to `49.7` unique experts per
layer), but once unique misses saturate the `~7 GB/s` SSD (`~1.9 GB/step` at `B=8`), aggregate
throughput plateaus near the single-sequence MTP ceiling while preserving concurrency and low
wait times for parallel agents.

## Results

### Kernel exactness and GPU busy cost at `B=8` (`Qwen4-35B-A3B` turbo, Mac Studio M3 Ultra)

| Batched dense matmul kernel | Alone vs together logits (`B=4..10`) | GPU busy/step at `B=8` |
|---|---|---:|
| Existing 4-row `float4` `tn` kernels | `.x/.y` exact; `.z/.w` diverge at tokens 23-33 | 71 ms |
| 4-row `tn` restricted to 2-row passes | Bitwise equal | 107 ms |
| 32x32 simdgroup-MMA (`qmm_*_pf`) | Bitwise equal | 145 ms (131 ms at `B=1`) |
| Scalar function-constant `1/2/4/8`-row kernels | Bitwise equal (`B=3, 8, 10`, RAM and cold NVMe) | 58 ms |

### Aggregate throughput scaling (Mac Studio M3 Ultra, `Qwen4-35B-A3B` turbo, GPU contended at 94-98% by background job, 0 swapouts)

| Expert cache | `B=1` | `B=4` | `B=8` | `B=10` | Legacy `T=1` | Legacy MTP | Footprint at `B=10` |
|---|---:|---:|---:|---:|---:|---:|---:|
| 10,496 (all in RAM) | 50.7 | 93.3 | 117.3 | 121.7 | 44.3 | 60.7 | 15.44 GiB |
| 2,048 (cold NVMe) | 19.8 | 26.7 | 28.7 | 30.9 | 23.1 | 28.2 | 5.67 GiB |
| 1,024 (cold NVMe) | 16.2 | 19.5 | 21.7 | 22.5 | 18.6 | 23.3 | 3.98 GiB |
| 768 (cold NVMe) | 14.9 | 17.4 | 14.9 | 20.7 | 15.9 | 22.0 | 3.56 GiB |

In RAM on an earlier sweep, `B=16` reached `133.2 tok/s`. On `Qwen3-Next-80B-A3B` (4 concurrent
agents, exact MLX parity), aggregate decode reached `145 tok/s` in RAM (`41.8 GiB`), `20.7 tok/s`
at 4,400 cold NVMe slots (`9.09 GiB`), and `13.2 tok/s` at 2,000 cold NVMe slots (`5.10 GiB`).

## Tradeoffs and pitfalls

- **Cold-NVMe cache dilution at high `B`.** Growing `B` from `1` to `8` expands the per-step unique
  expert working set (`~2,000` experts), dropping 1024-slot cache hit rate from `67%` to `37%` and
  making IO `75-80%` of step time; at small caches, `B=1` with MTP beats `B=1` rows because the
  rows path lacks single-sequence `L -> L+1` overlap, handled by `--spec-max-b 1`.
- **Per-slot state scales with recurrent matrix size.** On `Qwen4-35B-A3B`, each slot needs
  `34.3 MiB` (`30 MiB` FP16 GDN state), so backing slots with anonymous VM and reclaiming via
  `MADV_FREE_REUSABLE` on `slot_release` is essential when serving sporadic agent bursts.
- **No mixed prefill-decode piggybacking.** Interleaving 128-token prefill chunks between batched
  decode steps avoids changing decode kernel shapes while keeping short-request TTFT at `0.4-2.7 s`
  (down from `15.7 s` blocking prefill).

<!-- BEGIN GENERATED REFERENCES -->

## References

- [nik1t7n/undertow](<https://github.com/nik1t7n/undertow>) — [Citation 1](<https://github.com/nik1t7n/undertow>), [Citation 2](<https://github.com/nik1t7n/undertow/blob/main/docs/d32_v1_80b.md>), [Citation 3](<https://github.com/nik1t7n/undertow/blob/main/docs/decisions.md>)

## Related techniques

- [Async Metal MTLIO NVMe streaming of cold MoE experts with F_GLOBAL_NOCACHE on Apple Silicon](<../offload-memory/metal-mtlio-nvme-moe-expert-streaming.md>)
- [Wide-chunk (T<=128) CSR expert-grouped Metal prefill over cold NVMe with scan-resistant LFU](<./wide-chunk-expert-grouped-nvme-moe-prefill.md>)
- [Multi-hole infill and parallel lanes by forking KV and recurrent state (DankAttn /v1/infill, /v1/parallel)](<../serving-system/kv-state-forking-parallel-lanes.md>)
- [Measured speculation governor (on/off by cost and acceptance)](<../speculative/speculation-on-off-governor.md>)
- [Slot-slab batched decode through the prompt path's many-token kernels](<./slot-slab-batched-decode.md>)
- [Deterministic fixed-order reductions instead of float atomics](<../numerics/deterministic-fixed-order-reductions.md>)
- [Verify block width chosen by running batch size](<../speculative/verify-window-by-batch-size.md>)

<!-- END GENERATED REFERENCES -->
