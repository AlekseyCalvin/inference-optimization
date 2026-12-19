---
id: group-major-scale-cp-async-3stage-verify-gemm
name: Coalesced group-major scale cp.async + 3-stage single-barrier M=16 W4A8 verify GEMM
category: gemm-gemv
secondary_categories:
  - low-level-gpu
  - quant-weights
summary: "Transposing FRAC_Q4_G256 scale/offset metadata from row-major [N, n_groups] to group-major [n_groups, N] so 16 threads load 64 half2 scale/offset pairs via coalesced 128-bit cp.async.ca, combined with a 3-stage cp.async pipeline using 1 __syncthreads() per K-group and shape-aware BN=64 (N>=8192) / BN=32 (N<8192) dispatch, cut 52-layer M=16 verify GEMMs from 13.64 to 9.75 ms (-28.5%, mlp_gu at 743 GB/s) and graphed M=16 verify from 25.49 to 22.48 ms/step with zero quality loss. A 2-warp BN=16 variant regressed o_proj/mlp_dn (+42%) due to 2x A traffic and lower warp occupancy."
hardware:
  - NVIDIA GeForce RTX 3090 (sm_86)
hardware_features:
  - 3-stage cp.async.cg/ca ring buffer
  - coalesced 128-bit group-major metadata loads
  - 1 __syncthreads() per K-group
  - INT8 mma.sync.m16n8k32
model_features:
  - W4A8 FRAC_Q4_G256 group-256 dense projections (H=6656, I=19968)
  - M=16 speculative verify and DFlash-2 draft
models:
  - Muse-Glimmer-1.5-30B
bottleneck: memory_bandwidth
projects:
  - project: mgx
    status: default
    date: 2026-12-19
    result: "2x NVIDIA GeForce RTX 3090 (230 W cap, Muse-Glimmer-1.5-30B-INT4, M=16 verify): qkvg 2.09 -> 1.49 ms, o_proj 0.84 -> 0.76 ms, mlp_gu 6.40 -> 4.80 ms (743 GB/s), mlp_dn 3.71 -> 2.70 ms, lm_head 0.60 -> 0.52 ms; total GEMMs 13.64 -> 9.75 ms (-28.5%); graphed Verify M=16 25.49 -> 22.48 ms/step (-3.01 ms); DFlash-2 draft 3.40 -> 3.11 ms/step."
  - project: mgx
    status: reverted
    date: 2026-12-19
    result: "NEGATIVE RESULT (2-warp BN=16 for narrow N): mlp_dn regressed 2.67 -> 3.80 ms (+42%) vs 4-warp 3-stage BN=32 due to 2x global activation A reads and halved warps/CTA; removed."
lineage:
  origin: "Roofline optimization of SM86 W4A8 M=16 verify GEMMs in mgx comparing effective bandwidth against the 755 GB/s M=1 GEMV ceiling."
  credit:
    - mgx contributors
  source_urls:
    - https://github.com/lxe/mgx
  confidence: high
related:
  - bm64-bn64-cp-async-int8-prefill-vs-ksplit8-verify
  - qad-fractional-q4-g256-w4a8-unpack
  - cp-async-weight-staging-bytes-in-flight
  - int8-mma-small-batch-verify-gemm
---

## What it does

In group-quantized W4A8 Tensor Core GEMMs (`BK = 256`, `M = 16`), storing per-group `(scale, offset)` metadata in row-major `[N, n_groups]` order forces each CTA to issue strided, uncoalesced synchronous loads (`sc_off[gn * n_groups + g]`) on every K-group iteration, stalling all warps immediately before `__syncthreads()`. Transposing the metadata once at load time into group-major `[n_groups, N]` (`sc_off_gm`), loading it asynchronously via coalesced 128-bit `cp.async.ca` inside a **3-stage ring buffer** with **1 single `__syncthreads()` per K-group**, and dispatching `BN = 64` for wide outputs (`N >= 8192`) vs `BN = 32` for narrower outputs (`N < 8192`) brings `M = 16` verify GEMMs close to the `M = 1` HBM bandwidth ceiling (`743 GB/s` vs `755 GB/s` under a 230 W power cap).

## How it works

1. **Load-time group-major metadata transpose (`sc_off_gm`):**
   - Retain row-major `sc_off[N, n_groups]` for `M <= 4` GEMV (where a single warp iterates across groups of one row) and build a transposed `sc_off_gm[n_groups, N]` buffer of `half2` pairs (`< 1.5%` extra VRAM).
   - Inside `issue_stage(stage, g)` for `BN = 64`, 16 threads issue `cp.async.ca` (16 bytes = 4 `half2` per thread = 64 contiguous `half2` = 256 contiguous bytes) into `__align__(16) half2 s_so[3][64]`, eliminating strided HBM stalls.
2. **3-stage `cp.async` pipeline with 1 `__syncthreads()` per K-group:**
   - Pre-fill stages `0` and `1` before the loop (`issue_stage(0, 0); if (n_groups > 1) issue_stage(1, 1);`).
   - On iteration `g`, issue stage `(g + 2) % 3`, call `cp_async_wait<1>()` (or `<0>` on the final two groups), execute a single `__syncthreads()`, run all 8 `mma.sync.m16n8k32` sub-steps + scale/offset FMA, and advance directly to `g + 1` with **no second trailing `__syncthreads()`** (stage `(g + 2) % 3` never aliases stage `g % 3`).
   - Shared memory (`s_A[3][16][68]` = `13.1 KB` + `s_W[3][BN][36]` = `13.8 KB` for `BN = 32` or `27.6 KB` for `BN = 64`) stays within Ampere's 48 KB static SMEM cap for 2–3 resident CTAs/SM.
   - Fetch scalar `__ldg(&x_gsum[m * n_groups + g])` lazily in registers after the 8 MMA steps instead of staging `s_gsum` in shared memory.
3. **Shape-aware `BN = 64` vs `BN = 32` dispatch (and negative result on `BN = 16`):**
   - On `mlp_gu` (`N = 19,968/GPU`), `BN = 64` launches `312` CTAs across 82 SMs while halving `A` reads → **`4.80 ms` (`743 GB/s`)**.
   - On `qkvg` (`N = 4,352`), `o_proj` (`N = 6,656`), and `mlp_dn` (`N = 6,656`), `BN = 32` doubles CTA parallelism (`136–208` CTAs) with `27 KB` smem (3 CTAs/SM = 12 warps/SM) → **`1.49 ms` / `0.76 ms` / `2.70 ms`**.
   - A 2-warp `BN = 16` kernel regressed `mlp_dn` from `2.67 → 3.80 ms` (`+42%`) because halving `BN` doubled global `A` traffic and halved warps/CTA.

## Results

Measured on 2× NVIDIA GeForce RTX 3090 (230 W cap, `Muse-Glimmer-1.5-30B-INT4`, `H = 6656, I = 19968, L = 52`) in `mgx`:

| Projection (52 layers, `M=16`) | 2-stage row-major `sc_off` | 3-stage `sc_off_gm` (`BN=32/64`) | Delta |
|---|---:|---:|---:|
| `qkvg` (`N=4352`) | 2.09 ms | **1.49 ms** | **-28.7%** |
| `o_proj` (`N=6656`) | 0.84 ms | **0.76 ms** | **-9.5%** |
| `mlp_gu` (`N=19968`) | 6.40 ms | **4.80 ms (743 GB/s)** | **-25.0%** |
| `mlp_dn` (`N=6656`) | 3.71 ms | **2.70 ms** | **-27.2%** |
| `lm_head` (`N=101024`) | 0.60 ms | **0.52 ms** | **-13.3%** |
| **Total GEMMs** | **13.64 ms** | **9.75 ms** | **-3.89 ms (-28.5%)** |
| **Graphed `Verify M=16`** | **25.49 ms/step** | **22.48 ms/step** | **-3.01 ms (-11.8%)** |
| **DFlash-2 Draft (5 layers)** | **3.40 ms/step** | **3.11 ms/step** | **-0.29 ms (-8.5%)** |

## Tradeoffs and pitfalls

- **Keep row-major `sc_off` for `M <= 4` GEMV:** Narrow GEMVs iterate across groups within a single row per warp, where `[N, n_groups]` is already coalesced. Storing both layouts costs only `~105 MB/GPU` (`1.5%` of weight memory).
- **Guard short-K edge cases (`n_groups == 1`):** Pre-filling stages `0` and `1` must guard `g + 1 < n_groups` and `g + 2 < n_groups` so short projections never read out of bounds.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [lxe/mgx](<https://github.com/lxe/mgx>)

## Related techniques

- [8-warp BM=64 BN=64 cp.async INT8 prefill GEMM (and negative result on ksplit8 M=16 verify)](<./bm64-bn64-cp-async-int8-prefill-vs-ksplit8-verify.md>)
- [Meta QAD FRAC_Q4_G256 W4A8 unpack with precomputed group-256 activation sums](<../quant-weights/qad-fractional-q4-g256-w4a8-unpack.md>)
- [cp.async double-buffered weight staging to raise bytes in flight (Little's law)](<./cp-async-weight-staging-bytes-in-flight.md>)
- [INT8 mma.sync tensor-core kernels for 2-8 token verify/short batches](<./int8-mma-small-batch-verify-gemm.md>)

<!-- END GENERATED REFERENCES -->
