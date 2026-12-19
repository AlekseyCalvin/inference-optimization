---
id: bm64-bn64-cp-async-int8-prefill-vs-ksplit8-verify
name: 8-warp BM=64 BN=64 cp.async INT8 prefill GEMM (and negative result on ksplit8 M=16 verify)
category: gemm-gemv
secondary_categories:
  - prefill-batching
  - low-level-gpu
summary: "Widening an SM86 INT8 W4A8 prefill GEMM from BM=32 to an 8-warp BM=64, BN=64, BK=256 2-stage W + 1-stage A cp.async kernel (36 KB smem) cut M=512 prefill GEMMs by 58.4 ms (184.3 -> 125.8 ms, 1.46x faster) with 0.0003 logit parity; by contrast, a ksplit8 M=16 verify GEMM that read activations directly from L2 without smem A reuse or cp.async regressed M=16 GEMMs from 13.0 to 14.7 ms and DFlash-2 draft from 4.00 to 4.65 ms and was reverted."
hardware:
  - NVIDIA GeForce RTX 3090 (sm_86)
hardware_features:
  - INT8 mma.sync.m16n8k32
  - cp.async 2-stage double buffering for W + 1-stage A in 36 KB shared memory
  - 8-warp 2x4 warp-tile decomposition
model_features:
  - W4A8 FRAC_Q4_G256 group-256 dense projections (H=5120, I=8192/GPU)
  - prefill M>=64 vs verify M=16
models:
  - Muse-Glimmer-1.5-30B
bottleneck: compute
projects:
  - project: mgx
    status: default
    date: 2026-12-19
    result: "2x NVIDIA GeForce RTX 3090 (230 W cap, Muse-Glimmer-1.5-30B-INT4, M=512 prefill): qkvg 22.69 -> 15.69 ms (-31%), o_proj 10.32 -> 8.15 ms (-21%), mlp_gu 94.91 -> 66.83 ms (-30%), mlp_dn 56.34 -> 35.15 ms (-38%); total prefill GEMMs 184.26 -> 125.82 ms (1.46x faster); pp=512 446 -> 389.9 ms (1,313 tok/s)"
  - project: mgx
    status: reverted
    date: 2026-12-18
    result: "NEGATIVE RESULT (ksplit8 M=16 verify): M=16 target GEMMs regressed 13.0 -> 14.7 ms (+13%) and DFlash-2 draft regressed 4.00 -> 4.65 ms (+16%) vs 2-stage cp.async BN=32/64; reverted."
lineage:
  origin: "Ampere 2-stage cp.async INT8 MMA tiling adapted to FRAC_Q4_G256 W4A8 in mgx; ksplit8 M=16 verify variant benchmarked and reverted."
  credit:
    - mgx contributors
  source_urls:
    - https://github.com/lxe/mgx
  confidence: high
related:
  - qad-fractional-q4-g256-w4a8-unpack
  - int8-mma-small-batch-verify-gemm
  - tensor-core-prefill-dense-projections
  - cp-async-weight-staging-bytes-in-flight
---

## What it does

During `M = 512` prefill, a `BM = 32, BN = 64, BK = 256` INT8 MMA kernel reads every packed 4-bit weight block twice
as often across the M dimension as a `BM = 64` tile. Widening to an 8-warp `BM = 64, BN = 64, BK = 256` 2-stage `W` +
1-stage `A` `cp.async` kernel (`36 KB` shared memory, preserving 2 CTAs/SM occupancy on `sm_86`) cut 52-layer prefill
GEMM time by **58.4 ms (`1.46×` faster)** with `0.0003` logit parity.

Conversely, trying to accelerate `M = 16` verify GEMMs with a warp-split-K kernel (`ksplit8`) that skipped
shared-memory `A` staging and `cp.async` to avoid CTA barriers **regressed** both target verify and DFlash-2 draft
latency.

## How it works

**Shipped prefill kernel (`gemm_fq4_i8_mma_prefill64`, `m >= 64`):**
- Tile shape: `BM = 64, BN = 64, BK = 256` (aligned to 1 full `FRAC_Q4_G256` group per K-step), **8 warps** arranged
  as `2x4` (each warp computes a `32x16` output tile via `2x2` `mma.sync.m16n8k32` per K=32 sub-step).
- Shared memory (`36 KB`, fits 2 resident CTAs/SM on Ampere's 100 KB SMEM):
  - **2-stage `W` ring** (`2 × 64 × 128 B = 16 KB`) loaded via 128-bit `cp.async.cg`, hiding weight HBM latency across
    K=256 groups.
  - **1-stage `A` tile** (`64 × 256 B = 16 KB`) loaded via `cp.async.ca` once per K=256 group and shared across all 4
    N-warps (`4×` activation reuse).
  - Per-group `(scale_g, offset_g)` and precomputed `sum_x_q[g]` folded in registers once per 256-element group.

**Reverted `ksplit8` verify kernel (negative result):**
- Assigned 8 warps across K for `M = 16, BN = 32`, reading `A` directly from L2 per warp without staging `A` in shared
  memory or pipelining weights via `cp.async`, followed by a shared-memory K-reduction.
- Even at `M = 16`, losing `cp.async` latency hiding and multiplying L2 activation reads across warps cost `+1.7 ms`
  across 52 target layers and `+0.65 ms` across 5 DFlash-2 layers compared to 2-stage `cp.async` `BN = 32`/`BN = 64`.

## Why it fits the hardware and the model

At `M = 512` on `sm_86` (230 W cap), `BM = 32` under-reuses packed 4-bit weights (32 tokens per weight load), leaving
large projections like `mlp_gu` (`[512, 5120] × [8192, 5120]`) partially bandwidth-bound. Doubling to `BM = 64` halves
weight HBM reads while keeping shared memory at 36 KB (below the 48 KB/CTA occupancy cliff). At `M = 16`, weights are
read once per CTA anyway, so 2-stage `cp.async` weight pipelining + shared `A` reuse wins cleanly over unpipelined
warp-split-K.

## Results

Measured on 2× NVIDIA GeForce RTX 3090 (230 W cap, `Muse-Glimmer-1.5-30B-INT4`) in `mgx`:

| Workload (`M=512` prefill, 52 layers) | `BM=32, BN=64` | `BM=64, BN=64` (`prefill64`) | Delta |
|---|---:|---:|---:|
| `qkvg` | 22.69 ms | **15.69 ms** | **-30.9%** |
| `o_proj` | 10.32 ms | **8.15 ms** | **-21.0%** |
| `mlp_gu` | 94.91 ms | **66.83 ms** | **-29.6%** |
| `mlp_dn` | 56.34 ms | **35.15 ms** | **-37.6%** |
| **Total Prefill GEMMs** | **184.26 ms** | **125.82 ms** | **-58.44 ms (1.46×)** |

Negative result (`ksplit8` at `M = 16`, reverted):
- Target 52-layer `M = 16` GEMMs: `13.0 ms -> 14.7 ms` (`+13.1%` slower).
- DFlash-2 5-layer draft: `4.00 ms -> 4.65 ms` (`+16.3%` slower).

## Tradeoffs and pitfalls

- **Keep shared memory `<= 48 KB` on `sm_86`:** Double-buffering `W` (16 KB) while single-buffering `A` (16 KB) stays
  at 36 KB, avoiding the single-CTA occupancy drop while still hiding HBM weight latency.
- **Keep `cp.async` at `M = 16`:** Even in the weight-bound verify regime, 2-stage `cp.async` pipelining beats
  synchronous warp-split-K on Ampere.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [lxe/mgx](<https://github.com/lxe/mgx>)

## Related techniques

- [Meta QAD FRAC_Q4_G256 W4A8 unpack with precomputed group-256 activation sums](<../quant-weights/qad-fractional-q4-g256-w4a8-unpack.md>)
- [INT8 mma.sync tensor-core kernels for 2-8 token verify/short batches](<./int8-mma-small-batch-verify-gemm.md>)
- [Tensor-core GEMMs (INT8 or bf16) for prefill dense projections](<./tensor-core-prefill-dense-projections.md>)
- [cp.async double-buffered weight staging to raise bytes in flight (Little's law)](<./cp-async-weight-staging-bytes-in-flight.md>)

<!-- END GENERATED REFERENCES -->
