---
id: apple10-nax-lane-quad-weight-repack-fp16-pipe-register-gemm
name: Apple10 MatmulLaneQuads load-time weight repack + FP16-pipe zero-SMEM register-direct NAX GEMM
category: gemm-gemv
secondary_categories:
  - quant-weights
  - low-level-gpu
summary: "Repacking 4-bit FRAC_Q4_G256 weights on GPU at load time into Apple10/M5 MatmulLaneQuads-native [N/32, n_groups, 8, 32] uint4 layout (0 B extra weight RAM, dropping 420 MB of duplicate sc_off metadata) and dequantizing nibbles directly into a half register cooperative_tensor via the FP16-pipe bit-trick (as_type<half>(0x6400 | q) - 1024.0h) * scale + offset multiplied against a device bfloat activation tensor via bfloat x half matmul2d eliminates all threadgroup memory, all K-loop barriers, and the extra grp[] accumulator array. Combined with M-regime K-split sizing (8-SG 16x32x32 for M=5..16, 4-SG 32x32x32 for M=17..32, 2-SG 32x32x32 for M>=33, 6-SG lm_head), this pushed Apple M5 Ultra M=16 verify to 19.11 ms/step (~960 GB/s DRAM roofline — faster than M=1 decode at 19.38 ms and +17.6% faster than 2x RTX 3090), M=32 to 31.87 ms, M=64 to 54.26 ms, pp=2048 to 1,891 tok/s, and tightened golden logit diff to 0.0898."
hardware:
  - Apple M5 Ultra
hardware_features:
  - Apple10 Neural Accelerators (NAX)
  - MatmulLaneQuads register layout
  - Metal 4.1 matmul2d execution_simdgroup device x register cooperative_tensor
  - FP16-pipe IEEE-754 0x6400 bit-insertion dequant
model_features:
  - FRAC_Q4_G256 asymmetric 4-bit group-256 weights (H=6656, I=19968, V=202048)
  - M=1..64 decode, speculative verify, and prefill regimes
models:
  - Muse-Glimmer-1.5-30B
bottleneck: memory_bandwidth
projects:
  - project: mgx
    status: default
    date: 2026-12-19
    result: "Apple M5 Ultra (80-core GPU, 512 GiB unified memory, Metal 4.1, Muse-Glimmer-1.5-30B-INT4, 52L): M=16 GEMMs 21.77 -> 15.85 ms (total verify 25.81 -> 19.11 ms, faster than M=1's 19.38 ms, ~960 GB/s); M=1 lm_head 1.517 -> 0.745 ms (2.04x); M=32 verify 43.25 -> 31.87 ms; M=64 verify 81.21 -> 54.26 ms; pp=512 350.6 -> 273.3 ms (1,873 tok/s); pp=2048 1,082.8 ms (1,891 tok/s); weights -420 MB to 13.67 GB; golden logit diff 0.1047 -> 0.0898."
  - project: mgx
    status: reverted
    date: 2026-12-19
    result: "NEGATIVE RESULTS: (1) BF16 0x4300|nib + grp[] accumulator regressed M=16 (21.24 vs 19.11 ms) and M=32 (~42 vs 31.87 ms) due to +16..32 regs/thread pressure; (2) NSG=6 regressed M=16 GEMMs (22.56 vs 19.11 ms, kept only for lm_head where n_groups=18 divides by 6); (3) 48x32x32 (394 ms), 64x128 SMEM (310 ms), and 1-SG/4-SG L1W (305-309 ms) all lost to 2-SG 32x32x32 (273.3 ms pp=512); (4) LM_HEAD_CTAS=160 regressed M=1 lm_head (0.918 vs 0.745 ms) and DFlash-2 (3.60 vs 3.34 ms)."
lineage:
  origin: "Apple10 MatmulLaneQuads coordinate mapping and register-direct matmul2d<execution_simdgroup> pattern informed by ml-explore/mlx and ggml-org/llama.cpp Metal 4 NAX kernels; in-place FRAC_Q4_G256 qw_nax GPU repack, FP16-pipe 0x6400|q - 1024.0h bfloat x half NAX eliminating grp[] and sc_off, and M-regime 8/4/2-SG K-split dispatch implemented in mgx."
  credit:
    - ml-explore/mlx contributors
    - ggml-org/llama.cpp contributors
    - mgx contributors
  source_urls:
    - https://github.com/lxe/mgx
    - https://github.com/ml-explore/mlx
    - https://github.com/ggml-org/llama.cpp
  confidence: high
related:
  - metal4-nax-cooperative-matmul2d-prefill
  - qad-fractional-q4-g256-w4a8-unpack
  - magic-number-byte-perm-dequant
  - decode-gemv-split-k-sizing
  - group-major-scale-cp-async-3stage-verify-gemm
---

## What it does

Replaces threadgroup-memory-staged Metal 4.1 NAX GEMMs with **zero-SMEM, zero-barrier register-direct `matmul2d<execution_simdgroup>`** driven by load-time `MatmulLaneQuads`-repacked 4-bit weights (`qw_nax`) and Apple10's 2x-throughput FP16 dequant pipe (`bfloat x half` NAX). On an 80-core Apple M5 Ultra running 52-layer `Muse-Glimmer-1.5-30B-INT4`, `M = 16` verify GEMMs drop from `21.77 -> 15.85 ms` (**~960 GB/s**, matching the 1,027 GB/s hardware DRAM ceiling) so **16-token speculative verify (`19.11 ms`) runs faster than single-token `M = 1` decode (`19.38 ms`)** and `+17.6%` faster than dual RTX 3090 CUDA (`22.48 ms`).

## How it works

1. **In-place load-time GPU repack into `MatmulLaneQuads` (`qw_nax`):**
   - Apple10's per-simdgroup `matmul2d` maps lane `l in 0..31` to tile coordinates:
     `x = ((l >> 3) & 1) * 8 + (l & 1) * 4`, `y = ((l >> 4) & 1) * 4 + ((l >> 1) & 3)`.
   - A load-time GPU kernel repacks row-major `qw[N, K/8]` in place into `qw_nax[N/32, n_groups, 8_subtiles, 32_lanes]` of `uint4` (zero extra weight bytes; the row-major `sc_off` mirror is discarded after packing, saving `420 MB` on a 30B model).
   - Inside the inner loop, every lane executes **1 single 512B-coalesced `uint4` load** per 32-K step — giving both register-direct NAX GEMMs and `M = 1..4` 8-SG GEMVs full-cacheline coalescing (`M = 1 lm_head` cut `2.04x`: `1.517 -> 0.745 ms` at `LM_HEAD_CTAS = 320`).
2. **FP16-pipe zero-SMEM register-direct dequant (`bfloat x half` NAX):**
   - Instead of unpacking nibbles into `bfloat` via `0x4300 | nib` and maintaining a separate `grp[]` accumulator array per group (which doubles register pressure and adds per-group rescale overhead), unpack directly on Apple10's 2x-throughput FP16 pipe:
     `half4 w = fma(as_type<half4>(ushort4(0x6400) | nibs) - half4(1024.0h), half4(scale), half4(offset));`
   - Store the resulting 32 `half` weights directly into the `right` `cooperative_tensor` of `matmul2d<matmul2d_descriptor(BM, 32, 32, ...), execution_simdgroup>`, passing the `device bfloat` activation tensor directly as `left` (zero threadgroup staging for `A` or `B`, zero barriers in the K-loop).
   - Because FP16 has a 10-bit mantissa vs BF16's 7-bit mantissa, `bfloat x half` NAX also tightens golden logit parity (`0.1047 -> 0.0898`, exact Top-1 match).
3. **M-regime K-split sizing (`8 / 4 / 2` simdgroups):**
   - **`M = 5..16` (Verify):** `8-SG 16x32x32` (`16 KB` epilogue fold only) saturates DRAM bandwidth at `15.85 ms` total GEMMs (`qkvg=2.14, o_proj=1.16, mlp_gu=7.93, mlp_dn=4.61`).
   - **`M = 17..32` (Wide BurstEdit):** `4-SG 32x32x32` (`8 KB` fold) + single-pass `32x32x32` `lm_head` (reads 580 MB weights once in `1.531 ms`) -> `31.87 ms/step` total.
   - **`M >= 33` (`M = 64` & Prefill):** `2-SG 32x32x32` (`4 KB` fold; evenly divides `n_groups` of `18, 16, 48`) -> `54.26 ms` at `M = 64`, `273.3 ms` (`1,873 tok/s`) at `pp = 512`, `1,082.8 ms` (`1,891 tok/s`) at `pp = 2048`.
   - **`lm_head` (`M = 5..16`):** `6-SG 16x32x32` (`18 / 6 = 3` groups/SG exact, zero tail waste) -> `0.825 ms` at `M = 16`.

## Results

52-layer `Muse-Glimmer-1.5-30B-INT4` on Apple M5 Ultra (80-core GPU, 512 GiB unified memory, Metal 4.1) in `mgx`:

| Regime | SMEM-staged NAX | `qw_nax` + FP16-pipe register NAX | Speedup |
|---|---:|---:|---:|
| `M=1` Decode (`lm_head`) | 23.09 ms (`1.517 ms`) | **19.38 ms (`0.745 ms`)** | **1.19x** (`2.04x` head) |
| `M=16` Verify (GEMMs) | 25.81 ms (`21.77 ms`) | **19.11 ms (`15.85 ms`)** | **1.35x** (`1.37x` GEMMs) |
| `M=32` BurstEdit Verify | 43.25 ms | **31.87 ms** | **1.36x** |
| `M=64` Verify | 81.21 ms | **54.26 ms** | **1.50x** |
| Prefill `pp=512` / `pp=2048` | 350.6 ms (1,460 tok/s) / — | **273.3 ms (1,873 tok/s)** / **1,082.8 ms (1,891 tok/s)** | **1.28x** |
| Resident Target Weights | 14.09 GB | **13.67 GB** (`-420 MB`) | 0 B weight overhead |

## Tradeoffs and pitfalls

- **Avoid `0x4300 | nib` + `grp[]` accumulators at `M = 16/32`:** Keeping a separate `grp[]` accumulator adds 16–32 registers/thread and throttles occupancy (`21.24 ms` vs `19.11 ms` at `M = 16`; `~42 ms` vs `31.87 ms` at `M = 32`). Folding `scale` and `offset` inline via FP16 `fma` into `half` eliminates `grp[]` completely.
- **Do not over-tile prefill on M5 Ultra:** `48x32x32` (`394 ms`), `64x128` SMEM-staged (`310 ms`), and `1-SG`/`4-SG` L1W variants (`305–309 ms`) all underperformed `2-SG` K-split `32x32x32` (`273.3 ms`) because `2-SG` fits the register budget and divides `n_groups = {18, 16, 48}` without tail imbalance.
- **`LM_HEAD_CTAS = 320` beats `160`:** Dropping to `160` CTAs regressed `M = 1 lm_head` from `0.745 -> 0.918 ms` and DFlash-2 draft from `3.34 -> 3.60 ms` due to wave under-occupancy on an 80-core GPU.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [lxe/mgx](<https://github.com/lxe/mgx>)
- [ml-explore/mlx](<https://github.com/ml-explore/mlx>)
- [ggml-org/llama.cpp](<https://github.com/ggml-org/llama.cpp>)

## Related techniques

- [Metal 4.1 NAX matmul2d cooperative-tensor prefill GEMMs, grouped MoE, and CSA2 attention on Apple M5 Ultra](<./metal4-nax-cooperative-matmul2d-prefill.md>)
- [Meta QAD FRAC_Q4_G256 W4A8 unpack with precomputed group-256 activation sums](<../quant-weights/qad-fractional-q4-g256-w4a8-unpack.md>)
- [Magic-number / byte-permute low-bit dequant to float](<../quant-weights/magic-number-byte-perm-dequant.md>)
- [Split-K factor sizing for decode GEMVs (per architecture, per launch wave count)](<./decode-gemv-split-k-sizing.md>)
- [Coalesced group-major scale cp.async + 3-stage single-barrier M=16 W4A8 verify GEMM](<./group-major-scale-cp-async-3stage-verify-gemm.md>)

<!-- END GENERATED REFERENCES -->
