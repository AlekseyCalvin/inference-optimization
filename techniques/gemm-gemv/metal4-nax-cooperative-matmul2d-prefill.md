---
id: metal4-nax-cooperative-matmul2d-prefill
name: "Metal 4.1 NAX matmul2d cooperative-tensor prefill GEMMs, grouped MoE, and CSA2 attention on Apple M5 Ultra"
category: gemm-gemv
secondary_categories:
  - attention-kernels
  - moe
  - low-level-gpu
summary: "Use Metal 4.1 matmul2d<matmul2d_descriptor, execution_simdgroups<4>> cooperative tensors over threadgroup tensor_inline staging to drive Apple M5 GPU-core Neural Accelerators (NAX) across FP8/QH4 dense prefill, MXFP4/QH2/QH3 indirect grouped MoE (concurrent BM=32 + BM=16), 1-pass 64-head CSA2 attention, and sparse Lightning Indexer scoring, sustaining 3,313 tok/s 4K lossless prefill and 3,140 tok/s 2K --turbo prefill on M5 Ultra."
hardware:
  - "Apple M5 Ultra (80-core GPU"
  - 512 GiB unified memory
  - "Metal 4.1)"
hardware_features:
  - "Apple M5 Neural Accelerators (NAX)"
  - Metal 4.1 matmul2d cooperative tensors
  - tensor_inline threadgroup staging
  - indirect dispatch buffers
model_features:
  - FP8/QH4 dense projections
  - MoE 384 routed experts top-6
  - CSA2 64-head sparse attention with inverse RoPE
  - 32-head Lightning Indexer
models:
  - DeepSeek-V4.1-Flash-1214
bottleneck: compute
projects:
  - project: dsx-metal
    status: default
    date: 2026-12-14
    result: "Apple M5 Ultra, 40L DeepSeek-V4.1-Flash-1214: 4K cold prefill (3,930 tok, CED=true) 3,313.3 tok/s (1,186.1 ms) lossless; 2K cold prefill (1,980 tok) 2,821.6 tok/s lossless and 3,108-3,140 tok/s --turbo (QH4 + QH25)"
lineage:
  origin: "Uses Apple's Metal 4.1 TensorOps / matmul2d Neural Accelerator API introduced for M5 GPUs; the full FP8/QH4/MXFP4/QH2/QH3 dequant-into-threadgroup-bfloat NAX kernel suite, concurrent BM=32+16 indirect grouped MoE, and 64-head NAX CSA2 attention are original to dsx-metal."
  credit:
    - "Apple (Metal 4.1 TensorOps / NAX)"
    - dsx-metal contributors
  source_urls: []
  confidence: high
related:
  - on-gpu-hadamard-lloyd-max-load-quant
  - single-cacheline-half2-pair-lut-metal
  - tensor-core-prefill-dense-projections
  - sparse-indexer-tensor-core-scoring
---

## What it does

Drives the dedicated Neural Accelerators (NAX) built into each of the 80 GPU cores on Apple M5 Ultra via Metal 4.1's `matmul2d` cooperative-tensor API across every compute-bound prefill operator (`M >= 13`): FP8 and `QH4` dense linear projections, `MXFP4` / `QH2` / `QH3` grouped MoE experts, 64-head CSA2 attention (`QK^T` and `PV` with inline inverse RoPE), and 32-head Lightning Indexer scoring.

## How it works

All NAX kernels share a 4-simdgroup (`TG = 128`) cooperative-tensor pattern:

1. **Threadgroup staging as `bfloat`:** Dequantize compressed weights (`FP8`, `QH4`, `MXFP4`, `QH2`, or `QH3`) directly into threadgroup `bfloat` tiles (`Bs`) alongside `uint4`-vectorized `bfloat` activation loads (`As`) over `BK = 32` slices, aliasing `Cs` with `As + Bs` where scratch allows (`8–16 KB` threadgroup memory).
2. **Cooperative `matmul2d`:** Instantiate `matmul2d<matmul2d_descriptor(BM, BN, BK, false, true, false, multiply_accumulate), execution_simdgroups<4>>`, bind `tensor<threadgroup bfloat, extents<int32_t, BK, BM>, tensor_inline>`, and accumulate into FP32 cooperative tensors (`c_acc`).
3. **Tile shapes & fused epilogues:**
   - Dense prefill (`FP8` and `QH4`): `64x128` (`BM=64, BN=128, BK=32`), `64x64` for narrower outputs, grouped `wo_a` (`G=8, R=1024, D=4096`), and register-fused `shared_w13` SwiGLU.
   - Indirect grouped MoE (`MXFP4`, `QH2`, `QH3`): `moe_build_buckets_and_tiles` sorts `(token, expert)` pairs on GPU and emits two indirect tile queues (`tiles32` with `BM=32` for busy experts, `tiles16` with `BM=16` for smaller buckets) dispatched concurrently back-to-back into `w13` (`BN=64`, register-fused SwiGLU from dual `c_g`/`c_u` cooperative tensors) and `w2` (`BN=64`).
   - 64-head CSA2 attention: 1-pass `csa2_qk_64x64_nax` (`BM=64` heads x `BN=64` keys) -> `csa2_softmax_64` -> `csa2_pv_64x64_nax` with inline inverse RoPE.
   - Lightning Indexer: `indexer_scores_nax_decode` / `_prefill` (`BM=32` heads x `BN=64` compressed keys x `BK=32`).

## Why it fits the hardware and the model

Without NAX, M5 Ultra's standard FP32/FP16 ALU pipelines bottleneck long-context prefill on 40-layer `DeepSeek-V4.1-Flash-1214` (`D = 5,120`, 64-head `D_h = 512` CSA2, 384-expert MoE). Dequantizing `FP8`/`QH4`/`MXFP4`/`QH2`/`QH3` into `bfloat` threadgroup tiles feeds the M5 Neural Accelerators directly without maintaining a separate BF16 copy of weights in unified memory, delivering 3,100–3,313 tok/s prefill on a single desktop machine.

## Results

40-layer `DeepSeek-V4.1-Flash-1214` on Apple M5 Ultra (80-core GPU, 512 GiB):

| Workload | Mode | Prefill Throughput | Latency |
|---|---|---:|---:|
| 4K cold prefill (`3,930 tok`, CED=true) | Lossless (FP8/MXFP4/BF16) | **3,313.3 tok/s** | 1,186.1 ms |
| 2K cold prefill (`1,980 tok`, CED=true) | Lossless | 2,821.6 tok/s | 701.7 ms |
| 2K cold prefill (`1,980 tok`, CED=true) | `--turbo` (`QH4 + QH25`) | **3,108.0–3,139.6 tok/s** | 630.6 ms |

## Tradeoffs and pitfalls

- **Indirect dispatch `BN` tile-size mismatch:** `moe_build_buckets_and_tiles` writes indirect dispatch X-dimensions assuming `BN = 64` for `ind_w13`. An initial `qh2_grouped_w13_nax_impl` used `BN = 32`, silently computing only half of the 2,304 hidden channels during `M >= 13` prefill (`M=1x16 = 47636` vs `M=16x1 = 73044` on the 3-layer invariance check). Upgrading `qh2_grouped_w13_nax_impl` to `BN = 64` with register-fused SwiGLU restored exact 3-way invariance (`M=1x16 = M=4x4 = M=16x1 = 47636`). Always verify `M=1x16 == M=4x4 == M=16x1` after adding any new NAX prefill kernel.
- **M <= 12 stays on GEMV / dedup:** For single-token decode and `M = 2..12` speculative verification, 4-simdgroup (`TG = 128`) weight-streaming GEMVs and deduplicated MoE kernels outperform NAX tiling because the problem is strictly DRAM-bandwidth-bound.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [On-GPU load-time Hadamard-32 Lloyd-Max quantization with asymmetric MoE w13/w2 precision (QH4 / QH25)](<../quant-weights/on-gpu-hadamard-lloyd-max-load-quant.md>)
- [Single-cacheline constant half2 pair LUT + FP16 dot / FP32 block accumulate on Apple Silicon Metal](<../quant-weights/single-cacheline-half2-pair-lut-metal.md>)
- [Tensor-core GEMMs (INT8 or bf16) for prefill dense projections](<./tensor-core-prefill-dense-projections.md>)
- [Sparse-attention indexer scoring on tensor cores](<../attention-kernels/sparse-indexer-tensor-core-scoring.md>)

<!-- END GENERATED REFERENCES -->
