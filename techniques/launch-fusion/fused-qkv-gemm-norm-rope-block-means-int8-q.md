---
id: fused-qkv-gemm-norm-rope-block-means-int8-q
name: Single-pass 64x128 QKV INT8 GEMM fusing Q/K RMSNorm, RoPE, Sol block means, INT8 Q quantization, and V min/max
category: launch-fusion
secondary_categories:
  - gemm-gemv
  - attention-kernels
summary: "Matching the QKV INT8 GEMM tile shape (M=64, N=128) directly to block-sparse attention geometry (64-token Sol block x 128-dim head) lets a single Metal 4.1 threadgroup-scope GEMM epilogue fuse Q/K RMSNorm, 3D RoPE, per-block mean summaries for sparse routing, per-token INT8 Q quantization, and V block min/max statistics—replacing four separate passes and cutting MiniMax H3 31B steady step time on Apple M5 Ultra from 5.77 to 5.53 s (-0.24 s/step) with 55.35 dB PSNR."
hardware:
  - Apple M5 Ultra
hardware_features:
  - Apple10 Neural Accelerators (NAX)
  - Metal 4.1 matmul2d int8xint8->int32
  - threadgroup memory epilogue reduction
model_features:
  - 128-dim attention heads with Q/K RMSNorm and 3D RoPE
  - 64-token block-sparse attention (Sol / Spark)
  - quantized QK^T and uint8 P*V attention inputs
models:
  - MiniMax-H3-31B
  - HyperFlow-H3-Flash-14B
bottleneck: memory bandwidth
projects:
  - project: h3rs
    status: default
    date: 2026-12-15
    result: "Apple M5 Ultra (0.6 MP 896x672, 124f, 22,177 tokens): replacing 128x64 QKV GEMM + qkv_norm_rope + bmean_kernel + Q half of quant_qk_pt + V min/max scan with a single 64x128 TG-scope int8 GEMM epilogue cut MiniMax H3 31B steady step 5.77 -> 5.53 s (-0.24 s/step), profiled 6.05 -> 5.81 s, peak memory 53.1 -> 52.4 GB, 55.35 dB PSNR vs unfused; split low-rank variant (qkv_split_norm_rope_pre) extended the same single-pass QkvPre emission to HyperFlow H3 Flash 14B"
lineage:
  origin: "Engineered in h3rs for Apple M5 Ultra Metal 4.1 block-sparse video/audio DiT attention, extending fused QKV+RoPE GEMM epilogue patterns (as in antirez/h3.c) to also emit sparse-routing block means, INT8 Q scales, and V min/max bounds."
  credit:
    - antirez (h3.c fused QKV+RoPE Metal M5 pattern)
    - h3rs contributors
  source_urls:
    - https://github.com/antirez/h3.c
    - https://github.com/ml-explore/mlx
  confidence: high
related:
  - metal4-nax-int8-convrot-dit-gemm-and-lowrank-h64
  - metal4-nax-mean-centered-uint8-pv8u-sparse-attention
  - fused-streaming-sol-route-tail-and-linear-long-seq-sparse-scaling
  - producer-epilogue-activation-quant
---

## What it does

Collapses the entire pre-attention pipeline—`QKV` INT8 GEMM, Q/K RMSNorm, RoPE, 64-token block-mean pooling (`bmean` for sparse routing), per-token INT8 `Q` quantization, and `V` block min/max extraction (for `uint8` `P·V` attention)—into **one** `64x128` threadgroup-scope Metal 4.1 GEMM dispatch (`tg_qkv_dit`), saving 4+ full `[S, H*D]` activation round-trips per DiT layer (`-0.24 s/step` on 50-layer 31B H3 at 0.6 MP).

## How it works

1. **Align GEMM output tile geometry to attention & sparse-block geometry:**
   - Standard DiT INT8 GEMMs use `M=128, N=64` tiles. Flipping the QKV GEMM to **`M = 64, N = 128`** makes every `N`-tile equal **exactly one complete `head_dim = 128` head** and every `M`-tile equal **exactly one complete `BLOCK_SIZE = 64` sparse-attention block**.
   - Because the entire `(64 tokens, 128 dims)` tile for one `(block, head)` is live in registers/threadgroup memory inside the same threadgroup, every downstream per-head and per-block reduction becomes a local epilogue with zero cross-threadgroup atomics or extra DRAM passes.
2. **Role-specialized epilogues by N-tile band (`Q`, `K`, `V`):**
   - **Q tiles:** Apply per-head RMSNorm across `D=128`, apply RoPE, compute the 64-token block mean (`q_bmean`) for block-sparse routing, and quantize each token's 128-dim Q row to per-token `int8` + scale (`qi`, `qs`) directly before storing.
   - **K tiles:** Apply per-head RMSNorm + RoPE, compute the 64-token block mean (`k_bmean`), and write normalized `K` (subsequently smoothed and quantized alongside `V` in a single fused `quant_kv_pt_u8` pass).
   - **V tiles:** Compute the 64-token block mean (`v_bmean` for Sol pooled tail) and block-wise `vmin` / `vmax` statistics needed to quantize `V` into mean-centered `uint8` (`PV8U`) without re-scanning `V`.
3. **Split low-rank variant (`qkv_split_norm_rope_pre`):**
   - On pruned low-rank blocks (e.g., HyperFlow H3 Flash's 19 low-rank layers where `q_proj`, `k_proj`, `v_proj` are separate projections), a single fused post-GEMM pass (`qkv_split_norm_rope_pre`) emits the exact same `QkvPre` bundle (`q_bmean`, `k_bmean`, `v_bmean`, `qi`, `qs`, `vmin`, `vmax`) in one launch so the downstream sparse attention kernels stay identical.

## Why it fits the hardware and the model

In a 50-layer DiT with `S = 22K..134K` tokens and `H*D = 7168`, every unfused elementwise or reduction pass over `Q`, `K`, or `V` reads and writes hundreds of megabytes of intermediate BF16 tensors per layer. Even though the `128x64` GEMM tile is marginally higher in raw isolated TOPS than `64x128`, the `64x128` tile's exact match to `(64-token sparse block, 128-dim head)` eliminates four separate memory-bound kernels and shrinks peak activation memory (`53.1 -> 52.4 GB`), yielding a net `-0.24 s/step` speedup.

## Results

Measured on Apple M5 Ultra (80-core GPU, Metal 4.1) in `h3rs` on MiniMax H3 31B (50 layers, 0.6 MP `896x672`, 124 frames, 22,177 tokens):

| Configuration | Steady step | Profiled step | Peak RAM | Quality vs unfused |
|---|---:|---:|---:|---|
| Unfused (`128x64` QKV + `qkv_norm_rope` + `bmean` + `quant_qk_pt`) | 5.77 s | 6.05 s | 53.1 GB | Reference |
| **Fused `64x128` `tg_qkv_dit` epilogue** | **5.53 s (-0.24 s)** | **5.81 s (-0.24 s)** | **52.4 GB (-0.7 GB)** | **55.35 dB PSNR** |

Paired with `quant_kv_pt_u8` (fusing `quant_k_pt` + `quant_v_u8`), KV quantization time dropped further (`0.078 -> 0.063 s/step`), and `qkv_split_norm_rope_pre` combined with absorbed-H64 low-rank GEMMs cut HyperFlow H3 Flash 14B from `4.63 -> 4.10 s/step`.

## Tradeoffs and pitfalls

- **Requires `head_dim` and sparse `BLOCK_SIZE` to match a valid NAX tile:** `M=64, N=128` works cleanly because `BLOCK_SIZE = 64` and `head_dim = 128` are both native NAX tile extents. Different block sizes or head dimensions require adjusting the GEMM tile or splitting into a post-GEMM pass (`qkv_split_norm_rope_pre`).
- **K smoothing cannot fuse cleanly before global mean reduction:** Sage-style per-channel K smoothing subtracts the sequence-wide channel mean of `K` across all tokens, so `K` quantization still runs after all `M`-tiles finish writing `K` (fused together with `V` quantization in `quant_kv_pt_u8`), whereas `Q` quantization and `V` block min/max are purely local to the `(64, 128)` tile and fuse with zero extra synchronization.
- **Dead dynamic-extent branches bloat register pressure:** Removing unused dynamic-extent branches from the fused `GEMM_TG_BODY` template was necessary to keep epilogue occupancy high.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [antirez/h3.c](<https://github.com/antirez/h3.c>)
- [ml-explore/mlx](<https://github.com/ml-explore/mlx>)

## Related techniques

- [Apple10 NAX INT8xINT8->INT32 DiT GEMMs with fused ConvRot-256, coalesced gated-residual epilogues, and absorbed-H64 low-rank quantization](<../gemm-gemv/metal4-nax-int8-convrot-dit-gemm-and-lowrank-h64.md>)
- [Mean-centered uint8xuint8 P*V (PV8U) block-sparse NAX attention with exact row-sum cancellation](<../attention-kernels/metal4-nax-mean-centered-uint8-pv8u-sparse-attention.md>)
- [Fused streaming block-sparse Sol routing + pooled tail kernel and O(S) long-sequence diffusion attention scaling](<../attention-kernels/fused-streaming-sol-route-tail-and-linear-long-seq-sparse-scaling.md>)
- [Producer kernels emit the next GEMV's quantized activations](<./producer-epilogue-activation-quant.md>)

<!-- END GENERATED REFERENCES -->
