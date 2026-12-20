---
id: metal4-nax-single-cb-bf16-vit-vision-encoder
name: Single-CB Metal 4.1 NAX 50-layer BF16 ViT vision encoder with 128x128 dynamic_extent GEMMs and single-call head_dim=96 FlashAttention
category: model-specific
secondary_categories:
  - gemm-gemv
  - attention-kernels
  - launch-fusion
summary: "Dispatching a 50-layer lossless BF16 ViT-G/14 vision tower (D=1536, 16 heads, head_dim=96, I=8960; 37 ragged-window + 13 full-attention layers) in ONE Metal 4.1 command buffer on Apple M5 Ultra combines algebraic temporal_patch_size=2 patch folding, 128x128 8-SG dynamic_extent SLC-swizzled BF16 NAX GEMMs with register-direct fused bias/residual/single-SFU exp2 exact GELU epilogues (121.5 TFLOPS on fc2, ~91.5% of silicon peak), single-call 64x64x96 8-SG zero-SMEM-KV NAX bidirectional FlashAttention, vectorized bfloat4 16-head-shared 2D axial RoPE (998 GB/s), and fused reverse-permute + ln_post + channel-major 2x2 pixel_shuffle — encoding 504x560 (1,440 patches -> 360 tok) in 66.23 ms (cos_sim=0.999766 vs PyTorch BF16) and 1280x800 (5,040 patches -> 1,260 tok) in 223.40 ms."
hardware:
  - Apple M5 Ultra
hardware_features:
  - Apple10 Neural Accelerators (NAX)
  - Metal 4.1 matmul2d dynamic_extent device x device GEMMs
  - Native K=96 / N=96 cooperative matmul2d
  - 2D SLC tile swizzling
  - MTLMathModeFast exp2 pipeline
model_features:
  - 50-layer ViT-G/14 (D=1536, H=16, D_h=96, I=8960)
  - temporal_patch_size=2 patch embedder
  - Hybrid 32x32 window attention (37L) + full attention (13L)
  - 2D axial RoPE + channel-major 2x2 pixel_shuffle + double-GELU adapter
models:
  - Muse-Glimmer-1.5-30B
bottleneck: compute
projects:
  - project: mgx
    status: default
    date: 2026-12-20
    result: "Apple M5 Ultra (80-core GPU, Metal 4.1, 50L BF16 ViT-G/14, 3.84 GB unified memory): 504x560 (1,440 patches -> 360 tok) 72.84 -> 66.23 ms GPU (cos_sim=0.999766, max_diff=0.0547 vs PyTorch BF16); 1280x800 (5,040 patches -> 1,260 tok) 262.46 -> 223.40 ms GPU (+17.5%); fc2 sustains 121.5 TFLOPS (~91.5% peak silicon), fc1+exact-GELU 108.7 TFLOPS, vectorized bfloat4 2D axial RoPE 998 GB/s; 2nd-turn multimodal KV prefix cache hit 1,576/1,601 tokens."
  - project: mgx
    status: reverted
    date: 2026-12-20
    result: "NEGATIVE RESULTS on 1280x800 (5,040 patches): (1) 4-SG 128x128 NAX GEMM spilled registers hard (fc1 63.8 -> 92.1 ms, fc2 57.1 -> 75.6 ms; total 223.4 -> 289.0 ms); (2) 4-SG 64x64x96 FlashAttention regressed full_attn 28.05 -> 29.61 ms and win_attn 16.32 -> 16.97 ms; (3) aliasing probs over scores_s into 16.0 KB required a 3rd barrier/tile and strided tProbs, regressing full_attn 28.05 -> 28.83 ms and win_attn 16.32 -> 16.64 ms."
lineage:
  origin: "Combines Metal 4.1 dynamic_extent NAX GEMMs, native non-power-of-two K=96/N=96 cooperative FlashAttention, algebraic temporal patch folding, and single-CB ViT dispatch engineered for mgx on Apple M5 Ultra."
  credit:
    - mgx contributors
  source_urls:
    - https://github.com/lxe/mgx
  confidence: high
related:
  - metal4-nax-zero-smem-kv-lazy-rescale-flash-attention
  - metal4-msl-cooperative-tensor-compiler-pitfalls
  - native-vision-tower-mrope
  - metal4-nax-cooperative-matmul2d-prefill
---

## What it does

Executes an entire **50-layer lossless BF16 ViT-G/14 vision tower** (`D=1536`, `16` heads, `head_dim=96`, `I=8960`, 37 window + 13 full attention layers, plus adapter, projection, and `perception_emb_norm`) inside **one Metal 4.1 command buffer** on Apple M5 Ultra, sustaining **121.5 TFLOPS** (~91.5% of M5 Ultra's BF16 NAX theoretical peak) and **998 GB/s** DRAM bandwidth on RoPE — encoding a `1280×800` image (`5,040` patches → `1,260` tokens) in **223.40 ms** with `cos_sim = 0.999766` against PyTorch BF16.

## How it works

1. **Why BF16 (not INT4) for ViT on Apple M5 Ultra:**
   - With `M = 1,440..5,040` image patches per forward pass, ViT linear layers have arithmetic intensity `>1,000 FLOP/byte` and are strictly **compute-bound** (reading all `3.84 GB` of BF16 weights at `1,000 GB/s` takes `<4 ms`, whereas compute takes `220 ms`). Keeping weights in lossless BF16 avoids dequantization overhead and preserves exact PyTorch parity.
2. **Algebraic `temporal_patch_size = 2` patch-embedding folding:**
   - Models trained on video + still images duplicate each 588-element still-image patch `[p, p]` into `1176` inputs. Pre-folding `W_img[:, :588] = W[:, :588] + W[:, 588:]` (zero-padded to `K = 608 = 19×32` for NAX) during checkpoint packing halves patch upload size and PatchEmbed FLOPs algebraically with zero approximation error.
3. **`128×128` 8-SG `dynamic_extent` SLC-swizzled BF16 NAX GEMMs with fused register epilogues:**
   - All ViT/adapter/projector output dimensions (`1536, 4608, 8960, 4096, 6656`) are multiples of `128`.
   - Using `matmul2d_descriptor(128, 128, dynamic_extent, false, true, false)` with `execution_simdgroups<8>` (`256` threads/TG) lets Metal 4.1's `air64` backend pipeline the full K-reduction natively without manual `BK=32` loops, while `8 SGs` keeps accumulator register pressure low (64 FP32 regs/thread vs spilling at `4 SGs`).
   - 2D SLC tile swizzling (`GROUP_N = 8`) walks 8 weight tiles across all M-tiles so `B` stays resident in M5 Ultra's SLC.
   - Register-direct epilogues fuse `+bias`, `+bias + residual`, and `+bias + exact GELU` (Abramowitz & Stegun `erf` using single-SFU `fast::exp2(-1.442695f * ax * ax)`), eliminating intermediate activation round-trips.
4. **Single-call `64×64×96` 8-SG zero-SMEM-KV NAX bidirectional FlashAttention:**
   - Metal 4.1 `matmul2d` natively supports `K = 96` and `N = 96` (`3×32`): `matmul2d_descriptor(64, 64, 96, false, true, false)` and `matmul2d_descriptor(64, 96, 64, false, false, false, multiply_accumulate)` eliminate 3×32 manual unrolling and keep `O` in a single FP32 `cooperative_tensor`.
   - Increasing `M_TILE` from `32 → 64` halves K/V device reads and improves both speed (`full_attn: 37.22 → 28.05 ms`, `1.33×`) and accuracy (`cos_sim: 0.999455 → 0.999766`, `max_diff: 0.1016 → 0.0547`).
   - Both ragged `32×32` window attention (`37` layers) and full attention (`13` layers) execute through the same kernel via precomputed `VisAttnTile { q_start, seg_start, seg_end }` descriptors.
5. **Vectorized `bfloat4` support kernels + fused pre/post transforms:**
   - `vis_add_pos_ln_pre_window_perm` fuses 4-tap non-square bilinear `pos_embed`, `ln_pre`, and window permutation.
   - `vis_qkv_rope_transpose` uses `TG = (192, 1, 1)` (6 full SGs, 1 TG/token, `bfloat4`/`float4`) so all 16 heads share the same `cos_sin[192]` row in L1, saturating **998 GB/s** (`4.65 ms` across 50 layers on `5,040` patches).
   - `vis_layernorm_bf16` uses `TG = (128, 1, 1)` (`3 × bfloat4`/thread, 4 SGs).
   - `vis_reverse_ln_post_shuffle` fuses inverse window permutation, `ln_post`, and channel-major `2×2` `pixel_shuffle` (`0.03 ms`).
6. **16-entry image LRU cache + collision-free multimodal KV prefix caching:**
   - Encoded visual embeddings are cached by 64-bit FNV-1a byte hash, and KV prefix keys replace `<|patch|>` positions with `0x8000_0000 | hash31(bytes)` while preventing prefix splits mid-image (`1,576 / 1,601` tokens reused on Turn 2).

## Results

50-layer BF16 ViT-G/14 (`Muse-Glimmer-1.5-30B`) on Apple M5 Ultra (80-core GPU, Metal 4.1):

| Stage / Metric | Baseline (`64×64×32` GEMM, `32×64` 3×32 Attn, scalar LN/RoPE) | **Final (`128×128` 8-SG `dynamic_extent` + `64×64×96` 8-SG Attn + `bfloat4` LN/RoPE)** | Speedup / Notes |
|---|---:|---:|---|
| `504×560` (`1,440` patches → `360` tok) | 72.84 ms (`cos_sim=0.999455`) | **66.23 ms (`cos_sim=0.999766`, `max_diff=0.0547`)** | **1.10×** + 2× tighter error |
| `1280×800` (`5,040` patches → `1,260` tok) | 262.46 ms | **223.40 ms** | **1.175×** (-39.1 ms) |
| `fc2` (50L, `6.936 TFLOP` @ 5,040p) | — | **57.07 ms (`121.5 TFLOPS`)** | ~91.5% M5 Ultra BF16 peak |
| `fc1 + exact GELU` (50L, `6.936 TFLOP` @ 5,040p) | — | **63.80 ms (`108.7 TFLOPS`)** | incl. 2.25B `erf` + 4.51 GB W |
| `full_attn` (13L @ 5,040p) | 37.22 ms | **28.05 ms** | **1.33×** |
| `win_attn` (37L @ 5,040p) | 19.31 ms | **16.32 ms** | **1.18×** |
| `rope` (50L @ 5,040p) | 4.77 ms | **4.65 ms (`998 GB/s`)** | ~97% DRAM peak |

## Tradeoffs and pitfalls

- **WAR race when reusing one `smem[8]` array in LayerNorm:** Writing `smem[sg] = sum; barrier; mean = ...; smem[sg] = var_sum; barrier;` lets fast simdgroups overwrite `smem[sg]` before slower simdgroups finish reading `mean`, silently degrading 50-layer ViT parity from `cos_sim = 0.9995` to `0.8930` while preserving output norms. Always use separate `smem_m` and `smem_v` arrays (plus an end-of-loop barrier inside multi-pass kernels like `vis_reverse_ln_post_shuffle`).
- **Do not drop `128×128` NAX GEMMs or `64×64×96` FlashAttention to `4 SGs`:** At `4 SGs` (128 threads), `128×128` FP32 accumulators double per-thread register usage and spill heavily (`fc1: 63.8 → 92.1 ms`, `fc2: 57.1 → 75.6 ms`, total `223.4 → 289.0 ms`). `8 SGs` (`256` threads) is the sweet spot.
- **Do not alias `probs_s` into `scores_s` to hit 16 KB SMEM:** Eliminating the separate 8 KB `probs_s` buffer requires a 3rd barrier/tile (to prevent iteration `k+1`'s `sc_ct.store` from racing with iteration `k`'s `op_pv`) and strided `tProbs`, which regressed both `full_attn` (`28.05 → 28.83 ms`) and `win_attn` (`16.32 → 16.64 ms`). Keep disjoint `scores_s` (16 KB) + `probs_s` (8 KB) with 2 barriers/tile.
- **64-row alignment guarantee for ragged window tiles:** Because `grid_h` and `grid_w` are always multiples of `merge_size = 2` and `window_size = 32`, every non-last window has size `32 × 2k = 64k`; padding `N_pad = (N + 127) & ~127` guarantees `q0 + 64 <= N_pad` and `k0 + 64 <= N_pad` for all arbitrary image aspect ratios.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [lxe/mgx](<https://github.com/lxe/mgx>)

## Related techniques

- [Zero-SMEM-KV Metal 4.1 NAX FlashAttention with base-2 lazy softmax rescaling and multi-token GQA-16 Q packing](<../attention-kernels/metal4-nax-zero-smem-kv-lazy-rescale-flash-attention.md>)
- [Metal 4.1 MSL cooperative_tensor / matmul2d compiler & fast-math pitfalls on Apple10](<../low-level-gpu/metal4-msl-cooperative-tensor-compiler-pitfalls.md>)
- [Native vision tower with bit-exact preprocessing and 3-D M-RoPE positions](<./native-vision-tower-mrope.md>)
- [Metal 4.1 NAX matmul2d cooperative-tensor prefill GEMMs, grouped MoE, and CSA2 attention on Apple M5 Ultra](<../gemm-gemv/metal4-nax-cooperative-matmul2d-prefill.md>)

<!-- END GENERATED REFERENCES -->
