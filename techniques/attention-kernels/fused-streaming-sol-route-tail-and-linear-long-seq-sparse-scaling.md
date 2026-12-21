---
id: fused-streaming-sol-route-tail-and-linear-long-seq-sparse-scaling
name: Fused streaming block-sparse Sol routing + pooled tail kernel and O(S) long-sequence diffusion attention scaling
category: attention-kernels
secondary_categories:
  - launch-fusion
  - prefill-batching
  - offload-memory
summary: "At 66K-134K tokens (15-second 0.6->1.23 MP ref2va video diffusion on Apple M5 Ultra), naive block-sparse attention hits four quadratic scaling cliffs: materializing ~12 [H, NB, NB] FP32 routing/tail tensors (3.38 s/step), linear Spark cluster blowup (131 clusters = ~8 GB/block), fixed-ratio Top-K scaling O(S^2), and forced half-dense Step 0 + forced 92-block ref2va prefixes. Replacing routing+tail with a single 528 B TG-memory streaming kernel (14-iter register binary-search Top-K + coalesced vmean reduction), capping Spark clusters <=32, skipping dense Step 0 on latent upscale refine, capping Top-K to O(S), and making long ref2va prefixes routable cut 134K-token Stage 2 denoise 3.06x (286.8 -> 93.7 s; full 15s pipeline 441.4 -> 215.4 s)."
hardware:
  - Apple M5 Ultra
hardware_features:
  - Metal 4.1 compute pipelines
  - 528 B threadgroup-memory streaming Top-K
  - F16 score matmul + register binary search
model_features:
  - 64-token block-sparse Sol / Spark attention (NB up to 2,098 blocks at 134K tokens)
  - multi-reference ref2va conditioning (58-92 prefix blocks)
  - two-stage latent upscale + refine diffusion
models:
  - HyperFlow-H3-Flash-14B
  - MiniMax-H3-31B
bottleneck: compute
projects:
  - project: h3rs
    status: default
    date: 2026-12-15
    result: "Apple M5 Ultra (80-core GPU, Metal 4.1), HyperFlow H3 Flash 14B 15-second (362 frames) 2-ref ref2va (0.60 MP 66.6K tokens 4 steps -> 1.23 MP 134.2K tokens 3-step latent upscale refine): Stage 1 wall 105.4 -> 69.1 s (1.53x; step 0 37.20 -> 18.79 s, steady 20.89 -> 14.93 s/step); Stage 2 denoise 286.8 -> 93.7 s (3.06x; step 0 149.13 -> 31.40 s, steady 68.85 -> 31.13 s/step vs ~18.5 s/step INT8 GEMM floor); Stage 2 wall 336.0 -> 146.3 s (2.30x); total 15s pipeline 441.4 -> 215.4 s (2.05x); 5s 0.6 MP parity unchanged at 4.09 s/step; fused Spark k-means/bias + SUMM_NAX threadgroup sizing also cut 0.6 MP Spark summaries 0.117 -> 0.107 s/step"
lineage:
  origin: "Diagnosed via per-op H3_PROF=1 profiling at 66K and 134K tokens in h3rs after 5-second (22K-token) defaults hit severe quadratic scaling cliffs on 15-second 1.23 MP ref2va video generation."
  credit:
    - h3rs contributors
  source_urls:
    - https://github.com/ml-explore/mlx
  confidence: high
related:
  - metal4-nax-mean-centered-uint8-pv8u-sparse-attention
  - fused-qkv-gemm-norm-rope-block-means-int8-q
  - sparse-indexer-topk-selection
  - latent-sparse-attention-clustered-buckets
  - metal4-nax-int8-convrot-dit-gemm-and-lowrank-h64
---

## What it does

Eliminates the quadratic memory and compute cliffs that occur when block-sparse diffusion attention (Sol / Spark) scales from short 5-second clips (`~22K` tokens, `NB ~ 347` blocks) to long 15-second high-resolution multi-reference clips (`66K–134K` tokens, `NB = 1,040..2,098` blocks). Combines a **single streaming Metal kernel (`h3_sol_route_topk_tail`)** for Top-K routing + pooled-tail reduction with four long-sequence scaling policies, delivering a **3.06x** Stage 2 denoise speedup (`286.8 -> 93.7 s`) and **2.05x** end-to-end 15-second `0.6 -> 1.23 MP` pipeline speedup (`441.4 -> 215.4 s`).

## How it works

Profiling a 134,232-token Stage 2 step exposed four compounding bottlenecks that were invisible at 22K tokens, each fixed cleanly:

1. **Fused streaming `h3_sol_route_topk_tail` kernel (eliminates `3.38 s/step` routing + tail overhead):**
   - Unfused MLX routing materialized ~12 `[H, NB, NB]` FP32 intermediate tensors (`56 x 2098 x 2098 x 4 B ~ 986 MB` each) across score thresholding, mask construction, and pooled-tail value aggregation (`2.40 s` route + `0.97 s` tail state per step).
   - `h3_sol_route_topk_tail` replaces all ~12 tensors with **one F16 block-mean score matmul** followed by **one streaming Metal kernel using only 528 B of threadgroup memory**: each row runs a **14-iteration register binary search** to find the exact Top-K score threshold, writes the compact exact-block index list, and simultaneously performs a coalesced `vmean` weighted reduction for all non-exact tail blocks into `(tail_m, tail_s, tail_o)`.
2. **Cap Spark k-means cluster count (`H3_SPARK_MAX_P <= 32`) & extend fused k-means (`nb <= 4096`):**
   - Setting cluster count linearly as `p = nb / 16` worked at 5 s (`21` clusters) but exploded to `131` clusters at `nb = 2,098`, overflowing the fused `KMEANS_SRC` kernel limit (`nb <= 512`), falling back to slow unfused MLX k-means, and allocating `[56, 131, 2112, 128]` summary tensors (~8 GB per block across 48 blocks).
   - Capping `p <= 32` (extending `KMEANS_SRC` to `nb <= 4096`), sizing `SUMM_NAX` threadgroups to actual anchor tiles (removing 50% idle simdgroups), and auto-switching >57K-token clips from Spark tail to `sol_topk` eliminates the blowup completely.
3. **Auto-skip dense Step 0 on latent upscale refinement (`sol-dense-steps=0`):**
   - On Stage 2 (`--upscale-from`, starting at `sigma = 0.9035`), global spatial-temporal layout is already locked in by Stage 1. Running 50%-dense Step 0 (`--tau0 -0.3`) over 134,232 tokens burned **149.13 s** on a single step. Skipping dense Step 0 and forced dense blocks on upscale refinement cut Stage 2 Step 0 **4.75x** (`149.13 -> 31.40 s`) with identical visual quality. On Stage 1 (>57K tokens), Step 0 uses `2x` Top-K instead of 55%-dense `tau0=-0.3` (`37.20 -> 18.79 s`).
4. **$O(S)$ Top-K token cap + routable long `ref2va` prefixes (`route_prefix`):**
   - A fixed fractional `--topk 0.13` scales attention work quadratically ($O(S^2)$): 2,880 exact keys/query at 22K tokens becomes 17,450 exact keys/query at 134K tokens (36x more attention FLOPs). Capping the exact Top-K window to an $O(S)$ token budget (~3K–4.5K keys/query) keeps attention linear in sequence length.
   - Similarly, multi-reference `ref2va` adds 58–92 prefix blocks; forcing every video query to attend densely to all 92 prefix blocks on top of Top-K consumed `16.38 s/step` in the flash kernel. When prefix length exceeds 24 blocks on >57K-token clips, letting video queries route across all blocks (text + vision + refs + audio + video) via Top-K + Sol pooled tail (`route_prefix`) preserves character/scene identity while cutting Stage 2 attention + routing from `19.8 s/step` down to `~12.6 s/step`.

## Why it fits the hardware and the model

At 134K tokens on Apple M5 Ultra, the irreducible INT8 GEMM + norm/quant compute floor for HyperFlow H3 Flash 14B is `~18.5 s/step` (~3,650 TOPS at ~210 TOPS sustained). Before these fixes, attention and routing overhead (`~50–130 s/step`) completely drowned the GEMMs; after fusing Sol routing + tail into 528 B of TG memory and enforcing $O(S)$ sparse scaling, steady Stage 2 steps run at `31.13 s/step` (~18.5 s GEMMs + ~12.6 s sparse attention/routing), approaching the hardware compute floor with zero quality degradation.

## Results

Measured on Apple M5 Ultra (80-core GPU, 512 GiB unified memory, Metal 4.1) in `h3rs` on a 15-second (362-frame, 32 kHz stereo audio) 2-reference `ref2va` pipeline (`896x672` 4-step Stage 1 -> `1280x960` 3-step upscale Stage 2):

| Metric | Before (22K-tuned defaults) | After (`h3_sol_route_topk_tail` + $O(S)$ scaling) | Speedup |
|---|---:|---:|---:|
| **Stage 1** (`0.60 MP`, 66.6K tokens, 4 steps) | 105.4 s wall (`37.20 s` step 0, `20.89 s` steady) | **69.1 s wall** (`18.79 s` step 0, `14.93 s` steady) | **1.53x** |
| **Stage 2 denoise** (`1.23 MP`, 134.2K tokens, 3 steps) | 286.8 s (`149.13 s` step 0, `68.85 s` steady) | **93.7 s** (`31.40 s` step 0, `31.13 s` steady) | **3.06x** |
| **Stage 2 wall** (incl. 6.4 s upscale + 42.4 s 362f VAE/MP4) | 336.0 s | **146.3 s** | **2.30x** |
| **Total denoise only** | 386.7 s (6m 27s) | **157.3 s (2m 37s)** | **2.46x** |
| **Total 15 s 0.6 -> 1.23 MP pipeline** | **441.4 s (7m 21s)** | **215.4 s (3m 35s)** | **2.05x** |

5-second 0.6 MP parity check kept `spark topk 0.130 dense_steps 1` and ran at `4.09 s/step` (zero regression). Visually verified across 362 frames (`0` non-finite values, preserved subject and scene fidelity).

## Tradeoffs and pitfalls

- **Never keep a fixed fractional Top-K or linear cluster count when scaling sequence length 6x:** Both look cheap at 22K tokens and silently blow up memory and FLOPs at 134K tokens. Always cap both exact keys/query and k-means cluster count.
- **Step 0 dense policy differs between scratch generation and upscale refinement:** Scratch generation needs denser Step 0 (`tau0=-0.3` or `2x` Top-K) to establish global composition, whereas latent upscale refinement already has fixed layout and wastes huge time if Step 0 stays dense.
- **Forced prefix masks scale badly with multiple high-res reference images:** Forcing 24 small prefix blocks is cheap, but 92 blocks across 2 high-res reference images adds a huge dense strip to every video query; make long prefixes routable via Top-K + pooled tail.
- **Separate 13-block dense lighting overrides in multi-scene continuation (ComfyUI `GeiruKeystoneAttention` observation):** Forcing 13 of 50 blocks (26%) back from 10% VSA/20% Spark to 100% dense—especially when an explicit attention backend override triggers a two-pass dense marker path (`with_own()`) plus `head_chunks=4` (208 launches/step)—causes severe continuation slowdowns unless the dense override is gated or single-pass LSE is preserved.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [ml-explore/mlx](<https://github.com/ml-explore/mlx>)

## Related techniques

- [Mean-centered uint8xuint8 P*V (PV8U) block-sparse NAX attention with exact row-sum cancellation](<./metal4-nax-mean-centered-uint8-pv8u-sparse-attention.md>)
- [Single-pass 64x128 QKV INT8 GEMM fusing Q/K RMSNorm, RoPE, Sol block means, INT8 Q quantization, and V min/max](<../launch-fusion/fused-qkv-gemm-norm-rope-block-means-int8-q.md>)
- [GPU top-k selection for the sparse-attention indexer](<./sparse-indexer-topk-selection.md>)
- [Latent Sparse Attention with clustered buckets in a learned index space](<./latent-sparse-attention-clustered-buckets.md>)
- [Apple10 NAX INT8xINT8->INT32 DiT GEMMs with fused ConvRot-256, coalesced gated-residual epilogues, and absorbed-H64 low-rank quantization](<../gemm-gemv/metal4-nax-int8-convrot-dit-gemm-and-lowrank-h64.md>)

<!-- END GENERATED REFERENCES -->
