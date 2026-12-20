---
id: dflash2-splitk-nax-kproj-and-grouped-bidir-attention
name: 8-SG Split-K NAX kproj and 32x64x128 grouped bidirectional FlashAttention for DFlash-2 drafting
category: speculative
secondary_categories:
  - gemm-gemv
  - attention-kernels
summary: "On wide GPUs like the 80-core Apple M5 Ultra, narrow DFlash-2 draft projections (N=1664 with BN=32 -> 52 TGs) starve GPU cores and stall the 5-layer drafter. Switching DFlash-2's 10x BF16 kproj projections to 8-SG Split-K 16x16x64 device x device NAX (104 TGs x 8 SGs = 832 SGs) cut kproj 3.1x (0.983 -> 0.320 ms), while upgrading bidirectional draft attention to 32x64x128 NAX FlashAttention grouping 8 draft tokens x 4 Q heads per TG (8x KV bandwidth reduction, with 64-row zero-padded k_blk/v_blk) cut 5-layer attention to 0.127 ms — reducing total DFlash-2 draft latency on M5 Ultra from 4.91 to 3.34 ms/step (GPU profile 3.18 ms) at 10/15 golden acceptance."
hardware:
  - Apple M5 Ultra
hardware_features:
  - Apple10 Neural Accelerators (NAX)
  - 8-SG Split-K 16x16x64 device x device matmul2d
  - 32x64x128 NAX FlashAttention
  - 64-row zero-padded KV scratch
model_features:
  - DFlash-2 5-layer bidirectional block-16 drafter (BF16 projections, FQ4 lm_head, DFlashGroupedConv)
models:
  - Muse-Glimmer-1.5-30B
bottleneck: latency
projects:
  - project: mgx
    status: default
    date: 2026-12-19
    result: "Apple M5 Ultra (80-core GPU, Metal 4.1, 5L DFlash-2 drafter for Muse-Glimmer-1.5-30B): kproj(10x) 0.983 -> 0.320 ms (3.1x faster); 5-layer bidirectional attention 0.127 ms total; end-to-end DFlash-2 draft latency 4.91 -> 3.34 ms/step (GPU profile 3.181 ms) with 10/15 golden acceptance (vs 8/15 reference) and 0.13-0.31 ms amortized context commit."
lineage:
  origin: "Per-operator GPU profiling of DFlash-2 on 80-core Apple M5 Ultra in mgx exposed grid starvation in narrow BN=32 kproj GEMMs and redundant KV loads in per-token bidirectional draft attention."
  credit:
    - mgx contributors
  source_urls:
    - https://github.com/lxe/mgx
  confidence: high
related:
  - dflash-block-diffusion-drafter
  - overlapped-side-stream-dflash-context-commit
  - metal4-nax-zero-smem-kv-lazy-rescale-flash-attention
  - metal4-msl-cooperative-tensor-compiler-pitfalls
---

## What it does

Eliminates GPU grid starvation and redundant KV reads in small-batch (`M = 16`) 5-layer **DFlash-2** block-diffusion drafters on wide GPUs (such as the 80-core Apple M5 Ultra), cutting end-to-end draft latency from **`4.91 -> 3.34 ms/step`** (`3.18 ms` GPU time) — matching dual RTX 3090 draft latency (`3.10 ms/step`) so combined `M = 16` + DFlash-2 steps run **13.9% faster on M5 Ultra (`22.64 ms`) than on 2x RTX 3090 (`25.78 ms`)**.

## How it works

1. **8-SG Split-K `16x16x64` `device x device` NAX for narrow `kproj` (`10x`/step):**
   - With `BN = 32`, a narrow projection (`N = 1,664`) launches only `52` threadgroups — leaving `28` of an M5 Ultra's `80` GPU cores idle while spending `0.983 ms` across 10 calls.
   - Switching to `BN = 16` (`104` threadgroups > `80` cores) with `8` simdgroups splitting `K` (`104 x 8 = 832` active simdgroups) and direct `device x device` `matmul2d` loads cuts `kproj(10x)` **3.1x** from **`0.983 -> 0.320 ms`**.
2. **`32x64x128` NAX grouped bidirectional FlashAttention (`8` tokens x `4` Q heads/TG):**
   - In DFlash-2's bidirectional cross-attention, all 16 draft tokens attend to the same `(target_ctx_kv + draft_kv)` cache. Processing 1 draft token per threadgroup reloads KV `16x`.
   - Packing `8` draft tokens x `4` Q heads (`= 32` Q rows) into one `32x64x128` NAX FlashAttention threadgroup cuts KV memory bandwidth **8x**, completing all 5 bidirectional attention layers in **`0.127 ms` total**.
3. **64-row zero-padded `k_blk`/`v_blk` (critical NAX extent pitfall):**
   - NAX `matmul2d` with `extents<int, 128, 64>()` reads all 64 rows of a K/V tile even when only 16 draft tokens are active (`k_blk`, `v_blk`).
   - Allocating only 16 rows and slicing as 64 rows silently dropped `verify-dflash` acceptance from `10/15` to **`0/15`** due to uninitialized tail reads (`NaN`/garbage). Allocating 64 zero-filled rows at init (`128 KB` total) and passing exact `extents<int, 128, 64>()` immediately restored **`10/15` golden acceptance**.
4. **Fused `x_gsum` emission in the post-conv RMSNorm epilogue:**
   - Optionally emitting group-256 activation sums (`x_gsum`) inside the fused conv-finish + residual + RMSNorm kernel removes a standalone reduction dispatch before quantized projections.

## Results

5-layer DFlash-2 drafter (`Muse-Glimmer-1.5-30B`, `block_size = 16`) on Apple M5 Ultra (80-core GPU, Metal 4.1) in `mgx`:

| Component (5 layers, `M=16`) | Before | After | Delta |
|---|---:|---:|---:|
| `kproj` (`10x` BF16 projections) | 0.983 ms | **0.320 ms** | **3.07x faster** |
| Bidirectional attention (5 layers) | — | **0.127 ms** | 8x less KV BW |
| End-to-end DFlash-2 Draft step | 4.91 ms | **3.34 ms** (`3.18 ms` GPU) | **-32.0%** |
| Golden `verify-dflash` acceptance | 10/15 (golden 8/15) | **10/15** | Exact parity |

## Tradeoffs and pitfalls

- **Zero-pad every short NAX KV buffer to 64 rows:** Never slice a 16-row device buffer into a 64-row `extents<int, D, 64>()` tensor. Even masked scores can produce `NaN` if uninitialized tail rows in `V` contain `NaN`/`Inf` (`0 * NaN = NaN` in `PV`).
- **Keep `LM_HEAD_CTAS = 320` for DFlash-2's `lm_head`:** Sharing the 320-CTA `qw_nax` `lm_head` path avoids the `+0.26 ms` draft regression measured at `160` CTAs.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [lxe/mgx](<https://github.com/lxe/mgx>)

## Related techniques

- [DFlash/DFlash2 block-diffusion drafter](<./dflash-block-diffusion-drafter.md>)
- [Overlapped side-stream DFlash-2 context commit inside the M=16 verify CUDA graph](<./overlapped-side-stream-dflash-context-commit.md>)
- [Zero-SMEM-KV Metal 4.1 NAX FlashAttention with base-2 lazy softmax rescaling and multi-token GQA-16 Q packing](<../attention-kernels/metal4-nax-zero-smem-kv-lazy-rescale-flash-attention.md>)
- [Metal 4.1 MSL cooperative_tensor / matmul2d compiler & fast-math pitfalls on Apple10](<../low-level-gpu/metal4-msl-cooperative-tensor-compiler-pitfalls.md>)

<!-- END GENERATED REFERENCES -->
