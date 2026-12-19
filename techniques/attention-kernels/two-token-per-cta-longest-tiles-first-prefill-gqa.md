---
id: two-token-per-cta-longest-tiles-first-prefill-gqa
name: 2-token-per-CTA GQA=16 prefill attention with longest-tiles-first CTA scheduling
category: attention-kernels
secondary_categories:
  - prefill-batching
  - numerics
summary: "Pack 2 query tokens per CTA in G=16 SM86 FP16 tensor-core prefill attention so each 32-key KV tile serves 32 query rows (2x16 Q heads), and reverse blockIdx.x scheduling (longest causal prefix first) to eliminate wave-tail stragglers; paired with a __constant__ RoPE inv_freq LUT, mgx cut M=512 prefill attention from 28.93 ms to 21.58 ms (-25%) on dual RTX 3090."
hardware:
  - NVIDIA GeForce RTX 3090 (sm_86)
hardware_features:
  - FP16 mma.sync.m16n8k16 tensor cores
  - shared-memory KV tile reuse across 2 query tokens x 16 GQA heads
  - longest-tiles-first reverse CTA block scheduling
  - __constant__ memory RoPE inv_freq LUT
model_features:
  - GQA 32Q/2KV (16Q/1KV per GPU under TP=2)
  - hybrid 39 SWA-2048 RoPE + 13 Global-NoPE INT8 KV layers
  - head_dim=128
models:
  - Muse-Glimmer-1.5-30B
bottleneck: memory bandwidth
projects:
  - project: mgx
    status: default
    date: 2026-12-19
    result: "2x NVIDIA GeForce RTX 3090 (230 W cap, Muse-Glimmer-1.5-30B, M=512 prefill at pos=932): attn_s1 dropped from 28.93 ms (22.19 ms SWA-39 + 6.74 ms global-13) to 21.58 ms (16.50 ms SWA-39 + 5.08 ms global-13), -7.35 ms (-25.4%); total pp=512 prefill reached 389.9 ms (1,313 tok/s)"
  - project: other:basalt
    status: default
    date: 2026-12-01
    result: "Third-party engine (jesdga95/basalt v0.9.0) using longest-tiles-first reverse causal CTA scheduling to prevent wave-tail imbalance."
lineage:
  origin: "Reverse causal block scheduling originates from FlashAttention-2/3 (Tri Dao et al.) and is used in jesdga95/basalt v0.9.0; packing 2 tokens x 16 GQA heads into 32 MMA Q rows per CTA on SM86 hybrid BF16-SWA / INT8-Global KV caches is from mgx."
  credit:
    - Tri Dao et al. (FlashAttention-2/3 reverse block scheduling)
    - jesdga95 (Basalt)
    - mgx contributors
  source_urls:
    - https://github.com/jesdga95/basalt
    - https://github.com/lxe/mgx
  confidence: high
related:
  - gqa-packed-decode-attention
  - gqa-shared-flash-prefill-mma-sync
  - split-kv-multi-query-verify-attention
  - fast-rope-sincos-range-reduction
---

## What it does

Under TP=2 on `Muse-Glimmer-1.5-30B`, each GPU owns `16 Q heads` sharing `1 KV head` (`G = 16`). During decode
(`M = 1`) or verify (`M = 16`), 1 query token × 16 heads fills one `M = 16` FP16 tensor-core tile (`mma.sync.m16n8k16`)
cleanly. During prefill (`M = 512`), however, running 1 query token per CTA loads every 32-key K and V tile separately
for each query token (512 redundant KV scans), and launching CTAs in forward token order `0..511` leaves the longest
causal prefixes (`480..511`) sitting in the final GPU wave as stragglers.

Assigning **2 adjacent query tokens** (`32 Q rows = 2 tokens × 16 heads`) to each CTA and launching query pairs in
**reverse causal order** (longest prefix first) cuts prefill attention by **25%** with zero loss of parity.

## How it works

1. **2-token × 16-head CTA tiling (`attn_gqa16_tc_prefill2`):**
   - Dispatched when `m >= 32 && n_splits == 1`.
   - Grid launches `ceil(m / 2)` CTAs per KV head. Each CTA holds `q0` (token `2*pair`, 16 Q heads) and `q1` (token
     `2*pair + 1`, 16 Q heads) in registers across two warp groups, with separate online-softmax `(m_i, l_i, O_i)`
     accumulators.
   - Each 32-key KV tile (BF16 for the 39 SWA-2048 layers; per-token-head INT8 dequantized on load for the 13 Global
     NoPE layers) is staged **once** in shared memory and multiplied against both `q0` and `q1` via `mma.sync.m16n8k16`,
     halving KV HBM reads.
   - Causal masking handles the 1-token offset between `q0` and `q1` on the diagonal tile (`k <= pos + q0` vs
     `k <= pos + q1`).
2. **Longest-tiles-first CTA scheduling:**
   - Map `pair_idx = (gridDim.x - 1) - blockIdx.x` so late-chunk tokens (largest causal KV length) dispatch onto the
     82 SMs first while short early-chunk prefixes backfill the tail of the final wave.
3. **`__constant__` RoPE `inv_freq` LUT:**
   - Replaces per-thread `powf(500000.0f, -2.0f * d / 128.0f)` calls in both target and drafter RoPE kernels with a
     64-entry `__constant__ float c_rope_inv_freq_500k[64]` lookup broadcast from constant cache.

## Why it fits the hardware and the model

An RTX 3090 has 82 SMs; `M = 512` at 2 tokens/CTA yields 256 CTAs (~3.1 waves/SM), keeping all SMs saturated while
halving KV cache reads across both BF16 SWA and INT8 Global layers. Reversing block order prevents the ~3.1-wave
schedule from ending with a small set of SMs running full 1,444-key scans while most SMs sit idle.

## Results

Measured on 2× NVIDIA GeForce RTX 3090 (230 W cap, `Muse-Glimmer-1.5-30B`, `M = 512` prefill at `pos = 932`) in `mgx`:

| Attention Kernel | SWA-39 Layers | Global-13 Layers | Total `attn_s1` (`M=512`) | Speedup |
|---|---:|---:|---:|---:|
| 1-token/CTA `attn_gqa16_tc_stage1` (forward order) | 22.19 ms | 6.74 ms | 28.93 ms | 1.00× |
| **2-token/CTA `attn_gqa16_tc_prefill2` (longest-tiles-first)** | **16.50 ms** | **5.08 ms** | **21.58 ms** | **1.34× (-7.35 ms)** |

Combined with `gemm_fq4_i8_mma_prefill64`, end-to-end `pp = 512` prefill dropped from `446 ms (1,148 tok/s)` to
**`389.9 ms (1,313 tok/s)`** while maintaining `0.0003` golden logit parity.

## Tradeoffs and pitfalls

- **16-byte shared-memory row stride alignment for `uint4` staging:** Vectorized 128-bit (`uint4`) shared-memory
  stores require every row stride to be a multiple of 16 bytes. Porting this pattern to DFlash-2 bidirectional
  attention (`dflash_bidir_attn_tc_s1`) hit `cuStreamSynchronize: misaligned address` with `s_K[32][130]`
  (`260 B/row`) on odd rows; padding to `s_K[32][136]` (`272 B/row`) fixed alignment and eliminated bank conflicts.
- **Keep 1-token/CTA + split-KV for small `M`:** At `M = 1` or `M = 16`, 2-token/CTA would halve SM occupancy; only
  dispatch `prefill2` when `m >= 32 && n_splits == 1`.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [jesdga95/basalt](<https://github.com/jesdga95/basalt>)
- [lxe/mgx](<https://github.com/lxe/mgx>)

## Related techniques

- [GQA row packing in decode/verify attention so each KV row is read once](<./gqa-packed-decode-attention.md>)
- [FlashAttention-2-style mma.sync prompt attention sharing K/V tiles across the GQA group](<./gqa-shared-flash-prefill-mma-sync.md>)
- [Split-KV tensor-core attention for multi-query speculative verify](<./split-kv-multi-query-verify-attention.md>)
- [Fast RoPE sin/cos: Cody-Waite reduction and avoiding Payne-Hanek local memory](<../numerics/fast-rope-sincos-range-reduction.md>)

<!-- END GENERATED REFERENCES -->
