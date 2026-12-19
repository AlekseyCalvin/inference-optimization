---
id: two-bit-q2-lm-head-screen-rescore
name: 2-bit Q2 LM-head screening proxy vs fused exact FQ4 top-k (T=1.0 speculative pitfall)
category: sampling
secondary_categories:
  - speculative
  - quant-weights
summary: "Pack a 202K-row lm_head to 2-bit at load to screen top-128 candidates before exact 4-bit rescoring (as in Basalt v0.9.0); on Muse-Glimmer-1.5-30B it matched greedy top-1 to 0.0003 logit diff and saved 0.30 ms/step, but dropped T=1.0 speculative acceptance from 5.33 to 4.41 tok/step (178 -> 149 tok/s) because coarse 2-bit top-2/CTA screening clipped lower tail candidates needed by top_k=64 and DFlash-2 top-16, whereas a fused 2-stage cp.async BN=64 exact FQ4 top-4/CTA head achieved the same -0.32 ms speedup with zero acceptance loss."
hardware:
  - NVIDIA GeForce RTX 3090 (sm_86)
hardware_features:
  - INT8 mma.sync.m16n8k32
  - cp.async 2-stage double buffering
  - in-CTA warp top-k reduction
model_features:
  - large vocabulary (202,048 rows)
  - stochastic top_k=64 and top_p=0.95 sampling
  - DFlash-2 top-16 speculative drafting
models:
  - Muse-Glimmer-1.5-30B
bottleneck: memory bandwidth
projects:
  - project: mgx
    status: opt-in
    date: 2026-12-19
    result: "2x NVIDIA GeForce RTX 3090 (230 W cap, Muse-Glimmer-1.5-30B + DFlash-2): Q2 proxy achieved 0.0003 greedy top-1 logit diff and saved 0.30 ms/step, but dropped T=1.0 DFlash-2 acceptance 5.33 -> 4.41 tok/step (178.0 -> 148.8 tok/s); kept opt-in (MGX_Q2_HEAD=1). Replaced as default by fused 2-stage cp.async BN=64 exact FQ4 top-4/CTA (0.601 ms at M=16, -0.32 ms vs unfused, zero 6.5 MB logit buffer, full 6.00 ZE / 6.98 MZE acceptance)."
  - project: other:basalt
    status: default
    date: 2026-12-01
    result: "Third-party engine (jesdga95/basalt v0.9.0) using a 2-bit Q2 lm_head screening proxy + exact rescore, effective for greedy/top-1 argmax screening."
lineage:
  origin: "2-bit Q2 LM-head screening with exact rescore originates from jesdga95/basalt v0.9.0; the T=1.0 speculative acceptance failure mode and fused 2-stage cp.async BN=64 exact FQ4 top-4/CTA replacement are measured findings from mgx."
  credit:
    - jesdga95 (Basalt)
    - mgx contributors
  source_urls:
    - https://github.com/jesdga95/basalt
    - https://github.com/lxe/mgx
  confidence: high
related:
  - screened-lm-head-exact-argmax
  - fused-sharded-draft-head-topk
  - vocab-sharded-sampling-across-gpus
  - qad-fractional-q4-g256-w4a8-unpack
---

## What it does

With a 202,048-token vocabulary, a 4-bit `lm_head` (`[202048, 5120]`) is ~517 MB (~259 MB/GPU under TP=2) and writes a
6.5 MB FP16 logit tensor per `M = 16` verify step if materialized. Quantizing `lm_head` to 2 bits at load (`~130 MB/GPU`),
screening the top-128 candidate rows per token at 2-bit, and rescoring those 128 rows with exact 4-bit weights saves
weight bandwidth on greedy decode.

End-to-end A/B testing under speculative `T = 1.0` sampling revealed a sharp split:
- On **greedy `top-1`**, 2-bit screening is essentially exact (`0.0003` logit diff) and saves `~0.30 ms/step`.
- On **stochastic `T = 1.0, top_p = 0.95, top_k = 64` verification** and **DFlash-2 top-16 drafting**, coarse 2-bit
  screening clips lower-ranked tail candidates, cutting acceptance from `5.33 -> 4.41 tok/step` (`-16.4%` net throughput).
- Replacing the unfused 4-bit head with a **2-stage `cp.async` `BN = 64` fused Top-4/CTA exact FQ4 kernel** captured
  the full `-0.32 ms/step` win (`0.601 ms` at `M = 16`) with **100% exact 4-bit logits** and zero logit HBM write.

## How it works

**2-bit Q2 screen + exact rescore (opt-in `MGX_Q2_HEAD=1`):**
1. At load, repack each 32-element group of the 4-bit `lm_head` into 2-bit codes + scale/offset on GPU.
2. Per step, compute 32-element activation group sums, scan all `101,024` rows/GPU at 2-bit keeping local top-2 per
   CTA, merge to global top-128, and recompute exact 4-bit logits for those 128 rows.

**Default fused `lm_head_fq4_i8_mma_bn64_topk` (exact 4-bit):**
1. Run the exact 4-bit `FRAC_Q4_G256` shard (`101,024` rows/GPU) with 2-stage `cp.async` `BN = 64, BK = 256` INT8
   Tensor Core MMA (`mma.sync.m16n8k32`).
2. Never materialize `[16, 101024]` logits in HBM. Each CTA reduces its 64 output rows in registers per token to local
   **Top-4 `(val, id)`** pairs, feeding a lightweight stage-2 merge (`sv[2048]` shared memory + `__threadfence_system()`).

## Why it fits the hardware and the model

At `M = 16` on dual RTX 3090s, each GPU reads only `~259 MB` of exact 4-bit `lm_head` weights (`~0.35 ms` at HBM peak).
The bottleneck in the naive 4-bit head was narrow tiling (`BN = 32` without 2-stage `cp.async`) plus writing and
re-reading 6.5 MB of FP16 logits. Once exact 4-bit `lm_head` drops to `0.601 ms` (~2% of a `25.5 ms` verify step), a
lossy 2-bit proxy cannot pay back even a small drop in speculative acceptance.

## Results

Measured on 2× NVIDIA GeForce RTX 3090 (230 W cap, `Muse-Glimmer-1.5-30B` + DFlash-2, Dijkstra Python 384 tok,
`T = 1.0, top_p = 0.95, top_k = 64`) in `mgx`:

| LM-Head Path | Golden Top-1 Diff | `M=16` Head + TopK | Acceptance (`linear`) | End-to-End Throughput |
|---|---:|---:|---:|---:|
| Unfused exact FQ4 (baseline) | 0.0003 | ~1.00 ms | 5.33 tok/step | 178.0 tok/s |
| 2-bit Q2 Screen + FQ4 Top-128 Rescore (`MGX_Q2_HEAD=1`) | 0.0003 | ~0.70 ms | **4.41 tok/step (-17%)** | **148.8 tok/s (-16.4%)** |
| **Fused 2-stage `cp.async` `BN=64` Exact FQ4 Top-4/CTA (default)** | **0.0003** | **0.676 ms (`0.601 + 0.075`)** | **5.33 linear / 6.00 ZE / 6.98 MZE** | **198.8 ZE / 230.0 MZE** |

## Tradeoffs and pitfalls

- **Do not validate LM-head proxies on greedy top-1 alone.** A proxy that is bit-exact on argmax can silently clip
  `top_k = 64` tail probability mass and DFlash-2 top-16 recall at `T = 1.0`, severely reducing speculative acceptance.
- **Size stage-2 merge shared memory for `grid_n`:** Fused Top-4/CTA across `BN = 64` (`1,579` CTAs on a 101K shard)
  requires a 2,048-entry stage-2 buffer and a system fence before signalling the peer GPU.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [jesdga95/basalt](<https://github.com/jesdga95/basalt>)
- [lxe/mgx](<https://github.com/lxe/mgx>)

## Related techniques

- [Low-precision screened lm_head with exact rescoring of survivors (Q80P bit-planes, INT8 screen)](<./screened-lm-head-exact-argmax.md>)
- [Fused and vocab-sharded draft-head argmax/top-k reduction](<../speculative/fused-sharded-draft-head-topk.md>)
- [Sampling over a vocab-split lm_head across GPUs (local reduce, tiny gather)](<../multi-gpu/vocab-sharded-sampling-across-gpus.md>)
- [Meta QAD FRAC_Q4_G256 W4A8 unpack with precomputed group-256 activation sums](<../quant-weights/qad-fractional-q4-g256-w4a8-unpack.md>)

<!-- END GENERATED REFERENCES -->
