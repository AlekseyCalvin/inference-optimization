---
id: q4-0-tp2-exchange-speculative-acceptance-tradeoff
name: Block-32 Q4_0 TP=2 activation exchange vs speculative drafter acceptance regression
category: multi-gpu
secondary_categories:
  - speculative
  - numerics
summary: "Compressing TP=2 PCIe activation all-reduces from block-32 Q8_0 (7,072 B/tok) to symmetric block-32 Q4_0 (3,744 B/tok, 47.1% less traffic via 1 uint4 per 32-element block) cut M=16 verify latency by -10.5% to -12.7% (22.71 -> 20.32 ms/step, saving 3.10 ms across 104 PCIe syncs) and passed single-token golden parity (Top-1 match, 0.065 logit diff). However, end-to-end zero-variance T=0 speculative decode with DFlash-2 regressed -5.2% (235.1 -> 222.8 tok/s) because Q4_0 activation noise dropped draft acceptance by -15.5% (6.40 -> 5.41 tok/step), outpacing the -12.7% verify speedup. Kept opt-in (MGX_TP2_Q4=1|2) with lossless Q8_0 as default."
hardware:
  - NVIDIA GeForce RTX 3090 (sm_86)
hardware_features:
  - Write-Combined mapped host memory
  - coalesced uint4 16-byte PCIe transactions (32 4-bit nibbles/load)
  - warp shuffle nibble packing
model_features:
  - TP=2 asymmetric PCIe all-reduce (104 syncs/step)
  - coupled target + DFlash-2 speculative decoding
models:
  - Muse-Glimmer-1.5-30B
bottleneck: pcie_bandwidth
projects:
  - project: mgx
    status: optional
    date: 2026-12-19
    result: "NEGATIVE NET E2E FOR SPECULATIVE DECODE (kept opt-in): Verify M=16 22.71 -> 20.32 ms/step (-10.5%, tp2_attn+mlp 11.11 -> 8.01 ms); golden Top-1 match (0.065 logit diff); verify-dflash 8/15 (matches golden); BUT greedy T=0 384-tok DFlash-2 e2e regressed 235.1 tok/s (6.40 tok/step) -> 222.8 tok/s (5.41 tok/step, -15.5% acceptance) for Q4=1 and 213.1 tok/s (5.41 tok/step) for hybrid Q4=2."
lineage:
  origin: "Controlled A/B study in mgx testing whether 4-bit activation quantization on asymmetric PCIe TP=2 all-reduces improves net speculative decode throughput."
  credit:
    - mgx contributors
  source_urls:
    - https://github.com/lxe/mgx
  confidence: high
related:
  - compressed-activation-exchange-over-pcie
  - asymmetric-pch-pcie-tp2-wire-ceiling-findings
  - hybrid-dual-resident-pp2-prefill-tp2-decode
---

## What it does

On asymmetric PCIe dual-GPU hosts (`PCIe 3.0 x4` PCH link at `~3.1 GB/s`), `M = 16` speculative verify spends nearly half its latency (`11.11 ms` of `22.71 ms`) in 104 `Q8_0` TP=2 activation exchanges. Quantizing partial sums (`o_proj` and `mlp_dn`) to **symmetric block-32 `Q4_0`** (`q in [-7, 7]`, 1 FP16 scale per 32 elements) cuts PCIe payload by **47.1%** (`7,072 → 3,744 B/tok`) and drops `M = 16` verify latency by **`-2.39 to -2.95 ms/step` (`-10.5% to -12.7%`)**.

However, end-to-end A/B testing uncovered a decisive **speculative-decoding coupling pitfall**: even though `Q4_0` passes single-token golden Top-1 parity (`0.065` logit diff), accumulated 4-bit quantization noise across 104 all-reduces perturbs enough borderline target probabilities relative to the drafter to drop **DFlash-2 acceptance by `-15.5%`**, making net speculative decode **`-5.2%` slower** than `Q8_0`.

## How it works

- **Publish (`tp2_publish_q4_wc`):** 8 warps/CTA (`256` threads = 8 blocks of 32 elements). Each warp computes `amax`, `sc = amax / 7.0`, quantizes `q = clamp(round(v / sc), -7, 7)`, shifts to unsigned nibble `u = q + 8`, packs adjacent pairs via `__shfl_down_sync(0xffffffff, u, 1)` into 128 shared bytes, and flushes `8 × uint4` + `1 × uint4` scales to WC mapped host memory with `__threadfence_system()`.
- **Consume (`peer_mode == 4` inside `tp2_reduce_postnorm_res_fused`):** 26 threads load all 208 FP16 scales coalesced; then **208 threads run ONE pass** where each thread issues a single `ld.global.cv.v4.u32` (16 bytes = all 32 4-bit nibbles of one block in one coherent PCIe transaction), unpacks `(nibble - 8) * sc`, adds to local BF16, and fuses PostNorm + Residual + PreNorm + INT8 quant.
- **Hybrid mode (`MGX_TP2_Q4=2`):** Retains `Q8_0` for attention all-reduces and applies `Q4_0` only to MLP all-reduces (`mlp_dn`).

## Results

Measured on 2× NVIDIA GeForce RTX 3090 (230 W cap, `Muse-Glimmer-1.5-30B-INT4` + 5-layer DFlash-2) in `mgx`:

| Mode | Golden Logit Diff (TP=2) | `Verify M=16` (graphed) | `tp2_attn + tp2_mlp` (`M=16`) | Greedy `T=0` (384 tok) `avg_tok/step` | Greedy `T=0` Net E2E |
|---|---:|---:|---:|---:|---:|
| **`Q8_0` (`MGX_TP2_Q4=0`, default)** | **0.0003** | 22.71 ms/step | 11.11 ms | **6.40 tok/step** | **235.1 tok/s** |
| `Q4_0` full (`MGX_TP2_Q4=1`, opt-in) | 0.0649 | **20.32 ms/step (-10.5%)** | **8.01 ms (-27.9%)** | 5.41 tok/step (**-15.5%**) | 222.8 tok/s (**-5.2%**) |
| `Q4_0` MLP-only (`MGX_TP2_Q4=2`, opt-in) | 0.2819 | 21.31 ms/step (-6.2%) | 9.78 ms (-12.0%) | 5.41 tok/step (**-15.5%**) | 213.1 tok/s (**-9.4%**) |

## Tradeoffs and pitfalls

- **Never validate lossy activation compression on microbenchmark latency or single-token Top-1 alone:** In speculative decoding, `throughput = avg_tok_per_step / step_ms`. Communication quantization that shifts target logits relative to a drafter trained on unperturbed hidden states can cost more in acceptance than it saves in verify latency.
- **Always A/B gate on zero-variance `T = 0` speculative generation:** Single-seed `T = 1.0` runs have large trajectory variance (`±15%` acceptance across seeds) that can hide a systematic acceptance drop. Greedy `T = 0` isolates the true acceptance delta cleanly.
- **Where `Q4_0` TP=2 can still help:** Non-speculative batched decode (`B = 8..32`) or TP=2 prefill when dual-resident PP=2 does not fit in VRAM (`M = 512` TP=2 total dropped `399 → 308 ms`, `-22.8%`), subject to downstream quality verification.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [lxe/mgx](<https://github.com/lxe/mgx>)

## Related techniques

- [Quantized activation exchange over a slow PCIe link (Q8_0 or f16 + row scale, windowed pipelining)](<./compressed-activation-exchange-over-pcie.md>)
- [Asymmetric PCIe 4.0 x16 + PCIe 3.0 x4 PCH TP=2 wire ceiling and WC-read pitfalls](<./asymmetric-pch-pcie-tp2-wire-ceiling-findings.md>)
- [Hybrid dual-resident micro-batched PP=2 prefill with seamless TP=2 decode](<./hybrid-dual-resident-pp2-prefill-tp2-decode.md>)

<!-- END GENERATED REFERENCES -->
