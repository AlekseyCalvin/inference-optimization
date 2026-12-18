---
id: relu2-sparse-column-major-w2-prefetch-trap
name: ReLU² activation-sparse column-major w2 gathers fail on Apple Silicon sequential prefetchers (rejected)
category: moe
secondary_categories:
  - gemm-gemv
  - low-level-gpu
  - methodology
summary: "Although Mistral 5's clamped ReLU² produces 84.2%-89.3% exact zeros in routed MoE expert hidden activations, replacing dense row-major w2 with an activation-sparse column-major w2_T gather regressed M=4 ffn+moe latency by +67% (10.24 -> 17.09 ms) on Apple M5 Ultra because irregular row jumps defeat the sequential LPDDR5X/L2 hardware prefetcher."
hardware:
  - Apple M5 Ultra
hardware_features:
  - sequential LPDDR5X / L2 hardware prefetcher
  - Metal 4.1 compute pipelines
  - 128-byte coalesced cacheline streaming
model_features:
  - non-gated clamped ReLU² MoE FFN
  - 84.2%-89.3% exact zero hidden activations
  - MXFP4 routed experts
models:
  - Mistral-5-Nano-95B-A7B
bottleneck: memory bandwidth
projects:
  - project: m5x
    status: rejected
    date: 2026-12-17
    result: "Apple M5 Ultra (80-core GPU, 512 GiB unified memory, Metal 4.1), Mistral-5-Nano-95B Q8_0+MXFP4: measured exact ReLU² zero sparsity 84.2%-89.3% in routed MoE, 54.7%-82.0% in dense FFNs, 44.5%-66.5% in shared experts; both 32-elem and zero-amplification 256-elem inline-scale (144B/112B) column-major w2_T kernels passed Gate 1 (max_diff=0.209) and Gate 2 (96/96 exact) but regressed M=4 ffn+moe from 10.24 -> 17.09 ms (+67% slower); cleanly reverted"
lineage:
  origin: "Tested directly in m5x on Mistral 5 Nano (clamped squared-ReLU MoE) as an Apple Silicon implementation of activation-sparse column-major down-projection (cf. DejaVu / PowerInfer / TurboSparse)."
  credit:
    - m5x contributors
  source_urls: []
  confidence: high
related:
  - metal-template-cnt-zero-spill-dedup
  - apple-m5-ultra-metal-bandwidth-occupancy-cliff
  - unique-expert-dedup-token-grouping
---

## What it does

Mistral 5 uses a non-gated clamped squared-ReLU activation (`relu(bf16(16 * tanh(x / 16)))^2`) in its dense FFNs, shared experts, and 512 routed MoE experts. Profiling exact activation zeros across layers on `Mistral-5-Nano-95B-A7B` showed extreme natural sparsity: **84.2%–89.3%** exact zeros in routed MoE experts, **54.7%–82.0%** in dense FFNs, and **44.5%–66.5%** in shared experts.

In theory, transposing `w2` into column-major `w2_T[E, H, latent]` at load time and reading only the ~11%–16% of rows `h` where `H[h] != 0` should cut `w2` DRAM traffic by 6–8x. On Apple M5 Ultra, however, **it regressed `M=4` `ffn+moe` time by +67% (`10.24 -> 17.09 ms`)** and was rejected in favor of dense sequential vectorized `w2` with zero-spill specialization.

## How it works

Two column-major `w2_T` designs were implemented and verified in `m5x` (`shaders/06_sparse_w2.metal`, later reverted):

1. **Standard 32-element MXFP4 `w2_T`:** At load time, dequantize `w2[E, latent, H]` and re-pack as `w2_T[E, H, latent]` (FP4 + E8M0 scale per 32 latent elements). During decode/verify, scan `H_in` to collect active indices `h` with `abs(H_in[h]) > 0`, and accumulate `out[col] += H_in[h] * w2_T[e, h, col]` across active `h` only.
2. **Zero-amplification 256-element inline-scale `w2_T` (`144B` / `112B` tiles):** Eliminated separate scale-buffer pointer chases by packing 256 latent elements + their 8 inline E8M0 scales contiguously inside each row slice so every active-row access touches a single contiguous chunk.
3. **Correctness verification:** Both kernels passed Gate 1 3-way batch invariance (`max_diff = 0.209`) and Gate 2 serial-vs-MTP greedy parity (`96 / 96` bit-exact tokens).

## Why it failed on the hardware

Despite reading ~6–8x fewer nominal weight bytes, sparse column-major `w2_T` lost badly to dense row-major `w2` on Apple M5 Ultra for three hardware reasons:

1. **Sequential prefetcher defeat:** Apple Silicon's LPDDR5X memory controllers and L2 prefetchers achieve ~950–1,027 GB/s only on long, predictable sequential address streams. Jumping across random active rows `h_0, h_1, h_2, ...` (`384–768` bytes apart in Nano/Flash) breaks open DRAM row buffers and prevents the hardware prefetcher from hiding memory latency.
2. **Multi-token (`M=2..12`) sparsity union collapse:** During speculative verification (`M=4..6`), shared experts (`cnt >= 2`) must read the **union** of active hidden units across all `cnt` tokens, shrinking the effective sparsity from ~87% down to ~50–65% while keeping the irregular gather overhead.
3. **Dense row-major baseline efficiency:** A zero-spill dense row-major `w2` kernel streams contiguous multi-kilobyte rows at >700–900 GB/s with zero index indirection, active-list compaction, or per-column atomic/threadgroup reduction overhead.

## Results

`Mistral-5-Nano-95B-A7B` (`Q8_0` dense + `MXFP4` MoE, `M=4` speculative verify) on Apple M5 Ultra (80-core GPU, 512 GiB unified memory, Metal 4.1):

| Variant | Gate 1 `max_diff` | Gate 2 Parity | `M=4` `ffn+moe` Latency | Outcome |
|---|---:|---|---:|---|
| Dense row-major `w2` (before zero-spill overhaul) | 0.23 | 96/96 exact | 10.24 ms | Baseline |
| Sparse column-major `w2_T` (32-elem & 256-elem inline-scale) | 0.209 | 96/96 exact | **17.09 ms (+66.9% slower)** | **Rejected & reverted** |
| Dense row-major `w2` + `template<CNT>` zero-spill (`cnt=1..6`) | 0.23 | 96/96 exact | **7.49 ms (-26.9% faster)** | **Shipped default** |

Measured exact zero fractions in `Mistral-5-Nano-95B-A7B` (`clamped_relu2` outputs):
- Routed MoE experts: **84.2%–89.3%** exact zero
- Dense FFNs: **54.7%–82.0%** exact zero
- Shared experts: **44.5%–66.5%** exact zero

## Tradeoffs and pitfalls

- **High theoretical sparsity does not imply GPU speedup:** On unified-memory GPUs with aggressive sequential prefetchers (Apple Silicon), random indirect row gathers pay a ~5–10x effective bandwidth penalty per byte fetched, wiping out even 85–89% unstructured sparsity.
- **When sparse `w2_T` could still win:** Structured block/channel sparsity with contiguous multi-KB tiles, or CPU/RAM-offloaded experts with much higher row sizes and lower prefetcher sensitivity, can still benefit—but on GPU-resident Apple Silicon MoE models, invest in dense sequential coalescing and zero-spill register tiling instead.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Compile-time template<CNT> (1..6) specialization to eliminate Metal thread-local accumulator spills](<../low-level-gpu/metal-template-cnt-zero-spill-dedup.md>)
- [Apple M5 Ultra Metal memory bandwidth ceiling and 18-simdgroup/core occupancy cliff](<../low-level-gpu/apple-m5-ultra-metal-bandwidth-occupancy-cliff.md>)
- [Unique-expert dedup: group tokens by expert, load each expert once](<./unique-expert-dedup-token-grouping.md>)

<!-- END GENERATED REFERENCES -->
