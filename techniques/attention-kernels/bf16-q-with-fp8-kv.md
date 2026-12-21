---
id: bf16-q-with-fp8-kv
name: Keep Q in BF16 with an FP8 KV cache instead of quantizing Q to FP8
category: attention-kernels
secondary_categories:
  - numerics
  - kv-cache
summary: "With an FP8 (E4M3) KV cache, decode attention can keep the query in BF16/FP32 and
  dequantize K and V inside the kernel (folding per-token scales into the dot product and the
  softmax weight) instead of quantizing Q to FP8 so both QK^T operands are FP8; vLLM PR #67246
  measured this FlashInfer path +12% faster than FA3's FP8-Q decode on H100 with higher precision,
  and pocket-engine's paged decode already works this way."
hardware:
  - H100 (sm_90a)
  - RTX 5090 (sm_120a)
hardware_features:
  - FP8 E4M3 storage
  - in-register E4M3 -> FP32 unpack
  - BF16/FP16 mma.sync or FP32 FMA for decode
model_features:
  - FP8 E4M3 paged KV cache with per-token-head scales
  - GQA decode (q_len 1 or small verify blocks)
models:
  - Muse Spark Open 816B-A42B NVFP4 (considered)
  - Qwen3-8B (vLLM PR measurement)
  - Qwen3.5 0.8B-9B and Qwen3.8-27B (pocket-engine)
bottleneck: memory bandwidth
related:
  - fp8-e4m3-kv-cache
  - fp8-wgmma-attention-sm90
  - match-reference-rounding-points
  - emulate-reference-precision-without-native-format
  - gqa-packed-decode-attention
  - custom-paged-verify-attention-dflash
  - int8-gqa-decode-attention
projects:
  - project: muse-serving
    status: planned
    date: 2026-11-14
    result: unmeasured; ranked low priority because the Muse verify attention was already a custom fused
      kernel
  - project: pocket-engine
    status: default
    date: 2026-10-12
    result: "FP8 KV on RTX 5090: 1.97x the tokens (7,522 vs 3,818 blocks for Qwen3.5-9B), short-context
      throughput unchanged; 9B agrees with Transformers on 281 of 288 picks over 3,300-token prompts
      (284 with bf16 cache)"
lineage:
  origin: "vLLM PR #67246 (open as of 2026-11-14): on SM90 with an FP8 KV cache FA3 quantizes Q to
    FP8; the PR prefers FlashInfer's XQA decode, which keeps Q in BF16. pocket-engine's
    dequantize-in-kernel decode was written independently (project contributors, Oct 2026)."
  credit:
    - "vLLM contributors (PR #67246)"
    - FlashInfer (flashinfer-ai)
    - project contributors (pocket-engine)
  confidence: high
  source_urls:
    - https://github.com/flashinfer-ai/flashinfer
    - https://github.com/vllm-project/vllm/pull/67246
---

## What it does

When the KV cache is stored in FP8 E4M3, an attention kernel can compute QK^T in one of two ways. FA3 on Hopper
quantizes Q to FP8 too, so both operands are FP8 and the QK^T product runs on FP8 wgmma (QGMMA). The alternative keeps
Q in BF16 (or FP32) and converts each K and V element from E4M3 inside the kernel, so only the cache storage is FP8.
At decode, where attention is bound by reading the cache and the math is small, the second way loses no speed and
keeps the query exact. vLLM PR [#67246](<https://github.com/vllm-project/vllm/pull/67246>) measured it faster on H100: FlashInfer's XQA decode with BF16 Q gave +12.05%
output tokens/s over FA3's FP8-Q path on Qwen3-8B, and made repeated runs agree more often.

## How it works

FP8 KV is stored as E4M3 values plus a scale. Keeping Q in high precision means the kernel:

1. Loads Q once into registers in BF16 or FP32 (pocket-engine multiplies it by the softmax scale in FP32).
2. For each key, loads the 8-bit K row and unpacks it to FP32 or BF16 in registers (`unpack8_e4m3` in pocket-engine;
   our sources do not say how FlashInfer's XQA decode does the conversion).
3. Computes the dot product in FP32 and multiplies by the key's scale afterwards, which is exact because the scale is
   constant per (token, head): `d = (q . k_e4m3) * kscale[slot, head]`.
4. Folds the value scale into the softmax weight the same way: `acc += (p * vscale) * v_e4m3`.

In pocket-engine (`--kv-fp8`, commit [revision omitted]) the kernel that applies RoPE writes K and V as E4M3 with an FP32 scale per
token and head (amax / 448). A token and head take 260 bytes instead of 512. Paged decode reads 8 bytes per lane.

## Why it fits the hardware and the model

Decode attention reads every cached key once per step and does 2 FLOPs per byte or so; its time is the cache read.
FP8 storage halves those bytes, which is the whole gain, and the conversion to 16 or 32 bits costs a few ALU
instructions per element that hide under memory latency. Quantizing Q to FP8 buys nothing at decode (Q is tiny and
the MMA is not the bottleneck) but adds rounding error to every score. For prefill the trade reverses: QK^T is
compute-bound and FP8 MMA is twice the BF16 rate, so FP8 Q is likely faster there (the Muse research row notes "for
prefill, BF16 Q is likely slower").

## Results

| project | conditions | result |
|---|---|---|
| vLLM PR [#67246](<https://github.com/vllm-project/vllm/pull/67246>) (external) | Qwen3-8B, H100, FP8 KV decode | +12.05% output tok/s vs FA3 FP8-Q; identical outputs across 2 runs 137/256 -> 252/256 |
| pocket-engine ([revision omitted]) | RTX 5090, Qwen3.5-9B | cache holds 1.97x the tokens (7,522 vs 3,818 blocks); short-context throughput unchanged |
| pocket-engine ([revision omitted]) | Qwen3.5-9B, 3,300-token prompts | 281 of 288 greedy picks agree with Transformers (284 with a bf16 cache), median log-prob difference 0.0007; 2B 285 of 288 either way |
| pocket-engine ([revision omitted]) | RTX 5090 | Qwen3.8-27B Q4_K_M fits a 32,768-token context, which a bf16 cache cannot |
| muse-serving | not built | ranked low: the Muse verify attention was already custom and fused |

## Tradeoffs and pitfalls

- Higher precision is not the same as matching stock. The vLLM PR's outputs differ from stock FA3's. In the Muse
  serving work, the first fused verify attention rounded Q/K from FP32 to E4M3 at different points than stock and was
  rejected at 4-6% relative L2 against stock; the kept version reproduces FA3's rounding points. If a reference
  comparison is the gate, match its precision choice, not the best one (see [match-reference-rounding-points](<../numerics/match-reference-rounding-points.md>)).
- For prefill and long verify blocks the QK^T product becomes compute-bound and FP8 MMA can win; decide per phase.
- Apply the per-token scale after the dot product, not by dequantizing K into memory, or the bandwidth gain is lost.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [flashinfer-ai/flashinfer](<https://github.com/flashinfer-ai/flashinfer>)
- [\[Perf\]\[Attention\] Prefer FlashInfer for FP8 KV cache on Hopper](<https://github.com/vllm-project/vllm/pull/67246>)

## Related techniques

- [FP8 E4M3 KV cache with per-head, per-tensor or block scaling](<../kv-cache/fp8-e4m3-kv-cache.md>)
- [FP8 attention on Hopper via wgmma (QGMMA), not emulated FP8 mma.sync](<./fp8-wgmma-attention-sm90.md>)
- [Matching the reference engine's rounding points (SGLang/FA3/Marlin)](<../numerics/match-reference-rounding-points.md>)
- [Emulating the reference model's FP8/bf16 rounding on GPUs that lack the format](<../numerics/emulate-reference-precision-without-native-format.md>)
- [GQA row packing in decode/verify attention so each KV row is read once](<./gqa-packed-decode-attention.md>)
- [Custom paged verify attention replacing stock FA3 for DFlash block verify](<./custom-paged-verify-attention-dflash.md>)
- [INT8 QK and PV GQA decode attention](<./int8-gqa-decode-attention.md>)

<!-- END GENERATED REFERENCES -->
