---
id: kivi-asymmetric-2bit-kv-cache
name: "KIVI: 2-bit KV cache, keys per-channel and values per-token"
category: kv-cache
secondary_categories:
  - numerics
  - quant-calibration
summary: "Quantize the key cache per-channel and the value cache per-token at 2 bits, keeping a
  small full-precision residual window for the newest tokens (group size 32, residual length 128,
  32 in the compressed variant). The paper reports 2.6x less peak memory including weights on
  Llama-2-7B, up to 4x larger batch, and 2.35x to 3.47x throughput on an A100 ShareGPT workload,
  with small accuracy changes on Llama and Mistral models."
hardware:
  - NVIDIA A100 80 GB (paper efficiency runs)
hardware_features:
  - dequantization fused into matmul (CUDA Q_MatMul)
  - group-wise quantization kernel in Triton
model_features:
  - multi-head attention (Llama-2, Mistral)
  - multi-query attention (Falcon-7B, needs 4-bit KIVI for accuracy)
  - quantization group size 32
  - full-precision residual window, 128 tokens (32 in the compressed variant)
models:
  - Llama-2-7B
  - Llama-2-13B
  - Llama-2-7B-Chat
  - Llama-2-13B-Chat
  - Falcon-7B
  - Mistral-7B
  - Mistral-7B-v0.2
  - Llama-3-8B-Instruct
  - LongChat-7B-v1.5
bottleneck: VRAM capacity
related:
  - int8-per-token-head-kv-cache
  - fp8-e4m3-kv-cache
  - kvarn-variance-normalized-kv
  - hadamard-lloyd-max-3bit-kv-codec
  - paged-kv-16-token-blocks-refcounted
projects:
  - project: other:kivi-paper
    status: experimental
    date: 2024-07-25
    result: "Published results only, not re-measured here: Llama-2-7B KIVI-2 CoQA 63.05 vs 63.88
      at 16-bit and GSM8K 12.74 vs 13.50; Llama-2-13B KIVI-2 GSM8K 20.77 vs 22.67; Mistral-7B
      KIVI-2 GSM8K 36.01 vs 38.36. LongBench average Llama2-7B 44.27 vs 44.52 at 16-bit. A100
      ShareGPT workload: 2.6x less peak memory on Llama-2-7B, up to 4x batch, 2.35x to 3.47x
      throughput."
lineage:
  origin: "KIVI (Liu et al., ICML 2024; arXiv 2402.02750v2). The asymmetric grouping follows the
    paper's distribution analysis: a few key channels carry large outliers, so per-channel
    grouping confines key error per channel, while values are consumed as a weighted mix over
    tokens, so per-token grouping confines value error per token."
  credit:
    - Zirui Liu
    - Jiayi Yuan
    - Hongye Jin
    - Shaochen Zhong
    - Zhaozhuo Xu
    - Vladimir Braverman
    - Beidi Chen
    - Xia Hu
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2402.02750
    - https://github.com/jy-yuan/KIVI
---

## What it does

KIVI stores the KV cache at 2 bits per element with asymmetric grouping: keys are quantized
per-channel (elements along the token dimension within one channel form a group) and values are
quantized per-token (elements along the channel dimension within one token form a group). The
newest tokens stay in full precision in a residual window (length 128 in the main setting, 32 in
the compressed variant). Group size is 32 in all of the paper's experiments.

The asymmetry is the point. In the paper's simulated 2-bit quantization on Llama-2-13B (CoQA,
group size 32), per-token for both K and V scores 52.93 against 66.37 at 16-bit, per-channel for
both collapses to 2.88, and the KIVI split (per-channel K, per-token V) reaches 63.53. The paper's
error analysis on the same model gives the reason in numbers: relative attention-score error for
quantized keys averages 47.00 per-token against 9.60 per-channel, while relative attention-output
error for quantized values averages 3.55 per-token against 49.89 per-channel.

## How it works

Streaming decode conflicts with per-channel key grouping, because a channel group spans tokens
that arrive one at a time. KIVI splits each cache into a grouped part and a residual part. New key
and value vectors land in the full-precision residual; once the residual reaches the residual
length, the oldest chunk is quantized (keys per-channel in groups of 32 tokens, values per-token)
and appended to the grouped part, and the residual restarts. Attention then runs as two tiled
matmuls, one over the quantized grouped cache and one over the full-precision residual, whose
logits concatenate. In prefill the exact KV tensors still pass to the next layers; only the
retained cache is quantized.

The paper's implementation fuses dequantization into matmul with a CUDA kernel and does the
group-wise quantization in Triton. It is built on Hugging Face Transformers and is compatible with
weight-only quantization.

## Why it fits the hardware and the model

At long context or large batch the cache, not the weights, sets memory: the paper cites OPT-175B
at batch 512 needing 1.2 TB of KV cache, 3.8 times the weights, and every decode step reloads the
whole cache. Cutting cache bytes 8x (16-bit to 2-bit, before scales and the residual window) cuts
both capacity pressure and per-step load traffic. The freed memory converts directly into batch:
the paper's A100 efficiency runs report up to 4x larger batch and 2.35x to 3.47x throughput on
ShareGPT-shaped workloads (average prompt 161 tokens, average output 338), growing with longer
contexts.

## Results

All numbers below are the paper's published results (arXiv 2402.02750v2), not re-measured here.

| Setting | Result |
|---|---|
| Llama-2-7B, LM-Eval (CoQA / TruthfulQA / GSM8K) | 16-bit 63.88 / 30.76 / 13.50; KIVI-2 63.05 / 33.95 / 12.74; KIVI-4 63.78 / 30.80 / 13.80 |
| Llama-2-13B, LM-Eval | 16-bit 66.37 / 29.53 / 22.67; KIVI-2 66.23 / 29.84 / 20.77; KIVI-4 66.38 / 29.49 / 23.65 |
| Mistral-7B, LM-Eval | 16-bit 67.40 / 30.45 / 38.36; KIVI-2 66.35 / 32.17 / 36.01; KIVI-4 66.95 / 30.49 / 37.30 |
| Falcon-7B, LM-Eval | 16-bit 59.83 / 23.20 / 4.55; KIVI-2 57.48 / 24.98 / 3.41; KIVI-4 59.67 / 22.58 / 4.47 |
| LongBench average (8 tasks) | Llama2-7B 44.52 at 16-bit, 44.27 KIVI-2; Mistral-7B 46.58, 45.85 KIVI-2; Falcon-7B 8.71, 7.95 KIVI-2 |
| Efficiency, Llama-2-7B on one A100 80 GB, ShareGPT workload | 2.6x less peak memory including weights, up to 4x larger batch, 2.35x to 3.47x throughput vs FP16 |
| Ablation, Llama2-13B GSM8K (residual 128) | group size 32 gives 20.77, 64 gives 21.00, 128 drops to 17.29 |
| Ablation, Llama2-13B GSM8K (group 32) | residual length 32 / 64 / 96 / 128 gives 20.62 / 19.86 / 20.55 / 20.77, no consistent pattern |

The paper also reports needle-in-a-haystack retrieval retained at 2-bit on Llama-3-8B-Instruct
and Mistral-7B-Instruct-v0.2.

## Tradeoffs and pitfalls

- The residual window is load-bearing. Fake 2-bit quantization with the same asymmetric grouping
  but no full-precision residual scores GSM8K 12.21 on Llama-2-13B, against 20.77 for KIVI and
  22.67 at 16-bit. Recent tokens matter most for hard generation steps.
- Falcon-7B is the cautionary case: multi-query attention has one KV head, so the cache is
  already compressed and 2-bit loses more (LongBench average 8.71 to 7.95); the paper uses KIVI-4
  there. Few KV heads means fewer elements to absorb grouping, the same capacity-versus-precision
  trade the [int8-per-token-head-kv-cache](<./int8-per-token-head-kv-cache.md>) entry measures for
  int8.
- Group size 128 measurably hurts GSM8K (17.29 against 20.77 at group 32 on Llama2-13B), so the
  default 32 is a real constraint at long context, where scale and zero-point storage per group
  also adds up.
- The published implementation is a research codebase on Transformers, not a paged serving engine.
  KIVI is orthogonal to paging in the paper's framing, but no measurement here covers how the
  grouped-plus-residual layout interacts with paged block allocation; treat that composition as
  unmeasured.
- Per-channel key grouping means a channel outlier inflates its own group's scale. That confines
  the damage to that channel, which is the mechanism, but channels with persistent outliers keep
  coarse resolution for every token in the group.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache](<https://arxiv.org/abs/2402.02750>)
- [jy-yuan/KIVI](<https://github.com/jy-yuan/KIVI>)

## Related techniques

- [INT8 KV cache with one scale per (position, head), chosen over NVFP4 by teacher KL](<./int8-per-token-head-kv-cache.md>)
- [FP8 E4M3 KV cache with per-head, per-tensor or block scaling](<./fp8-e4m3-kv-cache.md>)
- [KVarN KV cache: Hadamard rotation + iterative variance normalization, 4-bit keys / 2-bit values](<./kvarn-variance-normalized-kv.md>)
- [3-bit KV codec: signed Hadamard rotation + Lloyd-Max centroids with BF16 recent-token ring](<./hadamard-lloyd-max-3bit-kv-codec.md>)
- [Paged KV in immutable 16-token pages with a device page table and refcounted shared blocks](<./paged-kv-16-token-blocks-refcounted.md>)

<!-- END GENERATED REFERENCES -->
