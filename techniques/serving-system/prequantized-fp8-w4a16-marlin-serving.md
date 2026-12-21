---
id: prequantized-fp8-w4a16-marlin-serving
name: Serving FP8 / W4A16 checkpoints with Marlin kernels on 48 GB cards
category: serving-system
secondary_categories:
  - quant-weights
  - gemm-gemv
summary: Train LoRA on Qwen3.8 27B's BF16 weights but serve the publisher's block-FP8 checkpoint
  (30.9 GB), and an experimental RedHatAI W4A16 checkpoint (19.45 GB), on 48 GB A6000/A40/L40S cards
  through vLLM's Marlin weight-only kernels, forcing a BF16 KV cache so Ampere keeps the
  FlashAttention backend instead of a FlashInfer JIT build.
hardware:
  - RTX A6000 (sm_86)
  - A40 (sm_86)
  - L40S (sm_89)
  - RTX 6000 Ada
  - RTX PRO 6000 Blackwell
  - H100 80GB
hardware_features:
  - Marlin mixed-input (weight-only) GEMM
  - FlashAttention BF16 KV
model_features:
  - "hybrid: 16 full-attention layers x 4 KV heads (64 KiB KV per token) plus 48 linear-attention
    layers"
  - vision tower kept in BF16
  - LoRA adapters trained on BF16
models:
  - Qwen3.8-27B
bottleneck: memory bandwidth
related:
  - marlin-w4a8-int8-activation
  - fp8-e4m3-kv-cache
  - on-demand-adapter-loading
  - prebaked-compile-cache-per-gpu
  - per-tensor-fp8-via-block-scaled-mma
  - text-only-checkpoint-drop-vision
projects:
  - project: other:bullettrain
    status: default
    date: 2026-10-07
    result: "vLLM 0.30, 64 concurrent, ~500-token prompts, 200 output tokens: A6000 308 tok/s ($0.478 /
      1M out), A40 260 tok/s, L40S 400 tok/s ($0.757 / 1M out)"
  - project: other:bullettrain
    status: experimental
    date: 2026-10-08
    result: unmeasured; library variant enabled, switches in only if it matches FP8 on quality with and
      without adapters
lineage:
  origin: Marlin mixed-precision kernels (IST-DASLab, Elias Frantar et al.) as integrated in vLLM;
    Qwen's own block-FP8 checkpoint; RedHatAI's W4A16 compressed-tensors checkpoint. Choosing
    publisher quant checkpoints for serving while training on BF16, and forcing BF16 KV, are Bullet
    Train decisions (Claude Code for the project team / Main Dev, 2026-10-07 to 10-08).
  credit:
    - IST-DASLab (Marlin)
    - vLLM project
    - Qwen team (Qwen3.8-27B-FP8)
    - RedHatAI (W4A16 checkpoint)
    - Claude Code for the project team (Bullet Train)
  confidence: medium
  source_urls:
    - https://github.com/IST-DASLab/marlin
---

## What it does

Qwen3.8 27B in BF16 is 55.6 GB, too large for the cheap 48 GB cards (RTX A6000, A40, L40S) with room for KV. Bullet
Train trains customers' LoRA adapters on the BF16 weights but serves the same base from a pre-quantized checkpoint
that the publisher or a known quantizer already made: Qwen's block-FP8 checkpoint (30.9 GB) as the default, and
RedHatAI's W4A16 checkpoint (19.45 GB) as an experimental variant. The adapters attach unchanged. On Ampere, which has
no FP8 tensor cores, vLLM runs both as weight-only quantization through its Marlin kernels.

## How it works

The library entry separates training weights from serving weights:

```yaml
hf: Qwen/Qwen3.8-27B                      # trained on these (BF16)
serve:
  kv_kib_per_token: 64                    # 16 full-attention layers x 4 KV heads x 256 x 2 x 2 bytes
  weights: {hf: Qwen/Qwen3.8-27B-FP8, revision: 017b9c7a..., bytes: 30.867e9}
  engine: {max_num_seqs: 64, max_loras: 4, max_model_len: 262144}
  gpu_memory_utilization: 0.95            # 0.92 when first added in [revision omitted]
```

The W4A16 variant is a separate entry (`variant_of: qwen3.8-27b`, `quant: W4A16`) that shares the base's adapters.
Its checkpoint declares an FP8 KV cache (`kv_cache_scheme`, per-tensor). On Ampere, FlashAttention has no FP8 KV, so
vLLM picked FlashInfer, which JIT-compiles its kernel with ninja, which the nodes lack. Adding
`--kv-cache-dtype bfloat16` keeps FlashAttention, matches the FP8 model's KV so a quality comparison isolates the
weight quantization, and needs no serving-env rebuild.

vLLM selects Marlin for FP8 weights on sm_86 (weights dequantized in the GEMM, activations in 16-bit) and for
W4A16 group-128 compressed-tensors weights. The 48 linear-attention layers carry no per-token KV, so 64 KiB per
token leaves room for 64 sequences on a 48 GB card.

## Why it fits the hardware and the model

Decode on these cards is memory-bandwidth-bound: going from 32 to 64 concurrent sequences added only 5-15%
throughput and doubled latency. Fewer weight bytes therefore translate almost directly into speed, which is why the
W4A16 variant was expected to give roughly twice the single-stream speed of FP8 on A40/A6000. FP8 tensor-core
paths on Ada (L40S) and Hopper exist, so the Ampere-specific gain is from Marlin weight-only. An adapter trained on
BF16 served correctly on FP8 (on a held-out ViGGO row it gave the expected answer where the base did not).

## Results

Bullet Train, 2026-10-08, vLLM 0.30, FP8 checkpoint, one pinned pod per GPU, `tools/bench_throughput.py --secs 180`,
~500-token prompts, exactly 200 output tokens, four adapter slots at rank 64, `--prefix-match-unit 16`, 95% of GPU
memory, only requests finished inside the window counted (selected rows; the doc also has A40 and L40S shared-prompt
and L40S 32-concurrency rows):

| GPU | $/h | Mode | Concurrency | Output tok/s | p50 s | $ per 1M output |
|---|---|---|---|---|---|---|
| RTX A6000 | 0.53 | base | 32 | 284 | 23.0 | 0.518 |
| RTX A6000 | 0.53 | base | 64 | 308 | 37.0 | 0.478 |
| RTX A6000 | 0.53 | 4 adapters | 64 | 248 | 43.5 | 0.594 |
| RTX A6000 | 0.53 | shared prompt | 64 | 352 | 34.4 | 0.418 |
| A40 | 0.49 | base | 64 | 260 | 47.8 | 0.524 |
| A40 | 0.49 | 4 adapters | 64 | 217 | 49.8 | 0.628 |
| L40S | 1.09 | base | 64 | 400 | 38.3 | 0.757 |
| L40S | 1.09 | 4 adapters | 64 | 343 | 44.1 | 0.882 |

The Ampere cards cost least per token; the L40S is about 35% faster per GPU at twice the price. Four mixed adapters
cost 14-20% of base throughput, and a shared ~400-token system prompt adds 3-14%. Cold starts: Modal L40S/H100
snapshot restores 33-52 s total (boot 3-7 s, the rest queue); RunPod pods 143-283 s. No W4A16 throughput or quality
numbers were recorded.

## Tradeoffs and pitfalls

- A checkpoint's declared KV dtype silently changes the attention backend. FP8 KV on Ampere means FlashInfer, which
  needs a JIT toolchain; set the KV dtype explicitly.
- Greedy base and adapter answers differed on 4 of 4 prompts on every GPU, so the adapter does change outputs on FP8
  (vLLM issue 49354 reports Qwen3.5/3.6 LoRAs that change nothing; not seen here).
- The W4A16 variant is gated on matching FP8 quality, base and with adapters; until measured it is a library entry,
  not the default.
- Modal L40S at $2.11/h needs about 85% utilization to cover the 27B at $2.00 per 1M output tokens; it is a
  cold-start bridge, not where steady traffic should run.
- Throughput numbers in earlier sections of the costs doc counted still-running requests at window end (about 7% high
  for small models); the 27B section counts only finished requests.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [IST-DASLab/marlin](<https://github.com/IST-DASLab/marlin>)

## Related techniques

- [Marlin W4A8 int4-weight x int8-activation GEMM with negative-scale fix](<../gemm-gemv/marlin-w4a8-int8-activation.md>)
- [FP8 E4M3 KV cache with per-head, per-tensor or block scaling](<../kv-cache/fp8-e4m3-kv-cache.md>)
- [On-demand LoRA adapter loading by reference with host LRU and off-thread loading](<./on-demand-adapter-loading.md>)
- [Prebaked torch.compile/Triton/FlashInfer/JIT caches per GPU and driver](<./prebaked-compile-cache-per-gpu.md>)
- [Per-tensor FP8 GEMM through the full-rate block-scaled MMA with unit scales](<../gemm-gemv/per-tensor-fp8-via-block-scaled-mma.md>)
- [Text-only checkpoint without vision tower weights](<./text-only-checkpoint-drop-vision.md>)

<!-- END GENERATED REFERENCES -->
