---
id: fp8-block-scaled-cublaslt
name: FP8 W8A8 with block scales on cuBLASLt (Hopper 128x128, Blackwell MXFP8)
category: quant-weights
secondary_categories:
  - gemm-gemv
  - launch-fusion
summary: "Run FP8 layers as E4M3 weights times E4M3 activations through cuBLASLt's block-scaled
  modes: on Hopper the checkpoint's 128x128 weight tiles with per-128 activation scales as stored,
  on Blackwell MXFP8 with a power-of-two scale per 32 converted at load; activations are quantized
  inside the kernels that produce them, so FP8 adds no pass and stays graph-capturable."
hardware:
  - H100 (sm_90a)
  - H200 (sm_90a)
  - B200 (sm_100a)
  - RTX 5090 (sm_120a)
hardware_features:
  - FP8 E4M3 tensor cores
  - cuBLASLt scale modes BLK128x128_32F / VEC128_32F (Hopper) and VEC32_UE8M0 (Blackwell)
  - CUDA graphs
model_features:
  - Qwen FP8 checkpoints with 128x128 block scales (weight_scale_inv) and modules_to_not_convert
  - Gated DeltaNet output norm and gated attention output as FP8 producers
models:
  - Qwen3.8-27B-FP8
  - Qwen3.5-27B-FP8
  - Qwen3.5 0.8B-9B (--fp8)
bottleneck: memory bandwidth
related:
  - producer-epilogue-activation-quant
  - batch-invariant-gemm-numerics
  - batch-invariance-score-test
  - cublaslt-offline-algorithm-search
  - per-tensor-fp8-via-block-scaled-mma
  - fp8-block-scale-dequant-reference-pitfall
  - fp8-block-scaled-projection-exact-order-gemv
  - fp8-weight-only-pow2-row-scales-amd
  - e2m1-to-e4m3-exact-upconvert
  - fp8-e4m3-kv-cache
  - pad-m-to-dodge-cublas-cliff
projects:
  - project: pocket-engine
    status: opt-in
    date: 2026-10-12
    result: "Qwen3.8-27B-FP8 on an H100: 1,107 tok/s at 64 in flight vs 898 bf16, 142 requests fit vs
      63; later 1,380 vs vLLM 0.31.0's 1,299. Qwen3.5-9B --fp8 on an RTX 5090: 2,508 vs 1,519 tok/s.
      Accuracy 209/213, 215/217, 213/220 top-1 picks vs Transformers."
lineage:
  origin: 128x128 block-scaled FP8 weights come from DeepSeek's FP8 recipe (DeepSeek-V3 / DeepGEMM)
    and are how Qwen publishes its FP8 checkpoints; MXFP8 (E8M0 scale per 32) is the OCP
    Microscaling format; the GEMMs are NVIDIA cuBLASLt's block-scaled modes. The engine integration
    (fused activation quantization, Hopper row padding, Blackwell conversion) is pocket-engine's.
  credit:
    - DeepSeek (block-scaled FP8, DeepGEMM)
    - Qwen team (FP8 checkpoints)
    - OCP Microscaling (MXFP8)
    - NVIDIA (cuBLASLt)
    - project contributors (pocket-engine sessions)
  confidence: medium
  source_urls:
    - https://github.com/deepseek-ai/DeepGEMM
---

## What it does

pocket-engine serves Qwen3.5 / Qwen3.8 models on rented H100, H200, B200 and local RTX 5090 GPUs. Its FP8 mode stores
weights as E4M3 with block scales and also quantizes activations to E4M3, then runs every FP8 linear layer as a
block-scaled W8A8 GEMM in cuBLASLt. Against BF16 that halves weight bytes (the decode is bandwidth-bound) and frees
memory for KV cache and linear-attention state, which is what lets more 27B requests run at once on an 80 GB card.
FP8 is opt-in: either Qwen's published FP8 checkpoint, or any BF16 checkpoint with `--fp8`, quantized on the GPU at
load.

## How it works

**Two scale layouts, one per architecture** (`Fp8Mode` in `src/gpu.rs`):

| Mode | Weights | Activations | cuBLASLt scale modes (A, B) | Used on |
|---|---|---|---|---|
| `Block128` | f32 scale per 128 x 128 tile, [N/128][K/128] row-major (Qwen's `weight_scale_inv` layout) | f32 scale per 128 values of a row, K-block major (`act128_index`) | BLK128x128_32F (5), VEC128_32F (4) | Hopper |
| `Mx32` | E8M0 (power-of-two) scale per 32 values of a row | same | VEC32_UE8M0 (2), VEC32_UE8M0 (2) | Blackwell |

Scales for Mx32 live in cuBLASLt's tiled layout of 128 x 4 tiles: `mx_index(r, kb, KB) = ((r/128) * ceil(KB/4) +
kb/4) * 512 + (r%32) * 16 + ((r%128)/32) * 4 + kb%4`. The plan uses transA = T, transB = N, FP32 compute and
FP32 scale type.

**Weights.**
- Qwen FP8 checkpoints load as stored on Hopper. Layers listed in `modules_to_not_convert` stay BF16.
- Blackwell's cuBLASLt exposes only MXFP8 for this, so `fp8_block_to_mx` converts each 32-value block: dequantize with
  the 128x128 tile scale, take the block's absmax, pick the smallest exponent e with amax / 2^e <= 448 (`mx_exp`),
  requantize to E4M3. This is a re-rounding step, not exact.
- `--fp8` on a BF16 checkpoint quantizes at load: `fp8_weights_block` (one 256-thread block per 128 x 128 tile, scale
  = absmax / 448) for Hopper, `fp8_weights_mx` (one thread per row and 32-block) for Blackwell.

**Activations, quantized where they are produced.** RMSNorm, SiLU-and-multiply, the gated delta rule's output norm
and the gated attention output each write an FP8 copy plus scales in the same kernel (`quant8`), so no extra pass is
added. `quant8` takes 8 values per lane; a scale group spans 16 lanes (Block128: 128 values) or 4 lanes (Mx32: 32
values), reduced with `__shfl_xor_sync`. Block128 scale = absmax / 448; Mx32 uses `mx_exp` and stores 127 + e.
`fp8_activations` covers inputs no producer kernel quantizes.

**Hopper row padding.** Hopper's block-scaled FP8 GEMM needs M (token rows) to be a multiple of 4. `fp8_rows` pads
to the next multiple of 4; the extra rows read stale inputs and write output rows the step does not use, and every
activation buffer is sized to allow it. Mx32 runs the exact row count.

**Graphs and tuning.** Steps stay free of allocation and host synchronization, so FP8 decode runs inside CUDA graphs.
Per-GPU tuning tables pick cuBLASLt algorithms per FP8 shape (see [cublaslt-offline-algorithm-search](<../gemm-gemv/cublaslt-offline-algorithm-search.md>)).

## Why it fits the hardware and the model

FP8 tensor cores run at twice the BF16 rate on Hopper and Blackwell, and at decode the step is weight-bandwidth bound,
so halving weight bytes is the main win at low concurrency; at high concurrency the freed memory matters as much,
because Qwen3.5 / 3.8's Gated DeltaNet state and KV cache take memory per request. Using the checkpoint's own
128x128 tiles on Hopper avoids any requantization, and per-128 or per-32 activation scales keep E4M3 activations
accurate enough. Qwen's FP8 checkpoints already exclude sensitive modules, which pocket-engine keeps in BF16.

## Results

| Model / hardware | Conditions | BF16 | FP8 |
|---|---|---:|---:|
| Qwen3.8-27B-FP8, H100 | 64 in flight | 898 tok/s, 63 requests fit | 1,107 tok/s, 142 requests fit |
| Qwen3.8-27B-FP8, H100 (benchmarks table, after the Oct 13 linear-attention changes) | 64 in flight, vs vLLM 0.31.0 `--quantization fp8` | | 1,380 tok/s vs vLLM 1,299 (burst 64: 1,096 vs 1,093; TTFT p50 at 64: 0.096 s vs 0.249 s) |
| Qwen3.5-9B `--fp8`, RTX 5090 | 64 in flight | 1,519 tok/s | 2,508 tok/s |

Accuracy, top-1 agreement with Transformers on the same bf16 references (median and p95 log-prob difference): Qwen3.8-27B-FP8
checkpoint 209 of 213 (0.0009, 0.088), plus 91 of 91 on images; Qwen3.5-27B-FP8 checkpoint 215 of 217 (0.0003,
0.066); Qwen3.5-9B `--fp8` 213 of 220 (0.0011, 0.16). Receipts: `docs/receipts/fp8.json`.

## Tradeoffs and pitfalls

- **FP8 magnifies last-bit differences between GEMM kernels.** cuBLASLt picks different kernels by batch size, and
  with FP8 the outputs for the same request differ more between batch sizes than in BF16. pocket-engine's batching
  check therefore compares scores alone vs batched, and the sampler check judges each draw against its own row's
  probabilities.
- **Pinning GEMM algorithms did not make FP8 batch-invariant.** The remaining BF16 GEMMs still vary with batch size;
  the attempt was reverted. vLLM does not guarantee batch invariance here either.
- **Blackwell conversion re-rounds.** Turning 128x128 f32 tile scales into power-of-two per-32 scales requantizes the
  E4M3 values; the Blackwell path is not bit-identical to the checkpoint.
- **Hopper needs rows padded to 4** and every activation buffer sized for the padding.
- **Comparing against vLLM:** vLLM's FlashInfer DeepGEMM FP8 cubin was missing in its image during the comparison,
  so vLLM ran with `VLLM_BLOCKSCALE_FP8_GEMM_FLASHINFER=0` (and `--max-num-seqs 256`).
- **GPU tests need their own bar.** The suite takes `POCKET_ENGINE_FP8=1` and holds FP8 to a quantized tolerance.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [deepseek-ai/DeepGEMM](<https://github.com/deepseek-ai/DeepGEMM>)

## Related techniques

- [Producer kernels emit the next GEMV's quantized activations](<../launch-fusion/producer-epilogue-activation-quant.md>)
- [Batch-invariant GEMM numerics (fixed shapes, pinned algorithms)](<../numerics/batch-invariant-gemm-numerics.md>)
- [Batching tests compare log-probs alone vs in a batch](<../methodology/batch-invariance-score-test.md>)
- [Offline exhaustive cuBLASLt algorithm search and pinned per-shape plans](<../gemm-gemv/cublaslt-offline-algorithm-search.md>)
- [Per-tensor FP8 GEMM through the full-rate block-scaled MMA with unit scales](<../gemm-gemv/per-tensor-fp8-via-block-scaled-mma.md>)
- [Apply FP8 block scales when running reference code on raw checkpoints](<../model-specific/fp8-block-scale-dequant-reference-pitfall.md>)
- [FP8 block-scaled projection weights with an order-preserving GEMV](<./fp8-block-scaled-projection-exact-order-gemv.md>)
- [FP8 weight-only with power-of-two per-row scales on AMD](<./fp8-weight-only-pow2-row-scales-amd.md>)
- [Exact E2M1 to E4M3 upconversion via bit construction + cvt](<./e2m1-to-e4m3-exact-upconvert.md>)
- [FP8 E4M3 KV cache with per-head, per-tensor or block scaling](<../kv-cache/fp8-e4m3-kv-cache.md>)
- [Pad tiny-M GEMMs to dodge a cuBLAS kernel-selection cliff](<../gemm-gemv/pad-m-to-dodge-cublas-cliff.md>)

<!-- END GENERATED REFERENCES -->
