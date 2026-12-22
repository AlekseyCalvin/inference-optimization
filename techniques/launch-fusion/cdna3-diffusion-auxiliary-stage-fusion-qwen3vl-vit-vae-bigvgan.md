---
id: cdna3-diffusion-auxiliary-stage-fusion-qwen3vl-vit-vae-bigvgan
name: "Eliminating auxiliary-stage bottlenecks in end-to-end diffusion engines on CDNA 3 (FP8 Qwen3-VL-32B, zero-padded D=72 MFMA ViT Video VAE, and GEMM Conv1d BigVGAN)"
category: launch-fusion
secondary_categories:
  - model-specific
  - attention-kernels
  - serving-system
summary: "Once the DiT backbone is heavily optimized on AMD MI325X (gfx942), auxiliary stages (32B VLM text/vision encoding, reference image encoding, 36-layer 3D ViT Video VAE, and 32 kHz BigVGAN Audio VAE) become 35-40% of end-to-end latency. Moving all 8 models into persistent 256 GiB HBM3E residency, converting Qwen3-VL-32B to ConvRot FP8 (4.39x: 342 -> 77.9 ms), zero-padding D=72 -> 80 (ND=5) for 16x16x16 BF16 MFMA attention + FP8 ViT blocks + fused embedder in the 3D Video VAE (2.04 -> 1.47 s; ref encode 2.58x: 242 -> 93.6 ms), and lowering BigVGAN Conv1d to BF16 GEMM (4.60x: 169 -> 36.8 ms) cut full Krea 2 + MiniMax-H3 5.17 s E2E HTTP wall time to 14.55 s."
hardware:
  - AMD Instinct MI325X (gfx942, CDNA3, 304 CUs, 256 GiB HBM3E)
hardware_features:
  - 256 GiB HBM3E (8-model simultaneous residency, ~87 GB used)
  - MFMA 16x16x16 BF16 with zero-padded head dim D=72 -> 80 (ND=5)
  - hipBLASLt FP8 OUTER_VEC_32F and BF16 im2col GEMM
  - NHWC BF16 Conv2d/Conv3d
model_features:
  - 36-layer 3D ViT Video VAE with non-power-of-two head dim D=72 (MiniMax-H3)
  - 27L Vision + 50L LM Qwen3-VL-32B prompt/ref encoder
  - BigVGAN 32 kHz stereo audio vocoder (multi-kernel Conv1d + Snake)
  - Wan 2.1 image VAE (Krea-2-14B)
models:
  - MiniMax-H3-31B
  - Krea-2-14B
  - Qwen3-VL-32B
  - Qwen3-VL-4B
bottleneck: memory bandwidth
related:
  - cdna3-fp8-mfma32-flashattention-v-exp-sched-barrier
  - convrot-int8-to-cdna3-fp8-and-prerotated-lora-bypass
  - hipblaslt-large-m-32bit-stride-chunking-and-beta1-lora-pretune
  - cuda-graph-streaming-audio-codec
  - amd-mfma-attention-transposed-scores
projects:
  - project: difx
    status: default
    date: 2026-12-21
    result: "MI325X (gfx942), always-resident difx-server: Qwen3-VL-32B 342 -> 77.9 ms (4.39x); Ref Image Encode 242 -> 93.6 ms (2.58x, FP32 bit-exact); H3 36L 3D ViT Video VAE (124f 1024x576) 2,039 -> 1,473 ms (1.39x); BigVGAN 32 kHz stereo Audio VAE 169 -> 36.8 ms (4.60x); Wan 2.1 VAE (1024x576) 37.2 ms; full Krea 2 (0.653 s) + MiniMax-H3 5.17 s (13.25 s) = 13.91 s pure inference, 14.55 s live HTTP E2E wall clock (5.22x vs ~76 s baseline)"
lineage:
  origin: "End-to-end profiling and auxiliary-stage kernel rewrites in difx on MI325X across Waves 2-7F."
  credit:
    - difx contributors
  confidence: high
  source_urls: []
---

## What it does

Amdahl's law hits diffusion engines hard once the DiT denoiser is optimized: in a `ref2va` pipeline, when an 8-step DiT drops from ~55 s to ~11.6 s, the "auxiliary" stages (loading models, 32B VLM vision+text encoding, reference-image VAE encoding, 36-layer 3D ViT Video VAE decoding, and 32 kHz BigVGAN stereo audio decoding) dominate nearly 40% of wall time if left in naive BF16/FP32 kernels or unloaded between requests.

This technique eliminates auxiliary bottlenecks across the entire stack on MI325X (`gfx942`), cutting non-DiT inference time on a 5.17 s `1024x576` `ref2va` job to **1.68 s total** (`77.9 ms` VLM + `93.6 ms` ref encode + `3.4 ms` refiner + `1,473 ms` 3D ViT VAE + `36.8 ms` BigVGAN) and full Krea 2 + H3 live HTTP wall time to **14.55 s**.

## How it works

1. **8-model simultaneous HBM3E residency:**
   - MI325X's 256 GiB HBM3E holds the entire Krea 2 + MiniMax-H3 stack simultaneously (`Qwen3-VL-4B`, `Krea 2 FP8 + Turbo LoRA`, `Wan 2.1 VAE`, `Qwen3-VL-32B ConvRot FP8`, `MiniMax-H3 Ref2VA ConvRot FP8 + Turbo LoRA`, `H3 36L 3D ViT Video VAE`, `BigVGAN Audio VAE`, and `H3 3D Latent Upscaler`) in **87.0 GB** (`187.6 GB` free, `11.1 s` cold boot), eliminating all per-request model swap/reload latency.
2. **Zero-padded `D = 72 -> 80` (`ND = 5`) 16x16x16 BF16 MFMA attention + FP8 ViT blocks for H3's 36-layer 3D Video VAE:**
   - MiniMax-H3's 3D Video VAE uses a 36-layer ViT with an awkward non-power-of-two head dimension **`D = 72`** (not divisible by 16), which previously forced a fallback to scalar generic FlashAttention.
   - `flash_attn_mfma_d72_bf16` zero-pads dims `72..79` in registers/LDS so the dot products run on exact `ND = 5` (`5 x 16 = 80`) `16x16x16` BF16 MFMAs (~10x faster than scalar generic FA with zero numerical error).
   - Converting the 36 ViT linear layers to row-wise FP8 (`OUTER_VEC_32F`) with 128-aligned batched spatial tiles (`27,008` rows) and fusing the patch embedder cut 124-frame `1024x576` decode from **2,039 ms -> 1,473 ms** (and 362-frame `1440x832` `1.20 MP` decode to **9.55 s**).
3. **Qwen3-VL-32B ConvRot FP8 + Vision ViT optimization:**
   - Converting Qwen3-VL-32B's 50 LM layers from ConvRot INT8 to native FP8 `e4m3fnuz` (`OUTER_VEC_32F`) alongside fused RMSNorm/RoPE cut 27L vision + 50L LM prompt/ref encoding **4.39x** (`342 ms -> 77.9 ms`).
4. **BigVGAN 32 kHz stereo Audio VAE via im2col + BF16/FP32 GEMM Conv1d + fused Snake:**
   - Naive direct `Conv1d` kernels underutilize CDNA 3's matrix engines across BigVGAN's multi-receptive-field residual blocks (`k = 3, 7, 11`).
   - Lowering `Conv1d` and transposed `Conv1d` to coalesced `im2col` + `hipBLASLt` GEMM (`notune` heuristic path for one-shot shapes) with fused periodic Snake activation cut 5.17 s stereo audio decoding **4.60x** (`169 ms -> 36.8 ms`; 15.08 s stereo in `125 ms`).
5. **FP32 bit-exact Reference Image Encode (`EncoderFCN3D`) & NHWC Wan 2.1 VAE:**
   - Converting `EncoderFCN3D`'s 3D convolutions to coalesced GEMM cut reference image encoding **2.58x** (`242 ms -> 93.6 ms`) while staying 100% FP32 bit-exact (critical because reference latents condition every DiT step).
   - Running Wan 2.1 VAE in NHWC BF16 `hipBLASLt` GEMM decoded `1024x576` Krea 2 images in **37.2 ms**.

## Why it fits the hardware and the model

CDNA 3 (`gfx942`) has massive matrix compute (950+ TFLOPS BF16, 1.9+ PFLOPS FP8) and 256 GiB of high-bandwidth HBM3E, but scalar SIMT paths (like generic `D = 72` attention or direct Conv1d) leave >95% of the die idle. Zero-padding awkward head dimensions (`72 -> 80`) to hit MFMA tile widths and lowering 1D/2D/3D convolutions to `hipBLASLt` GEMMs brings every auxiliary stage onto the same tensor-core pipeline as the DiT.

## Results

Measured on 1x AMD Instinct MI325X (`gfx942`, 256 GiB HBM3E) in live always-resident `difx-server`:

| Pipeline Component | Before (unoptimized / Wave 6) | After (Wave 7F) | Speedup |
|---|---:|---:|---:|
| **Qwen3-VL-32B** (27L Vision + 50L LM, prompt + ref) | `342 ms` | **`77.9 ms`** | **4.39x** |
| **Ref Image Encode** (`EncoderFCN3D`, 100% FP32 bit-exact) | `242 ms` | **`93.6 ms`** | **2.58x** |
| **H3 36L 3D ViT Video VAE** (`124f`, `1024x576`) | `2,039 ms` | **`1,472.9 ms`** | **1.39x** |
| **BigVGAN 32 kHz Stereo Audio VAE** (`5.17 s` stereo) | `169 ms` | **`36.8 ms`** | **4.60x** |
| **Wan 2.1 VAE** (`1024x576` NHWC BF16) | `94.5 ms` (cold) | **`37.2 ms`** (warm) | **2.54x** |
| **Krea 2 14B total** (`1024x576`, 8 steps) | `5.86 s` (baseline) | **`0.653 s`** (`0.72 s` incl. PNG) | **8.97x** |
| **MiniMax-H3 `ref2va` total** (`1024x576`, `124f`, 8 steps) | `60.42 s` (baseline) | **`13.25 s`** (`13.79 s` incl. FFmpeg) | **4.56x** |
| **Full `krea2_to_h3` live HTTP E2E** | `~76 s` | **`14.55 s`** | **5.22x** |

## Tradeoffs and pitfalls

- **Keep reference image encoding in FP32:** Quantizing `EncoderFCN3D` to BF16/FP8 saves <40 ms but subtly shifts reference image latents that every DiT attention layer reads as clean conditioning (`t_ref = 0.999`). Keeping ref encode FP32 GEMM gave 2.58x speedup with zero identity drift.
- **Do not auto-tune one-shot VAE/vocoder GEMMs:** BigVGAN and 3D Conv layers have many distinct small-M shapes that execute once per video. Always route them through `notune` (`allow_tune = false`) heuristic selection so first-request latency does not pay seconds of algorithm search.
- **Zero-padding `D = 72 -> 80` must zero both Q and K pads:** Zeroing dims `72..79` in both `sQ`/`q_reg` and `sK` guarantees exact inner products while preventing uninitialized LDS/register garbage from corrupting attention logits.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [CDNA 3 (gfx942) 32x32x16 FP8 FlashAttention (953 TFLOPS) with hardware v_exp_f32, sched_group_barrier, direct head-major Q8, and XCD-swizzled sparse MFMA tail](<../attention-kernels/cdna3-fp8-mfma32-flashattention-v-exp-sched-barrier.md>)
- [Load-time ConvRot INT8-to-FP8 (e4m3fnuz) conversion with 127/240 scale remap and orthogonally pre-rotated BF16 LoRA bypass on CDNA 3](<../quant-weights/convrot-int8-to-cdna3-fp8-and-prerotated-lora-bypass.md>)
- [hipBLASLt CDNA 3 traps for large-M diffusion: 32-bit 4 GB Tensile stride chunking, cached descriptors, 512 MiB workspace tuning, and scratch-safe beta=1 LoRA pre-tuning](<../gemm-gemv/hipblaslt-large-m-32bit-stride-chunking-and-beta1-lora-pretune.md>)
- [Streaming audio codec as Triton kernels replayed from CUDA graphs](<../model-specific/cuda-graph-streaming-audio-codec.md>)
- [MFMA attention on AMD with transposed scores (S^T = K Q^T)](<../attention-kernels/amd-mfma-attention-transposed-scores.md>)

<!-- END GENERATED REFERENCES -->
