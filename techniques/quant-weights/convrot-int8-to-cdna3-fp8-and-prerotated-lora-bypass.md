---
id: convrot-int8-to-cdna3-fp8-and-prerotated-lora-bypass
name: "Load-time ConvRot INT8-to-FP8 (e4m3fnuz) conversion with 127/240 scale remap and orthogonally pre-rotated BF16 LoRA bypass on CDNA 3"
category: quant-weights
secondary_categories:
  - gemm-gemv
  - numerics
summary: "On AMD MI325X (gfx942), converting existing ConvRot INT8 (group-256 regular Hadamard) checkpoints to native FP8 e4m3fnuz at load time by rescaling weight scales by 127/240 unlocks 1,839-1,968 TFLOPS hipBLASLt OUTER_VEC_32F GEMMs (6x faster than INT8 hipblasGemmEx) with zero recalibration; keeping LoRA weights unmerged in BF16 and pre-rotating lora_A once at load time (A_rot = A @ H_256) shares the already-rotated FP8 activation, supports live per-request LoRA strength scaling, and avoids the 32 kHz audio degradation observed when fusing LoRA into FP8 weights."
hardware:
  - AMD Instinct MI325X (gfx942, CDNA3, 304 CUs, 256 GiB HBM3E)
hardware_features:
  - FP8 e4m3fnuz Tensor Cores
  - hipBLASLt HIPBLASLT_MATMUL_MATRIX_SCALE_OUTER_VEC_32F
  - orthogonal ConvRot group-256 Hadamard transform
model_features:
  - ConvRot INT8 (group-256 regular Hadamard) DiT and VLM checkpoints
  - rank-64 to rank-384 LoRA adapters (backbone and token_refiner)
  - joint video + 32 kHz stereo audio diffusion
models:
  - MiniMax-H3-31B
  - Qwen3-VL-32B
  - Krea-2-14B
bottleneck: compute
related:
  - fp8-ocp-e4m3-vs-fnuz-on-amd
  - metal4-nax-int8-convrot-dit-gemm-and-lowrank-h64
  - cdna3-dpp-hadamard-h256-and-1group-per-block-dit-fusion
  - hipblaslt-large-m-32bit-stride-chunking-and-beta1-lora-pretune
  - amd-native-lora-decode-kernels
projects:
  - project: difx
    status: default
    date: 2026-12-21
    result: "MI325X (gfx942): ConvRot INT8 -> FP8 e4m3fnuz OUTER_VEC_32F GEMMs hit 1,839-1,968 TFLOPS (~6x faster than INT8 hipblasGemmEx); helped cut MiniMax-H3 5.17s ref2va from 60.42 s -> 13.25 s and Qwen3-VL-32B text encoding 4.39x (342 ms -> 77.9 ms); orthogonal A_rot = A @ H_256 BF16 bypass preserved pristine 32 kHz stereo audio and live per-request LoRA strength (0.0 / 0.85 / 1.0) where load-time FP8 LoRA weight merging degraded audio fidelity"
lineage:
  origin: "Original load-time INT8-to-FNUZ conversion and orthogonal pre-rotated BF16 LoRA bypass developed in difx for running existing ComfyUI ConvRot INT8 checkpoints natively on AMD CDNA 3 FP8 Tensor Cores."
  credit:
    - difx contributors
  confidence: high
  source_urls: []
---

## What it does

Many diffusion and VLM checkpoints are distributed in ConvRot INT8 (`comfy_quant`, group-256 regular Hadamard rotated weights with per-output-channel FP32 scales). On AMD CDNA 3 (`gfx942`), INT8 GEMM (`hipblasGemmEx` / `I8 -> I32`) is dramatically slower than native FP8 `e4m3fnuz` GEMM with `hipBLASLt` `HIPBLASLT_MATMUL_MATRIX_SCALE_OUTER_VEC_32F`, which fuses per-row activation scales and per-column weight scales inside the epilogue at **1,839–1,968 TFLOPS**.

This technique converts ConvRot INT8 weights to `e4m3fnuz` once on GPU at load time with an exact `127 / 240` scale remap (zero recalibration, zero offline re-quantization), and pairs it with **orthogonally pre-rotated BF16 runtime LoRA bypass** (`A_rot = A @ H_256`) so LoRA layers reuse the exact same rotated BF16 activation without degrading audio fidelity or losing dynamic strength control.

## How it works

1. **Zero-recalibration ConvRot INT8 -> FP8 `e4m3fnuz` load conversion:**
   - Every INT8 weight `q in [-127, 127]` represents `w = q * s_i8`.
   - On GPU at load time, a single pass (`convert_i8_to_fp8_e4m3fnuz`) maps `q` linearly into `e4m3fnuz` full dynamic range `[-240, 240]` via `fp8(q * (240.0 / 127.0))` and multiplies the per-channel weight scale vector on host by `127.0 / 240.0`.
   - Because the input activation is already group-256 Hadamard rotated (eliminating channel outliers), dynamic per-row FP8 activation quantization (`max / 240.0`) paired with `OUTER_VEC_32F` matches INT8 accuracy while running at full CDNA 3 FP8 MFMA throughput.
2. **Orthogonally pre-rotated BF16 LoRA bypass (`A_rot = A @ H_256`):**
   - For a ConvRot layer, the fused pre-GEMM epilogue produces the rotated activation `x_rot = x @ H_256` (written to BF16 alongside the row-wise quantized FP8 tensor).
   - Because the 256-point regular Hadamard matrix is symmetric orthogonal (`H_256^T H_256 = I`), the unrotated LoRA projection satisfies:
     `x @ A^T = (x @ H_256) @ (A @ H_256)^T = x_rot @ A_rot^T`.
   - At load time, `difx` transforms each LoRA's `lora_A` matrix once in FP32 -> BF16 via `convrot256_bf16_to_f32` (`A_rot = A @ H_256`), leaving `lora_B` untouched.
   - At runtime, the LoRA bypass (`out += (strength * alpha / rank) * (x_rot @ A_rot^T) @ B^T`) reads `x_rot` directly with zero duplicate rotation, zero unrotated activation buffer, and live per-request `strength` scaling (e.g., `0.0` for pure Base-18, `0.85` for 4-step Turbo v1.1, `1.0` full) without reloading weights.
3. **Unmerged `token_refiner` LoRA preservation:**
   - Checkpoints like Turbo 4-step v1.1 also include LoRA adapters on BF16 `token_refiner` blocks (`diffusion_model.token_refiner.*`). Keeping those adapters unmerged (rather than baking them into the BF16 base weight at load time) ensures `h3_lora_strength = 0.0` produces a bit-exact zero-LoRA Base run.

## Why it fits the hardware and the model

CDNA 3 (`gfx942`) achieves ~1.9+ PFLOPS on FP8 `e4m3fnuz` GEMMs with `OUTER_VEC_32F` epilogue scaling, roughly 6x the practical speed of INT8 `hipblasGemmEx` + separate dequant/bias epilogues. Meanwhile, keeping LoRA in a pre-rotated BF16 bypass costs only ~5–8% of FP8 base GEMM time (rank 64–384 vs hidden 5,376–14,336) while preserving full BF16 precision on the low-rank update and allowing instant per-request LoRA toggling and strength control inside an always-resident server.

## Results

Measured on 1x AMD Instinct MI325X (`gfx942`, 256 GiB HBM3E) in `difx`:

| Benchmark | Before (INT8 / unoptimized) | After (ConvRot FP8 `OUTER_VEC_32F` + pre-rotated BF16 LoRA) | Gain |
|---|---|---|---|
| FP8 `OUTER_VEC_32F` GEMM (`5376` / `14336` DiT shapes) | ~300 TFLOPS (INT8 + epilogue) | **1,839–1,968 TFLOPS** | **~6x** |
| Qwen3-VL-32B text+vision encoder (ConvRot INT8 -> FP8) | `342 ms` | **`77.9 ms`** | **4.39x** |
| MiniMax-H3 `5.17 s` (`1024x576`, 8 steps) pure inference | `60.42 s` (baseline) | **`13.25 s`** (combined with Wave 2–7F stack) | **4.56x** |
| Always-resident 8-model HBM footprint (incl. 1.96 GB rank-128/384 Turbo v1.1 LoRA) | — | `87.0 GB` used / `187.6 GB` free (`11.1 s` cold boot) | Zero reload to switch `strength` `0.0 <-> 0.85` |

## Tradeoffs and pitfalls

- **Negative quality result — merging H3 Turbo LoRA into FP8 weights degrades 32 kHz audio:** An orthogonal load-time merge path (`W_merged = dequant(W_rot) + scale * B @ A_rot`, re-quantized to FP8 `e4m3fnuz`) eliminated the runtime LoRA GEMMs cleanly, but introduced noticeable metallic/hissy audio distortion in joint audio-video generation because re-quantizing the summed weight + high-leverage Turbo LoRA delta to 3-bit-mantissa FP8 increased quantization noise in audio-sensitive channels. Keeping the LoRA as an unmerged pre-rotated BF16 bypass (`DIFX_MERGE_H3_LORA=0`, default) restored clean audio while costing only a small fraction of step time.
- **LoRA key prefix differences across ComfyUI formats:** Community/official PEFT exports prefix every key with `diffusion_model.` (e.g. `diffusion_model.blocks.0.attn.qkv_proj.lora_A.weight`) and include fused QKV rank `3 * r` with `alpha = 3 * training_alpha`, whereas custom Turbo checkpoints omit `diffusion_model.` and omit `.alpha` (implying `alpha / rank = 1.0`). Loaders should match both prefixes and divide `alpha` by `lora_A.shape[0]` (actual fused rank) rather than a hardcoded rank constant.
- **Keep `lora_mid` scratch sized for fused QKV rank:** Rank-128 LoRAs with block-diagonal fused QKV produce `rank = 384` (`3 * 128`), so pre-allocated LoRA intermediate scratch must accommodate at least `max_chunk_rows * 512 * 2` bytes.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [OCP e4m3 vs FNUZ FP8 conversion across AMD generations](<../numerics/fp8-ocp-e4m3-vs-fnuz-on-amd.md>)
- [Apple10 NAX INT8xINT8->INT32 DiT GEMMs with fused ConvRot-256, coalesced gated-residual epilogues, and absorbed-H64 low-rank quantization](<../gemm-gemv/metal4-nax-int8-convrot-dit-gemm-and-lowrank-h64.md>)
- [4-cycle VALU DPP 256-point regular Hadamard (ConvRot H_256) and 1-group-per-block vs 1-row-per-block DiT fusion on CDNA 3](<../launch-fusion/cdna3-dpp-hadamard-h256-and-1group-per-block-dit-fusion.md>)
- [hipBLASLt CDNA 3 traps for large-M diffusion: 32-bit 4 GB Tensile stride chunking, cached descriptors, 512 MiB workspace tuning, and scratch-safe beta=1 LoRA pre-tuning](<../gemm-gemv/hipblaslt-large-m-32bit-stride-chunking-and-beta1-lora-pretune.md>)
- [AMD-native LoRA decode kernels with FMA instead of emulated mma.sync](<../gemm-gemv/amd-native-lora-decode-kernels.md>)

<!-- END GENERATED REFERENCES -->
