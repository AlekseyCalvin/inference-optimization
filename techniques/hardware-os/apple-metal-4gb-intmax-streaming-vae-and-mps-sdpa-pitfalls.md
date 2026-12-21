---
id: apple-metal-4gb-intmax-streaming-vae-and-mps-sdpa-pitfalls
name: Avoiding Apple Metal 4 GB / MPSGraph INT_MAX tensor limits and ComfyUI MPS eager-dequant traps via streaming chunked VAE decode and native BF16 SDPA
category: hardware-os
secondary_categories:
  - serving-system
  - offload-memory
  - attention-kernels
summary: "On Apple Silicon (Metal / PyTorch MPS), concatenating long high-resolution decoded video tensors (362 frames at 1280x960 FP32 = 5.34 GB) exceeds Metal's 4 GB buffer / 32-bit index ceiling, while ComfyUI on macOS silently defaults to Python-chunked sub_quad_attention, runs CUDA-quantized checkpoints (convrot_int8mixed, fp8_scaled, nvfp4) through eager PyTorch dequantization (~10.8 s/it), and hits MPSGraph INT_MAX on FP32 VAEs. Streaming 17-frame (~62 MB RGB24) chunks straight to a bounded background encoder thread fixes the 5.34 GB Metal crash and overlaps decode with H.264 muxing; enabling --use-pytorch-cross-attention (139.9 ms native Metal SDPA at 10K tok x 30 heads), --bf16-vae / VAEDecodeTiled (512/64), and automatic MPS BF16/FP16 checkpoint routing eliminates both the MPS slowdown and INT_MAX crashes."
hardware:
  - Apple M5 Ultra
hardware_features:
  - Apple Metal 4 GB / 32-bit tensor indexing ceiling
  - PyTorch 2.13 native Metal Flash SDPA
  - unified memory (512 GiB)
model_features:
  - 3D video VAE temporal chunk decoding (17-frame chunks, 362 frames @ 1280x960)
  - CUDA-quantized diffusion checkpoints (convrot_int8mixed, fp8_scaled, nvfp4) vs native BF16
  - high-resolution 2.5 MP+ image VAE decode
models:
  - MiniMax-H3-31B
  - HyperFlow-H3-Flash-14B
  - Krea2-Raw
  - Qwen3-VL-4B
bottleneck: memory bandwidth
projects:
  - project: h3rs
    status: default
    date: 2026-12-15
    result: "Apple M5 Ultra (512 GiB unified memory): concatenating 362 decoded f32 frames at 1280x960 built a 5.34 GB tensor that crashed Metal's 4 GB / 32-bit index limit; VideoVae::decode_stream + bounded background-thread Mp4Writer pipes 17-frame (~62 MB RGB24) chunks directly to ffmpeg, eliminating the crash, flattening peak decode memory, and overlapping GPU VAE decode with CPU x264 encoding (362 frames decoded & muxed in 42.4-42.7 s)"
  - project: studio-lite-mps
    status: default
    date: 2026-12-19
    result: "Apple M5 Ultra ComfyUI MPS: switching from default sub_quad_attention + CUDA-quantized convrot_int8mixed/fp8_scaled + FP32 VAE (~10.8 s/it and MPSGraph INT_MAX crashes at 2.5 MP+) to --gpu-only --disable-dynamic-vram --use-pytorch-cross-attention --bf16-vae + automatic MPS BF16/FP16 model swap + VAEDecodeTiled (512/64) enabled native PyTorch 2.13 Metal SDPA (10,000 tokens x 30 heads BF16 in 139.9 ms, zero INT_MAX errors) and native Metal matrix-unit execution"
lineage:
  origin: "Diagnosed and fixed in h3rs (Metal 5.34 GB VAE buffer overflow and overlapped streaming MP4 writer) and in multi-engine ComfyUI Apple Silicon MPS deployment on M5 Ultra."
  credit:
    - h3rs contributors
    - PyTorch / ComfyUI contributors
  source_urls:
    - https://github.com/ml-explore/mlx
  confidence: high
related:
  - macos-pread-2gib-einval-and-metal-untracked-rw-hazard
  - metal-residency-set-keepalive-and-staging-quant
  - apple-gpu-dvfs-bf16-streaming-clock-drop
---

## What it does

Solves three recurring Apple Silicon Metal / PyTorch MPS production failure modes when running high-resolution video and image diffusion models on large unified-memory Macs:

1. **Metal 4 GB / 32-bit index overflow during long video VAE decode** — fixed via streaming per-chunk RGB24 conversion piped to a bounded background encoder thread (`VideoVae::decode_stream` + async `Mp4Writer`).
2. **ComfyUI silently falling back to `sub_quad_attention` and eager Python CUDA-quant dequantization on MPS** — fixed by explicitly passing `--use-pytorch-cross-attention --bf16-vae --gpu-only --disable-dynamic-vram` and auto-swapping CUDA-quantized checkpoints (`convrot_int8mixed`, `fp8_scaled`, `nvfp4`) to native BF16/FP16 on MPS targets.
3. **`MPSGraph does not support tensor dims larger than INT_MAX` crashes on large `2.5 MP+` images** — fixed by combining native Metal Flash SDPA with `--bf16-vae` and `VAEDecodeTiled` (`512` tile / `64` overlap).

## How it works

### 1. Streaming chunked VAE decode + overlapped background encoding (`h3rs`)
- Even on a 512 GiB Mac Studio, Metal / MLX tensors exceeding 4 GB or `2^31 - 1` elements/bytes trigger buffer or 32-bit indexing failures. Decoding 362 frames at `1280x960` in `f32` and concatenating all 21 temporal chunks into one `[362, 960, 1280, 3]` array produces a **5.34 GB** tensor and aborts right before muxing.
- Instead of concatenating chunks on GPU, `VideoVae::decode_stream` evaluates each 17-frame temporal chunk, converts it immediately to compact **~62 MB RGB24** bytes on CPU, and sends it over a bounded channel to a dedicated `Mp4Writer` thread feeding `ffmpeg` stdin.
- Peak decode memory stays flat regardless of clip duration, and CPU H.264 encoding overlaps directly with GPU VAE chunk decoding.

### 2. Native Metal SDPA + BF16 checkpoint routing on PyTorch MPS (ComfyUI)
- **Attention backend pitfall:** ComfyUI only auto-enables PyTorch SDPA when `is_nvidia()` is true, leaving macOS on Python-chunked `sub_quad_attention` (which is both slow and prone to allocating huge intermediate tensors that trip `MPSGraph INT_MAX`). Explicitly passing `--use-pytorch-cross-attention` activates PyTorch's native Metal Flash SDPA kernel.
- **CUDA-quant eager-dequant pitfall:** On macOS, `comfy_kitchen` has neither CUDA nor Triton and falls back to its `eager` PyTorch backend. Running CUDA-quantized checkpoints (`convrot_int8mixed`, `fp8_scaled`, `nvfp4`) executes unfused Python Hadamard inverse rotations and INT8/FP8 dequantization on every layer (`~10.8 s/it` on Krea2). On high-RAM unified-memory Macs, routing MPS jobs to native BF16/FP16 checkpoints (`krea2_raw_bf16`, `qwen3vl_4b_bf16`, `Wan2_1_VAE_bf16`, `minimax_h3_video_vae_fp16`) runs directly on Metal matrix units with zero dequant overhead while keeping quantized checkpoints on discrete CUDA GPUs.
- **Tiled BF16 VAE decode:** Using `--bf16-vae` (halving byte count vs FP32) plus `VAEDecodeTiled` (`512` tile / `64` overlap) on MPS guarantees intermediate VAE activations stay far below `INT_MAX` even at `2.5 MP+`.

## Why it fits the hardware and the model

Apple M5 Ultra's 512 GiB unified memory makes it tempting to treat all tensors as unconstrained and to share identical CUDA-quantized model configs across heterogeneous GPU + Mac fleets. In practice, two hardware/software realities break that assumption: (1) Metal and `MPSGraph` still enforce 32-bit / 4 GB limits on individual tensors, and (2) CUDA-oriented quantization kernels without Metal ports execute orders of magnitude slower on MPS than native BF16/FP16 weights that easily fit in unified memory.

## Results

Measured on Apple M5 Ultra (80-core GPU, 512 GiB unified memory):

| Scenario | Before | After | Outcome |
|---|---|---|---|
| `h3rs` 15 s (362 f) `1280x960` Video VAE decode | Concatenated `5.34 GB` `f32` tensor crashed Metal 4 GB / 32-bit limit | Streaming 17-frame (~62 MB RGB24) chunks + async `Mp4Writer` thread | **Zero crash**, flat peak RAM, full 362f decode + H.264/AAC mux in **42.4–42.7 s** |
| PyTorch 2.13 Metal Flash SDPA microbench | ComfyUI default `sub_quad_attention` + `INT_MAX` crash at `2.5 MP+` | `--use-pytorch-cross-attention` (`10,000 tok x 30 heads`, BF16) | **139.9 ms**, zero `INT_MAX` errors |
| ComfyUI MPS Krea2 + Wan2.1 VAE | `~10.8 s/it` (`convrot_int8mixed` eager dequant) + `MPSGraph INT_MAX` on FP32 VAE | `--gpu-only --disable-dynamic-vram --use-pytorch-cross-attention --bf16-vae` + MPS BF16/FP16 swap + `VAEDecodeTiled` (512/64) | Native Metal SDPA + matrix units, zero `INT_MAX` crashes |

## Tradeoffs and pitfalls

- **Verify the active attention backend in startup logs:** On macOS ComfyUI, never assume SDPA is active—confirm `Using pytorch attention` rather than `Using sub quadratic optimization for attention`.
- **Disable dynamic VRAM offloading on 512 GiB Macs:** Passing `--gpu-only --disable-dynamic-vram` prevents ComfyUI from unnecessarily shuffling weights across unified memory pools.
- **Heterogeneous CUDA + MPS fleets need per-backend checkpoint mapping:** Keep quantized INT8/FP8/NVFP4 checkpoints for VRAM-constrained discrete CUDA GPUs while mapping MPS workers automatically to native BF16/FP16 equivalents when available on disk.
- **512 GiB unified memory does not add GPU cores for compute-bound diffusion:** Running multiple diffusion model replicas concurrently on one M5 Ultra time-slices the same 80 GPU cores (already ~90% saturated at 210–225 TOPS by a single 15 s clip), making each job linearly slower rather than increasing aggregate throughput—unlike bandwidth-bound batch-1 LLM decode where batching fills idle compute.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [ml-explore/mlx](<https://github.com/ml-explore/mlx>)

## Related techniques

- [macOS pread >= 2 GiB EINVAL chunking and Metal Untracked RW/shared hazard pitfall](<./macos-pread-2gib-einval-and-metal-untracked-rw-hazard.md>)
- [MTLResidencySet private-buffer pinning with periodic keepalive and non-resident staging for 200-290 GiB unified-memory models](<../serving-system/metal-residency-set-keepalive-and-staging-quant.md>)
- [Apple Silicon GPU DVFS clock drop under consecutive M=1 pure-BF16 streaming decode](<./apple-gpu-dvfs-bf16-streaming-clock-drop.md>)

<!-- END GENERATED REFERENCES -->
