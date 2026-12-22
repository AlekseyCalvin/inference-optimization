---
id: cdna3-pure-rust-always-resident-diffusion-serving-and-r2-hydration
name: "Zero-Python pure-Rust always-resident multi-model diffusion server and zero-credential presigned R2 GPU hydration"
category: serving-system
secondary_categories:
  - hardware-os
  - offload-memory
summary: "Replacing Python/ComfyUI node-graph execution with a single statically-linked Rust + precompiled-HSACO HIP server (difx-server) that keeps all 8 diffusion, VLM, VAE, and latent-upscaler models resident simultaneously in MI325X's 256 GiB HBM3E (~87 GB used, 11.1 s cold boot) eliminates Python/GIL/graph-dispatch overhead and per-request model swapping, achieving 0.653 s image generation and 14.55 s image-to-5.17s-video+audio E2E HTTP wall time; pairing this with zero-credential presigned Cloudflare R2 parallel hydration and OS snapshots enables disposable multi-hour cloud GPU sessions."
hardware:
  - AMD Instinct MI325X (gfx942, CDNA3, 304 CUs, 256 GiB HBM3E)
hardware_features:
  - 256 GiB HBM3E
  - precompiled HSACO HIP module (embedded in binary)
  - zero-dynamic-allocation pre-sized GPU scratch pools
model_features:
  - multi-model chained pipelines (Krea-2 image -> MiniMax-H3 ref2va -> 3D latent upscaler -> Geiru continuation)
  - persistent in-memory AV latent cache across chained jobs
models:
  - MiniMax-H3-31B
  - Krea-2-14B
  - Qwen3-VL-32B
  - Qwen3-VL-4B
bottleneck: latency/launch
related:
  - cdna3-diffusion-auxiliary-stage-fusion-qwen3vl-vit-vae-bigvgan
  - av-diffusion-locked-audio-latent-upscale-and-geiru-continuation
  - hipblaslt-large-m-32bit-stride-chunking-and-beta1-lora-pretune
  - rocm-host-memory-reclaim-and-queue-pitfalls
projects:
  - project: difx
    status: default
    date: 2026-12-21
    result: "MI325X (gfx942): 11.1 s cold preload for all 8 models (87.0 GB HBM3E used / 187.6 GB free), zero per-request hipMalloc in denoising hot loops, 14.55 s live HTTP E2E (Krea 2 1024x576 + MiniMax-H3 5.17 s video+stereo audio + PNG + FFmpeg mux), and disposable cloud GPU hydration of 135.84 GB (16 models) from Cloudflare R2 via time-limited presigned URLs without placing R2 credentials on the rental host"
lineage:
  origin: "Original pure-Rust serving architecture and zero-credential R2 hydration workflow built for difx on rented MI325X cloud instances."
  credit:
    - difx contributors
  confidence: high
  source_urls: []
---

## What it does

Multi-model video diffusion workflows (image generation -> multi-reference video+audio diffusion -> 3D latent upscaling -> multi-act continuation) traditionally run through Python node-graph servers that suffer from model-eviction thrashing on 24–32 GB GPUs, Python/PyTorch dispatch jitter, slow cold container starts, and credential-hygiene hazards when pulling >130 GB of checkpoints onto ephemeral cloud GPUs.

This serving pattern compiles all HIP kernels ahead of time into a single `.hsaco` embedded directly in a pure-Rust HTTP server (`difx-server`) with zero Python/PyTorch/Triton dependencies, pre-loads all 8 models permanently into MI325X's 256 GiB HBM3E, keeps un-trimmed AV latents in RAM for multi-act Geiru chaining, and hydrates disposable cloud GPUs from Cloudflare R2 using locally-signed, zero-credential presigned URL scripts.

## How it works

1. **Ahead-of-time embedded HSACO + zero-Python Rust worker:**
   - All custom `gfx942` HIP kernels compile once at build time (`hipcc --genco --offload-arch=gfx942`) into a single `~426 KB` `.hsaco` embedded via `include_bytes!`, eliminating JIT compilation delays and Python runtime overhead.
   - A single GPU worker thread owns all resident models and pre-allocated reusable scratch buffers (`convrot_f32`, `convrot_i8`, `convrot_sc`, `lora_mid`) sized up front (`163,840 x 7,168`) so denoising steps never call `hipMalloc` or `hipFree`.
2. **Always-resident 8-model stack + in-memory `SavedAvLatent` store:**
   - Pre-loading all 8 models (Krea 2 stack + MiniMax-H3 stack + 3D latent upscaler + runtime LoRAs) consumes `87.0 GB` of MI325X's `256 GiB` HBM3E in **`11.1 s`** from local NVMe, leaving `187.6 GB` free for 131K-token activations.
   - Completed jobs store their full un-trimmed AV latents in an in-memory map keyed by `job_id`, enabling instant multi-act Geiru continuations (`geiru_prev_job_id`) and Studio-Lite seam-safe upscaling (`source_latent_job_id`, `upscale_prev_job_id`) without writing multi-hundred-MB safetensors to disk between clips.
3. **Zero-credential presigned R2 hydration for ephemeral GPU boxes:**
   - A local manifest (`r2_manifest.json`, 16 models, `135.84 GB`) tracks every checkpoint plus a `.sha256` sidecar in Cloudflare R2.
   - To hydrate a fresh cloud GPU, the controller generates a self-contained bash/curl parallel download script containing short-lived SigV4 presigned GET URLs and SHA-256 verification checks, then executes that script on the rental host. R2 API keys never touch the remote machine, and pairing the hydrated volume/snapshot with automated `up` / `down` lifecycle logging keeps rental costs strictly bounded.

## Why it fits the hardware and the model

A single 256 GiB MI325X is large enough to hold an entire production image + video + audio + VLM + upscaler studio simultaneously in HBM3E with >180 GiB to spare. Eliminating CPU/GPU model swapping, Python framework overhead, and disk latent round-trips lets the engine run back-to-back Krea 2 plates (`0.65 s` each), 5-act 61.8 s Geiru films, and 3-step `1.20 MP` upscales at near-100% GPU utilization.

## Results

Measured on 1x AMD Instinct MI325X (`gfx942`, 256 GiB HBM3E) in `difx`:

| Metric | Measured Value |
|---|---|
| Embedded HSACO binary size | `426 KB` (zero runtime JIT) |
| Cold boot preload of all 8 models into HBM3E | **`11.1 s`** (`87.0 GB` resident / `187.6 GB` free) |
| Krea 2 (`1024x576`, 8 steps) live HTTP wall time | **`0.72 s`** (`0.653 s` pure inf) |
| Combined `krea2_to_h3` (1024x576 image + 5.17 s video + 32 kHz stereo audio + PNG + FFmpeg mux) | **`14.55 s`** live HTTP wall (`13.91 s` pure inf) |
| R2 archived model catalog (`r2_manifest.json`) | `16 / 16` checkpoints (`135.84 GB`) with SHA-256 sidecars |

## Tradeoffs and pitfalls

- **In-memory `SavedAvLatent` store is lost on server restart:** Keeping draft AV latents exclusively in `difx-server` RAM is instant, but restarting the server between a draft pass and a `minimax_h3_upscale_latent` pass drops the saved latents. Persist latents to NVMe asynchronously if crash recovery or mid-pipeline server restarts are required.
- **ROCm feature-gate build pitfall:** Building the server binary without `--features rocm` compiles cleanly against stub GPU bindings and boots into a live HTTP health endpoint reporting `ready: false` (`built without --features rocm`) rather than failing at compile time. Always fail-fast in CI/deploy scripts on `--features rocm` and assert `"ready": true` from `/api/health`.
- **Single-queue worker serialization:** Serializing GPU jobs on one dedicated worker thread prevents concurrent HBM scratch collisions and `hipBLASLt` stream races, which is ideal for single-GPU throughput but means concurrent API clients queue FIFO.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Eliminating auxiliary-stage bottlenecks in end-to-end diffusion engines on CDNA 3 (FP8 Qwen3-VL-32B, zero-padded D=72 MFMA ViT Video VAE, and GEMM Conv1d BigVGAN)](<../launch-fusion/cdna3-diffusion-auxiliary-stage-fusion-qwen3vl-vit-vae-bigvgan.md>)
- [Joint audio-video diffusion quality preservation: zero-LoRA base draft, double-normalized 3D latent upscaler, locked-audio KSamplerX0Inpaint upscale, and seam-safe Geiru continuation](<../sampling/av-diffusion-locked-audio-latent-upscale-and-geiru-continuation.md>)
- [hipBLASLt CDNA 3 traps for large-M diffusion: 32-bit 4 GB Tensile stride chunking, cached descriptors, 512 MiB workspace tuning, and scratch-safe beta=1 LoRA pre-tuning](<../gemm-gemv/hipblaslt-large-m-32bit-stride-chunking-and-beta1-lora-pretune.md>)
- [ROCm host-memory and queue pitfalls for offload engines on consumer Radeons](<../hardware-os/rocm-host-memory-reclaim-and-queue-pitfalls.md>)

<!-- END GENERATED REFERENCES -->
