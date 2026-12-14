---
id: metal-residency-set-keepalive-and-staging-quant
name: MTLResidencySet private-buffer pinning with periodic keepalive and non-resident staging for 200-290 GiB unified-memory models
category: serving-system
secondary_categories:
  - offload-memory
  - hardware-os
summary: "Pin 194-288 GiB of MTLResourceStorageModePrivate weight buffers in a Metal MTLResidencySet refreshed by a 750 ms keepalive while keeping raw safetensors load buffers in non-resident transient staging inside per-layer @autoreleasepool scopes, enabling 35-45 s cold loads, zero idle paging stalls, and 194 GiB --turbo loading on 256-512 GiB Apple Silicon systems without double-pinning OOM."
hardware:
  - "Apple M5 Ultra (80-core GPU"
  - 512 GiB unified memory
  - "Metal 4.1)"
hardware_features:
  - MTLResidencySet
  - MTLResourceStorageModePrivate
  - Metal 4.1 binary archive PSO cache
  - macOS unified memory wiring
model_features:
  - 288 GiB FP8/MXFP4/BF16 safetensors checkpoint
  - 40-layer MoE + 3-layer MTP draft stack
models:
  - DeepSeek-V4.1-Flash-1214
bottleneck: host RAM
projects:
  - project: dsx-metal
    status: default
    date: 2026-12-14
    result: "Apple M5 Ultra (512 GiB): lossless pins 287.98 GiB in 45.5 s; --turbo (on-GPU QH4+QH25 quant) pins 1,699 allocations (193.51-194.06 GiB) in 35.5-44 s with zero double-pinning and stable 55-81 ms warm TTFT across multi-minute idle gaps"
lineage:
  origin: "Applies Apple Metal's MTLResidencySet API and standard Objective-C++ @autoreleasepool memory discipline to 200-290 GiB LLM serving with on-GPU load-time quantization in dsx-metal."
  credit:
    - "Apple (Metal MTLResidencySet)"
    - dsx-metal contributors
  source_urls: []
  confidence: high
related:
  - on-gpu-hadamard-lloyd-max-load-quant
  - prebaked-compile-cache-per-gpu
  - background-page-cache-prewarm-mmapped-tables
---

## What it does

Solves two practical macOS unified-memory hazards when serving 200–290 GiB models directly from Metal:

1. **Idle paging / residency eviction:** macOS can un-wire large Metal allocations between interactive requests, causing multi-second stalls on the next turn. Pinning every long-lived weight and KV buffer in an `MTLResidencySet` backed by a lightweight 750 ms keepalive keeps all `194–288 GiB` wired in DRAM permanently.
2. **Double-pinning OOM during on-GPU quantization:** Reading 288 GiB of raw safetensors into resident Metal buffers before quantizing into 194 GiB of `QH4`/`QH25` weights would peak near ~482 GiB (exceeding M5 Ultra's 480 GiB GPU working set and completely failing on 256 GiB Macs). Using non-resident transient staging buffers inside per-layer `@autoreleasepool` scopes keeps peak staging under a few GiB while writing quantized outputs straight to `MTLResourceStorageModePrivate` buffers added to the residency set.

## How it works

1. **Split allocators (`metal_ctx.hpp`):**
   - `alloc_private_ro(bytes)` allocates `MTLResourceStorageModePrivate | MTLResourceHazardTrackingModeUntracked` and appends the buffer to `resident_bufs` (later committed to `MTLResidencySet`).
   - `alloc_staging(bytes)` allocates `MTLResourceStorageModeShared` **without** adding it to `resident_bufs`.
2. **Per-layer streaming load & quantize (`engine.mm`):** Wrap each layer's loader in `@autoreleasepool { ... }`. Read raw FP8/MXFP4/BF16 tensors from safetensors into `alloc_staging`, encode GPU `quantize_*` (or blit copy in lossless mode) directly into `alloc_private_ro`, commit and wait at the layer boundary, and let ARC immediately release the staging buffers before advancing to the next layer.
3. **Residency pinning & binary PSO archive:** After all 40 layers + 3 MTP layers load, attach all `resident_bufs` (~1,699 allocations) to an `MTLResidencySet`, commit residency, and run a 750 ms background keepalive touching the queue/residency set so macOS never demotes wired pages during idle gaps. Prewarm all 230 Metal 4.1 PSOs via an on-disk `MTLBinaryArchive` so shader compilation takes < 0.2 s on subsequent launches.

## Why it fits the hardware and the model

Apple M5 Ultra exposes a 480 GiB GPU working set out of 512 GiB unified memory (360 GiB max single buffer). Streaming layer-by-layer through non-resident staging means peak memory never exceeds `final_footprint + 1_layer_staging` (~199 GiB for `--turbo`, fitting even 256 GiB Apple Silicon Macs while loading directly from the unmodified 288 GiB official safetensors).

## Results

Apple M5 Ultra (512 GiB unified memory, 480 GiB GPU working set):

| Mode | Allocations Pinned | Wired RAM (64K ctx) | Cold Load Time | Warm TTFT |
|---|---:|---:|---:|---:|
| Lossless (FP8/MXFP4/BF16) | ~1,700 | 287.98 GiB | 45.5 s | 81.0 ms |
| `--turbo` (`QH4 + QH25`, on-GPU quant) | 1,699 | 194.06 GiB | 35.5–44.0 s | 55.4–57.6 ms |

On-GPU quantization actually loads **faster** than lossless mode because writing 194 GiB instead of 288 GiB of private GPU allocations saves more memory-copy/wiring time than the GPU quantizer kernels take.

## Tradeoffs and pitfalls

- **Running two 194 GiB instances simultaneously triggers macOS jetsam (exit 255):** With one `194 GiB` server wired and macOS holding large file-cache pages from safetensors reads, launching a second 40-layer process without stopping the first can be killed mid-load (~layer 36). Always stop an active `serve` instance before running standalone 40-layer benchmarks.
- **Keep `MTLBinaryArchive` invalidated on shader edits:** Delete the cached `.metallib` / archive when modifying `.metal` files, otherwise stale PSOs silently run.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [On-GPU load-time Hadamard-32 Lloyd-Max quantization with asymmetric MoE w13/w2 precision (QH4 / QH25)](<../quant-weights/on-gpu-hadamard-lloyd-max-load-quant.md>)
- [Prebaked torch.compile/Triton/FlashInfer/JIT caches per GPU and driver](<./prebaked-compile-cache-per-gpu.md>)
- [Background page-cache pre-warm of large mmapped tables](<../offload-memory/background-page-cache-prewarm-mmapped-tables.md>)

<!-- END GENERATED REFERENCES -->
