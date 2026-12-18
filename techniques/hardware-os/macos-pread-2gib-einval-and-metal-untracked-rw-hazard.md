---
id: macos-pread-2gib-einval-and-metal-untracked-rw-hazard
name: macOS pread >= 2 GiB EINVAL chunking and Metal Untracked RW/shared hazard pitfall
category: hardware-os
secondary_categories:
  - serving-system
  - low-level-gpu
summary: "Two macOS / Metal 4.1 systems pitfalls hit on 400B+ unified-memory models: (1) macOS pread(2) fails with EINVAL on any single read >= 2 GiB (e.g., Mistral 5 Flash's 2.95 GiB embedding table) and must be chunked to <= 512 MiB; (2) adding MTLResourceHazardTrackingModeUntracked to RW scratch and shared state buffers gave 0.01 ms gain on Flash M=1 while exposing cross-dispatch hazards that broke 96/96 parity and cut MTP acceptance."
hardware:
  - Apple M5 Ultra
hardware_features:
  - macOS BSD pread(2) INT_MAX limit
  - Metal 4.1 MTLResourceHazardTrackingModeUntracked
  - MTLDispatchTypeConcurrent
  - commandBufferWithUnretainedReferences
model_features:
  - 262,144-vocab untied BF16 embedding and LM head (2.95 GiB single tensor)
  - 1,600+ resident GPU buffers on 422B MoE
models:
  - Mistral-5-Nano-95B-A7B
  - Mistral-5-Flash-422B-A24B
bottleneck: memory bandwidth
projects:
  - project: m5x
    status: default
    date: 2026-12-17
    result: "Apple M5 Ultra (macOS, Metal 4.1): chunking pread to 512 MiB fixed EINVAL on Flash-422B's 2.95 GiB tok_embeddings.weight (27-36s full load); Untracked on RW/shared buffers measured 18.83 -> 18.82 ms (-0.01 ms) on Flash M=1 while regressing Nano Q8 verify MTP 2.34 -> 2.09 tok/step and breaking 96/96 parity (reverted; Untracked kept strictly on read-only weight buffers)"
lineage:
  origin: "Encountered and isolated directly during m5x bringup and optimization of Mistral-5-Flash-422B on macOS / Apple M5 Ultra."
  credit:
    - m5x contributors
  source_urls: []
  confidence: high
related:
  - metal-residency-set-keepalive-and-staging-quant
  - apple-m5-ultra-metal-bandwidth-occupancy-cliff
  - metal-single-cb-gpu-chained-mtp
---

## What it does

Documents two concrete macOS / Metal 4.1 systems traps that only surface on 200B–500B+ unified-memory models with large vocabularies and concurrent command encoders, along with the clean fixes validated in `m5x`.

## How it works

### 1. macOS `pread(2)` >= 2 GiB `EINVAL`
- On macOS (XNU/Darwin), `pread(fd, buf, nbyte, offset)` returns `-1` with `errno = EINVAL` whenever `nbyte >= 2 GiB` (`INT_MAX = 2,147,483,647`), even on 64-bit ARM64!
- Models with `262,144` vocab and `D >= 4096` in BF16 (such as `Mistral-5-Flash-422B`, where `tok_embeddings.weight` and `output.weight` are each `262,144 * 5,632 * 2 = 2,952,790,016` bytes = `2.75 GiB`) immediately fail naive single-call safetensors reads.
- **Fix:** Loop `pread` in `<= 512 MiB` slices (`const size_t kChunk = 512ULL * 1024ULL * 1024ULL;`), advancing both destination pointer and file offset until all bytes are read.

### 2. `MTLResourceHazardTrackingModeUntracked` on RW scratch & shared state buffers (rejected)
- Read-only weight buffers (`alloc_private_ro`) are never written after startup, so marking them `MTLResourceStorageModePrivate | MTLResourceHazardTrackingModeUntracked` is completely safe and eliminates driver hazard tracking on >1,500 weight buffers.
- Attempting to extend `MTLResourceHazardTrackingModeUntracked` to mutable private scratch buffers (`alloc_private_rw`, ~45 buffers) and shared state buffers (`alloc_shared`: GDP states, KV caches, argmax outputs) inside `MTLDispatchTypeConcurrent` encoders yielded **virtually zero speedup** (`18.83 -> 18.82 ms` on Flash `M = 1`) because Metal already skips hazard tracking on the 1,500+ RO weights, while exposing subtle missing-barrier hazards across compute/blit boundaries (such as `copy_bf16_row` / `m5x_commit_and_draft_mtp`) that reduced MTP acceptance and broke strict parity.
- **Fix:** Keep `MTLResourceHazardTrackingModeUntracked` **strictly on read-only weight buffers**, keep default tracked mode on mutable RW scratch and shared state buffers, and reduce CPU command-buffer overhead safely via `MTLResidencySet` + `[queue commandBufferWithUnretainedReferences]`.

### 3. Unified-memory Jetsam avoidance on multi-hundred-GiB processes
- On 512 GiB Apple Silicon Macs (working set limit ~480 GiB), launching a second 160–240 GiB wired Metal process alongside an already-running server triggers silent macOS Jetsam kills (`exit 255`). Always check `vm_stat` wired pages and stop any existing resident server before running large-model benchmarks.

## Results

Apple M5 Ultra (512 GiB unified memory, macOS, Metal 4.1):
- **512 MiB chunked `pread`:** Cleanly loads 13 safetensors shards including `2.75 GiB` untied BF16 embedding and output matrices in 27.1–36.2 s.
- **Untracked RW/shared A/B:** Flash `--turbo` M=1 `18.83 ms` (tracked RW/shared) vs `18.82 ms` (untracked RW/shared) — `-0.01 ms` (noise), while Nano Q8 `verify` dropped `2.34 -> 2.09 tok/step` and lost `96/96` parity. Reverted immediately.

## Tradeoffs and pitfalls

- **Never assume Linux `pread` semantics on macOS:** Any tensor exceeding `2,147,483,647` bytes silently breaks unchunked `pread` loaders on macOS while passing on Linux.
- **Always gate Metal hazard-tracking changes with serial-vs-MTP parity tests:** Missing barriers on untracked buffers often produce subtle numeric corruption (lower speculative acceptance, occasional token flips) rather than hard crashes.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [MTLResidencySet private-buffer pinning with periodic keepalive and non-resident staging for 200-290 GiB unified-memory models](<../serving-system/metal-residency-set-keepalive-and-staging-quant.md>)
- [Apple M5 Ultra Metal memory bandwidth ceiling and 18-simdgroup/core occupancy cliff](<../low-level-gpu/apple-m5-ultra-metal-bandwidth-occupancy-cliff.md>)
- [Single-command-buffer fused ReplaySSM commit, MTP KV ingest, and GPU-chained drafting with online-softmax confidence on Metal](<../speculative/metal-single-cb-gpu-chained-mtp.md>)

<!-- END GENERATED REFERENCES -->
