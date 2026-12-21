---
id: file-order-weight-upload-and-parallel-quantization
name: File-order expert uploads and parallel per-row W8 quantization
category: serving-system
secondary_categories:
  - offload-memory
summary: "Read expert tensors in file order into pinned buffers, then copy them to the GPU
  asynchronously. Quantize independent rows in parallel without changing the order of operations
  within a row."
hardware:
  - AMD Radeon 8060S / Strix Halo (gfx1151) with pinned host
hardware_features:
  - pinned host staging buffer and async H2D copy on stream 0
  - pread over GGUF shards
  - multi-threaded per-row W8 quantization
model_features:
  - NemoChonk Nano 95B-A7B (Mistral Large 5) with W8 trunk
  - GGUF expert tensors with separate weight and scale planes
models:
  - NemoChonk Nano 95B-A7B (Mistral Large 5)
bottleneck: host RAM
related:
  - direct-io-parallel-pread-pinned-staging-loader
  - w8a16-rowtile-trunk-and-lm-head
  - bounded-staging-weight-loader-low-ram
  - tokenizer-build-concurrent-with-load
  - cache-postprocessed-weights-across-loads
  - mincore-residency-adaptive-stager-threads
projects:
  - project: hipengine
    status: default
    date: 2026-12-17
    result: "NemoChonk on gfx1151: cold weight loading fell from 65.9 to 35.2 s and warm loading
      from 35.2 to 7.8 s. Parallel W8 quantization matched serial output bit for bit."
lineage:
  origin: "Built in hipEngine to speed NemoChonk model loading on gfx1151; extends the pinned pread
    staging loader pattern with checkpoint-file-order expert upload and parallel per-row
    quantization."
  credit:
    - shisa-ai/hipEngine contributors
  confidence: high
  source_urls:
    - https://github.com/shisa-ai/hipEngine
    - https://github.com/shisa-ai/hipEngine/blob/main/hipengine/runtime/nemochonk_device.py
    - https://github.com/shisa-ai/hipEngine/blob/main/docs/model-cards/MODEL-NEMOCHONK.md
---

## What it does

Large GGUF model load can be dominated by tens of thousands of small H2D copies from an mmap and
by serial quantization of weights after load. This technique combines three changes: a reusable
pinned staging buffer filled with `pread` and drained by asynchronous H2D copies, uploading expert
tensors in checkpoint file order so disk reads stay sequential, and quantizing independent row
chunks across a bounded worker pool with deterministic per-row output. It extends the existing
O_DIRECT/parallel-pread pinned-staging loader pattern rather than replacing it.

## How it works

- **Staged reader.** Use a reusable pinned staging buffer, double-buffered when async H2D is
  available, and fill it with `pread` chunks. Issue `hipMemcpy` on stream 0, wait explicitly before
  reusing a buffer and on close, and fall back to pageable synchronous copies when pinned host
  allocation or async copy is unavailable.
- **Checkpoint-file-order expert upload.** Validate and allocate both projection banks first,
  then copy each expert's `w1.weight`, `w1.weight_scale`, `w2.weight` and `w2.weight_scale` in
  checkpoint file order. Sequential file offsets reduce disk seek/read inefficiency compared with
  uploading per-expert blocks in a different order.
- **Parallel deterministic per-row quantization.** Split independent row chunks (for example
  4,096 rows) across up to 16 worker threads. Each row's quantization is independent and
  deterministic, so parallel output must match serial output bitwise; shut the pool down on error
  or free.
- **Validate both correctness and load phases.** Check that parallel quantization matches serial
  output bitwise, that model quality NLLs are unchanged and that greedy AR/MTP outputs still match
  after the loader change.

## Why it fits the hardware and the model

NemoChonk on gfx1151 with a 59.8 GB checkpoint and W8 trunk spent 46.4 s in `copy_to_device` over
59,931 calls and 10.4 s in serial quantization. The host has pinned memory and async H2D, so a
reusable double-buffered staging reader removes the per-tensor mmap copy overhead. Expert tensors
have separate weight and scale planes; uploading them in file order keeps the disk access
sequential. Quantization is per-row independent, so a small worker pool reduces wall time without
changing the numeric result.

## Results

| Phase | Before | After |
| --- | ---: | ---: |
| Cold weights load | 65.9 s | 35.2 s |
| Warm weights load | 35.2 s | 7.8 s |
| `copy_to_device` | 46.4 s for 59,931 calls | replaced by staged reader (`pread` 27.8 s cold) |
| Quantization | 10.4 s | 2.7-2.9 s |
| Allocation | 3.5 s | 0.9 s |
| Full `LLM` load, warm | — | 9.8-10.3 s including runner construction |

After staged reader and parallel quantization but before file-order expert upload, cold load was
49.6 s (`pread` 42.0 s), so file-order expert upload is worth about 14 s cold. Validation passed
70 tests across the W8 rowtile, NemoChonk GPU/unit and Mistral parity files; parallel W8
quantization matched serial output bitwise; warm `LLM` load was 9.8 s with unchanged quality NLLs
(capital 0.486690, code 1.235813, long 1.203996) and matched AR/MTP greedy outputs.

## Tradeoffs and pitfalls

- **This entry extends the pinned pread loader.** Use the existing O_DIRECT/parallel-pread entry
  for the base staging and alignment rules; the deltas here are file-order expert upload and
  deterministic parallel per-row quantization.
- **Parallelism must preserve per-row determinism.** Split only independent rows; if a quantization
  step depends on neighboring rows or shared accumulators, parallel reordering can change output.
- **File order only helps when it matches the checkpoint layout.** Verify that the chosen upload
  order actually follows sequential file offsets; a different logical order can defeat the win.
- **Warm versus cold claims differ.** The 7.8 s warm number benefits from page cache; the cold
  number includes disk `pread` time. Report the cache state with the result.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine>), [Citation 2](<https://github.com/shisa-ai/hipEngine/blob/main/hipengine/runtime/nemochonk_device.py>), [Citation 3](<https://github.com/shisa-ai/hipEngine/blob/main/docs/model-cards/MODEL-NEMOCHONK.md>)

## Related techniques

- [O_DIRECT / parallel pread weight loading into pinned staging buffers (no mmap)](<./direct-io-parallel-pread-pinned-staging-loader.md>)
- [Per-channel W8A16 dense trunk and LM head with bitwise rowtile verification](<../quant-weights/w8a16-rowtile-trunk-and-lm-head.md>)
- [Stream checkpoint weights through a bounded staging window on low-RAM hosts (Run:ai streamer in vLLM)](<./bounded-staging-weight-loader-low-ram.md>)
- [Build tokenizer and grammar tables concurrently with weight loading](<./tokenizer-build-concurrent-with-load.md>)
- [Save post-processed/packed weights so later loads skip transforms (expert packs, final-state tensors)](<./cache-postprocessed-weights-across-loads.md>)
- [Stager thread profile chosen by mincore page-cache residency](<../offload-memory/mincore-residency-adaptive-stager-threads.md>)

<!-- END GENERATED REFERENCES -->
