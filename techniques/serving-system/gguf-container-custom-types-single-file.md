---
id: gguf-container-custom-types-single-file
name: GGUF as an mmap container for custom tensor types, with tokenizer and assets embedded in one file
category: serving-system
secondary_categories:
  - quant-weights
summary: "Use GGUF only as an aligned, mmap-able container: write engine-private tensor type ids
  (trellis expert codes, custom bit packs) plus tokenizer.json, Engram tables and other assets as
  metadata keys or extra tensors, ship as valid llama.cpp-style shards or one merged file, and
  verify every tensor and key byte for byte on split, merge and export."
hardware:
  - any (CPU-side loader, mmap)
  - NVMe
hardware_features:
  - mmap
  - MADV_DONTNEED on consumed mappings
model_features:
  - Engram n-gram embedding table
  - MoE experts in custom quant formats (dsx trellis T16, Volta per-GPU expert packs)
models:
  - DeepSeek-V4.1-Flash-1017
  - DeepSeek-V4.1-Flash-1214
bottleneck: other
related:
  - q4x-aligned-json-header-container
  - header-only-manifest-byte-range
  - object-store-shard-splitting
  - sidecar-gguf-and-fp4-to-mxfp4-repack
  - dense-weight-edit-overlay-gguf
  - t16-trellis-codebook
  - gguf-native-block-decoders
projects:
  - project: dsx
    status: default
    date: 2026-12-17
    result: "gguf::split giant-tensor final-shard placement (d0b5fa5): when any single tensor exceeds total/n (e.g. 161.28 GB Q6_K Engram in a 302.28 GB 4-shard split), placing giant tensors in shard n-1 and balancing the rest across shards 0..n-2 avoided empty-shard failure and produced 4 clean shards (47.09, 46.96, 46.93, 161.28 GB) with all 1,045 tensors and 67 metadata keys verified byte-for-byte"
  - project: dsx
    status: default
    date: 2026-10-18
    result: Byte-split .part files replaced by valid -0000N-of-0000M.gguf shards under the Hub's 50 GB
      limit; server start from shards 105 s; Hub shows 552B params
  - project: dsx
    status: default
    date: 2026-10-22
    result: "One download, one command: dsx-server needs no --tokenizer or --engram"
  - project: dsx
    status: default
    date: 2026-10-22
    result: "Single-file T16 release with IQ4_NL Engram and tokenizer inside: 252 GB, KL 0.196 / top-1
      80.9% (Q6_K Engram branch: 302 GB, KL 0.194 / 81.4%)"
  - project: volta
    status: default
    date: 2026-10-24
    result: One 441,574,130,240-byte GGUF v3 file; export 808.67 s at 10.27 GiB RSS, exhaustive verify
      1,033.88 s, CPU load 1.37 s; served at DP KL 0.126695, top-1 84.32%, ppl 8.9423
lineage:
  origin: GGUF and its split-shard convention come from ggml/llama.cpp (ggml-org, Georgi Gerganov).
    Using it as a pure container for engine-private types, and embedding tokenizer.json and assets,
    is original to dsx and Volta; it started with the project team asking 'Do we need to be gguf?
    We're using it as a container format right?'
  credit:
    - ggml-org / llama.cpp (GGUF format, split shards)
    - the project team and Claude (dsx sessions)
    - the project team and Codex (Volta portable quant)
  confidence: high
  source_urls:
    - https://github.com/ggml-org/llama.cpp
    - https://huggingface.co/docs/hub/gguf
---

## What it does

dsx and Volta both serve DeepSeek-V4.1-Flash with quantization formats llama.cpp does not know (dsx's trellis
expert types, Volta's per-GPU expert bit packs). They still store models as GGUF, using it only as a container: a
header of typed key/value metadata, a tensor directory, and aligned tensor data that can be mmapped. Tensor type ids
for the custom formats are private numbers the engine understands. Everything else the server needs (the HF
tokenizer, the Engram embedding table, config files) goes into the same file, so a release is one download and one
`--model` argument.

GGUF was chosen over safetensors or a raw byte split for practical reasons. The Hugging Face Hub parses GGUF headers
and shows a parameter count; it would miscount packed bytes in safetensors. Valid GGUF shards also load directly,
where byte-split `.part` files needed a `reassemble.sh`.

## How it works

**Valid shards (dsx split) & giant-tensor final-shard placement.** Each shard is written as a complete GGUF with its own header, named in llama.cpp's
`-0000N-of-0000M.gguf` convention so every shard stays under the Hub's old 50 GB file limit. `dsx split` verifies
every tensor and metadata key byte for byte against the source, sets `general.name`, and the model card sets
`library_name: dsx`. Per-layer flags such as expert rotation (`--expert-rot-from`) ride along as metadata. When splitting a single-file Engram GGUF where one giant tensor exceeds `total / n` (e.g., the `161.28 GB` Q6_K `per_layer_token_embd.weight` inside a `302.28 GB` `n = 4` split, where `total / 4 = 75.6 GB`), naive cumulative-byte bucketing `(acc * n / total)` skips intermediate shard indices and fails with an empty shard; placing any tensor with `t.bytes * n > total` in `groups[n - 1]` and balancing the remaining tensors across `groups[0..n - 1]` cleanly produced four balanced shards (`47.09`, `46.96`, `46.93`, and `161.28 GB`, all 1,045 tensors byte-verified).

**Tokenizer in metadata.** llama.cpp stores vocab and merges as `tokenizer.ggml.*` keys but keeps the
pre-tokenizer regex in C++ by name (for example `joyai-llm`). dsx uses HF tokenizers, which needs the full JSON, so
`dsx split --tokenizer-json` stores the exact 6.4 MB `tokenizer.json` as the string key `dsx.tokenizer_json`. Only
shard 1's metadata changes, so Hub chunk dedup still applies to the other shards on re-upload. llama.cpp ignores
unknown keys.

**One file (dsx merge, [revision omitted]).** `dsx merge` writes a split GGUF as one file: shard 1's metadata without the
`split.*` keys, tensors in file order, then checks every tensor's bytes and the metadata. The 50 GB limit no longer
bound (111 GB and 161 GB files uploaded fine). Hub branches were restructured with server-side copies: `main` holds
the IQ4_NL Engram build, a `q6k-engram` branch the Q6_K one.

**Lossless full export (Volta, [revision omitted]).** `volta-quant export-full` repacks the native per-GPU expert pack and the
stripped base checkpoint into one GGUF v3 file:

| Content | Encoding |
|---|---|
| `general.architecture` | `volta-experts` |
| `volta.index` | JSON listing every matrix: layer, expert, part (TP slice), role (gu/down), rows, cols, bits, mul_bits |
| Expert codes | row order, low bit first, no padding; scales row-major, one byte per 32 codes |
| Base tensors | `base.<name>` with original dtype and shape (FP8 and E8M0 stored as I8 bytes) |
| Assets | `asset.<file>` (config, tokenizer, `dsx-engram.json`) |
| Alignment | every tensor 32-byte aligned |

At load the engine rebuilds its warp-interleaved kernel layout from the row-major codes. `verify-full` compares all
245,760 expert matrices (203,011,522,560 code bytes, 16,986,931,200 scale bytes), 3,925 base tensors and 20 assets,
and the payload SHA-256 values. Copy/compare chunks are 8 MiB, layout conversion allocates one matrix at a time, and
consumed mappings are released with `MADV_DONTNEED` so heap stays bounded while the mapping spans hundreds of GB.

## Why it fits the hardware and the model

mmap-friendly aligned tensors let the loader map hundreds of GB without reading them into heap, and the tensor
directory lets it pick only the tensors a GPU owns. A big MoE with side tables (Engram, rotation flags, tokenizer)
benefits most from bundling, since each missing side file is a failed start. The approach gives up llama.cpp
compatibility for the custom types, so it fits engines that own their kernels.

## Results

| Project | Artifact | Measured |
|---|---|---|
| dsx | 2-bit release as GGUF shards | server start from shards 105 s; Hub shows 552B params; re-upload about 1 min thanks to HF byte dedup |
| dsx | T16, IQ4_NL Engram, one file | 252 GB, KL 0.196, top-1 80.9% |
| dsx | T16, Q6_K Engram branch | 302 GB, KL 0.194, top-1 81.4% |
| Volta | full lossless GGUF | 441,574,130,240 bytes; export 808.67 s / 10.27 GiB RSS; verify 1,033.88 s / 9.66 GiB; CPU load with sources hidden 1.37 s / 1.49 GiB; serving DP KL 0.126695, top-1 84.32%, ppl 8.9423 |

## Tradeoffs and pitfalls

- Private type ids (dsx uses 1010-1012) show as unknown on the Hub, and the Hub may still offer llama.cpp buttons
  for a file llama.cpp cannot run.
- Upstreaming the types to ggml is not straightforward: ggml block types are row-local, while dsx's 16x16 trellis
  tiles span 16 rows and carry companion tensors (suh/svh, Hadamard).
- Safetensors would count packed bytes as parameters; GGUF with its own type ids avoids that.
- Volta's published plan still requires the original 8-GPU topology; the file is portable, the placement is not.
- Always verify byte for byte on split, merge and export; these files are too large to debug after upload.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [ggml-org/llama.cpp](<https://github.com/ggml-org/llama.cpp>)
- [GGUF · Hugging Face](<https://huggingface.co/docs/hub/gguf>)

## Related techniques

- [Single-file Q4X container: magic + JSON header + 64-byte-aligned mmap tensor sections](<./q4x-aligned-json-header-container.md>)
- [Checkpoint manifest and selective tensor extraction from safetensors headers via HTTP byte ranges](<./header-only-manifest-byte-range.md>)
- [Split giant checkpoint shards into ~5 GB parts for object-store downloads](<./object-store-shard-splitting.md>)
- [MTP/vision sidecar GGUF and lossless FP4 e2m1+E8M0 to MXFP4 byte repack](<./sidecar-gguf-and-fp4-to-mxfp4-repack.md>)
- [Weight-edit overlay GGUF carrying only changed dense tensors](<./dense-weight-edit-overlay-gguf.md>)
- [T16 16-bit-multiply bitshift-trellis codebook](<../quant-weights/t16-trellis-codebook.md>)
- [Native GGUF block-format serving with per-format decoders](<./gguf-native-block-decoders.md>)

<!-- END GENERATED REFERENCES -->
