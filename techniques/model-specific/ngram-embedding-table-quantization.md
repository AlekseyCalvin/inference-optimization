---
id: ngram-embedding-table-quantization
name: Quantizing the n-gram embedding (Engram / PLE) table to IQ4_NL, Q6_K or Q8_0
category: model-specific
secondary_categories:
  - quant-weights
  - offload-memory
summary: Re-quantize the huge, row-gathered n-gram embedding table (DeepSeek-V4.1 Engram, Qwen4 PLE)
  from its shipped FP8/BF16 to Q6_K, IQ4_NL or Q8_0, which shrinks the download and the page-cache
  footprint at a measured KL cost from noise-level (Q6_K, Q8_0) to small (IQ4_NL), because each
  token reads only a few rows and the rows are decoded per token anyway.
hardware:
  - 2x RTX 3090 (sm_86) + i7-12700K + 128 GB DDR4 (the test machine)
  - NVMe SSD + Linux page cache
  - 64 GB RAM hosts (target of the q4x Q8_0 variant)
hardware_features:
  - mmap page cache
  - NVMe random reads
  - pinned host staging
  - GPU dequant kernel
model_features:
  - Engram hashed n-gram memory (DeepSeek-V4.1, 196B params, layers 1 and 14)
  - per-layer n-gram embedding (PLE) table at layer 1 (Qwen4-35B-A3B, 20.48B params)
  - signed-sqrt PLE gate that amplifies small errors
models:
  - DeepSeek-V4.1-Flash-1017
  - DeepSeek-V4.1-Flash-1214
  - Qwen4-35B-A3B
bottleneck: host RAM
related:
  - ngram-table-paged-from-ssd
  - ngram-embedding-table-off-gpu-async-row-gather
  - persistent-pinned-engram-gather-threads
  - engram-prefill-chunk-dedup-and-prefetch
  - ple-gate-and-dilated-conv-on-gpu
  - background-page-cache-prewarm-mmapped-tables
  - gguf-native-block-decoders
  - fp8-block-scaled-projection-exact-order-gemv
  - teacher-mass-masked-kl-buckets
projects:
  - project: dsx
    status: default
    date: 2026-12-17
    result: "DeepSeek-V4.1-Flash-1214 native Engram C quantizer (engram_quant.c): quantized both IQ4_NL (111 GB) and Q6_K (161 GB) tables directly from official FP8 shards via mmap + 256-entry E4M3 LUT + 8,192-row OpenMP chunks + pwrite + madvise(MADV_DONTNEED) in 1,001 s with 0 NaNs; untouched Lucebox KL 0.1714 (IQ4_NL) vs 0.1704 (Q6_K), disjoint eval2 0.1142 / 92.23% vs 0.1105 / 92.42%"
  - project: dsx
    status: default
    date: 2026-10-21
    result: "dsx-ud, the test machine: FP8 203 GB KL 0.2703 / top-1 79.0%; Q6_K 161.3 GB 0.2694 / 78.9%;
      IQ4_NL 110.6 GB 0.2767 / 78.3%; decode tok/s unchanged. dsx-t16: IQ4_NL (252 GB package) 0.196
      / 80.9% vs Q6_K (302 GB) 0.194 / 81.4%"
  - project: q4x
    status: opt-in
    date: 2026-12-03
    result: "Qwen4-35B-A3B, 2x RTX 3090, kv=int8: Prose+Long KL 0.02049 / 95.88% (BF16 PLE) -> 0.02044 /
      95.34% (Q8_0 PLE); All-6 KL 0.14987 -> 0.15680; table 40.96 -> 21.76 GB"
lineage:
  origin: "Quantizing the Engram table came from Unsloth (Daniel Han), whose DeepSeek-V4.1 GGUFs and
    llama.cpp PR #30817 ship the Engram table as IQ4_NL (and note Q6_K is close to MXFP8). Project
    Maya (mw00 / @PeasantSmith) ships it at Q6_K. The Q6_K and IQ4_NL formats and quantizers are
    ggml's. The Q6_K builder from the official FP8 shards (engram_q6k.c) and the Q8_0 PLE packing
    with GPU-side unpack in q4x are the project's projects' own work."
  credit:
    - Daniel Han / Unsloth (@danielhanchen)
    - mw00 / @PeasantSmith (Project Maya)
    - ggml / llama.cpp authors
    - DeepSeek (Engram architecture)
    - Qwen (PLE architecture)
  confidence: high
  source_urls:
    - https://github.com/ggml-org/llama.cpp/pull/30817
    - https://github.com/mw00/project-maya
    - https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017
    - https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF
    - https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF
    - https://unsloth.ai/docs/models/qwen4.md
    - https://x.com/danielhanchen/status/2112215677214044393
---

## What it does

Two recent model families carry a very large embedding table indexed by hashed token n-grams. DeepSeek-V4.1-Flash
has Engram: 196B parameters in tables used at layers 1 and 14, shipped as FP8 E4M3 rows of 256 values with one E8M0
scale per 32 values (about 203 GB). Qwen4-35B-A3B has a per-layer n-gram embedding (PLE) table at layer 1 with 20.48B
parameters, 40.96 GB in BF16. The rows depend only on token ids, so engines keep these tables out of VRAM, mmap them
from disk or host RAM, and gather a few rows per token (24 rows per Engram layer per token in dsx; about 4 KB per
token for Qwen4's PLE in q4x).

Since the table is read row by row and decoded per token, its storage format is free to choose. Re-quantizing it
shrinks the download, the disk footprint and the amount of page cache needed to keep it hot. It does not change
VRAM, and on a machine with enough RAM it does not change speed. The question each project answered is how many bits
the table can lose before KL against the reference moves.

## How it works

**dsx, Engram to Q6_K.** `quant/engram/engram_q6k.c` reads one Engram layer of the official checkpoint by byte
offset (via mmap), decodes each FP8 E4M3 value exactly as dsx's own FP8 path does (`fp8 * 2^e`, then
round-to-nearest-even to bf16 like `half::bf16::from_f32`), and calls ggml's own Q6_K quantizer (linked from
`libggml-base`, no imatrix) to write one 210-byte Q6_K block per 256-value row. `engram_gguf.py` (stdlib only) writes a
GGUF header with a single tensor `per_layer_token_embd.weight` of shape [256, rows of all Engram layers in layer
order], which is the llama.cpp layout dsx already reads with `--engram FILE.gguf`, then drives the C binary once per
layer at computed offsets. dsx already had a Q6_K row decoder. The full build from the FP8 shards took 6.5 minutes.

**dsx, Engram as IQ4_NL.** The default dsx-t16 package reuses Unsloth's IQ4_NL Engram table from their UD GGUF:
8 IQ4_NL blocks of 32 values (18 bytes each) per 256-value row, 144 bytes per row, 110.6 GB in all.

**dsx 1214 native streaming C quantizer (`engram_quant.c`, 2026-12-17).** For `DeepSeek-V4.1-Flash-1214`, `dsx` replaced the third-party `IQ4_NL` reuse with a unified streaming C quantizer (`quant/engram/engram_quant.c`) that builds *both* `IQ4_NL` (`111 GB`) and `Q6_K` (`161 GB`) directly from the official FP8 shards (`384,016,682` rows/layer). It mmaps each shard with `MADV_SEQUENTIAL`, decodes via a 256-entry E4M3 LUT + `bf16_round(lut[w] * ldexpf(1.f, sc - 127))` (counting/zeroing any NaNs), runs `ggml_quantize_chunk` in `8,192`-row OpenMP `schedule(dynamic, 1)` chunks, writes via `pwrite` into a pre-truncated GGUF, and immediately calls `madvise(MADV_DONTNEED)` on consumed source pages so 200+ GB inputs never exhaust host page cache (`1,001 s` total for both tables, `0` NaNs; Lucebox KL `0.1714` `IQ4_NL` vs `0.1704` `Q6_K`, `eval2` `0.1142` vs `0.1105`).

The byte sizes follow directly from the row formats over the roughly 768M rows: FP8 256 + 8 scale bytes = 264 B
(203 GB), Q6_K 210 B (161.3 GB), IQ4_NL 144 B (110.6 GB).

**q4x, PLE to Q8_0.** `quant/pack_ple_q8.py` writes either a standalone `qwen4-ple-q8.q4x` (Q8_0 PLE plus lossless BF16
`embed_tokens` plus tokenizer, 22.78 GB, loaded with `--ple FILE`) or feeds `pack_amalgam.py` to build the single-file
48.73 GB `qwen4-35b-a3b-amalgam-pleq8.q4x` (versus 67.93 GB with BF16 PLE). A 2048-wide row is 64 Q8_0 blocks of 34
bytes (f16 scale + 32 int8), 2,176 bytes. At decode the host copies the raw Q8_0 rows into pinned staging with no CPU
dequant, and the GPU kernel `ple_q8_to_f32` (grid `T*64` blocks, 32 threads, one block per Q8_0 block) expands them to
FP32 on GPU0 before the PLE projections. The first version dequantized Q8_0 -> f32 -> bf16 in a scalar CPU loop that
cost about 500 us per decode step; moving the unpack to the GPU (the tested revision, Wave 5) removed it.

## Why it fits the hardware and the model

The table is read sparsely (a few rows per token) but is larger than everything else in the model: 196B of
DeepSeek-V4.1's parameters, and over a third of Qwen4-35B-A3B's. On the test machine (128 GB DDR4, two 3090s) the V4.1 experts
already compete for host RAM, so a 203 GB FP8 table lives on NVMe and in whatever page cache is left. Smaller rows mean
more of the table stays cached and a smaller download (dsx-ud was a 345 GB download with the FP8 table).

Because the rows are only gathered and dequantized per token, the decode cost of the format barely matters; dsx
measured no decode change between FP8, Q6_K and IQ4_NL, since its row reads are prefetched off the critical path.

The model property that limits how far this goes is how the table output enters the network. Qwen4's PLE output goes
through a signed-sqrt sigmoid gate (see [ple-gate-and-dilated-conv-on-gpu](<./ple-gate-and-dilated-conv-on-gpu.md>)). q4x measured that a 1e-4 Gaussian perturbation
on layer 0's down_proj grows 35x through layer 1's `sqrt(|gate|)` PLE gate (rel_l2 0.00014 -> 0.00492) and reaches
rel_l2 0.24 by layer 23. That is why the
q4x agent argued against 4-bit PLE (rare identifiers suffer) and kept BF16 on 128 GB machines.

## Results

| Project | Table format | Size | KL vs reference | Top-1 | Conditions |
|---|---|---|---|---|---|
| dsx (dsx-ud) | official FP8 | 203 GB | 0.2703 | 79.0% | the test machine, Lucebox prefill eval, only the Engram table changed |
| dsx (dsx-ud) | Q6_K (built from FP8) | 161.3 GB | 0.2694 | 78.9% | same |
| dsx (dsx-ud) | IQ4_NL (Unsloth) | 110.6 GB | 0.2767 | 78.3% | same |
| dsx (dsx-t16) | IQ4_NL | 252 GB package | 0.196 | 80.9% | perplexity 9.54 (FP8: 8.56) |
| dsx (dsx-t16) | Q6_K | 302 GB package | 0.194 | 81.4% | perplexity 9.60 |
| q4x | BF16 PLE | 40.96 GB | 0.02049 Prose+Long / 0.14987 All-6 | 95.88% | 2x 3090, live q4x-cuda, kv=int8, vs BF16 teacher |
| q4x | Q8_0 PLE | 21.76 GB | 0.02044 Prose+Long / 0.15680 All-6 | 95.34% | same |

Row-level reconstruction error, from dsx's commit [revision omitted]: on the first 200K rows, Q6_K has 1.7% relative RMS
error against FP8, while Unsloth's IQ4_NL table has 7.6%. For Qwen4's PLE, Unsloth publishes relative RMSE of 0.0000
(BF16), 0.0053 (Q8_0), 0.0377 (Q5_1) and 0.0758 (IQ4_NL, 11.52 GB). Maya reports a Q6_K Engram KL cost of 0.011,
at noise.

On a long agentic window (8,192-token teacher-forced, FP8 teacher logits from DeepSeek's reference implementation),
switching dsx back to the official FP8 tables from IQ4_NL gave KL 1.178 against 1.168 at the serving settings, so the
table precision does not explain dsx's long-context KL growth (docs/overthinking.md).

Decisions: dsx made IQ4_NL the default on the dsx-t16 Hugging Face main branch (the project's request on 2026-10-22) and put
the Q6_K table on branch `q6k-engram` for 50 GB more and 0.002 lower KL. q4x keeps BF16 PLE as the default on 128 GB
hosts and offers Q8_0 PLE for 64 GB hosts. With DFlash2 on math_proof the Q8_0 amalgam ran at 134.1 tok/s against
143.2 with BF16 PLE (24/24 identical greedy tokens); that measurement predates the GPU unpack. Q8_0 PLE gives no
speedup on a 128 GB box, because the BF16 table already stays in page cache there.

## Tradeoffs and pitfalls

- When requantizing from FP8, decode each value exactly as the serving engine's FP8 path does (here bf16-rounded
  `fp8 * 2^e`) before quantizing. Otherwise the quantized table encodes a different reference than the one the
  engine was checked against.
- Q6_K costs 50 GB more than IQ4_NL for 0.002 KL on dsx-t16; the gain is within run noise on dsx-ud. IQ4_NL costs
  about 0.006-0.007 KL on dsx-ud.
- A lossy PLE table only helps where RAM is short. On a machine that holds the BF16 table in page cache it costs
  quality (q4x: All-6 KL 0.14987 -> 0.15680, prose top-1 95.88% -> 95.34%) and buys nothing.
- Models that amplify the table output (Qwen4's sqrt gate) are more sensitive than Engram; measure per model, and
  use KL on high-teacher-mass positions (see [teacher-mass-masked-kl-buckets](<../methodology/teacher-mass-masked-kl-buckets.md>)), since masked chat-template positions
  inflate KL for every format.
- CPU dequant of quantized rows on the decode critical path is easy to miss: q4x's first Q8_0 path spent about
  500 us per step there. Ship the raw blocks to the GPU and unpack there.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [model : add DeepSeek-V4.1-Flash (deepseek41)](<https://github.com/ggml-org/llama.cpp/pull/30817>)
- [mw00/project-maya](<https://github.com/mw00/project-maya>)
- [deepseek-ai/DeepSeek-V4.1-Flash-1017](<https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017>)
- [unsloth/DeepSeek-V4.1-Flash-1017-GGUF](<https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF>)
- [unsloth/Qwen4-35B-A3B-GGUF](<https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF>)
- [Qwen4 35B-A3B: How to Run Locally](<https://unsloth.ai/docs/models/qwen4.md>)
- [Post by @danielhanchen](<https://x.com/danielhanchen/status/2112215677214044393>)

## Related techniques

- [N-gram / Engram table left on SSD and read row by row](<../offload-memory/ngram-table-paged-from-ssd.md>)
- [N-gram embedding (Engram/PLE) table kept off-GPU with token-id-triggered row gather overlapping layer 0](<./ngram-embedding-table-off-gpu-async-row-gather.md>)
- [Persistent pinned gather threads with atomic row claiming and layer-ordered readiness](<./persistent-pinned-engram-gather-threads.md>)
- [Engram prefill: per-chunk row dedup and chunk-start prefetch](<./engram-prefill-chunk-dedup-and-prefetch.md>)
- [PLE post-ops on GPU: signed-sqrt sigmoid gate and dilated causal depthwise conv](<./ple-gate-and-dilated-conv-on-gpu.md>)
- [Background page-cache pre-warm of large mmapped tables](<../offload-memory/background-page-cache-prewarm-mmapped-tables.md>)
- [Native GGUF block-format serving with per-format decoders](<../serving-system/gguf-native-block-decoders.md>)
- [FP8 block-scaled projection weights with an order-preserving GEMV](<../quant-weights/fp8-block-scaled-projection-exact-order-gemv.md>)
- [Separate KL on high-teacher-mass positions (mask chat-template prompt tokens)](<../methodology/teacher-mass-masked-kl-buckets.md>)

<!-- END GENERATED REFERENCES -->
