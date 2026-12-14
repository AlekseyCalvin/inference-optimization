---
id: engram-prefill-chunk-dedup-and-prefetch
name: "Engram prefill: per-chunk row dedup and chunk-start prefetch"
category: model-specific
secondary_categories:
  - prefill-batching
  - offload-memory
summary: Engram (n-gram memory) rows depend only on token ids, so dsx's prefill gathers each chunk's
  rows once per distinct id (sort + dedup, 32 reader threads; 3x fewer reads) and, since 2026-10-26,
  hashes and gathers both Engram layers' rows on a helper thread at chunk start so the layer loop
  never waits; 8K prefill on 2x RTX 3090 went 918 -> 954 tok/s cold and 1,001 -> 1,016 warm on a
  repetitive prompt, 792 -> 866 and 919 -> 937 on a code prompt, with byte-identical logits.
hardware:
  - 2x RTX 3090 (sm_86)
  - i7-12700K
  - 128 GB DDR4-3200
  - NVMe
  - Apple M5 Ultra (80-core GPU, 512 GiB unified memory, Metal 4.1)
hardware_features:
  - page cache
  - NVMe queue depth
  - host threads
  - mmap(MADV_RANDOM)
  - MTLSharedEvent
model_features:
  - Engram n-gram embedding tables at layers 1 and 14
  - rows addressed by hashed token n-grams
  - per-layer n-gram embedding (PLE) table in Qwen-family models
models:
  - DeepSeek-V4.1-Flash-1017
  - DeepSeek-V4.1-Flash-1214
  - Qwen4-35B-A3B (Strata PLE variant)
bottleneck: host RAM
related:
  - persistent-pinned-engram-gather-threads
  - readahead-tuning-for-mapped-weights
  - background-page-cache-prewarm-mmapped-tables
  - ple-gate-and-dilated-conv-on-gpu
  - large-prefill-chunk-size
projects:
  - project: dsx
    status: default
    date: 2026-10-17
    result: 3x fewer Engram row reads per prefill chunk (commit message); part of 8K prefill 478 -> 508
      tok/s with the other prefill changes
  - project: dsx
    status: default
    date: 2026-10-26
    result: "8K prefill, T16 v1: fixture cold 917-918 -> 953-955 tok/s (+3.9%), warm 1,000-1,003 ->
      1,015-1,017 (+1.5%); code prompt cold 791-793 -> 866 (+9.4%), warm 918-920 -> 936-938 (+2.0%);
      0 ms waited for rows"
  - project: other:strata
    status: default
    date: unknown
    result: "unmeasured here: next chunk's host-RAM PLE rows gathered on a background thread, PLE
      projections as two full-chunk GEMMs"
  - project: dsx-metal
    status: default
    date: 2026-12-14
    result: "Apple M5 Ultra (512 GiB), DeepSeek-V4.1-Flash-1214: 0.21 ms GPU Engram cost per decode step, 3,313.3 tok/s 4K cold prefill lossless and 3,139.6 tok/s 2K prefill --turbo, zero weight conversion"
lineage:
  origin: Row dedup per chunk is original to dsx (project contributors, 2026-10-17). The chunk-start
    prefetch follows Project Maya's (Peasant Smith's) V4.1 prefill change, which gathers Engram rows
    for the whole prompt ahead of the layers; dsx implemented its own per-chunk version.
  credit:
    - project contributors (dsx)
    - Peasant Smith (@PeasantSmith, mw00/project-maya)
    - "@sorek_UK (tweet that surfaced Maya's prefill change)"
    - Niko1221 (Strata PLE batch)
  confidence: high
  source_urls:
    - https://github.com/Niko1221/Strata
    - https://github.com/mw00/project-maya
    - https://huggingface.co/peasantsmith/DeepSeek-V4.1-Flash-1017-Maya-GGUF
    - https://x.com/peasantsmith/status/2113269229654769862
    - https://x.com/servasyy_ai/status/2113450585198641208
    - https://x.com/sorek_UK/status/2114857728401137737
---

## What it does

DeepSeek V4.1 Flash has two Engram layers (1 and 14). Each looks up rows of a very large n-gram embedding table by
hashing the preceding tokens, then projects and gates them into the residual. dsx keeps the tables on NVMe/page
cache (an IQ4_NL table in later builds), so during prefill each Engram layer used to read thousands of scattered rows
from host memory or disk while both GPUs idled. Two changes remove that stall without touching arithmetic:

1. Dedup per chunk (2026-10-17). Prompts repeat n-grams, so gather each distinct row id once and expand back to
   per-token order. The commit message counts 3x fewer reads.
2. Prefetch at chunk start (2026-10-26). Row ids depend only on token ids, never on activations, so the whole
   chunk's rows for both Engram layers can be hashed and gathered on a helper thread as soon as the chunk's tokens
   are known, while the GPUs run layer 0 (and layers 2-13 before the second table is needed).

## How it works

Dedup (`prefill_engram`, `[revision omitted]`): compute all hashes for the chunk (`engram_hashes_for` over the history, one
entry per token per `(ngram - 1) * heads`), copy and `sort_unstable` + `dedup` them, split the distinct ids over 32
plain `std::thread::scope` threads that each copy their rows into a dense buffer (32 threads keep the NVMe queue
deep; rayon was avoided because its pool shares cores with the spinning CPU-expert workers), then fill the
per-token buffer by `binary_search` into the distinct rows and upload it once (`htod_sync`).

Prefetch (`[revision omitted]`, `DSX_ENGRAM_PREFETCH`, default on): after the chunk's tokens are appended to the Engram
history, the chunk driver clones the history and spawns a helper that calls `engram_gather(m, hist, tn, eidx)` for
each Engram layer in layer order (layer 1 first) and sends each `EngramRows {eidx, rows, n, distinct, hash_s,
gather_s}` into an mpsc channel. `prefill_layers` gets the receiver; at an Engram layer `prefill_engram` does
`rx.recv()`, checks that the rows are for the expected layer index, uploads them, and continues with the Engram
GEMM and gate. `DSX_ENGRAM_PREFETCH=0` restores the inline gather. With `DSX_PROF` the log line reports rows,
distinct rows, hash, gather and wait time per layer.

Strata's PLE analogue (`STRATA_PLE_BATCH=1`, Qwen4-35B-A3B) works the same way one chunk ahead: a background CPU
thread gathers the next chunk's host-RAM PLE rows while the GPU processes the current chunk, and the PLE projections
run as two full-chunk GEMMs instead of per-token work.

## Why it fits the hardware and the model

The Engram read is pure host I/O (page faults from NVMe when cold, memcpy from page cache when warm) with no
dependence on GPU results, so it can start at the earliest moment the token ids exist. On the test machine the GPUs need roughly
a layer's worth of time before layer 1 and fourteen layers before layer 14, which is enough to hide a 0.2-1.1 s
gather per 8K chunk. Dedup pays because natural prompts repeat n-grams heavily: the repetitive 8K fixture had 1,586
distinct trigrams (38K distinct rows per layer), the dsx-source code prompt 5,753 (125K rows).

## Results

8K prefill on the test machine (`prefill-bench`, T16 v1 GGUF, one 8,192-token chunk, ctx 262,144, fixed placement, the
2026-10-25 prefill profile flags; page cache dropped before each process; round 0 cold from NVMe, rounds 1-2 warm;
order base, pf, pf, base; tok/s):

| Prompt | Distinct rows / layer | Base cold | Prefetch cold | Base warm | Prefetch warm |
|---|---:|---:|---:|---:|---:|
| `prompt8000.ids` (repetitive fixture) | 38K | 917.1, 918.5 | 953.3, 954.6 (+3.9%) | 1000.0-1002.8 | 1015.4-1016.6 (+1.5%) |
| `prompt8000_code.ids` (dsx source + docs) | 125K | 793.1, 791.3 | 866.2, 866.3 (+9.4%) | 917.8-920.0 | 936.3-938.3 (+2.0%) |

Inline gather cost per Engram layer before the change (`DSX_PROF`): fixture 205 ms cold / 78 ms warm, code prompt
543 / 128 ms, plus 2 ms hashing and 21 ms upload. With prefetch the layer loop waited 0 ms for rows in every
profiled round; the 2 x 21 ms upload is the only Engram host time left on the critical path. Logits are
byte-identical.

The dedup commit is part of FINDINGS section 5's prefill line: tensor-core attention for long chunks, deduplicated
Engram reads, no host stalls before the expert stream and four staging buffers took 8K prefill from 478 to 508
tok/s. The same idea on the AMD MI325X batched path (`489574c`, 2026-10-21) reads Engram rows on 256 I/O threads and
fetches layer 14's table while layers 0-13 run. On Apple M5 Ultra, `dsx-metal` (2026-12-14) maps the raw
safetensors Engram shards directly with `mmap(MADV_RANDOM)`, performs 64-way radix deduplication on GCD threads, and
synchronizes layer 1 and layer 14 independently via `MTLSharedEvent` with double-buffered next-chunk prefetch (`0.21 ms`
GPU Engram cost at `M = 1`, `3,313.3 tok/s` 4K lossless prefill).

## Tradeoffs and pitfalls

- The predicted gain from an old profile was far too high. Before building, the agent quoted FINDINGS' ~4.4 s of
  Engram gather per ~16 s 8K prefill and estimated 508 -> 650-700 tok/s; that figure predated the dedup and the
  IQ4_NL table, and by 2026-10-26 the stage cost only 0.2-1.1 s. Re-profile before budgeting a change.
- Cold-cache gains are larger than warm ones (+9.4% vs +2.0% on code); benchmark both, dropping the page cache
  before each process.
- One more helper thread per chunk and a cloned history; on a box where CPU-expert workers spin on every core, the
  helper competes with them (the reason dsx uses plain threads, not rayon's shared pool).
- The prefetch must deliver rows in layer order and the consumer must check the layer index; a mismatch is a bug,
  not a slow path.
- Per-chunk prefetch still serializes chunk N's gather against chunk N's first layers. Maya's version gathers the
  whole prompt in one sorted, sequential pass at request arrival, overlapped with chunk 1; dsx did not adopt that
  form because the measured remaining wait was already 0 ms.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Niko1221/Strata](<https://github.com/Niko1221/Strata>)
- [mw00/project-maya](<https://github.com/mw00/project-maya>)
- [peasantsmith/DeepSeek-V4.1-Flash-1017-Maya-GGUF](<https://huggingface.co/peasantsmith/DeepSeek-V4.1-Flash-1017-Maya-GGUF>)
- [Post by @peasantsmith](<https://x.com/peasantsmith/status/2113269229654769862>)
- [Post by @servasyy_ai](<https://x.com/servasyy_ai/status/2113450585198641208>)
- [Post by @sorek_UK](<https://x.com/sorek_UK/status/2114857728401137737>)

## Related techniques

- [Persistent pinned gather threads with atomic row claiming and layer-ordered readiness](<./persistent-pinned-engram-gather-threads.md>)
- [Match kernel readahead to the access pattern of mapped weight files](<../hardware-os/readahead-tuning-for-mapped-weights.md>)
- [Background page-cache pre-warm of large mmapped tables](<../offload-memory/background-page-cache-prewarm-mmapped-tables.md>)
- [PLE post-ops on GPU: signed-sqrt sigmoid gate and dilated causal depthwise conv](<./ple-gate-and-dilated-conv-on-gpu.md>)
- [Larger prefill chunks to amortize per-chunk costs](<../prefill-batching/large-prefill-chunk-size.md>)

<!-- END GENERATED REFERENCES -->
