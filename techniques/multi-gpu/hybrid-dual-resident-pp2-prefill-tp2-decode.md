---
id: hybrid-dual-resident-pp2-prefill-tp2-decode
name: Hybrid dual-resident micro-batched PP=2 prefill with seamless TP=2 decode
category: multi-gpu
secondary_categories:
  - prefill-batching
  - kv-cache
summary: "On asymmetric PCIe dual-GPU desktops without NVLink or P2P (PCIe 4.0 x16 + PCIe 3.0 x4 PCH), TP=2 prefill spends over 60% of wall time in 104 activation all-reduces (~252 ms out of 400 ms at M=512). Mirroring the complement TP half of each GPU's pipeline layers (+3.28 GB/GPU weights + 0.24 GB/GPU shadow KV) lets GPU0 run full layers 0..25 and GPU1 run full layers 26..51 across MB=128 micro-batches with zero TP=2 all-reduces and a single ~3 ms bidirectional DMA KV sync—lifting pp=512 from 389.9 ms (1,313 tok/s) to 262.3 ms (1,952 tok/s, 1.49x) and single-pipeline pp=2048 to 1,019 ms (2,010 tok/s) while keeping TP=2 CUDA graphs intact for decode and speculative verify."
hardware:
  - NVIDIA GeForce RTX 3090 (sm_86)
hardware_features:
  - asymmetric PCIe topology without P2P (PCIe 4.0 x16 + PCIe 3.0 x4 PCH)
  - Write-Combined mapped host pipeline handoff
  - bidirectional pinned-host DMA KV sync
model_features:
  - dense 30B W4A8 model with GQA-16 (2 KV heads total -> 1 peer KV head/GPU)
  - hybrid SWA-2048 + Global INT8 KV cache
  - 5-layer DFlash-2 drafter requiring target taps at layers [1, 13, 25, 37, 49]
models:
  - Muse-Glimmer-1.5-30B
bottleneck: pcie_bandwidth
projects:
  - project: mgx
    status: default
    date: 2026-12-19
    result: "2x NVIDIA GeForce RTX 3090 (230 W cap, Muse-Glimmer-1.5-30B-INT4, ctx=131072): VRAM 11.11 / 11.15 GB (+3.52 GB/GPU), pp=512 389.9 ms (1,313 tok/s) -> 262.3 ms (1,952 tok/s, 1.49x); single-pipeline pp=2048 1,187.8 ms (1,724 tok/s) -> 1,019.1 ms (2,010 tok/s, +16.6%); BF16 local partial sums improved golden logit parity vs Q8_0 TP=2 all-reduce; DFlash-2 verify 9/15 accepted."
lineage:
  origin: "Roofline optimization in mgx after M=512 profiling showed 104 Q8_0 TP=2 all-reduces consumed 252 ms (63%) of prefill time while >12 GB/GPU VRAM sat unused."
  credit:
    - mgx contributors
  source_urls:
    - https://github.com/lxe/mgx
  confidence: high
related:
  - nccl-free-allreduce-via-mapped-host-memory
  - asymmetric-pch-pcie-tp2-wire-ceiling-findings
  - lock-free-cross-gpu-handoff-mapped-host-wait-value
  - int8-per-token-head-kv-cache
---

## What it does

When a quantized 30B model uses only `~7.5 GB/GPU` under `TP=2` on dual 24 GB GPUs, over `12 GB/GPU` of VRAM sits idle while `TP=2` prefill is bottlenecked by 104 activation all-reduces across a slow PCIe link (`753 MB` = `252 ms` at `M = 512` over PCIe 3.0 x4). **Hybrid Dual-Resident PP=2 Prefill + TP=2 Decode** trades `+3.52 GB/GPU` of spare VRAM to mirror the complement TP shard of each GPU's pipeline half (`GPU0` holds full layers `0..25`, `GPU1` holds full layers `26..51`), runs micro-batched `PP=2` during prefill (`0` TP=2 all-reduces, `1` BF16 pipeline hop), syncs the newly written complement KV heads via a single `~3 ms` bidirectional DMA pass, and switches back to `TP=2` CUDA graphs for low-latency decode and speculative verification.

## How it works

1. **Complement-half weight mirroring (`+3.28 GB/GPU`):**
   - Under `TP=2`, GPU0 holds shard 0 of layers `0..51` and GPU1 holds shard 1 of layers `0..51`.
   - At load time (opt-out via `MGX_PP2_PREFILL=0`), GPU0 additionally loads shard 1 of layers `0..25` and GPU1 loads shard 0 of layers `26..51`, plus a shadow `pp_peer_kv` buffer (`+0.24 GB/GPU` at `ctx = 131072`) for the 1 complement KV head of its 26 pipeline layers.
2. **Micro-batched 2-stage pipeline (`MB = 128`, up to 2048 tokens/pipeline):**
   - Split the prompt into `MB = 128` micro-batches (streamed up to `2048` tokens in one pipeline so `pp = 2048` runs `16 × 128` micro-batches with only a **5.9% bubble**, compared to four 512-token chunks with 20% bubble each).
   - For each micro-batch, GPU0 evaluates own + peer TP shards locally into `partial_h` and `partial_peer`, then calls the fused epilogue kernel in **local VRAM BF16 mode** (`peer_mode == 3`)—eliminating PCIe traffic and improving numerical parity vs `Q8_0` all-reduces.
   - After layer 25, GPU0 publishes the BF16 hidden state `[mb_len, H]` once to WC mapped host memory and signals `SYNC_SLOT_PP_MB0 + mb`.
   - GPU1 waits on the flag, pulls the BF16 hidden state fused with layer 26's PreNorm + INT8 quantization, and runs full layers `26..51` concurrently with GPU0's next micro-batch.
   - On the final micro-batch, GPU1 computes `final_norm` for the last token, sends the 1-token INT8 `xq` (`6.8 KB`) back to GPU0, and both GPUs run vocab-sharded `lm_head` top-64 in parallel.
3. **Bidirectional DMA KV sync (`~3 ms` for 512 tokens):**
   - With GQA-16 (`32Q / 2KV` → 1 KV head per TP shard), the entire complement KV state written during a 512-token prefill across 26 layers is only `~6 MB/direction`.
   - Concurrent D2H followed by concurrent H2D through a 32 MB pinned host staging buffer copies GPU0's peer KV (`0..25`) to GPU1 and GPU1's peer KV (`26..51`) to GPU0. For continuation prefills (`pos > 0`), the reverse pass warms up `pp_peer_kv` first.
4. **Compact speculative tap exchange:**
   - GPU0 captures DFlash-2 taps `[1, 13, 25]` locally; GPU1 captures taps `[37, 49]` into compact `[m, 2, H]` storage, DMA-copies them once to GPU0 after the pipeline completes, and scatters slots `3, 4` into GPU0's 5-tap buffer.

## Results

Measured on 2× NVIDIA GeForce RTX 3090 (230 W cap, PCIe 4.0 x16 + PCIe 3.0 x4 PCH, `Muse-Glimmer-1.5-30B-INT4`) in `mgx`:

| Prefill Config | `pp=512` | `pp=2048` | Notes |
|---|---:|---:|---|
| TP=2 Q8_0 (baseline, 104 PCIe syncs) | 389.9 ms (1,313 tok/s) | ~1,560 ms (~1,313 tok/s) | 252 ms in PCIe all-reduce at `pp=512` |
| PP=2 `MB=64` (512-tok chunks) | 271.5 ms (1,886 tok/s) | — | Reads weights 8× per 512 tok |
| **PP=2 `MB=128` (512-tok chunks)** | **262.3 ms (1,952 tok/s)** | 1,187.8 ms (1,724 tok/s) | **1.49× faster on `pp=512`** |
| PP=2 `MB=256` (512-tok chunks) | 303.8 ms (1,685 tok/s) | 1,314.0 ms (1,559 tok/s) | 33% pipeline bubble (`2` MBs/chunk) |
| **PP=2 `MB=128` (2048-tok single pipeline)** | **262.3 ms (1,952 tok/s)** | **1,019.1 ms (2,010 tok/s)** | **5.9% bubble + 1 KV sync** |

## Tradeoffs and pitfalls

- **Micro-batch sizing (`MB = 128`):** `MB = 64` doubles weight reads (`271.5 ms`), while `MB = 256` induces a `1/3` pipeline bubble on 512-token prompts (`303.8 ms`). `MB = 128` hits the compute-vs-bubble sweet spot and scales to `2,010 tok/s` on single-pipeline `pp = 2048`.
- **VRAM tradeoff:** Consumes `+3.52 GB/GPU` (`11.11 / 11.15 GB` total at `ctx = 131072`). Always provide an opt-out flag (`MGX_PP2_PREFILL=0`) for tighter VRAM budgets.
- **Avoid GPU activation buffer overflow on long pipelines:** Reuse GPU0's `512`-token activation scratch per micro-batch by uploading each micro-batch slice from a `2048`-token pinned host embedding buffer rather than uploading all 2048 embeddings to GPU0 at once.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [lxe/mgx](<https://github.com/lxe/mgx>)

## Related techniques

- [NCCL-free TP all-reduce through write-combined mapped host memory inside CUDA graphs](<./nccl-free-allreduce-via-mapped-host-memory.md>)
- [Asymmetric PCIe 4.0 x16 + PCIe 3.0 x4 PCH TP=2 wire ceiling and WC-read pitfalls](<./asymmetric-pch-pcie-tp2-wire-ceiling-findings.md>)
- [Lock-free cross-device handoff via flags in mapped write-combined host memory (cuStreamWaitValue32/WriteValue32)](<./lock-free-cross-gpu-handoff-mapped-host-wait-value.md>)
- [INT8 KV cache with one scale per (position, head), chosen over NVFP4 by teacher KL](<../kv-cache/int8-per-token-head-kv-cache.md>)

<!-- END GENERATED REFERENCES -->
