---
id: sharded-lm-head-post-copy-scheduler-fence
name: Vocab-sharded multi-GPU lm_head with narrow post-copy scheduler fence and pitched D2H
category: multi-gpu
secondary_categories:
  - gemm-gemv
  - launch-fusion
summary: Under layer-split multi-GPU serving (--split-mode layer), shard an untied large-vocab
  output.weight across all active GPUs, broadcast only the tiny final hidden vectors (24-72 KiB),
  record a narrow per-remote-backend event immediately after the activation copy so the producer
  GPU launches its local shard concurrently instead of waiting behind remote matmuls, and stream
  each shard directly into contiguous host logits via pitched async D2H with zero extra PCIe bytes.
hardware:
  - "3x GTX TITAN X (Maxwell, sm_52)"
  - "4x GTX TITAN X (Maxwell, sm_52)"
hardware_features:
  - PCIe 3.0 x16 (no NVLink)
  - CUDA per-backend events (matmul_inputs_ready)
  - pitched async D2H (ggml_backend_tensor_get_2d_async)
model_features:
  - large untied vocabulary lm_head (248,320 rows, Q6_K, 417 MB)
  - speculative verify batches (N = 1..6) and full-vocab temperature sampling
models:
  - Qwen4-35B-A3B
bottleneck: memory bandwidth
related:
  - vocab-sharded-sampling-across-gpus
  - pipeline-parallel-layer-split
  - sm52-in-place-per-row-planar-q6k-q8-0
projects:
  - project: "other:sm52-llama-cpp"
    status: adopted
    date: 2026-12-11
    result: "3x GTX TITAN X (sm_52), Qwen4-35B-A3B UD-Q4_K_XL (248,320-row Q6_K output.weight,
      82,752/82,752/82,816 split, pinned D2H included): before narrow fence, GPU2 serialized behind
      GPU1 (0/30 3-way overlap; N=3 2.525 -> 2.465 ms); after narrow matmul_inputs_ready fence,
      nvprof confirmed 30/30 simultaneous 3-way Planar Q6_K overlap (median 358/601/1599 us):
      N=1 1.552 -> 0.726 ms (2.14x), N=3 2.516 -> 1.064 ms (2.36x), N=6 5.823 -> 2.353 ms (2.47x);
      2,483,200/2,483,200 probe logits and full-model SHARD=0 vs SHARD=1 dumps 100% bit-exact;
      combined with GDN_F4 + NORM_SIGMOID + Q6K_BATCH lifted end-to-end 3x TITAN X decode +11.42% on
      cpp_algo (48.95 -> 54.54 tok/s), +8.82% on pp4k decode (48.24 -> 52.49 tok/s), and +7.40% on
      code_edit_json (62.50 -> 67.13 tok/s, 100% char-identical)"
lineage:
  origin: "Vocab-row sharding of Qwen4 output.weight across layer-split CUDA GPUs with a narrow
    post-copy scheduler fence in llama.cpp, inspired by Project Maya's run_sharded_head."
  credit:
    - "Aviv Sinai (@avivsinai)"
  confidence: high
  source_urls:
    - "https://github.com/ggml-org/llama.cpp"
    - "https://github.com/avivsinai/llama.cpp"
    - "https://github.com/mw00/project-maya"
---

## What it does

In PCIe-only multi-GPU setups without NVLink, layer-split execution (`--split-mode layer`) outperforms tensor parallelism across transformer layers because it avoids ~80 PCIe AllReduces per token (see [pipeline-parallel-layer-split](<./pipeline-parallel-layer-split.md>)). However, layer-split leaves the single largest weight matrix in the model — the untied `output.weight` (`248,320 x 2048` `Q6_K`, 417 MB) — running on only the final GPU while the other `N - 1` GPUs sit idle.

Sharding `output.weight` rows across all `N` GPUs requires **zero AllReduce** and **zero extra host D2H bytes**:

1. **Contiguous per-GPU shard weights:** Allocate 64-row-aligned contiguous `[2048, rows]` `Q6_K` shards on each active CUDA device (`82,752 / 82,752 / 82,816` on 3 GPUs; `62,080 x 4` on 4 GPUs) so each shard qualifies automatically for planar `Q6_K` MMVQ. Keep the canonical `output.weight` intact for LoRA, backend sampling, and MTP fallbacks (~398 MiB total across devices, ~100–133 MiB/GPU).
2. **Launch peers before local + narrow post-copy scheduler fence:** Broadcast only the cropped final hidden columns (`24 KiB` at `N=3`) to remote GPUs and expand remote shard matmuls before the producer GPU's local shard. In `ggml_backend_sched_compute_splits`, the generic inter-split barrier synchronizes on the previous split's full compute completion, which silently serialized GPU 2 behind GPU 1 (`0/30` 3-way overlap). Recognizing terminal independent output matmuls with private weights and recording a narrow `matmul_inputs_ready[b]` event immediately after each remote activation copy allows the producer GPU to wait **only** for the copy (preserving allocator safety) and launch its local matmul concurrently with all remote shards.
3. **Pitched direct D2H:** Read each shard `[rows, N]` directly into its band of the pinned host logits buffer via `ggml_backend_tensor_get_2d_async` (local pitch `rows * 4`, destination pitch `n_vocab * 4`, base `logits_out + vocab_start`). Total D2H traffic stays identical (`2,979,840 B` at `N=3`) and preserves full-vocabulary logits at **any** sampling temperature (unlike greedy-only local argmax).

## Measured results

On 3x GTX TITAN X (`sm_52`, PCIe 3.0 x16), `Qwen4-35B-A3B UD-Q4_K_XL` `Q6_K` `output.weight` + pinned D2H:

| Output columns (`N`) | Single GPU | Sharded (before fence fix) | Sharded (narrow fence) | Speedup |
|---:|---:|---:|---:|---:|
| `1` | `1.552 ms` | `1.237 ms` | **`0.726 ms`** | **2.14x** |
| `3` | `2.516 ms` | `2.465 ms` | **`1.064 ms`** | **2.36x** |
| `6` | `5.823 ms` | `3.960 ms` | **`2.353 ms`** | **2.47x** |

- `nvprof` verified simultaneous 3-way Planar `Q6_K` kernel overlap in **30/30** warmed trials (median kernel times `358 / 601 / 1599 us` for `N=1,3,6`), vs **0/30** before the fence fix.
- All `2,483,200` probe logits and full-model `LLAMA_CUDA_SHARD_OUTPUT=0` vs `1` dumps were **100% bit-exact** (`cmp` clean).

## Tradeoffs and pitfalls

- **Silent serialization behind generic scheduler barriers:** Adding multi-GPU graph branches without profiling the device timeline often appears to work while actually serializing the final shard behind an allocator-reuse sync. Always verify concurrent execution with per-device events or `nvprof`.
- **Extra VRAM for fallback safety:** Keeping the canonical `output.weight` alongside the shards costs one extra copy (~398 MiB split across GPUs, ~100–133 MiB/card). It gracefully falls back to single-GPU output if allocation fails or when LoRA / tied weights / device-side sampling are active.
- **Eval callbacks disable the fast path:** When a debug `callback_eval` is attached to the scheduler, disable the narrow fence (`first_remote = -1`) so per-node callbacks remain serialized.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [ggml-org/llama.cpp](<https://github.com/ggml-org/llama.cpp>)
- [avivsinai/llama.cpp](<https://github.com/avivsinai/llama.cpp>)
- [mw00/project-maya](<https://github.com/mw00/project-maya>)

## Related techniques

- [Sampling over a vocab-split lm_head across GPUs (local reduce, tiny gather)](<./vocab-sharded-sampling-across-gpus.md>)
- [Pipeline-parallel layer split across GPUs (PP2, contiguous layer blocks)](<./pipeline-parallel-layer-split.md>)
- [In-place per-row planar Q6_K and Q8_0 repacking with lock-free seqlock buffer registry](<../quant-weights/sm52-in-place-per-row-planar-q6k-q8-0.md>)

<!-- END GENERATED REFERENCES -->
