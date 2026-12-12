---
id: q8-1-activation-cache-precise-invalidation
name: Root-buffer Q8_1 activation cache invalidation and preallocated graph-safe slots
category: launch-fusion
secondary_categories:
  - gemm-gemv
  - low-level-gpu
summary: Caching quantized Q8_1 activations across fan-out consumers (such as hyper-connection or
  RMSNorm outputs feeding multiple Q8_0/Q4_K projections) avoids redundant quantization launches,
  but blanket-clearing the cache on every in-place CPY or SET_ROWS write silently drops valid entries
  (40 redundant quantize_q8_1 launches per token on Qwen4-35B-A3B). Resolving in-place write ranges to
  their contiguous root backing buffer and preallocating fixed-size cache slots eliminates all 40
  redundant launches (+1.67 tok/s raw tg32, 0 changed bits across 32.28M logits) while avoiding CUDA
  graph replay use-after-free bugs from dynamic slot reallocation.
hardware:
  - RTX 3090 (sm_86)
  - 2x RTX 3090 (sm_86)
hardware_features:
  - CUDA graphs
  - quantized Q8_1 activations
  - byte-range aliasing analysis
model_features:
  - multi-consumer activation fan-out (Q/K/V, gate/up, GDN beta/alpha)
  - hyper-connection (DSV4 HC) pre-norm outputs
  - in-place recurrent SSM state copies (CPY) and KV cache updates (SET_ROWS)
models:
  - Qwen4-35B-A3B
bottleneck: latency/launch
related:
  - producer-epilogue-activation-quant
  - cuda-graph-lifetime-safety-rules
  - q8-0-planar-dp4a-gemv
  - fused-residual-add-rmsnorm
projects:
  - project: "other:sm52-llama-cpp"
    status: adopted
    date: 2026-12-12
    result: "2x RTX 3090 (sm_86), Qwen4-35B-A3B UD-Q4_K_XL, CUDA graphs ON: precise root-buffer
      invalidation eliminated 40 redundant quantize_q8_1 launches/token (30x from ssm_conv_state CPY +
      10x from KV SET_ROWS), lifting raw tg32 +1.67 tok/s (147.92 -> 149.92 tok/s combined with
      planar Q8_0 v2) with 0 changed bits across 32,281,600 full-vocab logits (graphs OFF and ON)."
lineage:
  origin: Original root-cause analysis and fix in a llama.cpp CUDA backend fork on 2x RTX 3090
    (sm_86), extending activation quantization reuse with root-buffer byte-range invalidation and
    fixed-slot graph lifetime safety.
  credit:
    - "Aviv Sinai (@avivsinai)"
  confidence: high
  source_urls:
    - https://github.com/ggml-org/llama.cpp
    - https://github.com/avivsinai/llama.cpp
---

## What it does

Quantized CUDA mat-vec (`MMVQ`) paths in `llama.cpp` quantize each FP32 activation vector into `Q8_1` before running `dp4a` dot products. In transformer and hybrid Gated DeltaNet / MoE blocks, the same normalized activation vector fans out to multiple independent projections (for example `q`, `k`, `v`, `ssm_beta`, `ssm_alpha`, `gate`, `up`, and `shared_expert`). Caching the most recent `Q8_1` activation buffers in a small device-side slot table lets downstream consumers skip re-quantizing the same input.

Two subtle bugs break this cache in practice:

1. **Blanket invalidation on unrelated in-place ops:** When an in-place state update (`GGML_OP_CPY` into the SSM convolution state or `GGML_OP_SET_ROWS` into the KV cache) executes between two consumers of the same hidden state, a conservative cache invalidator that treats `CPY`/`SET_ROWS` as opaque writes wipes all cache slots—even though the written destination lives in a completely disjoint buffer.
2. **CUDA graph replay use-after-free (UAF):** If cache slots grow or reallocate lazily on demand (calling `cudaFree` / `cudaMalloc`), a previously captured CUDA graph that baked in the old slot pointer will read freed memory on replay.

This technique resolves every node's destination write range to its root contiguous backing buffer for exact byte-range overlap checks, and preallocates fixed-size device slots once before graph capture.

## How it works

1. **Root-buffer destination resolution:**
   - For standard out-of-place ops, the modified byte range is `[dst->data, dst->data + ggml_nbytes(dst))` (or the root `view_src` range if `dst` is a view).
   - For `GGML_OP_CPY`, the mutated storage is `node->src[1]` (the copy destination), not just `node->data`; resolving `src[1]` through its `view_src` chain gives the exact backing buffer written (for example the recurrent `ssm_conv_state` buffer).
   - For `GGML_OP_SET_ROWS` (and fused KV/SSM state scatter kernels), resolving the target tensor to its root backing buffer yields the exact KV/state cache range rather than triggering a global flush.
   - Any non-contiguous or unresolvable write conservatively falls back to full cache invalidation so soundness is never weakened.
2. **Byte-range overlap invalidation:** Only cache entries whose source FP32 byte range overlaps the resolved destination write range are evicted. Because the normalized residual/hidden activation buffer is disjoint from both the SSM convolution state and the KV cache, cached `Q8_1` activations survive across both ops.
3. **Graph-safe fixed-size slot preallocation:** Each cache slot is allocated once up to a fixed cap (covering decode and small speculative verify widths) and never freed or grown during graph capture or replay. Oversized prefill tensors bypass the cache instead of resizing slots, satisfying CUDA graph pointer-lifetime invariants (see [cuda-graph-lifetime-safety-rules](<./cuda-graph-lifetime-safety-rules.md>)).

## Why it fits the hardware and the model

Hybrid SSM + sparse-attention MoE models (`Qwen4-35B-A3B`) interleave `ssm_conv_state` (`CPY`, 30 layers) and KV updates (`SET_ROWS`, 10 attention layers) right in the middle of each layer's consumer fan-out from `dsv4_hc_pre`. On dual RTX 3090 GPUs (`sm_86`) running under CUDA graphs, each redundant `quantize_q8_1` launch is tiny in bytes read yet adds kernel launch/scheduling latency and L2 churn 40 times per generated token. Eliminating those 40 launches directly shortens the critical path without changing a single arithmetic operation.

## Results

Measured on 2x RTX 3090 (`sm_86`, PCIe 3.0 x16 CPU root ports, 370 W power limit, CUDA graphs ON) running `Qwen4-35B-A3B` (`UD-Q4_K_XL`, `-sm layer -ts 1/1 -fa 1`):

| Metric | Blanket invalidation | Precise root-buffer invalidation | Delta |
|---|---:|---:|---:|
| Redundant `quantize_q8_1` launches / token | 40 (30 `CPY` + 10 `SET_ROWS`) | **0** | **-40 launches / token** |
| Raw decode `tg32` (isolated ablation) | baseline | **+1.67 tok/s** | **+1.1%** |
| Full-vocab parity (32,281,600 logits, graphs OFF & ON) | reference | **0 changed bits** | bit-exact |

Combined with planar `Q8_0` v2 kernels on the same build, raw `Qwen4-35B-A3B` (`UD-Q4_K_XL`) moved from `147.92 ± 0.25` to `149.92 ± 0.28 tok/s` (`tg32`), `pp5` from `458.33` to `481.82 tok/s` (`+5.1%`), and `pp6` from `521.83` to `545.18 tok/s` (`+4.5%`).

## Tradeoffs and pitfalls

- **Fused kernels must invalidate all written outputs:** When a multi-op fusion (such as a fused SSM state copy or fused `dsv4_hc_post` + `RMSNorm` + `MUL`) writes more than one output tensor, the invalidator must check every output buffer of the fused subgraph, not only the final node.
- **Never grow cache buffers inside graph capture:** Dynamically resizing a cache slot on an unexpected batch size invalidates previously captured graph pointers and causes asynchronous `illegal memory access` faults on later replays. Always bypass the cache when an input exceeds the preallocated slot size.
- **Verify with graphs both OFF and ON:** Stale-cache bugs often show up only after a specific sequence of ops; validate against full-vocab reference logits in both eager and graph modes.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [ggml-org/llama.cpp](<https://github.com/ggml-org/llama.cpp>)
- [avivsinai/llama.cpp](<https://github.com/avivsinai/llama.cpp>)

## Related techniques

- [Producer kernels emit the next GEMV's quantized activations](<./producer-epilogue-activation-quant.md>)
- [CUDA graph capture and lifetime safety rules](<./cuda-graph-lifetime-safety-rules.md>)
- [Planar repacked Q8_0 decode GEMV with int8 activations and dp4a](<../gemm-gemv/q8-0-planar-dp4a-gemv.md>)
- [Fused residual add + RMSNorm](<./fused-residual-add-rmsnorm.md>)

<!-- END GENERATED REFERENCES -->
