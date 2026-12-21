---
id: layer-outer-shared-kv-prefill-oracle
name: Layer-outer exact quantized-KV prefill with one shared transient BF16 oracle pair
category: kv-cache
secondary_categories:
  - prefill-batching
  - offload-memory
summary: Exact prefill of a quantized KV cache needs an unquantized K/V oracle for each quantized
  full-attention layer; instead of holding one BF16 oracle pair per layer, run layers outer over
  the whole prompt and reuse one session-owned BF16 oracle pair rebound per layer, choosing between
  that route and chunk-outer/per-layer oracles with a geometry-based byte planner; on gfx1100
  33,024 positions this saved 1.613554 GiB tracked peak and kept 16 full-attention layers INT8.
hardware:
  - AMD Radeon Pro W7900 (gfx1100, 48 GB)
  - AMD Radeon RX 7900 XTX (gfx1100, 24 GB)
hardware_features:
  - INT8 per-token/head KV with FP32 scales and no persistent BF16 mirror
  - transient BF16 prefill oracle pair
  - layer-outer vs chunk-outer prefill traversal
model_features:
  - dense/hybrid models with many full-attention layers
  - Qwen3.8-27B Q4_K_M, 16 full-attention layers
  - Qwen4Exp packed INT8 prefill
models:
  - Qwen3.8-27B Q4_K_M (gfx1100)
  - Qwen4Exp / Qwen3.8-Flash-Next (gfx1151)
bottleneck: VRAM capacity
related:
  - int8-per-token-head-kv-cache
  - mixed-layer-kv-precision-nonmonotonic-map
  - prefill-aliased-scratch-arena
  - hybrid-prefill-stage-chunking
  - kv-quantization-capacity-not-decode-speed
  - selective-bf16-shadow-copies
projects:
  - project: hipengine
    status: default
    date: 2026-09-01
    result: "gfx1100 Qwen3.8-27B Q4_K_M 33,024 positions: pure INT8 reduced live ownership 0.992065 GiB but 16 full-length BF16 prefill-oracle pairs added 2.015625 GiB (tracked peak +1.023560 GiB); layer-outer shared-oracle planner saved 1.613554 GiB tracked peak (17.330 GiB, 0.590 GiB below matched BF16) with all 16 full-attention layers INT8; RX 7900 XTX fixed-shape AR 32K: BF16 graph 979.118/31.701 tok/s prefill/decode vs bounded INT8 eager 978.626/33.761 (-0.050%/+6.499%), identical final IDs"
  - project: hipengine
    status: default
    date: 2026-09-01
    result: "Qwen4Exp packed INT8 prefill shared-oracle and layer-outer promotion on gfx1151: 1K/2K/4K/8K wall parity within 1.5% noise, identical generated IDs, 0.438 GiB lower tracked peak at every multi-chunk length; one pair per session rebound per layer, fails closed on non-slot-stable rounds or non-shared plans"
lineage:
  origin: Original to shisa-ai/hipEngine's quantized-KV prefill work; it treats the exact prefill
    oracle as a transient buffer whose count depends on layer-outer vs chunk-outer traversal and
    plans the cheaper lifetime from prompt geometry.
  credit:
    - shisa-ai/hipEngine contributors
  confidence: high
  source_urls:
    - https://github.com/shisa-ai/hipEngine
    - https://github.com/shisa-ai/hipEngine/blob/main/hipengine/runtime/qwen35_gguf_runner.py
    - https://github.com/shisa-ai/hipEngine/blob/main/docs/reference/KVCACHE.md
    - https://github.com/shisa-ai/hipEngine/blob/main/docs/reference/GGUF.md
---

## What it does

Exact prefill of a quantized KV cache appends INT8 K/V, but the layer's attention still needs an
unquantized BF16 K/V oracle during that prefill pass. The naive chunk-outer layout keeps one BF16
oracle pair per quantized full-attention layer alive until prefill exits; with 16 full-attention
layers at long context, the oracle pairs can cost more than the INT8 cache saves. Layer-outer
prefill walks all prompt layers outer and reuses a single session-owned BF16 oracle pair, rebinding
it to each layer as it runs. A geometry-based byte planner compares full-prompt hidden planes plus
one oracle pair against chunk-sized hidden planes plus N layer-local oracle pairs and selects the
cheaper route. The oracle is transient and released before decode; it is not a retained BF16
shadow.

## How it works

- **Plan oracle lifetime from geometry.** `_plan_gguf_int8_prefill_lifetime` chooses among `bf16`,
  `bf16_mirror`, `chunk_outer_direct_int8`, `layer_outer_shared_oracle` and
  `chunk_outer_layer_local_oracles`. The layer-outer model is `full-prompt hidden + 1 reusable
  BF16 K/V oracle pair`; the chunk-outer model is `chunk hidden + N layer-local oracle pairs`.
  Hidden capacity is planned separately from storage; deferred/DMS layer-outer starts chunk-sized
  and grows monotonically to the actual prompt.
- **One shared oracle, rebound per layer.** The shared oracle is one pair per session, not one per
  layer. Each layer writes its prefill K/V into the oracle, quantizes into the retained INT8 cache,
  and releases/rebinds the oracle for the next layer. All full-attention layers stay INT8 with
  FP32 per-token/head scales and no BF16 mirror.
- **Fail closed on non-shared plans.** The shared-oracle path rejects non-slot-stable rounds or
  non-shared plans and falls back to the planner-selected exact route rather than reading a stale
  oracle from another layer.
- **Measure peak, not just live ownership.** Pure INT8 lowered live ownership by 0.992 GiB on
  33,024 positions, but 16 oracle pairs added 2.016 GiB; the planner's win is tracked peak memory
  after oracle lifetime, and the transient oracle is freed before decode.

## Why it fits the hardware and the model

On 24-48 GB gfx1100 cards, a 27B hybrid with 16 full-attention layers has KV capacity dominated by
per-layer KV bytes. INT8 per-token/head storage lowers live ownership, but exact prefill needs BF16
values; keeping 16 full-length oracle pairs alive reverses the saving. Layer-outer traversal makes
one oracle pair enough, and the planner avoids paying full-prompt hidden memory when chunk-outer
with layer-local oracles is cheaper. The result keeps the quality/arithmetic contract exact while
making the transient prefill cost explicit.

## Results

| Measurement | Result |
|---|---|
| gfx1100 Qwen3.8-27B Q4_K_M, 33,024 positions, pure INT8 live ownership | -0.992065 GiB |
| 16 full-length BF16 prefill-oracle pairs | +2.015625 GiB; tracked peak +1.023560 GiB |
| Layer-outer shared-oracle planner | -1.613554 GiB tracked peak; 17.330 GiB, 0.590 GiB below matched BF16 |
| RX 7900 XTX 32K fixed-shape AR, BF16 graph vs bounded INT8 eager | prefill 979.118 vs 978.626 tok/s (-0.050%); decode 31.701 vs 33.761 tok/s (+6.499%); identical final IDs |
| Qwen4Exp packed INT8 shared-oracle / layer-outer on gfx1151 | wall parity within 1.5% at 1K/2K/4K/8K; identical IDs; 0.438 GiB lower tracked peak at every multi-chunk length |

The tail-four Hadamard variant saved 0.236206 GiB live but its four oracles raised peak by
0.267700 GiB; the direct no-oracle Hadamard shortcut was non-finite and rejected. The shared-oracle
path fails closed on non-slot-stable rounds or non-shared plans.

## Tradeoffs and pitfalls

- **Live ownership is not peak memory.** Always include transient oracle pairs in the comparison;
  a cache format can save live bytes while increasing tracked peak.
- **The planner is geometry-dependent.** Full-prompt hidden planes plus one oracle pair versus
  chunk hidden plus N oracles changes with prompt length, layer count and head geometry; re-run the
  planner when any of those change.
- **The oracle is transient, not a shadow.** Release it before decode; do not present the INT8
  path as retaining a BF16 mirror.
- **Non-shared plans must fall back.** Reusing one oracle across layers is only sound for
  slot-stable shared plans; reject other cases rather than risking stale data.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine>), [Citation 2](<https://github.com/shisa-ai/hipEngine/blob/main/hipengine/runtime/qwen35_gguf_runner.py>), [Citation 3](<https://github.com/shisa-ai/hipEngine/blob/main/docs/reference/KVCACHE.md>), [Citation 4](<https://github.com/shisa-ai/hipEngine/blob/main/docs/reference/GGUF.md>)

## Related techniques

- [INT8 KV cache with one scale per (position, head), chosen over NVFP4 by teacher KL](<./int8-per-token-head-kv-cache.md>)
- [Per-layer mixed BF16/INT8 KV retention with non-monotonic sensitivity and layer-local oracle correction](<./mixed-layer-kv-precision-nonmonotonic-map.md>)
- [Single aliased scratch arena for prefill buffers](<../prefill-batching/prefill-aliased-scratch-arena.md>)
- [Hybrid prefill stage chunking with append-then-attend cached attention](<../prefill-batching/hybrid-prefill-stage-chunking.md>)
- [KV cache quantization is a capacity lever, not a decode lever (Q8_0 costs 21.2% decode)](<./kv-quantization-capacity-not-decode-speed.md>)
- [Selective BF16 shadow copies of quantized weights for large batches](<../quant-weights/selective-bf16-shadow-copies.md>)

<!-- END GENERATED REFERENCES -->
