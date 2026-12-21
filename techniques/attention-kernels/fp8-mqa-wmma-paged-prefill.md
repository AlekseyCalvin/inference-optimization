---
id: fp8-mqa-wmma-paged-prefill
name: Paged FP8 MQA prefill with four WMMA waves per query and shared dense tiles
category: attention-kernels
secondary_categories:
  - kv-cache
  - numerics
  - prefill-batching
summary: "Split each 256-element query head across four waves and combine partial attention scores
  in shared memory. On gfx1151, dense prompts of at least 32 tokens let four queries reuse one paged
  FP8 key/value tile. Sparse queries use separate blocks."
hardware:
  - Radeon 8060S (gfx1151, Strix Halo RDNA3.5 APU)
hardware_features:
  - FP8 E4M3 paged KV cache with one UE8M0 scale per 128-wide block
  - 16x16x16 FP16 WMMA with FP32 accumulators
  - four waves per query token, each owning 64 output dimensions
  - LDS QK partial exchange
model_features:
  - 16 query heads, 1 KV head, head_dim 256 (MQA)
  - dense causal and sparse top-k indexer paths
  - paged KVLiveSpans tables and shuffled pages
models:
  - NemoChonk-Nano-95B-A7B-Preview (gfx1151)
bottleneck: compute
related:
  - fp8-e4m3-kv-cache
  - bf16-q-with-fp8-kv
  - gfx1151-wmma-flash-prefill-16q2kv-d256
  - gqa-shared-flash-prefill-mma-sync
  - fixed-fragment-index-scratch-free-attention
  - ordered-sparse-decode-three-pass-v2
projects:
  - project: hipengine
    status: default
    date: 2026-12-18
    result: "gfx1151 NemoChonk real checkpoint, 4096-token prompt: attention stage 720.54 -> 134.99 ms, total wall 5210.56 -> 4612.78 ms; prefill bench 512 650.3 -> 635.4 ms (787.3 -> 805.8 tok/s), 1024 1174.4 -> 1127.3 ms (872.0 -> 908.4 tok/s), 4096 5316.0 -> 4698.8 ms (770.5 -> 871.7 tok/s, -11.6%); quality gate PASS, combined delta NLL -0.00176 over 3,267 tokens, retrieval 16/16"
  - project: hipengine
    status: default
    date: 2026-12-18
    result: "Direct synthetic gfx1151 timing (16 heads, dim 256, FP8 paged): dense 512 tokens 1.84 -> 0.39 ms flash to WMMA; sparse 512 tokens x 2048 keys 16.18 -> 3.17 ms; parity max_abs <= 0.02, mean_abs <= 2e-4 across shuffled pages, non-multiple-of-16 top-k, -1 padding and all-invalid rows"
  - project: hipengine
    status: default
    date: 2026-12-19
    result: "gfx1151 NemoChonk dense4 owner (512-thread, 4 query tokens sharing one K/V LDS tile, K/V staged in separate passes in 58,752 bytes, 96 VGPR no spills): bitwise identical to single-token owner across dense 1-2048 tokens and sparse cases; real 4096 profile MQA attention 135.37 -> 124.72 ms, wall 3157.18 -> 3138.93 ms; prefill 512 456.5 -> 455.3 ms, 1024 756.5 -> 754.0 ms, 4096 3184.0 -> 3156.3 ms; dense microbench 1024 tokens 1.42 -> 1.07 ms, 2048 tokens 5.56 -> 3.90 ms"
lineage:
  origin: Original to shisa-ai/hipEngine's NemoChonk gfx1151 attention work; it combines the
    checkpoint's FP8 E4M3 paged KV contract with a WMMA prefill owner for the 16-head D256 MQA
    geometry while retaining strict flash/scalar fallbacks.
  credit:
    - shisa-ai/hipEngine contributors
  confidence: high
  source_urls:
    - https://github.com/shisa-ai/hipEngine
    - https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kernels/hip_gfx1151/nemochonk.hip
    - https://github.com/shisa-ai/hipEngine/blob/main/hipengine/runtime/nemochonk_device.py
    - https://github.com/shisa-ai/hipEngine/blob/main/docs/model-cards/MODEL-NEMOCHONK.md
---

## What it does

NemoChonk's 16-head, 256-dim MQA attention runs over an FP8 E4M3 paged KV cache whose scales are
one UE8M0 value per 128-wide block. The strict flash and scalar kernels are correct but slow for
prefill: they convert and reduce scores without matrix instructions. This kernel routes dense
causal and sparse indexer prefill through WMMA while preserving the FP8 cache's exact decode
path: one block owns one query token, four waves split the 256 output dimensions into 64-dim
groups, each wave computes its QK partial with FP16 WMMA over values decoded through the same
BF16 rounding as the strict flash path, publishes the partial through LDS, and accumulates its
output slice with a second WMMA after the online-softmax update.

## How it works

- **Geometry and admission.** The WMMA route is selected when FP8 KV cache is active, exact
  arithmetic is off, tokens are at least 16, and geometry is 16 heads x 256 dims. Other
  geometries, BF16 caches, exact-arithmetic verification, and short/unsupported paths keep the
  strict flash or scalar kernels.
- **FP8 decode with the strict rounding point.** Cache values are E4M3 decoded with the per-128
  block UE8M0 scale and rounded to BF16 exactly as the strict flash path does, then converted to
  FP16 for WMMA operands. The cache stays FP8; no dequantized KV copy is materialized.
- **Four-wave D256 split.** Each block owns one query token; four waves each own a 64-dim slice
  of the 256-dim head. Each wave computes its partial QK dot product, exchanges partials through
  LDS to form the score, runs the online-softmax update in FP32, and computes its 64-dim PV slice
  with a second WMMA. This avoids one wave holding the full D256 operand and output slice.
- **Paged and sparse inputs.** The kernel handles shuffled paged KV tables, dense causal masks,
  sparse indexer indices with `-1` padding and top-k tails, and all-masked rows. A non-zero
  prefix position and a non-multiple-of-16 top-k are covered by parity tests.
- **MTP and target runners.** Both target and MTP runners factor their MQA dispatch through the
  same selector, so the FP8 indexer/KV contract and the WMMA prefill route apply to both.
- **Dense four-token owner.** A later 512-thread kernel packs four dense query tokens into one
  workgroup, sharing one K/V LDS tile load and FP8 decode; each token keeps its own four-wave D256
  split and partial score exchange. K and V share one LDS buffer staged in separate passes to fit
  58,752 bytes (16 waves per CU, 96 VGPR, no spills). Per-token V masking keeps inactive causal
  keys bitwise equivalent to the single-token owner. Dispatch sends dense `tokens >= 32` to this
  owner; dense `< 32` and all sparse attention keep the single-token owner because each sparse
  query has its own key list. A 2-token shared-LDS variant spilled 72 bytes and was slower, so it
  was replaced.

## Why it fits the hardware and the model

On gfx1151, the FP8 cache halves trunk KV bytes, but prefill attention still needs enough matrix
work to fill the GPU. Packing the 16 query heads into WMMA rows and splitting D256 across four
waves gives each wave a manageable register/LDS footprint while reusing decoded cache tiles
across the head dimension. Keeping the strict BF16-rounding decode preserves the cache contract
and makes the WMMA route a speed variant, not a new quantization scheme.

## Results

| Measurement (gfx1151, NemoChonk, FP8 paged KV) | Before | After |
|---|---:|---:|
| Dense 512-token synthetic attention | 1.84 ms | 0.39 ms |
| Sparse 512 tokens x 2048 keys | 16.18 ms | 3.17 ms |
| Real-checkpoint 4096-token attention stage (single-token WMMA) | 720.54 ms | 134.99 ms |
| Real-checkpoint 4096-token total wall (single-token WMMA) | 5210.56 ms | 4612.78 ms |
| Dense4 4096-token attention stage (later baseline) | 135.37 ms | 124.72 ms |
| Dense4 4096-token total wall (later baseline) | 3157.18 ms | 3138.93 ms |
| Prefill 512 tokens | 650.3 ms (787.3 tok/s) | 635.4 ms (805.8 tok/s) |
| Prefill 1024 tokens | 1174.4 ms (872.0 tok/s) | 1127.3 ms (908.4 tok/s) |
| Prefill 4096 tokens | 5316.0 ms (770.5 tok/s) | 4698.8 ms (871.7 tok/s, -11.6%) |

The real-checkpoint quality/retrieval gate passed against strict BF16 with combined delta NLL
-0.00176 over 3,267 tokens (limits +0.005 mean / +0.02 category), categories code -0.00194,
general_en -0.00382, general_ja +0.00023, mixed_ja_en +0.00371, long_retrieval -0.01399,
retrieval 16/16 both arms, top-1 agreement 0.9783 (diagnostic).

## Tradeoffs and pitfalls

- **WMMA is not bitwise identical to strict flash.** Parity is checked in the BF16 precision
  class (`max_abs <= 0.02`, `mean_abs <= 2e-4`); exact arithmetic keeps the strict path.
- **Admission is geometry-specific.** Keep the fallback for BF16 KV, short token counts, other
  head dimensions, and exact verification; do not force the WMMA owner onto unsupported shapes.
- **FP8 cache contract is per-128 UE8M0.** The kernel relies on the same block-scale decode and
  BF16 rounding as the strict path; changing scale layout or rounding requires re-running parity.
- **The win is prefill-stage, not decode.** This route addresses prefill attention; decode still
  uses the paged decode kernel and should be measured separately.
- **Dense4 is dense-only.** Sparse attention keeps the single-token owner; a shared-LDS 2-token
  variant spilled 72 bytes and was slower. Check both sides of the 32-token dispatch boundary.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine>), [Citation 2](<https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kernels/hip_gfx1151/nemochonk.hip>), [Citation 3](<https://github.com/shisa-ai/hipEngine/blob/main/hipengine/runtime/nemochonk_device.py>), [Citation 4](<https://github.com/shisa-ai/hipEngine/blob/main/docs/model-cards/MODEL-NEMOCHONK.md>)

## Related techniques

- [FP8 E4M3 KV cache with per-head, per-tensor or block scaling](<../kv-cache/fp8-e4m3-kv-cache.md>)
- [Keep Q in BF16 with an FP8 KV cache instead of quantizing Q to FP8](<./bf16-q-with-fp8-kv.md>)
- [gfx11 WMMA causal flash prefill for 16Q/2KV/D256 with two-wave D256 split and LDS QK partial exchange](<./gfx1151-wmma-flash-prefill-16q2kv-d256.md>)
- [FlashAttention-2-style mma.sync prompt attention sharing K/V tiles across the GQA group](<./gqa-shared-flash-prefill-mma-sync.md>)
- [Static WMMA fragment indexing to avoid per-thread scratch](<./fixed-fragment-index-scratch-free-attention.md>)
- [Three-pass ordered sparse decode: warp-tree scores, associative max-scan coefficients, staged-tile values](<./ordered-sparse-decode-three-pass-v2.md>)

<!-- END GENERATED REFERENCES -->
