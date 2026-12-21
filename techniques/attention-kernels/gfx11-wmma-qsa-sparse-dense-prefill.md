---
id: gfx11-wmma-qsa-sparse-dense-prefill
name: gfx11 WMMA QSA sparse/dense prefill attention with block-union sparse packing
category: attention-kernels
secondary_categories:
  - model-specific
  - low-level-gpu
summary: "Implement QSA prefill on gfx11 matrix units for a 24-query/2-KV-head D256 geometry:
  F16 query/key/value fragments with FP32 score/output accumulation and online softmax, dense
  causal window packed as 16 queries x 2 heads per workgroup, and masked sparse window packed as
  4 queries x 12 heads that gathers key tiles from the union of those queries' selected four-token
  blocks; on gfx1151 Qwen3.8-Flash-Next fast prefill reached 728.9/868.4/1002.2 tok/s at
  512/1024/4096 with all 12 cases improved and decode unchanged."
hardware:
  - Radeon 8060S (gfx1151, Strix Halo RDNA3.5 APU)
hardware_features:
  - F16 WMMA with FP32 accumulation
  - 16-query dense window and 4-query x 12-head masked sparse window
  - 16-key register prefetch behind current tile
  - paged BF16 KV to contiguous F16 gather
model_features:
  - 24 query heads, 2 KV heads, head_dim 256
  - QSA dense causal and sparse selected-block attention
  - four-token selected blocks with incomplete tail visible
models:
  - Qwen3.8-Flash-Next UD-Q4_K_XL (Qwen4Exp, gfx1151)
bottleneck: compute
related:
  - qwen-sparse-attention-qsa
  - sparse-attention-tensor-core-prefill
  - qsa-block-topk-register-width-dispatch
  - sparse-indexer-tensor-core-scoring
  - gfx1151-wmma-flash-prefill-16q2kv-d256
  - gqa-shared-flash-prefill-mma-sync
projects:
  - project: hipengine
    status: opt-in
    date: 2026-10-14
    result: "gfx1151 Qwen3.8-Flash-Next UD-Q4_K_XL, canonical 12-case fixture, BF16 KV, chunk 4096, warm PLE: fast prefill 707.3 -> 728.9 tok/s at p512, 811.4 -> 868.4 at p1024, 825.0 -> 1002.2 at p4096; all 12 cases improved, decode unchanged (20.57 -> 20.58 at p4096); code-p4096 attention kernels about 995 -> 112 ms; quality aligned top-1 1.00, greedy identity 13/18, top-20 mean KL 0.0450 (before 0.0561), max 1.29 (before 1.22), repeats exact"
lineage:
  origin: Original to shisa-ai/hipEngine's Qwen4Exp fast QSA prefill work; it maps dense and
    sparse QSA windows onto gfx11 WMMA with block-union sparse gathering.
  credit:
    - shisa-ai/hipEngine contributors
  confidence: medium
  source_urls:
    - https://github.com/shisa-ai/hipEngine
    - https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kernels/hip_gfx1100/attention/qwen4_exp_qsa_wmma.hip
    - https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kernels/hip_gfx1100/attention/qwen4_exp_qsa_wmma.py
    - https://github.com/shisa-ai/hipEngine/blob/main/tests/test_gpu_qwen4exp_qsa_wmma.py
    - https://github.com/shisa-ai/hipEngine/blob/main/benchmarks/results/2026-10-14-qwen4exp-fast-qsa-wmma/README.md
---

## What it does

QSA attention has a dense causal window and a sparse window over selected four-token blocks for a
24-query/2-KV-head, D256 geometry. The scalar FP32 span kernels are exact but slow for prefill.
This WMMA implementation keeps F16 query/key/value fragments with FP32 score and output
accumulation and online softmax, and uses two packings: dense causal windows pack 16 queries x 2
heads per workgroup, while masked sparse windows pack 4 queries x 12 heads and gather key tiles
from the union of those queries' selected four-token blocks so a sweep costs the union rather than
the full context. Support kernels gather paged BF16 KV into contiguous F16 rows and fold each
query's selected positions into a four-token block bitmask; the next 16-key tile's K/V is
prefetched into registers behind the current tile's score/softmax/PV.

## How it works

- **Dense window.** `WmmaCausalAttentionKernel<16,16,false,false>` packs 16 queries x 2 heads per
  workgroup over the causal window, reusing staged K/V tiles across the packed queries.
- **Sparse window and block union.** `WmmaCausalAttentionKernel<4,16,true,false>` packs 4 queries x
  12 heads. `SelectionMaskKernel` folds each query's selected positions into a four-token block
  bitmask, with the incomplete tail block always visible; key tiles are gathered from the union of
  those blocks, with `-1`/padding and top-k tails handled.
- **Paged KV gather and prefetch.** `PagedKvToF16Kernel` gathers paged BF16 KV to contiguous F16
  rows (BF16-to-F16 gather bit-exact) and the WMMA kernel prefetches the next 16-key tile's K/V
  into registers behind the current tile. It accepts uniform BF16 spans only, not DMS/H2O/SnapKV
  variable spans.
- **Exact fallback.** Strict scalar FP32 span kernels remain the fallback; the WMMA path is a fast
  profile route, not a certified production numerical envelope at the measured packet. The gather
  and mask kernels are covered by float64-reference tests including single-row launches, random
  complete four-token blocks plus own tail, shuffled selection lists and permuted block tables.

## Why it fits the hardware and the model

On gfx1151, QSA's 24-query/2-KV-head geometry would waste WMMA rows if mapped naively. The dense
16q x 2h packing fills 16-row tiles while reusing staged K/V; the sparse 4q x 12h packing fills the
tile across query heads and shares a union of selected blocks so sparse sweeps do not read the full
context. Register prefetch hides the next K/V tile's latency behind the current score/softmax/PV.
Paged KV gather keeps the attention kernel decoupled from page layout and supports shuffled tables.

## Results

| Measurement (gfx1151 Qwen3.8-Flash-Next, canonical 12-case, BF16 KV, chunk 4096, warm PLE) | Before | After |
|---|---:|---:|
| Fast prefill p512 | 707.3 tok/s | 728.9 tok/s |
| Fast prefill p1024 | 811.4 tok/s | 868.4 tok/s |
| Fast prefill p4096 | 825.0 tok/s | 1002.2 tok/s |
| Decode p4096 | 20.57 tok/s | 20.58 tok/s (unchanged) |
| Code-p4096 attention kernels (rocprofv3) | about 995 ms | about 112 ms |

At code-p4096 the sparse kernel ran 12 times for 74.3 ms, dense 12 times for 37.2 ms,
`PagedKvToF16Kernel` 12 times for 0.3 ms and `SelectionMaskKernel` 12 times for 2.7 ms. Quality on
the fast profile: aligned top-1 1.00, greedy identity 13/18, top-20 mean KL 0.0450 (before 0.0561),
max 1.29 (before 1.22), repeats exact. Correctness tests held relative L2 <= 2e-2 against float64,
no writes past launched rows, and bit-exact BF16-to-F16 gather.

## Tradeoffs and pitfalls

- **Fast profile is not a production numerical certification.** The measured packet's quality is a
  fast-profile diagnostic; strict FP32 span kernels remain the exact fallback and production
  promotion needs the model-quality gate.
- **Sparse block-union only works for four-token blocks.** The mask assumes the selected-block
  topology and keeps the incomplete tail visible; other selection granularities need a new mask and
  gather.
- **Uniform BF16 spans only.** The paged gather does not support variable-span DMS/H2O/SnapKV
  layouts; do not route those through this kernel.
- **Keep tests on edge shapes.** Single-row launches, shuffled selection lists, permuted block
  tables and writes past launched rows are the failure modes; cover them against a float64
  reference.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine>), [Citation 2](<https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kernels/hip_gfx1100/attention/qwen4_exp_qsa_wmma.hip>), [Citation 3](<https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kernels/hip_gfx1100/attention/qwen4_exp_qsa_wmma.py>), [Citation 4](<https://github.com/shisa-ai/hipEngine/blob/main/tests/test_gpu_qwen4exp_qsa_wmma.py>), [Citation 5](<https://github.com/shisa-ai/hipEngine/blob/main/benchmarks/results/2026-10-14-qwen4exp-fast-qsa-wmma/README.md>)

## Related techniques

- [Qwen Sparse Attention (QSA): pooled-key indexer plus split-KV attention over selected cells](<../model-specific/qwen-sparse-attention-qsa.md>)
- [Tensor-core prefill attention over indexer-selected sparse KV rows](<./sparse-attention-tensor-core-prefill.md>)
- [QSA block top-k on gfx906 - dispatch the narrowest register width, after a per-stage budget](<./qsa-block-topk-register-width-dispatch.md>)
- [Sparse-attention indexer scoring on tensor cores](<./sparse-indexer-tensor-core-scoring.md>)
- [gfx11 WMMA causal flash prefill for 16Q/2KV/D256 with two-wave D256 split and LDS QK partial exchange](<./gfx1151-wmma-flash-prefill-16q2kv-d256.md>)
- [FlashAttention-2-style mma.sync prompt attention sharing K/V tiles across the GQA group](<./gqa-shared-flash-prefill-mma-sync.md>)

<!-- END GENERATED REFERENCES -->
