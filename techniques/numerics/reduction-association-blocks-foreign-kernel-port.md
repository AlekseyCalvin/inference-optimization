---
id: reduction-association-blocks-foreign-kernel-port
name: Matching a foreign kernel's reduction association can erase its entire speedup
category: numerics
secondary_categories:
  - methodology
  - gemm-gemv
summary: A faster raw-Q8 GEMV mapping ported from another engine improved three real decode leaves
  by 34-55%, but its different reduction association changed one BF16 value and all 248,320 model
  logits after one decode step; re-expressing the exact local accumulator-chain and wave
  association restored zero BF16 mismatches and reversed every speed result, losing 21-80%. The
  numerical contract and the mapping's speed were inseparable.
hardware:
  - AMD Radeon RX 7900 XTX (gfx1100, 24 GB)
hardware_features:
  - raw Q8_0 GEMV
  - wave32 reduction association
  - FP32 accumulators with BF16 output
model_features:
  - Qwen3.6-35B-A3B UD-Q3_K_M
  - raw dense Q8 projections (8192x2048, 4096x2048, 2048x4096)
models:
  - Qwen3.6-35B-A3B UD-Q3_K_M (gfx1100)
bottleneck: memory bandwidth
related:
  - deterministic-fixed-order-reductions
  - batch-invariant-gemm-numerics
  - golden-reference-kernel-parity-gates
  - q8-0-planar-dp4a-gemv
  - lab-to-engine-transfer-pitfalls
  - match-reference-rounding-points
projects:
  - project: hipengine
    status: rejected
    date: 2026-07-22
    result: "gfx1100 RX 7900 XTX, Qwen3.6-35B-A3B UD-Q3_K_M: raw dense Q8 was 2.83934 ms/token (32.17% of summed decode kernels, 200 launches/token); block-serial mapping improved leaves 8192x2048 24.539 -> 11.530 us (-53.02%), 4096x2048 14.517 -> 6.567 us (-54.76%), 2048x4096 13.143 -> 8.640 us (-34.26%); one BF16 value differed and all 248,320 FP32 logits were bit-different after one decode step at 512/1K/4K (max abs 3.2123/0.9094/3.8803); exact local128 association restored zero BF16 mismatches but reversed speed: 8192x2048 25.157 -> 32.580 us (+29.51%), 4096x2048 14.541 -> 17.544 us (+20.65%), 2048x4096 12.969 -> 23.378 us (+80.26%); rejected and removed"
lineage:
  origin: Original negative result from shisa-ai/hipEngine's raw-Q8 decode porting work; the
    source mapping came from qwen-kernel's q8_0 GEMV shader and was rejected when exact logits
    were required.
  credit:
    - shisa-ai/hipEngine contributors
  confidence: high
  source_urls:
    - https://github.com/shisa-ai/hipEngine
    - https://github.com/shisa-ai/hipEngine/blob/main/docs/ROOFLINE.md
    - https://github.com/shisa-ai/hipEngine/blob/main/benchmarks/results/2026-07-22-gpu1-q3-q8-blockserial-decode-rejected.json
---

## What it does

A foreign GEMV mapping can look like a large leaf win and still be unusable under an exact-logit
contract. hipEngine ported a raw-Q8 block-serial mapping from another engine's shader: it improved
three real decode leaves by 34-55%, but its reduction association differed from the local owner.
One BF16 value differed on a representative `8192x2048` row, and the real-model gate found all
248,320 FP32 logits bit-different after one decode step at 512/1K/4K. Re-expressing the exact
local128 eight-accumulator chains and wave association eliminated every BF16 mismatch, but reversed
the speed result: every leaf lost 21-80%. The numerical contract and the mapping's speed were
inseparable, so the candidate wrappers, registry entries and tests were removed.

## How it works

- **Measure the leaf in the real decode mix.** Raw dense Q8 was 2.83934 ms/token, 32.17% of summed
  decode kernels, across 200 launches/token with production shapes 40 x 8192x2048, 30 x 4096x2048,
  80 x 2048x{4096,512} and 50 dual 512x2048.
- **Check exactness at the model gate.** The source-shaped mapping used a local256 block, 16
  physical lanes per output, 16 output rows and raw Q8_0 bytes. One representative BF16 row
  differed; one decode step made all 248,320 FP32 logits bit-different (max abs 3.2123/0.9094/
  3.8803 at 512/1K/4K). Top-1 happened to stay equal, but the task required exact logits.
- **Re-express the exact association.** Emulating local128's eight accumulator chains and the
  `16/8/4/2/1` then wave0..3 association restored zero BF16 mismatches on all three leaves and
  local256/VGPR32/no-LDS/zero-scratch resource shape. The speed reversed: +29.51%, +20.65% and
  +80.26% on the three leaves.
- **Close the line.** Both candidate forms, wrappers, registry entries and tests were removed. Do
  not reopen as a TPR8/16/32 or thread-count sweep; the association is the cost.

## Why it fits the hardware and the model

On gfx1100, decode is bandwidth-bound, so a foreign mapping's better lane/row layout can cut leaf
time substantially. But BF16 rounding boundaries make the reduction tree observable: changing the
accumulator-chain count or wave association changes a BF16 output, and one changed hidden row
propagates to all 248,320 logits. If the engine requires exact logits, the foreign mapping's speed
and its arithmetic are a package; you cannot keep the speed and restore the association without
losing the speed. The negative result is as useful as a positive one: check exactness before
celebrating a leaf speedup.

## Results

| Leaf shape (gfx1100, RX 7900 XTX) | Source-shaped mapping | Exact local128 association |
|---|---:|---:|
| 8192x2048 | 24.539 -> 11.530 us (-53.02%) | 25.157 -> 32.580 us (+29.51%) |
| 4096x2048 | 14.517 -> 6.567 us (-54.76%) | 14.541 -> 17.544 us (+20.65%) |
| 2048x4096 | 13.143 -> 8.640 us (-34.26%) | 12.969 -> 23.378 us (+80.26%) |

The source-shaped mapping differed in one BF16 value on a representative `8192x2048` row and all
248,320 FP32 logits after one decode step; the exact association had zero BF16 mismatches on all
three leaves but lost every speed result. Both forms were removed.

## Tradeoffs and pitfalls

- **Exact logits are a reduction-association contract.** A faster mapping with a different tree is
  a different numerical route; do not adopt it under an exact-logit gate.
- **Test the real model, not only top-1.** Top-1 stayed equal here while all logits differed; a
  top-1-only check would have passed a broken route.
- **Association can dominate the leaf.** Restoring exactness reversed every speed result; a
  thread-count or TPR sweep is not the fix.
- **Record the negative result.** Keeping the rejected artifact prevents a later session from
  reopening the same mapping as a fresh idea.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine>), [Citation 2](<https://github.com/shisa-ai/hipEngine/blob/main/docs/ROOFLINE.md>), [Citation 3](<https://github.com/shisa-ai/hipEngine/blob/main/benchmarks/results/2026-07-22-gpu1-q3-q8-blockserial-decode-rejected.json>)

## Related techniques

- [Deterministic fixed-order reductions instead of float atomics](<./deterministic-fixed-order-reductions.md>)
- [Batch-invariant GEMM numerics (fixed shapes, pinned algorithms)](<./batch-invariant-gemm-numerics.md>)
- [Golden-fixture and CPU-reference parity gates for every kernel](<../methodology/golden-reference-kernel-parity-gates.md>)
- [Planar repacked Q8_0 decode GEMV with int8 activations and dp4a](<../gemm-gemv/q8-0-planar-dp4a-gemv.md>)
- [Lab-to-engine gain transfer pitfalls](<../methodology/lab-to-engine-transfer-pitfalls.md>)
- [Matching the reference engine's rounding points (SGLang/FA3/Marlin)](<./match-reference-rounding-points.md>)

<!-- END GENERATED REFERENCES -->
