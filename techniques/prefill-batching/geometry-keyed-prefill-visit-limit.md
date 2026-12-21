---
id: geometry-keyed-prefill-visit-limit
name: Prefill chunk limits by model geometry
category: prefill-batching
secondary_categories:
  - serving-system
  - methodology
summary: Key the outer scheduler prefill visit limit by model geometry and weight path, not by a
  uniform "larger chunk is better" rule. On gfx1151 a dense H5120 Q4_K_M geometry is fastest at
  256 rows because 1024-row visits enter a costly wide Q5/Q6 path, while H2048 MoE and Gemma 4
  geometries improve at 2048 rows because one visit avoids splitting recurrent layers and
  amortizes expert grouping; fair scheduling stays at 256 and an explicit override still wins.
hardware:
  - Radeon 8060S (gfx1151, Strix Halo RDNA3.5 APU)
hardware_features:
  - geometry-keyed prefill visit limits
  - HIP graphs and fair scheduling
  - gfx1151 Q5/Q6 dense prefill kernels
model_features:
  - dense H5120 Q4_K_M geometry
  - H2048 MoE (Qwen3.6-35B-A3B) with 30 recurrent layers
  - Gemma 4 26B-A4B-it geometry (hidden 2816, dense 2112, expert 704, 128 experts, 8 active)
models:
  - Qwen3.8-27B Q4_K_M (gfx1151)
  - Qwen3.6-35B-A3B Q4_K_M (gfx1151)
  - Gemma 4 26B-A4B-it UD-Q4_K_XL (gfx1151)
bottleneck: compute
related:
  - large-prefill-chunk-size
  - prefill-dense-sub-batch-matches-chunk
  - prefill-tail-balanced-chunk-split
  - prefill-minimum-chunk-count-floor
  - prefill-cadence-vs-decode-latency
  - hybrid-prefill-stage-chunking
  - budget-aware-multirequest-prefill-batching
projects:
  - project: hipengine
    status: default
    date: 2026-12-19
    result: "gfx1151 dense Qwen3.8-27B Q4_K_M: 1024 -> 256 rows reduced median 9132.62 -> 1821.90 ms (six pairs, all improved); 2048+1 18524.82 -> 3790.29 ms; 1024+65 14591.46 -> 7181.93 ms; rocprofv3 at 1024+9 recorded 192 source_f16_k16_bf16_kernel dispatches totaling 6365 ms; disabling that Q5 route left 40 Q6 full GEMMs at 2856.98 vs 1793.93 ms at 256; on Qwen3.6-35B-A3B MoE the same 1024 -> 256 change took 450.74 -> 690.90 ms and lost all six pairs; quality delta NLL -0.0000862, worst +0.0009543, retrieval 16/16"
  - project: hipengine
    status: default
    date: 2026-12-19
    result: "gfx1151 H2048 MoE Qwen3.6-35B-A3B Q4_K_M single-request limit 2048: 2048+1 median 907.06 -> 875.38 ms, 1191+1 604.40 -> 513.61 ms; 33 affected prompt+1 pairs improved (median 3.78%), nine prompt+65 pairs improved (median 2.51%), controls within 0.1%; quality mean -0.000567, worst +0.001845, retrieval 16/16"
  - project: hipengine
    status: default
    date: 2026-12-19
    result: "gfx1151 Gemma 4 26B-A4B-it UD-Q4_K_XL 2048-row block: 2048+1 1067.44 -> 1009.78 ms, 1191+1 888.92 -> 587.08 ms; 24 affected prompt+1 pairs improved (median 5.675%), 11/12 prompt+65 improved (median 1.878%); block 512 lost all six 2048+1 pairs; quality mean +0.001691, worst +0.011627, retrieval 16/16, block count 58 -> 34, production split outputs identical on all 21 public questions"
lineage:
  origin: Original to shisa-ai/hipEngine's gfx1151 prefill-block work; the scheduler visit limit
    is keyed by model geometry and weight path after measuring opposite effects on dense H5120 and
    MoE/Gemma H2048 geometries.
  credit:
    - shisa-ai/hipEngine contributors
  confidence: high
  source_urls:
    - https://github.com/shisa-ai/hipEngine
    - https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kernels/hip_gfx1151/policy_gguf.py
    - https://github.com/shisa-ai/hipEngine/blob/main/hipengine/generation/gemma4_gguf.py
    - https://github.com/shisa-ai/hipEngine/blob/main/hipengine/runtime/gemma4.py
---

## What it does

The outer scheduler prefill visit limit decides how many prompt rows one prefill visit processes.
A uniform rule ("larger chunks amortize overhead") is wrong when a geometry crosses into a slow
weight path or when recurrent layers benefit from seeing a whole prompt in one visit. This
technique keys the limit by model geometry and weight path: dense H5120 Q4_K_M uses 256 rows,
H2048 MoE uses 2048, Gemma 4's `(hidden 2816, dense 2112, expert 704, 128 experts, 8 active)`
geometry uses 2048, concurrent fair scheduling stays at 256, and an explicit override still wins.
The key is geometry, not checkpoint identity; the runner may still halve the block to fit free
memory.

## How it works

- **Dense H5120 cliff.** At 1024 rows the dense path entered a wide Q5 source-F16 path (192
  `source_f16_k16_bf16_kernel` dispatches, 6365 ms at 1024+9) and a Q6 full-GEMM fallback. Dropping
  to 256 rows avoided those dispatches: 9132.62 -> 1821.90 ms at 1024+1, 18524.82 -> 3790.29 ms at
  2048+1, and 14591.46 -> 7181.93 ms at 1024+65. Disabling only the Q5 route still left 40 Q6
  full GEMMs and 2856.98 ms vs 1793.93 ms at 256, showing the visit limit, not one kernel, was the
  lever.
- **H2048 MoE and recurrent layers.** Qwen3.6-35B-A3B has 30 recurrent layers; one 2048-row visit
  processes them once rather than twice and amortizes expert grouping. 2048+1 median 907.06 ->
  875.38 ms, 1191+1 604.40 -> 513.61 ms, and 33 affected prompt+1 pairs improved by median 3.78%.
  The same 1024 -> 256 change on this geometry lost all six pairs (450.74 -> 690.90 ms), proving
  the limit must be geometry-keyed.
- **Gemma 4 geometry.** `GGUF_GEMMA4_PREFILL_BLOCKS = {(2816, 2112, 704, 128, 8): 2048}` and
  `_prefill_block_limit` guard the 2048-row block by geometry, context and variant; block 512 lost
  all six 2048+1 pairs. At 4096 context non-weight allocation estimate rises 1.533 -> 2.775 GiB
  including sliding-cache rows 2111 -> 3135, so the runner may halve the block to fit memory.
- **Fairness and overrides.** `policy_gguf.py` keeps the fair policy at 256, single-request default
  1024, and the geometry map dense H5120=256 / MoE H2048_E256=2048; an explicit override still
  wins.

## Why it fits the hardware and the model

On gfx1151, prefill cost is not monotonic in chunk size: a dense geometry can hit a slow wide
weight path at 1024 rows, while recurrent MoE/Gemma geometries benefit from processing a whole
prompt once. Keying the visit limit by geometry captures both effects without model-name gates.
Concurrent fair scheduling stays at 256 so one long request does not monopolize the visit, and the
memory-fit check still halves the block when the larger visit would not fit.

## Results

| Geometry / workload (gfx1151) | Before | After |
|---|---:|---:|
| Dense Qwen3.8-27B Q4_K_M 1024+1 | 9132.62 ms | 1821.90 ms |
| Dense 2048+1 | 18524.82 ms | 3790.29 ms |
| Dense 1024+65 | 14591.46 ms | 7181.93 ms |
| H2048 MoE Qwen3.6-35B-A3B 2048+1 | 907.06 ms | 875.38 ms |
| H2048 MoE 1191+1 | 604.40 ms | 513.61 ms |
| Gemma 4 26B-A4B-it 2048+1 | 1067.44 ms | 1009.78 ms |
| Gemma 4 1191+1 | 888.92 ms | 587.08 ms |

Quality gates passed: dense delta NLL -0.0000862 (worst +0.0009543), MoE -0.000567 (worst
+0.001845), Gemma 4 +0.001691 (worst +0.011627), retrieval 16/16 each. Gemma 4 block count fell
58 -> 34 and production split outputs were identical on all 21 public questions.

## Tradeoffs and pitfalls

- **Do not assume larger chunks are better.** Measure the geometry's weight path and recurrent
  layer count; a larger visit can enter a slow wide-Q5/Q6 path.
- **Key by geometry, not model identity.** The policy map uses hidden/dense/expert dimensions and
  expert counts; a new model in a supported family inherits the geometry rule.
- **Memory fit can halve the block.** Gemma 4's 4096-context allocation estimate rises with block
  size; keep the fit check and do not force 2048 when it does not fit.
- **Fair scheduling is a separate mode.** Concurrent fair policy stays at 256; do not let a
  single-request geometry limit starve other requests.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine>), [Citation 2](<https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kernels/hip_gfx1151/policy_gguf.py>), [Citation 3](<https://github.com/shisa-ai/hipEngine/blob/main/hipengine/generation/gemma4_gguf.py>), [Citation 4](<https://github.com/shisa-ai/hipEngine/blob/main/hipengine/runtime/gemma4.py>)

## Related techniques

- [Larger prefill chunks to amortize per-chunk costs](<./large-prefill-chunk-size.md>)
- [One dense sub-batch per prefill chunk (halve the weight reads of the dequantized prompt projections)](<./prefill-dense-sub-batch-matches-chunk.md>)
- [Tail-balanced prefill chunk plan (equal chunks, runt rule, knee clause)](<./prefill-tail-balanced-chunk-split.md>)
- [Minimum prefill chunk count (force more chunks, only in the 3,072-6,144 token band)](<./prefill-minimum-chunk-count-floor.md>)
- [Prefill chunk cadence as a decode-latency vs prefill-rate knob](<./prefill-cadence-vs-decode-latency.md>)
- [Hybrid prefill stage chunking with append-then-attend cached attention](<./hybrid-prefill-stage-chunking.md>)
- [Budget-aware multi-request prefill batching with per-segment hidden and logit selection](<./budget-aware-multirequest-prefill-batching.md>)

<!-- END GENERATED REFERENCES -->
