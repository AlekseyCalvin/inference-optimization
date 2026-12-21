---
id: prefill-partition-schedule-oracle
name: Matched prefill partitions for prefix-cache correctness checks
category: methodology
secondary_categories:
  - numerics
  - kv-cache
summary: "Compare a cached prefix and its extension with an uncached run split at the same token
  boundaries. Different chunk sizes can select different kernels and change rounding even when the
  cache is correct."
hardware:
  - AMD Radeon 8060S / Strix Halo (gfx1151)
hardware_features:
  - chunked prefill with row-dependent kernel dispatch
  - FP8 indexer/KV and W8 trunk paths
  - prefix cache and extension controls
model_features:
  - hybrid GDN + full-attention models
  - NemoChonk, Qwen4Exp and Qwen3.8-27B prefill routes
models:
  - NemoChonk Nano 95B-A7B (Mistral Large 5)
  - Qwen3.8-27B Q4_K_M
  - Qwen4Exp / Qwen3.8-Flash-Next
bottleneck: numerics
related:
  - teacher-forced-reference-accuracy
  - deterministic-fixed-order-reductions
  - dms-cold-prefill-prefix-cache
  - hybrid-prefix-cache-periodic-state-anchors
  - global-arbitrary-page-kv-pool-generation-radix
  - geometry-keyed-prefill-visit-limit
projects:
  - project: hipengine
    status: default
    date: 2026-12-18
    result: "DMS prefix extension matched the uncached 255/2/256 split for BF16 and INT8 but
      differed from one-shot prefill. On gfx1151, NemoChonk matched across 512- and 300-token chunks
      at 2048 tokens but not at 2049."
lineage:
  origin: "Compiled in hipEngine from its execution-profile rule and several dense, DMS, NemoChonk
    and Qwen4Exp prefill-schedule divergence investigations."
  credit:
    - shisa-ai/hipEngine contributors
  confidence: high
  source_urls:
    - https://github.com/shisa-ai/hipEngine
    - https://github.com/shisa-ai/hipEngine/blob/main/docs/EXECUTION-PROFILES.md
    - https://github.com/shisa-ai/hipEngine/blob/main/tests/test_live_qwen35_gguf_chunked_prefill.py
    - https://github.com/shisa-ai/hipEngine/blob/main/docs/model-cards/MODEL-NEMOCHONK.md
---

## What it does

Chunked prefill is not arithmetically identical to a one-shot prefill or to a different chunk
size: row-dependent kernel dispatch, sparse/dense thresholds, final partial chunks and reduction
order change the result. A gate that compares a prefix-cache candidate or extension against a
fresh one-shot oracle can therefore report a divergence that is actually a schedule difference.
This technique treats the prefill split schedule as part of the execution schedule, compares
against an uncached control using the same partition, and pins known split-dependent shapes.

## How it works

- **State the schedule with the result.** Record the chunk size, final-chunk shape, prefill route
  and whether the reference was one-shot, chunked or serial. In `strict` and `production`,
  bit-equality holds only for the same split; cross-split equality is a diagnostic.
- **Compare cache/extension results against the same partition.** When validating prefix reuse,
  extensions or branches, compare against an uncached control that uses the same partition and
  schedule. If the result differs from a fresh whole-prompt run, report both comparisons and
  record `natural_ids_equal=false` rather than collapsing them.
- **Pin split-dependent boundaries.** Keep a regression test that documents known shape
  boundaries (for example `suffix == 1` selecting decode-shaped `rows == 1` kernels and
  `total > 2048` diverging from a single call), so a change in dispatch is deliberate.
- **Localize a cross-split difference.** Compare full-vocab logits, recurrent/Conv state, raw
  predictor scores, retention decisions and token IDs to see whether a difference is sub-argmax
  state drift or a real output change. A likely kernel row/M threshold is a hypothesis until a
  dispatch trace confirms it.
- **Fix the production schedule when needed.** If a split schedule causes a cliff or unintended
  divergence, pin the production chunk size and add tests on both sides of the boundary rather
  than accepting whatever final-chunk shape arises.

## Why it fits the hardware and the model

On gfx1151, NemoChonk uses a W8 trunk with an FP8 indexer/KV and sparse flash; a 300-row final
chunk at 2049 tokens routes some rows through sparse flash and others through the BF16 trunk,
while a 512-row path uses dense flash and a 1-row W8 final chunk. That produces a measured
`max_abs_diff` of 0.926 (rel L2 0.035) under the default and 2.556 (rel L2 0.088) with FP8 off
at 2049, even though 512 vs 300 at 2048 and repeated 2049 with fixed 512 chunks are bitwise
identical. Qwen4Exp shows a similar chunk-size class boundary between 256 and 1024, and dense27B
prefix-reuse validation was gating on agreement among three non-identical prefill schedules.
Hybrid GDN/full-attention models add recurrent state to the same partition sensitivity.

## Results

| Case | Observation |
| --- | --- |
| Dense27B oracle divergence | candidate matched the reference run split into 256-token chunks with zero mismatches in all four categories; one-shot prefix and per-token serial suffix disagreed with it and each other |
| DMS full-prefix extension | extended mixed-language prompt differed from fresh whole-prompt execution but matched an uncached same 255/2/256 partition exactly across logits, Conv/GDN state, predictor scores, retention decisions and IDs for BF16/INT8; `natural_ids_equal=false` |
| NemoChonk long context, gfx1151 | repeated 2049 prefill bitwise identical (`max_abs_diff=0`); 512 vs 300 chunks at 2048 bitwise identical; at 2049 differed by `max_abs_diff=0.926` (rel L2 0.035) default and `2.556` (rel L2 0.088) FP8 off; production uses fixed 512-row chunks |
| Qwen4Exp chunk invariance | 1024 vs 4096 identical in 12/12 cases; 256 vs 4096 differed in 12/12 (token IDs identical in all 12); independent three-point `code-p4096` run had 1024 = 2048 = 4096 bit-identical; threshold between 256 and 1024 labeled a hypothesis without a dispatch trace |

## Tradeoffs and pitfalls

- **Do not gate on cross-split equality.** A one-shot reference is a different arithmetic
  schedule from a chunked prefill; use it as a diagnostic, not a bit-identity requirement.
- **Sub-argmax state differences still matter.** A chunk-size difference can leave token IDs
  identical while moving logits and recurrent state; report both output and state comparisons.
- **Final partial chunks are a common cliff.** A short final chunk can select different kernels
  from the full-chunk path; test lengths around the chunk boundary and the final-chunk shape.
- **A mechanism hypothesis is not a trace.** A suspected row/M threshold should be labeled as a
  hypothesis until dispatch evidence confirms which kernel ran.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine>), [Citation 2](<https://github.com/shisa-ai/hipEngine/blob/main/docs/EXECUTION-PROFILES.md>), [Citation 3](<https://github.com/shisa-ai/hipEngine/blob/main/tests/test_live_qwen35_gguf_chunked_prefill.py>), [Citation 4](<https://github.com/shisa-ai/hipEngine/blob/main/docs/model-cards/MODEL-NEMOCHONK.md>)

## Related techniques

- [Teacher-forced accuracy against a reference implementation](<./teacher-forced-reference-accuracy.md>)
- [Deterministic fixed-order reductions instead of float atomics](<../numerics/deterministic-fixed-order-reductions.md>)
- [Host prefix cache for compact DMS hits and full-precision extensions](<../kv-cache/dms-cold-prefill-prefix-cache.md>)
- [Hybrid-model prefix cache with recurrent-state snapshots at periodic block boundaries](<../kv-cache/hybrid-prefix-cache-periodic-state-anchors.md>)
- [Global arbitrary-page KV pool with generation-checked radix snapshots](<../kv-cache/global-arbitrary-page-kv-pool-generation-radix.md>)
- [Prefill chunk limits by model geometry](<../prefill-batching/geometry-keyed-prefill-visit-limit.md>)

<!-- END GENERATED REFERENCES -->
