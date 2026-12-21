---
id: green-context-dispatch-partition
name: Green-context SM partition for MoE token dispatch
category: multi-gpu
secondary_categories:
  - moe
  - launch-fusion
  - hardware-os
summary: GC-MoE (arXiv 2611.04222) gives MoE token dispatch its own fixed SM partition through CUDA
  Green Contexts so it runs concurrently with the FP8xFP4 grouped expert GEMM on the remaining SMs,
  averaging 1.188x on 8xH20 decode; the Muse serving team rejected it because its FP8/FP4
  activations are lossy under the challenge's serving rules.
hardware:
  - 8x H20 (published)
  - B300 (published)
  - 8x H200 SXM (sm_90a, our target)
hardware_features:
  - CUDA Green Contexts (SM partitioning)
  - concurrent kernels on disjoint SM sets
model_features:
  - MoE with expert-parallel token dispatch and grouped expert GEMM
models:
  - Muse Spark Open 816B-A42B NVFP4 (evaluated against, not run)
  - DeepSeek-V4.1-Flash and GLM-5.2 (published GC-MoE runs)
bottleneck: other
related:
  - ep-all-to-all-vs-allgather
  - moe-expert-output-transport-on-copy-engines
  - comm-compute-overlap-prior-art
  - lossless-activation-compression-for-collectives
projects:
  - project: muse-serving
    status: rejected
    date: 2026-11-15
    result: "Not built: published 1.188x average on 8xH20 decode (DeepSeek-V4.1-Flash) and 1.106x on
      8xB300, beating DeepGEMM Mega MoE at all 54 measured points at matched accuracy; rejected
      because it uses FP8-activation x FP4-weight GEMMs (W8A4), lossy under our serving rules, and
      no repo was found"
lineage:
  origin: GC-MoE, arXiv 2611.04222 (Nov 3 2026). The paper calls the code open source, but no
    repository link was found. CUDA Green Contexts are an NVIDIA CUDA driver feature for
    partitioning SMs among contexts.
  credit:
    - GC-MoE authors
    - NVIDIA (CUDA Green Contexts)
  confidence: medium
  source_urls:
    - https://arxiv.org/abs/2611.04222
    - https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/green-contexts.html
---

## What it does

In expert-parallel MoE, token dispatch (sending each token's activation to the ranks that own its experts) and the
grouped expert GEMM compete for the same SMs. Run one after the other, dispatch latency sits on the critical path;
run concurrently on the default context, the scheduler can let the GEMM fill every SM and starve the dispatch kernel.
GC-MoE uses CUDA Green Contexts to carve the GPU into two fixed SM partitions: a small one that only runs dispatch
and a large one for the grouped GEMM. The two then overlap with predictable resources.

## How it works

Green Contexts let a process create lightweight contexts bound to a subset of the device's SMs; streams created in a
green context launch only onto its SMs. GC-MoE reserves a dispatch partition (20 of 148 SMs on B300) and runs the grouped
GEMM in the rest, so dispatch and expert compute overlap. The compute partition uses an FP8-activation x FP4-weight
grouped GEMM: block-scaled MMA on Blackwell, in-register FP4 decoding on Hopper (W8A4, not W4A16). The paper targets
decode with 1 to 256 tokens per rank.

The paper gives no absolute latencies, does not cover prefill and does not mention H100 or H200; implementation
details beyond this were not extracted.

## Why it fits the hardware and the model

A fixed partition helps when dispatch is latency-bound and needs only a few SMs to saturate the link, while the GEMM
loses little from giving those SMs up. On decode with small token counts both are true on H20, which has weak
compute and full NVLink, so overlapping the two shows up directly. On an H200 running W4A16 experts that already
stream weights near the memory-bandwidth limit, the cost of each SM taken from the GEMM was never priced; the Muse
team did not measure it.

## Results

Published only (not measured by us), decode:

| Hardware | Models | Speedup |
|---|---|---|
| 8x H20 | DeepSeek-V4.1-Flash | 1.188x average on routed and shared-expert suites (peaks 1.296x and 1.353x) |
| 8x B300 | GLM-5.2, DeepSeek-V4.1-Flash | 1.106x average (1.123x with fused shared experts, peak 1.209x) |

GC-MoE beat DeepGEMM's Mega MoE at all 54 measured points at matched accuracy.

## Tradeoffs and pitfalls

- The Muse serving rules require lossless activations; GC-MoE's speedup is tied to FP8 activations and FP4 weights,
  which the rules rule out. The partitioning idea itself is separable, but it was not tried with W4A16 experts.
- A static SM split trades GEMM throughput for dispatch latency all the time, including steps where dispatch is
  small; it needs tuning per GPU and per batch size.
- The Muse stack already ran its all-gather on copy engines (zero SMs), which removes the reason to reserve SMs for
  dispatch when the transport can be copy-engine driven.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [GC-MoE: Overlapping Expert-Parallel Token Dispatch with FP8/FP4 Grouped GEMM via Disjoint Execution Partitions](<https://arxiv.org/abs/2611.04222>)
- [4.7. Green Contexts — CUDA Programming Guide](<https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/green-contexts.html>)

## Related techniques

- [All-to-all dispatch/combine vs all-gather + reduce-scatter for EP](<./ep-all-to-all-vs-allgather.md>)
- [MoE expert-output reduce-scatter on copy engines and split-half MoE pipelining](<../moe/moe-expert-output-transport-on-copy-engines.md>)
- [Comm/compute overlap prior art for TP prefill: NanoFlow, Comet, FLUX, Triton-distributed, FlashOverlap, MegaScale-Infer, SGLang TBO, vLLM DBO, TokenWeave, mKernel, NCCL zero-CTA](<./comm-compute-overlap-prior-art.md>)
- [Lossless BF16 activation compression for NVLink collectives (rejected)](<./lossless-activation-compression-for-collectives.md>)

<!-- END GENERATED REFERENCES -->
