---
id: producer-side-fp8-k-expansion-attention
name: Producer-side FP8-to-FP16 K expansion in attention rings (rejected)
category: attention-kernels
secondary_categories:
  - kv-cache
  - low-level-gpu
summary: Move the exact E4M3-to-FP16 conversion of K tiles from the consumer warps into the producer
  (or a separate converter warpgroup) so consumers run FP16 MMAs directly; on H200 full-context
  decode it lost 1-23% in three forms.
hardware:
  - H200 (sm_90a)
hardware_features:
  - FP16 HMMA
  - E4M3 KV cache
  - warp-specialized producer/consumer rings
  - cp.async/TMA
model_features:
  - FP8 E4M3 KV cache
  - full-context (~80K) decode with 16/32 requests
models:
  - Muse Spark Open 816B-A42B NVFP4 (Open Kernel Challenge model)
bottleneck: compute
related:
  - fp8-k-direct-to-mma-fragments
  - fp8-e4m3-kv-cache
  - dequant-to-smem-ss-wgmma
  - warp-specialized-attention-producer
projects:
  - project: muse-kernel
    status: rejected
    date: 2026-11-04
    result: synchronous producer expansion full16/32 .774787/.770258; bank-balanced planes
      .787684/.781615; asynchronous raw DMA plus a 128-thread converter warpgroup .989666/.991144
lineage:
  origin: original to the project's Muse hj dattn lane
  credit:
    - the project's Muse hj Codex lanes (dattn)
  confidence: high
  source_urls: []
---

## What it does

With an FP8 E4M3 KV cache and FP16 tensor-core math, every consumer warp converts each K tile from FP8 to FP16 before
its QK MMA. This technique moves that exact conversion out of the consumers: the producer writes an FP16 K ring
instead of a raw one, so consumers issue about 32 fewer conversion instructions per warp per tile. V stays raw E4M3 and
the consumer QK math, its order and the V path are unchanged.

## How it works

Three forms were built on the full-decode attention kernel (three stages, 128 producer + 128 consumer threads, 264
balanced CTAs):

1. Synchronous producer expansion: only the K ring grows to FP16; the producer loads raw K, converts it and stores
   FP16, with separate sync-K/async-V stage credits.
2. Bank-balanced planes: the expanded K ring stores the low and high eight channels in separate 128-byte planes and
   XORs row parity into the bank-half bit, so each producer or consumer transaction spans all 32 banks.
3. Asynchronous converter: raw DMA stays asynchronous, and a third 128-thread warpgroup converts K shared-to-shared
   (raw 24 KiB + expanded 48 KiB + V 24 KiB rings), with a dual-ready and terminal-join protocol.

## Why it fits the hardware and the model

Each consumer warp spends about 32 FP8 conversion instructions per K tile, so offloading them looked like a compute
saving. On H200 the producer then sits on the critical path: its global-load to
use chains become long-scoreboard stalls, and the expanded ring doubles shared traffic for K.

## Results

On the Muse decode layer, full16/full32 attention (Nov 4, 2026; four pads, two inputs, 3x32 pairs; 16 changing-input,
cache and reset checks pass; 128 registers, no spills):

| Form | full16 | full32 | Notes |
|---|---|---|---|
| Synchronous producer expansion | .774787 | .770258 | shared-load excess 2.565M -> 11K, but shared-store excess 5.647M; dynamic instructions 59.97M -> 68.09M |
| Bank-balanced planes | .787684 | .781615 | store conflicts 5.647M -> 468,274; long-scoreboard 48.38%; instructions 68.12M |
| Asynchronous converter warpgroup | .989666 | .991144 | long-scoreboard 37.62% vs base 35.69%; instructions 73.07M vs 59.97M |

The trap file closed the synchronous form after both measurements. The asynchronous converter is a distinct
decomposition and also lost.

## Tradeoffs and pitfalls

- Fixing bank conflicts did not rescue the synchronous form: 48% long-scoreboard stalls and +13.6% dynamic
  instructions remained.
- The converter warpgroup needs about 96 KiB of rings and still has to fit two CTAs per SM (<= 114 KiB shared).
- Moving work off the consumers adds total instructions; count the whole kernel, not the consumer loop.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Load K/V operands straight into MMA fragments (Q-permuted FP8 K, direct global delivery)](<./fp8-k-direct-to-mma-fragments.md>)
- [FP8 E4M3 KV cache with per-head, per-tensor or block scaling](<../kv-cache/fp8-e4m3-kv-cache.md>)
- [Dedicated dequant warpgroup writing BF16 to shared memory for SS wgmma (rejected)](<../gemm-gemv/dequant-to-smem-ss-wgmma.md>)
- [Warp-specialized producer/consumer attention (copy warps feed MMA warpgroups)](<../low-level-gpu/warp-specialized-attention-producer.md>)

<!-- END GENERATED REFERENCES -->
