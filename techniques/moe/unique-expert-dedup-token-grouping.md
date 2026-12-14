---
id: unique-expert-dedup-token-grouping
name: "Unique-expert dedup: group tokens by expert, load each expert once"
category: moe
secondary_categories:
  - speculative
  - prefill-batching
  - gemm-gemv
summary: When one step routes several tokens (speculative verify, prefill chunks, batched decode),
  invert the token -> top-k expert table into a per-expert token list (a CSR built from a histogram,
  prefix sum and scatter), then run the expert kernels over unique experts so each expert's weights
  stream from memory once per step for all tokens routed to it.
hardware:
  - RTX 3090 (sm_86)
  - H200 (sm_90a)
  - AMD Instinct MI325X (gfx942)
  - Apple M5 Ultra (80-core GPU, 512 GiB unified memory, Metal 4.1)
hardware_features:
  - GDDR6X / HBM bandwidth
  - shared-memory histogram with atomics
  - device-side expert counts (CUDA-graph compatible)
  - Metal indirect dispatch buffers
model_features:
  - MoE top-8 of 256 routed experts
  - MoE top-6 of 256 (DeepSeek-V4.1-Flash)
  - MoE top-6 of 384 (DeepSeek-V4.1-Flash-1214)
  - speculative verify of 5-16 positions
  - correlated routing between consecutive tokens
models:
  - Qwen4-35B-A3B
  - DeepSeek-V4.1-Flash-1017
  - DeepSeek-V4.1-Flash-1214
  - Muse Spark Open 816B-A42B NVFP4
bottleneck: memory bandwidth
related:
  - device-side-counting-sort-route-grouping
  - hot-expert-grid-split
  - verify-pass-expert-gemv-tuning
  - verify-rows-in-weight-bound-regime
  - deepgemm-masked-grouped-gemm-topk-slots
  - token-count-bucketed-expert-kernels
  - adaptive-gpu-expert-cache
  - predictive-expert-prefetch
  - moe-expert-split-across-gpus
  - verify-consensus-singleton-tail-pruning
  - single-cacheline-half2-pair-lut-metal
projects:
  - project: q4x
    status: default
    date: 2026-12-04
    result: M=8 DFlash2 verify touches 17-22 unique resident experts per 64 slots (~3.2x fewer expert
      reads); M=16 21-40 per 128 (~3.5x); grouping kernel < 1.5 us; 2x RTX 3090
  - project: dsx
    status: default
    date: 2026-10-18
    result: 6-position verify touches 20.9 distinct experts per layer vs 6.0 for one token; on MI325X
      the 6-position verify takes ~18 ms vs 8.6 ms per plain token
  - project: muse-kernel
    status: default
    date: 2026-10-29
    result: Within-step grouping already the plan; cross-step expert caching ruled out because the judge
      uses fresh inputs per replay (unmeasured)
  - project: dsx-metal
    status: default
    date: 2026-12-14
    result: "Apple M5 Ultra, DeepSeek-V4.1-Flash-1214: fused top-k + dedup + singleton-tail Swift + Metal indirect dispatch drives M=2..12 verify (QH2 dedup 938.1 GB/s, QH3 dedup 715.1 GB/s, 145.6-149.4 tok/s --turbo); E-parallel w2 at M=1 (640 x topk TGs) gained 0.52 ms in isolation but lost net 0.11 ms end-to-end because 1-TG M=1 reduction on 1/80 cores cost +0.60 ms (reverted for M=1)"
lineage:
  origin: Standard grouped-MoE practice (every grouped-GEMM MoE kernel sorts tokens by expert). In the
    project's projects it entered through DSX's on-device expert grouping in verify passes and was
    carried into q4x; the q4x greenfield research doc (citing HyperQwen-style analysis) estimated
    the gain with a birthday-problem count. The cross-step variant (expert overlap between
    subsequent tokens) was raised by @__tinygrad__ and ruled out for Muse.
  credit:
    - the project team DSX sessions
    - the project team q4x agents
    - syv-ai HyperQwen
    - "@__tinygrad__"
    - "@tkanarsky"
  confidence: medium
  source_urls:
    - https://github.com/syv-ai/HyperQwen
    - https://x.com/__tinygrad__/status/2115688096817979900
    - https://x.com/tkanarsky/status/2115705327744385161
---

## What it does

Decode of one token reads top-k experts' weights per MoE layer. A step that processes M tokens at once (an M-position
speculative verify, a prefill chunk, a batch of decode sessions) has M x k (token, expert) pairs, but many of them
name the same expert. If the expert kernel is launched per pair, the same weights are read from memory once per
pair. Grouping inverts the routing table into "expert -> list of tokens" and launches one unit of work per unique
expert, which reads the expert's weights once and multiplies them against all of its tokens. Since MoE decode and
verify are weight-bandwidth bound, expert bytes drop by roughly M x k / (unique experts).

## How it works

Router output: `sel[T * k]` expert ids (and weights), with T <= 16 for verify or up to thousands for prefill.

Small T (q4x `moe_group_unique_experts`, T <= 16, up to 128 slots): one block of 256 threads, one thread per expert.
All T x 8 selections are copied to shared memory; each thread scans them for its expert id and, if it finds any and
the expert is resident on this GPU (`tab[e].gu_ptr != 0`), reserves a compact index with a shared `atomicAdd` and
writes `uniq_e[u]`, `uniq_cnt[u]` and its slot list `uniq_slots[u * MAXT ...]`. The count goes to `*n_uniq_out` on the
device, so the launch is CUDA-graph compatible. It runs in under 1.5 us.

Any T (q4x `moe_group_unique_csr`, for 256-token and larger prefill chunks): one block, 2 KB of shared memory.

1. Pass 1: a shared-memory histogram `s_cnt_e[256]` over all T x 8 slots (`atomicAdd` per slot, `sel` read with
   `__ldg`).
2. Each thread owns one expert: if resident and nonzero it takes a compact index `u` and a CSR offset (two shared
   atomics) and writes `uniq_e`, `uniq_cnt`, `uniq_offsets`.
3. Pass 2: scatter every slot index into `uniq_slots` at its expert's running write position.

Consumers: q4x's grouped dp4a Q8 and trellis (EXL3-style) gate/up and down kernels take `(n_uniq, uniq_e,
uniq_offsets, uniq_slots)` and use grid `(N / 16, max_uniq)`, with blocks whose `u >= *n_uniq` returning at once.
Each block loads one weight tile of expert `uniq_e[u]` and applies it to every token in that expert's list, with a
fused split-K combine.

DSX's AMD runner does the same on device for its 6-position verify (`vgroup`, which also zeroes the k-split output
buffers; see [verify-pass-expert-gemv-tuning](<./verify-pass-expert-gemv-tuning.md>)). Muse's MoE kernels for the Open Kernel Challenge are built around
per-expert jobs from the start (each job is an expert with its token count).

## Why it fits the hardware and the model

The saving depends on how many distinct experts M tokens touch. If routing were independent across tokens, the
expected count for top-8 of 256 is 256 x (1 - (1 - 8/256)^M): about 38 at M = 5 and 57 at M = 8, which is the
"birthday problem" estimate in the q4x blueprint (a 1.1x saving at M = 8). Real routing is strongly correlated
between consecutive tokens, which makes the saving much larger than that estimate: DSX measured 20.9 distinct experts
per layer for 6 tokens against 6.0 for one on DeepSeek-V4.1-Flash (top-6 of 256), and q4x measured 17 to 22 unique
resident experts per 64 slots at M = 8 on Qwen4-35B-A3B.

On a 3090 the MoE step at M = 8 is GDDR6X bound, so fewer unique experts directly shortens it. It matters most where
weights are expensive to read: DSX's 2-GPU + CPU build saw verify cost grow with the union of experts because experts
missing from VRAM are computed on the CPU, which made speculative decoding a loss there.

## Results

| Project | Conditions | Measured |
|---|---|---|
| q4x | 2x RTX 3090, Qwen4-35B-A3B, M = 8 DFlash2 verify | 17-22 unique resident experts per 64 raw slots, ~3.2x fewer expert weight reads; GPU0's wait on GPU1 3.1 us |
| q4x | same, M = 16 | 21-40 per 128 slots (~3.5x) |
| q4x | grouping kernel | < 1.5 us, one 256-thread block |
| q4x | 256-token CSR prefill | landed in [revision omitted] with the SM86 tensor-core kernels (no isolated number) |
| dsx (NVIDIA 2x3090 + CPU) | DeepSeek-V4.1-Flash, 6-token verify | 20.9 distinct experts per layer vs 6.0 for one token; verify of 2 tokens 55 ms (1.5 decode steps), 3 tokens ~70 ms, so speculation gains ~0-5% at best on that build |
| dsx (MI325X) | 6-position verify | routed experts ~7-9 ms of an ~18 ms pass (~25 distinct experts per layer, 4x the bytes of one token, at ~2 TB/s); DSpark 1.2-1.7x over plain decode on most text |
| dsx-metal (Apple M5 Ultra) | DeepSeek-V4.1-Flash-1214, M=2..12 verify, `QH25 + Swift 0.90` | fused `moe_gate_select_and_dedup` + indirect dispatch: 40L M=5 `QH2` dedup `938.1 GB/s` (5.03 ms), `QH3` dedup `715.1 GB/s` (4.62 ms); end-to-end 145.6 tok/s direct coding / 149.4 tok/s verify |

The q4x unique counts count experts resident on the GPU doing the work (q4x splits each layer's experts between the
two 3090s), so they are not directly comparable to the whole-model birthday estimate.

## Tradeoffs and pitfalls

- A grid sized to `max_uniq` (64) launches empty CTA waves when the real `n_uniq` is 10-15; the early-return blocks
  still cost scheduling. q4x flagged this for a persistent tile loop.
- The small-T kernel scans all T x 8 selections per thread (fine at 128 slots, not at prefill sizes); switch to the
  two-pass histogram CSR for large T.
- Compact indices and slot order inside an expert come from shared atomics, so they vary run to run. Results stay
  bit-exact only if per-token outputs never depend on the order of tokens inside an expert's list.
- Grouping saves bytes only within one step. Cross-step expert caching (tinygrad's "a lot of expert overlap between
  subsequent tokens") does not apply when inputs are fresh on every call, as in the Muse judge; @tkanarsky's
  cache-aware routing tie-breaks were ruled out by Muse's correctness gate because they change routing.
- The union of experts grows with M. Where experts live off-GPU (DSX's CPU tier), verify cost scales with that union
  and can erase the speculative-decoding gain.
- Measure the union on real drafted or real batched tokens. dsx-amd's first verify timing used 6 random tokens, which
  touched ~36 distinct experts per layer; real drafts touched ~25, and real consecutive tokens 20.9 on the NVIDIA build.
- **E-parallel `w2` reduction trap at `M = 1` (`dsx-metal` negative result):** At `M = 1`, splitting `QH3` `w2` across `(640, topk)` threadgroups (one per expert) instead of looping over `topk` inside `640` TGs sped up `w2` itself from `1.91 ms (540 GB/s)` to `1.39 ms (742 GB/s)` in a standalone microbenchmark (`-0.52 ms`). However, end-to-end `M = 1` slowed from `11.64` to `11.75 ms`, because reducing the 6 per-expert outputs inside the fused `M = 1` hyper-connection epilogue (`1 TG` running on 1 of 80 GPU cores) read `6 x 10 KB` from memory and added `~0.60 ms` across 40 layers. Keep `M = 1` `w2` reduced in-register across all `640` TGs and reserve per-expert output buffers + fused reduction for `M >= 2`.
- Hot experts with many tokens make the per-expert units unbalanced; pair grouping with a hot-expert split.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [syv-ai/HyperQwen](<https://github.com/syv-ai/HyperQwen>)
- [Post by @__tinygrad__](<https://x.com/__tinygrad__/status/2115688096817979900>)
- [Post by @tkanarsky](<https://x.com/tkanarsky/status/2115705327744385161>)

## Related techniques

- [Device-side counting-sort route grouping](<./device-side-counting-sort-route-grouping.md>)
- [Hot-expert grid.z split for skewed prefill](<./hot-expert-grid-split.md>)
- [Multi-position expert GEMV prologue and occupancy tuning](<./verify-pass-expert-gemv-tuning.md>)
- [Spend spare weight-bound step capacity on verify rows](<../speculative/verify-rows-in-weight-bound-regime.md>)
- [Masked grouped-GEMM scheduler with per-(token, top-k) output slots](<./deepgemm-masked-grouped-gemm-topk-slots.md>)
- [Token-count-bucketed expert kernel specializations](<./token-count-bucketed-expert-kernels.md>)
- [Adaptive GPU expert cache over a RAM copy of all experts](<./adaptive-gpu-expert-cache.md>)
- [Predictive expert prefetch (next-layer pregate, next-token pattern tables)](<./predictive-expert-prefetch.md>)
- [Expert-split MoE across GPUs with routing-frequency balance and disjoint expert caches](<./moe-expert-split-across-gpus.md>)
- [Verify-consensus singleton-tail MoE expert pruning (Swift routing)](<./verify-consensus-singleton-tail-pruning.md>)
- [Single-cacheline constant half2 pair LUT + FP16 dot / FP32 block accumulate on Apple Silicon Metal](<../quant-weights/single-cacheline-half2-pair-lut-metal.md>)

<!-- END GENERATED REFERENCES -->
