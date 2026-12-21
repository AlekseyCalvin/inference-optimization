---
id: t16-output-tile-gguf-replacement-layout
name: T16 output-column tile-major GGUF replacement layout for decode GEMV and WMMA prefill
category: quant-weights
secondary_categories:
  - gemm-gemv
  - prefill-batching
  - serving-system
summary: Replace resident GGUF K-quant and Q8_0 weights at load with 16-output-column,
  K-block-major slabs that hoist each output's scale metadata and order quant values by K lane,
  so one weight copy serves coalesced rows=1 GEMV decode and later WMMA prefill without a
  duplicate raw copy.
hardware:
  - AMD Radeon RX 7900 XTX (gfx1100, 24 GiB-class)
  - AMD Radeon PRO W7900 (gfx1100)
hardware_features:
  - WMMA matrix cores on gfx1100
  - coalesced 16-byte loads
  - HIP graph replay
  - 24 GiB-class VRAM
model_features:
  - GGUF Q4_K/Q5_K/Q6_K 256-value superblocks
  - GGUF Q8_0 32-value blocks
  - MoE with 256 routed experts and 8 active per token
  - 30 linear-attention layers and 10 full-attention layers
  - Q6_K lm-head
models:
  - Qwen3.6-35B-A3B
bottleneck: memory bandwidth
related:
  - tiled-gguf-mma-layout
  - sm52-in-place-per-row-planar-q6k-q8-0
  - q6k-q5k-plane-reorder-gemv
  - q8-0-planar-dp4a-gemv
  - warp-interleaved-weight-layout
  - selective-bf16-shadow-copies
  - fused-dequant-tiled-prefill-gemm
  - multi-token-gemv-weight-reuse
  - fast-load-time-weight-repack
  - gguf-native-block-decoders
projects:
  - project: hipengine
    status: default
    date: 2026-06-17
    result: "Qwen3.6-35B-A3B UD-Q4_K_M on gfx1100 (RX 7900 XTX): T16 decode-repack plus
      T16 GEMV lifted 512/128 graph decode 63.033 -> 85.728 tok/s (98.837 with split-K GQA);
      adding T16 WMMA prefill kernels took 512/0 prefill 506.363 -> 1900.231 tok/s at
      98.250 decode and 21.343 GiB tracked peak; later retained Q4_K_M baseline was
      2307.515 prefill / 125.095 decode at 22.487 GiB tracked peak."
lineage:
  origin: Original to shisa-ai/hipEngine's May 2026 T16 decode-repack design. It applies the
    general load-time reorder idea used by Marlin-style tiled GGUF layouts and planar GGUF
    repacks to a 16-output-column slab that serves both decode GEMV and later WMMA prefill;
    the project cites no specific outside source.
  credit:
    - shisa-ai/hipEngine contributors
    - ggml / llama.cpp authors (GGUF K-quant and Q8_0 block formats)
  confidence: high
  source_urls:
    - https://github.com/shisa-ai/hipEngine
    - https://github.com/shisa-ai/hipEngine/blob/main/docs/reference/GGUF_DECODE_REPACK.md
    - https://github.com/shisa-ai/hipEngine/blob/main/docs/reference/TUNING-gguf.md
    - https://github.com/shisa-ai/hipEngine/blob/main/docs/KERNELS.md
---

## What it does

GGUF K-quant and Q8_0 blocks are stored for a CPU that walks one output row at a time: each
small block interleaves its scale with the quantized values of one row, and the 6-bit scale/min
fields of Q4_K and Q5_K are packed inside every 256-value superblock. On a GPU that wants to read
many output columns at once, those blocks force repeated metadata decoding, split scalar loads
and poor coalescing for both a rows=1 GEMV and a tensor-core tile.

T16 is a resident **replacement** layout rather than a sidecar. At load time, covered tensors are
rewritten into slabs of 16 adjacent output columns for one K block. Each slab puts the 16 output
scales in a contiguous header and stores the quantized values in K-lane-major order across the 16
columns. One T16 copy then serves:

- a rows=1 decode GEMV that computes one 16-output tile per block, and
- later WMMA prefill kernels that consume the same slabs for selected-MoE and dense projections.

The raw GGUF bytes for covered slots are not kept resident. This matters on a 24 GiB-class card:
the Q4_K gate/up experts alone are 11.25 GiB, so duplicating raw and packed weights is not viable.

## How it works

**Slab shape and contents.** The layout keeps the source block granularity (256 values for K-quants,
32 for Q8_0) but changes the axes from `[out, K]` to
`[out_tiles16, k_blocks, 16_columns]`, with per-output metadata hoisted to the front of each slab.

| Layout | Tensor shape | Per 16-column / K-block slab | Raw bytes | Overhead |
|---|---|---:|---:|---:|
| Q4T16 | `[experts, out_tiles16, k_blocks, 2368]` | `d[16]` fp16 (32 B) + `dmin[16]` fp16 (32 B) + unpacked scales `[8,16]` uint8 (128 B) + unpacked mins `[8,16]` uint8 (128 B) + q4 nibbles `[8 subblocks, 32 K lanes, 16 columns]` packed 2/byte (2048 B) | 2304 B | +2.78% |
| Q5T16 | `[experts, out_tiles16, k_blocks, 2880]` | Q4T16 metadata (320 B) + low nibbles (2048 B) + high bit per value (512 B) | 2816 B | +2.27% |
| Q6T16 | `[experts, out_tiles16, k_blocks, 3360]` | `d[16]` fp16 (32 B) + signed scales `[16 groups, 16 columns]` int8 (256 B) + ql low nibbles (2048 B) + qh high two bits (1024 B) | 3360 B | 0% |
| Q8T16 | `[out_tiles16, k_blocks32, 544]` | `d[16]` fp16 (32 B) + `q8[32 K lanes, 16 columns]` int8 (512 B) | 544 B | 0% |

The materializers are bit-lossless permutations and have inverse transforms used as CPU oracles.
Q4T16 was already present from an earlier layout experiment; Q5T16, Q6T16 and Q8T16 completed the
set. Q6T16 and Q8T16 are byte-neutral. Later byte-neutral variants pack the 6-bit Q4_K/Q5_K
scale/min coefficients into 24-bit quartets (qmicro) and reorder the Q5/Q6 planes into 12-byte
dp4a records (planar qmicro); those keep T16's column locality while removing the Q4/Q5 metadata
overhead, at the cost of extra metadata unpacking and more layout variants.

**Decode GEMV.** For Q8T16, one workgroup computes one `(row, out_tile16)` tile. The 128-thread
block strides over K; at each 32-wide K block it loads the 16 fp16 scales once and fetches a
16-byte `uint4` containing the 16 int8 columns for that K lane. Each thread accumulates 16 output
columns in FP32, then the block reduces across its 32-lane subgroups in shared memory and writes
the 16 outputs. Q4T16/Q5T16/Q6T16 follow the same output-tile geometry, with selected-MoE
variants for direct selected rows and compact grouped-MoE rows. Q4T16 has a fused dual gate/up
decode kernel with SiLU; Q8T16 has single, dual gate/up, dual-split and triple-split variants for
the Qwen3.6 attention projections; Q6T16 also serves the lm-head, replacing the legacy raw-Q6_K
`prefill_out` fallback in decode traces.

**WMMA prefill on the same slabs.** A decode-friendly layout is only half a production format: if
prefill has no consumer for it, the runtime falls back to the rows=1 GEMV per prompt row and pays
the launch overhead hundreds of times. In the first T16 profile, 512-token prefill spent 1004.5 ms
of kernel time, of which 287.7 ms was selected Q4_K gate/up running the decode GEMV, 232.0 ms was
selected Q5_K down running the decode GEMV and 160.4 ms was dense Q8_0 running the decode GEMV.
WMMA prefill kernels were then added for Q4T16 selected dual gate/up, Q5T16/Q6T16 selected down and
Q8T16 dense/shared projections, plus a dispatch fix so pair/triple/concat requests decline to
singleton WMMA instead of falling into a `dual_split_gemv` bucket. Kernel time at 512/0 fell from
1004.5 ms to 261.8 ms. The same T16 slabs feed both paths; no conversion or second copy is made.

**Resident replacement policy.** The mode is enabled by default on the public Qwen3.6 GGUF path
and can be disabled with `HIPENGINE_GGUF_DECODE_REPACK=0` for diagnostics or memory comparisons.
Covered slots are materialized directly into the device weight object; raw GGUF bytes are not
allocated alongside them. If a covered tensor has no T16 kernel for a requested operation, the
resident fast path should fail loudly rather than silently allocate a duplicate raw copy. A
debug-only keep-raw switch exists for one-layer kernel bring-up, and any artifact using it is
marked blocked for memory. The Q6_K lm-head is materialized as Q6T16 too, so decode traces do not
reintroduce a raw `prefill_out` bucket.

**Memory budget.** For the Qwen3.6-35B-A3B Q4_K_M slots, the targeted raw weights are 19.4905 GiB
and their T16 replacements are about 19.9475 GiB, a +0.4570 GiB resident increase (+2.3%):

| Family | Raw GiB | T16 GiB | Delta GiB |
|---|---:|---:|---:|
| Q4_K selected gate+up | 11.2500 | 11.5625 | +0.3125 |
| Q5_K selected down | 6.3594 | ~6.5039 | +0.1445 |
| Q6_K selected down | 0.6152 | 0.6152 | 0.0000 |
| Q8_0 dense/shared | 1.2659 | 1.2659 | 0.0000 |
| Q6_K lm-head | byte-neutral | byte-neutral | 0.0000 |
| **Targeted total** | **19.4905** | **~19.9475** | **+0.4570** |

The expected tracked peak moved from about 20.886 GiB to 21.34 GiB; the measured 512/128 peak was
21.343 GiB, leaving roughly 2.66 GiB headroom under 24 GiB. The replacement layout therefore fits
where a raw-plus-packed sidecar would not.

## Why it fits the hardware and the model

Decode on this model is bandwidth-bound: the active weights per token are about 1.7 GB, and the
project's 864 GB/s reference peak gives a hard ceiling near 508 tok/s (about 412 tok/s at 80% of
peak). T16 targets
that floor by removing per-row metadata decode and turning each K step into one contiguous load
across the 16 columns that share a tile. The 16-column width also matches a WMMA tile's output
width, so the same layout can be consumed by tensor-core prefill kernels without a transpose or a
second resident copy.

Qwen3.6-35B-A3B is a 40-layer MoE with 256 routed experts, 8 active per token, 512-wide expert
FFNs, 30 linear-attention layers and 10 full-attention layers. Most of the resident weight bytes
are routed-expert Q4_K/Q5_K tensors; dense Q8_0 projections and the Q6_K lm-head make up the rest
of the decode traffic. The T16 layout covers all three: selected-MoE kernels for routed experts,
dense/shared kernels for attention and the shared expert, and a Q6T16 lm-head kernel. That
coverage is what removed the old raw `prefill_out` family from decode profiles.

On a memory-constrained consumer card the replacement policy is as important as the kernel. A
sidecar copy of just the Q4_K gate/up experts would add 11.25 GiB and exceed the card; a layout
that costs 0.46 GiB and serves both decode and prefill is the trade that makes the format usable.

## Results

Measurements below are for Qwen3.6-35B-A3B UD-Q4_K_M on a local RX 7900 XTX (gfx1100,
24 GiB-class) with 512-token prompts and 128 decode tokens, graph-replay decode, unless stated
otherwise. The W7900 target was not rerun for the early T16 decode artifacts.

**Decode: raw GGUF versus T16 decode-repack.**

| Configuration | 512/128 decode (tok/s) | 512/0 prefill (tok/s) | Notes |
|---|---:|---:|---|
| Raw GGUF baseline | 63.033 (task baseline 62.557) | — | legacy raw `prefill_out` kernels still a large decode bucket |
| T16 decode-repack + T16 GEMV | 85.728 | 501.262 | 3 measured runs; 21.343 GiB tracked peak; target was >=95 |
| T16 + split-K grouped-GQA attention | 98.837 | 506.363 | samples 98.865 / 98.766 / 98.837; target >=95 met; 21.343 GiB peak |

The first T16 decode profile had `decode_prefill_prefix_dispatches=1278` and no legacy
`prefill_out` buckets. Its decode buckets (512/16 minus 512/0 trace) were dense Q8T16 GEMV
59.272 ms / 3570 dispatches (3.704 ms/token), full attention 27.942 ms / 170 dispatches
(1.746 ms/token), selected dual Q4T16 GEMV 18.401 ms / 680 dispatches (1.150 ms/token), selected
Q5T16 GEMV 14.145 ms / 629 dispatches (0.884 ms/token), and Q6T16 lm-head 10.545 ms / 17 dispatches
(0.659 ms/token). The split-K GQA follow-up cut full-attention decode from 25.421 to 13.884 ms and
total decode kernel time from 150.129 to 138.776 ms.

**Prefill: adding WMMA consumers for the T16 layout.**

| Metric (512-token workload) | Before T16 WMMA prefill | After T16 WMMA prefill |
|---|---:|---:|
| 512/0 prefill (tok/s) | 506.363 | 1900.231 (samples 1900.444 / 1900.198 / 1900.231) |
| 512/128 prefill (tok/s) | ~470 | 1901.353 (samples 1901.353 / 1844.409 / 1903.986) |
| 512/128 decode (tok/s) | 98.837 | 98.250 (samples 98.250 / 98.351 / 98.195) |
| Total kernel time, 512/0 (ms) | 1004.5 | 261.8 |
| Selected Q4_K gate+up (ms) | 287.7 | 37.2 |
| Selected Q5_K down (ms) | 232.0 | 26.0 |
| Selected Q6_K down (ms) | 3.0 | 2.3 |
| Dense Q8_0 (ms) | 160.4 + 176.5 dual-split GEMV | 59.3 total (three WMMA tile shapes) |
| Other / scheduler / cast residue (ms) | 183.8 | ~24 |

The prefill gain is a dispatch and kernel-consumer change, not a new weight format: the T16 slabs
were already resident. The Q8T16 dense WMMA path uses shape-aware tiles (16x32, 32x32 and 64x32
were observed active), and the pair/triple/concat decline-to-singleton fix eliminated a 176 ms
`dual_split_gemv` bucket that had been running at prefill rows.

**Later retained baseline.** After further tuning, the 2026-06-17 Q4_K_M correctness-restored
baseline on gfx1100 reported 512/128 at 2307.515 prefill / 125.095 decode tok/s with stable
final token ID 318, and 4K/128 at 2599.357 / 114.195 tok/s with stable token ID 220, at 22.487 GiB
tracked peak and about 23.039 GiB sampled HIP peak. Those numbers include subsequent kernel work,
not T16 alone; they show the retained production point built on the T16 resident layout.

## Tradeoffs and pitfalls

- **Replacement, not sidecar.** Do not keep raw expert tensors resident next to T16 tiles. A
  debug keep-raw mode is only for bring-up; memory-sensitive artifacts using it are blocked. If a
  requested operation lacks a T16 kernel, fail loudly instead of silently falling back to raw
  duplicate storage.
- **Keep layout selection separate from graph math.** The first T16 integration changed
  surrounding graph semantics: linear-attention decode consumed F32 recurrent output directly
  instead of rounding to BF16 before `ssm_out`, and full-attention decode switched to alternate
  fused kernels solely when decode-repack was enabled. Removing those conditionals restored
  reference behavior. T16 should change the weight layout and kernel selection, not the rounding
  or graph structure of the model.
- **Match launch topology between fused and single kernels.** A Q8T16 fused dual-split GEMV used
  a 64-thread launch while the single-output Q8T16 GEMV used 128 threads; with both `attn_qkv` and
  `attn_gate` in T16, layer output drifted. Changing the dual-split launch to 128 threads and
  adding a bit-equality test against the two single kernels fixed it. Fused owners that combine
  outputs must reproduce the single kernels' arithmetic order.
- **Synthetic fixtures are not enough.** Per-kernel synthetic tests passed while real model
  weights diverged because production weight magnitudes and scale distributions differ. A bench
  script that only checks finite logits also passes on wrong outputs. Gate the full model with
  KL/top-1 and deterministic tails, and keep the real-weight layer probe.
- **MoE hard routing amplifies ULP drift.** For the WMMA-prefill T16 path, the full-sequence
  KL/top-1 gate failed even though the WMMA math was correct: tiny Matrix-Core versus Vector-ALU
  differences flipped hard-router argmaxes and cascaded. A layer-0 real-weight gate passed with
  512/512 expert agreement and max/mean output difference 0.000977 / 0.000004. For hard-routed
  MoE models, a full-sequence router-argmax-sensitive gate can reject a numerically valid kernel
  change; validate per layer or with a router-aware gate rather than treating every argmax flip
  as a kernel bug.
- **Do not drop Q8_0 T16 materialization to save memory.** Removing Q8_0 from the T16 repack
  looked like a memory win, but a W7900 bisect showed that restoring Q8_0 T16 materialization
  recovered most of the prefill loss (4K/128 about 2250 -> 2485 tok/s) while staying in the same
  tracked peak. A raw-Q8_0 replacement is a prefill regression and needs a fresh full gate before
  any default change.
- **Tune launches with a full-model gate.** Several plausible kernel tweaks were rejected:
  reducing Q8T16 decode blocks from 128 to 64 threads was slower; a 256-thread Q4T16 selected
  SiLU launch moved 512/16 decode from 78.745 to 76.365 tok/s and changed the tail; a
  half-sequential Q4T16 pressure cut reduced VGPR from 195 to 115 but regressed canonical 4K/128
  graph decode from 100.146 to 97.348 tok/s (-2.79%). The active dense Q8T16 decode family is
  scratch-free (56/57 VGPR, zero scratch), so blind launch-bound or scale-load changes should be
  treated as regressions until proven otherwise on the real gates.
- **Layout overhead is quant-dependent.** Original T16 costs +2.78% on Q4_K and +2.27% on Q5_K,
  while Q6_K and Q8_0 are byte-neutral. Byte-neutral qmicro/planar variants remove the Q4/Q5
  metadata overhead but add packed-metadata decode and more shape-specific kernels; choose the
  simplest layout that fits the target memory budget and has complete decode plus prefill
  consumers for every covered quant.
- **Load-time and resident cost are real.** T16 materialization adds load work and resident
  bytes. The project keeps it default because raw decode is substantially slower, but the rollback
  flag is the right diagnostic for memory comparisons and for checking whether a smaller variant
  fits a tighter card.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine>), [Citation 2](<https://github.com/shisa-ai/hipEngine/blob/main/docs/reference/GGUF_DECODE_REPACK.md>), [Citation 3](<https://github.com/shisa-ai/hipEngine/blob/main/docs/reference/TUNING-gguf.md>), [Citation 4](<https://github.com/shisa-ai/hipEngine/blob/main/docs/KERNELS.md>)

## Related techniques

- [Tiled GGUF k-quant layouts reordered at load for mma consumption](<./tiled-gguf-mma-layout.md>)
- [In-place per-row planar Q6_K and Q8_0 repacking with lock-free seqlock buffer registry](<./sm52-in-place-per-row-planar-q6k-q8-0.md>)
- [Q6_K/Q5_K GEMV with lossless bit-plane reorder and byte-permute int-to-float](<../gemm-gemv/q6k-q5k-plane-reorder-gemv.md>)
- [Planar repacked Q8_0 decode GEMV with int8 activations and dp4a](<../gemm-gemv/q8-0-planar-dp4a-gemv.md>)
- [Warp-interleaved quantized weight layout so one warp load is one contiguous read](<../gemm-gemv/warp-interleaved-weight-layout.md>)
- [Selective BF16 shadow copies of quantized weights for large batches](<./selective-bf16-shadow-copies.md>)
- [Tiled prefill GEMM that decodes quantized weights into shared-memory tiles](<../gemm-gemv/fused-dequant-tiled-prefill-gemm.md>)
- [Multi-token GEMV that reads each weight once for all verify tokens](<../gemm-gemv/multi-token-gemv-weight-reuse.md>)
- [Fast load-time weight packing/repack (batched tiles, cached permutations, LUT bit ops)](<../serving-system/fast-load-time-weight-repack.md>)
- [Native GGUF block-format serving with per-format decoders](<../serving-system/gguf-native-block-decoders.md>)

<!-- END GENERATED REFERENCES -->
