---
id: split-kv-split-count-policy
name: Split count and rows-per-block sizing for split-KV attention
category: attention-kernels
secondary_categories:
  - methodology
summary: Choose the number of KV splits (or rows per block) from context length, batch, KV heads and
  SM count, aiming at about one or two waves of CTAs, and drop splits that end up empty after stage
  rounding, instead of using a fixed partition length.
hardware:
  - H200 (sm_90a)
  - V100-SXM2-32GB (sm_70)
  - RTX 5090 (sm_120)
  - RTX PRO 6000 Blackwell (sm_120)
  - RTX 3090 (sm_86)
hardware_features:
  - SM count and waves
  - CTAs resident per SM
  - CUDA graphs (split count fixed per captured shape)
model_features:
  - sliding-window and full-attention layers
  - "GQA head pairs (Muse: 2 KV heads per CTA pair)"
  - DeepSeek-V4.1 sparse window + compressed rows (~640 per token)
  - Qwen3.8-Flash-Next QSA
models:
  - Muse Spark challenge model
  - Muse Spark Open 816B-A42B NVFP4
  - DeepSeek-V4.1-Flash-1017
  - Nanbeige4.3-33B
  - Nanbeige4.3-3B
  - Qwen3.8-Flash-Next
bottleneck: latency/launch
related:
  - split-kv-flash-decoding
  - split-kv-multi-query-verify-attention
  - stream-k-flat-key-partition
  - split-partial-layout
  - fa3-split-count-override
  - batch1-sliding-verify-one-tile-per-cta
  - one-round-parallel-split-merge
  - cuda-graph-per-decode-step-shape
  - cuda-graphs-per-verify-width
  - grid-underfill-more-ctas
  - volta-mqa-sparse-attention-hmma
  - two-warpgroups-per-kv-head-alternate-stages
projects:
  - project: muse-kernel
    status: default
    date: 2026-10-23
    result: "H200: sliding d32 17.0 -> 15.6 us, v16 22.9 -> 20.6, v1 16.2 -> 15.9; whole score +1.0%
      (v6) and +0.86% (v7); empty-split drop part of a +3.3% integration (72fa51e, x1.8988)"
  - project: muse-kernel
    status: default
    date: 2026-11-01
    result: "their sliding policy: D1/D16/D32 16.06 -> 11.82, 18.18 -> 15.16, 22.32 -> 21.04 us; fixed
      8,192-token full-attention chunks: decode +13% / +38.6%, verify +11.9% / +15.5% vs their
      baseline"
  - project: volta
    status: superseded
    date: 2026-10-21
    result: "V100, 128 sessions: 91.7 -> 81.6 ms/step (1,568 tok/s), eval KL 0.406 unchanged"
  - project: volta
    status: default
    date: 2026-10-22
    result: "V100, one session: 29.4 -> 23.0 ms/step (with expert-bucket spreading); 64 sessions
      unchanged at 50.7 ms"
  - project: other:nanbeige
    status: experimental
    date: 2026-10-25
    result: "one row at 4,096: 512-key partition 0.2072 ms vs 128-key 0.0632 ms; at 32,768: 512 0.4180
      vs 256 0.3275 ms; at 262,135 512 fastest (3.2413 ms); not deployed"
  - project: nbx
    status: default
    date: 2026-12-10
    result: "NVIDIA GeForce RTX 3090 (230 W cap, Nanbeige4.3-3B Q4_K_M, 69.6 KB smem/block): raising the per-split floor from 64 to 256 keys (split_len = max(256, ceil(ceil(n/nsplit)/64)*64)) cut A-B-B-A spec step 1.2-2.5% (code_think 10.82/10.95 -> 10.69/10.74 ms, tool_xml 11.18/11.41 -> 10.96/11.03 ms) by reducing tiny blocks and combine overhead; conversely, multi-row-tile verify attention (NBX_ATTN_RT=3) left only 24 blocks on 82 SMs and regressed attn_decode 764.0 -> 1,198.5 us/step (rejected)"
  - project: qfnx
    status: default
    date: 2026-12-08
    result: unmeasured
lineage:
  origin: "Original sizing rules in each project, all applying Flash-Decoding's split-KV. Prior art
    the Muse team compared against: FlashAttention-3's num_splits_heuristic (85% wave efficiency)
    and FlashInfer's binary search on chunk size. The fixed 8,192-token chunk and the 2-wave sliding
    rule come from Xuefeng Zhu's public Open Kernel Challenge repo."
  credit:
    - Muse team Dev 1 and Dev 3 (Claude dev agents)
    - Codex attention agent (33 one-tile v1 sliding splits)
    - vjeux (one 64-key tile per CTA on few-request sliding)
    - Xuefeng Zhu (OKC participant)
    - project contributors, Volta Main session
    - Codex agent (Nanbeige sweep)
    - qfnx agent swarm
    - Tri Dao / Dao-AILab (FA3 heuristic)
  confidence: medium
  source_urls:
    - https://github.com/Dao-AILab/flash-attention/blob/main/hopper/heuristics.h
    - https://github.com/vjeux/okc-2026
---

## What it does

Split-KV attention ([split-kv-flash-decoding](<./split-kv-flash-decoding.md>)) has one free parameter: how many pieces to cut each request's keys
into, or equivalently how many keys each block handles. Too few splits leave SMs idle and leave each block a long
serial loop. Too many make every split pay a prologue (loading q, page indices, norms) and a partial store, make the
merge read more partials, and push CTAs into a second wave or into sharing an SM. Every project here replaced a
fixed partition with a rule computed per launch. The common target is roughly one to two waves: the number of
(request, head-group, split) CTAs should be close to one or two per SM.

## How it works

**Muse, H200 (132 SMs), the Open Kernel Challenge attention board.** Dev 3's `choose_nsplit` returns splits per
(request, KV head pair):

```python
B, hp = cfg["batch"], cfg["num_kv_heads"] // 2
keys = min(maxlen, cfg["window"]) if cfg["window"] else maxlen
cap  = (24 if cfg["q_len"] != 1 else 16) if cfg["window"] else 128   # sliding decode 16, sliding verify 24, full 128
ctas = 128 if cfg["window"] and B * hp >= 16 else 256                 # 128 CTAs for batched sliding
ns   = max(1, min(ceil(ctas / (B * hp)), cap, ceil(keys / 64)))       # never under 64 keys a split
if cfg["window"] and cfg["q_len"] != 1:
    ns = max(ns, min(8, ceil(keys / 64)))                             # sliding verify: at least 8 (v32: 4 is slower)
# the kernel rounds each split up to whole 64-key stages: drop splits that would get no keys
if cfg["window"] and maxlen >= cfg["window"]:
    keys_all = cfg["window"] + cfg["q_len"] - 1
    per = ceil(ceil(keys_all / ns) / 64) * 64
    ns  = max(1, ceil(keys_all / per))
```

The last step matters. Batch-1 sliding verify has 2,055 keys. At 24 splits, rounding each split to whole 64-key
stages gives 17 splits of 128 keys and 7 CTAs with nothing to do, so the rule launches 17. A later special case
for batch-1 sliding verify (window 2,048, q_len 8) returns `ceil(2,055 / 64)` = 33 splits of one 64-key tile each.
That came from the Codex attention agent's "LEAN" batch-1 sliding merge (33 one-tile splits, two warps per merge
row, all split states loaded before the max), integrated on Dev 3's dev3/ns branch and shipped in its 0583188 build
(judged off-board at x2.0842). The ledger records v1 sliding 12.9 -> 10.6 us and a whole-score gain of +1.5 to
+1.9% for it. It matches the shape vjeux used on few-request sliding layers ([batch1-sliding-verify-one-tile-per-cta](<./batch1-sliding-verify-one-tile-per-cta.md>));
for one long request vjeux instead aimed at about two CTAs per SM.

The rules came from sweeps. "Fewer, longer splits" won on batched sliding layers because the prologue and merge
cost per key falls. Non-power-of-two counts (6, 9, 12) were slower. On batch-1 full decode with a cheap merge,
Dev 1 swept ns = 96 / 128 / 160 / 192 / 256 and measured 21.2 / 18.8 / 21.4 / 22.4 raw us. 128 was best: one CTA
per SM. Above 132, a second CTA lands on some SMs, shares their bandwidth, and the merge reads more partials.

**Xuefeng Zhu's OKC kernels (same board, read 2026-11-01).** Sliding decode uses
`splits = min(ceil(2*132 / (B*HKV)), span/128)` (about two waves) with M16 MMA tiles holding 8 valid GQA rows, and a
separate per-head merge kernel with one CTA per query head reading all FP32 partials. At batch 1 his whole sliding
call took 11.48 us against the 20.58 us reference. Full attention at B16/B32
uses fixed 8,192-token history chunks: ~11 splits per request, 704 CTAs at B32. A fixed chunk length is the
opposite of Dev 3's per-request count, and it balances requests of different lengths better (see
[stream-k-flat-key-partition](<./stream-k-flat-key-partition.md>)).

**Volta, V100 (80 SMs), DeepSeek-V4.1.** Each token attends ~640 rows (window plus compressed). At 128 sessions the
grid is large, so `vattn_tile5` processes 160 rows per block with an online softmax, giving 4 partials per head
instead of 20 and cutting merge work. At one session the same choice yields only 16 attention blocks on 80 SMs, so
`attn_tiles` ([revision omitted]) chooses rows per block from the step's token count, between 32 and 160, so one token's rows
fill ~80 blocks.

**Nanbeige (dsx-nanbeige, Codex agent).** The GQA decode kernel took its partition length as an argument, and a
bench swept 128 / 256 / 512 / 1,024 / 2,048 keys at positions 4,096 to 262,135 with 1 / 4 / 8 rows, on an RTX PRO
6000 Blackwell and an RTX 5090. Short contexts want small partitions (more parallelism) and long contexts want 512.

**qfnx (Qwen3.8-Flash-Next QSA).** Graph steps with fewer than 8 query rows use a fixed 32 splits at long context
(64 blocks at T = 1). The count must be the same for every T < 8: when it varied with T, the engine's tests that
check plain decode against speculative decode (`engine_paths_agree`, `engine_spec_decode`) failed, because a
different split count changes the merge's float summation order.

pocket-engine's rule (about four blocks per SM, 256 to 64 keys minimum, at most 64 ranges) and HyperQwen's
(~64 blocks, power of two, skip below a batch threshold) are on the [split-kv-flash-decoding](<./split-kv-flash-decoding.md>) and
[split-kv-multi-query-verify-attention](<./split-kv-multi-query-verify-attention.md>) pages.

## Why it fits the hardware and the model

Decode attention per split is short, so fixed costs dominate: the prologue's dependent loads (sequence length, page
table, rows), the partial store, and the merge's read of every partial. That favors the fewest splits that still
cover the SMs once. Waves matter because a second wave, or a second CTA per SM, adds latency without adding
bandwidth when the first wave already streams at the memory limit. Sliding-window layers have a fixed, small key
count (window + q_len - 1), so rounding to whole stages creates empty splits there and not on full layers. Full
layers at long context have enough keys that the cap (128 per request in Muse) binds first.

## Results

| Project | Hardware | Change | Before | After |
|---|---|---|---|---|
| muse-kernel | H200 | split rule, d32 / v16 / v1 sliding | 17.0 / 22.9 / 16.2 us | 15.6 / 20.6 / 15.9 us |
| muse-kernel | H200 | same, whole board score | v6, v7 baselines | +1.0%, +0.86% |
| muse-kernel | H200 | empty sliding splits dropped (v1 24 -> 17, v16/v32 8 -> 7) | n/a | part of +3.3% integration (72fa51e, x1.8988) |
| muse-kernel | H200 | d1 full split sweep ns 96 / 128 / 160 / 192 / 256 | n/a | 21.2 / 18.8 / 21.4 / 22.4 raw us |
| Xuefeng Zhu (external) | H200 | 2-wave sliding rule, D1 / D16 / D32 | 16.06 / 18.18 / 22.32 us | 11.82 / 15.16 / 21.04 us |
| Xuefeng Zhu (external) | H200 | B1 sliding whole call | 20.58 us (reference) | 11.48 us |
| muse-kernel | H200 | LEAN 33 one-tile splits, v1 sliding (codex measured) | 12.9 us | 10.6 us; whole score +1.5..1.9% |
| Xuefeng Zhu (external) | H200 | fixed 8,192-token full chunks, B16 / B32 | their E0 baseline | decode +13% / +38.6%, verify +11.9% / +15.5% |
| volta | V100 | 160 rows per block, 128 sessions | 91.7 ms/step | 81.6 ms/step (1,568 tok/s) |
| volta | V100 | rows per block by token count, 1 session | 29.4 ms/step | 23.0 ms/step (with expert buckets) |
| nanbeige | RTX PRO 6000 | 1 row at 4,096: 512 vs 128 keys | 0.2072 ms | 0.0632 ms |
| nanbeige | RTX PRO 6000 | 1 row at 32,768: 512 vs 256 keys | 0.4180 ms | 0.3275 ms |
| nanbeige | RTX PRO 6000 | 1 row at 262,135 | 512 fastest | 3.2413 ms |

The Nanbeige sweep ran the compiled sm_120 kernel on a rented RTX PRO 6000 Blackwell; a later standalone Rust run on
the RTX 5090 is saved in `attention-partitions-5090.json`. All sampled outputs stayed within 0.01 absolute of the
512-key partition on random packed KV.

## Tradeoffs and pitfalls

- **Rounding creates empty splits.** If the kernel rounds a split to whole stages, compute the split count after
  rounding, or empty CTAs still pay prologue and add partials to the merge.
- **Keep the count fixed across graph shapes that must agree.** qfnx: a split count that varies with T breaks
  bit-exact agreement between speculative and plain decoding. The merge sums in a different order.
- **Partition length is a graph key.** The Nanbeige sweep was not deployed because a per-context partition needs
  partition-specific graph keys, and production pads split counts to a power of two, which the exact ceil-divided
  bench counts did not model.
- **One CTA per SM can beat two.** Muse d1 full: 128 splits (one per SM) beat 160-256. Raising CTAs per SM through
  more splits (FA_NS = 256) was also neutral on v1 full (19.55 -> 19.60 us) because each CTA repeats the prologue
  and partial store and the loop was issue-bound.
- **Non-power-of-two counts were slower** on Muse sliding layers (6, 9, 12 splits), and HyperQwen's combine needs a
  power of two because of `tl.arange(0, NSEG)`.
- **The right count depends on batch.** Volta's 160 rows per block helped at 128 sessions and starved the GPU at
  one session. The rule has to read the step's token count.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Dao-AILab/flash-attention](<https://github.com/Dao-AILab/flash-attention/blob/main/hopper/heuristics.h>)
- [vjeux/okc-2026](<https://github.com/vjeux/okc-2026>)

## Related techniques

- [Split-KV (flash-decoding) decode attention](<./split-kv-flash-decoding.md>)
- [Split-KV tensor-core attention for multi-query speculative verify](<./split-kv-multi-query-verify-attention.md>)
- [Stream-K / LeanAttention flat equal-work key partition across the batch](<./stream-k-flat-key-partition.md>)
- [Split-partial memory layout and publication for the attention reducer](<./split-partial-layout.md>)
- [Overriding FA3's split count through scheduler metadata for short extends over long prefixes](<./fa3-split-count-override.md>)
- [Batch-1 sliding-window verify: one key tile per CTA](<./batch1-sliding-verify-one-tile-per-cta.md>)
- [One-round split merge with all partial loads issued together](<./one-round-parallel-split-merge.md>)
- [CUDA/HIP graph capture of the whole decode step, one graph per step shape](<../launch-fusion/cuda-graph-per-decode-step-shape.md>)
- [CUDA graphs per speculative verify width (dual-GPU decode + verify)](<../launch-fusion/cuda-graphs-per-verify-width.md>)
- [Fix grid underfill so small kernels cover every SM](<../low-level-gpu/grid-underfill-more-ctas.md>)
- [MQA sparse attention as a GEMM on Volta m8n8k4 tensor cores (vattn_mma, then vattn2)](<./volta-mqa-sparse-attention-hmma.md>)
- [Two warpgroups per KV head on alternate key stages (two dependency chains)](<./two-warpgroups-per-kv-head-alternate-stages.md>)

<!-- END GENERATED REFERENCES -->
