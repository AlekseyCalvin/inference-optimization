---
id: kv-head-pair-full-cache-line
name: KV-head pair per CTA so each 128-byte cache row is consumed whole
category: attention-kernels
secondary_categories:
  - kv-cache
  - low-level-gpu
summary: When a token's K (or V) row for the KV heads on one GPU is exactly 128 bytes (2 KV heads x
  64 dims x FP8), give both KV heads to one CTA, as one 16-row MMA problem or as two warpgroups, so
  every gather from the page-size-1 cache is a full 128-byte line (4 of 4 sectors used), and carry
  the next tile's page ids in registers so only K/V copies need pipelining.
hardware:
  - H200 (sm_90a)
hardware_features:
  - 128-byte L2 lines / 32-byte DRAM sectors
  - cp.async 16-byte copies
  - wgmma / mma.sync tiles
  - register-carried prefetch indices
model_features:
  - 2 KV heads x head_dim 64 per GPU at TP8 (128 B per token row in FP8 E4M3)
  - paged KV cache with page size 1
  - GQA 8 query heads per KV head
models:
  - Muse Spark challenge model (Muse Spark Open 816B-A42B NVFP4)
bottleneck: memory bandwidth
related:
  - gqa-packed-decode-attention
  - paged-kv-page-table-ring-lookahead
  - split-partial-layout
  - attention-kv-pipeline-stage-tuning
  - attention-cta-decomposition-variants
  - device-dependent-attention-tile-shapes
  - fp8-e4m3-kv-cache
projects:
  - project: muse-kernel
    status: default
    date: 2026-10-23
    result: "ncu decode full q_len 1 b32: DRAM read 671.7 MB for ~665 MB useful, 100% sector efficiency,
      73.5% of HBM peak; infraax's Triton pair design took the attention board 1.484 -> 1.689x and
      decode-full b16/b32 160/315 -> 100/187 us"
lineage:
  origin: Found independently by the Muse team (Dev 1 design, contrasted with FA3's
    one-CTA-per-KV-head grid) and by the infraax OKC team, whose public repo documents the 16-row
    MMA form and the register-carried page ids. The unmasked-interior-tiles + maxnreg 120 row comes
    from a separate OKC entrant, tommyyliu (Triton).
  credit:
    - team Dev 1 (Muse kernel team)
    - vjeux
    - infraax (OKC team)
    - tommyyliu (separate OKC entrant, interior-tile result)
  confidence: high
  source_urls:
    - https://github.com/infraax/okc-kernel-challenge
    - https://github.com/vjeux/okc-2026
---

## What it does

With a page size of 1, every token's K and V rows are separate random reads. On the Muse Spark model at TP8, each
GPU holds 2 KV heads of 64 dims in FP8, so a token's K row is exactly 128 bytes: one L2 line, four 32-byte DRAM
sectors. FA3 runs one CTA per KV head, so each CTA reads one 64-byte half of each line and the other half is read
by a different CTA at a different time. If the line has been evicted in between, the DRAM row is opened twice.

Assigning both KV heads to the same CTA makes each gather a full 128-byte line that is consumed at once.

## How it works

**Muse team (CUDA, `fused.cu`).** Grid `(nsplit, B, Hkv/2)`: each CTA owns one request, one pair of KV heads and one
contiguous chunk of the request's keys. Loads are 16-byte `cp.async` copies, 8 lanes per 128-byte row, covering both
heads' bytes, and each KV head's half is consumed from shared memory by its own set of warps. In the verify kernel
(`MT == 0`, q_len 8) that is one warpgroup per KV head running FP8 `wgmma m64n64k32` on its 8 query heads x 8
tokens = 64 rows, and the kernel runs two CTAs per SM at <= 128 registers. In the decode path K and V are converted
from E4M3 to FP16 once per fragment and both products run on `mma.sync m16n8k16`, because Hopper has no FP8
`mma.sync` and the compiler would otherwise re-convert both operands on every call.

**infraax (Triton).** Both query groups of the KV-head pair form one 16-row MMA problem with `[BN, 128]` tiles, so a
single tile load covers full 128-byte lines. The next tile's page indices are loaded one tile ahead and carried in
registers, so only K/V copies need software pipelining (3 tiles in flight). About 1,056 programs. Verify-full at
batch >= 16 uses BN128 / 3 stages / 4 warps (255 registers, 96 KB shared memory); batch 1 keeps BN64 because BN128
was worse there (20.9 -> 24.8 us). 8 warps measured 0.56x and 4 stages 0.67x. Split partials are stored row-major:
a `[b, h, split, row]` layout with a 16 KB stride made the reduce 5.5-7.8 us instead of 2.4 us.

## Why it fits the hardware and the model

The trick depends on one coincidence: (KV heads per GPU) x head_dim x bytes per element = 128 = one L2 line. It
applies whenever a CTA can own all the KV heads that share a cache row's line; with more KV heads per GPU or BF16
KV the row is several lines and the per-head split no longer wastes sectors. Page size 1 makes it matter, since no
neighbouring token shares the line.

## Results

| Measurement (H200) | Value |
|---|---|
| ncu, decode full, q_len 1, batch 32, Muse kernel (186.8 us) | DRAM read 671.7 MB for ~665 MB of useful K, V and page-table bytes; L2 read sectors 21.0 M x 32 B = 673 MB; exactly 4 sectors per 128-byte row (100% sector efficiency); L2 hit rate 6% |
| Same pipeline with math compiled out | 158 us, 4.15 TB/s, 86% of HBM peak, equal to a standalone random-row gather microbenchmark (the ceiling for 128-byte rows) |
| infraax pair design | attention board 1.484 -> 1.689x; decode-full b16/b32 160/315 -> 100/187 us; layer board 1.227 -> 1.263 |
| infraax BN128 at batch >= 16 | verify b16 189.1 -> 163.5 us, b32 364.1 -> 322.2 us; board 1.689 -> 1.770 |
| tommyyliu (separate OKC entrant, Triton): unmasked interior tiles + maxnreg 120 | v32 full 410 -> 325 us |

## Tradeoffs and pitfalls

- Two KV heads per CTA doubles the per-CTA prologue (rows of queries to norm, rope and stage). At batch 1, where
  CTA count is the limiter, a "one KV head per CTA on b1" variant was proposed; a related one-KV-head-per-warpgroup
  full-verify decomposition lost (ratios 0.745, 0.746, 0.681 at B32) because halving resident consumer warpgroups
  and longer per-CTA streams outweighed the smaller payload.
- Bytes in flight were already enough: 2 CTAs/SM x 2 stages x 32 KB = 128 KB/SM against a gather benchmark that
  saturates at 64 KB/SM. Extra L2 prefetch of next-stage rows made decode full slower (d32 186.7 -> 233.8 us),
  because the prefetches competed with the gathers for the same DRAM rows. The remaining gap to the ceiling was
  compute that does not overlap loads.
- Wider tiles hit the register cap: BN128 needs 255 registers, which is fine at batch >= 16 and worse at batch 1.
- Partial layout matters as much as the gather: a strided `[b,h,split,row]` layout tripled reduce time in
  infraax's measurement.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [infraax/okc-kernel-challenge](<https://github.com/infraax/okc-kernel-challenge>)
- [vjeux/okc-2026](<https://github.com/vjeux/okc-2026>)

## Related techniques

- [GQA row packing in decode/verify attention so each KV row is read once](<./gqa-packed-decode-attention.md>)
- [Page-table rings with lookahead for page-size-1 paged KV](<./paged-kv-page-table-ring-lookahead.md>)
- [Split-partial memory layout and publication for the attention reducer](<./split-partial-layout.md>)
- [KV copy pipeline depth and issue order in attention kernels](<./attention-kv-pipeline-stage-tuning.md>)
- [Verify attention CTA and warpgroup work decomposition](<./attention-cta-decomposition-variants.md>)
- [Flash-attention tile shapes as template parameters chosen by shared memory per block](<./device-dependent-attention-tile-shapes.md>)
- [FP8 E4M3 KV cache with per-head, per-tensor or block scaling](<../kv-cache/fp8-e4m3-kv-cache.md>)

<!-- END GENERATED REFERENCES -->
