---
id: paged-kv-page-table-ring-lookahead
name: Page-table rings with lookahead for page-size-1 paged KV
category: attention-kernels
secondary_categories:
  - kv-cache
  - low-level-gpu
summary: With a page-size-1 KV cache every key row needs a dependent page-index load before its
  address can be formed and its copy issued; keeping a shared-memory ring of page indices several
  tiles ahead of the K/V copies (loaded per thread, by one bulk TMA, or as 64-bit pairs) takes that
  chain off the critical path, worth 5-25% on full-layer verify for other Open Kernel Challenge
  teams, while TMA-loading the indices only helped where producers, not consumers, paced the loop.
hardware:
  - H200 (sm_90a)
hardware_features:
  - cp.async commit groups / wait_group
  - cp.async.bulk + mbarrier complete_tx
  - aligned 64-bit LDS
  - named barriers (bar.sync)
  - no gather4 TMA on sm_90
model_features:
  - page size 1 paged FP8 E4M3 KV cache (4 B page index per token)
  - long full-attention layers (80K context)
  - sliding window 2048
models:
  - Muse Spark Open 816B-A42B NVFP4 (Open Kernel Challenge attention_decode and decode_layer boards)
bottleneck: latency/launch
related:
  - warp-specialized-attention-producer
  - attention-kv-pipeline-stage-tuning
  - attention-prologue-load-hoisting
  - mbarrier-ring-protocol
  - physical-address-sorted-kv-reads
  - contiguous-kv-gather-before-fa3
  - split-kv-multi-query-verify-attention
  - kv-head-pair-full-cache-line
  - fp8-e4m3-kv-cache
projects:
  - project: muse-kernel
    status: default
    date: 2026-11-01
    result: "vjeux's measurements: TMAPG q_len 1 -2.4% / -1.7%; v298 placed 2.630 on the attention
      board; our d32 full attention span 159.2 us vs 156.0 us floor"
  - project: muse-kernel
    status: rejected
    date: 2026-10-28
    result: "bulk-TMA page indices on q_len 8 full verify: stream-only probe 1.016x faster, full kernel
      0.966 / 0.974; TMAPGDEEP 0.78-0.81 (2 -> 1 CTA/SM)"
  - project: muse-kernel
    status: experimental
    date: 2026-10-25
    result: "64-bit paired page-index load + inverse producer mapping on B16 full verify: -1.450% (32
      pairs), -1.353% (96 pairs), 114 registers, 0 spills, 2 CTAs/SM"
  - project: muse-kernel
    status: rejected
    date: 2026-11-02
    result: per-row TMA ~17 ns per request per SM, slower than cp.async at 128 requests per tile;
      chunked 512-entry index TMA 0.997 / 0.990 vs an identical-smem stub 1.001 / 1.002
lineage:
  origin: "Page-table rings with lookahead came from other Open Kernel Challenge teams: lee101
    (openkernels docs/ideas.md, page-table smem ring, d32f 277 -> 206.5 us, and the ring-depth bound
    RS <= 4), Xuefeng Zhu (next tile's page ids loaded before the current QK/PV, full D32 312.0 ->
    295.9 us) and vjeux (okc-2026 v298, page indices by bulk TMA, OKC_TMAPG). FA3's PagedKVManager
    reads the page table one tile ahead with warp-shared address math. The 64-bit paired index load
    is original to the Codex Muse agents; the TMAPG8 ncu diagnosis is our own."
  credit:
    - lee101 (openkernels)
    - Xuefeng Zhu (open-kernel-challenge)
    - OKC team abbreviated SO in technique-gap-1101.md
    - Madhavan113 (kerneloptimizer, cluster cost)
    - vjeux / Christopher Chedeau (okc-2026)
    - Tri Dao, Jay Shah et al. (FA3 PagedKVManager)
    - Codex Muse agents (index-aos-producer)
    - Muse attn-prof team (TMAPG.md ncu analysis)
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2501.12084
    - https://github.com/Dao-AILab/flash-attention
    - https://github.com/Madhavan113/kerneloptimizer
    - https://github.com/Xuefeng-Zhu/open-kernel-challenge
    - https://github.com/flashinfer-ai/flashinfer/pull/5542
    - https://github.com/lee101/openkernels
    - https://github.com/vjeux/okc-2026
    - https://modal.com/blog/flash-attention-4-faster
---

## What it does

In a paged KV cache with page size 1 (Muse Spark's serving layout), each key token lives at an arbitrary row of
the cache, named by a 4-byte entry in the request's page table. Loading a tile of 64 keys therefore takes three
dependent steps per row: load the page index from global memory, compute the row address (64-bit math), then issue
the `cp.async` for the 128-byte K and V rows. If the index load sits directly in front of the copies, every tile
pays a global-memory round trip before any K/V byte moves.

The fix is to run the page-table read ahead of the data: keep a small ring of upcoming page indices in shared
memory, filled PD tiles before the copies that use them, so when the producer needs tile x's addresses they are
already on chip. Variants differ in how the ring is filled (per-thread `__ldg`, one bulk TMA per tile, chunked
TMA) and how producers read it (32-bit or paired 64-bit loads).

## How it works

**Basic ring (lee101, Xuefeng Zhu, vjeux v298).** In a warp-specialized kernel the producer warps own the copies.
For tile x they issue `load_pages(x+1)` (or `x+PD`) into ring slot `(x+1) % RS`, then read tile x's indices from
its slot, form addresses and issue the K/V `cp.async` for tile x. The index load overlaps tile x's copies. Xuefeng
Zhu's form is the minimal one: load the next tile's int32 page ids before the current QK/PV, consume them after PV.
lee101 adds `PFP`, an L2 prefetch of the sliding window's page table first, and `SSI`, a split over page-table
capacity for full layers. FA3's non-TMA paged path (PagedKVManager) does the same one tile ahead and shares the
expensive int64 pointer math: 8 threads loading one row each compute pointers for different rows and broadcast them
with `__shfl_sync`.

**Ring depth bound (lee101).** When the ring is filled by `cp.async` and the reader relies on
`cp.async.wait_group(RS-2)` for completion, the read distance must fit inside what the wait guarantees:
`RS + 3 >= 2*RS - 1`, so `RS <= 4`. At `RS = 5` the ring is read one stage before its copy is guaranteed complete
and stale page indices are used silently. lee101 saw silent corruption (X16) and crashes (X24/X28) in deeper-ring
experiments and defaults to `RS = 4`. Re-derive this inequality before changing either the ring depth or the
wait_group depth.

**Bulk-TMA indices (vjeux `OKC_TMAPG`).** One producer thread fetches a tile's 64 int32 page indices with a single
`cp.async.bulk` into a 4-slot shared ring on an mbarrier (`complete_tx`), PD = 3 tiles ahead. Producer warps wait on
the slot's mbarrier, read indices from shared memory, and a per-tile `bar.sync` of the 128 producer threads frees
the slot before it is refilled. v298 enables it for q_len 1.

**Paired 64-bit index loads (Codex Muse agents, index-aos-producer).** Store page indices in the ring as
contiguous pairs (array of structs) so each producer thread fetches the indices of both rows it owns with one
aligned `LDS.64`, and invert the producer-thread-to-row mapping so the pair matches the two rows that thread copies.

**Lookahead beside the PDL wait (vjeux).** The kernel also reads `seq_len` speculatively before the PDL
`griddepcontrol.wait`, so the first page-table loads can be addressed as soon as the predecessor finishes.

## Why it fits the hardware and the model

Page size 1 maximizes the number of index loads (one per 128-byte row) and makes each tile's address set
unpredictable, so neither hardware prefetch nor a single TMA tensor box can cover it. Hopper has no gather TMA
(`tile::gather4` is sm_100+), so the rows themselves still go through `cp.async`, and only the indices can be
moved in bulk. The lookahead matters most on long full layers (80K keys, hundreds of tiles per request) where the
per-tile index round trip is repeated many times; for short sliding windows the ring warm-up is a larger share.

Whether the index latency is on the critical path depends on who paces the loop. The TMAPG analysis below shows that
when consumers are slow, producers already wait on stage-empty barriers and per-thread index loads hide under the
K/V copies; making the index path cheaper then only adds producer instructions on SM sub-partitions the consumers
share.

## Results

External, as reported by their authors (H200, OKC attention shapes):

| source | change | measurement |
|---|---|---|
| lee101 | page-table smem rings | decode 32 full 277 -> 206.5 us |
| Xuefeng Zhu | next tile's page ids one iteration ahead | full D32 312.0 -> 295.9 us raw (5.19%, 12/12 pairs); official full D32 304.0 vs 383.6 us reference |
| vjeux | `OKC_TMAPG` | q_len 1 -2.4% / -1.7%; q_len 8 (`TMAPG8`) ~+0.7% |
| team abbreviated "SO" in the 2026-11-01 technique-gap matrix | page-table rings / lookahead | -5.2% |

Ours, on H200 with ncu 2025.3.1 and paired timing:

- **TMAPG8 on q_len 8 full verify (case 11), rejected.** A no-compute stream probe got 1.016x faster (-2.3 / -1.3 us)
  because in the probe producers are the bottleneck: 64,066 producer samples sat at the `__ldg` index line, 55,507 of
  them long-scoreboard. The full kernel got slower, 0.966 / 0.974. ncu split by warp role showed the real producers
  parked at the stage-empty wait (`mbar_wait_full(&S.empty[st])`, 51,236 samples), index loads only 13,146 samples
  with 416 long-scoreboard. TMAPG8 added a pbar try_wait, shared reads, a bulk issue and a per-tile `bar.sync` in
  every producer warp; consumer `stall_not_selected` rose +1.58 points of all samples, which is where the 2.6-3.4%
  regression came from.
- PD 1 / 2: 0.976-0.981. Adding `OKC_PGCONT`: 0.974 / 0.971.
- `OKC_TMAPGDEEP` (8-slot ring, drop the per-tile sync, safe because reuse is at least 8 - PD 3 - STAGES 4 = 1 tile
  after the last read): correct, errors identical to v298, but 0.78-0.81 because the extra 1.3 KB of shared memory
  pushed the kernel from 2 to 1 CTA/SM.
- Chunked page-index TMA (attempt201028, two 512-entry slots, one producer join per 8 tiles): B32/B16 0.996646 /
  0.990244 vs an identical-shared-memory stub at 1.000785 / 1.001791; uniform 80K 0.999221. Amortizing the 64-key
  TMA request did not produce a whole-call gain.
- **Paired 64-bit index loads, kept as a candidate.** B16 full verify (case 9): -1.450% in a 32-pair screen, -1.353%
  in a 96-pair confirmation, all 16 organizer checks passing, 114 registers, no local memory, 2 CTAs/SM. A related
  index-load-pair variant gave +0.9-1.2%.
- Two-key / 32-byte producer row chunks (attempt041713) halved live page-index words and removed spills, but lost
  (0.95949 / 0.98095); ncu showed sectors 41.44M -> 20.96M and instructions 75.39M -> 73.12M yet time 206.43 ->
  219.74 us.

lee101's notes from the same extraction (2026-11-01, `docs/ideas.md` lines 409-813) also give the gather bandwidth
that the ring feeds: 64-byte rows 2.1-2.4 TB/s, 128-byte rows 2.9-3.1 TB/s, 256-byte rows 3.2-3.4 TB/s, and a
`.L2::128B` hint on `cp.async.cg` moved one H100 case 350 -> 311 us. The same extraction recorded vjeux's other
flags in the kernel that carries the ring (`OKC_UNR8` -4.5%, `OKC_STSM` -2.5% at vs16, `OKC_SEGK8` b16 107.4 -> 103
us, `OKC_PATCHNI` -1.5%, `OKC_ST1F` 3 stages 93 -> 91.5 us, a cooperative finalize over 8 workspace copies b1 q1 full
12.30 -> 12.00 us and beating clusters 13.0 -> 10.2 us) and Madhavan113's in-chain cluster cost of +4.5 to +15.7 us;
those belong to the neighbouring pages listed under related. In the decode-layer file of 2026-11-01
(`hj/submitted/decode-alygg-1101-0740.py`) the whole attention block had been replaced by vjeux v298.

The rejected per-row TMA gather is the data-side twin of this idea: one 2D tensor-map TMA (box 1 row x 128 B,
SWIZZLE_128B) or one 1-D bulk copy per page-size-1 row. Each row is a separate TMA issue from one thread and lanes
with different coordinates serialize on the uniform datapath; attempts 0132 (batch-1 bulk rows) and 0526 (full
tensor rows) lost badly at ~17 ns per request per SM, so 128 requests per tile were slower than `cp.async`.
`OKC_TMA=1` was 1.000 on d32 full. Dev 3 priced 2D TMA per page at ~40-50 instructions per warp against ~20 now.

## Tradeoffs and pitfalls

- Ring depth vs `wait_group` depth: `RS <= 4` for `cp.async.wait_group(RS-2)`. Deeper rings read stale indices
  without any error. lee101 also hit E4M3 NaNs, caught by the judge on repetition 51, from a lane handoff into ring
  slots still being read, and saw ptxas hoist the `seq_len` LDG above `__syncthreads`.
- A no-compute stream probe is not a proxy for the real kernel. It speeds up exactly when producers pace the loop;
  the real kernel is paced by consumer issue, so profile both before trusting a probe.
- Extra producer instructions are not free in warp-specialized kernels: producers and consumers share SM
  sub-partitions, and any added polling or barrier shows up as consumer `stall_not_selected`.
- Shared-memory headroom is a cliff: 1.3 KB more ring cost a whole CTA per SM (0.78-0.81x).
- FA3's paged path, read for comparison, explains why stock FA3 is slow for page-size-1 decode: a 2-stage pipeline
  of 160-token tiles, the page table read only one tile ahead, 64-byte halves of 128-byte lines per CTA, and with
  forced PackGQA a q_len 1 decode fills only 8 of 192 M rows.
- Other FA3 details from the same read: FP8 V is transposed in shared memory (LDSM + STSM); softmax uses
  `Max_offset = 8`, keeping P in [0, 256] inside E4M3's 448 range and dividing the row sum by 256; the
  `num_splits_heuristic` picks 1 split when total m-blocks >= 0.8 x SMs, otherwise the smallest split count that
  reaches 85% of the best wave efficiency, capped at 128.
- TMA latency is ~170 cycles above a regular load (Hopper microbenchmark paper, Modal's FA4 notes), so TMA is the
  wrong tool for small per-row loads.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Dissecting the NVIDIA Hopper Architecture through Microbenchmarking and Multiple Level Analysis](<https://arxiv.org/abs/2501.12084>)
- [Dao-AILab/flash-attention](<https://github.com/Dao-AILab/flash-attention>)
- [Madhavan113/ParadigmKernelChallenge](<https://github.com/Madhavan113/kerneloptimizer>)
- [Xuefeng-Zhu/open-kernel-challenge](<https://github.com/Xuefeng-Zhu/open-kernel-challenge>)
- [perf(attention): use TMA for FP8 paged KV loads](<https://github.com/flashinfer-ai/flashinfer/pull/5542>)
- [lee101/openkernels](<https://github.com/lee101/openkernels>)
- [vjeux/okc-2026](<https://github.com/vjeux/okc-2026>)
- [Making FlashAttention-4 faster for inference](<https://modal.com/blog/flash-attention-4-faster>)

## Related techniques

- [Warp-specialized producer/consumer attention (copy warps feed MMA warpgroups)](<../low-level-gpu/warp-specialized-attention-producer.md>)
- [KV copy pipeline depth and issue order in attention kernels](<./attention-kv-pipeline-stage-tuning.md>)
- [One-pass attention prologue: issue every sequence-independent load at kernel entry](<./attention-prologue-load-hoisting.md>)
- [mbarrier ring protocol: arrivals, parity, early slot release, raw PTX barriers](<../low-level-gpu/mbarrier-ring-protocol.md>)
- [Physical-address-sorted KV reads and page sorting (rejected)](<../kv-cache/physical-address-sorted-kv-reads.md>)
- [Gather page-size-1 KV into a contiguous buffer before non-paged FA3](<./contiguous-kv-gather-before-fa3.md>)
- [Split-KV tensor-core attention for multi-query speculative verify](<./split-kv-multi-query-verify-attention.md>)
- [KV-head pair per CTA so each 128-byte cache row is consumed whole](<./kv-head-pair-full-cache-line.md>)
- [FP8 E4M3 KV cache with per-head, per-tensor or block scaling](<../kv-cache/fp8-e4m3-kv-cache.md>)

<!-- END GENERATED REFERENCES -->
