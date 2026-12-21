---
id: contiguous-kv-gather-before-fa3
name: Gather page-size-1 KV into a contiguous buffer before non-paged FA3
category: attention-kernels
secondary_categories:
  - kv-cache
  - prefill-batching
summary: With page size 1 FA3 gathers every key row through the page table with cp.async and cannot
  use TMA, so for large prefill extends a small kernel first copies the request's K/V rows (raw FP8
  bits) into a dense [B, S_max, HKV, HD] buffer and stock FA3 is called without a page table; three
  independent measurements put the dense path only ~5% faster, so it pays only on long
  full-attention calls and loses on short prompts over long contexts.
hardware:
  - H200 (sm_90a)
hardware_features:
  - FA3 TMA loads (non-paged path)
  - cp.async row gathers (paged page-size-1 path)
  - MUFU ex2 throughput
model_features:
  - FP8 E4M3 paged KV cache with page size 1
  - GQA 16 query heads to 2 KV heads
  - head dim 64
  - sliding window 2048 + full layers
models:
  - Muse Spark challenge model (Open Kernel Challenge prefill_layer board)
  - Muse Spark Open 816B-A42B NVFP4 (serving)
bottleneck: memory bandwidth
related:
  - mufu-ex2-bound-hd64-attention
  - fa3-split-count-override
  - hybrid-custom-attention-dispatch
  - paged-kv-page-table-ring-lookahead
  - fp8-e4m3-kv-cache
  - longest-common-token-prefix-reuse
  - prefill-aliased-scratch-arena
  - fp8-wgmma-attention-sm90
projects:
  - project: muse-kernel
    status: default
    date: 2026-10-26
    result: "v23 vs v19o: first turn full ctx32K -209.9 us, ctx64K -409.6 us; board x1.0146; linearize
      costs ~42 us at turn-4 full"
  - project: muse-kernel
    status: rejected
    date: 2026-10-23
    result: B1 L16384 ctx64K +4.5% (kill bar 10%); B4 L753 ctx80K -19% (packing 395 us)
  - project: muse-kernel
    status: experimental
    date: unknown
    result: pre-registered bounded test; requires >= 1% complete-call saving per selected full shape
  - project: muse-serving
    status: planned
    date: 2026-11-15
    result: "16K chunk on 41K context: 1.816 vs 1.911 ms (0.950x), bit-equal; later turns 0.947x/0.941x;
      ~+0.5-0.6% geomean"
lineage:
  origin: "Original to the project's Muse teams: the mechanism lab's A5-PREFILL-003 proposal (Codex
    analysts, Claude Dev 5 measured), Dev D's v22 on the prefill board, and Worker 1's serving
    measurement. The FA3 it feeds is Tri Dao's FlashAttention-3 as pinned in SGLang's sgl-attn
    fork."
  credit:
    - the project's Muse mechanism lab (Dev 5)
    - Muse prefill Dev D
    - Muse Claude Worker 1 and serving research
    - Tri Dao / Dao-AILab (FA3)
    - sgl-project (sgl-attn)
  confidence: high
  source_urls:
    - https://github.com/Dao-AILab/flash-attention
    - https://github.com/sgl-project/sgl-attn
---

## What it does

SGLang on the Muse setup stores the KV cache with page size 1, so a request's keys are scattered rows anywhere in the
cache. FA3's paged path then loads every key row (128 B per KV head pair) individually through the page table with
`cp.async`, and cannot use its TMA bulk loads. The technique inserts a gather kernel before FA3 that copies the
request's K and V rows into a contiguous buffer and then calls FA3's non-paged path, which streams K/V with TMA.

It was measured three times by different Muse teams and gave the same answer: FA3's dense path is only about 5%
faster than its page-size-1 path, because prefill attention at head dim 64 is limited by MUFU exp throughput, not by
the KV transport. So the gather pays only on long full-attention calls where 5% of attention outweighs the copy, and
loses badly on short prompts that attend to long contexts.

## How it works

**Dev D's v22 (prefill board).** Inside the timed call, after the new tokens are written to the cache, for full
layers with page size 1 and q_len > 1 only:

```python
s_max = page_table.shape[1]                       # a shape, so the buffers are graph-safe
kl = torch.empty((B, s_max, HKV, HD), dtype=k_cache.dtype)   # FP8
vl = torch.empty_like(kl)
_linearize_kv_kernel[(B, cdiv(s_max, 64))](k_cache.view(uint8), v_cache.view(uint8), page_table,
    cache_seqlens, kl.view(uint8), vl.view(uint8), s_max, page_table.stride(0), ROW=HKV*HD, BLOCK=64)
out = flash_attn_with_kvcache(q=q8, k_cache=kl, v_cache=vl, cache_seqlens=..., cu_seqlens_q=...,
    causal=True, window_size=(-1, -1), **descale)  # no page_table: non-paged FA3
```

The Triton kernel does `k_lin[b, pos] = k_cache[page_table[b, pos]]` for `pos < cache_seqlens[b]`, 64 positions per
program, copying ROW = HKV * HD bytes of raw FP8 per token (bit copy, so outputs stay bit-identical). Sliding layers
(2,048-key window) and page-64 tests keep the paged call.

**Serving version (Worker 1, priced by serving research).** Above a token threshold, one gather kernel copies the
request's K/V rows into a reused staging buffer (about 21.8 MB per full layer at 85K context, ~10 us), then FA3 runs
without a page table. For sliding layers it copies only the window plus the chunk, starting at a multiple of 160 keys,
so FA3's key blocks align with the paged run and outputs stay bit-equal. Total staging about 45 MB.

**Mechanism lab A5-PREFILL-003.** Dense packing by `index_select` inside the timed region, then the dense FA3 call
with fresh lengths; measured with CUDA-graph replay and cold L2.

**Codex prefill-kv-linear-v1.** A pre-registered variant: fresh integer-bit gather (sixteen rows and four warps per
block, FP8 reinterpreted as uint32) followed by stock non-paged FA3, for full-attention prefill with L >= 200 only;
its intent file notes the exact local FA3 functions have 26 vs 6 LDGSTS sites and 0 vs 4 UTMA sites between the
paged and non-paged builds, which is static evidence of different transport, not of saved time.

## Why it fits the hardware and the model

The intuition was that page-size-1 transport costs FA3 its TMA path (mk_v22's note: "~570 TF/s, ~29% of FP8 peak").
Dev D's later attention budget explains why the gain was small: each (query, key) pair costs 256 FLOPs at head dim 64
and one exp, and MUFU ex2 issues 16 per SM per clock, which caps attention at 16 x 132 x ~1.83 GHz = ~3.9 T pairs/s, or
~990 TF/s at hd64, before row max, scaling and the FP8 conversion of P. FA3's measured ~600 TF/s on these prefill
shapes is ~60% of that ceiling, so the KV transport is not the main limiter (see [mufu-ex2-bound-hd64-attention](<./mufu-ex2-bound-hd64-attention.md>)).

The copy cost scales with context length (all cached keys), while the gain scales with query length times context. So
the trade wins for long extends (16K-token chunks) and loses for short ones over long contexts (753 tokens over 80K
keys).

## Results

| project | conditions | result |
|---|---|---|
| mechlab A5-PREFILL-003 | H200, B1 L16384 ctx65536, cold L2, graph replay | paged 8,083 us; dense 7,612; pack + dense 7,717 (pack 105 us): +4.5%, under the 10% bar |
| mechlab A5-PREFILL-003 | B1 L16384 ctx32768 | paged 4,464; dense 4,239; pack + dense 4,306: +3.5% |
| mechlab A5-PREFILL-003 | B4 L753 ctx80000 | paged 1,618; pack + dense 1,928: -19% (packing 4 x 80K rows = 395 us) |
| mechlab A5-PREFILL-003 | B1 L753 ctx80000 | paged 427; pack + dense 509: -19% |
| prefill board v23 = v21b + v22 | H200, paired vs v19o, 8 cases | turn 1 -23.9 / -20.9 us; turn 4 -4.9 / -40.9; first turn -25.7 / +1.4 / -209.9 / -409.6 us; board x1.0146 (+1.46%), canonical pass; below the 2-3% scored-run bar but kept as base |
| prefill board, cost | turn-4 full 3,393 us | FA3 1,542 us + linearize 42 us |
| serving (Worker 1) | H200, 16K chunk on 41K context | 1.816 vs 1.911 ms (0.950x), bit-equal; later turns N=2/3 0.947x / 0.941x |
| serving, priced | first-turn chunk ~510 ms | ~4 ms saved, ~+0.5% geomean, ~+0.6% total; ~45 MB staging, 4-6 KB patch |

## Tradeoffs and pitfalls

- The dense FA3 path is only ~5-6% faster than page-size-1 at these shapes; check the attention ceiling (MUFU at
  head dim 64) before expecting more.
- Gate by shape: full layers only, and only when the query length is large relative to the copied context. Short
  extends over long contexts lose 19%.
- The copy must happen after the new tokens are written to the cache, inside the same call.
- Size buffers from the page table's shape, not from data, so CUDA graphs capture them.
- For sliding layers, start the copied range at a multiple of FA3's key block (160 keys) or outputs stop being
  bit-equal to the paged run.
- The alternative of a larger page size (160 or 320) so TMA can work through pages gave 0.966x, but makes radix
  prefix matching 160-token granular; other split counts lost 1.5%.
- Staging memory: ~21.8 MB per full layer at 85K, ~45 MB total in serving.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Dao-AILab/flash-attention](<https://github.com/Dao-AILab/flash-attention>)
- [sgl-project/sgl-flash-attn](<https://github.com/sgl-project/sgl-attn>)

## Related techniques

- [MUFU ex2 throughput ceiling for head-dim-64 FP8 attention](<./mufu-ex2-bound-hd64-attention.md>)
- [Overriding FA3's split count through scheduler metadata for short extends over long prefixes](<./fa3-split-count-override.md>)
- [Hybrid dispatch: custom attention kernel only where it wins, FA3 elsewhere](<./hybrid-custom-attention-dispatch.md>)
- [Page-table rings with lookahead for page-size-1 paged KV](<./paged-kv-page-table-ring-lookahead.md>)
- [FP8 E4M3 KV cache with per-head, per-tensor or block scaling](<../kv-cache/fp8-e4m3-kv-cache.md>)
- [Prompt prefix reuse by longest common token-id prefix across sessions](<../kv-cache/longest-common-token-prefix-reuse.md>)
- [Single aliased scratch arena for prefill buffers](<../prefill-batching/prefill-aliased-scratch-arena.md>)
- [FP8 attention on Hopper via wgmma (QGMMA), not emulated FP8 mma.sync](<./fp8-wgmma-attention-sm90.md>)

<!-- END GENERATED REFERENCES -->
