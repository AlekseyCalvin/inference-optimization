---
id: paged-kv-16-token-blocks-refcounted
name: Paged KV in immutable 16-token pages with a device page table and refcounted shared blocks
category: kv-cache
secondary_categories:
  - attention-kernels
  - serving-system
summary: Keep full-attention K/V in a pool of 16-token pages addressed by per-sequence block tables
  that a custom paged decode kernel reads directly, with reference counts so prefix-cache entries
  and live sequences share pages; on a hybrid model only the full-attention layers (1 in 4) need it.
hardware:
  - H100 (sm_90a)
  - H200 (sm_90a)
  - B200 (sm_100a)
  - RTX 5090 (sm_120a)
  - MI325X (gfx942)
  - NVIDIA L4
  - RTX 4090
hardware_features:
  - device pointer / block tables
  - CUDA events for ordered page release
model_features:
  - "hybrid: 3 of 4 layers Gated DeltaNet with no KV"
  - GQA groups of 4 or 6
  - head dim 256
models:
  - Qwen3.5 0.8B-9B
  - Qwen3.8-27B
bottleneck: VRAM capacity
related:
  - hybrid-prefix-cache-periodic-state-anchors
  - prompt-boundary-checkpoints-exact-retry
  - protected-lru-prefix-cache-segment
  - fp8-e4m3-kv-cache
  - split-kv-flash-decoding
  - paged-kv-page-table-ring-lookahead
  - physical-address-sorted-kv-reads
  - fused-qk-norm-rope-kv-store
  - radix-tree-partial-prefix-eviction
projects:
  - project: pocket-engine
    status: default
    date: 2026-10-12
    result: "baseline design of the engine; enables the prefix cache (2,000-token shared prompt + 128
      questions on RTX 5090 9B: 166 -> 976 tok/s)"
  - project: switchyard
    status: default
    date: 2026-10-11
    result: "RTX 5090 warm microbench: ctx 128, 18 us paged vs 53 us dense (1 row) / 85 us (8 rows); ctx
      1024, 8 rows 119 vs 357 us; regression at 1 row ctx 1024, 109 vs 80 us"
lineage:
  origin: vLLM PagedAttention (Woosuk Kwon et al., SOSP 2023), adapted to the project's Rust engines;
    switchyard's design notes also cite SGLang's radix cache, llama.cpp's sequence memory API and
    vLLM's hybrid KV cache manager
  credit:
    - Woosuk Kwon et al. (vLLM)
    - the project team
    - Claude (pocket-engine)
    - Codex (switchyard)
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2309.06180
    - https://docs.vllm.ai/en/latest/design/paged_attention/
    - https://docs.vllm.ai/en/stable/design/hybrid_kv_cache_manager/
    - https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/mem_cache/radix_cache.py
---

## What it does

Instead of a dense `[seq, max_len, heads, dim]` K/V tensor per sequence (padded to the longest row and copied whenever
batches change), K/V live in a pool of fixed 16-token pages. Each sequence owns a block table listing its pages in
order, and the attention kernels read through that table. Pages are reference-counted, so a prefix cache entry and any
number of sequences that share its prefix point at the same physical pages. On Qwen3.5/3.8 hybrids only the
full-attention layers (one in four) have K/V at all; the Gated DeltaNet layers carry fixed-size recurrent state that is
managed separately.

## How it works

**pocket-engine.** The cache layout is `[block * 16 + offset][Hkv][256]` in bf16, or E4M3 with `--kv-fp8`. One fused
kernel (`attn_prep`) normalises Q and K, applies RoPE and writes each token's K/V into its slot; a slot index below zero
means "skip" (padding rows in a mixed batch). Decode reads K/V directly through the block tables, and a very long
context splits one request's keys across the whole GPU (split-KV). Prompt flash attention streams pages. Blocks are
refcounted between sequences and prefix-cache entries, so entries can be evicted at any time: an entry's blocks are
freed only when no sequence still references them, and admission LRU-evicts entries when it runs short of blocks. The
memory budget always leaves room for at least one full `--max-context` of KV beyond the recurrent-state slots (the tested revision), so a single long request can never be starved by cached entries or state slots.

**switchyard.** Each attention layer holds an ordered list of 16-token pages per sequence (`page_tokens: 16`). Full
pages are immutable and shared; appending tokens replaces only the partially filled tail page, copying at most 16
tokens, so existing full pages stay shared. Restoring a cohort or removing rows selects page handles rather than
padding or gathering whole histories. The CUDA decode kernel (`paged_decode.cu`, compiled to embedded PTX):

- one block per (sequence, query head), reading that row's true-length page table from a device pointer table, with
  GQA support;
- scores accumulate in F32 with a global softmax max and denominator, values accumulate in F32;
- BF16 exponentials are rounded before the value product while the denominator keeps the unrounded exponentials, to
  match the dense path's arithmetic contract;
- output is a BF16 attention tensor.

Fresh prompt prefill keeps the dense tensor op; multi-token cached suffixes and unsupported devices use a portable
page-wise op with a causal mask. Page release is event-ordered: freeing a page waits on a CUDA event recorded after the
last kernel that reads it.

## Why it fits the hardware and the model

The hybrid architecture changes the economics. With only a quarter of the layers holding K/V, the pool is small, and
the main reason to page is sharing: chat traffic resends the same system prompt and history, and refcounted pages let
every sequence reuse them without copies. For full attention, reusing a prefix "just means sharing its cached keys and
values" (pocket-engine design notes); the recurrent layers need snapshots instead.

Dense per-row K/V with left padding wastes memory and bandwidth on mixed-length batches and makes prefix sharing
impossible, which is what switchyard's original implementation had ("ordinary tensors, with padding and compaction for
mixed batches ... we also lack shared-prefix reuse", from the session that cited vLLM's doc).

## Results

| Project | Conditions | Result |
|---|---|---|
| switchyard | RTX 5090, warm kernel microbench, context 128 | paged 18 us vs dense 53 us (1 row), 85 us (8 rows) |
| switchyard | context 1024, 8 rows | paged 119 us vs dense 357 us |
| switchyard | context 1024, 1 row | paged 109 us vs dense 80 us (regression: too little parallelism for one long row) |
| pocket-engine | RTX 5090, Qwen3.5-9B, 2,000-token shared system prompt + 128 questions | 166 -> 976 tok/s, first token 0.67 -> 0.06 s (with the prefix cache built on these pages) |
| pocket-engine | H100 vs vLLM prefix cache | 9B 1,338 vs 1,040 tok/s, TTFT 0.059 vs 0.206 s; 27B 448 vs 359 tok/s |

## Tradeoffs and pitfalls

- **Release must be event-ordered.** Returning a page to the free list as soon as the host-side owner drops it lets the
  next allocation overwrite memory a still-running kernel reads. switchyard records a read-completion event and frees
  after it.
- **Single long sequences can get slower.** One block per (sequence, head) under-fills the GPU for one row at long
  context (109 vs 80 us at 1,024); a split-KV variant is the fix (pocket-engine splits long contexts across the GPU).
- **Match the dense path's rounding.** If the paged kernel rounds BF16 exponentials differently from the dense path,
  cached and uncached runs diverge. switchyard's F32 runs match token for token; its BF16 cached vs uncached sequences
  still differed (6/16, 15/16 and 2/16 matching positions for 0.8B, 2B, 4B), so BF16 equivalence was left unproven.
- **Budget the pool against state slots.** pocket-engine reserves at least one full context of KV beyond the recurrent
  state slots; without counting prefix-snapshot slots, a 70K context on 9B left too little memory for one context's KV
  (the tested revision).
- switchyard pages are individual Candle allocations, not a preallocated slab; allocation and table preparation still
  needed profiling for larger workloads.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Efficient Memory Management for Large Language Model Serving with PagedAttention](<https://arxiv.org/abs/2309.06180>)
- [Paged Attention - vLLM](<https://docs.vllm.ai/en/latest/design/paged_attention/>)
- [Hybrid KV Cache Manager - vLLM](<https://docs.vllm.ai/en/stable/design/hybrid_kv_cache_manager/>)
- [sgl-project/sglang](<https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/mem_cache/radix_cache.py>)

## Related techniques

- [Hybrid-model prefix cache with recurrent-state snapshots at periodic block boundaries](<./hybrid-prefix-cache-periodic-state-anchors.md>)
- [Prompt-boundary checkpoints (turn boundary, near-tail, root) with exact-retry logit reuse](<./prompt-boundary-checkpoints-exact-retry.md>)
- [Protected LRU segment for prefix-cache retention](<./protected-lru-prefix-cache-segment.md>)
- [FP8 E4M3 KV cache with per-head, per-tensor or block scaling](<./fp8-e4m3-kv-cache.md>)
- [Split-KV (flash-decoding) decode attention](<../attention-kernels/split-kv-flash-decoding.md>)
- [Page-table rings with lookahead for page-size-1 paged KV](<../attention-kernels/paged-kv-page-table-ring-lookahead.md>)
- [Physical-address-sorted KV reads and page sorting (rejected)](<./physical-address-sorted-kv-reads.md>)
- [Fused attention prep: Q/K norm + RoPE + FP8 + KV cache write](<../launch-fusion/fused-qk-norm-rope-kv-store.md>)
- [Partial tail eviction of long cached prefixes in the radix tree](<./radix-tree-partial-prefix-eviction.md>)

<!-- END GENERATED REFERENCES -->
