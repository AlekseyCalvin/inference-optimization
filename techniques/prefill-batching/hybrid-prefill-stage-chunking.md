---
id: hybrid-prefill-stage-chunking
name: Hybrid prefill stage chunking with append-then-attend cached attention
category: prefill-batching
secondary_categories:
  - kv-cache
  - linear-attention-ssm
summary: Cap each long-prompt prefill stage independently (linear-attention, MoE, full-attention query, post and RoPE chunks), append full-attention prompt K/V to the paged cache first and run bottom-right-aligned causal attention from cached prefix plus prompt; this unblocked 128K prefill OOM, cut 32K peak tracked memory from 35.1 to 20.7 GiB and improved long-prompt prefill 5.7-8.9%.
hardware:
  - AMD Radeon Pro W7900 (gfx1100, 48 GB)
hardware_features:
  - paged KV cache with prompt append spans
  - varlen/block-diagonal causal GQA prefill attention
  - chunked linear-attention conv/GDN prefill
model_features:
  - 40-layer hybrid Qwen3.5 model with 30 linear-attention and 10 full-attention layers
  - PARO W4 MoE and shared expert prefill
  - long-context prompts up to 128K
models:
  - Qwen3.5-35B-A3B PARO
bottleneck: VRAM capacity
related:
  - large-prefill-chunk-size
  - prefill-aliased-scratch-arena
  - prefill-tail-balanced-chunk-split
  - compact-multirequest-prefill-slab
  - hybrid-prefix-cache-periodic-state-anchors
  - paged-kv-16-token-blocks-refcounted
projects:
  - project: hipengine
    status: default
    date: 2026-05-16
    result: "W7900 gfx1100 Qwen3.5-35B-A3B PARO chunked prefill (linear/MoE/post/RoPE 1024, full-attn query 4096): 128K unblocked from OOM to 1002.409 tok/s at 23.656 GiB; 32K 1731.976 -> 1886.344 tok/s (+8.9%), peak 35.100 -> 20.688 GiB; 4K 2370.229 -> 2504.959 tok/s (+5.7%), peak 20.415 -> 19.875 GiB"
lineage:
  origin: Implemented in hipEngine's native bulk prefill plan to mirror the parent engine's long-context chunk overrides; full-attention chunks use append-then-attend from the paged cache and bottom-right-aligned causal AOTriton attention.
  credit:
    - shisa-ai/hipEngine contributors
    - nano-vllm-amd parent engine design (chunk knobs)
  confidence: high
  source_urls:
    - https://github.com/shisa-ai/hipEngine
    - https://github.com/shisa-ai/hipEngine/blob/main/docs/reference/PREFILL.md
---

## What it does

Long prompts in a hybrid model do not fit one uniform chunk. Linear-attention GDN recurrence, MoE routing, full-attention query work and dtype/rotation post-processing have different scratch and compute shapes. Running the whole prompt through every stage reserves the worst-case intermediate for all stages at once, which caused a 128K OOM and a 35 GiB peak at 32K. The fix exposes separate chunk caps per stage and executes each stage in bounded chunks, committing per-request recurrent tails once per layer and appending prompt K/V to the paged cache before causal attention reads it.

## How it works

- **Per-stage chunk caps.** `PrefillConfig` exposes `linear_chunk_size`, `moe_chunk_size`, `full_attn_query_chunk_size`, `full_attn_post_chunk_size` and `full_attn_rope_chunk_size`. The measured long-context policy uses 1024 for linear/MoE/post/RoPE and 4096 for full-attention query chunks.
- **Chunked linear attention.** Conv and GDN recurrence run over contiguous prompt chunks; only the final chunk's tail state is committed as the request's recurrent state, so the chunk boundaries do not change model state.
- **Append-then-attend full attention.** For each full-attention query chunk, project Q/K/V, apply head norm/RoPE, append the chunk's K/V rows to the paged cache with prompt append spans, then run bottom-right-aligned causal attention over the cached prefix plus current prompt rows. The attention kernel consumes per-row context spans; it does not require one dense `[T, T]` score buffer.
- **Bounded MoE/post work.** Grouped/compact MoE and output post-processing run on bounded token chunks, so their scratch and intermediates are sized by the chunk cap rather than the whole prompt.
- **Aliased/scratch planning.** Scratch lifetime planning keeps only non-overlapping intermediates alive and sizes the workspace from the configured caps; long prompts no longer reserve an unchunked linear-attention scratch tensor.

## Why it fits the hardware and the model

On a 48 GB W7900, a 32K unchunked prefill peaked at 35.1 GiB tracked memory and 128K could not allocate. Chunking removes the quadratic dense score/scratch peak and bounds every stage's live set. Full-attention query chunks of 4096 keep enough rows to amortize weight reads while limiting attention scratch; 1024 chunks keep GDN/MoE intermediates small. The resulting long-context throughput matched or beat the parent engine on the measured 32K and 128K rows.

## Results

W7900 / gfx1100, Qwen3.5-35B-A3B PARO, BF16/FP16 activations, W4 PARO weights, AOTriton threshold 512 and one-step decode graph replay:

| Prompt / decode | Unchunked prefill | Chunked prefill | Change | Peak tracked memory |
| --- | ---: | ---: | ---: | --- |
| 512 / 128 | 2216.487 tok/s (no-op) | 2216.487 tok/s | no-op policy | 18.581 GiB |
| 4K / 128 | 2370.229 tok/s | 2504.959 tok/s | +5.7% | 20.415 -> 19.875 GiB |
| 32K / 128 | 1731.976 tok/s | 1886.344 tok/s | +8.9% | 35.100 -> 20.688 GiB |
| 128K / 128 | blocked: OOM | 1002.409 tok/s | unblocked | OOM -> 23.656 GiB |

Decode remained effectively unchanged in the same packet (4K 110.168 -> 110.117 tok/s; 32K 93.867 -> 93.923 tok/s; 128K 61.051 tok/s after unblocking). The 512/128 no-op row is kept so the comparison shows that chunking is not responsible for the short-context prefill gap.

## Tradeoffs and pitfalls

- **Chunk caps are workload and memory knobs, not universal constants.** Re-measure the crossover and peak memory for a different model, context length or GPU; smaller chunks reduce peak but can hurt throughput at short prompts.
- **Attention must be bottom-right aligned.** A query chunk at absolute position `p` attends to cached prefix positions plus earlier positions inside the chunk, using per-row context counts; left alignment or a fresh dense mask breaks continuation.
- **State commits once per request.** Linear-attention conv/GDN state must reflect the end of the complete prompt, not be reset or overwritten at intermediate chunk boundaries.
- **Graph capture waits.** Do not capture a prefill graph before native chunked kernels are correct; graph keys should use a small set of chosen prompt buckets rather than one graph per exact length.
- **Memory and throughput both matter.** Report tracked peak and OOM status alongside tok/s; the 32K row improved both, while a throughput-only report would hide the capacity fix.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine>), [Citation 2](<https://github.com/shisa-ai/hipEngine/blob/main/docs/reference/PREFILL.md>)

## Related techniques

- [Larger prefill chunks to amortize per-chunk costs](<./large-prefill-chunk-size.md>)
- [Single aliased scratch arena for prefill buffers](<./prefill-aliased-scratch-arena.md>)
- [Tail-balanced prefill chunk plan (equal chunks, runt rule, knee clause)](<./prefill-tail-balanced-chunk-split.md>)
- [Compact multi-request prefill slab with bucketed block tables](<./compact-multirequest-prefill-slab.md>)
- [Hybrid-model prefix cache with recurrent-state snapshots at periodic block boundaries](<../kv-cache/hybrid-prefix-cache-periodic-state-anchors.md>)
- [Paged KV in immutable 16-token pages with a device page table and refcounted shared blocks](<../kv-cache/paged-kv-16-token-blocks-refcounted.md>)

<!-- END GENERATED REFERENCES -->
