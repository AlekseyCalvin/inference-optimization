---
id: kvarn-variance-normalized-kv
name: "KVarN KV cache: Hadamard rotation + iterative variance normalization, 4-bit keys / 2-bit values"
category: kv-cache
secondary_categories:
  - numerics
  - attention-kernels
summary: "HyperQwen's port of Huawei CSL's KVarN vLLM backend: each 128-token tile of K/V is
  Hadamard-rotated and iteratively (Sinkhorn-style) variance-normalized over channels and tokens,
  then stored as 4-bit keys and 2-bit values with per-channel and per-row scales, about 840 B per
  token per layer against 2,048 for fp8, so Qwen3.8-27B's full 262K context fits on one 24 GB RTX
  3090 at +0.16% perplexity."
hardware:
  - RTX 3090 (sm_86, 250 W cap)
  - RTX 4090 (WSL2, port check)
hardware_features:
  - Triton fused decode / split-K / verify kernels with in-register dequantization
model_features:
  - 16 full-attention layers x 4 KV heads x head_dim 256 in a Gated DeltaNet hybrid
  - MTP drafter layer
  - DFlash2 drafter
models:
  - Qwen3.8-27B W4A16 AutoRound
  - Qwen3.8-27B-TWIN-TURBO-709 (AWQ)
bottleneck: VRAM capacity
related:
  - hadamard-lloyd-max-3bit-kv-codec
  - hadamard-q4-and-k8v4-kv-formats
  - fp8-e4m3-kv-cache
  - int8-per-token-head-kv-cache
  - hybrid-kv-group-sizing-vllm
  - slots-vs-context-capacity-trade
  - hybrid-prefix-cache-periodic-state-anchors
projects:
  - project: other:hyperqwen
    status: opt-in
    date: 2026-08-18
    result: "Batch mode: pool 302-344K tokens at 64 slots, 420K at 4 slots (fp8 ~205-225K); PPL 8.223 ->
      8.236 (+0.16%); needles correct 4K-240K; 100K single stream 27 -> 33 ms/token. Single-user
      MTP-3 at 112K: 68.1 -> 32.0 tok/s"
lineage:
  origin: "KVarN by Huawei CSL (Apache-2.0), shipped as a native attention backend in a fork of vLLM
    0.23.0, with the paper 'KVarN: Variance-Normalized KV-Cache Quantization Mitigates Error
    Accumulation in Reasoning Tasks'. HyperQwen (syv-ai) ported its dense backend to its pinned
    vLLM."
  credit:
    - Huawei CSL (KVarN)
    - syv-ai / mhenrichsen and HyperQwen contributors
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2606.03458
    - https://github.com/huawei-csl/KVarN
    - https://github.com/syv-ai/HyperQwen
    - https://github.com/syv-ai/HyperQwen/issues/11
---

## What it does

Qwen3.8-27B has 16 full-attention layers with 4 KV heads of 256 dims. An fp8 KV cache costs
`16 x 4 x 256 x 2 (K,V) x 1 B = 2 KB` per token, so on one RTX 3090 next to 4-bit weights the pool holds about 200K
tokens: HyperQwen ships 150K as the max and ~195K is the ceiling, short of the model's 262,144. KVarN compresses
KV to about 840 B per token per layer by storing keys at 4 bits and values at 2 bits, after transforms that make
such low bit widths survivable. With it the full 262K context fits, with room for 1.6 such requests.

## How it works

KVarN works on tiles of 128 tokens per KV head (`kvarn_k4v2_g128`):

1. **Hadamard rotation along the channel dimension**, which spreads outlier channels across all 256 dims (the same
   incoherence trick as QuaRot / QuIP#).
2. **Iterative variance normalization** over both the channel and the token axis of the tile, a Sinkhorn-style
   alternation that produces per-channel and per-row (per-token) scales. Prior methods scale only one axis; doing
   both flattens the tile so a uniform low-bit grid fits it.
3. **Quantize** keys to 4 bits and values to 2 bits with those scales.
4. **Decode** in fused Triton kernels (`_kvarn_fused_decode_kernel`, split-K `_kvarn_fused_decode_stage1`, and
   `_kvarn_fused_verify_stage1` for speculative verify) that dequantize codes, per-channel and per-row scales in
   registers and accumulate dots in fp32.

Blocks are flushed to the packed format after the fact; the port's notes speak of prefill flushes and of a late
flush of a finished request's last block, which is where the worst bug came from (below).

**Port details (HyperQwen).**

- The packed slot size goes to vLLM through `FullAttentionSpec(state_content_bytes=...)` with a new
  `KVQuantMode.KVARN`; without it the engine dies at KV-cache init.
- KVarN padded per-token slots to a power of two (for Gemma-4's mixed head dims). The port turns that off
  (`KVARN_POW2_SLOT=1` restores it): with head_dim 256 that is 840 B per token per layer instead of 1,024.
- Hybrid alignment makes the attention block 2,048 tokens, because the page must match the 1.63 MB Gated DeltaNet
  page. vLLM splits it into 128-token kernel tiles, so KVarN's invariant `tile == kernel block` still holds.
- Pools are materialized during `profile_run` so vLLM's memory profiler charges them.
- `KVARN_FP16_DEQUANT=1` (default off) runs the three fused kernels' dequant math in fp16 with fp32 accumulation,
  halving working-tile registers to lift long-context split-K decode. With it on, autotune is limited to BLOCK_N
  16/32, num_warps 4, no maxnreg, because heavily spilling configs (72+ registers) were 2.5-24x slower and the
  warmup-shape autotune could pick one.
- Not ported: the MLA path, `TQSlidingWindowSpec`, the Gemma-4 config hunk.

## Why it fits the hardware and the model

A hybrid with only 16 KV layers is the case where a few hundred bytes per token per layer turns into the whole
context window. Decode at 100K+ is dominated by KV reads, so fewer bytes partly pays for the dequantization work; on
sm_86 with Triton kernels it does not fully pay, and KVarN decodes slower than fp8 on FlashInfer/FlashAttention. Use
it when context length is the requirement, not when speed at moderate context is.

## Results

Batch mode (no speculation), RTX 3090, measured on vLLM 0.28.0 (later ports 0.29-0.33 match the pool geometry):

| | fp8 KV (default) | KVarN k4v2 |
|---|---|---|
| KV pool | ~205-225K tokens (150K max, ~195K ceiling) | 302-344K with 64 slots, 420K with 4 slots |
| needle-in-a-haystack, greedy | not run | correct at 4K / 16K / 30K / 100K / 240K, both depths |
| perplexity (en/da/code, 33K tokens) | 8.223 | 8.236 (+0.16%) |
| prefill 1K / 16K / 100K | 1,812 / 1,595 / 997 tok/s | 1,741 / 1,569 / 1,050 (within 5%) |
| single stream at 100K | TTFT 99 s, 27 ms/token | TTFT 94 s, 33 ms/token (1.22x) |
| 4 x 60K-token requests, 1,024 out | only 3 fit: 256 s total, ITL 33 ms | all 4 resident: 242 s total, ITL 49 ms |
| 64 concurrent short (128 in / 512 out) | 876 tok/s | 692 tok/s (38 resident) |

Single-user mode (MTP-3, one request, 112,648-token prompts, `PREFIX_CACHE=1`, summarize + answer-a-question,
streamed so prefill is excluded), the only variable `--kv-cache-dtype`, reported in HyperQwen issue [#11](<https://github.com/syv-ai/HyperQwen/issues/11>):

| | fp8 (`CTX=long`) | KVarN (`CTX=huge`) |
|---|---|---|
| KV pool | 174,489 tokens | 292,035 |
| decode, both tasks | 68.1 tok/s (14.7 ms/token) | 32.0 tok/s (31.3 ms/token, 2.13x) |
| accepted tokens per step | 2.56 | 2.38 (-7%) |
| cold TTFT | 152.2 s | 146.7 s |

For comparison, vLLM's built-in `int4_per_token_head` (Triton backend, rotation + asymmetric zero points) also fits
262K (355K pool), passes the 240K needle at PPL +0.3%, keeps short-request throughput (835 tok/s), but takes 2.3x
the prefill time and 1.5x the decode time at 100K because vLLM's Triton attention is slow on this card at long
context. HyperQwen's reading: KVarN is faster at long context, int4_per_token_head on many short requests.

## Tradeoffs and pitfalls

- **Late flush into a recycled page (#208).** Without `kvarn-recycled-pages`, a finished request's last block (or an
  evicted retired sink) could be flushed to int4 into a page another KV-cache group had already taken as a request's
  Mamba/GDN state. That reads back as NaN and the request prints `!` (token 0) forever. The fix hands KVarN each
  step's block ids (`note_scheduled_blocks`) and has it drop, never flush, anything it holds for a page another group
  has taken. Any lazily-flushed cache format in a hybrid model needs this ownership check.
- **The speculative tax is large.** 1.22x slower per token in batch mode became 2.13x in single-user MTP mode, partly
  from 7% lower acceptance. Measure in the mode you serve.
- **Short requests lose.** 2,048-token blocks (forced by GDN page alignment) make each short request cost as much as
  an fp8 800-token block, and prefill flushes cost time: 876 -> 692 tok/s at 64 concurrent short requests.
- `KVARN_SHARED_VERIFY=1` (shared-dequant verify kernel) stays off: serving with it corrupts the MTP drafter's
  proposals by a mechanism not yet isolated.
- The MTP draft layer must have one owner in the builder registry, or two builders flush it.
- NaN guards were needed in the online-softmax kernels for fully masked chunks and all-empty split-K rows, and
  verify-plan padding must be zeroed for CUDA-graph replays.
- On version bumps the backend's assumptions move (e.g. vLLM 0.29 stopped asking backends for KV shape; 0.30 needed
  the DFlash2 drafter's padded sliding-window block to stay a divisor of the primary block, 128 against 2,176, or
  boot was refused by `prefix_match_unit`).

<!-- BEGIN GENERATED REFERENCES -->

## References

- [KVarN: Variance-Normalized KV-Cache Quantization Mitigates Error Accumulation in Reasoning Tasks](<https://arxiv.org/abs/2606.03458>)
- [huawei-csl/KVarN](<https://github.com/huawei-csl/KVarN>)
- [syv-ai/HyperQwen](<https://github.com/syv-ai/HyperQwen>)
- [Long-context decode (100k-130k): measured fp8 ~1.7x faster than documented, and KVarN/fp8 gap ~1.9x vs documented 1.2x - please investigate](<https://github.com/syv-ai/HyperQwen/issues/11>)

## Related techniques

- [3-bit KV codec: signed Hadamard rotation + Lloyd-Max centroids with BF16 recent-token ring](<./hadamard-lloyd-max-3bit-kv-codec.md>)
- [Hadamard-rotated 4-bit KV (q4_0) and asymmetric K8V4 (8-bit keys, rotated 4-bit values)](<./hadamard-q4-and-k8v4-kv-formats.md>)
- [FP8 E4M3 KV cache with per-head, per-tensor or block scaling](<./fp8-e4m3-kv-cache.md>)
- [INT8 KV cache with one scale per (position, head), chosen over NVFP4 by teacher KL](<./int8-per-token-head-kv-cache.md>)
- [Hybrid-model KV group sizing that does not pad target layers to the drafter's bucket](<./hybrid-kv-group-sizing-vllm.md>)
- [Slots x context share spare GPU memory, validated by long-context retrieval](<./slots-vs-context-capacity-trade.md>)
- [Hybrid-model prefix cache with recurrent-state snapshots at periodic block boundaries](<./hybrid-prefix-cache-periodic-state-anchors.md>)

<!-- END GENERATED REFERENCES -->
