---
id: fp8-e4m3-kv-cache
name: FP8 E4M3 KV cache with per-head, per-tensor or block scaling
category: kv-cache
secondary_categories:
  - attention-kernels
  - numerics
summary: "Store keys and values in FP8 instead of BF16 to roughly halve the cache payload. The scale
  granularity determines what metadata the kernel reads and which values share a quantization
  range."
hardware:
  - AMD Radeon 8060S / Strix Halo (gfx1151)
  - RTX 5090 (sm_120a)
  - H100 (sm_90a)
  - H200 (sm_90a)
  - B200 (sm_100a)
  - RTX 3090 (sm_86, 250 W cap)
hardware_features:
  - FP8 E4M3 storage with in-kernel conversion to bf16
  - paged decode attention with 8-byte lane loads
model_features:
  - Multi-query attention with a shared KV head (NemoChonk)
  - head dim 256
  - only 1 in 4 layers has KV (Qwen3.5 / Qwen3.8 hybrids)
  - GQA
models:
  - NemoChonk-Nano-95B-A7B-Preview
  - Qwen3.5 0.8B-9B
  - Qwen3.8-27B
  - Qwen3.8-27B W4A16 AutoRound
bottleneck: VRAM capacity
related:
  - fp8-mqa-wmma-paged-prefill
  - int8-per-token-head-kv-cache
  - bf16-q-with-fp8-kv
  - fused-qk-norm-rope-kv-store
  - paged-kv-16-token-blocks-refcounted
  - fp8-wgmma-attention-sm90
  - paged-int8-kv-attention-vllm-plugin
  - kvarn-variance-normalized-kv
projects:
  - project: pocket-engine
    status: opt-in
    date: 2026-10-12
    result: "RTX 5090: 1.97x tokens (Qwen3.5-9B 3,818 -> 7,522 blocks); 27B Q4_K_M fits 32,768 context;
      9B 281/288 vs 284/288 top-1 picks on 3,300-token prompts"
  - project: other:hyperqwen
    status: default
    date: 2026-10-18
    result: "RTX 3090 vs int8 + Triton: decode 48.2 -> 54.0 tok/s at ~66K and 37.9 -> 48.2 at ~100K,
      cold TTFT 132.3 -> 75.5 s, GSM8K 0.955 vs 0.950"
  - project: hipengine
    status: default
    date: 2026-12-17
    result: "gfx1151 NemoChonk real checkpoint: E4M3FN indexer Q/K with per-row UE8M0 scales and FP8
      KV with one UE8M0 scale per 128-wide block halved trunk KV bytes; 24-token greedy AR/MTP IDs
      and text identical to BF16, median AR 1.341 vs 1.338 s and MTP 1.008 vs 1.005 s; 2560-token
      sparse-context outputs identical, prefill 10.97 vs 10.92 s, AR 11.38 vs 11.35 s, MTP 11.46 vs
      11.42 s; teacher-forced NLL within noise and every scored row same top-1"
lineage:
  origin: FP8 KV caches are standard in vLLM, SGLang and TensorRT-LLM. pocket-engine's per-(token,
    head) amax/448 scaling and scale folding were chosen in its own sessions. HyperQwen's sm_86
    FlashAttention-2 fp8-KV kernels come from Anton Prokopyev's fa2-fp8kv-sm86 plugin, carried as a
    source port in syv-ai/HyperQwen. hipEngine follows NemoChonk’s block-scaled KV format.
  credit:
    - shisa-ai/hipEngine contributors
    - project contributors (pocket-engine sessions)
    - syv-ai / mhenrichsen and HyperQwen contributors
    - AntonProkopyev (fa2-fp8kv-sm86)
    - vLLM project
  confidence: high
  source_urls:
    - https://github.com/AntonProkopyev/fa2-fp8kv-sm86
    - https://github.com/syv-ai/HyperQwen
    - https://github.com/syv-ai/HyperQwen/issues/153
    - https://github.com/shisa-ai/hipEngine/blob/main/docs/model-cards/MODEL-NEMOCHONK.md
    - https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kernels/hip_gfx1151/nemochonk.hip
---

## What it does

A bf16 KV cache costs 2 bytes per element. FP8 E4M3 costs 1 byte plus a scale. For long contexts and many
concurrent requests, KV memory decides how many tokens fit, so halving it roughly doubles context or batch at
the same VRAM. The attention kernels read FP8 and convert in registers or shared memory; nothing materializes a
dequantized copy of the cache.

The three implementations differ in how many values share a scale. pocket-engine’s `--kv-fp8`
uses one scale per token and KV head. HyperQwen uses vLLM’s per-tensor scales and custom
FlashAttention-2 kernels on sm_86. hipEngine uses a scale for each block of 128 values in
NemoChonk’s shared KV head.

## How it works

**pocket-engine.** The kernel that applies rotary embedding (`attn_prep`) also quantizes. For each
token and KV head it takes the 256 K values, computes `scale = amax / 448` (448 is E4M3's largest finite value), and
writes 256 E4M3 bytes plus a 4-byte f32 scale: 260 bytes instead of 512 in bf16. V gets the same treatment.

Paged decode attention reads 8 bytes per lane. Instead of dequantizing K, it computes the dot product on raw E4M3
values converted to float and multiplies the single key scale into the result:
`score = k_scale * sum(q_i * e4m3_to_f32(k_i))`. The value scale is folded into the softmax weight:
`acc += (p * v_scale) * e4m3_to_f32(v)`. Prompt (flash) attention converts E4M3 tiles to bf16 while loading them,
synchronously, since there is no cp.async path from FP8 global memory into a bf16 shared tile.

**hipEngine NemoChonk (`gfx1151`).** The checkpoint's declared FP8 contract uses E4M3FN indexer
Q/K with per-row UE8M0 scales and an FP8 KV cache with one UE8M0 scale per 128-wide block
(amax floors default to `1e-10` for indexer Q/K and `0.0` for KV). Indexer K append fuses
LayerNorm, quantization and cache write for widths up to 256; the FP8 flash attention path stages
dequantized BF16 K/V once per 8-head block and uses branchless power-of-two scale application.
The selector is `HIPENGINE_NEMOCHONK_FP8=auto|off|indexer|kv|both`, with explicit constructor
arguments overriding it. At 2560 tokens the FP8 cache halved trunk KV bytes with identical
greedy outputs and acceptance statistics; for the prefill kernel, see
[fp8-mqa-wmma-paged-prefill](<../attention-kernels/fp8-mqa-wmma-paged-prefill.md>).

**HyperQwen (`fa2/`, `FA2_FP8KV=1`).** vLLM's `--kv-cache-dtype fp8` stores K/V with per-tensor scales. On sm_89+
vLLM reads it with FlashInfer or Triton; on sm_86 FlashInfer is the only fp8 backend and forces piecewise CUDA graphs
when speculating, and Triton has no fp8 conversion. The `fa2/` plugin is FlashAttention-2 with four modified
headers and two new entry points (`fp8_attn.cu`, `prefill.cu`): Q stays bf16, the fp8 KV becomes bf16 in shared
memory, head dims 128 and 256, with split-KV and GQA packing for decode and verify. HyperQwen checks it in CI against
the flash-attention commit vLLM pins.

## Why it fits the hardware and the model

The Qwen3.5/3.8 hybrids keep KV in only 1 of every 4 layers (the rest are Gated DeltaNet), with head dim 256, so
KV is already smaller than a dense model's but still sets the context limit on a 24-32 GB card. FP8 storage costs
nothing on GPUs that convert E4M3 in hardware (sm_89+) and only a few ALU ops per element on sm_86, where the
plugin converts in software. Decode attention at long context is bandwidth-bound on the KV reads, so fewer bytes
read is also a speed gain at long context, as HyperQwen measured. At short context pocket-engine saw no change in
throughput.

## Results

| Project | Conditions | Result |
|---|---|---|
| pocket-engine | RTX 5090, Qwen3.5-9B, cache blocks at the same memory | 3,818 -> 7,522 blocks (1.97x tokens) |
| pocket-engine | RTX 5090, Qwen3.8-27B Q4_K_M | fits a 32,768-token context; bf16 cache cannot |
| pocket-engine | 9B, prompts of ~3,300 tokens vs Transformers | top-1 agreement 281/288 (bf16 cache 284/288); median / p95 log-prob diff 0.0007 / 0.076 (bf16 0.0005 / 0.036) |
| pocket-engine | 2B, same | 285/288 either way; median / p95 0.0024 / 0.071 (bf16 0.0012 / 0.042) |
| HyperQwen | RTX 3090 bare metal, 250 W, vLLM 0.31.0, SPEC=dflash2 CTX=long, 2026-10-18 T4 battery ([#153](<https://github.com/syv-ai/HyperQwen/issues/153>)), fp8+FA2 vs int8+Triton | decode 54.0 vs 48.2 tok/s at ~66K, 48.2 vs 37.9 at ~100K (+27%); cold TTFT 75.5 vs 132.3 s and 54.7 vs 130.5 s; pool 140,902 vs 136,429 tokens (+3.3%); GSM8K 0.950 vs 0.955 (n=200); perplexity +0.04%; 0/128 residues broken; 20-minute soak clean |
| hipEngine | gfx1151 NemoChonk real checkpoint, 2560-token sparse context, FP8 indexer+KV vs BF16 | identical 8-token greedy AR/MTP IDs and acceptance stats; prefill 10.97 vs 10.92 s, AR 11.38 vs 11.35 s, MTP 11.46 vs 11.42 s; trunk KV bytes halved; 24-token AR/MTP identical to BF16 |

HyperQwen later made int8 KV read by the pth-flash-attn kernel (`PTH_FA=1`) the sm_86 default where it applies,
so the fp8 + FA2 arm is now the fallback default (see [int8-per-token-head-kv-cache](<./int8-per-token-head-kv-cache.md>)).

## Tradeoffs and pitfalls

- Rounding K/V magnifies batch-shape differences. pocket-engine's batching test compares scores rather than exact
  tokens for this reason.
- pocket-engine's FP8 flash path converts synchronously (no async copy) and does not use FP8 tensor-core math; its
  literature advisor flagged FP8 tensor-core attention (SageAttention2 style) as the follow-up.
- HyperQwen's plugin targets sm_86 only. It runs on sm_89 when opted in (unmeasured) and fails at boot on sm_120.
  It supports only the LBNHC KV layout, so with a KV offload tier or connector (which want LBHNC/BLHNC) the
  launcher falls back to int8 + Triton, and an explicit `FA2_FP8KV=1` with offload is refused.
- HyperQwen's maintainer declined the prebuilt plugin binary and asked for a source port checked in CI, the same
  rule as its `patches/`. Carrying a prebuilt kernel wheel ties you to a binary you cannot rebuild against a new vLLM pin.
- The two engines chose different scale granularity: HyperQwen keeps vLLM's per-tensor fp8 scale, pocket-engine
  stores an amax/448 scale per (token, head), which costs 4 bytes per 256 elements. Neither project measured the
  two granularities against each other.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [AntonProkopyev/fa2-fp8kv-sm86](<https://github.com/AntonProkopyev/fa2-fp8kv-sm86>)
- [syv-ai/HyperQwen](<https://github.com/syv-ai/HyperQwen>)
- [Investigation: DFlash2 can now take FP8 KV on sm86 — a prebuilt FA2 plugin proves it on the same silicon (and our own W4A16 drafter); adopt, port, or wait for upstream?](<https://github.com/syv-ai/HyperQwen/issues/153>)
- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine/blob/main/docs/model-cards/MODEL-NEMOCHONK.md>), [Citation 2](<https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kernels/hip_gfx1151/nemochonk.hip>)

## Related techniques

- [Paged FP8 MQA prefill with four WMMA waves per query and shared dense tiles](<../attention-kernels/fp8-mqa-wmma-paged-prefill.md>)
- [INT8 KV cache with one scale per (position, head), chosen over NVFP4 by teacher KL](<./int8-per-token-head-kv-cache.md>)
- [Keep Q in BF16 with an FP8 KV cache instead of quantizing Q to FP8](<../attention-kernels/bf16-q-with-fp8-kv.md>)
- [Fused attention prep: Q/K norm + RoPE + FP8 + KV cache write](<../launch-fusion/fused-qk-norm-rope-kv-store.md>)
- [Paged KV in immutable 16-token pages with a device page table and refcounted shared blocks](<./paged-kv-16-token-blocks-refcounted.md>)
- [FP8 attention on Hopper via wgmma (QGMMA), not emulated FP8 mma.sync](<../attention-kernels/fp8-wgmma-attention-sm90.md>)
- [Paged INT8 per-token-head KV attention read directly as a vLLM custom backend](<../attention-kernels/paged-int8-kv-attention-vllm-plugin.md>)
- [KVarN KV cache: Hadamard rotation + iterative variance normalization, 4-bit keys / 2-bit values](<./kvarn-variance-normalized-kv.md>)

<!-- END GENERATED REFERENCES -->
