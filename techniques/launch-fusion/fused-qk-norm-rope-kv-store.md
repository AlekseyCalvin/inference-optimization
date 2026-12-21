---
id: fused-qk-norm-rope-kv-store
name: "Fused attention prep: Q/K norm + RoPE + FP8 + KV cache write"
category: launch-fusion
secondary_categories:
  - kv-cache
  - attention-kernels
  - model-specific
summary: One kernel normalizes the new K (and Q), applies RoPE, rounds or casts to FP8 and writes
  the paged or ring KV cache row, replacing separate norm, rope, cast and store launches.
hardware:
  - RTX 3090 (sm_86)
  - V100-SXM2-32GB (sm_70)
  - H100 (sm_90a)
  - H200 (sm_90a)
  - B200 (sm_100a)
  - RTX 5090 (sm_120a)
  - MI325X (gfx942)
hardware_features:
  - FP8 E4M3 conversion
  - block reductions in shared memory
  - CUDA graphs
model_features:
  - q_norm/k_norm per-head RMSNorm
  - partial rotary (64 of 256 dims on Qwen3.5)
  - interleaved multimodal RoPE
  - MQA 128-token sliding-window FP8 KV ring (DeepSeek V4.1)
  - gated-attention q_proj layout
  - FP8 E4M3 KV cache
models:
  - DeepSeek-V4.1-Flash-1017
  - Qwen3.5 0.8B-9B
  - Qwen3.8-27B
  - Muse Spark Open 816B-A42B NVFP4 (Muse Spark challenge model)
bottleneck: latency/launch
related:
  - fp8-e4m3-kv-cache
  - bf16-q-with-fp8-kv
  - fused-residual-add-rmsnorm
  - attention-output-gate-fused-epilogue
  - last-arriver-split-merge-ticket
  - split-kv-flash-decoding
  - decode-small-kernel-fusion-sweep
  - hyper-connection-fusion
  - warp-top-k-expert-router
  - native-vision-tower-mrope
  - producer-epilogue-activation-quant
  - multi-token-step-kv-window-ring-sizing
projects:
  - project: dsx
    status: default
    date: 2026-10-20
    result: "With two other fusions in the same commit: 80 fewer launches per token, decode 29.1/28.8 ->
      29.3/29.1 tok/s on 2x RTX 3090, KL unchanged (0.396779 decode path, 0.381643 prefill path)"
  - project: pocket-engine
    status: default
    date: 2026-10-12
    result: Part of the initial kernel set; not measured in isolation
  - project: volta
    status: default
    date: 2026-10-23
    result: Lab chain 22.9/20.9 -> 19.7/17.9 us at t=1 (3.0-3.2 us saved per layer); engine
      head-parallel 1 session 11.34 -> 11.05 ms/step; KL 0.1317; bit for bit
  - project: muse-serving
    status: default
    date: 2026-11-12
    result: -5.5 to -6.1 us per layer, bit-equal; deva-glue2 bundle (with exact router and JIT rmsnorm)
      -1.36 / -0.97 ms per cycle at 1 / 4 users
  - project: other:ScrashOff/okc-muse-kernels (studied by muse-kernel)
    status: experimental
    date: unknown
    result: "decode_layer at decode 1 sliding: v1 37 kernels 174 us (1.025x) -> v3 23 kernels 142 us
      (1.201x) -> v6 117 us (1.300x), v6 adding GEMV, split-KV attention and the fused KV store
      together"
lineage:
  origin: "The pattern is common in serving engines (vLLM's compile passes include qk_norm_rope,
    qk_norm_rope_kvcache and rope_kvcache fusions). Each of our implementations was written
    in-house: commit messages and session notes in dsx, pocket-engine, volta and the Muse serving
    lane cite no outside source for them."
  credit:
    - project contributors (dsx, pocket-engine, Volta Scout and Muse serving sessions)
    - vLLM project (compile fusion passes)
    - ScrashOff (OKC entrant whose decode_layer history the Muse kernel team read)
  confidence: medium
  source_urls:
    - https://docs.vllm.ai/en/latest/design/fusions/
---

## What it does

Before attention can run on a new token, its freshly projected Q and K heads need a per-head RMSNorm (models with
q_norm/k_norm), rotary position embedding, sometimes a precision cast (FP8 for the cache, fp16 for the attention
kernel), and the K and V rows must be written into the KV cache. Done naively that is three to five tiny kernels per
attention layer per step, each moving a few kilobytes. At batch 1 those launches cost far more than their bytes.

The technique collapses them into one kernel: read the qkv projection output once, normalize, rotate, round or
quantize, and store the K/V row straight into its cache slot (paged block, sliding-window ring, or E4M3 page), while
Q is emitted in whatever format the attention kernel wants. Five projects did this. The savings per layer are a few
microseconds, which only matters when the layer itself is short.

## How it works

The common shape: one CTA per (token, head) or a small number of CTAs per token. Each CTA loads one head's vector
(256 or 512 values) into registers, computes the sum of squares with a block reduction, scales by the norm weight,
applies RoPE to the rotary slice, then writes. K heads go to the cache slot given by a slot map or ring index, V heads
are copied (or quantized) to the V cache, Q heads go to the attention input buffer.

**pocket-engine `attn_prep`** (Qwen3.5/3.8, all its GPUs). The qkv row layout is
`[Hq x (q 256 | gate 256) | k (Hkv*256) | v (Hkv*256)]` because Qwen's gated attention interleaves the output gate
with q. Grid is `(tokens, Hq + 2*Hkv)`, 128 threads, each thread holding two values (i and i+128). Q and K heads get
RMSNorm (the zero-centred `1 + w` weight is folded at load), then rotary over dims 0..63 as pairs (d, d+32) with
bf16 cos/sin. Every intermediate is rounded to bf16 (`rbf`) at the same points the bf16 reference rounds, so the
output matches the reference bit for bit. For images, frequency d takes its position from one of three axes
(time, height, width) by `d % 3` below `3*sec_h` / `3*sec_w`, else time (interleaved M-RoPE); text tokens carry the
same position on all axes. V heads are copied. Slots below zero are skipped. In FP8 mode `store_e4m3` computes a
per-(token, head) scale `amax / 448` with a block max and writes E4M3 plus the scale.

**dsx** (DeepSeek V4.1, 2x RTX 3090 + CPU experts). V4.1 uses MQA with a 128-token sliding window plus top-512
compressed rows. The new KV row gets its head RMSNorm, RoPE, a "fake FP8" round (values rounded to E4M3 and stored in
the window ring's working precision) and the window-ring store in one launch. The same commit kept the router's
384 scores in registers for top-6 selection with warp ops and merged the hyper-connection reduce and finish
kernels, for 80 fewer launches per token.

**Volta** (DeepSeek V4.1 on V100). The head-parallel attention chain at t <= 8 was five serial graph nodes:
`vkv_store` (kv row rmsnorm, rope, FP8 round, bf16 into the window pool, 1 block x 1024 threads, 6.3 us),
`vq16_rope` (q 8 x 512 roped and converted to fp16, 2.7 us), `vattn2`, `vmerge2`, `vfp8_xh`. The fusion:

- `vac_pro`: blocks 0..t-1 do the kv row exactly as `vkv_store` did, the remaining blocks rope q and convert to fp16.
  The two independent nodes become one launch.
- `vattn2t`: the attention kernel plus a ticket tail. The last 8 blocks to finish each merge one head (vmerge2's
  math), round o to FP8 per 32 values with its fp16 copy for o_a (vfp8_xh's math), and zero their share of r.

Used for <= 8 tokens when the merge is vmerge2's (>= 10 splits). Counters reset themselves; the lab checked o again
after 300 more launches.

**Muse serving (SGLang, H200).** SGLang's QK-norm(+RoPE) kernel for the FA3 backend already held normalized and
rotated K and V in registers. The patch quantizes them to E4M3 at stock's rounding point and stores into `cache_loc`
directly, removing the separate store kernel.

## Why it fits the hardware and the model

The work is tiny (a few KB per token per layer) and entirely latency-bound: a dependent L2 round trip, two or three
block syncs, a store. On any GPU a separate launch adds 1-6 us of launch, ramp and tail, more than the work itself.
The fusion pays most where the layer is short: batch-1 decode, speculative verify at small widths, and models with
many attention layers. It pays least when the kernel boundary is already cheap (PDL chains) or when the dense
projections dominate the layer.

Model properties decide the kernel's shape. q_norm/k_norm (Qwen3.5, Muse Spark) give a per-head reduction that
naturally maps to one CTA per head. Partial rotary (25% of dims on Qwen3.5) means only some threads rotate.
DeepSeek V4.1's MQA means one K row per token, so a single block can do the whole kv row while others do q.

## Results

| project | hardware | change | measured |
|---|---|---|---|
| dsx | 2x RTX 3090 + i7-12700K | KV norm+rope+FP8+window store, plus router top-k in registers and merged hc kernels | 29.1/28.8 -> 29.3/29.1 tok/s decode (+1%), KL identical |
| volta | V100 | 5 attention nodes -> 2 (`vac_pro`, `vattn2t`) | lab t=1: 22.9/20.9 -> 19.7/17.9 us; t=2: 22.9/20.8 -> 19.8/18.0 us; engine HP 1 session 11.34 -> 11.05 ms/step (~7 us/layer) |
| muse-serving | H200, Muse Spark + DFlash2 | FP8 K/V store inside QK-norm | -5.5 to -6.1 us/layer, bit-equal |
| ScrashOff (external) | H200 | decode_layer fusion history | 37 kernels 174 us -> 23 kernels 142 us -> 117 us (KV store fused in the last step with other changes) |
| pocket-engine | H100/H200/B200/5090/MI325X | `attn_prep` | not measured in isolation |

The dsx win was small on purpose to note: the weight kernels already ran at 740-860 GB/s of the 3090's 936 GB/s, the
dense half took 14 ms against an ~8.5 ms floor, and inter-kernel gaps were only 1.2 ms per token. o_proj (4.8 ms) and
q_proj (3.4 ms) were the real cost. Further micro-fusions were estimated at 0.1-0.3 ms each.

The ScrashOff history also prices the SGLang glue that such fusions remove, per call on H200: cuBLASLt
`splitKreduce` 1.7-3.4 us; `muse_spark_norm_residual` 3.4-3.9 us twice per layer at decode 1 (7-9 us at verify 32);
routing 2.6 us; `moe_align` 2.6-3.6 us; `act_and_mul` 1.7-6 us; on verify, FA3 `prepare_varlen_num_blocks` 3.4-3.8 us
plus `combine` 3.7-4.3 us. The v6 step (117 us, 1.300x) combined GEMV, split-KV attention and the fused KV store, so
the KV store's own share is not separated.

Volta's lab result missed its own prediction. The budget predicted the fused chain at ~13 us against 34 us, and set a
kill line at 5 us saved. It saved 3.0-3.2 us in the lab because the prologue is still its own node, attention still
takes ~8 us, and the in-kernel merge tail costs about what `vmerge2` did as a node (per-SM L2 throughput on 20
partials per head). It was still adopted because the engine pays a larger per-node gap than the lab: ~7 us per layer
end to end.

## Tradeoffs and pitfalls

- **Match the reference's rounding points.** pocket-engine rounds to bf16 after every multiply where the bf16
  reference does. The Muse serving lane quantizes to E4M3 at stock's rounding point, which is why its store is
  bit-equal. The same lane's rule for its fused verify attention: Q and K must go FP32 -> BF16 -> (RoPE) -> BF16 ->
  E4M3 as stock does; rounding FP32 straight to E4M3 flipped 4.8% of Q bytes and moved the output 4-6%.
- **Do not fold rope into the attention kernel when attention is split.** Volta considered rotating q inside
  `vattn2`; each of the 20 split blocks would redo 256 sincos, while the prologue node does it once.
- **Ticket tails need co-residency.** Volta's last-block merge assumes all 20 attention blocks are resident at once,
  true at t = 1 but a deadlock risk if the grid grows.
- **Measure the floor first.** dsx's +1% shows that removing 80 launches is worth little when gaps total 1.2 ms of a
  ~34 ms token. Volta's lab shows that a fused node can cost as much as the nodes it replaced when the bottleneck is
  L2 latency, not launches.
- **Slot maps with negative entries.** pocket-engine skips K/V writes for slots < 0 (tokens that should not be
  cached); Q is still produced.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Fusion torch.compile passes - vLLM](<https://docs.vllm.ai/en/latest/design/fusions/>)

## Related techniques

- [FP8 E4M3 KV cache with per-head, per-tensor or block scaling](<../kv-cache/fp8-e4m3-kv-cache.md>)
- [Keep Q in BF16 with an FP8 KV cache instead of quantizing Q to FP8](<../attention-kernels/bf16-q-with-fp8-kv.md>)
- [Fused residual add + RMSNorm](<./fused-residual-add-rmsnorm.md>)
- [Gated attention: sigmoid(gate) * O fused into every attention kernel's epilogue](<../attention-kernels/attention-output-gate-fused-epilogue.md>)
- [Last-arriver split merge with a self-resetting ticket](<../attention-kernels/last-arriver-split-merge-ticket.md>)
- [Split-KV (flash-decoding) decode attention](<../attention-kernels/split-kv-flash-decoding.md>)
- [Profile-driven fusion of small decode glue kernels](<./decode-small-kernel-fusion-sweep.md>)
- [Hyper-connection (HC) mix and combine fusion](<../model-specific/hyper-connection-fusion.md>)
- [Single-warp top-k expert router](<../moe/warp-top-k-expert-router.md>)
- [Native vision tower with bit-exact preprocessing and 3-D M-RoPE positions](<../model-specific/native-vision-tower-mrope.md>)
- [Producer kernels emit the next GEMV's quantized activations](<./producer-epilogue-activation-quant.md>)
- [Window ring with spare rows and whole-group compressor state for multi-token steps](<../kv-cache/multi-token-step-kv-window-ring-sizing.md>)

<!-- END GENERATED REFERENCES -->
