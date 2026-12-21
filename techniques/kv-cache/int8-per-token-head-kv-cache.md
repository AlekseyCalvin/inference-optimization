---
id: int8-per-token-head-kv-cache
name: INT8 KV cache with one scale per (position, head), chosen over NVFP4 by teacher KL
category: kv-cache
secondary_categories:
  - attention-kernels
  - numerics
summary: Store K and V as symmetric int8 with one scale per token and KV head (absmax/127),
  selectable beside FP16 and NVFP4; qfnx made it the default after teacher-KL showed NVFP4 KV adds
  measurable error, the q4x/q38x engines default to it, and HyperQwen reads vLLM's
  int8_per_token_head cache with the pth-flash-attn kernel so speculative decode keeps full CUDA
  graphs on sm_86.
hardware:
  - RTX 3090 (sm_86)
  - 2x RTX 3090
  - 2x RTX 3080 20 GB (sm_86)
hardware_features:
  - coalesced 256-byte warp loads (uint2) of int8 rows
  - CUDA graphs (full, not piecewise)
model_features:
  - hybrid models with few KV layers (12 of 48 QSA layers in Qwen3.8-Flash-Next; 10 QSA layers in
    Qwen4-35B-A3B; 16 GQA layers in Qwen3.8-27B)
  - 2 or 4 KV heads x head_dim 256
  - sparse attention indexer
  - MTP drafter layer
models:
  - Qwen4-35B-A3B
  - Qwen3.8-Flash-Next
  - Qwen3.8-27B
  - Qwen3.8-27B-TWIN-TURBO-709 (AWQ)
bottleneck: VRAM capacity
related:
  - nvfp4-qat-matched-kv-cache
  - paged-int8-kv-attention-vllm-plugin
  - fp8-e4m3-kv-cache
  - int8-gqa-decode-attention
  - teacher-logit-kl-quality-gate
  - elastic-kv-shared-with-expert-cache
  - split-kv-multi-query-verify-attention
  - hybrid-kv-group-sizing-vllm
  - qwen-sparse-attention-qsa
  - cuda-graphs-per-verify-width
projects:
  - project: q4x
    status: default
    date: 2026-12-11
    result: "On Qwen4 v1, switching NVFP4 KV to INT8 lowered six-sequence teacher KL from 0.15757 to 0.12892. A 4K MTP run rose from 439.3 to 455.8 tokens/s."
  - project: qfnx
    status: default
    date: 2026-12-08
    result: "49 held-out sequences, 21,115 tokens: q8 KV KL@top-64 0.007826 (top-1 98.59%, MTP-1 89.16%)
      vs nvfp4 KV 0.01209 (98.37%, 88.9%)"
  - project: q4x
    status: default
    date: 2026-12-03
    result: "Live default; whole-config eval with kv=int8: Prose+Long KL 0.02049 (not a KV-only
      comparison)"
  - project: q38x
    status: default
    date: 2026-12-07
    result: unmeasured
  - project: other:hyperqwen
    status: default
    date: 2026-10-20
    result: "RTX 3090 vs fp8 on FlashInfer: decode 75.6 -> 84.8 tok/s at ~66K (+12.2%), 68.9 -> 78.5 at
      ~100K (+14.0%); 2x RTX 3080 TP=2 at 128K 46.5 -> 110.4 tok/s"
lineage:
  origin: Per-token, per-head int8 KV is a standard format (vLLM ships int8_per_token_head). The
    q4x/qfnx/q38x implementations and the NVFP4-vs-INT8 teacher-KL comparison are original to the
    project's engines; HyperQwen's kernel is noon-at-cgn's pth-flash-attn.
  credit:
    - the project team + q4x / qfnx / q38x agents
    - noon-at-cgn (pth-flash-attn)
    - syv-ai / mhenrichsen and HyperQwen contributors
    - vLLM project
  confidence: high
  source_urls:
    - https://github.com/noon-at-cgn/pth-flash-attn
    - https://github.com/noon-at-cgn/pth-flash-attn/blob/v0.1.0/docs/benchmarks.md
    - https://github.com/syv-ai/HyperQwen/pull/325
    - https://github.com/syv-ai/HyperQwen/pull/345
---

## What it does

INT8 KV halves FP16/BF16 KV memory with very little error, because each head vector gets its own scale: one outlier
token or head cannot ruin the precision of others. the project's Qwen engines (q4x for Qwen4-35B-A3B, qfnx for
Qwen3.8-Flash-Next, q38x for Qwen3.8-27B) all offer the KV cache as FP16, INT8 or NVFP4 and run INT8 by default.
qfnx chose INT8 over the smaller NVFP4 after a teacher-KL comparison. HyperQwen (the vLLM patch series the project team runs)
uses vLLM's equivalent `int8_per_token_head` cache and gets its speed from reading it with a dedicated CUDA kernel.

## How it works

**Write.** At KV append, for each position and KV head, take the 256-element K (and V) vector, compute
`scale = absmax / 127`, store `round(x / scale)` as int8 and the scale beside it. In q4x the layout is `int8_t
[max_ctx, 2, 256]` for K and for V, with `__half` scales `[max_ctx, 2]` (2 KV heads); qfnx documents its Q8 mode as
"INT8 K/V with one f16 scale per head row (512 + 8 B/token/layer)". vLLM's `int8_per_token_head` stores an fp32
scale inline per head, making the head stride 260 B.

**Read.** q4x's QSA attention kernels take a `kv_mode` (0 FP16, 1 INT8, 2 NVFP4). For INT8 a warp loads a 256-byte
row with coalesced `uint2` loads plus the FP16 scale and stores it to shared memory as a 16-token tile
(`qsa_load_kv_tile16`), then dequantizes while computing scores. The same kernels serve decode, verify and prefill
tiles.

**HyperQwen `PTH_FA=1`.** pth-flash-attn is a CUDA attention kernel that consumes vLLM's int8 bytes and inline
scales directly, registered through vLLM's plugin slot as backend `CUSTOM` (no vLLM file changes). The launch sets
`--attention-backend CUSTOM --kv-cache-dtype int8_per_token_head` and also `"attention_backend":"CUSTOM"` inside
`--speculative-config`, because the MTP drafter takes its backend from there, not from `--attention-backend`. The
backend declares uniform-batch graphs, so decode and verify are captured as full CUDA graphs.

## Why it fits the hardware and the model

These hybrids keep KV only in their full-attention layers (12 of 48 in Qwen3.8-Flash-Next, 16 in Qwen3.8-27B), so KV
is modest per token but still decides the context at 256K-1M tokens on 24 GB RTX 3090s, and in qfnx and q4x every
KV byte comes out of the GPU0 expert cache (qfnx subtracts the KV size above the NVFP4 baseline from the expert-cache
budget). On sm_86 there is no FP8 hardware: vLLM's fp8 KV runs only through FlashInfer, which falls back to piecewise
graphs when speculating, and the stock int8 route (Triton) decays past ~25K context. A custom int8 kernel is the
route that keeps both the smaller cache and full graphs.

## Results

| Project | Conditions | Result |
|---|---|---|
| qfnx | Qwen3.8-Flash-Next 4.17 bpw, 49 held-out sequences (21,115 tokens), BF16 teacher | q8 KV: KL@top-64 0.007826, top-1 98.59%, teacher top-1 in top-5 99.98%, PPL 1.419, MTP-1 acceptance 89.16% |
| qfnx | same, NVFP4 KV | KL 0.01209, top-1 98.37%, 99.97%, PPL 1.425, MTP-1 88.9% (earlier v1 run: 0.00849 vs 0.01209) |
| qfnx | unit check on random data | NVFP4 KV 15% relative error on the f32 layer output vs FP16 KV 4.5e-4 |
| q4x | live engine default, whole-config eval | kv=int8 with the qwen4-best weights: Prose+Long KL 0.02049 (includes weight quantization) |
| HyperQwen | native RTX 3090, TP=1, 250 W, vLLM 0.31.0, SPEC=mtp CTX=long, 4 boots, vs fp8 on FlashInfer (PR [#345](<https://github.com/syv-ai/HyperQwen/pull/345>)) | decode 84.8 / 84.7 vs 75.6 / 75.5 tok/s at ~66K (+12.2%); 78.5 / 78.5 vs 68.9 / 68.8 at ~100K (+14.0%); tokens/step equal within 2%; cold TTFT equal (~75 s); GSM8K n=200 0.965 vs 0.960; KV pool 198,241 vs 202,040 tokens (1.9% smaller) |
| HyperQwen | 2x RTX 3080 20 GB, TP=2, 220 W, N=1 ([#345](<https://github.com/syv-ai/HyperQwen/pull/345>)) | 0.449 / 0.393 / 0.375 of fp8's time per decode pass at 128K / 32K / 8K; 110.4 vs 46.5 tok/s at 128K |
| HyperQwen | batch mode, no speculation, vLLM's own Triton int8 path | `int8_per_token_head` buys nothing over fp8 (pool 178K vs 164K tokens, PPL 8.231 vs 8.235) and costs long-context speed (100K single stream 40.8 vs 26.8 ms/token) |

The HyperQwen gain is the kernel and the CUDA-graph mode together: fp8 on FlashInfer ran piecewise graphs with
speculation, the kernel arm full graphs, and the kernel arm was not run forced to piecewise.

### Cache precision and speculative acceptance

A two-RTX 3090 comparison with 5.20 bpw weights and Q8 hyper-connections measured Prose+Long
KL of 0.02355 with NVFP4 and 0.02093 with INT8. At a 4K prompt, the run also advanced 5.31 rather
than 5.05 tokens per speculative step. Increasing the cache precision can therefore change how much
useful work each verification pass does. Record accepted length alongside decode throughput.

Only ten of the forty backbone layers use sparse KV attention. The other thirty use recurrent
state, so budget the extra cache bytes by attention-layer count. Repeat at the target context length
before trading away the capacity advantage of four-bit storage.

## Tradeoffs and pitfalls

- Judge KV formats on real activations. qfnx's NVFP4 KV looked bad on random data (15% relative error) and DESIGN's
  1.7 GiB KV estimate at 256K was too low (actual 2.07 GiB for 12 layers, 2.24 GiB with the MTP layer, from
  ENGINE_STATUS's 707 B per token per layer with a raw-indexer-key ring vs 963 B keeping all raw keys). The teacher-KL
  run is what decided the default.
- INT8 is larger than NVFP4: in q4x and qfnx that comes directly out of the expert cache. The choice is quality vs
  experts resident, so measure both KL and decode speed.
- An inline fp32 scale makes vLLM's head stride 260 B, so odd KV heads start off a 16-byte boundary; HyperQwen
  measured ~13% end to end from that padded-stride penalty in its Triton split-KV verify kernel and noted that
  reading the cache as int32 would recover most of it.
- Inline scales also break integer page-size ratios in vLLM's hybrid KV grouping: without HyperQwen's
  `hybrid-sw-block-promote.patch`, int8 used more memory than bf16 (see [hybrid-kv-group-sizing-vllm](<./hybrid-kv-group-sizing-vllm.md>)).
- The drafter's attention backend is configured separately in vLLM's speculative config. Dropping it silently runs
  the MTP layer on a different backend and loses full graphs.
- q38x's engine-level `KvMode::default()` is FP16; INT8 is only the default through `serve-q38x.sh`. Anything that
  constructs the engine directly gets FP16.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [noon-at-cgn/pth-flash-attn](<https://github.com/noon-at-cgn/pth-flash-attn>) — [Citation 1](<https://github.com/noon-at-cgn/pth-flash-attn>), [Citation 2](<https://github.com/noon-at-cgn/pth-flash-attn/blob/v0.1.0/docs/benchmarks.md>)
- [FlashAttention-style int8 KV kernel for SPEC=mtp CTX=long: `PTH_FA=1` (CUDA, sm80/86/89, opt-in)](<https://github.com/syv-ai/HyperQwen/pull/325>)
- [launchers: PTH_FA defaults to 1 on SPEC=mtp CTX=long on compute capability 8.6 (opt out with PTH_FA=0)](<https://github.com/syv-ai/HyperQwen/pull/345>)

## Related techniques

- [NVFP4 (E2M1 block-16 + scale) KV cache matched to the model's KV QAT](<./nvfp4-qat-matched-kv-cache.md>)
- [Paged INT8 per-token-head KV attention read directly as a vLLM custom backend](<../attention-kernels/paged-int8-kv-attention-vllm-plugin.md>)
- [FP8 E4M3 KV cache with per-head, per-tensor or block scaling](<./fp8-e4m3-kv-cache.md>)
- [INT8 QK and PV GQA decode attention](<../attention-kernels/int8-gqa-decode-attention.md>)
- [Teacher-logit KL / top-1 / PPL quality gate against stored top-k teacher log-probs](<../methodology/teacher-logit-kl-quality-gate.md>)
- [Elastic KV that grows into VRAM on demand while the expert cache returns slots](<../offload-memory/elastic-kv-shared-with-expert-cache.md>)
- [Split-KV tensor-core attention for multi-query speculative verify](<../attention-kernels/split-kv-multi-query-verify-attention.md>)
- [Hybrid-model KV group sizing that does not pad target layers to the drafter's bucket](<./hybrid-kv-group-sizing-vllm.md>)
- [Qwen Sparse Attention (QSA): pooled-key indexer plus split-KV attention over selected cells](<../model-specific/qwen-sparse-attention-qsa.md>)
- [CUDA graphs per speculative verify width (dual-GPU decode + verify)](<../launch-fusion/cuda-graphs-per-verify-width.md>)

<!-- END GENERATED REFERENCES -->
