---
id: paged-int8-kv-attention-vllm-plugin
name: Paged INT8 per-token-head KV attention read directly as a vLLM custom backend
category: attention-kernels
secondary_categories:
  - kv-cache
  - serving-system
summary: A SASS-only CUDA op library (pth-flash-attn) reads vLLM's int8_per_token_head paged KV
  cache and its inline scales directly inside attention, with no dequantize pass, and registers
  through vllm.general_plugins as the attention backend CUSTOM; on RTX 3090 it beat fp8 FlashInfer
  by +12.2% decode at ~66K and +14.0% at ~100K, and on 2x RTX 3080 it doubled 128K decode over
  vLLM's Triton int8 path (44.1 -> 86.2 tok/s).
hardware:
  - RTX 3090 (sm_86, 250 W cap)
  - 2x RTX 3080 20 GB (sm_86, TP=2, no P2P)
  - A100 / RTX 40xx (sm_80 / sm_89, built but unmeasured)
hardware_features:
  - INT8 KV memory traffic
  - full CUDA graph capture (uniform-batch decode/verify)
  - SASS-only cubins for sm_80/86/89
model_features:
  - long-context decode
  - MTP speculative verify
  - DFlash2 drafter sliding-window non-causal layers at head size 128
  - hybrid model (Gated DeltaNet + full attention)
models:
  - Qwen3.8-27B (W4A16 AutoRound)
  - Swift-1.5 Qwen3.8-27B MTP fine-tune (2x3080 runs)
bottleneck: memory bandwidth
related:
  - int8-per-token-head-kv-cache
  - fp8-e4m3-kv-cache
  - custom-paged-verify-attention-dflash
  - hybrid-custom-attention-dispatch
  - int8-gqa-decode-attention
  - split-kv-flash-decoding
  - cuda-graphs-per-verify-width
projects:
  - project: other:hyperqwen
    status: default
    date: 2026-10-18
    result: "RTX 3090 vs fp8 FlashInfer: decode 75.6 -> 84.8 tok/s at ~66K (+12.2%), 68.9 -> 78.5 tok/s
      at ~100K (+14.0%); 2x RTX 3080 vs Triton int8: 128K decode 44.1 -> 86.2 tok/s, 128K TTFT 261.8
      -> 127.8 s"
lineage:
  origin: "pth-flash-attn, an Apache-2.0 CUDA library by GitHub user noon-at-cgn, vendored into
    syv-ai's HyperQwen (patched vLLM for one RTX 3090) at release v0.1.0. HyperQwen PR #325 (git
    author Nathan Nguyen, 2026-10-18) added the opt-in PTH_FA=1 knob; noon-at-cgn's PR #339 and PR
    #345 (2026-10-20) made it the default on sm_86 for the two long-context arms. the project team
    runs HyperQwen on the test machine box; nothing here is original to the project's projects."
  credit:
    - noon-at-cgn (pth-flash-attn)
    - "Nathan Nguyen (HyperQwen PRs #325, #345)"
    - syv-ai / mhenrichsen (HyperQwen maintainers)
    - vLLM (int8_per_token_head cache, general plugin slot)
  confidence: high
  source_urls:
    - https://github.com/noon-at-cgn/pth-flash-attn
    - https://github.com/noon-at-cgn/pth-flash-attn/blob/v0.1.0/docs/benchmarks.md
    - https://github.com/syv-ai/HyperQwen
    - https://github.com/syv-ai/HyperQwen/pull/325
    - https://github.com/syv-ai/HyperQwen/pull/345
---

## What it does

vLLM 0.28+ ships an `int8_per_token_head` KV cache dtype (dynamic per-token, per-head scales stored inline with the
int8 bytes), but only its Triton attention backend can read it, and that backend decays past ~25K context on sm_86.
The fp8 alternative on sm_86 runs on FlashInfer, which with speculative decoding falls back to piecewise CUDA graphs.
pth-flash-attn is a separate CUDA op library that reads the int8 bytes and their inline scales directly in the
attention kernel (no dequantize pass to a BF16 buffer) and plugs into vLLM without patching any vLLM file: a
`vllm.general_plugins` entry point registers it as `AttentionBackendEnum.CUSTOM`.

The result is a long-context decode path that reads one byte per K/V element, captures full CUDA graphs for decode
and verify, and serves both the target model and its MTP or DFlash2 drafter from the same cache.

## How it works

**Integration.** The plugin's entry point only records a class path under `CUSTOM` and imports no CUDA code, so the
boot log does not change when nothing selects it. `CUSTOM` is in none of vLLM's automatic-selection lists; only an
explicit `--attention-backend CUSTOM`, or `"attention_backend":"CUSTOM"` inside the speculative config, reaches it.
If another plugin already registered `CUSTOM`, this one leaves it alone and says so. HyperQwen's launcher knob
`PTH_FA=1` resolves to:

```
--attention-backend CUSTOM --kv-cache-dtype int8_per_token_head
--speculative-config '{"method":"mtp","num_speculative_tokens":3,"draft_sample_method":"probabilistic","attention_backend":"CUSTOM"}'
```

**Kernel scope.** SASS for sm_80, sm_86 and sm_89 only, no PTX (an sm_90 or sm_120 card is refused rather than
JIT-compiled into something nobody measured); head sizes 64, 128 and 256; decoder self-attention, causal at every
head size, sliding-window and non-causal only at head size 128 (the DFlash2 drafter's five layers: window 2048,
non-causal, 8 query tokens per request). No ALiBi, attention sinks, logit soft cap, bidirectional multimodal
prefix, R-SWA or DCP/PCP. The library reads no environment variables; its launch shape comes from a planner that is
a pure function of the batch descriptor and, for windowed layers, the window. It inherits vLLM Triton's
scale-view creation and cache writer, so the int8 cache layout is exactly vLLM's.

**Build and vendoring.** HyperQwen vendors the source, not a `.so`: `csrc/` and `python/` are the output of the
upstream `tools/export_upstream.py` at the pinned commit with test hooks stripped (upstream's
`prove_export_sass.sh` proves the stripped copy compiles to the same SASS), checked against `SHA256SUMS` by
`check_vendor.sh`. `pthfa/install.sh` compiles against the venv's torch with nvcc 13 (no GPU, no network), checks
the installed cubins are exactly sm_80/86/89 with no PTX, then runs a CPU gate test. A later local addition, the
FA2 slab prefill adapter (`fa2-slab.patch`), stages INT8 prefill through bounded FA2.

## Why it fits the hardware and the model

Long-context decode on a 3090 is HBM-bound on KV reads. Reading int8 directly halves bytes against a BF16 cache and
avoids a dequant pass; against fp8 the byte count is the same, so the 3090 gain over fp8 FlashInfer comes from the
kernel and from full-graph capture together. sm_86 has no fp8 attention backend besides FlashInfer (Triton's fp8 KV
needs SM89+), which is why this path matters on RTX 30xx cards. The win grows with context: at 8K the 2x3080 decode
ratio's 95% interval was 0.99-1.13 (no difference), at 128K it was 1.86-1.95x.

## Results

**RTX 3090** (TP=1, 250 W, vLLM 0.31.0, launcher defaults, four boots ordered fp8 / default / default / fp8, the
maintainer's A/B on PR [#345](<https://github.com/syv-ai/HyperQwen/pull/345>)), `PTH_FA=1` against fp8 on FlashInfer:

| metric | fp8 FlashInfer | PTH_FA=1 |
|---|---|---|
| decode at ~66K (`bench/labd_bench.py`) | 75.6 / 75.5 tok/s | 84.8 / 84.7 tok/s (+12.2%) |
| decode at ~100K | 68.9 / 68.8 tok/s | 78.5 / 78.5 tok/s (+14.0%) |
| cold TTFT at ~66K | 74.8 / 75.0 s | 75.0 / 75.2 s |
| GSM8K n=200 | 0.960 | 0.965 |
| KV pool | 202,040 tokens | 198,241 tokens (1.9% smaller) |

Tokens per step were equal within 2%; a residue sweep was 0 of 128 broken and a 20-minute soak exited 0. An earlier
single-boot run (PR [#325](<https://github.com/syv-ai/HyperQwen/pull/325>)) read 84.5 vs 77.5 tok/s at ~66K (+9%), with `bench/test_pthfa_attn.py` 37/37.

**2x RTX 3080 20 GB** (TP=2, PCIe without P2P, Proxmox LXC, the PR author's box), Swift-1.5 Qwen3.8-27B MTP W4A16,
`SPEC=mtp` k=3, distinct prompts, 256 tokens out, greedy, medians. Capped state (220 W, 1905 MHz lock), vLLM 0.31.0,
against vLLM's `TRITON_ATTN` int8 on the same cache:

| metric (128K / 32K / 8K) | TRITON_ATTN int8 | PTH_FA=1 | ratio |
|---|---|---|---|
| warm TTFT | 261.8 / 26.89 / 6.15 s | 127.8 / 18.98 / 5.61 s | 0.488 / 0.706 / 0.912 |
| 1-stream decode | 44.1 / 71.9 / 93.2 tok/s | 86.2 / 100.6 / 100.6 tok/s | 1.95 / 1.40 / 1.08 |
| ms per forward pass | 62.79 / 36.74 / 30.60 | 32.17 / 29.12 / 28.48 | 0.512 / 0.793 / 0.931 |
| 2 streams, per stream | 22.4 / 39.0 / 57.9 tok/s | 42.4 / 51.6 / 61.8 tok/s | 1.89 / 1.32 / 1.07 |
| GSM8K n=200 | 0.960 | 0.970 | |

At stock power (320 W, vLLM 0.30.0) the same comparison gave 45.8 -> 85.0 tok/s at 128K and a 6.5% larger KV pool
(445,722 -> 474,503 tokens). A control arm (same image, knob unset) sat at 0.987-1.005 of the old image on every
row. Quality checks on the new arm: 3 h soak 531/531, needles at 128K and 250K 9/9, all 128 prompt residues
verbatim with prefix caching, and teacher-forced logprobs at 32K mean |delta| 0.0223 vs the Triton arm's 0.0232
nats against a BF16-KV reference.

## Tradeoffs and pitfalls

- Part of the 3090 gain is the CUDA-graph mode, not the kernel: with speculative decoding vLLM falls back to
  piecewise graphs on FlashInfer, while this backend declares uniform-batch graphs and captures FULL. The kernel arm
  was not run forced to piecewise, so the split is unknown.
- A drafter takes its attention backend from the speculative config, not from `--attention-backend`. Dropping
  `"attention_backend":"CUSTOM"` there silently puts the drafter on another backend; the knob writes both.
- The plugin does not isolate you from bugs in vLLM's Triton scale-view creation and cache writer, which it
  inherits. HyperQwen carries `quant-scale-view-preserve-pages.patch` (vLLM #64141/#63944) so first-use view
  creation preserves live hybrid state and shared KV scales instead of overwriting their storage.
- Everything outside the measured shape is refused, not combined: a KV offload tier, backend or dtype flags in
  `EXTRA_ARGS`, `FA2_FP8KV=1` with `PTH_FA=1`, non-default `DFLASH_TOKENS` or `DYNAMIC_K`. Unsupported layers fail at
  load with `pth_flash_attn does not support: <what>` rather than running a wrong kernel.
- On vLLM's own Triton int8 kernel the head dim of 260 B (256 bytes plus scale) makes odd KV heads start off a
  16-byte boundary, ~13% end to end; reading the cache as int32 would recover most of it. This is one reason the
  Triton int8 path decays at long context.
- In batch mode without speculation, `int8_per_token_head` on Triton bought nothing over fp8 (same byte per element)
  and lost long-context speed: 100K single stream 40.8 vs 26.8 ms/token. The direct-read kernel is what makes the
  int8 cache worth using.
- Prefill is not helped: a prefill chunk is 2,048 query tokens, far above the block sizes the kernel targets.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [noon-at-cgn/pth-flash-attn](<https://github.com/noon-at-cgn/pth-flash-attn>) — [Citation 1](<https://github.com/noon-at-cgn/pth-flash-attn>), [Citation 2](<https://github.com/noon-at-cgn/pth-flash-attn/blob/v0.1.0/docs/benchmarks.md>)
- [syv-ai/HyperQwen](<https://github.com/syv-ai/HyperQwen>)
- [FlashAttention-style int8 KV kernel for SPEC=mtp CTX=long: `PTH_FA=1` (CUDA, sm80/86/89, opt-in)](<https://github.com/syv-ai/HyperQwen/pull/325>)
- [launchers: PTH_FA defaults to 1 on SPEC=mtp CTX=long on compute capability 8.6 (opt out with PTH_FA=0)](<https://github.com/syv-ai/HyperQwen/pull/345>)

## Related techniques

- [INT8 KV cache with one scale per (position, head), chosen over NVFP4 by teacher KL](<../kv-cache/int8-per-token-head-kv-cache.md>)
- [FP8 E4M3 KV cache with per-head, per-tensor or block scaling](<../kv-cache/fp8-e4m3-kv-cache.md>)
- [Custom paged verify attention replacing stock FA3 for DFlash block verify](<./custom-paged-verify-attention-dflash.md>)
- [Hybrid dispatch: custom attention kernel only where it wins, FA3 elsewhere](<./hybrid-custom-attention-dispatch.md>)
- [INT8 QK and PV GQA decode attention](<./int8-gqa-decode-attention.md>)
- [Split-KV (flash-decoding) decode attention](<./split-kv-flash-decoding.md>)
- [CUDA graphs per speculative verify width (dual-GPU decode + verify)](<../launch-fusion/cuda-graphs-per-verify-width.md>)

<!-- END GENERATED REFERENCES -->
