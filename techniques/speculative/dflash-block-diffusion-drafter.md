---
id: dflash-block-diffusion-drafter
name: DFlash/DFlash2 block-diffusion drafter
category: speculative
secondary_categories:
  - model-specific
  - launch-fusion
summary: A separate small non-autoregressive drafter, conditioned on hidden-state taps from several
  target layers, predicts a 7-16 token block in one forward pass that the target verifies in one
  pass; most of the integration work is getting the tap sites and the causal mask exactly right.
hardware:
  - 2x RTX 3090 (sm_86), GPU0 PCIe 4.0 x16 + GPU1 PCIe 3.0 x4 via PCH, no NVLink/P2P
  - 8x H200 SXM (sm_90a)
  - H100/H200/B200/RTX 5090 (pocket-engine targets)
hardware_features:
  - mma.sync INT8/FP16 tensor cores (drafter projections and draft head)
  - CUDA graphs
model_features:
  - target hidden-state taps from 5 layers
  - hyper-connection streams (tap site)
  - 8-token draft block with MASK slots
  - large vocab (truncated 40, 960-row draft head)
  - MoE target (verify activates more experts)
models:
  - Qwen4-35B-A3B + RadixArk/Qwen4-35B-A3B-Dflash2
  - Muse Spark Open 816B-A42B NVFP4 + Muse-Spark-Open-DFlash2
  - Qwen3.5 4B/9B/27B
  - Qwen3.8-27B
  - Muse-Glimmer-1.5-30B
bottleneck: memory bandwidth
related:
  - dflash-candidate-selector-markov-walk
  - truncated-draft-vocabulary-head
  - quantized-draft-model
  - cuda-graph-draft-loop
  - in-graph-verify-truncation-moe-masking
  - exact-speculative-rejection-sampling
  - replay-ssm-verify-rollback
  - draft-kv-in-target-swa-slots
  - custom-paged-verify-attention-dflash
  - hybrid-lookup-plus-model-drafter
  - token-tree-verification
  - drafter-projection-tp-sp-sharding
  - speculative-benchmark-normalization
  - zero-entropy-speculation-tree-verify
  - overlapped-side-stream-dflash-context-commit
projects:
  - project: q4x
    status: default
    date: 2026-12-03
    result: first build 114.8-128.8 tok/s -> 184.4 tok/s v0.1.0 -> live code 313-346 tok/s, prose
      243-299 tok/s (v0.1.5+); synthetic 513-590 tok/s; 2x3090, T=0
  - project: q4x
    status: default
    date: 2026-12-05
    result: "causal + tap fixes: live code_rust T=0 167.6 -> 234.0 tok/s, prose 122.6 -> 164.8 tok/s
      (with Wave 1 kernels)"
  - project: muse-serving
    status: default
    date: 2026-10-23
    result: drafter graph 0.95 ms of a 16.5 ms cycle at 1 user; acceptance expectations set from
      published DFlash tables
  - project: mgx
    status: default
    date: 2026-12-19
    result: "2x NVIDIA GeForce RTX 3090 (230 W cap, Muse-Glimmer-1.5-30B-INT4 + 5-layer block-16 DFlash-2, T=1.0, top_p=0.95, top_k=64): SM86 FP16 TC split-KV bidir attention (s_K[32][136] 16B-aligned) + 2-GPU split FQ4 lm_head (-336 MB GPU0 VRAM -> 1.80 GB) + overlapped side-stream ctx commit dropped draft 4.8 -> 3.4-4.0 ms/step and ctx 0.80 -> 0.00-0.25 ms; 198.8-228.4 tok/s exact ZE (285.3 tok/s Turn-2 live edit), 230.0-358.8 tok/s opt-in MZE; 9/15 accepted on golden fixture (golden 8/15)"
  - project: pocket-engine
    status: planned
    date: 2026-10-14
    result: "deferred: per-adapter retraining, +37.5% KV/token on 27B, gains collapse past concurrency
      8-32"
lineage:
  origin: "DFlash block-diffusion speculative decoding (Chen, Liang, Liu; z-lab; arXiv 2602.06036,
    ICML 2026); DFlash2 adds two-tap convs, top-16 candidates and a path selector (z-lab / Inco,
    RadixArk drafters); q4x read llama.cpp PR #27342 (Jian Chen) and the Strata dflash2.cu as
    references and fixed its bugs against sfumato-ai/seppia"
  credit:
    - z-lab (DFlash)
    - Chen, Liang, Liu (DFlash paper)
    - Inco
    - RadixArk (DFlash2 drafters)
    - NVIDIA (Muse-Spark DFlash2 drafter)
    - "Jian Chen (llama.cpp PR #27342)"
    - syv-ai (HyperQwen draft vocab)
    - sfumato-ai (seppia)
    - "@FraZuppichini"
    - Niko1221 / @coldniko (Strata)
    - "@superalesha (alesha-pro/Strata fork)"
    - simplexai-labs (PolyStrata)
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2602.06036
    - https://arxiv.org/abs/2605.20104
    - https://arxiv.org/html/2411.04975v3
    - https://arxiv.org/html/2510.07535v1
    - https://arxiv.org/html/2602.06036v2
    - https://arxiv.org/html/2607.14647v1
    - https://arxiv.org/html/2610.24993
    - https://github.com/Niko1221/Strata
    - https://github.com/alesha-pro/Strata
    - https://github.com/ggml-org/llama.cpp/pull/27342
    - https://github.com/sfumato-ai/seppia
    - https://github.com/sfumato-ai/seppia/pull/17
    - https://github.com/syv-ai/HyperQwen
    - https://huggingface.co/RadixArk/Muse-Spark-Open-DFlash2
    - https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2
    - https://huggingface.co/nvidia/Muse-Spark-Open-816B-A42B-DFlash2
    - https://huggingface.co/syvai/Qwen3.8-27B-DFlash2-W4A16
    - https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2
    - https://inco.ai/blog/dflash2/
    - https://lmsys.org/blog/2026-06-15-next-generation-speculative-decoding-dflash-v2/
    - https://lmsys.org/blog/2026-10-15-meta-muse-spark-open
    - https://x.com/FraZuppichini/status/2128867971699261661
    - https://x.com/oluwaphilemon1/status/2109830882404057588
---

## What it does

Autoregressive drafters (MTP heads, EAGLE) need one sequential forward per drafted token. DFlash replaces that
with a small "block diffusion" drafter: given the last accepted token plus B-1 mask slots, and hidden states tapped
from several layers of the target, it predicts all B tokens in a single parallel forward. The target then verifies
the block in one M=B pass and keeps the accepted prefix. Because the drafter sees the target's own hidden states,
its acceptance is high: in q4x, the RadixArk Qwen4-35B-A3B drafter accepted 4.03 tokens per step on a baseline
benchmark against 3.12 for the native MTP head and 1.98 for prompt lookup.

DFlash2 adds two-tap convolutions in the drafter, top-16 candidates per slot and a learned path selector that
re-introduces left-to-right dependence among the block's tokens ([dflash-candidate-selector-markov-walk](<./dflash-candidate-selector-markov-walk.md>)).

## How it works

The q4x implementation of RadixArk's Qwen4-35B-A3B-Dflash2 drafter (0.40B parameters, block size 8), as documented
at the top of `dflash2.cuh` and verified against the drafter's `config.json` and Strata's `dflash2.cu`:

1. **Taps.** During every target forward (prefill and verify), capture the hidden state entering target layers
   [20, 24, 28, 32, 36], which the config names as `target_layer_ids [19, 23, 27, 31, 35]` (0-based, "after layer
   i"). On this hyper-connection model the right tensor is the gated attention pre-mix (`s0.mixed`) entering the
   next layer, not the raw mean of the residual streams. Concatenate the 5 taps to `[B, 5 x 2048 = 10240]`, project
   with `fc [2048, 10240]`, apply `hidden_norm`, and append the result to the drafter's context.
2. **Drafter KV ring.** The projected context lives in an FP16 KV ring of 2048 slots (the drafter's sliding window).
   Context ingest after each accept is a K+V dual-output MMA kernel; in q4x's "Wave 3" it moved inside the M=8
   verify CUDA graph.
3. **Draft block.** Position 0 is the embedding of the last accepted token, positions 1..7 are `<|MASK|>` (token
   248077; its embedding is pre-uploaded, a 4 KB copy instead of 32 KB). Five Qwen3-style sliding-window layers
   (16 Q / 2 KV heads, head_dim 128, RoPE theta 1e7, intermediate 6144) each start with a dynamic grouped depthwise
   conv (kernel 2, group 16) whose weights are a base kernel plus a projection of the input, fused with the residual
   add and RMSNorm. Attention reads the ring plus the block, with the block's internal mask set by the config's
   `is_causal` (`df2_block_attn`, 8/16-way split over the context, tensor cores).
4. **Draft head.** Final norm, then the target's `lm_head` truncated to a calibrated 40,960-token draft vocabulary
   ([truncated-draft-vocabulary-head](<./truncated-draft-vocabulary-head.md>)), run as an INT8 `mma.sync` subset GEMV (`gemv_q8r_subset_mma_t8`), with a
   fused top-16 per slot.
5. **Selector.** The candidate-selector Markov walk picks one token per slot from the top-16 and optionally emits a
   verify length (VL1 cutoff).
6. **Verify.** The target runs M=8 (the accepted token plus 7 drafts) through dual-GPU CUDA graphs, with greedy
   matching at T=0 or exact Leviathan rejection sampling at T>0 ([exact-speculative-rejection-sampling](<../sampling/exact-speculative-rejection-sampling.md>)). Gated
   DeltaNet state is rolled back with ReplaySSM.

Kernel fusion inside the drafter (the tested revision): Q, K and V in one triple-output MMA kernel; gate + up + SwiGLU in
one; K + V dual MMA for ingest. Draft time fell to about 1.45 ms. All drafter taps and ingest are skipped when
`spec_mode != dflash2`. The whole drafter is one CUDA graph per `(k_out, df_splits)` ([cuda-graph-draft-loop](<./cuda-graph-draft-loop.md>)).
The draft vocabulary (method from HyperQwen's `build_draft_vocab.py`) is the 24K most common BPE merges plus 16,684
corpus-ranked tokens from 17.3M tokens plus special and byte tokens; it covers 99.86% of held-out tokens and 97.14%
of teacher top-1 choices, against 94.19% for a pure BPE top-40K. Drafter weights (0.79 GB as published) are
quantized to Q8 (0.549 GB) or W4 (0.420 GB); Q8 measured 122-129 tok/s against 94 for W4 in the
first build, so Q8 is the default.

Muse serving runs the stock SGLang integration of the Muse-Spark-Open DFlash2 drafter on 8x H200 (TP8, 5 layers,
taps at target layers [1, 16, 30, 44, 59], block 8 = bonus + 7 masks, non-causal inside the block, CUDA-graphed);
see the selector page for its sharded top-16 path.

## Why it fits the hardware and the model

Single-token decode of Qwen4-35B-A3B on the 2x3090 rig is weight-bandwidth bound at about 110 tok/s. An M=8 verify
reads more expert bytes than M=1 (more distinct experts), but far less than 8x, and the drafter's one pass costs
about 1.45 ms. The drafter must exist for the exact target, though: it is conditioned on target hidden states, so a
LoRA or fine-tune shifts its inputs and likely needs a retrained drafter, which is why pocket-engine (adapter
serving) deferred it. The drafter also has its own KV (pocket-engine's survey: +37.5% KV per token on Qwen3.5-27B),
and published gains collapse at concurrency 8-32 when verify rows stop being free.

What drives acceptance (Muse serving research, from published tables): content entropy (DFlash low- vs
high-entropy tasks 6.78 vs 4.03 tokens), thinking text (about 25% lower; MATH-500 7.87 -> 5.82), context length (a
base drafter falls from 4.53 at 1K to 2.09 at 32K; a long-context fine-tune holds 3.56), and block size (block 16 vs
8 helps math and code by 1-2 tokens, chat by 0.2-0.3). Copy-based drafters beat it on agentic traces
(SuffixDecoding 7.82 tokens/step on SWE-Bench OpenHands against 3.17 for prompt lookup; EAGLE failed beyond 8K
tokens). The DFlash paper's Table 1 (Qwen3-8B, block 16, T=0) gives GSM8K 6.54, MATH-500 7.87, HumanEval 6.50 and
MT-Bench 4.24 accepted tokens against 2.65-3.23 for a 16-node EAGLE-3 tree; D-Cut's block 8 vs 16 comparison gives
Math500 5.69 vs 7.76 and MT-Bench 2.91 vs 3.19. The same research pass also read OWL (arXiv [2510.07535](<https://arxiv.org/abs/2510.07535>)) and Graft
(arXiv [2605.20104](<https://arxiv.org/abs/2605.20104>)) for agentic-trace acceptance.

## Results

q4x, 2x RTX 3090, Qwen4-35B-A3B, DFlash2-Q8:

| Build | Measurement |
|---|---|
| first build (2026-12-03) | 114.8-128.8 tok/s; M=8 step ~27.5 ms (draft 2.24-2.47, verify 24.6-25.3, rollback 0.08-0.11); acceptance 4.03 tok/step (97/224) vs MTP 3.12, lookup 1.98 |
| v0.1.0 with fused drafter kernels (7b5b120) | 184.4 tok/s, 3.15 tok/step, 17.1 ms/step, draft ~1.45 ms |
| v0.1.1 causal + tap fixes ([revision omitted]) | live code_rust T=0 167.6 -> 234.0 tok/s, code_python T=1 248.3, prose 122.6 -> 164.8 (with Wave 1 kernels) |
| v0.1.2 | 589.9 tok/s on a synthetic 1M-context bench prompt, 13.10 ms/step |
| v0.1.5+ with selector and graphs | graph step 10.1-11.4 ms; live code 313-346 tok/s, prose 243-299 tok/s; synthetic 513 tok/s with 7.39/8 accepted |

Muse serving on 8x H200: drafter graph 0.95 ms of a 16.5 ms cycle at 1 user. Published card numbers used for
expectations: RadixArk DFlash2 block 8 GSM8K 5.37, AIME26 4.19 accepted; NVIDIA DFlash2 MT-Bench 4.01 at t=0 and
3.59 at 32K inputs. LMSYS's OpenHands acceptance of 4.5 was pinned with `SGLANG_SIMULATE_ACC_LEN`, not measured.

Literature for pocket-engine: Qwen3.8-27B DFlash2 on H200 3.43x at c=1, 2.85x at c=8, about 1.0-1.45x at c=32;
HyperQwen on one 3090 gets 4.80 accepted per step with DFlash2 against 4.28 for the built-in MTP on 27B.

## Tradeoffs and pitfalls

- **Honor `is_causal`.** q4x first ignored the drafter config's `"is_causal": true`, so `df2_block_attn` ran
  bidirectional over the mask slots. Acceptance stayed plausible but was cut nearly in half. The kernel's header
  comment still says "bidirectional within the 8-token block"; trust the config. (Muse's SGLang drafter is
  non-causal inside the block, so the right mask is drafter-specific.)
- **Tap the right tensor at the right site.** q4x first took raw unnormalized `streams.mean()` after layers
  [19, 23, ...] instead of the gated pre-mix entering [20, 24, ...]. Read the drafter's reference implementation for
  the exact site; off-by-one layer and pre/post-norm errors do not crash.
- **A duplicate tap launch** in `forward_chunk` later overwrote prefill attention-site taps with MLP-site taps,
  another silent acceptance loss.
- **Do not let weak lookup matches override the drafter.** A 2-token prompt-lookup match short-circuited a 7-token
  DFlash2 draft; q4x now requires a match of 5 or more tokens before lookup wins.
- Acceptance variance across builds traced partly to FP32 `atomicAdd` ordering.
- Synthetic repetitive bench prompts inflate tok/s: acceptance swung between 2.6 and 7.7 tokens/step across builds
  on the same prompt. Quote live code and prose numbers.
- The drafter needs VRAM; on a single GPU the q4x configuration ran out of memory.
- Per-adapter retraining, extra drafter KV, and collapse at high concurrency are the reasons pocket-engine deferred
  it.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [DFlash: Block Diffusion for Flash Speculative Decoding](<https://arxiv.org/abs/2602.06036>) — [Citation 1](<https://arxiv.org/abs/2602.06036>), [Citation 2](<https://arxiv.org/html/2602.06036v2>)
- [Draft Less, Retrieve More: Hybrid Tree Construction for Speculative Decoding](<https://arxiv.org/abs/2605.20104>)
- [SuffixDecoding: Extreme Speculative Decoding for Emerging AI Applications](<https://arxiv.org/html/2411.04975v3>)
- [OWL: Overcoming Window Length-Dependence in Speculative Decoding for Long-Context Inputs](<https://arxiv.org/html/2510.07535v1>)
- [D-cut: Adaptive Verification Depth Pruning for Batched Speculative Decoding](<https://arxiv.org/html/2607.14647v1>)
- [When Does Better Acceptance Pay? A Controlled Study of Speculative Decoding](<https://arxiv.org/html/2610.24993>)
- [Niko1221/Strata](<https://github.com/Niko1221/Strata>)
- [alesha-pro/Strata](<https://github.com/alesha-pro/Strata>)
- [spec : add DFlash2 support (local convolution + candidate selector)](<https://github.com/ggml-org/llama.cpp/pull/27342>)
- [sfumato-ai/seppia](<https://github.com/sfumato-ai/seppia>)
- [Tensor-Core GDN WY, INT8 IQ4_XS/Q4_K MoE WGEMM, and FP8 dense GGUF prefill](<https://github.com/sfumato-ai/seppia/pull/17>)
- [syv-ai/HyperQwen](<https://github.com/syv-ai/HyperQwen>)
- [RadixArk/Muse-Spark-Open-DFlash2](<https://huggingface.co/RadixArk/Muse-Spark-Open-DFlash2>)
- [RadixArk/Qwen4-35B-A3B-Dflash2](<https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2>)
- [nvidia/Muse-Spark-Open-816B-A42B-DFlash2](<https://huggingface.co/nvidia/Muse-Spark-Open-816B-A42B-DFlash2>)
- [syvai/Qwen3.8-27B-DFlash2-W4A16](<https://huggingface.co/syvai/Qwen3.8-27B-DFlash2-W4A16>)
- [z-lab/Qwen3.8-27B-DFlash2](<https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2>)
- [DFlash 2: Keep drafting parallel](<https://inco.ai/blog/dflash2/>)
- [The next generation of speculative decoding: DFlash and Spec V2](<https://lmsys.org/blog/2026-06-15-next-generation-speculative-decoding-dflash-v2/>)
- [SGLang and Miles Add Day-0 Support for Muse Spark Open](<https://lmsys.org/blog/2026-10-15-meta-muse-spark-open>)
- [Post by @FraZuppichini](<https://x.com/FraZuppichini/status/2128867971699261661>)
- [Post by @oluwaphilemon1](<https://x.com/oluwaphilemon1/status/2109830882404057588>)

## Related techniques

- [DFlash2 candidate-selector Markov walk over top-16 candidates](<./dflash-candidate-selector-markov-walk.md>)
- [Calibrated truncated draft vocabulary head](<./truncated-draft-vocabulary-head.md>)
- [Quantizing the draft model (INT8, INT4 and codebook drafters)](<../quant-weights/quantized-draft-model.md>)
- [CUDA-graph the draft model / MTP draft loop](<./cuda-graph-draft-loop.md>)
- [Adaptive verify truncation inside a fixed-width CUDA graph via MoE routing masking](<./in-graph-verify-truncation-moe-masking.md>)
- [Exact speculative sampling (min(1,p/q) accept, residual resample)](<../sampling/exact-speculative-rejection-sampling.md>)
- [ReplaySSM: read-only recurrent state during verify, replay accepted tokens](<../linear-attention-ssm/replay-ssm-verify-rollback.md>)
- [Store the speculative draft model's KV in the target's sliding-window slots](<./draft-kv-in-target-swa-slots.md>)
- [Custom paged verify attention replacing stock FA3 for DFlash block verify](<../attention-kernels/custom-paged-verify-attention-dflash.md>)
- [Combining context-lookup drafts with a model drafter](<./hybrid-lookup-plus-model-drafter.md>)
- [Token-tree verification over drafter top-k (DDTree)](<./token-tree-verification.md>)
- [Sharding the drafter's feature projection across TP and SP ranks](<../multi-gpu/drafter-projection-tp-sp-sharding.md>)
- [Normalize speculative-decoding benchmarks for acceptance luck](<../methodology/speculative-benchmark-normalization.md>)
- [Zero Entropy Speculation (ZE exact & MZE monotone) 16-node tree over DFlash-2 lattice](<./zero-entropy-speculation-tree-verify.md>)
- [Overlapped side-stream DFlash-2 context commit inside the M=16 verify CUDA graph](<./overlapped-side-stream-dflash-context-commit.md>)

<!-- END GENERATED REFERENCES -->
