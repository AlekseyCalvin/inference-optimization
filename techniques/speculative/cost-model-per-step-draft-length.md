---
id: cost-model-per-step-draft-length
name: Per-step draft/verify length from acceptance estimate and profiled cost curve
category: speculative
secondary_categories:
  - moe
  - prefill-batching
  - launch-fusion
summary: Choose each request's verify length every step by maximizing expected accepted tokens per
  millisecond, combining a per-prefix acceptance estimate with a startup-profiled step-cost table
  that includes the MoE expert-union cost, then pack ragged per-request windows and replay a graph
  per total length.
hardware:
  - 2x RTX 3090 (sm_86) (evaluated)
  - 8x H200 SXM (sm_90a)
  - H100/H200/B200/RTX 5090 (pocket-engine targets)
  - A100 (HybridSpec paper)
  - Apple M5 Ultra (80-core GPU, 512 GiB unified memory, Metal 4.1)
hardware_features:
  - CUDA graphs
  - CUDA graph conditional nodes
  - online monotone EMA verify-cost table
model_features:
  - DSpark draft head with confidence head
  - MTP draft probabilities
  - MoE expert union grows with verified tokens
models:
  - DeepSeek-V4.1-Flash
  - DeepSeek-V4.1-Flash-1214
  - Muse Spark Open 816B-A42B NVFP4
  - Qwen3.5 0.8B-9B
  - Qwen3.8-27B
  - Mistral-5-Nano-95B-A7B
  - Mistral-5-Flash-422B-A24B
bottleneck: memory bandwidth
related:
  - confidence-early-stop-drafting
  - verify-window-by-batch-size
  - speculation-on-off-governor
  - equalize-verify-tokens-across-dp-gpus
  - in-graph-verify-truncation-moe-masking
  - dspark-builtin-block-draft-layers
  - verify-on-multitoken-decode-kernels
projects:
  - project: dsx
    status: planned
    date: 2026-10-20
    result: on 2x3090 + CPU experts the scheduler would mostly choose 'do not verify'; estimate revised
      from +10-20% to +0-5%
  - project: muse-serving
    status: planned
    date: 2026-11-14
    result: unmeasured; the paper estimate for confidence-budgeted MoE verification was 0.17 ms/cycle vs
      a 0.4 ms bar, dropped
  - project: pocket-engine
    status: planned
    date: 2026-10-13
    result: unmeasured; literature says within 3% of best fixed k at low concurrency and avoids the
      high-concurrency loss
  - project: dsx-metal
    status: default
    date: 2026-12-14
    result: "Apple M5 Ultra, DeepSeek-V4.1-Flash-1214: online expected-tok/s optimizer over DSpark+Tree+N-gram sustained 100.0 tok/s lossless and 145.6 tok/s direct coding / 149.4 tok/s verify under --turbo; clamping ema_fwd[j] monotone non-decreasing fixed non-monotonicity traps on unvisited draft lengths"
  - project: m5x
    status: default
    date: 2026-12-17
    result: "Apple M5 Ultra (Metal 4.1), Mistral 5 Nano & Flash: GPU online-softmax draft confidence + monotone EMA ema_fwd[1..12] upgraded from per-position EMA to Basalt-style 9 fine bins near 1.0 (0.30..0.995) with continuous stated-probability Bayesian shrinkage (bin_ok + 10*c)/(bin_n + 10) (decay 0.98) and stale-window probing at joint acceptance >= 0.85: pushed Flash-422B --turbo coding 92.2 -> 93.5 (naive 8-bin) -> 100.5 tok/s (2.55 tok/step, crossing 100 tok/s on 422B), Nano-95B coding 188.5 -> 200.8 -> 205.3 tok/s (2.31 tok/step), and recovered Flash 2K synthetic bench from naive 8-bin's -7.5% regression (89.7 -> 83.0 -> 89.4 tok/s)"
lineage:
  origin: "DeepSeek DeepInfer's confidence-scheduled verification (with DSpark); HybridSpec (arXiv
    2611.04055) and EVICT (arXiv 2605.00342) for the MoE expert-union cost term; vLLM #66612
    per-request draft length; DSpark paper (arXiv 2607.05147) and the vLLM adaptive-verification
    blog; SGLang #30261 and D-cut (arXiv 2607.14647) for ragged packing; SuffixDecoding's alpha*p
    and MagicDec (arXiv 2408.11049) cited by the pocket-engine survey"
  credit:
    - DeepSeek (DeepInfer)
    - Tianyi Cui (@tianyi)
    - HybridSpec authors
    - EVICT authors
    - MagicDec authors
    - vLLM contributors
    - SGLang / DSpark contributors
    - D-cut authors
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2408.11049
    - https://arxiv.org/abs/2605.00342
    - https://arxiv.org/abs/2607.05147
    - https://arxiv.org/abs/2607.14647
    - https://arxiv.org/abs/2611.04055
    - https://github.com/deepseek-ai/DeepInfer
    - https://github.com/jesdga95/basalt
    - https://github.com/lxe/m5x
    - https://github.com/sgl-project/sglang/pull/30261
    - https://github.com/vllm-project/vllm/issues/47277
    - https://github.com/vllm-project/vllm/pull/66612
    - https://vllm.ai/blog/2026-08-14-dspark-adaptive-verification
    - https://x.com/tianyi/status/2112471106426900677
---

## What it does

Fixed-length speculation loses whenever verify cost grows with the number of verified tokens: at high batch,
on MoE models where every extra token touches new experts, and on boxes where some experts run from host RAM.
This technique turns the verify length into a per-step, per-request decision: estimate the probability that each
draft prefix is accepted, look up what a verify of that length costs right now, and verify the prefix with the
most expected accepted tokens per millisecond. Zero drafts (plain decode) is one of the options.

In our projects this is mostly a plan backed by outside results. The pieces that are built live in neighbouring
pages: dsx's DSpark confidence cut ([dspark-builtin-block-draft-layers](<./dspark-builtin-block-draft-layers.md>)) already verifies the prefix with the most
expected tokens per verify-ms, volta's p^j rule ([confidence-early-stop-drafting](<./confidence-early-stop-drafting.md>)) is a cost-free approximation,
and Muse serving switches between 16 and 8 verify rows by batch ([verify-window-by-batch-size](<./verify-window-by-batch-size.md>)).

## How it works

DeepInfer's version, as read by the dsx session on 2026-10-20:

1. The DSpark drafter proposes 5 tokens in one pass, and a small confidence head scores each one.
2. The cumulative product of the scores gives P(prefix of length k accepted) for k = 1..5.
3. At startup the engine times a verify pass at every batch size and length, using the worst case of all-distinct
   experts so the table is an upper bound.
4. Each step it picks the k (including k = 0) that maximizes `E[accepted tokens | k] / cost(k)`.

Refinements from the literature our sessions collected:

- **Expert-union cost (HybridSpec, arXiv [2611.04055](<https://arxiv.org/abs/2611.04055>); EVICT, arXiv [2605.00342](<https://arxiv.org/abs/2605.00342>)).** For MoE, verify latency tracks
  the number of distinct (layer, expert) pairs the block touches; HybridSpec reports a 0.999 correlation at w=16 and a
  near-constant 4.18 us per distinct pair on the 35B-A3B models (8.8 us on Qwen3.5-122B-A10B at batch 1). The cost model counts the union for the candidate prefix instead of using the token
  count. With expert parallelism, count the busiest rank, because the step waits for it. HybridSpec verifies 2-16
  tokens per step from drafter top-1 confidence and entropy, keeps one CUDA graph per length, and uses CUDA graph
  conditional nodes so the host never reads the chosen length. It stays lossless because only a prefix is verified.
- **Per-request lengths in one batch (vLLM [#66612](<https://github.com/vllm-project/vllm/pull/66612>); SGLang [#30261](<https://github.com/sgl-project/sglang/pull/30261>) / D-cut).** Each request gets its own window;
  the ragged windows are packed into one buffer and graphs are keyed on the total token count rather than on
  per-request shapes.
- **Inputs that are already free** (pocket-engine survey): MTP draft probabilities, suffix-tree match counts
  (SuffixDecoding's `alpha * p`), batch size and context length. Padded drafts already keep pocket-engine's graphs
  replayable and steps already skip verification when there is no real guess, so the remaining work is in the
  scheduler.

## Why it fits the hardware and the model

The model pays where the cost curve is steep and uneven. On dsx's 2x RTX 3090 + i7-12700K box, a 2/3/4-token
DSpark verify cost 51/69/77 ms against a 33 ms step, because the CPU's expert work grows with the union of the
block's experts (20.9 distinct experts per layer for 6 tokens against 6.0 for one). A correct cost model on that box
mostly answers "do not verify", which is why the dsx estimate fell from +10-20% to +0-5%. On an 8x H200 node at
1 user the verify step is cheap and the drafter dominates, so the model mostly answers "verify everything". The
interesting regime is in between: moderate batch on MoE, where per-request acceptance differs a lot (code vs
prose) and the union cost is the dominant term.

## Results

No project has shipped the full per-step cost model. Recorded measurements and estimates:

| Source | Conditions | Result |
|---|---|---|
| dsx estimate (2026-10-20) | 2x3090 + CPU experts, DeepSeek-V4.1-Flash | would mostly pick k=0; estimate revised to +0-5% |
| Muse serving paper estimate | 8x H200, Muse Spark + DFlash2, confidence-budgeted MoE verification | 0.17 ms/cycle at realistic classifier quality vs a 0.4 ms bar; dropped on paper |
| vLLM [#66612](<https://github.com/vllm-project/vllm/pull/66612>) (literature) | Qwen3-8B, concurrency 64-128 | +9% to +23%; Muse already picks the window per batch, so the residual gain was judged small |
| HybridSpec (literature) | A100, SGLang 0.5.16 | 1.30-1.33x over vanilla DFlash at batch 1, 1.10x at batch 4 |
| D-cut (literature) | high concurrency | 1.26x -> 1.65x; SGLang ragged infrastructure merged Jul 12 |
| DSpark / vLLM blog (literature) | DeepSeek-V4 | global top-B within 3% of best fixed k at low concurrency; a fixed 7-token draft is 33% below no-spec at c=256 while adaptive holds |
| vLLM (literature) | Qwen3.5, batch 64 | MTP1 / MTP2 at 0.86x / 0.81x of no-MTP, the failure this avoids |
| dsx-metal (2026-12-14) | Apple M5 Ultra, DeepSeek-V4.1-Flash-1214, lossless & `--turbo` | shipped online monotone `ema_fwd[m]` expected-tok/s optimizer over DSpark + Tree + 11-token N-gram: 100.0 tok/s lossless, 145.6 tok/s direct coding / 149.4 tok/s verify `--turbo` |
| m5x (2026-12-17, Basalt `DraftPolicy::chance_rate`) | Apple M5 Ultra, Mistral-5-Nano-95B & Flash-422B `--turbo` | 9 fine bins near `1.0` (`0.30..0.995`) + continuous stated-probability Bayesian shrinkage `(bin_ok + 10*c)/(bin_n + 10)` (decay `0.98`) + stale-window probing when joint acceptance `>= 0.85`: Flash-422B coding `92.2 -> 93.5 -> 100.5 tok/s` (`2.55 tok/step`), Nano-95B coding `188.5 -> 200.8 -> 205.3 tok/s` (`2.31 tok/step`), Flash 2K bench recovered from naive 8-bin regression (`83.0 -> 89.4 tok/s`) |

## Tradeoffs and pitfalls

- The cost table must be profiled on the deployment box. Worst-case (all-distinct experts) timing is safe but
  biases toward short windows.
- A confidence head is needed for the acceptance estimate, and raw heads run overconfident (dsx's DSpark head had to
  be calibrated per position and bin against measured acceptance). Without a head, recent acceptance works as a
  proxy.
- Ragged per-request windows multiply graph shapes; key graphs on total tokens, or use conditional nodes.
  Others report illegal-memory faults during large decode-graph capture at TP8 with the SGLang ragged path.
- With expert parallelism the busiest rank sets the step time, so a global union count underestimates cost.
- **Unvisited EMA entries can become non-monotonic (`dsx-metal` pitfall):** When updating an online `ema_fwd[m]` curve per observed verify length `m`, if `m = 5` is updated upward (or downward) while unvisited `m = 6..12` still hold an older prior, the scheduler can falsely believe verifying 6 tokens is cheaper than verifying 5. Enforce monotone non-decreasing clamping across `ema_fwd[j]` after every observed `v_ms`, and scale the initial prior when switching between lossless and quantized (`--turbo`) modes.
- **Flat bin priors under-resolve high-confidence drafts (`m5x` / Basalt finding):** Switching from per-position scalar EMA to naive 8-bin calibration with static priors boosted Nano coding (`188.5 -> 200.8 tok/s`) but regressed synthetic 2K Flash bench by `-7.5%` (`89.7 -> 83.0 tok/s`) because coarse bins near `1.0` conflated `0.95` and `0.995` drafts and never probed stale longer windows. Using 9 fine bins concentrated near `1.0` (`0.30..0.995`), continuous stated-probability Bayesian shrinkage `(bin_ok + 10*c)/(bin_n + 10)`, and stale-window probing when joint acceptance `>= 0.85` eliminated the regression (`89.4 tok/s`) while lifting Flash coding to `100.5 tok/s`.
- At realistic classifier quality the saving can be too small to matter: Muse's estimate was 0.17 ms/cycle against
  a 0.4 ms bar.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [MagicDec: Breaking the Latency-Throughput Tradeoff for Long Context Generation with Speculative Decoding](<https://arxiv.org/abs/2408.11049>)
- [Making Every Verified Token Count: Adaptive Verification for MoE Speculative Decoding](<https://arxiv.org/abs/2605.00342>)
- [DSpark: Confidence-Scheduled Speculative Decoding with Semi-Autoregressive Generation](<https://arxiv.org/abs/2607.05147>)
- [D-cut: Adaptive Verification Depth Pruning for Batched Speculative Decoding](<https://arxiv.org/abs/2607.14647>)
- [HybridSpec: Throughput-Aware Speculative Decoding for Hybrid GDN-MoE Models](<https://arxiv.org/abs/2611.04055>)
- [deepseek-ai/DeepInfer](<https://github.com/deepseek-ai/DeepInfer>)
- [jesdga95/basalt](<https://github.com/jesdga95/basalt>)
- [lxe/m5x](<https://github.com/lxe/m5x>)
- [\[Spec\] Add DSpark: confidence-scheduled speculative decoding](<https://github.com/sgl-project/sglang/pull/30261>)
- [\[Performance\]: Qwen3.5 native MTP can be slower than no-MTP CUDA graph baseline despite good acceptance](<https://github.com/vllm-project/vllm/issues/47277>)
- [\[Spec Decode\] Narrow the DFlash/DFlash2 draft block to the scheduled K under dynamic SD](<https://github.com/vllm-project/vllm/pull/66612>)
- [Adaptive Verification in vLLM: DSpark confidence-scheduled verification](<https://vllm.ai/blog/2026-08-14-dspark-adaptive-verification>)
- [Post by @tianyi](<https://x.com/tianyi/status/2112471106426900677>)

## Related techniques

- [Confidence-based early stop of drafting](<./confidence-early-stop-drafting.md>)
- [Verify block width chosen by running batch size](<./verify-window-by-batch-size.md>)
- [Measured speculation governor (on/off by cost and acceptance)](<./speculation-on-off-governor.md>)
- [Equalize and round verify-token counts across data-parallel GPUs](<../multi-gpu/equalize-verify-tokens-across-dp-gpus.md>)
- [Adaptive verify truncation inside a fixed-width CUDA graph via MoE routing masking](<./in-graph-verify-truncation-moe-masking.md>)
- [DeepSeek DSpark built-in draft layers for speculative decoding](<./dspark-builtin-block-draft-layers.md>)
- [Speculative verify through multi-token decode kernels with a cost gate](<./verify-on-multitoken-decode-kernels.md>)

<!-- END GENERATED REFERENCES -->
