---
id: looped-recurrent-depth-inference
name: Looped recurrent-depth inference (repeat a middle layer block T times)
category: model-specific
secondary_categories:
  - methodology
  - quant-calibration
summary: Running a middle block of layers T times per token with a community loop adapter cost 25%
  of decode on DeepSeek-V4.1-Flash (17.05 -> 12.78 tok/s) and 27% on Qwen4-35B-A3B at T=2 (301.5 ->
  220.3 tok/s) for no reliable quality gain; in dsx ablations a single pass with the adapter's LoRA
  got the whole NLL gain, so dsx ships it as a merged Q8_0 overlay at stock speed, and q4x judged
  the loop a bust.
hardware:
  - 2x RTX 3090 (sm_86)
  - i7-12700K + 128 GB DDR4-3200
hardware_features:
  - CUDA graphs
model_features:
  - looped middle layers (DeepSeek 24-35, Qwen4 12-27)
  - rank-16 LoRA on attention and shared expert
  - 4-stream hyper-connections
  - sliding-window KV
  - Gated DeltaNet + QSA state per pass
models:
  - DeepSeek-V4.1-Flash-1017 (dsx T16)
  - Qwen4-35B-A3B (q4x amalgam 5.2 bpw)
bottleneck: quality
related:
  - dense-weight-edit-overlay-gguf
  - runtime-low-rank-model-overlays
  - adapter-overlay-reference-parity
  - memory-placement-timing-noise
  - teacher-logit-kl-quality-gate
  - teacher-forced-ab-decode-timing
projects:
  - project: dsx
    status: opt-in
    date: 2026-12-03
    result: "fixed placement, 2x1023 tokens: stock NLL 2.1380 at 17.05 tok/s; loop 2 passes 2.0683 at
      12.78; 1 pass 2.0670 at 16.62; merged overlay 2.0653 at 16.99; training-free 2 passes 2.2370
      (worse)"
  - project: q4x
    status: rejected
    date: 2026-12-05
    result: "PPL 10.658 (T=1) -> 10.337 (T=2) / 10.496 (T=3); Rust decode 301.5 -> 220.3 -> 181.4 tok/s;
      xhigh 65K micro-eval 3/5 vs 3/5 at 2.14x wall time; the project team: 'Looped is a bust'. The
      code stays in the repo as an experimental opt-in flag (LOOP_EVAL.md: kept as an experiment);
      the technique is rejected for use"
  - project: dsx
    status: experimental
    date: 2026-12-03
    result: "no measured gain: three passes, LoopCD and an earlier adapter checkpoint added nothing
      measurable"
lineage:
  origin: "Looped adapters by sliderforthewin (Jason Titus): Looped-DeepSeek-V4.1-Flash trained with
    jasontitus/mlx-stq-trainer, and Looped-Qwen4-35B-A3B (Open-Channel v4, delta_rms_match) from
    jasontitus/loopedqwen and loopedqwen-next; LoopCD-Hidden from arXiv 2610.02185. The finding that
    the gain is the LoRA, and the overlay merge, are original to dsx."
  credit:
    - sliderforthewin / Jason Titus (adapters, trainers)
    - WaveCut (NInfer re-encode of the DeepSeek adapter)
    - "@QwenAIFans (shared Looped-Qwen4)"
    - "@bnjmn_marie (Benjamin Marie, prompted the micro-eval)"
    - Tiltas (blog write-up)
    - beamivalice/sushi (Zig engine loop ops)
    - LoopCD authors
    - project contributors (dsx ablations), Antigravity agent (q4x port)
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2410.20672
    - https://arxiv.org/abs/2502.05171
    - https://arxiv.org/abs/2507.07996
    - https://arxiv.org/abs/2507.10524
    - https://arxiv.org/abs/2510.25741
    - https://arxiv.org/abs/2511.07384
    - https://arxiv.org/abs/2605.23872
    - https://arxiv.org/abs/2610.02185
    - https://arxiv.org/abs/2611.34276
    - https://blog.tiltastech.com/projects/looped-deepseek-v41-recurrent-depth/
    - https://blog.tiltastech.com/projects/looped-qwen4-35b-recurrent-depth/
    - https://github.com/beamivalice/sushi
    - https://github.com/beamivalice/sushi/pull/280
    - https://github.com/ggml-org/llama.cpp/pull/29823
    - https://github.com/iamwavecut/ninfer-all/
    - https://github.com/iamwavecut/ninfer-all/blob/master/docs/looped-qwen.md
    - https://github.com/jasontitus/dsv41-loop-eval
    - https://github.com/jasontitus/loopedqwen
    - https://github.com/jasontitus/loopedqwen-next
    - https://github.com/jasontitus/loopedqwen-next/blob/main/docs/SUSHI_QWEN4_35B.md
    - https://github.com/jasontitus/mlx-stq-trainer
    - https://github.com/jasontitus/mlx-stq-trainer/blob/main/docs/LOOP_PROGRESS_2026-11-30.md
    - https://github.com/jasontitus/mlx-stq-trainer/blob/main/docs/LOOP_R5_REVIEW_AND_PLAN.md
    - https://github.com/jasontitus/mlx-stq-trainer/blob/main/vllm_loop/DESIGN.md
    - https://github.com/jasontitus/mlx-stq-trainer/blob/main/vllm_loop/dsv41_loop/math_ops.py
    - https://github.com/mcleish7/retrofitting-recurrence
    - https://huggingface.co/GaelicThunder/DeepSeek-V4.1-Flash-1017-Kalibrated-Loop
    - https://huggingface.co/WaveCut/Looped-DeepSeek-V4.1-Flash-Adapter-NInfer-v3
    - https://huggingface.co/dnhkng/RYS-XLarge
    - https://huggingface.co/sliderforthewin/Looped-DeepSeek-V4.1-Flash
    - https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B
    - https://thinkingmachines.ai/news/inkling-2-mini/
    - https://x.com/QwenAIFans/status/2129234638447194183
    - https://x.com/bnjmn_marie/status/2129364455842804145
    - https://x.com/jasontitus/status/2127879844629500070
---

## What it does

A looped (recurrent-depth) model re-runs a contiguous block of middle layers T times per token, feeding the block's
output back into its input, usually through a small trained "entry" or "mixer" that blends the previous pass with
the state before the block. The claim is extra reasoning depth without new base weights. Community adapters for
DeepSeek-V4.1-Flash and Qwen4-35B-A3B made the idea concrete, and two of the project's engines implemented them.

Both found the same thing from different angles. In dsx, a careful ablation showed that the adapter's gain comes
from the LoRA it carries, not from the second pass, so one pass (or the LoRA merged into the weights) keeps the full
NLL gain at stock speed. In q4x, looping improved perplexity a little at T = 2 but cost 27-40% of decode speed and
did not solve more hard problems. dsx keeps `--loop` as an opt-in and ships the merged overlay; q4x keeps the code
but treats the technique as rejected.

## How it works

**dsx, DeepSeek-V4.1-Flash.** The adapter (`sliderforthewin/Looped-DeepSeek-V4.1-Flash`) runs layers 24-35 twice
(52 layer visits instead of 40). It contains a rank-16 core LoRA on layers 24-35 (attention `wq_a`, `wkv`, `wq_b`,
`wo_a`, `wo_b` and shared-expert `w1`, `w2`, `w3`), the same coda LoRA on layers 36-39, and a gated low-rank entry
that mixes the previous pass output with the pre-layer-24 state where a later pass starts. The adapter has about 35M parameters (a
132 MB download). It was trained for 300 steps (about $44) on the model's own verified, mostly-code answers with a
KL penalty to stock.

dsx runs each token as a list of (layer, pass) visits: layers 0-23 once, 24-35 once per pass, then 36-39. The CPU
expert worker and the aux GPU index handoff slots and deferral parity by visit, and every visit that feeds a pass
entry finishes its deferred experts first. Each later pass keeps its own 128-token sliding-window KV ring, saved and
restored with prompt-cache snapshots; only pre-core layers write the compressed KV and indexer caches (checked at
load). Each LoRA site is two small kernels (down to rank 16, then up and add), and on LoRA visits dsx skips the fused
epilogues of the affected matmuls. Ablation switches: `DSX_LOOP_FOLD=1` drops the stock first pass,
`DSX_LOOP_ABLATE=core,coda,entry` removes parts, `DSX_LOOP_ANCHOR_ONLY=1` makes entries read only the pre-core
state, `DSX_LOOP_ZERO=1` zeroes the adapter (must equal stock at equal placement), `DSX_LOOP_PLAIN=1` loops with
no adapter, `DSX_LOOP_CD=w` applies LoopCD-Hidden on the last pass.

Because the gain is a LoRA, `quant/overlay_gguf.py --lora DIR` reads each of the 8 matrices in layers 24-39 from
DeepSeek's FP8 release, adds `scale * (A B)^T`, and quantizes to Q8_0 in the T16 model's format; `--check` verifies
the quantizer reproduces the base weights byte for byte. The result is a 2.75 GB overlay of 128 Q8_0 matrices served
with `--overlay` and no loop support. The LoRA changes each matrix by 0.1-0.4% of its norm, about one Q8_0 step.

**q4x, Qwen4-35B-A3B.** The `sliderforthewin/Looped-Qwen4-35B-A3B` adapter (Open-Channel v4, a 23.4 MB BF16
sidecar) loops layers 12-27. It adds a rank-128 4-stream `HCWorkspaceEntry` at layer 12 and rank-128
`HCCrossPassMixer`s at the QSA layers 15, 19, 23 and 27. q4x's `loop.cuh` reproduces the reference
`loop_math.py` in FP32 with eps 1e-6 and zero-centred `(1 + w)` RMSNorm, all as `grid (T, 4)`, 256-thread blocks
over D = 2048:

```
loop_workspace_prep:  ns = rmsnorm(s_prev)*(1+w_s); na = rmsnorm(anchor)*(1+w_a)
                      s_scale = rms(anchor)/rms(ns)            # "rms_match"
loop_workspace_apply: out = anchor + gs*(ns*s_scale - anchor) + gm*(delta*d_scale)
                      d_scale = rms(anchor)/rms(delta)         # delta_rms_match
loop_mixer_apply:     x = (1+dk)*x + gamma*(delta * rms(x)/rms(delta))
loop_cd_hidden:       h = m + omega*(m - m_ref); m = h * rms(m)/rms(h)   # LoopCD, ratio-preserving
```

RMS matching keeps the residual-stream scale stable across passes so later layers see inputs of the scale they
were trained on. Every looped layer needs its own state per pass: GDN states go from 30 to 42 (T = 2) or 54 (T = 3)
and QSA caches from 10 to 14 or 18, all included in batched speculative rollback and prefix snapshots.
`MAX_GRAPH_LAYERS` was raised to 128 for the dual-GPU CUDA graphs.

**Why only the window rings duplicate (DeepSeek V4.1).** Layers 0-20 own the compressed MLA KV cache and the
indexer keys (dsx's `kv_sources`); layers 21-39 only read layer 20's compressed cache plus their own 128-token
sliding-window ring. A loop confined to layers 24-35 therefore needs one extra 128-token window ring per pass (about
0.8 MB per sequence in FP8 across 12 layers per the adapter's design notes), not a second long-context cache, and any
loop window in dsx must stay inside layers 21-39. Index-source layers 24, 28 and 32 re-run the indexer with each
pass's own queries. Engines that ship looped models (vLLM's Inkling 2 and `dsv41_loop` plugin, NInfer "per visit",
llama.cpp's open Ouro PR [#29823](<https://github.com/ggml-org/llama.cpp/pull/29823>)) all keep KV per pass per looped layer, and the session-cache key must include the
pass count and the adapter.

## Why it fits the hardware and the model

On these boxes decode is bound by weight and expert reads, so each extra pass over a 12- or 16-layer block adds
close to that block's share of step time: 40 -> 52 layer visits cost dsx 25%, and 40 -> 56 / 72 effective layers
cost q4x 27% / 40% of Rust-code decode. Nothing on the hardware side makes a second pass cheap. The only way the
loop pays is a quality gain larger than a LoRA of the same size would give, and neither engine measured one.

## Results

dsx, teacher-forced decode on 2 x 1,023 held-out tokens, T16 model on 2x RTX 3090, fixed expert placement
(`--main-gb 13.0`, `DSX_ADAPT=0`, deferral off):

| setup | NLL | change | KL vs FP8 | decode tok/s |
|---|---:|---:|---:|---:|
| stock | 2.1380 | | 0.2046 | 17.05 |
| loop, 2 passes (as designed) | 2.0683 | -0.070 | 0.1952 | 12.78 |
| 1 pass, whole adapter (`DSX_LOOP_FOLD=1`) | 2.0670 | -0.071 | 0.1957 | 16.62 |
| 1 pass, entry off | 2.0678 | -0.070 | 0.1961 | 16.64 |
| 1 pass, coda LoRA off | 2.0807 | -0.057 | 0.1923 | 16.73 |
| 1 pass, core LoRA off | 2.1095 | -0.029 | 0.1976 | 16.91 |
| coda LoRA only | 2.1141 | -0.024 | 0.1984 | 16.88 |
| merged overlay, no `--loop` | 2.0653 | -0.073 | 0.1969 | 16.99 |
| training-free loop, 2 passes (`DSX_LOOP_PLAIN=1`) | 2.2370 | +0.099 | 0.3096 | 12.98 |
| training-free loop, 3 passes | 2.4125 | +0.275 | 0.5092 | 10.49 |

The adapter's -0.070 NLL is a 3.3% drop. One pass gets all of it at a 2.5% speed cost at fixed placement, against
25% for the designed two-pass loop. Three passes, `DSX_LOOP_CD` (LoopCD-Hidden) and an earlier adapter checkpoint
added nothing measurable.

dsx at serving settings (defer rank 3, FP8 Engram projections, adaptive residency; server measures 512 generated
tokens after a 49-token and a 9,564-token prompt):

| setup | NLL | eval tok/s | server tok/s | first token, 9.6K prompt |
|---|---:|---:|---:|---:|
| stock | 2.1517 | 34.85 | 35.67 | 12.25 s |
| merged overlay | 2.0827 | 34.94 | 35.34 | 12.22 s |
| `--loop`, 1 pass | 2.0847 | 32.89 | 33.40 | 12.23 s |
| `--loop`, 2 passes | 2.0865 | 26.15 | 26.40 | 14.42 s |

q4x, same `qwen4-35b-a3b-amalgam.q4x` (5.2 bpw EXL3 trellis + Q8_0, NVFP4 KV) on 2x RTX 3090:

| arm | teacher-eval PPL (7,418 positions) | Rust tok/s (DFlash2 accept) | ms/step | GPU0 VRAM at 512K |
|---|---:|---:|---:|---:|
| stock T = 1 | 10.658 | 301.5 (3.83) | 12.4-12.7 | 17.3 GiB |
| T = 2 | 10.337 | 220.3 (3.68) | 16.7-17.0 | 19.2 GiB |
| T = 3 | 10.496 | 181.4 (3.85) | 21.0-21.2 | 21.1 GiB |
| T = 3 + LoopCD 0.15 | 10.339 | 166.8 (3.50) | 21.0 | 21.1 GiB |

q4x paired micro-eval, 5 new machine-graded problems, `reasoning_effort = xhigh`, 65,536-token cap, seed 42: stock
3/5 in 535.2 s, T = 3 3/5 in 1,145.2 s (2.14x wall time, +6.9% tokens). T = 3 solved the digit-DP problem stock
missed and failed the coupon-Dijkstra problem stock solved. DFlash2 acceptance stayed flat at 3.7-3.85 tokens per
step.

**Pre-build estimate and the CPU-reference gate (dsx, 2026-12-03).** Before any GPU code, the research note priced
T = 2 at 40 -> 52 layer visits (x1.30) plus about 34% more routed-expert bytes, because the T16 model gives layers
20-39 more bits and layers 24-35 hold about 34% of routed expert bytes; it predicted decode near 33 / 1.30-1.34, about
24-26 tok/s, and prefill near 0.75x. The serving-setting measurement later landed at 26.15 tok/s from 34.85 (0.75x).
The note also set a pre-registered bar: the loop state (two-pass minus anchor-only) must be worth at least 0.01
nats per token with a confidence interval excluding 0. The first run used the CPU reference (`dsx ref-eval`, T16 GGUF
on the test machine), after gating that T = 2 with the adapter zeroed is bit-identical to stock over 16 positions. On 256
held-out web-text positions plus 2 x 160 post-cutoff code positions, with 95% bootstrap intervals over 16-token
blocks:

| arm (CPU reference) | web NLL | dNLL [95% CI] | KL vs FP8 | code NLL | dNLL [95% CI] | s/token |
|---|---:|---|---:|---:|---|---:|
| stock | 2.4167 | | 0.1341 | 2.4584 | | 2.40 |
| r300, T = 2 | 2.3650 | -0.052 [-0.106, -0.007] | 0.1265 | 2.3799 | -0.079 [-0.159, -0.009] | 3.08 |
| r250, T = 2 | 2.3592 | -0.058 [-0.113, -0.010] | 0.1256 | 2.3856 | -0.073 [-0.150, -0.007] | 3.08 |
| anchor-only, T = 2 | 2.3684 | -0.048 [-0.092, -0.011] | 0.1267 | 2.3975 | -0.061 [-0.135, +0.003] | 3.08 |
| r300, T = 2 + LoopCD 0.3 | 2.3591 | -0.058 [-0.118, -0.004] | 0.1280 | | | 3.08 |
| r300, T = 3 | 2.3546 | -0.062 [-0.123, -0.012] | 0.1267 | | | 3.79 |

Loop state (r300 minus anchor-only) was -0.003 [-0.024, +0.010] on web text and -0.018 [-0.046, +0.002] on code, so
the bar was not met, which is what sent the GPU work toward the fold and ablation arms in the tables above.

## Tradeoffs and pitfalls

- **The adapter's design hides where the gain comes from.** It applies the core LoRA only from the second pass, so
  "loop on" and "LoRA on" are the same switch. Ablate passes and LoRA separately before crediting depth. An earlier
  CPU-reference "anchor-only" run had already been a single LoRA pass plus a discarded one.
- **Pin expert placement in every A/B.** The adapter's 140 MB on GPU0 displaced 23 resident experts; CPU and GPU
  expert kernels round differently, and placement alone moves NLL by about 0.02 on 256 tokens, the same size as
  some ablation effects. Under adaptive residency the single pass ran 5-6% slower than stock for this reason.
- **Training-free looping hurts.** Repeating layers on their own output raised dsx NLL by 0.10 (2 passes) and 0.28
  (3 passes); arXiv [2605.23872](<https://arxiv.org/abs/2605.23872>) reports the same direction.
- **Likelihood is not task quality.** dsx measured 2,046 tokens of web text against FP8 outputs; the merged overlay
  moved a long agentic window 0.25 nats further from FP8 (KL 0.916 -> 1.168), because the adapter was trained on
  mostly-code math answers. The adapter card's LiveCodeBench v6 gain (25/33 -> 28/33, one seed, different
  infrastructure for the two runs) was not reproduced.
- **Memory and chunking.** Extra per-pass state cut q4x's GPU0 context budget (1M -> 512K at T = 3), and dsx's two-pass
  decoder cone needs `--chunk >= 3968` for prompts longer than one chunk (stock 2,432).
- `--loop` in dsx does not work with `--dspark` and needs the CPU expert worker (a GGUF model).
- At n = 5 with one seed, a 3/5 vs 3/5 tie with one swap each way says nothing either way; the 2.14x wall time is
  the solid number.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Relaxed Recursive Transformers: Effective Parameter Sharing with Layer-wise LoRA](<https://arxiv.org/abs/2410.20672>)
- [Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach](<https://arxiv.org/abs/2502.05171>)
- [Skip a Layer or Loop it? Test-Time Depth Adaptation of Pretrained LLMs](<https://arxiv.org/abs/2507.07996>)
- [Mixture-of-Recursions: Learning Dynamic Recursive Depths for Adaptive Token-Level Computation](<https://arxiv.org/abs/2507.10524>)
- [Scaling Latent Reasoning via Looped Language Models](<https://arxiv.org/abs/2510.25741>)
- [Teaching Pretrained Language Models to Think Deeper with Retrofitted Recurrence](<https://arxiv.org/abs/2511.07384>)
- [Training-Free Looped Transformers](<https://arxiv.org/abs/2605.23872>)
- [Decoding Looped Transformers Better for (Almost) Free](<https://arxiv.org/abs/2610.02185>)
- [Scaling Looped MoE Language Models under Matched Budgets: Information Flow and Parameter Allocation](<https://arxiv.org/abs/2611.34276>)
- [Looped DeepSeek-V4.1: Making a 552B Frontier Model Smarter and Faster (and Rescuing 1.75-Bit Local Macs)](<https://blog.tiltastech.com/projects/looped-deepseek-v41-recurrent-depth/>)
- [Qwen 4 Is Looped! (Updated Dec 7: What Held Up in Our Controlled Re-Test)](<https://blog.tiltastech.com/projects/looped-qwen4-35b-recurrent-depth/>)
- [beamivalice/sushi](<https://github.com/beamivalice/sushi>)
- [feat(dsv41): recurrent-depth looped decoder (--loop, --loop-depth 1..8, LoopCD-Hidden, DSpark & joined rows)](<https://github.com/beamivalice/sushi/pull/280>)
- [model : add support for Ouro (ByteDance looped LM)](<https://github.com/ggml-org/llama.cpp/pull/29823>)
- [iamwavecut/ninfer-all](<https://github.com/iamwavecut/ninfer-all>) — [Citation 1](<https://github.com/iamwavecut/ninfer-all/>), [Citation 2](<https://github.com/iamwavecut/ninfer-all/blob/master/docs/looped-qwen.md>)
- [jasontitus/dsv41-loop-eval](<https://github.com/jasontitus/dsv41-loop-eval>)
- [jasontitus/loopedqwen](<https://github.com/jasontitus/loopedqwen>)
- [jasontitus/loopedqwen-next](<https://github.com/jasontitus/loopedqwen-next>) — [Citation 1](<https://github.com/jasontitus/loopedqwen-next>), [Citation 2](<https://github.com/jasontitus/loopedqwen-next/blob/main/docs/SUSHI_QWEN4_35B.md>)
- [jasontitus/mlx-stq-trainer](<https://github.com/jasontitus/mlx-stq-trainer>) — [Citation 1](<https://github.com/jasontitus/mlx-stq-trainer>), [Citation 2](<https://github.com/jasontitus/mlx-stq-trainer/blob/main/docs/LOOP_PROGRESS_2026-11-30.md>), [Citation 3](<https://github.com/jasontitus/mlx-stq-trainer/blob/main/docs/LOOP_R5_REVIEW_AND_PLAN.md>), [Citation 4](<https://github.com/jasontitus/mlx-stq-trainer/blob/main/vllm_loop/DESIGN.md>), [Citation 5](<https://github.com/jasontitus/mlx-stq-trainer/blob/main/vllm_loop/dsv41_loop/math_ops.py>)
- [mcleish7/retrofitting-recurrence](<https://github.com/mcleish7/retrofitting-recurrence>)
- [GaelicThunder/DeepSeek-V4.1-Flash-1017-Kalibrated-Loop](<https://huggingface.co/GaelicThunder/DeepSeek-V4.1-Flash-1017-Kalibrated-Loop>)
- [WaveCut/Looped-DeepSeek-V4.1-Flash-Adapter-NInfer-all](<https://huggingface.co/WaveCut/Looped-DeepSeek-V4.1-Flash-Adapter-NInfer-v3>)
- [dnhkng/RYS-XLarge](<https://huggingface.co/dnhkng/RYS-XLarge>)
- [sliderforthewin/Looped-DeepSeek-V4.1-Flash](<https://huggingface.co/sliderforthewin/Looped-DeepSeek-V4.1-Flash>)
- [sliderforthewin/Looped-Qwen4-35B-A3B](<https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B>)
- [Introducing Inkling 2 Mini](<https://thinkingmachines.ai/news/inkling-2-mini/>)
- [Post by @QwenAIFans](<https://x.com/QwenAIFans/status/2129234638447194183>)
- [Post by @bnjmn_marie](<https://x.com/bnjmn_marie/status/2129364455842804145>)
- [Post by @jasontitus](<https://x.com/jasontitus/status/2127879844629500070>)

## Related techniques

- [Weight-edit overlay GGUF carrying only changed dense tensors](<../serving-system/dense-weight-edit-overlay-gguf.md>)
- [Runtime writer, output head and attention overlays](<../serving-system/runtime-low-rank-model-overlays.md>)
- [Reference parity for LoRA adapters and runtime weight overlays](<../methodology/adapter-overlay-reference-parity.md>)
- [Memory-placement (L2 slice / pad) noise model for small-shape timing](<../methodology/memory-placement-timing-noise.md>)
- [Teacher-logit KL / top-1 / PPL quality gate against stored top-k teacher log-probs](<../methodology/teacher-logit-kl-quality-gate.md>)
- [Teacher-forced, fixed-placement A/B for numerics-changing changes](<../methodology/teacher-forced-ab-decode-timing.md>)

<!-- END GENERATED REFERENCES -->
