---
id: per-expert-hessian-shrinkage-to-layer-hessian
name: Per-expert Hessians shrunk toward the layer-shared Hessian
category: quant-calibration
secondary_categories:
  - moe
  - quant-weights
summary: "Blend each expert's empirical Hessian with a layer average weighted by a pseudo-count. Tune that count alongside damping on held-out activations, especially when routing yields about as many samples as input dimensions."
hardware:
  - RTX 3090 (sm_86)
hardware_features: []
model_features:
  - MoE with Zipf-like routing (256 experts in Qwen4-35B-A3B, 384 top-6 in DeepSeek-V4.1)
  - per-expert token counts far below input dimension for rare experts
models:
  - Qwen4-35B-A3B
  - DeepSeek-V4.1-Flash-1017
  - DeepSeek-V4.1-Flash-1214
bottleneck: quality
related:
  - per-expert-gptq-routing-weighted-down-hessian
  - per-expert-hessians-from-stored-activations
  - layer-streamed-calibration-forward
  - rare-expert-calibration-coverage-topup
  - hessian-damping-ldlq-calibration-transfer
  - exl3-qtip-trellis-quant
  - held-out-calibration-transfer-diagnostics
projects:
  - project: q4x
    status: default
    date: 2026-12-11
    result: "At 5.20 bpw and 24.51 GB, increasing the pseudo-count and damping together lowered Prose+Long KL from 0.02064 to 0.01892. Top-1 agreement fell from 95.79% to 95.52%."
  - project: q4x
    status: default
    date: 2026-12-03
    result: 2.50x lower H-weighted proxy error than a layer-shared Hessian (0.000138 vs 0.000345 on L09
      gate_up)
  - project: dsx
    status: default
    date: 2026-12-17
    result: "DeepSeek-V4.1-Flash-1214 T16 (715K calib4 tokens, 4x RTX 5090): count-adaptive Empirical-Bayes shrinkage alpha_gu=256 toward H1_shared for gate/up + alpha_dn=32 count-adaptive isotropic ridge for expert-private SwiGLU down_proj, paired with OOD-tuned sigma_gu=0.25/sigma_dn=0.30 and eval2-tuned down gains, cut untouched held-out Lucebox KL -12.5% vs 1017 T16 v1 at identical 141 GB body size (0.1714 / 81.83% IQ4_NL; 0.1704 / 81.74% Q6_K; disjoint eval2 0.1142 / 92.23% IQ4_NL, 0.1105 / 92.42% Q6_K)"
  - project: dsx
    status: rejected
    date: 2026-10-20
    result: "Blend strengths 0.05 and 0.2 on layers 0-5: under 1% held-out error gain vs v4b; dropped"
lineage:
  origin: Blending expert Hessians toward the layer's pooled Hessian (optionally router-probability
    weighted) was brought into dsx from MoEQuant (arXiv 2505.03804) by research agents. q4x's
    empirical-Bayes pseudo-count form has no cited source in its code or transcript; it is standard
    Bayesian shrinkage of a covariance estimate toward a pooled prior.
  credit:
    - MoEQuant authors
    - dsx
    - q4x agent sessions
  confidence: medium
  source_urls:
    - https://arxiv.org/abs/2505.03804
---

## What it does

Per-expert Hessians describe what each expert actually sees, but they are estimated from only the tokens routed to
that expert. In DeepSeek-V4.1 with 160 x 2,048 calibration tokens over 384 experts top-6, the average expert gets
about 5,000 tokens, fewer than gate/up's 5,120 input dimensions, so most gate/up Hessians are rank-deficient and rare
experts are far worse. GPTQ or LDLQ then tunes those experts to noise. The layer's pooled Hessian over all tokens is
well conditioned but describes the average token. Shrinkage interpolates: each expert's estimate is pulled toward the
pooled one, strongly when the expert saw few tokens and hardly at all when it saw many.

## How it works

q4x's form (`load_layer_hessians` in `quant/quantize_trellis.py`) is an empirical-Bayes posterior mean with `alpha`
pseudo-tokens of prior:

```
H_eff[e] = (H_sum[e] + alpha * H_shared_mean) / (count[e] + alpha)      # alpha_shrink = 32 (v1) or 256 (v2)
```

`H_sum[e]` is the unnormalized sum `sum x x^T` over tokens routed to expert e and `count[e]` their number;
`H_shared_mean` is the pooled layer Hessian divided by its token count (`H1_shared / n_tokens` for gate_up,
`H2_shared / total_hits` for down). The result is a mean covariance per expert. An expert with 0 tokens gets exactly
the shared Hessian; one with 3,200 tokens uses 99% local data at alpha 32 and 92.6% at alpha 256. The same formula applies to `H1` (gate_up input, [2048,
2048]) and `H2` (down input, [512, 512]).

Collection (`quant/calibrate.py`) streams 65,536 tokens through Qwen4-35B-A3B one layer at a time on GPU0 (under 10 GB
VRAM), groups routed tokens per expert with `argsort` (much faster than `one_hot` at T = 16,384), accumulates
`H1[e]`, `H2[e]`, `H1_shared`, `H2_shared` and counts, and saves packed upper-triangle fp32 per layer.

dsx's form (`--h-shrink alpha`, 2026-10-20) added `alpha * n_e * H_pool` to each expert's gate/up Hessian, with
`H_pool` the layer's pooled input Hessian over fit tokens: a fixed-fraction blend rather than a count-adaptive one.
MoEQuant also weights tokens by router probability when pooling; dsx listed that as an option but did not test it.

## Why it fits the hardware and the model

This matters exactly when routing is skewed and calibration is short relative to the input dimension, which is the
normal case for MoE quantization on a budget: the long tail of experts gets tens to hundreds of tokens. Shrinkage needs
no new data and almost no compute, only one extra pooled Hessian per layer. It does not help if the quantizer is
already heavily damped, since damping is itself a shrinkage toward a scaled identity.

## Results

| Project | Test | Result |
|---|---|---|
| q4x (Qwen4-35B-A3B, 2026-12-03) | per-expert with alpha = 32 vs one layer-shared Hessian, L09 gate_up | H-weighted proxy error 0.000138 vs 0.000345 (2.50x lower) |
| dsx (DeepSeek-V4.1-Flash-1214, 2026-12-17) | Empirical-Bayes `alpha_gu=256` (`H1_shared`) + `alpha_dn=32` isotropic ridge (`down_proj`), paired with `sigma_gu=0.25/sigma_dn=0.30` | Held-out Lucebox KL `0.1714` / `81.83%` (`IQ4_NL`, -12.5% vs v1 `0.196`) and `0.1704` / `81.74%` (`Q6_K`); disjoint `eval2` `0.1142` (`IQ4_NL`) / `0.1105` (`Q6_K`) |
| dsx (DeepSeek-V4.1, 2026-10-20) | `--h-shrink` 0.05 and 0.2 on layers 0-5 vs v4b, held-out error | under 1% gain; option dropped |

### Expert-private `down_proj` ridge in `dsx` (1214 T16)

For `DeepSeek-V4.1-Flash-1214` (715K `calib4` tokens, 384 experts top-6), `dsx` adopted count-adaptive Empirical-Bayes shrinkage in `t16_qworker.py` while differentiating `gate/up` from `down_proj`:
- **`gate`/`up` (`H1_eff`):** `(H1 + alpha_gu * H1_shared) / (n_fit + alpha_gu)` (`alpha_gu = 256.0`), falling back to `H1_shared` instead of `I` when `n_fit == 0` (eliminating the hard `--min-fit` cliff).
- **`down_proj` (`H2_eff`):** Because each expert's SwiGLU intermediate basis is expert-private rather than shared across experts, `dsx` shrinks toward a count-adaptive isotropic ridge `(H2 + alpha_dn * (trace(H2)/(n_fit*d)) * I) / (n_fit + alpha_dn)` (`alpha_dn = 32.0`).

Stabilizing rare experts via Empirical-Bayes shrinkage was what unlocked lowering `sigma_reg` from `2.0` to `0.25/0.30` without rare-expert blowup (cutting L5 OOD error by -20.6% raw / -13.1% post-gain).

The December 3 q4x comparison is against a shared Hessian, not against unshrunk per-expert Hessians, and it is a proxy error, not
an end-to-end KL; it shows that per-expert curvature matters, not how much the shrinkage itself adds. The dsx agent
concluded that GPTQ's damping (damp 1.0) already handled the thin Hessians. dsx's later finding that its GPTQ experts
lost 1.2-1.7x accuracy from calibration to general text suggests the real issue was overfitting starved Hessians,
which damping, coverage and avoiding error feedback addressed more than blending did.

### Joint shrinkage and damping sweep on Qwen4

At 65,536 tokens and eight routes among 256 experts, an expert receives 2,048 hits on average.
That equals the gate/up input dimension. With this many hits the pooled layer contributes 1.54% at
`alpha = 32` and 11.11% at `alpha = 256`. Sweep this pseudo-count alongside diagonal damping, then
evaluate on unseen activations. The two controls address different errors in the covariance estimate.

q4x increased `(alpha_shrink, sigma_reg)` from `(32, 0.025)` to `(256, 0.5)`. Held-out gate/up error
fell from 0.000541 to 0.000457 at layer 5 and from 0.001168 to 0.000956 at layer 20. Both parameters
changed together, so this comparison cannot attribute the improvement to either one alone.

| Checkpoint | Weight size | Prose+Long KL | Prose+Long top-1 | Six-sequence KL |
|---|---:|---:|---:|---:|
| 5.20 bpw, original | 24.51 GB | 0.02064 | 95.79% | 0.12854 |
| 5.20 bpw, revised | 24.51 GB | 0.01892 | 95.52% | 0.12779 |
| 6.00 bpw, revised | 27.73 GB | 0.02018 | 95.79% | 0.13280 |

The full-model check used INT8 KV, FP32 recurrent state and 7,418 scored positions. Prose+Long
combines factual recall and the long sparse-attention sequence. The 6-bit run recovered some top-1
agreement at an extra 3.22 GB. The revised 5.20 bpw checkpoint had the lowest KL of the three.

## Tradeoffs and pitfalls

- Choose alpha relative to damping. With strong damping, blending adds little (dsx); with light damping, the prior
  carries rare experts (q4x).
- A fixed-fraction blend (dsx) shrinks well-sampled experts as much as rare ones; the count-adaptive form only shrinks
  where data is thin.
- Storage: per-expert Hessians for 40 layers x 256 experts are about 2.3 GB per layer as fp32 upper triangles in q4x;
  at DeepSeek or Qwen3.8-Flash-Next scale they reach hundreds of GB (see [per-expert-hessians-from-stored-activations](<./per-expert-hessians-from-stored-activations.md>)).
- Measure with held-out error on text unlike the calibration set; proxy errors computed with the same Hessians favor
  whichever Hessian they were computed with.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [MoEQuant: Enhancing Quantization for Mixture-of-Experts Large Language Models via Expert-Balanced Sampling and Affinity Guidance](<https://arxiv.org/abs/2505.03804>)

## Related techniques

- [Per-expert GPTQ with a routing-weighted down_proj Hessian](<./per-expert-gptq-routing-weighted-down-hessian.md>)
- [Exact per-expert Hessians built on demand from stored activations](<./per-expert-hessians-from-stored-activations.md>)
- [Layer-streamed calibration through the reference model](<./layer-streamed-calibration-forward.md>)
- [Routing-aware calibration top-up for rare experts](<./rare-expert-calibration-coverage-topup.md>)
- [Heavy Hessian damping in LDLQ/GPTQ to close the calibration-to-eval transfer gap](<./hessian-damping-ldlq-calibration-transfer.md>)
- [EXL3 / QTIP bitshift trellis quantization (mul1 codebook + Hadamard-128)](<../quant-weights/exl3-qtip-trellis-quant.md>)
- [Held-out calibration transfer and output-shrink diagnostics](<./held-out-calibration-transfer-diagnostics.md>)

<!-- END GENERATED REFERENCES -->
