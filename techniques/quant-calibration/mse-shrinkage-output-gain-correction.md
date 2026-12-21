---
id: mse-shrinkage-output-gain-correction
name: Output-gain correction for MSE-optimal low-bit shrinkage
category: quant-calibration
secondary_categories:
  - quant-weights
  - numerics
summary: MSE-optimal trellis or GPTQ rounding reconstructs weights systematically too small (about
  0.865x at 1.5 bits, 0.929x at 2 bits); multiplying each matrix's per-output scales back up by a
  per-bit-width gain, folded into the stored scales at conversion, removes a bias that otherwise
  compounds through every expert and layer.
hardware:
  - any; measured on 2x RTX 3090 (sm_86) + i7-12700K
  - Apple M5 Ultra
hardware_features: []
model_features:
  - deep residual MoE (40 layers, 6 routed experts per token)
  - per-output-row scales (svh) in the trellis format
models:
  - DeepSeek-V4.1-Flash-1017
  - DeepSeek-V4.1-Flash-1214
  - Mistral-5-Nano-95B-A7B
  - Mistral-5-Flash-422B-A24B
bottleneck: quality
related:
  - t16-trellis-codebook
  - exl3-qtip-trellis-quant
  - held-out-calibration-transfer-diagnostics
  - hessian-damping-ldlq-calibration-transfer
  - noise-injection-error-probes
  - hessian-weighted-group-scale-refit
  - per-expert-scalar-quant-tiers
  - hybrid-gguf-mixed-tensor-recipes
  - rare-expert-calibration-coverage-topup
  - on-gpu-hadamard-lloyd-max-load-quant
projects:
  - project: m5x
    status: default
    date: 2026-12-17
    result: "Apple M5 Ultra (Metal 4.1), on-GPU Hadamard-32 Lloyd-Max weights (Basalt-style per-block L2 energy restoration pow(ww/wr, 0.5*alpha) folded into stored half scales at load time, zero decode overhead): Nano-95B 262K FP32 logits --fast (QH4+MXFP4) RMSE 0.6632 -> 0.6169 (-7.0%, cos 0.9293 -> 0.9394), --turbo (QH4+QH3) RMSE 0.7883 -> 0.7268 (-7.8%, MaxE 6.178 -> 4.927 -20.2%, cos 0.9008 -> 0.9187); Flash-422B --turbo (QH4+QH25) proved bit-width selectivity: uniform u=1.0 regressed RMSE 0.87802 -> 0.89981 (cos 0.7934 -> 0.7886) because 2-bit QH2 over-amplifies noise, whereas selective UNSHRINK (QH4=1.0, QH3=1.0, QH2=0.0 keeping 2-bit pure MMSE) improved RMSE to 0.85498 (cos 0.8026)"
  - project: dsx
    status: default
    date: 2026-12-17
    result: "DeepSeek-V4.1-Flash-1214 T16 (sigma_gu=0.25/sigma_dn=0.30): lower damping eliminated gate/up weight shrinkage — reusing v1's high-sigma gains (gu3=1.13, gu4=1.04) regressed disjoint eval2 KL +48.8% (0.1186 -> 0.1764)! Re-sweeping strictly on eval2 dev split found a sharp optimum at gate/up=1.00, down:2=1.02, down:2.5=1.01 (0.1186 -> 0.1128), baked into svh; untouched Lucebox KL reached 0.1714 (IQ4_NL) / 0.1704 (Q6_K)"
  - project: dsx
    status: default
    date: 2026-10-22
    result: Half-T16 model (T16 layers 0-19 + UD 20-39) Lucebox KL 0.3145 -> 0.2503 (gate/up x1.13) /
      0.2564 (x1.10, top-1 79.1%); full T16 v1 KL 0.194-0.196 at 141 GB
  - project: dsx
    status: rejected
    date: 2026-10-21
    result: Full 1/s correction KL 0.3729 -> 0.3835 (worse); quarter-power (1/s^0.25 per side) 0.3653,
      top-1 74.5%; dropped when dsx moved to Unsloth experts
  - project: dsx
    status: planned
    date: 2026-12-03
    result: unmeasured
lineage:
  origin: Diagnosis and the fold-into-svh fix are original to dsx (DSX Dev 1 and the V2 analysis
    session, 2026-10-21/22). The underlying idea is classical quantization bias correction (Nagel et
    al. 2019; Banner et al. 2019). A per-row refinement fit on activations appears in OsaurusAI's
    JANGHT1.4 release.
  credit:
    - dsx (DSX Dev 1, V2 session)
    - Markus Nagel et al. (Qualcomm AI Research)
    - Ron Banner et al.
    - OsaurusAI (JANGHT)
    - turboderp (exllamav3)
    - Cornell RelaxML (QTIP)
  confidence: high
  source_urls:
    - https://arxiv.org/abs/1810.05723
    - https://arxiv.org/abs/1906.04721
    - https://github.com/Cornell-RelaxML/qtip
    - https://github.com/jesdga95/basalt
    - https://github.com/lxe/m5x
    - https://github.com/turboderp-org/exllamav3
    - https://huggingface.co/OsaurusAI/DeepSeek-V4.1-Flash-1017-JANGHT1.4
---

## What it does

A quantizer that minimizes squared reconstruction error does not return an unbiased estimate of the weights. At low
bit rates the best squared-error answer shrinks toward zero: a small bias costs less than the noise it removes. Per
matrix that is optimal. Across a deep MoE it is not, because the bias has the same sign in every expert of every
layer: each expert's contribution to the residual stream comes out a few percent too small, the shrink compounds over
40 layers x 6 experts per token, and the output distribution flattens. Random rounding errors partly cancel across
experts and layers; a consistent shrink does not.

The fix is a per-output gain that scales each reconstructed matrix back up. In a format that already stores a scale
per output row (`svh` in dsx's T16 trellis format), the gain folds into that scale at conversion time, so it costs
nothing at run time and needs no requantization.

## How it works

Measure the shrink per matrix after quantization with two statistics, both logged by dsx's T16 worker (the tested revision):

- plain gain `<Wq, W> / <W, W>`, which for T16 came out at ~0.865 at K = 1.5 bits and ~0.929 at K = 2, roughly
  `1 - wrel` (the relative weight error), and uniform across experts;
- Hessian-weighted gain `tr(Wq H W^T) / tr(W H W^T)`, which was ~0.965: in the input directions the calibration text
  actually uses the shrink is only 3-4%, but on new text it is 9-11%.

Then pick one gain per (matrix role, bit width) and multiply `svh` by it in the GGUF converter:

```
t16_gguf.py --gain gu:1.5=1.13,gu:2=1.04 OUT PACKDIR BASE_SHARDS...
# ROLE gu = gate and up, down = down projection; K = bit width; G = multiplier on svh
```

dsx chose the gains by a KL sweep on the eval with `DSX_T16_GAIN=gu4=..,dn5=..`, which scales T16 outputs in prefill
without rebuilding. The best gate/up gains were x1.13 at 1.5 bits and x1.04 at 2 bits. The best 1.5-bit correction
(1.13) exceeds the calibration-measured Hessian-weighted shrink, consistent with the shrink being larger on new text.

The principled versions are unbiased scale fitting per output row, or end-to-end tuning of the scales (QTIP's
fine-tuning step). OsaurusAI's JANGHT1.4 fits one gain per output row on calibration activations, `g = argmin ||y -
g * y_hat||^2`, and keeps exact outlier columns; dsx listed that per-row variant as "worth trying" on 2026-12-03 but has
not measured it.

## Why it fits the hardware and the model

The correction exists because of two model properties: many experts summed into one residual stream (so a shared
bias adds coherently) and depth (so it compounds). It matters most at the lowest bit widths, where the MSE-optimal
shrink is largest; at 2 bits gate/up needed only x1.04, and at Q3_K the earlier scalar experts shrank to 0.93-0.95.
It is free on any hardware when the format has a per-output scale; formats without one need a runtime multiply.

## Results

All on Lucebox's DeepSeek-V4.1-Flash-1017 eval (8 x 1,024 tokens against FP8 top-256 log-probs), measured on the test machine
(2x RTX 3090).

| Model | Gain | KL | Top-1 |
|---|---|---|---|
| dsx-ud (UD-IQ1_M experts + dsx dense), reference | - | 0.2694 | 78.9% |
| T16 layers 0-19 + UD layers 20-39 | none | 0.3145 | 76.8% |

### Damping-to-gain coupling pitfall (`dsx` 1214 T16, `sigma_gu = 0.25`)

Optimal output gains are tightly coupled to LDLQ Hessian damping (`sigma_reg`). When `dsx` lowered `sigma_reg` from v1's `2.0` to `0.25 / 0.30` on `DeepSeek-V4.1-Flash-1214`, gate/up weight shrinkage largely vanished — **reusing v1's `gu3=1.13, gu4=1.04` gains severely over-amplified gate/up and regressed `eval2` KL by +48.8%**. Sweeping `DSX_T16_GAIN` strictly on the disjoint `eval2` dev split (8,184 tokens, `IQ4_NL`, keeping Lucebox completely untouched) revealed a sharp optimum on `down` alone:

| `DSX_T16_GAIN` on `eval2` (8,184 tok) | KL ↓ | Top-1 ↑ | Perplexity ↓ |
|---|---:|---:|---:|
| Unscaled (`1.00` all) | `0.118586` | `92.20%` | `2.7148` |
| `gu3=1.05, gu4=1.02` | `0.122183` | `92.02%` | `2.8475` |
| `gu3=1.13, gu4=1.04` (reused v1 gains!) | **`0.176421` (+48.8% worse)** | `90.31%` | `3.0313` |
| **`dn4=1.02, dn5=1.01` (`gu=1.00`, selected)** | **`0.112810`** | **`92.30%`** | `2.7305` |
| `dn4=1.04, dn5=1.02` | `0.114719` | `92.22%` | `2.7726` |

Always re-sweep output gains on a disjoint dev split whenever `sigma_reg` or calibration size changes.
| same | gate/up x1.10 | 0.2564 | 79.1% |
| same | gate/up x1.13 (commit message) | 0.2503 | - |
| full T16 v1 | x1.13 at 1.5 bits, x1.04 at 2 bits | 0.194-0.196 | 80.9-81.4% |

The half-T16 model had 28-37% lower per-expert error than UD's experts and was still worse by KL, at a steady
~+0.002 KL per T16 layer, which is what pointed to a systematic rather than random error. Full T16 v1 at 141 GB beat
dsx-ud (0.272) and matched Maya-S (0.195 at 178 GB), decoding at 34.9 tok/s (36.8 with `--defer-rank 3`) against
dsx-ud's 28.0 on the same box.

An earlier attempt on dsx's scalar GPTQ experts (v4b, 2026-10-21) was a small lever. Those experts shrank their outputs
much more, `<y_hat, y>/<y, y>` = 0.65-0.81 at 2 bits against 0.92-0.99 for UD's experts, and the error pointed against
the expert's mean output. A runtime per-tier gain from calibration held-out shrink (full correction per side: ptq1
1.132, q2_0 1.094, q3_k 1.023) moved v4b's KL from 0.3729 to 0.3835, worse; a quarter-power correction (1/s^0.25 per
side) gave 0.3653 and top-1 74.5%. There, restoring magnitude also amplified a large noise component, and the bigger
problem was that those experts lost 1.2-1.7x accuracy from calibration text to general text.

### Selective per-block L2 `UNSHRINK` on Hadamard-32 Lloyd-Max weights (`m5x` / Basalt, 2026-12-17)

Adapted from `jesdga95/basalt`, `m5x` folds a per-block L2 energy-restoration factor `pow(ww / wr, 0.5 * alpha)` directly into the stored 32-weight block scale during on-GPU load-time Hadamard-32 Lloyd-Max quantization (zero decode overhead). Sweeping against lossless BF16 262,144-vocab FP32 logits on Apple M5 Ultra confirmed the same SNR selectivity rule as `dsx`:

| Model / Mode | UNSHRINK Setting | 262K Logit RMSE ↓ | Max Abs Error ↓ | Cosine ↑ |
|---|---|---:|---:|---:|
| Mistral-5-Nano-95B `--fast` (`QH4` + MXFP4) | `u = 0.0` | 0.6632 | — | 0.9293 |
| Mistral-5-Nano-95B `--fast` (`QH4` + MXFP4) | **`u = 1.0`** | **0.6169 (-7.0%)** | — | **0.9394** |
| Mistral-5-Nano-95B `--turbo` (`QH4` + `QH3`) | `u = 0.0` | 0.7883 | 6.178 | 0.9008 |
| Mistral-5-Nano-95B `--turbo` (`QH4` + `QH3`) | **`u = 1.0`** | **0.7268 (-7.8%)** | **4.927 (-20.2%)** | **0.9187** |
| Mistral-5-Flash-422B `--turbo` (`QH4` + `QH25`) | `u = 0.0` | 0.87802 | 4.7602 | 0.7934 |
| Mistral-5-Flash-422B `--turbo` (`QH4` + `QH25`) | `u = 1.0` all (**rejected**) | 0.89981 (+2.5% worse) | 4.7419 | 0.7886 |
| Mistral-5-Flash-422B `--turbo` (`QH4` + `QH25`) | **Selective (`QH4=1.0, QH3=1.0, QH2=0.0`)** | **0.85498 (-2.6%)** | 4.8749 | **0.8026** |

At 3–4 bits (`QH3`/`QH4`), variance-preserving unshrinking removes systematic attenuation cleanly; at 2 bits (`QH2`), quantization noise is high enough that full L2 unshrinking amplifies noise more than signal, so 2-bit blocks should remain pure MMSE (`alpha = 0.0`).

## Tradeoffs and pitfalls

- Per-expert relative error hides systematic bias. Check a partial-model KL (swap half the layers to the new quant)
  before a full build; that is what exposed this.
- Full 1/shrink over-corrects when the error has a large noise component; only a partial correction helped on the
  scalar quants. Check that the quantized weights are mostly shrunk, not mostly noisy, before applying a full gain.
- dsx chose the T16 gains on the same eval it reports, so the 0.194-0.196 KL is slightly optimistic. Selecting gains
  on an independent set is still open. Fit gains on calibration or a separate dev set, never on the reported eval.
- One number per bit width is crude; per-row gains (JANGHT) risk fitting calibration text.
- The shrink is a property of MSE-optimal decoding in general, so the same fix is a candidate upstream for exllamav3's
  `convert.py`; dsx did not confirm it on stock exllamav3 `mul1` codes.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Post-training 4-bit quantization of convolution networks for rapid-deployment](<https://arxiv.org/abs/1810.05723>)
- [Data-Free Quantization Through Weight Equalization and Bias Correction](<https://arxiv.org/abs/1906.04721>)
- [Cornell-RelaxML/qtip](<https://github.com/Cornell-RelaxML/qtip>)
- [jesdga95/basalt](<https://github.com/jesdga95/basalt>)
- [lxe/m5x](<https://github.com/lxe/m5x>)
- [turboderp-org/exllamav3](<https://github.com/turboderp-org/exllamav3>)
- [OsaurusAI/DeepSeek-V4.1-Flash-1017-JANGHT1.4](<https://huggingface.co/OsaurusAI/DeepSeek-V4.1-Flash-1017-JANGHT1.4>)

## Related techniques

- [T16 16-bit-multiply bitshift-trellis codebook](<../quant-weights/t16-trellis-codebook.md>)
- [EXL3 / QTIP bitshift trellis quantization (mul1 codebook + Hadamard-128)](<../quant-weights/exl3-qtip-trellis-quant.md>)
- [Held-out calibration transfer and output-shrink diagnostics](<./held-out-calibration-transfer-diagnostics.md>)
- [Heavy Hessian damping in LDLQ/GPTQ to close the calibration-to-eval transfer gap](<./hessian-damping-ldlq-calibration-transfer.md>)
- [Noise/error injection probes for KL resolution and error character](<../methodology/noise-injection-error-probes.md>)
- [Hessian-weighted least-squares scale refit after GPTQ/LDLQ](<./hessian-weighted-group-scale-refit.md>)
- [Per-expert scalar quant tiers (ternary PTQ1_0, Q2_0, Q3_K)](<../quant-weights/per-expert-scalar-quant-tiers.md>)
- [Mixed per-tensor GGUF recipes (another publisher's low-bit experts + own high-precision dense)](<./hybrid-gguf-mixed-tensor-recipes.md>)
- [Routing-aware calibration top-up for rare experts](<./rare-expert-calibration-coverage-topup.md>)
- [On-GPU load-time Hadamard-32 Lloyd-Max quantization with asymmetric MoE w13/w2 precision (QH4 / QH25)](<../quant-weights/on-gpu-hadamard-lloyd-max-load-quant.md>)

<!-- END GENERATED REFERENCES -->
