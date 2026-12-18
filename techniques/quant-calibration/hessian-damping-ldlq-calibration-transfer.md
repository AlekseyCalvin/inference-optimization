---
id: hessian-damping-ldlq-calibration-transfer
name: Heavy Hessian damping in LDLQ/GPTQ to close the calibration-to-eval transfer gap
category: quant-calibration
secondary_categories:
  - quant-weights
  - moe
summary: Add a large multiple of the mean Hessian diagonal (exllamav3 sigma_reg 1-3 instead of the
  default 0.025) before the LDL factorization, so error-feedback quantizers stop overfitting the few
  thousand calibration tokens each MoE expert sees; on DeepSeek V4.1 it turned T16 trellis experts
  from losing to Unsloth's on new text into beating them by 28-37% at fewer bits.
hardware:
  - any CUDA GPU running the exllamav3 quantizer (dsx used rented RTX PRO 6000 and H100 pods, then
    2x RTX 3090)
  - Apple M3 Ultra (256 GB unified memory, NVMe SSD, Undertow cold-tail GPTQ)
hardware_features: []
model_features:
  - MoE with 384-512 routed experts per layer
  - each expert seeing only ~5-10K calibration tokens (20-140 eval tokens per expert in the test)
  - SwiGLU down_proj Hessians
models:
  - DeepSeek-V4.1-Flash-1017
  - DeepSeek-V4.1-Flash-1214
  - Qwen3.8-Flash-Next
  - Qwen4-35B-A3B
bottleneck: quality
related:
  - held-out-calibration-transfer-diagnostics
  - per-expert-hessian-shrinkage-to-layer-hessian
  - hadamard-rotation-defeats-importance-weighting
  - mse-shrinkage-output-gain-correction
  - exl3-qtip-trellis-quant
  - t16-trellis-codebook
  - depth-and-down-proj-weighted-expert-bit-layout
  - yaqa-kronecker-kl-hessians
  - dual-size-traffic-proportioned-moe-arena
  - metal-mtlio-nvme-moe-expert-streaming
projects:
  - project: dsx
    status: default
    date: 2026-12-17
    result: "DeepSeek-V4.1-Flash-1214 T16 (715K calib4 + Empirical-Bayes alpha_gu=256/alpha_dn=32): 8-point OOD eval2 L5 U-curve sweep showed v1 sigma_reg=2.0 was now over-damped; lowering to sigma_gu=0.25/sigma_dn=0.30 cut OOD raw expert MSE -20.6% (0.09566 -> 0.07591) and post-gain -13.1% (0.08271 -> 0.07188) before the overfit upturn at 0.025 (0.07624); full held-out Lucebox KL 0.1714 (IQ4_NL) / 0.1704 (Q6_K)"
  - project: dsx
    status: default
    date: 2026-10-21
    result: "per-expert eval E_L on Lucebox tokens: layer 5 at 1.67 bpw 0.151 (full H) -> 0.125 (damp 1)
      vs UD-IQ1_M 0.174 at 1.73 bpw (-28%); layer 20 at 2.17 bpw 0.146 -> 0.095 (damp 3) vs UD 0.151
      at 2.23 bpw (-37%); T16 v1 built with sigma_reg 2: KL 0.196"
  - project: qfnx
    status: default
    date: 2026-12-08
    result: carried dsx's sigma_reg 2 into the T16 quant of a 512-expert model calibrated on only 28,932
      tokens, plus a ridge of 8 pseudo-observations toward isotropic input energy; full pack
      KL@top-64 0.007826 vs BF16 (no damping A/B)
  - project: other:undertow
    status: default
    date: 2026-12-12
    result: "Qwen4-35B-A3B Hadamard-128 Q2/Q3 cold NVMe tail calibrated on 3,803 tokens/layer with
      layer-Hessian shrinkage (n0=256): damp=0.01 overfit (in-sample 0.011, held-out 0.092; full
      0%-hot KL 0.264 vs plain MSE 0.215); damp=1.0 beat MSE in every layer (L5 0.042 vs 0.068,
      L20 0.058 vs 0.071, L35 0.037 vs 0.066; 0%-hot KL 0.194) and let hot Q4 share drop 35% -> 7.4%
      with better held-out quality (KL 0.153 vs 0.186, dPPL +0.112 vs +0.363), -26% to -38% SSD
      MB/tok, and +12% to +43.6% cold NVMe decode speed at the same 3.30 GiB RAM"
lineage:
  origin: Hessian damping is standard GPTQ practice (percdamp, a fraction of mean diag added before
    inversion; exllamav3 exposes it as sigma_reg). Diagnosing it as the cause of MoE
    calibration-to-eval transfer loss, and sweeping it 40-120x above the default, is dsx's own
    finding (2026-10-21).
  credit:
    - Elias Frantar et al. (GPTQ damping)
    - turboderp (exllamav3 LDLQ and sigma_reg)
    - Jerry Chee et al. (QuIP, LDLQ)
    - dsx V2 agent and DeepSeek Quant session
    - Nikita Nosov (@nik1t7n, Undertow Apple Silicon cold-tail GPTQ A/B)
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2210.17323
    - https://arxiv.org/abs/2406.11235
    - https://github.com/turboderp-org/exllamav3
    - https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF
    - https://github.com/nik1t7n/undertow
    - https://github.com/nik1t7n/undertow/blob/main/docs/d33_v2_cold_ssd.md
---

## What it does

LDLQ (QuIP's form of GPTQ, used by exllamav3) rounds a weight matrix column block by column block and feeds each
block's error into the remaining columns through the input Hessian `H = X^T X`. With enough tokens that Hessian
describes the real input distribution and feedback is a large win. A routed MoE expert gets only a few thousand
calibration tokens, so its 5,120 x 5,120 Hessian (~26M entries, 13M independent) is low-rank and noisy, and the
feedback fits the calibration text instead of the model.

dsx measured this directly. With exllamav3's default damping (`sigma_reg` 0.025), EXL3 and T16 trellis experts had
3-6x less error than Unsloth's UD-IQ1_M experts on calibration text and roughly double their own error on new
(Lucebox) text, while Unsloth's imatrix-only experts barely moved. Damping the Hessian heavily, `H + sigma * mean(diag H) * I`
with sigma 1-3, gives up some calibration fit and transfers much better.

## How it works

The knob is one number. exllamav3's LDLQ adds `sigma_reg * mean(diag H)` to the diagonal before the LDL
factorization. Its effect interpolates between two extremes:

- sigma -> 0: full LDLQ, maximum use of cross-column correlations, maximum overfit;
- sigma -> infinity: `H` proportional to I, plain Viterbi / RTN with no input information, transfers perfectly but is
  poor.

dsx's sweep (`q_eval.py` Hessian modes) on every 8th expert of layers 5 and 20, scored on calibration held-out and on
Lucebox eval tokens:

| Mode | Meaning |
|---|---|
| `full` | captured H, exllamav3 default sigma_reg 0.025 |
| `dampX` | sigma_reg X (0.1, 1, 3, 10) |
| `diag` | diag(H) only (exllamav3's Hadamard still mixes it) |
| `eye` | H = I |
| `+rs` | each row rescaled by `sum h q w / sum h q^2` |

T16 v1 then used sigma_reg 2 (`T16_SIGMA`, default 2 in `t16_qworker.py`) for every expert with a Hessian; experts
below the chain's `--min-fit` tokens, or never routed, use H = I.

### OOD `sigma_reg` U-curve once rare experts are stabilized (`dsx` 1214 T16)

With larger calibration (`calib4`, 715K tokens) plus Empirical-Bayes count-adaptive shrinkage (`alpha_gu = 256, alpha_dn = 32`), rare experts are no longer rank-starved, so `sigma_reg = 2.0` becomes over-damped. Evaluating `calib4`-quantized L5 experts (16 experts, `K = 1.5/1.5/2`) directly on **100% out-of-domain `eval2` L5 activations** traced a clean U-curve (`ood_raw` / `ood_gain` relative output MSE):

| `sigma_reg` (`alpha_gu=256, alpha_dn=8`) | `ood_raw` | `ood_gain` | `opt_g` |
|---:|---:|---:|---:|
| `2.0` (v1 baseline) | `0.09571` | `0.08274` | `1.1349` |
| `1.5` | `0.09090` | `0.07983` | `1.1232` |
| `1.0` | `0.08629` | `0.07732` | `1.1094` |
| `0.5` | `0.07945` | `0.07349` | `1.0872` |
| **`0.25` (selected `sigma_gu`)** | **`0.07591` (-20.6%)** | **`0.07188` (-13.1%)** | `1.0706` |
| `0.10` | `0.07448` | `0.07179` | `1.0569` |
| `0.025` (overfit upturn) | `0.07624` | `0.07427` | `1.0483` |

Setting `sigma_gu = 0.25, sigma_dn = 0.30` sits squarely in the flat OOD trough before the `0.025` overfit upturn and — paired with re-tuned output gains — dropped untouched held-out Lucebox KL to **`0.1714`** (`IQ4_NL`) / **`0.1704`** (`Q6_K`).

dsx's earlier scalar GPTQ path was already damped at 1.0 x mean diag (`v41_quant.py --damp 1.0`, 100x the GPTQ
paper's 0.01) and still lost 1.2-1.7x on new text; damping it 10x more transferred only a little better at the same
Lucebox error. For scalar grids the codec, not the damping, was the main limit.

qfnx (Qwen3.8-Flash-Next, 512 experts, top-10, 28,932 calibration tokens) inherited sigma_reg 2 and added a second
regularizer in its Hessian builder: `cov = X^T X + alpha * scale * I`, `H = cov / (count + alpha)` with `alpha = 8`
(`--shrink`) and `scale = trace(X^T X) / count / dim`, which is a ridge of 8 pseudo-observations of isotropic,
layer-typical energy; experts with no tokens get an isotropic Hessian.

## Why it fits the hardware and the model

The fix is about the model's sparsity: tokens per expert = total tokens x top-k / experts. For DeepSeek V4.1 that left
~5-10K calibration tokens per expert and only 20-140 Lucebox tokens per expert in the test. A diagonal (5,120 numbers)
is well estimated from that many tokens; a full 5,120-wide covariance is not. Damping keeps the reliable part of H
(the diagonal scale and the strongest correlations) and suppresses the noise. A dense model, where every matrix sees
every calibration token, needs much less damping, which is why q38x kept exllamav3's 0.025.

## Results

The starting point, before any damping (`real-experts-2026-10-21.txt`, E_L calib | eval, every 8th expert):

| Experts | bpw | Layer 5 | Layer 20 |
|---|---:|---|---|
| UD-IQ1_M (imatrix, no feedback) | 1.73 / 2.23 | 0.153 \| 0.174 | 0.148 \| 0.151 |
| EXL3 mul1, full H | 2.00 | 0.049 \| 0.102 | 0.119 \| 0.185 |
| T16, full H | 2.00 | 0.051 \| 0.106 | 0.123 \| 0.194 |
| T16 with 3-bit down, full H | 2.33 | 0.026 \| 0.056 | 0.076 \| 0.120 |

Undamped feedback won calibration text by 3-6x and then roughly doubled on eval text. Each expert's ~5-10K tokens
are enough to estimate 5,120 per-channel importances (what imatrix uses), not a 5,120 x 5,120 interaction matrix.

Per-expert eval-token E_L (sum error energy / sum output energy) from `transfer-2026-10-21.txt`, T16 with half rates:

| Layer, bits (gate/up/down) | bpw | full (0.025) | damp 0.1 | damp 1 | damp 3 | damp 10 | diag | eye | UD-IQ1_M |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 5, 1.5/1.5/2 | 1.667 | 0.1506 | | **0.1250** | 0.1357 | 0.1526 | 0.1871 | | 0.1738 at 1.729 |
| 5, 2/2/2 | 2.000 | 0.1058 | 0.0905 | **0.0825** | 0.0865 | 0.0939 | 0.1085 | 0.1148 | |
| 5, 2/2/3 | 2.333 | 0.0565 | 0.0484 | **0.0456** | | | 0.0682 | 0.0699 | |
| 20, 2/2/2.5 | 2.167 | 0.1462 | | 0.0962 | **0.0949** | 0.0977 | 0.1146 | | 0.1506 at 2.229 |
| 20, 2/2/2 | 2.000 | 0.1944 | 0.1559 | 0.1272 | **0.1251** | 0.1274 | 0.1477 | 0.1389 | |
| 20, 2/2/3 | 2.333 | 0.1204 | 0.0966 | **0.0799** | | | 0.0969 | 0.0935 | |

Eval/calib growth fell from 2.1-2.4x (full, layer 5) to 1.5-1.8x (damp 1-3), and at layer 20 from 1.6x to 1.3-1.4x;
UD's experts sit at 1.0-1.2x. Undamped, both EXL3 mul1 (0.1855) and T16 (0.1944) lost to UD (0.1506) at layer 20.
Damped, T16 beat UD at fewer bits: layer 5 0.125 at 1.67 bpw vs 0.174 at 1.73 (-28%), layer 20 0.095 at 2.17 vs
0.151 at 2.23 (-37%). In the token-weighted relative error the same
file reports, layer 5 at 1.5/1.5/2 went full 0.1664 -> damp 1 0.1345 -> damp 3 0.1438. Damp 10 starts losing. Row rescale (`+rs`) did nothing or hurt (layer 5 2/2/2 full: 0.1058 ->
0.1332), because exllamav3's `refit_scales` already fits the scales. The full T16 v1 build at ~1.9 bpw (141 GB),
quantized with sigma_reg 2, scored KL 0.196 against FP8 on the Lucebox 1017 eval (0.194 in the session summaries and
[local path]), matching Project Maya's 178 GB
codebook build and beating Unsloth UD-IQ1_M (0.275).

**Undertow (Apple Silicon NVMe-bound MoE, Qwen4-35B-A3B, 1,585 held-out tokens across RU/EN/code/math).** Independently confirmed the exact same damping cliff on scalar Hadamard-128 Q2 gate/up + Q3 down (`gs64`, BF16 scale+bias) cold experts calibrated on 3,803 engine-generated tokens per layer with per-expert Hessians shrunk toward the layer Hessian (`n0=256`) and real SwiGLU inputs for `down_proj`. Replacing min-max RTN with MSE clip-search + ALS first halved Q2 weight error (`0.202 -> 0.105`) and cut Q3 error (`0.037 -> 0.028`) in the same bytes (`KL 0.186 -> 0.130` at the 35% hot split). Adding per-expert GPTQ with `damp = 0.01` overfit severely (`in-sample 0.011`, `held-out 0.092`, `0%-hot KL 0.264` vs `0.215` for plain MSE), whereas `damp = 1.0` beat MSE in every tested layer (`L5 0.042 vs 0.068`, `L20 0.058 vs 0.071`, `L35 0.037 vs 0.066`, `0%-hot KL 0.194`). Combined with a balanced multi-domain hot profile, this allowed cutting the Q4 hot share from `35%` to `7.4%` while beating the shipped RTN bundle on held-out quality (`KL 0.153 vs 0.186`, `top-1 86.12% vs 85.43%`, `dPPL +0.112 vs +0.363`), slashing cold SSD traffic by `26-38%` (`223 -> 165`, `200 -> 131`, `108 -> 67 MB/tok` across 768/1024/2048 cache budgets), and raising cold NVMe speed by `+12%..+29%` (`B=1`) and `+25%..+43.6%` (`B=4/8`) at unchanged `3.30 GiB` RSS. Pushing further to Q2 `down_proj` (`fmt 2`, `-11.8%` bytes) failed the quality gate (`KL 0.214`, `dPPL +0.326`) and was rejected as default.

## Tradeoffs and pitfalls

- Damping usually raises calibration-set error while lowering eval error (layer 5, 1.5/1.5/2: calib E_L 0.071 full ->
  0.089 damp 3). At layer 20 it lowered both (2/2/2.5: calib 0.092 -> 0.072), a sign that full H was fitting noise
  even there. Choose sigma on out-of-domain tokens, never on calibration held-out.
- dsx chose sigma on per-layer relative output error, not on end-to-end KL; the full-model KL then exposed a separate
  output-shrink bias that needed its own correction (see [mse-shrinkage-output-gain-correction](<./mse-shrinkage-output-gain-correction.md>)).
- Too much damping converges to RTN: damp 10 already loses at layer 5.
- Few eval tokens per expert (20-140 in this test) make per-expert numbers noisy; pool per layer, as the scripts do.
- Web-only Hessians changed error by less than 2%, so the overfit is to the specific tokens, not the domain.
  More diverse calibration text alone does not fix it; dsx's larger calib5 set (~1.18M tokens) scored KL ~0.202 vs
  0.196.
- Projects that came later did not all carry it over: q4x and q38x use exllamav3's default sigma_reg 0.025. q4x
  instead shrinks each expert's Hessian toward the layer-shared Hessian with alpha = 32 pseudo-counts
  ([per-expert-hessian-shrinkage-to-layer-hessian](<./per-expert-hessian-shrinkage-to-layer-hessian.md>)), which regularizes the same starved estimate a different way;
  nobody compared the two on the same model.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers](<https://arxiv.org/abs/2210.17323>)
- [QTIP: Quantization with Trellises and Incoherence Processing](<https://arxiv.org/abs/2406.11235>)
- [turboderp-org/exllamav3](<https://github.com/turboderp-org/exllamav3>)
- [unsloth/DeepSeek-V4.1-Flash-1017-GGUF](<https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF>)
- [nik1t7n/undertow](<https://github.com/nik1t7n/undertow>) — [Citation 1](<https://github.com/nik1t7n/undertow>), [Citation 2](<https://github.com/nik1t7n/undertow/blob/main/docs/d33_v2_cold_ssd.md>)

## Related techniques

- [Held-out calibration transfer and output-shrink diagnostics](<./held-out-calibration-transfer-diagnostics.md>)
- [Per-expert Hessians shrunk toward the layer-shared Hessian](<./per-expert-hessian-shrinkage-to-layer-hessian.md>)
- [Hadamard rotation flattens diag(H), defeating imatrix importance](<./hadamard-rotation-defeats-importance-weighting.md>)
- [Output-gain correction for MSE-optimal low-bit shrinkage](<./mse-shrinkage-output-gain-correction.md>)
- [EXL3 / QTIP bitshift trellis quantization (mul1 codebook + Hadamard-128)](<../quant-weights/exl3-qtip-trellis-quant.md>)
- [T16 16-bit-multiply bitshift-trellis codebook](<../quant-weights/t16-trellis-codebook.md>)
- [Back-half and down_proj-weighted expert bit layout](<./depth-and-down-proj-weighted-expert-bit-layout.md>)
- [YAQA Kronecker-factored full-model-KL Hessians - infeasible for many experts](<./yaqa-kronecker-kl-hessians.md>)
- [Dual-size traffic-proportioned MoE expert arena with per-arena LRU/LFU hysteresis](<../offload-memory/dual-size-traffic-proportioned-moe-arena.md>)
- [Async Metal MTLIO NVMe streaming of cold MoE experts with F_GLOBAL_NOCACHE on Apple Silicon](<../offload-memory/metal-mtlio-nvme-moe-expert-streaming.md>)

<!-- END GENERATED REFERENCES -->
