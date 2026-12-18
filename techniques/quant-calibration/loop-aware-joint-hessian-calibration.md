---
id: loop-aware-joint-hessian-calibration
name: Loop-aware joint Hessian calibration for recurrent-depth (looped) transformers
category: quant-calibration
secondary_categories:
  - model-specific
  - quant-weights
summary: "For native looped transformers whose physical layers execute T times per token across
  different depth passes, accumulate a single joint input Hessian H = sum_p X_p^T X_p across all
  loop passes per physical layer before LDLQ/GPTQ or trellis quantization; on Nanbeige4.3-3B (22
  physical x 2 loops = 44 logical layers), EXL3 T16 with 2-loop Hessians cut teacher-logit KL 2.36x
  below Q4_K_M at iso-size (0.01374 vs 0.03236 at 5.0 bpw)."
hardware:
  - RTX 3090 (sm_86)
hardware_features:
  - BF16 forward activation capture
  - damped Cholesky / LDLQ Hessian factorization
model_features:
  - native looped / recurrent-depth layers (22 physical layers run 2x = 44 logical layers)
  - shared physical weights seeing shifted activation distributions per pass
  - Hadamard-128 rotated linear projections
models:
  - Nanbeige4.3-3B
bottleneck: quality
related:
  - t16-trellis-codebook
  - exl3-qtip-trellis-quant
  - trellis-int8-dot-product-gemv
  - looped-recurrent-depth-inference
  - hessian-damping-ldlq-calibration-transfer
  - teacher-logit-kl-quality-gate
  - patch-exllamav3-quantizer-new-trellis
projects:
  - project: nbx
    status: opt-in
    date: 2026-12-09
    result: "Nanbeige4.3-3B, 48 seqs (39,846 rows/physical layer in 47.2 s on RTX 3090), 707-row FP32
      golden eval: T16 k10 (5.007 bpw, 1.971 GB) KL 0.01374 / top-1 95.90% vs Q4_K_M (5.06 bpw,
      1.993 GB) KL 0.03236 / 93.20%; T16 k8 (4.007 bpw, 1.577 GB, -21% body) KL 0.04929 / 93.49%;
      k7 (3.507 bpw) KL 0.07843 / 89.96%; k6 (3.007 bpw) KL 0.15105 / 87.13%"
lineage:
  origin: "Standard second-order GPTQ/LDLQ Hessian formulation extended across recurrent-depth passes
    for weight-tied looped layers; applied to Nanbeige4.3-3B with EXL3/T16 trellis quantization in
    nbx."
  credit:
    - project contributors (nbx)
    - Albert Tseng et al. (QTIP / LDLQ)
    - turboderp (ExLlamaV3)
    - Nanbeige team (Nanbeige4.3-3B)
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2406.11235
    - https://github.com/turboderp-org/exllamav3
    - https://huggingface.co/Nanbeige/Nanbeige4.3-3B
---

## What it does

A native looped (recurrent-depth) transformer reuses each physical layer's weight matrices across multiple passes per
token — for example, Nanbeige4.3-3B runs 22 physical transformer layers twice to form 44 logical layers. Because the
residual stream norm and feature distribution shift between pass 0 and pass 1, a single physical weight matrix `W`
operates on two distinct input distributions `X_0` and `X_1`.

Standard layer-by-layer GPTQ/LDLQ or EXL3/T16 calibration assumes a one-to-one mapping between physical weights and
forward passes. Calibrating on pass 0 alone optimizes `||(W - W_q) X_0||_F^2` and under-weights pass-1 error, which
directly feeds the final logits. Loop-aware calibration accumulates the exact joint Hessian
`H_l = sum_{p=0}^{T-1} X_{l,p}^T X_{l,p}` across all `T` passes of each physical layer before running the second-order
quantizer.

## How it works

1. **Multi-pass activation capture.** Run the calibration set (48 diverse sequences covering code, prose, tool XML,
   and multilingual prompts) through the full `T`-loop BF16 forward pass so every pass sees the true recurrent state
   (including separate per-pass KV caches and any pass-specific norms or embeddings).
2. **Joint Hessian accumulation.** For each physical layer `l` and each projection input site (attention QKV input,
   O-proj input, MLP gate/up input, MLP down input), accumulate in FP64/FP32:
   ```text
   H_l = X_{l,0}^T X_{l,0} + X_{l,1}^T X_{l,1} + ... + X_{l,T-1}^T X_{l,T-1}
   ```
   On Nanbeige4.3-3B (`T = 2`), 48 sequences produce 39,846 calibration rows per physical layer (19,923 tokens x 2
   passes) in 47.2 s on a single RTX 3090.
3. **Damped LDLQ + trellis quantization.** Feed the joint `H_l` directly into the patched ExLlamaV3 T16 (`0x3A2F`,
   Hadamard-128) quantizer. Because Nanbeige4.3-3B's dimensions (`3072`, `6144`, `8192`, `10752`) are all exact
   multiples of 128, no Hadamard padding is required.
4. **Teacher-logit gate.** Evaluate the quantized checkpoint across all `T` loops against an FP32 golden reference
   (mean KL divergence and top-1 agreement across code, long-document, tool-XML, prose, and multilingual prompts).

## Why it fits the hardware and the model

The extra cost is purely offline during calibration (under one minute for a 3B looped model on one RTX 3090), and
inference pays zero runtime overhead because the model still stores one quantized matrix per physical layer. Because
pass-1 errors propagate directly into the output head while pass-0 errors propagate through a second full pass of
nonlinearities, weighting `W`'s quantization error by the sum of squared activations across every pass matches the
true first-order objective `sum_p ||(W - W_q) X_{l,p}||_F^2 = tr((W - W_q) H_l (W - W_q)^T)`.

This applies to any weight-tied or looped architecture (recurrent-depth transformers, Ouro/Huginn-style looped blocks,
shared-weight encoders). It does not replace sequential error propagation if quantization error in pass 0 strongly
shifts pass 1's inputs at very low bitrates (<= 3 bpw).

## Results

nbx on Nanbeige4.3-3B (22 physical x 2 loops = 44 logical layers), 48 calibration sequences (39,846 rows/physical layer,
47.2 s Hessian capture on RTX 3090), evaluated on 707 teacher-eval rows across 5 cases against FP32 golden logits:

| Quantization | Avg bpw | Body Size | Mean KL (lower better) | Top-1 (higher better) | `code_think` KL / top-1 | `long_doc` KL / top-1 | `tool_xml` KL / top-1 |
|---|---:|---:|---:|---:|---|---|---|
| `Q4_K_M` (GGUF baseline) | 5.06 | 1.993 GB | 0.03236 | 93.20% | 0.0153 / 95.8% | 0.0158 / 94.3% | 0.0025 / 100% |
| T16 `k10` (iso-size) | 5.007 | 1.971 GB | **0.01374** (2.36x lower) | **95.90%** (+2.7%) | **0.0056 / 97.4%** | **0.0084 / 96.4%** | **0.00038 / 100%** |
| T16 `k8` (-21% body) | 4.007 | 1.577 GB | 0.04929 | **93.49%** (+0.3%) | 0.0222 / 95.3% | 0.0306 / 94.3% | 0.0038 / 100% |
| T16 `k7` (-31% body) | 3.507 | 1.380 GB | 0.07843 | 89.96% | 0.0415 / 90.6% | 0.0449 / 90.6% | 0.0026 / 98.0% |
| T16 `k6` (-41% body) | 3.007 | 1.184 GB | 0.15105 | 87.13% | 0.0992 / 85.9% | 0.0801 / 91.7% | 0.0333 / 100% |

At iso-size (`5.007` vs `5.06` bpw), joint-Hessian T16 `k10` cuts mean KL 2.36x and lifts top-1 agreement by +2.7
percentage points; at 4.0 bpw (`k8`, 21% smaller body), top-1 still exceeds `Q4_K_M` (`93.49%` vs `93.20%`).

## Tradeoffs and pitfalls

- **Equal-weight sum vs. sensitivity weighting.** Summing `X_0^T X_0 + X_1^T X_1` naturally weights each pass by its
  activation energy (norm squared). If a model has a large scale jump between passes, one pass can dominate `H_l`;
  normalizing per-pass energy or applying Hessian damping guards against starving the quieter pass.
- **No pass-0-only ablation was run.** The nbx receipts measured the joint 2-loop Hessian checkpoints against `Q4_K_M`
  and FP32 golden, not against a pass-0-only T16 baseline, so the isolated delta of pass-1 Hessian terms over pass-0
  alone is unmeasured.
- **Offline capture uses BF16 inputs, not quantized pass-0 outputs.** At 3.0 bpw (`k6`, KL `0.15105`), quantization
  drift from pass 0 enters pass 1 as input shift; sequential quantized-input calibration would likely help most at
  <= 3.5 bpw.
- **230 W board power-cap ALU-vs-HBM crossover on `sm_86`.** Under a 230 W RTX 3090 power cap, HBM stays at `9,501 MHz`
  (`889.5 GB/s` sustained ceiling) while SM clocks throttle to `1,005–1,035 MHz`. Because T16 executes ~26 INT ops per
  128 B (~5× higher INT ALU/byte than `Q4_K_M`'s ~10 INT ops per 256 B), T16 saturates the throttled INT32 pipe and
  runs slower than `Q4_K_M` despite reading `832 MB/step` less at `k8` (`T16 k8` v2 `105.8 tok/s` plain / `215.9 tok/s`
  spec @ `11.57 ms/step` and `T16 k10` `85.4` / `186.3` @ `13.95 ms/step`, vs `Q4_K_M` `138.1 tok/s` plain /
  `253.7 tok/s` spec @ `9.71 ms/step`).

<!-- BEGIN GENERATED REFERENCES -->

## References

- [QTIP: Quantization with Trellises and Incoherence Processing](<https://arxiv.org/abs/2406.11235>)
- [turboderp-org/exllamav3](<https://github.com/turboderp-org/exllamav3>)
- [Nanbeige/Nanbeige4.3-3B](<https://huggingface.co/Nanbeige/Nanbeige4.3-3B>)

## Related techniques

- [T16 16-bit-multiply bitshift-trellis codebook](<../quant-weights/t16-trellis-codebook.md>)
- [EXL3 / QTIP bitshift trellis quantization (mul1 codebook + Hadamard-128)](<../quant-weights/exl3-qtip-trellis-quant.md>)
- [Trellis (T16/EXL3-style) weights decoded to integers and dotted with int8 activations via dp4a/IMMA](<../gemm-gemv/trellis-int8-dot-product-gemv.md>)
- [Looped recurrent-depth inference (repeat a middle layer block T times)](<../model-specific/looped-recurrent-depth-inference.md>)
- [Heavy Hessian damping in LDLQ/GPTQ to close the calibration-to-eval transfer gap](<./hessian-damping-ldlq-calibration-transfer.md>)
- [Teacher-logit KL / top-1 / PPL quality gate against stored top-k teacher log-probs](<../methodology/teacher-logit-kl-quality-gate.md>)
- [Patch exllamav3's quantizer to emit a new trellis format](<../quant-weights/patch-exllamav3-quantizer-new-trellis.md>)

<!-- END GENERATED REFERENCES -->
