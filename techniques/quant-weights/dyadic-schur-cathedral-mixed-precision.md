---
id: dyadic-schur-cathedral-mixed-precision
name: Dyadic power-of-two Schur gauge and entry-dominant cathedral mixed-precision
category: quant-weights
secondary_categories:
  - quant-calibration
summary: Search power-of-two channel gauges with Schur error feedback, then allocate five-bit weights to boundary layers and four-bit weights to interior language projections.
hardware:
  - NVIDIA H200
hardware_features:
  - GPU
model_features:
  - multimodal transformer
models:
  - Muse-Glimmer-1.5-30B
bottleneck: quality
related:
  - hessian-weighted-group-scale-refit
projects:
  - project: other:siliglimmer
    status: experimental
    date: 2026-12-20
    result: "Held projection error won on 312/312 matrices against each control; packed payload 4.4927 bpw, with BF16-reconstructed inference."
lineage:
  origin: SiliGlimmer dyadic gauge and cathedral mixed-precision experiment.
  credit:
    - SiliGlimmer contributors
  confidence: medium
  source_urls:
    - https://github.com/Moissanite-Labs/siliglimmer/pull/1
---

## What it does

The `siliglimmer-cathedral-v1` experiment combines per-channel power-of-two scaling, Schur error feedback and a mixed-precision weight layout. It searches the scaling on calibration activations and measures reconstruction on a separate held panel. The [Run 4 receipt](https://github.com/Moissanite-Labs/siliglimmer/blob/7322bfae0b3b424f838141df3a7f6314f766ddd7/receipts/h200-run4-cathedral-7d1bfe96fc/receipt.json), [manifest](https://github.com/Moissanite-Labs/siliglimmer/blob/7322bfae0b3b424f838141df3a7f6314f766ddd7/receipts/h200-run4-cathedral-7d1bfe96fc/cathedral_manifest.json) and [checksums](https://github.com/Moissanite-Labs/siliglimmer/blob/7322bfae0b3b424f838141df3a7f6314f766ddd7/receipts/h200-run4-cathedral-7d1bfe96fc/SHA256SUMS) pin the reported run. The checksum list also names files outside this receipt bundle.

## How it works

For each group of 64 input channels, the codec searches bounded integer powers of two, applying reciprocal scaling to activations and weights. A block covariance estimate guides sequential two-channel rounding with error feedback, and group scales are refitted against BF16 reconstruction loss. In exact arithmetic the reciprocal gauge preserves the linear map; the implementation also checks BF16 scaling and inverse round trips. The gauge is folded into reconstructed weights on loading.

The layout assigns five bits to language projection weights in layers 0, 1, 2, 50 and 51, four bits to the corresponding interior projections, four bits to embeddings and the output head, five bits to selected vision matrices, and BF16 to remaining tensors. This is a specific allocation for the tested model, not a general proof that those layers are optimal.

## Why it fits the hardware and the model

The experiment tests a compact weight representation for a 30B multimodal model on an NVIDIA H200. The packed loader reconstructs BF16 weights before inference, so the packed storage size is not the runtime VRAM footprint and the experiment does not establish a steady-state decode speedup.

## Results

Across 312 held language projections, the dyadic arm had lower projection error on 312/312 matrices against each control. Summed error fell by 23.32% against the per-channel (PC) control, 21.93% against SmoothQuant (SQ), and 16.42% against searched SQ. These are projection-error comparisons with BF16-reconstructed scoring, not end-to-end speed measurements.

The payload was 4.4927 bpw and 16.72 GB; cold reload reported `reload_exact=true`. Against BF16, mean forward KL was 0.05377 nats per token over 16,384 held tokens. In a paired 12-case OCR check, quantised and BF16 each scored 11/12 exact; all 12 paired outputs were identical, all 11 BF16-correct cases were retained, and case 0 was exact for both.

## Tradeoffs and pitfalls

The OCR panel is small and the projection results are specific to the evaluated model and held activations. The BF16 reconstruction adds runtime memory costs. H200 NVML sampling reported 124.54 Hz and 84.03 Wh for an uncontrolled full run covering capture, reload, KL and OCR; it is not controlled steady-state decode energy.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Add 4.477 bpw Muse Glimmer 1.5 dyadic Schur evaluation path](<https://github.com/Moissanite-Labs/siliglimmer/pull/1>)

## Related techniques

- [Hessian-weighted least-squares scale refit after GPTQ/LDLQ](<../quant-calibration/hessian-weighted-group-scale-refit.md>)

<!-- END GENERATED REFERENCES -->
