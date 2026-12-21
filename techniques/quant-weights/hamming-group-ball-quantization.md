---
id: hamming-group-ball-quantization
name: Importance-weighted Hamming-lattice group-ball quantization
category: quant-weights
secondary_categories:
  - quant-calibration
summary: An experimental importance-weighted Hamming-lattice group-ball quantization was evaluated on Gemma 3 27B against a Q8_0 reference; non-block tensor parity was not recorded for the ball arm.
hardware:
  - Apple M1 Max
hardware_features:
  - Metal
model_features:
  - dense decoder
models:
  - Gemma-3-27B-it
bottleneck: quality
related:
  - two-bit-hadamard-scalar-ls-refit
  - hadamard-rotation-defeats-importance-weighting
  - hessian-weighted-group-scale-refit
projects:
  - project: other:siliquant
    status: experimental
    date: 2026-12-08
    result: "WikiText KL against Q8_0: hA16BG128 0.017873 ± 0.000603 at 4.5018 counted block bpw; decoded Q4_K_M-imat control 0.031029 ± 0.001252 at 4.8060 counted block bpw. Non-block parity for the ball arm is unverified."
lineage:
  origin: SiliQuant group-ball experiment using a Construction-A lattice of the extended Hamming code.
  credit:
    - SiliQuant contributors
  confidence: medium
  source_urls:
    - https://github.com/Moissanite-Labs/siliquant/pull/143
---

## What it does

This experiment applies an importance-weighted Hamming-lattice group-ball quantizer to block weights and evaluates the reconstructed model against a Q8_0 reference. The `hA16BG128:b560s16` arm is an experimental control in a larger rate-distortion study, rather than a measurement of a packed inference kernel. The [preregistration](https://github.com/Moissanite-Labs/siliquant/blob/016bb3bc4645019b4ada8e19ed3ce3a0ec8b88ef/experiments/model-output-gemma-ball-2026-11-23/PREREG-1E-2026-11-24.md) records the arms, controls and changes to scoring placement.

## How it works

The arm uses one ball per 128 weights in the Construction-A lattice of the extended [16,11,4] Hamming code, with a 16-bit scale per group. Its `h` prefix denotes real-imatrix column weighting at power 0.25 before rounding, as specified in the [addendum](https://github.com/Moissanite-Labs/siliquant/blob/016bb3bc4645019b4ada8e19ed3ce3a0ec8b88ef/experiments/model-output-gemma-ball-2026-11-23/PREREG-ADDENDUM-2026-11-24.md). The [pinned runner](https://github.com/Moissanite-Labs/siliquant/blob/15b0964175d458a35b7ba093d7995c81b4364ca6/experiments/model-output-gemma-ball-2026-11-23/run.py) calls the Hamming-ball path without a Hadamard turn; distinct `HBG` arms use an order-8 Hadamard turn. The experiment reconstructs the block matrices into float16 for model scoring; the reported bit rate is the experiment's count for the quantized blocks, not the size of that scoring file or the complete checkpoint. The [raw rows](https://github.com/Moissanite-Labs/siliquant/blob/016bb3bc4645019b4ada8e19ed3ce3a0ec8b88ef/experiments/model-output-gemma-ball-2026-11-23/out/15b0964/gemma-3-27b-it-q8ref/results.jsonl) record 434 matrices and 25,598,361,600 block weights.

## Why it fits the hardware and the model

The comparison studies the quality of compressed block weights on a large dense model. It does not establish a latency, memory-bandwidth, or serving benefit: the ball-arm scoring file contains float16 replacements, and the experiment did not time an integrated packed low-bit kernel.

## Results

On Apple M1 Max, WikiText mean KL against the Q8_0 reference, with reported standard errors:

| Arm | KL ± SE | Counted block bpw | GPU layers |
|---|---:|---:|---:|
| Q4_K_M-imat | 0.034581 ± 0.001272 | 4.8060 | 20 |
| Q4_K_M-imat decoded to 16-bit | 0.031029 ± 0.001252 | 4.8060 | 4 |
| hA16BG128 | 0.017873 ± 0.000603 | 4.5018 | 4 |

The decoded control and hA16 arm share the final scoring placement. The stock row uses a different placement and incurs CPU activation rounding absent from the float16 ball arm; the [experiment report](https://github.com/Moissanite-Labs/siliquant/pull/143) and preregistration describe the controls and out-of-memory amendments. The compared block rates differ.

## Tradeoffs and pitfalls

The ball-arm rows omitted `other_tensors_that_differ`, so non-block tensor parity is unverified even though the imatrix fallback count was zero. This prevents treating the observed difference as a fully isolated quantizer comparison. The 27B transfer gate for hEBG over hZBG was not met: 1.59 combined SE against a prespecified 2.0. The experiment does not establish a runtime speedup or whole-checkpoint storage rate.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Priority 1e results: gemma-3-27b-it Q8_0-reference stratum (in progress, checkpoints)](<https://github.com/Moissanite-Labs/siliquant/pull/143>)

## Related techniques

- [2-bit Hadamard-rotated scalar weights with least-squares scale refit (rejected)](<./two-bit-hadamard-scalar-ls-refit.md>)
- [Hadamard rotation flattens diag(H), defeating imatrix importance](<../quant-calibration/hadamard-rotation-defeats-importance-weighting.md>)
- [Hessian-weighted least-squares scale refit after GPTQ/LDLQ](<../quant-calibration/hessian-weighted-group-scale-refit.md>)

<!-- END GENERATED REFERENCES -->
