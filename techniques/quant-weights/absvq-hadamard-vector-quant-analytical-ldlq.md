---
id: absvq-hadamard-vector-quant-analytical-ldlq
name: Universal Gaussian AbsVQ (H_256 + |N(0,1)|^d LUTs) with calibration-free ||W1||^4 and Full-768 Sigma_lat + GH^0.5 Block-LDLQ
category: quant-weights
secondary_categories:
  - quant-calibration
  - moe
summary: "Rotate MoE expert weights by a 256-point Walsh-Hadamard transform (H_256) and quantize 4D/8D subvectors against universal sign-factorized codebooks trained solely on synthetic |N(0,1)|^d Gaussian noise (AbsVQ-4D-256 at 3.0625 bpw / 1 KiB LUT, AbsVQ-8D-256 at 2.0625 bpw / 2 KiB LUT, AbsVQ-8D-16 at 1.5625 bpw / 128 B LUT). Pair with calibration-free ||W1_row||^4 XOR-circulant Hadamard Block-8 LDLQ on W2 (cutting OOD delta-PPL by 54.5% with zero calibration tokens) or shared expert-agnostic Full-768 cross-chunk Sigma_lat LDLQ on W1 plus 16-point Gauss-Hermite GH^0.5 analytical W2 LDLQ (cutting 816-token OOD MeanKL by 48.7% to 0.0569, Top-1 92.52%, GPQA-Diamond 24/30 = 80.0%), fitting a 95B MoE + 3-token MTP + 512K KV into 29.66 GiB on one RTX 5090 at 184-223 tok/s."
hardware:
  - NVIDIA GeForce RTX 5090 (sm_120a)
  - NVIDIA GeForce RTX 4090 (sm_89)
  - Apple M5 Max
hardware_features:
  - L1/SMEM-resident 128 B to 2 KiB unsigned codebook LUTs
  - 256-point Fast Walsh-Hadamard Transform (H_256)
  - FP16 group-256 block scales
  - autotuned split-K rotated MoE GEMV
model_features:
  - routed MoE with shared low-rank latent input (768 -> 4096 -> 768, 512 experts/layer, top-8)
  - clamped ReLU^2 expert activation
  - native OCP MXFP4 source weights
models:
  - Mistral-5-Nano-95B-A7B
  - NemoChonk-Nano-95B-A7B-Preview
bottleneck: VRAM capacity
projects:
  - project: other:siphon
    status: default
    date: 2026-12-19
    result: "Mistral-5 / NemoChonk-Nano-95B-A7B on NVIDIA GeForce RTX 5090 (32 GB, sm_120a) and Apple M5 Max (128 GB Metal): v1 data-free AbsVQ (29.45 GiB VRAM) 816-tok OOD MeanKL 0.1107 / Top-1 86.52% / PPL 3.3266 (+12.30%); v2 data-free ||W1_row||^4 Hadamard Block-8 LDLQ on early W2 (29.66 GiB) MeanKL 0.0992 / Top-1 88.85% / PPL 3.1191 (+5.30%, -54.5% delta-PPL); V3 Full-768 Sigma_lat LDLQ on W1 + 26-block GH^0.5 analytical LDLQ on W2 + zero 1.5-bit layers (29.66 GiB VRAM) MeanKL 0.0569 / MaxKL 0.9750 / Top-1 92.52% / Top-5 99.88% / GPQA-Diamond 24/30 (80.0%, vs native 53 GiB 23/30 = 76.7%) at 184.3 tok/s plain and 188-223 tok/s 3-tok MTP (512K UVA KV, 1.90 s cold load)."
  - project: other:siphon
    status: opt-in
    date: 2026-12-19
    result: "V3 1M-context recipe (5090-1m-v3-g256, 26.28 GiB VRAM on RTX 5090): 816-tok OOD MeanKL 0.0950 / Top-1 88.97% / GPQA-Diamond 21/30 (70.0%) at 180.5-240 tok/s; V3 24 GB recipe (24g-v3-g256, 23.10 GiB VRAM): OOD MeanKL 0.1594 / Top-1 86.76%."
lineage:
  origin: "Combines QuIP#-style Walsh-Hadamard incoherence rotation (Tseng et al., arXiv 2402.04396) and QTIP/LDLQ error-feedback quantization (Tseng et al., arXiv 2406.11235) with sign-factorized unsigned Gaussian vector codebooks (AbsVQ), calibration-free ||W1_row||^4 XOR-circulant Block-8 LDLQ, and shared-latent Full-768 Sigma_lat + Gauss-Hermite GH^0.5 analytical LDLQ developed in Siphon + Laminar."
  credit:
    - "Tseng et al. (QuIP#, QTIP, LDLQ)"
    - "Siphon and Laminar contributors"
  source_urls:
    - https://arxiv.org/abs/2402.04396
    - https://arxiv.org/abs/2406.11235
    - https://github.com/hxyulin/siphon-engine
    - https://github.com/hxyulin/laminar
    - https://huggingface.co/hxyulin/NemoChonk-Nano-95B-A7B-Siphon-5090
    - https://huggingface.co/hxyulin/NemoChonk-Nano-95B-A7B-Siphon-5090-1M
    - https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview
  confidence: high
related:
  - codebook-screening-gaussian-rd-bound
  - on-gpu-hadamard-lloyd-max-load-quant
  - hessian-damping-ldlq-calibration-transfer
  - exl3-qtip-trellis-quant
  - hadamard-128-expert-rotation
  - uva-nvfp4-host-sparse-kv-and-hybrid-swa-kv
---

## What it does

Fitting a 95B-parameter sparse MoE (`NemoChonk-Nano-95B-A7B`, 28 MoE layers x 512 experts = 14,336 routed experts, ~58 GiB native MXFP4) into a single 32 GB consumer GPU requires compressing routed experts to ~2.0-2.6 bits per weight (bpw). Standard per-expert GPTQ/LDLQ fails badly at this expert count because each of the 14,336 experts sees too few calibration tokens to estimate a full input Hessian without overfitting, while uniform scalar 2-bit grids leave substantial rate-distortion gap on the table.

**AbsVQ + Analytical Hadamard Block-LDLQ** solves both sides of the problem:

1. **Universal zero-calibration unsigned Gaussian vector codebooks (`AbsVQ`):** Rotate 256-weight blocks by normalized `H_256` FWHT so coordinates approach i.i.d. `N(0, 1)`, factor out the sign bits, and quantize 4D or 8D magnitude vectors against compact `u8` fixed-point codebooks (`128 B` to `2 KiB`) trained strictly on synthetic `|N(0, 1)|^d` Gaussian noise (zero model data, zero domain bias).
2. **Calibration-free `||W1_row||^4` XOR-circulant Block-8 LDLQ (v2):** For `clamped ReLU^2` `W2`, derive a per-unit diagonal input-energy proxy directly from the `W1` weights alone — zero calibration tokens — and exploit the exact dyadic structure of `H_256 diag(d) H_256` to run Block-8 LDLQ.
3. **Shared-latent Full-768 cross-chunk `Sigma_lat` LDLQ + analytical 16-point Gauss-Hermite `GH^0.5` `W2` LDLQ (V3):** On architectures where all 512 experts share one `768`-dim latent input `h_lat`, capture a single expert-agnostic `768 x 768` covariance `Sigma_lat` (`63 MiB` total across 28 layers), factor it across all three `256`-wide Hadamard chunks (`ch = 2 -> 1 -> 0`) for `W1`, and propagate `Sigma_lat` analytically through `W1` via 16-point Gauss-Hermite quadrature to obtain exact noise-free diagonal `W2` Hessians (`GH^0.5`).

## How it works

### 1. Sign-factorized universal Gaussian codebooks (`AbsVQ`)

After applying the normalized 256-point Walsh-Hadamard transform `H_256` (`H_256 = H_256^T = H_256^-1`, scaled by `1/16`), each 256-weight chunk is split into `d`-dimensional subvectors (`d = 4` or `d = 8`). Each subvector stores a `d`-bit sign mask plus a codebook index into a tiny unsigned `|N(0, 1)|^d` table quantized to `u8` fixed-point (scale `1/64`), sharing one FP16 scale per 256 weights (`g256`):

| Format | Dim `d` | Unsigned LUT entries (bytes) | Effective signed codewords | Payload / 256w | Effective bpw (`g256`) |
|---|---:|---:|---:|---:|---:|
| `AbsVQ-4D-256` | 4 | 256 (1 KiB) | `16 x 256 = 4,096` | 96 B + 2 B scale | `3.0625 bpw` |
| `AbsVQ-8D-256` | 8 | 256 (2 KiB) | `256 x 256 = 65,536` | 64 B + 2 B scale | `2.0625 bpw` |
| `AbsVQ-8D-16` | 8 | 16 (128 B) | `256 x 16 = 4,096` | 48 B + 2 B scale | `1.5625 bpw` |
| `AbsVQ-8D-4096` | 8 | 4,096 (32 KiB) | `256 x 4,096 = 1,048,576` | 80 B + 2 B scale | `2.5625 bpw` |

Sign factorization multiplies the effective codebook cardinality by `2^d` (`256x` in 8D) while keeping the lookup table inside a single 128 B to 2 KiB L1/shared-memory slice, eliminating the register/cache pressure of large signed VQ tables. During encoding, each 256-weight group runs a 9-point multi-start scale search (`[0.82, 0.88, 0.93, 0.97, 1.00, 1.03, 1.07, 1.13, 1.20]`) followed by 2 iterations of closed-form least-squares coordinate descent (`GRID=9, CD=2`). At decode time, the activation vector undergoes one `H_256` FWHT per layer/expert input before the rotated GEMV, so the Hadamard transform is never repeated per weight row.

### 2. Calibration-free `||W1_row||^4` Hadamard Block-8 LDLQ (v2)

In a `clamped ReLU^2` MoE block, `W2` multiplies `x_j = act((W1 h)_j)`. Under isotropic latent input `h ~ N(0, I)`, the pre-activation variance is `||W1_row_j||_2^2`, and for a quadratic nonlinearity `act(z) ~ z^2`, the expected squared input energy scales as:

```text
d_j = E[x_j^2] proportional to ||W1_row_j||_2^4
```

This diagonal proxy `D = diag(d)` requires zero calibration tokens. Better still, in Hadamard-rotated coordinates `H_256 D H_256` is **exact XOR-circulant (dyadic)**:

```text
(H_256 diag(d) H_256)[i, j] = (1 / 16) * (H_256 d)[i XOR j]
```

So building the rotated `256 x 256` damped Hessian (`H_rot = H_256 D H_256 + damp * mean(d) * I`), factoring its lower Cholesky factor `L` in FP64, and inverting each `8 x 8` diagonal block for Block-8 LDLQ error feedback takes microseconds per chunk. Applying this calibration-free Block-8 LDLQ to the early 8 `W2` blocks (`[3, 4, 5, 7, 8, 9, 10, 12]`) gained `+0.42` to `+1.62 dB` true OOD activation SQNR and cut end-to-end OOD delta-PPL by `-54.5%` (`+12.30% -> +5.30%`) with zero calibration data.

### 3. Shared-latent Full-768 cross-chunk `Sigma_lat` + analytical `GH^0.5` LDLQ (V3)

When a small single-pass calibration sweep is allowed (~19,773 tokens on exact native weights, ~2 min on Apple M5 Max), two observations cut OOD KL nearly in half again at **zero runtime cost and identical on-disk format**:

1. **Full-768 cross-chunk `Sigma_lat` LDLQ on `W1`:** Because all 512 experts share the `768`-dim latent input `h_lat`, `Sigma_lat = E[h_lat h_lat^T]` is only `768 x 768` (`63 MiB` across all 28 layers) and 100% expert-agnostic. In `3 x 256` block-Hadamard space (`H_768 = I_3 tensor H_256`), **`66.5%` of `Sigma_lat`'s Frobenius energy lies in the off-diagonal cross-chunk blocks** (`Sigma_01, Sigma_02, Sigma_12`). Factoring the full `768 x 768` rotated Hessian (`lambda = 0.01 * tr / 768`) and propagating quantization error backward across chunks (`ch = 2 -> 1 -> 0`) while retaining independent FP16 `g256` scales per chunk adds **`+2.5` to `+3.5 dB`** true OOD `Sigma_lat`-weighted SQNR (`+0.29` to `+0.51 dB` from cross-chunk coupling alone), lifting `W1 4D-256` to `24.3 dB` and `W1 8D-256` to `18.7 dB`.
2. **Exact analytical `GH^0.5` diagonal LDLQ on `W2`:** Empirical per-expert `W2` Hessians overfit catastrophically across 14,336 experts (OOD correlation `r = 0.0019`). Instead, compute exact pre-activation variance `sigma_{e,j}^2 = w_{1,e,j}^T Sigma_lat w_{1,e,j}` per expert/unit, integrate `E[clamped_relu2(z)^2]` for `z ~ N(0, sigma_{e,j}^2)` via **16-point Gauss-Hermite quadrature**, and apply damped (`0.05`) `256 x 256` Block-8 LDLQ using the soft square-root diagonal `d_{e,j} = sqrt(E[y_{e,j}^2])` (`GH^0.5`) across 26 of 28 `W2` layers (leaving blocks 14 and 15 unweighted where routing selectivity dominates).
3. **Zero-1.5-bit budget reallocation:** Because Full-768 `Sigma_lat` LDLQ raises `W1 8D-256` (`2.0625 bpw`) to ~18.7 dB, moving the 10 least-sensitive `W1` layers (`[3, 4, 5, 7, 9, 18, 23, 24, 25, 28]`) from `4D-256` to `8D-256` frees `3.37 GiB`, which upgrades **all 28 `W2` layers** from `1.5625 bpw` (`8D-16`) to `2.0625 bpw` (`8D-256`), eliminating every 1.5-bit layer inside the same `29.66 GiB` VRAM budget.

## Results

Evaluated on `NemoChonk-Nano-95B-A7B-Preview` (`RefPPL = 2.9622` native BF16 + MXFP4) across 816 strictly out-of-distribution 6-domain tokens (0% calibration overlap) and live GPQA-Diamond (`n = 30`, `reasoning_effort = low`, `max_tokens = 2048`, `temp = 0.0`):

| Version / Recipe | GPU VRAM* | Backend | 816-tok OOD MeanKL | MaxKL | Top-1 | Top-5 | OOD PPL (`delta-PPL`) | GPQA-D (`n=30`) | RTX 5090 Speed |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| Native BF16 + MXFP4 (Ref) | 57.90 GiB | Metal | 0.0000 | 0.0000 | 100.00% | 100.00% | 2.9622 (+0.00%) | 23/30 (76.7%, FP8+MXFP4 53 GiB) | — |
| v1 `5090-maxq-p4-g256` (data-free) | 29.45 GiB | Metal / CUDA | 0.1107 | 2.05+ | 86.52% | 99.14% | 3.3266 (+12.30%) | 22/30 (73.3%) | 142.4 tok/s |
| v2 `5090-maxq-v2-g256` (data-free `\|\|W1\|\|^4` LDLQ) | 29.66 GiB | Metal | 0.0992 | 1.88+ | 88.85% | 99.51% | 3.1191 (+5.30%) | — | — |
| V3 `5090-1m-v3-g256` (1M ctx) | 26.28 GiB | CUDA RTX 5090 | 0.0950 | 1.3856 | 88.97% | 99.63% | 3.2392 (+9.35%) | 21/30 (70.0%) | 180.5-240 tok/s |
| **V3 `5090-maxq-v3-g256`** | **29.66 GiB** | **CUDA RTX 5090** | **0.0569** | **0.9750** | **92.52%** | **99.88%** | **3.1087 (+4.94%)** | **24/30 (80.0%)** | **184.3 plain / 188-223 MTP** |
| V3 `5090-maxq-v3-g256` | 29.66 GiB | Metal M5 Max | 0.0572 | 1.0950 | 92.03% | 99.75% | 3.0959 (+4.51%) | — | 49.1 plain / 70.9 MTP |
| V3 `24g-v3-g256` (24 GB GPUs) | 23.10 GiB | Metal M5 Max | 0.1594 | 2.0419 | 86.76% | 98.90% | 3.4538 (+16.59%) | — | 49-65 tok/s (M5) |

*\*GPU VRAM includes all 40 transformer blocks plus bundled 3-token MTP drafter (`0.64 GiB`); `1.50 GiB` `embed_tokens` is host-pinned on <= 36 GB GPUs. Dense projections use per-row symmetric INT8 (`3.98 GiB`).*

## Tradeoffs and pitfalls

- **Calibrate `Sigma_lat` on exact native weights, not quantized activations:** Collecting `Sigma_lat` from a quantized forward pass introduced `6.7-9.4%` deep-layer covariance drift (`+4.8%` trace inflation at block 37); switching to native `Preview` activations dropped `MaxKL` from `1.69 -> 0.975`.
- **Full unconditional `W2` covariance regresses OOD KL (`0.0572 -> 0.0606`, rejected):** Modeling off-diagonal `W2` correlations from unconditional `x ~ N(0, Sigma_lat)` over-weights the global DC mean at the expense of AC modes separating top-8 routed tokens. Soft diagonal `GH^0.5` generalized strictly better.
- **Empirical per-expert `W2` Hessians overfit (rejected):** Across 14,336 routed experts, empirical per-expert `W2` Hessians had OOD correlation `r = 0.0019`. Analytical propagation from shared `Sigma_lat` (or calibration-free `||W1_row||^4`) avoids token starvation entirely.
- **Post-LDLQ multi-pass coordinate descent and 2nd-pass `s_opt` refinement were neutral (`-0.005` to `+0.013 dB`):** Full-768 LDLQ with `GRID=9` + exact `s_opt` was already near-optimal.
- **Protect late `W1` layers near `lm_head`:** Unweighted per-layer MSE allocation that downgraded late `W1` blocks (`27..36`) regressed OOD KL from `0.0572 -> 0.0688`.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [QuIP#: Even Better LLM Quantization with Hadamard Incoherence and Lattice Codebooks](<https://arxiv.org/abs/2402.04396>)
- [QTIP: Quantization with Trellises and Incoherence Processing](<https://arxiv.org/abs/2406.11235>)
- [hxyulin/siphon-engine](<https://github.com/hxyulin/siphon-engine>)
- [hxyulin/laminar](<https://github.com/hxyulin/laminar>)
- [hxyulin/NemoChonk-Nano-95B-A7B-Siphon-5090](<https://huggingface.co/hxyulin/NemoChonk-Nano-95B-A7B-Siphon-5090>)
- [hxyulin/NemoChonk-Nano-95B-A7B-Siphon-5090-1M](<https://huggingface.co/hxyulin/NemoChonk-Nano-95B-A7B-Siphon-5090-1M>)
- [mistralai/NemoChonk-Nano-95B-A7B-Preview](<https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview>)

## Related techniques

- [Codebook screening on i.i.d. Gaussian MSE vs the rate-distortion bound](<./codebook-screening-gaussian-rd-bound.md>)
- [On-GPU load-time Hadamard-32 Lloyd-Max quantization with asymmetric MoE w13/w2 precision (QH4 / QH25)](<./on-gpu-hadamard-lloyd-max-load-quant.md>)
- [Heavy Hessian damping in LDLQ/GPTQ to close the calibration-to-eval transfer gap](<../quant-calibration/hessian-damping-ldlq-calibration-transfer.md>)
- [EXL3 / QTIP bitshift trellis quantization (mul1 codebook + Hadamard-128)](<./exl3-qtip-trellis-quant.md>)
- [128-block Hadamard rotation of routed experts with online activation rotation](<./hadamard-128-expert-rotation.md>)
- [Zero-copy PCIe UVA NVFP4 host KV for sparse attention and hybrid SWA-BF16 / global-NVFP4 KV](<../kv-cache/uva-nvfp4-host-sparse-kv-and-hybrid-swa-kv.md>)

<!-- END GENERATED REFERENCES -->
