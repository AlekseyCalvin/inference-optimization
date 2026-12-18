---
id: on-gpu-hadamard-lloyd-max-load-quant
name: On-GPU load-time Hadamard-32 Lloyd-Max quantization with asymmetric MoE w13/w2 precision (QH4 / QH25)
category: quant-weights
secondary_categories:
  - quant-calibration
  - gemm-gemv
  - moe
  - serving-system
summary: "Quantize official FP8/BF16 dense weights to 4.50 bpw (QH4) and MXFP4 MoE experts to asymmetric 2.50/3.50 bpw (QH25: 2-bit w1/w3, 3-bit w2) directly on GPU during load via unnormalized 32-point Walsh-Hadamard rotation and 2-iteration least-squares Lloyd-Max refitting, cutting 40-layer DeepSeek-V4.1-Flash-1214 memory on Apple M5 Ultra from 287.4 to 193.5 GiB while raising coding M=1 decode from 51.9 to 87.5 tok/s and DSpark verify from 100.0 to 145.6-149.4 tok/s with fluent prose and clean code."
hardware:
  - "Apple M5 Ultra (80-core GPU"
  - 512 GiB unified memory
  - "Metal 4.1)"
hardware_features:
  - Metal 4.1 compute pipelines
  - "simdgroup shuffles (fwht32_lane1)"
  - MTLResourceStorageModePrivate
  - 64-byte constant LUT
  - 4-byte-aligned uint3 packing
model_features:
  - native FP8 E4M3 dense projections
  - BF16 LM head
  - "MXFP4 MoE experts (384 routed top-6"
  - "40 layers)"
  - "3-layer DSpark MTP draft stack (128 experts top-3)"
models:
  - DeepSeek-V4.1-Flash-1214
  - Mistral-5-Nano-95B-A7B
  - Mistral-5-Flash-422B-A24B
bottleneck: memory bandwidth
projects:
  - project: dsx-metal
    status: opt-in
    date: 2026-12-14
    result: "Apple M5 Ultra, 40L DeepSeek-V4.1-Flash-1214: lossless 287.44 GiB (51.9 M=1 / 100.0 DSpark) -> QH4 dense 283.16 GiB (70.4 / 115.5) -> --turbo (QH4 + QH25 + Swift 0.90) 193.51 GiB (87.5 M=1 / 145.6 direct coding / 149.4 verify / 245.7 peak Pi Buckyball); all-2-bit QH2 (172.42 GiB) clipped English prose; quantizing 1.2 GiB MTP MoE to QH2 dropped DSpark acceptance 4.31 -> 2.91 tok/step (rejected)"
  - project: m5x
    status: opt-in
    date: 2026-12-17
    result: "Apple M5 Ultra (Metal 4.1), Mistral 5: Flash-422B (D=5632, latent=1536, E_h=7168) --turbo (QH4 + QH25 + Swift 0.90) shrinks 240.3 -> 161.2 GiB, hits 53.0 M=1 / 89.8 2K MTP / 113.8 live API / 83.7 stochastic (T=1.0, min_p=0.005) with fluent 2-turn coding; narrower Nano-95B (D=3072, latent=768) degraded under 2-bit w1 (QH25), so --turbo auto-selects QH3 (44.0 GiB, 136.8 M=1 / 162.1 2K / 186.8 coding / 316.1 peak Pi Buckyball / 163.2 stochastic)"
lineage:
  origin: "Combines QuIP#-style Walsh-Hadamard incoherence rotation (Tseng et al., arXiv 2402.04396) with Gaussian Lloyd-Max scalar codebooks and least-squares block scale refitting; the on-GPU load-time streaming quantizer and asymmetric w13=2.50 / w2=3.50 bpw split (QH25) were developed in dsx-metal on Apple M5 Ultra."
  credit:
    - "Tseng et al. (QuIP# incoherence processing)"
    - dsx-metal contributors
  source_urls:
    - "https://arxiv.org/abs/2402.04396"
  confidence: high
related:
  - two-bit-hadamard-scalar-ls-refit
  - lloyd-fitted-scalar-codebook-experts
  - single-cacheline-half2-pair-lut-metal
  - fused-fwht32-in-norm-and-attention-epilogues
  - metal-residency-set-keepalive-and-staging-quant
  - dspark-builtin-block-draft-layers
---

## What it does

Instead of storing or downloading separate pre-quantized checkpoints, `dsx-metal` reads the unmodified official `DeepSeek-V4.1-Flash-1214` safetensors (FP8 E4M3 dense, MXFP4 MoE, BF16 LM head) and quantizes weights on the GPU layer-by-layer during startup into Hadamard-32 rotated Gaussian Lloyd-Max formats (`QH4`, `QH2`, `QH3`). Keeping dense projections and the LM head at `4.50 bpw` (`QH4`) while splitting MoE experts asymmetrically into `2.50 bpw` `w1`/`w3` (`QH2`) and `3.50 bpw` `w2` (`QH3`) — called `QH25` (`2.83 bpw` average) — cuts pinned unified memory by 94 GiB (`287.4 -> 193.5 GiB`), boosts decode and speculative verify throughput by 1.45–1.69x, and preserves fluent prose and clean code generation.

## How it works

Each 32-weight block along `K` is transformed and quantized by one 32-lane simdgroup on the GPU at load time:

1. **Decode source block:** Read 32 raw weights from FP8 E4M3 (`fp8 * block_scale`), BF16 (`lm_head`), or MXFP4 (`FP4_LUT[nibble] * decode_e8m0(s)`).
2. **Unnormalized 32-point FWHT:** Apply `fwht32_lane1(v_raw, lane)` using five `simd_shuffle_xor` butterfly stages (`s = 1, 2, 4, 8, 16`), with no `1/sqrt(32)` normalization. Because both weights and activations undergo unnormalized FWHT32, the factor `1/32` is folded once into the stored `half` block scale (`final_sc * (1.0f / 32.0f)`), eliminating any runtime scaling on activations.
3. **2-iteration least-squares Lloyd-Max scale refit:** Initialize `sc = max(rms(v), 1e-8f)`. For 2 iterations, assign each lane to the nearest Gaussian Lloyd-Max centroid `c = LUT[q]` (`Q4G_LUT[16]`, `Q3G_LUT[8]`, or `Q2G_LUT[4]`), then update `sc = sum(v * c) / sum(c * c)` via `simd_sum`. Perform one final assignment and scale solve, then store `half(final_sc / 32.0f)`.
4. **Bit packing:**
   - `QH4` (`4.50 bpw`): 16 bytes of 4-bit codes + 2-byte `half` scale per 32 weights (18 bytes / 32 weights).
   - `QH2` (`2.50 bpw`): 8 bytes of 2-bit codes + 2-byte `half` scale per 32 weights (10 bytes / 32 weights).
   - `QH3` (`3.50 bpw`): 4-byte-aligned `uint3` (12 bytes of packed 3-bit codes: `b0 | ((b1 & 0xFF) << 24)`, `(b1 >> 8) | ((b2 & 0xFFFF) << 16)`, `(b2 >> 16) | (b3 << 8)`) + 2-byte `half` scale per 32 weights (14 bytes / 32 weights).
5. **Precision allocation (`--turbo`):**
   - Main 40 layers' dense projections (`wq_a`, `wq_b`, `wkv`, `wo_a`, `wo_b`, `shared_w1/w3/w2`) and 129,280-row LM head -> `QH4` (`4.50 bpw`).
   - Main 40 layers' 384 routed MoE experts -> `QH25` (`w1`/`w3` in `QH2`, `w2` in `QH3`).
   - 3-layer DSpark MTP draft stack: dense projections + 73,728-row shortlist head -> `QH4`, while the tiny 1.2 GiB 128-expert MTP MoE stays **lossless MXFP4**.

## Why it fits the hardware and the model

A 32-wide Hadamard rotation Gaussianizes outliers within each native MXFP4/FP8 group without requiring offline calibration Hessians or multi-hour imatrix passes, and takes under 42 seconds for all 40 layers on an 80-core Apple M5 Ultra GPU — actually faster than pinning the larger lossless buffers.

In SwiGLU MoE blocks, `w1` and `w3` feed a nonlinear gating product whose quantization noise is partially attenuated before projection, whereas `w2` directly projects into the 4-stream hyper-connection residual. Giving `w2` one extra bit (`3.50 bpw` `QH3`) prevents the prose degradation seen under uniform 2-bit MoE (`QH2`), while still realizing 82% of the MoE memory savings. Similarly, the 3-layer DSpark drafter's MoE is tiny (1.2 GiB) yet sets speculative acceptance length for the entire 40-layer target model; keeping it lossless protects the multi-token multiplier.

## Results

40-layer `DeepSeek-V4.1-Flash-1214` on Apple M5 Ultra (512 GiB unified memory, Metal 4.1), `bench --prompt-len 2048 --gen-tokens 384` plus greedy `verify` coherence check:

| Mode | Pinned RAM | 2K Prefill | Warm TTFT | Coding M=1 | Direct Coding (DSpark) | Quality |
|---|---:|---:|---:|---:|---:|---|
| Lossless (FP8/MXFP4/BF16) | 287.44 GiB | 2,821.6 tok/s | 81.0 ms | 51.9 tok/s (19.25 ms) | 100.0 tok/s (3.59 tok/step) | Exact lossless |
| `--quant-dense` (`QH4`) | 283.16 GiB | 2,688.8 tok/s | 75.8 ms | 70.4 tok/s (14.20 ms) | 115.5 tok/s (4.17 tok/step) | Near-lossless |
| `--turbo` (`QH4 + QH25 + Swift 0.90`) | 193.51 GiB | 3,108.0 tok/s | 57.6 ms | 87.5 tok/s (11.43 ms) | 145.6 tok/s (149.4 verify) | 100% fluent prose & clean code |
| `--quant-dense --moe-quant qh2 --swift-k 0.72` | 172.42 GiB | 3,108.7 tok/s | 57.7 ms | 86.6 tok/s (11.55 ms) | 147.7 tok/s | **Degraded:** 2-bit `w2` clips English prose |

End-to-end 2-turn 60fps Pi Buckyball coding benchmark (`:low` thinking, 64K ctx):

| Metric | Lossless | `--turbo` | Delta |
|---|---:|---:|---:|
| Wired RAM (64K ctx) | 287.98 GiB | 194.06 GiB | -93.9 GiB |
| Turn 1 wall time (write + verify `bucky.py`) | 151.75 s | 66.54 s | 2.28x faster |
| Turn 2 last decode TPS | 83.1 tok/s | 119.9 tok/s | +44.3% |
| Peak decode TPS | 187.2 tok/s | 245.7 tok/s | +31.3% |

**Rejected variants:**
- **All-2-bit MoE (`--moe-quant qh2`):** Quantizing `w2` to `2.50 bpw` saved an extra 21 GiB over `QH25` and reached `147.7 tok/s` direct coding, but degraded English prose into clipped telegraph phrasing (`"We need answer. Need write Python..."`). Kept only as an opt-in experimental mode, not `--turbo`.
- **Quantizing 3-layer MTP MoE to `QH2`:** Saved `< 0.1 ms` per draft and ~0.5 GiB RAM, but cut DSpark acceptance from `4.31 -> 2.91 tok/step`, hurting net throughput. Reverted so MTP MoE stays lossless MXFP4.

## Tradeoffs and pitfalls

- **3D tensor shapes in safetensors:** Grouped projections like `wo_a` (`[8, 1024, 4096]`) must flatten `shape.size() == 3` into `N = shape[0] * shape[1], K = shape[2]` before dispatching the 2D `QH4` quantizer.
- **Unaligned 3-byte `QH3` loads:** Packing 3-bit weights into raw byte arrays caused unaligned memory penalties; packing each 32-weight block into 4-byte-aligned `uint3` (12 bytes) eliminated unaligned loads.
- **Staging double-pinning:** Quantizing from resident buffers doubles peak pinned RAM (~500 GiB); always read raw tensors into non-resident staging buffers inside per-layer `@autoreleasepool` scopes and write quantized outputs straight to `MTLResourceStorageModePrivate`.
- **Unnormalized FWHT convention:** Because `1/32` is folded into the stored scale, every activation-side FWHT32 must remain unnormalized (`* 1.0f`), never multiplied by `1/sqrt(32)`.
- **Width threshold for `QH25` vs `QH3` (`m5x`):** Asymmetric 2-bit `w1` (`QH25`) stayed fluent on wide 422B Flash (`dim = 5632, moe_latent = 1536, E_h = 7168`) even across 19K-token multi-turn coding benchmarks, but degraded reasoning on narrower 95B Nano (`dim = 3072, moe_latent = 768`). Auto-selecting `QH25` for `dim >= 4096` and `QH3` (`3.50 bpw`) for `dim < 4096` keeps `--turbo` coherent across both model scales.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [QuIP#: Even Better LLM Quantization with Hadamard Incoherence and Lattice Codebooks](<https://arxiv.org/abs/2402.04396>)

## Related techniques

- [2-bit Hadamard-rotated scalar weights with least-squares scale refit (rejected)](<./two-bit-hadamard-scalar-ls-refit.md>)
- [Lloyd-fitted 8-level / 4-level scalar codebooks for cold experts (cb3/cb2)](<./lloyd-fitted-scalar-codebook-experts.md>)
- [Single-cacheline constant half2 pair LUT + FP16 dot / FP32 block accumulate on Apple Silicon Metal](<./single-cacheline-half2-pair-lut-metal.md>)
- [Fused unnormalized 32-point Walsh-Hadamard epilogues inside RMSNorm, hyper-connection, and attention kernels](<../launch-fusion/fused-fwht32-in-norm-and-attention-epilogues.md>)
- [MTLResidencySet private-buffer pinning with periodic keepalive and non-resident staging for 200-290 GiB unified-memory models](<../serving-system/metal-residency-set-keepalive-and-staging-quant.md>)
- [DeepSeek DSpark built-in draft layers for speculative decoding](<../speculative/dspark-builtin-block-draft-layers.md>)

<!-- END GENERATED REFERENCES -->
