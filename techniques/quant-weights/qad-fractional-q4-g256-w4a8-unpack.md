---
id: qad-fractional-q4-g256-w4a8-unpack
name: Meta QAD FRAC_Q4_G256 W4A8 unpack with precomputed group-256 activation sums
category: quant-weights
secondary_categories:
  - gemm-gemv
  - quant-calibration
summary: "Execute Meta's asymmetric group-256 4-bit QAD format ((q + offset_g) * scale_g) directly on SM86 INT8 tensor cores and __dp4a using 1 shift + 1 mask (0.25 INT ops/weight) plus a fused per-group-256 activation sum for the zero-point offset; on Muse-Glimmer-1.5-30B it hits 0.0003 logit parity vs PyTorch W4A8, ~755 GB/s HBM decode on 230 W RTX 3090, and lower perplexity than both BF16 (-0.0922 dPPL) and NVFP4 (+0.1109 dPPL) while running on native 284 TOPS INT8 MMA."
hardware:
  - NVIDIA GeForce RTX 3090 (sm_86)
hardware_features:
  - INT8 mma.sync.m16n8k32 tensor cores (284 TOPS)
  - __dp4a INT8 dot product
  - 1 shift + 1 mask in-register 4-bit nibble unpack
  - fused activation quantization epilogue
model_features:
  - Meta QAD fractional_q4 (group_size=256) checkpoints
  - dense 30B transformer with 5-layer DFlash-2 drafter
models:
  - Muse-Glimmer-1.5-30B
bottleneck: memory bandwidth
projects:
  - project: mgx
    status: default
    date: 2026-12-19
    result: "2x NVIDIA GeForce RTX 3090 (230 W cap, Muse-Glimmer-1.5-30B-INT4): 0.0003 logit diff vs PyTorch W4A8 (16.8838 vs 16.8835 across 52 layers); M=1 decode 15.06 ms (~755 GB/s HBM, 90% of 230 W peak); 368-token multi-domain teacher eval: W4A8 KL=0.08861, Top-1=91.55%, PPL=3.2675 (-0.0922 vs BF16 3.3597) vs NVFP4 PPL=3.4706 (+0.1109)"
lineage:
  origin: "Meta's Quantization-Aware Distillation (QAD) fractional_q4 group-256 format shipped in meta-models/Muse-Glimmer-1.5-30B-INT4; the zero-overhead unsigned-nibble W4A8 algebraic rewrite and fused group-256 activation sum epilogue are from mgx."
  credit:
    - Meta (Muse-Glimmer-1.5-30B QAD INT4 checkpoints)
    - mgx contributors
  source_urls:
    - https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4
    - https://huggingface.co/lxe/Muse-Glimmer-1.5-30B-mgx
    - https://github.com/lxe/mgx
  confidence: high
related:
  - marlin-w4a8-int8-activation
  - mmq-int8-tensor-core-gguf-gemm
  - producer-epilogue-activation-quant
  - nvfp4-dp4a-integer-gemv
  - store-weights-in-narrowest-exact-format
---

## What it does

Meta's `Muse-Glimmer-1.5-30B-INT4` and `INT4-assistant` checkpoints store weights in an asymmetric 4-bit group-256
format (`FRAC_Q4_G256`): each weight is `w = (q + offset_g) * scale_g` where `q in {0..15}` is a 4-bit unsigned nibble
and `(scale_g, offset_g)` are FP16 per 256-element K-group. Naively dequantizing to FP16 loses half of SM86's
tensor-core throughput (142 TFLOPS FP16 vs 284 TOPS INT8) and spends ALU instructions adding `offset_g` per weight.

Keeping `q` as raw unsigned integers `0..15` inside signed `int8` (zero sign extension required), running native
`__dp4a` / `mma.sync.m16n8k32.s32.s8.s8.s32` dot products on `q * x_q`, and folding `offset_g` into a single scalar FMA
per 256-element group using a precomputed activation group sum `sum_x_q[g]` cuts unpack work to **0.25 INT ops/weight**.

## How it works

For a K-group `g` of 256 elements with dynamic symmetric INT8 activation `x_i ≈ s_x * x_q[i]`:

```text
sum_{i in g} w_i * x_i
  = sum_{i in g} ((q_i + offset_g) * scale_g) * (s_x * x_q[i])
  = scale_g * s_x * ( dot_int32(q, x_q) + offset_g * sum_x_q[g] )
```

1. **Minimal-ALU unpack:** Pack 8 nibbles per `uint32` so even/odd lanes unpack 4 signed INT8 weights with one shift +
   one mask (`(word & 0x0F0F0F0F)` and `((word >> 4) & 0x0F0F0F0F)` — 0.25 INT ops/weight). No sign extension or
   zero-point subtraction enters the inner loop.
2. **Precomputed `sum_x_q[g]` in producer epilogues:** Every dynamic INT8 activation quantizer (input RMSNorm, fused
   TP=2 PostNorm+Residual+PreNorm, attention merge, SwiGLU) already scans all 256 elements of each group `g` to compute
   `amax`; it accumulates `int32 sum_x_q[g] = sum(x_q)` in the same warp reduction and stores it beside `s_x`.
3. **One FMA per 256 weights:** After each 256-element K-group dot product (`8x m16n8k32` or `64x __dp4a`), accumulate
   `acc += scale_g * s_x * (float(dot_i32) + offset_g * sum_x_q[g])` using paired FP16 `(scale_g, offset_g)` loads.
4. **Zero-copy aligned container:** Packing nibbles, scales, offsets, pre-offset RMSNorm weights (`1 + w`), config, and
   tokenizer into a 64-byte-aligned `.mgx` file yields `15.28 GiB` target + `1.63 GiB` DFlash-2 drafter.

## Why it fits the hardware and the model

On Ampere (`sm_86`) under a 230 W power cap, SM clocks throttle when per-weight INT ALU density is high. `FRAC_Q4_G256`
at `0.25 INT ops/weight` keeps `M = 1` decode strictly HBM-bandwidth-bound (`~755 GB/s`, 90% of peak) and runs
`M = 16` verify and `M >= 64` prefill on native 284 TOPS INT8 Tensor Cores — whereas NVFP4 has no native FP4 tensor
cores on `sm_86` and requires software E2M1 dequantization.

## Results

Streaming 52-layer teacher evaluation on 368 multi-domain tokens (Python code, 3D math, structured tool JSON, prose):

| Checkpoint | Precision | KL(BF16 \|\| q) | Top-1 Match | Perplexity (ΔPPL) | SM86 Tensor Core Path |
|---|---|---:|---:|---:|---|
| Official BF16 (`Muse-Glimmer-1.5-30B`) | BF16 | 0.00000 | 100.00% | 3.3597 (ref) | — (56 GB, exceeds 2×3090) |
| **Meta QAD INT4 (`mgx`)** | **W4A8 (`FRAC_Q4_G256`)** | **0.08861** | **91.55%** | **3.2675 (-0.0922)** | **Native SM86 INT8 MMA (284 TOPS) + `__dp4a`** |
| Meta QAD INT4 | W4A16 (`FRAC_Q4_G256`) | 0.07247 | 92.37% | 3.3229 (-0.0367) | FP16 MMA (142 TFLOPS) |
| Meta QAD NVFP4 | E2M1 + E4M3 (bs=16) | 0.04046 | 94.55% | 3.4706 (+0.1109) | Software dequant only on SM86 |

Runtime verification on 2× NVIDIA GeForce RTX 3090 (`mgx`):
- **Golden parity:** `16.8838` vs PyTorch W4A8 `16.8835` (`0.0003` diff, exact top-1 match).
- **Decode `M = 1`:** `15.06 ms/tok` (`66.4 tok/s`, ~755 GB/s HBM per GPU).

## Tradeoffs and pitfalls

- **Group alignment:** Activation quantization granularity must match `group_size = 256` so `sum_x_q[g]` and `s_x` align
  with weight groups (`H = 5120`, `I = 8192/GPU`, `Q = 2048/GPU` are exact multiples of 256).
- **INT8 activation quantization cost:** Dynamic symmetric INT8 per-256-group adds `+0.016` KL over W4A16 while
  doubling SM86 tensor-core throughput (`284 TOPS` vs `142 TFLOPS`).

<!-- BEGIN GENERATED REFERENCES -->

## References

- [meta-models/Muse-Glimmer-1.5-30B-INT4](<https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4>)
- [lxe/Muse-Glimmer-1.5-30B-mgx](<https://huggingface.co/lxe/Muse-Glimmer-1.5-30B-mgx>)
- [lxe/mgx](<https://github.com/lxe/mgx>)

## Related techniques

- [Marlin W4A8 int4-weight x int8-activation GEMM with negative-scale fix](<../gemm-gemv/marlin-w4a8-int8-activation.md>)
- [llama.cpp-MMQ-style W4A8 int8 tensor-core GEMM for GGUF batches](<../gemm-gemv/mmq-int8-tensor-core-gguf-gemm.md>)
- [Producer kernels emit the next GEMV's quantized activations](<../launch-fusion/producer-epilogue-activation-quant.md>)
- [NVFP4 decode GEMV via integer dp4a (E2M1 x 2 as exact int8)](<../gemm-gemv/nvfp4-dp4a-integer-gemv.md>)
- [Storing weights in the narrowest exact format (bf16 router gate)](<./store-weights-in-narrowest-exact-format.md>)

<!-- END GENERATED REFERENCES -->
