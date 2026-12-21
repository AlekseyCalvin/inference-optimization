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
  - Radeon Pro W7900 (gfx1100, 48 GB)
hardware_features:
  - INT8 mma.sync.m16n8k32 tensor cores (284 TOPS)
  - __dp4a INT8 dot product
  - WMMA iu8 tile16 panels on gfx1100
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
  - project: hipengine
    status: opt-in
    date: 2026-12-20
    result: "W7900 gfx1100 packed Muse Glimmer 1.5 INT4 target + DFlash2 assistant: tile16 WMMA iu8 projection with eight-way group reduction decode/verify and double-buffered 32-column prefill; warm verify16 156.25 -> 43.55 ms and prefill 1024 at 1016 tok/s; shared INT8 activation preparation across Q/K/V/gate and FFN gate/up improved plain decode 29.20 -> 31.78 and DFlash2 66.48 -> 70.27 transitions/s; final packed 31.85 plain / 70.48 DFlash2 versus GGUF 35.54 / 51.00 transitions/s (different weights, not isolated); weight memory 15.01 versus 16.76 GiB; gold NLL 1.103978 versus 1.097469; simulated group-32 Q4 global KV rejected (+0.005863 nats/token); gfx1151 cross-compiled, not timed"
lineage:
  origin: "Meta's Quantization-Aware Distillation (QAD) fractional_q4 group-256 format shipped in meta-models/Muse-Glimmer-1.5-30B-INT4; the zero-overhead unsigned-nibble W4A8 algebraic rewrite and fused group-256 activation sum epilogue are from mgx. hipEngine implements the same format on gfx1100 with tile16 WMMA iu8 panels, eight-way group reduction, double-buffered prefill and a shared INT8 activation workspace."
  credit:
    - Meta (Muse-Glimmer-1.5-30B QAD INT4 checkpoints)
    - mgx contributors
    - shisa-ai/hipEngine contributors
  source_urls:
    - https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4
    - https://huggingface.co/lxe/Muse-Glimmer-1.5-30B-mgx
    - https://github.com/lxe/mgx
    - https://github.com/shisa-ai/hipEngine
    - https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kernels/hip_gfx1100/quant/muse_fractional_q4.hip
    - https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kernels/hip_gfx1100/quant/muse_fractional_q4.py
    - https://github.com/shisa-ai/hipEngine/blob/main/hipengine/quant/muse_fractional_q4.py
    - https://github.com/shisa-ai/hipEngine/blob/main/hipengine/runtime/muse_fractional_q4.py
    - https://github.com/shisa-ai/hipEngine/blob/main/hipengine/generation/muse_fractional_q4.py
    - https://github.com/shisa-ai/hipEngine/blob/main/benchmarks/EXPERIMENTS.md
  confidence: high
related:
  - marlin-w4a8-int8-activation
  - mmq-int8-tensor-core-gguf-gemm
  - producer-epilogue-activation-quant
  - nvfp4-dp4a-integer-gemv
  - fused-projections-shared-input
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

**gfx1100 WMMA iu8 implementation (hipEngine).** The same format runs on RDNA3 with a tile16 panel layout:
`[output tile, group, 33, 16] uint32` = 16 header words per tile-group (one FP16 scale/offset pair per output
lane, one packed `unsigned` per lane) plus 32 data words per output, stored transposed across the 16 output lanes;
within each 32-bit word, four low-half nibbles occupy the low nibbles of four bytes and four high-half nibbles
occupy the high nibbles. A `prepare` kernel converts each FP32 activation row to symmetric per-token INT8 with a
per-token scale rounded to FP16 precision and stored as FP32, plus per-256 group sums; `project` runs the WMMA iu8
dot product with eight-way group reduction for decode/verify, while prefill uses double-buffered 32-column stages
and is compiled without the decode profile's register spills. Wider verify blocks use the exact decode reduction
order. The packed target shares one prepared INT8 workspace across Q/K/V/gate and a second across FFN gate/up; the
DFlash2 assistant uses the same packed tables with unquantized BF16 activations. Trained fractional offsets and the
source half-split rotary ordering are preserved.

## Why it fits the hardware and the model

On Ampere (`sm_86`) under a 230 W power cap, SM clocks throttle when per-weight INT ALU density is high. `FRAC_Q4_G256`
at `0.25 INT ops/weight` keeps `M = 1` decode strictly HBM-bandwidth-bound (`~755 GB/s`, 90% of peak) and runs
`M = 16` verify and `M >= 64` prefill on native 284 TOPS INT8 Tensor Cores — whereas NVFP4 has no native FP4 tensor
cores on `sm_86` and requires software E2M1 dequantization. On RDNA3 gfx1100, the tile16 panel turns the same
unsigned-nibble dot into WMMA iu8 operands without a dequantize-to-BF16 pass, and the shared prepared-activation
workspace removes repeated per-projection activation quantization when Q/K/V/gate or gate/up read the same normed
input.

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

**Packed Muse Glimmer 1.5 INT4 target + DFlash2 assistant on W7900 (`gfx1100`):**

| Measurement | Result |
|---|---|
| Warm verify16 | 156.25 -> 43.55 ms |
| Prefill 1024 (before activation sharing) | 1,016 tok/s |
| Shared INT8 activation prep, 10 prompts x 48 greedy, three alternating runs | plain decode 29.20 -> 31.78; DFlash2 66.48 -> 70.27 transitions/s; 60/60 greedy matches |
| Final public diagnostic, 10 prompts x 48 greedy | packed INT4 31.85 plain / 70.48 DFlash2; GGUF UD-Q4_K_XL + Q4_K_M 35.54 / 51.00 transitions/s; 30/30 per-format greedy matches; cross-format comparison does not isolate a kernel change |
| Device weight allocation | 15.01 GiB packed vs 16.76 GiB GGUF target+assistant (excludes scratch, graphs, KV) |
| Gold-text diagnostic, 3,120 tokens | packed target BF16 KV 1.103978 vs GGUF 1.097469 nats/token |
| Simulated group-32 Q4 global K/V round trip | 1.109841 nats/token (delta +0.005863); rejected on quality |

On this hardware the packed target is not a replacement recommendation or a parity claim with Meta's full recipe:
plain single-token decode is slower and gold-text loss is higher, while DFlash2 benefits from the wider packed
verification. The target still uses contiguous BF16 KV, the packed path is text only, and `gfx1151` was
cross-compiled but not timed.

## Tradeoffs and pitfalls

- **Group alignment:** Activation quantization granularity must match `group_size = 256` so `sum_x_q[g]` and `s_x` align
  with weight groups (`H = 5120`, `I = 8192/GPU`, `Q = 2048/GPU` are exact multiples of 256).
- **INT8 activation quantization cost:** Dynamic symmetric INT8 per-256-group adds `+0.016` KL over W4A16 while
  doubling SM86 tensor-core throughput (`284 TOPS` vs `142 TFLOPS`).
- **Packed route is a separate tradeoff.** On W7900 the packed INT4 target uses less weight memory (15.01 vs 16.76 GiB)
  and speeds DFlash2 (70.48 vs 51.00 transitions/s) but is slower on plain decode (31.85 vs 35.54) and has higher
  gold-text loss (1.103978 vs 1.097469 nats/token). Report the format, weight memory and quality alongside speed;
  do not present it as a drop-in GGUF replacement.
- **Shared activation workspace is group-local.** Q/K/V/gate share one prepared INT8 workspace and FFN gate/up share
  another; the workspace cannot span groups because the normalized input changes between them, and the assistant
  uses BF16 activations rather than the target's INT8 workspace.
- **KV quantization is a separate quality cliff.** Simulating the specified group-32 Q4 round trip on the 13 global
  K/V layers raised gold-text loss by +0.005863 nats/token over 3,120 tokens, above the +0.005 budget, and was
  rejected; the packed target keeps BF16 KV.
- **Compile profile matters on gfx1100.** The decode profile's `-mcumode` spills both matrix kernels; compile the
  fractional-Q4 kernels with the prefill profile and use the exact decode reduction order for wider verify blocks.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [meta-models/Muse-Glimmer-1.5-30B-INT4](<https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4>)
- [lxe/Muse-Glimmer-1.5-30B-mgx](<https://huggingface.co/lxe/Muse-Glimmer-1.5-30B-mgx>)
- [lxe/mgx](<https://github.com/lxe/mgx>)
- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine>), [Citation 2](<https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kernels/hip_gfx1100/quant/muse_fractional_q4.hip>), [Citation 3](<https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kernels/hip_gfx1100/quant/muse_fractional_q4.py>), [Citation 4](<https://github.com/shisa-ai/hipEngine/blob/main/hipengine/quant/muse_fractional_q4.py>), [Citation 5](<https://github.com/shisa-ai/hipEngine/blob/main/hipengine/runtime/muse_fractional_q4.py>), [Citation 6](<https://github.com/shisa-ai/hipEngine/blob/main/hipengine/generation/muse_fractional_q4.py>), [Citation 7](<https://github.com/shisa-ai/hipEngine/blob/main/benchmarks/EXPERIMENTS.md>)

## Related techniques

- [Marlin W4A8 int4-weight x int8-activation GEMM with negative-scale fix](<../gemm-gemv/marlin-w4a8-int8-activation.md>)
- [llama.cpp-MMQ-style W4A8 int8 tensor-core GEMM for GGUF batches](<../gemm-gemv/mmq-int8-tensor-core-gguf-gemm.md>)
- [Producer kernels emit the next GEMV's quantized activations](<../launch-fusion/producer-epilogue-activation-quant.md>)
- [NVFP4 decode GEMV via integer dp4a (E2M1 x 2 as exact int8)](<../gemm-gemv/nvfp4-dp4a-integer-gemv.md>)
- [Fuse projections that share an input into one launch](<../launch-fusion/fused-projections-shared-input.md>)
- [Storing weights in the narrowest exact format (bf16 router gate)](<./store-weights-in-narrowest-exact-format.md>)

<!-- END GENERATED REFERENCES -->
