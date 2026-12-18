---
id: single-cacheline-half2-pair-lut-metal
name: Single-cacheline constant half2 pair LUT + FP16 dot / FP32 block accumulate on Apple Silicon Metal
category: quant-weights
secondary_categories:
  - gemm-gemv
  - low-level-gpu
  - moe
summary: Replacing FP32 bit-unpack ALU decoding for 2-bit/3-bit Hadamard Lloyd-Max MoE weights with a 64-byte single-cacheline constant half2 pair LUT (Q2G_PAIR_H[16]) and minimal-word Q3G_PAIR_H[64] + half4 inner-block dots accumulated in FP32 once per block lifted 40-layer M=5 QH2 MoE dedup from 590.2 to 938.1 GB/s (+59%) and end-to-end --turbo coding decode from 136.1 to 145.6 tok/s (149.4 tok/s verify) on Apple M5 Ultra.
hardware:
  - "Apple M5 Ultra (80-core GPU"
  - 512 GiB unified memory
  - "Metal 4.1)"
hardware_features:
  - "Metal constant address space (64B cacheline)"
  - "half4 FP16 SIMD ALU (2x FP32 throughput)"
  - coalesced uchar4 128B/SG loads
model_features:
  - MoE 384 routed experts top-6
  - 2-bit QH2 w1/w3 and 3-bit QH3 w2 Hadamard Lloyd-Max weights
  - speculative verify M=2..12
models:
  - DeepSeek-V4.1-Flash-1214
  - Mistral-5-Nano-95B-A7B
  - Mistral-5-Flash-422B-A24B
bottleneck: compute
projects:
  - project: dsx-metal
    status: default
    date: 2026-12-14
    result: "Apple M5 Ultra, 40L cold MoE microbench: M=5 QH2 dedup 7.994 -> 5.030 ms (590.2 -> 938.1 GB/s, +59%); M=1 QH2 w13 2.02 -> 1.73 ms (730 -> 851 GB/s); M=5 QH3 dedup 5.053 -> 4.619 ms (653.7 -> 715.1 GB/s). End-to-end 40L --turbo: Direct Coding DSpark 136.1 -> 145.6 tok/s, Verify DSpark 138.3 -> 149.4 tok/s, M=1 coding 85.9 -> 87.5 tok/s"
  - project: m5x
    status: opt-in
    date: 2026-12-17
    result: "Apple M5 Ultra (Metal 4.1), Mistral-5-Flash-422B --turbo: independently corroborated that half4(bfloat4) regressed QH4 by +0.43 ms (18.71 -> 19.14 ms M=1); moreover, when rotated MoE activations (moe_z_inh, moe_H_hbuf) are stored as bfloat rather than half, widening Q2G_PAIR_H/Q3G_PAIR_H to float4 with 1-cycle float4(bfloat4) beat half4(bfloat4) by -0.25 ms raw GPU M=1 (17.81 -> 17.54 ms)—confirming rotated activation buffers must be stored directly in half to unlock FP16 half4 dot speedups"
lineage:
  origin: "Follows the pair-LUT FP16 decoding pattern (cf. Volta half2 pair LUTs and FLUTE) adapted to Apple Silicon Metal's 64-byte constant cacheline and 2x-rate FP16 ALU; the 64-byte Q2G_PAIR_H[16] + minimal-word two_w Q3G_PAIR_H[64] formulation and M5 Ultra QH4 vs QH2/QH3 half4 ablation are original to dsx-metal."
  credit:
    - dsx-metal contributors
  source_urls: []
  confidence: high
related:
  - smem-lut-fp4-decode
  - byte-permute-register-lut-decode
  - on-gpu-hadamard-lloyd-max-load-quant
  - apple-m5-ultra-metal-bandwidth-occupancy-cliff
---

## What it does

On Apple M5 GPUs, naive 2–4 KB constant lookup tables (`Q2G_QUAD_F[256]`, `Q4G_PAIR_F[256]`) suffer constant-cache bank contention, while pure-register FP32 bit-unpacking (`decode_q2g_4_alu`) becomes ALU-bound once each loaded `uchar4` byte expands into 16 weights multiplied across multiple verify tokens (`M = 2..12`). Using a **64-byte single-cacheline `constant half2 Q2G_PAIR_H[16]`** (2 weights per 4-bit nibble lookup) and **minimal-word `Q3G_PAIR_H[64]`** (`256 B`) with `half4` inner-block dots and one FP32 block scale multiply per 16 weights cuts decoding ALU in half, halves live vector register pressure, and pushes `M = 5` `QH2` MoE verify to `938 GB/s` (91.3% of M5 Ultra's real GPU memory ceiling).

## How it works

1. **2-bit `QH2` (`Q2G_PAIR_H[16]` = 64 bytes, 1 cacheline):**
   - Index by 4-bit nibble `idx = w0 | (w1 << 2)` to fetch a `half2` of two Lloyd-Max centroids `{-1.5104h, -0.4528h, +0.4528h, +1.5104h}`.
   - Decoding one byte (4 weights) takes just two constant-cache reads: `half4(Q2G_PAIR_H[b & 15u], Q2G_PAIR_H[b >> 4])`.
   - Inside the K-loop (`kb += 512`, `uchar4` = 16 weights/lane = 128 B/SG coalesced), accumulate the 4 sub-dots (`4 x 4 = 16` weights sharing one `half` block scale `s[sb]`) in `half` (`pg0[c] += dot(xv, w1_a)`), then cast and scale once per block into FP32 (`g0[c] += float(pg0[c]) * float(s[sb])`). This eliminates 4x redundant scale multiplies per `uchar4` and cuts live vector registers in half.
2. **3-bit `QH3` (`Q3G_PAIR_H[64]` = 256 bytes + minimal-word `two_w` loads):**
   - Each 32-weight block is stored as `uint3` (`blk3[0..2]`). Previously all 4 lanes per block (`sub4 = 0..3`) loaded all 3 `uint32` words (4x L1 load amplification).
   - Compute `w_off = (sub4 * 3u) >> 2`, `sh = (sub4 * 24u) & 31u`, `two_w = (sub4 == 1u || sub4 == 2u)`. Lanes `sub4 = 0, 3` load only 1 `uint32`; lanes `sub4 = 1, 2` load 2 `uint32`s (`(p[0] >> sh) | (p[1] << (32u - sh))`).
   - Unpack 8 weights (24 bits) via 4 lookups into `Q3G_PAIR_H[64]` (`v & 63u`, `(v>>6)&63u`, `(v>>12)&63u`, `(v>>18)&63u`) and accumulate `float(dot(mlo, wa) + dot(mhi, wb)) * float(s[sb])`.

## Why it fits the hardware and the model

Apple M5 GPU cores execute FP16 (`half`) FMAs at 2x FP32 throughput and pack `half4` into half as many 32-bit registers as `float4`, improving wave occupancy in multi-token (`CNT = 2..8`) MoE deduplication kernels. At 2–3 bits per weight, each 128-byte DRAM cacheline holds 256–512 weights — far higher arithmetic intensity per byte than FP8 or BF16 — so ALU efficiency directly gates effective memory bandwidth. Keeping the LUT at 64 bytes (`Q2G_PAIR_H[16]`) avoids the constant-cache thrashing seen with 2–4 KB byte-indexed tables.

## Results

Warmed bidirectional A/B benchmarks on cold 40-layer weights (Apple M5 Ultra, 80 GPU cores):

| Kernel (40 layers, cold DRAM) | Old FP32 ALU / 3-word | New `PAIR_H` + `half4` | Speedup |
|---|---:|---:|---:|
| `M = 1` `QH2` `w13` (5 experts, 1.47 GB) | 1.989–2.050 ms (719–741 GB/s) | **1.732–1.735 ms (850–851 GB/s)** | **+16.6%** |
| `M = 5` `QH2` `w13` dedup (16 unique experts) | 7.994 ms (590.2 GB/s) | **5.030 ms (938.1 GB/s)** | **+58.9%** |
| `M = 5` `QH3` `w2` dedup (16 unique experts) | 5.053 ms (653.7 GB/s) | **4.619 ms (715.1 GB/s)** | **+9.4%** |
| `M = 5` `QH4` dense (`10240 x 5120`, 40L) | **1.833 ms (643.5 GB/s)** (`float4`) | 1.885 ms (625.8 GB/s) (`half4`) | **-2.8% (rejected for QH4)** |

End-to-end 40-layer `--turbo` (`QH4 + QH25 + Swift 0.90`, combined with fused `csa2_h32`):
- Direct Coding DSpark (`384 tok`): `136.1 -> 145.6 tok/s` (`+7.0%`, ~12% faster per verify step).
- Verify DSpark (`192 tok`, pure MTP): `138.3 -> 149.4 tok/s` (`+8.0%`).
- Coding Serial `M = 1`: `85.9 -> 87.5 tok/s` (`11.64 -> 11.43 ms/tok`).

## Tradeoffs and pitfalls

- **Not a win for `QH4`:** On 4-bit `QH4` (`Q4G_LUT[16]` = 64 bytes), `float4` beat `half4` (`1.833 ms` vs `1.885 ms` at `M = 5`; `1.494 ms` vs `1.604 ms` at `M = 1` in `dsx-metal`, and `18.71 ms` vs `19.14 ms` end-to-end `M = 1` on Flash-422B in `m5x`) because `bfloat4 -> float4` is a free 16-bit shift whereas `bfloat4 -> half4` executes a real format conversion, and 4-bit has half the weights per byte of 2-bit so it is already DRAM-bound rather than ALU-bound.
- **Store rotated MoE activations in `half`, not `bfloat`, when using `half4` dots (`m5x`):** If `hadamard32` writes rotated activations as `bfloat` and the `QH2`/`QH3` kernel casts `half4(*bfloat4*)` inside its inner `K` loop, the `bf16 -> f32 -> f16 -> f32` conversion overhead negates the FP16 ALU advantage (`17.54 ms` with `float4(bfloat4)` vs `17.81 ms` with `half4(bfloat4)` on Flash-422B `M = 1`). Write dedicated rotated MoE buffers directly as `half` if using `half4` dots.
- **FP16 dynamic range check:** Because `bfloat16` has 8 exponent bits while `half` has 5 (max 65,504), keep `half` accumulation strictly scoped to a single 8–16 weight unscaled inner-block dot and immediately promote to FP32 before multiplying by the block scale and summing across `K`.
- **Avoid 2–4 KB byte-indexed LUTs on Metal:** Earlier 256-entry `float4` (`4 KB`) and `float2` (`2 KB`) tables caused severe constant-cache bank contention on Apple Silicon; cap constant LUTs at 64–256 bytes.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Shared-memory lookup-table FP4 decode (FLUTE pair LUT, scaled byte-plane LUT, Volta half2 pair LUT)](<./smem-lut-fp4-decode.md>)
- [Lookup-free small-codebook decode via byte permute (prmt / v_perm)](<./byte-permute-register-lut-decode.md>)
- [On-GPU load-time Hadamard-32 Lloyd-Max quantization with asymmetric MoE w13/w2 precision (QH4 / QH25)](<./on-gpu-hadamard-lloyd-max-load-quant.md>)
- [Apple M5 Ultra Metal memory bandwidth ceiling and 18-simdgroup/core occupancy cliff](<../low-level-gpu/apple-m5-ultra-metal-bandwidth-occupancy-cliff.md>)

<!-- END GENERATED REFERENCES -->
