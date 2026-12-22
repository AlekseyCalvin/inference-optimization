---
id: cdna3-dpp-hadamard-h256-and-1group-per-block-dit-fusion
name: "4-cycle VALU DPP 256-point regular Hadamard (ConvRot H_256) and 1-group-per-block vs 1-row-per-block DiT fusion on CDNA 3"
category: launch-fusion
secondary_categories:
  - low-level-gpu
  - quant-weights
summary: "On AMD MI325X (gfx942), implementing the 256-point regular Hadamard transform (H_4^⊗4) with 4-cycle VALU DPP for strides 1 and 4 (replacing 6 of 9 ds_bpermute LDS crossbar shuffles), Wave64 shuffles for stride 16, and a single 1 KB LDS sync for stride 64 accelerates ConvRot activation prep; fusing gated-residual + AdaLN RMSNorm + H_256 + FP8 quant into one pass eliminates HBM round-trips at D=5376, whereas for wide FFN=14336 SwiGLU+H_256, launching 1 group per block (645K tiny 1 KB LDS blocks) + separate vectorized FP8 quant beat a single 1-row-per-block 28-sync fused kernel."
hardware:
  - AMD Instinct MI325X (gfx942, CDNA3, 304 CUs, 256 GiB HBM3E)
hardware_features:
  - CDNA 3 VALU DPP (quad_perm, row_ror 4/8/12)
  - Wave64 __shfl_xor
  - 1 KB LDS single-sync exchange (16 waves/SIMD)
model_features:
  - ConvRot group-256 regular Hadamard (H_256 = H_4^⊗4, not Sylvester FWHT)
  - 50-block DiT with modal AdaLN (D=5376, INNER=7168, FFN=14336)
  - dual FP8 base + pre-rotated BF16 LoRA consumers
models:
  - MiniMax-H3-31B
  - Krea-2-14B
bottleneck: memory bandwidth
related:
  - amd-dpp-wave-reductions
  - fused-fwht32-in-norm-and-attention-epilogues
  - convrot-int8-to-cdna3-fp8-and-prerotated-lora-bypass
  - fused-gate-up-swiglu
  - metal4-nax-int8-convrot-dit-gemm-and-lowrank-h64
projects:
  - project: difx
    status: default
    date: 2026-12-21
    result: "MI325X (gfx942): Wave 7B DPP H_256 + fused DiT glue kernels cut H3 5.17s E2E from 16.92 -> 16.82 s while preserving unmerged BF16 LoRA audio; Wave 7D replacing 1-row-per-block 28-sync swiglu_convrot_quant_d14336 with 1-group-per-block (645K blocks, 1 KB LDS) swiglu_convrot256_bf16 + vectorized quantize_rowwise_fp8_bf16 and Wave 7E Krea 2 full register fusions helped take H3 5.17s to 13.25 s (14.55 s E2E) and Krea 2 1024x576 to 0.653 s (8.97x vs baseline)"
lineage:
  origin: "Original CDNA 3 VALU-DPP H_4^⊗4 implementation and occupancy-vs-fusion split benchmarked in difx on MI325X."
  credit:
    - difx contributors
    - AMD GCN/CDNA DPP ISA documentation
  confidence: high
  source_urls:
    - https://gpuopen.com/learn/amd-gcn-assembly-cross-lane-operations/
---

## What it does

ConvRot quantized models rotate every activation vector in 256-element blocks using the **regular 256-point Hadamard matrix** `H_256 = H_4 ⊗ H_4 ⊗ H_4 ⊗ H_4`, where `H_4(a, b, c, d) = 0.5 * (s - 2a, s - 2b, s - 2c, s - 2d)` with `s = a + b + c + d` (distinct from standard Sylvester `+-1` FWHT). Running `H_256` with naive `__shfl_xor` compiles to nine `ds_bpermute` LDS crossbar hops per element and stalls small glue kernels across 50 DiT blocks (200 linear inputs per step).

This technique implements `H_256` with **4-cycle VALU DPP** for the two intra-row radix-4 stages (6 of 9 lane exchanges), pairs it with a fused `gated_residual + modal_AdaLN_RMSNorm + H_256 + FP8_quant + BF16_rotated_out` kernel at `D = 5,376`, and applies a counter-intuitive **1-group-per-block split** for wide `FFN = 14,336` SwiGLU and `INNER = 7,168` output projections where full row-level fusion serialized on barriers.

## How it works

1. **4-cycle VALU DPP radix-4 `H_256` (`dpp_h256_wave64`):**
   - A 256-thread block (4 wave64s) owns one 256-element group (`threadIdx.x = 0..255`).
   - **Stage 0 (stride 1, intra-quad):** Three VALU DPP `quad_perm` moves (`0xB1`, `0x4E`, `0x1B`) compute the 4-element sum `s` across lanes `0..3` in 4-cycle VALU instructions, then `v = 0.5f * (s - 2.0f * v)`.
   - **Stage 1 (stride 4, intra-16-lane DPP row):** Three VALU DPP row rotates (`row_ror:4`, `row_ror:8`, `row_ror:12` via `__builtin_amdgcn_update_dpp`) sum the 4 quads within each 16-lane DPP row with zero LDS crossbar traffic.
   - **Stage 2 (stride 16, cross-row within wave64):** Three Wave64 `__shfl_xor` exchanges (`16`, `32`, `48`) complete the 64-element transform inside each wave.
   - **Stage 3 (stride 64, cross-wave):** One write to a **1 KB LDS** array (`float s[256]`), **one `__syncthreads()`**, and a 4-way sum across `s[lane + {0, 64, 128, 192}]` finishes `H_256`.
   - Total cost: 6 VALU DPP moves, 3 `ds_bpermute`, 1 KB LDS, and 1 barrier.
2. **Fused single-pass `D = 5,376` residual + AdaLN RMSNorm + `H_256` + dual FP8/BF16 output (`gated_res_rmsnorm_modal_convrot_quant_d5376_bf16`):**
   - One block per token row (`total_seq` blocks, 256 threads) caches all 5,376 floats in LDS (~21 KB), applies the prior sub-layer's gated residual add (`h += gate * po`), computes RMSNorm + modal `(shift, scale)` modulation, rounds to BF16 to match exact reference precision, runs 21 groups of `dpp_h256`, writes both the rotated BF16 tensor (for the pre-rotated LoRA bypass) and row-wise FP8 `e4m3fnuz` + per-row FP32 scale directly into the GEMM scratch buffers.
   - Eliminates separate residual-add, norm, rotation, and quantization HBM passes for both MSA and MLP entry (100 block entries/step).
3. **Why `FFN = 14,336` SwiGLU and `INNER = 7,168` out-proj split into 1-group-per-block (`swiglu_convrot256_bf16`) + separate vectorized FP8 quant:**
   - A 1-row-per-block fused kernel (`swiglu_convrot_quant_d14336_bf16`) must loop over `14,336 / 256 = 56` groups serially inside one 256-thread block (`56` barriers per block, ~57 KB LDS -> only 1 block/CU, low wave occupancy).
   - Splitting into **1 group per block** (`(cm * 14336) / 256` blocks — e.g. `645,120` blocks at 11,520 rows, **1 KB LDS**, **16 waves/SIMD**, 1 sync!) that fuses `SwiGLU + dpp_h256 -> d_act_bf16`, immediately followed by a lightweight vectorized `quantize_rowwise_fp8_bf16` (`128-bit` loads, 0 LDS rotation work), saturated all 304 CUs and beat the monolithic 1-row-per-block fused kernel on MI325X!
   - The same 1-group-per-block pattern (`convrot256_bf16_to_bf16` + `quantize_rowwise_fp8_bf16`) also beat the 28-sync 1-row-per-block kernel for `INNER = 7,168` attention output projection (`out_proj`).

## Why it fits the hardware and the model

CDNA 3 (`gfx942`) has 304 CUs and 64 KB LDS per CU. Monolithic 1-row-per-block kernels at `K = 7,168` or `14,336` burn 28–56 KB of LDS and 28–56 sequential `__syncthreads()` per row, choking occupancy to 1–2 blocks/CU even when `M = 11,520`. Conversely, at `K = 5,376` (21 groups) with a residual add + RMSNorm reduction that genuinely needs a row-wide pass anyway, one fused LDS-cached pass saves four full HBM round-trips. Splitting `SwiGLU + H_256` at 1 group per block gives `1 KB LDS` (max wave occupancy) and leaves the row-max reduction to a tiny streaming quantizer that reads the already-L2-warm rotated BF16 buffer at near-peak bandwidth.

## Results

Measured on 1x AMD Instinct MI325X (`gfx942`, 304 CUs) in `difx`:

| Optimization Stage | Workload | Measured Result |
|---|---|---|
| Wave 7B: DPP `H_256` + fused `D=5376` residual/AdaLN/ConvRot/quant | MiniMax-H3 `5.17 s` (`1024x576`, 8 steps) | `16.92 s -> 16.17 s` pure inf (`16.82 s` E2E) while keeping lossless BF16 LoRA |
| Wave 7D: 1-group-per-block `swiglu_convrot256_bf16` (`645k` blocks, 1 KB LDS) + vectorized FP8 quant (replacing 28/56-sync 1-row-per-block kernels) + FA/Sol improvements | MiniMax-H3 `5.17 s` (`1024x576`, 8 steps) | `14.82 s -> 13.55 s` H3 pure inf (`14.97 s` E2E; `13.25 s` / `14.55 s` E2E after Wave 7F) |
| Wave 7E: Krea 2 full register fusions (`bias_swiglu_quant_fp8_d8192`, `krea_swiglu_quant_d16384`) | Krea 2 14B (`1024x576`, 8 steps) | `0.729 s -> 0.653 s` pure inf (`74.7–76.9 ms/step`, **8.97x** vs `5.86 s` baseline) |

## Tradeoffs and pitfalls

- **Do not assume deeper fusion always wins on CDNA 3:** Fusing `SwiGLU + H_256 + row-wise FP8 quant` into one block at `K = 14,336` looked optimal by HBM byte count (`1.98 GB/block` saved on paper), but lost in wall time to a 2-kernel 1-group-per-block `H_256` + vectorized FP8 quant split because 56 sequential barriers and 57 KB LDS crushed CU occupancy. Always benchmark occupancy-limited wide-K row fusions against 1-group-per-block + streaming quant.
- **Regular Hadamard (`H_4^⊗4`) is NOT Sylvester FWHT (`H_2^⊗8`):** ConvRot checkpoints use the regular Hadamard matrix where every row sums to `+1` (`0.5 * (sum - 2 * x_i)` per radix-4 stage), not the `+-1` XOR butterfly of Sylvester FWHT. Using Sylvester FWHT silently corrupts every projection output.
- **Explicit BF16 rounding before `H_256`:** Rounding normalized activations to BF16 before running `H_256` matches reference ComfyUI precision and prevents small drift across 50 DiT layers.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [AMD GCN Assembly Cross-Lane Operations](<https://gpuopen.com/learn/amd-gcn-assembly-cross-lane-operations/>)

## Related techniques

- [DPP lane permutes for wave reductions on CDNA](<../low-level-gpu/amd-dpp-wave-reductions.md>)
- [Fused unnormalized 32-point Walsh-Hadamard epilogues inside RMSNorm, hyper-connection, and attention kernels](<./fused-fwht32-in-norm-and-attention-epilogues.md>)
- [Load-time ConvRot INT8-to-FP8 (e4m3fnuz) conversion with 127/240 scale remap and orthogonally pre-rotated BF16 LoRA bypass on CDNA 3](<../quant-weights/convrot-int8-to-cdna3-fp8-and-prerotated-lora-bypass.md>)
- [Fused gate + up + SwiGLU (shared expert, MLP and expert GEMM1)](<./fused-gate-up-swiglu.md>)
- [Apple10 NAX INT8xINT8->INT32 DiT GEMMs with fused ConvRot-256, coalesced gated-residual epilogues, and absorbed-H64 low-rank quantization](<../gemm-gemv/metal4-nax-int8-convrot-dit-gemm-and-lowrank-h64.md>)

<!-- END GENERATED REFERENCES -->
