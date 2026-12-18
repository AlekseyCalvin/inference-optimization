---
id: fused-deltanet-gdp-conv-recurrence-norm-megakernel
name: Layer-wise fused DeltaNet/GDP conv1d, decay/beta, recurrence, and gated RMSNorm megakernel
category: linear-attention-ssm
secondary_categories:
  - launch-fusion
  - low-level-gpu
  - moe
summary: "Fuse short causal depthwise conv1d + SiLU (buffered in on-chip threadgroup/shared memory), FP32 log-decay and beta projections, register-resident recurrent state update, and Mamba2 gated RMSNorm (+ optional output Hadamard transform) into a single GPU dispatch per linear-attention layer for decode and speculative verify (M <= 12). Eliminates intermediate DRAM round-trips and 64-80 full-GPU barriers per forward pass on Apple M5 Ultra."
hardware:
  - Apple M5 Ultra
hardware_features:
  - Metal 4.1 MTLDispatchTypeConcurrent compute encoder
  - threadgroup shared memory (16.9 KB SMEM staging)
  - 32-lane simd_shuffle_xor reductions
model_features:
  - Gated DeltaProduct (GDP) linear attention with 3 Householder updates and conv1d K=4
  - Mamba2 gated RMSNorm (rmsnorm(o * silu(gate)) * w)
  - ReplaySSM speculative verify staging
  - Hadamard-32 rotated quantized output projection (QH4)
models:
  - Mistral-5-Nano-95B-A7B
  - Mistral-5-Flash-422B-A24B
bottleneck: latency/launch
projects:
  - project: m5x
    status: default
    date: 2026-12-17
    result: "Apple M5 Ultra (80-core GPU, 512 GiB unified memory, Metal 4.1): removes 64 barriers/step on Nano-95B and 80 barriers/step on Flash-422B (10 -> 7-8 barriers/block). Nano --turbo M=1 136.2 -> 142.1 tok/s (+4.3%, 7.34 -> 7.04 ms); Nano Q8_0 M=1 113.4 -> 118.7 tok/s (+4.7%, 100% character-identical across 48 tokens) and verify MTP 161.6 -> 175.4 tok/s (+8.5%); Flash-422B --turbo M=1 53.0 -> 54.5 tok/s (+2.8%, 18.88 -> 18.35 ms); Flash Q8_0 Gate 1 batch invariance identical to 5 decimal places (0.33770 / 0.36600)"
lineage:
  origin: "Fuses the four serial decode stages of Mistral 5 Gated DeltaProduct (conv1d+SiLU, decay/beta, Householder-3 recurrence, Mamba2 gated RMSNorm+FWHT32) into one Metal megakernel (`gdp_fused_core_decode`) in m5x, extending split GDN register-resident kernels."
  credit:
    - m5x contributors
  source_urls: []
  confidence: high
related:
  - gdn-causal-conv1d-silu-fused
  - gdn-decode-register-resident-state
  - gdn-gated-rmsnorm-half-warp
  - replay-ssm-verify-rollback
  - shortcut-moe-mixer-concurrency-metal
  - constant-b-adaptive-two-branch-tree-recurrent-replay
---

## What it does

In Gated DeltaNet (GDN) and Gated DeltaProduct (GDP) linear-attention layers, decode and speculative verification (`M <= 12`) conventionally execute four tiny sequential dispatches separated by full-GPU barriers:

1. `conv1d_silu_decode` (depthwise `K=4` causal conv1d + SiLU, writing transformed `Q/K/V` back to device memory)
2. `decay_beta` (`softplus` / lower-bound decay `g` and sigmoid `beta`, writing to device scratch)
3. `recurrence` (reading `Q/K/V/g/beta` back from device memory, updating `S[H, dv, dk]`, writing `O` to device scratch)
4. `o_norm_mamba2` (reading `O` and `gate` from device memory, computing gated RMSNorm and optional `fwht32` rotation for quantized `wo`)

Each dispatch launches only 3–160 threadgroups on an 80-core GPU, leaving cores idle while paying 2–3 full-chip `MTLBarrierScopeBuffers` drains and multiple DRAM round-trips per layer. The fused megakernel collapses all four stages into **one single dispatch** of `H` threadgroups (1 threadgroup per head, 256 threads = 8 SIMDgroups), keeping `conv1d` outputs, recurrent state `S`, and norm intermediates strictly on chip in shared memory and registers.

## How it works

1. **Grid & register layout (`grid = (H, 1, 1)`, `threads = 256`):**
   - Each threadgroup owns one linear-attention head `h` (`dv = 64`, `dk = 128`, `num_hh = 3` Householder updates).
   - Each of the 8 SIMDgroups owns 8 contiguous `dv` rows (`8 × 8 = 64`), and each of the 32 lanes owns 4 `dk` elements (`32 × 4 = 128`), holding the head's FP32 state slice in **32 FP32 registers per thread** (`s0..s7` as `float4`).
2. **Pure on-chip SMEM `conv1d + SiLU` (`threadgroup bfloat qkv_s[12 * 704]` = 16.9 KB):**
   - Instead of writing convolved `Q/K/V` back to device memory (`qkv_gate`) with a `mem_device` fence, all 256 threads cooperatively compute the `K=4` depthwise causal conv1d + SiLU for head `h`'s `704` channels (`q:128 + k:3*128 + v:3*64`) across `m = 0..M-1` directly into `qkv_s` (`mem_threadgroup` barrier only).
   - During speculative verify (`is_spec_verify`), raw pre-conv inputs are staged into `all_conv_win` for `ReplaySSM` commit, while `conv_state` stays read-only.
3. **Inline FP32 `decay`/`beta` and Householder-3 recurrence:**
   - For each token `m = 0..M-1`, `g` and `beta[0..2]` are computed inline from `gdp_dec_beta`, `A_log`, and `dt_bias` (including optional Flash `-20.0` decay lower bound), staged into `all_rep_g`/`all_rep_beta` when verifying, and immediately applied to register-resident `s0..s7`.
   - Normalized `k` and `v` are read straight from `qkv_s`, updating `s0..s7` via 3 rank-1 Householder steps and reading `o = S @ (l2norm(q) * q_scale)` into a 64-float threadgroup buffer `o_s`.
4. **Inline Mamba2 gated RMSNorm + uniform-mask `fwht32_lane4`:**
   - SIMDgroup 0 reads `o_s` and the un-convolved `gate` slice, computes `x = o * silu(gate)` and its 64-element RMSNorm, and applies `fwht32_lane4` when `wo` is Hadamard-quantized (`QH4`).
   - **Critical SIMD uniformity detail:** All 32 lanes of SIMDgroup 0 execute `simd_shuffle_xor` (using `l16 = lane & 15` so lanes `16..31` mirror lanes `0..15` with zero warp divergence), and only `lane < 16` writes out the 64 `bfloat` elements (`16 × bfloat4`).
5. **Co-scheduling with Shortcut MoE:**
   - Inside `MTLDispatchTypeConcurrent`, the fused megakernel replaces 3 serial stages, leaving a clean `moe_done` (`1..5`) state machine so routed MoE stages still overlap cleanly with GDP projections and the megakernel, reducing each GDP+MoE block from 10 to 7–8 barriers.

## Why it fits the hardware and the model

On Apple Silicon GPUs, `MTLBarrierScopeBuffers` drains all 80 cores and flushes L1/coherency domains; removing 2 barriers per GDP layer across 32–40 linear layers cuts 64–80 full-chip stalls per decode token. Because head `h`'s entire `Q/K/V` channel footprint (`704` `bfloat16` values × `M <= 12` = 16.9 KB) fits comfortably in Metal's 32 KB threadgroup memory, eliminating device-memory write-back of `qkv_gate`, `gdp_g`, `gdp_b`, and `gdp_o` turns a four-kernel barrier chain into a single register-and-SRAM pass.

## Results

Measured on Apple M5 Ultra (80-core GPU, 512 GiB unified memory, Metal 4.1) in `m5x` (A/B vs split 4-kernel GDP path):

| Model & Mode | Workload | Split 4-Kernel GDP | Fused GDP Megakernel | Delta |
|---|---|---:|---:|---:|
| Mistral-5-Nano-95B (`--turbo`, `QH4+QH3`) | 2K bench `M=1` | 136.2 tok/s (`7.34 ms`) | **142.1 tok/s (`7.04 ms`)** | **+4.3%** |
| Mistral-5-Nano-95B (`Q8_0 + MXFP4`) | Serial `M=1` (48 tok) | 113.4 tok/s | **118.7 tok/s** | **+4.7%** (100% char-exact) |
| Mistral-5-Nano-95B (`Q8_0 + MXFP4`) | `verify` MTP | 161.6 tok/s | **175.4 tok/s** | **+8.5%** |
| Mistral-5-Flash-422B (`--turbo`, `QH4+QH25`) | 2K bench `M=1` | 53.0 tok/s (`18.88 ms`) | **54.5 tok/s (`18.35 ms`)** | **+2.8%** |
| Mistral-5-Flash-422B (`Q8_0 + MXFP4`) | `verify` Gate 1 (`M=1x16/4x4/16x1`) | `0.33770 / 0.36600` | **`0.33770 / 0.36600`** | Bit-identical (5 dp) |

## Tradeoffs and pitfalls

- **Never put `simd_shuffle_xor` inside `if (lane < 16)`:** On Metal, calling `simd_shuffle_xor` under a divergent `lane < 16` predicate produces undefined lane exchanges and corrupts `fwht32_lane4` / RMSNorm sums. Keep all 32 lanes of SIMDgroup 0 active during shuffles (`lane & 15u`) and predicate only the final store.
- **Avoid `mem_device` bounces inside the megakernel:** An earlier draft that wrote convolved `Q/K/V` back to device `qkv_gate` and synchronized with `threadgroup_barrier(mem_flags::mem_device)` was slower and risked cross-TG coherence hazards; pure `threadgroup` SMEM staging (`M <= 12`) is both faster and race-free.
- **Guard `M <= 12`:** For prefill and wide burst verification (`M >= 13`), SMEM size (`M * 704 * 2 B`) exceeds 32 KB; fall back cleanly to the tiled multi-kernel prefill/wide-verify GDP path.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Parallel causal depthwise conv1d + SiLU (+ q/k L2-norm) for GDN](<./gdn-causal-conv1d-silu-fused.md>)
- [GDN decode with the head's 128x128 state in registers, gated norm fused](<./gdn-decode-register-resident-state.md>)
- [Gated RMSNorm for GDN outputs with a half-warp per head](<./gdn-gated-rmsnorm-half-warp.md>)
- [ReplaySSM: read-only recurrent state during verify, replay accepted tokens](<./replay-ssm-verify-rollback.md>)
- [Shortcut Latent MoE and mixer concurrency inside MTLDispatchTypeConcurrent](<../moe/shortcut-moe-mixer-concurrency-metal.md>)
- [Constant-B adaptive 2-branch speculative tree with NoPE and SMEM recurrent-state replay](<../speculative/constant-b-adaptive-two-branch-tree-recurrent-replay.md>)

<!-- END GENERATED REFERENCES -->
