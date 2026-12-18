---
id: producer-epilogue-activation-quant
name: Producer kernels emit the next GEMV's quantized activations
category: launch-fusion
secondary_categories:
  - gemm-gemv
  - numerics
  - quant-weights
summary: The kernel that produces an activation (RMSNorm, SiLU-mul/SwiGLU, gated norm,
  hyper-connection mix, attention output gate, a GEMV's last-block epilogue) also writes it in the
  next matmul's input format (Q8_0 int8 + per-32 scale, FP8 E4M3 + block scales, or fp16), so no
  standalone quantize or convert kernel runs between them.
hardware:
  - RTX 3090 (sm_86)
  - H100 (sm_90a)
  - H200 (sm_90a)
  - B200 (sm_100a)
  - RTX 5090 (sm_120a)
  - V100-SXM2-32GB (sm_70)
  - AMD Instinct MI325X (gfx942)
  - "GTX TITAN X (Maxwell, sm_52)"
hardware_features:
  - warp shuffles for the block absmax (__shfl_xor_sync / warp_max)
  - dp4a and INT8 mma.sync consumers (Q8_0)
  - FP8 E4M3 / MXFP8 block-scaled cuBLASLt
  - fp16 tensor cores (V100)
  - MFMA FP8 on CDNA3 (FNUZ)
  - atomic last-arriver counter
  - CUDA graphs
model_features:
  - Q8_0 / FP8 activations for every dense projection
  - Gated DeltaNet gated RMSNorm output
  - hyper-connection (HC) residual mixes
  - MLA q_a rmsnorm
  - router top-6
  - gated attention output
models:
  - Qwen4-35B-A3B
  - Qwen3.8-Flash-Next
  - Qwen3.5 0.8B-27B
  - Qwen3.8-27B
  - DeepSeek-V4.1-Flash-1017
  - Nanbeige4.3-3B
bottleneck: latency/launch
related:
  - q8-0-planar-dp4a-gemv
  - fp8-block-scaled-cublaslt
  - hyper-connection-fusion
  - gdn-gated-rmsnorm-half-warp
  - fused-residual-add-rmsnorm
  - deferred-rmsnorm-into-consumer-gemm
  - fused-gate-up-swiglu
  - attention-output-gate-fused-epilogue
  - in-gemm-last-cta-split-k-reduce
  - decode-small-kernel-fusion-sweep
  - deterministic-fixed-order-reductions
projects:
  - project: q4x
    status: default
    date: 2026-12-05
    result: removes quantize_f32_to_q8, which Wave 3 traces showed launched 144 times per step (0.23 ms)
      on 2x RTX 3090, Qwen4-35B-A3B; landed with split-K GEMV changes (out_proj/o_proj 20.4 -> 16.5
      us) as part of 13.10 -> 12.4 ms/step, not isolated; eval T=8 KL 0.15160 / 90.02%
  - project: pocket-engine
    status: default
    date: 2026-10-12
    result: FP8 layers add no quantization pass and steps stay graph-replayable; with FP8 overall,
      Qwen3.8-27B on H100 1,107 tok/s vs 898 bf16 at 64 in flight, Qwen3.5-9B --fp8 on RTX 5090
      2,508 vs 1,519 tok/s (whole FP8 path, not this fusion alone)
  - project: volta
    status: default
    date: 2026-10-23
    result: "V100, DeepSeek-V4.1-Flash: one session head-parallel 13.01 -> 12.72 ms (78.6 tok/s),
      data-parallel 18.79 -> 18.62 ms, 64 sessions 41.5 -> 41.3 ms; KL 0.131 HP / 0.128 DP. Folding
      vprep into the matmul prologue instead: +0.3 ms HP, +0.9 ms DP (rejected)"
  - project: dsx
    status: default
    date: 2026-10-18
    result: "MI325X, DeepSeek-V4.1-Flash: part of cutting ~600 small launches per batched step; not
      measured separately in the commit"
  - project: qfnx
    status: reverted
    date: 2026-12-08
    result: "RTX 3090, Qwen3.8-Flash-Next: HC site fused with its quantize slower at every T (T=1 26.7
      vs 25.9 us per site, T=5 49.5 vs 44.2); only tied on RTX 5090; differed from unfused by 2e-7
      (breaks exact mode); dropped for write_read + quantize"
  - project: nbx
    status: default
    date: 2026-12-10
    result: "NVIDIA GeForce RTX 3090 (230 W cap, Nanbeige4.3-3B Q4_K_M): fusing INT8 MMA B-fragment activation staging into rmsnorm_quant (grid=(M, D/256) so M=1 spreads across 12 SMs), attn_combine (4 warps = 4 chunks of 32 per 128-dim head), and df_conv_in_quant eliminated 132 of 211 act_quant launches per speculative step, cutting plain decode 7.34 -> 7.10 ms/tok (p=4096 114.8 -> 116.7 tok/s) and spec step 10.72 -> 10.60 ms with bit-identical logits (KL 0.032360461 before and after)"
  - project: "other:sm52-llama-cpp"
    status: adopted
    date: 2026-12-06
    result: "4x GTX TITAN X (sm_52), Qwen4-35B-A3B UD-Q4_K_XL: fusing 7-line warp Q8_1 quantize
      into dsv4_hc_pre_f32 compiled at REG:32 STACK:0 with 0 byte diffs across 1,152 floats (6/6
      cache hits, 0 misses), eliminating first-consumer quantize_row_q8_1_cuda launches"
lineage:
  origin: "A common fusion with several independent origins in our projects. pocket-engine
    (2026-10-12), dsx AMD (2026-10-18) and volta (2026-10-23) built it with no outside source cited
    in their commits or design docs. q4x took it from Strata's STRATA_Q8_INPLACE flag (alesha-pro's
    qwen4-opt Strata fork) and from seppia PR #22's inline act_q8 GEMV epilogues (sfumato-ai). vLLM
    and others fuse RMSNorm with FP8 quant as a standard custom op (general knowledge, no URL in our
    sources)."
  credit:
    - project contributors (pocket-engine, volta, dsx sessions)
    - "@superalesha (alesha-pro/Strata qwen4-opt)"
    - Niko1221 / @coldniko (Strata)
    - sfumato-ai (seppia)
    - "@FraZuppichini (pointed the project team to seppia)"
    - DeepSeek (act_quant scale rule used by dsx)
  confidence: high
  source_urls:
    - https://github.com/Niko1221/Strata
    - https://github.com/alesha-pro/Strata
    - https://github.com/sfumato-ai/seppia.git
    - https://x.com/FraZuppichini/status/2128867971699261661
---

## What it does

A quantized GEMV consumes its activation in a specific format: int8 values with one scale per 32 (Q8_0, for dp4a and
INT8 MMA), FP8 E4M3 with per-128 or per-32 block scales (cuBLASLt block-scaled FP8), or fp16 (V100 tensor cores). The
straightforward engine computes the activation in fp32 or bf16, writes it to global memory, launches a small
quantize/convert kernel that reads it back and writes the quantized copy, and only then launches the GEMV. At decode,
that is one extra launch and one extra global round trip per projection, and there are many projections: q4x's Wave 3
trace showed `quantize_f32_to_q8` launched 144 times per step.

The fix is to move the quantization into the kernel that already holds the values in registers. The RMSNorm, the SiLU
multiply, the gated norm, the hyper-connection mix or the GEMV epilogue computes the block absmax, writes the int8 or
FP8 codes and the scale beside (or instead of) its normal output, and the next GEMV reads them directly. Five the project team
engines did this. Four kept it; one dropped it on sm_86 because it was slower there.

## How it works

**Block quantization in the epilogue.** Map one quantization block onto a fixed group of lanes so the absmax is a
short shuffle reduction:

- q4x Q8_0: one warp holds 32 consecutive values, one per lane. `q8_emit_warp` (`common.cuh:34-42`) does
  `amax = warp_max(|v|)`, `q = clamp(rint(v * 127/amax), -127, 127)`, writes `xq[blk*32 + lane]`, and lane 0 writes
  `xd[blk] = amax/127`. This is the same arithmetic as the standalone `quantize_f32_to_q8` (`gemv.cuh:76-96`), which
  is why the HC version is documented as bit-identical.
- pocket-engine FP8 (`fp8.cuh`): each lane holds 8 consecutive values, and `quant8` reduces the absmax over 16 lanes
  (a 128-value Block128 group, Hopper cuBLASLt) or 4 lanes (a 32-value MXFP8 group, Blackwell). Block128 stores an f32
  scale `amax/448`; Mx32 stores an E8M0 exponent from `mx_exp(amax)`, the smallest e with `amax / 2^e <= 448`, into
  cuBLASLt's 128-row x 4-block tiled scale layout (`mx_index`). Producers get an `Fp8Out {q, s, mode, rows}` argument;
  mode 0 means no FP8 copy.
- dsx MI325X (`gemv.h` `quant32`): 4 values per lane, 8 lanes per 32-block, DeepSeek's `act_quant` rule
  (`scale = pow2_ceil(amax / 448)` on the OCP E4M3 grid), stored as FNUZ codes with the scale doubled, because CDNA3's
  FNUZ FP8 value is the OCP value divided by 2.
- volta V100: the reference rounds activations through FP8 in blocks of 32 before the fp16 matmul, so `vrms_xh` and
  `vfp8_xh` apply that rounding and write the fp16 copy (`xh`) in the same blocks of 32.

**Which producers.** Every kernel whose output feeds a quantized GEMM:

| Engine | Producers that emit the next input |
|---|---|
| q4x | GDN gated RMSNorm (`gdn_gated_rmsnorm_sigmoid`, y_q8/y_d8), HC up-mix (`hc_up_mix_q8w`, mixed_xq/xd), QSA reduce_gate, DFlash2 conv + residual + RMSNorm (`df2_dyn_conv_resid_rmsnorm`, draft_xq) |
| pocket-engine | RMSNorm, SiLU-and-multiply, the gated delta rule's output norm, the gated attention output; an FP4 output layer reads an FP8 copy of the final norm |
| volta | the hc step before attention (x's fp16 copy), the q-latent norm `vrms_xh` (q_b's input), the FP8 rounding of o `vfp8_xh` (o_a's input) |
| dsx AMD | hc_step's last block (rmsnorm -> bf16 -> FP8 codes/scales + bf16), and gemv2's last-block posts: q_a RMSNorm, wo_a bf16 rounding, router top-6, SwiGLU |

**Zero the consumer's output while you are there.** Split-K and atomic-accumulate GEMVs need a zeroed output buffer.
volta's producers also zero the consumer's output (`hc` zeroes qkv, `vrms_xh` zeroes q, `vfp8_xh` zeroes r), and q4x's
gated norm takes a `zero_out` pointer that it clears for the split-K `out_proj`. That removes a memset node too.

**Last-block epilogues.** When the producer is itself a multi-block GEMV, no single block holds the full output, so a
norm or top-k over the whole vector cannot run in the epilogue directly. dsx's gemv2 uses an atomic counter per job
group: each block stores its results, then `atomicAdd(cnt, 1) == expect - 1` elects the last block, which reads the
complete output with device-scope loads and runs the post-op (RMSNorm + FP8 quant, bf16 rounding, router top-6, or
SwiGLU for a routed expert slot) and writes the next GEMV's activation. The same pattern appears in hc_step's `XOut`.

```
// producer epilogue, one warp per 32-value block (q4x style)
float y = normalize_and_gate(...);            // value already in a register
if (y_out) y_out[i] = y;                      // optional fp32 copy for non-quantized consumers
if (y_q8) {
  float amax = warp_max(fabsf(y));
  y_q8[i] = clamp(rint(y * (127 / amax)));    // same formula as the standalone kernel
  if (lane == 0) y_d8[i / 32] = amax / 127;
}
```

## Why it fits the hardware and the model

At decode the activations are tiny (a few KB per token) and the projections are many, so the standalone quantize
kernel costs almost nothing in bytes and a full launch plus a dependency edge in latency. Removing it pays in
launches, not bandwidth. The producer already has the values in registers and is usually one warp per row segment,
so a 32-, 128- or 4x8-lane absmax is a few shuffles. The fusion also keeps the step free of allocation and host
synchronization, which matters for CUDA-graph capture (pocket-engine) and for exact-mode engines that compare
speculative and plain decoding bit for bit (qfnx).

It stops paying when the fused kernel becomes slower than the two kernels it replaces. That happened in qfnx on sm_86:
the HC site already had a tuned two-launch path, and adding the quantize to it cost more per site than the separate
quantize launch. It also stops paying when the conversion is put on the consumer's side instead: volta tried folding
`vprep` into the dense matmul prologue, and every row tile re-converted `x` (up to 20x), on each block's critical path.

## Results

| Project | Hardware, model | Measured | Status |
|---|---|---|---|
| volta | V100-SXM2-32GB, DeepSeek-V4.1-Flash | producers do vprep for three attention matmuls: 1 session HP 13.01 -> 12.72 ms (78.6 tok/s), DP 18.79 -> 18.62 ms; 64 sessions 41.5 -> 41.3 ms; KL 0.131 HP / 0.128 DP. Earlier `bdeb5d4` merged FP8 rounding + fp16 conversion + output zeroing into one `vprep` launch (was three). Rejected alternative, vprep inside the matmul prologue: +0.3 ms HP, +0.9 ms DP | default |
| q4x | 2x RTX 3090, Qwen4-35B-A3B | `quantize_f32_to_q8` (144 launches, 0.23 ms per step in Wave 3) removed from the HC, GDN and QSA paths. [revision omitted] shipped it with split-K `gemv_q8r_mma_splitk_t8` for the 40 out_proj/o_proj (20.4 -> 16.5 us), 8-warp `shared_gu_swiglu_q8_mma_t8` (7.64 us), 1-burst shared down (3.78 us), zero-atomic split-K BF16 dual/aux GEMVs (`gemv_bf16_dual` 2.69 us, aux1 4.09 us); Wave 3/4 step 13.10 -> 12.4 ms; eval T=8 KL 0.15160 / 90.02%. Q8_INPLACE in the GDN gated norm, QSA reduce_gate and DFlash2 conv+rmsnorm was already in the tree by 767ad39 (v0.1.1, 2026-12-05) | default |
| seppia (outside, sfumato-ai) | 2x RTX 3090, Qwen4-35B-A3B | PR #22 (7f8e213), whose fused HC Q8 GEMV epilogues (`gemv_silu_q8`, `gemv_gated_mix`) emit `act_q8` inline, together with an adaptive DFlash2 vocabulary shortlist (fused `gemv_topk` + warp-bitonic top-16) and a persistent `cp.async` MoE: 516 tok/s, against q4x's v0.1.2 (eeec59c) baseline of 13.10 ms/step, 589.9 tok/s DFlash2 at 1M context with NVFP4 KV, 269.0 tok/s live on code_rust. PRs #23 (265ed50: single-CTA gated_mix, double-buffered s8 moe_down, tensor-core split-KV QSA decode, persistent TC QSA indexer) and #24 (734d5c2: wave-aligned gated_mix, 3-stage wgemm_q8 + bm=64 TC QSA prefill, fork/join guarded to sms >= 100) were read in the same brief | source of q4x's version |
| pocket-engine | H100 / RTX 5090, Qwen3.5 and Qwen3.8-27B FP8 | no quantization pass in FP8 layers; the FP8 path as a whole: Qwen3.8-27B-FP8 on H100 1,107 tok/s vs 898 bf16 at 64 in flight (142 requests fit vs 63); Qwen3.5-9B --fp8 on RTX 5090 2,508 vs 1,519 tok/s; agreement with Transformers 209/213 picks | default |
| dsx | MI325X, DeepSeek-V4.1-Flash | gemv2 producer-written FP8/bf16 activations and last-block epilogues, targeting ~600 small launches per batched step; no isolated number | default |
| qfnx | RTX 3090 (on the test machine), Qwen3.8-Flash-Next | HC `site_fused` producing the quantized activation at T=1: 26.7 vs 25.9 us per site; at T=5 49.5 vs 44.2 us; tie on RTX 5090 | reverted |

## Tradeoffs and pitfalls

- **Bit-exactness is not automatic.** qfnx's fused HC path differed from the unfused kernels by up to 2e-7, which
  breaks an engine that requires speculative decode to equal plain decode, so it was kept out of exact mode even
  before it was dropped. To stay exact, use literally the same arithmetic as the standalone kernel. In q4x,
  `q8_emit_warp` and `quantize_f32_to_q8` both compute `127.0f / amax` and `amax / 127.0f`, but the GDN gated norm's
  inline path computes `__fdividef(127.0f, amax)` and `amax * (1.0f / 127.0f)`, which can differ in the last bit
  (seen reading `gdn.cuh:1230-1240`; whether it changes any output was not checked).
- **Per-architecture verdicts differ.** The same fusion was slower on sm_86 and tied on sm_120 in qfnx. Bench on the
  deployment GPU; q4x kept it on sm_86 because its producers were different kernels.
- **Don't fold conversion into the consumer.** Each consumer tile re-converts the shared input (volta: up to 20x);
  the producer converts each value once.
- **Layout ownership moves to the producer.** pocket-engine's producers must write cuBLASLt's tiled MXFP8 scale
  layout and pad Block128 steps to 4 rows; every producer has to agree with the GEMM's scale format, and the quant
  helper must be called by all lanes of the warp together (`active = false` for idle lanes), or the shuffle deadlocks.
- **FP8 magnifies last-bit differences.** pocket-engine's batching check compares FP8 scores alone and batched,
  because GEMM kernels chosen by batch size differ in the last bit and FP8 rounding amplifies it.
- **Last-block epilogues need visibility.** dsx's last block reads the other blocks' results with device-scope loads
  after the counter; on NVIDIA the same pattern needs `__ldcg`/acquire loads or a fence, not cached loads.
- **Vendor FNUZ.** On MI325X the FP8 codes are FNUZ, so the stored scale must be doubled to match OCP semantics.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Niko1221/Strata](<https://github.com/Niko1221/Strata>)
- [alesha-pro/Strata](<https://github.com/alesha-pro/Strata>)
- [sfumato-ai/seppia](<https://github.com/sfumato-ai/seppia.git>)
- [Post by @FraZuppichini](<https://x.com/FraZuppichini/status/2128867971699261661>)

## Related techniques

- [Planar repacked Q8_0 decode GEMV with int8 activations and dp4a](<../gemm-gemv/q8-0-planar-dp4a-gemv.md>)
- [FP8 W8A8 with block scales on cuBLASLt (Hopper 128x128, Blackwell MXFP8)](<../quant-weights/fp8-block-scaled-cublaslt.md>)
- [Hyper-connection (HC) mix and combine fusion](<../model-specific/hyper-connection-fusion.md>)
- [Gated RMSNorm for GDN outputs with a half-warp per head](<../linear-attention-ssm/gdn-gated-rmsnorm-half-warp.md>)
- [Fused residual add + RMSNorm](<./fused-residual-add-rmsnorm.md>)
- [Deferred RMSNorm folded into the consumer GEMM (FlashNorm-style)](<./deferred-rmsnorm-into-consumer-gemm.md>)
- [Fused gate + up + SwiGLU (shared expert, MLP and expert GEMM1)](<./fused-gate-up-swiglu.md>)
- [Gated attention: sigmoid(gate) * O fused into every attention kernel's epilogue](<../attention-kernels/attention-output-gate-fused-epilogue.md>)
- [In-GEMM split-K reduce by the last-arriving CTA with a self-resetting counter](<../gemm-gemv/in-gemm-last-cta-split-k-reduce.md>)
- [Profile-driven fusion of small decode glue kernels](<./decode-small-kernel-fusion-sweep.md>)
- [Deterministic fixed-order reductions instead of float atomics](<../numerics/deterministic-fixed-order-reductions.md>)

<!-- END GENERATED REFERENCES -->
