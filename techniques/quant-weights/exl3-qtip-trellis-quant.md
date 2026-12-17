---
id: exl3-qtip-trellis-quant
name: EXL3 / QTIP bitshift trellis quantization (mul1 codebook + Hadamard-128)
category: quant-weights
secondary_categories:
  - quant-calibration
  - gemm-gemv
  - cpu-kernels
summary: Code each 16x16 weight tile as one bit stream where every weight is decoded from the 16-bit
  window ending at its bits (neighbours share bits), find the stream with Viterbi under LDLQ error
  feedback after Hadamard-128 incoherence rotation, and decode with a computed 'mul1' codebook
  (multiply, byte sum, one hfma); used for Qwen4 routed experts at ~5 bpw and a dense 33B at 2.5 /
  4.0 bpw, rejected for CPU-resident experts because its decode is compute-bound on AVX2. The same
  rejection repeated on 3x AMD Instinct MI50 (gfx906) - 6.97 instructions per weight against 1.6 for
  the IQ2_S path, 0.500 B against 0.320 B per weight, and the best decode arm still at r = 2.22-2.50
  against a 0.63 threshold, with 18.57 dB weight SQNR against 26.17 dB for the GGUF pack.
hardware:
  - 2x RTX 3090 (sm_86)
  - RTX 5090 (sm_120)
  - RTX PRO 6000 Blackwell 96 GB (conversion)
  - i7-12700K (AVX2 + AVX-VNNI, no AVX-512)
  - 3x AMD Instinct MI50 (gfx906, wave64, 32 GB VRAM), one card for the decode microbench
hardware_features:
  - dp4a byte sum
  - half2 hfma
  - mma.sync m16n8k16 B-fragment tile order
  - cp.async
  - AVX2
  - "gfx906: no MFMA, v_pk_fma_f16 issues 256 FLOP per instruction, no unsigned __dp4a"
model_features:
  - MoE routed experts (Qwen4 256 experts top-8; DeepSeek V4.1 experts ~96% of weights)
  - dense Llama-style 33B
  - hybrid MoE, 45 layers, 288 experts, expert width 2048 (GLM-5.3-Flash)
  - 3.10 bpw EXL3 pack against a 2.5625 bpw IQ2_S production pack
models:
  - Qwen4-35B-A3B
  - Nanbeige4.3-33B
  - DeepSeek-V4.1-Flash-1017
  - DeepSeek-V4-Flash
  - GLM-5.3-Flash (IQ2_S production tier, EXL3-SC 3.10 bpw candidate)
  - Qwen3.5-2B (EXL3 3.10 bpw)
bottleneck: quality
related:
  - t16-trellis-codebook
  - codebook-screening-gaussian-rd-bound
  - hadamard-128-expert-rotation
  - hadamard-in-register-gemv-input
  - integer-k-trellis-branchless-decode
  - funnelshift-trellis-state-extract
  - fast-fractional-k-trellis-viterbi-kernel
  - patch-exllamav3-quantizer-new-trellis
  - exl3-trellis-mma-decode-gemv
  - exl3-int8-gemv-pf4-prefetch
  - trellis-int8-dot-product-gemv
  - trellis-tile-position-order-for-gemv
  - cpu-trellis-decode-port-limit-analysis
  - per-expert-hessian-shrinkage-to-layer-hessian
  - depth-and-down-proj-weighted-expert-bit-layout
  - calibration-with-model-own-reasoning-traces
  - layer-streamed-calibration-forward
  - gptq-hadamard-int4-g128-experts
  - ik-llama-kt-trellis-types
  - exl2-hybrid-cpu-moe
  - gfx906-quant-decode-instruction-budget
projects:
  - project: q4x
    status: default
    date: 2026-12-03
    result: "qwen4-best.q4x (trellis_backhalf_int5.2, 5.20 bpw experts): 24.51 GB, prose+long KL 0.01941
      / top-1 95.91% vs BF16 teacher on 2x RTX 3090; GPTQ+Had128 INT4_G128 (4.15 bpw) 0.04324 /
      92.96%"
  - project: dsx
    status: default
    date: 2026-10-26
    result: "Nanbeige4.3-33B on RTX 5090: 4.0 bpw 52.95 tok/s, KL 0.06081 (default) vs 2.5 bpw 64.08
      tok/s, KL 0.19287; for V4.1 CPU experts exllamav3's AVX2 kernel took 2.07 ms per 6-expert call
      vs 1.45 ms for the IQ mix (rejected)"
  - project: other:nanbeige
    status: superseded
    date: 2026-10-25
    result: 2.5 bpw pack, 14.4 GB decoder vs 22 GB NVFP4; reference PPL 11.8915 vs 10.2676 source, KL
      0.17443, top-1 85.94% on RTX PRO 6000; superseded by Luni's 4.0 bpw pack
  - project: other:project-maya
    status: experimental
    date: 2026-12-03
    result: "loading a foreign EXL3-SC 3.10 bpw checkpoint without a repack: K 3/4/6 became k2 6/8/12
      and cb 2 through mul1, and no layer contract broke; the quality gate could not run, because a
      KL below 0.329 needs a higher-precision reference on the same 999 positions"
  - project: other:project-maya
    status: rejected
    date: 2026-12-06
    result: "instruction census of the 4 bpw decode against the GGUF path, counted loop body and
      computed times: variant a 223 instructions per 32 weights = 6.97 per weight at 26 VGPR,
      variant b (v_sad_u8) 191 per 32 = 5.97 at 25 VGPR, against 1.6 per weight for the IQ path
      (3.7x); bytes 0.500 B (4.00 bpw) against 0.320 B (2.5625 bpw), a factor of 1.56; 11.1 G weights
      x 5.97 = 66.3 G instructions per token, i.e. about 105 ms per token (79 ms at 4.5 instructions)
      against a card ceiling of 414 G instructions/s (160 ms at 66.3 G)"
  - project: other:project-maya
    status: rejected
    date: 2026-12-06
    result: "weight SQNR on Qwen3.5-2B, 187 matrices and 1.881 G parameters against bf16: EXL3 18.57 dB
      against GGUF 26.17 dB at 3.88 / 5.39 bit per weight; attention 16.69 against 25.74, mlp 16.48
      against 23.17, relative rms error 11.79% against 4.91%; at the same K=4 rate 0.35 dB below Q4_K
      (4.01 against 4.50 bit) and at K=3 6.19 dB below; SQNR per bit 4.78 against 4.85 dB per bit;
      the largest single gap was block 17 ffn_down at 3 bit, 16.01 against 34.77 for Q6_K"
  - project: other:project-maya
    status: rejected
    date: 2026-12-06
    result: "KL against bf16 and Q4_K_M over 8 x 512 = 4096 positions through an F16 bridge: Q4_K_M
      0.032295 +- 0.000785 (top-1 89.216%, PPL 46.8505), EXL3 3.10 bpw 0.080708 +- 0.002011 (83.088%,
      49.1871), EXL3 with a dense F16 embedding 0.080024 (83.382%, 49.2470), bf16 as F16 control
      0.000034; the F16 rounding itself is 73.7 dB SQNR and the bridge deviates by at most 0.0003 dB
      from the weight measurement"
  - project: other:project-maya
    status: rejected
    date: 2026-12-06
    result: "decode on one card, Qwen3.5-2B EXL3 3.10 bpw, 151 matrices, 908.6 MB of trellis, four
      arms, two interleaved rounds: 13,923.0 us / 65.3 GB/s (6.065 ps per weight) in the first arm,
      9,273.7 / 98.0 (4.007) in the second, 7,267.8 / 125.0 (3.406) live, 6,691.5 / 135.8 (3.173) with
      dot2 - against 1.4288 ps per weight for the IQ2_S down matrix; dot2 was 7.35% / 6.72% faster
      than live (SUM), 7.9 / 7.6% (TOKEN), 7.6 / 8.0% (grouped), with 3341 -> 2833 instructions
      (-15.2%) and 0 -> 256 v_dot2_f32_f16; the gate held (cosine 1.0000000, maxabs 3.3e-09), and the
      time ratio was 2.22 (lm_head, K=6), 2.50 (model mean, one launch per matrix) and 1.96 (grouped)
      against a 0.63 threshold - rejected on bit rate, not on the kernel"
lineage:
  origin: QTIP (Albert Tseng, Jerry Chee, Qingyao Sun, Volodymyr Kuleshov, Christopher De Sa; Cornell
    RelaxML, arXiv 2406.11235) introduced bitshift trellis coding with incoherence processing and
    computed codes (1MAD, 3INST, HYB). turboderp's ExLlamaV3 turned it into the EXL3 format, with
    the mcg and mul1 codebooks and its own kernels. q4x and dsx call or vendor exllamav3;
    MiaAI-Lab's exl3-fast-quant is a patched quantizer the q4x work also looked at.
  credit:
    - Albert Tseng et al. (QTIP, Cornell RelaxML)
    - turboderp (ExLlamaV3)
    - Luni (4.0 bpw Nanbeige pack)
    - MiaAI-Lab (exl3-fast-quant)
    - "@catonooka (EXL3 on 2x3090 via Project Maya)"
    - "@joaosump"
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2406.11235
    - https://github.com/Cornell-RelaxML/qtip
    - https://github.com/turboderp-org/exllamav3
    - https://github.com/turboderp-org/exllamav3/blob/da68d57de61781e5b74ad68698ac4caf36408d7a/exllamav3/exllamav3_ext/quant/exl3_gemv_int8.cu#L41-L50
    - https://huggingface.co/Luni/Nanbeige-4.3-33B-EXL3/tree/4.00bpw
    - https://huggingface.co/catonooka/Qwen4-35B-A3B-Heretic-EXL3-4bpw-HyperFold
    - https://huggingface.co/turboderp/DeepSeek-V4.1-Flash-1017-exl3
    - https://huggingface.co/turboderp/Qwen3-32B-exl3/tree/2.5bpw
    - https://raw.githubusercontent.com/MiaAI-Lab/exl3-fast-quant/main/README.md
---

## What it does

Scalar quantizers (GPTQ, AWQ, k-quants) round each weight to one of 2^K levels. Trellis-coded quantization instead
writes one bit stream per tile and lets each weight's value depend on a window of the stream, so neighbouring
weights share bits and the effective codebook is much larger than 2^K. On Gaussian data at 2 bpw this gets within
2-14% of the rate-distortion bound, where a 2-bit Lloyd-Max scalar is 88% above it (see
[codebook-screening-gaussian-rd-bound](<./codebook-screening-gaussian-rd-bound.md>)). EXL3, turboderp's format in ExLlamaV3, is the practical form of QTIP's
bitshift trellis: 16x16 tiles, a 16-bit state, Hadamard rotation so the weights look Gaussian, LDLQ error feedback
from the input Hessian, and a codebook computed from the state in two or three instructions instead of looked up.

the project's projects used it three ways: q4x for Qwen4-35B-A3B's routed experts at about 5 bpw on two RTX 3090s; the dsx
Nanbeige branch for a dense 33B on one RTX 5090 at 2.5 and 4.0 bpw; and dsx's DeepSeek V4.1 study, which rejected it
for CPU-resident experts and built T16, a CPU-friendly variant.

## How it works

**The code.** A 16x16 tile (256 weights) is one bit stream. At K bits per weight, weight i is decoded from the 16-bit
window that ends at its own K bits, so each weight brings K new bits and reuses 16 - K bits from its predecessors
(2 new bits per weight at 2 bpw). The decoder is a fixed function f(state) of the 16-bit state.

**The mul1 codebook** (exllamav3 `decode_3inst<2>`, reimplemented bit-exactly in q4x `trellis.rs`):

Multiply the state by the 32-bit constant `0x83DCD12D` with wraparound. Sum the resulting four bytes with a byte-dot-product against ones, adding `0x6400` to form FP16 bits for 1024 plus the byte sum. Interpret the result as half precision and use a half-precision fused multiply-add with coefficient bits `0x1eee` and offset bits `0xc931`. The result approximates `(bytesum - 510) / 147.7`.


The sum of four roughly uniform bytes is an Irwin-Hall(4) variable, close to Gaussian, so the 65,536 states give a
near-Gaussian codebook in two instructions after the multiply. exllamav3 also ships `3inst` (multiply-add, LOP3 with
0x8FFF8FFF / 0x3B603B60, add the two fp16 halves) and `mcg` (multiply by 0xCBAC1FED, same LOP3 and add). dsx's T16
replaces the 32-bit multiply with a 16-bit one (state x 0x3A2F mod 2^16, sum of 2 bytes, / 104.51) so AVX-VNNI
can process twice as many weights per instruction.

**Quantization.** Weights are rotated by a 128-point Hadamard on both sides with random sign vectors:
W_t = diag(suh) H W H diag(svh). Then Viterbi over the 65,536 states finds the bit stream with least
Hessian-weighted error, column block by column block, with LDLQ feeding each block's rounding error forward through
the input Hessian. q4x calls exllamav3's `quantize_exl3_batch` on batched [E, N, K] expert weights with codebook mul1
and `sigma_reg = 0.025`, using each expert's own Hessian shrunk toward the layer Hessian (empirical-Bayes, for rare
experts), and runs the 80 layer tiles across both 3090s (`trellis_pool.py`). Hessians were collected layer-streamed
so the 113 GB BF16 model never had to be resident, on Qwen4's own coding / agentic / reasoning traces.

**Storage (q4x frozen Q4X v1 `TRELLIS` dtype).** Each [N, K] matrix (K and N multiples of 128) is
[K/16, N/16] tiles in mma.sync B-fragment order (exllamav3's `exl3_gpu` + `exl3_tc` / `tensor_core_perm` order),
8*k2 u16 per tile where k2 = 2 x bpw (8..12 for 4.0-6.0 bpw), plus suh [K] and svh [N] fp16 vectors. The forward
pass is `y = had128(had128(x * suh) @ W_inner) * svh`; q4x does the 128-point Walsh-Hadamard in registers (4 warps
per block, no shared memory). Kernels: `trellis_dequant_f16` (tile dequant to FP16 for cuBLAS at large M) and
`trellis_gemv_inner`, a cp.async-staged decode / verify GEMV for M = 1-16 straight from packed tiles.

**Bit plan (q4x).** The shipped plan, `trellis_backhalf_int5.2`, uses whole-number rates per tensor, more bits for
down_proj and for the back half of the layers, 5.20 bpw on average (see [depth-and-down-proj-weighted-expert-bit-layout](<../quant-calibration/depth-and-down-proj-weighted-expert-bit-layout.md>)).
Tier-0 weights (hyper-connections, routers, QSA indexer, PLE projections, norms, conv1d, MTP dense) stay BF16.

**Nanbeige (dense 33B).** The 2.5 bpw pack was converted on a rented RTX PRO 6000 ($2.49/h) with 32 calibration rows
x 512 tokens, using a dsx patch for fractional rates (`qt_frac_opt.cuh`: same Viterbi, fp16 arithmetic and tie
order as exllamav3's fractional kernel so indices are bit-identical, but each thread keeps its decoded codebook
values in registers across steps, costs live in two shared buffers, and the traceback stores each out-node's branch
as ballot-packed bits: 1 MB per tile instead of 16 MB) and an SDPA attention fallback for the rental image's Triton.
364 decoder matrices became 2.5 bpw trellises; embedding and norms stayed BF16, the head FP16. dsx's Nanbeige runtime
vendors exllamav3's kernels, with a specialized 2.5 bpw expansion, M4 staging, and opt-in prefetch kernels (`pf4`)
for EXL3 load stalls.

### EXL3 on gfx906 (measured against the production pack)

The format was also carried to a card without matrix cores: 3x MI50, GLM-5.3-Flash, a 3.10 bpw EXL3-SC checkpoint
against the 2.5625 bpw IQ2_S pack that serves the box, then a smaller Qwen3.5-2B pack for the decode and quality
measurements. Four questions were asked in order.

**Loader.** K 3/4/6 map to k2 6/8/12 and cb 2 comes out of mul1, with no layer contract broken, so the checkpoint is
readable without a repack. The quality gate could not be run at this point: a KL below 0.329 needs a higher-precision
reference on the same 999 positions, and that reference did not exist. A readable checkpoint is not a candidate.

**Instruction path.** The decode of the 4 bpw form costs 223 instructions per 32 weights = 6.97 per weight at 26 VGPR
(variant b, with `v_sad_u8`, 191 per 32 = 5.97 at 25 VGPR), against 1.6 per weight for the IQ path - a factor of 3.7.
The byte stream is 0.500 B per weight (4.00 bpw) against 0.320 B (2.5625 bpw), a factor of 1.56, so the trellis is
both wider and more expensive per weight. At 11.1 G weights per token, 5.97 instructions per weight is 66.3 G
instructions, about 105 ms per token (79 ms at 4.5 instructions per weight) against a card ceiling of 414 G
instructions per second (160 ms for 66.3 G). The ceiling was computed, not measured - the point is that the format
cannot reach parity even at the ceiling.

**Quality.** On Qwen3.5-2B (187 matrices, 1.881 G parameters) the weight SQNR is 18.57 dB for EXL3 at 3.88 bit per
weight against 26.17 dB for the GGUF pack at 5.39 bit; attention 16.69 against 25.74, mlp 16.48 against 23.17,
relative rms error 11.79% against 4.91%. At its own K=4 rate it is 0.35 dB below Q4_K (4.01 against 4.50 bit) and at
K=3 it is 6.19 dB below, with 4.78 against 4.85 dB per bit; the largest single gap is block 17's ffn_down at 3 bit,
16.01 dB against 34.77 for Q6_K. The KL measurement over 4096 positions through an F16 bridge repeats it: Q4_K_M
0.032295 +- 0.000785 (top-1 89.216%, PPL 46.8505) against EXL3 3.10 bpw 0.080708 +- 0.002011 (83.088%, 49.1871), and
a dense F16 embedding does not help (0.080024, 83.382%, 49.2470). The bridge itself is sound - bf16 as F16 reads
0.000034, the F16 rounding is 73.7 dB SQNR, and the bridge reproduces the weight measurement to within 0.0003 dB.

**End to end.** The decode was measured on one card, 151 matrices, 908.6 MB of trellis, four arms in two interleaved
rounds. Time per matrix fell from 13,923.0 us (65.3 GB/s, 6.065 ps per weight) in the first arm to 9,273.7 (98.0,
4.007) in the second, 7,267.8 (125.0, 3.406) live and 6,691.5 (135.8, 3.173) with dot2, against 1.4288 ps per weight
for the IQ2_S down matrix. dot2 was 7.35% / 6.72% faster than the live arm in the SUM reading, 7.9 / 7.6% in TOKEN
and 7.6 / 8.0% grouped, with 3341 -> 2833 instructions (-15.2%) and 0 -> 256 `v_dot2_f32_f16`; the numerics gate
held (cosine 1.0000000, maxabs 3.3e-09). The time ratio against IQ2_S was r = 2.22 for lm_head at K=6, 2.50 for the
model mean at one launch per matrix and 1.96 grouped, against a threshold of 0.63, while the byte ratio is 1.509
(0.4833 against 0.3203 B per weight). The best kernel arm therefore moved the number by 7.4% where the ratio had to
fall from 2.22-2.50 to below 0.63. The rejection is on bit rate, not on the kernel.

## Why it fits the hardware and the model

Trellis decode is computed, not looked up, so its cost tracks weight count, not bytes: a multiply, a byte sum and an
FMA per weight, plus the shift to extract the window. On a GPU at decode batch sizes that fits inside the integer
budget, and the 16x16 tile in MMA fragment order feeds tensor cores directly, so EXL3 pays wherever quality per byte
matters and weights live in VRAM: Qwen4's experts (56.7% of parameters, ~5 bpw allowed by the 46.4 GB VRAM budget)
and a dense 33B on one 32 GB card. On a CPU without AVX-512 it does not: the per-weight math exceeds what the vector
ports deliver at RAM speed, so a byte-cheaper lookup format runs faster despite lower quality.

## Results

| Project | Conditions | Result |
|---|---|---|
| q4x | Qwen4-35B-A3B on the test machine (2x RTX 3090, 46.4 GB usable), BF16 teacher fixture (6 sequences, 7,418 scored positions) | `trellis_backhalf_int5.2` 5.20 bpw, 24.51 GB: prose+long KL 0.01941, top-1 95.91%, all-6 KL 0.14785; `trellis_5.0` uniform 23.69 GB: 0.02017 / 96.03%; `trellis_backhalf_int4.7` 22.87 GB: 0.02327 / 95.16%; `gptq_had_int4` (INT4_G128 + Had128, 4.15 bpw) 20.08 GB: 0.04324 / 92.96%. The report lists Unsloth UD-Q6_K_XL (30.45 GB) at KLD 0.0247 as an external reference. Live decode check: L0 E0 k2 = 10 rel_l2 0.04034, L39 E255 k2 = 12 rel_l2 0.01954. q4x's blueprint had claimed trellis at 4-6 bpw gives 1.5-2x lower KL than scalar GPTQ / AWQ / k-quants at the same rate; an earlier run in the q4x session put `gptq_had_int4` at prose+long KL 0.04478 (the report's final figure is 0.04324), so the measured gap at 5.2 vs 4.15 bpw is about 2.2x. |
| dsx (Nanbeige branch) | Nanbeige4.3-33B, RTX 5090, one 30-token coding prompt, 512 output tokens, lookup width 3; precision on the final 128 tokens of a 4,096-token WikiText input | 2.5 bpw: 64.08 tok/s, PPL 12.7023, KL 0.19287; Luni 4.0 bpw: 52.95 tok/s, PPL 11.1146, KL 0.06081. 4.0 bpw became the default. With 4.0 bpw: cold 3,910-token prompt at 1,615 prefill tok/s; 40-50 tok/s on Pi code generation. INT8 GQA attention raised PPL to 11.1642 (+0.45%). |
| other:nanbeige | 2.5 bpw pack, exllamav3 1.6.4 reference forward on RTX PRO 6000 | PPL 11.8915 vs source 10.2676, mean KL 0.17443, next-token agreement 85.94%. In dsx runtime: 60.78 tok/s serial coding vs 54.37 for NVFP4; 16K prefill 920.93 vs 1,931.84 tok/s for NVFP4 (no FP4 tensor cores used for EXL3). |
| dsx (V4.1 CPU experts, rejected) | i7-12700K, 16 threads, per 6-expert call (gate/up 2304 x 5120, down 5120 x 2304) | ternary 1.00 ms (46 GB/s), IQ1_S 1.17 (35), IQ2_XXS 1.40 (39), IQ2_XS / S 2.0-2.2 (30), Unsloth UD IQ mix 1.45, EXL3 K2 2.07 (26), K3 2.30 (35), K2.5 2.96 (22), K1.5 3.93 ms (10). Would cost ~45% more CPU expert time (16 -> 23 ms/token, decode ~23-25 vs 28-32 tok/s). |
| maya (gfx906, rejected) | 3x MI50, GLM-5.3-Flash, EXL3-SC 3.10 bpw against IQ2_S 2.5625 bpw, one card for the microbench | instruction census 6.97 per weight (223 per 32) against 1.6 for the IQ path, 3.7x; bytes 0.500 against 0.320 B per weight, 1.56x; 66.3 G instructions per token at 11.1 G weights, ~105 ms per token against a 414 G instructions/s ceiling |
| maya (quality) | Qwen3.5-2B, 187 matrices, 1.881 G parameters vs bf16 | weight SQNR 18.57 against 26.17 dB at 3.88 / 5.39 bit per weight; attn 16.69 vs 25.74, mlp 16.48 vs 23.17, rms 11.79% vs 4.91%; K=4 0.35 dB below Q4_K, K=3 6.19 dB below |
| maya (KL) | 8 x 512 = 4096 positions through an F16 bridge | Q4_K_M 0.032295 +- 0.000785 (top-1 89.216%, PPL 46.8505) against EXL3 3.10 bpw 0.080708 +- 0.002011 (83.088%, 49.1871); bf16 control 0.000034 |
| maya (decode, one card) | 151 matrices, 908.6 MB trellis, 4 arms, 2 interleaved rounds | 13,923.0 -> 9,273.7 -> 7,267.8 -> 6,691.5 us (65.3 / 98.0 / 125.0 / 135.8 GB/s); best arm 7.35% / 6.72% faster than live; r = 2.22 / 2.50 / 1.96 against 0.63 |

Accuracy at low bits is real: turboderp's chart for DeepSeek-V4-Flash shows EXL3 at 2.04 bpw with KL 0.211 against
Unsloth UD-IQ1_M at 2.43 bpw with 0.302 (same eval). But no published V4.1 EXL3 was under 2.49 bpw (185-258 GB), and
the only 2.0-bit V4.1 EXL3 published measured KL 0.44 on its author's eval: the recipe matters a lot near 2 bits.

## Tradeoffs and pitfalls

- **CPU decode is compute-bound without AVX-512.** exllamav3 documents only AVX-512 CPU kernels reaching RAM speed;
  its AVX2 kernel on the 12700K is port-bound (vector ports 0/1, maddubs / madd, spills). This is why dsx built T16.
- **Use whole-number rates where decode speed matters.** Half-integer rates were much slower on the CPU (K2.5 2.96
  ms vs K2 2.07, K1.5 3.93). q4x's shipped plan also mixes integer rates per tensor.
- **Calibration is expensive and must match the model's use.** Per-expert Hessians, GPU time across both cards,
  layer-streamed collection. q4x calibrated on Qwen4's own generations.
- **The quantizer implementation is a confound.** Later research found upstream exllamav3's `argmin_cost()` had an
  off-by-one and lacked post-LDLQ per-column rescaling (`post_ldlq_sv`), both fixed in MiaAI-Lab's exl3-fast-quant;
  but RCO tiles built with exl3-fast-quant regressed live coding in q4x, so a quality difference can come from the
  quantizer, not the format.
- **Hub metadata.** The Hugging Face parser rejects fractional bits in config (set `bits_per_weight: 2.5`), and the
  Hub undercounts EXL3 parameter counts (it counts stored tensor elements); the Nanbeige card documents the exact
  33.12B.
- **No V4.1 Engram support upstream** in exllamav3 (October 2026), so V4.1 EXL3 builds needed custom handling.
- **Prefill is slower than NVFP4 on Blackwell** (920.93 vs 1,931.84 tok/s at 16K for Nanbeige) because EXL3 does not
  use FP4 tensor cores.
- **Lower bits cost quality fast on dense models.** 2.5 bpw tripled KL against 4.0 bpw for 21% more decode speed.
- **Without matrix cores the trellis state is decoded on the VALU.** On gfx906 the 16-bit window is unrolled into
  ordinary ALU ops per weight: 6.97 instructions per weight against 1.6 for the IQ2_S path, so the format that is
  byte-cheaper on paper (0.500 against 0.320 B per weight) is 3.7x more expensive to decode (see
  [gfx906-quant-decode-instruction-budget](<./gfx906-quant-decode-instruction-budget.md>)).
- **A faster kernel cannot close a bit-rate gap.** The best arm (dot2) cut instructions by 15.2% and time by 7.35% /
  6.72%, and the ratio against IQ2_S stayed at 2.22-2.50 against a 0.63 threshold. Decide the byte budget before
  optimising the decoder.
- **The quality advantage reverses at equal rate on a small model.** At 4.01 bit EXL3 was 0.35 dB below Q4_K at 4.50
  bit, and at 3 bit 6.19 dB below Q6_K-class quality; the 18.57 against 26.17 dB gap is what a 3.10 bpw trellis costs
  on 2B weights, so a bit-rate win cannot be assumed from the format's name.
- **A readable checkpoint is not a candidate.** The loader mapped K 3/4/6 to k2 6/8/12 without breaking a layer, and
  the quality gate still could not be run (a KL below 0.329 needs a higher-precision reference on the same 999
  positions). Ship the reference before the loader.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [QTIP: Quantization with Trellises and Incoherence Processing](<https://arxiv.org/abs/2406.11235>)
- [Cornell-RelaxML/qtip](<https://github.com/Cornell-RelaxML/qtip>)
- [turboderp-org/exllamav3](<https://github.com/turboderp-org/exllamav3>) — [Citation 1](<https://github.com/turboderp-org/exllamav3>), [Citation 2](<https://github.com/turboderp-org/exllamav3/blob/da68d57de61781e5b74ad68698ac4caf36408d7a/exllamav3/exllamav3_ext/quant/exl3_gemv_int8.cu#L41-L50>)
- [Luni/Nanbeige-4.3-33B-EXL3](<https://huggingface.co/Luni/Nanbeige-4.3-33B-EXL3/tree/4.00bpw>)
- [catonooka/Qwen4-35B-A3B-Heretic-EXL3-4bpw-HyperFold](<https://huggingface.co/catonooka/Qwen4-35B-A3B-Heretic-EXL3-4bpw-HyperFold>)
- [turboderp/DeepSeek-V4.1-Flash-1017-exl3](<https://huggingface.co/turboderp/DeepSeek-V4.1-Flash-1017-exl3>)
- [turboderp/Qwen3-32B-exl3](<https://huggingface.co/turboderp/Qwen3-32B-exl3/tree/2.5bpw>)
- [MiaAI-Lab/exl3-fast-quant](<https://raw.githubusercontent.com/MiaAI-Lab/exl3-fast-quant/main/README.md>)

## Related techniques

- [T16 16-bit-multiply bitshift-trellis codebook](<./t16-trellis-codebook.md>)
- [Codebook screening on i.i.d. Gaussian MSE vs the rate-distortion bound](<./codebook-screening-gaussian-rd-bound.md>)
- [128-block Hadamard rotation of routed experts with online activation rotation](<./hadamard-128-expert-rotation.md>)
- [In-register had128 Walsh-Hadamard fused with FP32-to-FP16 cast for rotated-basis GEMV](<../gemm-gemv/hadamard-in-register-gemv-input.md>)
- [Integer-bit trellis rates for branchless GPU decode](<./integer-k-trellis-branchless-decode.md>)
- [Trellis state extraction with one 32-bit funnel shift](<./funnelshift-trellis-state-extract.md>)
- [Fast dense fractional-K Viterbi kernel for trellis quantization](<../quant-calibration/fast-fractional-k-trellis-viterbi-kernel.md>)
- [Patch exllamav3's quantizer to emit a new trellis format](<./patch-exllamav3-quantizer-new-trellis.md>)
- [EXL3 trellis codes decoded in registers into FP16 mma.sync fragments for decode/expert GEMVs](<../gemm-gemv/exl3-trellis-mma-decode-gemv.md>)
- [ExLlamaV3 INT8 EXL3 GEMV with four-row trellis prefetch (pf4)](<../gemm-gemv/exl3-int8-gemv-pf4-prefetch.md>)
- [Trellis (T16/EXL3-style) weights decoded to integers and dotted with int8 activations via dp4a/IMMA](<../gemm-gemv/trellis-int8-dot-product-gemv.md>)
- [Column-major position order inside 16x16 trellis tiles](<./trellis-tile-position-order-for-gemv.md>)
- [Vector-port uop counting to set the CPU trellis-decode floor](<../cpu-kernels/cpu-trellis-decode-port-limit-analysis.md>)
- [Per-expert Hessians shrunk toward the layer-shared Hessian](<../quant-calibration/per-expert-hessian-shrinkage-to-layer-hessian.md>)
- [Back-half and down_proj-weighted expert bit layout](<../quant-calibration/depth-and-down-proj-weighted-expert-bit-layout.md>)
- [Calibration on the full model's own reasoning traces](<../quant-calibration/calibration-with-model-own-reasoning-traces.md>)
- [Layer-streamed calibration through the reference model](<../quant-calibration/layer-streamed-calibration-forward.md>)
- [GPTQ + Hadamard-128 INT4 g128 experts (Marlin-style W4A16)](<./gptq-hadamard-int4-g128-experts.md>)
- [ik_llama.cpp KT trellis types (IQ1_KT/IQ2_KT/IQ3_KT)](<./ik-llama-kt-trellis-types.md>)
- [EXL2 as format for hybrid CPU-RAM MoE (rejected)](<./exl2-hybrid-cpu-moe.md>)
- [Quant format choice on gfx906 by its decode instruction path (no int8 dot, LUT decode over budget)](<./gfx906-quant-decode-instruction-budget.md>)

<!-- END GENERATED REFERENCES -->
