---
id: fp8-wgmma-attention-sm90
name: FP8 attention on Hopper via wgmma (QGMMA), not emulated FP8 mma.sync
category: attention-kernels
secondary_categories:
  - low-level-gpu
  - gemm-gemv
  - numerics
summary: "On sm_90 the warp-level mma.sync with E4M3 operands compiles but is emulated (F2FP
  conversions plus FP16 HMMA), so FP8 attention must run QK^T and PV as warpgroup wgmma (SASS QGMMA)
  with P rounded to E4M3 and V transposed K-major; Muse used it where tiles are big enough (verify,
  q_len 8: FP8 PV worth 1.28-1.30x on verify full) and kept FP16 P on mma.sync for q_len 1 decode,
  where padding 8 live rows to wgmma's M = 64 lost every time."
hardware:
  - H200 (sm_90a)
hardware_features:
  - wgmma FP8 E4M3 m64nNk32 (QGMMA.64x64x32.F32.E4M3.E4M3)
  - wgmma SS and RS operand modes
  - mma.sync m16n8k32 e4m3 (emulated on sm_90 as F2FP + HMMA.16816)
  - mma.sync m16n8k16 FP16
model_features:
  - FP8 E4M3 paged KV cache with page size 1
  - verify q_len 8 vs decode q_len 1
  - GQA 8 query heads per KV head
  - head dim 64
  - rules allow queries rounded to E4M3 (as FA3 does)
models:
  - Muse Spark Open 816B-A42B (Open Kernel Challenge muse_attention_decode and decode_layer boards)
bottleneck: compute
related:
  - fp8-v-transpose-for-pv-wgmma
  - fp8-softmax-probabilities-for-pv-mma
  - wgmma-rs-vs-ss-small-n
  - fp8-e4m3-kv-cache
  - bf16-q-with-fp8-kv
  - decode-attention-instruction-diet
  - fp8-k-direct-to-mma-fragments
  - launch-bounds-register-cap-occupancy
  - gqa-packed-decode-attention
  - fixed-reference-max-atomic-split-merge
projects:
  - project: muse-kernel
    status: default
    date: 2026-10-23
    result: "FP8 mma.sync -> FP8 wgmma on verify: 'large win' (ledger). Emulated path re-tested on the
      vjeux base (attempt211740): FAST 0.980, full B1/B16/B32 0.970 / 1.000 / 0.996 vs wgmma. vjeux
      flags off on H200 verify full: PV8FLAT=0 100.13 -> 128.59 us (v16) and 185.02 -> 240.70 us
      (v32); QSS=0 99.57 -> 113.63 and 184.70 -> 213.15. Decode-side wgmma variants all rejected
      (native N8 182.19 vs 176.18 us; padded-64 decode 0.968)."
  - project: muse-kernel
    status: rejected
    date: 2026-11-04
    result: native FP8 WGMMA with zero-padded query rows .967593 (live-row softmax .968028); mma.sync
      FP8 QK FP32 accum ref L2 .0017, d1s .978/.985
lineage:
  origin: FP8 attention via wgmma with P rounded to E4M3 is FlashAttention-3's FP8 path (Tri Dao and
    co-authors; hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp converts tOrP_acc to e4m3 when Is_FP8),
    which SGLang calls with FP8 q on float8_e4m3fn caches; TensorRT-LLM XQA also uses QGMMA. The
    emulation fact is documented by Khattak and Mikaitis (arXiv 2512.07004) and was found
    independently by Muse Dev 1 from SASS. vjeux's v298 added FP8 PV in the flat kernel with Q in
    shared memory. Xuefeng Zhu's public OKC repo ran E4M3 QK^T in Triton.
  credit:
    - Tri Dao and FlashAttention-3 authors
    - SGLang
    - NVIDIA TensorRT-LLM XQA
    - Khattak and Mikaitis
    - vjeux (Christopher Chedeau)
    - Xuefeng Zhu
    - Muse kernel team (Dev 1, Dev 5 / Dev A decode_layer, Codex dev agents, hj Codex lanes)
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2407.08608
    - https://arxiv.org/abs/2512.07004
    - https://github.com/Dao-AILab/flash-attention
    - https://github.com/NVIDIA/TensorRT-LLM
    - https://github.com/Xuefeng-Zhu/open-kernel-challenge
    - https://github.com/vjeux/okc-2026
---

## What it does

FP8 attention halves the bytes of K, V and P compared with FP16 and, on tensor cores with native FP8, doubles MMA
throughput. On Hopper the native FP8 tensor path exists only in the warpgroup `wgmma` instruction. The PTX
`mma.sync.m16n8k32` with E4M3 operands compiles, and its results match exact FP8 math, but ptxas lowers it to
FP8-to-FP16 conversions (F2FP) plus FP16 `HMMA.16816`. A kernel written on `mma.sync` FP8 therefore pays extra
conversion instructions and gets FP16 throughput. Muse's verify attention was issue-bound on exactly those
conversions, so it was moved to wgmma (SASS `QGMMA`).

## How it works

**Verify (q_len 8, 64 rows per warpgroup).** With 8 query tokens x 8 query heads per KV head, one warpgroup has 64
live rows, which matches wgmma's M = 64. Per 64-key stage:

- QK^T: 2 x `QGMMA.64x64x32.F32.E4M3.E4M3`, Q in E4M3 from shared memory and K in E4M3 K-major from shared memory
  (head dim 64 = 2 x k32).
- Softmax in FP32 on the accumulator registers, then P packed to E4M3 (`e4m3x4` via F2FP merges) directly in the
  PV A-register order (RS mode).
- PV: 2 x QGMMA with P from registers and V^T in shared memory, built K-major (64-byte swizzle in vjeux's version)
  by the transpose in [fp8-v-transpose-for-pv-wgmma](<./fp8-v-transpose-for-pv-wgmma.md>).

vjeux's v298 extended FP8 PV to the "flat" kernel (B > 1 full layers, `OKC_PV8FLAT`) and put Q in shared memory
so QK^T is an SS wgmma (`OKC_QSS`). That freed 8 registers so consumers fit in 104, which the flat kernel needs.
His q_len 8 path also uses FP8 `wgmma m64n72k32` with eight extra rows of E4M3 ones to get row sums from the MMA.

**Decode (q_len 1).** Only 8 rows are live per KV head. wgmma's minimum M is 64, so a wgmma decode wastes 56 of 64
rows, or needs a swapped layout (keys on M, heads on N). Muse decode stayed on FP16 `mma.sync` with P in FP16 and
one F2FP per K/V pair. The decode_layer lane priced FP8 P at decode as about zero on paper.

**Checking the lowering.** Compile, then read the SASS. In attempt211740 the PTX `mma m16n8k32 e4m3` compiled and
unit-matched exact FP8 matmul, but SASS kept 32 `HMMA.16816.F32` and raised F2FP conversions from 64 to 72 (FAST
instructions 1,056 -> 1,120, FULL 1,672 -> 1,704).

## Why it fits the hardware and the model

wgmma pays where the tile fills M = 64: verify's 8 tokens x 8 heads do exactly that, and FP8 operands then remove
all conversion work from the issue-bound loop. Decode is gather- and latency-bound (see
[decode-attention-instruction-diet](<./decode-attention-instruction-diet.md>): -20% instructions bought -1.1% time), so removing conversions there has little
to gain, while padding to 64 rows and using 256-thread warpgroups adds fixed cost. Rounding P to E4M3 is allowed by
the challenge rules because FA3's FP8 path in the SGLang baseline does the same.

## Results

| attempt | conditions (H200) | result | status |
|---|---|---|---|
| FP8 mma.sync -> FP8 wgmma, verify (Dev 1) | verify full | "large win" (ledger; SASS showed emulation) | default |
| emulated FP8 mma.sync re-test on vjeux base (attempt211740) | FAST and full B1/B16/B32 | 0.980; 0.970 / 1.000 / 0.996 speedup vs wgmma | rejected |
| vjeux FP8 PV in the flat kernel off (`PV8FLAT=0`) | verify 16 / 32 full | 100.13 -> 128.59 us / 185.02 -> 240.70 us (0.778 / 0.769) | PV8FLAT default |
| vjeux Q in shared memory off (`QSS=0`) | verify 16 / 32 full | 99.57 -> 113.63 us / 184.70 -> 213.15 us (0.874 / 0.864) | QSS default |
| native m16n8 (N8) mma.sync decode for q_len 1 | decode | 182.19 vs 176.18 us (+3.41%) | rejected |
| FP16 warp MMA with transposed operands | decode | 0.31% faster, did not qualify | rejected |
| warp FP8 QK (warp-fp8-qk) | decode | savings illusory: FP8 warp MMA converts to FP16 HMMA | rejected |
| legacy m8 (m8n8k4) mma.sync lowering, FP16 operands / FP32 accumulate (compile-only probe, CUDA 13.0.88) | SASS inventory | no HMMA/QGMMA: expands to 12 SHFL.IDX, 24 HADD2.F32, 32 FFMA, 8 FADD and one HFMA2.MMA, against one HMMA.16816.F32 for the m16n8k16 control | rejected (premise closed) |
| m64n128 cross-head FP8 QK then exchange | d1 sliding; full RS | 0.944 / 0.942; full 0.863 | rejected |
| minimal transposed m64n8 FP8 QK (keys on M), 128 threads | standalone; all 12 cases; worker d1s | 1.041; 0.994; 0.958 / 0.937 | rejected |
| native 32-key FP8 tiles for full verify | B32 / B16 | 0.681 / 0.733 (instructions 140M vs 70M) | rejected |
| padded 64-row FP8 wgmma for q_len 1 sliding decode (trap 31) | decode_layer | 0.968 (full scalar padding .9676, live-query-only softmax .9680); 82/87 registers, 0 spills, 4 QGMMA | rejected |
| synchronous producer-side FP16 K expansion (trap 32) | decode_layer | 0.77-0.79 | rejected |
| Xuefeng Zhu: E4M3 QK^T in Triton (`tl.dot(q_fp8, k_fp8, max_num_imprecise_acc=0)`) | his base, full D32 / sliding D1 | 362.9 -> 316.4 us / -5.6%; output errors rose to 3.9-9.9% against bounds of 11-15% | external |

**Muse decode layer (Nov 2-4, 2026).** Parameterizing the verify core with separate logical and tensor query counts let decode-1 sliding use native FP8 WGMMA with 56 zero rows per head; it lost .968 with 82/87 registers and four QGMMA. Native FP8 mma.sync QK with FP32 accumulation lost .978/.985 at d1s and .983 at d16s, and a full FP8 QK+PV warp .855. Delivering verify-one queries straight to registers for FP8 WGMMA lost .952 sliding/.906 full.

## Tradeoffs and pitfalls

- A successful PTX compile is not native hardware. Check the SASS for `QGMMA` (native) vs `HMMA` plus `F2FP`
  (emulated) before trusting an FP8 path on sm_90.
- `__launch_bounds__(256, 2)` is essential on the wgmma verify kernel: without it, 134 registers dropped it to one
  CTA per SM and it ran 45% slower.
- FP8 wgmma needs K-major operands, so V must be transposed (cost covered in [fp8-v-transpose-for-pv-wgmma](<./fp8-v-transpose-for-pv-wgmma.md>)); the
  FP16 natural-V alternative ran at 0.793x (-26.1% latency).
- P in E4M3 loses precision; it is acceptable here only because the reference (SGLang's FA3 FP8) does the same.
  Xuefeng Zhu's FP8 QK^T raised output error to 3.9-9.9% of an 11-15% bound, so headroom shrinks fast.
- At q_len 1 the M = 64 minimum makes wgmma a padding problem; cross-head and transposed layouts cost exchanges or
  threads that outweigh the removed conversions.
- Warm standalone wins (m64n8 at 1.041) did not transfer to the cold worker run (0.958); time in the real harness.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision](<https://arxiv.org/abs/2407.08608>)
- [Accurate Models of NVIDIA Tensor Cores](<https://arxiv.org/abs/2512.07004>)
- [Dao-AILab/flash-attention](<https://github.com/Dao-AILab/flash-attention>)
- [NVIDIA/TensorRT-LLM](<https://github.com/NVIDIA/TensorRT-LLM>)
- [Xuefeng-Zhu/open-kernel-challenge](<https://github.com/Xuefeng-Zhu/open-kernel-challenge>)
- [vjeux/okc-2026](<https://github.com/vjeux/okc-2026>)

## Related techniques

- [FP8 V transpose for the PV wgmma](<./fp8-v-transpose-for-pv-wgmma.md>)
- [FP8 (E4M3) softmax probabilities for the PV MMA: range scaling and packing](<../numerics/fp8-softmax-probabilities-for-pv-mma.md>)
- [wgmma register-A (RS) vs shared-A (SS) rate at small N](<../low-level-gpu/wgmma-rs-vs-ss-small-n.md>)
- [FP8 E4M3 KV cache with per-head, per-tensor or block scaling](<../kv-cache/fp8-e4m3-kv-cache.md>)
- [Keep Q in BF16 with an FP8 KV cache instead of quantizing Q to FP8](<./bf16-q-with-fp8-kv.md>)
- [Decode attention instruction diet: single-MUFU ex2 and no softmax on padding rows](<./decode-attention-instruction-diet.md>)
- [Load K/V operands straight into MMA fragments (Q-permuted FP8 K, direct global delivery)](<./fp8-k-direct-to-mma-fragments.md>)
- [Register caps and smaller per-warp work to raise occupancy class](<../low-level-gpu/launch-bounds-register-cap-occupancy.md>)
- [GQA row packing in decode/verify attention so each KV row is read once](<./gqa-packed-decode-attention.md>)
- [Split-KV merge by FP32 atomics in a fixed reference-max frame](<./fixed-reference-max-atomic-split-merge.md>)

<!-- END GENERATED REFERENCES -->
