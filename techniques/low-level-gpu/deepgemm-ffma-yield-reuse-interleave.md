---
id: deepgemm-ffma-yield-reuse-interleave
name: DeepGEMM-style post-compile FFMA yield/reuse bit interleave
category: low-level-gpu
secondary_categories:
  - numerics
  - gemm-gemv
summary: "DeepGEMM patched its compiled FP8 GEMM cubins at JIT time: in every run of 16 or more
  FFMAs (the FP32 promotion of wgmma results), it XORed the high instruction word with
  0x0800200000000000 on selected FFMAs, flipping bits 123 and 109 (reuse/yield in CuAssembler's
  naming) in an interleaved pattern so warps yield and the tensor core issues during the promotion;
  reported 10%+ in some cases, then deleted in July 2025 because NVCC 12.9 does the interleaving
  itself. the project's projects surveyed it and did not apply it."
hardware:
  - H800 / H100 / H200 (sm_90a)
hardware_features:
  - SASS control codes (yield and scheduling field, operand reuse cache bits)
  - wgmma
  - FFMA promotion on CUDA cores
  - cuobjdump
model_features:
  - fine-grained (per-128-K block) scaled FP8 GEMMs
models:
  - DeepSeek-V3-class FP8 GEMMs (DeepGEMM's target); surveyed for Muse Spark Open 816B-A42B NVFP4
bottleneck: compute
related:
  - sass-listing-and-cubin-patching
  - sass-schedule-mutation-search
  - sm120-sass-control-code-hazard-model
  - sass-assembler-construction
  - hand-written-sass-kernels
  - hand-sass-headroom-gate
  - ptxas-wgmma-serialization-avoidance
projects:
  - project: sass
    status: planned
    date: 2026-10-13
    result: "Surveyed as prior art for hand SASS: 10%+ in some cases per the DeepGEMM README, dropped
      upstream in 2025-07 because nvcc 12.9 interleaves FFMAs itself"
  - project: muse-kernel
    status: superseded
    date: 2026-11-17
    result: "Hopper ISA literature sweep: the only public production SASS editing on sm_90 found,
      Feb-Jul 2025, since stopped; not ported"
lineage:
  origin: "DeepSeek-AI's DeepGEMM: deep_gemm/jit/interleave_ffma.py, added in the tested revision
    (2025-02-25), limited to the first 9/16 of each run in fcd1dcd (2025-03-05), deleted in 9da4a23
    (#112, 2025-07-18). Bit names follow CuAssembler (cloudcores); cicuvc's nvidia-sass-document
    decodes the same bits differently."
  credit:
    - DeepSeek-AI (DeepGEMM)
    - cloudcores (CuAssembler)
    - cicuvc (nvidia-sass-document)
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2501.08071
    - https://arxiv.org/abs/2608.20532
    - https://github.com/JiadingGai/f2asm
    - https://github.com/cicuvc/nvidia-sass-document
    - https://github.com/cloudcores/CuAssembler
    - https://github.com/deepseek-ai/DeepGEMM
    - https://pinghaoyang.com.cn/aigc/posts/deepgemm/
    - https://zhuanlan.zhihu.com/p/26437292382
    - https://zhuanlan.zhihu.com/p/26482476712
---

## What it does

DeepGEMM's fine-grained FP8 GEMM accumulates each 128-wide K block with four FP8 wgmmas, then waits, scales the result
by the block's scale factors and adds it into an FP32 accumulator on the CUDA cores ("promotion"). That promotion is a
long run of FFMA instructions. If one warpgroup sits in a dense FFMA run without yielding, the warp scheduler has less
chance to issue the other warpgroup's wgmma, and the tensor cores idle.

DeepSeek noticed that CUTLASS's FP8 kernel got faster from NVCC 12.2 to 12.3, and the SASS diff showed one control
bit flipped in an interleaved pattern on the promotion FADD/FFMAs. DeepGEMM reproduced that pattern by patching the
compiled cubin after compilation, for any toolkit. Once NVCC 12.9 emitted the pattern itself, they deleted the patch.

## How it works

At JIT time, on the compiled shared object (`deep_gemm/jit/interleave_ffma.py`):

1. Run `cuobjdump -sass` to list the SASS.
2. Find runs of at least 16 FFMA lines (`extract_ffma`).
3. In each run (`modify_segment`), for each FFMA that has `.reuse` set and whose destination register is either seen
   for the first time or equals the previous reused destination, XOR the high 64-bit word of the 128-bit instruction
   with `0x0800200000000000`. That flips instruction bits 123 and 109.
4. Patch the matching 16-byte instruction words in place in the cubin (mmap).

A follow-up commit limited patching to the first 9/16 of each segment, reported as about +0.5%.

**What the two bits are.** DeepGEMM calls them the "reuse" and "yield" bits, following CuAssembler's
`CuAsm/CuControlCode.py`. cicuvc's decode of ptxas's sm_90 tables names them differently: bit 123 is `reuse_src_b`
(operand B reuse cache), and bit 109 is the top bit of the 5-bit `usched_info` scheduling field, which switches
between the `W_n` ("trans") and `WAITn_END_GROUP` encodings. The same decode says `.reuse` is legal only with the trans
encodings, which fits DeepGEMM's note that registers cannot be reused if the warp is yielded. The Muse literature
sweep's reconciliation of the two naming schemes is its own reading of both sources.

The net effect, in DeepGEMM's terms: alternate the yield bit on FFMAs in the run so the warp gives up its issue slot
periodically, and clear the reuse flag wherever yield is set, since the two cannot coexist.

## Why it fits the hardware and the model

On Hopper, wgmma runs asynchronously while CUDA cores do the promotion, and two math warpgroups ping-pong. The
overlap depends on the scheduler switching warps at the right time, which is controlled by the yield/scheduling bits
ptxas writes. Fine-grained FP8 (per-128 scaling, as in DeepSeek-V3) is what creates the long promotion FFMA runs; a
per-tensor-scaled GEMM has no such runs.

## Results

the project's projects never applied this patch. The numbers are DeepGEMM's README claims, with no published table:

| change | source | claim |
|---|---|---|
| FFMA SASS interleaving | DeepGEMM README at a6d97a1 | "10%+ in some cases" for fine-grained FP8 GEMMs |
| limit to first 9/16 of each run | the tested revision | "+~0.5%" |
| removal | README at 9da4a23 | "As NVCC 12.9 will automatically do the FFMA interleaving, all post optimizations will be no longer supported"; CUDA 12.9+ recommended |

The Muse sweep did not independently verify that ptxas 12.9 emits the same pattern. Chinese write-ups (Zhihu
p/26482476712 and p/26437292382) disagree on whether 12.8 or 12.9 made the patch unnecessary; the repo says 12.9.

Other DeepGEMM choices recorded in the same sweeps, none with an isolated gain: TMA warpgroup 40 registers and math
warpgroups 248 (one) or 232 (two) in the FP8 kernel (48 and 248/224 in the BF16 kernel); promotion every four FP8
wgmmas (BLOCK_K 128) with predicated scale selection; TMA multicast on A or B only with cluster size at most 2 (A
multicast only when M >= 1024, N divides evenly by 2 x BLOCK_N and the SM count is even; clusters of 4 or more
regress, per the Chinese write-ups); non-power-of-two BLOCK_N such as 112 to fill SMs (for M = 256, N = 7168: 128-wide
blocks occupy 112 of 132 SMs, 112-wide blocks occupy 128); about 8 SMs left idle as power headroom.

## Tradeoffs and pitfalls

- **Fragile by design.** The patch depends on the exact instruction encoding and on ptxas's output for one toolkit.
  It lasted about five months before the compiler absorbed it.
- **Illegal combinations.** Setting yield and reuse on the same instruction is invalid; the patch clears reuse where
  it sets yield.
- **Unverifiable gains.** No public table backs the 10% figure; measure on the target kernel before building
  anything similar.
- **Other SASS tools.** CuAsmRL (arXiv [2501.08071](<https://arxiv.org/abs/2501.08071>)) reorders SASS with reinforcement learning on A100 only, up to 26%
  and a 9% geometric mean, by swapping memory instructions. F2Asm (Jiading Gai, arXiv [2608.20532](<https://arxiv.org/abs/2608.20532>), https://github.com/JiadingGai/f2asm) round-trips 1,551 sm_90/90a cubins byte-exactly but
  reports no speedups and does not generate control codes. DeepGEMM was the only public production case of sm_90
  SASS editing the Muse sweep found.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [CuAsmRL: Optimizing GPU SASS Schedules via Deep Reinforcement Learning](<https://arxiv.org/abs/2501.08071>)
- [Learning Exact NVIDIA SASS Encoders with $\\mathbb{F}_2$ Linear Algebra](<https://arxiv.org/abs/2608.20532>)
- [JiadingGai/f2asm](<https://github.com/JiadingGai/f2asm>)
- [cicuvc/nvidia-sass-document](<https://github.com/cicuvc/nvidia-sass-document>)
- [cloudcores/CuAssembler](<https://github.com/cloudcores/CuAssembler>)
- [deepseek-ai/DeepGEMM](<https://github.com/deepseek-ai/DeepGEMM>)
- [DeepGEMM 完全拆解：300 行 FP8 GEMM 内核，如何逼近 Hopper 的算力峰值 - HaoyangPing](<https://pinghaoyang.com.cn/aigc/posts/deepgemm/>)
- [zhuanlan.zhihu.com/p/26437292382](<https://zhuanlan.zhihu.com/p/26437292382>)
- [zhuanlan.zhihu.com/p/26482476712](<https://zhuanlan.zhihu.com/p/26482476712>)

## Related techniques

- [SASS control-field listing and in-place cubin patching](<./sass-listing-and-cubin-patching.md>)
- [Verified search over SASS schedules and control bits](<./sass-schedule-mutation-search.md>)
- [Volta+/sm_120 SASS control-code and hazard model](<./sm120-sass-control-code-hazard-model.md>)
- [Building a SASS assembler/compiler: GF(2) encoders and vendor latency tables](<./sass-assembler-construction.md>)
- [Hand-scheduled SASS kernels (maxas, KeplerAs, turingas)](<./hand-written-sass-kernels.md>)
- [Headroom gate before hand-SASS work](<../methodology/hand-sass-headroom-gate.md>)
- [Avoiding ptxas wgmma serialization (C751x warnings) and Hopper codegen traps](<./ptxas-wgmma-serialization-avoidance.md>)

<!-- END GENERATED REFERENCES -->
