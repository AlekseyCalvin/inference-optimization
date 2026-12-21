---
id: loom-compiled-hsaco-kernels-in-hip-graphs
name: Load Loom-compiled HSACO kernels as registry variants in HIP streams and graphs
category: low-level-gpu
secondary_categories:
  - hardware-os
  - launch-fusion
  - gemm-gemv
summary: Compile HRX Loom kernels to an AMD GPU code object for the exact target, load the HSACO
  with the HIP module API, wrap its argument layout and launch geometry in a raw-pointer registry
  variant, and prepare it before capture so Loom kernels run beside native HIP kernels in the same
  stream, HIP graph and PM4 tape; hipEngine's Qwen4 production profile uses Loom dense Q8, routed
  experts, chunked GDN, small-row verify and DFlash2 draft kernels with native fallbacks.
hardware:
  - AMD Radeon Pro W7900 (gfx1100, 48 GB)
  - Radeon 8060S (gfx1151, Strix Halo RDNA3.5 APU)
hardware_features:
  - AMD GPU HSACO code object loaded via hipModuleLoad
  - HIP stream and graph capture/replay
  - PM4 tape lowering of module launches
  - per-target compilation (gfx1100 vs gfx1151)
model_features:
  - Qwen4-35B-A3B dense Q8 projections and routed Q4_K/Q5_K/Q6_K experts
  - Qwen4 chunked GDN recurrent prefill
  - Qwen4 NextN verification and DFlash2 draft projections
  - Ornith Q5_K attention output projection
models:
  - Qwen4-35B-A3B (W7900 gfx1100)
  - Ornith-1.5-35B-A3B Q4_K_M (Qwen3.5-MoE family, gfx1151)
bottleneck: compute
related:
  - gfx1151-dense-prefill-wmma-schedules
  - gfx1151-wmma-flash-prefill-16q2kv-d256
  - t16-output-tile-gguf-replacement-layout
  - qad-fractional-q4-g256-w4a8-unpack
  - retained-pm4-graph-submission
  - direct-launch-vs-segmented-graph-single-slot
  - match-reference-rounding-points
projects:
  - project: hipengine
    status: default
    date: 2026-12-18
    result: "W7900 gfx1100 Qwen4 production/fast with hrx-loom 0.3.0: Loom dense Q8 128x256 selected for 128-2047 rows on (2048,8192) and (2048,4096) and 128-1023 rows on (4096,2048); Loom routed experts for 128-4096-row prefill blocks; chunked Loom GDN cut first-token latency 6.3% / 6.6% / 6.1% at 8K / 16K / 32K with identical outputs; Loom small-row verify cut 4-row NextN GPU time 13.92-13.98 -> 13.52-13.55 ms and raised code-p512 113.37 -> 116.26 tok/s and general_en-p512 115.94 -> 119.63 tok/s; native fallback without loom-compile"
  - project: hipengine
    status: default
    date: 2026-12-17
    result: "W7900 Qwen4 Loom vocabulary head alone: live AR 1.938 -> 1.947 s and MTP 1.312 -> 1.305 s (no material gain); gfx1151 Ornith Loom Q5_K projection interop: rowbatch8 9.883 ms vs Loom 0.259 ms, live prefill 460.0 -> 554.7 tok/s (+20.6%), then native BF16 WMMA adaptation reached 458.45 -> 552.00 tok/s (+20.4%) without the Loom FP16 storage contract"
lineage:
  origin: shisa-ai/hipEngine integrates HRX Loom compiled kernels as an optional kernel
    implementation alongside native HIP, using the HIP module loader and graph capture rather than
    a separate server or scheduler. The external Loom Qwen4 and Ornith packages come from
    loom-fun; the native HIP adaptations (wmma128 Q5_K, Loom-shaped Q6_K schedules) are hipEngine's.
  credit:
    - shisa-ai/hipEngine contributors
    - Loom / HRX kernel project (loom-fun)
  confidence: high
  source_urls:
    - https://github.com/shisa-ai/hipEngine
    - https://github.com/shisa-ai/hipEngine/blob/main/docs/LOOM.md
    - https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kernels/loom.py
    - https://github.com/shisa-ai/hipEngine/blob/main/hipengine/core/loom.py
    - https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kernels/hip_gfx1100/quant/loom_q8.py
    - https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kernels/hip_gfx1100/quant/loom_experts.py
    - https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kernels/hip_gfx1100/linear_attn/loom_gdn.py
---

## What it does

Loom is a kernel implementation option, not a new backend. A compiled AMD GPU code object (HSACO)
runs on the same HIP stream and GPU buffers as native HIP kernels and participates in the same
HIP graph and PM4 tape. hipEngine compiles or loads Loom kernels for the exact target architecture,
wraps their ABI in a raw-pointer launcher, registers them as a distinct `(backend, layer, quant,
variant)` key, and selects them through the normal execution profile when `loom-compile` is
available. This lets a production profile use an external compiler's kernels for selected shapes
without requiring a second scheduler, HSA queue or serving process, while preserving native HIP
fallbacks and strict execution.

## How it works

- **Compile for the exact target.** Use a separate compiler environment (`hrx-loom==0.3.0`) so the
  inference environment is unchanged. Compile with `loom-compile ... --target=amdgpu:gfx1151
  --format=amdgpu-hsaco`; never reuse a gfx1100 binary on gfx1151. Inspect the code object with
  `llvm-readelf --notes` to match argument order, offsets, sizes, static shared memory and
  workgroup geometry.
- **Raw-pointer launcher and registry variant.** A `ctypes.Structure` and `LoomSpec` describe the
  ABI; the wrapper computes the grid and passes runtime records. Register a distinct variant under
  the existing registry key and keep native HIP registered as fallback. The device body receives
  raw pointers, not framework tensors.
- **Prepare before capture and keep lifetimes alive.** `prepare()` builds/loads the module before
  graph capture; the cache key hashes the assembled source, target, root, sorted config, compiler
  driver and adjacent `libloomc.so`/`libiree.so`. Keep every bound allocation and module alive
  through the last replay; drain work, destroy graphs/executables, then close modules and free
  buffers. A graph retains the captured kernel rather than a live registry lookup.
- **PM4 graph lowering.** Loom modules register their function handles and HSACO paths so the PM4
  graph inspector lowers them alongside HIP stub kernels, including the module launch's hidden
  block-count argument. A graph threshold from one model family does not establish another's
  eligibility; measure separately.
- **Native HIP adaptation can beat importing a foreign storage contract.** The Ornith Loom Q5_K
  projection used FP16 activations and scale pairs; hipEngine ported its weight-reuse schedule to
  native BF16 WMMA (`wmma128_bf16_bf16_out`) and avoided conversion buffers, FP16 overflow risk and
  module lifetime. Similarly, Loom-shaped 64/128/256-row Q6_K schedules became native shared-memory
  kernels with two M16x16 accumulators per wave.
- **Production shape selection.** On Qwen4 W7900, production selects Loom dense Q8 128x256 for
  eligible raw Qwen4 attention/recurrent projections (128-2047 rows for widths
  (2048,8192)/(2048,4096), 128-1023 for (4096,2048)) and Loom routed experts for 128-4096-row
  prefill blocks (raw Q4_K/Q5_K gate/up and Q5_K/Q6_K down, hidden 2048, expert width 512, 8 routes
  among 256). Production and fast use Loom chunked GDN for 512-4096 rows (16 key heads, 32 value
  heads, D128), Loom small-row verify kernels for 2-4 rows, and `dflash_linear_q8_wmma_le8` for
  DFlash2 draft projections. Strict, unsupported shapes, short prompts and decode keep native
  paths.
- **Failure behavior.** Without `loom-compile`, hipEngine runs native HIP. With it, a compile error
  on an eligible projection fails the request rather than silently downgrading; exact-key
  `is_registered` checks distinguish a real variant from a generic fallback. `strict` keeps native
  arithmetic.

## Why it fits the hardware and the model

On gfx1100/gfx1151, HIP graphs and PM4 tapes can include module-loaded kernels as long as their
handles and argument records are lowered correctly. That lets hipEngine adopt external kernels for
compute-heavy stages without giving up its scheduler, KV ABI, graph capture or registry. The
biggest wins came from matching the storage contract and shape: Loom dense Q8 and routed experts
amortize weight reads over large prefill blocks, chunked GDN replaces a sequential recurrence with
private-tile groups of 32 tokens, and small-row verify uses Loom's compact verification kernels
inside the existing PM4 replay. The vocabulary-head-only experiment is the counterexample: a faster
isolated head did not materially improve end-to-end generation because it was not the dominant
stage.

## Results

| Measurement | Result |
|---|---|
| Qwen4 W7900 Loom dense/routed/GDN/small-row verify/DFlash2 production | Selected through `LLM.generate()` when `loom-compile` is available; native fallbacks otherwise |
| W7900 chunked Loom GDN first-token latency (8K/16K/32K) | Median -6.3% / -6.6% / -6.1%, identical outputs |
| W7900 4-row NextN verify GPU time (PM4 timestamps, 40 replays/arm) | 13.92-13.98 ms native -> 13.52-13.55 ms Loom; wall 15.61-15.63 -> 15.14-15.15 ms |
| W7900 NextN streams with Loom small-row verify | code-p512 113.37 -> 116.26 tok/s; general_en-p512 115.94 -> 119.63 tok/s |
| W7900 Loom Qwen4 vocabulary head alone | AR 1.938 -> 1.947 s; MTP 1.312 -> 1.305 s (not a material gain) |
| gfx1151 Ornith Loom Q5_K projection interop | Rowbatch8 9.883 ms -> Loom 0.259 ms; live prefill 460.0 -> 554.7 tok/s (+20.6%) |
| gfx1151 native BF16 WMMA Q5_K adaptation | Production live 458.45 -> 552.00 tok/s (+20.4%); PP512 414.6 -> 509.8, PP4096 453.1 -> 546.8 tok/s; quality delta NLL -0.00126 over 3,358 tokens, retrieval 15/15 |

The Ornith native Q5_K adaptation kept relative L2 below 0.00242 against float64 (BF16 bound
0.008), and the stress input reached peak absolute error 7,700,480, showing the scale/overflow
check is necessary before adopting an FP16 contract. Loom's Qwen4 production route requires
license/notice review per source file and does not promise identical logits to the FP32 recurrence
for the chunked GDN path.

## Tradeoffs and pitfalls

- **A faster kernel is not a faster model.** Profile the stage share first; the vocabulary head
  alone was a feasibility check, not a headline win.
- **Target-specific binaries.** Compile per `gfx1100`/`gfx1151`; never reuse a gfx1100 HSACO on
  gfx1151. Match the code object's argument layout and launch geometry explicitly.
- **Lifetimes and capture.** Prepare before capture, keep modules/buffers alive through replay,
  and recapture when changing variants. Use separate processes for A/B runs so a previous arm's
  captured graph cannot be reused.
- **Storage contracts matter.** Loom's FP16 activation/scale contract may overflow on BF16 inputs
  outside FP16 range and adds conversion buffers; a native HIP adaptation of the reuse schedule can
  be safer and faster.
- **Arithmetic differences need gates.** Chunked GDN rounds convolution/gate inputs and outputs to
  BF16; DFlash2 draft kernels change proposal computation only, with the target selecting every
  output token. Run operator and model-quality gates before promotion.
- **External code is trusted code.** Never load untrusted model-supplied code; check source
  licenses and notices separately from the compiler.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine>), [Citation 2](<https://github.com/shisa-ai/hipEngine/blob/main/docs/LOOM.md>), [Citation 3](<https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kernels/loom.py>), [Citation 4](<https://github.com/shisa-ai/hipEngine/blob/main/hipengine/core/loom.py>), [Citation 5](<https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kernels/hip_gfx1100/quant/loom_q8.py>), [Citation 6](<https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kernels/hip_gfx1100/quant/loom_experts.py>), [Citation 7](<https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kernels/hip_gfx1100/linear_attn/loom_gdn.py>)

## Related techniques

- [gfx1151 dense prefill WMMA schedules: 128/256-row Q5_K/Q6_K tiles and 256x64 NemoChonk tiles](<../gemm-gemv/gfx1151-dense-prefill-wmma-schedules.md>)
- [gfx11 WMMA causal flash prefill for 16Q/2KV/D256 with two-wave D256 split and LDS QK partial exchange](<../attention-kernels/gfx1151-wmma-flash-prefill-16q2kv-d256.md>)
- [T16 output-column tile-major GGUF replacement layout for decode GEMV and WMMA prefill](<../quant-weights/t16-output-tile-gguf-replacement-layout.md>)
- [Meta QAD FRAC_Q4_G256 W4A8 unpack with precomputed group-256 activation sums](<../quant-weights/qad-fractional-q4-g256-w4a8-unpack.md>)
- [Retained PM4 indirect-buffer submission for captured HIP decode graphs](<../launch-fusion/retained-pm4-graph-submission.md>)
- [Direct launches instead of per-layer graph segments for single-slot decode](<../launch-fusion/direct-launch-vs-segmented-graph-single-slot.md>)
- [Matching the reference engine's rounding points (SGLang/FA3/Marlin)](<../numerics/match-reference-rounding-points.md>)

<!-- END GENERATED REFERENCES -->
