---
id: fused-projections-shared-input
name: Fuse projections that share an input into one launch
category: launch-fusion
secondary_categories:
  - gemm-gemv
  - serving-system
summary: Projections that read the same normalized hidden state (q/k/v and gates, GDN q,k,v,z,b,a,
  MLP gate and up, MLA q_a and kv) are concatenated along the output dimension at load, or run as
  one multi-output kernel, so the input is read and quantized once and one launch replaces two to
  six; standard engine practice that every one of the project's engines adopted, with the main
  gotcha that tuning must time the fused shapes the model actually runs.
hardware:
  - RTX 3090 (sm_86)
  - V100-SXM2-32GB (sm_70)
  - H100 / H200 (sm_90a)
  - B200 (sm_100a)
  - RTX 5090 (sm_120a)
  - MI325X (gfx942)
  - Radeon Pro W7900 (gfx1100, 48 GB)
  - GB10
  - CPU (Q8_0 path)
hardware_features:
  - cuBLAS / cublasLt / hipBLASLt GEMM
  - dp4a and INT8 mma.sync GEMVs
  - CUDA graph grid.y planes
model_features:
  - Gated DeltaNet in-projections q
  - k
  - v
  - z
  - b
  - a from one normed x
  - "MoE with SwiGLU experts (DeepSeek-V4.1-Flash: 384 routed + 1 shared per layer, top-6, 40
    layers, expert width 2304, hidden 5120)"
  - gated attention (q_proj emits q and gate)
  - SwiGLU gate/up
  - MLA-style low-rank q (rank 1280) and single KV head from the same x
  - QSA q + indexer q
models:
  - Qwen3.5 0.8B-9B
  - Qwen3.8-27B
  - Qwen4-35B-A3B
  - DeepSeek-V4.1-Flash-1017
  - Muse Spark Open 816B-A42B NVFP4
  - Muse Glimmer 1.5 30B (packed fractional_q4)
bottleneck: latency/launch
related:
  - fused-gate-up-swiglu
  - producer-epilogue-activation-quant
  - coarse-block-int8-activation-quant
  - hipblaslt-tuning-override-table
  - pin-prepare-time-autotune-choices
  - fused-router-latent-projection-gemm
  - qad-fractional-q4-g256-w4a8-unpack
  - decode-small-kernel-fusion-sweep
  - host-launch-bound-diagnosis
  - cuda-graph-per-decode-step-shape
projects:
  - project: pocket-engine
    status: default
    date: 2026-10-12
    result: not isolated; part of the 2,500 -> 200 launches/token rewrite. Tuning on unfused tensors
      regressed 9B Q4_K_M 11-15% at 16 requests in flight on H100 / H200 until ed890da
  - project: switchyard
    status: default
    date: 2026-10-12
    result: "CPU Q8_0, 64 rows, two [256, 512] matrices on i7-13700: 419.52 us separate per-row ->
      141.21 us separate tensor-batched -> 108.49 us one grouped call; CUDA engine ~220 launches per
      step"
  - project: volta
    status: default
    date: 2026-10-21
    result: q_a + kv as one 4-bit matrix, one launch; part of a commit taking 64 sessions 58.7 -> 52.7
      ms/step on 8x V100 (not isolated)
  - project: q4x
    status: default
    date: 2026-12-03
    result: Q8 activation dedup removed ~145 kernel launches per token; nsys showed gemv_bf16_aux1/dual
      at 1.40 ms/step before they moved to BF16 MMA (not isolated)
  - project: dsx
    status: opt-in
    date: 2026-10-24
    result: "paired gate/up launches: 44.01665 -> 44.82439 tok/s (+1.835%) decode on 2x RTX 3090 in the
      matched oracle screen; twelve kernel cases exact; not in later main"
  - project: muse-kernel
    status: planned
    date: 2026-10-29
    result: "TensorFold multi-projection launch noted as a lever for the decode_layer plan (pack q/k/v
      plus the router GEMV into one launch, keep PDL between the rest; external: prefill 10.8%
      faster at 2K tokens on GB10); not built"
  - project: hipengine
    status: opt-in
    date: 2026-12-20
    result: "W7900 gfx1100 packed Muse Glimmer 1.5 INT4 target: one FP32->INT8 activation preparation with
      per-256 group sums reused across Q/K/V/gate and separately across FFN gate/up; isolated A/B
      median plain decode 29.20 -> 31.78 and DFlash2 66.48 -> 70.27 transitions/s (10 prompts x 48
      greedy, three alternating runs, 60/60 greedy matches)"
lineage:
  origin: "Standard practice in serving engines (fused QKV and merged gate-up linears in vLLM-style
    engines, packed tensors in llama.cpp); each of the project's engines re-implemented it for its
    own formats. The multi-projection single launch for decode was publicised by @dextune /
    TensorFold PR #1439, with SGLang's DeepSeek-V4.1 cookbook and SemiAnalysis noting decode is
    launch-bound. hipEngine shares one prepared INT8 activation workspace across Q/K/V/gate and
    another across FFN gate/up in its packed fractional-Q4 path."
  credit:
    - project contributors (pocket-engine, switchyard CUDA engine, Volta Main session)
    - Codex (switchyard grouped quantized projections, dsx gauntlet)
    - the project team + q4x agents
    - "@dextune (TensorFold)"
    - SGLang
    - "@SemiAnalysis_"
    - vLLM
    - llama.cpp
    - shisa-ai/hipEngine contributors
  confidence: medium
  source_urls:
    - https://docs.sglang.io/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1
    - https://x.com/SemiAnalysis_/status/2115821309137465536
    - https://x.com/dextune/status/2115851155305898392
    - https://github.com/shisa-ai/hipEngine
    - https://github.com/shisa-ai/hipEngine/blob/main/hipengine/runtime/muse_fractional_q4.py
    - https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kernels/hip_gfx1100/quant/muse_fractional_q4.py
---

## What it does

A decoder layer usually runs several projections on the same normalized hidden state: q, k and v (plus a gate in
gated attention), the six Gated DeltaNet in-projections, the MLP's gate and up, MLA's q_a and kv. Run separately,
each is its own launch, each re-reads x, and with quantized activations each re-quantizes x. At small batch the
individual GEMMs also underfill the GPU. Stacking the weight rows of those projections into one matrix (or running
them in one kernel with several output pointers) gives one launch, one read of x, one activation quant and one
larger GEMM that fills the machine better. Downstream kernels read their slice by column offset.

## How it works

**Concatenate at load (pocket-engine, switchyard CUDA engine, volta, switchyard grouped quantized).** The loader
stacks rows of sibling projections:

| engine | fused groups (rows x K, Qwen3.5-2B where given) |
|---|---|
| pocket-engine | GDN in = [qkv (2*Hk*128 + Hv*128); z (Hv*128); b (Hv); a (Hv)] = 8224 x 2048; attention in = [q+gate (Hq*512); k; v] = 5120 x 2048 (q_proj already interleaves q and gate per head); MLP = [gate; up] = 12288 x 2048 |
| switchyard CUDA | same three groups, one cublasLt GEMM each over all step tokens |
| switchyard grouped quantized | up to 16 packed Q8_0 / Q4_K matrices with the same input, concatenated along the output dimension (block-aligned); activations quantized to Q8_1 once per group |
| volta | q_a and kv packed as one 4-bit matrix when both are v4-eligible, have equal cols and the same FP8-activation flag; the separate copies are then not kept |

Downstream kernels index into the fused output, for example pocket-engine's `silu_mul` reads `gu[t] = [gate | up]`.
pocket-engine's LoRA shrink later reused the grouping: one shrink covers all of a layer's fused projections.

**Multi-output GEMV kernel (q4x).** `gemv.cuh` has `_dual`, `_triple` and `aux1` variants that take several weight
pointers with different N and dispatch row ranges to the right output buffer, in Q8 (`gemv_q8r_triple_t1`, an MMA
`_t8` version) and BF16 (`gemv_bf16_dual_k2048`, templated on T = 1, <= 8, <= 16) flavours. This avoids
re-laying-out weights and allows outputs with different N.

**Activation-quant dedup (q4x).** The layer tracks which activation buffers already have a Q8 copy for the current
layer; projections reading the same x skip `quantize_f32_to_q8`, and the expert pool runs before the shared expert
so its quantized buffer is reused. About 145 launches per token disappeared.

**Prepared activation workspace (hipEngine).** In the packed fractional-Q4 path, the projections sharing one
normed input (Q/K/V/gate, or FFN gate/up) convert the BF16 activation to FP32 once and run one `prepare` kernel
that writes per-token INT8 codes, a per-token scale rounded to FP16 precision and stored as FP32, and per-256 group sums. Each projection then reads the same
workspace; the workspace belongs to that projection group only because the normalized input changes before the
next group. The DFlash2 assistant uses unquantized BF16 activations instead of this INT8 workspace.

**Paired grid planes (dsx).** Without touching the weights, gate and up become `grid.y = 2` planes of one launch
(`t16d_prep_gu`, `t16d_gemv_gu_K`), with `blockIdx.y` selecting the role; both planes share the same helper
arithmetic and reduction order as the unpaired kernels, so the output bits are unchanged. Eight launches per T16
expert layer become six.

## Why it fits the hardware and the model

At decode, small projections are launch-bound, and a GEMV's cost is mostly reading the weights; concatenation does
not change weight bytes, but it removes launches and repeated x reads and quantization, and gives one GEMM enough
rows to fill the SMs. It requires that the projections read exactly the same tensor (same norm, same activation
precision, which is why volta checks the FP8-activation flag) and that their K matches. Gated DeltaNet models are
the best case: six projections off one normed x.

## Results

| project | conditions | result |
|---|---|---|
| switchyard grouped quantized | CPU i7-13700, 4 Rayon threads, two [256, 512] matrices, Q8_0, 64 rows | 419.52 us separate per-row calls, 141.21 us separate tensor-batched, 108.49 us one grouped call; zero max abs difference. Q4_0 at 64 rows 942.04 / 719.53 / 565.55 us |
| switchyard grouped quantized, GPU fixture | RTX 5090, Q4_0 / Q8_0 / Q4_K / Q6_K, 1 / 8 / 64 rows | grouped and separate matched with zero max abs difference (correctness only) |
| switchyard CUDA engine | H100 SXM, Qwen3.5 0.8B-4B | ~220 launches per step; not isolated |
| pocket-engine | H100 / H200 / B200 / RTX 5090 / MI325X, Qwen3.5 and Qwen3.8-27B | part of 2,500 -> 200 launches/token; not isolated |
| volta fuse_qkv | 8x V100, DeepSeek-V4.1-Flash, 64 sessions | in a commit that took 58.7 -> 52.7 ms/step (19.0 tok/s per session); KL 0.126; not isolated |
| q4x | RTX 3090, Qwen4-35B-A3B | ~145 launches/token removed by quant dedup; aux1/dual GEMVs 1.40 ms/step before the BF16 MMA move |
| dsx paired gate/up | 2x RTX 3090, DeepSeek-V4.1-Flash decode, matched oracle screen (ABBA) | 44.01665 -> 44.82439 tok/s (+1.835%); 12 kernel cases exact; kept opt-in because task results did not isolate the gain |
| TensorFold PR #1439 (external) | GB10 | prefill 10.8% faster at 2K tokens with up to four of a prompt's projections per launch, each keeping its own block order |
| SGLang DeepSeek-V4.1 (external, @SemiAnalysis_ post) | GB300 NVL72 | close to 1,000 tok/s/user "by aggressively fusing kernels together"; the cookbook says decode kernels are "launch-bound rather than bandwidth-bound" |
| hipengine packed fractional_q4 | W7900 gfx1100, Muse Glimmer 1.5 INT4, 10 prompts x 48 greedy, three alternating runs | sharing activation preparation across Q/K/V/gate and FFN gate/up: plain decode 29.20 -> 31.78, DFlash2 66.48 -> 70.27 transitions/s; 60/60 greedy matches |

For the Muse decode_layer plan the X Digest note drew the same conclusion: pack several small projections into one
launch (q/k/v plus the router GEMV) and keep PDL between the launches that remain; stream overlap does not help
there because the judge captures one graph per shape.

## Tradeoffs and pitfalls

- **Tune the shapes you run.** pocket-engine's per-tensor GGUF threshold tuning timed the raw file tensors, but the
  model runs gate and up fused, which changes when the large INT8 tiles have enough blocks. Thresholds that looked
  faster in isolation took the large tiles at 16 rows and cost the 9B Q4_K_M 11-15% at 16 requests in flight on
  H100 and H200. The fix (ed890da) times the model's own fused matrices layer by layer and rejects any threshold
  that makes some row count slower than the built-in ones.
- Concatenation needs identical input tensors and K; a projection with a different activation format (FP8 vs F16
  activations in volta) cannot join the group. In hipEngine's packed fractional-Q4 path, Q/K/V/gate and FFN gate/up
  are separate sharing groups, and the assistant uses BF16 activations rather than the target's INT8 workspace.
- Quantized concatenation must stay block-aligned on the output dimension.
- Holding both fused and unfused copies doubles VRAM; volta drops the separate copies when it fuses.
- The fused layout is visible to everything that touches weights: LoRA, tuning tables, kernels indexing by offset.
- In dsx, the first paired arm ended warm-up with a different CPU-pick count and fingerprint even though expert
  counts matched, which is why the result stayed opt-in pending functional validation. The paired kernels are not in
  later dsx main.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [DeepSeek-V4.1 - SGLang Documentation](<https://docs.sglang.io/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1>)
- [Post by @SemiAnalysis_](<https://x.com/SemiAnalysis_/status/2115821309137465536>)
- [Post by @dextune](<https://x.com/dextune/status/2115851155305898392>)
- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine>), [Citation 2](<https://github.com/shisa-ai/hipEngine/blob/main/hipengine/runtime/muse_fractional_q4.py>), [Citation 3](<https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kernels/hip_gfx1100/quant/muse_fractional_q4.py>)

## Related techniques

- [Fused gate + up + SwiGLU (shared expert, MLP and expert GEMM1)](<./fused-gate-up-swiglu.md>)
- [Producer kernels emit the next GEMV's quantized activations](<./producer-epilogue-activation-quant.md>)
- [Int8 decode activations with one scale per 256 values](<../numerics/coarse-block-int8-activation-quant.md>)
- [hipBLASLt per-shape tuning override table for decode batch sizes](<../gemm-gemv/hipblaslt-tuning-override-table.md>)
- [Pin load-time timing-picked route choices](<../methodology/pin-prepare-time-autotune-choices.md>)
- [Router logits and latent/pooler projection in one GEMM launch](<../gemm-gemv/fused-router-latent-projection-gemm.md>)
- [Meta QAD FRAC_Q4_G256 W4A8 unpack with precomputed group-256 activation sums](<../quant-weights/qad-fractional-q4-g256-w4a8-unpack.md>)
- [Profile-driven fusion of small decode glue kernels](<./decode-small-kernel-fusion-sweep.md>)
- [Host launch-bound step diagnosis](<../methodology/host-launch-bound-diagnosis.md>)
- [CUDA/HIP graph capture of the whole decode step, one graph per step shape](<./cuda-graph-per-decode-step-shape.md>)

<!-- END GENERATED REFERENCES -->
