---
id: hipblaslt-large-m-32bit-stride-chunking-and-beta1-lora-pretune
name: "hipBLASLt CDNA 3 traps for large-M diffusion: 32-bit 4 GB Tensile stride chunking, cached descriptors, 512 MiB workspace tuning, and scratch-safe beta=1 LoRA pre-tuning"
category: gemm-gemv
secondary_categories:
  - hardware-os
  - methodology
summary: "At 131K-token diffusion shapes on AMD MI325X (gfx942), hipBLASLt/Tensile fails with status 6 when a BF16 output exceeds 4 GB (e.g., 131,328 x 21,504 x 2 B = 5.65 GB) due to 32-bit byte-stride overflow; chunking M at 32,768 rows eliminates the crash with zero throughput loss. Pairing this with cached matmul descriptors, a 512 MiB Stream-K workspace, 3-rep runtime auto-tuning, and scratch-buffer pre-tuning of beta=1.0 additive LoRA shapes (128 heuristics) avoids corrupting live activations while unlocking peak BF16/FP8 throughput."
hardware:
  - AMD Instinct MI325X (gfx942, CDNA3, 304 CUs, 256 GiB HBM3E)
hardware_features:
  - hipBLASLt TensileLite FP8 OUTER_VEC_32F and BF16 Stream-K kernels
  - 512 MiB GEMM workspace
  - 32-bit Tensile output tensor byte stride limit
model_features:
  - very large M (23K to 131K tokens) diffusion DiT projections (N up to 28,672)
  - additive beta=1.0 runtime LoRA bypass (rank 64 to 384)
models:
  - MiniMax-H3-31B
  - Krea-2-14B
  - Qwen3-VL-32B
bottleneck: compute
related:
  - hipblaslt-tuning-override-table
  - gemm-library-silent-algorithm-traps
  - amd-native-lora-decode-kernels
  - convrot-int8-to-cdna3-fp8-and-prerotated-lora-bypass
  - rocm-host-memory-reclaim-and-queue-pitfalls
projects:
  - project: difx
    status: default
    date: 2026-12-21
    result: "MI325X (gfx942): MAX_GEMM_M=32,768 row chunking fixed hipblasLtMatmul status 6 crash on 131,328-token 15s 1.20 MP QKV (21,504 x 131,328) and FC1 (28,672 x 131,328) projections; cached descriptors + 512 MiB workspace + 3-rep auto-tuning + 128-heuristic scratch-safe beta=1.0 LoRA pre-tuning cut MiniMax-H3 5.17s E2E from 17.51 s -> 16.92 s (Wave 7A) -> 14.55 s (Wave 7F) and kept Krea 2 at 0.653 s"
lineage:
  origin: "Diagnosed and fixed live on MI325X in difx while scaling MiniMax-H3 from 22K tokens (5s 0.6 MP) to 131,328 tokens (15s 1.20 MP) and optimizing unmerged BF16 LoRA bypasses."
  credit:
    - difx contributors
    - AMD ROCm hipBLASLt
  confidence: high
  source_urls:
    - https://rocm.docs.amd.com/projects/hipBLASLt/en/develop/how-to/how-to-use-hipblaslt-offline-tuning.html
---

## What it does

Scaling a pure-HIP diffusion engine from 5-second (`~22K` tokens) to 15-second `1.20 MP` (`1440x832`, `131,328` tokens) exposes two severe `hipBLASLt` runtime traps on CDNA 3 (`gfx942`) that never trigger at LLM decode sizes (`M <= 256`) or short prefill chunks (`M <= 4,096`):

1. **Hard failure (status 6) above Tensile's 4 GB output byte-stride limit** on wide projections (`N = 21,504` QKV or `N = 28,672` SwiGLU FC1 at `M = 131,328`).
2. **In-place corruption when auto-tuning `beta = 1.0` additive LoRA GEMMs**, plus repeated descriptor allocation overhead and suboptimal heuristics with small workspaces.

Four concrete wrapper rules eliminate the crash and unlock peak `hipBLASLt` performance for both FP8 base GEMMs and additive BF16 LoRA bypasses.

## How it works

1. **Row-chunk all large-M GEMMs at `MAX_GEMM_M = 32,768`:**
   - At `M = 131,328` and `N = 21,504` (BF16 output), `M * N * 2 = 5.65 GB > 2^32 B`. TensileLite's internal 32-bit byte offset arithmetic rejects or fails the launch with `hipblasLtMatmul` **status 6**.
   - Splitting any FP8 or LoRA GEMM loop into chunks of `cm = (m - off).min(32768)` caps the largest output slab (`32,768 x 28,672 x 2 B`) at **1.88 GB** (safely under 4 GB) while still saturating all 304 CUs with zero TFLOPS penalty.
   - Align `M` to multiples of 128 (`m_pad_128`) and pick balanced MLP chunks (`11,520`, so `23,040 = 2 x 11,520`) so every chunk hits the same cached tuned shape.
2. **Scratch-safe `beta = 1.0` LoRA pre-tuning (`pre_tune_bf16_nt`):**
   - Runtime LoRA up-projection executes `C = alpha * (mid @ up^T) + 1.0 * C` (`beta = 1.0`). Because `beta = 1.0` mutates `C` in place on every call, running a multi-iteration benchmark over candidate `hipBLASLt` algorithms directly against `C` corrupts the base GEMM output!
   - Instead, before the first call for a `(M, N, rank, has_beta=true)` shape, `pre_tune_bf16_nt` benchmarks up to **128 heuristic candidates** (`req = 128` for `has_beta`, `64` for `beta = 0`) using a reusable throwaway scratch buffer (`scratch.convrot_f32`) as `C`, stores the winning `hipblasLtMatmulAlgo_t` in `algo_cache` keyed by `(m, n, k, a_type, c_type, outer_vec, has_beta)`, and replays that exact winner on the real `C`.
3. **Persistent descriptor cache (`desc_cache`) + 512 MiB workspace + 3-rep timing:**
   - Creating and destroying `hipblasLtMatmulDesc_t` and three `hipblasLtMatrixLayout_t` objects per call adds measurable host overhead across 200+ linear ops per step x 8–18 steps. Caching `(op, l_a, l_b, l_c)` by `ShapeKey` and updating only the `A/B` scale pointers per FP8 call eliminates descriptor churn.
   - Allocating a **512 MiB** `hipBLASLt` workspace (`PREF_MAX_WS`) exposes fast Stream-K and Split-K FP8/BF16 solutions that smaller default workspaces (e.g., 32 MiB) silently prune from `GetHeuristic`.
   - Timing each candidate for **3 timed reps** (after warmup) filters single-run jitter without slowing cold startup.
4. **Skip tuning for one-shot layers (`gemm_bf16_nt_notune`):**
   - Layers executed only once per request (e.g., VAE 3D convolutions or load-time merges) take `allow_tune = false` so they immediately pick heuristic #0 instead of spending tens of milliseconds benchmarking a shape that runs once.

## Why it fits the hardware and the model

Diffusion transformers run hundreds of identical large-M shapes across 50 layers and 8–18 denoising steps inside a persistent server. Paying ~10–30 ms once per unique shape to pick the true fastest Stream-K/Split-K algorithm (including `beta = 1.0` LoRA shapes via scratch pre-tuning) amortizes over thousands of launches, while `MAX_GEMM_M = 32,768` ensures 15-second `1.20 MP` (`131K`-token) passes never trip Tensile's 4 GB 32-bit stride cliff.

## Results

Measured on 1x AMD Instinct MI325X (`gfx942`, 256 GiB HBM3E) in `difx`:

| Fix | Condition | Outcome |
|---|---|---|
| `MAX_GEMM_M = 32,768` row chunking | MiniMax-H3 `1440x832`, `362f` (`131,328` tokens, QKV `N=21,504` / FC1 `N=28,672`) | Fixed hard `hipblasLtMatmul` **status 6** crash; sustained full FP8 throughput across 15s and 61.8s native `1.20 MP` runs |
| Cached descriptors + 512 MiB workspace + 3-rep auto-tune (Wave 7A) | MiniMax-H3 `5.17 s` (`1024x576`, 8 steps) | E2E `17.51 s -> 16.92 s`; H3 ViT Video VAE `2.04 s -> 1.51 s` |
| Scratch-safe `beta = 1.0` LoRA pre-tuning (`128` heuristics, Waves 7C & 7F) | Unmerged rank-64/128/384 BF16 LoRA bypass across 50 DiT blocks | Unlocked fastest `beta = 1.0` algorithms with zero output corruption; part of `16.17 s -> 13.25 s` H3 pure inference drop |

## Tradeoffs and pitfalls

- **Remember `INNER > HIDDEN` when sizing activation scratch:** In MiniMax-H3 (`HIDDEN = 5,376`, `INNER = 7,168`), sizing FP8/ConvRot activation scratch to `max_rows * HIDDEN` instead of `max_rows * INNER` caused `HSA_STATUS_ERROR_MEMORY_FAULT` in `quantize_rowwise_fp8_bf16` at 131K tokens (`941 MB` needed vs `880 MB` allocated). Always size scratch to `max_rows * max(HIDDEN, INNER)` (e.g. `163,840 * 7,168`).
- **Keep `has_beta` in the cache key:** A `beta = 0.0` algorithm is not guaranteed to be legal or optimal for `beta = 1.0` (and vice versa). Key both `algo_cache` and `desc_cache` on `has_beta`.
- **Guard scratch capacity before `pre_tune_bf16_nt`:** Only invoke scratch pre-tuning when `cm * out_f * 2 <= scratch_bytes` so very wide projections cannot overrun the scratch buffer during timing.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Using hipBLASLt offline tuning — hipBLASLt 1.5.1 Documentation](<https://rocm.docs.amd.com/projects/hipBLASLt/en/develop/how-to/how-to-use-hipblaslt-offline-tuning.html>)

## Related techniques

- [hipBLASLt per-shape tuning override table for decode batch sizes](<./hipblaslt-tuning-override-table.md>)
- [GEMM library traps that silently change algorithm or precision](<./gemm-library-silent-algorithm-traps.md>)
- [AMD-native LoRA decode kernels with FMA instead of emulated mma.sync](<./amd-native-lora-decode-kernels.md>)
- [Load-time ConvRot INT8-to-FP8 (e4m3fnuz) conversion with 127/240 scale remap and orthogonally pre-rotated BF16 LoRA bypass on CDNA 3](<../quant-weights/convrot-int8-to-cdna3-fp8-and-prerotated-lora-bypass.md>)
- [ROCm host-memory and queue pitfalls for offload engines on consumer Radeons](<../hardware-os/rocm-host-memory-reclaim-and-queue-pitfalls.md>)

<!-- END GENERATED REFERENCES -->
