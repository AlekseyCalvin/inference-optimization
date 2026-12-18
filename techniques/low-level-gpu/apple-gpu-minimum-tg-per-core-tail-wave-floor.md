---
id: apple-gpu-minimum-tg-per-core-tail-wave-floor
name: "Apple Silicon GPU lower occupancy floor: avoid dropping below ~4 threadgroups/core on bandwidth-bound GEMVs (negative result)"
category: low-level-gpu
secondary_categories:
  - gemm-gemv
  - moe
  - launch-fusion
summary: "On Apple M5 Ultra's 80-core GPU, widening GEMV or MoE reduction kernels to process more rows per threadgroup (e.g. 32 rows/TG on N=4096 -> 128 TGs, or 2 rows/SG on D=384 -> 96 TGs) drops grid size below ~320 TGs (~4 TGs/core) and triggers severe wave-2 tail stalls (+0.43 to +2.66 ms/tok regressions). Pair this lower floor with the upper 18-SG/core occupancy cliff, and never fuse an already-overlapped stage at the cost of grid parallelism."
hardware:
  - Apple M5 Ultra
hardware_features:
  - 80-core GPU (applegpu_g17d)
  - Metal 4.1 compute grids
  - MTLDispatchTypeConcurrent
model_features:
  - bandwidth-bound M=1..12 GEMV and MoE reductions
  - Hadamard-32 quantized weights (QH4, QH3, QH25)
  - Shortcut Latent MoE (latent dim 384-640, hidden 4096-22528)
models:
  - Mistral-5-Nano-95B-A7B
  - Mistral-5-Flash-422B-A24B
bottleneck: memory bandwidth
projects:
  - project: m5x
    status: rejected
    date: 2026-12-17
    result: "Apple M5 Ultra (80-core GPU, 512 GiB unified memory, Metal 4.1): (1) 32-row/TG fused qh4_gemv_relu2_h32 on Nano shared_w1 (N=4096 -> 128 TGs = 1.6 TGs/core) regressed +0.43 ms/tok; restricting it strictly to N >= 8192 (384-704 TGs) recovered the win; (2) zero-barrier 2-row/SG qh3_moe_w2_reduce_m1 (96 TGs = 1.2 TGs/core) regressed Nano M=1 7.05 -> 9.71 ms/tok (+2.66 ms, -27.4%) vs 4-SG Split-K (768 TGs); (3) direct-dispatch MoE dedup launching ~8,192 empty TGs/layer regressed 11.59 -> 11.75 ms/step vs dispatchThreadgroupsWithIndirectBuffer"
lineage:
  origin: "Empirically discovered during m5x v4 GEMV fusion, MoE w2 reduction, and direct-dispatch sweeps on Apple M5 Ultra (80 GPU cores); complements the upper 18-SG/core occupancy cliff documented in dsx-metal."
  credit:
    - m5x contributors
  source_urls: []
  confidence: high
related:
  - apple-m5-ultra-metal-bandwidth-occupancy-cliff
  - shortcut-moe-mixer-concurrency-metal
  - unique-expert-dedup-token-grouping
  - single-cacheline-half2-pair-lut-metal
---

## What it does

When optimizing memory-bandwidth-bound decode GEMVs (`M = 1..12`) on wide Apple Silicon GPUs (such as the 80-core M5 Ultra), a common intuition is to assign more output rows per threadgroup (e.g., 32 rows/TG so a 32-element Hadamard transform `fwht32` can be fused inline, or 2 rows/SIMDgroup to eliminate a Split-K reduction barrier) and cache input vector `X` in threadgroup memory. While this reduces `X` loads and removes a small follow-up kernel, **it cuts total threadgroup count by 4–8×**.

Whenever total threadgroups fall below **~4 TGs per GPU core** (`< 320 TGs` on an 80-core M5 Ultra), the dispatch suffers severe **tail-wave quantization** and insufficient memory-level parallelism (MLP): for example, `96` or `128` TGs fill 80 cores on Wave 1 and leave `32–64` cores completely idle on Wave 2, costing far more time than the eliminated glue kernel or barrier.

## How it works (Measured Negative Results & Practical Rule)

Three controlled experiments on Apple M5 Ultra (80 cores, 1,228.8 GB/s peak / ~1,050 GB/s practical LPDDR5X) establish the lower occupancy boundary:

1. **32-row/TG fused `w1 + relu2 + fwht32` (`qh4_gemv_relu2_h32`) on `N = 4096` vs `N >= 8192`:**
   - Standard 8-row/TG `qh4_gemv` launches `512 TGs` on `N = 4096` (`6.4 TGs/core`), cleanly saturating all 80 cores.
   - Widening to 32 rows/TG drops `N = 4096` (`shared_w1`) to **`128 TGs`** (`1.6 TGs/core` → 80 active in wave 1, 48 active / 32 idle in wave 2) and regressed Nano `M = 1` by **`+0.43 ms/tok`**; widening routed `qh2`/`qh3` `w1` to 32 rows/TG with 3 KB SMEM `X` caching regressed **`+0.47 ms/tok`** (compounded because `moe_stage_h32_mid` was already 100% hidden in Slot 4 of `MTLDispatchTypeConcurrent` behind the mixer!).
   - **Working fix:** Gate `qh4_gemv_relu2_h32` strictly on **`N >= 8192`** (`dense_w1`: Nano `12,288 → 384 TGs`, Flash `22,528 → 704 TGs`, `>= 4.8 TGs/core`), and keep 8-row/TG `q8_gemv_relu2` (`+1.4 tok/s`, 64/64 exact) on `Q8_0` where `N = 4096` still launches `512 TGs`.
2. **Zero-barrier 2-row/SG `qh3_moe_w2_reduce_m1` (`96 TGs`) vs 4-SG Split-K (`768 TGs`):**
   - On Mistral 5 Nano (`moe_latent = 384`), replacing a 4-SG Split-K `w2` (`768 TGs` = `9.6 TGs/core`) with a zero-barrier 2-row/SG kernel (`96 TGs` = `1.2 TGs/core` → 80 in wave 1, only 16 in wave 2) collapsed `M = 1` decode from **`7.05 ms` to `9.71 ms/tok` (`+2.66 ms`, -27.4%!)**. Reverted immediately.
3. **Direct-dispatch MoE dedup with empty threadgroups (`~8,192` empty TGs/layer):**
   - Replacing `dispatchThreadgroupsWithIndirectBuffer` (`disp_ind`) with a fixed direct grid covering `E_H = 4096..7168` to avoid indirect-buffer latency launched `~8,192` early-exiting empty TGs per MoE layer and regressed Nano MTP verify from **`11.59 ms` to `11.75 ms/step` (`+0.16 ms`)**. Indirect dispatch with zero empty TGs won cleanly.

## Why it fits the hardware and the model

Together with the upper occupancy cliff (`> 18 SGs/core` on low-register streaming kernels), Apple M5 Ultra's 80-core GPU has a well-defined **sweet-spot occupancy envelope** for decode GEMVs: keep grid sizes at **`>= 320 TGs` (`>= 4 TGs/core`)** to hide LPDDR5X latency and avoid partial tail waves, while keeping per-threadgroup register pressure / active SIMDgroups below the 18-SG/core thrashing cliff. Equally important, inside `MTLDispatchTypeConcurrent`, fusing a small glue kernel (like `hadamard32`) into a GEMV only wins if that glue kernel sits on the critical path; if it is already overlapped behind an orthogonal mixer stage, trading away GEMV threadgroup parallelism to fuse it is strictly net-negative.

## Results

Controlled A/B measurements on Apple M5 Ultra (80-core GPU, 512 GiB unified memory, Metal 4.1) in `m5x`:

| Candidate Change | Grid Size (80-core GPU) | Baseline | Candidate | Outcome |
|---|---:|---:|---:|---|
| 32-row/TG `qh4_gemv_relu2_h32` on `N=4096` | `128 TGs` (`1.6/core`) | `7.05 ms/tok` | `7.48 ms/tok` (`+0.43 ms`) | Reverted on `N < 8192`; kept on `N >= 8192` (`384–704 TGs`) |
| 32-row/TG `qh2/qh3 w1` + 3 KB SMEM `X` + fused `h32` | `128 TGs` (`1.6/core`) | `7.05 ms/tok` | `7.52 ms/tok` (`+0.47 ms`) | Reverted (`h32` already hidden in Slot 4) |
| 2-row/SG `qh3_moe_w2_reduce_m1` (no Split-K) | `96 TGs` (`1.2/core`) | `7.05 ms/tok` | `9.71 ms/tok` (`+2.66 ms`) | Reverted to 4-SG Split-K (`768–1536 TGs`) |
| Direct-dispatch MoE dedup (`M=2..12`, empty TGs) | `~8,192` empty TGs/layer | `11.59 ms/step` | `11.75 ms/step` (`+0.16 ms`) | Reverted to zero-empty-TG `disp_ind` |

## Tradeoffs and pitfalls

- **Always verify grid count against core count (`N_rows / rows_per_tg >= 4 * N_cores`):** A fusion that wins on a 30-core M-Pro or 40-core M-Max can regress sharply on an 80-core Ultra if `N / rows_per_tg` drops into the `1–2 TGs/core` tail-wave zone.
- **Check concurrency overlap before fusing:** In `MTLDispatchTypeConcurrent` encoders, profile whether a target glue kernel is on the critical path or already hidden behind mixer execution before sacrificing GEMV parallelism to fuse it.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Apple M5 Ultra Metal memory bandwidth ceiling and 18-simdgroup/core occupancy cliff](<./apple-m5-ultra-metal-bandwidth-occupancy-cliff.md>)
- [Shortcut Latent MoE and mixer concurrency inside MTLDispatchTypeConcurrent](<../moe/shortcut-moe-mixer-concurrency-metal.md>)
- [Unique-expert dedup: group tokens by expert, load each expert once](<../moe/unique-expert-dedup-token-grouping.md>)
- [Single-cacheline constant half2 pair LUT + FP16 dot / FP32 block accumulate on Apple Silicon Metal](<../quant-weights/single-cacheline-half2-pair-lut-metal.md>)

<!-- END GENERATED REFERENCES -->
