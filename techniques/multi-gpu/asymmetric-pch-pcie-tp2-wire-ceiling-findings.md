---
id: asymmetric-pch-pcie-tp2-wire-ceiling-findings
name: Asymmetric PCIe 4.0 x16 + PCIe 3.0 x4 PCH TP=2 wire ceiling and WC-read pitfalls
category: multi-gpu
secondary_categories:
  - hardware-os
  - methodology
summary: "Empirical findings from NCCL-free TP=2 on dual 230 W RTX 3090s where GPU1 sits behind a PCIe 3.0 x4 PCH link (no P2P): TP=2 beats SingleGpu across every regime due to 2x power and HBM budget, splitting mapped host exchange into coherent flags + WC payload prevents polling stalls without exceeding the ~1.5 GB/s shared TX+RX DMI wire ceiling, 4-chunking prefill all-reduce regressed (+12 ms), and letting a 328-CTA kernel on GPU1 read WC host memory directly caused a 38.22 -> 3.40 ms cliff fixed by a single one-shot pull into GPU1 VRAM."
hardware:
  - NVIDIA GeForce RTX 3090 (sm_86)
hardware_features:
  - cuMemHostAlloc split coherent flags + WRITECOMBINED payload
  - PCIe 3.0 x4 PCH DMI shared bidirectional link
  - 128-bit uint4 PCIe bursts
  - one-shot VRAM pull vs multi-CTA WC host reads
model_features:
  - dense 30B 52-layer transformer (104 TP=2 syncs per step)
  - 2-GPU split 202K lm_head for DFlash-2
models:
  - Muse-Glimmer-1.5-30B
bottleneck: PCIe
projects:
  - project: mgx
    status: default
    date: 2026-12-19
    result: "2x NVIDIA GeForce RTX 3090 (230 W cap, GPU0 PCIe 4.0 x16 + GPU1 PCIe 3.0 x4 PCH, no P2P): TP=2 vs SingleGpu M=1 14.9 vs 28.3 ms, M=16 25.4 vs 32.8 ms, pp=512 390 vs 564 ms; one-shot GPU1 VRAM pull fixed DFlash-2 split lm_head 38.22 -> 3.40 ms/step (11.2x); 4-chunk TP=2 prefill regressed 255 -> 267 ms and was reverted; PCH Q8 all-reduce sits at ~1.5 GB/s shared TX+RX wire ceiling (~10.5 ms at M=16, ~250 ms at M=512)"
lineage:
  origin: "Empirical hardware measurements and bug-fix study on dual RTX 3090 with an asymmetric chipset PCIe 3.0 x4 secondary slot in mgx."
  credit:
    - mgx contributors
  source_urls:
    - https://github.com/lxe/mgx
  confidence: high
related:
  - nccl-free-allreduce-via-mapped-host-memory
  - slow-pcie-slot-second-gpu-options
  - compressed-activation-exchange-over-pcie
  - lock-free-cross-gpu-handoff-mapped-host-wait-value
  - fused-sharded-draft-head-topk
---

## What it does

When a 30B 4-bit model (~16 GB) fits on a single 24 GB GPU, an open practical question is whether running on one
PCIe 4.0 x16 GPU beats TP=2 across an asymmetric PCIe 3.0 x4 chipset (PCH) link with no P2P — and how far host-memory
all-reduce optimizations can push that x4 link. Systematic measurements on dual 230 W RTX 3090s established four clear
rules, including one 11.2× WC-read cliff and one +12 ms negative result.

## How it works

1. **TP=2 vs SingleGpu under 230 W caps:** Even though `Muse-Glimmer-1.5-30B-INT4` (15.28 GiB) fits on GPU0 alone,
   TP=2 doubles both aggregate HBM read bandwidth (`~1.5 TB/s`) and total thermal power budget (`460 W` vs `230 W`).
   Across `M = 1`, `M = 16`, and `pp = 512`, halving per-GPU weight reads and doubling compute outweighs the 104
   Q8/BF16 PCIe all-reduce hops.
2. **Split coherent `flags_buf` + Write-Combined `payload_buf`:**
   Allocate sync flags in a separate non-WC coherent mapped pinned buffer (`CU_MEMHOSTALLOC_PORTABLE | DEVICEMAP`) so
   `cuStreamWaitValue32_v2` polling never touches WC memory, while keeping `Q8_0` / `BF16` payloads in a separate
   `WRITECOMBINED` buffer (toggleable via `MGX_TP2_WC=0`). Widening `tp2_publish_q8_wc` to 256-element CTAs
   (16× `uint4` data + 1× `uint4` scales) ensures only 16 writer lanes issue `__threadfence_system()`.
3. **One-shot VRAM pull before multi-CTA reads from WC host memory (`tp2_pull_df_xq_to_vram`):**
   When splitting DFlash-2's 202K `lm_head` across GPU0 and GPU1 (freeing 336 MB GPU0 VRAM), GPU0 publishes the 16-row
   quantized input `df_xq` (~100 KB) into WC host memory.
   - **Pitfall (`38.22 ms/step`):** Letting GPU1's `328`-CTA `lm_head` kernel read `df_xq` directly from mapped WC host
     memory forces every CTA to re-fetch `df_xq` uncached over PCIe 3.0 x4 (`328 × 100 KB ≈ 33 MB` of PCIe traffic),
     inflating draft latency from `3.4 ms` to **`38.22 ms`**.
   - **Fix (`3.40 ms/step`):** Launch a single tiny copy kernel (`~30 us`) that pulls `df_xq` once from WC host memory
     into GPU1 local VRAM (`g1_xq`), then let all 328 `lm_head` CTAs read `g1_xq` from GPU1 L2/HBM.
4. **Negative result — 4-chunking TP=2 prefill all-reduce (`reverted`):**
   Splitting `M = 512` `o_proj` / `mlp_dn` + all-reduce into 4 sequential 128-token chunks to overlap compute with
   PCIe transfer **regressed** `tp2_attn_fused + tp2_mlp_fused` from `255 ms` to **`267 ms` (`+12 ms`)**. Because the
   chipset DMI link shares bidirectional TX + RX bandwidth (`~1.5 GB/s` aggregate) and `M = 512` already saturates the
   physical wire, 4× sync barriers added latency with no bandwidth gain.

## Why it fits the hardware and the model

Consumer dual-GPU desktops commonly route the secondary x16 slot through the chipset (PCIe 3.0 x4, ~1.5–1.8 GB/s
shared bidirectional) with no P2P. Measuring the physical wire ceiling (`~10.5 ms` for 104 `M = 16` Q8 syncs,
`~250 ms` for 104 `M = 512` Q8 syncs) clarifies where all-reduce micro-tuning saturates and immediately flags bugs
like multi-CTA uncached host reads.

## Results

Measured on 2× NVIDIA GeForce RTX 3090 (230 W cap, GPU0 PCIe 4.0 x16 + GPU1 PCIe 3.0 x4 PCH, `Muse-Glimmer-1.5-30B-INT4`) in `mgx`:

| Experiment | Before / Baseline | After / Comparison | Verdict |
|---|---:|---:|---|
| `SingleGpu` vs `TP=2` (`M=1` / `M=16` / `pp=512`) | `28.3 / 32.8 / 564 ms` (SingleGpu) | **`14.9 / 25.4 / 390 ms` (TP=2)** | **TP=2 wins every regime** |
| DFlash-2 split `lm_head` GPU1 reading WC host directly vs one-shot `tp2_pull_df_xq_to_vram` | `38.22 ms/step` (328 CTAs × WC read) | **`3.40 ms/step`** (`~30 us` VRAM pull) | **11.2× speedup (critical fix)** |
| `MGX_TP2_WC=1` vs `0` (`M=16` & `M=512` Q8 all-reduce) | `~10.5 ms` (`M=16`), `~250 ms` (`M=512`) | identical within noise (wire-capped) | **Keep split flags + WC for safety** |
| 4-chunk TP=2 prefill all-reduce overlap (`M=512`) | `255 ms` (single-shot) | `267 ms` (`+12 ms` regression) | **Reverted** |

## Tradeoffs and pitfalls

- **Never read mapped WC host memory inside a high-CTA-count GEMM/GEMV loop.** Mapped WC host reads bypass L2 reuse
  across CTAs and multiply PCIe traffic by `gridDim`; always pull shared small inputs into local VRAM once first.
- **Keep sync flags out of WC allocations:** Always separate coherent `flags_buf` from WC `payload_buf`.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [lxe/mgx](<https://github.com/lxe/mgx>)

## Related techniques

- [NCCL-free TP all-reduce through write-combined mapped host memory inside CUDA graphs](<./nccl-free-allreduce-via-mapped-host-memory.md>)
- [Handling a second GPU in a slow chipset PCIe slot](<./slow-pcie-slot-second-gpu-options.md>)
- [Quantized activation exchange over a slow PCIe link (Q8_0 or f16 + row scale, windowed pipelining)](<./compressed-activation-exchange-over-pcie.md>)
- [Lock-free cross-device handoff via flags in mapped write-combined host memory (cuStreamWaitValue32/WriteValue32)](<./lock-free-cross-gpu-handoff-mapped-host-wait-value.md>)
- [Fused and vocab-sharded draft-head argmax/top-k reduction](<../speculative/fused-sharded-draft-head-topk.md>)

<!-- END GENERATED REFERENCES -->
