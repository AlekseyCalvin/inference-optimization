---
id: wide-m32-cuda-graphed-suffix-burst-edit-ze
name: Confidence-gated wide M=32 CUDA-graphed SuffixDrafter verify under exact ZE / MZE
category: speculative
secondary_categories:
  - gemm-gemv
  - serving-system
  - sampling
summary: "Adding a dedicated M=32 Dual-GPU CUDA-graphed linear verify path (forward_linear32) for high-confidence SuffixDrafterV5 copy bursts—dispatching m==32 to a BM=32 BN=64 single-weight-read Tensor Core GEMM, enabling 4-way split-KV attention (cutting M=32 from 44.80 to 37.53 ms/step, 16.5% faster than 2x M=16), slicing fused Top-K lm_head in 2x16 chunks, overlapping 32-token DFlash-2 context commit on GPU0's side stream, and verifying via arbitrary-length exact ZE / MZE (verify_linear_ze)—achieved 791.4 tok/s (29.96 tok/step, 93.6% acceptance) on pure lossless T=1.0 code editing and 283.7-307.4 tok/s on multi-turn reasoning+edit workloads."
hardware:
  - NVIDIA GeForce RTX 3090 (sm_86)
  - Apple M5 Ultra
hardware_features:
  - Dual-GPU CUDA Graphs (M=32)
  - BM=32 BN=64 single-weight-read INT8 MMA GEMM
  - 4-way split-KV FlashAttention for M=32
  - overlapped side-stream DFlash-2 context commit
model_features:
  - 30B dense W4A8 model with DFlash-2 and SuffixDrafterV5 (Raw SAM + JSON/Diff Shadow SAM + Cursor Lock-On)
  - T=1.0 exact ZE / MZE verification
models:
  - Muse-Glimmer-1.5-30B
bottleneck: memory_bandwidth
projects:
  - project: mgx
    status: default
    date: 2026-12-19
    result: "2x NVIDIA GeForce RTX 3090 (230 W cap, Muse-Glimmer-1.5-30B-INT4, T=1.0 top_p=0.95 top_k=64): Verify M=32 44.80 -> 37.53 ms/step (after enabling 4-way split-KV, vs 44.96 ms for 2x M=16); pure code burst-edit (1,678 tok, no-think, 100% exact ZE) = 791.4 tok/s (29.96 tok/step, 93.6% acceptance); live multi-turn edit gauntlet = 283.7 tok/s (ZE) / 307.4 tok/s (MZE), 6/6 PASS."
  - project: mgx
    status: default
    date: 2026-12-19
    result: "Apple M5 Ultra (80-core GPU, Metal 4.1 NAX, Muse-Glimmer-1.5-30B-INT4, T=1.0 top_p=0.95 top_k=64): Verify M=32 = 31.87 ms/step (4-SG 32x32x32 NAX + single-pass 32x32x32 lm_head, vs 38.22 ms for 2x M=16); pure code burst-edit (1,767 tok, no-think, 100% exact ZE) = 981.3 tok/s (31.00 tok/step); live multi-turn edit gauntlet = 330.1 tok/s (8.24 tok/step, exact ZE), 6/6 PASS."
lineage:
  origin: "Extension of lossless M=16 SuffixDrafterV5 + Zero Entropy Speculation (ZE) in mgx to a dedicated M=32 single-weight-read CUDA-graphed verify path."
  credit:
    - mgx contributors
  source_urls:
    - https://github.com/lxe/mgx
  confidence: high
related:
  - zero-entropy-speculation-tree-verify
  - suffix-automaton-shadow-view-drafting
  - overlapped-side-stream-dflash-context-commit
  - lock-free-cross-gpu-handoff-mapped-host-wait-value
---

## What it does

During multi-turn code editing, refactoring, or structured tool-call copy bursts, a suffix automaton drafter with cursor lock-on (`SuffixDrafterV5`) routinely predicts 30+ consecutive tokens with >90% accuracy. Capping verification at `M = 16` (15 draft tokens) forces two full target forward passes (`2 × 22.48 = 44.96 ms`) to verify 32 tokens. Adding a **confidence-gated wide `M = 32` Dual-GPU CUDA-graphed verify path** (`37.53 ms/step`, `-16.5%` faster than `2 × M = 16`) with exact Exponential-Race (`ZE`) / Monotone (`MZE`) verification verifies **31 speculative tokens in a single pass at `T = 1.0`** with zero distributional distortion, reaching **`791.4 tok/s` (`29.96 tok/step`)** on pure lossless code edits on dual RTX 3090.

## How it works

1. **Confidence gating (`draft_wide`):**
   - Dispatches `M = 32` (`31` draft tokens) only when confidence is very high: either the O(1) cursor is already locked on (previously accepted `>= 4` tokens from the SAM) with `>= 31` continuation tokens remaining, or raw/shadow SAM finds a `>= 10`-token match with `>= 31` continuation tokens.
   - All normal generation and short matches stay on `M = 16` (`draft_high_conf` or DFlash-2 16-node tree), so non-copy tokens never pay the `M = 32` step cost.
2. **Single-weight-read `M = 32` GEMM + 4-way split-KV attention:**
   - Dispatch `m <= 16` to `BM = 16` kernels and `m == 32` to `BM = 32, BN = 64` (`gemm_fq4_i8_mma_prefill`) so every weight matrix is read **once** across all 32 tokens (`qkvg + o_proj + mlp_gu + mlp_dn` = `15.36 ms` vs `9.75 ms` at `M = 16`—`1.57×` time for `2×` tokens).
   - **Split-KV occupancy pitfall:** Returning `splits = 1` for `m > 16` launched only `16` CTAs on 82 SMs (`44.80 ms/step`). Enabling 4-way split-KV for `m == 32` (`seq_len >= 1024`) cut `M = 32` verify by **`-7.27 ms` (`44.80 → 37.53 ms/step`)**, with attention adding only `+0.31 ms` (`3.10 → 3.41 ms`) for double the tokens.
   - Slice fused Top-K `lm_head` in `2 × 16`-token chunks followed by one `topk64_stage2` over all 32 tokens, and overlap 32-token DFlash-2 context commit on GPU0's side stream inside the same `M = 32` Dual-GPU CUDA Graph.
3. **Arbitrary-length exact `ZE` / `MZE` linear verification (`verify_linear_ze`):**
   - For `ZE` (`monotone = false`): at each slot `j = 0..31`, draw `z_j = exp_race_draw(target_dist[j], seed, abs_pos + j)`. Accept while `draft[j] == z_j`; on first mismatch return `(acc_toks, z_j)`, or if all 31 match draw the bonus token from `v_out[31]`. This is mathematically identical to target sampling at `T = 1.0, top_p = 0.95, top_k = 64`.
   - For `MZE` (`monotone = true`): accept `draft[j]` whenever `draft[j] == z_j || p_target(draft[j]) >= p_target(z_j)`.

## Results

Measured on 2× NVIDIA GeForce RTX 3090 (230 W cap, `Muse-Glimmer-1.5-30B-INT4`, `T = 1.0, top_p = 0.95, top_k = 64`) in `mgx`:

| Workload | `M=16` (`22.48 ms/step`) | `M=32` (`37.53 ms/step`) | Notes |
|---|---:|---:|---|
| `Verify` cost per 32 tokens | 44.96 ms (2 steps) | **37.53 ms (1 step, -16.5%)** | `44.80 ms` before 4-way split-KV fix |
| Pure code burst-edit (`1,678 tok, no-think, exact ZE`) | — | **791.4 tok/s (`29.96 tok/step`)** | 93.6% acceptance at `T=1.0`, `2.12s` decode |
| Multi-turn edit gauntlet (`effort=low, exact ZE`) | 285.3 tok/s | **283.7–297.4 tok/s** | ~1,500 CoT tok + ~2,400 edited code tok, 6/6 PASS |
| Multi-turn edit gauntlet (`effort=low, MZE`) | 265.0 tok/s | **307.4 tok/s (`9.44 tok/step`)** | 6/6 PASS |
| **Apple M5 Ultra (Metal 4.1 NAX):** Pure burst-edit (`1,767 tok, exact ZE`) | 38.22 ms (2 steps) | **31.87 ms/step → 981.3 tok/s (`31.00 tok/step`)** | Single-pass `32x32x32` NAX `lm_head`; multi-turn edit **330.1 tok/s** (6/6 PASS) |

## Tradeoffs and pitfalls

- **Enable split-KV for `M = 32`:** Without split-KV, `16` prefill CTAs under-occupy an 82-SM GPU and erase nearly the entire `M = 32` advantage (`44.80 ms` vs `44.96 ms` for `2 × M = 16`).
- **Keep `M = 32` strictly confidence-gated:** Because `M = 32` costs `37.53 ms` vs `22.48 ms` for `M = 16`, firing `M = 32` on low-confidence drafts that reject early wastes `~15 ms`. Gating on `locked cursor` or `>= 10`-token SAM match restricts `M = 32` to high-acceptance bursts.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [lxe/mgx](<https://github.com/lxe/mgx>)

## Related techniques

- [Zero Entropy Speculation (ZE exact & MZE monotone) 16-node tree over DFlash-2 lattice](<./zero-entropy-speculation-tree-verify.md>)
- [Suffix-automaton drafting over JSON-escaped and diff shadow views](<./suffix-automaton-shadow-view-drafting.md>)
- [Overlapped side-stream DFlash-2 context commit inside the M=16 verify CUDA graph](<./overlapped-side-stream-dflash-context-commit.md>)
- [Lock-free cross-device handoff via flags in mapped write-combined host memory (cuStreamWaitValue32/WriteValue32)](<../multi-gpu/lock-free-cross-gpu-handoff-mapped-host-wait-value.md>)

<!-- END GENERATED REFERENCES -->
