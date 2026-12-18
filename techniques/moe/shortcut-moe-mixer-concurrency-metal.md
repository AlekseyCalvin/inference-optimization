---
id: shortcut-moe-mixer-concurrency-metal
name: Shortcut Latent MoE and mixer concurrency inside MTLDispatchTypeConcurrent
category: moe
secondary_categories:
  - launch-fusion
  - low-level-gpu
  - linear-attention-ssm
summary: "In architectures where routed MoE consumes pre-mixer residual state (Mistral 5 shortcut_moe_pos1), the entire routed MoE branch has zero data dependency on the Gated DeltaProduct (GDP) or sparse MQA (DSA) mixer. Interleaving routed MoE stages behind the mixer's existing barriers in a Metal concurrent compute encoder removes 100-175 full-GPU barriers per forward pass and overlaps register-bound GDP recurrence and split-KV attention with DRAM-bound MoE weight streaming."
hardware:
  - Apple M5 Ultra
hardware_features:
  - Metal 4.1 MTLDispatchTypeConcurrent compute encoder
  - MTLBarrierScopeBuffers memory barriers
  - indirect dispatch (dispatchThreadgroupsWithIndirectBuffer)
model_features:
  - Shortcut Latent MoE (routed branch reads pre-mixer norm, shared expert reads post-mixer norm)
  - Gated DeltaProduct (GDP) linear attention mixer
  - DSA sparse MQA mixer with Lightning Indexer
  - 512 routed experts top-10
models:
  - Mistral-5-Nano-95B-A7B
  - Mistral-5-Flash-422B-A24B
bottleneck: latency/launch
projects:
  - project: m5x
    status: default
    date: 2026-12-17
    result: "Apple M5 Ultra (80-core GPU, 512 GiB unified memory, Metal 4.1): A/B with M5X_NO_OVERLAP=1 on Mistral-5-Nano-95B Q8_0: M=1 105.1 -> 112.0 tok/s (+6.6%), MTP verify 148.1 -> 162.9 tok/s (+10.0%); Nano --turbo M=1 127.8 -> 135.6 tok/s (-0.46 ms/tok); Flash-422B --turbo M=1 51.0 -> 52.2 tok/s and 2K MTP 80.0 -> 81.5 tok/s; 100% bit-exact parity preserved"
lineage:
  origin: "Exploits Mistral 5's shortcut_moe_pos1 pre-mixer routing dependency on Apple Silicon Metal MTLDispatchTypeConcurrent encoders; developed and A/B-verified in m5x."
  credit:
    - m5x contributors
  source_urls: []
  confidence: high
related:
  - unique-expert-dedup-token-grouping
  - verify-consensus-singleton-tail-pruning
  - metal-template-cnt-zero-spill-dedup
  - metal-single-cb-gpu-chained-mtp
---

## What it does

In a standard sequential transformer block, the FFN/MoE cannot start until the mixer (attention or linear recurrence) finishes writing its residual update and the post-mixer norm runs. In Mistral 5 (`shortcut_moe_pos1`), however, the routed Latent MoE branch (`gate_w`, `down_proj`, router top-k/dedup, routed `w1`, routed `w2`, `routed_expert_norm`, and `up_proj`) reads a **pre-mixer** normalized residual (`shortcut_moe_pre_norm`), while only the shared expert reads the post-mixer `ffn_norm`.

Because the routed MoE scratch buffers (`moe_*`, `ffn_out`) are completely disjoint from the mixer scratch buffers (`gdp_*`, `dsa_*`, `idx_*`, `mixer_out`), `m5x` interleaves all routed MoE stages directly into the mixer's existing barrier slots inside a single `MTLDispatchTypeConcurrent` compute encoder for decode and speculative verify (`M <= 12`). This hides latency-bound mixer stages (causal conv1d, decay/beta, register-resident GDP recurrence, Mamba2 `o_norm`, DSA KV write, and Split-KV merge) behind DRAM-bound MoE weight streaming and cuts 3–4 full-GPU barriers per Shortcut MoE block (100–175 fewer barriers per forward pass across 32–36 MoE blocks).

## How it works

Before entering block `bi`, the previous block's fused `wide_write_read_norm` has already populated both `norm_a`/`norm_ah` (mixer input) and `norm_b`/`norm_bh` (`shortcut_moe_pre_norm`). Inside block `bi` for `M <= 12`:

1. **GDP + Shortcut MoE schedule (9 barriers total vs 12–13 serial):**
   - **Slot 1:** `gdp_wqkv_gate` + `gdp_w_decay_beta` **||** `moe.gate_w` + `moe.down_proj` → Barrier 1
   - **Slot 2:** `gdp_conv1d_silu_decode` + `gdp_decay_beta` **||** `hadamard32(z_in)` + `moe_gate_select` (`M=1` or `M=2..12` dedup) → Barrier 2
   - **Slot 3:** `gdp_recurrence` (register/SRAM-bound, `H*4` TGs) **||** routed MoE `w1` (DRAM-bound) → Barrier 3
   - **Slot 4:** `gdp_o_norm_mamba2` (3–5 TGs) **||** `hadamard32(moe_H)` (for `QH3`/`QH25`) or routed `w2` (for `MXFP4`) → Barrier 4
   - **Slot 5:** `gdp_wo` **||** routed `w2` (`QH3`/`QH25`) or `routed_norm` (`MXFP4`) → Barrier 5
   - **Slot 6:** `wide_write_read_norm` (write `mixer_out`, read `ffn_norm` → `norm_a/ah`) **||** `routed_norm` (`QH3`/`QH25`) or `moe.up_proj` (`MXFP4`) → Barrier 6
   - **Slot 7:** `shared_w1` **||** `moe.up_proj` (when `QH3`/`QH25`) → Barrier 7
   - **Slots 8–9:** `clamped_relu2(shared)` → Barrier 8 → `shared_w2` → Barrier 9
2. **DSA + Shortcut MoE schedule:**
   - First eliminate 3 internal DSA barriers by moving `idx_wk_w` and `layernorm(idx_q_norm)` into Slot 1 alongside `dsa_wqkv` (all three read `norm_a`), and launching `dsa_kv_write` + `idx_k_norm_write` + `idx_wq_b` concurrently in Slot 2.
   - Interleave `moe_stage_prep` (Slot 1), `moe_stage_route` (Slot 2), `moe_stage_w1` (Slot 3 with `dsa_attn_splitkv`), `h32_mid`/`w2` (Slot 4 with `dsa_attn_splitkv_merge`), and `w2`/`norm` (Slot 5 with `dsa_wo`), followed by Slots 6–9 identically to GDP.
3. **Non-overlapped prefill (`M >= 13`):** Prefill already saturates all 80 cores with Metal 4.1 NAX GEMMs and uses `encode_moe` after the mixer, still overlapping `gate_w` + `down_proj` + `shared_w1` and `shared_w2` + routed `w1` inside `encode_moe`.

## Why it fits the hardware and the model

On Apple M5 Ultra's 80-core GPU, small-grid mixer kernels (`gdp_conv1d`, `gdp_decay_beta`, `gdp_o_norm_mamba2`, `dsa_kv_write`, `dsa_attn_splitkv_merge`) underfill the machine and stall every core at each `MTLBarrierScopeBuffers` drain. Meanwhile `gdp_recurrence` sits mostly in FP32 registers and SRAM (`24*4 = 96` TGs on Nano, `40*4 = 160` TGs on Flash), while routed MoE `w1`/`w2` streams cold weights from LPDDR5X. Co-scheduling orthogonal register-bound and memory-bound dispatches inside the same barrier intervals recovers otherwise lost GPU cycles without changing arithmetic order or introducing any synchronization risk.

## Results

Controlled `M5X_NO_OVERLAP=1` vs default overlapped A/B tests on Apple M5 Ultra (80-core GPU, 512 GiB unified memory, Metal 4.1):

| Model & Mode | Workload | Overlap OFF | Overlap ON | Delta |
|---|---|---:|---:|---:|
| Mistral-5-Nano-95B (`Q8_0 + MXFP4`) | `verify` M=1 (96 tok) | 105.1 tok/s | **112.0 tok/s** | **+6.6%** |
| Mistral-5-Nano-95B (`Q8_0 + MXFP4`) | `verify` MTP (96 tok) | 148.1 tok/s | **162.9 tok/s** | **+10.0%** |
| Mistral-5-Nano-95B (`--turbo`, `QH4+QH3`) | 2K bench M=1 (256 tok) | 127.8 tok/s (7.83 ms) | **135.6 tok/s (7.37 ms)** | **+6.1% (-0.46 ms/tok)** |
| Mistral-5-Flash-422B (`--turbo`, `QH4+QH25`) | 2K bench M=1 (256 tok) | 51.0 tok/s (19.59 ms) | **52.2 tok/s (19.14 ms)** | **+2.4% (-0.45 ms/tok)** |
| Mistral-5-Flash-422B (`--turbo`, `QH4+QH25`) | 2K bench MTP (256 tok) | 80.0 tok/s | **81.5 tok/s** | **+1.9%** |

Across all modes, output logits remain mathematically identical (`0.000` change in Gate 1 batch invariance `max_diff`).

## Tradeoffs and pitfalls

- **Shared expert must remain post-mixer:** Only the routed MoE path uses `shortcut_moe_pre_norm`; launching `shared_w1` before `wide_write_read_norm` produces wrong outputs because the shared expert reads post-mixer `ffn_norm`.
- **Verify buffer disjointness strictly:** `norm_b`/`norm_bh` must never be overwritten by the mixer or by the mid-block `wide_write_read_norm` call, and `moe_*` buffers must not alias `dense_mid` or `mixer_out`.
- **Profiling interaction:** Disable overlap automatically when per-stage `flush_and_time` profiling is enabled so stage timings remain cleanly attributable, and keep an env toggle (`M5X_NO_OVERLAP=1`) for exact A/B validation across new `M` widths.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Unique-expert dedup: group tokens by expert, load each expert once](<./unique-expert-dedup-token-grouping.md>)
- [Verify-consensus singleton-tail MoE expert pruning (Swift routing)](<./verify-consensus-singleton-tail-pruning.md>)
- [Compile-time template<CNT> (1..6) specialization to eliminate Metal thread-local accumulator spills](<../low-level-gpu/metal-template-cnt-zero-spill-dedup.md>)
- [Single-command-buffer fused ReplaySSM commit, MTP KV ingest, and GPU-chained drafting with online-softmax confidence on Metal](<../speculative/metal-single-cb-gpu-chained-mtp.md>)

<!-- END GENERATED REFERENCES -->
