---
id: distance-decaying-asymmetric-draft-moe-safehighk
name: Distance-decaying asymmetric draft MoE routing (SafeHighK) with free anchor-expert union reuse
category: moe
secondary_categories:
  - speculative
  - low-level-gpu
summary: "During speculative verification (M >= 2) of high-top-k MoE models, keep the anchor token (m = 0) at 100% exact native top-k so target logits and KV/recurrent states are never poisoned, while letting draft tokens (m >= 1) commit only a distance-decaying budget of new experts (e.g. 10/4/3/2 or 10/3/2/1) into the batch unique-expert union and reuse every expert in their own top-k that is already in the union for free."
hardware:
  - Apple M5 Ultra
hardware_features:
  - Metal 4.1 indirect unique-expert deduplication (dispatchThreadgroupsWithIndirectBuffer)
  - single-warp threadgroup router sort
model_features:
  - MoE with high top-k (512 experts, top-10 in Mistral 5)
  - speculative verification (M = 2..12)
  - hybrid linear-attention (GDP) + sparse attention (DSA) KV caches
models:
  - Mistral-5-Nano-95B-A7B
  - Mistral-5-Flash-422B-A24B
bottleneck: memory bandwidth
projects:
  - project: m5x
    status: default
    date: 2026-12-17
    result: "Apple M5 Ultra (80-core GPU, 512 GiB unified memory, Metal 4.1): replaced uniform Swift 0.90 in --turbo preset. Nano-95B --turbo (SafeHighK 104 = 10/4/3/2) 2K MTP jumped 160.4 -> 183.7 tok/s (+14.5%, verify step 11.59 -> 10.47 ms = -9.7%) with 100% exact top-10 anchor; Flash-422B --turbo (SafeHighK 103 = 10/3/2/1) reached 88.8 tok/s 2K MTP vs 79.3 tok/s uniform Swift 0.90 under the same build (+12.0%) and 86.8-92.2 tok/s coding"
lineage:
  origin: "Refines Verify-Consensus singleton-tail MoE pruning (Swift routing) in m5x by protecting anchor token m=0 at exact top-k, decaying newly-loaded expert budgets with draft depth m, and reusing all union experts at zero bandwidth cost."
  credit:
    - m5x contributors
  source_urls: []
  confidence: high
related:
  - verify-consensus-singleton-tail-pruning
  - unique-expert-dedup-token-grouping
  - metal-template-cnt-zero-spill-dedup
  - constant-b-adaptive-two-branch-tree-recurrent-replay
---

## What it does

In speculative verification of a high-top-k MoE model (such as Mistral 5 with `E = 512, topk = 10`), the verify batch of `M = 4` tokens (`[anchor, d0, d1, d2]`) activates roughly `28–36` unique experts per layer instead of `10`, multiplying MoE weight traffic by `2.8–3.6×`. Uniform verify-time pruning (such as Verify-Consensus Swift routing) trims singleton tail experts across *all* slots equally, which can perturb the anchor token `m = 0` — degrading first-token quality and potentially poisoning the committed KV/recurrent state when drafts reject.

Distance-decaying `SafeHighK` applies an **asymmetric two-phase union rule**:

1. **Anchor `m = 0` is sacred (100% exact Top-10):** Every one of the anchor's native `topk` experts is unconditionally committed to the batch's unique-expert union.
2. **Draft slots `m >= 1` commit a decaying budget + get FREE union reuse:** Slot `m` commits only its top `req(m)` new experts into the unique-expert union (where `req(m)` decays with distance from the anchor, e.g. `10 / 4 / 3 / 2` on Nano or `10 / 3 / 2 / 1` on Flash). Then, in Phase 2, **every** expert in slot `m`'s full native Top-10 that already exists in the union (loaded by `m = 0` or another draft token!) is routed to slot `m` for **zero additional weight bandwidth**.

## How it works

Inside the single-warp `moe_gate_select_topk_batch` router kernel (`M = 2..12`):

1. **Exact top-k selection for all `M` tokens:** Compute the true native Top-10 `(all_e[m, 0..9], all_s[m, 0..9])` for every token `m = 0..M-1`.
2. **Phase 2a — Asymmetric union construction (`safe_draft_k`):**
   - Decode budget mode: `1..10` = flat `SafeHighK(10/k)`; `100 + k` = distance-decaying `SafeHighK` with `drop = min(depth - 1, 2)` and `req = max(k - drop, 1)` for `m > 0`, while `m = 0` always uses `req = topk = 10`.
   - For tree-branch verification (when slot `m = 3` is a depth-1 runner-up branch `r0` rather than depth-3 `d2`), encode `200 + k` so `depth = (tree_b3 && m == 3) ? 1 : m`, giving `r0` the same depth-1 expert budget as `d0` instead of starving it.
   - Commit `(all_e[m, 0..req-1])` into `exp_slot[e]` to form the unique expert list `n_uniq`.
3. **Phase 2b — Free union reuse & weight renormalization:**
   - For every token `m = 0..M-1`, scan all `k = 0..topk-1` of its true Top-10 experts: keep every expert with `exp_slot[e] != 0xFFFFFFFF` (so `m = 0` keeps all 10, and draft tokens typically execute `6–8` of their true Top-10 experts while adding only `1–4` new experts to DRAM traffic!).
   - Renormalize kept routing weights cleanly (preserving exact `routed_scale` on `m = 0` and proportional mass on `m >= 1`) and emit the indirect unique-expert dispatch counts.

## Why it fits the hardware and the model

In unique-expert deduplicated MoE (`M = 2..12`), loading an expert's weights from LPDDR5X dominates latency; adding one extra token to an *already-loaded* expert (`CNT = 1 -> 2` inside `template<CNT>`) is essentially free because the weights are already in registers. Distant draft tokens (`m = 2, 3`) have exponentially lower survival probability (`p_0 * p_1 * p_2`), so paying full cold-expert bandwidth for their tail experts has poor expected-tokens-per-millisecond ROI, whereas keeping `m = 0` exact guarantees zero degradation on hard/uncertain tokens where drafts reject.

## Results

Measured on Apple M5 Ultra (80-core GPU, 512 GiB unified memory, Metal 4.1) in `m5x` (`--turbo`):

| Model | Routing Mode | 2K MTP Speed | Verify Step / Accept | Notes |
|---|---|---:|---|---|
| Mistral-5-Nano-95B (`QH4+QH3`) | Uniform Swift `0.90` (v3 baseline) | 160.4 tok/s | `11.59 ms/step` | Anchor `m=0` could drop singleton tail experts |
| Mistral-5-Nano-95B (`QH4+QH3`) | **`SafeHighK 104` (`10/4/3/2`)** | **183.7 tok/s (+14.5%)** | **`10.47 ms/step` (-9.7%)** | 100% exact Top-10 anchor `m=0` |
| Mistral-5-Flash-422B (`QH4+QH25`) | Uniform Swift `0.90` (same v4 build) | 79.3 tok/s | — | Uniform singleton-tail pruning |
| Mistral-5-Flash-422B (`QH4+QH25`) | **`SafeHighK 103` (`10/3/2/1`)** | **88.8–89.7 tok/s (+12.0%)** | **`2.35–2.42 tok/step`** | 100% exact Top-10 anchor `m=0`; coding **92.2 tok/s** |

## Tradeoffs and pitfalls

- **Not bit-identical to serial M=1 on accepted drafts:** Because draft slots `m >= 1` may omit low-rank experts outside the union, accepted draft hidden states have minor approximation drift relative to serial Top-10 (though anchor `m = 0` is 100% exact). Keep `safe_draft_k = 0` in lossless / `--fast` / `Q8_0` precision modes and enable it in `--turbo` or via explicit `--safe-draft-k`.
- **Tree-branch depth awareness:** When combining distance-decaying `SafeHighK` with 2-branch tree verification (e.g., slot `m = 3` holding depth-1 runner-up `r0`), remap `m = 3` to `depth = 1`; otherwise `103` (`10/3/2/1`) starves the runner-up branch to 1 new expert and degrades Branch-B acceptance.
- **Prefill and wide NAX verify (`M >= 13`):** Automatically bypass `SafeHighK` on `M >= 13` (where grouped NAX GEMM already amortizes weight reads across large token groups), keeping prefill and `M <= 128` Burst Edit 100% exact Top-10.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Verify-consensus singleton-tail MoE expert pruning (Swift routing)](<./verify-consensus-singleton-tail-pruning.md>)
- [Unique-expert dedup: group tokens by expert, load each expert once](<./unique-expert-dedup-token-grouping.md>)
- [Compile-time template<CNT> (1..6) specialization to eliminate Metal thread-local accumulator spills](<../low-level-gpu/metal-template-cnt-zero-spill-dedup.md>)
- [Constant-B adaptive 2-branch speculative tree with NoPE and SMEM recurrent-state replay](<../speculative/constant-b-adaptive-two-branch-tree-recurrent-replay.md>)

<!-- END GENERATED REFERENCES -->
