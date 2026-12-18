---
id: verify-consensus-singleton-tail-pruning
name: Verify-consensus singleton-tail MoE expert pruning (Swift routing)
category: moe
secondary_categories:
  - speculative
summary: "During speculative verification (M=2..12), prune low-confidence tail routed experts only when they are singletons (u_cnt == 1) while unconditionally keeping any expert shared by two or more tokens in the batch (u_cnt >= 2), cutting verify MoE memory traffic without throwing away shared experts that already stream for free."
hardware:
  - "Apple M5 Ultra (80-core GPU"
  - 512 GiB unified memory
  - "Metal 4.1)"
hardware_features:
  - fused top-k + dedup + indirect dispatch kernel
  - threadgroup routing tables
model_features:
  - MoE 384 routed experts top-6 per token
  - speculative verification M=2..12
  - correlated expert routing across consecutive tokens
models:
  - DeepSeek-V4.1-Flash-1214
  - Mistral-5-Nano-95B-A7B
  - Mistral-5-Flash-422B-A24B
bottleneck: memory bandwidth
projects:
  - project: dsx-metal
    status: opt-in
    date: 2026-12-14
    result: "Apple M5 Ultra, 40L DeepSeek-V4.1-Flash-1214 with QH4+QH25: Swift 0.90 (rk>=3 singleton pruning) holds fluent prose and clean code at 87.5 tok/s M=1 and 145.6 tok/s direct coding (149.4 tok/s verify); Swift 1.05 (verify rk>=2) reaches 86.2 M=1 / 119.6 coding / 128.8 verify while staying coherent"
  - project: m5x
    status: opt-in
    date: 2026-12-17
    result: "Apple M5 Ultra (Metal 4.1), 512-expert top-10 Mistral 5: raising singleton-tail pruning threshold from k>=6 to k>=5 (50% tail of top-10, while unconditionally keeping u_cnt>=2 shared experts) with swift=0.90 lifted Nano --turbo 2K bench MTP 152.5 -> 165.6 tok/s and Flash-422B --turbo to 89.8 tok/s 2K / 113.8 tok/s live API"
lineage:
  origin: "Builds on confidence-threshold dynamic MoE top-k pruning (dropping low-score tail experts relative to top-0 score); the verify-consensus rule that restricts pruning to singleton experts (u_cnt == 1) while unconditionally retaining shared multi-token experts (u_cnt >= 2) is original to dsx-metal."
  credit:
    - dsx-metal contributors
  source_urls: []
  confidence: high
related:
  - unique-expert-dedup-token-grouping
  - reap-expert-pruning
  - dspark-builtin-block-draft-layers
  - on-gpu-hadamard-lloyd-max-load-quant
---

## What it does

In a 384-expert top-6 MoE model, speculative verification of `M = 5` tokens touches roughly 15–22 unique routed experts per layer, most of which are tail experts selected by only a single token. Naive score-threshold pruning drops low-confidence tail experts per token indiscriminately — even when another token in the verify batch already forces that expert's weights to be streamed from memory. Verify-consensus singleton-tail pruning fixes this: inside the fused routing-and-dedup kernel, it computes each expert's multi-token usage count `u_cnt` first, keeps every shared expert (`u_cnt >= 2`) unconditionally for zero extra memory bandwidth, and prunes only low-confidence singleton tail slots (`u_cnt == 1` and `rank >= min_rk` with `score < thresh * top0_score`).

## How it works

1. **Top-k selection per token (`moe_gate_select_and_dedup`):** One simdgroup per token (`M <= 12`) finds its top-6 experts `(tg_exp[m*6+k], tg_s[m*6+k])` using biased scores `sc[e] + bias[e]`, and records `tg_s0[m] = tg_s[m*6+0]`.
2. **Expert usage histogram:** Before pruning, count how many tokens in the verify block selected each expert `e` (`u_cnt[e]`).
3. **Consensus singleton-tail filter:** Select `min_rk` from `swift_thresh`:
   - `thresh < 0.78`: `min_rk = 4` (prunes at most ranks 4–5).
   - `0.78 <= thresh < 1.02` (default `--turbo` `0.90`): `min_rk = 3` (prunes at most ranks 3–5).
   - `thresh >= 1.02` (verify-only aggressive mode, e.g. `1.05`): `min_rk = 2`.
   A `(m, k)` slot is pruned if and only if `u_cnt[e] == 1` AND `k >= min_rk` AND `tg_s[m*6+k] < swift_thresh * tg_s0[m]`.
4. **Weight renormalization & active mask:** Recompute each token's routing weight denominator over only its retained slots (`w = (s / denom) * route_scale`), emit compacted `DedupExp` entries and indirect grid counts (`ind_w13`, `ind_w2`), and write a `pair_active[m*6+k]` flag (`1` or `0`) consumed by the fused `moe_reduce_hc_post_*` epilogue so pruned slots are never read or summed.
5. **Serial `M = 1` path (`moe_gate_select_topk`):** Applies the same `(min_rk, swift_thresh)` rule directly (`min_rk = 3` at `0.90`), writing `pair_exp[pid] = 0xFFFFFFFFu` so `w13` and `w2` skip pruned experts cleanly.

## Why it fits the hardware and the model

During `M = 2..12` speculative verification on memory-bandwidth-bound unified memory (Apple M5 Ultra), MoE latency is proportional to the number of **unique** experts loaded per layer, not the raw `M * topk` pair count. Dropping a slot whose expert is shared by two tokens saves zero DRAM bytes while discarding useful signal; dropping a low-confidence singleton tail expert saves an entire expert's `w1`/`w3`/`w2` weight stream (~13 MB/expert in `QH25`) with minimal impact on the output logits.

## Results

40-layer `DeepSeek-V4.1-Flash-1214` (`QH4` dense + `QH25` MoE) on Apple M5 Ultra:

| Swift threshold | `min_rk` (verify) | Coding M=1 | Direct Coding (DSpark) | Verify (pure MTP) | Quality |
|---|---:|---:|---:|---:|---|
| `0.90` (`--turbo`, default) | 3 | 87.5 tok/s (11.43 ms) | 145.6 tok/s | 149.4 tok/s | Fluent prose & clean code |
| `1.05` (aggressive verify) | 2 | 86.2 tok/s (11.60 ms) | 119.6 tok/s | 128.8 tok/s | Fluent prose & clean code (lower acceptance) |

Notice that pushing `swift_thresh` to `1.05` (`min_rk = 2`) actually reduced net DSpark throughput (`145.6 -> 119.6 tok/s`) even though individual verify steps got slightly cheaper, because pruning rank-2 experts widened the gap between the lossless-MoE DSpark drafter and the pruned target model, reducing accepted tokens per step. `0.90` (`min_rk = 3`) sat at the optimal speed/acceptance knee.

## Tradeoffs and pitfalls

- **Expected `M = 1` vs `M > 1` greedy divergence:** Because verify-consensus retains shared experts (`u_cnt >= 2`) that `M = 1` prunes, strict bit-exact greedy parity between `M = 1` and `M > 1` no longer holds when `swift_thresh > 0` (e.g., first token divergence around token 17 on a 192-token greedy prompt, while both outputs remain fluent and correct). Disable with `--swift-k 0.0` when exact batch-invariance is required.
- **Unmasked pruned slots corrupt fused reductions:** The fused `moe_reduce_hc_post_*` epilogue must check `pair_active[pid] != 0` before summing `b_moe_sorted_out[pid]`, otherwise stale values from previous steps leak into the residual.
- **Over-pruning hurts speculative acceptance:** Pruning too aggressively (`min_rk = 2`) shifts target logits away from the drafter and lowers `tok/step`, erasing the MoE bandwidth saving.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Unique-expert dedup: group tokens by expert, load each expert once](<./unique-expert-dedup-token-grouping.md>)
- [REAP-style routed-expert pruning](<./reap-expert-pruning.md>)
- [DeepSeek DSpark built-in draft layers for speculative decoding](<../speculative/dspark-builtin-block-draft-layers.md>)
- [On-GPU load-time Hadamard-32 Lloyd-Max quantization with asymmetric MoE w13/w2 precision (QH4 / QH25)](<../quant-weights/on-gpu-hadamard-lloyd-max-load-quant.md>)

<!-- END GENERATED REFERENCES -->
