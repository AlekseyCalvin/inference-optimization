---
id: constant-b-adaptive-two-branch-tree-recurrent-replay
name: Constant-B adaptive 2-branch speculative tree with NoPE and SMEM recurrent-state replay
category: speculative
secondary_categories:
  - linear-attention-ssm
  - attention-kernels
  - launch-fusion
summary: "When the step-0 draft top-2 logit margin falls below a model-tuned threshold, replace the low-probability tail draft d2 inside a fixed M=4 verify batch with the step-0 runner-up r0 ([anchor, d0, d1, r0]). In NoPE + hybrid recurrent architectures (Mistral 5 GDP + DSA), slot 3 needs zero RoPE adjustment, a 1-line causal mask in sparse/dense attention, an inline SMEM conv1d + L2-hot state replay in the fused GDP kernel, and a ~2 us shared-memory DSA KV compaction on Branch-B commit."
hardware:
  - Apple M5 Ultra
hardware_features:
  - Metal 4.1 unified shared-memory buffers (MTLResourceStorageModeShared)
  - threadgroup SMEM conv1d staging (gdp_fused_core_decode)
  - GPU top-2 argmax reduction (reduce_tg_argmax_conf)
model_features:
  - NoPE attention (zero positional encoding offset on branch slot)
  - Gated DeltaProduct (GDP) linear attention with ReplaySSM commit
  - DSA sparse MQA with Lightning Indexer
  - native 1-layer MTP drafter
models:
  - Mistral-5-Nano-95B-A7B
  - Mistral-5-Flash-422B-A24B
bottleneck: latency/launch
projects:
  - project: m5x
    status: default
    date: 2026-12-17
    result: "Apple M5 Ultra (80-core GPU, 512 GiB unified memory, Metal 4.1): 64/64 exact bit-for-bit parity vs serial M=1 on Nano --fast (lossless MXFP4 MoE); Nano --turbo 2K MTP 172.8 (OFF) -> 180.5 (thresh=1.5) -> 183.5 tok/s (thresh=2.2, +6.2%), Nano --fast 2K MTP 166.2 -> 173.5 tok/s (+4.4%, 1.98 -> 2.29 tok/step), Nano --turbo coding 184.1 -> 188.5 tok/s (+2.4%); Flash-422B --turbo (thresh=1.0) 2K MTP 88.7 -> 89.7 tok/s, --fast 2K 71.9 -> 75.0 tok/s (+4.3%), coding 90.4 -> 92.2 tok/s, 4K sparse 81.0 -> 84.0 tok/s (+3.7% at thresh=2.2)"
lineage:
  origin: "Adapts fixed-width in-row speculative branching (cf. zero-extra-row-in-row-branch-verify) to NoPE + hybrid linear-attention/SSM models (Mistral 5 GDP + DSA) by branching inside the fused SMEM GDP megakernel and compacting unified-memory DSA KV on Branch-B acceptance in m5x."
  credit:
    - m5x contributors
  source_urls: []
  confidence: high
related:
  - zero-extra-row-in-row-branch-verify
  - token-tree-verification
  - replay-ssm-verify-rollback
  - fused-deltanet-gdp-conv-recurrence-norm-megakernel
  - distance-decaying-asymmetric-draft-moe-safehighk
---

## What it does

In chain-only speculative decoding with `M = 4` (`[anchor, d0, d1, d2]`), whenever the drafter is split between two plausible next tokens (`d0` vs runner-up `r0`, small top-2 logit margin), rejecting `d0` wastes slots `d1` and `d2` completely and yields only `1` token. Conversely, growing the verify batch to `M = 5..8` to verify a wider tree increases MoE unique-expert DRAM traffic and can erase the acceptance gain.

Constant-`B` adaptive 2-branch verification keeps the batch size fixed at **`M = 4`** (`[anchor, d0, d1, r0]`): whenever the step-0 draft top-2 logit margin drops below a model-tuned threshold (`M5X_TREE_THRESH`: `2.2` on Nano, `1.0` on Flash), it swaps the low-survival depth-3 draft `d2` for the high-probability depth-1 runner-up `r0`. If `d0` matches, Branch A (`d0 -> d1`) verifies normally; if `d0` misses but `r0` matches, Branch B accepts `r0` plus its bonus token from slot `3` (`2` tokens instead of `1`!) with zero extra verify-batch width.

## How it works

1. **Zero-cost top-2 runner-up extraction (`reduce_tg_argmax_conf`):**
   - During step `0` of GPU-chained MTP drafting, the existing threadgroup argmax reduction tracks both `(best_val, best_idx)` and `(second_val, second_idx)` across threadgroups and writes `runner_up_tok` and `top2_margin = best_val - second_val` into spare slots `[12]` of the existing 16-element shared `draft_ids_buf` / `draft_conf_buf` (zero extra buffers or dispatches).
   - Non-chained heads (`BF16`/`Q8_0` fallback) explicitly reset slot `[12]` to `(-1, 100.0)` so stale values never trigger false branching.
2. **Activation gate (host-side, `< 1 us`):**
   - Activate `tree_b_slot = 3` only when `greedy && !used_ngram && k_eff in 2..=3 && cur_pos + 3 < max_seq && runner_up >= 0 && runner_up != d0 && top2_margin < tree_thresh`.
3. **1-line NoPE DSA attention & Lightning Indexer tree mask:**
   - Because Mistral 5 uses **NoPE** (no rotary positional embeddings), slot `3` requires zero RoPE position correction!
   - Both `dsa_attn_splitkv` (BF16 and INT8) and `dsa_idx_score_multi` (BF16 and INT8) simply skip `pos == start_pos + 1 || pos == start_pos + 2` when `m == 3 && tree_b_slot == 3`, so slot `3` attends strictly to `[0..start_pos, start_pos + 3]`.
4. **SMEM GDP megakernel branching (`gdp_fused_core_decode`):**
   - For `m == 3` with `pad0 == 3`:
     - `conv1d` reads `[h1_init, h2_init, x0_raw, x3]` (the exact depth-1 conv history after `m = 0`, skipping `x1, x2`) from SMEM/staging.
     - Recurrence reloads the L2-hot pre-step `S_state` from `all_gdp_S`, replays `m = 0` (`rk[0], rv[0], rg[0], rb[0]`), and executes `m = 3` (`x3`), producing the exact hidden state for `[anchor, r0]`.
5. **Fast Branch-B commit (`m5x_commit_and_draft_mtp` / `m5x_commit_and_seed_mtp`):**
   - If `pred0 == runner_up_tok`: accept `r0`, take `bonus = argmax_slot(3)`, and set `next_commit_branch_b = true`.
   - On commit: compact unified-memory `dsa_kv[i]` (`k_cache`, `v_cache`, `idx_k_cache`, plus INT8 scales if enabled) by copying row `cur_pos + 3 -> cur_pos + 1` via `memcpy` (~2 µs across all DSA layers); pass `pad0 = 1` to `gdp_replay_commit_ssm` (commits slots `[0, 3]`) and `gdp_replay_commit_conv` (writes `[src[2], src[3], src[6]]`); copy `last_hidden[3] -> mtp_h_cur`; and ingest `accepted_drafts = [r0]` paired with `last_hidden[0]` at `cur_pos` into `mtp_kv`!

## Why it fits the hardware and the model

Two properties make Constant-`B` branching uniquely cheap on Mistral 5 + Apple Silicon: (1) **NoPE** eliminates all RoPE position-ID plumbing for off-chain tree slots, and (2) **unified shared memory (`MTLResourceStorageModeShared`)** lets the CPU compact the single accepted KV row (`cur_pos + 3 -> cur_pos + 1`, ~1 KB/layer) in ~2 µs without launching a GPU scatter kernel or allocating paged-attention block tables. Meanwhile, keeping `M = 4` constant preserves the `M <= 12` Metal megakernel and avoids growing the MoE batch width.

## Results

Measured on Apple M5 Ultra (80-core GPU, 512 GiB unified memory, Metal 4.1) in `m5x`:

| Model & Mode | Workload | Tree OFF | Tree ON | Delta |
|---|---|---:|---:|---:|
| Mistral-5-Nano-95B (`--fast`, lossless MXFP4) | `verify` (64 tok) | 64/64 exact | **64/64 exact** | 100% bit-identical to serial M=1 |
| Mistral-5-Nano-95B (`--fast`, lossless MXFP4) | 2K bench MTP (`thresh=2.2`) | 166.2 tok/s (`1.98 tok/step`) | **173.5 tok/s (`2.29 tok/step`)** | **+4.4%** |
| Mistral-5-Nano-95B (`--turbo`, `SafeK=104`) | 2K bench MTP (`thresh=1.5 / 2.2`) | 172.8 tok/s (`1.97 tok/step`) | **180.5 / 183.5 tok/s (`2.15 tok/step`)** | **+4.5% / +6.2%** |
| Mistral-5-Nano-95B (`--turbo`, `SafeK=104`) | Coding greedy (256 tok) | 184.1 tok/s (`2.03 tok/step`) | **188.5 tok/s (`2.08 tok/step`)** | **+2.4%** |
| Mistral-5-Flash-422B (`--turbo`, `SafeK=103`) | 2K bench MTP (`thresh=1.0`) | 88.7 tok/s (`2.35 tok/step`) | **89.7 tok/s (`2.42 tok/step`)** | **+1.1%** |
| Mistral-5-Flash-422B (`--fast`, lossless MXFP4) | 2K bench MTP (`thresh=1.0`) | 71.9 tok/s (`2.19 tok/step`) | **75.0 tok/s (`2.31 tok/step`)** | **+4.3%** |
| Mistral-5-Flash-422B (`--turbo`, `SafeK=103`) | Coding greedy (256 tok, `thresh=1.0`) | 90.4 tok/s (`2.33 tok/step`) | **92.2 tok/s (`2.44 tok/step`)** | **+2.0%** |
| Mistral-5-Flash-422B (`--turbo`, `SafeK=103`) | 4K sparse DSA (`thresh=2.2`) | 81.0 tok/s (`2.15 tok/step`) | **84.0 tok/s (`2.17 tok/step`)** | **+3.7%** |

## Tradeoffs and pitfalls

- **Model-size-dependent threshold tuning:** Stronger MTP drafters with higher base acceptance (Flash-422B at `2.35 tok/step`) lose speed if `tree_thresh` is set too high (`2.2` dropped Flash 2K from `88.7` to `82.5 tok/s` by needlessly replacing a high-probability `d2` and promoting slot 3's MoE budget), whereas `thresh = 1.0` on Flash (`dim >= 4096`) and `thresh = 2.2` on Nano (`dim < 4096`) beat Tree OFF across every workload.
- **Initialize runner-up slot to invalid on non-chained heads:** If `draft_ids_buf[12]` stays zero-initialized when `can_chain_gpu == false`, `runner_up = 0, margin = 0.0` will trigger spurious Branch-B speculation on token `0`.
- **Both commit entrypoints must support `branch_b`:** Ensure both `commit_and_draft_mtp` and `commit_and_seed_mtp` (used on final tokens or burst-hot steps) perform DSA KV compaction, `pad0 = 1` ReplaySSM commit, and `last_hidden[3]` blit.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Zero-extra-row in-row branch verification with a Triton expected-gain gate](<./zero-extra-row-in-row-branch-verify.md>)
- [Token-tree verification over drafter top-k (DDTree)](<./token-tree-verification.md>)
- [ReplaySSM: read-only recurrent state during verify, replay accepted tokens](<../linear-attention-ssm/replay-ssm-verify-rollback.md>)
- [Layer-wise fused DeltaNet/GDP conv1d, decay/beta, recurrence, and gated RMSNorm megakernel](<../linear-attention-ssm/fused-deltanet-gdp-conv-recurrence-norm-megakernel.md>)
- [Distance-decaying asymmetric draft MoE routing (SafeHighK) with free anchor-expert union reuse](<../moe/distance-decaying-asymmetric-draft-moe-safehighk.md>)

<!-- END GENERATED REFERENCES -->
