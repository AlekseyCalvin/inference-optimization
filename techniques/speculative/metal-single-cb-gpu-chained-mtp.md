---
id: metal-single-cb-gpu-chained-mtp
name: Single-command-buffer fused ReplaySSM commit, MTP KV ingest, and GPU-chained drafting with online-softmax confidence on Metal
category: speculative
secondary_categories:
  - launch-fusion
  - linear-attention-ssm
  - sampling
summary: "Fuse ReplaySSM state/conv commit, MTP KV-cache ingest of accepted tokens, target-hidden slot copy, and K-step chained MTP drafting (including GPU online-softmax top-1 confidence) into one Metal commandBufferWithUnretainedReferences call, cutting 3-6 CPU/GPU sync round-trips per verify step down to 1 and lifting Mistral-5-Flash-422B --turbo to 89.8 tok/s (2K bench) / 113.8 tok/s (live API) and Nano-95B --turbo to 186.8 tok/s (316.1 tok/s peak)."
hardware:
  - Apple M5 Ultra
hardware_features:
  - Metal 4.1 MTLDispatchTypeConcurrent
  - commandBufferWithUnretainedReferences
  - MTLResidencySet buffer pinning
  - GPU online-softmax log-sum-exp reduction
model_features:
  - native 1-layer MTP head with DSA KV cache
  - Gated DeltaProduct (GDP) linear attention with ReplaySSM
  - 65K QH4 draft vocabulary shortlist
models:
  - Mistral-5-Nano-95B-A7B
  - Mistral-5-Flash-422B-A24B
bottleneck: latency/launch
projects:
  - project: m5x
    status: default
    date: 2026-12-17
    result: "Apple M5 Ultra (80-core GPU, 512 GiB unified memory, Metal 4.1): fused ReplaySSM commit + MTP ingest + 5-step chained draft runs in ~2.2 ms total on Nano-95B; combined with adaptive horizon (base 5, escalating 6-7) and monotone EMA confidence trimmer reached 162.1 tok/s (2K) / 186.8 tok/s (coding) / 316.1 tok/s peak on Nano --turbo and 89.8 tok/s (2K) / 113.8 tok/s (live API) on Flash-422B --turbo"
lineage:
  origin: "Metal 4.1 equivalent of CUDA-graphed ReplaySSM commit + device-chained MTP drafting (cf. q4x/q38x/pocket-engine), adding fused single-CB commit+ingest+K-draft encoding and on-GPU online-softmax confidence computation (`qh4_head_argmax_conf_m1` + `reduce_tg_argmax_conf`) in m5x."
  credit:
    - m5x contributors
  source_urls: []
  confidence: high
related:
  - native-mtp-chained-self-speculation
  - replay-ssm-verify-rollback
  - cost-model-per-step-draft-length
  - truncated-draft-vocabulary-head
  - cuda-graph-draft-loop
---

## What it does

In naive Metal speculative decoding, each verification cycle pays `K + 2` synchronous `[cb commit]; [cb waitUntilCompleted]` round-trips: one for target verification, one for ReplaySSM commit + MTP KV ingest, and `K` separate CPU-driven MTP draft dispatches so the host can read each drafted token and feed it into the next step. On Apple M5 Ultra, each Metal command-buffer round-trip adds ~0.25–0.45 ms of host-GPU turnaround, wasting 1.5–2.5 ms every single speculative step.

`m5x_commit_and_draft_mtp` collapses the entire post-verify pipeline — ReplaySSM GDP state/conv commit, MTP KV ingestion of all accepted draft positions, target hidden-state copy (`copy_bf16_row`), and all `K` sequential MTP draft steps (`k = 5..8`) — into **one single Metal command buffer** (`commandBufferWithUnretainedReferences`). Each draft step also computes its calibrated top-1 softmax probability directly on GPU so the host's monotone EMA expected-tok/s optimizer can trim the next verify width without reading back 65K–262K logits.

## How it works

1. **Single-CB post-verify pipeline (`m5x_commit_and_draft_mtp`):**
   - **Stage 1 (concurrent):** Launch `gdp_replay_commit_ssm` + `gdp_replay_commit_conv` for all `n_gdp` layers (`n_keep` accepted tokens) **concurrently** with `copy_bf16_row(last_hidden[n_keep-1] -> mtp_h_cur)` (and `mtp_ingest` for positions `cur_pos - 1 .. cur_pos + n_acc - 2` when `n_acc_drafts > 0`, updating `mtp_kv` with exact target hidden states).
   - **Stage 2 (GPU-chained draft loop `step = 0..k_steps-1`):**
     - `encode_mtp_layer` reads token ID directly from device buffer `mtp_chain_tok[0]` (seeded with `next_tok` before commit) and hidden state from `mtp_h_cur`, writing the next post-norm hidden state back to `mtp_h_cur` (and H32-rotated `norm_ah`).
     - `qh4_head_argmax_conf_m1` scans the 65K `QH4` draft shortlist head and tracks per-threadgroup `(best_val, best_idx, sum_exp)` via online softmax (`sum_e = sum_e * exp(old_max - new_max) + 1.0f`) in a single pass.
     - `reduce_tg_argmax_conf` reduces across threadgroups, maps `best_idx` through `shortlist_ids_gpu` to the global vocab token ID, writes `draft_ids_buf[step]` and `draft_conf_buf[step] = 1.0f / total_sum_exp`, and **overwrites `mtp_chain_tok[0]` on GPU** for `step + 1`.
2. **Host-side adaptive trimming and 4-slot longest-suffix copy fusion:**
   - After the single `[cb waitUntilCompleted]`, the host reads `k_steps` `(id, conf)` pairs (32–64 bytes total), updates a per-position calibration multiplier `ema_cal_acc[k] / ema_cal_conf[k]`, and selects `best_k` maximizing `(1 + sum_{j<=k} prod_{i<=j} p_i) / ema_fwd[k + 1]` over a monotone-clamped EMA verify-latency table.
   - If a 4-slot longest-suffix context copy drafter finds a high-confidence match (`match_len >= 6`, cursor-locked `copy_lock > 0`, or agrees with MTP on `draft[0]`), it overrides/extends up to 11 tokens cleanly.
3. **Unretained references:** Because all weights, states, and scratch buffers are pinned in `MTLResidencySet` for engine lifetime, using `[queue commandBufferWithUnretainedReferences]` avoids retaining/releasing thousands of Metal buffer references every step.

## Why it fits the hardware and the model

Metal does not expose CUDA Graphs, so minimizing command-buffer count and host-device synchronization boundaries is the primary way to eliminate launch stalls on Apple Silicon. Because ReplaySSM commits only touch `all_gdp_S`/`all_gdp_conv` while MTP ingestion and drafting only touch `mtp_kv`/`mtp_h_cur`, they execute concurrently in the same encoder, and GPU-resident token chaining keeps all 80 GPU cores fed across all `K` draft passes with zero host wakeups.

## Results

Apple M5 Ultra (80-core GPU, 512 GiB unified memory, Metal 4.1):
- **Nano-95B (`--turbo`, `QH4+QH3`, 44.0 GiB):** Fused ReplaySSM commit + MTP ingest + 5-step chained draft completes in **~2.2 ms total**; 2K bench MTP **162.1 tok/s**, coding **186.8 tok/s**, live 2-turn Pi Buckyball **163.0 tok/s median / 316.1 tok/s peak**.
- **Flash-422B (`--turbo`, `QH4+QH25`, 161.2 GiB):** 2K bench MTP **89.8 tok/s** (`+81%` vs v1's `49.6 tok/s`), live HTTP coding **113.8 tok/s**.
- **Flash-422B (`--quant-dense q8`, 227.3 GiB):** 2K bench MTP **55.2 tok/s** (`+38%` vs v1's `40.0 tok/s`), verify **62.5 tok/s** with **64/64 bit-exact parity**.

## Tradeoffs and pitfalls

- **Greedy-only GPU chaining so far:** The single-CB GPU chain currently handles `temperature == 0` (`argmax` + online-softmax confidence); `T > 0` stochastic sampling still falls back to host-side `min_p`/`top_p` rejection sampling (`K` separate draft CBs), leaving another ~10–20% speedup on the table once on-GPU `min_p`/Gumbel sampling is wired into the same CB.
- **Sunk draft cost on low-confidence chains:** Unconditionally running all `K` steps inside the CB before host trimming wastes later draft steps when `cum_conf` collapses at step 1; adding device-side early-stop gating inside `reduce_tg_argmax_conf` avoids wasted drafts on hard prose.
- **Verify exact post-norm MTP contract:** Both Mistral 5's target readout and chained MTP outputs are post-`RMSNorm`; feeding pre-norm hidden states silently drops acceptance to ~1.0 tok/step.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Native MTP-layer self-speculation chained for multiple drafts](<./native-mtp-chained-self-speculation.md>)
- [ReplaySSM: read-only recurrent state during verify, replay accepted tokens](<../linear-attention-ssm/replay-ssm-verify-rollback.md>)
- [Per-step draft/verify length from acceptance estimate and profiled cost curve](<./cost-model-per-step-draft-length.md>)
- [Calibrated truncated draft vocabulary head](<./truncated-draft-vocabulary-head.md>)
- [CUDA-graph the draft model / MTP draft loop](<./cuda-graph-draft-loop.md>)

<!-- END GENERATED REFERENCES -->
