---
id: replay-ssm-verify-rollback
name: "ReplaySSM: read-only recurrent state during verify, replay accepted tokens"
category: linear-attention-ssm
secondary_categories:
  - speculative
  - kv-cache
summary: During speculative verify, keep each Gated DeltaNet layer's committed state read-only and
  record a compact per-token (k, v, g, beta) row; after acceptance, one batched launch replays only
  the accepted tokens into the state, so rejected drafts cost nothing and no per-position state
  snapshots are written.
hardware:
  - 2x RTX 3090 (sm_86), GPU0 PCIe 4.0 x16 + GPU1 PCIe 3.0 x4, no NVLink/P2P
  - RTX 5090 (sm_120a) for qfnx development
  - Apple M5 Ultra
hardware_features:
  - HBM write avoidance
  - side CUDA stream overlap (commit behind drafting)
  - single batched launch across all layers
  - shared-memory hoisting of g/beta
model_features:
  - Gated DeltaNet linear attention (30 layers x 32 heads on Qwen4-35B-A3B; 36 layers x 48 heads on
    Qwen3.8-Flash-Next; 48 heads on Qwen3.8-27B)
  - causal depthwise conv1d (history 3) before GDN
  - PLE dilated conv history (Qwen4)
  - MTP / DFlash2 chain drafts
models:
  - Qwen4-35B-A3B
  - Qwen3.8-27B
  - Twin-Turbo-709 (Qwen3.8-27B fine-tune)
  - Qwen3.8-Flash-Next
  - Mistral-5-Nano-95B-A7B
  - Mistral-5-Flash-422B-A24B
bottleneck: memory bandwidth
related:
  - snapshot-recurrent-state-rollback
  - gdn-state-half-precision-storage-fp32-math
  - ple-conv-history-rewind-by-recompute
  - compressed-window-kv-speculative-rewind
  - burst-edit-predicted-outputs
  - in-graph-verify-truncation-moe-masking
  - side-stream-graph-branches
  - native-mtp-chained-self-speculation
  - dflash-block-diffusion-drafter
  - exact-spec-batch-invariant-verify
  - token-tree-verification
projects:
  - project: q4x
    status: default
    date: 2026-12-05
    result: -468 MiB GPU0 VRAM (397 KB/layer replay records vs 16 MB/layer snapshots); -135 us/step with
      the commit hidden behind DFlash2 drafting; removes ~210 MB/step of snapshot writes; 2x RTX
      3090, M=8 verify
  - project: q38x
    status: default
    date: 2026-12-07
    result: unmeasured (port of the q4x kernels to the dense 27B, TP=1 and TP=2 geometries)
  - project: qfnx
    status: default
    date: 2026-12-08
    result: "verify T=5 + replay commit ~20-23.6 ms per step on the test machine (ENGINE_STATUS: verify
      T=5 20.17 ms); every acceptance count 0..4 leaves state byte-identical to snapshot rollback
      and to plain decode"
  - project: m5x
    status: default
    date: 2026-12-17
    result: "Apple M5 Ultra (Metal 4.1), Householder-3 Gated DeltaProduct (GDP) on Mistral-5-Nano-95B & Flash-422B: storing all_rep_k in BF16 caused subtle replay truncation drift; upgrading all_rep_k to FP32 achieved 100% bit-exact greedy parity (96/96 Nano Q8/lossless, 64/64 Flash Q8) between serial M=1 and MTP+ReplaySSM, with commit fused into 1 CB alongside MTP KV ingest and 5-step chained drafting (~2.2 ms total on Nano)"
lineage:
  origin: "ReplaySSM paper (Dao lab / NVIDIA, Oct 2026, arXiv 2610.13778) and its integrations (vLLM,
    TRT-LLM, FlashInfer; SGLang RFC #28511). The zero-snapshot verify + commit form q4x built came
    from Alssndr0's SGLang Qwen4 DGX Spark campaign and satellitedown/qwengine."
  credit:
    - Dao lab / NVIDIA (ReplaySSM)
    - Alssndr0 (qwen4-35b-a3b-spark SGLang campaign)
    - satellitedown (qwengine)
    - SGLang
    - "@jmacftw (pointed to the sparkmodelbench runner board)"
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2608.20961
    - https://arxiv.org/abs/2610.13778
    - https://dao-lab.ai/blog/2026/replayssm/
    - https://github.com/Alssndr0/qwen4-35b-a3b-spark
    - https://github.com/Enntity/sparkmodelbench
    - https://github.com/satellitedown/qwengine
    - https://github.com/sgl-project/sglang/issues/28511
---

## What it does

Speculative decoding on a hybrid linear-attention model has a rollback problem that attention layers do not have.
Verifying T draft tokens advances each GDN layer's recurrent state through all T tokens, but only the first
`n_keep` are accepted. Attention layers roll back by truncating the KV length; a recurrent state cannot be
truncated, because each token's update is folded into one matrix.

The common fix (vLLM's and SGLang's default, which the TreeWY paper calls "storeall") writes a full state snapshot
after every verified position and copies back the one for the accepted position. ReplaySSM avoids those writes. The
verify pass reads the committed state `S_base` but never writes it. For every token it records the small inputs of
that token's update (`k`, `v`, `g`, `beta`), which are a few KB, instead of the state, which is about 1 MB per
layer. After the accept decision, a commit kernel re-applies just the accepted tokens' updates to `S_base`.
Rejected tokens cost nothing, and rollback memory is O(1) in the number of draft positions.

## How it works

**Verify kernel** (q4x `gdn_recurrent_f16_replay_verify`, grid `(32 heads, 8, 1)`, 128 threads). Each warp owns 4
value rows (`dv`) of one head and loads them from the FP16 `S_base` into FP32 registers once. For t = 0..T-1 it
applies the delta update to its private register copy and writes the output `o_t`; the global `S` is never
stored. The per-token gate and beta (`g = exp(-exp(A_log) * softplus(a + dt_bias))`, `beta = sigmoid(b)`) are
computed by T threads once per CTA into shared memory (`sh_g[128]`, `sh_beta[128]`) instead of by every warp,
which removed 16x redundant `log1pf` / `__expf` / sigmoid work. Four `dv` rows per warp halve the q/k loads and
the CTA count compared with one row per warp, and give four independent FMA chains. The kernel writes a replay
row per token: on Qwen4-35B-A3B that is K (16 heads x 128) + V (32 x 128) + g (32) + beta (32) = 6,208 floats; on
Qwen3.8-Flash-Next it is 2,048 + 6,144 + 48 + 48 = 8,288 floats. q4x's kernel also takes an optional device-side
active token count (`active_t_dev`) so the adaptive verify length (VL1) can cut T inside a fixed-width CUDA graph.

**Commit kernel** (q4x `commit_gdn_ple_replay_batched`). One launch covers all GDN layers: `n_gdn * 256` CTAs
(8 per head x 32 heads per layer), each warp loading its 4 `dv` rows of `S` once, replaying the exact FP32
updates for tokens 0..n_keep-1 from the replay rows, and writing `S` once. That is 1 MB read + 1 MB write per layer
regardless of how many drafts were rejected. Trailing CTAs restore the conv history and the PLE conv history from
their small snapshots, and are launched only when `n_keep < n_verify`. q4x launches the commit on `gpu0.side`, a
side stream, so it overlaps the next DFlash2 draft and leaves the critical path.

**Conv history without snapshots** (qfnx). The decode conv kernel writes `conv_win[3 + T][10240]`: the 3 old raw
history rows followed by the T raw inputs. After keeping n tokens the new history is `conv_win[n .. n + 3]`, a
pointer offset rather than a per-token snapshot (778 KB instead of 1.97 MB). PLE conv history rewinds from its
pre-step copy; the QSA (sparse attention) main and MTP caches only reset their length, since rejected slots are
overwritten later and incomplete pooling groups are never read.

**Fallback.** All three engines keep snapshot rollback (write T-1 full states, copy one back) for tests and as a
switch: qfnx `SpecRollback::Snapshot`, q4x `rollback_gdn_ple_batched`.

The verify cost is the same as a normal T-token recurrence, because the recurrence is sequential anyway; the
commit replays at most T rank-1 updates on data that is already small. What disappears is the T-1 full-state
writes per layer during verify.

## Why it fits the hardware and the model

On the 2x3090 rig, q4x's snapshot path wrote 7 snapshots x ~1 MB x 30 layers = ~210 MB of HBM per M=8 verify step
(the kernel comment says 240 MB), and reserved 16 MB of snapshot VRAM per layer on GPU0, the card already holding
the lm_head and attention. Decode at batch 1 is memory-bound, so 210 MB of extra writes per step is real time, and
GPU0 VRAM is scarce. Replay rows are 397 KB per layer. Because the commit is tiny and independent of the next
draft, a side stream hides it entirely.

The gain grows with draft width. With wide verify (q4x and q38x BurstEdit verify up to M=128) snapshots would scale
with M, while replay rows stay a few KB per token and the commit touches the state once. The ReplaySSM paper's
own numbers (1.85-2.10x over conventional speculative decoding at B=512 on Qwen3.5-122B-A10B and Nemotron-3-Super,
as summarized in pocket-engine's survey) come from serving batches where snapshot memory binds; pocket-engine's
survey expected only the 1.0-1.2x range TreeWY measured on a chain at small dense-model scale, and so did not build
it there.

## Results

| Project | Conditions | Measured |
|---|---|---|
| q4x v0.1.4 | 2x RTX 3090, Qwen4-35B-A3B, M=8 verify, DFlash2 drafts | -468 MiB GPU0 VRAM; -135 us/step (commit overlapped); the old snapshot path wrote ~210 MB/step and its `rollback_gdn_ple_batched` took 96 us; rollback 0.08-0.11 ms before -> ~0.01 ms with ReplaySSM + MTP |
| q4x v0.1.4 (whole Wave 5, not ReplaySSM alone) | live_bench.py, same rig | prose T=0 298.7 tok/s (+37.1%), code_python 343.7 tok/s (+16.1%); step 12.2 -> 10.1-11.4 ms; 16/16 golden parity, mean KL 0.0307 |
| qfnx | the test machine (2x3090 + CPU experts), Qwen3.8-Flash-Next, MTP verify T=5 | verify + replay commit ~20-23.6 ms/step; byte-identical state vs snapshot rollback and plain decode for acceptance 0..4; speculative greedy token-identical to plain greedy over 64 tokens |
| qfnx (synthetic) | RTX 5090, 4-layer random weights | verify T=5 + replay commit 9.2 ms; recurrent 2.2 us (F16) / 2.6 us (F32) per layer; full-model state 58.2 MiB (F16) / 112.2 MiB (F32) per sequence; conv window 778 KB vs 1.97 MB of per-token conv snapshots |
| q38x | 2x RTX 3090, Qwen3.8-27B | unmeasured; enables BurstEdit M in 17..128 |

## Tradeoffs and pitfalls

- **Commit costs compute proportional to accepted tokens**, and the verify kernel recomputes from `S_base` each
  step. Both are small next to the avoided snapshot writes, but at very low acceptance on a compute-bound GPU the
  balance could differ.
- **The conv state still needs its own rollback.** q4x restores conv/PLE history from small snapshots in the
  commit's trailing CTAs; qfnx's conv window is the cleaner form. Forgetting the conv history makes the next token
  wrong while the GDN state looks right.
- **Every side cache needs a rule.** qfnx documents one per cache: GDN replay, PLE rewind, QSA length reset (safe
  because rejected slots are overwritten and partial pooling groups are not read). A new cache type added later
  needs the same audit.
- **Exactness test.** qfnx injects drafts that force every acceptance count 0..4 and compares the resulting state
  byte for byte against snapshot rollback and plain decode. That only holds with batch-invariant verify, where each
  verify row computes exactly like a single-token decode.
- **Side-stream ordering.** The overlapped commit must finish before the next verify reads `S`; q4x orders it on
  `gpu0.side` behind the draft. Any new consumer of `S` between commit launch and the next verify needs an event
  wait.
- **Chain only.** ReplaySSM as built here verifies a single chain. Trees multiply recurrent states per branch;
  TreeWY- or SpecLA-style kernels would be needed for tree verify on GDN.
- **FP32 replay keys required for Householder-3 GDP parity (`m5x`):** On Mistral 5's Householder-3 Gated DeltaProduct, storing the replay `k` vectors (`all_rep_k`) in BF16 introduced small truncation drift during replay commit relative to the FP32 in-register verify recurrence. Promoting `all_rep_k` to FP32 (`sizeof(float)`) restored 100% bit-exact serial-vs-MTP greedy parity (`96/96` on Nano, `64/64` on Flash `Q8_0`).

<!-- BEGIN GENERATED REFERENCES -->

## References

- [TreeWY: Speculative Verification for Gated DeltaNet Hybrids](<https://arxiv.org/abs/2608.20961>)
- [ReplaySSM: Cache SSM Inputs, Not State](<https://arxiv.org/abs/2610.13778>)
- [ReplaySSM: Cache SSM Inputs, Not State | Dao AI Lab](<https://dao-lab.ai/blog/2026/replayssm/>)
- [Alssndr0/qwen4-35b-a3b-spark-sglang](<https://github.com/Alssndr0/qwen4-35b-a3b-spark>)
- [Enntity/sparkmodelbench](<https://github.com/Enntity/sparkmodelbench>)
- [satellitedown/qwengine](<https://github.com/satellitedown/qwengine>)
- [\[RFC\] Porting ReplaySSM to SGLang: faster decode and speculative decoding for hybrid (GDN/KDA) models](<https://github.com/sgl-project/sglang/issues/28511>)

## Related techniques

- [Snapshot-based recurrent/conv state rollback after rejected drafts](<./snapshot-recurrent-state-rollback.md>)
- [Half-precision (FP16/BF16) Gated DeltaNet recurrent state with FP32 math](<./gdn-state-half-precision-storage-fp32-math.md>)
- [PLE conv history rewind by recompute for speculative rollback](<../speculative/ple-conv-history-rewind-by-recompute.md>)
- [In-place rewind of windowed/compressed attention state after verify](<../kv-cache/compressed-window-kv-speculative-rewind.md>)
- [BurstEdit: predicted-output burst drafting for edits](<../speculative/burst-edit-predicted-outputs.md>)
- [Adaptive verify truncation inside a fixed-width CUDA graph via MoE routing masking](<../speculative/in-graph-verify-truncation-moe-masking.md>)
- [Side-stream graph branches for independent decode work](<../launch-fusion/side-stream-graph-branches.md>)
- [Native MTP-layer self-speculation chained for multiple drafts](<../speculative/native-mtp-chained-self-speculation.md>)
- [DFlash/DFlash2 block-diffusion drafter](<../speculative/dflash-block-diffusion-drafter.md>)
- [Exact-speculation mode: verify rows bit-identical to T=1 decode](<../speculative/exact-spec-batch-invariant-verify.md>)
- [Token-tree verification over drafter top-k (DDTree)](<../speculative/token-tree-verification.md>)

<!-- END GENERATED REFERENCES -->
