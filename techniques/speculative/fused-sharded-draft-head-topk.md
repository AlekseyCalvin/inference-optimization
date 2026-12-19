---
id: fused-sharded-draft-head-topk
name: Fused and vocab-sharded draft-head argmax/top-k reduction
category: speculative
secondary_categories:
  - launch-fusion
  - sampling
  - multi-gpu
summary: Reduce draft logits to (value, id) pairs inside the draft-head GEMV or per vocabulary shard
  (per-CTA argmax for greedy, warp-bitonic top-16 for a candidate selector, LL-word cross-GPU argmax
  for a split head) so full draft logits are never written, rescanned or gathered; q4x shipped the
  fused 40K-row top-16 head, Volta split its draft head across 8 GPUs for 20.41 -> 18.89 ms per
  pass, and a 3-rank top-k split on MI50 saved 0.86 ms of a 7.13 ms draft round but lost 14.1%
  acceptance, because each rank's GEMV rounds differently.
hardware:
  - RTX 3090 (sm_86)
  - 2x RTX 3090 (no P2P)
  - 8x V100-SXM2-32GB (DGX-1 hybrid cube-mesh NVLink2)
  - 8x H200 (SGLang reference)
  - 3x AMD Instinct MI50 (gfx906, wave64, 32 GB VRAM)
hardware_features:
  - warp shuffles and in-register bitonic sort
  - INT8 mma.sync in the head GEMV
  - NVLink LL (low-latency flag+data) words
  - cross-device stream wait on a pinned-row copy path
model_features:
  - draft head over a truncated 40K vocabulary (DFlash2 on Qwen4-35B-A3B)
  - DSpark rank-256 Markov draft head over 129
  - 280 ids
  - large vocabulary
  - draft head as one Q6_K matvec over a 154,880-row vocabulary
  - 5-layer drafter body of about 60 small GEMVs
models:
  - Qwen4-35B-A3B
  - DeepSeek-V4.1-Flash-1017
  - Muse Spark Open 816B-A42B NVFP4 (planned)
  - GLM5-family (variant not recorded)
  - Muse-Glimmer-1.5-30B
bottleneck: latency/launch
related:
  - vocab-sharded-sampling-across-gpus
  - truncated-draft-vocabulary-head
  - dflash-candidate-selector-markov-walk
  - dflash-block-diffusion-drafter
  - screened-lm-head-exact-argmax
  - in-graph-verify-truncation-moe-masking
  - dspark-builtin-block-draft-layers
  - nsys-graph-node-hotspot-ranking
  - deterministic-fixed-order-reductions
  - two-bit-q2-lm-head-screen-rescore
  - asymmetric-pch-pcie-tp2-wire-ceiling-findings
projects:
  - project: q4x
    status: default
    date: 2026-12-05
    result: "2x RTX 3090, Qwen4-35B-A3B + DFlash2: removes a 1.15 MB draft-logit write/read and a
      32-barrier sampler scan per draft step; part of Wave 5 (live prose T=0 217.8 -> 298.7 tok/s)
      but not isolated; a Wave 4 persistent-CTA version was dropped at +43 us"
  - project: volta
    status: opt-in
    date: 2026-10-23
    result: "8x V100, DeepSeek-V4.1-Flash, head-parallel, 1 session, 4 drafts on code: 20.41 -> 18.89 ms
      per pass (264.7 tok/s); 4 sessions with drafts 33.7 -> 31.7 ms; drafts identical to the
      whole-vocab chain (VOLTA_DRAFT_VERIFY: 40 of 40 steps)"
  - project: mgx
    status: default
    date: 2026-12-19
    result: "2x NVIDIA GeForce RTX 3090 (Muse-Glimmer-1.5-30B, 202,048 vocab): 2-stage cp.async BN=64 fused Top-4/CTA exact FQ4 lm_head cut target M=16 head + topk_sync from 1.00 -> 0.676 ms (0.601 + 0.075 ms, zero 6.5 MB logit buffer, 0.0003 logit diff); 2-GPU split DFlash-2 lm_head freed 336 MB GPU0 VRAM (2.15 -> 1.80 GB) and achieved 3.40 ms/step after adding a one-shot GPU1 VRAM pull"
  - project: muse-serving
    status: planned
    date: 2026-11-17
    result: upstream +0.4-4.6% on ShareGPT, but only for sampled top-k verification; the greedy judge
      never runs it
  - project: other:project-maya
    status: rejected
    date: unknown
    result: "3x MI50, GLM5-family, 5-layer drafter, 154,880-row Q6_K head split 3 ways: draft 7.127 ->
      6.264 ms per round (-12.1%), acceptance 1.410 -> 1.211 tokens per round (-14.1%), 50.11 ->
      52.16 ms/token (+4.1%); requests 2 and 3 HTTP 400 \"170 kernel launch(es) failed\", 2 of 2
      windows"
lineage:
  origin: "q4x's fused top-16 head followed sfumato-ai/seppia (PR #22: fused gemv_topk with
    warp-bitonic top-16 and an adaptive DFlash2 shortlist), a bare-metal sm_86 Qwen4 engine pointed
    out by @FraZuppichini. Volta's vocabulary-split draft head with LL-word argmax is original to
    the Volta project (DESIGN.md and the tested revision). The sharded sparse verify is SGLang PR
    #50244 continuing #46080. The three-rank top-k variant is original to the project's Maya engine;
    it was built to test a byte-proportional head budget and rejected on measurement."
  credit:
    - sfumato-ai (seppia)
    - "@FraZuppichini"
    - project contributors (Volta Main session)
    - "SGLang contributors (PRs #50244, #46080, #50084, #50032, #50718)"
    - "Pareton (proxy judge notes, PRs #219-#224)"
    - Bman0815 (@Bman0815, Project Maya MI50 measurements)
    - DeepSeek V4.1 Flash (1017), entry drafting from measured data
  confidence: high
  source_urls:
    - https://github.com/sfumato-ai/seppia
    - https://github.com/sfumato-ai/seppia/pull/17
    - https://github.com/sgl-project/sglang/pull/50032
    - https://github.com/sgl-project/sglang/pull/50084
    - https://github.com/sgl-project/sglang/pull/50244
    - https://github.com/sgl-project/sglang/pull/50718
    - https://x.com/FraZuppichini/status/2128867971699261661
    - https://github.com/mw00/project-maya
---

> Drafted by an AI agent (DeepSeek V4.1 Flash, build 1017) from measured results; every number
> is traceable to the source data, and a human reviewed the text before submission.

## What it does

Each draft step ends with a head GEMV over the draft vocabulary, then a reduction: argmax for greedy drafting, top-k
for a candidate selector, or a sample. Done naively, the GEMV writes a full logit row per draft position, and a
second kernel re-reads it to reduce. For q4x's DFlash2 drafter (8 positions x 40K rows) that is a 1.15 MB write plus
read and a sampler scan with 32 block barriers, every draft step. With the head split across GPUs, the naive form
also gathers every shard's logits before reducing.

The technique pushes the reduction into the producer. Each CTA of the head GEMV reduces its slice of vocabulary rows
to a local argmax or top-16 in registers, a tiny merge kernel combines the per-CTA candidates, and across GPUs only
(value, id) pairs travel.

## How it works

**q4x greedy: `gemv_q8r_subset_mma_argmax_t8` (v0.1.1).** The Q8 draft-head GEMV over the 40K draft-vocabulary
subset uses INT8 `mma.sync` for the 8 draft rows (t8). Each CTA ends with a warp-shuffle argmax over its rows per
draft position and writes one (value, id) pair; a merge picks the global winner.

**q4x candidates: `gemv_q8r_mma_topk16_t8` + `df2_topk_merge` (v0.1.4).** The DFlash2 candidate selector needs each
position's top-16 (see [dflash-candidate-selector-markov-walk](<./dflash-candidate-selector-markov-walk.md>)). Each CTA keeps a local top-16 per position with a
warp-level bitonic sort in registers, writes 16 pairs, and `df2_topk_merge` reduces all CTAs' lists to the
per-position top-16 the selector reads. A Wave 4 first try made the whole thing one persistent-CTA kernel; nsys
showed it 43 us slower than the subset GEMV followed by `sampler_topk_p1`, and it was dropped. The shipped version is
non-persistent: an ordinary grid plus a separate small merge.

**Volta split head: `vmarkov_part` + `vx_llargmax` ([revision omitted]).** In head-parallel mode the DSpark drafter's output
head and its rank-256 Markov head (129,280 ids) are split by vocabulary across the 8 V100s. Per Markov position:

1. Each GPU's `vmarkov_part` computes its slice's best (logit + bias, id) pair.
2. `vx_llargmax` (one block of 256 threads) exchanges the 8 pairs over the cube mesh in LL words, the same
   protocol as Volta's `vx_llreduce`: each 32-bit payload word travels as a `uint2` of (payload, step sequence
   number), so the receiver spins until the sequence field matches and needs no separate flag or fence; a parity
   bit double-buffers consecutive steps. Each GPU writes its words to the three other GPUs of its quad and to its
   twin in the other quad (`me ^ 4`), then forwards the twin's words to its own quad, which covers all 8 GPUs in two
   NVLink hops. Every GPU then picks the best pair in GPU order with ties going to the lower id, and writes `prev`
   and `out`.
3. Every GPU embeds the winner as the next position's input, so the Markov chain advances without a gather or a host
   step.

The draft's MoE also receives its real token count, so the shared-expert slice takes the 1-token kernel.
`VOLTA_DRAFT_CHECK` prints every GPU's drafts for comparison, `VOLTA_DRAFT_VERIFY` runs the whole-vocabulary chain
next to the split one and compares prev / out, and `VOLTA_DRAFT_SPLIT=0` turns the split off (it is on by default
in head-parallel mode).

**SGLang sharded sparse verify (PR [#50244](<https://github.com/sgl-project/sglang/pull/50244>), continuing #46080).** For sampled top-k verification with a vocabulary-
sharded lm_head, each shard computes its top-k and the ranks all-gather about 1 KB of (value, id) pairs per row
instead of 101 KB of logits, followed by a Triton merge with softcap, chain accept and resample
(`SGLANG_OPT_DFLASH_SPARSE_VERIFY`).

**Three-rank split with a top-k selector (maya, MI50).** A 45-layer GLM5-family model under 3-way tensor
parallelism (20/22/22 attention heads) drafts with a 5-layer body and uses the target model's output weight as the
head: 520.4 MB of Q6_K over a 154,880-row vocabulary. The body (655.7 MB) stays on rank 0; the head is split by
vocabulary. Rank 0 owns rows [0, 51456), rank 1 [51456, 103168), rank 2 [103168, 154880), which is 21, 21 and 22 of
the 64 vocabulary slices. Each rank keeps its own top-16 per position and makes its ids absolute by adding the
shard's row offset, so the existing 64-slice merge kernel runs unchanged and the body still sees one candidate list.

The slicing was checked on the host before timing: the three blocks cover [0, 154880) with no gap or overlap,
including two unaligned boundaries (256 and 2,420 rows), and the merged top-16 matched the whole-head result in value
and index, ties included, over 200 runs with zero differences. The split arithmetic is therefore exact. What changes
is inside each rank's GEMV: the same matvec runs with a different row count and output width, so it divides the K
dimension differently and rounds differently. The drafts are not bit-identical to the whole-head drafts, and
acceptance falls. The engine's EXL3 path already guards this case by splitting only when the matvec uses a single K
split on all three shapes; this implementation did not carry the guard.

## Why it fits the hardware and the model

The draft head is a skinny GEMV whose output is small compared with the weights it reads, so the reduction can live
in the GEMV epilogue for free; the separate write-plus-scan costs a launch, a full row of HBM traffic and barriers,
which at a ~10 ms step matter. Warp-bitonic top-16 fits in registers because k = 16 is a warp-friendly size. Across
GPUs, argmax is associative with a deterministic tie rule, so shards can reduce locally and agree on the same winner
with 8 pairs of traffic, and the V100 NVLink LL path makes that one tiny exchange per position.

It pays less when the reduction is a full-vocabulary sample at temperature > 0 with top-p, which needs the whole
distribution (Gumbel-max sampling can recover a per-shard argmax form; see [vocab-sharded-sampling-across-gpus](<../multi-gpu/vocab-sharded-sampling-across-gpus.md>)).

## Results

| project | conditions | result |
|---|---|---|
| q4x | 2x RTX 3090, Qwen4-35B-A3B, Wave 4 persistent fused top-16 | +43 us vs subset GEMV + sampler_topk_p1 (nsys): dropped |
| q4x | v0.1.4 non-persistent fused top-16 (shipped) | not isolated; Wave 5 as a whole: live prose T=0 217.8 -> 298.7 tok/s (+37.1%) |
| Volta | 8x V100, DeepSeek-V4.1-Flash, head-parallel, 1 session, 4 drafts, code | 20.41 -> 18.89 ms per pass (264.7 tok/s); drafts match whole-vocab chain on 40 of 40 steps |
| Volta | 4 sessions with drafts | 33.7 -> 31.7 ms per pass |
| SGLang [#50244](<https://github.com/sgl-project/sglang/pull/50244>) (external) | sampled top-k only | +0.4-4.6% ShareGPT; does not run under greedy |
| maya | 3x MI50, GLM5-family, 5-layer drafter, Q6_K head split 3 ways, spec 8 / p 0.75, 200 tokens, T=0 | draft 7.127 -> 6.264 ms per round (-12.1%); acceptance 1.410 -> 1.211 tokens per round (-14.1%); 50.11 -> 52.16 ms/token (+4.1%); requests 2 and 3 HTTP 400 "170 kernel launch(es) failed", 2 of 2 windows |

The Maya window ran one binary with the split off and on, changing only the flag that selects the split head. The
split path's first request completed 90 draft rounds; its second and third requests failed at the request transition,
and the whole-head arm on the same binary served all three cleanly. A second window with different binaries repeated
the direction (draft 7.14 -> 6.32 ms) with the window 0.9 ms larger and the same 91.9 ms round total.

The premise under test was a 6.9 ms head inside a 12.5 ms draft round, which would have made the head the dominant
cost. The head is 0.86 ms, 12.1% of a 7.13 ms round, and the body is 6.26 ms of it, spent in about 60 small
latency-bound GEMVs. The head is 44.2% of the drafter-plus-head bytes (520.4 MB of head weights against 655.7 MB of FFN weights) and 12.1% of the time;
splitting it leaves the other two ranks idle during the body and shortens only the part that was already small.

Other small upstream DFlash levers the Muse team noted with it, each a few percent and unmeasured on Muse/H200:
[#50084](<https://github.com/sgl-project/sglang/pull/50084>) writes the DFlash draft-context K/V for all draft layers in one Triton launch (`batched_store_cache.py`);
[#50032](<https://github.com/sgl-project/sglang/pull/50032>) trims per-step host work (snapshot via `__dict__`, frozen env-var reads, fewer launches for
`num_token_non_padded`), measured at batch 1 on GB300; [#50718](<https://github.com/sgl-project/sglang/pull/50718>) uses one Marlin alignment launch for batches 9-32,
gated to 128 experts.

## Tradeoffs and pitfalls

- **Persistent fusion can lose.** One persistent kernel doing GEMV and top-16 was slower than two simple kernels;
  measure with nsys before assuming fusion wins (see [nsys-graph-node-hotspot-ranking](<../methodology/nsys-graph-node-hotspot-ranking.md>)).
- **Deterministic ties across shards.** Volta breaks ties in GPU order toward the lower id so every GPU picks the same
  winner and the split drafts equal the whole-vocab drafts; check with a mode like `VOLTA_DRAFT_CHECK`.
- **Greedy judges skip sampled paths.** SGLang's sparse verify only applies to sampled top-k; under a greedy-only
  benchmark it is dead code.
- **Contest rules.** In the Pareton (Bittensor SN10) proxy judge the Muse team studied (Pareton-ai PRs #219-#224),
  the judge samples greedily and a round-1 winner was disqualified for setting `cuda_graph_bs_decode` in code; check what tuning a judge allows before shipping
  scheduler-level levers.
- **The split must preserve the reduction, not only the row range.** The Maya slice boundaries were exact (200 host
  runs, zero differences, two unaligned boundaries included), yet acceptance fell 14.1%, because each rank's matvec
  over a different row count and output width sums K in a different order and rounds differently. Gate the split on
  the same condition the engine's EXL3 path uses (a single K split on every shape), or compare drafts bit-for-bit
  with the whole head before timing anything.
- **Bytes do not price the head.** 44.2% of the drafter-plus-head bytes bought 12.1% of the draft round. The head is
  one large Q6_K matvec; the body is about 60 small latency-bound GEMVs. Build the budget from kernel time, not from
  a byte inventory.
- **A cross-device copy path can poison the next request.** With the split on, the first request completed 90 rounds
  and the second returned HTTP 400 "170 kernel launch(es) failed", in 2 of 2 windows; the whole-head arm on the same
  binary served all three requests. The cause was not localized; the suspicion is a sticky device error from a
  pinned-row copy followed by a cross-device stream wait, surfacing at the next prefill. Reproduce any split-head
  patch over at least three consecutive requests and keep the copy-back on the destination device's queue.
- **Report ms/token and acceptance next to draft ms.** 0.86 ms per round is 12.1% of the draft, but 14.1% fewer
  accepted tokens turned it into 50.11 -> 52.16 ms/token, a 4.1% loss. A draft-round win that lowers acceptance is
  not a token-level win.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [sfumato-ai/seppia](<https://github.com/sfumato-ai/seppia>)
- [Tensor-Core GDN WY, INT8 IQ4_XS/Q4_K MoE WGEMM, and FP8 dense GGUF prefill](<https://github.com/sfumato-ai/seppia/pull/17>)
- [\[Perf\] scheduler: Cut per-step host work in the batch-1 speculative decode loop](<https://github.com/sgl-project/sglang/pull/50032>)
- [\[Perf\] \[NVIDIA\] dflash: Batch native context KV writes across draft layers](<https://github.com/sgl-project/sglang/pull/50084>)
- [\[Perf\] DFLASH: Verify top-k sampled batches on the all-gathered top-k support (opt-in)](<https://github.com/sgl-project/sglang/pull/50244>)
- [\[Perf\] \[NVIDIA\] moe: Reduce Marlin alignment launches for medium decode batches](<https://github.com/sgl-project/sglang/pull/50718>)
- [Post by @FraZuppichini](<https://x.com/FraZuppichini/status/2128867971699261661>)
- [mw00/project-maya](<https://github.com/mw00/project-maya>)

## Related techniques

- [Sampling over a vocab-split lm_head across GPUs (local reduce, tiny gather)](<../multi-gpu/vocab-sharded-sampling-across-gpus.md>)
- [Calibrated truncated draft vocabulary head](<./truncated-draft-vocabulary-head.md>)
- [DFlash2 candidate-selector Markov walk over top-16 candidates](<./dflash-candidate-selector-markov-walk.md>)
- [DFlash/DFlash2 block-diffusion drafter](<./dflash-block-diffusion-drafter.md>)
- [Low-precision screened lm_head with exact rescoring of survivors (Q80P bit-planes, INT8 screen)](<../sampling/screened-lm-head-exact-argmax.md>)
- [Adaptive verify truncation inside a fixed-width CUDA graph via MoE routing masking](<./in-graph-verify-truncation-moe-masking.md>)
- [DeepSeek DSpark built-in draft layers for speculative decoding](<./dspark-builtin-block-draft-layers.md>)
- [nsys --cuda-graph-trace=node hotspot ranking under real workloads](<../methodology/nsys-graph-node-hotspot-ranking.md>)
- [Deterministic fixed-order reductions instead of float atomics](<../numerics/deterministic-fixed-order-reductions.md>)
- [2-bit Q2 LM-head screening proxy vs fused exact FQ4 top-k (T=1.0 speculative pitfall)](<../sampling/two-bit-q2-lm-head-screen-rescore.md>)
- [Asymmetric PCIe 4.0 x16 + PCIe 3.0 x4 PCH TP=2 wire ceiling and WC-read pitfalls](<../multi-gpu/asymmetric-pch-pcie-tp2-wire-ceiling-findings.md>)

<!-- END GENERATED REFERENCES -->
