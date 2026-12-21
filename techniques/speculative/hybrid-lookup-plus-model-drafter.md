---
id: hybrid-lookup-plus-model-drafter
name: Combining context-lookup drafts with a model drafter
category: speculative
secondary_categories: []
summary: Run a context-lookup drafter (point-mass drafts copied from the request's own history)
  beside an MTP or block drafter, take lookup alone only on long matches or when the model drafter
  agrees, schedule a long verify block only while copying, and keep chance n-gram hits from
  replacing good model drafts; HyperQwen got 260 -> 381 tok/s on verbatim copying, Muse serving
  found it worth about 1% and left it out.
hardware:
  - RTX 3090 (sm_86)
  - 2x RTX 3090 (230-250 W caps)
  - NVIDIA GeForce RTX 5090 (sm_120a)
  - H200 SXM 8x NVLink
hardware_features:
  - pinned host buffer with async D2H (one-step-stale flags)
  - CUDA graphs per verify width
  - L2-resident 4-way set-associative trigram index (256 KiB)
model_features:
  - agentic and long-context replies that copy their context
  - block drafter with a fixed window (DFlash2 2, 048 tokens)
  - native MTP head
models:
  - Qwen3.8-27B (W4A16 AutoRound and AWQ)
  - Qwen3.8-27B-Twin-Turbo-709
  - Qwen4-35B-A3B
  - Muse Spark Open 816B-A42B NVFP4 + DFlash2 drafter
bottleneck: memory bandwidth
related:
  - prompt-lookup-ngram-drafting
  - native-mtp-chained-self-speculation
  - dflash-block-diffusion-drafter
  - burst-edit-predicted-outputs
  - suffix-automaton-shadow-view-drafting
  - cross-request-suffix-decoding
  - token-tree-verification
  - speculation-on-off-governor
  - cuda-graphs-per-verify-width
  - exact-speculative-rejection-sampling
  - hashed-gumbel-noise-exact-verify
projects:
  - project: other:hyperqwen
    status: default
    date: unknown
    result: "Qwen3.8-27B on one RTX 3090, reproduce a 25k-token document verbatim: 159 (no lookup) ->
      260 (lookup) -> 381 tok/s (long block), 4.72 -> 7.83 -> 14.97 tokens/step; C1 short chat 126
      -> 133 tok/s; GSM8K 96.5% unchanged"
  - project: q38x
    status: default
    date: 2026-12-08
    result: "Twin-Turbo-709 on 2x RTX 3090: BurstEdit kept at 140-143 tok/s while normal decode stayed
      on the MTP graph; the throughput gap between benchmark suites and real code traced to lookup
      hijacking MTP (exact recovery not stated)"
  - project: muse-serving
    status: rejected
    date: 2026-11-13
    result: "8x H200, Muse Spark + DFlash2: hybrid replay x0.970 decode time at 1 user (about +1%
      overall, parked); later held-out tree replay: lookup +1.13% acceptance on top of tree16, about
      +0.2-0.3% geomean for an 11,022-byte patch; chain-fill added nothing"
  - project: other:siphon
    status: default
    date: 2026-12-20
    result: "NVIDIA GeForce RTX 5090 (sm_120a, CUDA 13.5, Qwen4-35B-A3B NVFP4, --weights fp8 --lm-head fp8 --kv fp8 --mtp --mtp-adaptive): T1-gated 3-tier PromptLookup (7 -> 15 -> 31, 0 extra GPU draft steps) lifted 684-tok Rust code edit from 1,267.6 -> 2,220.3 tok/s (1.75x, 6.20 -> 17.60 tok/round, 41 -> 15 rounds, 235/237 = 99.2% lookup accept, 100% bit-identical output tokens); on a 57-tok novel math/code prompt with repeating LaTeX fractions, 6-round cooldown bounded overhead to 945.9 -> 918.3 tok/s (-2.9%, 2 false hits 2/14, 100% bit-identical; NVFP4-dense 1,119.5 -> 1,097.3 tok/s, -2.0%). Published Qwen4 NVFP4-dense workload ladder reaches 1,963.2 tok/s refactor, 2,781.3 tok/s code edit, and 2,828.3 tok/s proofread (24.33 tok/round, 100% lookup accept)."
lineage:
  origin: Prompt Lookup Decoding (Apoorv Saxena) supplies the drafter; the fusion with a block
    drafter, the NSTRONG/AGREE rule and the copy-only long block are HyperQwen's (syv-ai).
    SuffixDecoding (Snowflake, arXiv 2411.04975, ArcticInference) is the per-request suffix-tree
    form Muse serving priced. The q38x MTP guard is original to q38x. Siphon's T1-gated L2-resident
    4-way trigram lookup with 3-tier copy-streak ramp (7 -> 15 -> 31) and partial-match graph
    snapping is original to Siphon.
  credit:
    - syv-ai / mhenrichsen and HyperQwen contributors
    - Apoorv Saxena (Prompt Lookup Decoding)
    - Snowflake AI Research (Oliaro et al., SuffixDecoding, ArcticInference)
    - the project's Muse serving team
    - the project's q38x sessions
    - Siphon contributors
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2411.04975
    - https://arxiv.org/abs/2606.01019
    - https://arxiv.org/abs/2610.01108
    - https://arxiv.org/abs/2611.04055
    - https://github.com/apoorvumang/prompt-lookup-decoding
    - https://github.com/hxyulin/siphon-engine
    - https://github.com/snowflakedb/ArcticInference
    - https://github.com/syv-ai/HyperQwen
---

## What it does

A model drafter (an MTP head, or a block drafter such as DFlash2) predicts new text well but copies long spans
poorly: DFlash2 sees only a 2,048-token window, and its block is 7-8 tokens. A context-lookup drafter copies
perfectly when the reply repeats earlier text and is useless otherwise. Running both gives the model drafter's
acceptance on new text and the lookup's long accepted runs on copies. The hard parts are deciding which draft to
trust per step, sizing the verify block, and stopping lookup from displacing good model drafts on chance matches.

## How it works

HyperQwen's `dflash2-lookup-drafting.patch` is the most complete design:

1. **Match.** One Triton program per request scans the token history for the longest match of the generated
   suffix. Overlap with the suffix itself is allowed, so a repeating pattern proposes its own period. A match
   shorter than NMIN is rejected.
2. **Fusion rule.** A match of at least NSTRONG (8) tokens is taken alone. A shorter match is used only if the
   block drafter independently proposed the same first AGREE (2) tokens. Two independent sources agreeing is the
   confidence signal.
3. **Exact verification.** The lookup draft is a point-mass distribution, so the standard speculative-sampling
   verify stays exact at any temperature.
4. **Long verify block only while copying.** The verify block (`DFLASH_TOKENS`, 15) is decoupled from the drafter's
   block (8), because lookup tokens cost the drafter nothing. The long block is scheduled only when the lookup has a
   match and the previous step emitted at least a full short block twice in a row.
5. **Flag without a sync.** The schedule flags are read from a pinned buffer copied asynchronously, one step stale;
   a synchronous read cost 5%. This needs `--no-async-scheduling` (under 1% at batch 1).

Other engines' fusion choices:

- **q4x** (see [prompt-lookup-ngram-drafting](<./prompt-lookup-ngram-drafting.md>)): when lookup and DFlash2 disagree, the higher-confidence draft wins;
  minimum match 5, at most 7 lookup drafts in the M=8 graph.
- **pocket-engine**: `--ngram` plus `--mtp`; MTP drafts only where lookup finds nothing.
- **q38x guard**: lookup drafts may replace MTP drafts only when they come from an OpenAI prediction buffer
  (BurstEdit, see [burst-edit-predicted-outputs](<./burst-edit-predicted-outputs.md>)) or a strong match. Ordinary generation stays on the MTP graph.
- **Muse serving**: a second verify row filled from n-gram copies of the request's own conversation on copy
  streaks, beside DFlash's chain; later tried as chain-fill inside the token tree.
- **Siphon (`PromptLookup`, `T1`-gated 3-tier copy-streak ramp):** Maintains a fixed `256 KiB` L2-resident
  4-way set-associative trigram index (`16,384` buckets x `4` most-recent positions) over the sequence history.
  Unlike a block drafter that computes 7 tokens in one pass, an autoregressive MTP head predicts `T1` at step 0
  before chaining steps `2..k`. Siphon first checks in `O(1)` (`has_candidate`) whether the current trigram has
  any eligible suffix match before syncing GPU state, then requires `>= 6` suffix tokens plus exact `T1`
  agreement (`history[p + 1] == T1`, effectively a 7-token match; relaxed to `4` suffix tokens + `T1` once
  already in a copy streak, or `7` suffix tokens standalone when no hint exists). When `T1` agrees, Siphon skips
  all remaining MTP draft steps (`0` extra GPU draft steps) and ramps the lookup draft cap across three tiers
  (`initial_cap -> 15 -> 31`, where `initial_cap` is `7` on Qwen 4, `5` on DSpark, or `6` on DFly-2) as
  consecutive copy rounds succeed (`accepted >= 4` promotes to tier 1 = `15`; `drafted >= 12 && accepted >= 10`
  promotes to tier 2 = `31`). Partial matches of length `16..30` are snapped down to `15` so CUDA verify graphs
  stay focused on `{<= initial_cap, 15, 31}` without one-off graph captures near end-of-history. Any
  low-acceptance lookup round (`accepted <= 2 && drafted >= 4`) resets the streak and enforces a 6-round miss
  cooldown (`MISS_COOLDOWN_ROUNDS = 6`), while non-lookup MTP rounds reset the streak and decay cooldown by 1.
  Verification is lossless in both greedy decoding and coupled Gumbel-max sampling.

## Why it fits the hardware and the model

On a single 3090 at batch 1, the 27B target is weight-bound, so a 16-row verify costs little more than an 8-row one;
when the reply is a copy, almost all 15 drafts are accepted and tokens per step double (7.83 -> 14.97). The
workload property is copy coverage: the share of output tokens that sit inside a match of 6 or more tokens from the
conversation's own earlier text. Coding agents and document rewrites have high coverage; chat does not.

On the 8x H200 Muse serving node the economics were different: on top of the DFlash2 tree of 16 the lookup added
only 1.13% acceptance (the tree already caught most of the copies lookup would have), and the competition rules allowed drafting
only from the request's own conversation (a Nov 14 organizer ruling), which ruled out a global suffix tree or a
shared n-gram corpus.

## Results

| project | conditions | result |
|---|---|---|
| HyperQwen | 1x RTX 3090 250 W, Qwen3.8-27B W4A16, reproduce first 60 lines of a 25k-token document | 4.72 / 159 (no lookup) -> 7.83 / 260 (lookup, block 8) -> 14.97 / 381 tokens/step / tok/s (block 16) |
| HyperQwen | same, workload mix | +55% reproduce, +10% rewrite, +2-3% prose; long block +47% where the model reproduces context |
| HyperQwen | C1, 8 short chat prompts | 3.22 / 126 (no lookup) -> 3.33 / 131 (lookup, default `DFLASH_TOKENS=7`) -> 3.42 / 133 (`DFLASH_TOKENS=15`) tokens/step / tok/s; one harvest record's "130 -> 133" does not match the doc table |
| HyperQwen | quality | GSM8K 96.5% unchanged |
| q38x | 2x RTX 3090 230 W, Twin-Turbo-709 | BurstEdit 140-143 tok/s kept; ordinary code decode recovered after the guard (number not recorded) |
| Muse serving | 8x H200, 1 user, replay | x0.970 decode time (about +1% overall): parked |
| Muse serving | held-out tree replay | lookup +1.13% acceptance over tree16; chain-fill +0; about +0.2-0.3% geomean for 11,022 B of patch: out of the union |
| Muse serving | suffix matching over chain16 | +0.78 to +7.37% depending on workload |
| Siphon (`SIPHON_PROMPT_LOOKUP=1` vs `0` A/B) | 1x RTX 5090 (`sm_120a`, CUDA 13.5), Qwen4-35B-A3B NVFP4 (`--weights fp8 --kv fp8 --mtp --mtp-adaptive`), 684-tok Rust code edit (254+ gen tok, 100% bit-identical) | 1,267.6 tok/s (`6.20 tok/rd`, 41 rds, OFF) -> **2,220.3 tok/s (`17.60 tok/rd`, 15 rds, ON, 1.75x)**; lookup 11 rds, `235/237` (99.2% accept), `k_hist=[5:4 7:3 15:2 31:6]` |
| Siphon (`SIPHON_PROMPT_LOOKUP=1` vs `0` A/B) | same RTX 5090 setup, 57-tok novel math/code prompt with repeating LaTeX `\frac{1}{...}` (251+ gen tok, 100% bit-identical) | FP8-dense: 945.9 -> 918.3 tok/s (-2.9%, 2 false hits `2/14`, then cooled down); NVFP4-dense: 1,119.5 -> 1,097.3 tok/s (-2.0%, 2 false hits `4/14`) |
| Siphon (published Qwen4 ladder) | 1x RTX 5090, Qwen4-35B-A3B (`--weights nvfp4 --lm-head nvfp4 --kv fp8 --mtp --mtp-adaptive`) | 741.8 novel prose / 928.7 novel code / 1,423.5 JSON extract / 1,963.2 refactor (12.59 tok/rd, 88.3% lookup) / 2,781.3 code edit (21.62 tok/rd, 100%) / **2,828.3 proofread (24.33 tok/rd, 100%)** |

## Tradeoffs and pitfalls

- **Slots and context.** HyperQwen's `DFLASH_TOKENS=15` mode serves 4 request slots instead of 8 and 56K context
  instead of 64K, because `--mamba-cache-mode align` reserves state pages per speculative block.
- **Chance matches hijack the model drafter.** q38x lost throughput on real code and long context because
  coincidental 3-gram hits replaced MTP drafts. Require a long match or agreement before lookup wins.
- **Predict the gain before building.** Muse serving's lesson: copy coverage and output entropy predict lookup's
  value, so regress them on logged traffic before spending patch bytes.
- **Per-step all-or-nothing is worse than branching.** ArcticInference's choice of one drafter per step lost to a
  branch form; suffix-tree branching (`use_tree_spec`) lost to chains at equal budget.
- **Skipping the model draft when lookup is confident saves little.** Muse measured ~0.06 ms per cycle (the
  drafter is 0.958 of a 12.6 ms cycle), and the skip needs conditional graph nodes or a 0.4-1.7 ms host sync.
- **Host syncs.** Reading the lookup flag synchronously cost HyperQwen 5%; use a stale async copy.
- **Rules.** Under a "draft only from the request's own conversation" rule, cross-request suffix trees are out;
  where they are allowed see [cross-request-suffix-decoding](<./cross-request-suffix-decoding.md>).

- **Skipping the model drafter during a copy loses even when lookup overwrites every token it proposed (HyperQwen
  gotcha 26, rejected).** On steps the lookup controller selected, the match was long enough to replace all seven of
  DFlash2's tokens, so skipping its forward looked free (~3 ms of a 39 ms step). Measured, tokens per step fell from
  15.21 to 13.79 for a 5% cheaper step, a net 6% loss: the drafter covers the positions past the end of the match,
  exactly where a copy lands when the reproduced text diverges. Restricting the skip to matches that reach the block's
  end recovered acceptance in only two runs of three, because the flag it keys on is one step stale.
- **Controller state that outlives a step must be per-request (HyperQwen gotcha 27).** Holding the long block on across
  steps (`VLLM_DFLASH2_LOOKUP_STICKY`) made a copying request's block length depend on when other requests arrived, and
  since the block is one chunk through the recurrent layers, that changed its greedy text: `bench/labd_soak.py` saw a
  verbatim copy differ between two rounds of an identical four-way batch (fine in 3 of 3 with the hold off). The hold
  now applies only with one request in flight; per-request draft counts would be the real fix, but vLLM's uniform-token
  graph dispatch does not cover a ragged batch, which runs piecewise and costs 8%.
- **Contrast between block drafters and autoregressive MTP when skipping draft steps (Siphon vs HyperQwen):**
  HyperQwen's gotcha 26 showed skipping a 7-token DFlash2 block pass lost 6% because DFlash2 produces all 7 tokens
  in one forward and covers tokens past the end of a partial copy. With an autoregressive MTP head (Siphon),
  evaluating only `T1` at step 0 is cheap and gives an exact agreement gate before skipping steps `2..k`, turning
  copy-streak rounds into 0 extra GPU draft steps (`1.75x` speedup on code edit).
- **Repetitive LaTeX or boilerplate on novel prompts can still trigger brief misses (Siphon):** On a novel
  harmonic-series derivation containing repeated `\frac{1}{k} + \frac{1}{...}` terms, `PromptLookup` matched a
  7-token LaTeX suffix plus `T1` twice (`2/14` and `4/14` accepted) before the 6-round cooldown stopped further
  attempts, costing `-2.0%` to `-2.9%` relative to MTP alone. A short miss cooldown is essential to keep rare
  template false positives bounded.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [SuffixDecoding: Extreme Speculative Decoding for Emerging AI Applications](<https://arxiv.org/abs/2411.04975>)
- [Hybrid Verified Decoding: Learning to Allocate Verification in Speculative Decoding](<https://arxiv.org/abs/2606.01019>)
- [AgSpec: Pushing the Limits of Retrieval-Based Speculative Decoding in Coding Agent Pipelines](<https://arxiv.org/abs/2610.01108>)
- [HybridSpec: Throughput-Aware Speculative Decoding for Hybrid GDN-MoE Models](<https://arxiv.org/abs/2611.04055>)
- [apoorvumang/prompt-lookup-decoding](<https://github.com/apoorvumang/prompt-lookup-decoding>)
- [hxyulin/siphon-engine](<https://github.com/hxyulin/siphon-engine>)
- [snowflakedb/ArcticInference](<https://github.com/snowflakedb/ArcticInference>)
- [syv-ai/HyperQwen](<https://github.com/syv-ai/HyperQwen>)

## Related techniques

- [Prompt-lookup (n-gram) speculative drafting](<./prompt-lookup-ngram-drafting.md>)
- [Native MTP-layer self-speculation chained for multiple drafts](<./native-mtp-chained-self-speculation.md>)
- [DFlash/DFlash2 block-diffusion drafter](<./dflash-block-diffusion-drafter.md>)
- [BurstEdit: predicted-output burst drafting for edits](<./burst-edit-predicted-outputs.md>)
- [Suffix-automaton drafting over JSON-escaped and diff shadow views](<./suffix-automaton-shadow-view-drafting.md>)
- [SuffixDecoding: cross-request suffix tree of prior outputs](<./cross-request-suffix-decoding.md>)
- [Token-tree verification over drafter top-k (DDTree)](<./token-tree-verification.md>)
- [Measured speculation governor (on/off by cost and acceptance)](<./speculation-on-off-governor.md>)
- [CUDA graphs per speculative verify width (dual-GPU decode + verify)](<../launch-fusion/cuda-graphs-per-verify-width.md>)
- [Exact speculative sampling (min(1,p/q) accept, residual resample)](<../sampling/exact-speculative-rejection-sampling.md>)
- [Exact sampled verification via shared hashed Gumbel noise](<../sampling/hashed-gumbel-noise-exact-verify.md>)

<!-- END GENERATED REFERENCES -->
