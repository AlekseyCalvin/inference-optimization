---
id: prompt-lookup-ngram-drafting
name: Prompt-lookup (n-gram) speculative drafting
category: speculative
secondary_categories: []
summary: Find the latest earlier occurrence of the sequence's current suffix in its own prompt and
  output and propose the tokens that followed it, verified by the target in one batch; it costs no
  GPU work to draft and gives 2x to 4x on copy-heavy replies, roughly nothing on new text, and it
  lost at temperature 1 on an expert-bound desktop.
hardware:
  - RTX 3090 (sm_86)
  - RTX 5090 (sm_120)
  - H100 (sm_90a)
  - H200 (sm_90a)
  - B200 (sm_100a)
  - MI325X (gfx942)
  - Radeon Pro W7900 (gfx1100, 48 GB)
  - RTX A6000 (Strata)
  - 2x RTX 3090 + i7-12700K + 128 GB DDR4 (dsx desktop)
hardware_features:
  - CUDA graphs (padded drafts keep verify shapes uniform)
  - host-side token history scan
  - request-local exact-tuple index with snapshot/restore
model_features:
  - none required (works for any target)
  - replies that copy their context (code edits, quoting, extraction, rewrites)
models:
  - Qwen3.5 0.8B-9B
  - Qwen3.8-27B
  - Qwen4-35B-A3B
  - Qwen3.8-Flash-Next
  - Nanbeige4.3-33B
  - Nanbeige4.3-3B
  - DeepSeek-V4.1-Flash-1017
  - Muse Glimmer 1.5 30B (DFlash2)
bottleneck: memory bandwidth
related:
  - hybrid-lookup-plus-model-drafter
  - burst-edit-predicted-outputs
  - suffix-automaton-shadow-view-drafting
  - cross-request-suffix-decoding
  - native-mtp-chained-self-speculation
  - speculation-on-off-governor
  - cuda-graphs-per-verify-width
  - exact-speculative-rejection-sampling
  - exact-spec-batch-invariant-verify
  - verify-rows-in-weight-bound-regime
  - dflash-greedy-verify-tap-handoff
projects:
  - project: pocket-engine
    status: opt-in
    date: 2026-10-13
    result: "Repeating a passage: Qwen3.5-9B Q4_K_M 186 -> 680 tok/s; 27B UD-Q4_K_XL 61 -> 233-236 tok/s
      (--mtp 2 gives 143-148); regular load test unchanged within 2-4%; MI325X 27B 74 -> 150 tok/s
      at 1"
  - project: q4x
    status: default
    date: 2026-12-05
    result: "Qwen4-35B-A3B on 2x RTX 3090, Q8 baseline (2026-12-03, then opt-in): lookup 1.98
      tokens/step at 86.4% acceptance (51/59), 91.1 tok/s vs DFlash2 76.4 and native MTP 3.12
      tokens/step (87/164) in that baseline"
  - project: dsx
    status: default
    date: 2026-10-26
    result: "Nanbeige4.3-33B on RTX 5090: copy 51.96 -> 199.76 tok/s (434/546 accepted), coding 54.37 ->
      55.97 (12/85)"
  - project: dsx
    status: rejected
    date: 2026-10-25
    result: "DeepSeek-V4.1-Flash on the 2x RTX 3090 + i7-12700K desktop at temperature 1, 3,060-token
      code prompt: 35.93 TPS scalar -> 33.53 / 31.58 / 26.92 at max block 2 / 4 / 8"
  - project: nbx
    status: default
    date: 2026-12-10
    result: "NVIDIA GeForce RTX 3090 (230 W cap, Nanbeige4.3-3B Q4_K_M): guarded prompt lookup (MIN=4..16 match, full 7-tok continuation routed through dedicated lookup_graph, cooldown=8 steps if accept < 4, enabled for prompts >= 128 tokens) lifted A/B/A/B cube-edit 620.6/618.8 -> 712.0/706.1 tok/s (single-pass 716.3 tok/s, 100% greedy exact) and live 2,625-tok palette edit to 640.9 decode tok/s (302 lookup steps)"
  - project: other:nanbeige
    status: default
    date: 2026-10-25
    result: "RTX 5090: EXL3 copy 60.99 -> 121.14 tok/s, coding width 8 60.78 -> 58.94; width 3 at batch
      2048 63.13 -> 65.11; final suite 69.88 TPS aggregate"
  - project: other:strata
    status: default
    date: unknown
    result: "Qwen3.8-Flash-Next IQ3_S on RTX A6000: code edits 6-11% faster, file rewrites and agent
      edit turns +11 to +14%"
  - project: hipengine
    status: default
    date: 2026-12-20
    result: "W7900 gfx1100 Muse Glimmer 1.5 UD-Q4_K_XL + DFlash2, five-prompt x 96 greedy diagnostic:
      incremental committed-token lookup with complete-proposal fallback raised median 76.30 -> 78.81
      transitions/s; lookup used on sequence and tool prompts only; all 100 runs including warmups
      and intermediates matched greedy"
lineage:
  origin: Prompt Lookup Decoding by Apoorv Saxena (apoorvumang/prompt-lookup-decoding, 2023), also in
    llama.cpp as lookup decoding and in vLLM/SGLang as n-gram speculation. HyperQwen's context
    lookup and Strata's cost-gated lookup were the direct references for pocket-engine and q4x.
    hipEngine's request-local guarded index cites gufo's prompt_lookup.hpp
    in its module docstring.
  credit:
    - Apoorv Saxena (Prompt Lookup Decoding)
    - syv-ai / mhenrichsen (HyperQwen)
    - Niko1221 / @coldniko (Strata)
    - "@oluwaphilemon1 (tweet that surfaced HyperQwen)"
    - gufo contributors (as cited by hipEngine's docstring)
    - shisa-ai/hipEngine contributors
  confidence: high
  source_urls:
    - https://github.com/Niko1221/Strata
    - https://github.com/apoorvumang/prompt-lookup-decoding
    - https://github.com/syv-ai/HyperQwen
    - https://unsloth.ai/docs/models/qwen4.md
    - https://x.com/oluwaphilemon1/status/2109830882404057588
    - https://github.com/shisa-ai/hipEngine
    - https://github.com/shisa-ai/hipEngine/blob/main/hipengine/speculative/prompt_lookup.py
    - https://github.com/shisa-ai/hipEngine/blob/main/hipengine/generation/muse_glimmer_dflash.py
    - https://github.com/shisa-ai/hipEngine/blob/main/tests/test_unit_prompt_lookup.py
    - https://github.com/shisa-ai/hipEngine/blob/main/benchmarks/EXPERIMENTS.md
---

## What it does

Many replies repeat their input: an edited file, a quoted passage, a JSON field copied from a tool result. Prompt
lookup drafts those tokens for free. It looks for the most recent earlier place in the sequence's own history
(prompt plus generated output) where the last few generated tokens appeared, proposes the tokens that came after
that place, and lets the target verify them in one multi-row step. The draft is a point mass (probability 1 on
the copied token), so greedy verification keeps the output, and sampled verification reduces to accepting draft
d with probability p(d).

There is no draft model, no extra VRAM and no GPU cost to draft. The price is a wider verify step, which pays only
when acceptance is high: on new text the lookup rarely fires or fires on coincidences.

## How it works

Two lookup structures were used:

- **Backward scan** (q4x `prompt_lookup_draft`, dsx). For n from max_n down to min_n, take the last n - 1 history
  tokens plus the newest token as the query, scan the history backward for the most recent match that has at least
  one token after it, and return up to `max_draft` following tokens. q4x's comment puts this at under 5 us on the
  host.
- **Incremental index** (pocket-engine `--ngram`). On every new token the sequence updates a map from each 2-, 3-
  and 4-gram (NGRAM_MIN 2, NGRAM_MAX 4) to the position where it last ended. Drafting looks up the longest current
  suffix in O(1) and proposes up to N (default 4) following tokens.

Engine integration details that mattered:

- **Graph-uniform padding.** pocket-engine pads a sequence's drafts when it has no match so every sequence in the
  step has the same verify width and the step can replay a CUDA graph; steps where no sequence has a real guess
  decode plainly.
- **Width caps.** q4x caps lookup drafts at 7 so the verify fits the M=8 graph (the tested revision); Strata allows
  windows up to `--lookup-max-t` (16 max) on one conversation on one GPU, run as groups of 8, each size its own
  CUDA graph of ~20-35 MiB. dsx-nanbeige batches of up to 9 rows run the M=4 EXL3 kernel and multi-row GQA attention.
- **Minimum match.** q4x raised the minimum match from 2 to 5 tokens to cut false hits (v0.1.1, [revision omitted]). Strata's
  `--lookup-chain-min 3` sets the shortest match it will extend.
- **Width choice.** dsx-nanbeige chose width 3 over 8 for coding: wide windows lose more on rejections than they
  gain on rare long copies.
- **Cost gating.** Strata drafts from lookup only where its measured acceptance and cost say it pays (see
  [speculation-on-off-governor](<./speculation-on-off-governor.md>)).
- **3090 desktop config.** dsx's temperature-1 test ran on 2x RTX 3090 (main host link 24.6 GB/s, auxiliary 3.3 GB/s)
  with CPU PL1 capped at 125 W and all processes in a 118 GB no-swap scope.
- **Combined with a model drafter.** pocket-engine's `--ngram` with `--mtp` lets the MTP layer guess where lookup
  finds nothing; q4x picks the higher-confidence draft when lookup and DFlash2 disagree. The fusion rules are in
  [hybrid-lookup-plus-model-drafter](<./hybrid-lookup-plus-model-drafter.md>).
- **Guarded request-local lookup (hipEngine).** Following gufo’s `prompt_lookup.hpp`, hipEngine uses exact 3-token tuple keys (no hash aliasing), the newest 16 occurrences,
  longest backwards match and newest-occurrence tiebreak. The first `propose()` call captures the request
  boundary and copies nothing; the Muse DFlash provider then calls `propose_extension` on committed answer
  tokens in the same cycle once a match is available. Greedy requires a 12-token match and indexes committed
  generated tokens, while sampled requires 24 and indexes only the starting context. Match length is capped at
  64 and never crosses the indexed source boundary. After a copy that kept at least half its proposal, a
  5-token match within 8 tokens before to 512 after the resume point resumes it. One instance exists per
  request; `propose` sees only committed tokens including the current root, must not shorten or rewrite
  history (identical history and an empty delta are accepted), and `snapshot`/`restore` carry decision state
  only while the committed-token index remains valid. The Muse Glimmer DFlash provider checks lookup before
  drafting and requires a complete proposal, otherwise it falls back to DFlash.

## Why it fits the hardware and the model

The draft is free and the verify step is weight-bound at low batch, so any accepted copy is nearly pure gain on
bandwidth-bound decode (5090, H100, 3090). It needs no model feature at all, which is why dsx-nanbeige used it for
Nanbeige4.3-33B: no MTP head or compatible DFlash drafter existed for that model.

It fails where each verify row costs real work. On the dsx desktop (DeepSeek-V4.1-Flash, 384 experts top-6, two
3090s plus CPU experts from DDR4), every extra verify row routes to new experts that must be computed or streamed,
so rejected rows are expensive, and at temperature 1 acceptance was too low to pay for them.

## Results

| project | hardware, model | workload | plain -> lookup |
|---|---|---|---|
| pocket-engine | RTX 5090, Qwen3.5-9B Q4_K_M | repeat a passage | 186 -> 680 tok/s |
| pocket-engine | RTX 5090, Qwen3.8-27B UD-Q4_K_XL | repeat a passage | 61 -> 233-236 tok/s (--mtp 2 alone: 143-148) |
| pocket-engine | RTX 5090 | regular load test | unchanged within 2-4% |
| pocket-engine | MI325X, Qwen3.8-27B | 1 stream | 74 -> 150 tok/s |
| q4x | 2x RTX 3090, Qwen4-35B-A3B Q8 baseline (2026-12-03) | bench | 1.98 tokens/step, 86.4% acceptance (51/59); 91.1 tok/s vs DFlash2 76.4; native MTP 3.12 tokens/step (87/164); M=8 DFlash2 step 23.4 ms on a lookup hit |
| dsx-nanbeige | RTX 5090, Nanbeige4.3-33B NVFP4 | copy-heavy | 51.96 -> 199.76 tok/s (434/546 accepted) |
| dsx-nanbeige | same, EXL3 | copy-heavy | 60.99 -> 121.14 tok/s |
| dsx-nanbeige | NVFP4 / EXL3, width 8 | coding | 54.37 -> 55.97 (12/85 accepted) / 60.78 -> 58.94 |
| dsx-nanbeige | width 3, batch 2048 | coding | 63.13 -> 65.11 tok/s; final suite 69.88 TPS aggregate with pf4 (79/141, 34/81, 49/116 accepted) |
| Strata | RTX A6000, Qwen3.8-Flash-Next IQ3_S | code edits / rewrites | +6-11% / +11-14% |
| dsx (rejected) | 2x RTX 3090 (230 W) + i7-12700K, 128 GB DDR4, DeepSeek-V4.1-Flash, temperature 1 | 3,060-token code prompt whose rejected blocks cross the 128-position window boundary, 2 seeds, 64 tokens per arm | scalar 35.93 TPS; max block 2: 33.53 (14/23 accepted); 4: 31.58 (29/60); 8: 26.92 (28/103) |
| hipengine | W7900 gfx1100, Muse Glimmer 1.5 UD-Q4_K_XL + DFlash2 | five prompts x 96 greedy tokens | 76.30 -> 78.81 transitions/s; lookup used on sequence/tool prompts only; 100/100 runs matched greedy |

The dsx test included the cost of rejections and used exact speculative sampling (sampler accept plus residual).
It slowed decode at every block size.

## Tradeoffs and pitfalls

- **Lossless only up to rounding.** dsx's forced-accept fixture showed block verification changed the greedy top
  token at 6 of 64 positions with deferral 3 and 5 of 64 without: batched arithmetic differs from scalar decode, and
  the speculative-sampling theorem does not cover two different target implementations. dsx-nanbeige saw greedy
  free-running output change whenever verify shapes changed. If bit-identity matters see
  [exact-spec-batch-invariant-verify](<./exact-spec-batch-invariant-verify.md>).
- **Require a complete proposal before replacing a model draft (hipEngine).** A partial lookup proposal falls back
  to DFlash. Greedy lookup indexes committed generated tokens and can copy repetition inside the answer, while
  sampled lookup indexes only the starting context to avoid copying fresh prose at temperature.
- **Short matches are noise.** A 2-token match fires constantly in code; q4x raised the threshold to 5 and q38x
  had to stop 3-gram hits from displacing MTP drafts ([hybrid-lookup-plus-model-drafter](<./hybrid-lookup-plus-model-drafter.md>)).
- **Wide windows hurt on new text.** Width 8 lost on coding in dsx-nanbeige EXL3 (60.78 -> 58.94); width 3 was the
  safe default.
- **Per-row cost matters.** On MoE with offloaded experts, rejected rows cost expert loads; measure with rejection
  costs included before enabling, as dsx did.
- **Graph sizes.** Each extra verify width is another graph (Strata: ~20-35 MiB each); cap the window to the
  graphs you captured.
- Agents re-emit file text as diffs or JSON-escaped strings, which a raw token lookup misses; see
  [suffix-automaton-shadow-view-drafting](<./suffix-automaton-shadow-view-drafting.md>).

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Niko1221/Strata](<https://github.com/Niko1221/Strata>)
- [apoorvumang/prompt-lookup-decoding](<https://github.com/apoorvumang/prompt-lookup-decoding>)
- [syv-ai/HyperQwen](<https://github.com/syv-ai/HyperQwen>)
- [Qwen4 35B-A3B: How to Run Locally](<https://unsloth.ai/docs/models/qwen4.md>)
- [Post by @oluwaphilemon1](<https://x.com/oluwaphilemon1/status/2109830882404057588>)
- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine>), [Citation 2](<https://github.com/shisa-ai/hipEngine/blob/main/hipengine/speculative/prompt_lookup.py>), [Citation 3](<https://github.com/shisa-ai/hipEngine/blob/main/hipengine/generation/muse_glimmer_dflash.py>), [Citation 4](<https://github.com/shisa-ai/hipEngine/blob/main/tests/test_unit_prompt_lookup.py>), [Citation 5](<https://github.com/shisa-ai/hipEngine/blob/main/benchmarks/EXPERIMENTS.md>)

## Related techniques

- [Combining context-lookup drafts with a model drafter](<./hybrid-lookup-plus-model-drafter.md>)
- [BurstEdit: predicted-output burst drafting for edits](<./burst-edit-predicted-outputs.md>)
- [Suffix-automaton drafting over JSON-escaped and diff shadow views](<./suffix-automaton-shadow-view-drafting.md>)
- [SuffixDecoding: cross-request suffix tree of prior outputs](<./cross-request-suffix-decoding.md>)
- [Native MTP-layer self-speculation chained for multiple drafts](<./native-mtp-chained-self-speculation.md>)
- [Measured speculation governor (on/off by cost and acceptance)](<./speculation-on-off-governor.md>)
- [CUDA graphs per speculative verify width (dual-GPU decode + verify)](<../launch-fusion/cuda-graphs-per-verify-width.md>)
- [Exact speculative sampling (min(1,p/q) accept, residual resample)](<../sampling/exact-speculative-rejection-sampling.md>)
- [Exact-speculation mode: verify rows bit-identical to T=1 decode](<./exact-spec-batch-invariant-verify.md>)
- [Spend spare weight-bound step capacity on verify rows](<./verify-rows-in-weight-bound-regime.md>)
- [Device-side greedy verification and staged target-tap handoff for DFlash2](<./dflash-greedy-verify-tap-handoff.md>)

<!-- END GENERATED REFERENCES -->
