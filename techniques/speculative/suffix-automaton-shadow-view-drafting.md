---
id: suffix-automaton-shadow-view-drafting
name: Suffix-automaton drafting over JSON-escaped and diff shadow views
category: speculative
secondary_categories:
  - serving-system
summary: Match the generated suffix against linear-time suffix automata of the prompt plus
  JSON-escaped and diff-prefixed shadow tokenizations, so agent tool-call outputs (write_file JSON,
  unified diffs) still copy from prompt code, add a polynomial numeric-progression drafter, and
  verify confident long matches in wide M<=64 blocks; in q4x on 2x RTX 3090 it took agentic edits to
  917-1,038 tok/s, but only after wide verify was gated on match confidence.
hardware:
  - "2x RTX 3090 (sm_86): GPU0 PCIe 4.0 x16, GPU1 PCIe 3.0 x4 via PCH, no NVLink/P2P"
  - 8x H200 SXM (sm_90a) (Muse serving, planned)
hardware_features:
  - CUDA graphs for M<=8 verify; eager wide verify for M up to 64
model_features:
  - agentic tool-call JSON output
  - unified diffs
  - verbatim copying from long prompts
  - hybrid GDN layers with ReplaySSM rollback (partial acceptance is free)
models:
  - Qwen4-35B-A3B
  - Muse Spark Open 816B-A42B NVFP4
  - Muse-Glimmer-1.5-30B
bottleneck: latency/launch
related:
  - prompt-lookup-ngram-drafting
  - burst-edit-predicted-outputs
  - cross-request-suffix-decoding
  - hybrid-lookup-plus-model-drafter
  - replay-ssm-verify-rollback
  - cuda-graphs-per-verify-width
  - confidence-early-stop-drafting
  - verify-window-by-batch-size
  - zero-entropy-speculation-tree-verify
projects:
  - project: q4x
    status: default
    date: 2026-12-06
    result: agentic code edit 917.0 tok/s, JSON write_file 906.1, numeric table 1,146.6 (commit bench);
      later 1,006-1,142 tok/s on edit/progression benches, live Pi edit peak 855.1 tok/s;
      wide-verify regression 327 -> 184 tok/s fixed to 323-354 by confidence gating (51960e7)
  - project: mgx
    status: default
    date: 2026-12-19
    result: "2x NVIDIA GeForce RTX 3090 (230 W cap, Muse-Glimmer-1.5-30B, T=1.0, top_p=0.95, top_k=64): Raw Prompt SAM (up to 32K) + Lazy JSON-escape/+/- diff Shadow SAM + O(1) cursor lock-on wrapped in linear_draft_tree16 and verified losslessly at T=1.0 via ZE inside the same M=16 CUDA Graph; Turn-2 live Buckyball edit reached 285.3 tok/s (8.80 tok/step, 3,669 tok, 100% exact distribution) vs 204.0 tok/s Turn-1 fresh generation"
  - project: muse-serving
    status: planned
    date: 2026-11-14
    result: unmeasured; the AgSpec paper reports that adding AgSpec raises SAM-Decoding throughput 64.6%
      on average and SuffixDecoding 16.5%, 2.27-4.37x over autoregressive decoding at batch 1
  - project: "other:sm52-llama-cpp"
    status: adopted
    date: 2026-12-10
    result: "3x GTX TITAN X (sm_52), Qwen4-35B-A3B UD-Q4_K_XL (--spec-type draft-sam,draft-mtp
      --spec-sam-n-max 5 --spec-draft-n-max 2, min_match=16, shadow_limit=8192): independently
      gating JSON and diff shadow views cut prose shadow-build CPU overhead from 67.43 -> 2.53 ms
      (zero retokenizations on prose/Hebrew/closed tool args) while lifting code_edit_json from
      64.33 -> 81.3-84.7 tok/s (+30.7-31.0%, 99.1% acceptance, 100% greedy bit-exact)"
lineage:
  origin: "SuffixDrafter v5 with ShadowSam comes from the Strata engine
    (engine/src/spec/suffix_drafter.cpp), as found in alesha-pro's Strata fork (the tested revision
    'perf(spec): port SuffixDrafter v5 (6-gram + cursor + shadow)'; the word 'port' suggests it came
    from upstream Strata by Niko1221 / @coldniko, not confirmed). Suffix-automaton drafting itself
    is SAM-Decoding (Hu et al.); suffix-tree drafting for agentic workloads is SuffixDecoding
    (Oliaro et al., Snowflake/CMU). AgSpec indexes files as diff lines and JSON-escaped strings for
    agents."
  credit:
    - "@superalesha / alesha-pro (Strata fork)"
    - Niko1221 / @coldniko (Strata)
    - Yuxuan Hu et al. (SAM-Decoding)
    - Gabriele Oliaro, Zhihao Jia, Daniel Campos, Aurick Qiao (SuffixDecoding)
    - AgSpec and HVD authors
    - q4x Antigravity agents
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2411.04975
    - https://arxiv.org/abs/2411.10666
    - https://arxiv.org/html/2606.01019v1
    - https://arxiv.org/html/2610.01108v1
    - https://github.com/Niko1221/Strata
    - https://github.com/alesha-pro/Strata
    - https://x.com/superalesha/status/2129549226761671163
---

## What it does

Prompt lookup drafts by finding the current output suffix earlier in the context and proposing whatever followed
it. It is free (no model), lossless (the target verifies every token) and very effective when the model copies. In
coding-agent traffic the model copies constantly, but not in the same form: a file read into the prompt as raw code
comes back inside a `write_file` tool call as a JSON string (`\n`, `\"`, `\\` escapes) or inside a unified diff with
`+` or space prefixes on every line. The token sequences differ, so a plain token-level lookup misses exactly the
long copies that would pay most.

The shadow-view drafter builds extra token sequences ("shadow views") from the prompt text, re-rendered the way the
model will emit it, and searches all of them with suffix automata. When it finds a long, confident match it hands
the engine a long draft and the engine verifies it in one wide pass of up to 64 tokens instead of the usual 8.

## How it works

q4x's `SuffixDrafter` (`crates/q4x-cuda/src/spec.rs`, a port of Strata's SuffixDrafter v5) runs on the CPU and has
five sources, tried in order on every speculative step:

1. **Cursor lock-on.** If the previous step drafted from an automaton match, at least 4 drafts were accepted, and
   the bonus token equals the next token in the source, the drafter keeps a cursor into that source and simply
   emits the following tokens in O(1). A locked cursor that yields at least 5 tokens is trusted for wide verify.
2. **Recent-generation lookup.** A plain n-gram lookup over the last 2,048 tokens, capped at 7 drafts.
3. **Raw suffix automaton.** An O(N) suffix automaton (SAM) over the last up to 32,768 prompt tokens, built lazily
   on the first draft after prefill. `query_longest` walks the last 64 output tokens (`SAM_QUERY_TAIL`) to find the
   longest match and its continuation position. Matches of 10 tokens or more may draft up to the full window;
   shorter ones are capped at 7.
4. **Shadow suffix automaton.** One SAM over three concatenated re-tokenizations of the decoded prompt text,
   separated by a sentinel token: the JSON-escaped text (`json_escape_shadow`), every line prefixed with `+`, and
   every line prefixed with a space (`prefix_lines_shadow`). Minimum match length 5; the same 10-token rule decides
   whether it may go wide.
5. **Numeric progression drafter.** When nothing above gives 5 tokens, `numeric_progression_draft` fits a
   polynomial of degree 0 to 3 to recent numeric columns (numbered lists, table rows, coordinates, IDs) and drafts
   the next values. The `'0'` token id is detected from the tokenizer (Qwen4 tiktoken uses 15..24).

`draft_with_confidence` returns `(draft, allow_wide)`. Only a locked cursor, a raw or shadow match of at least 10
tokens, or a fitted progression set `allow_wide`; everything else is capped at 7 drafts so verification stays
inside the 8-row CUDA graph. With `allow_wide`, the engine dispatches a verify of M = 16, 32, 48 or up to 64 tokens
(Strata's `--lookup-sizes 16,32,48,64`). q4x raised `MAX_VERIFY_TOKENS` to 64 throughout (handoff buffers, GDN replay
buffers with `sh_g/sh_beta[64]`, sampler buffers) and used a chunked LM head so the wide verify needs no extra logits
VRAM. ReplaySSM rollback (keep recurrent state read-only during verify, replay only the accepted tokens) makes a
partially accepted 64-token block cost nothing to undo.

## Why it fits the hardware and the model

At batch 1 on a 3090 the decode step is bound by reading weights, so verifying 64 tokens costs far less than 64
steps; the win is proportional to how long the copied span is. Agentic edits are long verbatim copies with small
changes, which is the best case. Hybrid models usually make speculation awkward because recurrent state must be
rolled back; ReplaySSM removes that cost, so wide blocks are safe. The method needs a tokenizer on the engine side
to build shadow views and is pointless for fresh generation, where nothing in the context predicts the output.

## Results

q4x on 2x RTX 3090, `qwen4-best.q4x` (5.2 bpw), 1M NVFP4 KV, greedy:

| Workload | Before (M<=8, plain lookup) | After (SuffixDrafter v5, M<=64) |
|---|---:|---:|
| Agentic code edit | ~400-500 tok/s | 917.0 (commit [revision omitted]); 1,006-1,038 (later bench) |
| Agentic JSON `write_file` | ~350-450 tok/s | 906.1; 936-971 |
| Numeric table / progression | not measured | 1,146.6; 1,076-1,142 |
| Live Pi coding-agent edit | | 855.1 tok/s peak |
| Cube demo wall time | 41.4 s | 31.0 s |

The "before" ranges are the agent's own estimates of q4x v0.1.5 in its Strata comparison, where Strata on one 3090
reported 1,004 tok/s on agentic code edits and 981 on JSON writes. The comparison showed q4x already faster on fresh
prose and code (289-299 and 337-346 tok/s against Strata's 265 and 298), so the Strata headline came from this
drafter and wide verify, not from raw decode.

The Muse Spark serving team (8x H200) recorded AgSpec (index opened files also as diff lines and JSON-escaped
strings) and HVD (choose cache draft vs model draft before drafting) as planned ideas; the AgSpec paper reports
that adding AgSpec raises SAM-Decoding's throughput 64.6% on average and SuffixDecoding's 16.5% (2.27-4.37x over
autoregressive decoding at batch 1). Nothing was built there.

## Tradeoffs and pitfalls

- **Gate wide verify on confidence, not on draft length.** q4x v0.2.0 dispatched wide verify whenever
  `draft.len() >= 11`. On Pi's 2K-token system prompt, coincidental 4-token matches in the automaton emitted
  63-token drafts that broke out of the 10 ms M<=8 CUDA graph into eager wide verify, and turn-1 fresh-code decode
  fell from 327 to 184 tok/s. v0.2.1 (`51960e7`) added `draft_with_confidence`: lock-on only after 4 accepted
  tokens, wide only on 10-token matches or progressions. Turn 1 went back to 323-354 tok/s with no loss on edits.
- **Wide verify is eager.** q4x graphs only M<=8; a wide verify on a weak match pays full eager launch cost and a
  big block of rejected rows.
- **Shadow builds cost CPU time.** The shadow SAM decodes and re-tokenizes the prompt three times; q4x caps the
  prompt slice at 32,768 tokens and builds lazily once per prompt.
- **Sentinels between views.** Concatenating views without a sentinel lets a match run across a view boundary and
  draft garbage; q4x inserts `u32::MAX` between views and stops emission at it.
- **Competition rules can forbid corpora.** In the Muse serving challenge only the request's own conversation may
  feed lookup or n-gram drafting; a corpus built from other tasks' logs is out.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [SuffixDecoding: Extreme Speculative Decoding for Emerging AI Applications](<https://arxiv.org/abs/2411.04975>)
- [SAM Decoding: Speculative Decoding via Suffix Automaton](<https://arxiv.org/abs/2411.10666>)
- [Hybrid Verified Decoding: Learning to Allocate Verification in Speculative Decoding](<https://arxiv.org/html/2606.01019v1>)
- [AgSpec: Pushing the Limits of Retrieval-Based Speculative Decoding in Coding Agent Pipelines](<https://arxiv.org/html/2610.01108v1>)
- [Niko1221/Strata](<https://github.com/Niko1221/Strata>)
- [alesha-pro/Strata](<https://github.com/alesha-pro/Strata>)
- [Post by @superalesha](<https://x.com/superalesha/status/2129549226761671163>)

## Related techniques

- [Prompt-lookup (n-gram) speculative drafting](<./prompt-lookup-ngram-drafting.md>)
- [BurstEdit: predicted-output burst drafting for edits](<./burst-edit-predicted-outputs.md>)
- [SuffixDecoding: cross-request suffix tree of prior outputs](<./cross-request-suffix-decoding.md>)
- [Combining context-lookup drafts with a model drafter](<./hybrid-lookup-plus-model-drafter.md>)
- [ReplaySSM: read-only recurrent state during verify, replay accepted tokens](<../linear-attention-ssm/replay-ssm-verify-rollback.md>)
- [CUDA graphs per speculative verify width (dual-GPU decode + verify)](<../launch-fusion/cuda-graphs-per-verify-width.md>)
- [Confidence-based early stop of drafting](<./confidence-early-stop-drafting.md>)
- [Verify block width chosen by running batch size](<./verify-window-by-batch-size.md>)
- [Zero Entropy Speculation (ZE exact & MZE monotone) 16-node tree over DFlash-2 lattice](<./zero-entropy-speculation-tree-verify.md>)

<!-- END GENERATED REFERENCES -->
