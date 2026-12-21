---
id: gold-text-nll-and-retrieval-model-quality-gate
name: Gold-text NLL and retrieval model-quality gate calibrated against the gate's own round-off envelope
category: methodology
secondary_categories:
  - serving-system
summary: Judge an arithmetic-changing candidate by teacher-forcing both candidate and strict
  through committed hand-written gold answers, comparing mean and per-category delta NLL and
  long-retrieval answers, with determinism, finiteness and ownership checks separate and
  strict-relative KL/top-1 kept as diagnostics. Measure the gate's own one-ulp round-off envelope
  before setting absolute limits, because on deep hybrid MoE models a fixed KL/top-1 bar can sit
  below the reference's own reproducibility and reject every matrix-core kernel.
hardware:
  - Radeon 8060S (gfx1151)
hardware_features:
  - BF16 strict reference path and production matrix-core paths
  - full-vocabulary logits and live KV hashing
model_features:
  - hybrid MoE, GDN/linear-attention and sparse-attention models
  - long-context retrieval
models:
  - Qwen4-35B-A3B
  - NemoChonk
  - Muse-Glimmer-1.5-30B
  - Qwen3.8-27B
bottleneck: quality
related:
  - teacher-logit-kl-quality-gate
  - golden-reference-kernel-parity-gates
  - teacher-forced-reference-accuracy
  - teacher-forced-ab-decode-timing
  - batch-invariance-score-test
  - position-bucketed-long-context-kl
  - lossless-codec-exactness-gates
  - duodiscover-gap-ranked-optimization-loop
  - cross-publisher-eval-scale-normalization
projects:
  - project: hipengine
    status: default
    date: 2026-12-11
    result: "Replaced a strict-relative mean KL <= 1e-3 / top-1 >= 99% gate that a 2.9e-7 FP32
      reorder failed with 9.6-nat max KL; a one-ulp prompt-embedding control moved strict by mean
      KL 7.3e-3-1.12e-2 on the short suite and 9.1e-3-1.54e-2 on long rows, above the old limits.
      Qwen4-35B-A3B production passed with delta NLL +0.0009 and 16/16 retrieval; NemoChonk W8/FP8
      passed with delta NLL +0.00163 over 3,267 gold tokens and 16/16 retrieval"
lineage:
  origin: "hipEngine production quality gate rewrite (docs/EXECUTION-PROFILES.md, 2026-12-11) and
    scripts/quality_gate.py, with the Qwen4 round-off envelope study of 2026-12-10"
  credit:
    - shisa-ai/hipEngine contributors
  confidence: high
  source_urls:
    - https://github.com/shisa-ai/hipEngine
    - https://github.com/shisa-ai/hipEngine/blob/main/docs/EXECUTION-PROFILES.md
    - https://github.com/shisa-ai/hipEngine/blob/main/scripts/quality_gate.py
---

## What it does

Perplexity on arbitrary text mixes a model's own uncertainty with a change's error. Strict-relative
KL and top-1 agreement look cleaner, but on deep hybrid MoE and sparse-attention models a tiny
floating-point reorder can flip a router top-k or sparse index and move full-vocabulary KL by
nats. A gate built on those numbers behaves like a bit-exactness test and rejects every
matrix-core kernel.

This gate measures what the model is actually used for. It teacher-forces both the candidate
profile and `strict` through committed gold answers, compares the gold tokens' log-probabilities
and long-retrieval answers, and treats strict-relative KL, top-1 and free-running generated-ID
equality as diagnostics that localize drift, never as the decision. Before trusting absolute
limits, it measures the reference's own one-ulp round-off envelope.

## How it works

**Corpus and teacher forcing.** Gold text is hand-written answers to the canonical category suite
(`benchmarks/prompts/quality-gate-gold-v1.jsonl`), plus a long-retrieval suite
(`benchmarks/prompts/qwen4exp-long-retrieval-v1.jsonl`) for long-context models. Neither arm's
own output defines the gold. Each arm runs its real generator path: prefill the chat prompt, then
feed the previous gold token so each logit row predicts the next gold token. A model adapter can
size prefill/decode steps to the known gold length (for example so a graph budget sees the
remaining decode steps) and reuse the resident session where the model requires it.

**Binding checks.**

| Check | Requirement |
| --- | --- |
| Gold-text likelihood | Mean delta NLL (candidate minus strict) `<= 0.005` nats/token overall (about 0.5% perplexity) and `<= 0.02` in every category. A candidate that beats strict passes by definition. |
| Task battery | Every predeclared task check that applies passes at least as many items as strict, minus at most one item or 2%, whichever is larger. Long retrieval must preserve or improve the number of correct gold answers versus strict. An answer counts only if the arm's argmax reproduces every token of its number. |
| Determinism and finiteness | Three identical repeats under the same schedule produce bit-identical logits, and every logit row is finite. |
| Ownership | Request/slot/row maps, token ownership, positions, masks, KV metadata, stateful ownership, graph metadata, sampling accounting and lifecycle are exact under dynamic scenarios; this is checked separately, not by the NLL tool. |

Strict-relative KL, top-1 agreement and generated-ID equality are reported as diagnostics. A large
KL from a small operator error usually means a discrete choice flipped; that is expected on hybrid
MoE models and is not a quality loss unless NLL or tasks move. Do not reject a candidate on
cross-arm output differences during arithmetic-changing screens; require identity only for strict
reproducibility or an explicitly exact rewrite.

**Operator gate stays separate.** Every kernel change is first compared with a float64 CPU
reference on the same quantized inputs within its precision class (FP32 reorder `<= 1e-5`, F16
`<= 2e-3`, BF16 `<= 8e-3`, integer MMQ with declared activation quantization `<= 1e-5` relative
L2), with shapes at 1, 7, 33 and 4,096 rows plus tile boundaries and ragged tails. The operator
gate runs every iteration; the model-quality gate runs at promotion to production.

**Measure the gate's own envelope.** Feed the strict reference a controlled perturbation smaller
than a quantization step (for example one BF16 ulp in one element of one prompt embedding row),
repeat with several seeds, and record mean/p95/max KL and top-1 flips over the same suites. If the
proposed absolute limits sit below that envelope, they cannot be a promotion bar. Choose between
a model-relative criterion and a likelihood/task criterion based on that measurement rather than
on an inherited constant.

## Why it fits the hardware and the model

Deep MoE models with recurrent and sparse-attention layers have many near-tie discrete choices.
Matrix-core kernels, chunked recurrences and grouped MoE paths legitimately change reduction order,
so the production path differs from strict in intermediate values even when every kernel passes
its float64 operator bound. On Qwen4-35B-A3B, a pure-FP32 reorder with `2.9e-7` relative error
measured 9.6-nat max KL, and llama.cpp's own output agrees with hipEngine strict on only about 95%
of top-1 tokens. NLL over hand-written gold text and retrieval accuracy are far less sensitive to
which expert nearly tied, while still moving when a real arithmetic defect accumulates. Measuring
the one-ulp envelope showed the old fixed KL and top-1 limits were below the reference's own
reproducibility, so they rejected every arithmetic change by construction.

## Results

- Qwen4-35B-A3B one-ulp control on gfx1151 (short suite: 18 prompts, 24 decode steps, 450 rows,
  five seeds; long suite: 100 rows): strict mean KL moved 7.3e-3 to 1.12e-2 on the short suite and
  9.1e-3 to 1.54e-2 on the long rows, with 11-17 of 450 and 2-6 of 100 top-1 tokens flipped. The
  previous fixed limits (mean KL `<= 1e-3`, top-1 `>= 99%`) were below that envelope.
- Qwen4-35B-A3B production vs strict: mean delta NLL +0.0009 nats/token, retrieval 16/16, two
  repeats bit-identical (reported on the model card). The routed-F16 candidate that had been
  rejected by the old gate was faster (4K prefill 546.6 to 705.9 tok/s, -22.6% wall) and sat just
  outside the control's worst short-suite mean KL, showing why the old rejection was not evidence
  of worse-than-round-off quality.
- NemoChonk W8/FP8 default vs BF16 strict on gfx1151: 3,267 combined gold tokens, delta NLL
  +0.00163 (limit +0.005), categories code -0.00026, general_en +0.00381, general_ja +0.00073,
  long_retrieval -0.00003, mixed_ja_en +0.00774 (limit +0.02); retrieval 16/16 on both arms;
  top-1 agreement 98.56% (diagnostic); all four structured-output/tool-schema probes returned
  named `NotImplementedError` refusals instead of silently running unconstrained.
- Muse-Glimmer-1.5-30B production vs strict on gfx1151: three repeats over 3,211 gold tokens with
  all live KV and full-vocabulary logit hashes matching strict, mean and per-category delta NLL
  zero, both arms 15/16 retrieval with the same missed span, 9,504 native and 87 HIP launches and
  no fallback.

## Tradeoffs and pitfalls

- The tool does not cover ownership or the full task battery; its report lists those under
  `not_covered`. Passing NLL and retrieval is not a complete production certificate.
- A `--limit` run is a harness smoke test, not a gate result.
- A candidate harness binding can silently run the wrong arm and report KL 0.0 (a long-context
  gate once lacked the candidate owner binding). Record candidate route engagement from inside the
  run and check that the intended route actually loaded.
- A comparator gap of more than 1% against llama.cpp on the same GGUF is a bug-hunt trigger, not a
  pass/fail gate.
- Re-run the model gate on the exact promotion candidate; a timing result alone cannot certify
  production quality, even if both outputs are identical.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine>), [Citation 2](<https://github.com/shisa-ai/hipEngine/blob/main/docs/EXECUTION-PROFILES.md>), [Citation 3](<https://github.com/shisa-ai/hipEngine/blob/main/scripts/quality_gate.py>)

## Related techniques

- [Teacher-logit KL / top-1 / PPL quality gate against stored top-k teacher log-probs](<./teacher-logit-kl-quality-gate.md>)
- [Golden-fixture and CPU-reference parity gates for every kernel](<./golden-reference-kernel-parity-gates.md>)
- [Teacher-forced accuracy against a reference implementation](<./teacher-forced-reference-accuracy.md>)
- [Teacher-forced, fixed-placement A/B for numerics-changing changes](<./teacher-forced-ab-decode-timing.md>)
- [Batching tests compare log-probs alone vs in a batch](<./batch-invariance-score-test.md>)
- [Per-position / long-window KL with domain breakdown and bootstrap CIs](<./position-bucketed-long-context-kl.md>)
- [Exactness gates for lossless weight codecs](<./lossless-codec-exactness-gates.md>)
- [Gap-ranked optimization loop with validated replay rankings (DUODISCOVER)](<./duodiscover-gap-ranked-optimization-loop.md>)
- [Cross-score published quants on one eval scale](<./cross-publisher-eval-scale-normalization.md>)

<!-- END GENERATED REFERENCES -->
