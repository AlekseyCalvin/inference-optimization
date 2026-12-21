---
id: public-route-benchmark-provenance-and-baseline-scoping
name: Benchmark through the public route, record resolved provenance, and scope historical baselines
category: methodology
secondary_categories:
  - serving-system
  - speculative
summary: "Benchmark the public API and record which backend, precision and draft depth actually ran.
  Compare with a historical baseline only when the hardware, model, prompts and generation budget
  match."
hardware:
  - Radeon Pro W7900 (gfx1100, 48 GB)
  - Radeon 8060S / Strix Halo (gfx1151, 120 GiB unified memory)
hardware_features:
  - public LLM generation route
  - resolved backend/quantization/execution-profile fields
  - artifact provenance collection
model_features:
  - Muse Glimmer 1.5 packed fractional_q4 target + DFlash2 assistant
  - Muse Glimmer 1.5 UD-Q4_K_XL target + Q4_K_M assistant
  - adaptive speculative candidate depth
  - committed-token prompt lookup counters
models:
  - Muse Glimmer 1.5 30B (packed INT4 + DFlash2)
  - Muse Glimmer 1.5 30B (UD-Q4_K_XL + Q4_K_M)
bottleneck: other
related:
  - fair-cross-engine-benchmark-config
  - serving-throughput-accounting-rules
  - speculative-benchmark-normalization
  - steady-state-median-step-reporting
  - ledger-audit-against-receipts
  - perf-regression-check-per-gpu-baselines
projects:
  - project: hipengine
    status: default
    date: 2026-12-20
    result: "W7900 gfx1100 Muse Glimmer 1.5 diagnostic through public generate_detailed and generate_speculative_detailed: report recorded resolved_backend hip_gfx1100, quant fractional_q4, kv_dtype bf16 constant, provider candidate_budget 7 (packed; GGUF 4), lookup_forwards/lookup_accepted and 30/30 exact per-format outputs; packed DFlash2 70.48 versus GGUF 51.00 transitions/s; historical 21.30 tok/s Gate B baseline scoped by backend hip_gfx1151 + default model/draft paths + default suite + max_prompts unset + max_tokens 512 and left unset on W7900"
lineage:
  origin: Built in hipEngine's Muse Glimmer DFlash benchmark after an earlier harness timed a manually constructed provider/session instead of the public route and hardcoded backend, quantization, KV dtype, candidate budget and a historical 8060S baseline. The rewritten diagnostic calls the public LLM generation methods, reads resolved fields and provider counters after warming both routes, and only attaches the historical Gate B comparator when the backend string, default model/draft paths, default suite, unset max_prompts and 512-token budget match.
  credit:
    - shisa-ai/hipEngine contributors
  confidence: high
  source_urls:
    - https://github.com/shisa-ai/hipEngine
    - https://github.com/shisa-ai/hipEngine/blob/main/scripts/muse_glimmer_dflash_bench.py
    - https://github.com/shisa-ai/hipEngine/blob/main/tests/test_unit_muse_dflash_bench.py
    - https://github.com/shisa-ai/hipEngine/blob/main/hipengine/benchmark/provenance.py
    - https://github.com/shisa-ai/hipEngine/blob/main/benchmarks/EXPERIMENTS.md
---

## What it does

A benchmark script can be faster than the engine it claims to measure. Two failure modes showed up
in the Muse Glimmer DFlash diagnostic:

1. **Timing a parallel construction instead of the production route.** The old harness built a
   generator and attached a speculative provider by hand. A discarded attempt assigned a session on
   the scheduler wrapper, so the reported numbers could describe a different session/provider than
   the one `hipengine.LLM` would resolve. The rewrite constructs `LLM(...)` and calls
   `generate_detailed` / `generate_speculative_detailed`; the provider and counters are read from
   the attached object after warming both routes.
2. **Hardcoding metadata and a historical gate.** The old report stamped `hip_gfx1151`,
   `gguf_q4_k_m`, `f16/f16`, `candidate_budget=4` and applied the llama.cpp Gate B target
   (`21.300 tok/s`) regardless of the host, model format or token budget. The rewrite reads
   `resolved_backend`, `resolved_quant`, `resolved_execution_profile`, the provider's
   `candidate_budget` and device name from the run, records the known BF16 KV dtype constant and
   lookup counters, and sets the historical target and `beats_gate_b` only when the `comparable`
   predicate matches: backend string `hip_gfx1151`, exact default GGUF model/draft `Path`s,
   `args.suite == DEFAULT_SUITE`, `max_prompts` unset and `max_tokens == 512`.

The result is an artifact whose provenance, counters and comparator scope describe the run that
actually executed.

## How it works

- **Construct through the public API.** Use
  `LLM(model=..., draft_model=..., max_sequence_length=..., speculative_provider='dflash',
  speculative_candidate_budget=None, speculative_adaptive_depth=..., prefix_cache='off')`, warm
  both plain and speculative routes once, then read the attached
  `_text_generator._speculative_provider` for the target generator and counters. Pass `None` for the
  candidate budget so the registered provider default (7 for packed INT4, 4 for GGUF in this
  example) is used rather than a hardcoded CLI default. Always close the public `LLM` object in a
  `finally` block.
- **Record resolved provenance, not constants.** Collect device name, `resolved_backend`,
  `resolved_quant`, `provider.candidate_budget`, timing protocol, warmup count, repetitions and
  the actual command; write `resolved_execution_profile` at the artifact top level alongside the
  provenance block. `kv_dtype` is passed as the known `"bf16"` constant for both routes, not read
  from the run. Record the counters the decision depends on: proposed, accepted, committed,
  target forwards, draft forwards, `lookup_forwards`, `lookup_accepted`, acceptance and depth
  summary. Reset counters before each speculative timed run and do not fold warmup into the
  result.
- **Validate the harness itself.** A unit test fakes the public `LLM` and provenance collector and
  asserts the report carries the provider's candidate budget, resolved quant/backend, BF16 KV,
  device name, lookup counters, transition-normalized throughput, `beats_gate_b: None` when the
  run is not comparable, and that `close()` was called. This catches a harness that silently falls
  back to a different provider or drops a new counter.
- **Scope the historical comparator.** Compute the exact `comparable` predicate used by the
  script: `resolved_backend == 'hip_gfx1151'`, model and draft paths equal the default GGUF paths,
  `args.suite == DEFAULT_SUITE`, `not args.max_prompts`, and `args.max_tokens == 512`. It does not
  check device name, repeats, max_context, candidate budget or adaptive-depth mode, so describe
  it as a backend/path/suite/budget scope rather than a full host check. Set `gate_b_target_tok_s`
  and `beats_gate_b` only when that predicate is true; otherwise emit `None` and a note that the
  historical baseline is not a comparator for other devices or checkpoints. This is report
  scoping, not engine dispatch: never key model routing on the benchmark's comparator.
- **State the timing boundary and exactness gate.** Report both
  `sum(generated) / sum(decode wall)` and transition-normalized
  `(sum(generated) - requests) / sum(decode wall)` to mirror the competitor's boundary, note the
  per-cycle result readback synchronization, and keep per-prompt greedy ID equality between
  speculative and plain generation as the correctness gate. Mark the artifact `status: diagnostic`
  and `performance_claim: false` until a retained rollup attaches correctness and provenance.

## Why it fits the hardware and the model

The same Muse Glimmer benchmark runs on gfx1100 W7900 and gfx1151 Strix Halo, with GGUF and packed
INT4 checkpoints, BF16 target KV, and either fixed or adaptive candidate depth. Each combination
has different weights, memory footprint and optimal depth, so a hardcoded hardware/quant/depth
label is guaranteed to misdescribe some runs. The packed route's DFlash2 advantage also depends on
which checkpoint and token budget ran; applying the old 8060S llama.cpp gate to a W7900 packed
diagnostic would turn a scoped historical comparison into a false claim.

Benchmarking through the public route matters because the route owns provider registration,
adaptive depth, prefix-cache policy and session attachment. The resolved provenance and counters
make the artifact auditable after the run, and the exactness gate prevents a fast but divergent
speculative path from being reported as a win.

## Results

W7900 (`gfx1100`), Muse Glimmer 1.5, `scripts/muse_glimmer_dflash_bench.py --max-context 4096
--max-tokens 48 --repeats 3` on the ten-prompt suite, warm, prefix reuse off:

| Field / measurement | Result |
|---|---|
| Resolved backend / quant / KV | `hip_gfx1100` / `fractional_q4` / BF16 |
| Provider candidate budget | 7 (packed route default; adaptive depth enabled); GGUF route default 4 |
| Exact greedy ID equality | 30/30 requests per format (packed and GGUF each match their own plain generation) |
| Packed INT4 DFlash2 / plain | 70.48 / 31.85 transitions/s |
| GGUF UD-Q4_K_XL + Q4_K_M DFlash2 / plain | 51.00 / 35.54 transitions/s |
| Historical 21.30 tok/s Gate B comparator | left unset on W7900 packed run; retained only for the original 8060S/model/suite/512-token inputs |

The two formats produce different sequences because they have different weights; the cross-format
comparison does not isolate a kernel change. The harness unit test passes, and the artifact records
the actual device and `resolved_execution_profile` at the top level alongside the provenance block.

## Tradeoffs and pitfalls

- **Reading the attached provider is private-API access.** The diagnostic reads
  `_text_generator._speculative_provider` after warming the public route. Keep that access in the
  benchmark (not the engine), assert the expected shape in a unit test, and close the `LLM` object
  in `finally` so a changed internal layout fails loudly instead of reporting zeros.
- **Warming through the public route is part of the measurement setup.** Warm both plain and
  speculative routes before reading counters, then reset counters per timed speculative run. A
  harness that warms one route and times another can hide provider or kernel initialization in the
  wrong arm.
- **Do not construct a provider manually for headline numbers.** The manual path can drift from
  the registered provider, adaptive-depth policy or session ownership. Use the public constructor
  and read what it resolved; the extra wrapper cost is what production pays.
- **Historical baselines are scoped by inputs, not vibes.** A Gate B threshold from an 8060S
  llama.cpp run does not compare against a W7900 packed INT4 run with a different draft model,
  suite or token budget. Emit `None`/not-comparable rather than a boolean that implies a win.
- **Exactness and provenance are part of the result.** A fast number without per-request greedy
  equality, resolved device/format, KV dtype and timing boundary is a diagnostic at best; keep
  `performance_claim: false` until a retained rollup attaches both.
- **Counters have different meanings across routes.** Lookup forwards are a subset of draft
  proposals, not a replacement for draft forwards; record both so acceptance economics remain
  interpretable. Cross-format timing differences include weight differences and are not a kernel
  A/B.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine>), [Citation 2](<https://github.com/shisa-ai/hipEngine/blob/main/scripts/muse_glimmer_dflash_bench.py>), [Citation 3](<https://github.com/shisa-ai/hipEngine/blob/main/tests/test_unit_muse_dflash_bench.py>), [Citation 4](<https://github.com/shisa-ai/hipEngine/blob/main/hipengine/benchmark/provenance.py>), [Citation 5](<https://github.com/shisa-ai/hipEngine/blob/main/benchmarks/EXPERIMENTS.md>)

## Related techniques

- [Fair cross-engine benchmark configuration pitfalls](<./fair-cross-engine-benchmark-config.md>)
- [Serving benchmark accounting: one timing boundary, separate counts, labeled evidence](<./serving-throughput-accounting-rules.md>)
- [Normalize speculative-decoding benchmarks for acceptance luck](<./speculative-benchmark-normalization.md>)
- [Report steady-state median step, excluding graph-capture steps](<./steady-state-median-step-reporting.md>)
- [Audit the experiment ledger against primary result receipts](<./ledger-audit-against-receipts.md>)
- [Quick perf regression check against per-GPU baselines](<./perf-regression-check-per-gpu-baselines.md>)

<!-- END GENERATED REFERENCES -->
