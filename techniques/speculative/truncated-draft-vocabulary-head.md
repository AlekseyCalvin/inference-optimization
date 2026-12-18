---
id: truncated-draft-vocabulary-head
name: Calibrated truncated draft vocabulary head
category: speculative
secondary_categories:
  - sampling
  - quant-calibration
summary: Compute draft logits over only ~40-65K token ids instead of the full 248,320-row lm_head,
  chosen as a BPE-id prefix (pocket-engine), from corpus counts plus a BPE prior (q4x), from teacher
  probability mass (qfnx) or from the model's own outputs (HyperQwen); it cuts draft head cost
  several-fold while verification still uses the full head, so output stays exact, but any token
  outside the list is a guaranteed rejection, which cost HyperQwen about 45% of Russian throughput
  with an English/Danish/code list.
hardware:
  - RTX 5090 (sm_120a)
  - RTX 3090 (sm_86)
  - 2x RTX 3090 (sm_86)
  - Apple M5 Ultra
hardware_features:
  - INT8 mma.sync subset GEMV with fused per-CTA argmax/top-16 (q4x)
  - row gather into a compact matrix at load (qfnx)
model_features:
  - 248,320-token vocabulary
  - MTP head sharing the main lm_head
  - small block drafter (DFlash2) whose head dominates its cost
  - BPE ids roughly frequency-ordered
models:
  - Qwen3.5-9B
  - Qwen3.8-27B
  - Qwen4-35B-A3B
  - Qwen3.8-Flash-Next
  - Nanbeige4.3-3B
  - Mistral-5-Nano-95B-A7B
  - Mistral-5-Flash-422B-A24B
bottleneck: memory bandwidth
related:
  - "cuda-graph-draft-loop"
  - native-mtp-chained-self-speculation
  - dflash-block-diffusion-drafter
  - fused-sharded-draft-head-topk
  - screened-lm-head-exact-argmax
  - retrained-mtp-head-override
  - exact-speculative-rejection-sampling
  - temperature-matched-stochastic-drafting
  - lm-head-embedding-requant
projects:
  - project: q4x
    status: default
    date: 2026-12-11
    result: "The 40,960-row MTP head shrank from 85 to 41.25 MiB at load. Five-step drafting was reported at 1.82–1.94 ms versus 2.01 ms across the optimization pass."
  - project: pocket-engine
    status: default
    date: 2026-10-13
    result: draft step was 13.5 ms vs 11.2 ms plain decode with the full head (2 GB read per step on
      9B); with the 65,536-id prefix the MTP commit shipped Qwen3.5-9B on an RTX 5090 at 152 tok/s
      single request vs 85, and 1,274 vs 917 tok/s at 16 in flight
  - project: q4x
    status: default
    date: 2026-12-03
    result: held-out coverage 99.86%, teacher top-1 coverage 97.14% vs 94.19% for the pure BPE top-40K
      prefix (17.3M corpus tokens)
  - project: qfnx
    status: default
    date: 2026-12-08
    result: draft_mass 0.99938; MTP-1 teacher-forced acceptance 89.16%; 4-draft chain 1.66-2.30 ms on 2x
      RTX 3090 (the test machine)
  - project: "other:sm52-llama-cpp"
    status: adopted
    date: 2026-12-10
    result: "3x GTX TITAN X (sm_52), Qwen4-35B-A3B UD-Q4_K_XL (248,320 vocab): 40,960-row contiguous
      Q6_K output_mtp.weight (68.8 MB) explicitly pinning all 33 special tokens + all 518 UTF-8 0xD7
      Hebrew byte-BPE tokens + top-40.4K BPE ranks cut draft lm_head compute 5.7x (1.56 -> 0.27 ms;
      0.241 ms with Planar Q6_K) and PCIe D2H 6x (993 -> 164 KB), lifting Hebrew decode +10.9%
      (49.48 -> 53.7-54.9 tok/s) with 100% greedy bit-exactness"
  - project: other:hyperqwen
    status: default
    date: unknown
    result: "Qwen3.8-27B on one RTX 3090, single stream: 93 / 99 -> 107 / 109 tok/s from recounting the
      list over the model's own outputs (coverage 92% -> 97.5%, code 83% -> 96%)"
  - project: nbx
    status: default
    date: 2026-12-09
    result: "Nanbeige4.3-3B (166K vocab), RTX 3090 at 230 W: draft head 419 MB (Q6_K 166K) -> 85 MB
      (Q4_0 49K, 4.9x smaller); coverage 98.96% code, 94.79% prose, 94.00% tool XML, 85.19% Chinese;
      with W4 drafter cut spec step 10.58 -> 9.71 ms, 4-case greedy avg 240.1 -> 253.7 tok/s
      (512/512 exact). Critical pitfall: contiguous BPE-prefix truncation (65K/98K/131K) collapsed
      avg 240 -> 174-178 tok/s because Nanbeige places ASCII/digits/punctuation/common CJK single-char
      tokens at high IDs (152,343..156,500); explicitly pinning that high-ID range + specials solved it"
  - project: m5x
    status: default
    date: 2026-12-17
    result: "Apple M5 Ultra (Metal 4.1), 262,144-vocab Tekken v15 Mistral-5-Flash-422B --turbo: 65,536-row QH4 shortlist beat 32,768-row shortlist (2.29-2.35 vs 2.19 tok/step, 84.4 vs 83.4 tok/s) despite reading +520 MB more per 5-step draft, because technical prose hits 262K BPE ranks 32K-65K ~4% of the time; always quantize shortlist head to QH4 even in Q8_0 mode (raw BF16 shortlist bug collapsed Q8 MTP to 1.00 tok/step)"
lineage:
  origin: FR-Spec (frequency-ranked draft vocabulary, arXiv 2502.14856) for the idea; syv-ai/HyperQwen
    (maintainer mhenrichsen) for the 40,960-id calibrated MTP draft head on Qwen3.x, which q4x and
    qfnx reused. Strata's qwen4-opt fork also used a ~40.5K draft head for native MTP. pocket-engine
    applied a plain id prefix 'FR-Spec style' on its own.
  credit:
    - FR-Spec authors
    - syv-ai / mhenrichsen (HyperQwen)
    - "@oluwaphilemon1 (tweet that surfaced HyperQwen)"
    - "@superalesha / alesha-pro (Strata fork)"
    - pocket-engine, q4x and qfnx agents
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2502.14856
    - https://github.com/syv-ai/HyperQwen
    - https://github.com/syv-ai/HyperQwen/blob/main/docs/optimizations.md
    - https://github.com/syv-ai/HyperQwen/issues/196
    - https://github.com/syv-ai/HyperQwen/issues/411
    - https://x.com/oluwaphilemon1/status/2109830882404057588
---

## What it does

Qwen3.x and Qwen4 have a 248,320-token vocabulary. Every draft token from an MTP head or a small block drafter
ends in a GEMV over that whole lm_head: about 1.3 GB in int8 on Qwen3.8-27B, about 2 GB read per step on
Qwen3.5-9B in pocket-engine's bf16 case. For a drafter that is otherwise one layer, the head is most of the cost,
and the drafter runs it once per draft position, sequentially.

A draft only has to be a good guess; the target model verifies every token against its own full head. So the
drafter can score only a shortlist of ids that covers almost everything the model actually emits. Tokens outside
the list can never be drafted: each one is a certain rejection that also ends the chain, but the output is still
exactly what the target would produce.

## How it works

The head is the same weight matrix restricted to a subset of rows, so there are two decisions: which ids, and how
to compute over them.

**Choosing ids.** The four projects used four rules:

| Project | Rule | Size | Coverage |
|---|---|---:|---|
| pocket-engine | first N rows of lm_head (BPE ids are roughly frequency-ordered); 32K tried first | 65,536 | not measured |
| q4x | count corpus tokens (90/10 deterministic train/held-out split by chunk); reserve up to 24,000 ids (60% of budget) from Qwen4's BPE merge-rank order as a prior, fill the rest by corpus frequency with ties broken by BPE rank; always add all single-byte tokens and every special id (>= 248,044) | 40,960 | held-out 99.86%, teacher top-1 97.14% |
| qfnx | accumulate the full-vocabulary teacher probability per id over calibration data, sort by mass, keep the top 40,960 plus special ids, store as an ascending list | 40,960 | 99.938% of teacher mass |
| HyperQwen | count tokens over the model's own generated outputs (5.4M tokens) instead of web text | 40,960 | 97.5% of generated tokens (96% on code) |
| nbx | corpus-calibrated shortlist plus pinned high-ID single-character base range (`152,343..156,500`) and special control tokens (`166,096..166,144`), gathered into a compact `Q4_0` head (`85 MB` vs `419 MB` `Q6_K`) | 49,152 | 98.96% code, 94.79% prose, 94.00% tool XML, 85.19% Chinese |

**Computing over them.** pocket-engine needs nothing new: the first 65,536 rows are a prefix of the existing
matrix, so the draft GEMV just runs with fewer rows and costs no extra memory. For an arbitrary id list there are
two options. qfnx gathers the chosen rows into a compact matrix at load time and remaps the draft argmax index to
the global id (`draft_vocab_ids[raw_id]`). q4x keeps the Q8 rows and runs subset GEMV kernels that read only listed
rows (`gemv_q8r_subset`, later an INT8 `mma.sync` version, `gemv_q8r_subset_mma_t8`, and one with a fused per-CTA
argmax or top-16, `gemv_q8r_subset_mma_argmax_t8`), then maps back through the list. HyperQwen slices the rows out
of the already int8-quantized lm_head and stores them as `mtp.draft_lm_head.*` with a vLLM patch that makes the
drafter use them; a compact copy costs 2,560 B per row on Qwen3.8-27B. Requantizing the 850 MB bf16 drafter to
int8 or GPTQ-int4 together with the 40K head brought a draft from about 3 ms to about 0.5-1 ms.

## Why it fits the hardware and the model

Draft steps are sequential and small, so they are bound by reading weights. Cutting the head from 248,320 to 40,960
rows cuts that read about 6x, which is why q4x's blueprint priced the draft head at 5-6x faster. The model property
that makes it work is a heavy-tailed output distribution: a few tens of thousands of ids cover 97-99.9% of what a
model emits in a given language and domain. The trick does not apply to the target's own head (it must stay exact)
and pays little when the head is a small share of the drafter's cost.

## Results

**pocket-engine** (Qwen3.5-9B, RTX 5090, 2026-10-13). After CUDA graphs, MTP steps still ran slower than plain
decode, 13.5 ms against 11.2 ms, because the draft's full-vocabulary output layer read about 2 GB per step. The
agent restricted drafts to the first 32K and then 65,536 ids. The MTP commit (`[revision omitted]`) that shipped this, along
with state-slot verification and the 96-row verify cap, reported one request at 152 tok/s instead of 85 and 16 in
flight at 1,274 instead of 917; the share due to the truncated head alone was not measured separately. A
calibrated 32-40K list was planned but not built.

**HyperQwen** (Qwen3.8-27B, one RTX 3090, single stream, 8-prompt protocol, two sampling settings per cell):
the full bf16 MTP drafter with full head made MTP-3 slower than MTP-2 (each extra draft about 3 ms). With an int8
drafter, the 40K head and fp16 state, MTP-4 reached 78 / 99 tok/s against 66 / 79 for shipped MTP-2. Recounting
the list over the model's own outputs moved 93 / 99 to 107 / 109 tok/s, tokens per step 2.6 / 2.6 to 2.9 / 2.9,
first-position acceptance 69% / 70% to 74% / 74%. Coverage went from 92% (83% on code) with the web-text list to
97.5% (96% on code).

**q4x** (Qwen4-35B-A3B, 2x RTX 3090). The corpus-plus-prior list covered 99.86% held-out and 97.14% of teacher
top-1 tokens, against 94.19% for a pure first-40K BPE prefix. With the fused subset kernels the DFlash2 draft took
about 1.45 ms.

**qfnx** (Qwen3.8-Flash-Next 177B, 2x RTX 3090 + CPU). The teacher-mass list holds 99.938% of teacher probability;
MTP-1 teacher-forced acceptance is 89.16%, and a 4-draft chain costs 1.66-2.30 ms.

**nbx** (Nanbeige4.3-3B 166K vocab, RTX 3090 at 230 W). Gathering 49,152 calibrated rows into a compact `Q4_0` draft
head cut the draft `lm_head` 4.9x (`419 MB` `Q6_K` 166K -> `85 MB` `Q4_0` 49K) while covering 98.96% code, 94.79%
prose, 94.00% tool XML, and 85.19% Chinese. Paired with `NBX_DFLASH_W4=1`, spec step dropped from 10.58 to 9.71 ms and
4-case greedy average rose from 240.1 to 253.7 tok/s (`333.5` code, 512/512 exact).

### Repack only the draft rows at load time

q4x gathers the chosen rows from a Q8_0 output head. With MTP and no DFlash2, dequantize four
32-value blocks at a time, find the maximum absolute value across those 128 weights and repack them
as signed four-bit values with one FP16 scale. At width 2,048 each row goes from 2,176 to 1,056 bytes.
This saves 218.75 MiB of logical reads over five full scans of the draft head. Actual DRAM traffic
depends on caching.

Keep the full target projection unchanged. The acceptance test needs the probabilities produced by
the repacked draft head. In q4x the Q8 fallback allows a matched comparison. Timing also changed with
graph chaining and index reuse, so measure draft time and acceptance separately.

## Tradeoffs and pitfalls

- **The list is language- and domain-specific, and misses are expensive.** HyperQwen's list (English, Danish,
  Python, model outputs) holds 3 of 55,328 Han ids and 1 of 18,580 Cyrillic ids. On Chinese output it covered about
  5.4-8% of tokens and mean acceptance fell to 1.06 (35.5 tok/s, against 2.23 and 80.6 tok/s with
  `MTP_DRAFT_VOCAB=0`, the full head). On Russian it cost about 45% of throughput (55.2 vs 102.8 tok/s). Appending the Cyrillic script (59,539
  rows) recovered 101.5 tok/s. For traffic outside the list's corpus, start with the full head or rebuild the list
  from that traffic, and measure per-script coverage (`build_draft_vocab.py --stats`).
- **Count what the model says, not what people write.** HyperQwen's switch from web text to model outputs was worth
  about 10% single-stream on its own; q4x's teacher top-1 coverage (97.14%) is the number that predicts acceptance,
  not raw corpus coverage (99.86%).
- **A BPE prefix is a weak default.** It covered 94.19% of q4x's teacher top-1 tokens against 97.14% for the
  calibrated list; it is fine as a zero-effort first step.
- **Not free on all traffic.** On HyperQwen's English test the full head was a consistent 2% slower than the shipped
  list on the maintainer's box and inside noise on the reporter's, so the truncation is a small win where it fits and
  a large loss where it does not.
- **Always include byte, single-character fallback, and special tokens — and check where they live in the ID space.**
  q4x forces all single-byte tokens and every special id into the list so control tokens and byte fallback stay
  draftable. On tokenizers like Nanbeige4.3-3B's, single-character base tokens do not live at the bottom of the ID
  table: they sit in a high-ID block (`152,343..156,500`) alongside special control tokens (`166,096..166,144`), so
  naive low-ID or frequency-only shortlists silently drop rare punctuation, XML delimiters, and fallback characters
  unless those high-ID ranges are pinned explicitly.
- **Record conflicts.** One q4x record says its list came from the model's own generations (99.4% coverage); the
  repo's `build_draft_assets.py` counts a text corpus with a BPE prior, which is what this page describes. HyperQwen's
  script docstring describes an older list (8.8M tokens, 95% held-out) than its docs (5.4M model-output tokens, 97.5%).
- **Per-adapter lists would beat one list.** pocket-engine noted that a calibrated list per LoRA adapter would beat a
  fixed id prefix; not built.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [FR-Spec: Accelerating Large-Vocabulary Language Models via Frequency-Ranked Speculative Sampling](<https://arxiv.org/abs/2502.14856>)
- [syv-ai/HyperQwen](<https://github.com/syv-ai/hyperqwen>) — [Citation 1](<https://github.com/syv-ai/HyperQwen>), [Citation 2](<https://github.com/syv-ai/HyperQwen/blob/main/docs/optimizations.md>)
- [Draft vocabulary: the shipped 40,960-id list covers ~23% of the model's real output tokens (5-8% on Chinese prose) — MTP acceptance collapses to 1.06 tok/step](<https://github.com/syv-ai/HyperQwen/issues/196>)
- [Draft vocabulary: Cyrillic numbers on vLLM 0.32 — shipped list costs ~46% of RU throughput; a whole-script Cyrillic variant (59,539 ids) ties the full head](<https://github.com/syv-ai/HyperQwen/issues/411>)
- [Post by @oluwaphilemon1](<https://x.com/oluwaphilemon1/status/2109830882404057588>)

## Related techniques

- [CUDA-graph the draft model / MTP draft loop](<./cuda-graph-draft-loop.md>)
- [Native MTP-layer self-speculation chained for multiple drafts](<./native-mtp-chained-self-speculation.md>)
- [DFlash/DFlash2 block-diffusion drafter](<./dflash-block-diffusion-drafter.md>)
- [Fused and vocab-sharded draft-head argmax/top-k reduction](<./fused-sharded-draft-head-topk.md>)
- [Low-precision screened lm_head with exact rescoring of survivors (Q80P bit-planes, INT8 screen)](<../sampling/screened-lm-head-exact-argmax.md>)
- [Override the native MTP head with retrained multi-step-rollout weights](<./retrained-mtp-head-override.md>)
- [Exact speculative sampling (min(1,p/q) accept, residual resample)](<../sampling/exact-speculative-rejection-sampling.md>)
- [Temperature-matched probabilistic draft sampling](<../sampling/temperature-matched-stochastic-drafting.md>)
- [Output head and embedding requantization at load](<../quant-weights/lm-head-embedding-requant.md>)

<!-- END GENERATED REFERENCES -->
