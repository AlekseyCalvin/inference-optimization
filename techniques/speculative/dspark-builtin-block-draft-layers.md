---
id: dspark-builtin-block-draft-layers
name: DeepSeek DSpark built-in draft layers for speculative decoding
category: speculative
secondary_categories:
  - moe
  - serving-system
  - sampling
summary: Run the 3-layer DSpark draft stack shipped in the DeepSeek-V4.1 checkpoint (5-token block
  plus a Markov head and a confidence head) and verify the block in one target pass; it pays on
  all-GPU boxes (1.4-1.7x on code on one MI325X, 18.3 -> 26.0 tok/s/session on 8x V100) and loses
  when experts live on the CPU, because verify cost grows with the union of the block's experts.
hardware:
  - AMD Instinct MI325X (gfx942, 256 GiB HBM3E)
  - 8x V100-SXM2-32GB (sm_70), DGX-1 NVLink2
  - 2x RTX 3090 (sm_86) + i7-12700K + 128 GB DDR4-3200 (rejected)
  - RTX 3090 + CMP 170HX aux GPU
  - Apple M5 Ultra (80-core GPU, 512 GiB unified memory, Metal 4.1)
hardware_features:
  - MFMA with verify positions as columns
  - CUDA/HIP graph replay
  - FP4 E2M1 GEMV
  - Metal 4.1 concurrent compute encoder
model_features:
  - DSpark / MTP draft layers shipped as mtp.* tensors (3 window-only layers, 128 experts top-3,
    5-token block, rank-256 Markov head, confidence head)
  - MoE 384 routed + 1 shared per layer, top-6, 40 layers
  - expert union grows with block size
models:
  - DeepSeek-V4.1-Flash-1017
  - DeepSeek-V4.1-Flash-1214
bottleneck: memory bandwidth
related:
  - native-mtp-chained-self-speculation
  - verify-on-multitoken-decode-kernels
  - verify-pass-expert-gemv-tuning
  - mtp-head-expert-placement
  - cost-model-per-step-draft-length
  - confidence-early-stop-drafting
  - speculation-on-off-governor
  - exact-speculative-rejection-sampling
  - cuda-graph-draft-loop
  - speculation-upside-oracle
  - prompt-lookup-ngram-drafting
  - equalize-verify-tokens-across-dp-gpus
  - on-gpu-hadamard-lloyd-max-load-quant
  - verify-consensus-singleton-tail-pruning
projects:
  - project: dsx
    status: opt-in
    date: 2026-10-18
    result: "one MI325X: code 1.4-1.7x (3.0-4.0 drafts/pass, one request 168 tok/s vs 104-116), math
      1.2-1.4x, explanation/translation 1.0-1.2x, short story 0.94x; KL 0.049 -> 0.056 from demoted
      experts"
  - project: dsx
    status: default
    date: 2026-10-25
    result: "one MI325X, 4 coding sessions: 67.2 -> 101.8-107.7 tok/s per session; 1 session 246.4; 8
      sessions 60.7 per session (485.8 aggregate)"
  - project: dsx
    status: rejected
    date: 2026-10-22
    result: 2/3/4-token verify 51/69/77 ms vs a 33 ms step (1.55/2.08/2.34 steps); loses to --defer-rank
      3 (26.7 ms/token)
  - project: dsx
    status: rejected
    date: 2026-11-24
    result: on the test machine (2x3090 + CPU experts) code tasks 7-12% slower with --dspark; KL changed
      even with --dspark off (0.1659 vs 0.1609); sent back
  - project: dsx
    status: opt-in
    date: 2026-12-03
    result: "RTX 3090 (210 W) main + CMP 170HX aux: code +7.0% (42.4 -> 45.4 tok/s), prose -0.8%; on the
      test machine still 5-8% slower and rarely drafted"
  - project: volta
    status: default
    date: 2026-10-21
    result: "8x V100, greedy, 64 sessions: code k=3 18.3 -> 26.0 tok/s/session (3.23 tokens/pass); prose
      k=1 17.5 -> 17.9; 8 sessions code k=5 28.9 -> 82.6"
  - project: dsx-metal
    status: default
    date: 2026-12-14
    result: "Apple M5 Ultra (512 GiB), DeepSeek-V4.1-Flash-1214: lossless 51.9 -> 100.0 tok/s direct coding (3.59 tok/step), 187.2 peak Pi Buckyball; --turbo (QH4+QH25+Swift 0.90) 87.5 -> 145.6 tok/s direct coding, 149.4 tok/s verify (4.27 tok/step), 245.7 peak Pi Buckyball; quantizing 1.2 GiB MTP MoE to QH2 dropped acceptance 4.31 -> 2.91 tok/step (reverted)"
lineage:
  origin: DeepSeek's DSpark draft scheme, shipped as mtp.* layers in the DeepSeek-V4.1 checkpoints
    (paper arXiv 2607.05147) and served by DeepSeek's DeepInfer with confidence-scheduled
    verification. The dsx GPU ports and volta's integration are original to those projects; the dsx
    NVIDIA server port is an outside PR by butterwecksolutions (Christian Butterweck).
  credit:
    - DeepSeek
    - butterwecksolutions (Christian Butterweck)
    - JustVugg (colibri, acceptance guard and rollback list)
    - ryanzhou (MI300X stack, sampled proposals)
    - mw00 / @PeasantSmith (Project Maya, 'DSpark off until calibration shows >5%')
    - project contributors (dsx, volta)
    - Codex (MI325X agentic run)
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2607.05147
    - https://github.com/DeliciousBuding/mi308x-llm-lab/blob/master/deepseek-v4-flash/docs/PERFORMANCE.md
    - https://github.com/JustVugg/colibri
    - https://github.com/deepseek-ai/DeepInfer/blob/main/deepinfer/model_executor/layers/tilelang_ops/schedule_mtp_varlen.py
    - https://github.com/deepseek-ai/DeepInfer/blob/main/doc/inference_deployment_qa.md
    - https://github.com/mw00/project-maya
    - https://github.com/ryanzhou/deepseek-v4-flash-mi300x/blob/main/CORRECTNESS-20260815.md
    - https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017
    - https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/discussions/72
    - https://x.com/sciforium/status/2113835976258990380
---

## What it does

DeepSeek-V4.1-Flash ships its own drafter: three extra "DSpark" layers stored as `mtp.*` tensors in the official
checkpoint (shards 44-46, about 8 GB). Given a window of the main model's hidden states, they draft a block of 5
tokens in one pass; a Markov head adds a left-to-right bias, and a confidence head scores each draft. The main
model then verifies the newest token plus the 5 drafts in one pass. Three projects ran it on very different
machines, and the results split cleanly on one property: whether the experts a verify pass touches are in fast
GPU memory. On an all-HBM MI325X and on 8 NVLinked V100s it gives 1.2-1.7x on code and math. On the 2x3090
desktop where many experts run on the CPU from RAM, every version measured slower than plain decode.

## How it works

**The draft stack.** Three window-only attention layers, each with its own 128-expert MoE (top-3), read a window of
the main model's projected residual. In volta, that is the mean of the hyper-connection streams at main layers
37-39 (`vmean_hc`), projected and stored per slot as main tokens are accepted ("observe"). A draft pass embeds the
last accepted token plus noise/mask tokens for the block, runs block-bidirectional attention over the window and
the block, and decodes with the main model's head plus a rank-256 Markov head that adds a bias one position at a
time. The confidence head's outputs are available for scheduling.

**Verify.** The main model runs the 6 positions (newest token + 5 drafts) as one multi-token pass:

- dsx AMD (MI325X): decode-style weight streaming with the 6 positions as MFMA columns, routed experts grouped on
  the device, state committed only for the accepted prefix; verify and draft passes replay as graphs with the
  position read from device state. Tuning took verify from 40 to 18 ms (one k-unit in flight per wave in the expert
  kernel 19.8 -> 18.2 ms, k-split outputs zeroed by the grouping kernel, batched head). To make 6.5 GB of HBM room
  for the draft stack, 1,613 cold experts were demoted from MXFP4 to 3-bit.
- volta (8x V100): the draft runs as 3 extra layers after the main 40 through the same routing, NVLink exchange and
  8-way expert split, so no new parallel code was needed; draft experts are cb2 (about 0.7 GB per GPU in total).
  Rejected drafts are rewound.
- dsx NVIDIA PR #33: FP4 E2M1 GEMV kernels for the draft stack (`gemv_fp4_sel`), `accept_or_resample` (exact for
  a deterministic draft; sampled requests resample at the first rejection, so output follows the main model's
  distribution), per-session draft rings.

**When to draft.** Each project needed a policy, because a verify pass is never free:

- dsx AMD: below about 2 accepted drafts per pass, decode 15 tokens plainly, then probe again.
- volta: per-session draft count from recent acceptance (largest j <= k with p^j >= 0.35), see
  [confidence-early-stop-drafting](<./confidence-early-stop-drafting.md>).
- dsx PR #33 (reworked): draft only while the output runs along trigrams already seen in the prompt or output (two
  in a row, `COPY_RUN`); cut each draft at the prefix with the most expected tokens per verify-ms using the
  confidence head calibrated per position and bin against this machine's acceptance (the raw scores run
  overconfident; prior `sigmoid(logit)`); compare wall time per token with and without drafting every 256 copying
  tokens (retry the loser every 6 windows); after 30,000 copying tokens that never paid, leave the stack unloaded
  for 7 days and give its memory to experts. State lives in `dspark-control.json`. The draft stack (about 8.5 GB at
  32 resident draft experts, less at the default 16 of 128) goes on the aux GPU with the most room when it takes at
  most a quarter of it.
- dsx Codex MI325X agentic run: a per-step verification-row budget of 31 across sessions gives proposal lengths
  5/5/5/5/5/4/3/2 at 1-8 decoders; at 8 sessions, K5 hit a slow 32-row boundary, so the accepted prefix is
  shortened to K2.

**Sampling (Codex MI325X run).** Native-FP4 and 3-bit draft experts gave the same acceptance (0.31/0.26 vs
0.32/0.26 at chat/4K) and both lost to plain decode at T>0, which ruled out draft precision as the bottleneck. The
fix was to sample proposals q from the drafter and accept with `min(1, p/q)`, recovering from the residual
`(p - q)+`, instead of proposing the deterministic argmax. Sampling for top_p=1 requests moved to the GPU with a
30-unit logit cutoff. Prompt lookup was kept with "lookup6/context5" (require a longer preceding-context match
before verifying a 3-gram hit).

## Why it fits the hardware and the model

A verify pass of n tokens reads the union of the experts those tokens route to. For DeepSeek-V4.1 (top-6 of 384),
6 tokens touch 20.9 distinct experts per layer against 6.0 for one token (about 25 on MI325X counts), so verify
reads roughly 3.5-4x the expert bytes of one decode step. On an all-HBM box with spare bandwidth that is cheap
relative to 5 accepted tokens. With experts in host RAM computed by the CPU, the CPU's work grows almost linearly
with the union: dsx's CPU expert kernel fell from 79 GB/s at 1 token to 39 GB/s at 6 (it became compute-bound), and
a 6-token check cost 157 ms, about 5 normal tokens, needing 4 or more accepted drafts to break even while measured
acceptance was 1.1 per step. The draft stack also takes GPU memory that would otherwise hold experts (3.5 GB of
GPU1 in PR #33 on the test machine), which pushes more experts to the CPU and slows every token.

## Results

| Project / box | Conditions | Result |
|---|---|---|
| dsx AMD, one MI325X | greedy, 300 tokens | code 3.0-4.0 accepted/pass, 1.4-1.7x (one request 168 tok/s vs 104-116); math 1.2-1.4x; explanation/translation 1.0-1.2x; short story 0.94x (falls back). Pass 23-26 ms (draft 1.5, verify 18) vs 8.6 ms per plain token. KL 0.049 -> 0.056 from demoted experts |
| dsx Codex, one MI325X | 4 coding sessions, T>0, six-hour run | 67.2 tok/s/session (drafts and lookup off) -> 101.8-107.7 with sampled proposals; 1 session 246.4; 4 sessions 88.4-107.7 per session (353.8-430.7 aggregate); 8 sessions 60.7 (485.8 aggregate); gauntlet 198.2 s, median 106.5 per session |
| dsx Codex, same | K7 extension of the trained 5-token block | regressed to 119 aggregate; rejected |
| dsx Codex, same | 8 sessions K3 vs K2 | 236.9 vs 499.9 aggregate |
| volta, 8x V100 | greedy, 64 sessions, code | k=0/1/3/5: 18.3 / 21.7 / 26.0 / 25.0 tok/s/session (tokens/pass 1.00 / 1.88 / 3.23 / 4.21) |
| volta, same | 64 sessions, prose | k=0/1/3/5: 17.5 / 17.9 / 15.3 / 12.0 (tokens/pass 1.00 / 1.57 / 1.92 / 2.02) |
| volta, same | 8 sessions, code | k=0/3/5: 28.9 / 69.8 / 82.6; one session ~200 (data-parallel head) / 277 (head-parallel) |
| dsx desktop, 2x3090 + CPU experts | verify cost, 2026-10-22 | 2/3/4 tokens 51/69/77 ms vs 33 ms step; earlier 101/109 -> 55/~70 ms after moving verify onto decode kernels; needs >55-68% acceptance per draft before draft cost; loses to `--defer-rank 3` (26.7 ms/token, deferral applies only to 1-token passes); best case ~0-5% on 2-bit. The first full runs (2026-10-17, DSX Dev 1) measured a 6-token verify at 157 ms, 26 ms per token only if all 6 are accepted, against a measured acceptance of 1.1 per step |
| dsx PR #33 v1 on the test machine | 2x3090 + CPU experts | code 7-12% slower, prose same; changed results even with `--dspark` off |
| dsx PR #33 reworked on the test machine | same | 5-8% slower, rarely drafted |
| dsx PR #33 reworked | RTX 3090 (210 W) + CMP 170HX aux, A/B/A/B | code +7.0% (42.4 -> 45.4: refactor +7.4%, tests +12.4%, new function -0.5%); prose -0.8% (without copy gate -2.2% / -4.4%); 16 vs 32 slots prose +1.5%, code +2.3%; confidence cut code +2.8%, prose -0.1% |
| dsx-metal, Apple M5 Ultra (512 GiB) | DeepSeek-V4.1-Flash-1214, lossless + DSpark+Tree+N-gram | coding M=1 51.9 -> 100.0 tok/s direct coding (3.59 tok/step); reasoning 94.8 tok/s; Pi Buckyball 2-turn median 104.7 / peak 187.2 tok/s |
| dsx-metal, Apple M5 Ultra (512 GiB) | DeepSeek-V4.1-Flash-1214, `--turbo` (`QH4 + QH25 + Swift 0.90`), lossless MXFP4 MTP MoE + `QH4` 73K shortlist | coding M=1 87.5 -> 145.6 tok/s direct coding, 149.4 tok/s verify (4.27 tok/step); Pi Buckyball 2-turn median 111.6 / Turn 2 119.9 / peak 245.7 tok/s. Quantizing 1.2 GiB MTP MoE to `QH2` dropped acceptance 4.31 -> 2.91 tok/step (reverted) |

## Tradeoffs and pitfalls

- **Expert residency decides the sign.** Do not port DSpark to a box with CPU-resident experts expecting a gain;
  measure a 2-6 token verify against a decode step first ([speculation-upside-oracle](<../methodology/speculation-upside-oracle.md>)). colibri's +17% came from a
  disk-bound setup where batching is nearly free, and Project Maya's claimed 50 tok/s on 2x3090 used a 115 GB IQ1_S
  quant that fits in RAM with a 4.3 GB drafter matched to it; neither transfers.
- **Memory.** 6.5 GB of HBM on MI325X (paid with 3-bit cold experts and higher KL), 8 GB in the Codex run, 3.5 GB
  of GPU1 on the test machine. The draft weights are not in the 2-bit GGUF; `dsx fetch-mtp` downloads only the `mtp.*` shards
  with SHA-256 checks. The first AMD loader opened the whole official checkpoint; fixed to open only shards 44-46.
- **Opt-in must be inert.** PR #33 v1 changed results with `--dspark` off (small multi-token GEMVs switched to
  `gemv_q8r4` by default without a bit-identity proof); the rework keyed that on `draft > 0`.
- **Session cache consistency.** A stop token inside an accepted draft left the KV two tokens ahead of the session
  cache; emit before keep.
- **Load failures.** A failed load could segfault through a detached prefault thread over a dropped mmap; the rework
  joins the thread on drop. A failed load also left `q8r4` on, so prefill chunks of 2-8 tokens ran with DSpark's
  numerics.
- **Persistent auto-disable surprises users.** The reworked PR writes `dspark-control.json` and can switch DSpark
  off for 7 days even though `--dspark` was given, logged only at info level.
- **fetch-mtp** had a path-traversal issue and a silent SHA skip in v1; the non-CUDA build was broken.
- **Determinism.** On MI325X the output equals plain greedy only up to the first near-tie (nondeterministic float
  atomics); in the Codex run identical inputs differed by ~0.09-0.10 relative logit L2 between runs. Greedy decoding
  ran faster there (107-112) but produced shape errors and repetition loops; an HF discussion reports DSpark
  amplifying V4.1 reasoning loops.
- **Rollback.** Exact speculation needs rollback of three pieces of state (colibri's list); volta rewinds rejected
  tokens in the window ring and compressor state.
- **Raw confidence is overconfident.** Calibrate per position against measured acceptance before using it to cut.
- **Shape boundaries.** Verify row counts that cross a kernel tile boundary (32 rows on MI325X) can cost more than
  the extra drafts gain.
- **Keep the tiny MTP MoE lossless when quantizing target experts.** In `dsx-metal` on M5 Ultra, quantizing the 3-layer MTP MoE (only 1.2 GiB) from MXFP4 to 2.50 bpw `QH2` saved `< 0.1 ms` per draft but dropped DSpark acceptance from `4.31` to `2.91 tok/step`. Keeping MTP MoE lossless MXFP4 while quantizing MTP dense projections and the 73,728-row shortlist head to `QH4` preserved full acceptance (`4.09–4.27 tok/step`).
- **Continuous MTP KV across n-gram drafts:** Call `flush_mtp_kv()` when rolling n-gram drafts bypass DSpark so the 3-layer MTP KV cache stays synchronized with accepted tokens.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [DSpark: Confidence-Scheduled Speculative Decoding with Semi-Autoregressive Generation](<https://arxiv.org/abs/2607.05147>)
- [DeliciousBuding/mi308x-llm-lab](<https://github.com/DeliciousBuding/mi308x-llm-lab/blob/master/deepseek-v4-flash/docs/PERFORMANCE.md>)
- [JustVugg/colibri](<https://github.com/JustVugg/colibri>)
- [deepseek-ai/DeepInfer](<https://github.com/deepseek-ai/deepinfer>) — [Citation 1](<https://github.com/deepseek-ai/DeepInfer/blob/main/deepinfer/model_executor/layers/tilelang_ops/schedule_mtp_varlen.py>), [Citation 2](<https://github.com/deepseek-ai/DeepInfer/blob/main/doc/inference_deployment_qa.md>)
- [mw00/project-maya](<https://github.com/mw00/project-maya>)
- [ryanzhou/deepseek-v4-flash-mi300x](<https://github.com/ryanzhou/deepseek-v4-flash-mi300x/blob/main/CORRECTNESS-20260815.md>)
- [deepseek-ai/DeepSeek-V4.1-Flash-1017](<https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017>)
- [deepseek-ai/DeepSeek-V4.1-Flash](<https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/discussions/72>)
- [Post by @sciforium](<https://x.com/sciforium/status/2113835976258990380>)

## Related techniques

- [Native MTP-layer self-speculation chained for multiple drafts](<./native-mtp-chained-self-speculation.md>)
- [Speculative verify through multi-token decode kernels with a cost gate](<./verify-on-multitoken-decode-kernels.md>)
- [Multi-position expert GEMV prologue and occupancy tuning](<../moe/verify-pass-expert-gemv-tuning.md>)
- [MTP-layer expert placement](<../moe/mtp-head-expert-placement.md>)
- [Per-step draft/verify length from acceptance estimate and profiled cost curve](<./cost-model-per-step-draft-length.md>)
- [Confidence-based early stop of drafting](<./confidence-early-stop-drafting.md>)
- [Measured speculation governor (on/off by cost and acceptance)](<./speculation-on-off-governor.md>)
- [Exact speculative sampling (min(1,p/q) accept, residual resample)](<../sampling/exact-speculative-rejection-sampling.md>)
- [CUDA-graph the draft model / MTP draft loop](<./cuda-graph-draft-loop.md>)
- [Speculative-decoding upside oracles before building a drafter](<../methodology/speculation-upside-oracle.md>)
- [Prompt-lookup (n-gram) speculative drafting](<./prompt-lookup-ngram-drafting.md>)
- [Equalize and round verify-token counts across data-parallel GPUs](<../multi-gpu/equalize-verify-tokens-across-dp-gpus.md>)
- [On-GPU load-time Hadamard-32 Lloyd-Max quantization with asymmetric MoE w13/w2 precision (QH4 / QH25)](<../quant-weights/on-gpu-hadamard-lloyd-max-load-quant.md>)
- [Verify-consensus singleton-tail MoE expert pruning (Swift routing)](<../moe/verify-consensus-singleton-tail-pruning.md>)

<!-- END GENERATED REFERENCES -->
