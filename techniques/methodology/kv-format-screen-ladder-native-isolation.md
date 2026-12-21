---
id: kv-format-screen-ladder-native-isolation
name: Matched-context KV-format screening ladder with host-reconstruction vs native-arithmetic isolation
category: methodology
secondary_categories:
  - kv-cache
  - quant-calibration
summary: Rank KV-cache representation hypotheses on matched-context teacher-forced logits through
  a staged S0-S4 ladder (host reconstruction -> fixed 512/8 screen under a 10-minute budget ->
  4K/16 transfer -> native 128K/16 gate -> task gate), using mean KL as primary, max KL as tail
  guard and top-1/top-k as guards; treat host QDQ/reconstruction screens as format ranking only,
  because prompt content and native kernel arithmetic can change the result materially.
hardware:
  - AMD Radeon Pro W7900 (gfx1100, 48 GB)
  - Radeon 8060S / Strix Halo (gfx1151)
hardware_features:
  - teacher-forced logits and KL over matched context
  - host QDQ/reconstruction emulation
  - native quantized-KV kernels
model_features:
  - hybrid GDN + full-attention models
  - Qwen3.8-27B PARO and GGUF Q4_K_M targets
models:
  - Qwen3.8-27B (PARO / GGUF Q4_K_M)
bottleneck: quality
related:
  - teacher-logit-kl-quality-gate
  - position-bucketed-long-context-kl
  - teacher-forced-reference-accuracy
  - int8-per-token-head-kv-cache
  - kivi-asymmetric-2bit-kv-cache
  - kvarn-variance-normalized-kv
  - hadamard-q4-and-k8v4-kv-formats
  - hadamard-lloyd-max-3bit-kv-codec
projects:
  - project: hipengine
    status: default
    date: 2026-09-01
    result: "W7900 PARO S1 512/8 screen completed in 28.78 s vs 600 s budget: baseline per-token/head max-abs 0.36841/1.20200 mean/max KL, top-1 66.67%; Hadamard group32 0.13342/0.45135, 77.78%, +0.137 GiB; KIVI-style INT8 0.16667/0.60739, 88.89%, +0.178 GiB; KVarN-informed INT8 0.27125/1.25017, 88.89%, +0.073 GiB; Hadamard group32 at 4K/16 0.15512/1.14267 mean/max KL, top-1 94.12%, rejected (3.10x the 0.05 mean-KL limit)"
  - project: hipengine
    status: default
    date: 2026-09-01
    result: "GGUF Q4_K_M 512/8 all four representations passed (mean KL 8.12e-5 to 1.75e-4, top-1 100%) then all rejected at 4K/16 (best 0.12779/2.03039, top-1 88.24%); repeated-token 4K/16 made host formats pass (1.69e-6 to 2.33e-6) while mixed input scored 0.12779/0.28106/0.25180; native per-head repeated 0.00000235/0.00000638 vs mixed 0.19038/2.99555, 48.98% worse than the 0.12779 reconstruction row; native llama.cpp full-Q8 mixed 0.07565 vs host group32 0.28106 but still rejected"
lineage:
  origin: Original to shisa-ai/hipEngine's KV-cache qualification work; it formalizes the staged
    screen, metric roles and host-emulation caveats used to compare quantized-KV formats on matched
    contexts.
  credit:
    - shisa-ai/hipEngine contributors
  confidence: high
  source_urls:
    - https://github.com/shisa-ai/hipEngine
    - https://github.com/shisa-ai/hipEngine/blob/main/docs/reference/KVCACHE.md
---

## What it does

Quantized-KV formats are easy to compare on a single prompt and easy to mis-rank when the prompt or
arithmetic changes. This ladder separates cheap format ranking from expensive long-context and
native-kernel qualification:

- **Metrics.** Mean `KL(BF16 || candidate)` is primary; maximum per-position KL is a tail guard;
  top-1 agreement is a final gate (`>= 90%`); top-k overlap (`k=5/10`) and BF16 top-1 rank are
  diagnostics; K/V reconstruction error is mechanism-only. Free-running rollouts never rank formats
  because trajectory cascade confounds cache error.
- **S0-S4 ladder.** S0 host reconstruction (seconds, every math/layout edit); S1 fixed small mixed
  prompt 512/8 BF16-matched teacher forcing with a 10-minute total budget; S2 4K/16 transfer for
  the winner only; S3 native 128K/16 requiring mean KL <= 0.05, top-1 >= 90%, finite logits and
  intended-kernel evidence; S4 functional/task gate.
- **Host reconstruction is a ranking tool, not proof of native fidelity.** Host QDQ/reconstruction
  screens can rank representations quickly, but native kernel arithmetic and prompt content can
  move mean KL materially. Report host and native rows separately and do not promote a format on a
  host-emulation screen alone.

## How it works

- **Fixed prompt and budget for S1.** Use a fixed 512-token mixed English/Japanese/code/math/tool
  prompt with 36 distinct token IDs, prompt-final plus 8 BF16-teacher-forced decode rows. The S1
  screen must finish within 10 minutes; record setup time and reject candidates that need more.
- **Transfer and gate.** Only the S1 winner advances to S2 4K/16. S3 requires native kernel
  execution at 128K/16 and must meet the mean-KL, top-1 and finite-logit gates; S4 adds the task or
  functional check.
- **Controls.** Reversing candidate order reproduces per-position KL and top-1 IDs, ruling out
  reset/order contamination. Repeated-token prompts are a saturation control, not a replacement for
  mixed input; prompt content can dominate format differences.
- **Isolate native arithmetic.** Run the same format through host reconstruction and the native
  kernel on the same matched context; report both. If they diverge, fix or qualify the native
  kernel before ranking further.

## Why it fits the hardware and the model

On W7900/gfx1151, long-context KV format experiments are expensive and a single 128K run can hide
prompt sensitivity. The staged ladder spends seconds on math/layout edits, minutes on a fixed
mixed 512/8 screen, then transfers only the winner to 4K and 128K. The host/native isolation
catches a common failure: a representation that looks good under BF16 reconstruction but is worse
or better under the real quantized kernel. The repeated-token control shows how much a prompt's
content can inflate quality numbers.

## Results

| Screen | Result |
|---|---|
| W7900 PARO S1 512/8, 28.78 s vs 600 s budget | baseline 0.36841/1.20200 mean/max KL, top-1 66.67%; Hadamard group32 0.13342/0.45135, 77.78%; KIVI-style INT8 0.16667/0.60739, 88.89%; KVarN-informed INT8 0.27125/1.25017, 88.89% |
| W7900 PARO S2 4K/16, Hadamard group32 | 0.15512/1.14267 mean/max KL, top-1 94.12%; rejected (3.10x the 0.05 mean-KL limit) |
| GGUF Q4_K_M 512/8 | all four representations passed (mean KL 8.12e-5 to 1.75e-4, top-1 100%) |
| GGUF Q4_K_M 4K/16 | all rejected; best 0.12779/2.03039 mean/max KL, top-1 88.24% |
| Repeated-token 4K/16 vs mixed input | host formats passed on repeated token (1.69e-6 to 2.33e-6) while mixed input scored 0.12779/0.28106/0.25180 mean KL |
| Native per-head 4K/16 | repeated 0.00000235/0.00000638; mixed 0.19038/2.99555, top-1 88.24%, 48.98% worse than the 0.12779 reconstruction row |
| Native llama.cpp full-Q8 4K/16 | mixed 0.07565 vs host group32 0.28106 (73.08% lower) but still rejected; repeated 0.00000619/0.00003186 |

The conclusion recorded by hipEngine is that prompt content and native arithmetic matter more than
one magic integer-dot operation; host reconstruction ranks representations but does not prove
native kernel fidelity.

## Tradeoffs and pitfalls

- **Do not rank formats on repeated-token prompts.** They saturate KL and can make a failing format
  look perfect; use the fixed mixed prompt.
- **Host reconstruction is not a native-kernel claim.** Native INT8 can be materially worse or
  better than reconstructed BF16 emulation; run S3 with intended kernels.
- **Free-running rollouts confound cache error with trajectory cascade.** Use teacher forcing for
  format ranking and task/functional gates for end-to-end behavior.
- **Time-box S1.** The 10-minute budget keeps candidate sweeps cheap; a candidate that cannot pass
  S1 does not deserve a long-context run.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine>), [Citation 2](<https://github.com/shisa-ai/hipEngine/blob/main/docs/reference/KVCACHE.md>)

## Related techniques

- [Teacher-logit KL / top-1 / PPL quality gate against stored top-k teacher log-probs](<./teacher-logit-kl-quality-gate.md>)
- [Per-position / long-window KL with domain breakdown and bootstrap CIs](<./position-bucketed-long-context-kl.md>)
- [Teacher-forced accuracy against a reference implementation](<./teacher-forced-reference-accuracy.md>)
- [INT8 KV cache with one scale per (position, head), chosen over NVFP4 by teacher KL](<../kv-cache/int8-per-token-head-kv-cache.md>)
- [KIVI: 2-bit KV cache, keys per-channel and values per-token](<../kv-cache/kivi-asymmetric-2bit-kv-cache.md>)
- [KVarN KV cache: Hadamard rotation + iterative variance normalization, 4-bit keys / 2-bit values](<../kv-cache/kvarn-variance-normalized-kv.md>)
- [Hadamard-rotated 4-bit KV (q4_0) and asymmetric K8V4 (8-bit keys, rotated 4-bit values)](<../kv-cache/hadamard-q4-and-k8v4-kv-formats.md>)
- [3-bit KV codec: signed Hadamard rotation + Lloyd-Max centroids with BF16 recent-token ring](<../kv-cache/hadamard-lloyd-max-3bit-kv-codec.md>)

<!-- END GENERATED REFERENCES -->
