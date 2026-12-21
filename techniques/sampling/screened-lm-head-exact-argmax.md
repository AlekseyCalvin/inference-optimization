---
id: screened-lm-head-exact-argmax
name: Low-precision screened lm_head with exact rescoring of survivors (Q80P bit-planes, INT8 screen)
category: sampling
secondary_categories:
  - gemm-gemv
  - quant-weights
  - multi-gpu
summary: Screen every vocabulary row with a cheap low-precision pass that yields a provable interval
  for its logit (the high 4 or 6 bit planes of a Q8_0 lm_head, or an INT8 copy of a BF16 head), then
  compute exact logits only for rows whose upper bound can still reach the winner, giving the
  bit-identical argmax or top-64 at 53-76% of the lm_head bytes; q4x and qfnx also split the rows
  across two GPUs and exchange only activations and a few bytes of results.
hardware:
  - 2x RTX 3090 (sm_86; GPU0 PCIe 4.0 x16, GPU1 PCIe 3.0 x4 via PCH, no P2P/NVLink)
  - RTX 5090 (sm_120, qfnx tests)
  - H200 (sm_90a, Muse study)
  - Radeon 8060S (gfx1151, Strix Halo RDNA3.5 APU)
hardware_features:
  - INT8 mma.sync m16n8k32
  - dp4a
  - 64-bit atomicMax on packed (value, row) keys
  - pinned mapped host memory flags
  - per-row signed Q8 coarse table with residual bound and exact BF16 rescore
model_features:
  - large untied lm_head (248, 320 x 2048 Qwen4-35B-A3B; 248, 320 x 2560 Qwen3.8-Flash-Next; 202,
    048 x 8192 Muse Spark)
models:
  - Qwen4-35B-A3B
  - Qwen3.8-Flash-Next
  - Muse Spark Open 816B-A42B NVFP4
  - NemoChonk-Nano-95B-A7B-Preview (gfx1151)
bottleneck: memory bandwidth
related:
  - vocab-sharded-sampling-across-gpus
  - lock-free-cross-gpu-handoff-mapped-host-wait-value
  - gpu-sampling-ids-only-readback
  - deterministic-multiblock-argmax-lowest-index
  - sort-free-small-k-topk-multiblock-softmax
  - truncated-draft-vocabulary-head
  - fused-sharded-draft-head-topk
  - graph-replay-safe-flags-and-dependency-counters
projects:
  - project: q4x
    status: default
    date: 2026-12-05
    result: "2x RTX 3090, Qwen4-35B-A3B: lm_head + argmax 713 -> 324 us per step; 214 MiB freed on GPU0;
      bit-exact greedy and top-64"
  - project: qfnx
    status: default
    date: 2026-12-08
    result: "GPU0 shard of 104K rows on an RTX 5090 test box: greedy 0.10 ms, top-64 0.18 ms at T=1;
      topk_reduce_local (one CTA per token) 0.96 ms -> 8 us"
  - project: muse-serving
    status: rejected
    date: 2026-11-14
    result: INT8 screen + BF16 rescore with certified argmax estimated at 40-90 us saved per decode
      cycle for ~+207 MB per GPU; not built because skipping BF16 logits for most of the vocabulary
      risks the challenge's no-skipped-work rule
  - project: hipengine
    status: default
    date: 2026-12-19
    result: "gfx1151 NemoChonk exact LM-head screen: 1.61 GB BF16 262K-vocab head packed once into
      per-row signed Q8 coarse table with residual radius; greedy argmax screens all rows and rescores
      survivors with exact BF16 head, bitwise identical winner values/argmax for rows 1-8, rows >8
      fallback; standalone row 1 7.51 -> 5.05 ms, row 4 7.77 -> 5.61 ms; AR 0.9392 -> 0.8809 s
      (25.55 -> 27.24 tok/s, +6.6%), adaptive MTP 0.8554 -> 0.8243 s, all IDs identical"
lineage:
  origin: "Maxrio9/basalt's q80_vhead.cu (qwen4-nvfp4-gb10 branch, credited to CallitaCrushes, MIT): a
    bit-split Q8_0 vocab head with a 4-bit screen, exact interval bounds and an exact pass on
    survivors. q4x adapted it to a three-plane split (hi4/mid2/lo2) with a 6-bit top-64 mode and a
    2-GPU row split; qfnx ported q4x. The Muse INT8 certified-head variant came from
    StargazerX0/SpecPilot (SPECPILOT_D4_HEAD=int8 / SPECPILOT_D2Q_HEAD=cert). hipEngine's NemoChonk
    per-row signed Q8 screen is a later independent implementation of the same exact-rescore idea."
  credit:
    - Maxrio9 / CallitaCrushes (basalt)
    - "@jmacftw (Jason McCartney, pointed to sparkmodelbench)"
    - Enntity (sparkmodelbench)
    - StargazerX0 (SpecPilot)
    - project contributors (q4x, qfnx)
    - shisa-ai/hipEngine contributors
  confidence: high
  source_urls:
    - https://github.com/Enntity/sparkmodelbench
    - https://github.com/Maxrio9/basalt/blob/qwen4-nvfp4-gb10/src/models/qwen4exp/kernels/q80_vhead.cu
    - https://github.com/StargazerX0/SpecPilot
    - https://x.com/jmacftw/status/2129285403345567864
    - https://github.com/shisa-ai/hipEngine
    - https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kernels/hip_gfx1151/nemochonk.hip
    - https://github.com/shisa-ai/hipEngine/blob/main/hipengine/runtime/nemochonk_device.py
---

## What it does

The lm_head is the biggest single matrix read per decode step on small-active MoE models: 248,320 x 2048 at Q8_0 is
about 540 MB, read every token even though greedy decoding only needs the one row with the largest dot product (and
top-k sampling only the top 64). A full GEMV near roofline still took 713 us per step on one RTX 3090.

The screen exploits that ranking needs bounds, not values. A cheap pass over a truncated copy of every row computes an
interval [c - m, c + m] guaranteed to contain the exact logit. Any row whose upper bound is below a threshold that some
other row provably reaches cannot be the argmax (or in the top-k), so it is skipped. The few survivors are computed
exactly, with the same floating-point operation order as the full kernel, so the selected token and the top-k values
are bit-identical to a full GEMV followed by argmax or top-k.

## How it works

**Q80P layout (q4x, qfnx).** At load, each Q8_0 block (32 int8 weights + an FP16 scale, 34 bytes) is repacked on the
GPU into three planes with the same total size. With `u = q ^ 0x80` (unsigned 0-255): `hi4` = bits 7..4 (16 B per
block), `mid2` = bits 3..2 (8 B), `lo2` = bits 1..0 (8 B), plus the scale `d` (2 B). Within a 32-bit hi4 word,
byte j packs `hi(u[8p+j]) | hi(u[8p+4+j]) << 4` so the INT8 MMA fragments load directly.

**Bounds.** The dropped bits of a weight lie in a known range, so the weight is `q = 16 * h4 + low - 128` with
low in [0, 15], i.e. `q = 16 h4 - 120.5 +/- 7.5`; for the 6-bit screen `q = 4 h6 - 126.5 +/- 1.5`. With Q8
activations (xq int8, per-block scale xd), per-token metadata precomputed once,
`xmeta = {16 * xd, -120.5 * xd * xsum, 7.5 * xd * xabs}` (hi6: `{4, -126.5, 1.5}`), turns the screen's integer dot
product over hi4 into a centre c and a rigorous error bound m per row.

**Pass 1, screen.** INT8 `mma.sync` over hi4 (4-bit screen reads 52.9% of the bytes: 16 + 2 of 34 per block) or
hi4 + mid2 (6-bit, 76.5%), with 246 CTAs = 3 per SM on the 3090's 82 SMs so there is no wave tail. Each row writes
its upper bound `c + m`. Each CTA tracks its maximum lower bound as an order-preserving 64-bit key
`(ord(value) << 32) | (0xFFFFFFFF - row)` with `atomicMax`, so ties go to the smallest row.

**Thresholds.**
- Greedy: `thr = max(best lower bound, exact value of the row with the best centre)`. Computing the best-centre row
  exactly early gives a tight seed.
- Top-k (k <= 64): the k-th largest of the 246 disjoint per-CTA maximum lower bounds. By pigeonhole, at least k
  distinct rows have exact values at or above it, so no true top-k row can have an upper bound below it.

**Pass 2, exact.** Only rows with `upper >= thr` read all three planes and compute the exact dot product with the
same f32 operation order as `gemv_q80p_exact_dp4a`. q4x's header reports about 1-8 survivors per 124K rows in greedy
mode; basalt's description said ~100-500. A full exact dp4a GEMV remains for `eval_logits`, `decode()` and full-softmax
cases.

**Two-GPU row split.** GPU0 holds rows [0, V0), GPU1 rows [V0, V); q4x splits 42/58 (GPU1 is otherwise idle during
the lm_head), qfnx makes V0 a runtime parameter. Per token, through pinned mapped host memory (no P2P on these boards):
GPU0 sends the Q8 activations (2,880 B per token for qfnx's 2560-wide head) plus a flag, and optionally its greedy
threshold (4 B) so both GPUs prune with the same seed; GPU1 returns its argmax (8 B) or its local top-64 (512 B) plus
a flag, and GPU0 merges. Flags are compared with `>=` against a monotonically increasing step value that is never
reset, which keeps them valid across CUDA graph replays.

**INT8 certified head (Muse study).** For a BF16 head, keep an extra INT8 copy, screen all rows with it, rescore the
candidates in BF16 and certify that the BF16 argmax is among them. Muse Spark's head is 202,048 x 8192 BF16, about
414 MB per GPU under tensor parallelism; the INT8 copy adds about 207 MB per GPU.

**Per-row signed Q8 screen with exact BF16 rescore (hipEngine NemoChonk).** At load, the 1.61 GB BF16
262K-vocab head is packed into a per-row signed Q8 coarse table plus a residual radius. A 64-shard
seed computes coarse scores and each row's residual bound; `lm_head_screen_argmax` filters
survivors by the bound and rescores only those rows with the exact BF16 head, breaking ties to the
lowest token id. Winner values and argmax are bitwise identical to the full BF16 head for rows
1-8; rows above 8 fall back to full logits. Greedy target verification, greedy AR decode and
resident AR/MTP greedy batches route `argmax_only` through the screen while sampled rows keep full
logits.

## Why it fits the hardware and the model

Decode on a 3090 is bandwidth-bound, and the lm_head of a 3B-active MoE is a large share of the bytes per token. The
interval bound is cheap because Q8_0's low bits contribute at most 7.5 (hi4) or 1.5 (hi6) quantization steps per
weight, while the gap between the winning logit and the bulk of the vocabulary is large, so almost every row is
pruned. INT8 tensor cores make the screen compute-cheap. The asymmetric 2x3090 box has a second GPU that idles during
the head, and its 3.3 GB/s link is fine for a few KB per token.

## Results

| Project | Hardware and conditions | Result |
|---|---|---|
| q4x | 2x RTX 3090, Qwen4-35B-A3B, 248,320 x 2048 Q8_0 head | lm_head + argmax 713 -> 324 us per step; GPU0 VRAM -214 MiB (planes rebalanced 42/58); exact top-64 / argmax |
| qfnx | RTX 5090 test box, GPU0 shard of 104K rows of the 248,320 x 2560 head | greedy 0.10 ms, top-64 0.18 ms at T=1 |
| qfnx | same | topk_reduce_local with one CTA per token: 0.96 ms -> 8 us |
| muse-serving | H200 TP, estimate only | 40-90 us per decode cycle for +207 MB per GPU; rejected |
| hipengine | gfx1151 NemoChonk, 262K x 3072 BF16 head, rows 1-8 | Standalone row 1 7.51 -> 5.05 ms, row 2 8.76 -> 5.17, row 4 7.77 -> 5.61, row 8 8.35 -> 7.37 ms; bitwise identical winner values/argmax; AR 0.9392 -> 0.8809 s (+6.6%), adaptive MTP 0.8554 -> 0.8243 s |

## Tradeoffs and pitfalls

- **Only selection is exact.** Greedy and top-k (k <= 64) are bit-identical; anything that needs the full
  distribution (top-p without top-k, full softmax, log-probabilities, eval logits, presence penalties in q4x's first
  version) must use the full exact GEMV.
- **Hidden fallbacks.** In q4x a server default of `presence_penalty = 1.5` for reasoning-off requests silently sent
  every non-thinking request to the eager path with an 8 MB logits D2H. The fix allowed penalties that the speculative
  path does not use. Benchmark with the sampling settings real clients send.
- **Exactness depends on operation order.** The survivors' exact dot must use the same f32 order as the reference
  GEMV, or a near-tie can flip versus the unscreened kernel.
- **Rule constraints.** The Muse serving challenge forbade skipping work, and a screen skips the BF16 logits for most
  of the vocabulary, so the idea was dropped there despite the estimated gain.
- Startup repack and code complexity (a screen kernel, an exact kernel, a full fallback kernel and a cross-GPU merge).
- A 64th-largest-of-246 threshold is loose when the top-k are clustered in few CTAs; survivors then grow, but
  correctness holds.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Enntity/sparkmodelbench](<https://github.com/Enntity/sparkmodelbench>)
- [aktor-lab/basalt](<https://github.com/Maxrio9/basalt/blob/qwen4-nvfp4-gb10/src/models/qwen4exp/kernels/q80_vhead.cu>)
- [StargazerX0/SpecPilot](<https://github.com/StargazerX0/SpecPilot>)
- [Post by @jmacftw](<https://x.com/jmacftw/status/2129285403345567864>)
- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine>), [Citation 2](<https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kernels/hip_gfx1151/nemochonk.hip>), [Citation 3](<https://github.com/shisa-ai/hipEngine/blob/main/hipengine/runtime/nemochonk_device.py>)

## Related techniques

- [Sampling over a vocab-split lm_head across GPUs (local reduce, tiny gather)](<../multi-gpu/vocab-sharded-sampling-across-gpus.md>)
- [Lock-free cross-device handoff via flags in mapped write-combined host memory (cuStreamWaitValue32/WriteValue32)](<../multi-gpu/lock-free-cross-gpu-handoff-mapped-host-wait-value.md>)
- [On-GPU sampling/argmax/top-k so only token ids or small candidate sets cross PCIe](<./gpu-sampling-ids-only-readback.md>)
- [Multi-block vocabulary argmax with (value, lowest index) total order](<./deterministic-multiblock-argmax-lowest-index.md>)
- [Sort-free small-k top-k/top-p sampler with multi-block vocabulary softmax](<./sort-free-small-k-topk-multiblock-softmax.md>)
- [Calibrated truncated draft vocabulary head](<../speculative/truncated-draft-vocabulary-head.md>)
- [Fused and vocab-sharded draft-head argmax/top-k reduction](<../speculative/fused-sharded-draft-head-topk.md>)
- [Graph-replay-safe flags, epoch counters and grid barriers](<../launch-fusion/graph-replay-safe-flags-and-dependency-counters.md>)

<!-- END GENERATED REFERENCES -->
