---
id: fp8-k-direct-to-mma-fragments
name: Load K/V operands straight into MMA fragments (Q-permuted FP8 K, direct global delivery)
category: attention-kernels
secondary_categories:
  - low-level-gpu
summary: "Two ways to cut the work between an FP8 KV cache and the FP16 mma.sync fragments in decode
  attention: FlashInfer PR 5619 permutes Q's head dimension so a plain ldmatrix of FP8 K hands each
  lane exactly its B-fragment bytes (one cvt per pair, no shuffles or repacks; instructions 196M ->
  91M on GH200), and the Muse team's direct global/L1 delivery skipped shared memory entirely, which
  made decode 32 full 2.9x slower (170.1 -> 499.6 us) because registers cannot hold enough random
  128-byte rows in flight."
hardware:
  - GH200 (FlashInfer measurements)
  - H200 (sm_90a)
hardware_features:
  - mma.sync m16n8k16 FP16 fragments
  - ldmatrix / ldmatrix.trans
  - cvt e4m3x2 -> f16x2 (F2FP.F16.E4M3.UNPACK_B)
  - __byte_perm
  - global loads through L1
model_features:
  - FP8 E4M3 paged KV cache with page size 1
  - q_len 1 decode with GQA 8 heads per KV head
models:
  - Muse Spark Open 816B-A42B (Open Kernel Challenge muse_attention_decode board)
  - FlashInfer's head dim 128/256 models
bottleneck: memory bandwidth
related:
  - query-in-registers-mma-fragments
  - gqa-packed-decode-attention
  - fp8-e4m3-kv-cache
  - fp8-wgmma-attention-sm90
  - fp8-v-transpose-for-pv-wgmma
  - attention-kv-pipeline-stage-tuning
  - bf16-q-with-fp8-kv
projects:
  - project: muse-kernel
    status: rejected
    date: 2026-10-26
    result: "Direct global operand delivery: decode 32 full (batch 32, 80K context, page size 1, H200)
      170.08 -> 499.62 us, speedup 0.341 (CI 0.340-0.342, 48 paired reps). Register-prefetched KV on
      the vjeux base also lost. FlashInfer PR 5619's Q-permutation: not adopted; Muse's q_len 1 path
      already used one F2FP per pair, so the PR's saving (removing shuffles/repacks) had little left
      to give."
lineage:
  origin: "The Q-permutation trick is FlashInfer PR #5619 (flashinfer-ai/flashinfer, opened 2026-09-27
    and still open when read, Apache-2.0; prepare_q_fp8_kv_f16_mma and unpermute_o_fp8_kv_f16_mma in
    include/flashinfer/attention/prefill.cuh). Direct global/L1 operand delivery was the Codex Muse
    team agents' own experiment in the attention-clean-native lineage."
  credit:
    - FlashInfer contributors (PR 5619)
    - Muse kernel team (Codex dev agents)
  confidence: high
  source_urls:
    - https://github.com/flashinfer-ai/flashinfer
    - https://github.com/flashinfer-ai/flashinfer/pull/5619
---

## What it does

Decode attention over an FP8 E4M3 KV cache on Hopper usually runs QK^T and PV on FP16 `mma.sync` (Hopper has no
native FP8 `mma.sync`; see [fp8-wgmma-attention-sm90](<./fp8-wgmma-attention-sm90.md>)). Each K or V element must get from the cache into the right
lane's B fragment as FP16. The usual path is cp.async to shared memory, `ldmatrix`, then shuffles or byte permutes
to put the bytes in fragment order, then conversion. Both ideas on this page attack that path.

Note on the name: the library's one-line description says PR 5619 loads K "straight from global". It does not:
PR 5619 still stages K in shared memory and loads it with `ldmatrix`; what it removes is the lane shuffles and
repacking after the load. Only the Muse direct-delivery experiment skipped shared memory, and it lost badly.

## How it works

**FlashInfer PR 5619 (Q permutation).**

- `prepare_q_fp8_kv_f16_mma` (prefill.cuh lines 504-575) permutes Q's head dimension inside each 16-dim group
  before the loop. Because QK^T sums over the head dimension, permuting Q and K the same way leaves the scores
  unchanged; permuting only Q is enough if K's natural byte order already matches the permuted fragment order.
- With that permutation, a plain `ldmatrix` of FP8 K gives lane 4g+i the four bytes for dims 4i..4i+3, which are
  exactly its two B-fragment halves, so one `ldmatrix.x4` covers two `mma_d` steps (`compute_qk`, lines
  1540-1556).
- For V, `ldmatrix.trans` returns tokens {2i, 2i+1} x dims {2g, 2g+1}. One `__byte_perm(v, 0, 0x3120)` splits each
  word into even- and odd-dim pairs (`compute_sfm_v`, lines 2099-2117). That leaves O's columns permuted, and
  `unpermute_o_fp8_kv_f16_mma` (lines 604-638) undoes it once after the loop with 8 shuffles per 16 columns.
- Conversion is one `cvt` e4m3x2 -> f16x2 per pair. BF16 rows outside [2^-4, 2^16) get a power-of-two scale
  folded back into the logits.

**Muse direct global delivery (rejected).** The `decode32-direct-global` variant replaced the shared-memory stage
for K/V with loads from global memory (through L1) straight into the registers that feed the HMMA fragments,
keeping everything else equal (same eight dense consumers, same FP16 P and FP32 merge, K index reused by an exact V
permutation). A CPU-side operand delivery proof checked that every byte reached the right fragment before the GPU
timing.

## Why it fits the hardware and the model

The Q-permutation pays when the shuffles and repacks are a real share of instructions, which is the case for
FlashInfer's generic 16-row tiles at head dim 128/256: page size 16 long contexts reached 92-98% of GH200
bandwidth. It does not apply to head dim 64 or to packed tiles over 16 rows, so Muse's verify (64 rows) is out of
its scope; Muse's q_len 1 decode (8 rows) is the shape it targets.

Direct global delivery fails on page-size-1 caches for a structural reason: every key is a separate random
128-byte row, and hiding HBM latency needs many rows in flight per SM. Shared-memory staging with cp.async can
keep several stages of rows outstanding without holding registers; loading into registers caps the bytes in
flight at the register budget, so latency is exposed.

## Results

| attempt | conditions | result |
|---|---|---|
| FlashInfer PR 5619 (published) | GH200 480GB, 32/8 heads, BF16 q, E4M3 KV, % of the author's measured 3.70 TB/s | FP8 decode instructions 196M -> 91M (BF16 cache: 90M; DRAM was at 52% before); page size 1: b64 x 8K 486.5 -> 436.5 us (1.11x, 60% -> 66%), b256 x 2K 503.1 -> 420.6 us (1.20x, 58% -> 69%) ("per-token page lookups remain"); page size 16 long contexts 92-98%; batch 1 costs 15-20 us regardless of length |
| Muse direct global/L1 delivery | H200, decode 32 full, 80K context, page size 1, 48 paired reps | 170.08 -> 499.62 us (speedup 0.341, -193.6% latency) |
| register-prefetched KV on the vjeux base | H200 decode | lost (traps file) |

## Tradeoffs and pitfalls

- Before adopting PR 5619, check whether your decode SASS has any SHFL/PRMT around K/V fragments. Muse's q_len 1
  path already converted with one `F2FP.F16.E4M3.UNPACK_B` per pair and no shuffles, so the PR had little to give.
- The Q permutation must be applied consistently to Q only, and the V side leaves O permuted; forgetting the
  final unpermute gives silently wrong outputs that still look plausible.
- Do not skip shared memory for gathers of scattered rows. Registers cannot hold enough bytes in flight to cover
  HBM latency on random 128-byte rows.
- Page-size-1 caches stay well below peak bandwidth even with the best fragment path (66-69%); the page lookups
  are the remaining cost.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [flashinfer-ai/flashinfer](<https://github.com/flashinfer-ai/flashinfer>)
- [perf(attention): run FP8 KV decode tiles in FP16 without lane shuffles](<https://github.com/flashinfer-ai/flashinfer/pull/5619>)

## Related techniques

- [Keep the attention query resident in registers as MMA fragments](<./query-in-registers-mma-fragments.md>)
- [GQA row packing in decode/verify attention so each KV row is read once](<./gqa-packed-decode-attention.md>)
- [FP8 E4M3 KV cache with per-head, per-tensor or block scaling](<../kv-cache/fp8-e4m3-kv-cache.md>)
- [FP8 attention on Hopper via wgmma (QGMMA), not emulated FP8 mma.sync](<./fp8-wgmma-attention-sm90.md>)
- [FP8 V transpose for the PV wgmma](<./fp8-v-transpose-for-pv-wgmma.md>)
- [KV copy pipeline depth and issue order in attention kernels](<./attention-kv-pipeline-stage-tuning.md>)
- [Keep Q in BF16 with an FP8 KV cache instead of quantizing Q to FP8](<./bf16-q-with-fp8-kv.md>)

<!-- END GENERATED REFERENCES -->
