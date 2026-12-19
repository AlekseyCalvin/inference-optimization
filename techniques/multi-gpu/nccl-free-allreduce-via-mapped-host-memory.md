---
id: nccl-free-allreduce-via-mapped-host-memory
name: NCCL-free TP all-reduce through write-combined mapped host memory inside CUDA graphs
category: multi-gpu
secondary_categories:
  - launch-fusion
  - offload-memory
summary: For tensor parallelism across GPUs with no P2P, each GPU writes its partial layer sum (BF16
  for small token counts, Q8_0 for larger ones) with 128-bit stores into page-locked write-combined
  host memory mapped into both GPUs, raises a per-sync flag with cuStreamWriteValue32, and the peer
  waits with cuStreamWaitValue32, reads the partial and adds it fused with the residual and RMSNorm,
  all inside one dual-GPU CUDA graph; q38x beat vLLM TP=2 over NCCL on the same 2x3090 box
  (long-context decode 89.6 vs 76.5 tok/s, prefill 951.7 vs 740-913 tok/s).
hardware:
  - 2x RTX 3090 (sm_86) on the test machine (GPU0 PCIe 4.0 x16, GPU1 PCIe 3.0 x4 via PCH, no
    NVLink/P2P, 230 W power cap)
  - 2x RTX A6000 48 GB (Strata split engine)
hardware_features:
  - cuMemHostAlloc PORTABLE|DEVICEMAP|WRITECOMBINED mapped pinned memory
  - cuStreamWaitValue32_v2 / cuStreamWriteValue32_v2
  - CUDA graphs spanning two devices
  - 128-bit uint4 coalesced PCIe stores and loads
model_features:
  - dense 64-layer transformer with 2 all-reduce sync points per layer and H = 5120 (Qwen3.8-27B)
  - MoE with all routed experts fitting in the cards' memory (Qwen3.8-Flash-Next for Strata)
models:
  - Qwen3.8-27B
  - Qwen3.8-27B-Twin-Turbo-709 (DavidAU full-rank merge)
  - Qwen3.8-Flash-Next
  - Muse-Glimmer-1.5-30B
bottleneck: PCIe
related:
  - lock-free-cross-gpu-handoff-mapped-host-wait-value
  - compressed-activation-exchange-over-pcie
  - tensor-parallel-tp2-over-pcie
  - pipeline-parallel-layer-split
  - vocab-sharded-sampling-across-gpus
  - slow-pcie-slot-second-gpu-options
  - fused-allreduce-residual-rmsnorm
  - cuda-graphs-per-verify-width
  - cross-gpu-pingpong-topology-probe
  - asymmetric-pch-pcie-tp2-wire-ceiling-findings
projects:
  - project: q38x
    status: default
    date: 2026-12-07
    result: "2x RTX 3090 the test machine: all-reduce ~2.5-3.0 ms of a 23.1 ms M=1 step and ~45% of
      prefill time; vs HyperQwen (vLLM TP=2, NCCL over host SHM) long-context decode 89.6 vs 76.5
      tok/s (T=0), code 108.5 vs 103.8, prefill 951.7 vs 740-913 tok/s; TP=2 KL 0.001477 vs TP=1
      0.001472; serve log 137.2 tok/s on a 508-token reply with MTP"
  - project: mgx
    status: default
    date: 2026-12-19
    result: "2x NVIDIA GeForce RTX 3090 (230 W cap, Muse-Glimmer-1.5-30B-INT4): split coherent flags_buf + WC payload_buf, 256-elem CTA Q8 publish, fused PostNorm/Residual/PreNorm/INT8-Quant/sum_x epilogue; M=1 15.06 ms (all-reduce 4.07 ms), M=16 25.49 ms (all-reduce 10.90 ms), pp=512 389.9 ms / 1,313 tok/s (all-reduce 250 ms at PCH ~1.5 GB/s shared TX+RX ceiling); beats SingleGpu across all regimes (28.3 / 32.8 / 564 ms)"
  - project: other:strata
    status: default
    date: unknown
    result: "Third-party engine (Niko1221's Strata, built from John Fink's sFNX) that the project team
      runs on the test machine. 2x RTX A6000, UD-Q4_K_XL, 128K context vs the layer split: code edit
      195 -> 377-394 tok/s, new code 139-144 -> 189-232, prose 93 -> 139-146, agent loop 112-119 ->
      165; quality suite 57 of 61 both"
lineage:
  origin: "Tensor-parallel all-reduce itself is standard (Megatron-LM). The host-memory transport is
    the project's: q38x adapted the device-driven WC exchange from dsx (handoff.rs, 2026-10-17), q4x
    (WC + ping-pong probe) and qfnx (3-way exchange) to a dense TP=2 all-reduce, motivated by the
    NCCL bottleneck in HyperQwen (a local vLLM TP=2 build on the same box). Strata's all-cards split
    is built from sFNX by John Fink (MIT), which Strata changed from CUDA peer access to page-locked
    host-memory exchange so it runs on GeForce drivers."
  credit:
    - project contributors/Codex agent sessions (q38x, q4x, dsx, qfnx)
    - John Fink (sFNX)
    - Niko1221 / @coldniko (Strata)
  confidence: medium
  source_urls:
    - https://github.com/Niko1221/Strata
    - https://github.com/johnfink8/sfnx
---

## What it does

Tensor parallelism splits every layer's weights across GPUs, so all GPUs read weights at the same time instead of
taking turns as in a layer (pipeline) split. The price is an all-reduce after each attention and MLP block. On the project's
the test machine box the two RTX 3090s have no P2P and GPU1 sits on a PCIe 3.0 x4 link, so NCCL falls back to staging through
host shared memory, and the vLLM TP=2 build on that box (HyperQwen) was limited by it: 77.4 / 103.8 / 76.5 tok/s
decode and 740-913 tok/s prefill.

q38x replaces NCCL with its own all-reduce through mapped host memory. Each GPU writes its FP32 partial (converted
to BF16 or Q8_0) directly into a write-combined pinned buffer that both GPUs map, signals with a stream write-value,
and the peer stream waits on that flag, reads the partial and adds it. Everything, both GPUs' kernels and all 128
syncs per token, is captured in one dual-GPU CUDA graph.

## How it works

**Buffer layout (q38x handoff.rs).** One `CU_MEMHOSTALLOC_PORTABLE | DEVICEMAP | WRITECOMBINED` allocation:

- flags: `flag_g0[136]`, `flag_g1[136]` u32 in 64-byte-aligned groups (128 all-reduce slots for 64 layers x 2
  sublayers, plus extras for lm_head argmax and full logits);
- 2 ping-pong BF16 slots per direction, each `[1024 x 5120]` (10 MiB), indexed by `s & 1` so consecutive syncs never
  reuse a slot the peer may still be reading;
- GPU1's local argmax `[128]` f32/i32 and full half-vocab FP32 logits `[16 x 124,160]` (~7.6 MiB) for the
  row-split lm_head.

**Per sync point.**

1. The publish kernel converts this GPU's FP32 partial and writes it to its outbound slot. For decode (t < 4) it is
   `tp2_publish_bf16_vec8`: 8 BF16 values per 128-bit `uint4` store so write-combining forms full PCIe bursts. For
   t >= 4 (`use_q8_ar`, model.rs:1620) it is `tp2_publish_q8_wc`: Q8_0 blocks staged in shared memory, 4 warps x 32 B
   = 128 B, then 8 threads write 8 x `uint4` = one 128-byte burst. Q8 halves prefill traffic. (An earlier version
   switched at T < 32.)
2. The stream raises the sync's flag with `cuStreamWriteValue32_v2`.
3. The peer stream does `cuStreamWaitValue32_v2` on that flag, then the reader kernel loads the peer's partial with
   128-bit `uint4` loads (16 int8 per load for Q8, 160 half scales in 20 `uint4` loads for H = 5120) and adds it,
   fused with the residual add and zero-centered `(1 + w)` RMSNorm.
4. The GEMVs feeding the all-reduce are 4-warp split-K `gemv_bf16_dual_ab` kernels, one output row per CTA.

The lm_head is split 50/50 by rows across the GPUs, with a GPU top-k merge, so sampling needs only GPU1's argmax or
half-logits.

**Strata's all-cards split** (from sFNX) does the same thing for Qwen3.8-Flash-Next on two big cards: every card gets
a share of every layer and the cards exchange layer sums through page-locked host memory that both read and write with
ordinary loads and stores. sFNX as published used CUDA peer access, which GeForce drivers refuse, and its start checks
needed the IOMMU in identity mode; Strata removed the peer path entirely on NVIDIA (a test fails if a peer API
appears in `engine/src/split`) and dropped the IOMMU and BAR1 checks. On AMD R9700 it probes peer stores at start and
uses them when every directed pair passes, falling back to the host exchange.

## Why it fits the hardware and the model

At decode the all-reduce payload is one 5120-wide vector per token per sync (10 KB as BF16), so latency, not
bandwidth, sets its cost, and the flag-in-mapped-memory handoff has a floor of about 12 us per hop on this box. NCCL
over host SHM adds host-side protocol work on top. Dense layers shard cleanly 50/50, so both GPUs do identical work
and neither waits. For prefill the payload grows to `[T, 5120]` per sync and the x4 link becomes the cap; Q8_0
halves the bytes there. Strata's version pays because with a layer split one card works while the other waits; with
all routed experts resident on both cards, splitting every layer doubles the weight-read bandwidth applied to each
token.

## Results

q38x on the test machine (2x RTX 3090, 230 W cap):

| Measurement | Result |
|---|---|
| all-reduce share of an M=1 step | ~2.5-3.0 ms of 23.1 ms |
| all-reduce share of prefill | ~45% of prefill time (950 tok/s) |
| long-context decode, T=0, vs HyperQwen (vLLM TP=2) | 89.6 vs 76.5 tok/s |
| code decode vs HyperQwen | 108.5 vs 103.8 tok/s |
| prefill vs HyperQwen | 951.7 vs 740-913 tok/s |
| TP=2 vs TP=1 parity | KL 0.001477 vs 0.001472 |
| serve log 2026-12-08 with MTP | 137.2 decode tok/s on a 508-token reply (44-47 tok/s on 7-token replies) |

Strata all-cards split vs the normal layer split (2x RTX A6000 48 GB, UD-Q4_K_XL, 128K context, 3 interleaved pairs,
medians of 3; Strata's internal measurement):

| | layer split | all-cards split |
|---|---|---|
| code edit tok/s | 195 | 377-394 |
| new code | 139-144 | 189-232 |
| prose | 93 | 139-146 |
| agent loop (prompts up to 123K) | 112-119 | 165 |
| first token at 8K / 32K / 114K | 4.6 / 14.8 / 37.2 s | 2.50 / 9.4 / 34.0 s |
| combined tok/s at 1, 2, 4, 6 requests | 69, 104, 144, 168 | 108, 169, 212, 224 |
| 61-task quality suite | 57 of 61 | 57 of 61 (same four fail) |

## Tradeoffs and pitfalls

- Eager TP=2 deadlocked the CUDA pushbuffer when GPU0 and GPU1 submissions were interleaved layer by layer; capturing
  the whole step in a dual-GPU graph (or a careful submission order) fixes it.
- The first publish kernel issued 1-byte WC stores, which wasted the link; WC needs 128-bit coalesced stores to form
  full bursts.
- The PCIe 3.0 x4 link remains the prefill cap. Planned next steps were INT4/FP6 exchange or a PP=2 pipelined prefill
  all-reduce (estimated 1,500-1,800 tok/s).
- Q8_0 above t >= 4 is a lossy exchange; the KL parity numbers above cover the shipped thresholds.
- The code comment calls the 2-slot ping-pong race-free across all 128 syncs. As we read it, that holds because a GPU
  cannot reach sync `s + 2` (same slot) before it has waited on the peer's flag for `s + 1`, which the peer raises
  only after consuming `s`; any path that skips a wait would break it.
- Strata's arithmetic differs from the layer split, so answers are not bit-identical (29 of 61 suite answers
  identical); its copy-engine prompt ring also differs in the last bits from sFNX's GPU-thread ring (39 of 61
  identical). No GeForce pair was tested.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Niko1221/Strata](<https://github.com/Niko1221/Strata>)
- [johnfink8/sfnx](<https://github.com/johnfink8/sfnx>)

## Related techniques

- [Lock-free cross-device handoff via flags in mapped write-combined host memory (cuStreamWaitValue32/WriteValue32)](<./lock-free-cross-gpu-handoff-mapped-host-wait-value.md>)
- [Quantized activation exchange over a slow PCIe link (Q8_0 or f16 + row scale, windowed pipelining)](<./compressed-activation-exchange-over-pcie.md>)
- [Tensor parallel TP=2 over PCIe without P2P (viable for a dense 27B, rejected for small-active MoE and for MLA q/o splits on x4)](<./tensor-parallel-tp2-over-pcie.md>)
- [Pipeline-parallel layer split across GPUs (PP2, contiguous layer blocks)](<./pipeline-parallel-layer-split.md>)
- [Sampling over a vocab-split lm_head across GPUs (local reduce, tiny gather)](<./vocab-sharded-sampling-across-gpus.md>)
- [Handling a second GPU in a slow chipset PCIe slot](<./slow-pcie-slot-second-gpu-options.md>)
- [Fused one-shot all-reduce + residual + RMSNorm (+ quant, + MoE finalize)](<../launch-fusion/fused-allreduce-residual-rmsnorm.md>)
- [CUDA graphs per speculative verify width (dual-GPU decode + verify)](<../launch-fusion/cuda-graphs-per-verify-width.md>)
- [Cross-GPU ping-pong probe as a topology gate](<../methodology/cross-gpu-pingpong-topology-probe.md>)
- [Asymmetric PCIe 4.0 x16 + PCIe 3.0 x4 PCH TP=2 wire ceiling and WC-read pitfalls](<./asymmetric-pch-pcie-tp2-wire-ceiling-findings.md>)

<!-- END GENERATED REFERENCES -->
