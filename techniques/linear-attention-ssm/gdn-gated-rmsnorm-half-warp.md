---
id: gdn-gated-rmsnorm-half-warp
name: Gated RMSNorm for GDN outputs with a half-warp per head
category: linear-attention-ssm
secondary_categories:
  - launch-fusion
  - low-level-gpu
summary: Apply GDN's output norm y = o / rms(o) * w * silu(z) per (token, head) with one half-warp
  per head, each lane holding 8 of the head's 128 outputs as one 16-byte load, so all 32 lanes work
  and the reduction is 4 xor-shuffles; one block per token walks the heads, and the kernel can also
  write an FP8 copy for the out_proj GEMM.
hardware:
  - RTX 5090 (sm_120a)
  - B200 (sm_100a)
  - H100 (sm_90a)
  - H200 (sm_90a)
hardware_features:
  - 16-byte vector loads and stores
  - half-warp xor-shuffle reductions
model_features:
  - "Gated DeltaNet output gate: per-head RMSNorm over 128 values times silu(z)"
  - 16 key heads, 32 or 48 value heads
models:
  - Qwen3.5 0.8B-9B
  - Qwen3.8-27B
bottleneck: latency/launch
related:
  - gdn-decode-register-resident-state
  - gdn-decode-persistent-prefetch
  - gdn-causal-conv1d-silu-fused
  - producer-epilogue-activation-quant
  - gdn-output-gate-type-from-checkpoint
  - undo-gguf-gdn-conventions-at-load
projects:
  - project: pocket-engine
    status: default
    date: 2026-10-14
    result: "Qwen3.5-9B 64k-token prompt: RTX 5090 22.6 -> 15.5 ms in gdn_norm; B200 28 -> 15 ms"
  - project: "other:sm52-llama-cpp"
    status: adopted
    date: 2026-12-11
    result: "GTX TITAN X (sm_52), Qwen4-35B-A3B (30 GDN layers, sigmoid output gate with strided
      z_2d view): fusing {RMS_NORM, MUL, [VIEW,] UNARY(SIGMOID), MUL} into 1 coalesced float4
      warp-per-head kernel (29 regs, 0 B SMEM) cut per-layer time from 13.9 -> 2.85 us at n=3
      (4.9x) and 18.4 -> 4.00 us at n=6 s=2 (4.6x), eliminating 60-90 launches/step;
      5,146,368/5,146,368 bit-exact (0.0 diff), compute-sanitizer 0 errors"
lineage:
  origin: Original to pocket-engine (no external source cited in the commits or transcript); found
    from a B200 profile
  credit:
    - project contributors (pocket-engine sessions)
  confidence: high
  source_urls: []
---

## What it does

After the recurrence, every GDN head's 128 outputs pass through a gated RMSNorm before `out_proj`:

```
y[t, h, :] = o[t, h, :] / sqrt(mean(o^2) + eps) * norm_w * silu(z[t, h, :])
```

For decode this is fused into the recurrence kernel. For prompts, the chunked scan writes raw outputs and a separate
kernel normalizes them in place. That kernel is pure memory traffic over `T x Hv x 128` values, so its layout
decides whether it runs at bandwidth or at latency.

## How it works

`gdn_norm`, one block per token of a multi-token sequence (single-token and speculative rows are skipped because
gdn_decode / gdn_recurrent already normalized them):

- Warp w takes heads `2w` and `2w + 1`, then `2w + 16`, `2w + 17`, ... (a 256-thread block of 8 warps covers 16 heads
  per round). Lanes 0-15 handle the first head, lanes 16-31 the second.
- Lane l of a half-warp loads outputs `8 (l % 16) .. + 7` of its head as one 16-byte load (8 x bf16), and the
  matching 8 gate inputs `z` from the projection rows, also one 16-byte load.
- Sum of squares: 8 FMAs per lane, then `__shfl_xor_sync` with masks 1, 2, 4, 8, which stays inside the half-warp.
- Scale, multiply by the norm weight (two `float4` loads) and `silu(z)`, store 16 bytes of bf16 in place.
- With `fmode` set, the same values are also quantized to an FP8 copy (`quant8`) for the out_proj GEMM, so no
  separate quantize kernel runs (see [producer-epilogue-activation-quant](<../launch-fusion/producer-epilogue-activation-quant.md>)).
- When `Hv` is not a multiple of 16 heads per round, the inactive half-warp still takes part in the shuffles
  (`active = false` only suppresses its loads and stores), so the full-warp shuffle mask stays valid.

The same `gdn_gate8z` helper is used at the end of the decode kernels, so the math is one code path.

## Why it fits the hardware and the model

A head is 128 values = 256 bytes of bf16: exactly 16 lanes x 16 bytes. Giving a whole warp to one head (the
previous version, `eb43fe8`, already with 16-byte loads) left half the lanes idle, because 16 lanes already cover
the head; the half-warp layout puts two heads in each warp so every lane issues one full-width load, and the
reduction needs 4 shuffle steps instead of 5. With one block per token, each block has many
independent heads to work on, which hides load latency without dependent load chains.

## Results

From commit `[revision omitted]` and the pocket-engine session:

| Hardware | Workload | Before | After |
|---|---|---|---|
| RTX 5090 | Qwen3.5-9B, 64k-token prompt, total time in gdn_norm | 22.6 ms | 15.5 ms |
| B200 | same | 28 ms | 15 ms |

The commit notes both the conv and the norm were latency-bound on the B200, "where these changes matter more".

## Tradeoffs and pitfalls

- **Dependent-load chains expose L2 latency.** An earlier layout with one warp per (token, head) on H100 walked
  heads with a chain of dependent loads and exposed L2 latency; moving to a block per token with a warp per head
  (`eb43fe8`), then a half-warp per head (`[revision omitted]`), fixed it.
- **Which gate.** Qwen3.5 and Qwen3.8-27B use silu(z) (swish); Qwen3.8-Flash-Next's config says sigmoid(z), and
  q4x's Qwen4 kernel `gdn_gated_rmsnorm_sigmoid` uses sigmoid too. Read `output_gate_type` from the checkpoint; see
  [gdn-output-gate-type-from-checkpoint](<../methodology/gdn-output-gate-type-from-checkpoint.md>).
- **Norm weight convention.** GGUF checkpoints fold +1 into some norm weights; undo that at load, not in the kernel
  (see [undo-gguf-gdn-conventions-at-load](<../model-specific/undo-gguf-gdn-conventions-at-load.md>)).
- In-place normalization means the raw outputs are gone afterwards; anything that needs them (debug dumps, a
  different FP8 scale) must read before this kernel.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [GDN decode with the head's 128x128 state in registers, gated norm fused](<./gdn-decode-register-resident-state.md>)
- [Persistent prefetching GDN decode kernel](<./gdn-decode-persistent-prefetch.md>)
- [Parallel causal depthwise conv1d + SiLU (+ q/k L2-norm) for GDN](<./gdn-causal-conv1d-silu-fused.md>)
- [Producer kernels emit the next GEMV's quantized activations](<../launch-fusion/producer-epilogue-activation-quant.md>)
- [Read the GDN output gate type from the checkpoint config (sigmoid, not SiLU)](<../methodology/gdn-output-gate-type-from-checkpoint.md>)
- [Undo GGUF Gated DeltaNet conventions at load (folded +1 norms, A = -exp(A_log), tiled value-head order)](<../model-specific/undo-gguf-gdn-conventions-at-load.md>)

<!-- END GENERATED REFERENCES -->
