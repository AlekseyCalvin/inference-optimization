---
id: gdn-decode-register-resident-state
name: GDN decode with the head's 128x128 state in registers, gated norm fused
category: linear-attention-ssm
secondary_categories:
  - launch-fusion
  - low-level-gpu
summary: Give each (sequence, value head) its own block (or group of blocks), load the head's
  128x128 recurrent state slice from global memory into registers once per step, apply the gated
  delta rule token by token in FP32, store the state once, and finish with the gated RMSNorm and
  output gate in the same kernel, so decode touches the state exactly once per step and needs no
  separate norm launch.
hardware:
  - RTX 5090 (sm_120a)
  - H100 (sm_90a)
  - H200 (sm_90a)
  - B200 (sm_100a)
  - MI325X (gfx942)
  - RTX 3090 (sm_86)
hardware_features:
  - register file capacity
  - warp shuffles
  - block reductions through shared memory
model_features:
  - Gated DeltaNet linear attention, 128x128 state per value head
  - 16 key heads, 32 or 48 value heads
  - gated RMSNorm output with silu(z) or sigmoid(z)
models:
  - Qwen3.5 0.8B-9B
  - Qwen3.8-27B
  - Twin-Turbo-709 (Qwen3.8-27B fine-tune)
  - Qwen3.8-Flash-Next
bottleneck: memory bandwidth
related:
  - gdn-decode-persistent-prefetch
  - gdn-decode-transposed-zero-barrier
  - gdn-decode-amd-gfx942-layouts
  - gdn-decode-value-column-split
  - gdn-state-half-precision-storage-fp32-math
  - gdn-gated-rmsnorm-half-warp
  - gdn-output-gate-type-from-checkpoint
  - gdn-token-walk-recurrent-prefill
  - replay-ssm-verify-rollback
projects:
  - project: pocket-engine
    status: superseded
    date: 2026-10-12
    result: "RTX 5090: at memory bandwidth (~1.8 TB/s); B200: stuck at ~1.75 TB/s, which motivated
      gdn_decode"
  - project: switchyard
    status: superseded
    date: 2026-10-12
    result: "single-stream TTFT 44 ms vs vLLM 28 ms on Qwen3.5 small models: one block per head starves
      single-sequence prefill"
  - project: q38x
    status: default
    date: 2026-12-07
    result: unmeasured
  - project: qfnx
    status: default
    date: 2026-12-08
    result: error <= 2.5e-6 (F32 state) / <= 1.1e-3 (F16 state) vs reference; 36 layers of state per
      sequence 61.0 MB (F16) vs 117.7 MB (F32)
  - project: "other:sm52-llama-cpp"
    status: adopted
    date: 2026-12-11
    result: "GTX TITAN X (sm_52), Qwen4-35B-A3B (30 GDN layers, S=128): coalesced 16-lane 2x float4
      (LDG.E.128/STG.E.128) + 1 KB SMEM k/q cache + __launch_bounds__(256, 4) crushed registers
      from 102-110 -> 44-62 (2x GM200 occupancy): n=1 25.98 -> 14.50 us (1.79x), n=3 39.30 ->
      25.5 us (1.54x), replay n=3 42.82 -> 32.51 us (1.32x), n=6 s=2 89.47 -> 75.97 us (1.18x),
      snap3 21.73 -> 12.26 us (1.77x); global_max_abs 2.98e-7 (~1 ULP), compute-sanitizer 0 errors"
lineage:
  origin: The math follows flash-linear-attention's fused_recurrent gated delta rule kernel (the
    semantics vLLM and HF use). The register-resident one-block-per-head layout with fused gated
    norm is original to the switchyard-cuda engine (Claude Code session for the project team,
    2026-10-12), carried into pocket-engine; q38x and qfnx use q4x's transposed per-warp layout.
  credit:
    - fla-org (flash-linear-attention fused_recurrent)
    - Claude Code for the project team (switchyard-cuda, pocket-engine)
    - the project team sessions (q4x, q38x, qfnx)
    - syv-ai (HyperQwen, FP16 GDN state; credited by the q38x harvest record, unconfirmed in code)
  confidence: medium
  source_urls:
    - https://github.com/fla-org/flash-linear-attention
---

## What it does

Gated DeltaNet decode is memory-bound: every token reads and writes its head's whole 128x128 state (25 MB per
request per step on Qwen3.5-9B in bf16, across all GDN layers). The kernel's job is to touch that state exactly once
per step. This design loads the slice into registers at kernel start, runs every token of the step (one token for
decode, T for verify or a short prompt) against the registers, writes the state back once, and normalizes and gates
the outputs before leaving, so the separate norm kernel and its launch disappear.

## How it works

**Math per token** (identical in every project; pocket-engine and qfnx comments spell it out):

```
q, k  = l2norm(q), l2norm(k)        with l2norm(x) = x * rsqrt(sum x^2 + 1e-6); q also scaled by 1/sqrt(128)
beta  = sigmoid(b)
g     = exp(-exp(A_log) * softplus(a + dt_bias))
S    *= g
delta = (v - k^T S) * beta
S    += k delta^T
o     = q^T S
y     = rmsnorm(o) * norm_w * act(z)     act = silu or sigmoid, per checkpoint
```

State math is FP32 in registers; storage between steps is f32, bf16 or fp16.

**Column-pair layout (switchyard, pocket-engine `gdn_recurrent`).** One 256-thread block per (sequence, value
head). Threads 2j and 2j+1 hold rows 0..63 and 64..127 of state column j (64 floats each). `k^T S` and `q^T S` per
column are a pair sum; the scalars (q.k terms, norms) need two block-wide reductions per token. No shared memory
for the state itself, which is why pocket-engine kept it as the AMD fallback and the decode-row path of mixed steps
(it needs no shared-memory budget).

**Transposed per-warp layout (q4x, then q38x and qfnx).** State stored as `S[hv][dv][dk]`. Each warp owns whole dv
rows (2 in q4x, 4 in q38x/qfnx) and each lane holds 4 consecutive dk values, so a row is one coalesced 64-bit load
per lane and `k^T S` is a warp shuffle reduction. Grid `(nv, 8)` with 128 threads covers 16 dv per CTA in q38x/qfnx.
qfnx computes g and beta for up to 128 tokens in T threads once per CTA into shared memory, then every warp reads
them. The details and numbers are on [gdn-decode-transposed-zero-barrier](<./gdn-decode-transposed-zero-barrier.md>).

**Fused norm.** pocket-engine's gdn_recurrent ends with the gated RMSNorm with silu(z) (and an FP8 copy for the
out_proj GEMM when asked). q38x uses `silu(z)` (`output_gate_type = "swish"` for Qwen3.8-27B); qfnx selects silu or
sigmoid at launch because Qwen3.8-Flash-Next's config says sigmoid.

## Why it fits the hardware and the model

A 128x128 f32 slice is 64 KB, exactly 64 registers per thread across 256 threads, which fits within the 255-register
limit with room for the rest. Holding it in registers means every token of a verify step reuses the state without
touching memory, so a T-token verify costs one state read and one write plus T sets of q/k/v loads. Fusing the norm
saves a launch and a round trip of the outputs, which matters at decode where kernels are microseconds long.

It stops being enough when the GPU's bandwidth outruns one block's serial load-compute-store: on a B200 the kernel
moved state at 1.75 TB/s, the same as on an RTX 5090. That led to the persistent prefetching kernel
([gdn-decode-persistent-prefetch](<./gdn-decode-persistent-prefetch.md>)). It is also the wrong shape for prefill of one long sequence: one block per head
means 32 or 48 busy blocks walking tokens serially.

## Results

| Project | Hardware | Result |
|---|---|---|
| pocket-engine | RTX 5090 | at memory bandwidth, about 1.8 TB/s |
| pocket-engine | B200 | about 1.75 TB/s, latency-bound; replaced by gdn_decode (64 seqs x 48 heads 115 -> 78 us) |
| switchyard | H100 / RTX 5090, Qwen3.5 0.8B-4B | single-stream time to first token 44 ms vs vLLM 28 ms, because prefill of one sequence used one block per head |
| qfnx | RTX 3090 / 5090, Qwen3.8-Flash-Next | max error <= 2.5e-6 with F32 state, <= 1.1e-3 with F16 state; F16 state halves per-sequence state from 117.7 MB to 61.0 MB over 36 layers. The same kernel file's chunk-32 WY prefill ("gdn core (WY)") measured 41 ms, then 35 ms in a later profile, summed over a local RTX 5090 8,192-token prefill (two different profile setups, not a clean A/B; see gdn-chunked-wy-tensor-core-prefill) |
| q38x | 2x RTX 3090, Qwen3.8-27B | unmeasured in isolation |

## Tradeoffs and pitfalls

- **Wrong gate silently degrades quality.** qfnx's spec text said SiLU(z), but the checkpoint config has
  `output_gate_type = "sigmoid"` (HF `modeling_qwen4_exp.py` line 491). q38x's Qwen3.8-27B uses swish. Read the gate
  type from the checkpoint; see [gdn-output-gate-type-from-checkpoint](<../methodology/gdn-output-gate-type-from-checkpoint.md>).
- **Key-head mapping differs by geometry and layout.** 32 value heads over 16 key heads is `kh = hv / 2`; 48 value
  heads is `kh = hv / 3` (q38x's header calls this out); GGUF tiled order is `kh = hv % 16`.
- **Serial over tokens.** Prefill of one long sequence through this kernel is latency-bound; use a chunked kernel
  for prompts (gdn-chunked-wy-tensor-core-prefill).
- Register pressure: f32 state plus the per-token vectors leaves little headroom; adding features (snapshots,
  replay capture) can push the kernel into spills.
- FP16 state storage needs FP32 math; the 1.1e-3 F16-state error in qfnx is storage rounding accumulated over steps.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [fla-org/flash-linear-attention](<https://github.com/fla-org/flash-linear-attention>)

## Related techniques

- [Persistent prefetching GDN decode kernel](<./gdn-decode-persistent-prefetch.md>)
- [Zero-smem, zero-barrier GDN decode with transposed state and streaming stores](<./gdn-decode-transposed-zero-barrier.md>)
- [AMD gfx942 GDN decode layouts with wide per-thread column groups](<./gdn-decode-amd-gfx942-layouts.md>)
- [Value-column split of a head across blocks in GDN decode](<./gdn-decode-value-column-split.md>)
- [Half-precision (FP16/BF16) Gated DeltaNet recurrent state with FP32 math](<./gdn-state-half-precision-storage-fp32-math.md>)
- [Gated RMSNorm for GDN outputs with a half-warp per head](<./gdn-gated-rmsnorm-half-warp.md>)
- [Read the GDN output gate type from the checkpoint config (sigmoid, not SiLU)](<../methodology/gdn-output-gate-type-from-checkpoint.md>)
- [Token-walk recurrent GDN prefill kernels (non-chunked)](<./gdn-token-walk-recurrent-prefill.md>)
- [ReplaySSM: read-only recurrent state during verify, replay accepted tokens](<./replay-ssm-verify-rollback.md>)

<!-- END GENERATED REFERENCES -->
