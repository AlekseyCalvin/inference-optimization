---
id: rowsplit-recurrent-prefill-lds-window
name: Four-lane row-split recurrent prefill with a double-buffered four-token LDS window
category: linear-attention-ssm
secondary_categories:
  - low-level-gpu
  - prefill-batching
  - numerics
summary: Map one value column to four lanes (each holding 32 state rows as eight float4 vectors),
  let four waves cover 32 columns per block, and prefetch Q/K/V/scales into a double-buffered
  four-token LDS window so recurrent prefill reads global inputs once and reuses the state in
  registers; gfx1151 Ornith GDN prefill gained 8-10% HTTP throughput and NemoChonk GDP recurrence
  fell 84.5 -> 23.3 ms at 512 tokens.
hardware:
  - Radeon 8060S (gfx1151, Strix Halo RDNA3.5 APU)
hardware_features:
  - wave32
  - four lanes per value column
  - 32 state rows as eight float4 vectors per lane
  - four waves covering 32 value columns per block
  - double-buffered four-token LDS window
model_features:
  - Gated DeltaNet / GDP recurrent prefill
  - GDN q/k normalization, decay and beta fused into the recurrence
  - Householder updates for GDP
  - segmented single-request and batched prefill
models:
  - Ornith-1.5-35B-A3B Q4_K_M (Qwen3.5-MoE family, gfx1151)
  - NemoChonk-Nano-95B-A7B-Preview (gfx1151)
bottleneck: memory bandwidth
related:
  - gdn-token-walk-recurrent-prefill
  - gdn-decode-value-column-split
  - gdn-keyhead-grouped-recurrent-prefill
  - fused-deltanet-gdp-conv-recurrence-norm-megakernel
  - gdn-mixed-step-row-split
  - qwen4-logical-wave-reconstruction-physical64
  - gdn-in-kernel-prefix-snapshot
projects:
  - project: hipengine
    status: default
    date: 2026-12-18
    result: "gfx1151 Ornith Q4_K_M: GDN prefill leaf at 1024 tokens 5.03 -> 2.33 ms (2.2x); production HTTP server pp1024 894.1 -> 965.6 tok/s (+8.0%), pp4096 918.3 -> 1006.7 tok/s (+9.6%), tg128 44.3 tok/s unchanged; model-quality gate mean delta NLL +0.00184, worst category +0.00929, retrieval 16/16 up to 8,192 tokens; at 16,380 tokens drift missed one retrieval answer (15/16), so rowsplit is capped at 8,192 rows and larger prompts use the exact direct nonvolatile recurrence"
  - project: hipengine
    status: default
    date: 2026-12-18
    result: "gfx1151 NemoChonk GDP prefill: recurrence stage at 512 tokens 84.5 -> 23.3 ms; production prefill 710 -> 649 ms (721 -> 789 tok/s); 128-token 0.367 vs 0.378 s, 64-token 0.461 vs 0.467 s; quality gate delta NLL +0.00241, retrieval 16/16"
lineage:
  origin: Adapted from the Qwen4Exp gfx1151 row-split recurrence layout to Ornith's GDN prefill and
    NemoChonk's GDP prefill in shisa-ai/hipEngine; the four-lane value-column ownership and
    double-buffered LDS input window are shared across the two recurrent families.
  credit:
    - shisa-ai/hipEngine contributors
  confidence: high
  source_urls:
    - https://github.com/shisa-ai/hipEngine
    - https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kernels/hip_gfx1100/linear_attn/gdn.hip
    - https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kernels/hip_gfx1151/nemochonk.hip
    - https://github.com/shisa-ai/hipEngine/blob/main/docs/KERNELS.md
---

## What it does

Recurrent prefill walks tokens in order while carrying a state matrix. A column-per-thread or
token-per-block layout either serializes too much work or reads the full state from memory for
every token. This layout assigns one value column to four lanes: each lane owns 32 state rows as
eight `float4` vectors, four waves cover 32 columns per block, and a double-buffered four-token
LDS window prefetches Q/K/V and per-token scales so the recurrence consumes a tile of tokens while
state stays in registers. Ornith's GDN prefill uses it for single and segmented prompts, and
NemoChonk's GDP prefill uses the same ownership for Householder updates with fused q/k
normalization and decay/beta computation.

## How it works

- **Four lanes per value column.** Each value column's 32 state rows are split across four lanes,
  each holding eight `float4` vectors (32 rows total). Four waves cover 32 value columns per
  block, so the state is register-resident during the token walk instead of reloaded per token.
- **Double-buffered four-token LDS window.** Q/K/V rows and per-token scales are staged into a
  four-token LDS window with double buffering, overlapping the next token group's global loads
  with the current recurrence. The window hides global input latency without requiring the whole
  prompt in shared memory.
- **Fused prelude per family.** Ornith GDN keeps q/k normalization, decay and beta computation in
  the recurrence leaf and supports single-sequence and segmented dispatch (`f32_rowsplit` and
  `f32_rowsplit_segments`). NemoChonk GDP fuses q/k normalization, decay/beta, Householder
  updates, row-major state load/store and per-token snapshot writes for `qk_dim == 128` and
  householder 1..6; other shapes use the existing column-warp kernel.
- **Long-context cap.** The row-split GDN arithmetic agrees with the exact direct LDS32 recurrence
  to FP32 round-off and repeats bit-identically, but long-slab drift is real: at 16,380 tokens it
  missed one long-retrieval answer. `GGUF_GDN_PREFILL_ROWSPLIT_MAX_ROWS = 8192` sends larger
  prompts to the exact direct nonvolatile recurrence, and strict-exact keeps that route at every
  size.
- **Fallbacks.** Short/exact recurrence, unsupported `qk_dim`, and strict arithmetic keep the
  existing exact paths; MTP verification and snapshot routes are not forced through row-split.

## Why it fits the hardware and the model

On gfx1151, recurrent prefill is limited by state traffic and sequential token dependencies.
Keeping each value column's 32 state rows in four lanes' registers removes repeated state loads,
and the four-token LDS window gives enough lookahead to hide global input latency. The layout
also maps cleanly onto wave32: four waves cover 32 columns while each lane owns a contiguous
float4 slice. The same geometry works for GDN and GDP because both walk tokens with a per-column
state matrix and per-token decay/beta inputs.

## Results

| Measurement (gfx1151) | Before | After |
|---|---:|---:|
| Ornith Q4_K_M GDN prefill leaf, 1024 tokens | 5.03 ms | 2.33 ms (2.2x) |
| Ornith production HTTP pp1024 | 894.1 tok/s | 965.6 tok/s (+8.0%) |
| Ornith production HTTP pp4096 | 918.3 tok/s | 1006.7 tok/s (+9.6%) |
| Ornith tg128 | 44.3 tok/s | 44.3 tok/s (unchanged) |
| NemoChonk GDP recurrence stage, 512 tokens | 84.5 ms | 23.3 ms |
| NemoChonk production prefill, 512 tokens | 710 ms (721 tok/s) | 649 ms (789 tok/s) |

Ornith quality against the exact route passed up to 8,192 tokens (mean delta NLL +0.00184, worst
category +0.00929, retrieval 16/16); NemoChonk GDP quality showed delta NLL +0.00241 and retrieval
16/16. The NemoChonk combined validation later reran the strict-vs-default gate.

## Tradeoffs and pitfalls

- **FP32 round-off accumulates over long slabs.** The GDN row-split path is not bit-identical to
  the exact recurrence; cap it at the measured safe row count and fall back to exact above it.
  Re-check the cap if the arithmetic or state layout changes.
- **A fast leaf is not a full-model win by itself.** Report the leaf timing and the public HTTP
  route separately; the Ornith HTTP gain includes the whole serving path.
- **Do not use row-split for exact verification or snapshots.** Those routes rely on the exact
  recurrence and per-token state snapshots; keep them on the existing owners.
- **Shape admission matters.** Unsupported `qk_dim` or householder counts must fall back to the
  column-warp prefill kernel rather than reinterpret the layout.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine>), [Citation 2](<https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kernels/hip_gfx1100/linear_attn/gdn.hip>), [Citation 3](<https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kernels/hip_gfx1151/nemochonk.hip>), [Citation 4](<https://github.com/shisa-ai/hipEngine/blob/main/docs/KERNELS.md>)

## Related techniques

- [Token-walk recurrent GDN prefill kernels (non-chunked)](<./gdn-token-walk-recurrent-prefill.md>)
- [Value-column split of a head across blocks in GDN decode](<./gdn-decode-value-column-split.md>)
- [Key-head grouped token-serial GDN prefill](<./gdn-keyhead-grouped-recurrent-prefill.md>)
- [Layer-wise fused DeltaNet/GDP conv1d, decay/beta, recurrence, and gated RMSNorm megakernel](<./fused-deltanet-gdp-conv-recurrence-norm-megakernel.md>)
- [Split mixed-step rows between GDN recurrence and chunked scan](<./gdn-mixed-step-row-split.md>)
- [Logical-wave reconstruction on 64 physical threads for bit-exact quantized decode reductions](<../low-level-gpu/qwen4-logical-wave-reconstruction-physical64.md>)
- [In-kernel GDN prefix-cache snapshot at chunk boundaries](<./gdn-in-kernel-prefix-snapshot.md>)

<!-- END GENERATED REFERENCES -->
