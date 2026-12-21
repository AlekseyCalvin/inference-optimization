---
id: rdna3-wave32-dpp-ordered-reduction
name: "RDNA3 wave32 DPP ordered reduction: eliminate bpermute and shfl overhead while preserving the FMA association tree"
category: low-level-gpu
secondary_categories:
  - numerics
  - quant-weights
summary: >-
  On gfx1100, replace generic shuffle/permute sequences in a planar Q6 row8 GEMV reduction with
  permlanex16 plus DPP cross-lane adds while preserving the exact 16->8->4->2->1 FMA association.
  VGPRs fall 130/136 -> 111/112, bpermutes 320 -> 0, waitcnt sites 232 -> 57, code 10,908 -> 9,784
  bytes; FFN-down gains 3.995%, QKV 1.704%, narrow V 7.966%, 55/55 exact, and complete marked wall
  improves 1.634% (3/3). Q4/Q5 row8 DPP variants were rejected as mixed, so this is not a blanket
  switch.
hardware:
  - Radeon Pro W7900 (gfx1100, RDNA3)
  - Radeon 8060S (gfx1151, Strix Halo RDNA3.5 APU) related selected-variant adoption
hardware_features:
  - wave32
  - DPP (ds_swizzle / __builtin_amdgcn_ds_swizzle, permlanex16)
  - cross-lane add via DPP row broadcast
  - bpermute elimination
  - VGPR budget/occupancy
  - waitcnt reduction
models:
  - Qwen3.8-27B (gfx1100, planar Q6_K row8 decode; FFN-down, recurrent QKV, narrow V roles)
  - Qwen3.8 (gfx1100 planar Q6_K row8 decode; gfx1151 selected Q5_K/Q6_K col4/col8 ordered DPP variants)
model_features:
  - quantized decode GEMV with planar Q6_K row8 layout
  - per-row reduction across 32 lanes
  - tight VGPR budget
  - ordered FP32/BF16 accumulation that must stay bit-exact
bottleneck: compute
related:
  - amd-dpp-wave-reductions
  - waves-per-eu-vgpr-ceiling-gfx906
  - launch-bounds-register-cap-occupancy
  - shared-memory-bank-conflict-avoidance
  - warp-per-row-full-k-skinny-gemv
  - gfx906-quant-decode-instruction-budget
  - q6k-q5k-plane-reorder-gemv
projects:
  - project: hipengine
    status: default
    date: 2026-08-22
    result: >-
      W7900 gfx1100 planar Q6_K row8 decode: static code 10,908 -> 9,784 bytes, instruction slots
      2,107 -> 1,775, logical/allocated VGPR 130/136 -> 111/112, bpermutes 320 -> 0, waitcnt sites
      232 -> 57, LDS 1 KiB and scratch 0 unchanged; role timings FFN-down +3.995%, recurrent QKV
      +1.704%, narrow V +7.966% over 15 counterbalanced event rounds with three launches/sample;
      promotion complete marked transition median 58.693 -> 57.734 ms (-1.634%), 3/3 wins, 55/55
      exact, KL max 1.2086e-7, top-1 16/16
  - project: hipengine
    status: rejected
    date: 2026-08-22
    result: >-
      Q4 row8 DPP role medians were mixed (attn_q +1.178%, projected -1.059% family / ~0.18%
      wall); Q5 row8 DPP was mixed (+2.082%, +3.559%, projected ~0.11% wall). Both rejected; DPP
      is not a blanket switch for every Q6/Q5/Q4 row8 role.
lineage:
  origin: >-
    Original to hipEngine's gfx1100 planar Q6_K row8 decode kernel. The candidate changes only the
    wave peer-transfer instruction form, replacing generic shuffles with permlanex16 plus DPP adds
    while keeping the retained FMA stream, 16->8->4->2->1 association, four-wave LDS publication,
    serial wave sum, BF16 store, payload and ABI unchanged.
  credit:
    - shisa-ai/hipEngine contributors
  confidence: high
  source_urls:
    - https://github.com/shisa-ai/hipEngine
    - https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kernels/hip_gfx1100/quant/gguf_q6_k_t16_gemv.hip
    - https://github.com/shisa-ai/hipEngine/blob/main/docs/KERNELS.md
---

## What it does

The baseline planar Q6 row8 decode reduction combines lane partials with generic wave shuffles and
permutations. On RDNA3 wave32, `bpermute` moves data across lanes but costs extra issue slots and
register pressure. This technique replaces those peer transfers with the RDNA3 DPP network:
`permlanex16` for the half-wave exchange plus DPP cross-lane adds for the remaining reduction
steps, while preserving the exact 16 -> 8 -> 4 -> 2 -> 1 FMA association order.

The change is instruction-form only. It keeps the same FMA stream, four-wave LDS publication,
serial wave sum, BF16 store, payload and ABI, so outputs stay bit-exact. On gfx1100 it lowers
logical/allocated VGPR from 130/136 to 111/112, eliminates all 320 bpermutes, cuts waitcnt sites
from 232 to 57 and reduces code from 10,908 to 9,784 bytes, yielding a 1.634% complete marked wall
win (3/3) and 55/55 exact checks. It is role-specific: Q4 and Q5 row8 DPP variants measured mixed
and were rejected.

## How it works

- **Load a lane layout compatible with DPP exchange.** Each lane holds a fixed set of elements of
  the row. Pairwise adds use DPP row-broadcast/swizzle operations: `permlanex16` for the half-wave
  exchange and DPP adds for the remaining cross-lane steps.
- **Preserve the parent association tree.** The reduction remains 16 -> 8 -> 4 -> 2 -> 1, with
  each level combining the same operand pairs as the original shuffle tree. This is not a
  reassociated reduction; the arithmetic and rounding points are identical, which is why the
  result is bit-exact.
- **Keep intermediates in registers.** The FMA stream stays in registers and avoids materializing
  shuffled intermediates. Removing generic `bpermute` and shuffle/waitcnt sequences reduces VGPR
  use, instruction slots and code size.
- **Keep the rest of the kernel contract unchanged.** The four-wave LDS publication, serial wave
  sum, BF16 store, payload and ABI remain unchanged; only the wave peer-transfer instruction form
  differs. The registered wrapper selects DPP only for rows == 8; rows 1-7, standard Q6, F32,
  residual, prefill and peer-backend paths remain on their existing fallbacks.
- **Related gfx1151 adoption.** `docs/KERNELS.md` records ordered DPP wave reductions in selected
  gfx1151 Q5_K/Q6_K col4/col8 kernels, with the narrow QK exact DPP path winning. Those are related
  adoptions, not part of the gfx1100 15-round promotion measurement.

## Why it fits the hardware and the model

- **RDNA3 wave32 has a useful DPP network.** `permlanex16` plus DPP adds can replace both explicit
  permutes and some shuffle steps at VALU rate, avoiding the issue-slot and register cost of
  `bpermute` on wave32.
- **Skinny decode GEMV is sensitive to instruction issue and VGPRs.** In the planar Q6_K row8
  layout, each lane holds a fixed slice of the row and the reduction is a significant part of the
  kernel. Lowering VGPRs from 136 to 112 and eliminating bpermutes shrinks the instruction stream
  without changing the arithmetic.
- **Bit-exactness is required for the ordered decode path.** The ordered 16 -> 8 -> 4 -> 2 -> 1
  tree and BF16 output are part of the strict accumulation contract. Replacing the transfer
  instructions while keeping the same operand pairs preserves exact outputs (55/55 exact, KL max
  1.2086e-7, top-1 16/16).
- **The win depends on role and shape.** Qwen3.8's FFN-down, recurrent QKV and narrow V roles
  gained 3.995%, 1.704% and 7.966% respectively, but Q4 and Q5 row8 DPP variants were mixed and
  rejected. Admission should stay shape/role-specific rather than treating DPP as a blanket switch.

## Results

Measured on Radeon Pro W7900 (gfx1100, RDNA3), Qwen3.8 planar Q6_K row8 decode, 2026-08-22:

| Static metric | Baseline | DPP candidate | Change |
| --- | ---: | ---: | ---: |
| Code size | 10,908 B | 9,784 B | -1,124 B |
| Instruction slots | 2,107 | 1,775 | -332 |
| Logical / allocated VGPR | 130 / 136 | 111 / 112 | -19 / -24 |
| bpermutes | 320 | 0 | -320 |
| waitcnt sites | 232 | 57 | -175 |
| LDS | 1 KiB | 1 KiB | unchanged |
| Scratch | 0 | 0 | unchanged |

Role timings over 15 counterbalanced event rounds (three launches per sample):

| Role | Gain |
| --- | ---: |
| FFN-down | +3.995% |
| Recurrent QKV | +1.704% |
| Narrow V | +7.966% |

Promotion evidence: complete marked transition median 58.693 -> 57.734 ms (-1.634%), 3/3 wins;
55/55 exact, KL max 1.2086e-7, top-1 16/16. The DPP candidate is the production owner for the Q6
planar row8 path.

Rejected generalizations: Q4 row8 DPP role medians were mixed (attn_q +1.178%, projected -1.059%
family / ~0.18% wall), and Q5 row8 DPP was mixed (+2.082%, +3.559%, projected ~0.11% wall). Both
were rejected.

## Tradeoffs and pitfalls

- **Not a blanket switch.** Only the Q6 planar row8 owner is promoted. Q4 and Q5 row8 DPP variants
  were mixed in role measurements and rejected; keep the fallback and re-measure per role/shape
  before extending DPP.
- **Bit-exactness depends on the association tree.** The reduction must remain the exact
  16 -> 8 -> 4 -> 2 -> 1 tree with the same operand pairing. Reassociating or merging reduction
  levels changes the result and forfeits the strict parity guarantee.
- **Static savings are not the result.** The complete marked wall win is 1.634% (3/3), while role
  timings are 1.7-8.0%; report both and keep the exact-operation gate as part of admission.
- **Scope stays on rows == 8.** Rows 1-7, standard Q6, F32, residual, prefill and peer-backend
  paths remain on their existing fallbacks. The gfx1151 Q5_K/Q6_K col4/col8 DPP adoptions are
  related but separate measurements and do not inherit the gfx1100 15-round promotion result.
- **Peer-transfer instruction form only.** Keep the LDS publication, serial wave sum, BF16 store
  and ABI unchanged; changing any of those changes the kernel contract rather than the transfer
  mechanism.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine>), [Citation 2](<https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kernels/hip_gfx1100/quant/gguf_q6_k_t16_gemv.hip>), [Citation 3](<https://github.com/shisa-ai/hipEngine/blob/main/docs/KERNELS.md>)

## Related techniques

- [DPP lane permutes for wave reductions on CDNA](<./amd-dpp-wave-reductions.md>)
- [waves_per_eu is a VGPR ceiling: when a wave-count declaration buys occupancy and when it buys spill](<./waves-per-eu-vgpr-ceiling-gfx906.md>)
- [Register caps and smaller per-warp work to raise occupancy class](<./launch-bounds-register-cap-occupancy.md>)
- [Shared-memory bank-conflict removal by padding or per-bank replication](<./shared-memory-bank-conflict-avoidance.md>)
- [Warp/wave owns whole weight rows over full K with many nontemporal loads in flight](<../gemm-gemv/warp-per-row-full-k-skinny-gemv.md>)
- [Quant format choice on gfx906 by its decode instruction path (no int8 dot, LUT decode over budget)](<../quant-weights/gfx906-quant-decode-instruction-budget.md>)
- [Q6_K/Q5_K GEMV with lossless bit-plane reorder and byte-permute int-to-float](<../gemm-gemv/q6k-q5k-plane-reorder-gemv.md>)

<!-- END GENERATED REFERENCES -->
