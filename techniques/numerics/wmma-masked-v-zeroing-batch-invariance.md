---
id: wmma-masked-v-zeroing-batch-invariance
name: Zero masked K/V in partially visible WMMA attention tiles to keep verify rows batch-invariant
category: numerics
secondary_categories:
  - attention-kernels
  - speculative
summary: "In multi-row verification, zero masked keys and values before the WMMA operation. Even
  with zero attention weights, staging future values changed rounding in Muse Glimmer. Match the
  tile contents seen by single-token decode."
hardware:
  - Radeon 8060S (gfx1151, Strix Halo RDNA3.5 APU)
hardware_features:
  - BF16/f16 WMMA
  - shared K/V tile staging
  - per-wave causal mask
  - LDS/register tile zeroing
models:
  - Muse Glimmer
model_features:
  - shared decode/verify kernel staging multiple query rows and key tiles
  - causal masking
  - verify row must match AR decode bit-for-bit
  - GQA 16 heads per KV head
  - long context
bottleneck: quality
related:
  - batch-invariant-gemm-numerics
  - match-reference-rounding-points
  - deterministic-fixed-order-reductions
  - gqa-shared-flash-prefill-mma-sync
  - fp8-softmax-probabilities-for-pv-mma
  - reduced-precision-partials-and-attention-accumulation
projects:
  - project: hipengine
    status: default
    date: 2026-11-08
    result: "gfx1151 Muse Glimmer 5-row verify vs 1-row decode differed by one BF16 ulp at one
      element (layer call 13, key_end 35, row 2); zeroing the tile's masked V removed the
      difference, zeroing K did not; over 52 layers the ulp diverged DFlash from AR after 20
      tokens; skip-unseen plus zero-masked-partial-tile fix had no measurable cost and fully
      visible tiles are untouched; zeroing every tile doubled 5-row cost (rejected)"
lineage:
  origin: Original to shisa-ai/hipEngine's Muse Glimmer shared decode/verify attention work on
    gfx1151; it extends batch-invariance requirements from GEMM algorithm selection to the staged
    masked operands of WMMA attention tiles.
  credit:
    - shisa-ai/hipEngine contributors
  confidence: high
  source_urls:
    - https://github.com/shisa-ai/hipEngine
    - https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kernels/hip_gfx1100/attention/muse_glimmer_decode_attention.hip
    - https://github.com/shisa-ai/hipEngine/blob/main/docs/KERNELS.md
    - https://github.com/shisa-ai/hipEngine/blob/main/docs/LESSONS-LEARNED.md
---

## What it does

A shared decode/verify attention kernel stages a block of keys and values once for multiple
query rows. A query row at position `p` masks keys after `p` to probability zero. The natural
assumption is that masked keys contribute nothing because `0 * V = 0`. On gfx1151 that assumption
is false for f16 WMMA when the tile is staged differently between call shapes: a one-row call
stages zeros beyond the row's position, while a five-row verify call stages later rows' real V in
the same tile and multiplies those entries by zero probabilities.

The fix makes masked data explicitly absent at the tile boundary: skip tiles the wave cannot see
at all, and zero the masked K/V entries in tiles the wave sees only partly. Fully visible tiles
are left untouched. The change keeps verify rows bit-identical to AR decode without measurable
cost.

## How it works

The shared kernel stages a 16-key K/V tile into LDS for a block that can hold multiple query
rows, then each wave processes its own query row with its own causal (and optional sliding-window)
mask. The failure mode was not a wrong probability mask; the probabilities of masked keys were
already zero. The problem was the **contents of the zero-probability slots** in the PV WMMA.

1. In a one-row call, keys past the row's position are not staged as real V; the tile contains
   zeros there. In a five-row verify call, the same absolute tile contains real V rows for later
   query positions. Multiplying those V entries by an exact-zero probability still goes through
   the f16 WMMA accumulation path, and the result can differ from the zero-staged call.
2. In the recorded Muse Glimmer failure, five-row verify and one-row decode differed by one BF16
   ulp at a single element (layer call 13, key_end 35, row 2). Over 52 layers that single ulp
   grew into different logits and DFlash diverged from AR after 20 tokens.
3. Random-data synthetic bit-identity tests passed before the fix because they did not reproduce
   the real-model tile content and rounding pattern. The real-model fixture
   `fixtures/muse_glimmer/shared_attention_masked_v_case.npz` reproduces the failure, and
   `tests/test_gpu_muse_glimmer_shared_decode_attention.py::test_masked_keys_cannot_move_a_verify_row`
   guards it.

The implemented tile policy is:

- **Unseen tile:** if the wave's visible key range does not intersect the tile at all, skip the
  tile and leave the row's softmax/output state untouched.
- **Partially visible tile:** zero the K fragment entries and the V fragment entries outside the
  row's causal/window range before the QK/PV WMMAs, so the arithmetic sees the same zeros a
  one-row call would stage.
- **Fully visible tile:** do nothing extra; every entry is legitimate for every row sharing it.

An ablation isolated the source: zeroing K alone did not remove the difference, while zeroing V
did. The masked V rows are the operand that reaches the PV WMMA with a zero probability. Zeroing
every tile instead of only partial tiles doubled the five-row cost and was rejected.

## Why it fits the hardware and the model

The shared-row kernel packs the KV head's 16 Q heads into the 16-row WMMA tile and reuses each
staged K/V tile across the verify block's query rows, which is what makes long-context verify
affordable. That same sharing is what exposes the batch-invariance hazard: different verify widths
stage different real V content into the masked slots of a boundary tile.

Muse Glimmer uses DFlash speculative decoding, where a verify row must match the AR decode step
at its position so accepted IDs can be compared directly. The causal mask is exact mathematically,
but f16 WMMA's result depends on the staged masked V entries, so the staged tile must be
batch-invariant too. The fix adds work only on the boundary tile of each row's visible range and
skips wholly unseen tiles, so the common fully visible tiles keep their cost. This complements
[batch-invariant-gemm-numerics](<./batch-invariant-gemm-numerics.md>) (which pins GEMM algorithm selection) and
[match-reference-rounding-points](<./match-reference-rounding-points.md>) by extending invariance to staged masked operands inside
attention.

## Results

| Check | Observation |
|---|---|
| Five-row verify vs one-row decode, Muse Glimmer on gfx1151 | One BF16 ulp at a single element (layer call 13, key_end 35, row 2) |
| Ablation: zero masked K only | Did not remove the difference |
| Ablation: zero masked V | Removed the difference |
| Full-model effect before fix | The ulp grew over 52 layers; DFlash diverged from AR after 20 tokens |
| Synthetic random-data bit-identity tests | Passed before the fix; real-model fixture reproduces the failure |
| Fix cost | Skip unseen tiles and zero only partially visible tiles: no measurable cost; fully visible tiles untouched |
| Zeroing every tile | Doubled the five-row cost; rejected |

Production status: the fix is part of the shared decode/verify attention kernel; verify rows are
bit-identical to AR decode.

## Tradeoffs and pitfalls

- **Masking probabilities is not enough.** The staged masked operands must match between call
  shapes; f16 WMMA is not invariant to the contents of entries multiplied by an exact-zero
  probability. Zero both K and V in partially visible tiles.
- **Zero only partial tiles and skip unseen tiles.** Zeroing every tile doubled the five-row cost;
  the boundary-only policy kept the fix free in the measured workload.
- **Random kernel tests can miss it.** Use real-model activations and a full-model batch-invariance
  check at single-element/ULP granularity, then verify generated IDs over long speculative
  generation. The regression fixture is
  `fixtures/muse_glimmer/shared_attention_masked_v_case.npz`.
- **The V ablation identifies the PV path.** Zeroing K alone did not fix the failure, so an
  implementation that only zeroes K is still broken.
- **Scope.** This is parity between the shared kernel's AR decode and verify calls; other kernels
  whose tile staging changes with query width or split geometry need the same masked-operand check.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine>), [Citation 2](<https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kernels/hip_gfx1100/attention/muse_glimmer_decode_attention.hip>), [Citation 3](<https://github.com/shisa-ai/hipEngine/blob/main/docs/KERNELS.md>), [Citation 4](<https://github.com/shisa-ai/hipEngine/blob/main/docs/LESSONS-LEARNED.md>)

## Related techniques

- [Batch-invariant GEMM numerics (fixed shapes, pinned algorithms)](<./batch-invariant-gemm-numerics.md>)
- [Matching the reference engine's rounding points (SGLang/FA3/Marlin)](<./match-reference-rounding-points.md>)
- [Deterministic fixed-order reductions instead of float atomics](<./deterministic-fixed-order-reductions.md>)
- [FlashAttention-2-style mma.sync prompt attention sharing K/V tiles across the GQA group](<../attention-kernels/gqa-shared-flash-prefill-mma-sync.md>)
- [FP8 (E4M3) softmax probabilities for the PV MMA: range scaling and packing](<./fp8-softmax-probabilities-for-pv-mma.md>)
- [BF16/FP16 partial sums and FP16 attention accumulation under precision rules](<./reduced-precision-partials-and-attention-accumulation.md>)

<!-- END GENERATED REFERENCES -->
