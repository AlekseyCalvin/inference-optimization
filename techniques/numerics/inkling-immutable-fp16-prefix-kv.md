---
id: inkling-immutable-fp16-prefix-kv
name: Immutable FP16 prefix KV storage with FP32 tail for long-context decode
category: numerics
secondary_categories:
  - attention-kernels
  - quant-weights
summary: >-
  After the first output, pack complete 64-row KV tiles on eligible dense 3:1 banks from FP32 to
  FP16 for ordinary auto decode starting at 8,192 prompt tokens, while local rings, partial tiles
  and all later writes remain FP32. Separate grids read the immutable FP16 prefix and the FP32
  tail into the same FP32 partials; packing reuses the original allocation and temporarily needs
  one half-width array. On gfx1100, 32K decode rises 43.91 -> 46.56 tok/s and 16K 47.80 -> 49.19
  tok/s with 128 matched IDs, ΔNLL -0.00017 over 4,030 tokens, and retrieval 16/16.
hardware:
  - Radeon Pro W7900 (gfx1100, RDNA3)
hardware_features:
  - 64-row KV tile packing
  - FP16/FP32 mixed storage
  - separate prefix/tail attention grids
  - FP32 partial accumulation
  - allocation reuse
models:
  - Inkling 2 Mini (gfx1100, long-context decode; 3:1 grouped KV banks; prompt >= 8,192 tokens)
model_features:
  - long-context auto decode
  - dense 3:1 KV banks with complete 64-row tiles eligible for packing
  - local rings, partial tiles, and later writes must remain FP32
  - speculative and explicit-FP32 requests keep the original layout
  - quality budget allows tiny ΔNLL
bottleneck: memory bandwidth
related:
  - selective-bf16-shadow-copies
  - bf16-q-with-fp8-kv
  - reduced-precision-partials-and-attention-accumulation
  - gdn-state-half-precision-storage-fp32-math
  - split-kv-flash-decoding
  - paged-kv-page-table-ring-lookahead
projects:
  - project: hipengine
    status: default
    date: 2026-12-14
    result: >-
      gfx1100 Inkling 2 Mini streaming auto-decode: 32K 43.91 -> 46.56 tok/s (validation pair,
      +6.0%; tuning record reports 6.16% over four alternating streaming pairs against explicit
      FP32 KV), 16K 47.80 -> 49.19 tok/s; 128 greedy IDs matched at six depths; 126 graph
      replays; 339 unit + 46 focused guard + 12 replay/profile checks; quality gate ΔNLL -0.00017
      over 4,030 tokens, retrieval 16/16; superseded variant that also packed later writes
      measured 32K 43.99 -> 47.00 and 16K 47.98 -> 49.46 but was replaced by the immutable-prefix
      design to keep FP32 writes and avoid stale-tile hazards; read-bandwidth optimization, not a
      reduction in allocated KV capacity
lineage:
  origin: >-
    Original to hipEngine's gfx1100 Inkling 2 Mini long-context decode path. The immutable-prefix
    layout packs complete 64-row tiles on eligible dense 3:1 banks from FP32 to FP16 after prompt
    prefill, keeps mutable rings and partial tiles FP32, and launches separate prefix/tail grids
    into the existing FP32 partial combine. It builds on hipEngine's FP32 relative-bias/sink
    decode attention and graph lifecycle.
  credit:
    - shisa-ai/hipEngine contributors
  confidence: high
  source_urls:
    - https://github.com/shisa-ai/hipEngine
    - https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kernels/hip_gfx1100/attention/inkling2_flash_decode.hip
    - https://github.com/shisa-ai/hipEngine/blob/main/docs/KERNELS.md
---

## What it does

Inkling 2 Mini's decode KV cache is FP32, and long-context decode is dominated by reading it. Once
the prompt has produced its first output, the already-written prefix is immutable for the rest of a
normal auto-decode stream. This technique exploits that immutability: after the first output, when
the prompt length is at least 8,192 tokens, eligible complete 64-row tiles on dense 3:1 KV banks
are packed from FP32 to FP16, while local rings, partial tiles and all later writes remain FP32.
Separate attention grids read the immutable FP16 prefix and the FP32 tail into the same FP32
partials, preserving accumulation precision and reduction order.

On gfx1100, 32K streaming auto-decode rises from 43.91 to 46.56 tok/s and 16K from 47.80 to 49.19
tok/s, with 128 matched greedy IDs, ΔNLL -0.00017 over 4,030 tokens, and retrieval 16/16. This is a
read-bandwidth optimization, not a reduction in allocated KV capacity.

## How it works

1. **Eligibility and timing.** After the first output, when the prompt length is at least 8,192
   tokens, scan complete 64-row tiles on dense 3:1 banks. Local rings, partial tiles and any tile
   that may receive later writes stay FP32. Prefix tiles are packed from FP32 to FP16 in place or
   by reusing the original allocation, temporarily requiring one half-width array. The layout
   change happens after releasing the captured graph from the one-row prompt tail, so no captured
   graph points at the old layout.
2. **Separate grids for mixed storage.** Attention launches one grid over the immutable FP16 prefix
   and another over the remaining FP32 tail (plus local rings and partial tiles). Both produce
   FP32 partials and feed the existing fixed-order combine, so accumulation precision and reduction
   order are unchanged. The attention kernels read FP16 prefix values and convert them to FP32
   before arithmetic.
3. **Fallback and reporting.** Explicit FP32 requests and speculative decoding keep the original
   FP32 layout, because later writes or speculative rollback could invalidate packed tiles. The
   runtime reports mixed storage and packed bank/row counts. The first output's transition is
   forced through the same scoring path to validate quality at the boundary.

Reusable ideas: exploit the immutability of the post-prompt KV prefix to store it at lower
precision while keeping the mutable tail and rings FP32; split attention into prefix/tail grids
that share FP32 partial accumulation; change layout only after releasing captured graphs; require
a minimum prompt length and complete tiles; keep explicit-FP32 and speculative paths untouched.
This is distinct from weight shadow copies ([selective-bf16-shadow-copies](<../quant-weights/selective-bf16-shadow-copies.md>)) and from FP8 KV
quantization ([bf16-q-with-fp8-kv](<../attention-kernels/bf16-q-with-fp8-kv.md>)).

## Why it fits the hardware and the model

- **Long-context decode is KV read-bandwidth bound.** FP32 KV doubles the read bytes relative to
  FP16, and the post-prompt prefix is read-only for ordinary auto decode. Packing complete prefix
  tiles to FP16 halves the bytes read for that prefix without changing the mutable tail.
- **Inkling 2 Mini has dense 3:1 banks with 64-row tiles.** The eligible dense banks provide
  complete 64-row tiles that can be packed while local rings, partial tiles and later writes stay
  FP32. The 3:1 grouped layout and 64-slot partial combine remain intact.
- **FP32 partials and fixed-order combine preserve precision.** Separate prefix and tail grids
  write FP32 partials into the existing combine, and the attention kernels convert FP16 prefix
  values to FP32 before arithmetic. The reduction order and accumulation precision are unchanged,
  keeping the quality effect tiny (ΔNLL -0.00017, retrieval 16/16).
- **Allocation reuse avoids a capacity cost.** Packing reuses the original allocation and only
  temporarily needs one half-width array, so the change does not require a second KV cache. The
  measured effect is read-bandwidth speedup, not reduced allocated capacity.
- **Graph lifecycle and request class gate the transition.** Releasing the captured one-row prompt
  tail graph before changing layout prevents stale graph references; explicit FP32 and
  speculative requests stay on the original layout because their later writes or rollback could
  invalidate packed tiles.

## Results

Measured on Radeon Pro W7900 (gfx1100, RDNA3), Inkling 2 Mini streaming auto-decode, 2026-12-14:

| Context | Explicit FP32 KV | Immutable FP16 prefix | Change |
| ---: | ---: | ---: | ---: |
| 32K | 43.91 tok/s | 46.56 tok/s | +6.0% validation pair (tuning record reports 6.16% over four alternating streaming pairs) |
| 16K | 47.80 tok/s | 49.19 tok/s | +2.9% |

Validation and quality:

| Check | Result |
| --- | --- |
| Graph replays | 126 graph replays |
| Greedy IDs | 128 matched IDs at six depths |
| Test suite | 339 unit tests + 46 focused guard tests + 12 replay/profile checks |
| Quality gate | ΔNLL -0.00017 over 4,030 tokens; retrieval 16/16 |

Superseded variant: packing subsequent writes too (deferred FP16 including later writes) measured
32K 43.99 -> 47.00 tok/s and 16K 47.98 -> 49.46 tok/s, but was replaced by the immutable-prefix
design to keep FP32 writes and avoid stale-tile hazards.

Production status: kept for ordinary auto decode when prompt length is at least 8,192; explicit
FP32 and speculative requests keep the FP32 layout. This is a read-bandwidth optimization (it packs
eight full-context banks), not a reduction in allocated KV capacity; local rings stay FP32.

## Tradeoffs and pitfalls

- **This is not a KV capacity reduction.** Packing lowers read bytes for the immutable prefix; it
  does not reduce allocated KV capacity, and local rings stay FP32. Report packed bank/row counts
  and mixed storage alongside any capacity claim.
- **The layout transition must respect graph capture.** Release the captured one-row prompt tail
  graph before changing the layout, so no captured graph still points at the old FP32 storage.
  Changing layout under a live captured graph is unsafe.
- **Keep mutable writes and speculative rollback FP32.** Local rings, partial tiles and all later
  writes remain FP32; explicit FP32 and speculative requests keep the original layout. The
  superseded variant that also packed later writes was replaced because later writes and rollback
  could invalidate packed tiles.
- **Minimum prompt length and complete tiles gate packing.** Only complete 64-row tiles on eligible
  dense 3:1 banks from a prompt of at least 8,192 tokens are packed. Other tiles, banks or shorter
  prompts stay FP32 and do not get the read saving.
- **Not bit-exact to FP32 KV.** The quality gate shows a tiny ΔNLL and full retrieval, but this is
  a precision tradeoff rather than bit-exact storage. Keep the explicit-FP32 path for strict
  comparisons and re-run the quality gate for other models or contexts.
- **Measured on gfx1100 only.** The evidence covers W7900 gfx1100 Inkling 2 Mini; other backends
  and models are unmeasured.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine>), [Citation 2](<https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kernels/hip_gfx1100/attention/inkling2_flash_decode.hip>), [Citation 3](<https://github.com/shisa-ai/hipEngine/blob/main/docs/KERNELS.md>)

## Related techniques

- [Selective BF16 shadow copies of quantized weights for large batches](<../quant-weights/selective-bf16-shadow-copies.md>)
- [Keep Q in BF16 with an FP8 KV cache instead of quantizing Q to FP8](<../attention-kernels/bf16-q-with-fp8-kv.md>)
- [BF16/FP16 partial sums and FP16 attention accumulation under precision rules](<./reduced-precision-partials-and-attention-accumulation.md>)
- [Half-precision (FP16/BF16) Gated DeltaNet recurrent state with FP32 math](<../linear-attention-ssm/gdn-state-half-precision-storage-fp32-math.md>)
- [Split-KV (flash-decoding) decode attention](<../attention-kernels/split-kv-flash-decoding.md>)
- [Page-table rings with lookahead for page-size-1 paged KV](<../attention-kernels/paged-kv-page-table-ring-lookahead.md>)

<!-- END GENERATED REFERENCES -->
