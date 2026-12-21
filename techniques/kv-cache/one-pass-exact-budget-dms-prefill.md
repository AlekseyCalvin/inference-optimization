---
id: one-pass-exact-budget-dms-prefill
name: One-pass exact-budget DMS prefill with per-head row reservation
category: kv-cache
secondary_categories:
  - prefill-batching
summary: "When the retention budget fixes the number of rows per head, reserve space before
  computing scores. Select and pack each layer as soon as its scores are available instead of
  running the model twice."
hardware:
  - AMD Radeon RX 7900 XTX (gfx1100, 24 GB)
hardware_features:
  - compact variable-extent DMS KV with INT8 payload and FP32 scales
  - layer-outer prefill with shared BF16 oracle
  - MTP speculative serving
model_features:
  - Qwen3.8-27B Q4_K_M with exact-budget W8192 retention
  - protected recent window and integer compression ratio
models:
  - Qwen3.8-27B Q4_K_M
bottleneck: VRAM capacity
related:
  - compact-variable-extent-kv-dms
  - host-staged-compact-dms-prefill
  - dms-bounded-append-tail-undo
  - dms-cold-prefill-prefix-cache
  - layer-outer-shared-kv-prefill-oracle
  - hybrid-prefill-stage-chunking
projects:
  - project: hipengine
    status: default
    date: 2026-10-21
    result: "RX 7900 XTX, Qwen3.8-27B Q4_K_M, INT8 KV with FP32 scales, W8192, prefix cache off: two
      16,384-input/64-output requests matched baseline IDs in one trunk pass. All 24
      prefix-transition cases passed."
lineage:
  origin: "Built in hipEngine to combine exact-budget compact-DMS retention decisions with layer
    packing in one layer-outer prefill pass instead of a separate decision sweep."
  credit:
    - shisa-ai/hipEngine contributors
  confidence: high
  source_urls:
    - https://github.com/shisa-ai/hipEngine
    - https://github.com/shisa-ai/hipEngine/blob/main/tests/test_unit_dms_one_pass_prefill.py
    - https://github.com/shisa-ai/hipEngine/blob/main/docs/reference/KV-DMS-INTEGRATION.md
    - https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kvcache/dms.py
    - https://github.com/shisa-ai/hipEngine/blob/main/hipengine/runtime/qwen35_gguf_runner.py
---

## What it does

Exact-budget compact-DMS prefill needs to know which rows survive before it can pack them, which
naively suggests a decision sweep followed by a packing pass. This technique reserves the
score-independent retained row count before compute, finalizes each completed layer's decision
timeline on CPU and uploads only its decision plane, then captures and packs that layer in the
same layer-outer bulk call. Bulk storage and the oracle are released before compact layers are
restored, and the unpublished backend is closed on any failure.

## How it works

- **Reserve retained rows before compute.** For contiguous actual prefill count `N`, protected
  window `W` and integer compression ratio `R`, let `E = max(0, N - W - 1)` and reserve
  `N - E + ceil(E / R)` retained rows per head, plus the unchanged decode reserve. Use the actual
  bulk token count, not the assumed HTTP prompt length.
- **Finalize decisions layer-locally.** Each layer's complete score timeline uses the existing
  exact-budget CPU selector, including oldest-position tie-breaking, and uploads only its decision
  plane. Global finalization assembles the same token/layer/head decisions without recomputing
  finished layers; capture after a layer is finalized is rejected.
- **Capture and pack in one layer-outer call.** Allow decision capture and layer packing in the
  same layer-outer bulk call, feed the MTP hidden sink in that call, and retain cold prefix
  bytes/scores before releasing collector inputs. Stage each packed layer to host, release bulk
  storage and the oracle, then restore all compact layers.
- **Close unpublished state on failure.** If reservation, packing or final cleanup fails, close
  the unpublished backend and release owned buffers. Handle a partially initialized session that
  lacks its persistent BF16 row by allocating and owning one row, copying the published final row,
  and releasing bulk storage before compact restoration.
- **Expose the route.** Report `prefill_trunk_passes` in DMS operation diagnostics so callers can
  verify the one-pass route ran; threshold and diagnostic/control policies keep their decision
  sweep followed by packing.

## Why it fits the hardware and the model

Qwen3.8-27B Q4_K_M on a 24 GB RX 7900 XTX with INT8 compact DMS, W8192 exact-budget retention and
MTP auto benefits from eliminating a separate decision sweep while keeping the prefill peak
bounded. The exact-budget selector is score-dependent, but the number of retained rows is
score-independent given `N`, `W` and `R`, so capacity can be reserved before compute. Layer-local
finalization lets the same layer-outer pass that captures scores pack the layer and stage it to
host, then release bulk storage and the shared BF16 oracle before restoring compact layers.

## Results

| Validation | Result |
| --- | --- |
| Reservation vs reference count | Tested 17, 127, 8192, 8193, 8194 and 10003 tokens at compression ratios 1, 2 and 3 |
| Public serving, RX 7900 XTX, Qwen3.8-27B Q4_K_M, INT8/FP32 per-token-head scales, W8192 exact-budget DMS, production, MTP auto, context 17408, prefix off | two 16384-input/64-output requests exactly matched baseline generated IDs, reported `prefill_trunk_passes=1`, 20 bounded append journals and zero full journals, readiness true |
| Short prefix-transition gate | all 24 scenarios passed (lengths 127/128/300, branch at 270, transition mode), including AR-to-MTP reuse; tracked allocation bytes returned to zero after each close |
| Hidden-row lifetime repair | partially initialized session missing persistent BF16 row now allocates/owns one row, copies published final row, releases bulk before compact restoration |

No measured throughput win is claimed by this implementation unit.

## Tradeoffs and pitfalls

- **Reserve from actual token count.** Using the assumed HTTP prompt length instead of the actual
  bulk token count can under-reserve or over-reserve retained rows.
- **Do not capture after finalization.** Layer-local finalization caches decisions; a later capture
  attempt must be rejected rather than recomputing a different timeline.
- **Keep cleanup inside the failure guard.** Reservation, packing and final cleanup can fail
  partially; close the unpublished backend and release collector/bulk/oracle state before
  restoring compact layers.
- **Threshold policies are different.** This one-pass route applies to exact-budget prefill;
  threshold and diagnostic/control policies retain their decision sweep followed by packing.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine>), [Citation 2](<https://github.com/shisa-ai/hipEngine/blob/main/tests/test_unit_dms_one_pass_prefill.py>), [Citation 3](<https://github.com/shisa-ai/hipEngine/blob/main/docs/reference/KV-DMS-INTEGRATION.md>), [Citation 4](<https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kvcache/dms.py>), [Citation 5](<https://github.com/shisa-ai/hipEngine/blob/main/hipengine/runtime/qwen35_gguf_runner.py>)

## Related techniques

- [Compact variable-extent KV with dynamic memory sparsification](<./compact-variable-extent-kv-dms.md>)
- [Host staging of completed compact DMS layers during prefill](<./host-staged-compact-dms-prefill.md>)
- [Shared append-only undo buffer for speculative DMS verification](<./dms-bounded-append-tail-undo.md>)
- [Host prefix cache for compact DMS hits and full-precision extensions](<./dms-cold-prefill-prefix-cache.md>)
- [Layer-outer exact quantized-KV prefill with one shared transient BF16 oracle pair](<./layer-outer-shared-kv-prefill-oracle.md>)
- [Hybrid prefill stage chunking with append-then-attend cached attention](<../prefill-batching/hybrid-prefill-stage-chunking.md>)

<!-- END GENERATED REFERENCES -->
