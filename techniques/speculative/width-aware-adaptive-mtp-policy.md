---
id: width-aware-adaptive-mtp-policy
name: Width-aware adaptive MTP depth policy with batch synchronization and sticky AR fallback
category: speculative
secondary_categories:
  - serving-system
summary: "Choose one MTP draft depth per resident batch from recent acceptance using width-dependent windows and thresholds, lock wide batches at depth 1 after a downshift, cap full eight-row batches at depth 1, synchronize cycles until every row drains its pending tokens, and fall back sticky to target-only AR at widths 4-7 when depth-1 acceptance stays below 90%."
hardware:
  - AMD Radeon 8060S / Strix Halo (gfx1151, 120 GiB unified memory)
hardware_features:
  - resident multi-slot batch runner with per-slot MTP state
  - paged KV cache with shared prefixes
  - device-side greedy argmax and batched draft/verify
model_features:
  - NemoChonk hybrid GDP linear-attention and sparse-MQA MoE decoder
  - checkpoint MTP head depth 3
  - batched AR and speculative rows sharing weight passes
  - mixed-acceptance resident batches at widths 1-8
models:
  - NemoChonk Nano 95B-A7B (Mistral Large 5)
bottleneck: latency/launch
related:
  - confidence-early-stop-drafting
  - speculation-on-off-governor
  - verify-window-by-batch-size
  - cost-model-per-step-draft-length
  - native-mtp-chained-self-speculation
  - cuda-graph-draft-loop
  - greedy-accept-sync-elimination
  - budget-aware-multirequest-prefill-batching
projects:
  - project: hipengine
    status: default
    date: 2026-12-19
    result: "gfx1151 NemoChonk W8/FP8 default, single-request 24-token greedy bench at default 8192 context: adaptive MTP 0.8243 -> 0.7789 s (29.12 -> 30.81 tok/s), token-identical to AR; fixed depths 1/2/3 0.7814/0.8267/0.8865 s"
  - project: hipengine
    status: default
    date: 2026-12-19
    result: "gfx1151 NemoChonk serving evidence, context 4096, 64-token prompts, 32 decode tokens, capacity 8: all-accepted widths 1-8 1.10-1.71x AR; distinct widths 3/4/8 1.04/1.00/1.00x AR and widths 5-7 0.89-0.92x; paired same-process A/B distinct width 3/4/8 52.1 -> 55.9, 60.7 -> 61.9, 68.6 -> 70.4 tok/s"
  - project: hipengine
    status: default
    date: 2026-12-19
    result: "sticky target-only AR fallback for widths 4-7 after two depth-1 cycles below 90% acceptance: distinct widths 4/5/6/7 MTP/AR ratio 0.938/0.917/0.916/0.891 -> 0.967/0.972/0.967/0.957 and aggregate 62.5/59.4/63.1/64.3 -> 64.5/62.9/66.7/69.2 tok/s; all-accepted widths 4-7 1.185/1.124/1.138/1.038 preserved; AR/MTP token IDs match at every width"
lineage:
  origin: "Built in hipEngine for NemoChonk after the earlier depth-3/depth-1 hysteresis controller took up to eight cycles to downshift and let resident rows start solo cycles as soon as one row's pending queue emptied; the policy and fallback were tuned from resident serving evidence on gfx1151."
  credit:
    - shisa-ai/hipEngine contributors
  confidence: high
  source_urls:
    - https://github.com/shisa-ai/hipEngine
    - https://github.com/shisa-ai/hipEngine/blob/main/hipengine/generation/nemochonk.py
    - https://github.com/shisa-ai/hipEngine/blob/main/tests/test_unit_nemochonk.py
    - https://github.com/shisa-ai/hipEngine/blob/main/tests/test_gpu_nemochonk.py
---

## What it does

MTP speculative decoding at one request wins when draft acceptance is high, but at wider resident batches verification and draft cost grows with width, and one poorly accepted row can drag a shared cycle down. The earlier adaptive controller started at depth 3, needed up to eight cycles to downshift to depth 1, and started a new speculative cycle as soon as any row had an empty pending queue, which let rows desynchronize and run solo tail cycles.

This policy makes the depth decision width-aware and batch-wide. It shortens the acceptance window for wider batches, raises the acceptance threshold with width, locks a wide batch at depth 1 after a downshift, forces depth 1 at full eight-row capacity, and waits until every active speculative row has drained its pending tokens before starting the next cycle. At widths 4-7 it also adds a sticky target-only AR fallback when depth-1 acceptance stays below 90%. The policy changes scheduling only; MTP outputs remain token-identical to AR.

## How it works

- **Per-row acceptance controller.** Each row starts at the checkpoint depth (3 for NemoChonk). The controller averages accepted drafts over a three-cycle window at widths 1-2 and a one-cycle window at width 3 and above. `_threshold` sets `base = 0.68 if max_depth >= 3 else 0.60`, then width 2 = `base + 0.02`, width 3 = `base + 0.22`, width >=4 = 1.0; for a depth-3 head that is 0.68/0.70/0.90/1.0, and for a shallower head 0.60/0.62/0.82/1.0. A rate below the threshold selects depth 1; a rate at or above it selects the checkpoint depth. A downshift at width 3 or above locks the row at depth 1 so it does not oscillate back.
- **One group depth for the resident batch.** The runner takes the minimum depth across active speculative rows so every row shares the same draft and verify shape. If all active rows are adaptive and there are eight of them, the group depth is forced to 1: at full capacity depth 1 already amortizes the weight passes and matches or beats depth 3 even with perfect acceptance.
- **Explicit candidate budgets on NemoChonk.** With adaptation disabled, `_mtp_depth_controller` clamps an explicit candidate budget to `max(1, min(mtp.depth, explicit))` and sets `adaptive=False`; it does not raise or enforce a search-bounds range. The separate DFlash `AdaptiveDepthController` fixed-budget behavior lives in [dflash-fixed-budget-outside-adaptive-range](<./dflash-fixed-budget-outside-adaptive-range.md>).
- **Pending-drained cycle synchronization.** A new resident speculative cycle starts only when every active speculative row has an empty pending queue. `decode_batch` emits pending tokens for rows that have them and waits for the others until the batch drains, so the next cycle keeps every row together instead of starting a new draft for one row while another is still emitting verified tokens.
- **Sticky target-only AR fallback.** At widths 4-7, when a row's draft budget is 1, the controller tracks its last two depth-1 cycles. If pooled acceptance stays below 0.90, it marks the row for AR fallback. If any active row requests fallback, the shared resident cycle takes one target-only step with no draft or verification extras and hands each active row to the plain AR decode path. The transition is sticky because MTP state does not have to be replayed after a gap. Widths 1-3 and 8 keep the existing policy. Telemetry records the first fallback position, AR output tokens emitted in speculative cycles and AR step reason counts, keeps MTP telemetry on the transitioned row, and excludes post-fallback AR tokens from `mtp_output_tokens`.

## Why it fits the hardware and the model

NemoChonk runs a 95B-A7B hybrid GDP linear-attention and sparse-MQA MoE decoder on gfx1151 with a W8/FP8 default, a depth-3 checkpoint MTP head, per-slot state and a resident capacity of eight rows. Batched MTP shares draft and verification weight passes, but the extra verification rows and draft rows grow with width, and acceptance varies sharply across prompts. At width 8 the batch is already wide enough that depth 1 is the right shape; at mixed-acceptance widths 5-7, depth-1 verification can cost more than it saves, which is where target-only AR fallback wins. Synchronizing rows keeps them batched for the shared weight reads and avoids solo tail cycles that lose the batching benefit.

The policy is lossless because it never changes accepted-token selection or arithmetic; it chooses how many drafts to propose and whether to verify at all. Every serving-evidence run checked AR/MTP token IDs at each width.

## Results

NemoChonk on gfx1151, W8/FP8 default, real checkpoint. Single-request bench with 24 greedy tokens, three repeats, default 8192 context:

| Path | Time (24 tokens) | Rate |
| --- | ---: | ---: |
| Autoregressive | 0.8811 s | 27.24 tok/s |
| Fixed MTP depth 1 | 0.7814 s | 30.71 tok/s |
| Fixed MTP depth 2 | 0.8267 s | 29.03 tok/s |
| Fixed MTP depth 3 | 0.8865 s | 27.07 tok/s |
| Adaptive MTP | 0.7789 s | 30.81 tok/s |

All paths were token-identical to AR. Adaptive MTP improved from 0.8243 s (29.12 tok/s) before the policy rework and matched fixed depth 1 on this prompt while retaining depth 3 for high-acceptance prompts.

Resident serving evidence at context 4096, capacity 8, 64-token prompts and 32 decode tokens (`nemochonk_mtp_serving_evidence`):

| Scenario | Widths | Adaptive MTP / AR |
| --- | --- | --- |
| All drafts accepted | 1-8 | 1.10-1.71x AR |
| Distinct prompts | 3 / 4 / 5 / 6 / 7 / 8 | 1.04 / 1.00 / 0.91 / 0.92 / 0.89 / 1.00x AR |

At width 8 with distinct prompts, adaptive MTP measured 73.7 tok/s against 73.6 tok/s AR at 94.0% acceptance; the earlier artifact measured 60.0 against 74.5 tok/s at 84.0%. A paired same-process A/B against the old controller with synchronization measured distinct-prompt width 3 52.1 -> 55.9 tok/s, width 4 60.7 -> 61.9 tok/s and width 8 68.6 -> 70.4 tok/s.

With the sticky AR fallback, distinct-prompt widths 4-7 improved while all-accepted results were preserved:

| Distinct width | MTP/AR before | MTP/AR after | Aggregate before -> after |
| ---: | ---: | ---: | ---: |
| 4 | 0.938 | 0.967 | 62.5 -> 64.5 tok/s |
| 5 | 0.917 | 0.972 | 59.4 -> 62.9 tok/s |
| 6 | 0.916 | 0.967 | 63.1 -> 66.7 tok/s |
| 7 | 0.891 | 0.957 | 64.3 -> 69.2 tok/s |

All-accepted widths 4-7 stayed at 1.185 / 1.124 / 1.138 / 1.038x AR, and AR/MTP token IDs matched at every width. The policy change passed 122 NemoChonk unit, parity and GPU tests; the fallback change passed 117.

## Tradeoffs and pitfalls

- **Automatic MTP stays off.** Even after the fallback, distinct-prompt widths 4-7 sit at 0.957-0.972x AR, and widths 5-7 remain below AR. Acceptance on one prompt does not predict mixed-batch speed, so serving keeps MTP explicit-only.
- **Fallback is batch-wide and sticky.** When any active row triggers fallback, the shared cycle goes target-only and the active rows transition to plain AR. Re-entering MTP would require replaying MTP state after a gap, so the policy does not try. Only widths 4-7 trigger it; widths 1-3 and 8 keep their policy.
- **Synchronization trades per-row latency for batch shape.** A row that has drained its pending tokens waits for the others before the next cycle. That avoids solo tail cycles and keeps shared weight passes batched, but a short row can wait behind a slower row.
- **The thresholds are measured heuristics, not a cost model.** They come from NemoChonk on gfx1151 with a depth-3 head and capacity eight. Re-tune on serving evidence for another model, head depth, quantization or hardware. The fixed-budget rules for the DFlash controller are separate; do not conflate them with this NemoChonk policy.
- **Rejected alternatives.** Draft-confidence gating from the fused W8 draft-head top-1 logit was slightly slower overall (serial adaptive 29.12 -> 28.94 tok/s, -0.6%; serving distinct widths 2-3 lost 1.5-2.3% and widths 4-8 were neutral) and was reverted. Context-length-only depth thresholds showed no monotonic rule from 4K to 32K and trailed depth 3 by 7% at 16K on diverse prompts. Probing depths 4-5 was slower and failed token parity against AR at the capital prompt; tree speculation would need tree-mask attention/indexer and rollback support not present in this path.
- **Telemetry must separate AR fallback tokens.** Post-fallback tokens are emitted by plain AR and are excluded from `mtp_output_tokens`, while MTP telemetry stays on the transitioned row for diagnosis. Mixing the two makes MTP throughput look better than it is.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine>), [Citation 2](<https://github.com/shisa-ai/hipEngine/blob/main/hipengine/generation/nemochonk.py>), [Citation 3](<https://github.com/shisa-ai/hipEngine/blob/main/tests/test_unit_nemochonk.py>), [Citation 4](<https://github.com/shisa-ai/hipEngine/blob/main/tests/test_gpu_nemochonk.py>)

## Related techniques

- [Confidence-based early stop of drafting](<./confidence-early-stop-drafting.md>)
- [Measured speculation governor (on/off by cost and acceptance)](<./speculation-on-off-governor.md>)
- [Verify block width chosen by running batch size](<./verify-window-by-batch-size.md>)
- [Per-step draft/verify length from acceptance estimate and profiled cost curve](<./cost-model-per-step-draft-length.md>)
- [Native MTP-layer self-speculation chained for multiple drafts](<./native-mtp-chained-self-speculation.md>)
- [CUDA-graph the draft model / MTP draft loop](<./cuda-graph-draft-loop.md>)
- [Remove per-step host sync and broadcast of greedy accept results](<./greedy-accept-sync-elimination.md>)
- [Budget-aware multi-request prefill batching with per-segment hidden and logit selection](<../prefill-batching/budget-aware-multirequest-prefill-batching.md>)

<!-- END GENERATED REFERENCES -->
