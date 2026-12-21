---
id: budget-aware-multirequest-prefill-batching
name: Budget-aware multi-request prefill batching with per-segment hidden and logit selection
category: prefill-batching
secondary_categories:
  - serving-system
  - kv-cache
summary: "Pack resident requests into one device prefill call only when their next scheduler chunks fit the 512-token concurrent device budget, keep longer prompts one row per work item to protect TTFT, and extend the batch forward with per-segment hidden destinations and selected-segment logits; on gfx1151 this roughly halved prefill time for eight 64-token prompts."
hardware:
  - AMD Radeon 8060S / Strix Halo (gfx1151, 120 GiB unified memory)
hardware_features:
  - resident multi-slot batch runner (capacity 8)
  - paged KV cache with KVLiveSpans
  - device prefill token budget
model_features:
  - NemoChonk hybrid GDP linear-attention and sparse-MQA MoE decoder
  - W8/BF16 trunk prefill routes
  - MTP speculative prefill hidden rows
  - independent resident rows with per-slot state
models:
  - NemoChonk Nano 95B-A7B (Mistral Large 5)
bottleneck: compute
related:
  - compact-multirequest-prefill-slab
  - flat-token-budget-continuous-batching
  - prefill-consumed-rows-only-output
  - merged-decode-left-padded-kv
  - conservative-kv-admission-no-preemption
  - width-aware-adaptive-mtp-policy
  - batched-kv-only-mtp-prompt-priming
  - prefill-aliased-scratch-arena
projects:
  - project: hipengine
    status: default
    date: 2026-12-18
    result: "gfx1151 NemoChonk real checkpoint, eight 64-token prompts, 32 decode tokens, repeats 2: serial -> packed prefill/TTFT AR 4.605 -> 2.182 s and MTP 4.809 -> 2.398 s; full run AR 8.049 -> 5.656 s and MTP 9.083 -> 6.794 s; AR/MTP outputs token-identical; decode aggregate unchanged within noise (AR 74.33 vs 73.70 tok/s, MTP 59.89 vs 58.23 tok/s); eight 512-token prompts kept one row per work item (AR prefill 17.111 vs 17.063 s, MTP 17.585 vs 17.574 s, identical outputs)"
lineage:
  origin: "Built in hipEngine for the resident NemoChonk runner after per-request sequential prefill repeated dense projection and LM-head weight reads across rows; the device batch forward gained per-segment hidden destinations and selected-segment logits so packed prefill preserves each row's hidden rows and root logits."
  credit:
    - shisa-ai/hipEngine contributors
  confidence: high
  source_urls:
    - https://github.com/shisa-ai/hipEngine
    - https://github.com/shisa-ai/hipEngine/blob/main/docs/model-cards/MODEL-NEMOCHONK.md
    - https://github.com/shisa-ai/hipEngine/blob/main/hipengine/runtime/nemochonk_device.py
---

## What it does

A resident NemoChonk runner holds up to eight independent requests. When several rows are prefilling, running them one at a time repeats dense-projection and LM-head weight reads and launch overhead for every row, even when their next scheduler chunks would fit together in one device prefill call. Packing every ready row unconditionally would hurt TTFT: a long prompt would share a work item with a short prompt and delay the short prompt's completion.

This technique packs only resident rows whose next scheduler chunks fit one 512-token concurrent device prefill call. Longer prompts stay one row per work item so the `protect_ttft` policy does not hold an early completed row behind a multi-row long-prompt work item. The device batch forward is extended with per-segment hidden destinations and selected-segment logits so packed prefill preserves each row's hidden rows and root logits.

## How it works

- **Budget-aware row selection.** The runner exposes a dynamic `packed_prefill_max_rows` count computed from active prefilling rows. For each row it takes `min(remaining_prompt, chunk_size, budget)` as the next chunk and includes the row only if that chunk fits the remaining device budget; it stops when the next row would overflow. Concurrent fair serving keeps a 512-token effective device chunk even when the scheduler hands out smaller slices, so route selection and parity match serial prefill. The single-request 2048-token policy or an explicit larger chunk can widen the device call.
- **One batched prefill call.** `prefill_batch` gathers ready rows, checks chunk drift against the prompt, reserves the prompt-hidden buffer for speculative rows and handles prefix reuse. It buffers scheduler prefill chunks until a full effective device chunk is available, then forms batch entries with each row's slot, token slice, start position, completion flag and hidden destination. It calls `forward_batch` once with per-slot segments rather than looping per request.
- **Per-segment hidden destinations.** `segment_hidden_dsts` gives each segment its own destination pointer. After the final hidden is produced, each segment's rows are copied to that destination; speculative rows point at their position in the row's prompt-hidden buffer so later MTP draft priming keeps the correct prompt hidden rows. This cannot be combined with a single shared `hidden_dst`.
- **Selected-segment logits.** `logit_segment_indices` names the segments whose final hidden rows need LM-head output. Packed prefill selects only the segments that complete their prompt and runs one LM-head GEMM over those selected rows. The caller indexes into the selected logits by output index and passes the row index and row count to root selection. Selected logits cannot be combined with `all_logits` or `argmax_only`; the segment indices must be unique and within range.
- **Per-row bookkeeping after the call.** Each row advances its position, advances speculative MTP prefill, saves a prefix checkpoint if eligible, and for completing rows selects the root token and primes the speculative row. Long prompts remain one row per work item because a full 512-token chunk leaves no room in the budget for a second row.

## Why it fits the hardware and the model

On the gfx1151 APU, short-prompt prefill is dominated by dense-projection weight reads and LM-head weight reads. Packing eight 64-token rows into one 512-token call reads the dense weights once and runs the LM head once for the eight completing rows instead of eight separate times. Routed expert banks, GDP recurrence and per-slot attention still scale with the number of active rows, so the win comes from sharing dense projection and LM-head work, not from making per-row state work free.

Keeping longer prompts one row per work item preserves TTFT for the other rows while still letting short prompts share a call. NemoChonk's per-slot state and paged KV make segments independent, so the batch forward can concatenate rows without the varlen block-diagonal attention mask a same-sequence slab needs. MTP needs each row's prompt hidden rows for draft priming, which is why per-segment hidden destinations are part of the contract.

## Results

NemoChonk real checkpoint on gfx1151, W8/FP8 default, capacity 8, context 4096, prefix cache off, `protect_ttft` scheduling, median of repeats. Serial versus packed:

| Prompt set | Mode | Serial prefill/TTFT | Packed prefill/TTFT | Serial full run | Packed full run |
| --- | --- | ---: | ---: | ---: | ---: |
| 8 x 64 tokens, 32 decode, repeats 2 | AR | 4.605 s | 2.182 s | 8.049 s | 5.656 s |
| 8 x 64 tokens, 32 decode, repeats 2 | MTP | 4.809 s | 2.398 s | 9.083 s | 6.794 s |
| 8 x 512 tokens, 8 decode, repeats 1 | AR | 17.111 s | 17.063 s | — | — |
| 8 x 512 tokens, 8 decode, repeats 1 | MTP | 17.585 s | 17.574 s | — | — |

AR and MTP outputs were token-identical between serial and packed arms. Decode aggregate was unchanged within noise: AR 74.33 versus 73.70 tok/s and MTP 59.89 versus 58.23 tok/s. With eight distinct 64-token prompts, adaptive MTP accepted 179 of 213 drafts (84.0%) and measured 59.8 tok/s aggregate decode against 74.3 tok/s AR on the same host. For eight 512-token prompts, the dynamic packing policy kept one row per work item, so prefill times were effectively unchanged and outputs were identical. The NemoChonk and serving test selection passed 201 tests on gfx1151, including selected-logits and segment-hidden device parity and a packed-versus-serial resident prefill test covering long-prompt budget behavior.

## Tradeoffs and pitfalls

- **TTFT protection depends on the dynamic budget.** Forcing `packed_prefill_max_rows` or enlarging the chunk or device budget can pack long prompts together and delay a row that would otherwise finish first. Keep longer prompts one row per work item unless the workload explicitly trades TTFT for aggregate throughput.
- **Only dense projection and LM-head reads are shared.** Routed expert banks, GDP recurrence and per-slot attention still scale with active rows. Decode aggregate was unchanged within noise, and MTP aggregate decode was slightly lower in the same run because of mixed acceptance, not because packing changed decode arithmetic.
- **Buffer scheduler chunks to a full effective device chunk.** Splitting a row's device chunk smaller than the effective 512-token budget can change W8/BF16 route selection relative to serial prefill. The runner waits for a full chunk before launching, and packed and serial arms must stay token-identical.
- **Hidden destinations are per row.** MTP speculative rows need their prompt hidden rows preserved at the right position; a single shared destination would overwrite them. Keep one destination per segment and keep selected logits limited to completing segments.
- **Do not confuse this with a varlen prompt slab.** Each NemoChonk segment is an independent row with its own slot and paged KV state in the batch forward, not several prompts concatenated into one block-diagonal attention sequence. The related [compact-multirequest-prefill-slab](<./compact-multirequest-prefill-slab.md>) packs compatible same-length prompts with varlen attention instead.
- **Concurrent and single-request budgets differ.** Concurrent fair serving uses 512-token device chunks; the single-request 2048-token policy widens the device budget and changes how many rows can pack. Measurements here are gfx1151 only, with prefix cache off.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine>), [Citation 2](<https://github.com/shisa-ai/hipEngine/blob/main/docs/model-cards/MODEL-NEMOCHONK.md>), [Citation 3](<https://github.com/shisa-ai/hipEngine/blob/main/hipengine/runtime/nemochonk_device.py>)

## Related techniques

- [Compact multi-request prefill slab with bucketed block tables](<./compact-multirequest-prefill-slab.md>)
- [Flat token-budget continuous batching step](<./flat-token-budget-continuous-batching.md>)
- [Compute final layer and LM head only for consumed prefill rows](<./prefill-consumed-rows-only-output.md>)
- [Merge varied-length prefills into one decode batch with left-padded KV](<./merged-decode-left-padded-kv.md>)
- [Conservative KV admission: reserve prompt plus max output, no preemption](<./conservative-kv-admission-no-preemption.md>)
- [Width-aware adaptive MTP depth policy with batch synchronization and sticky AR fallback](<../speculative/width-aware-adaptive-mtp-policy.md>)
- [Batched KV-only MTP prompt priming](<../speculative/batched-kv-only-mtp-prompt-priming.md>)
- [Single aliased scratch arena for prefill buffers](<./prefill-aliased-scratch-arena.md>)

<!-- END GENERATED REFERENCES -->
