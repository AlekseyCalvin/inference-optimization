---
id: sole-engine-service-independent-children
name: One model-owning engine service with independent child completion
category: serving-system
secondary_categories:
  - prefill-batching
  - launch-fusion
summary: Make one dedicated engine driver the sole owner of model submit/poll/cancel/shutdown, represent every generated sequence as an independent child request with its own bounded output collector, and reclaim the child's model slot and KV at its terminal commit even while a sibling or parent response is still pending; this removes static prompt-list batches and lets refill and cancellation work per child.
hardware:
  - AMD Radeon Pro W7900 (gfx1100, 48 GB)
  - AMD Radeon RX 7900 XTX (gfx1100, 24 GB)
  - Radeon 8060S / Strix Halo (gfx1151)
hardware_features:
  - HIP graphs
  - persistent model session and KV pool
model_features:
  - hybrid GDN + full-attention models
  - GGUF quantized resident execution
  - blocking and SSE OpenAI-compatible serving
models:
  - Qwen3.6-35B-A3B UD-Q4_K_M
  - Qwen3.8-27B Q4_K_M
bottleneck: latency/launch
related:
  - flat-token-budget-continuous-batching
  - async-overlap-scheduler-unneeded
  - stable-slots-dense-execution-rows
  - measured-width-cost-maps-and-ceiling-composition
  - paged-kv-16-token-blocks-refcounted
  - native-single-binary-engine
projects:
  - project: hipengine
    status: default
    date: 2026-08-18
    result: "W7900 Qwen3.6-35B-A3B UD-Q4_K_M p128/d8 exact c1/c2/c4/c8/c17/c32; c17 live refill admits before first completion; native physical-c8 44.031 tok/s versus 27.634 tok/s exact serial (+59.27%); canonical packet 210/210 correctness rows, fixed 12/12 at 53.196 SLO-goodput tok/s, overload 16 completed/24 bounded engine_busy rejections, 60 s soak 120/120 at 43.652"
  - project: hipengine
    status: default
    date: 2026-08-16
    result: "earlier global-native packet c1/c2/c4/c8/c17/c32 exact 1/1, 2/2, 4/4, 8/8, 17/17, 32/32; c17 live refill 17/17 exact at 35.035 tok/s and admits before first completion; native physical-c2 35.773 versus serial 27.586 tok/s (+29.68%)"
lineage:
  origin: Defined and implemented as Generation-2 serving in hipEngine; it replaces static HTTP batch ownership and frontend-driven model polling with one EngineService command channel, independent child request records and a shared output router.
  credit:
    - shisa-ai/hipEngine contributors
  confidence: high
  source_urls:
    - https://github.com/shisa-ai/hipEngine
    - https://github.com/shisa-ai/hipEngine/blob/main/docs/reference/CONCURRENCY2.md
    - https://github.com/shisa-ai/hipEngine/blob/main/hipengine/generation/engine_service.py
---

## What it does

Older serving paths group prompts into one model call, so a fast request waits for a long sibling, a parent response can retain backend resources, and SSE backpressure can stall the model loop. Generation-2 makes the child request the scheduling unit: one engine service owns the model, every generated sequence has a stable request ID and resident slot, and terminal commit publishes that child's result and reclaims its model/KV ownership immediately. Blocking and streaming callers use the same internal lifecycle; non-streaming is simply a locally buffered stream.

## How it works

- **One sole driver.** A dedicated engine thread drains a bounded command channel of submit/cancel/control commands, commits cancellations, performs cache maintenance, admits fitting requests atomically, builds a scheduling round, executes work items, commits results and reclaims terminal rows. Frontend tasks enqueue commands and never call model `poll()` or hold the scheduler lock.
- **Child records.** Each child owns request ID, parent/choice metadata, prompt/output history, sampling and stop state, resident slot, KV lease, resource estimate and an output collector. A multi-prompt or `n>1` call creates a parent for public ordering only; the parent owns no KV, model slot or physical batch.
- **Independent terminal commit.** When request A finishes in a shared execution group, A's result is publishable and its slot/private KV reclaimable at that commit barrier; queued request C can take the freed capacity before B finishes, and B's output/state/KV are unchanged.
- **Bounded output isolation.** A blocking collector buffers in its own bounded final buffer; an SSE collector has a bounded per-request mailbox. A slow SSE consumer is cancelled with `client_backpressure` rather than blocking the model loop. Disconnect and timeout enqueue O(1) cancellation by request ID.
- **No hidden frontend ownership.** The service rejects or isolates one child's retryable admission error without closing the model or failing a survivor; serialized control operations such as idle pool reconfiguration run on the sole driver thread.

## Why it fits the hardware and the model

On a single resident GPU model, request-level concurrency is the way to amortize weight reads, but static batches couple unrelated lifetimes. One engine owner plus per-child records gives continuous batching its scheduling freedom without adding locks to the model loop. Stable child identity also lets the physical execution planner compact rows into the best certified width, while the service keeps request IDs, slots, KV pages and output ownership separate.

## Results

- W7900 / gfx1100, Qwen3.6-35B-A3B UD-Q4_K_M, BF16 KV, p128/d8: exact c1/c2/c4/c8/c17/c32 rows, c17 live refill admitted before first completion, final active rows/occupied slots/refcounted pages/pinned pages zero.
- Native physical-c8 measured 44.031 tok/s against 27.634 tok/s exact serial (+59.27%); native physical-c2 measured 35.773 tok/s against 27.586 tok/s serial (+29.68%).
- The clean canonical production packet passed 210/210 correctness-accounted rows, fixed 12/12 at 53.196 SLO-goodput tok/s, bounded overload (16 completed, 24 `engine_busy` rejections), and a 60-second 120-request soak at 43.652 tok/s, with 271 admissions/reclaims and zero tracked-memory delta.
- The same architecture runs on gfx1151 for mechanical lifecycle and correctness, while gfx1151 c32 SLO and long-context capacity remain separate blockers.

## Tradeoffs and pitfalls

- **Parent aggregation is not resource ownership.** A parent may wait to format its response, but it must not pin a completed child's slot or KV.
- **Frontend queues stay bounded.** A completed collector record needs TTL/size bounds so abandoned clients cannot leak host memory.
- **No second scheduler per backend.** BF16, INT8 and compact DMS storage plug into the same request table, admission, output router and planner; adding a codec or topology must not fork the service.
- **Independent completion needs real tests.** The invariant is tested with a delayed sibling, queued cancellation, refill and slow-consumer backpressure, not inferred from throughput alone.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine>), [Citation 2](<https://github.com/shisa-ai/hipEngine/blob/main/docs/reference/CONCURRENCY2.md>), [Citation 3](<https://github.com/shisa-ai/hipEngine/blob/main/hipengine/generation/engine_service.py>)

## Related techniques

- [Flat token-budget continuous batching step](<../prefill-batching/flat-token-budget-continuous-batching.md>)
- [Overlap (async) scheduler unnecessary when host time per step is tiny](<../prefill-batching/async-overlap-scheduler-unneeded.md>)
- [Stable scheduler slots with dense execution rows in certified physical buckets](<./stable-slots-dense-execution-rows.md>)
- [Measured width cost maps and ceiling composition for arbitrary logical concurrency](<./measured-width-cost-maps-and-ceiling-composition.md>)
- [Paged KV in immutable 16-token pages with a device page table and refcounted shared blocks](<../kv-cache/paged-kv-16-token-blocks-refcounted.md>)
- [Native single-binary inference engine with no Python on the serving path](<./native-single-binary-engine.md>)

<!-- END GENERATED REFERENCES -->
