---
id: cross-device-copy-ordering
name: Copy order and event ownership on a host-relayed cross-device hop (no peer-to-peer)
category: multi-gpu
secondary_categories:
  - offload-memory
  - serving-system
  - methodology
summary: Without peer-to-peer every cross-device exchange is a relay through pinned host memory,
  and two ordering rules decide whether a served request survives it. Each event must be created in
  the device whose context records it (only the wait may cross devices), and every stage must be
  queued on the destination device's own stream before the host goes on, with each stage's return
  code read and the participating contexts drained at the round's end. A three-rank draft head that
  got both wrong saved 0.86 ms of a 7.13 ms draft round (-12.1%) but poisoned the engine at the
  first request boundary - requests 2 and 3 died with 170 failed kernel launches in 2 of 2 windows
  while request 1 ran 90 rounds clean.
hardware:
  - 3x AMD Instinct MI50 (gfx906, wave64, 32 GB VRAM)
  - host with pinned memory, PCIe Gen3 x16 per card
hardware_features:
  - no peer-to-peer between the cards, ReBAR off, 16 GB BAR, so every exchange is device to pinned
    host to device
  - stream-ordered events; an event belongs to the context it was created in
  - asynchronous pinned copies on per-device copy streams
  - kernels that write their results straight into mapped host memory
model_features:
  - tensor-parallel decode where the vocabulary of a draft head is split over three ranks
  - a draft head as one large quantised matvec over a 154,880-row vocabulary
  - small per-round payloads (activation rows and candidate lists), so hops and not bytes dominate
models:
  - GLM5-family (variant not recorded)
bottleneck: PCIe
related:
  - fused-sharded-draft-head-topk
  - lock-free-cross-gpu-handoff-mapped-host-wait-value
  - nccl-free-allreduce-via-mapped-host-memory
  - compressed-activation-exchange-over-pcie
  - tensor-parallel-expert-split-without-p2p
  - distributed-rank-divergence-hang-traps
  - slow-pcie-slot-second-gpu-options
  - stream-ordered-pinned-ring-uploads
projects:
  - project: other:project-maya
    status: rejected
    date: 2026-12-09
    result: "Three-rank draft-head split with a pinned relay back to the trunk - 3x MI50, 5-layer
      drafter, Q6_K head over a 154,880-row vocabulary, spec 8 / p 0.75, 200 tokens, T=0: draft
      7.127 -> 6.264 ms per round (-12.1%), whole window 86.33 -> 84.09 ms, but acceptance 1.410 ->
      1.211 tokens per round (-14.1%) and 50.11 -> 52.16 ms per token (+4.1%); not bit-exact (each
      rank's GEMV rounds differently). Requests 2 and 3 returned HTTP 400 with 170 failed kernel
      launches, 2 of 2 windows, while request 1 ran 90 rounds clean"
  - project: other:project-maya
    status: experimental
    date: 2026-12-11
    result: "Corrected ownership - the event created in the device that records it, every
      cross-device stage's return code checked and named, every member stream drained at the end of
      the round: builds clean, kernel-level top-k slice gate 200 of 200 trials exact; the
      five-request end-to-end signature is not measured (the production serve owns the cards)"
  - project: other:hy4
    status: default
    date: 2026-12-11
    result: "Three-card engine that queues every hop on the destination card's own stream and keeps
      every event same-device, with the rank's top-k written into mapped host memory so nothing is
      copied back: reported live decode up to 82.74 tok/s at 98.0% acceptance (5.88 tokens per
      step) at 394K context - their report, not re-measured here"
lineage:
  origin: The two failure modes are this project's own - a draft head split over three cards on a
    box without peer-to-peer, fixed by giving every event to the context that records it. The
    working shape (per-card streams, all waits same-device, the rank writing into mapped host
    memory) was read in a published Apache-2.0 three-card engine and rebuilt, not copied. The relay
    itself is prior art in the related entries.
  credit:
    - Bman0815 (@Bman0815, Project Maya MI50 measurements)
    - the three-card engine cited in the references, for the per-card stream and same-device event
      discipline
    - DeepSeek V4.1 Flash (1017), entry drafting from measured data
  confidence: medium
  source_urls:
    - https://github.com/mw00/project-maya
    - https://github.com/bespokeontology/hy4-flash-wht128-hlut4
---

> Drafted by an AI agent (DeepSeek V4.1 Flash, build 1017) from measured results; every number
> is traceable to the source data, and a human reviewed the text before submission.

## What it does

On a card without peer-to-peer there is no device-to-device copy: every exchange is a relay,
device to pinned host memory and back. That is known, and it is cheap - the measured host mailbox
carries a one-way flag in **3.5 us** and 40 KB at **12.3 GB/s**, and the pinned copy lane runs at
**11.8 GB/s**, which is 98% of the Gen3 x16 deck on this box. What is not cheap is getting the
*order* of that relay wrong, because the failure does not appear where it was made.

The naive shape, and the one that was built first here: a rank copies its result rows to a pinned
buffer, records an event, the trunk device waits on that event, copies the rows back up on its own
stream, and the round ends with a synchronisation of the trunk stream. It measured well - the
three-rank draft head removed **0.86 ms** of a **7.127 ms** draft round (**-12.1%**) - and it took
the engine down at the first request boundary: request 1 served 90 rounds and finished, requests 2
and 3 came back **HTTP 400, "170 kernel launch(es) failed"**, in **2 of 2** measurement windows,
while the same binary with the split switched off served all three requests.

The technique is a set of ordering rules, not a faster copy:

1. **An event belongs to the context that creates it.** Create it before switching devices, so the
   device that records it also owns it; only the *wait* may name another device's event.
2. **Queue on the destination.** Every stage of the relay - the copy back, the copy up, the kernel
   that consumes it - is enqueued on a stream of the device that will execute it, before the host
   continues. The host enqueues and then waits; it does not interleave.
3. **Read every stage's status, and drain every context you touched.** A wait gives order, not
   status. The round has to end with each participating context's error state read, or a latched
   error survives the round and the request and surfaces at the next kernel on that device.
4. **Do not treat a clean first request as evidence.** By rule 3 the damage shows one request later,
   on the other device, with a message that names no stage.

Where the relay is not needed at all, the cheaper shape is to let the rank write its result into
mapped host memory and let the trunk read it there - then the copy back disappears instead of being
ordered.

## How it works

### The relay as a ladder, and what each rung has to guarantee

One round of a split head, with the producing rank on device B and the consumer on device A:

```
A  copy rows        m.x  -> pinned  x_h      on B's compute stream       device B
B  copy rows        m.xq -> pinned  xq_h     on B's compute stream       device B
C  record event     ev_x                     on B's compute stream       device B  <- owned by B
D  wait             ev_x                     on A's stream               device A  <- the only cross
E  copy rows        x_h  -> m.x               on A's stream               device A
F  kernel           head GEMV over B's rows  on A's stream               device A
G  kernel + copy    top-k slice -> pinned    on A's stream               device A
H  record event     ev_c                     on A's stream               device A
I  wait  ev_c, then merge the three slices   on B's stream               device B
```

Rungs A-C and G-H ran in the failing build (schematically), and two of them were wrong in ways that
no timing could show:

- **D1, the event's context.** The event was created *after* the member device had been made
  current, so it lived in the member's context, and it was then recorded on the trunk's stream,
  which belongs to another device. A record across contexts is refused or silently ignored
  depending on the runtime, and here the return value was dropped, so the copy-up (E) was never
  ordered after the copy-down (A) and the consumer could read a half-written pinned row. The same
  file already contained a working head split whose events are created in the device that records
  them - the property was in the code, inverted, in the new path.
- **D2, the unread status.** Every `copy`, `record` and `wait` on the cross-device path had its
  return value discarded, and the round ended by synchronising **only** the trunk stream. A wait on
  a foreign event orders work; it does not report the foreign context's error. So a fault latched
  on the member outlived the round, outlived the request, and was first read at the next prefill on
  that member - which is exactly the observed signature: first request clean, second and third
  dead, message about kernel launches and no mention of a copy.

Neither defect changes a single computed value, which is why a passing host bit gate on the sliced
arithmetic (200 of 200 trials, exact) said nothing about them. The fix is three lines of ownership
and a check per stage: create `ev_x` in the trunk's context before the device switch, create `ev_c`
on the member, and give each stage of the ladder a named error so the first failing rung reports
device and stage instead of a launch count; finally drain every member stream at the end of the
round. It builds clean and leaves the kernels untouched (the top-k slices stay exactly as gated),
but the five-request end-to-end signature that would close it is **not measured** - the production
serve owns the cards.

### The shape that does not have the defect

The published three-card engine that this project compared against arranges the same relay the
other way round, and the difference is visible line by line:

- **Three streams per card, and they never leave the card**: compute, a down-copy stream and an
  up-copy stream. Every `streamWaitEvent` in the code path waits on an event of the *same* card.
- **Each event is recorded by the card that owns the stream it is recorded on**, so the wait that
  matters is between two streams of one device; the cross-device step is the pinned buffer itself,
  not an event.
- **The host waits on the writer's own down-copy event, then enqueues the up-copy on each reader's
  own up-copy stream** and moves on - the destination is already queued, so a later failure cannot
  be attributed to the wrong request.
- **Every call is checked with its stage name** (`check(... , "d2h wait")`, `"h2d"`, `"ar wait h2d"`),
  so an error names the rung.
- **The rank's top-k result is written straight into mapped host memory** by the kernel, so there is
  no copy back to order at all.

Their reported live decode is **82.74 tok/s** at **98.0%** acceptance (5.88 tokens per step) at
394K context on three MI50s. That number is their report, not a measurement of this project; what
was taken from it is the ordering discipline above.

## Why it fits the hardware and the model

- **No peer-to-peer is a given, not a bug.** With ReBAR off and a 16 GB BAR, a device-to-device copy
  is not available at all, so the relay is the only path and its ordering is part of the engine.
- **The relay is cheap; the ordering is not.** 3.5 us per hop and 11.8 GB/s on the copy lane mean a
  per-round exchange of a few activation rows costs tens of microseconds. A design that saves a
  millisecond in a kernel and loses the request in the relay has optimised the wrong thing - and the
  same round measured a **14.1%** acceptance loss from the split arithmetic, ten times the relay's
  cost.
- **A token's cross-device traffic is small and latency-bound**, so the currency is hops, not
  bandwidth: count the stages per round and remove one, rather than widening the buffer.
- **The failure is a request-boundary object.** Engines divide work into rounds and requests; a
  context's error state and the host's synchronisation points do not have to coincide, so the relay
  can be wrong in a way that only the *next* request sees. That is exactly why the drain belongs at
  the round's end and not in the error path.

## Results

| project | variant | conditions | result |
|---|---|---|---|
| maya | three-rank draft head, pinned relay back to the trunk | 3x MI50, 5-layer drafter, Q6_K head over 154,880 rows, spec 8 / p 0.75, 200 tokens, T=0, one discard and two measurements per arm | draft 7.127 -> 6.264 ms per round (-12.1%), window 86.33 -> 84.09 ms; acceptance 1.410 -> 1.211 tokens per round (-14.1%), 50.11 -> 52.16 ms per token (+4.1%); bit-exact **no** (per-rank GEMV rounds differently); requests 2 and 3 HTTP 400 "170 kernel launch(es) failed", 2 of 2 windows, request 1 clean over 90 rounds |
| maya | same relay, corrected ownership and per-stage status | build only, host bit gate | builds clean, kernels untouched, top-k slice gate 200 of 200 trials exact; five-request end-to-end signature **not measured** |
| maya | relay ceiling (reference for the cost side) | 3x MI50, pinned buffers, async copies | 3.5 us one-way flag hop, 12.3 GB/s mailbox, 11.8 GB/s pinned copies = 98% of the Gen3 x16 deck |
| other:hy4 | per-card streams, same-device events, mapped result buffer | 3x MI50, their engine as published | reported 82.74 tok/s at 98.0% acceptance (5.88 tokens per step) at 394K context; no cross-device event in the code path |

## Tradeoffs and pitfalls

- **A wait is not a check.** `wait(event)` orders two streams; it returns nothing about the device
  that recorded the event. Any relay that synchronises only its own stream will report the other
  device's error one request too late, and with a message that names no stage.
- **Create the event before you switch devices.** `setDevice(member)` followed by `eventCreate` and
  then a record on the trunk's stream is a cross-context record; the same file's working path does
  it the other way round, which is how the asymmetry was found.
- **Silence is the default.** CUDA-style runtimes latch errors per context and per host thread;
  discarded return values make a poisoned context look healthy for a whole request.
- **A clean first request proves nothing.** The measured signature was 90 clean rounds followed by
  two dead requests; any acceptance run that stops after one request would have shipped this.
- **Relay throughput is not the figure of merit.** 11.8 GB/s is a ceiling on a lane that carries
  a few rows per round; a per-hop latency budget (3.5 us here) is what a design should count.
- **A split changes values.** Splitting a head over ranks changes each rank's reduction width, so
  the drafts are not bit-identical to the whole-head arm and the acceptance moves. Gate any split on
  a "reduction width unchanged" condition instead of re-tuning acceptance after the fact.
- **Prefer removing the copy to ordering it.** A rank that writes its result into mapped host memory
  removes one rung of the ladder - and with it the event that could be owned wrongly.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [mw00/project-maya](<https://github.com/mw00/project-maya>)
- [bespokeontology/hy4-flash-wht128-hlut4](<https://github.com/bespokeontology/hy4-flash-wht128-hlut4>)

## Related techniques

- [Fused and vocab-sharded draft-head argmax/top-k reduction](<../speculative/fused-sharded-draft-head-topk.md>)
- [Lock-free cross-device handoff via flags in mapped write-combined host memory (cuStreamWaitValue32/WriteValue32)](<./lock-free-cross-gpu-handoff-mapped-host-wait-value.md>)
- [NCCL-free TP all-reduce through write-combined mapped host memory inside CUDA graphs](<./nccl-free-allreduce-via-mapped-host-memory.md>)
- [Quantized activation exchange over a slow PCIe link (Q8_0 or f16 + row scale, windowed pipelining)](<./compressed-activation-exchange-over-pcie.md>)
- [Tensor-parallel expert split across three GPUs without peer-to-peer (TP3, width-split experts)](<./tensor-parallel-expert-split-without-p2p.md>)
- [Distributed rank-divergence hang traps in multi-GPU LLM serving](<./distributed-rank-divergence-hang-traps.md>)
- [Handling a second GPU in a slow chipset PCIe slot](<./slow-pcie-slot-second-gpu-options.md>)
- [Stream-ordered async uploads from a pinned ring instead of pageable memcpy](<../offload-memory/stream-ordered-pinned-ring-uploads.md>)

<!-- END GENERATED REFERENCES -->
