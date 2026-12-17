---
id: shared-cpu-lane-layer-split
name: One shared CPU expert lane for both layer-split stages (16 threads, one-hop deferral)
category: cpu-kernels
secondary_categories:
  - moe
  - offload-memory
  - serving-system
summary: On a 2x AMD Instinct MI50 layer split the 20 host cores were split between the two stages, so
  each stage calibrated its CPU share on half a machine - 0,511 ms per expert and 21,9 experts per
  token. One pool of 16 threads shared by both stages measured 0,329 ms per expert, moved the plan to
  30,6 experts per token and took decode from 49,06 to 36,57 ms per token (-25,5%); deferring the CPU
  answer by one hop added another 4,7% (33,54 ms, KL 0,000299 against a 0,000205 floor). Every other
  lane knob lost - a second pool at 40 threads on 20 cores cost 0,788 ms per expert, two-hop deferral
  +57,1%, lane 14 +30,0%, lane 18/20 +1,7/+3,3%, next-layer prefetch +53,3 to +67,4% - and a 20-thread
  kernel that was 16,4% faster per expert still was not worth a default.
hardware:
  - 2x AMD Instinct MI50 (gfx906, wave64, 32 GB VRAM) in a layer split
  - 3x MI50 for the tensor-parallel fetch-kernel and quota arms
  - host with 20 physical cores and 256 GB RAM
  - PCIe host-to-device copies, no peer-to-peer
  - RAM disk for the active pack
hardware_features:
  - 20 host cores, AVX2/AVX512 for IQ2_S and IQ3_S expert rows
  - pinned host mailbox between the route kernel and the lane's service thread
  - PCIe round trip per lane call
  - 68 GB/s DRAM ceiling per host
model_features:
  - GLM-5.3-Flash (IQ2_S tier), 45 layers, 288 experts per layer, top-8 routing
  - two layer-split stages that each used to own half the CPU pool
  - MTP on, one CPU call per layer with a CPU-owned pick
models:
  - GLM-5.3-Flash (IQ2_S tier)
bottleneck: host RAM
related:
  - cpu-gpu-split-of-ram-resident-experts
  - pinned-spin-then-park-cpu-expert-pool
  - spinning-threads-own-physical-core
  - barrier-free-small-cpu-expert-schedule
  - expert-deferral-one-layer-late
  - predictive-expert-prefetch
  - ram-tier-fetch-cost-gfx906
  - pipeline-parallel-layer-split
  - host-lane-queue-discipline-gfx906
projects:
  - project: other:project-maya
    status: default
    date: 2026-11-27
    result: "One shared pool for both layer-split stages (16 threads) instead of half the cores per
      stage: 49,06 -> 36,57 ms per token (20,4 -> 27,4 t/s, -25,5%), median of 10 runs, best 34,60 ms
      = 28,9 t/s; expert price 0,511 -> 0,287 ms at 19 threads and 0,329 at 16, and the plan moved
      from 21,9 to 30,6 experts per token; ctx 32768, MTP on"
  - project: other:project-maya
    status: default
    date: 2026-11-28
    result: "CPU answer deferred by one hop so it arrives under the next layer's attention:
      35,21 / 34,89 -> 33,54 ms per token (29,8 t/s, -4,7%), -8,3% against the 36,57 ms anchor;
      KL 0,000299 (max 0,0181, top-1 98,40%, 999 positions, fixture PPL 2,3357, floor 0,000205) -
      lossy but inside the floor band; split 23/22, ctx 32768, prefill 8192, KV int8"
  - project: other:project-maya
    status: default
    date: 2026-12-08
    result: "Grid form of the lane's return kernel 8x512 instead of the flat form: 31,6747 -> 31,6448
      ms per token (-0,0363 ms, -0,114%), 5 of 6 pairs negative, text identical in 12/12; small
      because 83,6% of the 39 calls per token already sat on the 3,52-3,68 us floor"
  - project: other:project-maya
    status: experimental
    date: 2026-12-10
    result: "20 threads instead of 16 in the lane kernel: 0,273-0,277 ms per expert against
      0,329-0,330 (-16,4%, n=4 interleaved, same sign every pair), kernel 0,330 -> 0,276 ms at 16 and
      20 threads (27,24 -> 32,58 GB/s); 40 threads 0,283 ms, 2 threads on one core 0%; no patch - 20
      threads sits beside three service threads and the token measured +3,3% against 16"
  - project: other:project-maya
    status: experimental
    date: 2026-12-10
    result: "Call price of the lane, decomposed: self time 25,7 us of 439,9 us per call (5,8%),
      handshake 47,1 us; the whole call-count axis is 0,667 ms per token on the AR path (2,1%) with
      77% of it in the shadow of GPU work - the 0,86 ms in the brief was a mix-up with the 0,326 ms
      per-expert calibration constant and the 12,08 experts per token"
  - project: other:project-maya
    status: rejected
    date: 2026-11-27
    result: "Two pools, one per layer-split stage: 0,788 ms per expert at 2x20 = 40 threads on 20
      cores, against 0,287 at 19 and 0,329 at 16 threads for one shared pool"
  - project: other:project-maya
    status: rejected
    date: 2026-11-28
    result: "CPU answer deferred by two hops: 55,31 ms per token (+57,1%) with the deferred card at
      sclk 925 MHz - the answer arrives after the layer that could have hidden it"
  - project: other:project-maya
    status: rejected
    date: 2026-11-28
    result: "Lane thread sweep against 16: lane 16 33,30 ms = 30,0 t/s, lane 14 43,30 (+30,0%, the
      plan pulls experts over PCIe when the lane is too small), lane 18 33,85 (+1,7%), lane 20
      34,41 (+3,3%); no arm 2% faster, 16 stayed"
  - project: other:project-maya
    status: rejected
    date: 2026-11-28
    result: "Prefetching the next layer's predicted experts into the lane: 34,89 -> 53,49 ms
      (+53,3%) and 32,29 -> 54,05 ms (+67,4%) in two bracketed rounds, while the VRAM hit rose from
      89,2 to 92,8% - the prefetch fed the tier and starved the current layer"
  - project: other:project-maya
    status: rejected
    date: 2026-12-10
    result: "Nine alternative grid shapes for the RAM-tier fetch kernel against the production form
      (one block per CU, 256 threads): all nine equal or slower; 22% of the phase is the shared host
      page, not the geometry"
  - project: other:project-maya
    status: rejected
    date: 2026-12-10
    result: "Fetch wait and collective wait as one host-link quota: the sum per member stayed
      constant at 7,06 / 10,9 / 21,7 ms (0,3-1,8% spread), the collective itself is 90 x 11,3 us =
      1,0 ms, and the rest is straggler time - there is no shared budget to re-draw"
lineage:
  origin: The lane, its mailbox and the deferral switch are the upstream engine's design. This project
    measured that the default splits the pool between the two layer-split stages, replaced it with one
    shared pool, sized it, and then established which further knobs do not reach the token. The
    thread sweep, the kernel and grid arms, the prefetch arm and the call-price decomposition are this
    project's own experiments.
  credit:
    - Bman0815 (@Bman0815, Project Maya MI50 measurements)
    - DeepSeek V4.1 Flash (1017), entry drafting from measured data
  confidence: high
  source_urls:
    - https://github.com/mw00/project-maya
---

## What it does

In a layer split the host CPU computes the experts that did not fit into either card's VRAM. The
default divides the host cores between the two stages, so each stage gets ten cores and calibrates its
own CPU share against half a machine: **0,511 ms per expert**, which makes the planner send only
**21,9 experts per token** to the CPU and pull the rest over PCIe. The technique is to give both stages
**one** pool of 16 threads instead. The expert price falls to **0,329 ms** (0,287 at 19 threads), the
planner can afford **30,6 experts per token** on the CPU, and decode goes from **49,06 to 36,57 ms per
token (-25,5%, 20,4 -> 27,4 t/s)**. Deferring the CPU answer by one hop - so it lands under the next
layer's attention instead of in front of it - takes another 4,7% to **33,54 ms per token (29,8 t/s)**,
at a KL of **0,000299**, inside the 0,000205 floor band.

Everything else about the lane is a dead end, and the dead ends are the useful part. A second pool
scales negatively (0,788 ms per expert at 40 threads on 20 cores). Two-hop deferral costs 57,1%.
Fourteen threads cost 30,0%; eighteen and twenty cost 1,7% and 3,3%. A kernel that makes the lane
16,4% faster per expert does not make the token faster at all. Prefetching the next layer's experts
into the lane costs 53,3-67,4%. And the lane's call price, which looked like the next big lever at
0,86 ms per token, is 0,667 ms of which 77% is already hidden.

## How it works

### Why the default calibrates on half a machine

The planner does not guess: it reads a per-expert CPU price and decides how many experts the CPU may
take before PCIe becomes cheaper. The price is measured per pool, so a pool of ten cores reports
0,511 ms per expert. Two such pools are not one pool of twenty - they cannot lend each other idle
cores, and each one's measurement is pessimistic for the machine it runs on. With one pool of 16
threads the same calibration returns 0,329 ms, and the plan shifts from `0 1 1 2 2 3 4 4 5` to
`0 1 2 2 3 4 4 5 6`: 30,6 instead of 21,9 experts per token on the CPU, and correspondingly fewer PCIe
fetches.

```
                 expert price        experts/token on CPU    decode
two pools, 10+10   0,511 ms            21,9                   49,06 ms/token (20,4 t/s)
one pool, 16       0,329 ms            30,6                   36,57 ms/token (27,4 t/s)
one pool, 19       0,287 ms            -                      -
two pools, 20+20   0,788 ms            -                      -
```

The single pool is not a scheduling trick, it is a **calibration** trick: the same 20 cores do the same
work, but the price the planner believes changes, and with it the split between host and link.

### Threads: 16, not 19 or 20

The pool is sized at 16 even though 19 threads measure the lowest price per expert. The sweep against
16 - nine bracketed process starts, six 200-token decodes each at T=0 - gives lane 14 **43,30 ms
(+30,0%)**, lane 18 **33,85 ms (+1,7%)**, lane 20 **34,41 ms (+3,3%)** and the reference **33,30 ms
(30,0 t/s)**. Lane 14 is the interesting failure: with too small a pool the calibration turns
pessimistic in the other direction, and the plan pushes 9,68 promotions per token over PCIe against
2,75-3,60 at 16. Lane 18 and 20 are slower because the pool now competes with the engine's service
threads for the same 20 cores, and the last thread of every fork/join is the tail.

### Deferral: one hop is a win, two are a loss

The lane already runs beside the GPU on its own service thread, but its answer normally arrives at the
layer that asked for it, where it is exposed. `DEFER_CPU=2` moves the answer one layer later, into the
shadow of the next layer's attention: **35,21 / 34,89 -> 33,54 ms per token (-4,7%)**, and -8,3%
against the 36,57 ms anchor. `DEFER_CPU=1` - the other direction, two hops - measures **55,31 ms
(+57,1%)** with the deferred card at 925 MHz, because the answer now arrives after the layer that could
have hidden it and the card waits with nothing to do.

The quality cost is real but small: KL 0,000299 mean, 0,0181 max, top-1 agreement 98,40% over 999
positions, against a fixture PPL of 2,3357 and a measured floor of 0,000205. This is a lossy arm and it
is declared as one - the deferral changes which floating-point sums are formed, so it cannot be
bit-exact.

### The kernel: faster per expert is not faster per token

An expert is 8.978.432 B (n_embd 4096, n_ff 2048, IQ2_S 5,37 MB plus IQ3_S 3,60 MB). A pure AVX2 read
of that size runs at 67,64 GB/s with 16 threads, the lane's kernel reaches 27,24 GB/s at 16 and 32,58
GB/s at 20, and 20 threads measure 0,276 ms against 0,330 ms per expert - **-16,4%**, reproduced
interleaved with the same sign in all four pairs. The regime explains why it cannot go further: IPC
2,00, 127 cycles for an 82-B block at ~250 instructions, two threads on one core gaining exactly 0%
(SMT 0,20). A leaner four-row lockstep loses 5,0% at one thread and 1,8% at sixteen, and the ggml dot
instead of the tuned IQ3_S dot loses 25%.

The token does not see the 16,4%. Lane 20 measured **+3,3%** in the engine, because the extra threads
sit beside three CUDA service threads and the fork/join tail grows; the 20-thread number stayed a
configuration arm, never a patch. The one kernel change that was adopted is tiny for the same reason:
the return kernel's grid form 8x512 moved **31,6747 -> 31,6448 ms (-0,114%)**, and it could only be
tiny because **83,6% of the 39 calls per token already sat at the 3,52-3,68 us floor**.

### The call price is not the lever

Counting the calls rather than the experts was the obvious next step: the production log line prints
experts per token, not calls. Decomposed, a call costs **439,9 us**, of which the lane's own share is
**25,7 us (5,8%)** and the mailbox handshake **47,1 us**; over a token that is **0,667 ms (2,1%)** with
**77% in the shadow** of GPU work. Even a perfect call would return a fraction of a percent. The
0,86 ms in the brief came from reading the **0,326 ms per-expert calibration constant** as a per-call
price.

### What does not belong to the lane

Three arms tried to buy the lane time from somewhere else and all failed. Prefetching the next layer's
predicted experts raised the VRAM hit from 89,2 to 92,8% and cost **+53,3% / +67,4%** - the prefetch
competes with the layer that is running. Nine alternative grid shapes for the RAM-tier fetch kernel
were all equal or slower than one block per CU with 256 threads; 22% of that phase is the shared host
page, which no geometry changes. And treating fetch wait and collective wait as one quota is a
measurement error: the sum per member stays constant at **7,06 / 10,9 / 21,7 ms** (0,3-1,8% spread),
the collective itself is **90 x 11,3 us = 1,0 ms**, and the rest is straggler time that moves when the
rendezvous moves.

## Why it fits the hardware and the model

The lane is a DRAM-bandwidth consumer on a 20-core host, and at batch 1 an expert is a weight-streaming
GEMV: whoever reads the bytes wins. Splitting the cores between two stages halves the pool and doubles
the measured price, which makes the planner send experts over PCIe - the expensive tier - for no reason
other than a pessimistic constant. One pool fixes the constant and the plan follows.

The model makes the CPU tier worth having: 288 experts per layer with a skewed popularity means a small
resident set covers most picks, and the misses are small (8.978.432 B) and cheap on AVX2. The same
skew is why a faster kernel does not help: the lane is bandwidth- and port-bound at 16 threads, so the
only remaining gains are in the plan (which experts the CPU takes) and in the schedule (when the answer
arrives), which is exactly where the two adopted levers sit.

## Results

| project | variant | conditions | result |
|---|---|---|---|
| maya | one shared pool, 16 threads | 2x MI50, layer split, ctx 32768, MTP on, n=10 | 49,06 -> 36,57 ms/token (-25,5%), 0,511 -> 0,329 ms/expert, 21,9 -> 30,6 experts/token |
| maya | deferral one hop | split 23/22, prefill 8192, KV int8, n=12 | 35,21/34,89 -> 33,54 ms (-4,7%), KL 0,000299 (max 0,0181, top-1 98,40%) |
| maya | return-kernel grid 8x512 | 6 interleaved pairs | 31,6747 -> 31,6448 ms (-0,114%), 5/6 negative, text identical 12/12 |
| maya | 20 threads in the lane kernel | 8.978.432 B expert, n=4 | 0,330 -> 0,276 ms (-16,4%); token +3,3%, not adopted |
| maya | call price | AR path | 25,7 us of 439,9 us (5,8%), 0,667 ms/token (2,1%), 77% hidden |
| maya | two pools | 40 threads on 20 cores | 0,788 ms/expert against 0,287/0,329 |
| maya | deferral two hops | same rig | 55,31 ms (+57,1%), deferred card 925 MHz |
| maya | lane 14 / 18 / 20 | 9 bracketed starts, 6 decodes x 200 tokens | 43,30 (+30,0%) / 33,85 (+1,7%) / 34,41 (+3,3%) against 33,30 ms |
| maya | next-layer prefetch | 2 bracketed rounds | +53,3% / +67,4%, VRAM hit 89,2 -> 92,8% |
| maya | nine fetch-kernel grids | TP3, RAM tier | all equal or slower; 22% shared host page |
| maya | one host-link quota | 3 members | sum constant 7,06 / 10,9 / 21,7 ms, collective 1,0 ms |

## Tradeoffs and pitfalls

- **The default is a calibration, not a thread count.** 0,511 ms per expert is what a ten-core pool
  reports, and the planner believes it. One pool of 16 reports 0,329 and the plan changes; the cores
  did not.
- **Do not size the pool by the per-expert price.** 19 threads measure 0,287 ms, lower than 0,329 at
  16, and 20 threads measure +3,3% at the token. The pool competes with the engine's own service
  threads, and the fork/join tail sets the token, not the per-expert mean.
- **Too small a pool is worse than too many threads.** Lane 14 costs 30,0% because the pessimistic
  calibration sends 9,68 promotions per token over PCIe against 2,75-3,60.
- **Deferral has a sign.** One hop hides the answer under the next layer (-4,7%); two hops place it
  after the layer that could hide it (+57,1%). The switch is directional, not a magnitude.
- **Deferral is lossy.** KL 0,000299 is inside the measured floor band (0,000205) but it is not zero;
  the arm changes which sums are formed and cannot pass a bit-exact gate.
- **A faster kernel can be a slower token.** -16,4% per expert became +3,3% at the token when the
  kernel was run in the engine. Measure the token, not the kernel, before patching.
- **Optimising the call is pointless while it is hidden.** 77% of the 0,667 ms call axis sits in the
  shadow; the lane's own share is 25,7 us of a 439,9 us call.
- **Prefetching into the lane starves the running layer.** The VRAM hit rose 89,2 -> 92,8% and the
  token cost 53,3-67,4%. A higher hit rate is not a faster token when the prefetch is not free.
- **The fetch kernel's geometry is not the lever.** Nine shapes, all equal or slower, because 22% of
  the phase is the shared host page.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [mw00/project-maya](<https://github.com/mw00/project-maya>)

## Related techniques

- [CPU/GPU split of RAM-resident expert work](<../moe/cpu-gpu-split-of-ram-resident-experts.md>)
- [Persistent pinned spin-then-park thread pool for per-layer CPU expert work](<./pinned-spin-then-park-cpu-expert-pool.md>)
- [Give every busy-spinning thread its own core (coordinator off the GPU launch core)](<./spinning-threads-own-physical-core.md>)
- [Barrier-free scheduling for small CPU expert calls](<./barrier-free-small-cpu-expert-schedule.md>)
- [Expert deferral: low-ranked CPU experts added one layer late](<../moe/expert-deferral-one-layer-late.md>)
- [Predictive expert prefetch (next-layer pregate, next-token pattern tables)](<../moe/predictive-expert-prefetch.md>)
- [RAM-tier fetch cost on gfx906 (host-computed misses, per-token round trips, RAM-disk pack)](<../offload-memory/ram-tier-fetch-cost-gfx906.md>)
- [Pipeline-parallel layer split across GPUs (PP2, contiguous layer blocks)](<../multi-gpu/pipeline-parallel-layer-split.md>)
- [Host-lane queue discipline on gfx906 (refill cap, poll floor, slot pool)](<../offload-memory/host-lane-queue-discipline-gfx906.md>)

<!-- END GENERATED REFERENCES -->
