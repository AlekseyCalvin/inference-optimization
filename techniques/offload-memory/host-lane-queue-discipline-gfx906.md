---
id: host-lane-queue-discipline-gfx906
name: Host-lane queue discipline on gfx906 (refill cap, poll floor, slot pool)
category: offload-memory
secondary_categories:
  - multi-gpu
  - cpu-kernels
  - serving-system
summary: A host-staged MoE engine promotes routed experts from a pinned RAM arena into VRAM slots in
  the background, and on 3x AMD Instinct MI50 that queue was the only host-lane lever that moved
  decode - cap 96 instead of 48 took 28.807 -> 26.837 ms per token (-6,72%, 3/3) and promotion off
  under tensor-parallel-3 took 26.873 -> 21.667 ms (-19,4%, logits byte-equal), while the same
  off-switch cost the layer split +1,96 ms. The cap arm broke the 0.02 KL gate (max 9,015e-02).
  Everything that looked like bandwidth or capacity was not - the copy grid reached 12,9-13,2 GB/s of
  a 13,16 GB/s ceiling with no end-to-end change, six poll variants sat at or above the 3,57 us
  production floor, and 12.288 slots were already 100% of the pack.
hardware:
  - 3x AMD Instinct MI50 (gfx906, wave64, 32 GB VRAM)
  - 2x MI50 layer-split layout for the n-gram and copy-grid arms
  - host with 256 GB RAM, 20 physical cores, RAM disk for the active pack
  - PCIe host-to-device copies, no peer-to-peer
hardware_features:
  - no peer-to-peer, so every cross-device and host handshake is a PCIe round trip
  - 60 compute units and 4 MiB L2 per card
  - pinned host arena as the cold expert tier
  - 20 host cores shared by the engine's CPU lane
model_features:
  - MoE with 288 routed experts per layer and top-8 routing, 45 layers
  - 8.98 MB expert blob at the IQ2_S tier
  - experts promoted into VRAM slots after they were routed
  - one background queue per token boundary
models:
  - GLM-5.3-Flash (IQ2_S tier)
  - Qwen3.8-Flash-Next (IQ3_S tier, n-gram table prefault arm)
bottleneck: host RAM
related:
  - ram-tier-fetch-cost-gfx906
  - tensor-parallel-expert-split-without-p2p
  - cpu-gpu-split-of-ram-resident-experts
  - predictive-expert-prefetch
  - tiered-expert-placement-vram-ram-nvme
  - miss-burst-adaptive-swap-budget
  - background-page-cache-prewarm-mmapped-tables
  - ngram-table-paged-from-ssd
  - pinned-spin-then-park-cpu-expert-pool
  - trajectory-gate-bit-exact-ab-comparison
projects:
  - project: other:project-maya
    status: default
    date: 2026-12-10
    result: "Promotion budget 0 under tensor-parallel-3: 26.873 -> 21.667 ms per token (-5.206 ms,
      -19,4%), fetches 7.23 -> 5.53 per token, VRAM hit 97.68 -> 98.29%, three paired rounds with
      discrete ranges, logits byte-equal over 30 positions x 154,880 (top-1 0/30); the same switch
      on the layer split cost +1,96 ms (+9.71%, 3/3) and moved CPU-lane time from 2,92 to 4,26 ms
      per token, so it is a tensor-parallel source default only"
  - project: other:project-maya
    status: default
    date: 2026-12-10
    result: "4 concurrent agent requests through the pipelined 4-sequence mode: 17,98-18,32 s
      (median 18,03) = 71,0 t/s aggregate against 45,29-45,80 s (median 45,52) = 28,1 t/s for the
      same requests one after another, 2,53x wall time; 17,6-18,2 t/s per request (54,9-56,8 ms per
      token), KV 4 x 262.144 tokens = 2,04-2,56 GB per card, slots 10.265 -> 9.437 (-8,1%), cache
      hit 94,7 -> 96,4%; kept opt-in because a single stream loses 36%"
  - project: other:project-maya
    status: experimental
    date: 2026-12-08
    result: "Background queue cap as its own switch, tensor-parallel-3 anchor: 28.807 (cap 48) ->
      26.837 (cap 96) ms per token, -1,94 ms and -6,72%, 3/3 rounds, fetches 7,62 -> 5,14 per token;
      plateau from 96 on (cap 176 26.840, cap 352 26.811, queue depth 72 and 0 cap-boundaries);
      KL against the 176 arm max 9,015e-02 / mean 1,780e-02 breaks the 0.02 gate, and with the
      streamed fetch off the same pair is byte-identical (KL 0), so the value 96 was not adopted"
  - project: other:project-maya
    status: experimental
    date: 2026-11-26
    result: "Copy grid 384x256 -> 12x256 in the expert copy kernel: -13,3% (n=1), -11,0% (n=2),
      -9,2% (n=4), -8,7% (n=8) us per call, 11,7-11,9 -> 12,9-13,2 GB/s against a 13,16 GB/s PCIe
      ceiling; transfer factor 0,037 over the token, end-to-end neutral, bit-exact - adopted for
      the kernel, not as a token gain"
  - project: other:project-maya
    status: experimental
    date: 2026-11-23
    result: "Per-layer instrumentation of the helper path (a trace flag around begin/finish, 36 LOC,
      compute path untouched): helper arm 40,80/40,80/41,00/40,80 t/s = 24,4-24,5 ms, per window
      2,72 ms of wait (11,1%) plus 0,70 ms of begin host time (2,9%), 44% of layers (21,1 of 48) with
      helper work, 0,130 ms wait and 0,033 ms begin per affected layer; the measured ceiling was
      24,40 - 3,41 = 20,99 ms = 47,6 t/s, bit-equal to the production path"
  - project: other:project-maya
    status: rejected
    date: 2026-12-07
    result: "Promotion off on the uncorrected fetch stream: 29,16 -> 21,85 ms per token (-25,1%),
      97,65 -> 99,13% VRAM hit, 7,45 -> 2,88 fetches per token, 64-67 slots left free; KL mean
      0,0682, max 0,5127, top-1 6/30 against a 0.02 gate - the deviation came from the streamed
      fetch path, not from the promotion"
  - project: other:project-maya
    status: rejected
    date: 2026-12-08
    result: "Refill and swap budget decoupled (background queue 48 -> 176 in the same arm): paired
      -1,86 ms (-6,4%) against 28,887 ms, fetches 6,64 -> 5,14 per token at 97,87 -> 98,37% hit;
      the swap the arm was built for ran 0 times in 9/9 runs (9.645-10.729 promotions, 0 demotions)
      and the two arms differed in every logit dump, KL max 9,01e-02 / mean 1,78e-02"
  - project: other:project-maya
    status: rejected
    date: 2026-12-09
    result: "Wider swap predicate (hot >= 2*max(cold,1)): the shipped rule fired in 0 of 93.037
      evaluations, the wider one 455 times and produced 131 demotions - fetches 7,23 -> 7,29
      (+0,83%) and 27,890 -> 27,932 ms per token (+0,15%); hot averaged 0,06 with a maximum of 4,
      cold 0,02 with a maximum of 2, 79,8% of layer visits had no free VRAM slot (93.425 of 117.096), and
      the whole lever was worth at most 2,4 ms per token, measured 0,00"
  - project: other:project-maya
    status: rejected
    date: 2026-11-26
    result: "Slot count as a capacity lever: 12.288 slots per card is 100% of the pack (24 layers x
      512 experts = 24,576 pairs, 46,83 of 46,84 GiB against a 46,84 GiB arena); the 9.363-slot arm
      that looked 1,79x slower was an SSD fallback, 13.312/15.360/16.384 warn and start at 12.288,
      and a 300 MiB reserve bought 700 MiB of room, 0 additional slots and -0,21%"
  - project: other:project-maya
    status: rejected
    date: 2026-11-26
    result: "Six poll variants for the host-flag wait: production 3,57 us, tight loop 3,90,
      s_sleep(0) 4,46, s_sleep(8) 5,08, hipStreamWaitValue32 4,07 us - all at or above the stand,
      because a poll on host-mapped memory costs a PCIe round trip of about 3,5 us, which is the
      floor and not a pause length"
  - project: other:project-maya
    status: rejected
    date: 2026-12-10
    result: "CPU-lane thread count and codebook decode for an 8.978.432 B expert: read ceiling 11,79
      (1 thread) / 64,89 (8) / 67,64 (16) / 67,08 (32) GB/s; lane 4,748 ms at 1 thread (1,89 GB/s),
      0,627 at 8, 0,330 (27,24 GB/s) at 16, 0,276 (32,58) at 20, -16,4% interleaved (n=4); two threads
      on one core 0%, 4-row lockstep -5,0% (1 thread) / -1,8% (16), the ggml dot instead of the
      IQ3_S dot -25%; 20 threads stayed a configuration arm, no patch"
  - project: other:project-maya
    status: rejected
    date: 2026-11-26
    result: "Prefaulting the n-gram / PLE table before serving: the sequential scan threw away the
      page cache that demand paging had built, so the table came back colder than it started; no
      time number survived the arm and the prefault was dropped in favour of leaving it lazy"
  - project: other:project-maya
    status: rejected
    date: 2026-12-10
    result: "Fetch wait and collective wait as one host-link quota: raising the RAM tier from 25 to
      40 GB left the fetch counts integer-identical (9,01 / 5,01 / 4,16 / 3,34 / 5,53 per token);
      phase sums 7,064 / 7,076 / 7,084 ms at 9.664 slots, 10,72-10,90 ms at 8.935 and 21,62-21,81 ms
      at 8.208, with 5,41 / 11,12 / 13,77 fetches per token and 0,80 / 0,84 / 1,98 ms per fetch -
      no separate quota exists, the collective itself is 90 x 11,3 us = 1,0 ms and the rest is
      straggler time"
lineage:
  origin: The promoted-expert tier, the background refill and its queue are the upstream engine's
    design; this project measured what the queue discipline costs on gfx906, found that the queue
    cap and the promotion switch are the two levers that reach the token, and established that the
    copy geometry, the poll loop, the slot count and the host-thread count are not. The
    instrumentation of the helper path, the four-sequence mode and the n-gram prefault arm are this
    project's own experiments.
  credit:
    - Bman0815 (@Bman0815, Project Maya MI50 measurements)
    - DeepSeek V4.1 Flash (1017), entry drafting from measured data
  confidence: high
  source_urls:
    - https://github.com/mw00/project-maya
---

## What it does

The engine keeps the cold part of its expert set in a pinned host arena and promotes an expert into a
VRAM slot after it has been routed. The promotion is not part of the token's critical path: after each
token boundary the host lane collects the experts that were routed but are not resident, queues copies
for them, and the copies run behind the next token's compute. On a card without peer-to-peer every one
of those copies and every handshake crosses PCIe, so the lane is a queue of short round trips rather
than a bandwidth stream.

That makes the queue discipline the lever and the byte rate a red herring. Three measurements carry the
entry. Capping the background queue at 96 instead of 48 moved decode from **28.807 to 26.837 ms per
token (-6,72%)** and cut the fetch count from 7,62 to 5,14 per token. Switching the promotion off
entirely under tensor-parallel-3 moved it from **26.873 to 21.667 ms (-19,4%)** with byte-equal logits.
And the same off-switch **cost the layer split +1,96 ms (+9,71%)**, which is why it is a
tensor-parallel-only default.

The rest of the lane did not pay. The copy grid reached 12,9-13,2 GB/s of a measured 13,16 GB/s PCIe
ceiling and changed the token by nothing (transfer factor 0,037). Six poll variants for the host flag
all landed at or above the 3,57 us production floor, because a poll on host-mapped memory is a PCIe
round trip of about 3,5 us. 12.288 slots per card turned out to be 100% of the pack, not a ceiling that
could be raised. And prefaulting the n-gram table made the table colder, not warmer.

## How it works

### The queue and its cap

At a token boundary the planner walks the routed experts that are not resident and enqueues
promotions. The cap is derived from the promotion budget (`bg_qcap = 2 * bg_up_max`, so 48 at the
default budget of 24). The important mechanical detail is what happens when the cap is reached: the
engine **skips the planning boundary** instead of applying part of the plan. Nothing is enqueued
twice - a duplicate counter measured 0 double background moves in 12/12 runs - the boundary is simply
deferred to the next token.

That deferral is visible in the counters. At a cap of 48 the gate closed in **153-175 of 1024
boundaries (15-17%)**, with 10.609-10.767 promotions against 9.884-9.890 at the wide caps. At 96 and
above the queue never reached its cap in normal decode: the 352 arm showed a maximum depth of **72**
and **0 cap-boundaries**, and therefore measured the same as 176. The optimum is a cap deep enough to
never bind during a token - beyond that the number is inert.

### Switching the promotion off under tensor-parallel-3

The tensor-parallel layout holds all 45 layers on every card and needs the RAM tier to start at all, so
it also needs the most refill: 7,23 fetches per token, where the layer split needs 0,09. Setting the
promotion budget to 0 when tensor parallel is on produced the largest host-lane gain in the archive:

```
TP3, promotion 8   26.873 ms/token   7,23 fetches   97,68% hit
TP3, promotion 0   21.667 ms/token   5,53 fetches   98,29% hit   -5,206 ms (-19,4%), 3/3
layer split, control 20,1855 ms      promotion 0  22,1455 ms     +1,96 ms (+9,71%), 3/3
```

The layer-split control is the reason the switch is a source default of the form
`bg_n = tp_on() ? 0 : 8` and not a global flag: in the split layout the promotion is what keeps the
stage's working set in front of the CPU-lane answer, and removing it moved CPU-lane time from 2,92 to
4,26 ms per token. An earlier arm without the stream-order fix showed -25,1% and a KL of 0,0682 mean,
0,5127 max; that arm is in the results as rejected, and the deviation was traced to the streamed fetch
path, not to the promotion.

### The swap side never ran

The lane also has a demotion direction: a swap that evicts a cold resident expert when a hot one is
waiting and a VRAM slot is free. Two arms tried to make it fire - a wider predicate
(`hot >= 2*max(cold,1)`) and a decoupled budget with a forced free slot. Neither produced a single
demotion: **0 of 93.037** gate evaluations in the shipped rule, 455 predicate hits and 131 demotions in
the wider rule, **0 in 9/9** runs in the decoupled arm. The reason is structural: hot and cold counters
average 0,06 and 0,02 per token (maxima 4 and 2), and **79,8% of layer visits (93.425 of 117.096)** had
no free VRAM slot at all, because the slot pool is exactly the pack. The wider rule did fire 131 times and
cost +0,15% - the lever had a ceiling of 2,4 ms per token and measured 0,00.

### The slot pool is the pack, not a knob

A contamination case made the slot count look like a lever: an arm with 9.363 instead of 12.288 slots
per card ran 1,79x slower. The cause was not the count but a fallback - the arena needs 46,84 GiB and
only 44,20 GiB were available in that process, so the engine fell back to the file tier. In the clean
state 24 layers x 512 experts = **24.576 pairs per card pair = 46,83 of 46,84 GiB**, i.e. 12.288 slots
per card is 100% of the pack. Asking for 13.312, 15.360 or 16.384 logs a warning and starts with
12.288; a 300 MiB reserve test bought 700 MiB of room, zero additional slots and -0,21%.

### The poll floor and the copy grid

The host flag that tells the engine a copy has landed is polled on host-mapped memory. Five alternatives
to the production poll - a tight loop, `s_sleep(0)`, `s_sleep(8)`, and a stream wait on a 32-bit value -
measured 3,90 / 4,46 / 5,08 / 4,07 us against the production 3,57 us. The floor is the PCIe round trip
of about 3,5 us, so no pause length and no wait primitive can go below it; the lever would have to
remove the round trip, not speed up the poll.

The copy grid was a real kernel win with no token win. `fetch_blobs` at 384x256 blocks moved 11,7-11,9
GB/s, the worst grid tested; 12x256 reached **12,9-13,2 GB/s** against a 13,16 GB/s ceiling and saved
13,3% (n=1), 11,0% (n=2), 9,2% (n=4) and 8,7% (n=8) us per call. The transfer factor over a token is
0,037, so the end-to-end effect is neutral by arithmetic, and it measured neutral. This is the same
lesson as the poll: the lane is not short of link rate.

### The host side of the lane

The lane's other half is host compute, and it behaves differently. One expert is 8.978.432 B; a pure
AVX2 read ceiling of 67,64 GB/s at 16 threads against a lane rate of 27,24 GB/s at 16 threads and 32,58
GB/s at 20 means the kernel, not the DRAM, is the limit - 127 cycles for an 82-B block at ~250
instructions, IPC 2,00, and two threads on one core gaining 0%. The lane gains 16,4% per expert from 20
threads, but the token does not: the lane at 20 threads measured +3,3% against 16 in the engine, because
the extra threads sit beside three service threads and the tail of the fork/join grows. The 20-thread
number stayed a configuration arm.

Instrumenting the helper path showed where the lane's time actually goes: 2,72 ms of wait (11,1%) and
0,70 ms of host time before the helper starts (2,9%) per window, over 44% of layers, with a measured
ceiling of 20,99 ms (47,6 t/s) if all of it were hidden. The wait is 0,130 ms per affected layer, which
a one-hop lag cannot cover; the begin time is host work that needs a second host thread, not a lag.

Four concurrent requests scale the lane well - 71,0 t/s aggregate against 28,1 t/s for the same
requests in sequence, 2,53x wall time - but a single stream loses 36%, so the mode stays opt-in. And
the one arm that tried to feed the lane from the page cache instead of the arena (prefaulting the
n-gram table) inverted its own premise: a sequential scan evicts the pages that demand paging had
already made resident.

## Why it fits the hardware and the model

gfx906 has no peer-to-peer path, so every host-lane operation is a PCIe round trip: the copy itself, the
flag poll, the handshake that ends a fetch. The round trip is about 3,5 us and the link ceiling is 13,16
GB/s, which means a token with 5-7 fetches spends its host-lane time in the number of round trips, not
in the bytes - a 2 MB expert and a 20 MB expert cost nearly the same handshake. That is why the queue
discipline (how many boundaries are allowed to plan, and whether the promotion runs at all) reaches the
token, while the copy geometry and the poll primitive do not.

The model makes the same point from the other side. 288 experts per layer with top-8 routing and a
skewed popularity distribution means the resident set is nearly the whole pack on three 32 GB cards, so
there is no spare slot to swap into and the demotion direction cannot fire. The only remaining degree of
freedom is when to enqueue and when not to, and under tensor-parallel-3 - where every card holds every
layer and the fetch count is an order of magnitude higher - not enqueuing at all is the winner.

## Results

| project | variant | conditions | result |
|---|---|---|---|
| maya | promotion 0 under TP3 | 3x MI50, 200 tokens, T=0, 3 paired rounds | 26.873 -> 21.667 ms/token (-19,4%), 7,23 -> 5,53 fetches, logits byte-equal |
| maya | promotion 0, layer split | 15/30 split, DFlash2, 3/3 | 20,1855 -> 22,1455 ms (+1,96 ms, +9,71%); CPU lane 2,92 -> 4,26 ms/token |
| maya | queue cap 48 -> 96 | TP3 anchor, 4 arms x 3 starts | 28.807 -> 26.837 ms (-6,72%), fetches 7,62 -> 5,14; KL max 9,015e-02 |
| maya | queue cap 176 / 352 | same | 26.840 / 26.811 ms - plateau, depth 72, 0 cap-boundaries |
| maya | copy grid 384x256 -> 12x256 | 26.11., 4 call counts | -8,7 to -13,3% us/call, 11,7-11,9 -> 12,9-13,2 GB/s, E2E neutral |
| maya | six poll variants | 26.11. | 3,90 / 4,46 / 5,08 / 4,07 us against 3,57 us - no fix |
| maya | slot count | 26.11. | 12.288 = 100% of 24.576 pairs, 46,83 of 46,84 GiB |
| maya | swap predicate | 09.12., 117.096 evaluations | 0/93.037 shipped, 131 demotions wider, +0,15% |
| maya | decoupled budget | 08.12., 3 arms x 3 starts | -1,86 ms (-6,4%), 0 demotions in 9/9 |
| maya | helper trace | 23.11., 4 runs | 24,4-24,5 ms; wait 2,72 ms (11,1%), begin 0,70 ms (2,9%) |
| maya | CPU lane threads | 10.12., 8.978.432 B expert | 0,330 ms at 16, 0,276 at 20 threads (-16,4%); token +3,3% |
| maya | 4 sequences | 04.12., 4 requests, 2 starts | 71,0 t/s aggregate against 28,1, 2,53x; single stream -36% |
| maya | n-gram prefault | IQ3_S, 2x MI50 | sequential scan evicted the page cache - dropped, no time number |

## Tradeoffs and pitfalls

- **A cap that never binds is a free switch; a cap that binds is a tax.** 48 closed 15-17% of planning
  boundaries and cost 6,72%; 96, 176 and 352 are indistinguishable because the queue depth stays at 72.
  Tune the cap to the observed depth, not to the fetch count.
- **The queue cap is not bit-neutral on the placement axis.** The 96 arm is -6,72% and breaks the 0.02
  KL gate at 9,015e-02 max. With the streamed fetch switched off the same pair is byte-identical, so the
  deviation belongs to the stream path; do not adopt the cap before that path is closed.
- **The promotion switch is layout-specific.** -19,4% under TP3, +9,71% under the layer split. A global
  default would have cost the production layout 1,96 ms per token.
- **A hit-rate gain is not a time gain.** The queue cap raises the hit rate and lowers the fetch count,
  and still fails the quality gate; the promotion switch lowers the hit rate of the RAM tier and wins.
- **Capacity levers need a clean slot count first.** The 9.363-slot arm that motivated the slot sweep was
  a contaminated process with a file-tier fallback, not a smaller pool. Check that the reported slot
  count equals 12.288 before comparing anything.
- **The demotion direction can be structurally dead.** With no free slot in 79,8% of layer visits and hot
  counters averaging 0,06, a swap rule cannot fire; two arms measured 0 demotions in 9/9 and 0 of
  93.037 evaluations. Removing the refill, not tuning the swap, was the answer.
- **Do not speed up a round trip you can avoid.** The copy grid saves 13,3% of a kernel that carries
  3,7% of the token, and the poll variants cannot beat the 3,5 us round trip. Both are correct
  engineering with a zero token result.
- **A faster CPU kernel can make the token slower.** 20 threads beat 16 by 16,4% per expert and lost
  3,3% at the token, because the lane's tail and the service threads eat the gain.
- **Prefetching into the page cache can invert.** The n-gram prefault replaced demand-paged pages with a
  sequential scan and left the table colder; the arm produced no usable time number.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [mw00/project-maya](<https://github.com/mw00/project-maya>)

## Related techniques

- [RAM-tier fetch cost on gfx906 (host-computed misses, per-token round trips, RAM-disk pack)](<./ram-tier-fetch-cost-gfx906.md>)
- [Tensor-parallel expert split across three GPUs without peer-to-peer (TP3, width-split experts)](<../multi-gpu/tensor-parallel-expert-split-without-p2p.md>)
- [CPU/GPU split of RAM-resident expert work](<../moe/cpu-gpu-split-of-ram-resident-experts.md>)
- [Predictive expert prefetch (next-layer pregate, next-token pattern tables)](<../moe/predictive-expert-prefetch.md>)
- [Tiered MoE expert placement across VRAM, host RAM and NVMe](<./tiered-expert-placement-vram-ram-nvme.md>)
- [Miss-burst adaptive expert swap budget](<../moe/miss-burst-adaptive-swap-budget.md>)
- [Background page-cache pre-warm of large mmapped tables](<./background-page-cache-prewarm-mmapped-tables.md>)
- [N-gram / Engram table left on SSD and read row by row](<./ngram-table-paged-from-ssd.md>)
- [Persistent pinned spin-then-park thread pool for per-layer CPU expert work](<../cpu-kernels/pinned-spin-then-park-cpu-expert-pool.md>)
- [Trajectory gate (compare only A/B arms that produced the same answer text)](<../methodology/trajectory-gate-bit-exact-ab-comparison.md>)

<!-- END GENERATED REFERENCES -->
