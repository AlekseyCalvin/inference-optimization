---
id: placement-plan-is-a-numeric-decision
name: Expert placement is a numeric decision (owner, not summation order)
category: moe
secondary_categories:
  - offload-memory
  - methodology
  - multi-gpu
summary: On 3x AMD Instinct MI50 every placement arm that re-planned during the run failed the bit
  gate, while the arms that only removed host work or reordered the load-time plan passed it
  bit-exact. The gate was not measuring what it looked like - an arm with zero tier movement
  (0 promotions, 0 drops, 0 evictions, 0 reads) measured KL 0,127, more than one that moved the tiers
  massively (0,071), so the owner of an expert is the numeric decision, not the summation order, and
  the queue-cap KL of 9,015e-02 vanished (KL 0) once the streamed fetch was switched off. The adopted
  arms are a host-ring copy behind `s_cpu != 0` (32,505 -> 32,204 ms, -0,931%), a routing-frequency
  profile (-0,64%), the stream guard (+0,08 +- 0,07 ms) and promotion off under TP3 (26,873 -> 21,667
  ms).
hardware:
  - 3x AMD Instinct MI50 (gfx906, wave64, 32 GB VRAM)
  - host with 256 GB RAM, 20 physical cores, RAM disk for the active pack
  - PCIe host-to-device copies, no peer-to-peer
hardware_features:
  - 60 compute units and 4 MiB L2 per card
  - pinned host arena computed in place by the CPU lane
  - host mailbox for cross-device collectives and slot fetches
  - PCIe round trip per fetch
model_features:
  - MoE with 288 routed experts per layer and top-8 routing, 45 layers
  - 42 MoE layers, 288 experts each, an expert profile that orders all pairs
  - IQ2_S expert blob of 8.98 MB, resident set sized by routing frequency
models:
  - GLM-5.3-Flash (IQ2_S tier)
bottleneck: quality
related:
  - tiered-expert-placement-vram-ram-nvme
  - online-learned-expert-tiering
  - adaptive-gpu-expert-cache
  - tensor-parallel-expert-split-without-p2p
  - ram-tier-fetch-cost-gfx906
  - host-lane-queue-discipline-gfx906
  - expert-deferral-one-layer-late
  - miss-burst-adaptive-swap-budget
  - trajectory-gate-bit-exact-ab-comparison
  - deterministic-fixed-order-reductions
projects:
  - project: other:project-maya
    status: default
    date: 2026-12-04
    result: "Router host-ring copy (16 KiB per route, 42 routes per token) moved behind the
      s_cpu != 0 condition so routes without a CPU pick stop storing: 32,505 -> 32,204 ms per token
      (-0,302 ms, -0,931%), 6/6 rounds negative, production -2,98% (8/10 pairs), one text hash in
      12/12 runs - bit-exact because the bytes, values and order are unchanged"
  - project: other:project-maya
    status: default
    date: 2026-12-05
    result: "Expert profile rebuilt from this engine's own routing counts instead of the shipped
      base profile: AR -0,64% (3/3 rounds), VRAM hit 98,04 -> 98,37%, CPU lane -17%, load time
      unchanged; the profile only reorders the plan (slot count per layer and warm order), no
      arithmetic changes - base and measured profile share 3 of the top 100 pairs"
  - project: other:project-maya
    status: default
    date: 2026-12-10
    result: "Promotion off under tensor-parallel-3 on the corrected stream: 26,873 -> 21,667 ms per
      token (-5,206 ms, -19,4%), 3/3 rounds, fetches 7,23 -> 5,53, VRAM hit 97,68 -> 98,29%,
      logits byte-equal (30 positions x 154,880, top-1 0/30); the layer split pays +1,96 ms
      (+9,71%) for the same switch, so it is a TP-only default"
  - project: other:project-maya
    status: default
    date: 2026-12-08
    result: "Stream guard in the host fetch path (do not stream disk misses behind their reads when
      tensor parallel is on): the log line appears 0 times over 5,2-10,5 fetches per token, price
      +0,08 +- 0,07 ms per token (n=30, upper bound +0,23 ms), text identical - adopted for
      correctness, since the guard is what makes the TP3 arms bit-comparable"
  - project: other:project-maya
    status: rejected
    date: 2026-12-08
    result: "Background queue cap 48 -> 96: 28,807 -> 26,837 ms per token (-1,94 ms, -6,72%), 3/3,
      fetches 7,62 -> 5,14, plateau from 96 (cap 176 26,840, cap 352 26,811); KL max 9,015e-02 /
      mean 1,780e-02 against the 0.02 gate, and with the streamed fetch off the same pair is
      byte-identical (KL 0) - the arm re-planned, the stream decided the bits"
  - project: other:project-maya
    status: rejected
    date: 2026-12-07
    result: "Promotion off on the uncorrected stream: -7,31 ms (-25,1%), KL gate of 0.02 broken -
      the cause was the streamed fetch, not the placement; rebuilt with the guard it became the
      adopted TP3 default"
  - project: other:project-maya
    status: rejected
    date: 2026-12-08
    result: "Refill and demotion budget decoupled with a forced free slot (background queue 48 ->
      176): paired -1,86 ms (-6,4%), fetches -1 per token, but the swap ran 0 times in 9/9 runs
      (9.645-10.729 promotions) and the three arms differed in every logit dump"
  - project: other:project-maya
    status: rejected
    date: 2026-12-07
    result: "Evacuating and refilling the hot set by route frequency to get below 3 fetches per
      token: the arithmetic says the whole axis is 2,19 ms per token (2,99 MB slice), not 6,48, and
      a correct placement would need 0,10 fetches per token instead of 7,54 - never measured,
      because TP3 did not start on that tree (assert plus segfault)"
  - project: other:project-maya
    status: rejected
    date: 2026-12-08
    result: "Backward locality / LRU as the reason for the 7 fetches per token: only 2,15% of
      fetches hit a pair that was routed in the last 8 tokens, and pure per-layer LRU measured 45,9
      against 18,6 fetches per token for the ranked profile at the same 232 slots - the fetches are
      tier churn, not a placement mistake"
  - project: other:project-maya
    status: rejected
    date: 2026-12-08
    result: "Summation order as the KL source: an arm with 0 promotions, 0 drops, 0 evictions and 0
      disk reads measured KL 0,127 (max 0,68), more than an arm that moved the tiers massively
      (0,071 with 75 disk reads); the sum runs in plan/rank order and placement only changes the
      pointer, so a fix at the sum would have been ineffective"
  - project: other:project-maya
    status: rejected
    date: 2026-12-07
    result: "Replicated hyper-connection and router weights on member 0 only: the replication is
      2,14 ms of which 0 is wall time (the copies run in parallel), and member 0 costs 132 extra
      collectives, a net +0,86 to +7,8 ms"
  - project: other:project-maya
    status: rejected
    date: 2026-12-07
    result: "Three placement switches (promotion 64, fill 96, heat evict 1): promotion 64 is inert
      under tensor parallel because the swap hangs on lane_all = false (CPU experts per token
      0,000), and fill 96 only brings the first tokens forward - the plateau stays at 15, so the
      switch is a gate, not a rate"
lineage:
  origin: The slot plan, the expert profile format and the refill are the upstream engine's design.
    This project measured which placement changes the bit gate admits, found that the CPU/GPU owner
    of an expert - not the summation order - is the numeric decision, and traced the KL of the
    queue-cap arms to the streamed fetch path. The host-ring copy, the routing-frequency profile,
    the stream guard and the LRU/fetch analysis are this project's own experiments.
  credit:
    - Bman0815 (@Bman0815, Project Maya MI50 measurements)
    - DeepSeek V4.1 Flash (1017), entry drafting from measured data
  confidence: high
  source_urls:
    - https://github.com/mw00/project-maya
---

## What it does

A tiered MoE engine runs a **plan**: at load it decides, per (layer, expert), whether the expert sits
in a VRAM slot, in the host arena, or nowhere, and in which order the slots are filled. Two things in
that plan change the answer, and only one of them is usually noticed. The order in which experts are
**summed** does not change - the sum runs in plan/rank order and placement only changes the pointer.
The **owner** does: an expert computed by the CPU lane rounds differently from the same expert computed
on the card, so every arm that moves an expert between the two paths changes the last bits.

The measurements below separate the two. An arm with **zero tier movement** (0 promotions, 0 drops, 0
evictions, 0 disk reads) measured **KL 0,127**, more than an arm that moved the tiers massively
(**0,071** with 75 disk reads) - so movement during the run is not what breaks the gate, the plan's
ownership assignment is. And the arms that did change the plan during the run (the queue caps) turned
out to be byte-identical once the **streamed fetch** was switched off, because that path was copying
the previous slot's bytes.

The levers that survive are the ones that do not re-plan: moving a host-ring store behind
`s_cpu != 0` (**32,505 -> 32,204 ms, -0,931%**, text-identical), building the profile from measured
routes (**-0,64%**, hit 98,04 -> 98,37%), and turning the refill off under tensor-parallel-3
(**26,873 -> 21,667 ms, -19,4%**, bit-exact). The levers that re-plan during the run lost: queue cap
-6,72% at KL 9,015e-02, decoupled swap budget -6,4% with 0 demotions in 9/9, LRU 45,9 against 18,6
fetches per token.

## How it works

### The plan

The profile is a ranked list of all (layer, expert) pairs (`STRP`, 46 blocks x 288 experts). It decides
two things: the **number of slots per layer** - each pair weighs `1/(1+global rank)`, and the next slot
goes to the layer with the next-hot expert above a floor - and the **warm order per layer**, i.e. which
experts land in VRAM and which in the RAM tier at load. The shipped base profile lists all 13.248 pairs
in its own order and ranks layers 0-2 and the NextN block 45 last, because no routes existed for them.

A profile built from this engine's own routing counts overlaps the base profile in **3 of the top 100
pairs** (224 of the top 1000) with a per-layer rank correlation of 0,33-0,49 - so the shipped order is
nearly unrelated to this workload. Rebuilding it moved the VRAM hit from 98,04 to 98,37%, the CPU lane
by -17% and decode by -0,64% in 3/3 rounds, with no change in load time. Nothing arithmetically changed:
the same experts are computed by the same device, only in a better order.

### Removing host work without touching the plan

The router kernel copied 16 KiB of activations into the host ring on **every** route - 42 times per
token - before the selection was known, i.e. also for the routes that would send nothing to the CPU.
Moving the copy to the plan exit behind `s_cpu != 0` keeps the bytes, the values and the order
identical and only stops the stores that had no consumer:

```
base    32,505 ms/token   6 starts, 1 discard + 1 measurement each
patched 32,204 ms/token   -0,302 ms (-0,931%), 6/6 rounds negative
production               -2,98% (8 of 10 pairs), one text hash in 12/12
ISA                      10,180 -> 10,103 instructions, VGPR 49, no spill
```

The instruction count barely moves (77 fewer) because the copy loop is **relocated**, not deleted. The
gain comes from the stores that are no longer executed on the write-back path to host-mapped memory -
which is why the arm is bit-exact: nothing about the arithmetic changed, only which routes write.

### Turning the refill off (and why the layer split disagrees)

Under tensor-parallel-3 every card holds all 45 layers, so the refill has an order of magnitude more to
do (7,23 fetches per token against 0,09). Setting the promotion budget to 0 when tensor parallel is on
gave **26,873 -> 21,667 ms (-19,4%)** with byte-equal logits, 3/3 rounds. The layer split, measured as
a control with the same binary, went **20,1855 -> 22,1455 ms (+1,96 ms, +9,71%, 3/3)** and moved
CPU-lane time from 2,92 to 4,26 ms per token - there the promotion is what keeps the next stage's
working set ahead of the CPU answer.

The first attempt at this arm (-25,1%) failed the KL gate at 0,02. It was not the promotion: on the
uncorrected stream, the queue-cap arm and its neighbour differed by KL 9,015e-02, and with the streamed
fetch off they were **byte-identical (KL 0)**. The stream path posts the sequence before the read jobs
and lets each job set its ready bit when *its* chunk lands; under tensor parallel the reads collapse
onto one job, every no-op job still sets its bit, and the device copies the previous slot's bytes - a
different expert, possibly a different quant type.

### The stream guard

The fix is one line in the host fetch path: stream only when tensor parallel is off and the stream flag
is set. It is a **correctness** change with a measured price of **+0,08 +- 0,07 ms per token (n=30)**,
upper bound +0,23 ms, and it is verified by a feature rather than a time: the log line `disk misses
stream to the GPU behind their reads` appears **0 times** over 5,2-10,5 fetches per token under TP3,
while the same binary on the layer split still prints it. Without this line, no TP3 placement arm can
be scored at all.

### Why LRU and route-frequency evacuation are not the answer

The intuitive story for the 7,54 fetches per token was backward locality: if the same pair is routed
again within a few tokens, an LRU could keep it. Measured, only **2,15%** of fetches hit a pair that was
routed in the last 8 tokens, and pure per-layer LRU needed **45,9** fetches per token against **18,6**
for the ranked profile at the same 232 slots - 2,2x worse. The fetches are tier churn, not a placement
mistake.

The arithmetic of the "evacuate and refill" axis was measured before it could be run: a 2,99 MB slice
over the whole axis is **2,19 ms per token, not 6,48**, and a correct placement would need **0,10
fetches per token instead of 7,54**. The axis never produced a token number because TP3 did not start
on that tree (assert plus segfault).

### The KL that had no movement

The most useful negative result on this axis is the arm that changed the plan's ownership at load and
then moved nothing: **KL 0,127 (max 0,68)** with 0 promotions, 0 drops, 0 evictions and 0 disk reads,
against **0,071** for an arm with 75 disk reads and heavy tier movement. That refutes the summation-order
hypothesis directly - the sum runs in plan/rank order, the placement only changes the pointer, so any
change to the sum would have been ineffective. What is left is the identity of the CPU and GPU copies of
an expert: the same weights, two rounding paths.

### Placement of replicated parts, and switches that are gates

Two smaller results close the axis. Replicating the hyper-connection and router weights onto member 0
only costs **2,14 ms of replication, of which 0 is wall time** (the copies run in parallel) and then
**132 extra collectives**, a net +0,86 to +7,8 ms - the replication is free, the collectives are not.
And of the three placement switches tried together, promotion 64 is **inert** under tensor parallel (the
swap hangs on `lane_all = false`, CPU experts per token 0,000) and fill 96 only brings the first tokens
forward, with the plateau staying at 15. A switch that gates a path is not a rate.

## Why it fits the hardware and the model

Without peer-to-peer, a placement decision in this engine is also a decision about *which arithmetic
unit* computes an expert: the card, or the host's AVX2/AVX512 lane. Those two paths do not round
identically, so a placement change is a numeric change even when the routing, the weights and the order
are untouched. That is the property the KL gate catches, and it is why the gate is the right instrument
on this axis - provided the stream path is fixed first, because a stale-slot copy produces a much larger
deviation than the rounding difference and masks it.

The model side explains the asymmetry between the layouts. A layer split keeps a small working set per
stage and needs the refill to keep it ahead of the CPU lane (+1,96 ms when it is switched off); TP3
holds all 45 layers per card and pays 7,23 fetches per token for a working set that the refill cannot
meaningfully improve, so switching it off is worth 19,4%. The same switch has opposite signs because the
layout, not the switch, decides what the refill is for.

## Results

| project | variant | conditions | result |
|---|---|---|---|
| maya | host-ring copy behind `s_cpu != 0` | 3x MI50, 6 starts/arm, 200 tokens, T=0 | 32,505 -> 32,204 ms (-0,931%), 6/6 negative, production -2,98%, text identical 12/12 |
| maya | routing-frequency profile | AR, 24 starts, 3 rounds | -0,64% (3/3), VRAM hit 98,04 -> 98,37%, CPU lane -17% |
| maya | promotion 0 under TP3 | 3 paired rounds | 26,873 -> 21,667 ms (-19,4%), logits byte-equal, 7,23 -> 5,53 fetches |
| maya | promotion 0, layer split | control, 3/3 | 20,1855 -> 22,1455 ms (+1,96 ms, +9,71%), CPU lane 2,92 -> 4,26 ms |
| maya | stream guard | n=30, 2 windows | price +0,08 +- 0,07 ms/token; log line 0x over 5,2-10,5 fetches |
| maya | queue cap 48 -> 96 | TP3, 4 arms x 3 starts | 28,807 -> 26,837 ms (-6,72%), KL max 9,015e-02; KL 0 with stream off |
| maya | decoupled swap budget | 3 arms x 3 starts | -1,86 ms (-6,4%), 0 demotions in 9/9, all three logit dumps differed |
| maya | evacuate/refill by route frequency | arithmetic on 2,99 MB slice | 2,19 ms/token, 0,10 fetches/token - axis blocked, no token number |
| maya | LRU vs ranked profile | 232 slots, simulation | 45,9 vs 18,6 fetches/token; 2,15% of fetches have backward locality |
| maya | KL without tier movement | 0 promotions, 0 drops, 0 evictions, 0 reads | KL 0,127 (max 0,68) against 0,071 with 75 disk reads |
| maya | HC/router on member 0 | TP3, 90 launches/token | replication 2,14 ms, 0 wall time; +132 collectives, +0,86 to +7,8 ms |
| maya | promotion 64 / fill 96 / heat evict | TP3, 100-token run | promotion 64 inert (cpu/tok 0,000); fill 96 plateau stays 15 |

## Tradeoffs and pitfalls

- **The bit gate is measuring the owner, not the order.** KL 0,127 with zero tier movement against
  0,071 with heavy movement. If an arm keeps every expert on the same device, it can be bit-exact even
  if it reorders the plan; if it moves one expert between GPU and CPU, it cannot.
- **Fix the stream path before scoring a placement arm.** The queue-cap pair is KL 9,015e-02 on the
  streamed path and byte-identical with the stream off. A stale-slot copy is a bigger error than the
  rounding difference and hides it.
- **A switch can have opposite signs per layout.** Promotion off is -19,4% under TP3 and +9,71% under
  the layer split, in the same binary. Never promote a layout-dependent switch to a global default.
- **A free-looking replication is not free.** 2,14 ms of copies ran in 0 wall time and still cost
  +0,86 to +7,8 ms, because member 0 then became the rendezvous point for 132 more collectives.
- **LRU is not a fix for churn.** 2,15% backward locality and 45,9 against 18,6 fetches per token at
  the same slot count: the fetches come from the tier's size, not from the ranking policy.
- **An arm that cannot start is not a result.** The evacuate/refill axis has arithmetic (2,19 ms per
  token, 0,10 fetches per token) but no measurement, because TP3 refused to start. Report it as
  blocked, not as a gain or a loss.
- **Switches that gate a path are not rates.** Promotion 64 is inert under tensor parallel because the
  swap hangs on `lane_all = false`; raising it changes nothing, and the log says so with 0,000 CPU
  experts per token.
- **Small host work is still worth removing.** -0,302 ms for a relocated 16 KiB copy is 0,9% of the
  token, it is bit-exact, and it does not depend on any layout - which is why it is the safest lever
  in this family.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [mw00/project-maya](<https://github.com/mw00/project-maya>)

## Related techniques

- [Tiered MoE expert placement across VRAM, host RAM and NVMe](<../offload-memory/tiered-expert-placement-vram-ram-nvme.md>)
- [Online-learned expert tiering with persisted placement](<./online-learned-expert-tiering.md>)
- [Adaptive GPU expert cache over a RAM copy of all experts](<./adaptive-gpu-expert-cache.md>)
- [Tensor-parallel expert split across three GPUs without peer-to-peer (TP3, width-split experts)](<../multi-gpu/tensor-parallel-expert-split-without-p2p.md>)
- [RAM-tier fetch cost on gfx906 (host-computed misses, per-token round trips, RAM-disk pack)](<../offload-memory/ram-tier-fetch-cost-gfx906.md>)
- [Host-lane queue discipline on gfx906 (refill cap, poll floor, slot pool)](<../offload-memory/host-lane-queue-discipline-gfx906.md>)
- [Expert deferral: low-ranked CPU experts added one layer late](<./expert-deferral-one-layer-late.md>)
- [Miss-burst adaptive expert swap budget](<./miss-burst-adaptive-swap-budget.md>)
- [Trajectory gate (compare only A/B arms that produced the same answer text)](<../methodology/trajectory-gate-bit-exact-ab-comparison.md>)
- [Deterministic fixed-order reductions instead of float atomics](<../numerics/deterministic-fixed-order-reductions.md>)

<!-- END GENERATED REFERENCES -->
