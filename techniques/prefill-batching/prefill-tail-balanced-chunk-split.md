---
id: prefill-tail-balanced-chunk-split
name: Tail-balanced prefill chunk plan (equal chunks, runt rule, knee clause)
category: prefill-batching
secondary_categories:
  - numerics
  - moe
summary: Plan equal prefill chunks instead of max-size chunks plus a remainder - k = ceil(n/C),
  then C' = align_up(ceil(n/k), 256) - and keep a remainder below 1,024 tokens as a fixed tail. With
  every expert resident the per-token rate is flat from 4,096 to 5,632 tokens (0.903 vs 0.898 ms) and
  only a small tail costs (1,807 tokens = 1.138 ms, 794 tokens about 1.6 ms), so the plan took the
  chat class from 733.78 to 752.18 t/s (+2.51%, 4/4 rounds, final re-measure 733.75 -> 751.35 t/s =
  +2.40%) while the naked even split without the runt rule lost 1.50% (953.25 vs 967.78 t/s) and a
  chunk-size sweep's 2048-token peak did not survive at 32k (856.4 t/s against a 960.7 t/s plateau).
hardware:
  - 2x AMD Instinct MI50 (gfx906, wave64, 32 GB VRAM), layer-split across the two cards, no peer-to-peer
  - 12,288 resident expert slots per card, 125 W board cap, 32K context
hardware_features:
  - no peer-to-peer, so the stage handoff goes through host memory
  - 4 MB L2 per die, the whole expert set resident in 12,288 slots per card
  - host-staged copy lane whose rate is a function of the row count of a chunk
model_features:
  - MoE top-8 with every routed expert resident, so a chunk pays no expert streaming
  - two-stage layer pipeline in which the end-to-end time is the stage-0 wall plus the last stage-1 chunk
  - prefill divided into fixed-size chunks with a per-chunk floor on the row count
models:
  - Qwen3.8-Flash-Next (IQ3_S tier)
bottleneck: host RAM
related:
  - large-prefill-chunk-size
  - prefill-cadence-vs-decode-latency
  - batch-invariant-gemm-numerics
  - prefill-expert-streaming-staging-buffers
  - layer-major-whole-prompt-moe-prefill
  - trajectory-gate-bit-exact-ab-comparison
projects:
  - project: other:project-maya
    status: experimental
    date: 2026-11-24
    result: "Chunk-size sweep 1536 / 2048 / 3072 / 8192 / 16384 tokens on the prefill plateau:
      2048 is a sharp peak, +26% over the neighbouring sizes; 8192 and 16384 sit back at the baseline
      level; 2x MI50, layer-split, 100% resident, 32k, 125 W"
  - project: other:project-maya
    status: rejected
    date: 2026-11-24
    result: "Same chunk sizes at the 32k plateau (960.7 t/s, n=5): 2048 -> 856.4 t/s (-10.9%),
      8192 -> 929.5 t/s (-3.2% end-to-end although 1,195 t/s per stage, +8% per token, double fill),
      one-piece handoff 963.0 (noise), loan path 938.1 (-2.4%); decode 21.48-21.60 ms unchanged in all
      15 arms, all bit-exact, 12,288 slots"
  - project: other:project-maya
    status: rejected
    date: 2026-11-24
    result: "Even split alone (k = ceil(n/C), C' aligned to 256): 32,527 tokens -> k=6, C'=5,632,
      trace 5x5,632+4,367, 953.25 vs 967.78 t/s (-1.50%); the rate is flat between 4,096 and 5,632
      tokens (+0.7%) and the exposed drain grows by 400 ms against 120 ms of fixed cost saved; KL
      0.004127, top-1 3/3, 248,320 logits"
  - project: other:project-maya
    status: default
    date: 2026-11-24
    result: "Runt rule added (remainder below 1,024 tokens stays a fixed tail, body in 3,072-token
      chunks): chat class of 8,998 tokens 752.18 vs 733.78 t/s = +2.51%, 4/4 rounds, KL mean 0.001392
      with top-1 4/4 equal, 32,523 tokens bit-identical; plan 3,072+3,072+2,837 from 8,981 tokens with
      a 789-token fixed tail"
  - project: other:project-maya
    status: rejected
    date: 2026-11-24
    result: "The same planner without the knee clause even-split 4,584 tokens into 2,304+2,304 and cost
      KL 0.070077 with a different top-1; with the clause (no chunk below 3,072 tokens) the mean is
      0.0014, which is why the clause is in the code rather than in a note"
  - project: other:project-maya
    status: default
    date: 2026-11-24
    result: "Production with a 1,024-token runt threshold: 8,995 tokens -> 3,072+3,072+2,846 (before
      4,096+4,096+801), 32,531 -> 4,096x7+3,855 unchanged and bit-identical, chat 752 t/s against 734
      (+2.5%), 32k 962 t/s unchanged, decode 21.482 ms unchanged; a 2,048-token threshold gave 751.7 t/s
      and no gain, so 1,024 stays; final re-measure 733.75 -> 751.35 t/s (+2.40%, 4/4) and 32k 962.33 ->
      961.35 (-0.10%), decode 21.19 ms both sides"
  - project: other:project-maya
    status: rejected
    date: 2026-11-24
    result: "Ramp chunk (first 1,024 then 8,192): head 909.5 and tail 910.0 t/s against 968.3
      (-6.0/-6.1%); the CPU-GPU gap grows from 3.9 to 7.1 s because 1,505 lent slots, a 3.35 GiB RAM copy
      and 332 experts per chunk come from the SSD; KL 0.008876, max abs delta logit 1.74-3.14, top-1 3/3"
  - project: other:project-maya
    status: rejected
    date: 2026-11-24
    result: "Fixed 6,144-token chunk: 940.0 vs 967.2 t/s (-2.8%) with 0 lent slots, RSS 6.11 instead of
      9.73 GiB and 0.0 MB SSD reads per request, and 1,151 t/s per full chunk against 1,114 - but the
      tail of 1,807 tokens ran at 879 t/s; the layer-major buffer switch alone was a no-op at -3.6% and
      together with the same chunk it fell to 576.9 t/s (-40%) on 15,174 ms of waiting for the attention
      halves"
  - project: other:project-maya
    status: rejected
    date: 2026-11-24
    result: "6,144-token chunks plus a 1,024-token ramp on 32k: stage-0 wall +3,175 ms, drain -2,273 ms,
      net +902 ms (-2.65%); the 776-row chunk falls below the 1,024-row streaming minimum and pays a
      full expert pass - the third independent ramp loss"
lineage:
  origin: Found in this project's own chunk-plan series on a fully resident layer-split, after a
    chunk-size sweep produced a peak that did not reproduce at 32k. The planner follows from the
    measured per-token rate curve (cost depends on the row count, not on the chunk constant) and from
    the two-stage pipeline arithmetic in which the last chunk is counted twice. The knee clause exists
    because the first version of the planner changed the arithmetic on short prompts.
  credit:
    - Bman0815 (@Bman0815, Project Maya MI50 measurements)
    - DeepSeek V4.1 Flash (1017), entry drafting from measured data
  confidence: high
  source_urls:
    - https://github.com/mw00/project-maya
---

## What it does

Prefill on a two-card layer split is usually tuned with one number - the chunk size - and one rule,
bigger is better. On this rig the rule does not hold, because nothing is streamed: every routed expert
is resident in VRAM, so a chunk pays a fixed start-up plus a copy of its activation slice, and the time
per token becomes a function of **how many rows a chunk holds**, not of the chunk-size constant. A
sweep across 1536 / 2048 / 3072 / 8192 / 16384 tokens put a sharp peak at 2048 (+26% over the
neighbouring sizes) with 8192 and 16384 back at the baseline level; at 32k, on the later 960.7 t/s
plateau, the same 2048-token setting measured 856.4 t/s (-10.9%) while 8192 measured 929.5 (-3.2%).
The constant is therefore not portable between prompt classes.

What is portable is the **shape** of the plan: chunks of equal size, and a tail that never becomes a
runt. The technique is a planner - `k = ceil(n/C)`, `C' = align_up(ceil(n/k), 256)` - plus a runt rule
(a remainder below 1,024 tokens is kept as a fixed tail and the body is planned in 3,072-token chunks)
and a knee clause that refuses any split producing chunks below 3,072 tokens. It took the chat class from 733.78 to
752.18 t/s (+2.51%, 4/4 rounds), re-measured at 733.75 -> 751.35 t/s (+2.40%) in production, while
leaving 32k unchanged (962.33 -> 961.35 t/s, -0.10%, bit-identical plan).

The negative results are the interesting half. The naked even split - the same planner without the
runt rule - **lost** 1.50% (953.25 vs 967.78 t/s), because it shrinks the chunks and therefore grows
the one chunk the pipeline counts twice. A ramp chunk lost 6.0/6.1%, a fixed 6,144-token chunk lost
2.8% to its tail, and the first planner version without the knee clause changed the answer (KL
0.070077, different top-1).

## How it works

### The plan

```
k  = ceil(n / C)                       # fewest chunks that fit the maximum C
C' = align_up(ceil(n / k), 256)        # equal chunks, aligned to the row granularity
C' <= C                                # never above the maximum

if remainder < 1,024:                  # runt rule
    keep the remainder as a fixed tail
    plan the body in 3,072-token chunks

if C' < 3,072:                         # knee clause
    do not even-split, keep the max-size plan
```

Two concrete traces from production:

```
8,981 tokens, fixed tail 789 (< 1,024)  ->  3,072 + 3,072 + 2,837
8,995 tokens (before the change)        ->  4,096 + 4,096 + 801
8,995 tokens (after the change)         ->  3,072 + 3,072 + 2,846
32,531 tokens                           ->  4,096 x 7 + 3,855   (unchanged, bit-identical)
```

The 32k case is the sanity check: its fixed tail of 3,855 tokens is far above the 1,024 threshold, so
the planner leaves it alone and the answer stays bit-identical.

### Why a small tail costs and a slightly smaller chunk does not

Measured rate per token inside one arm:

| chunk rows | ms per token |
|---|---|
| 5,632 | 0.898 |
| 4,096 | 0.903 |
| 4,367 | 0.965 |
| 1,807 | 1.138 |
| 794 | about 1.6 |

Between 4,096 and 5,632 tokens the rate is flat (+0.7%), which is why shrinking a 6,144-token chunk to
5,632 costs almost nothing. Below roughly 1,024 tokens the curve bends: a 1,807-token tail ran at
879 t/s against 1,054 for the 3,855-token reference tail, and a 776-row chunk falls under the
1,024-row streaming minimum and pays a whole expert pass. That bend - not the chunk maximum - is the
lever.

### Why the even split alone lost

32,527 tokens planned as k=6 with C'=5,632, trace 5x5,632+4,367, measured 953.25 against 967.78 t/s
(-1.50%). With two stages the end-to-end time is the stage-0 wall plus the last stage-1 chunk, so the
drain is counted twice: shrinking the chunks moves 3,855 tokens of drain to 4,367 (+400 ms measured)
while saving 120 ms of fixed per-chunk cost. The plan was
arithmetically right and still slower, which is why the runt rule keeps the chunk count down instead
of equalizing at any price.

### Why the knee clause is not optional

The first planner version without it even-split 4,584 tokens into 2,304+2,304 and cost **KL 0.070077**
with a different top-1. With the clause the same fixture keeps its max-size plan, because an even split
of 4,584 tokens produces 2,304-token chunks - below the 3,072-token knee - and the mean KL over the arm
is 0.0014. KL tracks the chunk geometry, not just the model:

| prompt | chunk geometry | KL mean |
|---|---|---|
| 2,341 tokens | rule refuses (below the knee) | 0.000000 |
| 4,584 tokens | rule refuses (below the knee) | 0.000000 |
| 8,986 tokens | 3,072-token chunks | 0.005570 |
| 32,523 tokens | 4,096-token chunks, plan unchanged | 0.000000 |
| 4,584 tokens, no knee clause | 2,304-token even split | 0.070077 |

So a chunk-length change is a numerics change, and a planner that can produce a new chunk size needs
its own quality gate.

### What else was tried on the same knob

- **Ramp** (first chunk 1,024, then 8,192): 909.5 t/s head, 910.0 tail, against 968.3 (-6.0/-6.1%).
  The GPU did 1.1 s less work but lost 2.2 s of wall time, because the CPU-GPU gap grew from 3.9 to
  7.1 s (1,505 lent slots, a 3.35 GiB RAM copy, 332 experts per chunk from the SSD).
- **Fixed 6,144-token chunk**: 940.0 against 967.2 t/s (-2.8%) although each full chunk was faster than
  the reference (1,151 vs 1,114 t/s) - the 1,807-token tail at 879 t/s ate the gain.
- **Layer-major buffers**: -3.6% alone (the switch only lifts a vendor veto and the walk is decided
  elsewhere), -40% (576.9 t/s) with both flags, on 15,174 ms of "waiting for the attention halves".
- **6,144 + 1,024 ramp**: stage-0 wall +3,175 ms, drain -2,273 ms, net +902 ms (-2.65%).

## Why it fits the hardware and the model

Three ingredients make the plan matter. **All experts are resident** (12,288 slots per card, the
start-up fill is 2 x 12,288 slots x about 2.05 MB = 46.83 GiB), so a chunk does not stream weights and
its cost is dominated by its own row count and by the copy of its activation slice. **There is no
peer-to-peer link**, so every stage boundary is a host-staged handoff and the drain of the last stage
is fully exposed - the one term the plan can make bigger or smaller. **Prefill is GPU-bound**: the GPU
timeline of a 32k request is 29,636 ms against 29,548 ms of wall time with 0 ms of host staging, so
there is no host work to hide the drain behind. The same diagnosis killed the "50.3 GB per request"
alarm - the request itself reports 0.0 MB of expert reads and 0 major faults, and a cold run measured
962.3 against 960.7 t/s warm, so there is no file-tier share in prefill at all; the 50.3 GB was the
cumulative counter filling VRAM at start-up (about 22 s at 2,143 MB/s per card).

The model supplies the other half: with 12,288 resident slots every routed expert is in VRAM, so
routing cannot change what a chunk has to load. The only quantities a plan can move are rows per chunk
and how many times the last chunk is exposed.

## Results

Conditions unless stated otherwise: Qwen3.8-Flash-Next IQ3_S, 2x MI50 gfx906 wave64, layer-split,
100% resident, 32K context, 125 W cap, temperature 0.

| project | variant | conditions | result |
|---|---|---|---|
| maya | chunk-size sweep | 1536 / 2048 / 3072 / 8192 / 16384 | 2048 a sharp peak (+26% over the neighbours); 8192 and 16384 at baseline level |
| maya | 2048 / 8192 at 32k | 960.7 t/s plateau, 15 arms | 2048 -> 856.4 (-10.9%), 8192 -> 929.5 (-3.2%, 1,195 t/s per stage); all bit-exact |
| maya | one-piece handoff / loan path | same arms | 963.0 (noise) / 938.1 (-2.4%); decode 21.48-21.60 ms unchanged |
| maya | even split, no runt rule | 32,527 tokens, k=6, C'=5,632 | 953.25 vs 967.78 t/s (-1.50%), KL 0.004127, top-1 3/3 |
| maya | runt rule at 1,024 | chat class 8,998 tokens, 4 rounds | 752.18 vs 733.78 t/s (+2.51%), KL 0.001392, 32,523 bit-identical |
| maya | planner without the knee clause | 4,584 tokens | 2,304+2,304, KL 0.070077, top-1 different |
| maya | production, threshold 1,024 | 8,995 and 32,531 tokens | 3,072+3,072+2,846 (before 4,096+4,096+801); 32k plan unchanged; chat +2.5%, decode 21.482 ms |
| maya | threshold 2,048 instead | chat class 8,998 tokens | 751.7 t/s, no gain against 1,024 |
| maya | final re-measure | 4/4 rounds | 733.75 -> 751.35 t/s (+2.40%); 32k 962.33 -> 961.35 (-0.10%); decode 21.19 ms |
| maya | ramp 1,024 -> 8,192 | 32k | 909.5 / 910.0 vs 968.3 t/s (-6.0/-6.1%), KL 0.008876 |
| maya | fixed 6,144-token chunk | 32k | 940.0 vs 967.2 (-2.8%); tail 1,807 at 879 t/s |
| maya | 6,144 + 1,024 ramp | 32k | +3,175 ms stage-0, -2,273 ms drain, net +902 ms (-2.65%) |

## Tradeoffs and pitfalls

- **The chunk-size peak is prompt-class specific.** 2048 tokens was a sharp peak in the sweep and
  856.4 t/s (-10.9%) at 32k on the same rig. A chunk constant copied from a short-prompt sweep will
  cost a long-prompt workload.
- **Equalizing alone loses.** The even split was -1.50% with the arithmetic on its side, because the
  drain is counted twice. The gain came entirely from keeping the chunk count low and the tail above
  1,024 tokens.
- **A chunk-length change is a numerics change.** 2,304-token chunks cost KL 0.070077 where 3,072-token
  chunks cost 0.005570 and an unchanged 32k plan is bit-identical. Gate every geometry the planner can
  produce, not just the one in the test. The same fact explains why the lever is dead where the geometry
  does not move: a prompt that fits in one chunk has nothing to reorder, and a 32k plan whose tail is
  already above the threshold keeps its plan - both came out unchanged, with a bit-identical answer.
- **The runt threshold is 1,024, not 3,072.** The 3,072 figure came from a curve assembled out of
  different runs; in an A/B the rate between 4,096 and 5,632 tokens was flat (+0.7%). Calibrating the
  threshold to 2,048 gave no gain (751.7 t/s), so 1,024 stays.
- **Ramps add a second exposed item.** Three independent attempts (1,024 -> 8,192, 6,144 + 1,024 ramp,
  and the 8192 double fill) lost between 2.65% and 6.1%: E2E = stage-0 wall + last stage-1 chunk, and a
  ramp creates a second chunk that is counted twice.
- **A small chunk can fall under the streaming minimum.** A 776-row chunk pays a full expert pass;
  that is a floor on chunk size that no plan may cross, independent of the rate curve.
- **32k does not move** (962.33 -> 961.35 t/s, -0.10%) because its plan is already tail-safe. This is a
  chat-class lever; expecting a long-context gain from it is a measurement error, not a tuning
  opportunity.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [mw00/project-maya](<https://github.com/mw00/project-maya>)

## Related techniques

- [Larger prefill chunks to amortize per-chunk costs](<./large-prefill-chunk-size.md>)
- [Prefill chunk cadence as a decode-latency vs prefill-rate knob](<./prefill-cadence-vs-decode-latency.md>)
- [Batch-invariant GEMM numerics (fixed shapes, pinned algorithms)](<../numerics/batch-invariant-gemm-numerics.md>)
- [Prefill expert streaming from host RAM through rotating VRAM staging buffers](<./prefill-expert-streaming-staging-buffers.md>)
- [Layer-major whole-prompt MoE prefill](<./layer-major-whole-prompt-moe-prefill.md>)
- [Trajectory gate (compare only A/B arms that produced the same answer text)](<../methodology/trajectory-gate-bit-exact-ab-comparison.md>)

<!-- END GENERATED REFERENCES -->
