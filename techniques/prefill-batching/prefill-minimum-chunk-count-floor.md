---
id: prefill-minimum-chunk-count-floor
name: Minimum prefill chunk count (force more chunks, only in the 3,072-6,144 token band)
category: prefill-batching
secondary_categories:
  - moe
  - numerics
summary: Ask the prefill planner for a minimum number of chunks instead of a maximum chunk size -
  a floor of four chunks took a 3,098-token prompt from 15,304/15,371 to 14,588/14,582 ms
  (-4.68/-5.13%) and a 5,147-token prompt by 3.26/3.30%, with mean KL 3.3695e-03 and top-1 98.44%.
  The gain exists only between 3,072 and 6,144 tokens, where the floor exceeds the max-size plan
  (2,075 tokens was a no-op at +0.69/+0.06%, both arms 2x1088). Going finer inverts it - 4x576
  +8.2/+7.8%, 7x320 +29.8/+29.3% - because bytes per token rise from 1.90 to 7.66 MB/t when the
  chunk falls from 1,728 to 320 tokens, and a 443-token prompt cannot be split at all (one chunk of
  448 tokens in every arm) since the floor is 256 tokens per chunk.
hardware:
  - 3x AMD Instinct MI50 (gfx906, wave64, 32 GB VRAM), layer-split 15/30, no peer-to-peer
  - 128 GB host RAM, DPM high, 150 W cap, 32K context
hardware_features:
  - host-staged copy lane between the three stages (no peer-to-peer)
  - host-staged copy lane at 11.8 GB/s on the x16 links and 5.9 GB/s on the x8 link (91% of the line rate)
  - 10,286 expert slots resident in VRAM plus 2,544 in a RAM tier
model_features:
  - MoE top-8, 288 routed experts, 45 layers, expert width 2048 (GLM-5.3-Flash)
  - three-stage layer pipeline whose drain is one exposed chunk
  - chunk plan = max-size chunks, with a requested minimum number of chunks and a 256-token floor
models:
  - GLM-5.3-Flash (IQ2_S tier)
bottleneck: host RAM
related:
  - prefill-tail-balanced-chunk-split
  - large-prefill-chunk-size
  - pipeline-parallel-layer-split
  - tensor-parallel-expert-split-without-p2p
  - prefill-expert-streaming-staging-buffers
  - prefill-cadence-vs-decode-latency
projects:
  - project: other:project-maya
    status: default
    date: 2026-12-09
    result: "Minimum of four chunks, 1,024-token plan unit: 3,098 tokens 15,304/15,371 ->
      14,588/14,582 ms (-4.68/-5.13%, 2x1600 -> 3x1088); 4,126 tokens 18,033/18,078 (3x1408) ->
      17,630/17,640 ms (4x1088) = -2.24/-2.42%; 5,147 tokens 21,478/21,479 -> 20,777/20,771 ms
      (-3.26/-3.30%, 3x1728 -> 4x1344); 2,075 tokens 11,106/11,181 -> 11,183/11,188 (+0.69/+0.06%,
      both arms 2x1088, no-op); 3x MI50 layer-split 15/30, IQ2_S, drop_caches per start"
  - project: other:project-maya
    status: default
    date: 2026-12-09
    result: "Quality gate for the same arm: mean KL 3.3695e-03, median 8.7e-07, p95 1.8e-04, max
      2.1e-01, top-1 98.44% (63/64) over 64 positions - passed the 2e-02 limit with one argmax flip;
      the CLI time of the same probe 23,390 -> 22,610 ms (-3.34%)"
  - project: other:project-maya
    status: rejected
    date: 2026-12-09
    result: "Finer is better (8 chunks requested): 2,048 tokens 12,019/12,058 ms (+8.2/+7.8%, 4x576)
      and 14,421/14,462 ms (+29.8/+29.3%, 7x320); 4,096 tokens 17,627/17,652 ms (-2.3%, 4x1088) and
      19,949/20,005 ms (+10.6%, 8x576); copy lane 88-97% of the stage wall and bytes per token
      1.90 -> 7.66 MB/t when the chunk falls from 1,728 to 320 tokens"
  - project: other:project-maya
    status: rejected
    date: 2026-12-08
    result: "Short prompts: 443 tokens one chunk of 448 in all three arms (5,356/5,376, 5,376/5,383,
      5,393/5,401 ms) because the floor is 256 tokens per chunk; 1,024 tokens 3 chunks +0.10%
      (8,291/8,310 -> 8,299/8,318 ms) and 4 chunks +9.35% (9,066/9,086 ms); the copy lane is 1,584 ms
      = 98% of the stage wall (1.94 GB at 11.6 GB/s) against a layer lane of 73.5 ms = 4.5%, and the
      chunk model is 1.060 s per chunk plus 1.52 ms per token"
  - project: other:project-maya
    status: rejected
    date: 2026-11-29
    result: "Layer split 23/22 against 22/23 for prefill: 4,655 -> 4,758 ms per token (+2.20%),
      214.8 -> 210.2 t/s, all four brackets positive (+1.60 to +2.80%) on 8,192-token prompts, 3
      chunks x 2752; the split that wins decode costs prefill, and one process has one split"
  - project: other:project-maya
    status: rejected
    date: 2026-12-07
    result: "Reproducing a foreign 1,600 t/s prefill on three cards: 503.2 t/s (167.7 per card)
      against 320 per card on 5 MI50 plus 2 accelerator cards = 3.18x in total and 1.91x per card;
      71% of the time is the MoE block (2,064 of 3,188 ms) - hardware and card count, not an algorithm"
  - project: other:project-maya
    status: rejected
    date: 2026-12-08
    result: "Batched TP3 prefill against the layer split: the ceiling is +24% (the pipeline gap), the
      cited report is a correctness fix with 13 of 16 rows at or below 1 on 4xRTX4090, and the layer
      split already keeps all three cards 75-81% busy - structurally gone on this rig"
  - project: other:project-maya
    status: rejected
    date: 2026-12-07
    result: "Prefill MMQ threshold switch (select between MMQ and f16 GEMM): 0.0% with KL 1e-6,
      because the switch belongs to the generic prompt path while this model runs its own dequantizing
      prefill kernel - wrong address, not a wrong measurement"
lineage:
  origin: Found in this project's own chunk-count series on a three-card layer split. The entry keeps
    the shape of the finding rather than the switch - a floor on the chunk count only pays where the
    max-size plan would have made fewer chunks than the floor, and the same series measured what
    happens on both sides of that band. The 1,600 t/s and TP3 material is recorded as a boundary, so
    the floor is not re-attempted as a throughput campaign.
  credit:
    - Bman0815 (@Bman0815, Project Maya MI50 measurements)
    - DeepSeek V4.1 Flash (1017), entry drafting from measured data
  confidence: high
  source_urls:
    - https://github.com/mw00/project-maya
---

## What it does

A prefill planner normally takes a maximum chunk size and fills the prompt with as few chunks as
possible - `ceil(n / C)`. On a three-stage layer split that leaves a short prompt with two chunks and a
long prompt with three or four, and the last chunk is the one the pipeline exposes. The technique is a
**floor on the chunk count** instead of a ceiling on the chunk size: ask for at least four chunks, and
let the planner cap the request by the prompt's own capacity - one chunk per plan unit, never fewer
than one chunk.

Measured on 3x MI50 with GLM-5.3-Flash IQ2_S, the floor cut a 3,098-token prompt from 15,304/15,371 to
14,588/14,582 ms (**-4.68/-5.13%**, 2x1600 -> 3x1088) and a 5,147-token prompt by 3.26/3.30%
(3x1728 -> 4x1344), with mean KL 3.3695e-03 and top-1 98.44%. It did nothing at 2,075 tokens (+0.69/
+0.06%, both arms 2x1088) because the floor was already met, and it **inverted** when pushed further:
4x576 chunks cost +8.2/+7.8%, 7x320 chunks +29.8/+29.3%, and four chunks on a 1,024-token prompt cost
+9.35%. The band is therefore 3,072-6,144 tokens, and the reason is the copy lane - bytes per token
rise from 1.90 to 7.66 MB/t when the chunk falls from 1,728 to 320 tokens.

## How it works

### The floor and the band

The observed plan shapes, all measured:

| prompt tokens | before | after | rate |
|---|---|---|---|
| 443 | 1 chunk of 448 | 1 chunk of 448 | 5,356/5,376 ms (unchanged) |
| 1,024 | 1 chunk | 3 chunks (+0.10%) / 4 chunks (+9.35%) | 8,291/8,310 -> 8,299/8,318 / 9,066/9,086 ms |
| 2,075 | 2x1088 | 2x1088 | 11,106/11,181 -> 11,183/11,188 ms |
| 3,098 | 2x1600 | 3x1088 | 15,304/15,371 -> 14,588/14,582 ms |
| 4,126 | 3x1408 | 4x1088 | 18,033/18,078 -> 17,630/17,640 ms |
| 5,147 | 3x1728 | 4x1344 | 21,478/21,479 -> 20,777/20,771 ms |

Two rules reproduce every row. The requested count is capped by the prompt's own capacity - one chunk
per plan unit (256 or 1,024 tokens, depending on the arm), never fewer than one chunk - and the floor
only *pays* where it raises the max-size plan `ceil(n / 2048)` without pushing chunks below about 1,088
tokens. At 2,075 tokens a request for two chunks meets a plan of two, so the arm is a no-op; between
3,072 and 6,144 tokens the max-size plan makes two or three chunks and the floor makes three or four;
above 6,144 the plan makes four or more chunks on its own, and below 3,072 the floor either cannot act
(443 tokens, one chunk of 448) or splits into chunks so small that the copy cost dominates (4x320 on a
1,024-token prompt, +9.35%). The band is the interval where the two rules disagree and the chunks stay
large.

### Why the band has two ends

A chunk's copy lane is charged per chunk and its bytes are nearly independent of the chunk size: 2.4-3.9
GB per chunk across nine chunk sizes. That makes bytes per token a function of the chunk length, and the
curve is unforgiving at the short end:

```
1,728-token chunks   1.90 MB per token
  320-token chunks   7.66 MB per token
```

The copy lane is 88-97% of the stage wall at 11.8 GB/s (91% of the x16 line rate), so the per-token
copy cost follows the chunk length inversely - those two ends are 1.90 and 7.66 MB/t. That is why 7x320
chunks cost +29.8/+29.3% on a 2,048-token prompt while at 5,147 tokens the modest 3x1728 -> 4x1344
split still gained 3.26%. The optimum sits just above 1,088 tokens per chunk, not at the smallest chunk
that still pipelines.

### Why short prompts are structurally out

The floor is 256 tokens per chunk, so a 443-token prompt is one chunk in every arm - all three arms
read "1 chunk of 448 tokens" and measured 5,356/5,376, 5,376/5,383 and 5,393/5,401 ms. Two chunks would
need a floor of 221 tokens or less. At 1,024 tokens three chunks are possible and neutral (+0.10%),
four chunks cost +9.35%: the pipeline win is smaller than the staging cost per chunk, which the chunk
model explains - 1.060 s of staging per chunk plus 1.52 ms per token, i.e. 3 chunks 8.2 s against 1
chunk 8.15 s.

### What a prefill gain on this rig is not

The same series tested the obvious alternatives and closed them:

- **Layer split 22/23 instead of 23/22** (22/23 is the decode optimum, measured on the two-card
  split): 4,655 -> 4,758 ms per token (+2.20%), 214.8 -> 210.2 t/s, all four brackets positive (+1.60
  to +2.80%). Prefill wants the layers on the card that also holds the slots; decode wants the
  opposite, and one process has one split.
- **TP3 instead of the layer split**: the ceiling is +24% (the pipeline gap), the cited report is a
  correctness fix with 13 of 16 rows at or below 1 on 4xRTX4090, and the layer split already keeps all
  three cards 75-81% busy. TP3 redistributes the same work.
- **A foreign engine's 1,600 t/s**: 503.2 t/s on three cards is 167.7 per card against 320 per card on
  5 MI50 plus 2 accelerator cards - 3.18x in total, 1.91x per card. 71% of the time is the MoE block
  (2,064 of 3,188 ms), so this is card count, not a missing algorithm.
- **The MMQ threshold switch**: 0.0% with KL 1e-6, because it belongs to the generic prompt path while
  this model runs its own dequantizing prefill kernel.

## Why it fits the hardware and the model

With no peer-to-peer link every stage boundary is a host copy, and the copy lane is 88-97% of the stage
wall. A chunk's bytes are nearly constant (2.4-3.9 GB) no matter how many tokens it holds, so the only
way to lower the copy cost per token is to hold more tokens per chunk - which is what the max-size plan
already does, and what the floor deliberately trades away in exchange for a smaller exposed drain. The
trade is only positive in the narrow interval where the max-size plan would have made fewer than four
chunks and the resulting chunks stay above about 1,088 tokens.

The model supplies the other half: three stages, 45 layers, top-8 of 288 experts, so a chunk's expert
set is large and its copy is not compressible by routing; and the drain is exactly one chunk, so
splitting a prompt into more chunks shortens the exposed tail linearly until the per-chunk staging cost
takes over.

## Results

Conditions unless stated otherwise: GLM-5.3-Flash IQ2_S, 3x MI50 gfx906, layer-split 15/30, DPM high,
32K context, `drop_caches` per process start, 4 discarded plus 4-6 measured runs per arm, 2 rounds.

| project | variant | conditions | result |
|---|---|---|---|
| maya | floor of 4 chunks | 3,098 / 4,126 / 5,147 tokens | -4.68/-5.13%, -2.24/-2.42%, -3.26/-3.30% |
| maya | floor of 4 chunks | 2,075 tokens | +0.69/+0.06%, both arms 2x1088 - no-op |
| maya | quality gate | 64 positions, 3x1792 vs 4x1320 | mean KL 3.3695e-03, top-1 98.44% (63/64), max 2.1e-01 |
| maya | 8 chunks requested | 2,048 and 4,096 tokens | +8.2/+7.8% (4x576), +29.8/+29.3% (7x320); -2.3% (4x1088), +10.6% (8x576) |
| maya | copy cost per token | 9 chunk sizes | 1.90 -> 7.66 MB/t (1,728 -> 320 tokens); lane 88-97% of stage wall |
| maya | floor on short prompts | 443 / 1,024 tokens | one chunk of 448 tokens in all arms; 3 chunks +0.10%, 4 chunks +9.35% |
| maya | split 23/22 -> 22/23 | two-card split, 8,192-token prompts, 4 starts | 4,655 -> 4,758 ms/token (+2.20%), 214.8 -> 210.2 t/s; 22/23 is the decode optimum |
| maya | foreign 1,600 t/s | 3,766 tokens, 3 runs | 503.2 t/s = 167.7 per card vs 320 per card; 3.18x total, 1.91x per card |
| maya | TP3 prefill | 8k / 32k | ceiling +24%; 13 of 16 rows at or below 1 on 4xRTX4090; cards 75-81% busy already |
| maya | MMQ threshold switch | prefill A/B | 0.0%, KL 1e-6; the switch is not in this model's prefill path |

## Tradeoffs and pitfalls

- **The band is narrow and computable before the run.** The floor pays only where it raises
  `ceil(n / 2048)` while keeping the chunks above about 1,088 tokens - 3,072-6,144 tokens on this
  configuration. Measured outside that band it is either a no-op (+0.69/+0.06% at 2,075) or a loss
  (+9.35% at 1,024 tokens, 4 chunks).
- **Finer is not better.** The intuition "more chunks, more pipeline" fails on the per-chunk copy:
  7x320 chunks cost +29.8/+29.3% on a 2,048-token prompt. Bytes per token, not chunk count, is the
  quantity to watch - 1.90 -> 7.66 MB/t between 1,728 and 320 tokens.
- **A quality gate is mandatory, and it is close to the noise.** The arm passed with mean KL 3.3695e-03
  against a 2e-02 limit, but the maximum single-position KL was 2.1e-01 and one of 64 positions flipped
  its argmax. Per prompt class, not per model.
- **Short prompts cannot be helped by this lever.** 443 tokens is one chunk of 448 in every arm because
  the floor is 256 tokens per chunk; the pipeline gain there is smaller than the staging cost
  (1.060 s per chunk plus 1.52 ms per token).
- **Do not borrow a split change for prefill.** Moving one layer from card 1 to card 2 (23/22 ->
  22/23) costs prefill 2.20% while winning decode; one process has one split, so the choice needs the
  answer-length distribution of the target workload.
- **A foreign throughput number is not a target.** 1,600 t/s against 320 per card on a different card
  count is 1.91x per card, and 71% of the time sits in the MoE block - the gap is hardware, not a
  missing prefill trick.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [mw00/project-maya](<https://github.com/mw00/project-maya>)

## Related techniques

- [Tail-balanced prefill chunk plan (equal chunks, runt rule, knee clause)](<./prefill-tail-balanced-chunk-split.md>)
- [Larger prefill chunks to amortize per-chunk costs](<./large-prefill-chunk-size.md>)
- [Pipeline-parallel layer split across GPUs (PP2, contiguous layer blocks)](<../multi-gpu/pipeline-parallel-layer-split.md>)
- [Tensor-parallel expert split across three GPUs without peer-to-peer (TP3, width-split experts)](<../multi-gpu/tensor-parallel-expert-split-without-p2p.md>)
- [Prefill expert streaming from host RAM through rotating VRAM staging buffers](<./prefill-expert-streaming-staging-buffers.md>)
- [Prefill chunk cadence as a decode-latency vs prefill-rate knob](<./prefill-cadence-vs-decode-latency.md>)

<!-- END GENERATED REFERENCES -->
