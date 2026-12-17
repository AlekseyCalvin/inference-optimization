---
id: prefill-dense-sub-batch-matches-chunk
name: One dense sub-batch per prefill chunk (halve the weight reads of the dequantized prompt projections)
category: prefill-batching
secondary_categories:
  - gemm-gemv
  - moe
  - numerics
summary: A prefill chunk of 2,048 tokens was being processed in two mixer sub-batches of 1,024, and
  the dense prompt projections dequantize their weights per sub-batch - so every chunk paid for the
  same dense weights twice. Raising the sub-batch to the chunk length took an 8,222-token prompt from
  29,183 to 27,178 ms (-6.87%, 280.7 -> 301.4 t/s) and a 21,751-token prompt from 68,988 to 66,867 ms
  (-3.07%, 315.3 -> 325.3 t/s), text-identical (sha 2d7d1e06b2fbecc0 both arms) and with decode
  unchanged (29,319/29,342 ms per token against a 29,458 anchor). It is a start-path variable, no
  engine bit changes. Two obvious follow-ups did not move - a deeper prestage ring (+0.03%, it takes
  its slots out of the same pool) and a 4,096 sub-batch (a no-op, the chunk planner does not lend one).
hardware:
  - 3x AMD Instinct MI50 (gfx906, wave64, 32 GB VRAM), layer-split 15/30, no peer-to-peer
  - 125 W board cap, DPM high, RAM-disk model pack, 3,326 VRAM expert slots plus a RAM tier
hardware_features:
  - host-staged copy lane between the three stages, 11.8 GB/s on the x16 links and 5.7 GB/s on the x8 link
  - 775 GB/s measured HBM read ceiling - the dense projections are bandwidth-bound at 2,048 rows
  - no tensor cores; the dense path runs as dequantize-to-f16 plus a library f16 GEMM
model_features:
  - MoE top-8 of 288 routed experts, 45 layers, expert width 2,048 (GLM-5.3-Flash)
  - dense attention and projection weights in a quantized format that is dequantized to f16 per call
  - prompt path separate from the decode path, chunked at 2,048 tokens with a 1,024-token plan unit
models:
  - GLM-5.3-Flash (IQ2_S tier)
bottleneck: bandwidth
related:
  - prefill-expert-streaming-staging-buffers
  - large-prefill-chunk-size
  - prefill-cadence-vs-decode-latency
  - grouped-nvfp4-w4a16-prefill-moe-gemm
  - tiered-expert-placement-vram-ram-nvme
  - roofline-bytes-per-token-decode-model
projects:
  - project: other:project-maya
    status: default
    date: 2026-12-11
    result: "Mixer sub-batch 1,024 -> 2,048 (one per 2,048-token chunk), start-path variable only:
      8,219 tokens 29,183/29,183/29,321 ms (280.7 t/s) -> 27,078/27,178 ms (301.4 t/s) = -6.87%;
      21,748 tokens 68,988/68,985/69,084 ms (315.3 t/s) -> 66,716/66,867/67,002 ms (325.3 t/s) =
      -3.07%; spread inside an arm 0.4% or less, sign negative at both lengths; 3x MI50 layer-split
      15/30, IQ2_S, DPM high"
  - project: other:project-maya
    status: default
    date: 2026-12-11
    result: "Parity of the same arm in one harness, 5,112-token prompt, T=0, 24 new tokens, one fresh
      process per arm with an empty prompt cache: prompt 20,422.1 ms (sha 2d7d1e06b2fbecc0) against
      19,369.8 ms (same sha) - text identical, -5.1% at 5,112 tokens, one measurement"
  - project: other:project-maya
    status: default
    date: 2026-12-11
    result: "Production start with the setting coming from the defaults file rather than an arm
      argument: 21,751 tokens 66,875/67,017 ms = 324.6 t/s (arm: 325.3), gate valid, 10,286 slots over
      three stages; decode unchanged on the AR path 29,319/29,342 ms per token against the 29,458
      anchor, text sha 73d149abcb5fdd49 in both processes"
  - project: other:project-maya
    status: rejected
    date: 2026-12-11
    result: "Deeper prestage ring on top of the same arm (32 slots, log 'prestage 163: 19 experts',
      lease 1,884 -> 2,046 MB, pool gives ~19 experts back): 8,224 tokens 27,104/27,171 ms, +0.03%
      against 27,178 ms for the sub-batch alone - no effect, because the ring pays its slots out of
      the pool it is supposed to feed"
  - project: other:project-maya
    status: rejected
    date: 2026-12-11
    result: "A 4,096-token sub-batch would be the next step on paper: it is a no-op, the chunk stays
      at 2,048 tokens (the pool does not lend a 4,096 chunk) and the sub-batch is capped by the chunk
      remainder - one run, no separate arm"
  - project: other:project-maya
    status: experimental
    date: 2026-12-11
    result: "Chunk phase decomposition from the engine's own stage line, 2,048-token chunk on the
      second card: wall 4,880 ms, mixer windows 2,684 ms, ring wait 1,628 ms, 207 copies = 220 ms DMA
      (2.44 GB at 11.8 GB/s), 306 experts staged and 33 resident; first card wall 4,544 ms, 29 copies
      at 5.7 GB/s, 0.16 GB over PCIe. An infinitely fast delivery would leave the chunk at the mixer
      window - an arithmetic upper bound of +80% on chunk efficiency, not a measurement"
lineage:
  origin: Found in this project's own prefill phase series on a three-card layer split. The entry
    keeps the mechanism (a sub-batch that is smaller than the chunk re-reads dequantized dense
    weights) and the two boundaries that were measured around it, so it is not re-attempted as a
    kernel campaign. The phase decomposition that motivated it is listed as the instrument that
    points at the dense f16 path next.
  credit:
    - Bman0815 (@Bman0815, Project Maya MI50 measurements)
    - DeepSeek V4.1 Flash (1017), entry drafting from measured data
  confidence: high
  source_urls:
    - https://github.com/mw00/project-maya
---

## What it does

The prefill planner on this engine cuts a prompt into 2,048-token chunks, but the *mixer* inside a
chunk runs on sub-batches of 1,024 tokens. The dense prompt projections (attention, gate/up, down)
dequantize their weights to f16 per sub-batch and read them once per sub-batch, so a 2,048-token chunk
paid for the same dense weights twice. Setting the mixer sub-batch equal to the chunk length made each
chunk dequantize and read those weights once:

```
8,219-token prompt    29,183 / 29,183 / 29,321 ms   (280.7 t/s)  ->  27,078 / 27,178 ms   (301.4 t/s)   -6.87%
21,748-token prompt   68,988 / 68,985 / 69,084 ms   (315.3 t/s)  ->  66,716 / 66,867 / 67,002 ms (325.3 t/s)  -3.07%
```

The change is a start-path variable, not an engine edit - the binary hash stayed the same. Text output
is identical (a 5,112-token prompt produced the same continuation sha `2d7d1e06b2fbecc0` in both arms,
each arm a fresh process with an empty prompt cache), and decode is untouched on the autoregressive
path (29,319/29,342 ms per token against the 29,458 anchor, same text sha).

What did **not** work, and is part of the result: a deeper prestage ring on top of the same arm
(+0.03%, the ring takes its slots out of the pool it feeds), and a 4,096-token sub-batch (a no-op - the
chunk planner never lends a 4,096 chunk, so the sub-batch is capped by the chunk remainder).

## How it works

### The two loops that multiply

```
glm_prefill.cu:5036   chunk loop          "glm prefill: CUDA%d chunk %d/%d, ... wall"
glm_prefill.cu:3140   sub-batch loop      for (t0 = 0; t0 < T; t0 += sub) { ... }
glm_prefill.cu:426    mixer_sub           the sub-batch length the mixer actually gets
```

The dense weight of a projection is dequantized inside the mixer for every sub-batch (`dequant_k_f16`
followed by a library f16 GEMM), so the bytes read per chunk scale with `ceil(chunk / sub)`. With
`sub = 1,024` and a 2,048-token chunk that is a factor of two on the largest compute atom of the chunk.
Setting `sub = chunk` removes the second pass without changing the arithmetic: the K reduction is the
same, the rows are the same, only the number of times the weight is dequantized changes - hence the
bit-identical text.

The variable lives in the start path (`PREFILL_SUB`, read from the environment, default now 2,048),
so the arm is a configuration A/B, not a code A/B: one fresh process per arm, an arm gate that checks
the environment and the engine log, and the answer of every request uncached.

### Where the chunk's time actually goes

Measured from the engine's own stage line, one 2,048-token chunk on the second card:

```
wall          4,880 ms
mixer        2,684 ms     attention + dense + the resident experts' MMQ
ring wait    1,628 ms     waiting for a staging slot (cards 1 and 2 only)
copies         220 ms     207 copies, 2.44 GB at 11.8 GB/s
lead           132-1,046 ms
```

Per layer 222-249 of 256 experts sit in the pool (28.18 GB of 31.98 GB), so the ~300 experts a chunk
cannot hold travel through a ring of 3 groups x 4 slots = 12 slots (103 MB). The copy lane is 8.7% of
the wall; the mixer window is 55-73%. That is why the lever here is a weight-read count on the dense
path and not a faster copy: an infinitely fast delivery would leave the chunk at its mixer window, an
arithmetic bound of +80% on chunk efficiency - an upper bound, not a measurement.

### Why the sub-batch costs pool capacity

The sub-batch of 2,048 needs an activation buffer for 2,048 rows, which shows up as a lease on the same
VRAM the experts live in: 1,169 -> 1,884 MB, and the pool gives back about 86 experts. The measured
decode arm shows that the loss does not reach decode at a 32K context, but it is a trade that has to be
checked at longer contexts, where the KV reservation already takes its share.

## Why it fits the hardware and the model

gfx906 has no matrix cores and no MMQ path for the dense prompt shapes in this build; the dense work is
dequantize-to-f16 plus a library f16 GEMM, and at 2,048 rows it is bytes-limited against the 775 GB/s
measured read ceiling. Every sub-batch boundary therefore costs real HBM traffic for weights that have
not changed - the classic case where a batching parameter set for occupancy quietly multiplies the
bytes-per-token budget. The model supplies the other half: its dense projections are quantized and
dequantized once per call, and the prompt path is chunked independently of the mixer, so the two
lengths can drift apart without anyone noticing in the config.

The same measurement closes the obvious alternative: the staging ring is not the wall (8.7% of the
chunk), and deepening it is neutral, because the slots it takes are exactly the slots the staging
would have used.

## Results

Conditions unless stated otherwise: GLM-5.3-Flash IQ2_S, 3x MI50 gfx906, layer-split 15/30, DPM high,
125 W cap, RAM-disk pack, one fresh process per arm, requests uncached, `max_tokens=1` for the prefill
arms, `predicted_ms / predicted_n` for the decode arms.

| project | variant | conditions | result |
|---|---|---|---|
| maya | sub-batch 1,024 (before) | 8,219 / 21,748 tokens | 29,183 / 68,988 ms = 280.7 / 315.3 t/s |
| maya | sub-batch 2,048 (after) | 8,222 / 21,751 tokens | 27,178 / 66,867 ms = 301.4 / 325.3 t/s; -6.87% / -3.07% |
| maya | text parity | 5,112 tokens, T=0, 24 tokens | 20,422.1 vs 19,369.8 ms, sha 2d7d1e06b2fbecc0 both arms; -5.1%, one measurement |
| maya | production start, setting from the defaults file | 21,751 tokens, two runs | 66,875 / 67,017 ms = 324.6 t/s; 10,286 slots, gate valid |
| maya | decode gate, AR path | 200 tokens, T=0, 4 discards | 29,319 / 29,342 ms per token against the 29,458 anchor; same text sha |
| maya | prestage ring on top (32 slots) | 8,224 tokens | 27,104 / 27,171 ms = +0.03%; lease 1,884 -> 2,046 MB |
| maya | 4,096-token sub-batch | 21,751 tokens | no-op: the chunk stays at 2,048 tokens, sub-batch capped by the remainder |
| maya | chunk phase decomposition | 2,048-token chunk, per layer | wall 4,880 ms: mixer 2,684 ms, ring wait 1,628 ms, copies 220 ms (2.44 GB at 11.8 GB/s) |

## Tradeoffs and pitfalls

- **The setting is invisible from the outside.** The sub-batch is a start-path variable with a default
  that suits a different chunk plan; a user who changes the chunk size and not the sub-batch silently
  pays a multiple on the dense weight reads. Put both in one file and name the dependency.
- **A bigger sub-batch is not free.** It is an activation lease on the expert pool: 1,169 -> 1,884 MB
  and about 86 experts given back. At 32K context decode did not notice, but at longer contexts the KV
  reservation competes for the same MB, and the pool is what feeds the ring.
- **A sub-batch larger than the chunk does nothing.** 4,096 was a no-op because the planner never
  lends a 4,096-token chunk; the mixer takes `min(sub, chunk remainder)`. Measure the chunk plan
  before designing the arm.
- **Deepening the prestage ring on top is neutral, and for a structural reason.** +0.03%, because the
  ring's slots come out of the pool it is meant to feed. The ring wait (1,628 ms, a third of the
  chunk) is real and open, but it is a slot-allocation problem, not a depth problem.
- **Text parity needs a fresh process per arm.** With a warm prompt cache the second arm can skip the
  prefill entirely and report a sub-millisecond "prefill rate"; the parity run above used an empty
  cache per arm and compared the continuation sha, not a timing.
- **Do not convert the phase split into a speed-up claim.** "Mixer 2,684 of 4,880 ms" is a measured
  decomposition of the wall; the +80% is what an infinitely fast delivery would leave, an arithmetic
  bound with a component that cannot be removed.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [mw00/project-maya](<https://github.com/mw00/project-maya>)

## Related techniques

- [Prefill expert streaming from host RAM through rotating VRAM staging buffers](<./prefill-expert-streaming-staging-buffers.md>)
- [Larger prefill chunks to amortize per-chunk costs](<./large-prefill-chunk-size.md>)
- [Prefill chunk cadence as a decode-latency vs prefill-rate knob](<./prefill-cadence-vs-decode-latency.md>)
- [Grouped NVFP4 W4A16 mixed-input GEMM for prefill MoE](<../moe/grouped-nvfp4-w4a16-prefill-moe-gemm.md>)
- [Tiered MoE expert placement across VRAM, host RAM and NVMe](<../offload-memory/tiered-expert-placement-vram-ram-nvme.md>)
- [Bytes-per-token roofline model of decode speed](<../methodology/roofline-bytes-per-token-decode-model.md>)

<!-- END GENERATED REFERENCES -->
