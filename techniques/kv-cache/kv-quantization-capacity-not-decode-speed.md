---
id: kv-quantization-capacity-not-decode-speed
name: KV cache quantization is a capacity lever, not a decode lever (Q8_0 costs 21.2% decode)
category: kv-cache
secondary_categories:
  - offload-memory
  - numerics
summary: Shrinking the KV cache by quantizing it buys context length and prefill, not decode speed;
  on 2x AMD Instinct MI50 a Q8_0 KV cache raised prefill by 5-11% and cost 21.2% of decode, so f16
  stayed the cache and the int8 form was only queued for contexts beyond 262k, where it halves the
  cache (512k - 12.88 -> 6.44 GB). A KV prefetch over host memory was void before it was built -
  at 32k the whole cache is 0.81 GB and already resident in VRAM - and a Q8 activation quant for
  the hyper-connection path was never built because the same external comparison found f16 KV
  fastest on decode.
hardware:
  - 2x AMD Instinct MI50 (gfx906, wave64, 32 GB VRAM), no peer-to-peer
  - host with 256 GB RAM, RAM disk for the active model pack
hardware_features:
  - gfx906 without matrix cores and without native FP8
  - layer split with 100% residency, 32k context, 125 W cap
model_features:
  - Qwen3.8-Flash-Next MoE, top-10 routing
  - hyper-connection residual streams
  - greedy decode, one request at batch 1
models:
  - Qwen3.8-Flash-Next (IQ3_S tier)
bottleneck: memory bandwidth
related:
  - int8-per-token-head-kv-cache
  - fp8-e4m3-kv-cache
  - slots-vs-context-capacity-trade
  - hicache-host-kv-pool-sizing
  - multi-token-step-kv-window-ring-sizing
  - cpu-kv-offload-tier-geometry-and-token-sizing
projects:
  - project: other:project-maya
    status: rejected
    date: unknown
    result: "Q8_0 KV cache against f16 on the two-card layer split: prefill +5..11%, decode -21.2%.
      The cache got smaller and prefill got faster, and the token got a fifth slower - discarded,
      f16 stays"
  - project: other:project-maya
    status: experimental
    date: unknown
    result: "int8 KV (`--kv int8`) for long contexts instead of a larger host tier: at 512k the cache
      is 12.88 -> 6.44 GB. Not scheduled - the box needs it only beyond 262k tokens, and the decode
      price of the format was not measured separately"
  - project: other:project-maya
    status: rejected
    date: unknown
    result: "KV prefetch that would overlap KV uploads from host RAM: void, because it needs the cache
      in system RAM and at 32k the whole cache is 0.81 GB, already in VRAM - nothing to overlap"
  - project: other:project-maya
    status: experimental
    date: unknown
    result: "Q8 decode quantization of the hyper-connection activations (a claimed +15%): never built
      or checked - the planned quality harness was not run, and the caution came from the same
      external comparison, where KV quantization was a decode brake and f16 the fastest form"
lineage:
  origin: The KV-format question came from the engine's own long-context sizing (how much context
    fits in 32 GB per card) and from an external comparison of KV dtypes that the project re-checked
    on its own box. The hyper-connection Q8 idea and the host-side KV prefetch are the project's own
    queue entries; both were closed before a build.
  credit:
    - "@Bman0815 (Project Maya MI50 measurements)"
    - DeepSeek V4.1 Flash (1017), entry drafting from measured data
  confidence: medium
  source_urls:
    - https://github.com/mw00/project-maya
---

## What it does

The KV cache is the part of a serving engine that grows with context, so the first instinct on a card with 32 GB is
to quantize it: half the bytes should mean twice the context, or the same context in half the memory. On 2x MI50
that trade was measured and it went the wrong way for decode - a **Q8_0 KV cache raised prefill by 5-11% and cost
21.2% of decode**. The cache is smaller and prefill is faster; the token is a fifth slower.

The entry records three levers that were tried on that axis and one that was never built, because together they say
what the KV cache is and is not good for on this box: it is a **capacity** knob (the int8 form halves 512k from
**12.88 to 6.44 GB**, which is what makes a context longer than 262k fit at all), not a **speed** knob.

## How it works

### Q8_0 KV cache (measured, lost)

The cache was switched from f16 to Q8_0 on the production layer split and measured end to end: prefill **+5..11%**,
decode **-21.2%**. Both numbers are plausible at once. Prefill touches each cached element once per prompt token and
the smaller footprint helps it; decode re-reads the cache on every step and pays the conversion per element on the
critical path, at batch 1 where there is nothing else to hide it behind.

The split between conversion cost and kernel shape was not isolated, so the entry claims the measured end-to-end
result and not a cause. What it does establish is that the decode number is far outside the noise of the box (where
the A/A floor for a paired comparison is 0.18 ms per token), so a Q8_0 cache is not a candidate for this engine at
32k.

### int8 KV as a capacity lever (queued, not scheduled)

The form that stayed on the list is plain int8 KV via `--kv int8`, and only for very long contexts. At 512k the
cache measures **12.88 GB in f16 and 6.44 GB in int8** - half, exactly as the format promises. The project's rule is
that the box needs it only beyond **262k** tokens, so it is a capacity fallback, not a default: below that, f16 fits
and is faster. Its decode price was not measured separately, which is why it is queued rather than adopted.

### KV prefetch over host memory (void)

The idea was to overlap KV uploads with compute by keeping the cache in system RAM and streaming it. It never became
a measurement: at 32k the entire cache is **0.81 GB** and already sits in VRAM, so there is no upload to overlap. The
lever is void on this configuration rather than rejected on its numbers - a distinction worth keeping, because on a
box with a larger context or more sessions the same idea would have something to do.

### Hyper-connection Q8 activations (never built)

A Q8 decode quant of the hyper-connection activations was queued with a claimed **+15%**, was never implemented and
never checked against a quality harness. The caution that kept it off the queue came from the same external
comparison that produced the Q8_0 KV result: there, KV quantization was measured as a decode **brake**, with f16 the
fastest form. That is a prior, not a measurement of the HC path, and the entry labels it as such.

## Why it fits the hardware and the model

gfx906 has no matrix cores and no native FP8, so every quantized read is dequantized by ordinary vector instructions
on the way into the dot product. A decode step at batch 1 is bound by the bytes it streams and by the latency of the
dependent steps between them; adding a conversion per cached element adds work to exactly the path that has no slack.
Prefill has thousands of rows per weight and per cache line, so the same conversion is amortized and the smaller
footprint wins.

The model matters too: this is a 32k-context deployment on 32 GB cards with 100% residency, so the cache is small
relative to VRAM and capacity is not the binding constraint. A deployment at 256k or with many sessions would be
solving the other problem, and there the int8 form is the right lever even at a decode cost.

## Results

| project | variant | conditions | result |
|---|---|---|---|
| maya | Q8_0 KV cache | 2x MI50, layer split, Qwen3.8-Flash-Next IQ3_S, 32k, 125 W | prefill +5..11%, decode -21.2%; discarded |
| maya | `--kv int8`, 512k context | same box, long-context sizing | cache 12.88 -> 6.44 GB; queued for >262k only |
| maya | KV prefetch from host RAM | 32k context | void: 0.81 GB of cache already in VRAM |
| maya | HC activation Q8 (claimed +15%) | not built | never measured; prior from the same external KV comparison, f16 fastest on decode |

## Tradeoffs and pitfalls

- **A smaller cache is not a faster token.** Q8_0 bought 5-11% of prefill and paid 21.2% of decode. Measure both
  phases before choosing a KV dtype; on this box they point in opposite directions.
- **Check whether the cache is the constraint at all.** At 32k the cache is 0.81 GB of 32 GB per card. Optimizing it
  is optimizing something that is not binding; the same effort on the expert path was worth more.
- **"Void" and "rejected" are different verdicts.** The KV prefetch was never measured because there was nothing to
  prefetch. Recording it as a rejection with a number would have been a fabricated result.
- **An external comparison is a prior.** The f16-is-fastest claim came from outside the project. It was strong
  enough to keep an unbuilt idea off the queue, and it is not a measurement of the hyper-connection path.
- **Capacity has a threshold.** int8 KV is worth its decode price only past the context where f16 stops fitting -
  262k here. Adopting it earlier pays the decode cost for capacity nobody uses.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [mw00/project-maya](<https://github.com/mw00/project-maya>)

## Related techniques

- [INT8 KV cache with one scale per (position, head), chosen over NVFP4 by teacher KL](<./int8-per-token-head-kv-cache.md>)
- [FP8 E4M3 KV cache with per-head, per-tensor or block scaling](<./fp8-e4m3-kv-cache.md>)
- [Slots x context share spare GPU memory, validated by long-context retrieval](<./slots-vs-context-capacity-trade.md>)
- [Sizing the hierarchical host KV pool to host RAM](<./hicache-host-kv-pool-sizing.md>)
- [Window ring with spare rows and whole-group compressor state for multi-token steps](<./multi-token-step-kv-window-ring-sizing.md>)
- [CPU KV offload tier - uniform block geometry, sizing in tokens, and the gauges that lie (vLLM OffloadingConnector)](<./cpu-kv-offload-tier-geometry-and-token-sizing.md>)

<!-- END GENERATED REFERENCES -->
