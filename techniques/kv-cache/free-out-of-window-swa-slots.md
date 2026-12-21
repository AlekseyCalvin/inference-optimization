---
id: free-out-of-window-swa-slots
name: Free out-of-window sliding-window KV slots so cached prefixes keep matching
category: kv-cache
secondary_categories:
  - serving-system
summary: In SGLang's unified radix cache, release sliding-window (SWA) KV that has fallen out of the
  window for cached prompts (SGLANG_OPT_UNIFIED_CACHE_FREE_OUT_OF_WINDOW_SLOTS=1), so the SWA pool
  does not fill with dead window KV and multi-turn prefix matches keep hitting; the Muse Spark
  launch hook had forced it off.
hardware:
  - 8x H200 SXM (sm_90a)
  - AMD MI450 / gfx1250 TP8 (issue report)
  - 4x GB300
hardware_features: []
model_features:
  - sliding window 2048 on 46 of 62 layers
  - hybrid SWA + full attention
  - multi-turn agentic workload
models:
  - Muse Spark Open 816B-A42B NVFP4
  - Muse Spark MXFP4 + DFlash2 (issue report)
bottleneck: VRAM capacity
related:
  - swa-kv-pool-ratio-sizing
  - hicache-host-kv-pool-sizing
  - radix-tree-partial-prefix-eviction
  - protected-lru-prefix-cache-segment
  - stock-serving-bottleneck-profile
projects:
  - project: muse-serving
    status: rejected
    date: 2026-11-13
    result: "Dropped before testing: Dev C ruled it out on Nov 12 because the SWA pool peaked at 7% in
      the judged workload; research flagged it again Nov 13"
lineage:
  origin: "SGLang. The free-out-of-window behaviour has been SGLang's global default (True) since
    #34653; issue #50416 showed the Muse Spark hook's False default collapsing the prefix cache, and
    YaoleWu's PR #50432 removed that default."
  credit:
    - SGLang contributors
    - "nithinsubbiah (issue #50416)"
    - "YaoleWu (PR #50432)"
  confidence: high
  source_urls:
    - https://github.com/sgl-project/sglang/issues/50416
    - https://github.com/sgl-project/sglang/pull/48871
    - https://github.com/sgl-project/sglang/pull/48950
    - https://github.com/sgl-project/sglang/pull/50432
---

## What it does

In a hybrid model where most layers use sliding-window attention (Muse Spark: window 2,048 on 46 of 62 layers),
SGLang keeps two KV pools: a full-attention pool and an SWA pool. A cached prompt in the radix tree holds KV in
both. For a prefix to be reusable, the SWA pool must still hold live window KV at the point where the new request
branches off. If the engine keeps window KV for the entire length of every cached prompt, even the parts that are
far out of any future window, the SWA pool fills after a few long conversations. Then cached prefixes stop
matching: the full-attention KV is there but the SWA KV at the branch point has been evicted.

`SGLANG_OPT_UNIFIED_CACHE_FREE_OUT_OF_WINDOW_SLOTS=1` frees SWA slots that are out of the window for cached
prompts, so the pool only holds KV that a continuation could attend to.

## How it works

SGLang's global default for the switch has been `True` since PR #34653. The Muse Spark launch hook in SGLang v0.5.23
(`python/sglang/srt/arg_groups/muse_spark_hook.py`) put `SGLANG_OPT_UNIFIED_CACHE_FREE_OUT_OF_WINDOW_SLOTS=False`
in `MUSE_SPARK_ENV_DEFAULTS`. The callers that then skip the free are `unified_radix_cache.py:1213`,
`unified_radix_cache.py:1363` and `components/swa.py:1066`. Because the hook only sets variables that are unset,
exporting `SGLANG_OPT_UNIFIED_CACHE_FREE_OUT_OF_WINDOW_SLOTS=1` before launch overrides it with no code change.
PR [#50432](<https://github.com/sgl-project/sglang/pull/50432>) removes the entry from the hook and adds a test asserting the hook leaves the switch unset.

## Why it fits the hardware and the model

The fix matters when the SWA pool is the tight one: long multi-turn agent conversations, many concurrent
sessions, and a model with a large SWA fraction. When the SWA pool has plenty of room (as in Muse serving's judged
workload, where it peaked at 7%), freeing out-of-window slots changes nothing.

## Results

| Source | Conditions | Result |
|---|---|---|
| SGLang issue [#50416](<https://github.com/sgl-project/sglang/issues/50416>) | one MI450 node, gfx1250 TP8, Muse MXFP4 + DFlash2, AgentX 28 sessions, only this flag differs | cache hit 0.1% -> 96.9% |
| Muse serving | 8x H200, judged multi-turn workload | not run: Dev C ruled it out on Nov 12 (SWA pool peaks at 7%); research flagged it again on Nov 13, 9:23 PM; recorded as "Dropped before testing" |

## Tradeoffs and pitfalls

- Unconfirmed with `--enable-hierarchical-cache`: the SGLang cookbook's HiCache variant nulls the setting, while
  [#48950](<https://github.com/sgl-project/sglang/pull/48950>)'s GB300 run used `=1` together with HiCache `write_back` and scored gsm8k 97-99%.
- Check which pool is actually full before reaching for this. Muse serving's `--swa-full-tokens-ratio 0.25` (kept,
  +1.8% at 32 users) shrank the SWA pool on purpose because SWA usage stayed at or below 0.10.
- A vendor launch hook can silently override a global default. Diff the effective environment against upstream
  defaults when a model-specific hook is in play.

Related SGLang changes found in the same sweep: [#48950](https://github.com/sgl-project/sglang/pull/48950) adds `--hicache-swa-host-ratio` to size the HiCache host
SWA tier (+15.6% throughput at 512 clients on 4x GB300, little at 1-32 users); [#48871](https://github.com/sgl-project/sglang/pull/48871) skips allocating
Marlin-unused swizzled NVFP4 MoE block-scale copies (1.66 GB freed, +9.1% KV tokens on a 48-layer 128-expert
model).

<!-- BEGIN GENERATED REFERENCES -->

## References

- [\[Bug\] Muse Spark: the hook's `SGLANG_OPT_UNIFIED_CACHE_FREE_OUT_OF_WINDOW_SLOTS=False` default collapses the prefix cache when SWA memory is tight](<https://github.com/sgl-project/sglang/issues/50416>)
- [\[Fix\] modelopt_fp4: Skip swizzled NVFP4 MoE blockscales on Marlin paths](<https://github.com/sgl-project/sglang/pull/48871>)
- [\[Fix\] mem_cache: Hybrid SWA HiCache fixes and --hicache-swa-host-ratio](<https://github.com/sgl-project/sglang/pull/48950>)
- [\[Fix\] muse_spark: Respect the global window-free cache default](<https://github.com/sgl-project/sglang/pull/50432>)

## Related techniques

- [Shrink the sliding-window KV pool ratio in hybrid SWA/full-attention models](<./swa-kv-pool-ratio-sizing.md>)
- [Sizing the hierarchical host KV pool to host RAM](<./hicache-host-kv-pool-sizing.md>)
- [Partial tail eviction of long cached prefixes in the radix tree](<./radix-tree-partial-prefix-eviction.md>)
- [Protected LRU segment for prefix-cache retention](<./protected-lru-prefix-cache-segment.md>)
- [Code-traced and measured profile of stock SGLang serving to seed patch trials](<../methodology/stock-serving-bottleneck-profile.md>)

<!-- END GENERATED REFERENCES -->
