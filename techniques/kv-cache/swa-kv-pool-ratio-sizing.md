---
id: swa-kv-pool-ratio-sizing
name: Shrink the sliding-window KV pool ratio in hybrid SWA/full-attention models
category: kv-cache
secondary_categories:
  - serving-system
  - prefill-batching
summary: In SGLang's hybrid SWA allocator the sliding-window layers get their own KV pool sized as a
  ratio of full-layer tokens (fallback 0.8); on Muse Spark Open (46 sliding + 16 full layers)
  setting --swa-full-tokens-ratio 0.25 moved memory to full-attention KV so 32 of 32 users ran
  without queueing while even the smaller SWA pool stayed at no more than 10% use, priced +1.8% at
  32 users; going lower (0.20, 0.10) or raising --mem-fraction-static did not pay.
hardware:
  - 8x H200 SXM (sm_90a)
  - NVLink
  - TP8
hardware_features:
  - static GPU KV pools
  - host RAM tier (HiCache)
model_features:
  - hybrid sliding-window + full attention (46 SWA layers with window 2048 + 16 full layers)
  - DFlash2 drafter with sliding-window draft layers
models:
  - Muse Spark Open 816B-A42B NVFP4 + RadixArk DFlash2 drafter
bottleneck: VRAM capacity
related:
  - free-out-of-window-swa-slots
  - hicache-host-kv-pool-sizing
  - draft-kv-in-target-swa-slots
  - hybrid-kv-group-sizing-vllm
  - free-dead-weight-copies-to-grow-kv-pool
  - conservative-kv-admission-no-preemption
projects:
  - project: muse-serving
    status: default
    date: 2026-11-13
    result: "priced +1.8% at 32 users; run 18 at 32 users: 32 running / 0 queued in sampled lines (stock
      at most 27 running), SWA pool use <= 0.10, cache_hit 0.9187; the same flag raised host HiCache
      pools to 218 GB per rank (stock 190) and the official judge run timed out on host RAM"
  - project: muse-serving
    status: rejected
    date: 2026-11-13
    result: SWA 0.20 saved 0.20% at 32 users (below the 1% bar); 0.10 dropped before a run; mem-fraction
      0.87 raised 32-user wall 0.096%; HiCache off raised 32-user wall 0.42% to 122.42 s
lineage:
  origin: "The knob is SGLang's (--swa-full-tokens-ratio in the hybrid SWA pool configurator). Using a
    low value for Muse came from SemiAnalysis InferenceX recipes, which set 0.1 for Muse + DFlash2
    on H200 (#4296) and B200/GB200 (#4707, #4670). The 0.25 value and the measurements are the Muse
    serving team's."
  credit:
    - SemiAnalysis InferenceX
    - SGLang project
    - the project team Muse serving team (Claude/Codex dev sessions)
  confidence: high
  source_urls:
    - https://github.com/SemiAnalysisAI/InferenceX/pull/4296
    - https://github.com/SemiAnalysisAI/InferenceX/pull/4670
    - https://github.com/SemiAnalysisAI/InferenceX/pull/4707
    - https://github.com/sgl-project/sglang/issues/50416
    - https://github.com/sgl-project/sglang/pull/48950
    - https://github.com/sgl-project/sglang/pull/50432
    - https://www.lmsys.org/blog/2026-11-11-unified-memory
---

## What it does

Hybrid models that mix sliding-window attention (SWA) layers with full-attention layers need two kinds of KV. A
full layer keeps every token of every running request. A sliding layer only needs the last window of tokens per
request. SGLang's hybrid allocator gives each kind its own static GPU pool and splits the KV memory between them with
one number, `--swa-full-tokens-ratio`: the SWA pool holds `ratio x full_tokens` token slots. The fallback is 0.8.

For Muse Spark Open that default overprovisions the SWA pool badly. The full pool is what limits how many 95K-token
agent conversations fit, and the SWA pool stays far from full (under 10% use even after shrinking it to 0.25). Lowering the ratio shrinks the SWA pool and, because the
total is fixed, grows the full pool. At 32 users this let all 32 requests run at once instead of queueing for KV.

## How it works

In SGLang v0.5.23 (`srt/model_executor/pool_configurator.py`) the hybrid SWA configurator prices one "cell" per
full-pool token as the full-layer bytes plus `swa_full_tokens_ratio x` the SWA-layer bytes, plus any draft-model
bytes, and divides the available KV memory by that cell size to get `max_total_num_tokens`. Then:

```
full_tokens = align_page_size(max_total_num_tokens)
swa_tokens  = align_page_size(int(full_tokens * swa_full_tokens_ratio))
```

So with 46 SWA layers and 16 full layers, every unit of ratio costs 46 layers of per-token KV against the 16 layers
the full side pays. At 0.8, the SWA pool takes 0.8 x 46 = 36.8 layer-equivalents per full token against 16 for the
full layers themselves, which is the "0.8 ratio adds 2.3x that for SWA" estimate in the team's research notes. Moving
to 0.25 cuts the SWA share to 11.5 layer-equivalents, so for the same bytes the full pool holds about
(16 + 36.8) / (16 + 11.5) = 1.9x as many tokens (arithmetic from the formula, not a logged pool size).

The team's procedure:

1. Estimate the split from the layer counts and the context per user (above), then read the server's startup log
   for `max_total_num_tokens` and the SWA pool size, and the running log for running/queued counts at 32 users.
   Stock ran at most 27 requests with others queued for KV.
2. Try a lower ratio and watch SWA pool usage in the running log. At 0.25 the sampled SWA usage still never went
   above 0.10, so even the shrunken pool had about 10x headroom. The notes do not record why 0.25 was picked over
   InferenceX's 0.1.
3. Price it on the 4/16/32-user ladder and check prefix hit rate and TTFT, since the SWA pool also gates prefix
   matches (below).

A later sizing path in the same file, `SWARequestCapPoolConfigurator`, sizes the SWA pool from the
`max_running_requests` worst case (requests x window plus in-flight prefill chunks) and gives the rest to the full
pool. That replaces the ratio with a computed bound and is the cleaner rule when the running-request cap is known.

## Why it fits the hardware and the model

The serving target was 8x H200 at TP8 with a judge-imposed memory cap: the research notes put
`--mem-fraction-static` at about 1.4 GB per 0.01, with 0.86 the ceiling under the +2 GB rule. With no more memory to
add, redistributing it between pools was the only KV-capacity lever left. The workload was long agent conversations
(about 95K tokens each at 32 users), which stresses full-layer KV linearly in context while sliding layers stay
bounded by the window per request. Any hybrid model with many more SWA layers than full layers and long contexts has
the same imbalance at a default ratio near 1.

It stops paying once full KV no longer limits admission. After 0.25, the 32-user runs already showed 32 running and
0 queued, so a smaller ratio could only free memory nothing was waiting for.

## Results

| Setting | Result | Conditions | Decision |
|---|---|---|---|
| `--swa-full-tokens-ratio 0.25` | Priced +1.8% at 32 users. Run 18: 32 running / 0 queued in the two sampled lines at 32 users (most others 30-31 running, 1-3 queued; stock at most 27 running), SWA usage <= 0.10, cache_hit 0.9187 | Muse Spark Open NVFP4 + DFlash2, SGLang v0.5.23, 8x H200 TP8, judge's 4/16/32-user agent traces | Kept from stack-next onward |
| Ratio 0.1 (InferenceX value) | Priced 1.012 (+5% at 32 users) on an earlier stack, never run there; later dropped before a run because full KV was no longer limiting admission | same | Dropped |
| Ratio 0.20 | Saved 0.20% at 32 users, below the 1% quick-rule bar; an A/A-based follow-up did not adopt it | same | Killed |
| `--mem-fraction-static 0.87` | 32-user wall +0.096%, lower throughput | same | Killed |
| HiCache disabled | Passed technical gates, 32-user wall +0.42% to 122.42 s | same, Form A build | Killed |

InferenceX's own H200 recipe ([#4296](<https://github.com/SemiAnalysisAI/InferenceX/pull/4296>), closed stale) combined mem-fraction 0.90, ratio 0.1, HiCache 96 and
`--prefill-decode-interval 16` for TP8 C16/C24: at C16, tok/s/GPU went 74 -> 71 while interactivity went 77 -> 88.
That PR changed several flags at once, so it gives no isolated ratio number.

## Tradeoffs and pitfalls

- **The SWA pool also gates prefix hits.** A cached prefix only matches if its trailing sliding window is still on
  the device (or on the host tier). Muse's SGLang hook forces `SGLANG_OPT_UNIFIED_CACHE_FREE_OUT_OF_WINDOW_SLOTS=False`
  (`srt/arg_groups/muse_spark_hook.py:24`, global default True), so the SWA pool keeps out-of-window KV for every
  cached prompt and fills up. SGLang issue [#50416](<https://github.com/sgl-project/sglang/issues/50416>) / PR [#50432](<https://github.com/sgl-project/sglang/pull/50432>) measured Muse MXFP4 + DFlash2 at TP8 on AgentX traces
  with ratio 0.1: 0.1% of prefill served from cache with the hook default against a 0.969 hit rate with the flag on.
  Lowering the ratio without also freeing out-of-window slots can collapse prefix caching. The team read the startup
  and usage logs first for this reason, and its 0.25 runs held cache_hit at 0.9187.
- **The host SWA tier follows the same ratio.** SGLang PR [#48950](<https://github.com/sgl-project/sglang/pull/48950>) (written for Muse) notes that HiCache's host SWA tier
  is sized by `--swa-full-tokens-ratio`, so a small device ratio also caps host-side prefix hits.
- **Memory is redistributed, not added.** Gains stop once admission is no longer KV-limited, as 0.20 and 0.10 showed.
  Check running vs queued counts before tuning further.
- **Host RAM is a gate too.** Ratio 0.25 itself grew the host HiCache pools from 190 GB to 218 GB per rank
  (8 ranks), past what the judge's ~1,850 GiB of host RAM allowed: run 18 passed on Modal on Nov 13, but the official
  judge run timed out (supervisor LESSONS #85). The rule adopted afterwards: every validation reports pinned HiCache
  host memory per rank and summed over 8 ranks, and no official run goes out unless that sum is at or below stock's
  or at least 15% under ~1,850 GiB; any flag that changes pool sizes (SWA ratio, hicache-size, mem-fraction) needs
  it recomputed. A related failure: the next-SP attempt with HiCache 160 needed an estimated 2,015 GiB of host RAM against 1,848-1,866 GiB available and timed out before
  its first result. HiCache 128 brought the estimate to 1,614 GiB and passed.
- **Unified memory changes the meaning.** With SGLang's experimental `--enable-unified-memory`, full and SWA KV share
  one arena split on demand, and the ratio becomes only a boot-sizing target. The LMSYS post reports a separate
  measurement where ratio 0.1 on static pools cost 12% (GPT-OSS-20B, 1x H200, 1,024 concurrency), which is a warning
  that too low a ratio can hurt.
- **Settings drift with the build.** The team's assumptions file lists hicache-size 128, ratio 0.25 and mem-fraction
  as "tuned on next2-era builds" and due for a recheck when tree verify changed KV use.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Muse Spark AgentX: tune SGLang recipes / Muse Spark AgentX：调整 SGLang 配方](<https://github.com/SemiAnalysisAI/InferenceX/pull/4296>)
- [\[AgentX\] Retune Muse Spark Open GB200 SGLang per concurrency / \[AgentX\] 按并发重新调优 Muse Spark Open GB200 SGLang](<https://github.com/SemiAnalysisAI/InferenceX/pull/4670>)
- [\[AgentX\] Retune Muse Spark Open B200 SGLang per concurrency / \[AgentX\] 按并发重新调优 Muse Spark Open B200 SGLang](<https://github.com/SemiAnalysisAI/InferenceX/pull/4707>)
- [\[Bug\] Muse Spark: the hook's `SGLANG_OPT_UNIFIED_CACHE_FREE_OUT_OF_WINDOW_SLOTS=False` default collapses the prefix cache when SWA memory is tight](<https://github.com/sgl-project/sglang/issues/50416>)
- [\[Fix\] mem_cache: Hybrid SWA HiCache fixes and --hicache-swa-host-ratio](<https://github.com/sgl-project/sglang/pull/48950>)
- [\[Fix\] muse_spark: Respect the global window-free cache default](<https://github.com/sgl-project/sglang/pull/50432>)
- [Unified Memory in SGLang: One Arena for Every Token Lifetime](<https://www.lmsys.org/blog/2026-11-11-unified-memory>)

## Related techniques

- [Free out-of-window sliding-window KV slots so cached prefixes keep matching](<./free-out-of-window-swa-slots.md>)
- [Sizing the hierarchical host KV pool to host RAM](<./hicache-host-kv-pool-sizing.md>)
- [Store the speculative draft model's KV in the target's sliding-window slots](<../speculative/draft-kv-in-target-swa-slots.md>)
- [Hybrid-model KV group sizing that does not pad target layers to the drafter's bucket](<./hybrid-kv-group-sizing-vllm.md>)
- [Free dead weight copies and allocator holes before KV pool sizing](<../offload-memory/free-dead-weight-copies-to-grow-kv-pool.md>)
- [Conservative KV admission: reserve prompt plus max output, no preemption](<../prefill-batching/conservative-kv-admission-no-preemption.md>)

<!-- END GENERATED REFERENCES -->
