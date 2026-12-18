---
id: prefix-affinity-replica-routing
name: Data-parallel replicas with prefix-affinity routing
category: serving-system
secondary_categories:
  - multi-gpu
  - kv-cache
summary: When a quant fits on one GPU, run one independent engine replica per GPU (q4x serve
  --replicas N --gpus 0,1) and route each request to the least-loaded replica, breaking ties toward
  the replica whose last request had the same FNV-1a hash of the first 64 prompt tokens so a session
  keeps hitting its prefix cache.
hardware:
  - "2x RTX 3090 (sm_86): GPU0 PCIe 4.0 x16, GPU1 PCIe 3.0 x4 via PCH, no NVLink/P2P"
hardware_features: []
model_features:
  - MoE small enough to fit one 24 GB card at ~3.25 bpw
models:
  - Qwen4-35B-A3B
  - Nanbeige4.3-3B
bottleneck: compute
related:
  - longest-common-token-prefix-reuse
  - multi-session-prefix-cache-host-parking
  - least-loaded-pool-routing-adapter-affinity
  - hybrid-prefix-cache-periodic-state-anchors
  - shared-gpu-host-multi-endpoint
projects:
  - project: nbx
    status: default
    date: 2026-12-11
    result: "2x RTX 3090 (230 W cap, 64K ctx = 17.0-17.1 GiB/GPU, pure-Rust nbx serve --devices 0,1): prefix-affinity least-load routing (idle replica with longest matching prompt prefix, else highest prefix-match queue) achieved 98.7% 2-turn KV cache hit (1,552/1,573 tokens, 7.9x faster prefill 515.1 -> 65.2 ms, cached TTFT 8.7-11.4 ms) and 716.8 tok/s 2x concurrent decode at T=0.6 (675.2 tok/s at T=1.0, 702.4 tok/s live XML tool-call stream)"
  - project: q4x
    status: opt-in
    date: 2026-12-06
    result: "qwen4-rco-optB.q4x (3.25 bpw, 16.65 GB) --replicas 2 --gpus 0,1: 345.3 tok/s aggregate at
      N=8, vs 214.9 tok/s single replica at N=4 and 271.5 tok/s for the 2-GPU qwen4-best.q4x at N=4"
lineage:
  origin: Replicas-per-GPU came from Strata's --replicas 2 mode, whose 1,026-1,072 tok/s batch numbers
    on 2x3090 (c=48) the q4x agent analyzed from @superalesha's GSQ-RCO post and his Strata fork
    (alesha-pro/Strata, qwen4-opt branch). The slot-aware plus FNV-1a prefix-hash routing in
    engine.rs is q4x's own; no source is cited for it. Hash-based prefix affinity is a common router
    idea (for example SGLang's cache-aware router), not seen in our sources for this work.
  credit:
    - "@superalesha (Alexey Fateev, alesha-pro/Strata fork)"
    - Strata engine (listed as @coldniko's in the project's DeepSeek Inference Engines thread)
    - q4x agents for the project team (Antigravity)
  confidence: high
  source_urls:
    - https://github.com/Niko1221/Strata
    - https://github.com/alesha-pro/Strata
    - https://x.com/superalesha/status/2129549226761671163
---

## What it does

On a two-GPU box, a model split across both GPUs serves one stream at a time with both cards cooperating. If a
smaller quant fits on one GPU, two independent replicas can serve two sets of requests at once, which raises
aggregate throughput for concurrent agents at the cost of per-stream speed and quant quality. Each replica has its
own prefix cache, so a router should send a conversation back to the replica that already holds its prefix, but
without piling load onto one replica.

## How it works

`q4x serve --replicas N --gpus 0,1` spawns N engine worker threads in parallel, each bound to its GPU, and wraps
them in one cloneable `EngineHandle`. `--device IDX` pins a single-instance server to one GPU. Each replica slot has
a job channel, an atomic pending count, and a mutex holding the prefix hash of the last request it received.

The prefix hash is FNV-1a over the first 64 prompt token IDs:

```rust
let mut h: u64 = 0xcbf2_9ce4_8422_2325;
for &t in prompt.iter().take(64) { h ^= t as u64; h = h.wrapping_mul(0x0000_0100_0000_01b3); }
```

Routing per request, with N > 1:

1. Find the minimum pending count across replicas.
2. Starting from a rotating round-robin index, scan replicas at that minimum; if one's last prefix hash equals this
   request's hash (and the hash is nonzero), pick it.
3. Otherwise pick the first least-loaded replica found in the scan (round-robin among ties).
4. Increment its pending count and record this request's hash as its last prefix hash.

So load balance comes first and affinity only breaks ties. The code comment notes this was chosen to eliminate
long-prefix load skew.

## Why it fits the hardware and the model

The q4x box has two RTX 3090s with no P2P or NVLink and an asymmetric link (GPU1 on PCIe 3.0 x4 through the
chipset), so cross-GPU splits pay a transfer cost every layer. Independent replicas never talk to each other, so the
slow link stops mattering and each card's full 936 GB/s of GDDR6X bandwidth serves its own batch. Qwen4-35B-A3B activates few
parameters per token, which makes a 3.25 bpw expert quant small enough (16.65 GB file, 19.97 of 24.58 GiB in use
with 256K int8 KV and the DFlash-2 drafter) for one card. When the best-quality quant needs both cards, replicas are
not an option.

## Results

From the q4x live-server benchmark on the test host (2x RTX 3090, W4-Sel4 DFlash-2, SuffixDrafter v5, warm PLE,
2026-12-06):

| Config | VRAM (GPU0 / GPU1) | Quality | Concurrent aggregate |
|---|---|---|---|
| qwen4-best.q4x, 2-GPU split | 15.7 / 11.2 GiB | KL 0.1298, 11/12 tasks | 271.5 tok/s (N=4) |
| qwen4-rco-optB.q4x, 1 GPU | 19.97 / 0.0 GiB | KL 0.2372, 10/12 tasks | 214.9 tok/s (N=4) |
| qwen4-rco-optB.q4x, --replicas 2 | 19.97 / 19.97 GiB | KL 0.2372, 10/12 tasks | 345.3 tok/s (N=8) |

The transcript reports this as "+1.61x" over a single replica and the record as "+27% vs the 2-GPU single
instance". Both ratios compare N=8 against N=4 runs, so part of the gain may be the higher concurrency rather than
the replicas. No same-N comparison and no measurement of the affinity hit rate exist. For reference, Strata's
--replicas 2 reached 1,026-1,072 tok/s on 2x3090 at c=48.

## Tradeoffs and pitfalls

- Requires a quant that fits one GPU, which here meant 3.25 bpw experts and a KL jump from about 0.13 to 0.237.
- Affinity remembers only each replica's last request hash. With interleaved sessions, a replica that served session
  A then B loses A's affinity even though its prefix cache may still hold A; a per-replica set of recent hashes would
  fix that.
- The hash covers only the first 64 tokens. Requests sharing a long system prompt look identical, so affinity groups
  them by system prompt rather than by conversation, which is fine for cache reuse but not session stickiness.
- Least-loaded first means a session can move replicas under load and pay a full prefill on the other one.
- Each replica holds its own copy of the weights and KV; nothing is shared across GPUs.
- The README describes the mode as "round-robin / least-busy scheduling", which understates the affinity tie-break;
  read engine.rs for the actual rule.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Niko1221/Strata](<https://github.com/Niko1221/Strata>)
- [alesha-pro/Strata](<https://github.com/alesha-pro/Strata>)
- [Post by @superalesha](<https://x.com/superalesha/status/2129549226761671163>)

## Related techniques

- [Prompt prefix reuse by longest common token-id prefix across sessions](<../kv-cache/longest-common-token-prefix-reuse.md>)
- [Multi-session prefix cache: park idle conversation lineages' KV/state in host RAM and restore on return](<../kv-cache/multi-session-prefix-cache-host-parking.md>)
- [Per-request least-loaded pool routing with adapter affinity, per-node in-flight caps, a priority router queue, 429 Retry-After and queue-depth scale-out](<./least-loaded-pool-routing-adapter-affinity.md>)
- [Hybrid-model prefix cache with recurrent-state snapshots at periodic block boundaries](<../kv-cache/hybrid-prefix-cache-periodic-state-anchors.md>)
- [Several model endpoints and replicas resident on one GPU allocation](<./shared-gpu-host-multi-endpoint.md>)

<!-- END GENERATED REFERENCES -->
