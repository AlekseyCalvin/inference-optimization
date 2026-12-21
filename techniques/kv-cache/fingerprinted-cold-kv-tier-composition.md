---
id: fingerprinted-cold-kv-tier-composition
name: Fingerprinted cold KV tier as a backend composition
category: kv-cache
secondary_categories:
  - serving-system
  - offload-memory
summary: Compose an optional host/NVMe cold tier under the same KV backend contract, with cold objects keyed by complete hot-backend/generation/codec/token/state identity, checksummed compression, atomic offload-before-reclaim and restore-before-delete ordering, quotas and pin-aware LRU; on real model-produced BF16 KV it saved 146 ms host-boundary restore versus recompute while remaining default-off pending integrated GPU rehydrate and request-SLO qualification.
hardware:
  - AMD Radeon Pro W7900 (gfx1100, 48 GB)
  - host RAM and NVMe cold storage
hardware_features:
  - separate host and NVMe cold-object stores
  - transfer/decompression workspace ledger pool
  - checksummed compressed cold codec
model_features:
  - hybrid GDN + full-attention models
  - long-context KV offload/restore
models:
  - Qwen3.6-35B-A3B PARO BF16
bottleneck: VRAM capacity
related:
  - global-arbitrary-page-kv-pool-generation-radix
  - multi-session-prefix-cache-host-parking
  - hicache-host-kv-pool-sizing
  - hicache-writeback-copy-batching
  - cpu-kv-offload-tier-geometry-and-token-sizing
  - kv-streaming-resident-window
projects:
  - project: hipengine
    status: opt-in
    date: 2026-08-22
    result: "real Qwen3.6-35B-A3B PARO p512 BF16 KV, 10 MiB from ten full-attention layers: kvtc_zlib_v1 10 MiB -> 7.58 MiB (1.319x); median host restore/decompression 39.527 ms versus 185.705 ms same-model native prefill (146.179 ms host-boundary saving); three objects spilled host/NVMe, restore byte-exact, cancelled restore kept cold object, final drain zero owners"
  - project: hipengine
    status: opt-in
    date: 2026-08-22
    result: "compression costs about 0.56 s per object as background maintenance; restore callback does not yet copy bytes into the model's GPU cache, so integrated request-level TTFT/SLO policy remains default-off"
lineage:
  origin: Implemented in hipEngine as a `KVCacheBackend` composition over a hot backend, adding cold-object identity, checksummed storage, quotas/LRU, maintenance work and atomic offload/restore ownership rather than a second scheduler.
  credit:
    - shisa-ai/hipEngine contributors
    - KVTC-style cold compression prior art
  confidence: medium
  source_urls:
    - https://github.com/shisa-ai/hipEngine
    - https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kvcache/tiering.py
    - https://github.com/shisa-ai/hipEngine/blob/main/docs/reference/KVCACHE.md
---

## What it does

When hot device KV capacity is exhausted, a cold tier can park KV objects in host RAM or NVMe and restore them later instead of recomputing a prefix. The hipEngine design does not make cold storage an attention dtype or a second scheduler. `TieredKVCacheBackend` delegates all execution views to the resolved hot backend and adds typed offload/restore/evict maintenance work, separate host/NVMe cache and transfer-workspace ledger pools, and complete cold-object identity.

## How it works

- **Complete cold key.** Each cold object is keyed by hot backend/artifact/generation, cold codec, token digest, request scope and state fingerprint. A restore with a mismatched hot generation, codec, artifact or token identity is rejected rather than decoded into the wrong cache.
- **Checksummed codec.** The host implementation uses a deterministic `kvtc_zlib_v1` encode/restore path with corruption and key-mismatch rejection. The cold codec restores into a compatible hot backend before attention; it is not a new KV dtype.
- **Transactional ownership order.** Offload persists cold bytes before hot reclaim; restore reserves and imports hot state before deleting cold ownership. If the restore callback fails, hot state is reclaimed and the cold object stays intact. Offload/restore/evict are backend-declared maintenance work, not blocking due decode work.
- **Bounded cache policy.** Host and NVMe stores have tenant quotas, explicit pin-aware LRU eviction, deterministic access ordering, deletion and conservation. Restore cancellation leaves the cold object intact without allocating hot state.
- **Ledger and lifecycle.** Cold host bytes, NVMe bytes and transfer/decompression workspace are separate ledger pools; reservations/commits/rollbacks are tracked like other KV resources, and final drain leaves zero objects/owners.

## Why it fits the hardware and the model

A model with long context or many idle sessions can have more useful KV than fits in device memory, while many parked prefixes may be cheaper to restore than to recompute. A cold tier can extend capacity without changing attention kernels, provided restore is faster than recomputation under the workload and the cold object is bound to the exact hot storage state. On the measured p512 packet, host restore/decompression was 39.5 ms versus 185.7 ms for same-model native prefill, a 146 ms host-boundary saving.

## Results

| Measurement (Qwen3.6-35B-A3B PARO BF16, p512, 10 MiB KV) | Result |
| --- | --- |
| Cold codec | `kvtc_zlib_v1`, 10 MiB -> 7.58 MiB (1.319x) |
| Median host restore/decompression | 39.527 ms |
| Same-loaded-model native prefill recompute | 185.705 ms |
| Host-boundary saving | 146.179 ms |
| Pressure / cancellation / drain | 3 objects spilled host/NVMe, restore byte-exact, cancelled restore preserved cold object, final owners zero |
| Background compression cost | about 0.56 s per object |

## Tradeoffs and pitfalls

- **Restore callback is not yet end-user TTFT.** The measured restore does not copy bytes into the model's GPU cache, and compression is background maintenance. Integrated GPU rehydrate and request-SLO policy must pass before enabling by default.
- **Do not confuse cold bytes with attention storage.** The cold object must restore into a compatible hot backend; a cold codec cannot become an attention dtype.
- **Generation binding is mandatory.** A stale or mismatched cold object is a miss/error, not a best-effort restore.
- **Ordering prevents leaks and corruption.** Persist cold before reclaiming hot on offload; reserve hot before deleting cold on restore; cancellation must not delete a cold object that is still valid.
- **Sizing and geometry matter.** Cold tier capacity must be planned in actual object/block geometry and counted against host RAM and transfer workspace, not just logical token count.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine>), [Citation 2](<https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kvcache/tiering.py>), [Citation 3](<https://github.com/shisa-ai/hipEngine/blob/main/docs/reference/KVCACHE.md>)

## Related techniques

- [Global arbitrary-page KV pool with generation-checked radix snapshots](<./global-arbitrary-page-kv-pool-generation-radix.md>)
- [Multi-session prefix cache: park idle conversation lineages' KV/state in host RAM and restore on return](<./multi-session-prefix-cache-host-parking.md>)
- [Sizing the hierarchical host KV pool to host RAM](<./hicache-host-kv-pool-sizing.md>)
- [Batched host write-back for SGLang HiCache: coalesce consecutive pages and stage >=2,048 tokens](<./hicache-writeback-copy-batching.md>)
- [CPU KV offload tier - uniform block geometry, sizing in tokens, and the gauges that lie (vLLM OffloadingConnector)](<./cpu-kv-offload-tier-geometry-and-token-sizing.md>)
- [KV streaming: full KV in host RAM with only the attended window resident in VRAM](<../offload-memory/kv-streaming-resident-window.md>)

<!-- END GENERATED REFERENCES -->
