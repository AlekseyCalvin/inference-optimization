---
id: global-arbitrary-page-kv-pool-generation-radix
name: Global arbitrary-page KV pool with generation-checked radix snapshots
category: kv-cache
secondary_categories:
  - serving-system
  - launch-fusion
summary: Allocate one load-time global KV arena with stable per-plane page-pointer tables and arbitrary free-page leases, then share complete immutable pages through a token radix index keyed by backend/storage generation; active refs, COW, cache refs, session pins and in-flight epochs are separate states, and a stale generation is a miss rather than a use-after-free.
hardware:
  - AMD Radeon Pro W7900 (gfx1100, 48 GB)
  - AMD Radeon RX 7900 XTX (gfx1100, 24 GB)
  - Radeon 8060S / Strix Halo (gfx1151)
hardware_features:
  - stable device pointer tables and resident metadata slabs
  - graph replay over changing page IDs
  - load-time fixed-capacity pool
model_features:
  - full-attention paged KV planes
  - hybrid GDN + full-attention models
  - graph buckets c1-c8 and logical c1-c32
models:
  - Qwen3.6-35B-A3B UD-Q4_K_M
  - Qwen3.8-27B Q4_K_M
bottleneck: VRAM capacity
related:
  - paged-kv-16-token-blocks-refcounted
  - radix-tree-partial-prefix-eviction
  - protected-lru-prefix-cache-segment
  - longest-common-token-prefix-reuse
  - hybrid-prefix-cache-periodic-state-anchors
  - stable-slots-dense-execution-rows
  - sole-engine-service-independent-children
  - compact-variable-extent-kv-dms
projects:
  - project: hipengine
    status: default
    date: 2026-08-18
    result: "W7900 Qwen3.6-35B-A3B UD-Q4_K_M BF16 KV exact c2 1K/4K/16K/32K/64K and mixed 1K/4K/32K; 134-page generation holds exact 32K survivor plus retryable 4K rejection, changed-page graph regrow records 4 captures/100 replays/4 invalidations and drains all 134 pages with zero refs/pins; canonical production packet 210/210 rows and 60 s soak 120/120"
  - project: hipengine
    status: default
    date: 2026-07-19
    result: "prefix reuse harness: active-source 256-token reuse needs one fewer live page (5,242,880 bytes); completed-source snapshot restore charges 66,846,720 restore bytes and both modes own the same live pages during continuation; paired process-memory claims are rejected unless every matched pair and the paired median are positive"
lineage:
  origin: Generation-2 KV architecture in hipEngine, combining a fixed global pool, arbitrary-page pointer tables, generation-checked radix snapshots, COW and explicit page states; it generalizes the earlier contiguous-chunk pool and shares ownership with the common resource ledger.
  credit:
    - shisa-ai/hipEngine contributors
    - vLLM PagedAttention and SGLang RadixAttention as prior art
  confidence: high
  source_urls:
    - https://github.com/shisa-ai/hipEngine
    - https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kvcache/global_pool.py
    - https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kvcache/radix.py
    - https://github.com/shisa-ai/hipEngine/blob/main/docs/reference/CONCURRENCY2.md
---

## What it does

Instead of per-request contiguous KV chunks or format-specific pools, a loaded model replica allocates one planned global KV pool set at load time. Pages are fungible within the resolved backend compatibility domain, addressed through stable per-plane pointer tables, and leased arbitrarily to requests, prefix snapshots or in-flight work. A token radix index finds the longest cached complete-page prefix; its entries hold page handles and a storage generation, while the pool owns the bytes, reference counts and eviction state.

## How it works

- **One planned pool set per backend.** A resource plan subtracts weights, stable metadata slabs, graph/workspace budgets, prefill scratch, sampler buffers and a runtime reserve from the device budget, then allocates payload and codec planes for the resolved KV backend. Page-table base pointers and metadata slabs stay stable so graphs survive page allocation, eviction and reuse.
- **Explicit page states.** A page is `FREE`, `ACTIVE_PRIVATE` (one writable owner), `ACTIVE_SHARED` (immutable full page with one or more refs), `RESERVED_CREDIT`, `CACHED_EVICTABLE` (zero active refs, indexed by prefix cache), `PINNED_SESSION`, or `IN_FLIGHT` (execution epoch fence). Allocation reuses free pages or evicts cache pages, never active, session-pinned or in-flight pages. State transitions happen on the scheduler thread at commit barriers.
- **Growth credits, not whole-request pre-reservation.** Admission reserves uncached prompt pages, writable-tail/COW cost, the next decode growth quantum, metadata and workspace share. Before each growth boundary the scheduler renews credits; if it cannot, it stops admission, evicts cache pages and only then considers preemption. Already scheduled work cannot fail halfway through a commit.
- **Generation-checked prefix snapshots.** The radix key includes model artifact/revision, adapter identity, hardware/model/weight quant, resolved KV backend topology/codec/layout/artifact fingerprint, RoPE/position semantics, multimodal hashes and prompt tokens. A hit attaches immutable complete pages; divergence inside a partial page allocates a private page and copies valid prefix cells (COW). Cache publication transfers each physical page from the request lease to the cache owner and back without double counting; nested snapshots ref pages independently.
- **Bounded cache ownership.** `BackendRadixCache` enforces global `max_cached_pages` and per-tenant `tenant_page_quotas` in pages (not bytes), with LRU leaf eviction and cache-first pressure eviction bounding retained prefixes. Session continuation currently uses simple refcount pins (`pin_session`/`unpin_session`); the design target of a separate lease class with quota/TTL is not yet implemented. Eviction never invalidates a graph if the arena and metadata pointers remain stable; an arena/metadata resize increments the generation and rebinds affected graphs.
- **Stale generation is a miss.** A radix entry from an older storage generation or incompatible backend/artifact is rejected rather than reinterpreted. Changing KV backend is a replica lifecycle operation: stop admission, drain or transcode, invalidate incompatible graphs/prefixes, rebuild the pool set, and resume the same engine service.

## Why it fits the hardware and the model

Full-attention KV is the main dynamic device allocation in long-context serving, and hybrid models also have fixed-size recurrent state that cannot be prefix-sliced. A global arbitrary-page pool makes capacity fungible across requests without copying, while stable pointer tables let captured decode graphs consume changing page IDs. Complete-page radix sharing gives chat traffic the expected prefix-cache win, and explicit page states prevent active, cached and in-flight ownership from being conflated.

## Results

- **Long context and changed-page graphs (W7900 / gfx1100, Qwen3.6-35B-A3B UD-Q4_K_M, BF16 KV):** exact c2 at 1K/4K/16K/32K/64K and mixed 1K/4K/32K; under a 134-page global generation an exact 32K survivor coexists with an isolated retryable 4K rejection, regrow changes its table from pages 0-128 to 5-133, records 4 captures / 100 replays / 4 invalidations, bounds the 1K blocker's max ITL at 0.803 s, and drains all 134 pages with zero refs/pins.
- **Concurrency:** exact c1/c2/c4/c8/c17/c32; c17 live refill admits before first completion; native physical-c8 44.031 tok/s versus 27.634 tok/s exact serial (+59.27%).
- **Canonical production packet:** 210/210 correctness-accounted rows, fixed 12/12 at 53.196 SLO-goodput tok/s, bounded overload 16 completed / 24 `engine_busy` rejections, 60-second 120-request soak 120/120 at 43.652 tok/s, 271 admissions/reclaims, 24 pages free, zero refs/pins and zero tracked-memory delta.
- **Prefix economics (separate matched harness):** active-source 256-token reuse requires one fewer live page (5,242,880 bytes); completed-source snapshot restore charges 66,846,720 restore bytes and both modes own the same live pages during continuation. The harness requires paired token equality, one radix hit per measured continuation, exact reuse, zero admission fallback, final zero refcount drain and faster median TTFT. Process-current memory is reported separately; a physical-memory reduction claim requires every matched pair and the paired median to be positive.

## Tradeoffs and pitfalls

- **Active sharing and completed snapshots are different economies.** Reusing an active source saves live pages; restoring a completed source costs snapshot bytes and restore time even when live-page delta is zero. Do not conflate the two or subtract unpaired process-memory medians.
- **A page is not evictable just because a graph once saw it.** Protect pages by refs and in-flight epochs, not by graph capture history; stable indirection lets a graph see new page IDs.
- **Hot-path allocation and surprise growth are disabled in promoted serving.** Plan the arena at load time and admit via claims; a HIP OOM after partial admission is a defect.
- **Cache entries must not reference provisional pages.** Speculative transactions, cancellation and rollback cannot publish or evict pages in flight.
- **DMS needs a different sharing rule.** Per-head eviction means a dense shared page cannot be relabelled as shared compact DMS; compact DMS keeps prefix lookup off until an immutable snapshot or private-copy overlay is qualified.
- **Format compatibility is part of the key.** Do not share pages across BF16/INT8 or calibration artifacts merely because logical token IDs match.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine>), [Citation 2](<https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kvcache/global_pool.py>), [Citation 3](<https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kvcache/radix.py>), [Citation 4](<https://github.com/shisa-ai/hipEngine/blob/main/docs/reference/CONCURRENCY2.md>)

## Related techniques

- [Paged KV in immutable 16-token pages with a device page table and refcounted shared blocks](<./paged-kv-16-token-blocks-refcounted.md>)
- [Partial tail eviction of long cached prefixes in the radix tree](<./radix-tree-partial-prefix-eviction.md>)
- [Protected LRU segment for prefix-cache retention](<./protected-lru-prefix-cache-segment.md>)
- [Prompt prefix reuse by longest common token-id prefix across sessions](<./longest-common-token-prefix-reuse.md>)
- [Hybrid-model prefix cache with recurrent-state snapshots at periodic block boundaries](<./hybrid-prefix-cache-periodic-state-anchors.md>)
- [Stable scheduler slots with dense execution rows in certified physical buckets](<../serving-system/stable-slots-dense-execution-rows.md>)
- [One model-owning engine service with independent child completion](<../serving-system/sole-engine-service-independent-children.md>)
- [Compact variable-extent KV with dynamic memory sparsification](<./compact-variable-extent-kv-dms.md>)

<!-- END GENERATED REFERENCES -->
