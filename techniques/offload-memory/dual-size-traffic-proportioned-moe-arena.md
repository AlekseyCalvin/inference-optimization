---
id: dual-size-traffic-proportioned-moe-arena
name: Dual-size traffic-proportioned MoE expert arena with per-arena LRU/LFU hysteresis
category: offload-memory
secondary_categories:
  - moe
summary: "Pack variable-size hot (Q4, 1.6875 MiB) and cold (Hadamard-128 Q2/Q3, 1.0625 MiB) MoE
  experts into two contiguous sub-arenas inside one zero-copy Metal buffer indexed by 4 KiB slot
  offsets (zero shader changes), proportioning the split unclamped to total routed traffic rather
  than top-N counts and tracking working-set EMA per sub-arena with LRU/LFU hysteresis plus
  scan-resistant LFU for wide prefill; fits 1,085 vs 862 experts in 3.30 GiB, fixes Belady
  thrashing (+12.9% decode at 512 slots), and lifts wide cold prefill +33.3% (66.87 -> 89.16 tok/s)."
hardware:
  - Apple M3 Ultra (256 GB unified memory, NVMe SSD)
  - Apple Silicon (Apple M5 laptop, 16 GiB unified memory, NVMe SSD)
hardware_features:
  - Zero-copy anonymous VM wrapped as a single Metal buffer
  - 4 KiB / 16 KiB page alignment
  - Per-slot 4 KiB offset table (slot_off_4k)
model_features:
  - Mixed-precision MoE experts (hot Q4 1.6875 MiB vs cold H128 Q2/Q3 1.0625 MiB)
  - Skewed expert routing frequencies across 256-512 experts per layer
  - Cyclic layer traversal causing Belady thrashing when working set exceeds pool capacity
models:
  - Qwen4-35B-A3B
  - Qwen3-Next-80B-A3B
bottleneck: host RAM
related:
  - metal-mtlio-nvme-moe-expert-streaming
  - hotness-split-native-mxfp4-cold-requant
  - adaptive-gpu-expert-cache
  - online-learned-expert-tiering
  - wide-chunk-expert-grouped-nvme-moe-prefill
  - tiered-expert-placement-vram-ram-nvme
projects:
  - project: other:undertow
    status: default
    date: 2026-12-12
    result: "At fixed 3.30 GiB RSS (cache 768 budget), unclamped traffic-proportioned dual arena
      with 7.4% hot experts holds 1,085 experts (229 Q4 + 856 cold) vs 862 (608 + 254) or 768 flat;
      fixing global-LRU thrashing with per-arena ws_ema lifted 512-slot p_ru hit 34.2% -> 46.1% and
      decode 27.67 -> 31.23 tok/s (+12.9%); scan-resistant LFU for wide prefill lifted 3,464-tok
      cold prefill 66.87 -> 89.16 tok/s (+33.3%)"
  - project: other:undertow
    status: rejected
    date: 2026-12-12
    result: "Per-layer cache quotas vs global LFU: offline route_sim measured 54.5% vs 55.1% hit
      (203 vs 200 MB/forward), no gain. Static profile-pinned hot set: 42.0% vs 55.1% LFU, worse.
      Decay-LFU at B=8 (halving every 16 steps): 35.6% vs 35.0% LFU (clairvoyant Belady bound
      47.9%), not worth the extra state"
lineage:
  origin: "Contiguous variable-size slab partitioning and scan-resistant LRU/LFU switching are
    classical caching ideas; Undertow introduced the zero-shader-change 4 KiB slot-offset dual
    arena for hot Q4 / cold Hadamard-128 MoE experts, unclamped traffic-share sizing, independent
    per-arena working-set EMA hysteresis, and the wide-prefill Belady anti-thrash LFU switch."
  credit:
    - Nikita Nosov (@nik1t7n, Undertow)
  confidence: high
  source_urls:
    - https://github.com/nik1t7n/undertow
    - https://github.com/nik1t7n/undertow/blob/main/docs/d33_v2_cold_ssd.md
    - https://github.com/nik1t7n/undertow/blob/main/docs/decisions.md
---

## What it does

When a hotness-split MoE bundle mixes large Q4 hot experts (`1.6875 MiB`) and compact cold experts
(`1.0625 MiB` Hadamard-128 Q2/Q3), a uniform cache pool sized to the largest expert wastes
`0.625 MiB` (37%) on every cached cold expert and allows cold misses to evict high-traffic hot
experts.

Splitting the same single zero-copy Metal buffer into a hot sub-arena and a cold sub-arena,
addressing every slot in 4 KiB units (`slot_off_4k[slot]`), sizing the split to total routed
traffic share without artificial clamping, and running independent LRU/LFU working-set hysteresis
per sub-arena packs `20-41%` more experts into the exact same RAM footprint while eliminating
cyclic Belady cache thrashing across decode, MTP verification, and wide prefill.

## How it works

1. **Zero-shader-change dual-size packing.** Both expert formats are exact multiples of 16 KiB
   (Apple Silicon page size) and 4 KiB (`432 x 4 KiB` hot Q4, `272 x 4 KiB` cold H128 Q2/Q3).
   Existing MoE kernels address experts via `exp_pool + ulong(slot) * ulong(p.expert_stride)`.
   Setting `expert_stride = 4096u` and passing each slot's base offset in `slot_off_4k[slot]`
   partitions one anonymous-VM Metal buffer into `[0..hot_slots)` hot slots, `[hot_slots..total)`
   cold slots, and trailing transient staging slots with zero kernel changes.
2. **Traffic-proportioned, unclamped arena split.** An early version estimated the hot/cold split
   from only the top-N experts and clamped the hot share to `[0.25, 0.80]`. When GPTQ cold-tail
   compression reduced the bundle's hot Q4 share from `35%` to `7.4%`, the clamp starved the cold
   arena (`663H + 166C` for a 12%-hot bundle). Sizing the split directly from the fraction of all
   routed traffic landing on hot-format experts (unclamped) moved `turbo` from `663H + 166C` to
   `608H + 254C`, and at `7.4%` hot packed `1,085` experts (`229H + 856C`) into the exact `3.30 GiB`
   budget that previously held `768` flat slots.
3. **Independent per-arena working-set EMA and LRU/LFU hysteresis.** A token walks all 40-48 layers
   in strict cyclic order. Whenever a pool is smaller than one step's distinct-expert working set
   (`ws`), plain LRU suffers Belady cyclic thrashing and collapses to `0%` hit rate (for example,
   MTP verifying 4 tokens touches `550-710` experts per step, thrashing a 512-slot LRU pool to
   `9.8 tok/s` vs `13.2 tok/s` LFU). Checking one global `active_slots >= ws_ema` still thrashed
   a dual arena when `611 > 562` enabled global LRU while the `343H` and `268C` sub-arenas were
   each below their own working sets. Tracking `ws_hot_ema` and `ws_cold_ema` independently with
   `1.15/1.25` LFU safety margins keeps each sub-arena on LRU when its working set fits and on
   frequency-gated LFU admission when it does not.
4. **Wide-prefill anti-thrash rule.** A `T=128` prefill chunk touches `~6,800` distinct experts
   across 40 layers, cyclically wiping a 927-slot LRU pool every 5 layers (`pf_hit = 0.1-0.3%`).
   Forcing scan-resistant LFU whenever `num_unique * num_layers > active_slots` keeps hot experts
   pinned across chunks and jumps cold prefill speed by `+33.3%`.

## Why it fits the hardware and the model

In an SSD-bound MoE regime, decode latency scales directly with NVMe bytes per token. Every extra
cold expert held in RAM eliminates a `1.06 MiB` disk read, and isolating hot and cold arenas
prevents bursty cold traffic from evicting hot Q4 experts. Because the working set varies sharply
across modes (`~320` experts at `T=1`, `550-710` under MTP `T=4`, `~2,000` at `B=8` batched decode,
`~6,800` during `T=128` prefill), no static LRU or LFU policy is optimal across all regimes.

## Results

| Experiment | Baseline | With dual arena / policy fix | Delta |
|---|---:|---:|---:|
| M5 512 slots, MTP `T<=4` (`ws ~ 600`), LRU vs `ws_ema` LFU | 9.8 tok/s (0% hit) | 13.2 tok/s | +34% |
| Studio 512 slots (`p_ru`), global LRU vs per-arena `ws_ema` | 27.67 tok/s (34.2% hit) | 31.23 tok/s (46.1% hit) | +12.9% (+11.9 pp hit) |
| Studio 3.30 GiB budget (`--cache 768`), slot count | 768 flat / 862 clamped | 1,085 unclamped (`229H + 856C`) | +41% vs flat, +26% vs clamped |
| Studio 3,464-tok cold prefill (`T=128`), LRU vs `pf_force_lfu` | 66.87 tok/s (0.1-0.3% hit) | 89.16 tok/s (17.5% hit) | +33.3% |
| Studio `B=8` batched decode, cache 1024 (`ws ~ 2000`), offline replay | LRU: 0.0% hit (3,088 MB/step) | LFU: 35.0% hit (1,894 MB/step) | Belady oracle bound: 47.9% (1,449 MB/step) |

### Rejected cache-policy variants (offline `route_sim` on real routing traces)

| Rejected variant | Measured hit rate | Reference global LFU | Verdict |
|---|---:|---:|---|
| Per-layer cache quotas | 54.5% (203 MB/fwd) | 55.1% (200 MB/fwd) | Rejected (no gain) |
| Static hot set pinned by profile | 42.0% | 55.1% | Rejected (-13.1 pp) |
| Decay-LFU (halve every 16 steps) at `B=8` | 35.6% (1,871 MB/step) | 35.0% (1,894 MB/step) | Rejected (+0.6 pp, near Belady ceiling) |

## Tradeoffs and pitfalls

- **Sub-arena fragmentation if hot share shifts drastically.** If a live workload routes very
  differently from the calibration profile, an arena split fixed at load time can under-allocate
  one tier relative to the other; building the hot profile with equal per-prompt weighting across
  domains (RU, EN, code, math, structured text) stabilizes the ratio.
- **Boundary ambiguity near `active_slots ~ ws`.** At `1024` slots against `ws ~ 700`, LRU wins on
  prose (`+4%`) while LFU wins on code (`+10%`); hysteresis (`1.05/0.95` or `1.15/1.25`) prevents
  oscillation but does not replace a full ARC policy when sitting right on the boundary.
- **3-tier layouts need variable slot sizes.** Extending from two expert sizes to a 3-tier
  hot/warm/ultra-cold layout (e.g., mixing `fmt 1` Q2/Q3 and `fmt 2` Q2-everywhere) requires
  either a third sub-arena or per-slot slab allocation.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [nik1t7n/undertow](<https://github.com/nik1t7n/undertow>) — [Citation 1](<https://github.com/nik1t7n/undertow>), [Citation 2](<https://github.com/nik1t7n/undertow/blob/main/docs/d33_v2_cold_ssd.md>), [Citation 3](<https://github.com/nik1t7n/undertow/blob/main/docs/decisions.md>)

## Related techniques

- [Async Metal MTLIO NVMe streaming of cold MoE experts with F_GLOBAL_NOCACHE on Apple Silicon](<./metal-mtlio-nvme-moe-expert-streaming.md>)
- [Hotness split: native MXFP4 for hot experts, requantized codebook for cold](<../quant-weights/hotness-split-native-mxfp4-cold-requant.md>)
- [Adaptive GPU expert cache over a RAM copy of all experts](<../moe/adaptive-gpu-expert-cache.md>)
- [Online-learned expert tiering with persisted placement](<../moe/online-learned-expert-tiering.md>)
- [Wide-chunk (T<=128) CSR expert-grouped Metal prefill over cold NVMe with scan-resistant LFU](<../prefill-batching/wide-chunk-expert-grouped-nvme-moe-prefill.md>)
- [Tiered MoE expert placement across VRAM, host RAM and NVMe](<./tiered-expert-placement-vram-ram-nvme.md>)

<!-- END GENERATED REFERENCES -->
