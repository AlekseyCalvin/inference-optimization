---
id: wide-chunk-expert-grouped-nvme-moe-prefill
name: Wide-chunk (T<=128) CSR expert-grouped Metal prefill over cold NVMe with scan-resistant LFU
category: prefill-batching
secondary_categories:
  - moe
  - offload-memory
summary: "Scale cold-NVMe MoE prefill chunks on Apple Silicon from T=4 to T=128 using CSR
  expert-grouped Metal GEMM (each unique expert unpacked once across all tokens routed to it),
  32x32 simdgroup-MMA dense GEMM, in-register GDN recurrent state reuse, GPU/NVMe hit-miss
  overlap, automatic multi-wave staging with MADV_FREE_REUSABLE reclaim, and scan-resistant LFU
  when chunk working set exceeds pool capacity; achieves 4.16x cold NVMe prefill speedup
  (21.25 -> 88.43 tok/s on 512 tokens, 89.16 tok/s on 3,464 tokens) while balancing SSD and GPU
  (7.3 vs 7.0 ms/tok) and supporting --cache 0 at 1.95 GiB footprint."
hardware:
  - Apple M3 Ultra (256 GB unified memory, NVMe SSD)
  - Apple Silicon (Apple M5 laptop, 16 GiB unified memory, NVMe SSD)
hardware_features:
  - Metal simdgroup_float8x8 MMA (32x32 tiled cooperative dequant)
  - Metal MTLIOCommandBuffer async NVMe streaming
  - Anonymous VM staging slots reclaimed with madvise(MADV_FREE_REUSABLE)
model_features:
  - Sparse MoE (256 experts top-8, hybrid Gated DeltaNet + full attention)
  - Fixed-size recurrent GDN state (~30 MiB FP16)
  - Mixed hot Q4 and cold Hadamard-128 Q2/Q3 experts
models:
  - Qwen4-35B-A3B
bottleneck: host RAM
related:
  - metal-mtlio-nvme-moe-expert-streaming
  - dual-size-traffic-proportioned-moe-arena
  - macos-eviction-probing-memory-governor
  - large-prefill-chunk-size
  - prefill-expert-streaming-staging-buffers
  - layer-major-whole-prompt-moe-prefill
  - device-side-counting-sort-route-grouping
projects:
  - project: other:undertow
    status: default
    date: 2026-12-11
    result: "Mac Studio M3 Ultra cold zero-pagecache NVMe (Qwen4-35B-A3B turbo, 927 dual slots):
      p_512 prefill scaled 21.25 (T=4) -> 29.30 (T=16) -> 40.23 (T=32) -> 59.48 (T=64) ->
      88.43 tok/s (T=128, 4.16x); 3,464-tok needle-in-a-haystack cold prefill 89.16 tok/s
      (pf_io 7.3 ms/tok vs pf_busy 7.0 ms/tok, exact needle); --cache 0 multi-wave fallback ran at
      1.950 GiB total footprint (27.92 tok/s)"
lineage:
  origin: "Expert-grouped CSR GEMM and wide prefill chunking are established MoE serving
    techniques; combining T<=128 CSR expert grouping on Metal simdgroup MMA with MTLIO hit/miss
    overlap, multi-wave staging with MADV_FREE_REUSABLE reclaim, in-register GDN recurrence reuse,
    and automatic scan-resistant LFU anti-thrash switching for cold-NVMe Apple Silicon prefill is
    Undertow's own implementation and measurement."
  credit:
    - Nikita Nosov (@nik1t7n, Undertow)
  confidence: high
  source_urls:
    - https://github.com/nik1t7n/undertow
    - https://github.com/nik1t7n/undertow/blob/main/docs/decisions.md
---

## What it does

With small prefill chunks (`T=4`), cold-NVMe MoE prefill is doubly bottlenecked: every 4 tokens
re-read the entire `1.4 GiB` dense resident skeleton and trigger `~12` missed experts per layer
(`~170 MiB/tok` of NVMe traffic), capping uncached prefill near `21 tok/s` even on a `6+ GB/s`
SSD.

Scaling prefill chunks to `T <= 128` amortizes dense weight reads by up to `32x` and caps unique
expert reads per layer to at most `E` (typically well below `256`), cutting NVMe traffic by over
`4x`. Grouping the `T * top_k <= 1,024` `(token, expert)` pairs in CSR order by unique expert
unpacks each hot Q4 or cold Hadamard-128 Q2/Q3 expert into Metal registers once for all tokens
routed to it, overlaps RAM-hit compute with `MTLIO` miss reads, reclaims extra staging pages
immediately after prefill, and forces scan-resistant LFU admission so a wide chunk never wipes the
decode cache.

## How it works

1. **Cooperative 32x32 simdgroup-MMA dense GEMM.** Four simdgroups (128 threads) cooperatively
   dequantize one `32x32` Q4/Q6/Q8 weight tile (group size 32/64/128, BF16 scales/biases) into
   `4 KiB` of threadgroup memory and execute `simdgroup_float8x8` `simdgroup_multiply_accumulate`
   across 32 tokens simultaneously.
2. **In-register batched recurrent state updates.** `gdn_recurrent_step_pf` loads the `30 MiB` FP16
   Gated DeltaNet recurrent state matrix into registers once per chunk and steps all `T` tokens in
   place, cutting GDN state DRAM traffic by up to `32x`.
3. **CSR expert-grouped MoE without float atomics.** All `T * top_k` routed pairs are packed in
   CSR order by unique expert ID (`MoePrefillMeta`). Each unique expert's gate, up, and down
   weights are read and unpacked into registers once and applied across every token assigned to
   that expert. Outputs write to a small `2-8 MiB` transient branch buffer reduced lock-free into
   the residual stream, avoiding nondeterministic float atomics.
4. **Hit/miss GPU-NVMe overlap, multi-wave staging, and `MADV_FREE_REUSABLE` reclaim.** Resident
   hit experts and the shared expert compute on the GPU while `MTLIOCommandBuffer` streams the
   layer's cold misses in parallel. Transient staging expands from `64` to `128` `MAP_ANON` slots
   during wide prefill (falling back to automatic multi-wave splitting if a layer's misses exceed
   staging capacity, including `--cache 0` runs) and immediately releases slots `[64..127]` back to
   macOS via `madvise(MADV_FREE_REUSABLE)` as soon as prefill finishes.
5. **Scan-resistant anti-thrash LFU switch.** A `T=128` chunk touches `~6,800` expert instances
   across 40 layers. Under LRU with a 927-slot pool, every 5 layers completely wiped the cache,
   collapsing `pf_hit` to `0.1-0.3%` (`66.87 tok/s`). Automatically switching prefill admission to
   LFU whenever `num_unique * num_layers > active_slots` preserves hot experts across chunks and
   raises cold prefill to `89.16 tok/s` (`+33.3%`).

## Why it fits the hardware and the model

A 256-expert MoE has a fixed ceiling of 256 unique experts per layer regardless of chunk length
`T`. Once `T` grows from `4` to `128`, expert bytes per token drop by `~4.2x` while Apple Silicon
Metal simdgroup-MMA turns the dense projections from memory-bound GEMV into compute-efficient GEMM.
At `T=128` on `Qwen4-35B-A3B` (`927` dual slots), NVMe IO (`7.3 ms/tok`) and GPU compute
(`7.0 ms/tok`) reach near-exact equilibrium.

## Results

### Cold zero-pagecache NVMe chunk scaling (`p_512`, Mac Studio M3 Ultra, `Qwen4-35B-A3B` turbo, 927 dual slots, 215 ms warm-start at 6.4 GB/s)

| Chunk `T` | Cold prefill | Speedup vs `T=4` | `pf_io` (ms/tok) | `pf_busy` (ms/tok) | `pf_hit` |
|---|---:|---:|---:|---:|---:|
| `T = 4` | 21.25 tok/s | 1.00x | 32.7 ms | 44.8 ms | 43.6% |
| `T = 16` | 29.30 tok/s | 1.38x | 23.3 ms | 30.5 ms | 30.1% |
| `T = 32` | 40.23 tok/s | 1.89x | 18.2 ms | 22.0 ms | 22.8% |
| `T = 64` | 59.48 tok/s | 2.80x | 12.2 ms | 14.3 ms | 20.4% |
| `T = 128` | 88.43 tok/s | 4.16x | 7.7 ms | 8.2 ms | 17.5% |

### Long-prompt and low-RAM verification (`T=128`)

| Check | Result |
|---|---|
| 3,464-token needle-in-a-haystack (`p_long`, cold NVMe) | 89.16 tok/s (38.8 s wall; `pf_io 7.3 ms/tok`, `pf_busy 7.0 ms/tok`, exact needle match) |
| Anti-thrash LFU impact on `p_long` (`T=128`) | 66.87 -> 89.16 tok/s (+33.3%) |
| Token parity across `T = 4, 16, 32` | 64/64 exact on `p_ru` (`4/16/32`) and `p_en` (`4/16`) |
| `--cache 0` multi-wave fallback | 27.92 tok/s cold prefill at 1.950 GiB total footprint |

## Tradeoffs and pitfalls

- **Chunked interleaving for interactive serving.** Running a whole 3,500-token prefill in one
  blocking pass stalls concurrent short requests for `~15.7 s`. In multi-slot serving, interleaving
  one 128-token prefill chunk between active decode steps drops short-request TTFT from `15.7 s`
  to `0.4-2.7 s`.
- **Short prompts do not reach `T=128`.** A 35-40 token prompt on a 512-expert top-10 model
  cannot amortize over 128 tokens and stays IO-bound at `11-16 tok/s` cold.
- **Staging peak during misses.** Expanding staging to 128 slots adds transient memory only while
  a wide chunk is running; without `MADV_FREE_REUSABLE` right after prefill, those pages linger in
  the process RSS during decode.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [nik1t7n/undertow](<https://github.com/nik1t7n/undertow>) — [Citation 1](<https://github.com/nik1t7n/undertow>), [Citation 2](<https://github.com/nik1t7n/undertow/blob/main/docs/decisions.md>)

## Related techniques

- [Async Metal MTLIO NVMe streaming of cold MoE experts with F_GLOBAL_NOCACHE on Apple Silicon](<../offload-memory/metal-mtlio-nvme-moe-expert-streaming.md>)
- [Dual-size traffic-proportioned MoE expert arena with per-arena LRU/LFU hysteresis](<../offload-memory/dual-size-traffic-proportioned-moe-arena.md>)
- [macOS eviction-probing memory governor using net compressor growth and MADV_FREE_REUSABLE](<../hardware-os/macos-eviction-probing-memory-governor.md>)
- [Larger prefill chunks to amortize per-chunk costs](<./large-prefill-chunk-size.md>)
- [Prefill expert streaming from host RAM through rotating VRAM staging buffers](<./prefill-expert-streaming-staging-buffers.md>)
- [Layer-major whole-prompt MoE prefill](<./layer-major-whole-prompt-moe-prefill.md>)
- [Device-side counting-sort route grouping](<../moe/device-side-counting-sort-route-grouping.md>)

<!-- END GENERATED REFERENCES -->
