---
id: host-staged-compact-dms-prefill
name: Host staging of completed compact DMS layers during prefill
category: kv-cache
secondary_categories:
  - offload-memory
  - serving-system
summary: When compact KV layers, full-prompt hidden storage, bulk workspace and the shared BF16
  oracle overlap during prefill, stage each completed compact layer's codec bytes and metadata on
  host and release its device allocation. Restore all compact layers only after bulk storage and
  the oracle are released. Price capacity as the larger of packing-phase and restored-store phase
  peaks, not their sum.
hardware:
  - AMD Radeon RX 7900 XTX (gfx1100, 24 GB)
hardware_features:
  - compact variable-extent DMS KV with INT8 codec and FP32 scales
  - two-pass layer-outer prefill with shared BF16 oracle
  - MTP speculative serving
model_features:
  - Qwen3.8-27B Q4_K_M with compact full-attention layers
  - exact-budget DMS retention
models:
  - Qwen3.8-27B Q4_K_M
bottleneck: VRAM capacity
related:
  - compact-variable-extent-kv-dms
  - layer-outer-shared-kv-prefill-oracle
  - one-pass-exact-budget-dms-prefill
  - dms-cold-prefill-prefix-cache
  - prefill-aliased-scratch-arena
  - kv-quantization-capacity-not-decode-speed
projects:
  - project: hipengine
    status: default
    date: 2026-10-20
    result: "RX 7900 XTX, Qwen3.8-27B Q4_K_M, INT8 KV: staging let a 131,039-token prompt plus 32
      generated tokens fit a 131,072-token context after the original prefill ran out of memory.
      Instrumented wall time was 1,793.952 s, not a throughput comparison."
lineage:
  origin: "Built in hipEngine for 24 GB gfx1100 compact-DMS serving after live-owner tracing showed
    prefill-phase bulk workspace, full hidden storage and the shared oracle overlapping completed
    compact layers."
  credit:
    - shisa-ai/hipEngine contributors
  confidence: high
  source_urls:
    - https://github.com/shisa-ai/hipEngine
    - https://github.com/shisa-ai/hipEngine/blob/main/docs/reference/KVCACHE.md
    - https://github.com/shisa-ai/hipEngine/blob/main/benchmarks/results/2026-10-20-xtx-compact-dms-serving-memory.json
---

## What it does

Compact DMS prefill still needs transient storage beyond the retained compact layers: full-prompt
hidden planes, bulk workspace, a shared BF16 oracle and the compact codec payloads/scales. On a
24 GB card at a 131K-token window these lifetimes overlap and exhaust VRAM even though the
retained compact KV fits after prefill. This technique stages each completed compact layer's
codec bytes and metadata on host and releases its device allocation during prefill, then restores
all compact layers after bulk storage and the oracle have been released. The prefill passes and
packing kernels remain unchanged.

## How it works

- **Stage completed compact layers.** As each layer finishes packing in the layer-outer prefill
  pass, copy its codec payload, scales, positions and metadata to host-owned storage and free the
  layer's device allocation. The layer remains logically part of the compact store but is absent
  from device memory until restore.
- **Release bulk storage and oracle before restoring.** After both prefill passes and cold-prefix
  capture, release the bulk workspace, full-prompt hidden storage and shared BF16 oracle first,
  then restore all compact layers to device memory. Keep failure cleanup inside the backend guard
  so a partial restore or collector release does not leak ownership.
- **Price the peak by phase.** Capacity is the larger of the packing phase (bulk workspace,
  oracle and one device compact layer) and the restored-store phase (all compact layers plus
  decode split scratch), not their sum. Full-retention output headroom is unchanged; INT8
  capacity metadata must not report BF16 merely because the oracle is BF16.
- **Keep MTP and prefix state owned.** Retain the published target row in persistent storage and
  release the bulk workspace before verifier setup; if the published row cannot be retained, keep
  the bulk workspace. Release collector inputs only after cold capture reads the logits. Portable
  NextN prefix KV snapshots stay as owned host byte arrays and restore byte-for-byte into the
  destination provider slot.
- **Do not assume pass-one decisions can shrink layers.** In the measured workload every layer
  and head retained the same 69,616 rows; a per-layer/head capacity refinement saved no slots, so
  host staging was the useful lever.

## Why it fits the hardware and the model

Qwen3.8-27B Q4_K_M on a 24 GB RX 7900 XTX has a configured 131,072-token window. Before staging,
the live-owner trace showed compact K and V each at 998,531,072 bytes while pass-two tried to
allocate another 71,323,648 K-payload bytes with only 69,206,016 bytes free; full-prompt hidden
storage, bulk scratch and the shared oracle still overlapped the compact layers. Staging lets the
packing-phase peak and restored-store peak occur at different times, which is enough for the
window to fit without changing the prefill arithmetic or packing kernels.

## Results

| Check | Result |
| --- | --- |
| Full-window before staging | HIP OOM during prefill after 1,188.146 request-wall seconds; live trace reproduced after 1,179.947 s at pass-two `_ensure_layer` (71,323,648 B request vs 69,206,016 B free) |
| Pass-one retention | 69,616 rows/head across all 16 layers x 4 heads; per-layer/head refinement would save no slots |
| Full-window after host staging | HTTP 200, prompt 131,039 + 32 output = 131,071 under context 131,072; realized MTP (31 MTP + 1 AR); wall 1,793.952 s under allocation instrumentation (capacity result, not throughput) |
| Automatic sizing | selected 110,592 tokens; 2,048 + 32 request passed with realized MTP and ready status |
| Fixed 16K non-DMS control | prompt hashes and all 64 output IDs matched; wall 23.822 -> 23.764 s in one pair, not a speed claim |
| Tests | 87 checks passed across staging/snapshot/layer-outer/serving/capacity; 3 prefill-phase sizing cases and metadata check were RED first; 50 capacity/lifetime checks passed |

## Tradeoffs and pitfalls

- **This is a capacity result, not a throughput result.** The full-window request ran under
  allocation instrumentation and took 1,793.952 s; do not cite it as a speed improvement.
- **One full-depth request is not a general guarantee.** The 110,592-token automatic choice is a
  conservative selection; the 131,072-token manual window has one successful full-depth synthetic
  request, not a general workload guarantee.
- **Restore ordering is part of correctness.** Restore compact layers only after bulk storage and
  the oracle are released, and keep cleanup inside the backend guard; a partial restore or leaked
  collector input can exhaust VRAM or corrupt ownership.
- **Do not price phases additively.** Packing-phase and restored-store lifetimes do not overlap;
  pricing their sum overstates capacity and can reject a fitting window.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine>), [Citation 2](<https://github.com/shisa-ai/hipEngine/blob/main/docs/reference/KVCACHE.md>), [Citation 3](<https://github.com/shisa-ai/hipEngine/blob/main/benchmarks/results/2026-10-20-xtx-compact-dms-serving-memory.json>)

## Related techniques

- [Compact variable-extent KV with dynamic memory sparsification](<./compact-variable-extent-kv-dms.md>)
- [Layer-outer exact quantized-KV prefill with one shared transient BF16 oracle pair](<./layer-outer-shared-kv-prefill-oracle.md>)
- [One-pass exact-budget DMS prefill with per-head row reservation](<./one-pass-exact-budget-dms-prefill.md>)
- [Host prefix cache for compact DMS hits and full-precision extensions](<./dms-cold-prefill-prefix-cache.md>)
- [Single aliased scratch arena for prefill buffers](<../prefill-batching/prefill-aliased-scratch-arena.md>)
- [KV cache quantization is a capacity lever, not a decode lever (Q8_0 costs 21.2% decode)](<./kv-quantization-capacity-not-decode-speed.md>)

<!-- END GENERATED REFERENCES -->
