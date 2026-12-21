---
id: pm4-capture-metadata-kernarg-slab
name: Caching graph inspection metadata, kernargs and DSO identity for PM4 capture
category: launch-fusion
secondary_categories:
  - methodology
  - serving-system
summary: Cut retained-PM4 capture cost by caching immutable kernel-name/DSO/metadata resolution per HIP function pointer, replacing hundreds of individually rounded HSA kernarg allocations with one aligned slab, and caching verified DSO identity by path/architecture/device/inode/size/mtime/ctime; on a 626-node gfx1100 graph total capture fell from about 206 ms to about 76 ms, bringing cold capture-inclusive replay close to HIP graph.
hardware:
  - AMD Radeon Pro W7900 (gfx1100, 48 GB)
  - AMD Radeon RX 7900 XTX (gfx1100, 24 GB)
hardware_features:
  - HIP graph inspection and JIT DSO ELF/fatbin parsing
  - HSA executable loading and kernarg allocations
model_features:
  - 600+ node decode graphs with many repeated kernel templates
  - short-lived requests where capture cost matters
models:
  - Qwen3.6-35B-A3B UD-Q4_K_M
bottleneck: latency/launch
related:
  - retained-pm4-graph-submission
  - pm4-tape-register-state-elision
  - pm4-local-cache-acquire-scope
  - defer-route-provenance-outside-replay
  - hardware-fixed-cost-constant-tables
projects:
  - project: hipengine
    status: default
    date: 2026-08-08
    result: "626-node gfx1100 capture: inspection 126.023 -> 85.811 ms (-31.3%); single aligned kernarg slab cut native instantiation 44.167 -> 12.760 ms (-71.1%), kernarg staging 0.286 ms, total capture 166.750 -> 142.550 ms (-14.5%); identity-checked DSO cache cut DSO load 57.407 -> 0.057 ms and total capture 145.042 -> 75.914 ms"
  - project: hipengine
    status: rejected
    date: 2026-08-08
    result: "eight-way cold DSO loading regressed DSO phase 55.061 -> 63.072 ms and was removed"
lineage:
  origin: Derived from hipEngine's own PM4 setup attribution; each optimization targets a measured capture subphase rather than changing the encoded tape or replay path.
  credit:
    - shisa-ai/hipEngine contributors
  confidence: high
  source_urls:
    - https://github.com/shisa-ai/hipEngine
    - https://github.com/shisa-ai/hipEngine/blob/main/docs/reference/PM4.md
---

## What it does

A retained PM4 executable is cheap to replay but expensive to build: it must inspect every graph node, resolve each kernel's DSO and HSACO metadata, pack exact kernargs, load HSA executables and encode the tape. On a 626-node graph, the initial capture took about 206 ms versus 46 ms for a HIP graph, which made short requests slower even though replay was faster. Three setup optimizations cut total capture to about 76 ms with a warm DSO cache and to about 143 ms cold, without changing the replay tape.

## How it works

1. **Cache immutable kernel metadata by function pointer.** Within one graph inspection, repeated HIP function pointers resolve to the same kernel name, DSO, fatbin entry and metadata. Caching that resolution cut inspection from 126.0 to 85.8 ms (-31.3%) and is exact because a function pointer identifies one loaded JIT image.
2. **Replace per-node kernarg allocations with one aligned slab.** The original path made 626 separately rounded HSA allocations (2,564,096 bytes allocated) for 200,240 bytes of logical kernargs. One aligned 200,704-byte slab cut native instantiation from 44.167 to 12.760 ms (-71.1%) and kernarg staging/allocation to 0.286 ms, reducing total capture from 166.75 to 142.55 ms (-14.5%).
3. **Cache verified DSO identity.** A DSO load/extract/hash/metadata phase cost 57.4 ms for a graph. Keying a cache by `(path, gfx architecture, device, inode, size, mtime, ctime)` and validating that identity makes a repeat capture pay 0.057 ms instead of 57.407 ms; in the same-process directional run inspection fell 91.7 to 30.4 ms and total capture 145.0 to 75.9 ms. The cache is identity-checked, not path-only.
4. **Keep what did not work out.** Eight-way cold DSO loading regressed the DSO phase from 55.1 to 63.1 ms and was removed. Module load/freeze was only 6.9 ms for 17 HSA modules, so it was not the target.

## Why it fits the hardware and the model

A PM4 graph contains many repeated kernel templates but each node still has distinct kernargs and geometry. The cost is dominated by host parsing, per-node allocation and executable loading, not by the 0.144 ms tape encoder. These optimizations are therefore pure setup work: they reduce first-use latency and make PM4's capture break-even shorter, while replay performance and exactness stay unchanged.

## Results

| Capture phase (626-node gfx1100 graph) | Before | After | Change |
| --- | ---: | ---: | --- |
| Graph inspection (metadata cache) | 126.023 ms | 85.811 ms | -31.3% |
| Native instantiation (kernarg slab) | 44.167 ms | 12.760 ms | -71.1% |
| Total capture, slab + metadata cache | 166.750 ms | 142.550 ms | -14.5% |
| DSO load/extract/hash (identity cache) | 57.407 ms | 0.057 ms | -99.9% |
| Total capture, warm DSO cache | 145.042 ms | 75.914 ms | -47.7% |

The resulting cold capture-inclusive p512/d128 time was within 0.023% of HIP graph (about 0.33 ms) while replay remained 7.10% faster than HIP graph.

## Tradeoffs and pitfalls

- **Cache identity must include everything that changes code.** Path alone is unsafe if a DSO is rebuilt in place; include architecture, device, inode, size, mtime and ctime, and revalidate.
- **Slab lifetime is executable lifetime.** All encoded kernargs point into the slab, so the slab must outlive every graph generation and retired submission that can reference it. Failed retirement quarantines rather than frees pointees still in flight.
- **Setup wins do not change replay scoping.** Even with fast capture, short replay windows still stay on HIP graph unless the measured break-even gate passes.
- **Attribution first.** Module load/freeze and tape encoding were measured before choosing targets; the slab and metadata/DSO caches came from that attribution rather than from guessing.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine>), [Citation 2](<https://github.com/shisa-ai/hipEngine/blob/main/docs/reference/PM4.md>)

## Related techniques

- [Retained PM4 indirect-buffer submission for captured HIP decode graphs](<./retained-pm4-graph-submission.md>)
- [PM4 tape register-state elision](<./pm4-tape-register-state-elision.md>)
- [Scoped local-cache acquire in retained PM4 dependency barriers](<./pm4-local-cache-acquire-scope.md>)
- [Deferring route provenance and proof serialization outside replay](<../serving-system/defer-route-provenance-outside-replay.md>)
- [Measured hardware fixed-cost constant tables (launch, graph node, latency, bandwidth)](<../methodology/hardware-fixed-cost-constant-tables.md>)

<!-- END GENERATED REFERENCES -->
