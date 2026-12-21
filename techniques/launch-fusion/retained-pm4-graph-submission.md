---
id: retained-pm4-graph-submission
name: Retained PM4 indirect-buffer submission for captured HIP decode graphs
category: launch-fusion
secondary_categories:
  - serving-system
  - low-level-gpu
summary: Inspect an already-captured HIP graph through public graph APIs, resolve each kernel's exact JIT DSO, HSACO metadata, kernargs and launch geometry, then lower the whole graph to one retained architecture-specific PM4 indirect buffer submitted as a single vendor-AQL packet on a persistent ROCr queue; on gfx1100 it beats HIP graph replay by 2.5-7.1% with exact tokens and state, while keeping HIP graph as the portable oracle and fallback.
hardware:
  - AMD Radeon Pro W7900 (gfx1100, 48 GB)
  - AMD Radeon RX 7900 XTX (gfx1100, 24 GB)
hardware_features:
  - gfx1100 PM4 compute register stream
  - public HSA/ROCr executable, queue and agent APIs
  - vendor-AQL PM4 indirect-buffer packet
  - native HIP graph capture and inspection APIs
model_features:
  - GGUF quantized decode graphs with hundreds of kernel nodes
  - physical c1/c2/c4/c8 graph buckets
models:
  - Qwen3.6-35B-A3B UD-Q4_K_M
  - Qwen3.8-27B Q4_K_M
bottleneck: latency/launch
related:
  - cuda-graph-per-decode-step-shape
  - host-launch-bound-diagnosis
  - hardware-fixed-cost-constant-tables
  - pm4-tape-register-state-elision
  - pm4-local-cache-acquire-scope
  - pm4-capture-metadata-kernarg-slab
  - defer-route-provenance-outside-replay
  - amd-xcd-l2-coherence-and-fence-cost
projects:
  - project: hipengine
    status: default
    date: 2026-08-08
    result: "W7900 Qwen3.6-35B-A3B UD-Q4_K_M p512/d128: PM4 replay 10.747 -> 10.027 ms/token (-6.70%) and 93.046 -> 99.727 tok/s, exact final tokens, recurrent/KV state and logits; later c2/c4/c8 per-step wall -6.63%/-4.13%/-2.47%, all 5/5 paired wins, zero fallback"
  - project: hipengine
    status: opt-in
    date: 2026-08-08
    result: "first 627-node feasibility run 92.812 -> 100.357 tok/s (+8.13%) with bit-identical logits and KL 0.0; capture is expensive, so production default is scoped to measured replay windows above break-even"
lineage:
  origin: Built in hipEngine as an in-tree replacement for the earlier external Redline PM4 transport; it uses native HIP graph capture as the description frontend and AMD's published vendor-AQL packet layout, with architecture-specific gfx1100 encoding owned in-tree.
  credit:
    - shisa-ai/hipEngine contributors
    - AMD aqlprofile / ROCr public interfaces
  confidence: high
  source_urls:
    - https://github.com/shisa-ai/hipEngine
    - https://github.com/shisa-ai/hipEngine/blob/main/docs/reference/PM4.md
---

## What it does

A captured HIP graph removes Python launch overhead but still leaves the HIP runtime and driver traversing a graph of hundreds of kernel nodes on every replay. A retained PM4 path materializes the graph's register and dispatch stream once into an indirect buffer, then replays it by publishing one vendor-AQL packet and ringing one HSA doorbell. On a 627-node Qwen3.6 decode graph on gfx1100, this moved decode from 92.812 to 100.357 tok/s (+8.13%) and later clean p512/d128 measurements gave 93.046 -> 99.727 tok/s (10.747 -> 10.027 ms/token, -6.70%) with exact final tokens, recurrent/KV state and logits.

The technique is not a compiler or a generic GPU runtime. It is a strict, fail-closed lowering of an already-captured kernel-only DAG: if the graph contains an unsupported node, hidden argument, scratch segment, metadata field or register-state requirement, PM4 instantiation refuses before submission and the existing HIP graph remains the correctness oracle and fallback.

## How it works

1. **Use HIP graph capture as the frontend.** Existing eager kernels are captured normally with `hipStreamBeginCapture`/`hipStreamEndCapture`. Public graph inspection APIs enumerate nodes and edges, obtain kernel parameters, resolve the kernel name, and use `dladdr` to find the containing JIT DSO. Node enumeration order is never treated as execution order; a deterministic topological order is built from the graph edges.
2. **Bind exact code identity.** The inspector parses the DSO's ELF `.hip_fatbin` section, selects the single AMDGPU code object matching the device architecture, hashes the DSO and HSACO, and parses the `NT_AMDGPU_METADATA` MessagePack note for kernel argument offsets/sizes, segment sizes and metadata. Kernels are deduplicated by HSACO SHA-256. Recompiling a nominally equivalent kernel is not accepted; HIP and HSA must consume bytes from the same JIT artifact.
3. **Pack exact kernargs.** For `kernelParams`, metadata offsets and sizes copy each explicit argument; for HIP's bounded `extra` protocol the prepacked launch buffer is used. Hidden fields are synthesized only from a strict allowlist (block counts, group sizes, dynamic LDS size, grid dims, admitted zero-valued service/offset fields). Unknown hidden fields reject the node. Kernargs are copied once at instantiation; graphs that update pointers/scalars need an explicit rebuild.
4. **Load through public HSA and encode gfx1100 PM4.** The exact HSACO is loaded with `hsa_code_object_reader`/`hsa_executable_load_agent_code_object`; the `.kd` descriptor supplies `COMPUTE_PGM_LO/HI`, `PGM_RSRC1/2/3`, wave size, LDS and scratch properties. Each node's tape programs compute program address, resource registers, `COMPUTE_TMPRING_SIZE`, workgroup dimensions, resource limits, user SGPRs and `PACKET3_DISPATCH_DIRECT`. LDS is rounded to the 512-byte allocation granule; zero scratch, wave32 and at most 16 user-SGPR dwords are admitted in the first encoder.
5. **Submit one retained packet.** The PM4 tape is wrapped in one 64-byte vendor-AQL packet containing `PACKET3_INDIRECT_BUFFER` and an HSA completion signal. The queue reserves an absolute packet ID, writes bytes 4-63 first, release-publishes the 32-bit header, then writes the final packet ID to the doorbell. The queue is persistent per process/GPU context; graph generations replace only the executable while the ROCr queue remains alive.
6. **Keep ordering conservative first.** The initial tape uses a system acquire at the HIP/HSA boundary, a compute-idle event plus conservative same-agent global acquire/writeback/invalidate at producer-consumer edges, and a final `CS_PARTIAL_FLUSH` before completion. Narrower boundaries are a separate measured change.

## Why it fits the hardware and the model

On gfx1100, a decode graph is long, mostly serial, and latency-bound at small physical widths. HIP graph replay already removes host launch calls, but the driver still walks and submits the graph's packets. Retaining the exact register stream turns replay into one small queue packet while preserving the exact JIT code, launch geometry, kernargs and dependency order. Because the path is bound to one graph topology, DSO/HSACO set, kernarg bytes, geometry and device identity, it cannot silently reinterpret a different model, shape or device.

The measured win grows when the GPU is waiting on submission rather than math: the clean replay improvement was 7.10% at c1, 6.63% at c2, 4.13% at c4 and 2.47% at c8. That is why a production default is scoped by measured replay window and physical width rather than enabled globally.

## Results

| Workload (W7900 / gfx1100) | HIP graph | Retained PM4 | Result |
| --- | ---: | ---: | --- |
| Qwen3.6-35B-A3B UD-Q4_K_M p512/d128, 627-node graph | 92.812 tok/s | 100.357 tok/s | +8.13%, exact logits/tokens |
| Same model, clean p512/d128 one-warmup/five-round | 10.747 ms/token, 93.046 tok/s | 10.027 ms/token, 99.727 tok/s | -6.70% wall, exact state/logits |
| Same model, physical c2 | 14.584 ms/step | 13.618 ms/step | -6.63%, 5/5 paired |
| Same model, physical c4 | 20.235 ms/step | 19.400 ms/step | -4.13%, 5/5 paired |
| Same model, physical c8 | 31.005 ms/step | 30.240 ms/step | -2.47%, 5/5 paired |

A direct-AQL oracle that emits one architected AQL dispatch per node is slower than PM4 (11.460 ms/token versus 10.027 ms/token), isolating the retained-tape benefit from the direct-queue benefit. Capture is the cost: the initial PM4 capture was about 192 ms versus 46 ms for a HIP graph, with break-even around 200 decode tokens on that graph; setup work later cut capture to about 76 ms with a warm DSO cache.

## Tradeoffs and pitfalls

- **Scoped default, not a global replacement.** The automatic package policy selects PM4 only for measured graph scopes and replay windows above conservative break-even thresholds (for the measured Qwen3.6 package, 160/64/96/80 steps for physical c1/c2/c4/c8). Short windows, unknown identities, multi-step tapes and unregistered architectures keep HIP graph.
- **Fail closed before submit; fail stop after submit.** Unsupported nodes, metadata, hidden args, scratch, symbols, register state or target IDs reject instantiation. Once a PM4 executable has submitted, a timeout, queue error or generation mismatch quarantines that executable/context; it never silently runs a native shadow graph or retries after mutation.
- **Capture-time optimization matters for short requests.** Inspection, DSO parsing and per-node HSA allocations dominated initial capture. Caching immutable kernel metadata by function pointer, slab-allocating kernargs and identity-checking DSO reuse brought cold capture close to HIP graph; see [pm4-capture-metadata-kernarg-slab](<./pm4-capture-metadata-kernarg-slab.md>).
- **Profiler attribution changes.** `rocprofv3` does not decode nested dispatches inside the vendor-AQL indirect buffer, so device attribution needs direct-AQL tracing or retained timestamps rather than an assumed zero kernel sum.
- **The lifecycle reproducer is part of the contract.** Queue ownership, retired-after-submit cancellation, durable pre-submit records and final resource drain are tested independently; reset-prone submit/recreate stress remains a separate optional risk lane.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine>), [Citation 2](<https://github.com/shisa-ai/hipEngine/blob/main/docs/reference/PM4.md>)

## Related techniques

- [CUDA/HIP graph capture of the whole decode step, one graph per step shape](<./cuda-graph-per-decode-step-shape.md>)
- [Host launch-bound step diagnosis](<../methodology/host-launch-bound-diagnosis.md>)
- [Measured hardware fixed-cost constant tables (launch, graph node, latency, bandwidth)](<../methodology/hardware-fixed-cost-constant-tables.md>)
- [PM4 tape register-state elision](<./pm4-tape-register-state-elision.md>)
- [Scoped local-cache acquire in retained PM4 dependency barriers](<./pm4-local-cache-acquire-scope.md>)
- [Caching graph inspection metadata, kernargs and DSO identity for PM4 capture](<./pm4-capture-metadata-kernarg-slab.md>)
- [Deferring route provenance and proof serialization outside replay](<../serving-system/defer-route-provenance-outside-replay.md>)
- [MI300-class XCD L2 non-coherence and agent-scope fence cost](<../low-level-gpu/amd-xcd-l2-coherence-and-fence-cost.md>)

<!-- END GENERATED REFERENCES -->
