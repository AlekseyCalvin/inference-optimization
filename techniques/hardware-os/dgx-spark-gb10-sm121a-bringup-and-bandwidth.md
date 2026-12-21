---
id: dgx-spark-gb10-sm121a-bringup-and-bandwidth
name: NVIDIA DGX Spark (GB10, sm_121a) bringup, empirical streaming bandwidth, LAN TCP PP, and cross-NUMA TP negative results
category: hardware-os
secondary_categories:
  - multi-gpu
  - low-level-gpu
summary: "Field bringup rules and empirical ceilings for NVIDIA DGX Spark (GB10, Blackwell sm_121a, aarch64 sbsa-linux, 48 SMs, 128 GiB unified LPDDR5X): compile explicitly with -gencode=arch=compute_121a,code=sm_121a on CUDA 13.0+, search targets/sbsa-linux/{lib,include/cccl}, gate off GB202-only cluster16, and fall back to /proc/meminfo when nvidia-smi reports [N/A] unified memory. Empirical streaming bandwidth measured 239.73 GB/s vs the 273 GB/s nominal spec (decode kernels sustaining 89.5% streaming efficiency). Same-host/LAN TCP_NODELAY pipeline parallelism adds 0.25 ms RTT (2.4-2.6% overhead) with zero KV crossing the wire; conversely, on multi-GPU hosts with SYS cross-NUMA topology (no P2P), CUDA TP falls back to HostPinned CPU-barrier AllReduce, making PP strictly faster than TP."
hardware:
  - NVIDIA DGX Spark (GB10, sm_121a)
  - multi-GPU NVIDIA CUDA hosts (SYS cross-NUMA without P2P)
hardware_features:
  - Blackwell sm_121a (48 SMs, 24 MiB L2, 99 KiB SMEM/blk, native FP4/FP8 MMA, TMA, PDL)
  - 128 GiB unified LPDDR5X (273 GB/s nominal, 239.73 GB/s empirical)
  - aarch64 sbsa-linux CUDA 13.0+ toolchain
  - TCP_NODELAY binary pipeline transport with optional FP8 wire compression
  - P2P one-shot AllReduce vs HostPinned fallback
model_features:
  - generic decoder and hybrid SWA/Mamba-2 architectures with worker-local prefix snapshots
models:
  - GenericDecoderEngine models (Llama 3, Qwen 3, Gemma 3, Muse-Glimmer-1.5-30B, Nemotron-H)
bottleneck: memory bandwidth
projects:
  - project: other:siphon
    status: default
    date: 2026-12-20
    result: "NVIDIA DGX Spark (GB10, sm_121a, aarch64): empirical streaming bandwidth 239.73 GB/s vs 273 GB/s nominal spec (87.8% of spec), with decode kernels reaching 89.5% streaming efficiency; same-host LAN TCP_NODELAY PP measured 0.25 ms RTT (2.4-2.6% end-to-end overhead) with worker-local SWA/Mamba snapshots; on SYS cross-NUMA multi-GPU hosts without P2P, CUDA TP automatically fell back to HostPinned CPU-barrier AllReduce (rejected vs PP for decode latency)."
  - project: other:laminar
    status: default
    date: 2026-12-20
    result: "Added first-class dgx-spark (CudaSm121a) target preset (48 SMs, 24 MiB L2, cluster16=false, unified_memory=true, 115 GiB usable of 128 GiB) and targets/sbsa-linux NVRTC/include discovery; verified CUDA 13.0 compilation with -gencode=arch=compute_121a,code=sm_121a."
lineage:
  origin: "Direct hardware bringup, streaming bandwidth characterization, and multi-device PP/TP topology measurements on NVIDIA DGX Spark (GB10, sm_121a) and multi-GPU Linux hosts in Siphon and Laminar."
  credit:
    - "Siphon and Laminar contributors"
    - "NVIDIA (Blackwell Compatibility Guide)"
  source_urls:
    - https://github.com/hxyulin/siphon-engine
    - https://github.com/hxyulin/laminar
    - https://docs.nvidia.com/cuda/blackwell-compatibility-guide/index.html
  confidence: high
related:
  - per-arch-native-build-targets
  - pipeline-parallel-layer-split
  - tensor-parallel-tp2-over-pcie
  - nccl-free-allreduce-via-mapped-host-memory
  - hybrid-dual-resident-pp2-prefill-tp2-decode
  - static-ptx-sass-pdl-dataflow-and-spill-audit
---

## What it does

Bringing up a Blackwell inference engine trained on desktop `sm_120a` (RTX 5090 / RTX PRO 6000) onto **NVIDIA DGX Spark (`GB10`, `sm_121a`, `aarch64`)** hits four concrete platform traps — toolchain target syntax, `sbsa-linux` library/header paths, `cluster16` incompatibilities, and `[N/A]` `nvidia-smi` memory reporting — alongside a very different roofline (`239.73 GB/s` empirical LPDDR5X vs `1,533 GB/s` GDDR7 on RTX 5090). This entry documents the exact bringup rules, measured `GB10` bandwidth ceiling, low-overhead TCP pipeline parallelism (`0.25 ms` RTT, `2.4-2.6%` overhead), and why `SYS` cross-NUMA multi-GPU hosts without P2P should prefer PP over `HostPinned` TP.

## How it works

### 1. DGX Spark (`GB10`, `sm_121a`) toolchain & runtime bringup rules

- **Explicit `compute_121a` / `sm_121a` codegen (CUDA 13.0+):** Architecture-accelerated Blackwell instructions (`mxf4nvf4`, TMA, PDL) require an exact `a`-suffixed target: `-gencode=arch=compute_121a,code=sm_121a` (or NVRTC `--gpu-architecture=sm_121a`). Relabeling an `sm_120a` cubin fails to load on `sm_121a` because `a`-suffixed SASS is non-portable across minor compute capabilities (`12.0` vs `12.1`).
- **`sbsa-linux` path discovery on `aarch64`:** Standard `lib64/` and `include/` probes miss `libnvrtc.so` and CCCL headers on ARM64 SBSA installations. Search `targets/sbsa-linux/lib`, `targets/sbsa-linux/include`, and `targets/sbsa-linux/include/cccl` alongside `lib64` / `targets/x86_64-linux`.
- **Gate off `cluster16` on `GB10`:** Although `GB10` shares the `sm_120` backend profile (native FP4/FP8 MMA, TMA, PDL, 99 KiB SMEM/blk), it has **48 SMs** and does **not** support 16-block thread-block clusters (`cluster16` is restricted to `sm_120a` GB202 parts such as RTX 5090 / RTX PRO 6000). Always force `-DSIPHON_CLUSTER16=0` on `sm_121a`.
- **Unified-memory `/proc/meminfo` fallback:** `nvidia-smi --query-gpu=memory.total,memory.free` returns `[N/A]` on unified-memory `GB10` (`NVIDIA GB10, [N/A], [N/A], ..., 12.1`). Memory planners must detect `[N/A]` and fall back to `/proc/meminfo` (128 GiB total LPDDR5X, budgeting ~115 GiB usable to leave OS headroom).

### 2. Bandwidth-aware scheduling & multi-node / multi-GPU topology

- **Empirical bandwidth ceiling:** Rather than sizing decode efficiency against the `273 GB/s` nominal LPDDR5X specification, measure the empirical streaming DRAM ceiling (`239.73 GB/s`, `87.8%` of nominal). With 48 SMs and 24 MiB L2, weight-bound decode kernels sustain **`89.5%` streaming efficiency** when sized for 48-SM wave balance and zero local spills.
- **Same-host / cross-LAN TCP Pipeline Parallelism (`TcpStageTransport`):** Partition contiguous layer ranges `[start..end)` across workers connected by a compact little-endian binary protocol over `TCP_NODELAY` sockets (`SP` magic framing, optional 2x `FP8 E4M3` activation wire compression). Every worker owns its local KV cache, SWA ring buffers, and Mamba-2 prefix snapshots (`SaveSnapshot` / `RestoreSnapshot` / `EvictSnapshot` RPCs) so **zero KV state ever crosses the network** — only the `[tokens, hidden]` boundary activation crosses once per stage cut.
- **P2P one-shot TP vs `HostPinned` fallback (negative result on `SYS` topology):** Siphon's `TpCudaComm` runs a single-launch double-buffered P2P one-shot BF16 AllReduce (16 CTAs, `st.release.sys` / `ld.acquire.sys`, `ld.global.cg` peer loads, CUDA-graph-safe) when PCIe/NVLink P2P is enabled, and automatically falls back to page-locked host staging (`PinnedBuf<u16>`) + `std::sync::Barrier` (`HostPinned`) when GPUs sit across a `SYS` cross-NUMA boundary without P2P. Because TP executes two AllReduces per transformer layer, the `HostPinned` fallback incurs per-layer D2H + CPU barrier + H2D latency that erases TP's bandwidth benefit — making Pipeline Parallelism (1 boundary hop per stage cut) strictly superior on `SYS` no-P2P topologies.

## Results

| Measurement | Hardware / Setup | Observed Result | Notes |
|---|---|---|---|
| Empirical streaming DRAM bandwidth | NVIDIA DGX Spark (`GB10`, `sm_121a`, 128 GiB LPDDR5X) | **`239.73 GB/s`** vs `273 GB/s` spec (`87.8%` of nominal) | Use `239.73 GB/s` as real decode roofline |
| Decode kernel streaming efficiency | NVIDIA DGX Spark (`GB10`, `sm_121a`, 48 SMs) | **`89.5%`** streaming efficiency | Zero-spill Laminar kernels, `cluster16 = 0` |
| Same-host / LAN `TCP_NODELAY` PP overhead | 2-stage binary PP (`TcpStageTransport`) | **`0.25 ms` RTT**, **`2.4-2.6%`** end-to-end overhead | Zero KV state on wire; worker-local snapshots |
| Cross-NUMA `SYS` TP (`HostPinned` fallback, negative result) | Multi-GPU Linux host with `SYS` topology (no P2P) | **Rejected vs PP** | Two CPU-barrier host AllReduces per layer dominate decode latency |

## Tradeoffs and pitfalls

- **`sm_120a` cubins do not run on `sm_121a`:** Even though `ptxas` schedules for `sm_120` and `sm_121` share microarchitectural structure, NVIDIA's `a`-suffixed binary compatibility contract rejects `sm_120a` cubins on `sm_121a`. Always compile or JIT per exact compute capability (`-gencode=arch=compute_121a,code=sm_121a`).
- **Do not assume `nvidia-smi` memory queries succeed on unified-memory GPUs:** Planners that treat `[N/A]` as a parse error or `0 MiB` abort on DGX Spark; fall back cleanly to `/proc/meminfo` while reserving ~10-13 GiB for Linux and page cache.
- **Check `nvidia-smi topo -m` before selecting TP vs PP:** If GPUs report `SYS` (cross-NUMA PCIe without P2P), avoid `HostPinned` TP for latency-sensitive decode and use Pipeline Parallelism (or independent Data Parallel replicas if the model fits on one GPU).
- **Zero-dependency RDMA upgrade path:** On dual DGX Spark clusters linked via 200 GbE ConnectX-7 RoCEv2, `TCP_NODELAY` PP is already within `2.4-2.6%` at `0.25 ms` RTT, and dynamic `libibverbs` (`RDMA_WRITE_WITH_IMM`) can cut inter-stage latency below `5 us` without introducing link-time RDMA dependencies.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [hxyulin/siphon-engine](<https://github.com/hxyulin/siphon-engine>)
- [hxyulin/laminar](<https://github.com/hxyulin/laminar>)
- [1. Blackwell Architecture Compatibility — Blackwell Compatibility Guide 13.5 documentation](<https://docs.nvidia.com/cuda/blackwell-compatibility-guide/index.html>)

## Related techniques

- [Per-architecture native build targets with compatibility keys](<./per-arch-native-build-targets.md>)
- [Pipeline-parallel layer split across GPUs (PP2, contiguous layer blocks)](<../multi-gpu/pipeline-parallel-layer-split.md>)
- [Tensor parallel TP=2 over PCIe without P2P (viable for a dense 27B, rejected for small-active MoE and for MLA q/o splits on x4)](<../multi-gpu/tensor-parallel-tp2-over-pcie.md>)
- [NCCL-free TP all-reduce through write-combined mapped host memory inside CUDA graphs](<../multi-gpu/nccl-free-allreduce-via-mapped-host-memory.md>)
- [Hybrid dual-resident micro-batched PP=2 prefill with seamless TP=2 decode](<../multi-gpu/hybrid-dual-resident-pp2-prefill-tp2-decode.md>)
- [Static PTX + SASS/ELF register-spill and Blackwell PDL (ACQBULK / .CONSTANT) dataflow audit](<../methodology/static-ptx-sass-pdl-dataflow-and-spill-audit.md>)

<!-- END GENERATED REFERENCES -->
