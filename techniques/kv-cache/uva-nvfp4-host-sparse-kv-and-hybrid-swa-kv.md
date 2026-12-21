---
id: uva-nvfp4-host-sparse-kv-and-hybrid-swa-kv
name: Zero-copy PCIe UVA NVFP4 host KV for sparse attention and hybrid SWA-BF16 / global-NVFP4 KV
category: kv-cache
secondary_categories:
  - offload-memory
  - attention-kernels
summary: "In sparse-attention models (Qwen4 QSA, Mistral 5 DSA), keeping only the compact FP8 indexer keys in VRAM (0.625 KiB/tok on Qwen4, 132 B/tok/layer on Mistral 5) while storing block-16/32 NVFP4 K/V rows in pinned device-mapped host RAM (HostMapped / UVA) bounds per-step PCIe traffic to a constant ~10.6-21.25 MiB from 64K to 1M tokens (< 0.2 ms on PCIe Gen5 x16), unlocking 512K context on 95B Mistral 5 at 184.3 tok/s (0.05% delta vs 128K) and 10.63M pooled tokens across 64 Qwen4 streams on one 32 GB RTX 5090 (GPQA-Diamond 175/198 = 88.38%, 0 loops). For dense hybrid SWA+Global models (Muse Glimmer 30B), keeping fixed SWA rings in exact BF16 while compressing only unbounded global NoPE layers to unit-scale NVFP4 fits 1M context + vision inside <= 22 GiB on an RTX 4090."
hardware:
  - NVIDIA GeForce RTX 5090 (sm_120a)
  - NVIDIA GeForce RTX 4090 (sm_89)
hardware_features:
  - CUDA UVA device-mapped pinned host memory (HostMapped)
  - PCIe Gen5 x16
  - CUDA VMM paged KV pools
  - 4-instruction prmt E2M1 -> E4M3 unpack
model_features:
  - sparse attention with top-2048 indexer (Qwen4 QSA 10/40 layers, Mistral 5 DSA)
  - hybrid sliding-window + global NoPE attention (Muse Glimmer 1.5 30B, 52L SWA-2048 + Global)
models:
  - Qwen4-35B-A3B
  - Mistral-5-Nano-95B-A7B
  - Muse-Glimmer-1.5-30B
bottleneck: VRAM capacity
projects:
  - project: other:siphon
    status: default
    date: 2026-12-19
    result: "NVIDIA GeForce RTX 5090 (32 GB VRAM, 128 GB host RAM): Qwen4-35B-A3B --kv nvfp4-host (5.625 KiB/tok host RAM, 6.19 GiB at 1M ctx, delta-PPL -0.0009 vs BF16 KV) ran full 198-Q GPQA Diamond at B=64 (10.63M pooled capacity, 56.1 GiB host RSS, 31.5/32.6 GiB VRAM) at 526.6 tok/s aggregate, 175/198 (88.38%, vs 86.9% published) with 0 loops across 1.56M generated tokens; Mistral 5 / NemoChonk-Nano-95B (29.66 GiB weights) with UVA Nvfp4Host ran 512K context at 184.27 tok/s plain / 188.10 tok/s 3-tok MTP vs 184.36 / 188.11 tok/s at 128K."
  - project: other:siphon
    status: default
    date: 2026-12-19
    result: "Muse Glimmer 1.5 30B (52L hybrid SWA-2048 + Global NoPE) with hybrid SWA-BF16 / global-NVFP4 KV: fits 1M context + vision inside <= 22 GiB VRAM on NVIDIA GeForce RTX 4090 (24 GB, 56.4 tok/s plain / 238-401 tok/s DFlash-2) and 1M-3.5M context on RTX 5090 (32 GB, 97.2 tok/s plain / 406-576 tok/s DFlash-2)."
lineage:
  origin: "Extends NVFP4 KV cache storage (Qwen4 KV QAT) and zero-copy UVA host gathers (previously applied to token embeddings) to sparse-attention KV pools and hybrid SWA-BF16 / global-NVFP4 attention in Siphon."
  credit:
    - "Siphon contributors"
    - "Qwen team (QSA sparse attention and NVFP4 KV QAT)"
  source_urls:
    - https://github.com/hxyulin/siphon-engine
    - https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4
    - https://huggingface.co/hxyulin/NemoChonk-Nano-95B-A7B-Siphon-5090
    - https://huggingface.co/hxyulin/NemoChonk-Nano-95B-A7B-Siphon-5090-1M
  confidence: high
related:
  - nvfp4-qat-matched-kv-cache
  - model-native-fp4-compressed-kv-storage
  - swa-kv-pool-ratio-sizing
  - token-embedding-in-host-ram-uva
  - sparse-indexer-topk-selection
  - absvq-hadamard-vector-quant-analytical-ldlq
---

## What it does

Offloading dense KV cache to host RAM over PCIe UVA usually collapses decode throughput because every decode step must stream the entire context length across PCIe. Two architectural patterns break that barrier and fit 512K to 1M+ token contexts inside 24-32 GB consumer GPUs at near-resident speed:

1. **Zero-copy PCIe UVA `Nvfp4Host` KV for sparse-attention models (Qwen4 QSA, Mistral 5 DSA):** Keep only the compact FP8 compressed indexer keys in GPU VRAM while storing NVFP4-quantized K and V rows in pinned, device-mapped host RAM (`HostMapped`). Because sparse attention only fetches the top-2,048 selected token rows per layer regardless of total history length, per-step PCIe traffic stays strictly **constant from 64K to 1M tokens** (`~10.6-21.25 MiB/step`, `< 0.2 ms` on PCIe Gen5 x16).
2. **Hybrid SWA-BF16 / Global-NVFP4 KV for dense SWA+Global models (Muse Glimmer 1.5 30B):** Keep bounded sliding-window rings (`window + SWA_RING_EXTRA`) in exact `BF16` while storing only the unbounded global NoPE layers (`head_dim = 128`) in unit-scale `NVFP4`, preserving full precision on local attention while shrinking context-proportional VRAM by ~3.5x so `1M` context + vision fits inside `<= 22 GiB` on a 24 GB RTX 4090.

## How it works

### 1. Bounded-PCIe UVA `Nvfp4Host` KV for sparse attention

- **VRAM / Host-RAM split:**
  - **Qwen4-35B-A3B** (10 QSA layers, 2 KV heads x 256 dim, top-2,048 selection):
    - `--kv fp8-host`: `10.625 KiB/tok` pinned host K/V + `0.625 KiB/tok` GPU FP8 indexer keys. Once filled context exceeds 2,048 tokens, each plain decode step reads a constant `21.25 MiB` over PCIe across the 10 QSA layers regardless of whether context is 64K or 1M.
    - `--kv nvfp4-host` (group-32 NVFP4 with 4-instruction `prmt` bit-exact `E2M1 -> E4M3` unpack): halves host KV RAM and PCIe traffic to **`5.625 KiB/tok`** (`6.19 GiB` host RAM at 1M context; `~10.6 MiB/step` PCIe read), measuring `delta-PPL = -0.0009` vs BF16 KV.
  - **Mistral 5 / NemoChonk-Nano-95B-A7B** (DSA sparse attention, `head_dim = 256`, top-2,048 selection):
    - `Mistral5KvPrecision::Nvfp4Host` allocates `k_q`, `k_s`, `v_q`, `v_s` via `HostMapped` (`0 B` VRAM for K/V, `320 B/tok/layer` in host RAM) while keeping compact FP8 indexer keys (`132 B/tok/layer`) in VRAM (or falling back to `Int4` / `Fp8Host` indexer when free VRAM is tight). Auto-selected at load time whenever free VRAM cannot hold on-GPU NVFP4 KV + 512 MiB headroom.
- **Zero-copy kernel gather:** Attention kernels receive the UVA device pointer directly and gather only the 2,048 top-k indices chosen by the GPU indexer, avoiding any explicit H2D staging copy or host synchronization inside CUDA graphs.

### 2. Hybrid SWA-BF16 / Global-NVFP4 KV for SWA+Global hybrids

- In `GenericDecoderEngine` (`is_layer_nvfp4_kv`), requesting `--kv nvfp4` applies unit-scale `NVFP4` KV compression **only** to unbounded global NoPE `head_dim = 128` attention layers (`window == None`), while every sliding-window layer (`window == Some(2048)`) remains in exact `BF16` inside a fixed-capacity ring buffer (`window + SWA_RING_EXTRA`).
- Because SWA layers have constant memory cost independent of sequence length, keeping them in `BF16` costs only tens of megabytes while avoiding quantization noise on every recent token; compressing the linearly-growing global layers cuts total 1M-context KV memory enough to coexist with a 30B NVFP4 model and vision tower inside a 24 GB card.

## Results

### Qwen4-35B-A3B (`siphon bench` & `siphon serve`, 1x RTX 5090 32 GB, 128 GB RAM)

| Mode & KV Config | Reserved Capacity | Filled Context | Plain Decode | Speculative / Aggregate | Quality / Footprint |
|---|---:|---:|---:|---:|---|
| GPU FP8 KV (`--weights nvfp4`) | 1,048,576 | Short prompt | 503.2 tok/s | — | 29.73 GiB pool, 0.30 GiB free |
| Host FP8 UVA (`--kv fp8-host`) | 1,048,576 | Short prompt | 479.8 tok/s (-4.6%) | 919.8 tok/s MTP | 10.625 KiB/tok host + 0.625 KiB/tok GPU |
| GPU FP8 KV | 135,168 | 128K filled | 418.6 tok/s | — | — |
| Host FP8 UVA (`--kv fp8-host`) | 1,048,576 | 128K filled | 337.4 tok/s | 575.1 tok/s MTP | 9.96 GiB VRAM free |
| Host FP8 UVA (`B=128`) | 2,097,152 (128 x 16K) | — | — | 4,814 tok/s agg (37.6/stream) | 5.86 GiB VRAM free |
| **Host NVFP4 UVA (`--kv nvfp4-host`, `B=64`)** | **10.63M pooled** | **GPQA Diamond (198 Q, up to 64K)** | — | **526.6 tok/s agg (batched MTP K=3)** | **`175/198` (88.38%, vs 86.9% pub.), 0 loops across 1.56M gen tok, 56.1 GiB host RSS, 31.5/32.6 GiB VRAM** |

### Mistral 5 / NemoChonk-Nano-95B-A7B (`5090-maxq-v3-g256`, 29.66 GiB weights on 1x RTX 5090 32 GB)

| Context Capacity (UVA `Nvfp4Host` KV) | Cold Load | Plain Decode | 3-Token MTP Decode | Parity |
|---|---:|---:|---:|---|
| 128K (`131,072`) | 1.88 s | 184.36 tok/s | 188.11 tok/s (2.08 tok/rd) | 100% bit-identical |
| **512K (`524,288`)** | **1.90 s** | **184.27 tok/s (-0.05%)** | **188.10 tok/s (2.08 tok/rd)** | **100% bit-identical** |

### Muse Glimmer 1.5 30B (Hybrid SWA-BF16 / Global-NVFP4 KV)

- **RTX 4090 (24 GB, `sm_89`):** `1M` context + vision fits inside `<= 22 GiB` VRAM; `56.4 tok/s` plain, `238-401 tok/s` DFlash-2, `1,967 tok/s` prefill at 22K.
- **RTX 5090 (32 GB, `sm_120a`):** `1M-3.5M` context; `97.2 tok/s` plain, `406-576 tok/s` DFlash-2, `723 tok/s` (`B=8`).

## Tradeoffs and pitfalls

- **Only use UVA host KV when attention is sparse:** On dense full-attention layers, zero-copy UVA reads every token over PCIe on every decode step and becomes PCIe-bound linearly in context length. Sparse top-k selection (2,048 tokens) is what caps the PCIe payload to a constant ~10-21 MiB/step.
- **Indexer scan still scales with context:** Even though K/V PCIe bytes saturate at 2,048 selected rows, the GPU indexer still scores all filled positions (which accounts for the 479.8 -> 337.4 tok/s drop from short prompt to 128K filled on Qwen4). Keep indexer keys in FP8 in VRAM whenever space allows.
- **Reserve host RAM headroom for pinned pools:** Pinned `HostMapped` memory cannot be swapped. Budget pinned KV from Linux `MemAvailable` minus `max(25% available, 4 GiB)` so the OS and page cache do not thrash under multi-stream load (e.g., ~92 GiB usable on a 128 GB host = ~8.39M FP8 positions or ~16M NVFP4 positions).
- **Exact SWA ring sizing for multi-token verify:** Size fixed BF16 SWA rings to `window + SWA_RING_EXTRA` (not just `window`) so speculative verify rounds and prefix snapshots do not overwrite live window entries before rollback completes.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [hxyulin/siphon-engine](<https://github.com/hxyulin/siphon-engine>)
- [RadixArk/Qwen4-35B-A3B-NVFP4](<https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4>)
- [hxyulin/NemoChonk-Nano-95B-A7B-Siphon-5090](<https://huggingface.co/hxyulin/NemoChonk-Nano-95B-A7B-Siphon-5090>)
- [hxyulin/NemoChonk-Nano-95B-A7B-Siphon-5090-1M](<https://huggingface.co/hxyulin/NemoChonk-Nano-95B-A7B-Siphon-5090-1M>)

## Related techniques

- [NVFP4 (E2M1 block-16 + scale) KV cache matched to the model's KV QAT](<./nvfp4-qat-matched-kv-cache.md>)
- [Exact packed FP4 storage of model-native compressed KV rows and indexer keys](<./model-native-fp4-compressed-kv-storage.md>)
- [Shrink the sliding-window KV pool ratio in hybrid SWA/full-attention models](<./swa-kv-pool-ratio-sizing.md>)
- [Token embedding table in pinned host RAM read via UVA / zero-copy](<../offload-memory/token-embedding-in-host-ram-uva.md>)
- [GPU top-k selection for the sparse-attention indexer](<../attention-kernels/sparse-indexer-topk-selection.md>)
- [Universal Gaussian AbsVQ (H_256 + |N(0,1)|^d LUTs) with calibration-free ||W1||^4 and Full-768 Sigma_lat + GH^0.5 Block-LDLQ](<../quant-weights/absvq-hadamard-vector-quant-analytical-ldlq.md>)

<!-- END GENERATED REFERENCES -->
