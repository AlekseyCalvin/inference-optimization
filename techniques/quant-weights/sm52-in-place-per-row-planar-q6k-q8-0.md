---
id: sm52-in-place-per-row-planar-q6k-q8-0
name: In-place per-row planar Q6_K and Q8_0 repacking with lock-free seqlock buffer registry
category: quant-weights
secondary_categories:
  - gemm-gemv
  - low-level-gpu
summary: Repack ggml Q6_K and Q8_0 weight tensors in-place per row at upload so each row preserves
  its exact byte stride (compatible with GGML_OP_VIEW slices and requiring zero extra VRAM) while
  separating quantized payloads and scales into 16-byte-aligned row planes for coalesced LDG.E.128
  loads across MMVQ, native planar MMQ, and dequantize kernels. Guard the planar tensor registry
  with a lock-free seqlock buffer-ownership filter and sorted O(log N) lookup to avoid mutex
  contention on high-frequency KV/SSM checkpoint transfers.
hardware:
  - "GTX TITAN X (Maxwell, sm_52)"
  - "3x GTX TITAN X (Maxwell, sm_52)"
  - "4x GTX TITAN X (Maxwell, sm_52)"
hardware_features:
  - 128-bit coalesced global loads (LDG.E.128 / uint4)
  - zero-extra-VRAM in-place weight repacking
  - lock-free seqlock buffer filter
model_features:
  - Q6_K large-vocab LM heads (248K) and truncated draft heads (40K)
  - Q8_0 dense projections (attention, GDN, hyper-connections, shared experts)
models:
  - Qwen4-35B-A3B
bottleneck: memory bandwidth
related:
  - q8-0-planar-dp4a-gemv
  - sm52-warps-per-row-hoisted-q8-0-mmvq
  - sm52-ptx-dp4a-and-hybrid-mmq
projects:
  - project: "other:sm52-llama-cpp"
    status: adopted
    date: 2026-12-10
    result: "3x GTX TITAN X (sm_52), Qwen4-35B-A3B UD-Q4_K_XL (repack_q6=2, repack_q8=412,
      unrepack=0, 0 extra VRAM): Planar Q6_K hit 300 GB/s (+13.5% on 248K n=3, +15.4% on 40K
      output_mtp); batched 2-row Planar Q6_K for n=5..8 added +23.9% full (5.34 -> 4.31 ms at n=6)
      and +22.2% on 62K 1/4 shards (1.31 -> 1.07 ms), 774,252/774,252 bit-exact. Planar Q8_0
      covered all 412 dense/GDN/SSM/shexp/MTP weights (59.9% of decode bytes): -0.56 ms at n=3,
      -0.71 ms at n=4, -3.63 ms at n=32 via native planar MMQ; replacing mutex-locked linear
      registry scan with lock-free seqlock buffer filter + O(log N) lookup turned a +65 ms
      checkpoint prefill regression into +11.2% pp52 and +5.5% pp86, 32/32 adversarial tests and
      compute-sanitizer memcheck 0 errors"
lineage:
  origin: "In-place row-stride-preserving planar Q6_K/Q8_0 layout, native planar MMQ, and
    seqlock registry filter built and verified on GTX TITAN X (GM200, sm_52) in llama.cpp."
  credit:
    - "Aviv Sinai (@avivsinai)"
  confidence: high
  source_urls:
    - "https://github.com/ggml-org/llama.cpp"
    - "https://github.com/avivsinai/llama.cpp"
---

## What it does

Standard `ggml` quantized blocks interleave metadata and quantized payload inside each small block (`Q8_0`: 2 B `fp16` scale + 32 B `int8` quants = 34 B; `Q6_K`: 128 B `ql` + 64 B `qh` + 16 B `scales` + 2 B `d` = 210 B). Neither stride is 16-byte aligned, forcing split scalar/64-bit loads on every warp iteration.

Whole-matrix planar repacking (separating quants `[N, K]` and scales `[N, K/32]` into two separate buffers; see [q8-0-planar-dp4a-gemv](<../gemm-gemv/q8-0-planar-dp4a-gemv.md>)) requires extra staging memory and breaks tensor views (`GGML_OP_VIEW`) that index arbitrary row slices by `row * row_bytes`.

**Per-row in-place planar repacking** rearranges each row independently inside its existing allocation (`row_bytes` unchanged, zero extra VRAM):

- **Per-row `Q8_0` (`ne0 % 1024 == 0` or `ne0 >= 256`, multiple of 128):** Within each row of `nb = ne0 / 32` blocks, pack all `ne0` `int8` quants contiguously at offset `0` (16-byte aligned), followed by all `nb` `fp16` scales at offset `ne0`. Every `uint4` (`LDG.E.128`) load pulls 16 contiguous `int8` weights with zero unaligned splits.
- **Per-row `Q6_K` (`ne0 % 1024 == 0`):** Within each row of `nb = ne0 / 256` superblocks, pack `ql` (`128 * nb` B), `qh` (`64 * nb` B), `scales` (`16 * nb` B), and `d` (`2 * nb` B) into four contiguous 16-byte-aligned row planes.
- **Batched `n=5..8` Planar `Q6_K`:** For `n=1..4` a streaming kernel maximizes memory bandwidth (`300 GB/s`); for `n=5..8` (speculative verify or multi-slot `-np 2`), a 2-row batched variant amortizes activation loads and inline-PTX `PRMT` CSE across two rows per warp.
- **Native planar MMQ and vectorized dequantize:** Small-batch `MMQ` (`n <= 64`) and `dequantize_block_q8_0_planar` (vectorized `uint16 -> float2` loads) read the planar layout directly, so repacked weights never need on-the-fly unrepacking (`unrepack=0`).

## Lock-free seqlock buffer-ownership filter

Tracking which weight tensors have been repacked requires intercepting `ggml_backend_buffer` `get_tensor` / `set_tensor` (in case a caller reads weights back). A naive mutex-guarded scan over 412 planar entries runs on **every** KV-cache and SSM checkpoint `get_tensor`/`set_tensor` transfer (`--ctx-checkpoints`), plus an unconditional `cudaStreamSynchronize` in `set_tensor`, causing a measured **`+65 ms` prefill regression**.

Fixing it requires two pieces:
1. A **lock-free seqlock buffer-ownership filter** (`sm52_buffer_has_planar(buf)`) that rejects non-weight buffers (KV cache, SSM state, compute buffers) in a few nanoseconds with zero locks or syscalls.
2. A **sorted `O(log N)` address lookup** only for buffers known to contain planar weights, with conditional stream sync only when a planar tensor is actually touched.

## Measured results

On 3x GTX TITAN X (`sm_52`), `Qwen4-35B-A3B UD-Q4_K_XL` (`repack_q6=2`, `repack_q8=412`, `unrepack=0`, 0 B extra VRAM):

- **Planar `Q6_K`:** `300 GB/s` sustained (`+13.5%` on `248K n=3`, `+15.4%` on `40K output_mtp`). Adding the 2-row batched kernel for `n=5..8` improved `n=6` full 248K from `5.34 -> 4.31 ms` (`+23.9%`) and `62K` 1/4 shard from `1.31 -> 1.07 ms` (`+22.2%`), `774,252/774,252` bit-exact (`0.0` diff).
- **Planar `Q8_0`:** Covered all 412 dense/GDN/SSM/shexp/MTP weights (`59.9%` of decode bytes): `-0.56 ms` at `n=3`, `-0.71 ms` at `n=4`, `-3.63 ms` at `n=32` native planar MMQ; after replacing the mutex scan with the seqlock filter, turned `+65 ms` prefill regression into `+11.2%` `pp52` and `+5.5%` `pp86`.
- **Verification:** `32/32` adversarial planar tests + `compute-sanitizer --tool memcheck` 0 errors.

## Tradeoffs and pitfalls

- **Row-alignment constraint:** Per-row repacking only achieves 16-byte alignment when `row_bytes % 16 == 0`. For `Q6_K` with `ne0 = 512` (e.g., `ffn_down_exps` in MoE models), `row_bytes = 420` (`420 % 16 == 4`), so per-row repacking cannot align individual rows; those tensors require per-4-row (`1,680 B`) or per-expert planar repacking instead.
- **Registry overhead on non-weight transfers:** Any linear search or mutex lock in `ggml_backend_buffer` `get_tensor`/`set_tensor` sits on the hot path of KV/SSM prompt-cache checkpointing. Always short-circuit non-weight buffers lock-free.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [ggml-org/llama.cpp](<https://github.com/ggml-org/llama.cpp>)
- [avivsinai/llama.cpp](<https://github.com/avivsinai/llama.cpp>)

## Related techniques

- [Planar repacked Q8_0 decode GEMV with int8 activations and dp4a](<../gemm-gemv/q8-0-planar-dp4a-gemv.md>)
- [Multi-warp-per-row (WPR) quantized MMVQ and 2-phase hoisted Q8_0 small-batch decode on sm_52](<../gemm-gemv/sm52-warps-per-row-hoisted-q8-0-mmvq.md>)
- [8-instruction inline PTX dp4a emulation and hybrid MMQ/cuBLAS dispatch on sm_52](<../low-level-gpu/sm52-ptx-dp4a-and-hybrid-mmq.md>)

<!-- END GENERATED REFERENCES -->
