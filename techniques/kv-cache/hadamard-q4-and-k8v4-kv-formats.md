---
id: hadamard-q4-and-k8v4-kv-formats
name: Hadamard-rotated 4-bit KV (q4_0) and asymmetric K8V4 (8-bit keys, rotated 4-bit values)
category: kv-cache
secondary_categories:
  - numerics
  - moe
summary: Strata offers int8 KV by default, q4_0 KV that rotates K and V with an orthonormal
  256-point Walsh-Hadamard before ggml q4_0 rounding (576 B vs 1,056 B per cell), and K8V4, which
  keeps keys at int8 and stores only values as rotated q4_0 (23% less than int8), spending the freed
  VRAM on expert-cache slots.
hardware:
  - RTX 3090 (sm_86)
  - RTX 2060 SUPER 8 GB
  - consumer NVIDIA sm_60-sm_121
  - AMD HIP gfx11/gfx12
hardware_features:
  - CUDA fast Walsh-Hadamard transform over 256-float rows
model_features:
  - 12 QSA full-attention layers in a hybrid MoE
  - 2 KV heads x head_dim 256
  - VRAM shared between KV and the expert cache
models:
  - Qwen3.8-Flash-Next
  - Qwen3.8 Coder
bottleneck: VRAM capacity
related:
  - metal4-register-fwht256-k8v5-qh4-kv-nax-prefill
  - hadamard-lloyd-max-3bit-kv-codec
  - kvarn-variance-normalized-kv
  - int8-per-token-head-kv-cache
  - llamacpp-mixed-kv-types-cpu-fallback
  - kv-streaming-resident-window
  - elastic-kv-shared-with-expert-cache
  - hadamard-128-expert-rotation
projects:
  - project: other:strata
    status: opt-in
    date: 2026-09-27
    result: "q4_0 (Strata 0.1.8, bench 2026-09-27): ~4% faster at 128K, PPL +8-12% on long documents,
      needles pass. k8v4 (0.1.25, RTX 3090, Coder, 198K context): output 85 -> 99 tok/s, same
      needles, prompts 2-5% slower"
lineage:
  origin: "Strata engine by Niko1221 (@coldniko), MIT. The rotated q4_0 KV came in Strata PR #21 by
    code-martin. Hadamard rotation before low-bit rounding is the QuaRot / QuIP# incoherence idea;
    q4_0 is ggml's block format."
  credit:
    - Niko1221 / @coldniko (Strata)
    - "code-martin (Strata PR #21)"
    - ggml / llama.cpp (q4_0 block format)
    - Ashkboos et al. (QuaRot)
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2404.00456
    - https://github.com/Niko1221/Strata
---

## What it does

In Strata, a consumer MoE engine, KV memory and the GPU expert cache compete for the same VRAM: every byte of KV
saved is another resident expert slot, and fewer expert misses means faster decode. Strata ships three KV formats
for the 12 full-attention (QSA) layers of Qwen3.8-Flash-Next:

| Flag | K | V | Bytes per cell (one token, one layer, 2 KV heads) |
|---|---|---|---|
| `--kv int8` (default) | int8 + scale per 64 | int8 + scale per 64 | 1,056 |
| `--kv q4_0` | rotated q4_0 | rotated q4_0 | 576 |
| `--kv k8v4` | int8 + scale per 64 | rotated q4_0 | ~816 (23% less than int8) |

The byte counts for int8 and q4_0 are from `kv_q4.hpp`; the K8V4 figure follows from them (528 B of int8 keys
plus 288 B of q4_0 values) and matches the documented 23%.

## How it works

**q4_0 with rotation.** Before quantization each K and V head vector (256 dims) is multiplied by the orthonormal
256-point Hadamard matrix H, computed by `fwht256_cuda` (fast Walsh-Hadamard, scale 1/16, its own inverse). The
rotated vector is stored in ggml's `block_q4_0`: blocks of 32 values, each an fp16 scale plus 16 bytes of 4-bit
codes (element j in the low nibble of `qs[j]`, j+16 in the high nibble), 18 bytes per block, 144 bytes per head.
The query is rotated the same way so `<Hq, Hk> = <q, k>` and the scores are unchanged; the attention output, a mix
of rotated values, is rotated back with H once. In the source's words: "The rotation spreads a head's outlier
channels over all 256 dimensions, which is what makes 4 bits usable." Only the 4-bit rounding is lossy. Decode
gathers the selected cells into FP16 scratch (`kv_gather_q4_step`, still rotated) for the attention kernel. With KV
streaming (`--kv-resident`) the codes live in the host copy and resident slots use the same block granule, so the
two options combine.

**K8V4.** Keys stay int8 (unrotated), values are rotated q4_0. The design rests on keys being more sensitive than
values: key errors change which tokens get attention weight (through the softmax exponent), while value errors are
averaged over many tokens by the attention weights. Since K is not rotated, the query needs no rotation; only the
output needs the inverse H because V was rotated.

## Why it fits the hardware and the model

The hybrid has only 12 KV layers with 2 KV heads, so KV is small per token, but at 128K-262K context on a 24 GB card
it is still several GB that could hold experts instead. Hadamard rotation costs one O(n log n) transform per
appended vector and one per query/output, cheap next to an MoE layer. The 256-dim head is a power of two, which the
fast transform needs.

## Results

| Format | Conditions | Result |
|---|---|---|
| q4_0 | Strata 0.1.8, 128K context (`docs/bench-results/2026-09-27-kv-q4`) | about 4% faster; perplexity +8-12% on long documents; needle tests still pass (setup asks before using it above 8K) |
| k8v4 | Strata 0.1.25, RTX 3090, Coder model, 198K context | 85 -> 99 tok/s output (more experts fit), same needle results, prompts 2-5% slower |
| k8v4 | RTX 2060 SUPER 8 GB, 128K | "+780 expert slots over resident K8V4" (DETAILS.md wording; the comparison arm is not spelled out further) |
| k8v4 | long documents | more precise than q4_0 (no number published) |

## Tradeoffs and pitfalls

- q4_0 KV costs 8-12% perplexity on long documents even with rotation; needle tests passing is not evidence of
  quality. Strata's setup asks before enabling it above 8K context.
- K8V4 prompts are 2-5% slower (two formats, two code paths).
- Strata's conversation snapshot code rejects hybrid K8V4 as a ring and needs distinct format flags; snapshot format
  3 identifies K8V4 and must never be passed to the block movers. Mixed formats multiply the cases every KV mover
  and snapshot path must handle.
- Strata later added a third rotated variant, rotated INT8 K/V (`STRATA_KV_ROT=1`, Strata #293), which the
  snapshot code tags as its own format (+16) because rotated bytes mean nothing to a state that does not rotate.
- In llama.cpp, mixing K and V cache types silently falls back to CPU attention (separate page); Strata's custom
  kernels avoid that.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [QuaRot: Outlier-Free 4-Bit Inference in Rotated LLMs](<https://arxiv.org/abs/2404.00456>)
- [Niko1221/Strata](<https://github.com/Niko1221/Strata>)

## Related techniques

- [Zero-barrier register-resident Hadamard-256 K8V5 / QH4 KV cache with compressed-KV Metal 4.1 NAX prefill](<./metal4-register-fwht256-k8v5-qh4-kv-nax-prefill.md>)
- [3-bit KV codec: signed Hadamard rotation + Lloyd-Max centroids with BF16 recent-token ring](<./hadamard-lloyd-max-3bit-kv-codec.md>)
- [KVarN KV cache: Hadamard rotation + iterative variance normalization, 4-bit keys / 2-bit values](<./kvarn-variance-normalized-kv.md>)
- [INT8 KV cache with one scale per (position, head), chosen over NVFP4 by teacher KL](<./int8-per-token-head-kv-cache.md>)
- [llama.cpp mixed K/V cache types silently fall back to CPU attention](<./llamacpp-mixed-kv-types-cpu-fallback.md>)
- [KV streaming: full KV in host RAM with only the attended window resident in VRAM](<../offload-memory/kv-streaming-resident-window.md>)
- [Elastic KV that grows into VRAM on demand while the expert cache returns slots](<../offload-memory/elastic-kv-shared-with-expert-cache.md>)
- [128-block Hadamard rotation of routed experts with online activation rotation](<../quant-weights/hadamard-128-expert-rotation.md>)

<!-- END GENERATED REFERENCES -->
