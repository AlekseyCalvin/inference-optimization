---
id: nvfp4-qat-matched-kv-cache
name: NVFP4 (E2M1 block-16 + scale) KV cache matched to the model's KV QAT
category: kv-cache
secondary_categories:
  - numerics
  - attention-kernels
summary: Store sparse-attention KV as E2M1 4-bit codes in 16-element blocks with one scale each, the
  format Qwen4 was quantization-aware trained for, decoded on Ampere with pure integer ALU ops; it
  fits 1M tokens of KV in ~6.7 GB but measured more KL than INT8 KV, so it is the long-context mode,
  not the default.
hardware:
  - "RTX 3090 (sm_86) x2: GPU0 PCIe 4.0 x16, GPU1 PCIe 3.0 x4, no P2P"
hardware_features:
  - integer bit manipulation for E2M1 -> FP16 (no FP4 hardware on sm_86)
  - __hmul2 half2 scaling
  - 128-byte coalesced uint32 warp loads
model_features:
  - NVFP4 KV QAT in Qwen4 post-training
  - QSA sparse attention in 10 of 40 layers
  - 2 KV heads x 256 head dim (GQA)
  - sparse attention indexer
models:
  - Qwen4-35B-A3B
  - Qwen3.8-Flash-Next
bottleneck: VRAM capacity
related:
  - int8-per-token-head-kv-cache
  - fp8-e4m3-kv-cache
  - nvfp4-e2m1-bf16-shift-mask-decode
  - e2m1-to-e4m3-exact-upconvert
  - model-native-fp4-compressed-kv-storage
  - split-kv-multi-query-verify-attention
  - position-bucketed-long-context-kl
  - sparse-indexer-topk-selection
projects:
  - project: q4x
    status: opt-in
    date: 2026-12-03
    result: 1M-token context allocated at 22.8 / 10.6 GiB GPU0/GPU1; Prose+Long KL 0.02431 / 95.40%
      top-1 vs INT8 KV 0.02049 / 95.88%; all-6 KL 0.19481 vs 0.14987
  - project: qfnx
    status: opt-in
    date: 2026-12-08
    result: 707 B/token/layer with the indexer ring; KL 0.01209 / 98.34% top-1 / MTP 88.50% vs q8 KV
      0.00849 / 98.56% / 89.10% (q8 stays default)
lineage:
  origin: Qwen team trained Qwen4 with NVFP4 KV QAT; vLLM's Qwen4-35B-A3B recipe documents NVFP4 KV
    (E2M1 block-16 + FP8 scale) with FP8 indexer KV. NVFP4/E2M1 itself is NVIDIA's (OCP MX) format.
    The software decode for sm_86 and the INT8-vs-NVFP4 KL comparison are q4x's.
  credit:
    - Qwen team
    - vLLM project (recipes)
    - NVIDIA (NVFP4 format)
    - the project team + Antigravity agents (q4x, qfnx)
  confidence: high
  source_urls:
    - https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4
    - https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B.md
---

## What it does

Qwen4-35B-A3B has full (sparse, "QSA") attention in only 10 of its 40 layers, with 2 KV heads of dimension 256; the
other layers are Gated DeltaNet with fixed-size state. Its post-training included quantization-aware training for an
NVFP4 KV cache, and vLLM's recipe serves it that way. q4x stores the QSA layers' K and V as NVFP4: 4-bit E2M1 values in
blocks of 16 with one scale per block. That is 0.625 bytes per element with FP16 scales, so a full 1,048,576-token
context needs about 6.7 GB (6.25 GiB) of KV across the 10 layers (FP16 would be ~21.5 GB and INT8 ~10.8 GB), which
is what lets a 1M context fit on two 24 GB RTX 3090s next to the weights. q4x's `state.rs` comment rounds this to
"~6.4 GB for full 1,048,576 context"; one harvest record's "1M tokens fit in ~10 GB" does not match the layout and is
closer to the INT8 figure. vLLM's recipe, with FP8 block scales, describes the format as 3.6x smaller than BF16.

The model being trained for the format does not make it free. On q4x's teacher-KL suites NVFP4 KV measured more error
than INT8 KV, so INT8 stays the code default and NVFP4 is the mode for long context or many sessions.

## How it works

**Encode (append kernel, `qsa.cuh`).** For each 16-element group of a 256-dim head row, compute `amax`, set the scale
`s = max(amax / 6, 1e-6)` (6 is E2M1's largest magnitude), store `s` as FP16, and quantize `x / s` to the nearest E2M1
code with fixed midpoints: magnitude code 0 below 0.25, 1 (0.5) below 0.75, 2 (1.0) below 1.25, 3 (1.5) below 1.75,
4 (2.0) below 2.5, 5 (3.0) below 3.5, 6 (4.0) below 5.0, else 7 (6.0); sign in bit 3. Two codes pack per byte (element
2i in the low nibble). A head row is 128 B of codes plus 32 B of scales.

**Decode without tables.** sm_86 has no FP4 conversion instructions, and a lookup table in constant memory serialises
when lanes hit different entries. q4x builds the FP16 bit pattern arithmetically:

```c
// m = 3-bit magnitude code (2 exponent bits, 1 mantissa bit)
mag  = (m > 1) ? (0x3800 + (m << 9)) : (m * 0x3800);   // m=1 -> 0x3800 (0.5), m=2 -> 0x3C00 (1.0) ... m=7 -> 0x4600 (6.0)
bits = ((c & 8) << 12) | mag;                           // sign to bit 15
```

Shifting m left by 9 drops E2M1's exponent and mantissa bits into FP16's exponent field (bits 10-14) and mantissa MSB
(bit 9); adding 0x3800 applies the exponent bias difference. Code 1, E2M1's only subnormal (0.5), and code 0 are
handled by the `m * 0x3800` branch, which compiles to a select. Two nibbles become one `half2`, multiplied by the block
scale with `__hmul2`.

**Attention loads.** In NVFP4 mode each warp loads a K row and a V row as 32 coalesced `uint32` words (128 B), lane
`l` handling 8 elements and scale group `l >> 1`, decodes to `half2` in registers and stores `uint4` to shared memory
for the tensor-core flash-attention tile.

**Indexer keys (qfnx).** The sparse indexer needs raw (unpooled) keys only until their group of 4 is pooled, at most 3
positions before the current step, so qfnx keeps them in a ring of `raw_cap >= max step tokens + 3` instead of a full
history. With the ring qfnx's layout is 640 B/token/layer of NVFP4 K+V plus 64 B pooled indexer keys and 3 B group
positions, 707 B/token/layer; with a full raw-key history it would be 963.

## Why it fits the hardware and the model

The model property that makes it pay is the hybrid layout: only 10 layers keep per-token KV, so per-token cost is small
to begin with, and halving it again turns a 1M context from impossible into 6-7 GB. QAT means the attention was
trained to tolerate E2M1 rounding, which keeps the loss modest compared with quantizing an untrained KV to 4 bits.

On Ampere the decode costs a few integer ops per element, which hides under memory latency in decode attention.
Hardware with native FP4 (Blackwell) would not need the bit trick; on hardware without FP16 tensor cores the decode
target would change.

## Results

| Project | Benchmark (2x RTX 3090) | NVFP4 KV | Comparison |
|---|---|---|---|
| q4x | Prose+Long KL / top-1 | 0.02431 / 95.40% | INT8 KV 0.02049 / 95.88% |
| q4x | all-6 suite KL | 0.19481 | INT8 KV 0.14987 |
| q4x | long_qsa_2304 KL / top-1 | 0.0237 / 95.48% (earlier run 0.02316 / 94.6%) | |
| q4x | 1M context allocated | 22.8 / 10.6 GiB `nvidia-smi` GPU0/GPU1, 1.2 GiB free on GPU0 | |
| q4x | README recommended config `--kv-mode nvfp4 --ctx 1048576` | 0.0194 Prose+Long KL / 95.9% top-1 overall, 323-352 tok/s live code | |
| q4x | wave-4 baseline (v0.1.2, eeec59c) | 589.9 tok/s DFlash2 at 1M context with NVFP4 KV | |
| qfnx | Qwen3.8-Flash-Next eval | KL 0.01209 / 98.34% / MTP accept 88.50% | q8 KV 0.00849 / 98.56% / 89.10% |

## Tradeoffs and pitfalls

- **QAT does not mean lossless.** Both engines measured NVFP4 KV as worse than 8-bit KV on teacher KL, so both keep
  8-bit as the default and use NVFP4 when context or session count needs the memory.
- **Scale precision.** vLLM's recipe uses FP8 block scales; q4x and qfnx store FP16 scales (0.625 B/element), even
  though some q4x notes and harvest records describe its blocks as having "FP8 scales". FP8
  scales would cut qfnx's K+V from 640 to 576 B/token/layer. The encode kernel quantizes with the f32 scale and stores
  its FP16 rounding, a tiny mismatch.
- **Rounding ties.** qfnx's test `qsa_nvfp4_append_matches_cpu_quantizer` matches codes and scales to a CPU replica
  except values exactly on a rounding boundary; count those rather than requiring bit equality.
- **RoPE precision at long context (qfnx).** RoPE angles computed in f64 differed from Hugging Face's f32 by 0.016 rad at
  position 262K; pick one convention and match the reference you score against.
- **Raw-key ring limits chunking (qfnx).** A ring of `cap + 3` forces larger prefill sub-chunks into causal pieces.
- **Top-k tie-break.** qfnx breaks indexer top-k ties toward the lower index, deterministic, unlike q4x's atomic top-k.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [RadixArk/Qwen4-35B-A3B-NVFP4](<https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4>)
- [Qwen/Qwen4-35B-A3B — vLLM serving recipe](<https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B.md>)

## Related techniques

- [INT8 KV cache with one scale per (position, head), chosen over NVFP4 by teacher KL](<./int8-per-token-head-kv-cache.md>)
- [FP8 E4M3 KV cache with per-head, per-tensor or block scaling](<./fp8-e4m3-kv-cache.md>)
- [Shift/mask E2M1 to BF16 register decode with offline nibble re-layout (DQ7 family)](<../quant-weights/nvfp4-e2m1-bf16-shift-mask-decode.md>)
- [Exact E2M1 to E4M3 upconversion via bit construction + cvt](<../quant-weights/e2m1-to-e4m3-exact-upconvert.md>)
- [Exact packed FP4 storage of model-native compressed KV rows and indexer keys](<./model-native-fp4-compressed-kv-storage.md>)
- [Split-KV tensor-core attention for multi-query speculative verify](<../attention-kernels/split-kv-multi-query-verify-attention.md>)
- [Per-position / long-window KL with domain breakdown and bootstrap CIs](<../methodology/position-bucketed-long-context-kl.md>)
- [GPU top-k selection for the sparse-attention indexer](<../attention-kernels/sparse-indexer-topk-selection.md>)

<!-- END GENERATED REFERENCES -->
