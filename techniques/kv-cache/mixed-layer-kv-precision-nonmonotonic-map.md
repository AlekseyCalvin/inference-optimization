---
id: mixed-layer-kv-precision-nonmonotonic-map
name: Per-layer mixed BF16/INT8 KV retention with non-monotonic sensitivity and layer-local oracle correction
category: kv-cache
secondary_categories:
  - quant-calibration
  - numerics
summary: Layer sensitivity for quantized KV is non-monotonic, so prefix/suffix BF16 policies are
  insufficient; select BF16-retained full-attention layers by measured per-layer sensitivity, keep
  the rest INT8, and compute exact prefill through a layer-local BF16 oracle before appending
  retained INT8. On Qwen3.6-27B a 9-BF16/7-INT8 map passed 512/8 and 4K/16 where prefix policies
  failed, but oracle peak memory and decode speed still blocked promotion.
hardware:
  - AMD Radeon Pro W7900 (gfx1100, 48 GB)
  - Radeon 8060S / Strix Halo (gfx1151)
hardware_features:
  - mixed BF16/INT8 per-layer KV cache
  - layer-local BF16 prefill oracle
  - INT8 per-token/head KV format
model_features:
  - Qwen3.6-27B Q4_K_M, 16 full-attention layers
  - Qwen3.6-35B-A3B GGUF Q4_K_M
  - hybrid GDN + full-attention models
models:
  - Qwen3.6-27B Q4_K_M (gfx1151)
  - Qwen3.6-35B-A3B UD-Q4_K_M (gfx1151)
bottleneck: VRAM capacity
related:
  - int8-per-token-head-kv-cache
  - layer-outer-shared-kv-prefill-oracle
  - kv-quantization-capacity-not-decode-speed
  - sensitivity-tiered-mixed-precision-plan
  - noise-injection-kl-sensitivity-bit-allocation
  - kivi-asymmetric-2bit-kv-cache
  - kvarn-variance-normalized-kv
projects:
  - project: hipengine
    status: rejected
    date: 2026-09-01
    result: "gfx1151 Qwen3.6-27B Q4_K_M, 16 full-attention layers: pure FP32-scale INT8 passed 4K/16 (0.002503/0.28625 mean/max KL, min-prompt top-1 94.12%) but failed 512/8 mixed_ja_en_translate at 77.78%; prefix-4/8/12 and a five-layer set failed; deterministic reverse-greedy map (BF16 0,1,3,4,5,6,8,12,13; INT8 2,7,9,10,11,14,15) passed 512/8, 4K/16 and bounded 8K/16K/32K with 100% top-1, but at 32,786 positions live ownership fell 18.177 -> 17.743 GiB while seven layer-local BF16 oracles raised tracked peak to 18.625 GiB (+0.448 GiB over BF16); uniform mixed-INT8 graph admission page-faulted and eager 4K/128 was 28.124 tok/s, 10.52% below BF16 graph 31.430"
  - project: hipengine
    status: rejected
    date: 2026-09-01
    result: "gfx1151 Qwen3.6-35B-A3B GGUF Q4_K_M: prefix 9 first passed 128K/128 (0.000259, 96.90% top-1) but tracked 25.112 GiB; with layer-local oracle correction prefix 8 (8 BF16 + 2 INT8) passed 128K/16 (0.005294, 94.12%) and 128K/128 (0.014484, 96.12%) but peaked 25.239 GiB; key-only INT8/BF16-V failed 4K/1 at 0.87312/0% top-1; block16 hybrid no better and higher peak; SH-K1 8/2 map at 65,792 passed 11/11 prompts (3.344e-5/7.875e-4 mean/max KL, 100% top-1) but changed decode -0.436%/-0.670% and raised tracked peak 0.0640/0.1274 GiB on 32K/64K, rejected as default"
lineage:
  origin: Original to shisa-ai/hipEngine's mixed-KV experiments; the layer sensitivity map and
    layer-local oracle correction are measured per-model diagnostics, not a promoted default.
  credit:
    - shisa-ai/hipEngine contributors
  confidence: high
  source_urls:
    - https://github.com/shisa-ai/hipEngine
    - https://github.com/shisa-ai/hipEngine/blob/main/docs/reference/KVCACHE.md
    - https://github.com/shisa-ai/hipEngine/blob/main/docs/reference/GGUF.md
---

## What it does

A uniform INT8 KV cache can fail a small mixed-prompt quality screen even when it passes longer
contexts. A simple fix is to keep a prefix or suffix of full-attention layers in BF16, but layer
sensitivity is non-monotonic: a prefix sweep can fail at 3-8 layers and pass at 9, and a
non-contiguous set can differ from a contiguous one. This technique measures per-layer sensitivity
(for example a deterministic reverse-greedy diagnostic), selects a mixed BF16/INT8 layer map, and
computes exact prefill through a layer-local BF16 oracle before appending retained INT8. The map
must be gated as a complete runtime composition because quality, oracle peak memory, graph safety
and decode speed can fail independently.

## How it works

- **Measure per-layer sensitivity.** Start from a uniform INT8 baseline and use matched-context
  teacher-forced logits/KL to identify which full-attention layers need BF16 retention. The
  Qwen3.6-27B diagnostic selected BF16 layers 0,1,3,4,5,6,8,12,13 and left 2,7,9,10,11,14,15 INT8;
  prefix-4/8/12 and a five-layer set all failed the 512/8 screen.
- **Layer-local BF16 oracle.** During exact prefill, each retained INT8 layer computes its K/V in
  a BF16 oracle, quantizes to INT8, and releases/rebinds the oracle. The oracle is transient and
  not a persistent BF16 mirror; its peak memory must still be counted.
- **Complete-composition gate.** Check 512/8, 4K/16, long-context transfer and the runtime shape:
  graph admission, oracle peak memory and decode speed. A quality pass alone is not promotion.
- **Negative controls.** Key-only INT8 with BF16 V failed; non-contiguous three-INT8 masks still
  failed 128K/16; block16 hybrid was no better and higher peak. A recent-token BF16 tail was not
  implemented because it needs two arenas per layer, position-aware softmax merge, demotion and
  transaction/rollback support.

## Why it fits the hardware and the model

Full-attention layers differ in how much KV quantization error they tolerate, and a hybrid model's
recurrent layers do not carry KV at all. Keeping only the sensitive full-attention layers in BF16
can pass quality where uniform INT8 fails, while INT8 on the rest saves capacity. On a 24 GiB
gfx1151 host, however, seven layer-local BF16 oracles can erase the capacity gain and push tracked
peak above BF16; the same tradeoff appeared on 35B GGUF at 128K. The technique is therefore a
diagnostic frontier and a runtime-composition gate, not a default.

## Results

| Case | Quality | Runtime / capacity |
|---|---|---|
| Qwen3.6-27B 16-layer pure INT8 | 4K/16 0.002503/0.28625 mean/max KL, min top-1 94.12%; failed 512/8 at 77.78% | rejected |
| Qwen3.6-27B 9-BF16/7-INT8 reverse-greedy map | passed 512/8, 4K/16 and 8K/16K/32K, 100% top-1 | at 32,786 positions live ownership fell 18.177 -> 17.743 GiB, but seven oracles raised tracked peak to 18.625 GiB (+0.448 GiB over BF16); eager 4K/128 28.124 vs BF16 graph 31.430 tok/s (-10.52%); graph admission page-faulted |
| Qwen3.6-35B-A3B GGUF prefix 8/9 | prefix 9 passed 128K/128 (0.000259, 96.90%); prefix 8 with oracle passed 128K/16 (0.005294, 94.12%) and 128K/128 (0.014484, 96.12%) | prefix 9 tracked 25.112 GiB; prefix 8 peaked 25.239 GiB (above 24 GiB and BF16) |
| GGUF 35B SH-K1 8/2 map at 65,792 | 11/11 prompts, 3.344e-5/7.875e-4 mean/max KL, 100% top-1 | decode -0.436%/-0.670%, tracked peak +0.0640/0.1274 GiB on 32K/64K; rejected as default |

The 9/7 map was selected using the failing train prompt, so it is a reproducible diagnostic
frontier rather than independent promotion proof.

## Tradeoffs and pitfalls

- **Non-monotonic sensitivity breaks prefix rules.** Do not assume a longer BF16 prefix dominates a
  shorter one; measure per-layer sensitivity.
- **Oracle peak is part of the map.** Layer-local BF16 oracles can raise tracked peak above BF16;
  count them before claiming a capacity win.
- **Graph admission and decode speed are separate gates.** Uniform mixed-INT8 graph admission
  page-faulted, and eager mixed decode was slower than BF16 graph; a quality pass is insufficient.
- **Recent-token BF16 tails are expensive.** They need two arenas per layer, position-aware softmax
  merge, demotion and transaction/rollback support; host-emulated results did not justify building
  that machinery.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine>), [Citation 2](<https://github.com/shisa-ai/hipEngine/blob/main/docs/reference/KVCACHE.md>), [Citation 3](<https://github.com/shisa-ai/hipEngine/blob/main/docs/reference/GGUF.md>)

## Related techniques

- [INT8 KV cache with one scale per (position, head), chosen over NVFP4 by teacher KL](<./int8-per-token-head-kv-cache.md>)
- [Layer-outer exact quantized-KV prefill with one shared transient BF16 oracle pair](<./layer-outer-shared-kv-prefill-oracle.md>)
- [KV cache quantization is a capacity lever, not a decode lever (Q8_0 costs 21.2% decode)](<./kv-quantization-capacity-not-decode-speed.md>)
- [Sensitivity-tiered mixed precision: BF16 small tensors, Q8_0 dense, low-bit routed experts](<../quant-calibration/sensitivity-tiered-mixed-precision-plan.md>)
- [Noise-injection KL sensitivity sweep for layer bit allocation](<../quant-calibration/noise-injection-kl-sensitivity-bit-allocation.md>)
- [KIVI: 2-bit KV cache, keys per-channel and values per-token](<./kivi-asymmetric-2bit-kv-cache.md>)
- [KVarN KV cache: Hadamard rotation + iterative variance normalization, 4-bit keys / 2-bit values](<./kvarn-variance-normalized-kv.md>)

<!-- END GENERATED REFERENCES -->
