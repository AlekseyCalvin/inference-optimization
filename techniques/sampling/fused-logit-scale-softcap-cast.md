---
id: fused-logit-scale-softcap-cast
name: Fuse logit scale and tanh softcap into the BF16-to-FP32 logits cast
category: sampling
secondary_categories:
  - launch-fusion
summary: Fold the model's logit scale and optional tanh softcap into the kernel that casts
  BF16 logits to FP32, replacing a separate host float32 ufunc pass and extra copies in
  prefill, eager verify and decode/verify graphs. On gfx1151 Muse Glimmer 1.5 decode dropped
  from 29.36 to 28.45 ms per step at about 515 tokens of context; graph decode, graph/eager verify
  and row0 verify-vs-decode stayed bit-identical, and host parity is tolerance-checked.
hardware:
  - Radeon 8060S (gfx1151)
hardware_features:
  - BF16 logits from the LM head
  - HIP graph decode and verify
model_features:
  - logit scale (0.1961161345243454)
  - tanh logit softcap at 20.0
models:
  - Muse Glimmer 1.5 30B (UD-Q4_K_XL)
bottleneck: latency/launch
related:
  - screened-lm-head-exact-argmax
  - gpu-sampling-ids-only-readback
  - decode-small-kernel-fusion-sweep
  - muse-glimmer-shared-row-wmma-decode-verify
projects:
  - project: hipengine
    status: default
    date: 2026-12-20
    result: "gfx1151 Muse Glimmer 1.5: decode 29.36 -> 28.45 ms/step at ~515 context (34.06 -> 35.15 tok/s); prefill 1024/4096 unchanged within noise (1229/1179 tok/s); graph decode, graph/eager verify and row0 verify-vs-decode bit-identical; decode vs fresh prefill max abs diff 0.097 with equal argmax"
lineage:
  origin: Implemented in hipEngine's BF16-to-FP32 logits cast wrapper for Muse Glimmer 1.5, replacing the separate host float32 scale and softcap pass in prefill, eager verify, decode graph and verify graph.
  credit:
    - shisa-ai/hipEngine contributors
  confidence: high
  source_urls:
    - https://github.com/shisa-ai/hipEngine
    - https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kernels/hip_gfx1100/convert/cast.hip
    - https://github.com/shisa-ai/hipEngine/blob/main/hipengine/runtime/muse_glimmer.py
---

## What it does

The LM head emits BF16 logits, and the model then multiplies every logit by a constant scale
and applies a tanh softcap before sampling. Casting the logits to FP32 and applying those
transforms as separate host-side ufunc operations reads and writes the full vocabulary array
again and adds host work to every token. The fused cast performs the BF16 load, FP32
conversion, scale and optional softcap in one device kernel and returns the transformed FP32
logits.

## How it works

The cast kernel takes a `scale` argument and an optional `cap` value. Each thread loads a
BF16 logit, converts it to FP32, multiplies by `scale`, and when `cap != 0` applies
`cap * tanh(value / cap)`. The `cap == 0` path is scale-only. The same kernel entry point is
used for prefill, eager verify, decode graph and verify graph, so the graph's decode copy
stays unmodified instead of adding a second pass over the logits. The host wrapper validates
the arguments and exposes the kernel through the existing cast plan.

## Why it fits the hardware and the model

At decode, the vocabulary logits are small relative to the weights but still large enough that
the host float32 ufunc pass and its host intermediate/copies cost a measurable fraction of a
millisecond. The transform is elementwise and branch-free per element, so folding it into the
cast replaces the host pass while keeping one device pass (BF16 load, FP32 store); device
traffic is unchanged. Because the transform is applied identically in prefill, verify and
decode, the model's sampling distribution does not depend on which route produced the logits.

## Results

gfx1151 / 8060S, Muse Glimmer 1.5 30B UD-Q4_K_XL:

| Metric | Before | After |
|---|---|---|
| Decode at ~515 context | 29.36 ms/step, 34.06 tok/s | 28.45 ms/step, 35.15 tok/s |
| Decode at ~4098 context | — | 29.33 ms/step |
| Prefill 1024 / 4096 | — | 1229 / 1179 tok/s (unchanged within noise) |

Graph decode, graph/eager verify and row0 verify-vs-decode remained bit-identical. Decode vs
fresh prefill had a max absolute difference of 0.097 with equal argmax. The fused wrapper and
its scale-only, softcap and host-parity cases are covered by the HIP-guarded
`tests/test_gpu_cast_plan.py`; host parity uses `rtol=0.0, atol=2.5e-6`, not bit identity.

## Tradeoffs and pitfalls

- Apply the scale and softcap in the same order as the reference path. Fusing them changes
  the order of floating-point operations only if the kernel combines them differently; the
  entry keeps the original `scale` then `softcap` order to preserve route bit identity, while
  host parity is tolerance-checked (`atol=2.5e-6`).
- Keep a `cap == 0` scale-only path so models without softcap do not pay a tanh.
- The transform is part of the model's logit definition, not a sampling heuristic. If the
  logits are ever needed in their pre-softcap form for diagnostics or a different head, expose
  a raw cast variant rather than reconstructing the inverse.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine>), [Citation 2](<https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kernels/hip_gfx1100/convert/cast.hip>), [Citation 3](<https://github.com/shisa-ai/hipEngine/blob/main/hipengine/runtime/muse_glimmer.py>)

## Related techniques

- [Low-precision screened lm_head with exact rescoring of survivors (Q80P bit-planes, INT8 screen)](<./screened-lm-head-exact-argmax.md>)
- [On-GPU sampling/argmax/top-k so only token ids or small candidate sets cross PCIe](<./gpu-sampling-ids-only-readback.md>)
- [Profile-driven fusion of small decode glue kernels](<../launch-fusion/decode-small-kernel-fusion-sweep.md>)
- [Shared-row WMMA decode/verify attention with absolute 64-key splits for exact AR parity](<../attention-kernels/muse-glimmer-shared-row-wmma-decode-verify.md>)

<!-- END GENERATED REFERENCES -->
