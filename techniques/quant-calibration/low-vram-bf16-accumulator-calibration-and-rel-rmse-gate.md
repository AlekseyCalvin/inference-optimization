---
id: low-vram-bf16-accumulator-calibration-and-rel-rmse-gate
name: Low-VRAM BF16 GPU MoE calibration accumulator, /dev/shm hidden memmaps, and mandatory pre-clone rel-RMSE gate
category: quant-calibration
secondary_categories:
  - offload-memory
  - methodology
  - moe
summary: "When calibrating 500B+ MoE models on 32 GB GPUs (RTX 5090) across 715K tokens, avoid CPU-RAM MoE fallback (which drops GPU utilization to 2% and slows layers to 254 s): free attention/Engram modules before MoE, chunk torch.isfinite checks in 64K-row slices (avoiding 3.41 GiB bool mask OOM), keep X and Y on-GPU in BF16 (18x faster MoE: ~200 s -> 11 s/layer), place hidden memmaps in /dev/shm (-65 s/layer), and enforce a mandatory pre-clone dequantized rel-RMSE finite gate before writing each quantized expert."
hardware:
  - NVIDIA GeForce RTX 5090 (sm_120)
hardware_features:
  - 32 GB GDDR7 VRAM budget per GPU
  - /dev/shm RAM-backed tmpfs for hidden-state memmaps
  - multi-GPU pipeline (1 forward GPU + 3x3 isolated quantization worker processes)
model_features:
  - 552B MoE (40 layers x 384 routed experts = 15,360 experts)
  - 715K-token calibration corpus (349 x 2048)
  - in-place EXL3/T16 quantizer mutation
models:
  - DeepSeek-V4.1-Flash-1214
bottleneck: memory capacity
projects:
  - project: dsx
    status: default
    date: 2026-12-17
    result: "4x NVIDIA GeForce RTX 5090 (32 GB each): eliminated 3.41 GiB isfinite OOM, sped up MoE calibration 18x (~200 s -> 11 s/layer vs CPU fallback at 2% GPU util), shaved ~65 s/layer via /dev/shm hidden memmaps, and verified 15,360 / 15,360 experts (rel_rmse 0.288-0.428 < 0.70 gate, 0 corruptions), finishing full 40-layer DeepSeek-V4.1-Flash-1214 T16 quantization in 9,964 s (2h 46m, ~$23.50 cloud pod cost)"
lineage:
  origin: "Developed during 4x RTX 5090 calibration and quantization of DeepSeek-V4.1-Flash-1214 (552B MoE + 196B Engram) in dsx (commit eca1b43)."
  credit:
    - dsx contributors
  source_urls: []
  confidence: high
related:
  - layer-streamed-calibration-forward
  - per-expert-hessians-from-stored-activations
  - per-expert-hessian-shrinkage-to-layer-hessian
  - t16-trellis-codebook
---

## What it does

Layer-streamed calibration of a 552B MoE (`DeepSeek-V4.1-Flash-1214`, 715K calibration tokens = `349 × 2048` rows) on consumer 32 GB GPUs (`RTX 5090`) hits two severe engineering failure modes:

1. **VRAM OOM vs CPU-RAM throughput cliff:** Holding `X` (`6.8 GB` BF16), `Y` (`14.6 GB` FP32), attention/Engram weights, and intermediate checks on a 32 GB GPU triggers OOM — specifically `assert torch.isfinite(X).all()` allocates a `3.41 GiB` contiguous boolean mask! Moving `X` and `Y` to host RAM avoids OOM but collapses GPU utilization to **2%** because CPU `Y.index_add_` takes `~200 s/layer` (total `254 s/layer`).
2. **Silent in-place quantizer corruption:** Patching an in-place trellis quantizer (`quantize_exl3` mutates its input weight tensor `W`) across `15,360` experts risks undetected NaN/tile corruption or float-vs-int `K` dispatch bugs unless every single expert is verified against a pre-quantization clone before committing to disk.

This recipe keeps MoE calibration 100% GPU-resident in `< 32 GB` VRAM at **18× higher MoE speed**, eliminates container overlayfs write stalls, and gates every quantized expert with an exact dequantized relative-RMSE check.

## How it works

1. **Chunked finiteness check (eliminates 3.41 GiB bool spike):**
   - Replace `assert torch.isfinite(X).all()` with a 64K-row loop: `for c in range(0, T, 65536): assert torch.isfinite(X[c:c+65536]).all()`.
2. **Low-VRAM (`< 48 GB`) lifecycle & BF16 MoE accumulator (`v41_calib.py`):**
   - Right after attention and Engram finish for layer `L` (and after accumulating `H1_shared` on GPU), immediately drop `blk.attn = None; blk.engram = None; torch.cuda.empty_cache()` before allocating `Y`.
   - Allocate `Y` on GPU in **`bfloat16` (`6.8 GB` instead of `14.6 GB` FP32)** — matching `hc_post`'s native BF16 input — so both `X` and `Y` stay resident on a 32 GB GPU and `Y.index_add_` runs at full GPU memory bandwidth (`11 s/layer` vs `~200 s/layer` on CPU).
   - Compute `routed_energy` in 64K-row FP32 slices and apply `shared_experts` in 16K-row chunks.
3. **`/dev/shm` hidden-state memmaps & pipelined 4-GPU workers:**
   - Symlink the `29.3 GB/layer` hidden-state memmap directory `h/` into `/dev/shm` (RAM-backed `tmpfs`) to avoid container overlayfs writeback stalls (`-65 s/layer`).
   - Run the forward chain on GPU0 (`~150 s/layer`) while GPUs 1–3 each run 3 isolated `t16_qworker.py` processes (9 workers total at `100%` GPU utilization, `14.4 GB` VRAM/GPU), with a background object-store uploader deleting raw activation dumps as each layer finishes packing.
4. **Mandatory pre-clone dequantized rel-RMSE finite gate (`t16_qworker.py`):**
   - Clone `Wt_orig = W.t().contiguous().clone()` *before* invoking `quantize_exl3` (because `quantize_exl3` mutates its input tensor in place!).
   - After quantization, verify `torch.isfinite(Wq).all()` and `rel_rmse = ||Wq - Wt_orig||_F / ||Wt_orig||_F < MAX_REL_RMSE` (`0.70`) on every matrix before atomically renaming `eNNN.safetensors.tmp -> eNNN.safetensors`.

## Why it fits the hardware and the model

Consumer 32 GB GPUs (`RTX 5090`) cost a fraction of 80 GB datacenter cards (`H100`/`H200`) on spot cloud markets (`~$23.50` total pod cost for all prep, sweeps, 40-layer quantization, GGUF builds, and evals of a 552B model), provided peak activation memory stays under ~24–28 GB. Because the downstream residual combine (`hc_post`) immediately casts MoE outputs to BF16 anyway, keeping `Y` in BF16 on GPU costs negligible accuracy while preventing the catastrophic 18× CPU-offload slowdown.

## Results

Measured on 4× NVIDIA GeForce RTX 5090 (32 GB VRAM each) calibrating & quantizing `DeepSeek-V4.1-Flash-1214` (552B MoE, 40 layers × 384 experts, 715K tokens) in `dsx`:

| Step / Variant | Metric | Result |
|---|---|---|
| CPU-RAM `X`/`Y` fallback (to dodge 32 GB OOM) | GPU util / layer time | `2%` GPU util · `~200 s/layer` MoE (`254 s/layer` total) |
| **On-GPU BF16 `Y` + pre-MoE attn/Engram free + 64K `isfinite`** | MoE time | **`11 s/layer` (18× faster MoE!)** |
| `/dev/shm` symlink for `29.3 GB/layer` `h/` memmaps | Flush overhead | **`-65 s/layer`** vs overlayfs |
| Full 40-layer pipeline (GPU0 forward + 9 workers on GPUs 1–3) | Wall time & cost | **`9,964 s` (`2h 46m`)** · `15,360 / 15,360` experts · `~$23.50` |
| Mandatory pre-clone `rel_rmse < 0.70` finite gate | Typical `rel_rmse` | `0.411–0.428` (1.5–2b gate/up), `0.288–0.298` (2–2.5b down), `0` failures |

## Tradeoffs and pitfalls

- **Clone BEFORE calling in-place quantizers:** Comparing `Wq` against `W` after an in-place `quantize_exl3` call compares the quantized tensor to itself (`rel_rmse = 0.0`) and defeats the gate completely. Always `.clone()` prior to quantization.
- **Whole-bit `K` must be Python `int` in EXL3 pybind:** Passing `K = 2.0` (`float`) instead of `2` (`int`) to `quantize_exl3` crashes `quantize_tiles_scratch()` with a pybind `TypeError` (fractional `1.5`/`2.5` use a separate path; integer bit widths must be cast to `int`).
- **Verify `/dev/shm` sizing:** Ensure container `--shm-size` has `>= 64 GB` free when storing two `29.3 GB` layer memmaps (`h[L]` and `h[L+1]`) simultaneously, and delete `h[L]` as soon as `h[L+1]` completes.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Layer-streamed calibration through the reference model](<./layer-streamed-calibration-forward.md>)
- [Exact per-expert Hessians built on demand from stored activations](<./per-expert-hessians-from-stored-activations.md>)
- [Per-expert Hessians shrunk toward the layer-shared Hessian](<./per-expert-hessian-shrinkage-to-layer-hessian.md>)
- [T16 16-bit-multiply bitshift-trellis codebook](<../quant-weights/t16-trellis-codebook.md>)

<!-- END GENERATED REFERENCES -->
