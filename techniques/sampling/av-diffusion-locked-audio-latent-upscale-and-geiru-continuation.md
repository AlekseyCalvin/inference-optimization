---
id: av-diffusion-locked-audio-latent-upscale-and-geiru-continuation
name: "Joint audio-video diffusion quality preservation: zero-LoRA base draft, double-normalized 3D latent upscaler, locked-audio KSamplerX0Inpaint upscale, and seam-safe Geiru continuation"
category: sampling
secondary_categories:
  - model-specific
  - serving-system
summary: "In joint audio-video diffusion (MiniMax-H3-31B), Turbo LoRAs speed up video but can add metallic/tinny speech artifacts; generating a low-res (0.4-0.6 MP) zero-LoRA Base-18 draft and running a 3-step 1.20 MP Turbo latent upscale with KSamplerX0Inpaint audio locking (a_mask=0.0) preserves base audio bit-identically (identical audio RMS) while sharpening video in ~55 s for 15 s clips. Also documents two critical pitfalls: the 3D latent upscaler requires a second (s - mean)/std normalization wrapper (omitting it causes std=6.21 pink/white 16px grids), and multi-act Geiru continuation upscaling must chain high-res tails from full un-trimmed latents while disabling cross-scene anti-drift keystones."
hardware:
  - AMD Instinct MI325X (gfx942, CDNA3, 304 CUs, 256 GiB HBM3E)
hardware_features:
  - 256 GiB HBM3E (in-memory un-trimmed AV latent store)
  - BF16 MFMA split-temporal Conv3d
model_features:
  - joint audio-video DiT with independent per-frame video and per-step audio timestep masks
  - 3D latent upscaler (LatentResizer3D)
  - Geiru multi-act latent continuation (22-frame overlap, Context Noise ramp, Keystone front)
models:
  - MiniMax-H3-31B
bottleneck: quality
related:
  - convrot-int8-to-cdna3-fp8-and-prerotated-lora-bypass
  - fused-streaming-sol-route-tail-and-linear-long-seq-sparse-scaling
  - cdna3-fp8-mfma32-flashattention-v-exp-sched-barrier
projects:
  - project: difx
    status: default
    date: 2026-12-21
    result: "MI325X (gfx942): 15.08 s (362f) Base-18 0.40 MP draft (75.18 s inf) -> 3D latent upscaler (1.24 s for 107 latent frames) -> 3-step 1.20 MP (1440x832) locked-audio refine (55.29 s inf) preserved draft audio_rms=0.068654 bit-identically (133.6 s total wall); 2x 5s 0.60->1.20 MP Geiru stitch achieved invisible seams at both resolutions with bit-identical audio_rms (0.0360 / 0.0573); 61.8 s 5-act 1.20 MP Geiru film achieved 4 invisible seams after disabling cross-scene keystones"
lineage:
  origin: "Pure-Rust/HIP implementation in difx of Base-18 audio preservation, KSamplerX0Inpaint per-frame/per-step masking, H3LatentUpscaler3D normalization, and Studio-Lite seam-safe Geiru continuation upscaling."
  credit:
    - difx contributors
    - MiniMax-H3 / ComfyUI Studio-Lite Geiru workflow authors
  confidence: high
  source_urls: []
---

## What it does

Two-stage video diffusion (low-res draft -> 3D latent upscaler -> 3-step high-res refine) and long-form multi-act latent continuation (Geiru 22-frame overlap stitching) suffer from three distinct failure modes when implemented in a custom inference engine:

1. **Turbo LoRA audio degradation:** Running a distilled Turbo LoRA during Pass 2 (`1.20 MP` refine) re-denoises the audio stream and injects metallic/tinny voice artifacts, undoing the clean speech and acting of a zero-LoRA Base-18 draft.
2. **3D latent upscaler normalization mismatch:** Feeding already-normalized video latents directly into `LatentResizer3D` (`minimax_h3_latent_upscaler_3d_bf16`) without its inner per-channel `(s - LATENTS_MEAN) / LATENTS_STD` wrapper blows up latent variance (`std = 6.21` vs `1.10`) and decodes into pink/white 16-pixel grids.
3. **Exposed high-res seams & cross-scene keystone flashes:** Upscaling each trimmed clip independently breaks color/luminance continuity at stitch boundaries, while applying a prior scene's frame 0 as an anti-drift keystone leaks a brief flash of the previous location into the new scene.

This technique solves all three cleanly inside a single resident engine.

## How it works

1. **Bit-exact `KSamplerX0Inpaint` masking & locked-audio upscale (`a_mask = 0.0`):**
   - On every denoising step `s`, each video latent frame `t` and audio latent step `a` receives an independent denoise mask `m in [0, 1]`, an effective timestep `t_eff = min(1 - m * sigma, t_pin)`, and masked input `x_in = m * x + (1 - m) * anchor`.
   - After predicting `-velocity`, the Euler update computes `denoised = x_in - (m * v_pred) * sigma`, `x0_final = m * denoised + (1 - m) * anchor`, and `x += ((x - x0_final) / sigma) * (sigma_next - sigma)`.
   - Setting `a_mask = [0.0; audio_t]` and `a_anchor = draft_audio_latents` during the 3-step `1.20 MP` Turbo upscale (`sigmas = [0.9035, 0.6316, 0.3158, 0.0]`) keeps the audio stream conditioned cleanly for cross-modal lip/motion sync while locking the decoded 32 kHz stereo waveform bit-identically to the clean Base-18 draft!
2. **Double-normalized, replicate-padded 3D latent upscaler (`H3LatentUpscaler3D`):**
   - Before running the 3D ResNet upscaler, wrap the normalized H3 video latents (`scale_factor = 1.0`) with `s_norm = (s - LATENTS_MEAN) / LATENTS_STD`, run split-temporal BF16 MFMA Conv3d + fused GroupNorm32/AdaGN in replicate-padded temporal chunks, and invert `out = out_norm * LATENTS_STD + LATENTS_MEAN`.
   - Runs 107 latent frames (`362` video frames, `15.08 s`) from `832x480` to `1440x832` in **`1.24 s`** on MI325X with exact output statistics (`std ~ 1.10`).
3. **Seam-safe Studio-Lite Geiru continuation & high-res chaining:**
   - **Save before trimming:** Always store the **full un-trimmed** AV latent (`362 f` or `124 f`) in server memory (`SavedAvLatent`) before applying frame-locked `trim_av_head` (`22` video frames + exact `round(22 * 32000 / 24)` stereo audio sample pairs) to the decoded output.
   - **Geiru plan:** For clip `k > 1`, copy the last `n_held_v = 7` latent frames (`22` video frames) from clip `k - 1` into slots `0..7` (`v_mask = 0.0`, saved for post-sample exact restoration). When `anti_drift = true`, apply a linear Context Noise ramp (`0.8 -> 0.0`) on slots `1..6` and pin slot `0` (`v_mask[0] = 0.0`) to the keystone clip's clean frame `0`.
   - **High-res upscale chaining (`upscale_prev_job_id`):** When upscaling clip `k > 1`, first upscale clip `k`'s un-trimmed draft latent with `H3LatentUpscaler3D`, then re-anchor its high-res `1.20 MP` head (`22 f`) and keystone directly from clip `k - 1`'s **already-upscaled `1.20 MP` latent** before running the 3-step `1.20 MP` refine, and trim `22 f` after decoding.

## Why it fits the hardware and the model

Joint audio-video DiT models share one backbone for both modalities, so distilling weights for 4–8-step video convergence frequently sacrifices audio naturalness. Decoupling Pass 1 (clean zero-LoRA Base-18 at low resolution, where attention tokens are 3x fewer) from Pass 2 (3-step `1.20 MP` Turbo refine with locked Base-18 audio) captures both Base audio quality and fast `1.20 MP` sharpness. Keeping un-trimmed `SavedAvLatent` tensors in MI325X's 256 GiB HBM3E/host RAM (~25 MB per 15s clip) makes multi-act Geiru chaining and seam-safe upscaling instantaneous with zero disk serialization overhead.

## Results

Measured on 1x AMD Instinct MI325X (`gfx942`) in `difx` (`MiniMax-H3-31B`):

| Experiment | Stage 1 (Draft) | Stage 2 (`1.20 MP` `1440x832` 3-step) | Audio RMS (Draft -> Upscaled) |
|---|---|---|---|
| `15.08 s` (`362f`) Turbo-8 draft -> 3-step `1.20 MP` (unlocked audio) | `37.43 s` inf (`832x480`) | `55.09 s` inf (`1.25 s` 3D upscaler + `44.24 s` DiT + `9.46 s` VAE) | `0.1076 -> 0.1381` (drifted) |
| `15.08 s` (`362f`) Base-18 zero-LoRA -> 3-step `1.20 MP` (**locked audio**) | `75.18 s` inf (`832x480`) | `55.29 s` inf (`1.24 s` 3D upscaler + `44.27 s` DiT + `9.64 s` VAE) | **`0.068654 -> 0.068654`** (bit-identical) |
| 2x `5 s` Geiru continuous stitch (`1024x576` -> `1440x832` chained upscale) | `36.93 s` + `34.30 s` inf (Base-18) | `16.52 s` + `15.03 s` inf (`0.50 s` 3D upscaler each) | **`0.0360 / 0.0573`** bit-identical; invisible seams |
| `61.80 s` (`1,480f`, 5 acts / 4 Geiru stitches) native `1440x832` Turbo 4-step v1.1 (`0.85`, 8 steps, dense FP8) | `1,123.25 s` total inf (`267.4 s`/15s act) | Native `1.20 MP` (no upscale needed) | Clean stereo; 4/4 invisible seams |

## Tradeoffs and pitfalls

- **Pitfall 1 — Missing 3D upscaler double-normalization:** Omitting `(s - LATENTS_MEAN) / LATENTS_STD` before `LatentResizer3D` and `* LATENTS_STD + LATENTS_MEAN` afterward inflated output latent standard deviation from `1.10` to `6.21` and produced severe pink/white 16-pixel grid artifacts. Also synchronize async H2D weight/AdaGN uploads (`gpu.sync()`) before dropping host slices during upscaler initialization.
- **Pitfall 2 — Cross-scene anti-drift keystone leaks a prior-set flash:** In a 5-act 61.8 s multi-set film, setting `geiru_anti_drift = true` with `keystone = act3` (whose frame `0` was an indoor rainbow arcade) on Act 4 (an outdoor maglev rooftop escape) injected a brief ~0.5 s flash of the arcade corridor mid-Act 4. Only enable `anti_drift` + `keystone` when consecutive acts share the same physical set; set `anti_drift = false` across scene transitions so only the 22-frame tail anchor carries over.
- **Audio/video exact trim alignment:** Video VAE frame counts follow `17k + 5`, while audio runs at 32 kHz stereo (`40 Hz` latent steps). Trimming `22` video frames requires trimming `round(22 * 32000 / 24)` stereo sample pairs and stitching lossless PCM `.wav` streams alongside `.mp4` video tracks to avoid cumulative AAC encoder-delay drift across 4+ stitches.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Load-time ConvRot INT8-to-FP8 (e4m3fnuz) conversion with 127/240 scale remap and orthogonally pre-rotated BF16 LoRA bypass on CDNA 3](<../quant-weights/convrot-int8-to-cdna3-fp8-and-prerotated-lora-bypass.md>)
- [Fused streaming block-sparse Sol routing + pooled tail kernel and O(S) long-sequence diffusion attention scaling](<../attention-kernels/fused-streaming-sol-route-tail-and-linear-long-seq-sparse-scaling.md>)
- [CDNA 3 (gfx942) 32x32x16 FP8 FlashAttention (953 TFLOPS) with hardware v_exp_f32, sched_group_barrier, direct head-major Q8, and XCD-swizzled sparse MFMA tail](<../attention-kernels/cdna3-fp8-mfma32-flashattention-v-exp-sched-barrier.md>)

<!-- END GENERATED REFERENCES -->
