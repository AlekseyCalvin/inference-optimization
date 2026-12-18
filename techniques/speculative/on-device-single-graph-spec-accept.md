---
id: on-device-single-graph-spec-accept
name: Single-CUDA-graph full speculative step with on-device lossless rejection sampling and KV injection
category: speculative
secondary_categories:
  - launch-fusion
  - sampling
  - kv-cache
summary: "Capture the entire speculative decoding cycle — neural draft (DFlash2 block-8 or prompt lookup), 8-row target verification, on-device greedy or exact Leviathan/Chen stochastic rejection sampling driven by a device step counter, and accepted-row drafter KV injection — inside a single CUDA Graph with zero per-step host round-trips, lifting sampled T=0.6-1.0 decode from ~131 to 239-254 tok/s on RTX 3090."
hardware:
  - NVIDIA GeForce RTX 3090 (sm_86)
hardware_features:
  - CUDA Graphs (single graph spanning draft, verify, accept, and KV update)
  - device-resident mutable state buffer (pos, inj_pos, step counter, accepted count)
  - stateless device PRNG keyed by step counter
model_features:
  - DFlash2 5-layer non-causal block-8 drafter with top-16 bilinear candidate selector
  - looped dense transformer (Nanbeige4.3-3B, 22 physical x 2 = 44 logical layers)
  - exact lossless stochastic rejection sampling (top_k <= 64, top_p, temperature)
models:
  - Nanbeige4.3-3B
bottleneck: latency/launch
projects:
  - project: nbx
    status: default
    date: 2026-12-11
    result: "NVIDIA GeForce RTX 3090 (230 W cap, CUDA 13.5, Q4_K_M + W4 DFlash2 + 49K Q4_0 draft head, 4-case average): single-graph greedy 9.71 ms/step -> 253.7 tok/s (code 333.5, 512/512 bit-exact); single-graph lossless sampled T=0.6 9.66 ms/step -> 239.3 tok/s (code 325.9, up from ~131.0 tok/s ungraphed fallback = 1.83x); T=1.0 9.81 ms/step -> 253.9 tok/s (code 321.1, tool_xml 291.7)"
lineage:
  origin: "Extends CUDA-graphed draft/verify loops by moving stochastic candidate walk, exact Leviathan/Chen rejection sampling, and accepted-row drafter KV injection onto the device inside one CUDA Graph in nbx."
  credit:
    - nbx contributors
  source_urls: []
  confidence: high
related:
  - cuda-graph-draft-loop
  - cuda-graphs-per-verify-width
  - greedy-accept-sync-elimination
  - exact-speculative-rejection-sampling
  - truncated-draft-vocabulary-head
---

## What it does

Most CUDA-graphed speculative engines still break the speculative cycle into separate host-orchestrated phases — one graph for drafting, a host sync to inspect draft tokens/probabilities, one graph for verification, a host-side rejection-sampling pass (especially at `temperature > 0`), and a post-accept KV update. At `~10 ms/step`, those host round-trips, D2H logits/top-k copies, and Python/CPU sampling overheads erode much of the gain — and often force engines to drop out of CUDA Graphs completely whenever `temperature > 0`.

Capturing the **entire** speculative step — **draft → verify → on-device accept/rejection-sample → drafter KV injection** — into **one single CUDA Graph** eliminates every intermediate host synchronization for **both** greedy (`T = 0`) and mathematically lossless stochastic (`T > 0`) decoding.

## How it works

1. **Device-resident state vector (`st[6]`):**
   - Store all per-step mutable scalars in a tiny 6-int device buffer `st = [pos, inj_pos, n_log, steps, accepted, last_a]` so the captured graph's pointers never change between launches.
   - All position-dependent kernels (RoPE table index, split-KV key count, KV cache write offsets, and PRNG step seed) read `st[0]` (`pos`) and `st[3]` (`steps`) directly from device memory.
2. **In-graph neural draft & stochastic candidate walk (`df_walk_sampled`):**
   - Inside the single graph, the 5-layer DFlash2 drafter runs non-causal block-8 attention, dynamic 2-tap grouped convolutions, and the calibrated 49K `Q4_0` draft head, producing top-16 candidates per mask slot and bilinear transition scores `score[c] = unary + succ[c] · (pred[p] * gate)`.
   - For `T > 0`, `df_walk_sampled` samples the draft path directly on device using a deterministic stateless PRNG `rng_uniform(seed, st[3] * 32 + s)` keyed by the device step counter `st[3]`, writing both drafted token IDs and normalized draft probabilities `q_d[0..6]` into device scratch.
3. **In-graph 8-row verify + top-k + exact on-device rejection sampling (`spec_accept_sampled`):**
   - Target verification runs `M = 8` through all 44 logical layers (capturing target hidden taps at layers `[1, 10, 22, 32, 40]`), followed by `topk_stage1` + `topk_sample_st` (`K <= 64`, default `top_k = 20`, applying `temperature` and `top_p`).
   - `spec_accept_sampled` executes exact Leviathan/Chen rejection sampling on GPU:
     - Accept draft `d` iff `p_d > 0 && (q_d <= p_d || u * q_d < p_d)` (with `q_d = 1.0` when `is_lookup = 1` for a dedicated `lookup_graph` skipping neural drafting!).
     - On first rejection, resample the bonus token from normalized `max(0, p - q)` on device.
   - Advances `st[0]` (`pos += n_acc + 1`), `st[3]` (`steps += 1`), writes emitted token IDs into the device log buffer, and records `last_a = n_acc + 1`.
4. **In-graph context KV injection (`df_inject_kv`):**
   - Immediately inside the same graph, `df_inject_kv` reads `last_a` and `inj_pos` from `st` and writes only the accepted target hidden taps into the drafter's KV cache (`inj_pos += last_a`), leaving the graph 100% ready for the next replay.

## Why it fits the hardware and the model

On a small-to-medium dense looped model (`Nanbeige4.3-3B`, 44 logical layers, ~5.7 GB of weights+KV touched per `M = 8` step), GPU execution takes only **`9.7 ms/step`** across >150 kernel launches (`nsys` measured only `0.07 ms` of inter-kernel gaps inside the single graph). Moving stochastic drafting, exact rejection sampling, and drafter KV injection inside the graph removes all CPU-side launch latency and logits D2H stalls, keeping `T = 0.6` and `T = 1.0` sampled throughput virtually identical to greedy (`9.66–9.81 ms/step` vs `9.71 ms/step`).

## Results

Measured on NVIDIA GeForce RTX 3090 (`sm_86`, 230 W power cap, CUDA 13.5, `Nanbeige4.3-3B` `Q4_K_M`, 512 generated tokens across 4 workloads: `code_think`, `prose`, `tool_xml`, `zh`) in `nbx`:

| Configuration | Mode | Step Time | 4-Case Avg | `code_think` | `tool_xml` | Parity |
|---|---|---:|---:|---:|---:|---|
| `llama.cpp` `draft-dflash2` (`Q8_0` drafter) | Greedy (`T=0`) | `14.40 ms` | — | `267.4 tok/s` | — | Exact |
| `nbx` ungraphed sampled fallback (prior) | Sampled (`T=0.6`) | — | `~131.0 tok/s` | — | — | Lossless |
| `nbx` single-graph + W4 drafter + 49K `Q4_0` head | Greedy (`T=0`) | **`9.71 ms`** | **`253.7 tok/s`** | **`333.5 tok/s`** | `260.9 tok/s` | `512/512` bit-exact |
| `nbx` single-graph + W4 drafter + 49K `Q4_0` head | Sampled (`T=0.6`) | **`9.66 ms`** | **`239.3 tok/s`** | `325.9 tok/s` | `272.0 tok/s` | Exact Leviathan/Chen |
| `nbx` single-graph + W4 drafter + 49K `Q4_0` head | Sampled (`T=1.0`) | **`9.81 ms`** | **`253.9 tok/s`** | `321.1 tok/s` | **`291.7 tok/s`** | Exact Leviathan/Chen |

## Tradeoffs and pitfalls

- **Keep `fc`/`kv5` bridge projections at `Q8_0`:** While quantizing the 5 DFlash2 transformer blocks (`qkv`, `o`, `gu`, `down`) to `Q4_0` (`NBX_DFLASH_W4=1`) cut step latency `10.58 → 9.71 ms` cleanly, pushing the target-to-drafter bridge projections `fc`/`kv5` to `Q4_0` (`NBX_DFLASH_W4=2`) dropped `code_think` acceptance `3.38 → 3.27 tok/step`.
- **Measure drafter acceptance with forced text (`--force`):** Comparing acceptance across builds on free-running generations can mislead by **~5%** due to off-policy text drift (`nbx` saw `3.42` own text vs `3.54` forced on v1 text and `3.66` forced on `llama.cpp`'s `3.84` text); always validate drafter changes on identical forced continuations.
- **Separate graph for prompt lookup:** Capture a lightweight second `lookup_graph` (skipping the 5-layer DFlash2 draft while reusing the exact same verify + `spec_accept_sampled` + `df_inject_kv` tail with `is_lookup = 1`) so guarded prompt lookup runs at full graphed speed (`716.3 tok/s` on code edits) in both greedy and sampled modes.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [CUDA-graph the draft model / MTP draft loop](<./cuda-graph-draft-loop.md>)
- [CUDA graphs per speculative verify width (dual-GPU decode + verify)](<../launch-fusion/cuda-graphs-per-verify-width.md>)
- [Remove per-step host sync and broadcast of greedy accept results](<./greedy-accept-sync-elimination.md>)
- [Exact speculative sampling (min(1,p/q) accept, residual resample)](<../sampling/exact-speculative-rejection-sampling.md>)
- [Calibrated truncated draft vocabulary head](<./truncated-draft-vocabulary-head.md>)

<!-- END GENERATED REFERENCES -->
