---
id: zero-entropy-speculation-tree-verify
name: Zero Entropy Speculation (ZE exact & MZE monotone) 16-node tree over DFlash-2 lattice
category: speculative
secondary_categories:
  - sampling
  - attention-kernels
summary: "Replace linear Leviathan rejection sampling with deterministic Exponential-Race (Gumbel-max) sampling keyed by (seed, position), build a 16-node speculative tree directly from a DFlash-2 drafter's 15x16x16 bilinear Markov lattice, and verify all 16 nodes in the same M=16 CUDA Graph with zero extra verify FLOPs; on dual RTX 3090 (Muse-Glimmer-1.5-30B, T=1.0), exact ZE lifted decode from 177.4 to 198.8-228.4 tok/s (285.3 tok/s with lossless T=1.0 suffix burst-edit) and opt-in monotone MZE reached 230.0-358.8 tok/s."
hardware:
  - NVIDIA GeForce RTX 3090 (sm_86)
hardware_features:
  - CUDA Graphs (fixed M=16 verify graph reused for arbitrary 16-node trees)
  - per-node ancestor bitmask in FP16 tensor-core attention
  - in-place topological KV and hidden-tap compaction
model_features:
  - DFlash-2 block-diffusion drafter with 15x16x16 bilinear CandidateSelector lattice
  - block-16 verification
  - stochastic sampling (T=1.0, top_p=0.95, top_k=64)
  - hybrid sliding-window (SWA-2048) and global NoPE KV cache
models:
  - Muse-Glimmer-1.5-30B
bottleneck: latency/launch
projects:
  - project: mgx
    status: default
    date: 2026-12-19
    result: "2x NVIDIA GeForce RTX 3090 (230 W cap, TP=2, ctx=131072, T=1.0, top_p=0.95, top_k=64): Dijkstra Python 177.4 tok/s (5.33/step linear) -> 198.8 tok/s (6.00/step ZE exact, +12.6%) -> 230.0 tok/s (6.98/step MZE, +31.0%); Buckyball & coding gauntlet ZE exact 6/6 PASS (204.0 tok/s Turn-1 C60, 285.3 tok/s / 8.80 tok/step Turn-2 lossless T=1.0 burst-edit, 202.2-228.4 tok/s coding); MZE 234.2-358.8 tok/s (6.71-10.33/step); greedy T=0.0 175.0 -> 184.9 tok/s"
lineage:
  origin: "Zero Entropy Speculative Decoding (Morris Yau, Chris Re, Percy Liang; arXiv:2612.25280), adapted onto a DFlash-2 15x16x16 bilinear Markov lattice with zero-overhead M=16 CUDA-graph tree masking and lossless T=1.0 suffix verification in mgx."
  credit:
    - Morris Yau, Chris Re, Percy Liang (Zero Entropy Speculative Decoding)
    - mgx contributors
  source_urls:
    - https://arxiv.org/abs/2612.25280
    - https://github.com/lxe/mgx
  confidence: high
related:
  - token-tree-verification
  - dflash-block-diffusion-drafter
  - dflash-candidate-selector-markov-walk
  - gumbel-max-counter-hash-sampling
  - hashed-gumbel-noise-exact-verify
  - exact-speculative-rejection-sampling
  - suffix-automaton-shadow-view-drafting
---

## What it does

Standard block-16 speculative decoding at `T = 1.0` drafts a single linear chain of 15 tokens and applies Leviathan
rejection sampling (`min(1, p / q)`). Whenever a high-temperature draw picks the drafter's #2 or #3 choice at slot 2,
slots `3..15` are discarded even though the target model already paid the full `M = 16` verification cost.

Zero Entropy Speculation (`ZE`) eliminates that wasted verification capacity by coupling the drafter and target through
a **deterministic Exponential Race** (equivalent to Gumbel-max) keyed by `(seed, abs_pos)`. Because the uniform draws
`U(seed, pos, token)` are known *before* running the target model, the engine spends the same 16 verification slots on
a **16-node speculative tree** whose trunk and side branches are prioritized by the Exponential Race over DFlash-2's
`15x16x16` bilinear Markov lattice. The target verifies all 16 nodes inside the **same `M = 16` Dual-GPU CUDA Graph**,
producing **100% distributionally exact** `T = 1.0` output (`ze`) — and making deterministic suffix-automaton prompt
lookups **100% lossless at `T = 1.0`**. An opt-in monotone mode (`mze`) additionally accepts any drafted child whose
target probability is at least as high as the race winner for another +15–30% speed.

## How it works

1. **Deterministic Exponential Race (`exp_race_u`, `exp_race_draw`):**
   Hash `(seed, abs_pos, token_id)` via SplitMix64 into a uniform `u in (0, 1)`. The target draw at `abs_pos` from the
   filtered distribution `p` (temperature, `top_k`, `top_p`) is `argmin_v (-ln(u(v)) / p(v))`, which has exact marginal
   distribution `p`. Because `u` depends only on `(seed, abs_pos, token_id)`, the draw is independent of draft-tree
   shape and bit-for-bit reproducible for a given seed.
2. **16-node tree construction from the DFlash-2 lattice (`build_ze_tree16`):**
   DFlash-2 asynchronously copies `cand_i[15, 16]` and bilinear transition scores `scores[15, 16, 16]` to pinned host
   memory (`<3 us` CPU walk). Starting from `root = anchor` at depth `0`, `build_ze_tree16` expands nodes best-first up
   to 16 total nodes using the Exponential Race priority under the draft conditional distribution (with branch penalty
   `beta = 0.25`), producing topological arrays `tokens[16]`, `depths[16]`, `parents[16]`, and 16-bit ancestor bitmasks
   `masks[16]`. When suffix lookup fires, `linear_draft_tree16` emits a 16-node linear tree verified through the exact
   same `ZE` / `MZE` path.
3. **Zero-extra-FLOP tree verification inside the `M = 16` CUDA Graph (`forward_tree16`):**
   Before replaying the cached `M = 16` graph, the host writes 16 bytes of `tree_pos_off[16]` and 32 bytes of
   `tree_mask[16]` into device parameter buffers. Each query row `q` applies RoPE at `pos + tree_pos_off[q]`; in
   attention, committed keys `k < pos` are visible to all rows while tree keys `k = pos + j` are visible iff
   `(tree_mask[q] >> j) & 1`.
4. **Verification (`verify_ze_tree16`):**
   - **`ze` (100% exact, default):** Walk from root `0`. At node `u` (depth `d`), compute
     `(zu, _) = exp_race_draw(p_target(u), seed, block_start + d)`. If a child `ch` has `tokens[ch] == zu`, advance
     `u = ch`; otherwise stop and emit `bonus = zu`.
   - **`mze` (monotone, opt-in):** Mark `cert_ok[0] = true`. A child `ch` of certified node `u` is certified if
     `tokens[ch] == zu || p_target(ch) >= p_target(zu) - 1e-7`. Select the deepest certified node (breaking ties by
     highest cumulative log-probability) and emit its `z_draw` as `bonus`.
5. **In-place topological compaction (`compact_tree_kv`, `compact_tree_taps`):**
   When the accepted path is `[0, 1, ..., L-1]` (the common trunk case), compaction is a 0-cost no-op. When a side
   branch wins, `compact_tree_kv` and `compact_tree_taps` copy the accepted rows sequentially in topological order
   (`path[k] >= k`, so forward in-place copies never overwrite unread source rows) across both SWA-2048 BF16 rings and
   Global-NoPE INT8 KV caches, then re-commit the DFlash-2 context for the compacted taps (`~0.25 ms` amortized).

## Why it fits the hardware and the model

At `M = 16` on dual RTX 3090s, all 52 dense W4A8 layers and both TP=2 Q8 all-reduces have identical cost whether the
16 rows form a chain or a tree — the extra `tree_pos_off` / `tree_mask` check costs `<0.05 ms` across 52 layers.
Because Muse-Glimmer-1.5-30B uses stochastic sampling (`T = 1.0, top_p = 0.95, top_k = 64`) and DFlash-2 already
computes the full `15x16x16` transition lattice every step, ZE extracts +12–31% extra accepted tokens per verify with
zero extra model FLOPs and zero extra VRAM.

## Results

Measured on 2× NVIDIA GeForce RTX 3090 (230 W power cap, TP=2 over asymmetric PCIe 4.0 x16 + PCIe 3.0 x4,
`ctx = 131072`, `T = 1.0, top_p = 0.95, top_k = 64, seed = 42`) in `mgx`:

| Workload | `linear` (Leviathan) | `ze` (100% exact) | `mze` (monotone) |
|---|---:|---:|---:|
| Dijkstra Python (`384 tok`, `T=1.0`) | 177.4 tok/s (`5.33/step`) | **198.8 tok/s (`6.00/step`)** | **230.0 tok/s (`6.98/step`)** |
| Dijkstra Python (`384 tok`, greedy `T=0.0`) | 175.0 tok/s (`5.26/step`) | **184.9 tok/s (`5.65/step`)** | — |
| Buckyball Turn-1 C60 (44×20 Braille, 3,074 tok) | — | **204.0 tok/s (`6.17/step`, PASS)** | **234.2 tok/s (`7.13/step`)** |
| Buckyball Turn-2 Burst-Edit (`SuffixDrafterV5`, `T=1.0`) | — | **285.3 tok/s (`8.80/step`, PASS)** | **265.0 tok/s (`8.25/step`)** |
| 4 Executable Coding Tasks (`planner_dp`, `repair_sse`, `frame_meter`, `ledger_csv`) | — | **202.2–228.4 tok/s (`6.02–6.78/step`, 4/4 PASS)** | **225.3–358.8 tok/s (`6.71–10.33/step`, 4/4 PASS)** |

Repeated runs of the full 6-task gauntlet with `seed = 42` produced bit-identical token counts and step averages.

## Tradeoffs and pitfalls

- **Distributional exactness (`ze` vs `mze`):** `ze` preserves the exact target sampling distribution at every
  temperature, whereas `mze` subtly nudges ambiguous near-ties toward higher-probability drafted tokens (it passed 4/4
  coding tasks and rendered valid C60 Buckyballs, but chose a slightly more compact sphere radius than `ze`). Keep `ze`
  as the default and expose `mze` as opt-in.
- **Overlapped drafter context commit assumes trunk acceptance:** When drafter context commit is overlapped inside the
  `M = 16` graph assuming sequential rows `0..15`, any non-trunk branch acceptance must compact taps and re-commit
  (`~0.25 ms` amortized).
- **Lossless `T = 1.0` suffix drafting:** Routing `linear_draft_tree16` through `verify_ze_tree16` removes the classic
  greedy-only restriction on prompt-lookup / suffix-automaton burst editing.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Zero Entropy Speculative Decoding](<https://arxiv.org/abs/2612.25280>)
- [lxe/mgx](<https://github.com/lxe/mgx>)

## Related techniques

- [Token-tree verification over drafter top-k (DDTree)](<./token-tree-verification.md>)
- [DFlash/DFlash2 block-diffusion drafter](<./dflash-block-diffusion-drafter.md>)
- [DFlash2 candidate-selector Markov walk over top-16 candidates](<./dflash-candidate-selector-markov-walk.md>)
- [Gumbel-max temperature sampling with counter-based hash(seed, index) noise](<../sampling/gumbel-max-counter-hash-sampling.md>)
- [Exact sampled verification via shared hashed Gumbel noise](<../sampling/hashed-gumbel-noise-exact-verify.md>)
- [Exact speculative sampling (min(1,p/q) accept, residual resample)](<../sampling/exact-speculative-rejection-sampling.md>)
- [Suffix-automaton drafting over JSON-escaped and diff shadow views](<./suffix-automaton-shadow-view-drafting.md>)

<!-- END GENERATED REFERENCES -->
