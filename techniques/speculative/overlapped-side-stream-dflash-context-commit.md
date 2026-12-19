---
id: overlapped-side-stream-dflash-context-commit
name: Overlapped side-stream DFlash-2 context commit inside the M=16 verify CUDA graph
category: speculative
secondary_categories:
  - launch-fusion
summary: "Capture DFlash-2's context projection (fc + hidden_norm + 5-layer k_proj/v_proj KV ring write) on a dedicated GPU0 side stream inside the M=16 target verify CUDA Graph immediately after the last tapped layer (Layer 49 of 52), hiding ~0.8 ms of context commit behind target layers 49-51 and lm_head (0.80 -> 0.00 ms on trunk accept, 0.25 ms amortized across ZE tree branches), and skip context commits for early prefill chunks ending >2048 tokens before prompt end."
hardware:
  - NVIDIA GeForce RTX 3090 (sm_86)
hardware_features:
  - CUDA Graph fork/join via cuEventRecord and cuStreamWaitEvent on a side stream
  - concurrent kernel execution during peer PCIe all-reduce waits
model_features:
  - DFlash-2 drafter tapping target layers [1, 13, 25, 37, 49] of 52
  - sliding-window 2048 drafter KV ring
  - block-16 verification
models:
  - Muse-Glimmer-1.5-30B
bottleneck: latency/launch
projects:
  - project: mgx
    status: default
    date: 2026-12-19
    result: "2x NVIDIA GeForce RTX 3090 (230 W cap, Muse-Glimmer-1.5-30B + DFlash-2, M=16 verify): ctx commit wall time dropped from ~0.80 ms to 0.00 ms on linear/trunk accept (0.25 ms amortized with ZE tree branch compaction); skips 100% of drafter context commits for prefill chunks ending >2048 tokens before prompt end."
lineage:
  origin: "Applies CUDA Graph side-stream fork/join specifically to overlap DFlash-2's 5-layer context KV ingest behind target layers 49-51 and lm_head (and prune prefill chunks outside the drafter's 2048 sliding window) in mgx."
  credit:
    - mgx contributors
  source_urls:
    - https://github.com/lxe/mgx
  confidence: high
related:
  - dflash-block-diffusion-drafter
  - side-stream-graph-branches
  - zero-entropy-speculation-tree-verify
  - cuda-graph-draft-loop
---

## What it does

A DFlash-2 drafter conditions on hidden-state taps captured from 5 target layers — on `Muse-Glimmer-1.5-30B`, those
taps are captured immediately before target layers `[1, 13, 25, 37, 49]` out of 52. Naively waiting until verification
finishes to run `commit_dflash_context` (`fc [5H -> H]` + `hidden_norm` + 5 layers of `k_proj`/`v_proj` into the
drafter's FP16 KV ring) adds `~0.8 ms` to the critical path every step. Similarly, during long-prompt prefill,
committing every chunk wastes work on tokens that will be evicted from the drafter's 2048-token sliding window before
generation starts.

Firing `enqueue_commit_context_side` speculatively on GPU0's side stream **inside the `M = 16` verify CUDA Graph**
immediately after Layer 49's tap is written overlaps the entire drafter context commit with target layers 49, 50, 51,
and the 202K `lm_head`.

## How it works

1. **In-graph side-stream fork/join:**
   - Immediately after Layer 49's pre-layer tap is written to the 5-tap staging buffer on GPU0's main stream, record
     `ev_taps_ready` on the main stream and wait on `ev_taps_ready` on GPU0's `side` stream.
   - On `side`, enqueue `fc` (`[16, 25600] -> [16, 5120]`), `hidden_norm`, and all 5 drafter layers' `k_proj`/`v_proj`
     writes for all 16 rows into the drafter's KV ring starting at `block_start`, then record `ev_ctx_done`.
   - Meanwhile, GPU0 and GPU1 execute target layers 49, 50, 51 (including six TP=2 PCIe sync barriers where GPU0 SMs
     are otherwise idle) and `lm_head`. Before the verify graph finishes, the main stream waits on `ev_ctx_done`.
   - CUDA Graph capture traces the cross-stream events, so the full fork/join replays in one graph launch.
2. **Instant cursor commit vs tree-branch fallback:**
   - When verification accepts a sequential prefix `[0, 1, ..., L-1]` (always true in `linear` mode and whenever the
     trunk wins in `ZE`/`MZE`), the drafter KV ring already holds exact K/V for `block_start .. block_start + L`
     (unused tail slots `L..15` are overwritten on the next step). Committing costs **0.00 ms** — just advancing
     `ctx_len = block_start + L`.
   - Only when a non-trunk `ZE`/`MZE` tree branch wins does `commit_verified_tree_dflash` compact taps and re-commit
     the accepted `L` rows (`~0.25 ms` amortized).
3. **Sliding-window prefill chunk pruning:**
   - Because DFlash-2 attends only over the last `2048` context tokens, skip `commit_dflash_context` completely on any
     prefill chunk whose end position is `> 2048` tokens before the end of the prompt.

## Why it fits the hardware and the model

During target layers 49–51 under asymmetric TP=2 on dual RTX 3090s, GPU0 spends ~2.5 ms waiting on GPU1 over PCIe 3.0
x4 across six all-reduce barriers. GPU0's SMs are idle during those waits, so executing DFlash-2's `~0.8 ms` context
commit on GPU0's side stream finishes for free before `lm_head` completes.

## Results

Measured on 2× NVIDIA GeForce RTX 3090 (230 W cap, `Muse-Glimmer-1.5-30B` + DFlash-2) in `mgx`:
- **Sequential `ctx` commit (baseline):** `~0.80 ms/step`.
- **Overlapped in-graph side-stream commit (`linear` / trunk accept):** **`0.00 ms/step`** (`verify` unchanged at
  `25.49 ms/step`).
- **Overlapped in-graph side-stream commit (`ZE` 16-node tree):** **`0.25 ms/step`** amortized (non-trunk branch
  compaction only).

## Tradeoffs and pitfalls

- **Ring headroom for speculative tail writes:** Speculatively writing all 16 rows requires at least `16` slots of ring
  headroom beyond `SWA_WINDOW = 2048` (`cap >= 2064`) so tail writes past `L` never overwrite live window slots needed
  on the next step.
- **Tree-branch invalidation:** Whenever a non-trunk tree branch is accepted (`path != [0..L)`), the speculative KV
  entries written for sequential slots `0..15` must be overwritten via `compact_tree_taps` + `commit_dflash_context`.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [lxe/mgx](<https://github.com/lxe/mgx>)

## Related techniques

- [DFlash/DFlash2 block-diffusion drafter](<./dflash-block-diffusion-drafter.md>)
- [Side-stream graph branches for independent decode work](<../launch-fusion/side-stream-graph-branches.md>)
- [Zero Entropy Speculation (ZE exact & MZE monotone) 16-node tree over DFlash-2 lattice](<./zero-entropy-speculation-tree-verify.md>)
- [CUDA-graph the draft model / MTP draft loop](<./cuda-graph-draft-loop.md>)

<!-- END GENERATED REFERENCES -->
