---
id: fixed-fragment-index-scratch-free-attention
name: Static WMMA fragment indexing to avoid per-thread scratch
category: attention-kernels
secondary_categories:
  - low-level-gpu
  - launch-fusion
summary: In a shared-row WMMA decode-attention kernel, replacing dynamic probability-vector
  inserts with value selects at fixed even/odd fragment indices removes the 64 B of private
  memory per work item that gfx1151 otherwise allocates. The kernel is numerically identical,
  and on gfx1151 it removed the only scratch-bearing dispatch in the decode step so the graph
  became eligible for native PM4 submission.
hardware:
  - Radeon 8060S (gfx1151)
  - Radeon Pro W7900 (gfx1100)
hardware_features:
  - WMMA attention fragments and lane exchange through shuffle
  - private/scratch memory census from rocprofv3 kernel trace
  - native PM4 transport that refuses scratch-bearing dispatches
model_features:
  - grouped-query attention with a small number of KV heads
  - BF16 KV cache and shared-row decode/verify attention
models:
  - Muse Glimmer 1.5 30B (UD-Q4_K_XL)
bottleneck: latency/launch
related:
  - muse-glimmer-shared-row-wmma-decode-verify
  - budgeted-whole-step-replay-capture
  - retained-pm4-graph-submission
  - gqa-packed-decode-attention
  - decode-small-kernel-fusion-sweep
projects:
  - project: hipengine
    status: default
    date: 2026-12-20
    result: "gfx1151 Muse Glimmer 1.5 decode attention: dynamic fragment indexing used 64 B scratch per work item on all 52 layers; static even/odd value selects reduced scratch to zero across the 526-dispatch decode step with all 12 operator cases exact, max relative L2 0.001710 vs float64, and 13 GPU attention tests passing"
lineage:
  origin: Fixed in hipEngine's Muse Glimmer decode-attention kernel while enabling native PM4 replay on gfx1151; the same shared attention source also serves gfx1100.
  credit:
    - shisa-ai/hipEngine contributors
  confidence: high
  source_urls:
    - https://github.com/shisa-ai/hipEngine
    - https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kernels/hip_gfx1100/attention/muse_glimmer_decode_attention.hip
    - https://github.com/shisa-ai/hipEngine/blob/main/benchmarks/EXPERIMENTS.md
---

## What it does

The kernel builds each lane's probability fragment from an exchanged score and a partner value.
Writing that value to `p_frag[2*j + half_id]` or `p_frag[2*j + (half_id ^ 1)]` looks like a
simple register write, but the dynamic index prevents the compiler from keeping the fragment
fully in registers. On gfx1151 each work item then receives 64 bytes of private scratch. The
kernel selects the same values at fixed indices `2*j` and `2*j+1` instead, eliminating the
private allocation without changing the arithmetic.

## How it works

After the shuffle exchange, both lanes hold `mine` and `partner`. Instead of choosing the
destination index from the lane's half id, each lane computes both fixed elements:

- element `2*j` is `partner` when `half_id` is nonzero, otherwise `mine`;
- element `2*j+1` is `mine` when `half_id` is nonzero, otherwise `partner`.

This is the same assignment as before for both lanes, but the destination indices are
compile-time constants. The compiler can keep the fragment in registers, and no per-work-item
private memory is reserved. The change is local to the fragment-building loop; the attention
math, KV access and combine path are untouched.

## Why it fits the hardware and the model

On gfx1151 the native PM4 path rejects dispatches that use private memory, so a single
scratch-bearing kernel family can block whole-step replay even when every other kernel is
eligible. Muse Glimmer's decode step has 52 attention layers, all sharing this kernel, so the
64 B allocation was the entire scratch census. Removing it is both a resource cleanup and the
precondition for the transport change. The fix also matters on gfx1100, where the same source
serves the kernel and private memory may still reduce occupancy even when PM4 is not in use; that
effect was measured on gfx1151 and should be re-measured before claiming a gfx1100 occupancy gain.

## Results

gfx1151, Muse Glimmer 1.5 30B UD-Q4_K_XL, BF16 KV:

| Check | Result |
|---|---|
| Cached `rocprofv3 --kernel-trace` of 1024+9 decode step | 0 scratch across 526 dispatches; previously 64 B per work item on all 52 attention layers |
| Operator parity | All 12 cases matched the previous kernel, including 1/7/33/4096 rows and tile boundaries |
| Error vs float64 | Max relative L2 0.001710, max absolute 0.006588 |
| GPU tests | 13 attention tests passed |

The kernel change alone left HIP graph speed flat (1024+33 warm median 3978.37 to 3979.12 ms);
the replay win came from then submitting the now-scratch-free graph through PM4.

## Tradeoffs and pitfalls

- The mechanism is compiler-visible indexing, not a numerical change. Verify both lane halves
  explicitly; a select with the condition reversed swaps probabilities between lanes and can
  still pass loose end-to-end checks.
- Re-run the scratch census after attention changes. Any new scratch-bearing dispatch in the
  graph re-blocks native PM4 submission, and the failure appears as a transport refusal rather
  than a numerical error.
- The measurement here is gfx1151. The source also serves gfx1100, but the scratch allocation
  and occupancy effect should be re-measured there before claiming the same win.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine>), [Citation 2](<https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kernels/hip_gfx1100/attention/muse_glimmer_decode_attention.hip>), [Citation 3](<https://github.com/shisa-ai/hipEngine/blob/main/benchmarks/EXPERIMENTS.md>)

## Related techniques

- [Shared-row WMMA decode/verify attention with absolute 64-key splits for exact AR parity](<./muse-glimmer-shared-row-wmma-decode-verify.md>)
- [Budgeted whole-step graph replay by remaining transitions and attention mode](<../launch-fusion/budgeted-whole-step-replay-capture.md>)
- [Retained PM4 indirect-buffer submission for captured HIP decode graphs](<../launch-fusion/retained-pm4-graph-submission.md>)
- [GQA row packing in decode/verify attention so each KV row is read once](<./gqa-packed-decode-attention.md>)
- [Profile-driven fusion of small decode glue kernels](<../launch-fusion/decode-small-kernel-fusion-sweep.md>)

<!-- END GENERATED REFERENCES -->
