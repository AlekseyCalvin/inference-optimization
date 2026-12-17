---
id: gdn-decode-one-token-nontemporal-state
name: One-token GDN decode step with the store in the update loop, then non-temporal state traffic
category: linear-attention-ssm
secondary_categories:
  - low-level-gpu
  - methodology
summary: Reshape the GDN step for a single token - one block per head, 512 threads, no sk/sq double
  buffer, the state store inside the update loop - which removes a 172 B scratch spill and takes the
  step from 20.77 to 13.31 us (-35.9%); then move the 3.1 MB state write and read off L2 with
  non-temporal stores and loads, 15.25 -> 12.84 us cold (-15.8%) and 21.01 ms / 47.60 t/s per window,
  both bit-exact. The variants around the store lost - LDS staging +5.9%, a store moved behind the
  commit +41%, and a state prefetch +0.32 ms, whose premise (8.17 vs 20.70 us) came from a
  microbenchmark copy that had left the store out.
hardware:
  - 2x AMD Instinct MI50 (gfx906, wave64, 32 GB VRAM), layer-split across the two cards
  - 125 W board cap, 32K context, GDN state fully resident
hardware_features:
  - 4 MB L2 per die, overrun by 36 rotating 3.1 MB states (113 MB working set)
  - global_store_dword / global_load_dword with the glc and slc bits (L2 bypass on gfx906)
  - 64 KB LDS per block
  - 116 VGPR per lane and 0 B scratch after the spill is gone; 172 B scratch before
model_features:
  - Gated DeltaNet, 36 layers, 128x128 recurrent state per value head
  - one token per decode step, 36 GDN launches per window
  - state read exactly once and written exactly once per step, no reuse inside the step
models:
  - Qwen3.8-Flash-Next (IQ3_S)
bottleneck: memory bandwidth
related:
  - gdn-decode-register-resident-state
  - gdn-decode-transposed-zero-barrier
  - gdn-decode-persistent-prefetch
  - gdn-state-half-precision-storage-fp32-math
  - gdn-gated-rmsnorm-half-warp
  - gdn-decode-value-column-split
  - gdn-chunked-wy-tensor-core-prefill
  - move-thread-arrays-to-lds-to-avoid-spill
  - launch-bounds-register-cap-occupancy
  - load-cache-path-qualifiers
projects:
  - project: other:project-maya
    status: default
    date: 2026-11-21
    result: "GDN alpha/beta projection with a 5-way unroll and fusion: 7.84 -> 5.48 us (-30.1%),
      layer group -9.1%, bit-exact, 2x MI50 gfx906 layer-split, 32K, 125 W"
  - project: other:project-maya
    status: rejected
    date: 2026-11-23
    result: "Two further projection variants on the same chain did not reach the window: -0.40% and
      -0.02%, both bit-exact; the GDN region is 5.70 ms (25.7%) of the window, of which the
      GDN kernels alone are 1.57 ms (7.1%), and the in-engine step ran 25.8 us against 8.17 us in
      the microbenchmark (3.1x L2 loss with the MoE block in between)"
  - project: other:project-maya
    status: rejected
    date: 2026-11-23
    result: "State prefetch across the MoE block: +0.32 ms in 2/2 rounds (slower), the recurring
      kernel 20.70 us hot at 304 GB/s, prefetch itself costs 3.1-6.3 us, and the premise was wrong:
      cold data costs 2.7 us per layer, not 17.6, because the microbenchmark copy had omitted the
      store (8.17 vs 20.70 us)"
  - project: other:project-maya
    status: experimental
    date: 2026-11-24
    result: "Unified state layout across 16 readers, flag default off: micro 12.65 -> 9.65 us
      (-23.7%), but the decode launches the multi-token kernel (grid 6144x4, 128 VGPR, 172 B
      scratch, 24.22 us per launch, 36 layers x 56 windows), so end-to-end was -0.032 ms (-0.15%)
      with a 2:2 sign split; KL 0.00000 over 995 positions at 100% top-1 with a different binary
      hash, which is why log-prob KL, not the hash, is the gate for a layout change"
  - project: other:project-maya
    status: default
    date: 2026-11-24
    result: "One-token step kernel: 20.77 -> 13.31 us (-35.9%), 116 VGPR / 172 B -> 0 B scratch,
      grid 6144x4; window 21.48 -> 21.04/21.08 ms
      (-0.405 ms, -1.89%) and 46.55 -> 47.45 t/s, KL 0.00000 over 995 positions, bit-exact"
  - project: other:project-maya
    status: rejected
    date: 2026-11-24
    result: "Routing the decode onto the already fused step kernel instead of the new one-token form:
      the guard condition occurs 0 times in the autoregressive decode (one token, one keep entry,
      36 per window), and the no-keep branch would have been faster at 8.33 us; the register-group-2
      spill fix was not bit-exact and was dropped"
  - project: other:project-maya
    status: default
    date: 2026-11-24
    result: "Non-temporal state store: 15.25 -> 14.32 us cold and 12.71 -> 12.46 us warm; a control
      with the L1 bit alone was 15.11 us, so the gain is the L2 bypass, not the L1 bypass; a
      store-only reference of 3.1 MB ran 4.65 us (675 GB/s), so the bytes are not the cost, the L2
      allocation is"
  - project: other:project-maya
    status: default
    date: 2026-11-24
    result: "Non-temporal state load on the same rows (no reuse, one block per row): 14.32 -> 12.84 us,
      -15.8% together with the store, window 21.01 ms / 47.60 t/s, KL 0.00000 over 995 positions,
      canonical output in 12/12 runs"
  - project: other:project-maya
    status: rejected
    date: 2026-11-24
    result: "LDS staging of the state store (64 KB per block): +5.9% (16.15 vs 15.25 us), because the
      store is already fully coalesced at 512 B per block and staging adds 3.1 MB of LDS traffic and
      two barriers and saves no bytes"
  - project: other:project-maya
    status: rejected
    date: 2026-11-24
    result: "Moving the store behind the commit: compute core is 8.70 us, but registers and LDS die
      with the block, so the commit must re-read (floor 9.42 us) for 18.12 us (+41%); even the
      fiction that the commit only writes (4.65 us) gives 13.35, above the 12.84 it was meant to beat"
  - project: other:project-maya
    status: experimental
    date: 2026-11-24
    result: "Counting the routes first: over 31 windows the decode takes the one-token path 1152
      times, replay 36, conv 36, and commit/commit-long/multi 0 times - commit and replay run once
      per request, not 36 times per window. Non-temporal commit 19.12 -> 15.85 us (-17.1%), n=8
      30.30 -> 25.90 (-14.5%), replay n=1 20.79 -> 18.12 (-12.8%), yet the window median was 21.03
      vs 21.14 = no effect, as expected from 36 x (15.85 + 18.12) us per request (0.001% of the
      window)"
  - project: other:project-maya
    status: rejected
    date: 2026-11-24
    result: "Non-temporal loads on the conv history and the hbuf: the conv sign flips run to run
      (noise) and the hbuf load cost +0.07 to +0.14 us in 3/3 runs; switch kept only as a
      measurement knob, default off"
lineage:
  origin: Found in this project's own measurement chain on 2x MI50. A resource census of the GDN
    decode kernels showed that the kernel the decode actually launches is a multi-token form
    spilling 172 B of scratch per thread, while a single-token form of the same arithmetic needs
    none, and a parity run showed multi-token T=1..8 is bitwise equal to the single-token form. The
    cache-bit part came from the follow-up question - a 3.1 MB state written and read once per step
    costs L2 allocations it can never reuse - and was measured against a control that kept the L1
    bit only. Streaming stores for GDN state exist elsewhere (see the transposed zero-barrier
    entry, where they protect L2 from snapshot copies on sm_86); the explanation here is the
    opposite direction - both the store and the load bypass L2 on gfx906, and the prefetch that
    filled L2 then became harmful.
  credit:
    - Bman0815 (@Bman0815, Project Maya MI50 measurements)
    - DeepSeek V4.1 Flash (1017), entry drafting from measured data
  confidence: high
  source_urls:
    - https://github.com/mw00/project-maya
---

## What it does

The GDN step of a decode token touches a 3.1 MB recurrent state per launch, 36 times per window, and
on this box the launch does not reuse it: every step reads the state once and writes it once. Two
changes came out of that, in order:

1. **One-token form of the step kernel.** One block per head, 512 threads, no sk/sq double buffer,
   the state store inside the update loop. The multi-token form the decode was launching carried a
   172 B scratch frame per thread (a spill); the one-token form needs 0 B. Step time 20.77 ->
   13.31 us (-35.9%), window 21.48 -> 21.04/21.08 ms (-1.89%), 46.55 -> 47.45 t/s.
2. **Non-temporal state traffic.** The 3.1 MB store and the 3.1 MB load are marked so they do not
   allocate in the 4 MB L2, which is already full with the rotating states of the other layers.
   15.25 -> 14.32 us for the store, 14.32 -> 12.84 us with the load as well (-15.8% together), window
   21.01 ms / 47.60 t/s.

Both are bit-exact (KL 0.00000 over 995 positions, top-1 100%, identical perplexity, canonical output
in every run). The interesting part is what did **not** work, because all three rejected variants were
aimed at the same store: LDS staging (+5.9%), moving the store behind the commit (+41%), and a state
prefetch that was supposed to hide the traffic (+0.32 ms) and whose whole premise came from a
benchmark that had left the store out.

## How it works

### The one-token step kernel

The step kernel is templated on whether it stores, and the one-token instantiation differs from the
multi-token one in three ways: one block per (sequence, value head) instead of a row tile, 512 threads
instead of the tile's thread count, and no sk/sq double buffer - with one token there is nothing to
double-buffer. The state store moves into the update loop, so the state is written once as it is
produced instead of being staged and written afterwards. Grid 6144x4.

The resource effect is the point: the one-token form is 116 VGPR per lane with 0 B of scratch, where
the multi-token form the decode had been launching carried a 172 B scratch frame per thread (128 VGPR
in the launch trace). That scratch frame is the difference between 20.77 and 13.31 us.

One trap cost 1.4 us in the first build: an early `if (n <= 0) return;` placed **before** the state
reads serialised the load of the keep count and delayed every block. The guard belongs on the store
and the output only; with it moved, the kernel reached 13.31 us.

### Non-temporal store, and the control that explains it

`__builtin_nontemporal_store` on gfx906 emits `global_store_dword ... glc slc` - 32 such instructions
in the ISA of the kernel, with the resource usage unchanged (116 VGPR, 0 B scratch).

```
cold (36 rotating 3.1 MB states, 113 MB > 4 MB L2)   15.25 -> 14.32 us
warm (state still in L2)                             12.71 -> 12.46 us
control, L1 bit only (write still allocates in L2)   15.11 us
store-only reference, 3.1 MB                          4.65 us = 675 GB/s
```

The control is what makes the mechanism legible: bypassing L1 alone gives 15.11 us against the 15.25
baseline, while adding the L2 bypass gives 14.32. And 3.1 MB in 4.65 us means the DRAM side is not
the limit - the cost was allocating lines in a 4 MB L2 that already holds the other layers' states,
evicting what the next kernels need.

### Non-temporal load on the read side

The same argument holds for the read: each state row is touched by exactly one block and never again
inside the step, so caching it is pure pollution. `__builtin_nontemporal_load` on the same rows took
the step from 14.32 to 12.84 us; together with the store that is -15.8% against the 15.25 us cold
baseline.

### The three variants that lost

**LDS staging (64 KB per block).** The idea was to stage the store through shared memory. It cost
+5.9% (16.15 vs 15.25 us): the store is already fully coalesced at 512 B per block, so staging adds
3.1 MB of LDS traffic and two barriers and saves no bytes.

**Store behind the commit.** Let the compute core finish at 8.70 us and let the commit write the
state afterwards. Structurally dead: registers and LDS die with the block, so the commit has to
re-read the state, which sets a floor of 9.42 us and gives 18.12 us (+41%). Even the fiction that the
commit only writes (4.65 us, the store-only reference) lands at 13.35 - above the 12.84 it was meant
to beat.

**State prefetch across the MoE block.** This one had a plausible story: the in-engine step measured
25.8 us against 8.17 us in the microbenchmark, a 3.1x gap attributed to L2 loss across the MoE block
in between, so prefetching the state during the MoE block should have recovered it. Measured: +0.32 ms
in 2/2 rounds. The premise was wrong. The 8.17 us copy had no `base[r * row_stride] = s[r]` store in
it; with the store the kernel is 20.70 us hot (304 GB/s), and cold data costs 2.7 us per layer, not
17.6. The prefetch itself costs 3.1-6.3 us per layer. Removing it entirely after the non-temporal
path landed gained another 9.30 us per layer, because the prefetch filled exactly the L2 that the
non-temporal path bypasses - 3.1 MB of double traffic and zero hits.

### Counting the routes before tuning them

A route counter showed what the decode actually calls over 31 windows: one-token 1152 times, replay
36, conv 36, and commit / commit-long / multi **0** times. Commit and replay run once per request (a
checkpoint), not 36 times per window, which is why the non-temporal commit - 19.12 -> 15.85 us
(-17.1%), n=8 30.30 -> 25.90 (-14.5%), replay 20.79 -> 18.12 (-12.8%) - moved the window median not
at all (21.03 vs 21.14). 36 x (15.85 + 18.12) us per request is 0.001% of the window.

## Why it fits the hardware and the model

The state is 3.1 MB per launch and there are 36 layers, so the working set is 113 MB against a 4 MB
L2. Every state line allocated in L2 evicts a line some other kernel is about to use, and because the
state has no reuse inside a step, none of those allocations can pay back. gfx906 exposes the L2
bypass directly through the glc/slc bits on the global load and store, which is why a source-level
nontemporal builtin is enough - no policy descriptors, no cache-hint encoding.

The one-token form fits because the decode really is one token per step: the sk/sq double buffer of
the multi-token kernel exists to overlap the scan and the update across tokens, and with T=1 it only
cost registers. Dropping it removed the last 172 B of scratch, and 512 threads with 116 VGPR then sit
inside the register file without spilling.

It stops paying where the reuse appears: the multi-token and prefill paths read the state many times
per launch, and the same non-temporal treatment on the conv history and the hbuf was neutral to
harmful (+0.07 to +0.14 us for the hbuf in 3/3 runs). A state that is re-read belongs in L2.

## Results

Conditions unless stated otherwise: Qwen3.8-Flash-Next IQ3_S, 2x MI50 gfx906 wave64, layer-split,
state fully resident, 32K context, 125 W cap, one token per step.

| project | variant | conditions | result |
|---|---|---|---|
| maya | GDN alpha/beta projection, 5-way unroll + fusion | micro, GDN fixtures | 7.84 -> 5.48 us (-30.1%), layer group -9.1%, bit-exact |
| maya | two further projection variants | 2 profile runs | -0.40% / -0.02%, both bit-exact, in the noise; GDN region 5.70 ms (25.7%), kernels alone 1.57 ms (7.1%) |
| maya | unified state layout over 16 readers | 4 arms, 4 interleaved rounds | micro 12.65 -> 9.65 us (-23.7%), end-to-end -0.032 ms (-0.15%), sign 2:2, KL 0.00000 over 995 positions |
| maya | one-token step kernel | micro + 2 window rounds | 20.77 -> 13.31 us (-35.9%), 172 B -> 0 B scratch; 21.48 -> 21.04/21.08 ms (-1.89%), 46.55 -> 47.45 t/s |
| maya | routing onto the fused kernel instead | decode trace | condition occurs 0 times; no-keep branch would be 8.33 us |
| maya | non-temporal state store | cold, 36 rotating 3.1 MB states | 15.25 -> 14.32 us; L1-bit control 15.11 us; store-only 3.1 MB = 4.65 us (675 GB/s) |
| maya | non-temporal state store + load | cold | 14.32 -> 12.84 us, -15.8% together; 21.01 ms / 47.60 t/s |
| maya | LDS staging of the store | 64 KB per block | +5.9% (16.15 vs 15.25 us) |
| maya | store behind the commit | compute core 8.70 us | 18.12 us (+41%), floor 9.42 us; best case 13.35 > 12.84 |
| maya | non-temporal commit / replay | 31 windows, route-counted | 19.12 -> 15.85 us, 30.30 -> 25.90, 20.79 -> 18.12; window 21.03 vs 21.14 |
| maya | state prefetch across the MoE block | 2 rounds, opt-in | +0.32 ms (slower); removed afterwards: +9.30 us per layer |
| maya | non-temporal conv history / hbuf | 3/3 runs | conv sign flips (noise), hbuf +0.07 to +0.14 us |

## Tradeoffs and pitfalls

- **Measure the kernel the decode actually launches.** The unified-layout work cut a fused kernel
  from 12.65 to 9.65 us (-23.7%) bit-exactly, and the decode never called it - it called a multi-token
  kernel at 24.22 us per launch. A trace of the launch names costs minutes and would have redirected
  the whole round.
- **A microbenchmark without the store invents a problem.** The 8.17 us copy that motivated the
  prefetch campaign omitted the state store; the real kernel is 20.70 us hot. A whole lever, and a
  "recurrence at 95% of the ceiling" entry in the blocker list, rested on that number. Any kernel
  benchmark of a memory-bound step must write its output.
- **L2 bypass and prefetch are opposites.** The prefetch kept the state in L2, the non-temporal path
  avoids L2; running both cost 9.30 us per layer. Retire the prefetch when the bypass lands -
  otherwise a stale switch silently eats the gain.
- **A non-temporal hint is a cache hint, not a bandwidth trick.** The store-only reference already ran
  at 675 GB/s for 3.1 MB. What the hint bought was the absence of L2 allocation, which is why the
  L1-only control (15.11 us) shows almost nothing.
- **Position effects beat small levers.** In the same harness the same reference measured 21.05 ms in
  position 1 and 21.32-21.35 ms in position 3, a spread of about 1.4% - larger than the 0.3% a single
  window lever produces. Every window delta here is position-paired over rotated arms.
- **`full_sha` is not a bit gate for a layout change.** The layout round produced KL 0.00000 over 995
  positions with top-1 100% and identical perplexity at a *different* binary hash. Log-probability KL
  (plus arm-internal determinism) is the gate for index/layout work; the hash alone would have
  rejected a bit-exact change.
- **The unroll patch first landed on a kernel nobody calls.** The 5-way unroll gave 7.84 -> 5.48 us
  in the microbenchmark, but the decode calls `gdn_ab_multi` from the verify path, not the fused
  single-token projection; only the benchmark and the parity harness used the patched kernel. The
  follow-up patch that reached the served path is the one that shows up as +1.4% in the window.
- **Not measured here:** scaling blocks and warps for the recurrent kernel (48x4 row blocks, grid.y)
  towards 14 us per step, i.e. 0.23 ms per window; batching the g_z projection across layer
  boundaries (1.03 ms, 2560x2560 bf16, 13.1 MB, ~410 GB/s); and a fat conv+ab+z kernel (6 -> 5 nodes),
  which was measured at -0.02 ms fused and +-0.12 ms split, bit-exact and inside the noise. All three
  are open, not wins.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [mw00/project-maya](<https://github.com/mw00/project-maya>)

## Related techniques

- [GDN decode with the head's 128x128 state in registers, gated norm fused](<./gdn-decode-register-resident-state.md>)
- [Zero-smem, zero-barrier GDN decode with transposed state and streaming stores](<./gdn-decode-transposed-zero-barrier.md>)
- [Persistent prefetching GDN decode kernel](<./gdn-decode-persistent-prefetch.md>)
- [Half-precision (FP16/BF16) Gated DeltaNet recurrent state with FP32 math](<./gdn-state-half-precision-storage-fp32-math.md>)
- [Gated RMSNorm for GDN outputs with a half-warp per head](<./gdn-gated-rmsnorm-half-warp.md>)
- [Value-column split of a head across blocks in GDN decode](<./gdn-decode-value-column-split.md>)
- [Chunked WY-form gated delta rule prefill on tensor cores](<./gdn-chunked-wy-tensor-core-prefill.md>)
- [Move per-thread solve state into shared memory to stop VGPR spills](<../low-level-gpu/move-thread-arrays-to-lds-to-avoid-spill.md>)
- [Register caps and smaller per-warp work to raise occupancy class](<../low-level-gpu/launch-bounds-register-cap-occupancy.md>)
- [Load cache-path qualifiers: ld.global.nc, L1::no_allocate, L2::256B, evict_first](<../low-level-gpu/load-cache-path-qualifiers.md>)

<!-- END GENERATED REFERENCES -->
