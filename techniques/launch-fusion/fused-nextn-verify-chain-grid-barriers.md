---
id: fused-nextn-verify-chain-grid-barriers
name: Fuse Qwen4 NextN verifier chains with shared-memory totals and software grid barriers
category: launch-fusion
secondary_categories:
  - speculative
  - linear-attention-ssm
summary: Replace short-kernel verifier chains with bit-exact fused launches that keep pack8 totals
  in shared memory and fuse producer/consumer stages, including a persistent GR decode kernel
  across two software grid barriers. On W7900 the 4-row NextN verify pass fell from 14.097 to
  13.594 ms across the landed fusions and the graph shrank from 952 to 726 nodes, with identical
  tokens and acceptance.
hardware:
  - Radeon Pro W7900 (gfx1100)
hardware_features:
  - W7900 48 GB, ROCm PM4 timestamp traces
  - software grid barriers with agent-scope release/acquire atomics
  - pack8 Q8_0/Q4_K/Q5_K/Q6_K small-row kernels
model_features:
  - Qwen4-35B-A3B hybrid GDN + full-attention model
  - NextN MTP verifier at 2-4 rows
  - gated recurrent (GR) decode stages
models:
  - Qwen4-35B-A3B (UD-Q4_K_XL)
bottleneck: latency/launch
related:
  - software-grid-barrier-parity-counters
  - graph-replay-safe-flags-and-dependency-counters
  - in-house-persistent-megakernel-attempts
  - reusable-target-verify-graph-device-accept-commit
  - speculative-rollback-journal-copy-minimization
  - retained-pm4-graph-submission
projects:
  - project: hipengine
    status: default
    date: 2026-12-18
    result: "W7900 Qwen4 NextN 4-row verify pass: GDN inputs+conv+state rows and shared down+combine 14.097 -> 13.886 ms (launches 952 -> 882); GR write+norm/down+inject/up+gated-mean across two grid barriers 13.668-13.795 -> 13.594-13.737 ms (nodes 882 -> 726); combined 4-row 13.594 ms; bit-exact vs the chains for rows 2-4 and identical 65-token MTP IDs/acceptance"
lineage:
  origin: Implemented in hipEngine's gfx1100 Qwen4 NextN verifier kernels; the fusions preserve the standalone chain's exact arithmetic for 2-4 rows while removing launches and intermediate writes.
  credit:
    - shisa-ai/hipEngine contributors
  confidence: high
  source_urls:
    - https://github.com/shisa-ai/hipEngine
    - https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kernels/hip_gfx1100/quant/gguf_k_gemv.py
    - https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kernels/hip_gfx1100/qwen4_exp.py
    - https://github.com/shisa-ai/hipEngine/blob/main/benchmarks/EXPERIMENTS.md
---

## What it does

The NextN verifier processes 2-4 draft rows through a chain of short kernels: GDN QKV/gate
projections, the exact verify convolution and state-row snapshots, shared-expert down projection
and gated combine, and the GR write/norm/down/inject/up path. Each boundary costs a launch and
often writes an intermediate that the next kernel immediately reads. The fusions keep the
accumulators in shared memory and, for the GR path, run the three stages in one persistent kernel
with two software grid barriers.

## How it works

**GDN inputs + conv + state snapshots.** The pack8 QKV/gate projections keep their totals in
shared memory and run the exact K4 verify convolution and state-row snapshots in the same
launch, so `qkv_out` is not written. The fused variant is selected only for captured 2-4-row
verify passes whose recurrence does not need the QKV scratch; peer-prefill keeps the unfused
chain.

**Shared down + combine.** The Q8_0 shared-expert down projection keeps pack8 totals in shared
memory and applies the verifier's routed/shared gated combine in the same launch.

**GR decode across two grid barriers.** A persistent 128-thread kernel runs write+norm, rank-256
down+inject and up+gated-mean. Write+norm uses two logical lanes per thread so its reduction tree
matches the standalone 256-thread kernel bit-for-bit. Inject logits are assigned one `(row,
branch)` task per block so they hide under the down columns. Down columns use the wave-scale
Q8_0 path with unroll 4 at 73 registers and eight blocks per CU; the grid is 384 blocks. The
barrier uses 256 zeroed bytes per scratch with an arrival counter and a generation word 64 bytes
away, agent-scope release/acquire atomics and a relaxed load poll.

## Why it fits the hardware and the model

Small-row verification is latency- and launch-dominated on a single W7900. At 2-4 rows the
GEMMs do not have enough work to hide dozens of kernel boundaries, and the verifier repeats this
chain every speculative cycle. Fusing only bit-exact producer/consumer pairs keeps the strict
parity required for MTP acceptance while removing 70 launches for the GDN/shared fusions and 156
for the GR path. Keeping the same arithmetic is essential: a changed accepted-token count shifts
the speculative cycle budget and can erase a launch win.

## Results

W7900 gfx1100, Qwen4-35B-A3B UD-Q4_K_XL, PM4 timestamp traces, same binary with variants hidden
and enabled:

| Fusion | 4-row pass | 3-row pass | Launches / nodes |
|---|---|---|---|
| GDN inputs+conv+state + shared down+combine | 14.097 to 13.886 ms | 12.906 to 12.699 ms | 952 to 882 (4-row) |
| GR write+norm/down+inject/up across two barriers | 13.668/13.698/13.795 to 13.594/13.619/13.737 ms | 12.504/12.603/12.595 to 12.243/12.449/12.464 ms | 882 to 726 |
| Fused GR kernel alone | about 25.5-27.2 us/call | — | 156 fewer launches |

Validation was bit-exact against the native chains for rows 2-4, inject on/off, float/BF16 block
input, and 50 repeated iterations per row count to stress barrier state. A 65-token code-p4096
MTP visit produced identical generated IDs and acceptance with the fused variants on/off (55
proposed, 41 accepted). A single-block 512-thread router select+cast+verify-map candidate was
rejected: 16.5 us/call versus 9.0 + 5.6 us unfused.

## Tradeoffs and pitfalls

- **Barrier state must be owned and reset.** The fused GR kernel uses a persistent grid barrier
  buffer owned by the scratch object; repeated launches rely on the generation word, and the
  stress test exists because a stale barrier state hangs rather than corrupting output.
- **Only fuse shapes with an exact arithmetic match.** The GDN and shared-down fusions are
  restricted to captured 2-4-row verify passes; do not route peer-prefill or arbitrary shapes
  through them.
- **Launch savings are not automatically time savings.** The GR fusion nets about 0.5-1.4% of
  pass time because down columns re-read a 32 MB normalized plane and up is capped at 384
  concurrent blocks; a larger win needs a layout change that shares the activation or removes the
  redundant reads, not more launch merging.
- **Keep the unfused chain registered.** It is the fallback, the strict reference and the parity
  oracle for each fused variant.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine>), [Citation 2](<https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kernels/hip_gfx1100/quant/gguf_k_gemv.py>), [Citation 3](<https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kernels/hip_gfx1100/qwen4_exp.py>), [Citation 4](<https://github.com/shisa-ai/hipEngine/blob/main/benchmarks/EXPERIMENTS.md>)

## Related techniques

- [Software grid barriers: parity-alternating counters and spin-wait polling](<../low-level-gpu/software-grid-barrier-parity-counters.md>)
- [Graph-replay-safe flags, epoch counters and grid barriers](<./graph-replay-safe-flags-and-dependency-counters.md>)
- [Home-built persistent megakernels with grid barriers (mostly rejected)](<./in-house-persistent-megakernel-attempts.md>)
- [Reusable target-verification graph with device-side accept and selected-state commit](<../speculative/reusable-target-verify-graph-device-accept-commit.md>)
- [Speculative rollback journal: omit append-only KV and fold mutable snapshots into producers](<../speculative/speculative-rollback-journal-copy-minimization.md>)
- [Retained PM4 indirect-buffer submission for captured HIP decode graphs](<./retained-pm4-graph-submission.md>)

<!-- END GENERATED REFERENCES -->
