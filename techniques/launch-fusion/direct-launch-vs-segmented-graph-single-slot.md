---
id: direct-launch-vs-segmented-graph-single-slot
name: Direct launches instead of per-layer graph segments for single-slot decode
category: launch-fusion
secondary_categories:
  - serving-system
summary: "When a single-slot decode path cannot use a whole-step graph, launch the kernels directly instead of capturing and replaying 97 per-layer graph segments; on gfx1151 with Qwen3.8-Flash-Next this avoided graph capture on fresh requests, won all 30 timed pairs, and produced exact logits and state."
hardware:
  - AMD Radeon 8060S / Strix Halo (gfx1151, 120 GiB unified memory)
hardware_features:
  - HIP graphs
  - stateless per-layer graph segments with bit-exact self-validation
  - direct kernel launches
model_features:
  - 24-head sparse QSA plus GDN hybrid MoE decoder
  - 48 layers, two captured segments per layer plus the output head
  - single resident request slot
models:
  - Qwen3.8-Flash-Next (UD-Q4_K_XL)
bottleneck: latency/launch
related:
  - cuda-graph-per-decode-step-shape
  - budgeted-whole-step-replay-capture
  - cuda-graph-lifetime-safety-rules
  - graph-replay-safe-flags-and-dependency-counters
  - decode-small-kernel-fusion-sweep
projects:
  - project: hipengine
    status: default
    date: 2026-12-20
    result: "gfx1151 Qwen3.8-Flash-Next UD-Q4_K_XL BF16 single-slot greedy, context 4096, prefix cache and MTP off: fresh graph cache 92+9 request median segmented -> direct 901.21 -> 808.20 ms and fresh 1024+65 4598.36 -> 4481.01 ms; warm 92+9 812.25 -> 808.02 ms and warm 1024+65 4507.23 -> 4479.64 ms; direct won 30/30 timed pairs, 40/40 pairs matched token IDs, exact logits and final KV/GDN/PLE/index state vs segmented, ΔNLL +0.000164 vs strict, retrieval 16/16, public tasks 10/10"
lineage:
  origin: "Measured in hipEngine on gfx1151 after whole-step replay was unavailable for the 24-head Qwen3.8-Flash-Next layout; the production plan switched single-slot autoregressive decode from the per-layer segmented graph cache to the existing direct execution path."
  credit:
    - shisa-ai/hipEngine contributors
  confidence: high
  source_urls:
    - https://github.com/shisa-ai/hipEngine
    - https://github.com/shisa-ai/hipEngine/blob/main/benchmarks/EXPERIMENTS.md
---

## What it does

Qwen3.8-Flash-Next on gfx1151 normally splits single-slot decode into stateless per-layer graph segments: two captured segments per layer around the eager stateful mixer work, plus the output head, for 97 graph segments per transition. That works when the stateful attention, GDN, indexer and KV writes can stay eager between segments, but it is not the same as capturing the whole step. The 24-head Flash-Next layout cannot use Qwen4-35B-A3B's 16-head ordered workspace for whole-step replay.

For single-slot Flash-Next, direct launches beat replaying those 97 segments. The same layer functions execute eagerly, without capturing or launching graph objects. On a fresh cache this skips the first capture entirely; even with every graph resident, direct execution won every measured pair on gfx1151.

## How it works

- **One plan policy, one slot.** The gfx1151 UD-Q4_K_XL `production` and `fast` plans declare a direct single-slot AR policy. The AR batch constructor disables segmented graph capture only when that policy is selected and the runner owns one state slot. A single request on a wider runner still uses segmented graphs, and strict, Qwen4-35B-A3B, the discrete backend and the staging runner keep their existing policies.
- **Same layer code, no graph wrapper.** Each Flash-Next layer has a pre-mixer unit (hyper-connection read and the input projections) and a post-mixer unit (output projection, hyper-connection write, FFN read, MoE and write) around the eager stateful mixer. With segmented graphs those two units are captured per `(layer, rows, expert-down policy)` key, and the output head is captured as another unit. Each capture first runs an eager reference, replays once and rejects any bitwise mismatch to eager. Direct launches call the same eager units and output head directly, so the authoritative arithmetic path is unchanged.
- **No attention, weight or scheduling change.** The policy changes only submission: attention selection, weight storage, sampling, prefill scheduling and the graph kernels are untouched. Because the segmented path is self-validated against eager, direct execution and segmented execution are expected to agree; the implementation also checks full logits and final state against segmented production.
- **Fallbacks stay available.** Segmented graphs remain for multi-slot runners and for plans that do not declare direct single-slot decode. `strict` remains unchanged, and the segmented graph cache stays the comparison arm for timing and quality gates.

## Why it fits the hardware and the model

Flash-Next's stateful mixer work cannot enter the per-layer segments, so the segmented path pays graph capture and 97 graph launches per transition for only the stateless pieces. On the gfx1151 APU those per-segment graph launches cost more than launching the kernels directly, and a fresh request pays the capture cost for all 97 segments before it gets a replay. Direct launches remove both costs. The 24-head layout leaves whole-step replay unavailable, so this is the useful alternative: a whole-step graph might beat both, but segmented graph timing does not predict that result.

The effect is largest on fresh short requests, where capture dominates. On warm requests the gap is small but consistent, because the graph launches are a smaller fraction of a step that is already running long enough to hide more overhead. Keeping multi-slot runners on segmented graphs preserves the shared-batch path where per-layer segments still cover more rows.

## Results

Radeon 8060S / gfx1151, ROCm 10.2.0, Qwen3.8-Flash-Next UD-Q4_K_XL (all four shards), BF16 KV, context 4096, one slot, prefix cache and MTP off, greedy, ignore EOS. One warmup pair and three measured pairs per input, alternating arm order; a fresh graph cache before each fresh-cache request. Request wall time medians in milliseconds, with ranges:

| Cache | Prompt + output | Pairs | Segmented | Direct |
| --- | ---: | ---: | ---: | ---: |
| Fresh | 92+9 | 3 | 901.21 (900.99-902.57) | 808.20 (808.11-808.95) |
| Fresh | 1024+65 | 3 | 4598.36 (4597.85-4599.14) | 4481.01 (4480.59-4481.64) |
| Warm | 92+9 | 3 | 812.25 (812.05-814.15) | 808.02 (807.42-810.01) |
| Warm | 1024+65 | 6 | 4507.23 (4504.38-4509.70) | 4479.64 (4475.81-4480.99) |

Direct also won warm 511+17, 2023+65, 2045+33, 3584+65 and 1024+129, for 30/30 timed pairs, and all 40 pairs including warmups matched token IDs. At warm 1024+65, decode took 3685.46 -> 3656.86 ms. The segmented arm recorded 873 captures, 197,783 replays and no rejects; the direct arm executed 2,048 transitions with no graph launches.

The quality gate through the single-slot AR serving owner used context 20,480 and a 4096-token prefill cap. Each pass covered 49,524 prompt and 3,358 gold tokens. Three passes matched segmented production on every logit row and on final KV, GDN, PLE and index state including pooled keys, all finite. Direct ran 10,032 transitions without a graph launch. Mean production-minus-strict negative log likelihood was +0.000164 nats/token, largest category +0.003360 (Japanese), and both paths got 16/16 retrieval answers at 8K and 16K. Strict, segmented production and direct production matched on all ten public tasks; a stream cancelled after three tokens matched five controls on the reused slot; `LLM.generate()` on 2049 tokens reproduced the control with eight direct steps and no graph activity. The change passed 451 focused tests and the full suite passed 30,220 tests with 252 skips.

## Tradeoffs and pitfalls

- **Single-slot only.** The policy is bound to a runner with one state slot. A single request on a wider runner still uses segmented graphs; do not disable segments globally.
- **Keep the segmented path tested.** It is still the path for multi-slot runners, strict profiles and plans that do not select direct single-slot decode. The graph cache's capture-and-self-validate behavior is also the reference that proves the captured segments are exact.
- **Fresh and warm numbers answer different questions.** The fresh-cache win includes avoided capture, while the warm win is the replay-versus-direct submission difference. Report both; a warm-only measurement understates the short-request benefit and a fresh-only measurement overstates steady-state gain.
- **Do not extrapolate to whole-step replay.** The 24-head layout cannot use the 16-head ordered workspace today. If an ordered workspace for 24 heads becomes available, measure whole-step replay directly rather than inferring its result from segmented-graph timings.
- **Exactness is a gate, not an assumption.** Direct launches are the eager reference used to validate captures, but any change to the direct path must still compare full logits and KV, GDN, PLE and pooled index state against segmented production and strict. The measurements here are gfx1151 only, with BF16 KV and prefix cache and MTP off.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine>), [Citation 2](<https://github.com/shisa-ai/hipEngine/blob/main/benchmarks/EXPERIMENTS.md>)

## Related techniques

- [CUDA/HIP graph capture of the whole decode step, one graph per step shape](<./cuda-graph-per-decode-step-shape.md>)
- [Budgeted whole-step graph replay by remaining transitions and attention mode](<./budgeted-whole-step-replay-capture.md>)
- [CUDA graph capture and lifetime safety rules](<./cuda-graph-lifetime-safety-rules.md>)
- [Graph-replay-safe flags, epoch counters and grid barriers](<./graph-replay-safe-flags-and-dependency-counters.md>)
- [Profile-driven fusion of small decode glue kernels](<./decode-small-kernel-fusion-sweep.md>)

<!-- END GENERATED REFERENCES -->
