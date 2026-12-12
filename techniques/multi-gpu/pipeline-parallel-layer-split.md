---
id: pipeline-parallel-layer-split
name: Pipeline-parallel layer split across GPUs (PP2, contiguous layer blocks)
category: multi-gpu
secondary_categories:
  - moe
  - speculative
  - methodology
summary: Give each GPU a contiguous block of layers and pass only the hidden state (plus any
  draft-model tap states, or a pipelined next verify window) across the link once per GPU boundary;
  on the project's no-P2P 2x RTX 3090 box it wins pure M=1 decode (q4x 110.3 vs 102.4 tok/s, later
  136.7 vs 127.7), while splitting each layer's experts across both GPUs wins speculative verify and
  prefill because many unique experts are active, so measure all topologies instead of guessing. On
  3x MI50 with no P2P the same split measured 31.779 ms per token on the AR path - 13.5% slower than
  a width-split expert layout at 27.474 - yet with the DFlash2 drafter it reached 19.72 ms per token
  (50.7 t/s) because its verify window can be pipelined against the CPU-lane answer, which the
  expert-split window cannot.
hardware:
  - "2x RTX 3090 (sm_86): GPU0 PCIe 4.0 x16, GPU1 PCIe 3.0 x4 via chipset, no P2P/NVLink"
  - 3x Tesla V100-16GB
  - RTX 5080 + RTX 3090
  - 2x-4x RTX 3090
  - 3x AMD Instinct MI50 (gfx906, wave64, 32 GB VRAM), no peer-to-peer
  - host with 256 GB RAM and a RAM disk for the active pack
  - various AMD/Intel pairs (Strata)
  - "3x-4x GTX TITAN X (Maxwell, sm_52) over dual-PLX PCIe 3.0 x16 (P2P OK)"
  - "2x RTX 3090 (sm_86)"
hardware_features:
  - mapped write-combined host memory handoff
  - cuStreamWaitValue32 / cuStreamWriteValue32
  - aggregate HBM bandwidth of two GPUs
  - gfx906 host-staged handoff with no peer-to-peer, one crossing per stage boundary
  - 60 compute units and 4 MiB L2 per MI50
model_features:
  - MoE top-8 of 256 routed experts
  - DFlash2 draft taps from target layers 19/23/27/31/35
  - Gated DeltaNet recurrent state per layer
  - MoE top-8 of 288 routed experts, 45 layers, expert width 2048 (GLM-5.3-Flash)
  - DFlash2 drafter on member 0 with taps read from the target model's KV ring
models:
  - Qwen4-35B-A3B
  - Qwen3.8-Flash-Next
  - GLM-5.3-Flash (IQ2_S tier)
bottleneck: PCIe
related:
  - moe-expert-split-across-gpus
  - lock-free-cross-gpu-handoff-mapped-host-wait-value
  - unique-expert-dedup-token-grouping
  - tensor-parallel-tp2-over-pcie
  - tensor-parallel-expert-split-without-p2p
  - dual-gpu-per-token-bubble-scheduling
  - multi-gpu-topology-porting-map
  - dflash-block-diffusion-drafter
  - slow-pcie-slot-second-gpu-options
projects:
  - project: q4x
    status: opt-in
    date: 2026-12-03
    result: "qwen4-best int8 KV, 2x RTX 3090: M=1 decode pp2 110.3 vs expert-split 102.4 tok/s; prefill
      560.7 vs 626.3 tok/s; DFlash2 122.4 vs 114.8-128.8 tok/s. After v0.1.0 kernels: M=1 pp2 136.7
      vs expert-split 127.7 tok/s. Expert-split stays default"
  - project: other:strata
    status: default
    date: unknown
    result: "2x RTX 3090 x16+x4: K=31 114-119 tok/s decode, K=27 130-136; 2x 2080 Ti on an AVX2 Xeon:
      decode 35.2 -> 51.0 tok/s with a plain split; alesha-pro 4x3090: second card +31-38% decode,
      cards 3-4 add only prefill, expert-helper cards -25-30%"
  - project: "other:sm52-llama-cpp"
    status: adopted
    date: 2026-12-06
    result: "4x GTX TITAN X (sm_52, dual-PLX PCIe 3.0 x16 P2P OK): on 40-layer hybrid GDN+MoE
      Qwen4-35B-A3B, -sm layer (248.6 pp512 / 38.46 tg128 raw; 54.5 tok/s w/ MTP) decisively beat
      -sm tensor (216.80 pp512 / 23.72 tg128) due to PCIe 3.0 AllReduce latency; conversely on
      dense 27B-31B models (Gemma-4-31B, Qwen3.8-27B, Muse-Glimmer-30B) 3-GPU -sm tensor with
      2-tier Hybrid Posted-Write/Event-DMA P2P AllReduce (28.5 us F32 / 21.7 us F16 at 63 KiB)
      beat -sm layer 1.91x-2.13x"
  - project: "other:sm52-llama-cpp"
    status: adopted
    date: 2026-12-12
    result: "2x RTX 3090 (sm_86, dedicated PCIe 3.0 x16 CPU root ports PHB, 370 W), Qwen4-35B-A3B:
      -sm layer with CUDA graphs and LM-head row sharding achieved 149.92 tok/s raw tg32 / 4,207
      pp512 (209.8-212.3 tok/s live SAM+MTP) on UD-Q4_K_XL and 115.95 tok/s raw / 149.3-175.4 tok/s
      live on full 8-bit UD-Q8_K_XL, decisively beating -sm tensor TP=2 (50.04 tok/s raw, 80
      all-reduces/token breaking CUDA graphs). When text-only Q4 fits on one 24 GiB card, running
      2x independent Project Maya v1.2.13 replicas (one per 3090, FITQ-4.0bpw, 65K ctx) scaled
      1.96x-1.99x to 364.3-368.3 tok/s aggregate decode and 10,697.8 tok/s aggregate 5K prefill
      with 0% prefill-vs-decode cross-GPU stall."
  - project: other:project-maya
    status: opt-in
    date: 2026-12-07
    result: "3x MI50, layers 0-15/15-30/30-45, AR path 31.779 ms per token (6 process starts, 0.39%
      spread, bit-exact 6/6, 30/30 logit gate); the same binary under a width-split expert layout
      measured 27.474 ms, so the layer split is 13.5% slower without a drafter"
  - project: other:project-maya
    status: default
    date: 2026-12-10
    result: "Production path with the DFlash2 drafter, 200 answer tokens at temperature 0 - 19.72
      ms per token = 50.7 t/s, 12.06 ms faster than the same layout's AR path; 10,286 VRAM slots
      across the three stages plus 2,544 in the RAM tier, 0.07 RAM fetches per token"
  - project: other:project-maya
    status: experimental
    date: 2026-12-10
    result: "RAM tier is not overlapped - the pool window is 0.038 ms against 0.514 ms of CPU work
      per layer, so the compute of every miss is exposed; a miss costs 0.155 ms at 2.046 MB (13.2
      GB/s effective) and 1.71 ms at 22.6 MB"
  - project: other:project-maya
    status: rejected
    date: 2026-12-10
    result: "Shrinking the tier from 96 to 70 GB costs 1.98 ms per token (6.1%) and drops the hit
      rate from 98.07% to 92.3%; at 60 GB the fetch count is 2.40 per token (2.06 ms), so the
      capacity saving is paid on every token"
lineage:
  origin: Pipeline (layer) parallelism is a long-standing general technique (GPipe/Megatron-style
    layer partitioning). The q4x PP2 mode and the M=1 vs verify topology analysis are original to
    the project's q4x sessions; Strata (Niko1221) had shipped a layer-split multi-GPU mode with
    pipelined speculative verify windows before q4x, and q4x studied Strata's 3x V100 layer split
    when comparing prefill. The 3x MI50 three-stage layout, its RAM-tier numbers and the comparison
    against a width-split expert layout on the same engine are this project's own measurements.
  credit:
    - the project team (asked whether a single x16 GPU would be faster, q4x step 273)
    - q4x agent swarm (cuda-kernels agent built PP2)
    - Niko1221 / @coldniko and Strata contributors
    - alesha-pro (4x3090 Strata measurements)
    - Aviv Sinai (@avivsinai, 3x-4x GTX TITAN X sm_52 measurements)
    - Bman0815 (@Bman0815, Project Maya 3x MI50 measurements)
  confidence: high
  source_urls:
    - https://github.com/Niko1221/Strata
    - https://github.com/alesha-pro/qwen38-flashnext-strata-4x3090
    - https://github.com/mw00/project-maya
    - https://github.com/avivsinai/llama.cpp
---

## What it does

With two GPUs and a model that fits across them, there are three basic placements:

- **Single GPU**: everything on the fast card.
- **Pipeline split (PP2)**: GPU0 runs layers 0..k, GPU1 runs layers k..L. Only the residual stream crosses the link,
  once per forward per boundary.
- **Expert split**: both GPUs take part in every MoE layer; GPU0 holds the dense backbone and half the experts, GPU1
  the other half, and they exchange activations and partial sums every layer.

PP2 crosses the link the fewest times. At batch 1 the two GPUs take turns, so it buys capacity, not parallelism.
Expert split crosses the link twice per layer, but both GPUs' HBM serves the experts at once. Which one wins depends on
how many unique experts a forward touches, and that changes between plain decode, speculative verify and prefill.

## How it works

### Variant A - q4x PP2 (mapped host handoff)

**q4x PP2.** `Topology::Pp2` in `crates/q4x-cuda/src/handoff.rs` (selected by `--topology pp2` or `Q4X_TOPOLOGY=pp2`):
GPU0 runs layers `0..split`, GPU1 `split..40` of Qwen4-35B-A3B. The handoff reuses the same mapped write-combined
host buffer as the expert split, with its own monotonic sequence counter (`seq_pp`, flags `PP_FWD`/`PP_BACK`) and
`cuStreamWaitValue32`/`cuStreamWriteValue32` (see [lock-free-cross-gpu-handoff-mapped-host-wait-value](<./lock-free-cross-gpu-handoff-mapped-host-wait-value.md>)). The measured
hop is 24.2 us at 4 KB (M=1) and 37.5 us at 32 KB (M=8). `pp_split_layer` sets the cut. The DFlash2 drafter reads
hidden states from target layers 19, 23, 27, 31 and 35, which straddle the cut, so the tap states are forwarded
across the link along with the residual and the drafter sees all five; the ARCHITECTURE doc's final layout is layers 0-19 on GPU0 and 20-39 on GPU1. Router logits are not
computed in advance for GPU1's layers (`model.rs:7784`).

**Why the answer differs by phase (q4x analysis).** At M=1 only 8 experts per layer run, about 20 us of work, so the
expert split's 40 layers x 2 hops per token cost more than they save. At M=5..8 in speculative verify, the birthday
problem predicts ~38-57 unique experts per layer out of 256 (later measured at 17-22 after deduplication for real
drafts), and splitting those across both GPUs' HBM nearly doubles the bandwidth serving them (~1,600 GB/s
aggregate). Prefill touches nearly all experts, so the same logic applies more strongly. The analysis was then
checked by building all three topologies and running them live.

### Variant B - Strata's layer split and its window options

**Strata's layer split.** Strata splits layers across cards (`--layer-split auto` or a first-layer list like `18` or
`16,32`; on the test 2x3090 a split at 0-22 / 23-47 for Qwen3.8-Flash-Next). Options worth copying:

- `STRATA_STAGE_TRIM` (default on): each card loads only its own layers' dense weights, and the freed VRAM goes to the
  expert cache.
- `STRATA_SPLIT_OVERLAP=1`: the handoff carries a ready flag, so the next stage's CUDA graph is launched while the
  earlier stage still runs and waits on the flag on its GPU. One stream sync and one graph launch per window leave
  the critical path. The wait is bounded by `STRATA_SPLIT_WAIT_MS` (default 30000).
- `--pipeline-windows 2`: the first card starts the next speculative verify window while the last card still
  verifies this one, guessing that this window is accepted whole and that the bonus token is the one the draft layer
  predicts. If the guess fails, the first card restores its state (two copies of its recurrent state, ~3 MiB per GDN
  layer) and rebuilds from the real tokens. Cost: a second verify window per card and 160 MiB less expert cache per
  card. Default on for AMD RDNA4 and two Intel Arc B-series cards; opt-in on NVIDIA.

### Variant C - three-stage split on 3x MI50 (15/15/15, no P2P)

The same mechanism at three stages, on cards without peer-to-peer. The cut is `SPLIT='15,30'`, so
each card owns a contiguous block of 15 of the 45 layers and the residual stream crosses the host
twice per token. Each card trims its dense weights to its own layers, and the freed VRAM becomes the
expert pool: **10,286 slots in VRAM across the three stages plus 2,544 in the RAM tier**, with 0.07
RAM fetches per token on the production path.

The AR path of this layout is **31.779 ms per token** (6 process starts, 0.39% spread, bit-exact
6/6). The same binary under a width-split expert layout (all 45 layers per card, expert width split
3/3/2) measured 27.474 ms - so on pure decode the layer split is **13.5% slower**, exactly because it
serialises the three stages at batch 1 while the width split keeps all cards busy on every layer.

With the DFlash2 drafter the ranking reverses. The production path - one short prompt, 200 answer
tokens at temperature 0 - measured **19.72 ms per token = 50.7 t/s**, i.e. **12.06 ms faster** than
its own AR path and 14.2 ms faster than the same drafter in a width-split window (33.95 ms). The
reason is the window, not the GEMM: in the layer split the verify window is pipelined, overlaps the
CPU-lane answer of the other group and cancels queued rows after a failed draft (`c(3) = 1.78`
rows), while the width-split window is one batched pass over all 45 layers per card and costs
`c(3) = 3.40` rows. A layer split is therefore the better host for a drafter even though it is the
worse layout for plain decode.

The RAM tier is the price of the third card's capacity, and it is not overlapped: the pool window is
**0.038 ms against 0.514 ms of CPU work per layer**, so a miss's compute is fully exposed. The tier
also does not behave like a copy. A miss costs **0.155 ms at 2.046 MB** (13.2 GB/s effective) and
1.71 ms at 22.6 MB, and the price is a host round trip, not the bytes - the same 2.24 MB copy kernel
measures 0.391 ms in isolation. Shrinking the tier from 96 to 70 GB costs 1.98 ms per token (6.1%)
and drops the hit rate from 98.07% to 92.3%; at a 60 GB tier the fetch count is 2.40 per token
(2.06 ms). A 30 GB pool (8,935 slots) needs 11.12 fetches per token and 10.85 ms of fetch plus
collective wait, 29% to 55% of the GPU stream; the hit rate at that size was not measured.

**Prefill crossings.** In prefill, a contiguous split crosses PCIe once per GPU boundary per chunk. Strata's 3x V100
setup (12/14/14 layers) crosses twice per forward for a 4,096-token chunk, where q4x's expert split paid a round trip
per layer per chunk. q4x answered by making prefill chunks larger (cutting round trips from 640 to 80) rather than
switching to PP for prefill.

## Why it fits the hardware and the model

the project's the test machine box has no P2P: GPU1 sits on PCIe 3.0 x4 through the chipset (~3.3 GB/s), and every crossing is a
host-staged hop of tens of microseconds. PP2 minimises the number of crossings, which matters most when the work per
layer is small (A3B MoE at M=1). Expert split pays per layer, which only works when each layer's expert work is large
enough to hide the hop. A model with a draft that taps target hidden states (DFlash2) adds tap forwarding to PP; a
model whose experts are too big for one card forces a split of some kind.

Strata's documentation adds a further case: when the CPU expert pool is the bottleneck (experts that do not fit in
VRAM are computed on the CPU), a layer split onto a second identical card pays most, because it moves expert work off
the CPU, not because of link traffic.

On 3x MI50 the split's value is the verify window, not the decode path. The AR path of 15/15/15 is 13.5% slower
than a width-split expert layout because three stages take turns at batch 1, but the same layout reaches 19.72 ms
per token with a drafter against 33.95 ms for the width split, because its window can be pipelined against the
CPU-lane answer and cancelled after a failed draft while the width-split window cannot. A model with a drafter and a
CPU expert lane therefore wants the layer split; a model without either wants the width split.

## Results

q4x, Qwen4-35B-A3B `qwen4-best.q4x`, int8 KV, 2x RTX 3090 (the test machine):

| Topology | Prefill 512 | Prefill 4096 | M=1 decode | DFlash2 |
|---|---|---|---|---|
| expert-split | 626.3 tok/s | 519.8 tok/s | 102.4 tok/s | 114.8-128.8 tok/s |
| pp2 | 560.7 tok/s | - | 110.3 tok/s | 122.4 tok/s (avg 3.12 accepted, 25.5 ms/step) |
| single | 523.1 tok/s | OOM | 99.5 tok/s | OOM |

PP2 used 11.45 / 11.40 GB on the two GPUs. With Profile A Q8 weights, M=1 was 110.7 (pp2) vs 103.4 (expert-split).
After the v0.1.0 kernels, raw M=1 decode (`--spec none`) was 136.7 tok/s (7.31 ms/token) for pp2 against 127.7 tok/s
(7.83 ms) for expert-split at a 0.48 split, but expert-split prefill reached 1,968-3,244 tok/s against pp2's
1,483 / 1,736 tok/s at 512 / 2048. Since the server always runs speculative decoding, expert-split stayed the default
and PP2 stayed as an A/B mode. Single GPU fits the weights (22.21 GiB without MTP) but leaves ~1 GiB for KV.

Strata (third-party, from its MULTI_GPU.md):

| Setup | Result |
|---|---|
| 2x RTX 3090, x16 + x4 | K=31: 114-119 tok/s decode; K=27: 130-136 |
| RTX 5080 + RTX 3090, Coder model, 32K | best split K=26: 16K prompt 2,039 tok/s, decode 84 / 110 (story / code) vs 5080 alone 1,726-2,017 and 83-87 / 88-105; a third card (2080 Ti) slowed decode to 68 / 90 |
| 2x RTX 2080 Ti 22 GB, Xeon E5-2696 v4 (AVX2) | decode 35.2 -> 51.0 tok/s, 11.6K prompt 672 -> 908 tok/s; window 70.06 -> 37.96 ms, mostly the CPU pool falling 9.52 -> 0.79 ms |
| 2x RTX A4000 made unequal, `auto` rule | prompt 945 -> 1,441 tok/s, decode 50.2 -> 65.9 |
| `STRATA_SPLIT_OVERLAP=1`, 2x RX 7900 XTX | code decode 53 -> 70.1 tok/s; on 2x A4000 within noise |
| 3x V100-16GB, Qwen4-35B Q4_K_M, 12/14/14 | prefill 2,550-2,626 tok/s at 4K, 6,327 tok/s at 94K |
| alesha-pro, 4x RTX 3090 | second card +31-38% decode; cards 3-4 add only prefill; using extra cards as expert helpers instead was 25-30% slower (engine 0.1.40) |

maya (3x MI50, gfx906, no P2P, GLM-5.3-Flash IQ2_S, layers 15/15/15):

| variant | conditions | result |
|---|---|---|
| AR path | one fixed prompt, 200 tokens, T=0, 6 process starts | 31.779 ms/token, 0.71% spread, bit-exact 6/6 |
| AR path, width-split expert layout | same binary, same prompt | 27.474 ms/token - the layer split is 13.5% slower |
| production with DFlash2 | 200-token prose answer, T=0 | 19.72 ms/token = 50.7 t/s; drafter -12.06 ms against AR |
| tier 96 -> 70 GB | fixed RAM tier, production path | 24.67 -> 26.65 ms, hit 98.07 -> 92.3%, cost 1.98 ms |
| tier 60 GB | fixed RAM tier | 2.40 fetches/token = 2.06 ms of fetch time |
| tier 30 GB pool | 8,935 slots | 11.12 fetches/token, 10.85 ms fetch + collective wait (29-55% of the GPU stream); hit rate not measured |

2x RTX 3090 (`sm_86`, dedicated PCIe 3.0 x16 CPU root ports `PHB`, 370 W), `Qwen4-35B-A3B` topology comparison (`llama.cpp` `-sm layer` vs `-sm tensor` vs 2x independent `Project Maya` replicas):

| Topology / Engine | Quant & Setup | Raw `tg32` (tok/s) | Live decode (tok/s) | Prefill (tok/s) | Notes |
|---|---|---:|---:|---:|---|
| `llama.cpp` `-sm layer` + CUDA graphs + LM-head shard | `UD-Q4_K_XL`, vision + 65K ctx | **149.92** | **209.8-212.3** (`SAM+MTP`) | 4,207 (`pp512`) | 1 crossing/token; graphs intact |
| `llama.cpp` `-sm layer` + CUDA graphs + `Q8_0` LM-head shard | `UD-Q8_K_XL`, vision + 65K ctx | **115.95** | **149.3-175.4** (`SAM+MTP`) | 3,846 (`pp512`) | Full 8-bit fits comfortably in 48 GiB |
| `llama.cpp` `-sm tensor` (TP=2) | `UD-Q4_K_XL` | 50.04 | — | — | 80 all-reduces/token break CUDA graphs |
| 2x independent `Project Maya v1.2.13` replicas (1 per GPU) | `FITQ-4.0bpw`, text-only, 65K ctx | — | **364.3-368.3** agg (`1.96x-1.99x`) | **10,697.8** agg (5.1K) | 0% decode stall under 5.1K prefill storm on peer GPU |

## Tradeoffs and pitfalls

- **GPUs idle alternately at M=1.** PP2's win comes from fewer crossings, not from parallel work. Its prefill is slower
  than expert split's.
- **Pick the cut by measurement.** q4x's `pp_split_layer = 18` hit a cuBLAS OOM on GPU1 and moved to 20. Strata's hand
  sweep on a 4060 Ti + 3060 found prompt rates 582 / 693 / 762 / 802 / 803 tok/s for K = 12 / 18 / 24 / 28 / 32, while
  its old rule chose K = 3 (452 tok/s).
- **Size the exchange buffers for prefill.** q4x's `OFF_PP_STREAMS` region was sized for `MAX_EXCHANGE_TOKENS = 16`
  and overflowed when `PREFILL_CHUNK = 64` went through it; `MAX_PP_TOKENS` (2048) now sizes prefill handoffs.
- **Draft taps must cross too.** With DFlash2, every tap layer on the far side of the cut adds bytes to the handoff.
- **More cards can be slower.** A weak third card made Strata's 5080 + 3090 pair slower; Strata's auto mode prints a
  `FEWER CARDS` line when its cost model predicts that dropping a card is faster.
- **Pipelined verify windows are speculation on speculation.** They need state snapshots for rollback and are switched
  off beside batching, helper caches and repetition penalties.
- **The layout ranking depends on the phase.** On 3x MI50 the layer split is 13.5% slower than a width-split expert
  layout (31.779 vs 27.474 ms/token) and 42% lower time with the drafter (19.72 vs 33.95 ms/token). A
  topology decision made on the AR path alone would have picked the wrong layout for production.
- **The split's advantage is the cheap window, and the window needs a partner.** The layer-split window overlaps the
  CPU-lane answer of the other group and can cancel queued rows; without a CPU lane the same staggering becomes a
  second model pass (+22.95 ms per round on the width-split layout). Check that the overlap partner exists before
  transplanting the mechanism.
- **The RAM tier is compute, not a copy.** A miss costs 0.155 ms at 2.046 MB (13.2 GB/s effective) because the host
  computes the expert, and the CPU lane is not overlapped (0.038 ms pool window against 0.514 ms work per layer).
  Fetch counts follow the VRAM pool, not the RAM-tier size: raising the RAM tier from 25 to 40 GB left the fetch
  counts integer-identical and the texts byte-identical.
- **Capacity is paid per token.** 96 -> 70 GB of VRAM costs 1.98 ms (6.1%) and 5.8 points of hit rate; at 60 GB the
  fetch alone is 2.06 ms per token. The tier that fits is a throughput decision, not a free memory saving.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Niko1221/Strata](<https://github.com/Niko1221/Strata>)
- [alesha-pro/qwen38-flashnext-strata-4x3090](<https://github.com/alesha-pro/qwen38-flashnext-strata-4x3090>)
- [mw00/project-maya](<https://github.com/mw00/project-maya>)
- [avivsinai/llama.cpp](<https://github.com/avivsinai/llama.cpp>)

## Related techniques

- [Expert-split MoE across GPUs with routing-frequency balance and disjoint expert caches](<../moe/moe-expert-split-across-gpus.md>)
- [Lock-free cross-device handoff via flags in mapped write-combined host memory (cuStreamWaitValue32/WriteValue32)](<./lock-free-cross-gpu-handoff-mapped-host-wait-value.md>)
- [Unique-expert dedup: group tokens by expert, load each expert once](<../moe/unique-expert-dedup-token-grouping.md>)
- [Tensor parallel TP=2 over PCIe without P2P (viable for a dense 27B, rejected for small-active MoE and for MLA q/o splits on x4)](<./tensor-parallel-tp2-over-pcie.md>)
- [Tensor-parallel expert split across three GPUs without peer-to-peer (TP3, width-split experts)](<./tensor-parallel-expert-split-without-p2p.md>)
- [Shrinking dual-GPU per-token wait bubbles: late aux enqueue, in-kernel fenced flag store, GPU1 graph pre-launch](<./dual-gpu-per-token-bubble-scheduling.md>)
- [Porting map for a topology-specific multi-GPU engine to other GPUs and interconnects](<../methodology/multi-gpu-topology-porting-map.md>)
- [DFlash/DFlash2 block-diffusion drafter](<../speculative/dflash-block-diffusion-drafter.md>)
- [Handling a second GPU in a slow chipset PCIe slot](<./slow-pcie-slot-second-gpu-options.md>)

<!-- END GENERATED REFERENCES -->
