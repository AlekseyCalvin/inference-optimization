---
id: output-head-row-split-under-tp
name: Output head split by vocabulary rows under tensor parallelism (2.36x, not 3x, and the exactness gate)
category: multi-gpu
secondary_categories:
  - sampling
  - gemm-gemv
  - methodology
summary: Under 3-way tensor parallelism on MI50s every rank already holds all layers, so the output
  head - the largest single matvec of the token, 521 MB - can be cut into three vocabulary ranges and
  computed in parallel; the head fell 835,0 -> 353,9 us (-481,1 us, -57,6%) and the join is bit-exact
  (46.310.400 of 46.310.400 head values equal, KL 0,0000). It is 2,36x and not 3x, because each rank's
  GEMV drops from 623 to 491 GB/s at a third of the width, leaving 132 GB/s (75 us per token) on the
  table. The same split costs acceptance wherever a shard runs a different reduction order - the draft
  head lost 14,1% acceptance while saving 0,86 ms per round, and a KL dump over a split head read
  103.424 never-written columns per row and reported 0,6836 nats instead of 0,0502.
hardware:
  - 3x AMD Instinct MI50 (gfx906, wave64, 32 GB VRAM)
  - PCIe host-to-device copies, no peer-to-peer
hardware_features:
  - wave64 execution model
  - host mailbox for the tensor-parallel reduction
model_features:
  - 154.880-row output head (Q6_K), 3360 bytes per row, 605 blocks of 256 rows
  - 45 layers, 288 routed experts, top-8 routing
  - greedy decode
models:
  - GLM-5.3-Flash (IQ2_S tier)
bottleneck: memory bandwidth
related:
  - vocab-sharded-sampling-across-gpus
  - fused-sharded-draft-head-topk
  - tensor-parallel-expert-split-without-p2p
  - screened-lm-head-exact-argmax
  - deterministic-multiblock-argmax-lowest-index
  - head-parallel-attention-mode
projects:
  - project: other:project-maya
    status: default
    date: 2026-12-10
    result: "Head split over the three TP3 ranks: 835,0 -> 353,9 us per token (-481,1 us, -57,6%),
      KL 0,0000 nats, head region bit-equal over 46,3 Mio values, join model 105.501 cases with 0
      deviations; per-card rate 623 GB/s unsplit against 491 GB/s split, i.e. 2,36x not 3x"
  - project: other:project-maya
    status: default
    date: 2026-12-10
    result: "KL dump over the split head: the token path wrote only the rank's own range, the dump
      copied all 154.880 columns and read 103.424 zeros per row (66,78% of the vocabulary); KL
      0,6836 with the zeros against 0,0502 with the tail assembled, top-1 83,89% against 87,11%"
  - project: other:project-maya
    status: rejected
    date: 2026-12-09
    result: "Draft head split three ways: head -49,1% but the token +0,16/+0,37 ms, because each
      rank's GEMV runs at a different n_out and reduces in a different order, so the drafts are no
      longer bit-equal"
  - project: other:project-maya
    status: rejected
    date: 2026-12-10
    result: "Draft head sharded across the three ranks with a top-k selector: 0,86 ms per round
      saved (-12,1%) and 14% acceptance lost, token +4,1% slower; requests 2 and 3 failed with
      HTTP 400 in 2/2 windows"
  - project: other:project-maya
    status: experimental
    date: unknown
    result: "Assembling the candidates from the existing shards instead of copying a 433-MB head:
      0,648 ms per draft round (Q8_0) and about 0,46 ms (Q6_K), with no +350 MB of VRAM and no +15 s
      load time; correctness verified on the host, GPU wiring not landed"
  - project: other:project-maya
    status: rejected
    date: 2026-12-08
    result: "Merging the three head shards on the device instead of the host (one kernel per member
      with a generation flag): 25,2 us per call (-57,6%) in the synthetic bench, but at the pillar
      at most 25 us per token = 0,09% - the expected -0,2 to -0,8 ms was 8-30x too high"
lineage:
  origin: Vocabulary-parallel output layers are standard in tensor-parallel serving. This layout is
    this project's own - the tensor-parallel build keeps all 45 layers on each MI50 and splits the
    head by whole quantisation rows, which is what makes the per-row dot identical on every rank.
    The draft-head variants, the device-side merge and the KL-dump tail defect were found and
    measured in the same build.
  credit:
    - Bman0815 (@Bman0815, Project Maya MI50 measurements)
    - DeepSeek V4.1 Flash (1017), entry drafting from measured data
  confidence: high
  source_urls:
    - https://github.com/mw00/project-maya
---

## What it does

In a tensor-parallel layout every rank holds all 45 layers, so a token is computed by all three
cards at once and the output head is the largest single matvec left: 154.880 rows of Q6_K weights,
3360 bytes per row, 521 MB read per token on one card. Splitting it by vocabulary rows is the
obvious move - rank 0 takes rows [0, 51456), rank 1 [51456, 103168), rank 2 [103168, 154880), which is a
third of the 605 blocks of 256 rows each - and every rank applies the **same** activation vector to
its own rows.

Measured, the head fell from **835,0 to 353,9 us per token (-481,1 us, -57,6%)** and the join is
exact: KL **0,0000** nats against the unsplit head, and **46.310.400 of 46.310.400** head values
bit-equal. A host model of the merge (105.501 cases: normal rows, all-negative rows, integer
lattices with ties, NaN and infinities, one member's block fully NaN, plus the real 154.880-row
shape) found 0 deviations.

Two numbers keep it honest. First, the speedup is **2,36x and not 3x**: the unsplit head runs at
**623 GB/s** (0,804 of the 775 GB/s per-card ceiling) and each split rank at **491 GB/s** (0,633), so
the narrower grid gives back **132 GB/s**, about 75 us per token that a better block geometry could
still recover. Second, exactness has a condition. The split is bit-equal because each rank gets
whole quantisation rows and the same activation vector - the per-row dot product does not depend on
how many rows sit next to it. The moment a shard runs a different reduction order (a different
`n_out`, hence a different K split), the drafts stop matching: the draft head saved **0,86 ms per
round (-12,1%)** and lost **14% acceptance**, making the token **4,1%** slower.

## How it works

### The split and the join

Each rank computes its row range into its own logits buffer. The pick merges the three candidates
with `>`, so a tie goes to the lower index - the same rule as the engine's plain argmax - which is
what makes the merged result identical to an unsplit head rather than merely close. No padding is
needed: 154.880 divides by 256 into 605 blocks, and both boundaries (51.456 and 103.168) land on
block boundaries, so every rank's GEMV sees whole blocks.

The activation vector is prepared once and handed to all three ranks unchanged. That is the detail
the exactness rests on: the quantised weights are read, not re-derived, and the per-row dot is the
same arithmetic on every rank.

### The KL-dump defect: a gate that measured its own buffer

The first quality check on the split head reported **0,6836 nats** against the layer split, and the
split's adoption was held open. The number was an artefact. Under the split, the token path writes only
the rank's own row range into the logits buffer; the dump path copied all 154.880 columns anyway.
The 103.424 columns outside rank 0's range - **66,78%** of the vocabulary - were never written and
read as exact zeros. Zeros sit above almost every real logit (the real tail's mean absolute logit is
2,015), so they pulled mass away from the true distribution.

Once the tail is assembled from the ranks, the same dumps give **KL 0,0502** and top-1 **87,11%**
against 83,89% with the zeros - a factor 13,6. The head region itself was bit-equal all along
(46.310.400 of 46.310.400 values, maximum difference 0,0000). The lesson is not "the split is fine";
it is that **a quality gate over a sharded buffer has to prove it read every shard**, and that a
plausible-looking KL number can be a read of uninitialised memory. The dump now assembles the shards
per member and refuses to emit on a gap instead of filling zeros.

### The repair: quantise once, then distribute

The working rule that comes out of both the head and the draft is: **quantise the matrix once, then
distribute whole rows of that one quantised copy, and pin one reduction order for every shard
width.** Under that rule the shards differ only in how many rows they own, the per-row dot is
identical, and the join is bit-exact - which is what the 46.310.400-value comparison shows for the
main head, and what the 105.501-case host model checks including ties and NaNs.

The draft head did the distribution without the second half of the rule. The slice boundaries were
verified exact on the host: three blocks covering [0, 154880) with no gap or overlap, two unaligned
boundaries (256 and 2.420 rows), and the merged top-16 matched the whole-head result in value and
index over 200 runs. The arithmetic was still not equal, because each rank's GEMV ran at a
different `n_out` and therefore summed K in a different order. The drafts drifted, and acceptance
fell 14,1%. A split that is arithmetically plausible on the host can still be a different function
on the device.

### Variants that did not pay

- **Draft head split three ways:** head -49,1%, token +0,16/+0,37 ms. Same cause as above.
- **Draft head sharded with a top-k selector:** -0,86 ms per round (-12,1%), -14% acceptance, token
  +4,1%; requests 2 and 3 returned HTTP 400 in 2/2 windows.
- **Device-side merge of the three shards** (one kernel per member with a generation flag, replacing
  a host join of three device-to-host copies, a spin, a pick and a host-to-device copy): **25,2 us
  per call (-57,6%)** in the synthetic bench, but at the pillar the whole join is at most 25 us per
  token = **0,09%**. The expected -0,2 to -0,8 ms was 8-30x too high because the join was never the
  cost.
- **Candidates assembled from the existing shards** instead of copying a 433-MB head: 0,648 ms per
  draft round (Q8_0), about 0,46 ms (Q6_K), no +350 MB of VRAM and no +15 s of load time. Correct on
  the host; the GPU wiring never landed, so it stays a measurement.

## Why it fits the hardware and the model

The head is the one dense shape where a third of the rows is still a large matrix: 154.880 rows is
605 blocks of 256, so each rank keeps about 200 blocks and the block grid stays wide enough to fill
60 CUs. That is why the split works at all - and why it does not scale linearly: at a third of the
width the same kernel drops from 623 to 491 GB/s, because the per-block overhead and the narrower
grid cost more than the bytes saved. Three cards buy 2,36x on this shape, not 3x.

It also fits the model's sampling path: greedy decode needs only each rank's best (value, id) pair,
so the split head does not force a full logit gather. The join is a few hundred bytes, and the tie
rule (lower id) makes the merged pick identical to the unsplit one - the same property the
vocabulary-sharded sampler relies on.

What it does not fit is speculation. A draft head is a small matvec inside a short round; splitting
it saves 0,86 ms of a 7,13 ms round and changes the drafts, and a draft that is not bit-equal to the
whole-head draft loses acceptance at the verifier. On the AR path the split is free quality-wise; on
the draft path it is not.

## Results

| project | variant | conditions | result |
|---|---|---|---|
| maya | head split over 3 ranks | TP3 AR, 3x MI50, 200 tokens, T=0, 5 profiler windows | 835,0 -> 353,9 us per token (-481,1 us, -57,6%); 623 -> 491 GB/s per card (2,36x) |
| maya | join exactness | logit dump, 900 positions; host model 105.501 cases | KL 0,0000; 46.310.400 of 46.310.400 head values bit-equal, max difference 0,0000; 0 deviations in the model |
| maya | KL gate over the split buffer | 154.880 columns per row, split head | 103.424 zero columns (66,78%) -> KL 0,6836, top-1 83,89%; tail assembled -> KL 0,0502, top-1 87,11% |
| maya | draft head, 3-way split | draft round 7,13 ms, spec 8, 200 tokens, T=0 | head -49,1%, token +0,16/+0,37 ms; drafts not bit-equal |
| maya | draft head, sharded top-k | 520,4 MB Q6_K head, 3 slices, 90 rounds | -0,86 ms per round (-12,1%), acceptance -14%, token +4,1%; HTTP 400 in 2/2 windows |
| maya | device-side merge | synthetic bench and pillar | 25,2 us per call (-57,6%) synthetic; at most 25 us per token = 0,09% at the pillar |
| maya | shard assembly without the copy | draft round, Q8_0 and Q6_K | 0,648 ms per round (Q8_0), about 0,46 ms (Q6_K); no +350 MB VRAM, no +15 s load |

## Tradeoffs and pitfalls

- **The split is 2,36x, not Nx.** 623 GB/s unsplit against 491 GB/s split: the narrower grid costs
  132 GB/s, about 75 us per token. Budget a split head at the per-shard rate, not at the whole-head
  rate.
- **A sharded quality gate must assemble every shard.** The KL dump copied 154.880 columns while the
  token path wrote 51.456, read 103.424 zeros and produced 0,6836 nats where the truth was 0,0502.
  Refuse to emit on a gap; never fill with zeros.
- **Exactness is a property of the reduction, not of the row ranges.** The draft slice boundaries
  were proven exact on the host (200 runs, no gap, no overlap) and the drafts still differed,
  because each rank's GEMV summed K in a different order at a different `n_out`. Verify the drafts
  bit-for-bit against the whole head before timing anything.
- **Quantise once, then distribute.** One quantised copy, whole rows per rank, one reduction order
  for every width. Re-deriving the shard's layout or letting the kernel choose a different K split
  per width is what turns a 0,86 ms saving into a 4,1% token loss.
- **A join is rarely worth a kernel.** The device-side merge was 57,6% faster in the bench and 0,09%
  of the token at the pillar. Measure the join's share before optimising it.
- **Draft and AR are different customers.** The AR head split is quality-neutral (KL 0,0000); the
  draft head split is not, because the verifier compares the drafts. Do not carry an AR result into
  the draft path.
- **Split cost shows up as acceptance, not as head time.** The head got 12,1% faster per round and
  the token got 4,1% slower. Report acceptance next to the head time.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [mw00/project-maya](<https://github.com/mw00/project-maya>)

## Related techniques

- [Sampling over a vocab-split lm_head across GPUs (local reduce, tiny gather)](<./vocab-sharded-sampling-across-gpus.md>)
- [Fused and vocab-sharded draft-head argmax/top-k reduction](<../speculative/fused-sharded-draft-head-topk.md>)
- [Tensor-parallel expert split across three GPUs without peer-to-peer (TP3, width-split experts)](<./tensor-parallel-expert-split-without-p2p.md>)
- [Low-precision screened lm_head with exact rescoring of survivors (Q80P bit-planes, INT8 screen)](<../sampling/screened-lm-head-exact-argmax.md>)
- [Multi-block vocabulary argmax with (value, lowest index) total order](<../sampling/deterministic-multiblock-argmax-lowest-index.md>)
- [Head-parallel mode: every GPU runs every session with a slice of attention heads](<./head-parallel-attention-mode.md>)

<!-- END GENERATED REFERENCES -->
