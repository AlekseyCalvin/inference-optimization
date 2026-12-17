---
id: engram-table-on-nvme
name: "Placement arithmetic for a 748B hybrid model: n-gram table on NVMe, backbone in VRAM plus host RAM"
category: offload-memory
secondary_categories:
  - model-specific
  - methodology
  - quant-weights
summary: In a 748.5B-parameter hybrid (552B backbone plus a 196.6B hashed n-gram table) the table is
  a lookup-only structure of 110.6 GB at IQ4_NL and 161.3 GB at Q6_K, so it belongs on NVMe and never
  competes for VRAM; the backbone remainder is 122.4 to 305.6 GB depending on the quant, and a budget
  of 96 GB VRAM plus 256 GB host RAM holds every tier up to Q4_K_XL at 297.9 GB with 54 GB spare.
  Capacity is therefore not the constraint - the rate of the tier that holds the remainder is, at a
  measured 12.7 GB/s over the host link against a 775 GB/s measured on-card read ceiling - and the
  table costs only the rows one token asks for.
hardware:
  - 3x AMD Instinct MI50 (gfx906, wave64, 32 GB VRAM)
  - host with 256 GB RAM
  - one NVMe drive, 937 GB, no second spindle
hardware_features:
  - 96 GB of VRAM in total plus 256 GB of host RAM as the resident budget
  - 12.7 GB/s measured host-to-device copy rate over PCIe without peer-to-peer
  - 775 GB/s measured pure-read ceiling on the card from a 520 MB read
  - row-lookup access pattern on the NVMe drive, no sequential scan of the table
model_features:
  - 748.5B parameters in 40 blocks, 384 routed experts, 6 used per token
  - a separate hashed n-gram table (Engram) of 196.6B parameters, read by row lookup only
  - a context of 1M tokens and a vocabulary of 129,280
  - the table and the backbone quantise independently, the table in the higher-precision type
models:
  - DeepSeek-V4.1-Flash-1017
bottleneck: memory bandwidth
related:
  - ngram-table-paged-from-ssd
  - ngram-embedding-table-off-gpu-async-row-gather
  - ram-tier-fetch-cost-gfx906
  - tiered-expert-placement-vram-ram-nvme
  - vram-budget-planning-and-fit-checks
  - ngram-embedding-table-quantization
  - engram-prefill-chunk-dedup-and-prefetch
  - background-page-cache-prewarm-mmapped-tables
projects:
  - project: other:project-maya
    status: experimental
    date: 2026-11-25
    result: "Quant tier table for the 748B hybrid on 96 GB VRAM plus 256 GB RAM (352 GB): the n-gram
      table takes 110.6 GB (IQ4_NL), 135.2 GB (Q5_K), 161.3 GB (Q6_K) or 202.8 GB (MXFP8) and stays
      on NVMe, the backbone remainder runs 122.4 GB (IQ1_S) to 305.6 GB (Q8_K_XL). Every tier fits -
      UD-IQ3_S at 262.3 GB remainder plus a 161.3 GB table leaves 90 GB spare, UD-Q4_K_XL at 297.9 GB
      remainder plus a 202.8 GB table leaves 54 GB spare. Budget arithmetic only, no run"
  - project: other:project-maya
    status: experimental
    date: 2026-12-09
    result: "GGUF headers of two published mixed quants read without downloading weights: 748.5B
      parameters, 40 blocks, 384 routed experts with 6 used per token, 1M context, vocabulary 129,280;
      the n-gram table is 196.6B parameters in IQ4_NL and ships as one 110.6 GB shard of its own; the
      two packs are 224.6 GB and 346.4 GB total with backbones of 114 GB and 236 GB, so the table plus
      backbone split is visible in the files themselves"
  - project: other:project-maya
    status: rejected
    date: 2026-11-25
    result: "Keeping the n-gram table in host RAM instead of on the drive does not fit and was dropped
      before a build - the Q6_K table is 161.3 GB and the IQ3_S backbone remainder is 262.3 GB against
      352 GB of VRAM plus RAM, so a RAM-resident table displaces backbone that has nowhere else to go.
      Reading the table in place costs a few rows per token instead"
lineage:
  origin: The tier split comes from reading the model card's own architecture (a 552B backbone plus a
    196B n-gram table) and the GGUF headers of two published mixed quants on this project's hardware.
    The access pattern is the one DeepSeek's Engram design implies - rows depend only on token ids -
    and this project's contribution is the placement arithmetic on one concrete memory hierarchy,
    plus the correction that the backbone, not the table, is what the budget has to hold.
  credit:
    - Bman0815 (@Bman0815, Project Maya MI50 measurements)
    - DeepSeek (Engram architecture)
    - DeepSeek V4.1 Flash (1017), entry drafting from measured data
  confidence: medium
  source_urls:
    - https://github.com/mw00/project-maya
---

> Drafted by an AI agent (DeepSeek V4.1 Flash, build 1017) from measured results; every number
> is traceable to the source data, and a human reviewed the text before submission.

## What it does

A 748B-parameter model does not fit on three 32 GB cards, and the intuitive reading is that it cannot
be hosted at all. The reading is wrong because the parameter count mixes two things that behave
differently. 552B parameters are a dense path (attention, dense layers, experts) that every token
multiplies, and 196B parameters are a hashed n-gram table (Engram) that a token only addresses: two
lookup layers, a few dozen rows each, never a full matrix.

So the placement question is not "where does the model go" but "which of the two belongs where". The
table goes to the SSD, because it is large, read sparsely and its rows are known before any layer
runs. The backbone goes into VRAM plus host RAM, because it is what the token actually streams. What
remains is a budget problem, and once it is written down the answer is that the budget holds - the
rate of the tier holding the backlog is what decides the token time.

## How it works

**The split.** Three numbers fix everything: total parameters, the table's share, and the quant of
each part. The table is a separate tensor role and quantises to a higher-precision type than the
experts (the reader used here accepts Q6_K, Q5_K, IQ4_NL, MXFP8 and F8_E4M3 for that role), so its
size is not a fraction of the backbone's but an independent tier entry.

| quant tier | table on NVMe | backbone remainder for VRAM plus RAM |
|---|---:|---:|
| UD-IQ1_S | 110.6 GB (IQ4_NL) | 122.4 GB |
| UD-IQ1_M | 110.6 GB (IQ4_NL) | 139.8 GB |
| UD-IQ2_XXS | 135.2 GB (Q5_K) | 165.3 GB |
| UD-Q2_K_XL | 135.2 GB (Q5_K) | 199.6 GB |
| UD-IQ3_XXS | 161.3 GB (Q6_K) | 233.5 GB |
| UD-IQ3_S | 161.3 GB (Q6_K) | 262.3 GB |
| UD-Q3_K_XL | 202.8 GB (MXFP8) | 282.3 GB |
| UD-Q4_K_XL | 202.8 GB (MXFP8) | 297.9 GB |
| UD-Q8_K_XL | 202.8 (MXFP8) | 305.6 GB |

**The budget.** 96 GB of VRAM (three 32 GB cards) plus 256 GB of host RAM is 352 GB. The largest
remainder in the table, 305.6 GB, still fits with room; the tier a first run would choose, Q4_K_XL at
297.9 GB against a 202.8 GB table, leaves 54 GB of headroom for KV, activations and staging. Two
consequences follow, and both were checked in the file headers rather than assumed. First, the table
is not a RAM question at all - it never occupies VRAM or RAM, whatever its quant. Second, a quant that
looks too big by total size can still fit, because the size it is judged by is the remainder, not the
file.

**What the table costs per token.** The rows a token needs are a function of the token ids, so the
read volume is rows times row width, not the table size. This is the same property that makes
prefill deduplication and chunk-start prefetch pay (see
[engram-prefill-chunk-dedup-and-prefetch](../model-specific/engram-prefill-chunk-dedup-and-prefetch.md)),
and the same one that lets the table sit on disk in the first place (see
[ngram-table-paged-from-ssd](ngram-table-paged-from-ssd.md)): what has to be in RAM is only the
backbone that the token streams.

## Why it fits the hardware and the model

The three tiers of this box differ by a factor of sixty and that factor, not the capacity, is what a
placement decision has to respect:

| tier | measured rate | what it decides |
|---|---:|---|
| VRAM, on-card read | 775 GB/s | the ceiling for anything resident on a card |
| host RAM over PCIe | 12.7 GB/s | the rate for any backbone byte that is not resident |
| NVMe (n-gram rows) | row lookups, a few KB per token | capacity for the table, not throughput |

A byte that has to come from the host tier therefore costs about sixty times what the same byte costs
on the card, which is why the fraction of the backbone that stays resident is the speed of the run and
why the same trade shows up on this hardware wherever an expert tier is priced
([ram-tier-fetch-cost-gfx906](ram-tier-fetch-cost-gfx906.md),
[tiered-expert-placement-vram-ram-nvme](tiered-expert-placement-vram-ram-nvme.md)). The n-gram table
sits outside that trade: its reads are small and can be issued before the layer that consumes them,
so it pays NVMe latency rather than host-link bandwidth.

The model property that makes the split safe is that the table's rows depend only on token ids. No
activation reaches the lookup, so the table can live on a device with a millisecond-scale latency and
still be overlapped by the GPU. A dense layer of the same size could not be placed there.

## Results

| observation | conditions | result |
|---|---|---|
| Tier table, 9 quant mixes | 96 GB VRAM plus 256 GB RAM, table on NVMe | every tier fits; largest remainder 305.6 GB, Q4_K_XL 297.9 GB with 54 GB spare, IQ3_S 262.3 GB with 90 GB spare |
| Header read of two published mixed quants | headers only, no weights downloaded | 748.5B parameters, 40 blocks, 384 experts with 6 per token, 1M context, vocabulary 129,280; the table is 196.6B parameters in IQ4_NL as one 110.6 GB shard; packs 224.6 GB and 346.4 GB, backbones 114 GB and 236 GB |
| Table held in host RAM | arithmetic against the same budget | rejected - 161.3 GB table plus 262.3 GB backbone remainder against 352 GB |
| Tier rates | measured on this box | 775 GB/s on-card read, 12.7 GB/s host link, so a host-tier byte costs about sixty times an on-card byte |

The table is budget arithmetic and header data; no token was generated for this entry. The rate that
matters for a real run - what fraction of the backbone stays resident and what the rest costs - is not
measured here and is not guessed.

## Tradeoffs and pitfalls

- **The total size is the wrong number to decide by.** A 346.4 GB pack fits a 352 GB budget only
  because 110.6 GB of it is a table that never needs to be resident. Compare remainders, per role,
  not file sizes.
- **A RAM-resident table displaces backbone.** At the Q6_K table size the table plus a mid-size
  backbone exceeds the whole budget, and the backbone byte is the one with no cheaper tier below it.
- **The table's quant is a quality choice, not a capacity choice.** Moving it from Q6_K (161.3 GB) to
  IQ4_NL (110.6 GB) frees drive space that nothing else on the box needs; what it costs in quality
  has to be measured separately.
- **The host tier is a rate, not a capacity.** Putting more of the backbone into RAM does not make it
  fast, it makes the token slower by 12.7 GB/s per byte; see
  [ram-tier-fetch-cost-gfx906](ram-tier-fetch-cost-gfx906.md) for the same lesson measured on a
  running engine.
- **Prefill is the exception.** A cold prefill chunk touches many distinct rows at once, so the table
  is not free there even though it is free in decode; that is what the dedup and prefetch work
  addresses.
- **Everything here is untested end to end.** The placement fits; whether the resulting token time is
  usable depends on resident fraction and expert tier, which this entry does not claim.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [mw00/project-maya](<https://github.com/mw00/project-maya>)

## Related techniques

- [N-gram / Engram table left on SSD and read row by row](<./ngram-table-paged-from-ssd.md>)
- [N-gram embedding (Engram/PLE) table kept off-GPU with token-id-triggered row gather overlapping layer 0](<../model-specific/ngram-embedding-table-off-gpu-async-row-gather.md>)
- [RAM-tier fetch cost on gfx906 (host-computed misses, per-token round trips, RAM-disk pack)](<./ram-tier-fetch-cost-gfx906.md>)
- [Tiered MoE expert placement across VRAM, host RAM and NVMe](<./tiered-expert-placement-vram-ram-nvme.md>)
- [VRAM budget planning: runtime reserve, full-context KV room, ballast tests and fit checks](<./vram-budget-planning-and-fit-checks.md>)
- [Quantizing the n-gram embedding (Engram / PLE) table to IQ4_NL, Q6_K or Q8_0](<../model-specific/ngram-embedding-table-quantization.md>)
- [Engram prefill: per-chunk row dedup and chunk-start prefetch](<../model-specific/engram-prefill-chunk-dedup-and-prefetch.md>)
- [Background page-cache pre-warm of large mmapped tables](<./background-page-cache-prewarm-mmapped-tables.md>)

<!-- END GENERATED REFERENCES -->
