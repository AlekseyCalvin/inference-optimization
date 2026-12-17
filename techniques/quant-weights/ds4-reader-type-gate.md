---
id: ds4-reader-type-gate
name: A per-role ggml type gate decides whether a 748B-parameter MoE pack is readable at all
category: quant-weights
secondary_categories:
  - serving-system
  - offload-memory
  - quant-calibration
summary: An engine that reads published quant files in place, without converting them to bf16,
  cannot be sized - it has to be type-checked, and the accepted set differs per tensor role. For a
  748B-parameter MoE the reader takes 16 low-bit types for the routed experts and 15 for the dense
  matrices (MXFP4 is expert-only), 5 for the n-gram tables (Q6_K, Q5_K, IQ4_NL, MXFP8, F8_E4M3) and
  5 for the token embedding, so a pack can fit comfortably in the memory budget and still be
  refused, while plain Q4_0 (ggml type 2) and NVFP4 (type 40) are on no list at all. Header-only
  checks of two published mixed quants (224.6 GB and 346.4 GB, 120 expert matrices each) then decide
  the download before a byte of weights is fetched.
hardware:
  - 3x AMD Instinct MI50 (gfx906, wave64, 32 GB VRAM)
  - host with 256 GB RAM
  - NVMe for the n-gram tables
hardware_features:
  - no fp8 and no matrix cores, so low-bit weights are read and dequantised in the kernel
  - a memory hierarchy of VRAM, host RAM and NVMe that the pack is placed into
  - the pack is read in place - no conversion to bf16 at load
model_features:
  - 748B parameters in 40 blocks, 384 routed experts and 6 per token
  - a vocabulary of 129,280 and a context of 1M tokens
  - routed experts in low-bit types plus a separate n-gram table (Engram) in a higher-precision type
  - dense matrices cheap enough to stay at 5-8 bit while the experts carry the compression
models:
  - DeepSeek-V4.1-Flash-1017
bottleneck: other
related:
  - hybrid-gguf-mixed-tensor-recipes
  - sidecar-gguf-and-fp4-to-mxfp4-repack
  - gguf-container-custom-types-single-file
  - ngram-embedding-table-quantization
  - ggml-iq-codebook-expert-kernels
  - hotness-split-native-mxfp4-cold-requant
  - dead-end-map-of-killed-levers
projects:
  - project: other:project-maya
    status: experimental
    date: 2026-12-09
    result: "Static read of the reader's gate on a 748B-parameter MoE - 16 accepted types for the
      routed experts (Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_0, IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S,
      IQ3_XXS, IQ3_S, IQ4_XS, IQ4_NL and MXFP4), the same set without MXFP4 for the dense matrices,
      5 for the n-gram tables (Q6_K, Q5_K, IQ4_NL, MXFP8, F8_E4M3) and 5 for the token embedding
      (BF16, Q8_0, Q4_K, Q5_K, Q6_K); Q4_0, Q4_1, Q5_0, Q5_1, Q8_1, Q8_K, TQ1_0, TQ2_0, Q1_0, Q2_0
      and NVFP4 are on no list. No GPU run, no timing - this is a loadability fact"
  - project: other:project-maya
    status: experimental
    date: 2026-12-09
    result: "Two published mixed quants checked from their GGUF headers, without downloading weights
      - 5 shards, 224.6 GB: 105 of 120 expert matrices IQ1_S, 12 IQ1_M, 3 IQ2_XXS; 7 shards,
      346.4 GB: 65 IQ3_XXS, 14 IQ2_S, 8 IQ3_S, 33 MXFP4 - every expert matrix on an accepted list,
      so both would load; the n-gram tables of the smaller one are a separate shard in IQ4_NL, also
      accepted"
  - project: other:project-maya
    status: rejected
    date: 2026-12-09
    result: "A 4-bit pack whose experts are in NVFP4 (ggml type 40, four blocks with E4M3 scales) or
      whose dense matrices are plain Q4_0 (type 2) stops at the packer with \"ggml type <id>, which
      the engine does not read\" - same size class, different layout; the only way in is a
      requantisation pass over those tensors to MXFP4 or an IQ type, and that pass is not measured
      here"
lineage:
  origin: The gate is this project's own - a reader that takes GGUF shards in place, so the type of
    every tensor must be one its kernels implement, and the accepted set was narrowed role by role
    as kernels landed. The mixed-recipe practice of taking another publisher's low-bit experts next
    to one's own dense weights is prior art in the related entries; what is added here is the read
    side of it - the per-role accept list, and the header check that answers loadability before a
    download.
  credit:
    - Bman0815 (@Bman0815, Project Maya MI50 measurements)
    - DeepSeek V4.1 Flash (1017), entry drafting from measured data
  confidence: medium
  source_urls:
    - https://github.com/mw00/project-maya
    - https://github.com/ggml-org/llama.cpp
    - https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF
---

> Drafted by an AI agent (DeepSeek V4.1 Flash, build 1017) from measured results; every number
> is traceable to the source data, and a human reviewed the text before submission.

## What it does

A 748B-parameter MoE does not fit anywhere in one precision: the published low-bit tiers run from
about 225 GB to 306 GB, against a budget of 3x32 GB VRAM plus 8x32 GB host RAM = **352 GB**, with
the n-gram tables (196B parameters) on NVMe. So the choice of quant is not a preference, it is the
only decision that exists - and an engine that reads those quant files **in place**, without
converting them to bf16, turns that decision into a type question: every tensor must be in a type
its kernels actually implement.

The reader answers that question per tensor role, and the answers differ:

```
routed experts        Q2_K Q3_K Q4_K Q5_K Q6_K Q8_0 IQ1_S IQ1_M IQ2_XXS IQ2_XS IQ2_S
                      IQ3_XXS IQ3_S IQ4_XS IQ4_NL  + MXFP4                        (16)
dense matrices        the same 16 without MXFP4                                      (15)
n-gram tables         Q6_K Q5_K IQ4_NL MXFP8 F8_E4M3                                 (5)
token embedding       BF16 Q8_0 Q4_K Q5_K Q6_K                                       (5)
vectors and norms     BF16 F16 F32 I32 (always)                                     (4)
```

Two consequences are worth more than the list itself.

**The size does not decide, the type does.** Every tier in the table above fits the memory budget
(the 8-bit one at 305.6 GB is the tightest, the 3-bit at 282.3 GB the loosest), and every one of
them can still be refused - by a type in one role. A pack is loadable when *each* role is in its own
list, so "does this quant fit" and "will it load" are two questions with two different answers, and
only the second one is cheap to check.

**A type name is not a layout.** Plain `Q4_0` - ggml's oldest 4-bit format, the one a plain quantise
run emits - is on no list. `NVFP4` (ggml type 40, four blocks with E4M3 scales) is on no list,
although `MXFP4` (type 39, one block of 32 values with an E8M0 scale) is. All three are "4 bit";
none of them decodes with the same code. A pack in the wrong one of them is not slow, it is
unreadable.

## How it works

### The gate runs at two places, and both must agree

1. **The pack builder** walks the shards' tensor table before anything is written. A tensor whose
   type is not in its table ends the run:
   `"<file>: <tensor> has ggml type <id>, which the engine does not read"`. Rows that are not whole
   blocks of their type are refused the same way, so a hand-edited type cannot pass as valid.
2. **The pack report** re-derives the same thing from the written pack - geometry, a tensor map
   (name, type, file, offset, bytes, dimensions) and the tokenizer; no weights are copied. It labels
   each offender with the role and the type: routed experts in a type, a dense tensor in a type, an
   n-gram table in a type, the token embedding in a type - and exits non-zero (a pack that cannot
   load), separately from a pack whose description cannot be read.

Because the packer copies nothing, the type is carried from the foreign file to the engine
unchanged. That is the point of the design and the reason the gate has to be exact: there is no
conversion step in which a wrong type could still be repaired.

### Rules the gate enforces beyond "is this type known"

- **One type per role and block.** A layer whose experts of the same role are in several types is
  refused, and so is a layer whose gate and up matrices differ - the kernels instantiate one type per
  launch, so a mixed layer would need a dispatch per tile.
- **The expert list is not the dense list.** MXFP4 is accepted for routed experts and refused for
  dense matrices, because the dense path is a different kernel family. A publisher who carries the
  same 4-bit microscaling type through a whole model gets it half-loaded, not loaded.
- **The n-gram table is its own role.** It is read by the host from separate files, so its list is
  short and high-precision (Q6_K, Q5_K, IQ4_NL, MXFP8, F8_E4M3). A quant that ships its tables in
  Q4_0 loses the pack, whatever the experts look like.

### The type id that means two things

ggml's own enum ends at `COUNT = 43`, and one publisher assigned **43** to its own MXFP8 layout (33
bytes per 32 values) before upstream used the same number for `F8_E4M3` (one byte per value, no
block scales). The two are distinguishable only by the bytes a tensor spans, so the reader decides
by span: it computes the extent to the next tensor (or to the end of the file for the last one) and
refuses the file when the span matches one byte per value -

```
"<file>: <tensor> is in upstream's F8_E4M3 (ggml type 43, one byte a value without block scales)
 - the pack reads type 43 as the other layout only"
```

and it never takes a file that is *still downloading* for the second reading, because a truncated
span looks like a shorter type. Reading a header out of a partial download is therefore safe, but
only because the check accounts for it.

### Header-only loadability check

Because the pack builder needs only the shards' metadata (tensor names, types, dimensions,
offsets), loadability can be answered from a GGUF header - a few hundred kilobytes - before a
download. That is how the two published mixed quants above were judged: the 224.6 GB one carries
**105 of 120** expert matrices in IQ1_S, 12 in IQ1_M and 3 in IQ2_XXS; the 346.4 GB one **65** in
IQ3_XXS, 14 in IQ2_S, 8 in IQ3_S and 33 in MXFP4. All on a list, so both load; and the smaller one's
n-gram tables live in a separate shard in IQ4_NL, which is on the n-gram list too.

## Why it fits the hardware and the model

- **No conversion step exists.** Without fp8 and with low-bit kernels that dequantise inside the
  GEMV, the engine reads the quantised bytes directly - which is exactly why it can serve a 748B model
  from a mixed budget of VRAM, RAM and NVMe, and exactly why an unknown type cannot be absorbed
  somewhere in the middle of a load.
- **The tiers are set by the publisher's menu, not by us.** The accepted list is the intersection of
  what kernels exist and what publishers emit; where the two do not meet (Q4_0, NVFP4), the practical
  fix is a requantisation pass, not a new kernel.
- **Role-aware precision is the whole point of a 748B pack.** Experts carry ~96% of the bytes and may
  be at 1-4 bit; the dense half is cheap to keep at 5-8 bit; the n-gram table must stay precise
  because it is an embedding lookup, not a matrix. A single global "is this 4 bit" check would accept
  packs the engine cannot run and refuse packs it runs well.
- **The check is cheap and it is upstream of everything.** A header read costs seconds; a download
  costs hours and a load failure costs the whole session's plan.

## Results

| project | variant | conditions | result |
|---|---|---|---|
| maya | static read of the reader's gate | 748B-parameter MoE, engine sources, no GPU | 16 accepted expert types, 15 dense (MXFP4 excluded), 5 n-gram, 5 embedding; Q4_0, Q4_1, Q5_0, Q5_1, Q8_1, Q8_K, TQ1_0, TQ2_0, Q1_0, Q2_0 and NVFP4 accepted nowhere; mixed types per layer and gate/up mismatches refused; not measured - loadability, no timing |
| maya | two published mixed quants, header only, no weights downloaded | 40 blocks, 384 experts, 6 per token, 129,280 vocabulary | 224.6 GB in 5 shards: 105 of 120 expert matrices IQ1_S, 12 IQ1_M, 3 IQ2_XXS; 346.4 GB in 7 shards: 65 IQ3_XXS, 14 IQ2_S, 8 IQ3_S, 33 MXFP4; every matrix on a list, so both pass; no GPU run |
| maya | size arithmetic for the same model | 3x32 GB VRAM + 8x32 GB RAM = 352 GB budget, n-gram tables on NVMe | vendor file sizes - 3-bit tier backbone 282.3 GB, 4-bit tier 297.9 GB plus 202.8 GB of n-gram tables on NVMe, 8-bit tier 305.6 GB: all inside the budget, so fit is not the deciding test |
| maya | a 4-bit pack outside the lists | NVFP4 experts (type 40) or Q4_0 dense matrices (type 2) | packer stops with "ggml type <id>, which the engine does not read"; the ways in are a requantisation pass to MXFP4 or an IQ type, or kernels for those layouts - neither measured here |

## Tradeoffs and pitfalls

- **"It fits" is not "it loads".** Every tier of this model fits the 352 GB budget; the gate is what
  separates them. Size arithmetic is the easy half of the question.
- **A type id is not an identity across forks.** Two layouts share id 43, and only the byte span
  tells them apart; a check that trusts the id will mis-read one of them.
- **4 bit is not one format.** Q4_0 (one fp16 scale per 32 values), MXFP4 (one E8M0 scale per 32) and
  NVFP4 (four blocks, E4M3 scales) are three code paths. Accepting one says nothing about the other
  two.
- **The role matters as much as the type.** The same MXFP4 is fine for the experts and refused for
  the dense matrices; a gate that is applied to the file as a whole would be wrong in both
  directions.
- **Ship the role name with the failure.** The useful error names role, tensor and type; a launch
  count from the GPU says nothing about which tensor was not in a list.
- **Requantisation is the transfer cost, and it is not free.** Moving a pack from NVFP4 to MXFP4 is a
  pass over the experts (about 96% of the bytes) on a machine with that decoder; it is cheaper than a
  new kernel only if the pack is otherwise good.
- **Not every published layout is worth a kernel.** Where a layout is common in one vendor's
  ecosystem and nothing else (NVFP4 here), reading it from the header and requantising is the
  cheaper decision than implementing it for a card without native support for its scale format.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [mw00/project-maya](<https://github.com/mw00/project-maya>)
- [ggml-org/llama.cpp](<https://github.com/ggml-org/llama.cpp>)
- [unsloth/DeepSeek-V4.1-Flash-1017-GGUF](<https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF>)

## Related techniques

- [Mixed per-tensor GGUF recipes (another publisher's low-bit experts + own high-precision dense)](<../quant-calibration/hybrid-gguf-mixed-tensor-recipes.md>)
- [MTP/vision sidecar GGUF and lossless FP4 e2m1+E8M0 to MXFP4 byte repack](<../serving-system/sidecar-gguf-and-fp4-to-mxfp4-repack.md>)
- [GGUF as an mmap container for custom tensor types, with tokenizer and assets embedded in one file](<../serving-system/gguf-container-custom-types-single-file.md>)
- [Quantizing the n-gram embedding (Engram / PLE) table to IQ4_NL, Q6_K or Q8_0](<../model-specific/ngram-embedding-table-quantization.md>)
- [ggml IQ1_S/IQ2 lattice codebook expert formats and decode kernels](<./ggml-iq-codebook-expert-kernels.md>)
- [Hotness split: native MXFP4 for hot experts, requantized codebook for cold](<./hotness-split-native-mxfp4-cold-requant.md>)
- [Dead-end map of measured and killed levers](<../methodology/dead-end-map-of-killed-levers.md>)

<!-- END GENERATED REFERENCES -->
