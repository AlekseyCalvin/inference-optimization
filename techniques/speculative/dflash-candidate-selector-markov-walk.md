---
id: dflash-candidate-selector-markov-walk
name: DFlash2 candidate-selector Markov walk over top-16 candidates
category: speculative
secondary_categories:
  - sampling
summary: Rescore each draft slot's top-16 candidates left to right with predecessor/successor
  codebooks over a projected drafter hidden state, so a parallel block draft becomes conditioned on
  the token chosen at the previous slot; acceptance rises from 87.6% to 92.1% on q4x's synthetic
  bench.
hardware:
  - RTX 3090 (sm_86) x2 (q4x)
  - 8x H200 SXM (sm_90a) (Muse serving, SGLang)
hardware_features:
  - CUDA graphs
  - warp-per-candidate dot products
  - on-GPU INT4-g128 weight quantization at load
model_features:
  - DFlash2 candidate_selector weights (hidden_projection, predecessor_codebook, successor_codebook)
  - 8-token draft block
  - large vocab (202, 048 tokens on Muse Spark; shared embedding and lm_head)
models:
  - Qwen4-35B-A3B + RadixArk/Qwen4-35B-A3B-Dflash2
  - Muse Spark Open 816B-A42B NVFP4 + Muse-Spark-Open-DFlash2
  - Muse-Glimmer-1.5-30B
bottleneck: quality
related:
  - dflash-block-diffusion-drafter
  - fused-sharded-draft-head-topk
  - in-graph-verify-truncation-moe-masking
  - cuda-graph-draft-loop
  - truncated-draft-vocabulary-head
  - token-tree-verification
  - zero-entropy-speculation-tree-verify
projects:
  - project: q4x
    status: default
    date: 2026-12-05
    result: synthetic acceptance 87.6% -> 92.1% (7.39/8); M=8 step 15.34 -> 14.41 ms with graph; live
      code_rust T=0 179.6 -> 208-232 tok/s (+16% to +29%), prose T=1 159 -> 178-190 tok/s (+12% to
      +20%); +68 MiB VRAM
  - project: mgx
    status: default
    date: 2026-12-19
    result: "2x NVIDIA GeForce RTX 3090 (Muse-Glimmer-1.5-30B block-16 DFlash-2): lossless BF16 CandidateSelector computes the full 15x16x16 bilinear transition lattice on GPU with in-graph async D2H (~16 KB) to pinned host memory (<3 us CPU walk), feeding both linear walk (5.33 tok/step, 177.4 tok/s) and 16-node ZE/MZE trees (6.00-6.98 tok/step, 198.8-230.0 tok/s)"
  - project: muse-serving
    status: default
    date: unknown
    result: not separately measured; whole drafter graph 0.95 ms of a 16.5 ms cycle at 1 user
lineage:
  origin: "The candidate selector is part of the DFlash2 release (z-lab / Inco; RadixArk drafters ship
    the weights); llama.cpp PR #27342 by Jian Chen added selector_top_k; sfumato-ai's seppia already
    used it"
  credit:
    - RadixArk
    - z-lab / Inco (DFlash2)
    - "Jian Chen (llama.cpp PR #27342)"
    - sfumato-ai (seppia)
    - SGLang
  confidence: high
  source_urls:
    - https://github.com/ggml-org/llama.cpp/pull/27342
    - https://github.com/sfumato-ai/seppia
    - https://github.com/z-lab/dflash/issues
    - https://huggingface.co/RadixArk/Muse-Spark-Open-DFlash2
    - https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2
    - https://inco.ai/blog/dflash2/
    - https://lmsys.org/blog/2026-06-15-next-generation-speculative-decoding-dflash-v2/
---

## What it does

A block drafter predicts all slots of its block in one pass, so each slot's distribution is computed without
knowing which token was chosen at the slot before it. Taking the independent argmax at every slot can produce an
incoherent sequence (two plausible continuations spliced together), and one bad slot ends acceptance for the rest
of the block. DFlash2's candidate selector fixes this cheaply: keep the top-16 candidates per slot, then walk the
slots left to right and rescore each slot's candidates with a learned bilinear term between the previously chosen
token and the candidate. It is a first-order Markov correction on top of a parallel draft.

## How it works

Weights (`dflash2.candidate_selector.*` in the drafter checkpoint): a `hidden_projection` from drafter hidden size
to a small rank, and two codebooks over the full vocabulary, `predecessor_codebook` and `successor_codebook`, each
`[vocab, rank]`.

Per draft step:

1. The drafter's head produces logits per slot; a top-k merge keeps the top 16 `(token, logit)` pairs per slot
   (`df2_topk_merge`; logits soft-capped and draft-vocab ids remapped to global ids).
2. Project each slot's drafter hidden state to the selector rank: `h_sel[slot]`.
3. Walk `slot = 0..7`, starting from `pred_tok = anchor_token` (the last accepted target token):

```
for slot in 0..slots:
    ph = pred_cb[pred_tok] * h_sel[slot]            # elementwise, rank-wide
    for c in top16[slot]:
        score[c] = unary_logit[slot, c] + dot(ph, succ_cb[cand_id[slot, c]])
    chosen = argmax(score)                           # ties -> lower index
    out[slot] = chosen; pred_tok = chosen
```

q4x's `df2_selector_walk_i4` runs this as one block of 512 threads: all threads dequantize the predecessor row
times `h_sel` into shared memory, then one warp per candidate (16 warps for top-16) computes the dot product with its
successor row, and warp 0 reduces to the argmax. The same kernel can compute a softmax over the 16 scores, keep a
running product of the chosen probabilities and write a verify length (the VL1 cutoff,
[in-graph-verify-truncation-moe-masking](<./in-graph-verify-truncation-moe-masking.md>)). It reads the anchor from the device parameter block, so it sits inside
the drafter CUDA graph.

**Weight storage in q4x.** The codebooks are vocabulary-sized, so q4x quantizes the selector weights on the GPU at
load (`df2_quantize_int4_g128`) to INT4 with groups of 128 (packed u32 words plus f16 scales per group), in
32K-row chunks with a 16 MiB transient buffer. Resident cost is 63.5 MiB (about +68 MiB VRAM in total). They load
from the q4x amalgam file or from a sibling DFlash2 safetensors.

**Sharded version in SGLang (Muse serving, 8x H200, TP8).** The 202,048-token vocabulary is sharded: each rank
computes logits for its 25,256-row `lm_head` shard (`[bs*7, 8192] x [25256, 8192]`), takes a FlashInfer radix top-16,
and two all-gathers of `[N, 128]` (values and ids) give a global top-16. `hidden_projection` 8192 -> 256 and gathers
from the `[202048, 256]` codebooks produce edge scores `[bs, 7, 16, 16]` (every candidate pair between adjacent
slots), and a Triton kernel walks the path. Gathering only the top-16 avoids ever all-gathering full-vocabulary
logits.

Around the selector, the stock SGLang drafter (5 layers, BF16 linears, per rank 8 query heads and 1 KV head under
TP8, embedding and `lm_head` shared with the target) runs one forward of 8 tokens per request (bonus token + 7
masks) in `TARGET_VERIFY` mode, non-causal inside the block, CUDA-graphed. After an accept, KV injection runs `fc`
over `[T, 40960]` (the concatenated taps of target layers [1, 16, 30, 44, 59]), `hidden_norm`, one stacked K/V GEMM
for all 5 drafter layers, fused norm/RoPE, then five `set_kv_buffer_prefix_valid` writes.

## Why it fits the hardware and the model

The selector costs 16 short dot products per slot and one vocabulary-row gather per candidate, which is tiny next to
the drafter's layers, and it runs on the drafter's existing top-16 output. It pays because acceptance in a block
drafter is a chain: raising the per-slot hit rate a few points raises the expected accepted length by much more
when the block is 8 long. It only exists for drafters trained with it (DFlash2); a DFlash v1 drafter has no
selector weights.

## Results

q4x, 2x RTX 3090, Qwen4-35B-A3B, commit [revision omitted] (2026-12-05):

| Measurement | Without selector | With selector |
|---|---|---|
| synthetic bench acceptance | 87.6% | 92.1% (7.39 of 8) |
| M=8 step time (graphed) | 15.34 ms | 14.41 ms (selector shipped with graph capture) |
| live code_rust, T=0 | 179.6 tok/s | 208-232 tok/s (+16% to +29%) |
| live prose, T=1 | 159 tok/s | 178-190 tok/s (+12% to +20%) |

The comparison engine, seppia, reached about 5.5-6.2 accepted tokens per step with the selector when q4x was at
about 3.8 without it.

Muse serving did not measure the selector separately; the whole drafter graph, selector included, was 0.95 ms of a
16.5 ms cycle at one user.

## Tradeoffs and pitfalls

- +68 MiB VRAM on q4x for INT4 codebooks; full-precision codebooks would be 4-8x that.
- The walk is sequential across slots, so it is a single-block kernel; keep it small (it is latency, not
  throughput).
- Remap draft-vocabulary ids to global ids before indexing the codebooks, which are over the full vocabulary.
- Keep an opt-out (`Q4X_DFLASH2_NO_SELECTOR=1`) to A/B acceptance.
- Under TP, gather top-k pairs, not logits; the SGLang path needs two all-gathers of `[N, 128]` per draft step.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [spec : add DFlash2 support (local convolution + candidate selector)](<https://github.com/ggml-org/llama.cpp/pull/27342>)
- [sfumato-ai/seppia](<https://github.com/sfumato-ai/seppia>)
- [z-lab/dflash](<https://github.com/z-lab/dflash/issues>)
- [RadixArk/Muse-Spark-Open-DFlash2](<https://huggingface.co/RadixArk/Muse-Spark-Open-DFlash2>)
- [RadixArk/Qwen4-35B-A3B-Dflash2](<https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2>)
- [DFlash 2: Keep drafting parallel](<https://inco.ai/blog/dflash2/>)
- [The next generation of speculative decoding: DFlash and Spec V2](<https://lmsys.org/blog/2026-06-15-next-generation-speculative-decoding-dflash-v2/>)

## Related techniques

- [DFlash/DFlash2 block-diffusion drafter](<./dflash-block-diffusion-drafter.md>)
- [Fused and vocab-sharded draft-head argmax/top-k reduction](<./fused-sharded-draft-head-topk.md>)
- [Adaptive verify truncation inside a fixed-width CUDA graph via MoE routing masking](<./in-graph-verify-truncation-moe-masking.md>)
- [CUDA-graph the draft model / MTP draft loop](<./cuda-graph-draft-loop.md>)
- [Calibrated truncated draft vocabulary head](<./truncated-draft-vocabulary-head.md>)
- [Token-tree verification over drafter top-k (DDTree)](<./token-tree-verification.md>)
- [Zero Entropy Speculation (ZE exact & MZE monotone) 16-node tree over DFlash-2 lattice](<./zero-entropy-speculation-tree-verify.md>)

<!-- END GENERATED REFERENCES -->
