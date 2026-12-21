---
id: burst-edit-predicted-outputs
name: "BurstEdit: predicted-output burst drafting for edits"
category: speculative
secondary_categories:
  - serving-system
summary: For edit workloads, draft long bursts copied from OpenAI prediction buffers and a 3-gram
  history index, keep a warm forward cursor across edit hunks, size bursts with an
  additive-increase/multiplicative-decrease rule, and verify up to 128 tokens per step.
hardware:
  - 2x RTX 3090 (sm_86), GPU0 PCIe 4.0 x16 + GPU1 PCIe 3.0 x4 via PCH, no NVLink/P2P
  - Apple M5 Ultra
hardware_features:
  - CUDA graphs (M=8 probe graph)
  - wide eager batched verify (prefill-style GEMM up to M=128)
model_features:
  - Gated DeltaNet replay verify (ReplaySSM zero-refeed rollback)
  - MTP head
  - MoE (verify cost grows with expert union)
models:
  - Qwen4-35B-A3B
  - Qwen3.8-27B
  - Twin-Turbo-709 (Qwen3.8-27B fine-tune)
  - Mistral-5-Nano-95B-A7B
  - Mistral-5-Flash-422B-A24B
bottleneck: memory bandwidth
related:
  - prompt-lookup-ngram-drafting
  - suffix-automaton-shadow-view-drafting
  - hybrid-lookup-plus-model-drafter
  - replay-ssm-verify-rollback
  - cuda-graphs-per-verify-width
  - vectorized-long-block-accept-kernel
  - verify-rows-in-weight-bound-regime
projects:
  - project: q4x
    status: opt-in
    date: 2026-12-07
    result: 4-edit average 784.2 -> 868.4 tok/s (+10.7%), JSON rewrite 857.0 -> 1,024.6 tok/s;
      greenfield control -2.6%; bit-exact at T=0; 2x3090
  - project: m5x
    status: default
    date: 2026-12-17
    result: "Apple M5 Ultra (80-core GPU, 512 GiB unified memory, Metal 4.1 NAX M<=128 verify + ReplaySSM + Coupled Gumbel-Max stochastic T=1.0, skipping redundant MTP pre-draft when burst cursor is hot, upgraded with Basalt-mined dual-order 3-gram + 8-gram flat index and online hist_rate[b]>=0.45 medium-burst gate): Nano-95B --turbo 1,600-tok multi-hunk Rust edit 547.8 -> 857.4 tok/s T=0 (+56.5%, 1395/1458 burst accept), 826.3 tok/s T=1.0 min_p=0.005 (1421/1423 = 99.9% accept), JSON write_file 460.5 -> 675.4 tok/s (1315/1315 = 100% accept), live Pi Buckyball peak 1,989.8 tok/s, coding 188.5 -> 200.8 tok/s; Flash-422B --turbo multi-hunk edit 222.0 -> 352.7 tok/s T=0 (+58.9%) / 371.4 tok/s T=1.0 (+67.3%), JSON write_file 330.3 tok/s (1387/1387 = 100%), live HTTP with OpenAI prediction buffer 446.6 tok/s (1548/1548 = 100%), live Pi Buckyball peak 827.7 tok/s (Turn 2 wall 216.6 -> 116.8 s, 1.86x faster)"
  - project: q38x
    status: default
    date: 2026-12-07
    result: unmeasured (port of the q4x pattern to the dense 27B engine)
lineage:
  origin: Burst Speculative Editing in DankAttn v2026.12.06 (engine/core/burst_edit.h) by
    @sorrydudelmao (Dankpaws); request shape from the OpenAI Predicted Outputs API; underlying copy
    drafting is prompt lookup decoding (Apoorv Saxena)
  credit:
    - "@sorrydudelmao (Dankpaws/DankAttn)"
    - "@bebuu_ai (M5 Ultra benchmark tweet)"
    - OpenAI (Predicted Outputs)
    - Apoorv Saxena (prompt-lookup-decoding)
    - Strata (long lookup windows, --lookup-max-t)
  confidence: high
  source_urls:
    - https://github.com/Dankpaws/DankAttn/releases/tag/v2026.12.06
    - https://github.com/apoorvumang/prompt-lookup-decoding
    - https://github.com/jesdga95/basalt
    - https://github.com/lxe/m5x
    - https://platform.openai.com/docs/guides/predicted-outputs
    - https://raw.githubusercontent.com/Dankpaws/DankAttn/v2026.12.06/engine/core/burst_edit.h
    - https://x.com/bebuu_ai/status/2129861915031797823
    - https://x.com/sorrydudelmao/status/2129722522132467960
    - https://x.com/sorrydudelmao/status/2129723186749030823
---

## What it does

Code and document edits re-emit mostly unchanged text: an agent asked to change three functions in a 400-line file
writes the other 390 lines back verbatim. BurstEdit drafts those unchanged spans in long bursts (63 to 127 tokens)
copied from a source the output is expected to follow, and verifies the whole burst in one wide target pass. The
sources are the OpenAI Predicted Outputs `prediction` field (the client sends the old file), the conversation
history, and derived "shadow" views of both (JSON-escaped and diff forms). On the 2x3090 q4x rig it raised the
average of four edit benchmarks from 784.2 to 868.4 tok/s, while a greenfield (nothing to copy) control lost 2.6%.

The idea differs from plain prompt lookup in three ways: bursts are much longer than the usual 5-16 token lookup
window, the source position is remembered across edit hunks (so the drafter re-locks onto the next unchanged line
right after the model writes a changed one), and the burst length adapts to recent success.

## How it works

**Index.** `FlatNgramIndex` is a zero-allocation intrusive hash table of 3-grams (`BURST_N = 3`) with 512K buckets
(`head`/`prev` chains over a `tok` array, newest first, FNV-style hash). q4x keeps three of them: `pred_idx` over
the prediction buffer (plus a JSON-escaped mirror of it, because a tool call may emit the file inside a JSON
string), `hist_idx` over live history, and `shadow_idx` over lazily built JSON/diff shadow views. A sentinel token
marks buffer boundaries so no 3-gram spans two sources.

**Dual-order 3-gram + 8-gram index & online `hist_rate` bucket gate (`m5x` / Basalt upgrade):** In 16K–64K contexts,
high-frequency boilerplate trigrams (`\n    `, `return `) can fill a fixed-depth 3-gram hash chain and evict older
unique file anchors before the cursor reaches them. Adding a parallel `BURST_LONG_N = 8` hash index (`head8`/`prev8`,
mined from `jesdga95/basalt` `suffix_drafter.hpp`) guarantees unique long-span matches survive boilerplate trigram
eviction. Pairing it with an online empirical `hist_rate[b] >= 0.45` bucket gate (from `draft_policy.hpp`) on
medium-length (`10..15`-token) history/shadow bursts prevents wasted `0/63` false bursts during `[THINK]` prose
while preserving instant triggering for confirmed runs and `>= 16`-token matches.

**Warm forward cursor.** After a burst, the controller stores where in its source buffer the accepted text ended
(`cursor_pos`, `cursor_age`). On the next lookup, candidates inside `[cursor, cursor + fwd_win]` with
`fwd_win = 512` get a +16 bonus on their effective match length, so a 3-4 token match on the next unchanged line
wins over a longer match on distant duplicate boilerplate (closing braces, `return Ok(())`). The cursor expires
after `max_cursor_age = 512` tokens without a hit.

**When to fire a burst** (`plan_burst`). A prediction-buffer match fires when it is at least 10 tokens long, or at
least 4 tokens after the cheap probe path has confirmed lock-on (`good >= pred_smin`). History and shadow matches
also require a prompt of at least 128 tokens. Short unverified matches (4-9 tokens) are first probed on the
existing 10 ms M=8 CUDA graph, where `extend_neural_draft` blends MTP drafts with lookup tokens, so a false
positive inside an edit hunk never pays for a wide eager pass. A numeric-progression drafter (tables, numbered
lists) is a fallback source.

**AIMD burst sizing.** DankAttn's original schedule was 32 -> 64 -> 96 -> 128 -> 256 with cooldowns. q4x re-tuned
it for its hardware: start at 63 drafts (M=64), and after two consecutive fully accepted bursts jump straight to
127 drafts (M=128). A partial accept of at least 12 tokens means an edit-hunk boundary: keep the cursor at the
boundary and reset to 63. A bad burst resets to 63 and sets a cooldown of 1-2 steps so the normal MTP/DFlash2 M=8
path handles the novel code.

**Verify.** A burst runs through the prefill-style path: an eager M<=128 GEMM over all layers, Gated DeltaNet
layers in ReplaySSM mode (state untouched, per-token records kept, then only the accepted prefix replayed), and
`lm_head` + argmax chunked in tiles of 16 rows for M>16. `gdn_recurrent_f16_replay_verify` shared memory and the
replay snapshots are sized for 128 rows only when `--burst-edit` is on (+264 MiB on GPU0). Greedy verify keeps the
output bit-exact at T=0.

q38x (dense Qwen3.8-27B) carries a simpler version: `prediction_match_draft` scans the prediction buffer for the
longest n-gram (n = 8 down to 3) ending at the last token and returns up to `max_draft` continuation tokens, verified
up to M=128; `prompt_lookup_draft` does the same backward over history. With MTP active, q38x only lets lookup take
over on a match of 6 tokens or more.

## Why it fits the hardware and the model

On a weight-bandwidth-bound MoE decode, a verify pass costs roughly the bytes of the experts it touches. q4x found
that M=32 costs nearly the same MoE bandwidth as M=64 on the 2x3090 (the expert union saturates early for
Qwen4-35B-A3B), so small bursts buy little and the minimum burst is 63. The second enabler is rollback cost:
ReplaySSM rollback of the Gated DeltaNet state is O(1) with zero re-feed, so a rejected tail of a 127-token burst
costs only the wasted verify rows. On an engine whose recurrent-state rollback needs a snapshot restore and re-feed,
or whose verify cost rises steeply with M, the right minimum burst is smaller.

It pays only when the output really copies a source. Greenfield generation has nothing to lock onto and pays the
small cost of probing.

## Results

q4x, 2x RTX 3090, Qwen4-35B-A3B, T=0, commit [revision omitted] (2026-12-07); numbers from the q4x session's
`compare_burst_edit.html` and the conversation summary:

| Workload | Before (tok/s) | With BurstEdit (tok/s) | Change |
|---|---|---|---|
| Rust, 6 edits | 745.0 | 830.1 | +11.4% |
| YAML edit (with prediction) | 777.5 | 828.8 | +6.6% |
| JSON rewrite | 857.0 | 1,024.6 | +19.6% |
| Markdown edit | 757.2 | 806.0 | +6.4% |
| Average of the 4 edit tasks | 784.2 | 868.4 | +10.7% |
| Greenfield control | | | -2.6% |

Rejected attempt: a straight port of DankAttn's 32-row first bursts regressed edit throughput by 7% to 16% on the
2x3090, because a 32-row verify costs nearly as much as a 64-row one there. The source DankAttn release reported
YAML editing going from 392 to 914 tok/s on an M5 Ultra (from the @bebuu_ai tweet); that hardware has a very
different verify cost curve.

q38x has the code path but no recorded measurement.

## Tradeoffs and pitfalls

- +264 MiB GPU0 VRAM for 128-row GDN replay buffers, allocated only when the flag is on.
- Greenfield generation loses about 2.6% to probing overhead, which is why it is opt-in per server or per request.
- Burst sizes must be tuned to the verify cost curve of the target hardware, not copied. The cost of M=32 vs M=64
  vs M=128 and the cost of rollback decide the schedule.
- Without the forward-cursor bonus the drafter jumps to the longest match anywhere, which in code is often a
  duplicate boilerplate line far away; the earlier q4x SuffixDrafter dropped its cursor on any mismatch and jumped
  straight from M=8 to M=64.
- Index the JSON-escaped form of the prediction too; tool-call outputs carry file contents inside JSON strings, so
  the raw tokens never match.
- Synthetic edit benchmarks with long verbatim copies inflate tok/s; report the greenfield control alongside.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Dankpaws/DankAttn](<https://github.com/dankpaws/dankattn>) — [Citation 1](<https://github.com/Dankpaws/DankAttn/releases/tag/v2026.12.06>), [Citation 2](<https://raw.githubusercontent.com/Dankpaws/DankAttn/v2026.12.06/engine/core/burst_edit.h>)
- [apoorvumang/prompt-lookup-decoding](<https://github.com/apoorvumang/prompt-lookup-decoding>)
- [jesdga95/basalt](<https://github.com/jesdga95/basalt>)
- [lxe/m5x](<https://github.com/lxe/m5x>)
- [Predicted Outputs | OpenAI API](<https://platform.openai.com/docs/guides/predicted-outputs>)
- [Post by @bebuu_ai](<https://x.com/bebuu_ai/status/2129861915031797823>)
- [Post by @sorrydudelmao](<https://x.com/sorrydudelmao/status/2129722522132467960>)
- [Post by @sorrydudelmao](<https://x.com/sorrydudelmao/status/2129723186749030823>)

## Related techniques

- [Prompt-lookup (n-gram) speculative drafting](<./prompt-lookup-ngram-drafting.md>)
- [Suffix-automaton drafting over JSON-escaped and diff shadow views](<./suffix-automaton-shadow-view-drafting.md>)
- [Combining context-lookup drafts with a model drafter](<./hybrid-lookup-plus-model-drafter.md>)
- [ReplaySSM: read-only recurrent state during verify, replay accepted tokens](<../linear-attention-ssm/replay-ssm-verify-rollback.md>)
- [CUDA graphs per speculative verify width (dual-GPU decode + verify)](<../launch-fusion/cuda-graphs-per-verify-width.md>)
- [Vectorized prefix-reduction accept/bonus kernel for wide verify blocks](<./vectorized-long-block-accept-kernel.md>)
- [Spend spare weight-bound step capacity on verify rows](<./verify-rows-in-weight-bound-regime.md>)

<!-- END GENERATED REFERENCES -->
