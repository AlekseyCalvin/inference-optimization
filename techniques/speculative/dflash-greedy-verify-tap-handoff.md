---
id: dflash-greedy-verify-tap-handoff
name: Device-side greedy verification and staged target-tap handoff for DFlash2
category: speculative
secondary_categories:
  - launch-fusion
  - serving-system
summary: In a DFlash2 speculative loop, compute greedy verify argmax on device and copy back only
  token picks, stage the target's tapped hidden features directly into the drafter's bounded
  injection buffer, and inject only the committed prefix (pending root plus accepted proposals).
  On W7900 Muse Glimmer 1.5 the verify/injection staging chain raised median throughput from
  74.94 to 76.30 transitions/s with matching greedy IDs and tap bytes.
hardware:
  - Radeon Pro W7900 (gfx1100, 48 GB)
hardware_features:
  - HIP graph verify with device-side argmax
  - device-to-device tap concatenation
  - bounded drafter injection buffer
  - small D2H token-pick readback
model_features:
  - DFlash2 five-layer drafter tapping selected target layers
  - greedy verification of 1-16 rows
  - target-tap KV injection into a sliding-window draft cache
  - pending-root correction and bonus token handling
  - request-local prompt lookup fallback
models:
  - Muse Glimmer 1.5 30B (UD-Q4_K_XL) + DFlash2 assistant
bottleneck: latency/launch
related:
  - reusable-target-verify-graph-device-accept-commit
  - on-device-single-graph-spec-accept
  - overlapped-side-stream-dflash-context-commit
  - dflash-block-diffusion-drafter
  - greedy-accept-sync-elimination
  - prompt-lookup-ngram-drafting
  - compacted-sliding-window-draft-kv-logical-start
projects:
  - project: hipengine
    status: default
    date: 2026-12-20
    result: "W7900 gfx1100 Muse Glimmer 1.5 UD-Q4_K_XL + DFlash2, five prompts x 96 greedy tokens, three alternating runs: verify/injection staging chain median 74.94 -> 75.72 -> 76.20 -> 76.30 transitions/s; greedy IDs and tap bytes matched; live DFlash2 and replay tests passed (13 passed, one gfx1151 skip)"
lineage:
  origin: Built in hipEngine's Muse Glimmer 1.5 DFlash2 provider to keep verification results and target tap handoff on device. The target verify graph computes greedy argmax in place, concatenates tap layers into the drafter's bounded injection buffer, and injects only the committed prefix; only verified proposals and the pending root are copied into bounded draft storage.
  credit:
    - shisa-ai/hipEngine contributors
  confidence: high
  source_urls:
    - https://github.com/shisa-ai/hipEngine
    - https://github.com/shisa-ai/hipEngine/blob/main/hipengine/runtime/muse_glimmer.py
    - https://github.com/shisa-ai/hipEngine/blob/main/hipengine/generation/muse_glimmer_dflash.py
    - https://github.com/shisa-ai/hipEngine/blob/main/hipengine/runtime/muse_glimmer_dflash.py
    - https://github.com/shisa-ai/hipEngine/blob/main/tests/test_live_muse_glimmer_dflash2.py
    - https://github.com/shisa-ai/hipEngine/blob/main/benchmarks/EXPERIMENTS.md
---

## What it does

A DFlash2 verify step returns two things: target logits for the verified rows, and tapped hidden
features from several target layers that the drafter consumes as context. Copying the full
`[rows, vocab]` logits tensor back to the host just to take a greedy argmax, transposing and copying
the taps, then injecting all verified rows into the drafter wastes host bandwidth and can inject
rejected rows. The same loop also has to reserve room for the correction or bonus token that follows
verification and handle a pending root from the previous cycle.

This technique keeps the greedy decision and the tap handoff on device: the verify graph computes
argmax into a device buffer and copies back only token picks, the taps are concatenated directly
into the drafter's bounded injection buffer, and the drafter injects only the contiguous committed
prefix (`root_rows + accepted`). Prompt lookup is checked before drafting, with a complete-proposal
requirement and fallback to DFlash.

## How it works

- **Greedy argmax on device.** In the graph path, after the LM head writes FP32 logits,
  `argmax_f32_rows_i32` computes one pick per row into a device result buffer; the host copies back
  only the `rows` int32 picks instead of the full logits matrix. The eager path takes the same picks
  with `np.argmax`. The verifier exposes `verify_greedy_with_taps` for this path and keeps the
  logits-returning `verify_with_taps` for callers that need distributions.
- **Staged target-tap handoff.** For 1-5 tap layers, the verify graph runs `dspine_concat_taps` to
  write the tapped hidden features directly into the drafter's bounded injection scratch
  (`tap_destination`). The drafter then calls `inject_staged(kept, length)`, which projects from that
  device buffer without a host tap copy or transpose. If no tap destination is supplied, the older
  host-tap path still returns a host array.
- **Inject only the committed prefix.** The pending root from the previous cycle plus accepted draft
  rows form a contiguous prefix; the next root is not part of it and rejected rows are not either.
  The provider sets `kept = root_rows + accepted` and injects exactly that prefix. Rejected rows can
  still sit in the target's verify KV until `truncate`, but they never enter the drafter's context.
- **Reserve room for correction and bonus.** The loop reserves one slot for the correction or bonus
  token: `room = max_context - length - root_rows`, and drafts
  `n_draft = min(depth_controller.begin_cycle(), room - 1)`. If `room == 1`, it verifies the pending
  root alone, injects its tap, appends the pick and stops instead of drafting a block that cannot be
  verified.
- **Lookup before DFlash.** Once the generated answer reaches the lookup minimum, the provider asks
  the request-local lookup for a proposal from committed tokens only. It accepts the lookup draft
  only when a complete proposal is returned; otherwise it runs the DFlash block draft. Lookup
  accepted counts are tracked separately in the cycle counters.
- **Verified-only draft storage.** Only the pending root and verified proposals are copied into the
  bounded draft KV; the target's rejected verify rows are never injected into the drafter. The draft
  KV itself uses the compacted sliding-window layout with absolute positions.

## Why it fits the hardware and the model

On W7900 at batch 1, the target verify pass is the dominant GPU work and the host-side glue between
verify, acceptance, and the next draft is visible because the DFlash2 drafter is small. The full
logits readback is one of the largest remaining D2H transfers per cycle, while greedy decoding needs
only one int32 per row. Similarly, the tapped features are already on device and the drafter's
projection reads them on device; staging them directly avoids a D2H/D2H transpose plus H2D upload.

The pending-root and room-reservation rules make the staging safe at the context boundary: the root
from the previous cycle is verified as row 0, and a full draft is never launched if it would leave no
slot for the correction or bonus. Injecting only the committed prefix preserves the drafter's
absolute position contract and keeps the bounded draft KV consistent with the target's accepted
history.

## Results

W7900 (`gfx1100`), Muse Glimmer 1.5 UD-Q4_K_XL with DFlash2 assistant, five prompts x 96 greedy
tokens, three alternating runs per arm:

| Stage in the measured verify/injection chain | Median transitions/s |
|---|---:|
| 1 | 74.94 |
| 2 | 75.72 |
| 3 | 76.20 |
| 4 | 76.30 |

Greedy token IDs and tap bytes matched the logits path. Adding the incremental committed-token
lookup on the same diagnostic raised the median from 76.30 to 78.81 transitions/s; lookup was used
on sequence and tool prompts only, and all 100 runs including warmups and intermediates matched
greedy. The live DFlash2 and replay tests passed (13 passed, one `gfx1151` skip).

## Tradeoffs and pitfalls

- **Greedy-only readback.** Copying only argmax picks is valid for greedy verification; sampled
  verification needs the logits or sampled probabilities and must keep the full readback path.
- **Tap staging needs a bounded destination.** Direct tap concatenation is used for 1-5 tap layers;
  other configurations fall back to host taps. Keep the destination sized for the maximum verify
  rows and tap count.
- **Do not inject uncommitted rows.** The drafter must see only the pending root plus accepted
  drafts; injecting all verify rows lets rejected proposals leak into the next draft. Truncate the
  target session to the accepted length before the next cycle.
- **Reserve the correction/bonus slot.** A draft that fills the remaining context leaves no room to
  verify its bonus or correction; handle `room == 1` explicitly and stop cleanly.
- **Unreturned accepted rows still need truncation.** A verify block can accept past EOS or
  `max_tokens`; before prefix reuse or snapshots, truncate to prompt plus generated tokens (see
  [compacted-sliding-window-draft-kv-logical-start](<../kv-cache/compacted-sliding-window-draft-kv-logical-start.md>)).
- **Lookup is opportunistic.** Require a complete lookup proposal before replacing the DFlash draft,
  and keep the lookup request-local; a partial or cross-request proposal can displace a good draft.
- **Measurement scope.** Results are W7900 with Muse Glimmer 1.5; the `gfx1151` live test was
  skipped in this run.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine>), [Citation 2](<https://github.com/shisa-ai/hipEngine/blob/main/hipengine/runtime/muse_glimmer.py>), [Citation 3](<https://github.com/shisa-ai/hipEngine/blob/main/hipengine/generation/muse_glimmer_dflash.py>), [Citation 4](<https://github.com/shisa-ai/hipEngine/blob/main/hipengine/runtime/muse_glimmer_dflash.py>), [Citation 5](<https://github.com/shisa-ai/hipEngine/blob/main/tests/test_live_muse_glimmer_dflash2.py>), [Citation 6](<https://github.com/shisa-ai/hipEngine/blob/main/benchmarks/EXPERIMENTS.md>)

## Related techniques

- [Reusable target-verification graph with device-side accept and selected-state commit](<./reusable-target-verify-graph-device-accept-commit.md>)
- [Single-CUDA-graph full speculative step with on-device lossless rejection sampling and KV injection](<./on-device-single-graph-spec-accept.md>)
- [Overlapped side-stream DFlash-2 context commit inside the M=16 verify CUDA graph](<./overlapped-side-stream-dflash-context-commit.md>)
- [DFlash/DFlash2 block-diffusion drafter](<./dflash-block-diffusion-drafter.md>)
- [Remove per-step host sync and broadcast of greedy accept results](<./greedy-accept-sync-elimination.md>)
- [Prompt-lookup (n-gram) speculative drafting](<./prompt-lookup-ngram-drafting.md>)
- [Bounded sliding-window draft KV compacted in place with a logical absolute start](<../kv-cache/compacted-sliding-window-draft-kv-logical-start.md>)

<!-- END GENERATED REFERENCES -->
