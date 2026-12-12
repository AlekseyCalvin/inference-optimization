---
id: kv-state-forking-parallel-lanes
name: Multi-hole infill and parallel lanes by forking KV and recurrent state (DankAttn /v1/infill,
  /v1/parallel)
category: serving-system
secondary_categories:
  - prefill-batching
  - speculative
summary: Prefill a shared file or prompt once on lane 0, fork its KV cache, Gated DeltaNet state and
  MTP state into K lanes, then decode K edit holes or K output regions in lockstep as one batch and
  stitch the results back, instead of rewriting a whole file or running K independent requests.
hardware:
  - Apple M5 Ultra (DankAttn, Metal)
  - Apple M3 Ultra (256 GB unified memory, Undertow, Metal)
  - any GPU in principle
hardware_features:
  - batched decode across lanes (one forward for K sequences)
model_features:
  - Gated DeltaNet fixed-size recurrent state (cheap to copy)
  - full-attention KV prefix shared by all lanes
  - MTP head for group speculation
models:
  - Qwen4-35B-A3B
bottleneck: latency/launch
related:
  - burst-edit-predicted-outputs
  - snapshot-recurrent-state-rollback
  - hybrid-prefix-cache-periodic-state-anchors
  - shared-prefix-dedup-in-prefill-cohort
  - merged-decode-left-padded-kv
  - native-mtp-chained-self-speculation
  - bitwise-exact-batched-rows-metal-moe-decode
  - macos-eviction-probing-memory-governor
projects:
  - project: other:dankattn
    status: default
    date: 2026-12-06
    result: unmeasured in our sources; read as a reference by the q4x agent, not ported
  - project: q4x
    status: planned
    date: unknown
    result: not built; q4x ported DankAttn's burst editing instead (see burst-edit-predicted-outputs)
  - project: other:undertow
    status: default
    date: 2026-12-12
    result: "Mac Studio M3 Ultra (Qwen4-35B-A3B turbo, 3.5K shared prefix, B=4): chunk-boundary
      prefix store cut TTFT 13.5 s -> 0.68-0.75 s (bitwise equal 4/4 vs cold); forking a 3,497-tok
      state (PLE + GDN + KV + MTP KV) into 3 slots took 3.5-6.5 ms each with 4/4 cold parity;
      anonymous-VM snapshots reclaimed 325 MiB on store clear and 265 MiB on slot release"
lineage:
  origin: DankAttn (Dankpaws), release v2026.12.06, announced on X by @sorrydudelmao (W), the DankAttn
    creator.
  credit:
    - Dankpaws (DankAttn)
    - "@sorrydudelmao"
    - Nikita Nosov (@nik1t7n, Undertow measurements)
  confidence: high
  source_urls:
    - https://github.com/Dankpaws/DankAttn/releases/tag/v2026.12.06
    - https://raw.githubusercontent.com/Dankpaws/DankAttn/v2026.12.06/server/parallel_2d.py
    - https://x.com/sorrydudelmao/status/2129722522132467960
    - https://x.com/sorrydudelmao/status/2129723186749030823
    - https://github.com/nik1t7n/undertow
    - https://github.com/nik1t7n/undertow/blob/main/docs/decisions.md
---

## What it does

A coding agent that wants three scattered edits in a 600-line file normally asks the model to rewrite the file, or
makes three separate requests that each re-read it. DankAttn's `/v1/infill` endpoint takes the file with marked holes
(`[[EDIT:id]]` or `[[MASK:id]]`) and optional per-hole instructions. It prefills the file once, copies the resulting
model state into one lane per hole, and decodes every hole at the same time as a batch. The filled regions stream back
over a two-dimensional SSE protocol and are stitched into the file. `/v1/parallel` uses the same machinery for K
independent outputs, for example several files of a project, either from explicit `regions` or from an
"Auto-Skeleton" step that first asks a single lane for a JSON contract and then forks K writers from it.

the project's projects have not built this. The q4x agent studied it in December 2026 while porting DankAttn's burst
speculative editing, and recorded it as a reference design.

## How it works

From the `parallel_2d.py` header and the v2026.12.06 release notes:

1. Parse holes with `\[\[(?:EDIT|MASK):([A-Za-z0-9_.\-]+)\]\]`, keeping first-occurrence order. Without explicit
   `holes`, each gets a default instruction ("Implement this region cleanly to fit the surrounding code.").
2. Prefill the shared prefix (the file plus instructions) once on lane 0.
3. `start_group` forks the state to lanes 1..K-1: the full-attention KV for the prefix, the Gated DeltaNet recurrent
   state, and the MTP head's state. Each lane then gets its own hole-specific continuation.
4. `forward_lanes` decodes all K lanes in lockstep as one batch. Group MTP speculation drafts and verifies across
   lanes together (`DANKATTN_GROUP_SPEC=0` turns it off).
5. Stream events `init`, `region_delta`, `region_done`, `done`. Strip code fences from each region's text, normalize
   indentation to the hole's context, and substitute it for the marker.

`/v1/models` advertises `capabilities.parallel_2d: true`, and the repo ships a CLI (`tools/dankattn_parallel.py`) and
a live terminal visualizer (`tools/watch_2d.py`).

## Why it fits the hardware and the model

Qwen4-35B-A3B is a hybrid model. Most layers are Gated DeltaNet, whose per-sequence state is a fixed-size matrix per
head, so forking a lane copies a constant amount of memory regardless of how long the file is. The full-attention
layers' KV grows with the prefix, but all lanes share the same prefix, so a paged KV design can reference it rather
than copy it. Decode at small batch is bound by weight reads, so K lanes in one forward cost little more than one
lane, especially for a 3B-active MoE where extra rows mostly hit the same experts. On a pure-attention model the
technique still works, but the fork is only cheap if KV pages can be shared copy-on-write.

## Results

No measurements in our sources for DankAttn itself. The q4x agent did not port it, and DankAttn's release notes quoted in the transcript
give no infill throughput figures. The neighbouring DankAttn feature that q4x did port, burst speculative editing,
is measured on its own page.

**Undertow (`POST /v1/parallel` and chunk-boundary Prefix Store, Mac Studio M3 Ultra, Qwen4-35B-A3B turbo).** Anchors snapshot full recurrent plus attention state (`PLE`, `GDN` conv and recurrent matrices, `KV`, `MTP KV`) strictly at 128-token prefill chunk boundaries keyed by `[0, b]` (including the priming token after `b` for MTP), so restoring an anchor executes the exact same chunk schedule as a cold prefill. On a 3.5K-token shared prefix (`B=4`), restoring a 3,328-token anchor cut TTFT from `13.5 s` to `0.68-0.75 s` with bitwise-identical logits (`4/4` via FNV hash), and forking a 3,497-token live state into 3 parallel slots took `3.5-6.5 ms` per lane (`4/4` cold parity). Backing slots and anchors with anonymous VM returned `265 MiB` when releasing 4 slots and `325 MiB` when clearing 5 prefix anchors (`336 MiB` nominal).

## Tradeoffs and pitfalls

- Holes are filled independently from the same prefix state, so one hole cannot see what another hole wrote. Edits
  that must agree with each other (a renamed function and its call sites) need a sequential pass or a shared
  contract, which is what Auto-Skeleton supplies for `/v1/parallel`.
- Stitching is text surgery: fence stripping and indentation normalization are heuristics and can mangle output that
  legitimately starts with a fence or uses mixed indentation.
- Forking recurrent state is only valid at a token boundary that every lane shares. Any speculative tokens on lane 0
  must be committed or rolled back before the fork.
- Group speculation couples lanes. A lane with low acceptance holds back the lockstep step unless verify widths are
  per lane.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Dankpaws/DankAttn](<https://github.com/dankpaws/dankattn>) — [Citation 1](<https://github.com/Dankpaws/DankAttn/releases/tag/v2026.12.06>), [Citation 2](<https://raw.githubusercontent.com/Dankpaws/DankAttn/v2026.12.06/server/parallel_2d.py>)
- [Post by @sorrydudelmao](<https://x.com/sorrydudelmao/status/2129722522132467960>)
- [Post by @sorrydudelmao](<https://x.com/sorrydudelmao/status/2129723186749030823>)
- [nik1t7n/undertow](<https://github.com/nik1t7n/undertow>) — [Citation 1](<https://github.com/nik1t7n/undertow>), [Citation 2](<https://github.com/nik1t7n/undertow/blob/main/docs/decisions.md>)

## Related techniques

- [BurstEdit: predicted-output burst drafting for edits](<../speculative/burst-edit-predicted-outputs.md>)
- [Snapshot-based recurrent/conv state rollback after rejected drafts](<../linear-attention-ssm/snapshot-recurrent-state-rollback.md>)
- [Hybrid-model prefix cache with recurrent-state snapshots at periodic block boundaries](<../kv-cache/hybrid-prefix-cache-periodic-state-anchors.md>)
- [Shared-prefix dedup inside a prefill batch](<../prefill-batching/shared-prefix-dedup-in-prefill-cohort.md>)
- [Merge varied-length prefills into one decode batch with left-padded KV](<../prefill-batching/merged-decode-left-padded-kv.md>)
- [Native MTP-layer self-speculation chained for multiple drafts](<../speculative/native-mtp-chained-self-speculation.md>)
- [Bitwise-exact multi-slot Metal MoE decode with scalar function-constant 8-row kernels](<../prefill-batching/bitwise-exact-batched-rows-metal-moe-decode.md>)
- [macOS eviction-probing memory governor using net compressor growth and MADV_FREE_REUSABLE](<../hardware-os/macos-eviction-probing-memory-governor.md>)

<!-- END GENERATED REFERENCES -->
