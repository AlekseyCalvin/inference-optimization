---
id: agent-harness-cacheable-history
name: Keep agent-harness notes in stored history so the prompt prefix stays cacheable
category: serving-system
secondary_categories:
  - kv-cache
summary: An agent harness must never rewrite or drop earlier turns (such as a repair note it
  injected), because the server's prefix cache only reuses an exact token prefix; in dsx a vanishing
  feedback note forced a 16,749-token re-prefill from position 0, while keeping the note in stored
  tool messages left 636 new tokens and cut one replayed request from 20.489 to 3.539 s.
hardware:
  - 2x RTX 3090 (sm_86) + i7-12700K hybrid CPU/GPU box (the test machine)
  - Apple M5 Ultra
hardware_features: []
model_features:
  - prefix restore only at saved snapshot positions
  - long multi-turn agent histories
models:
  - DeepSeek-V4.1-Flash-1017 (dsx T16 quant)
  - Muse-Glimmer-1.5-30B
bottleneck: latency/launch
related:
  - prompt-boundary-checkpoints-exact-retry
  - longest-common-token-prefix-reuse
  - multi-session-prefix-cache-host-parking
  - agent-coding-gauntlet-e2e
projects:
  - project: mgx
    status: default
    date: 2026-12-20
    result: "Apple M5 Ultra (1M context): fixing server-side tool_call_id reset (call_mgx_1 reused each turn overwrote tool_call_id->name back to Turn 1 on bash->read->edit tool switches, dropping cached_prompt_tokens to 0 on 67K context) with globally unique AtomicU64 IDs + progressive per-turn lookup cut multi-turn prefill stalls from ~41 s to ~0.1 s; omitting dynamic strftime_now('%Y-%m-%d') dates from native chat rendering also prevents midnight full-prefix invalidation"
  - project: dsx
    status: experimental
    date: 2026-10-24
    result: "dropped note: 16,749 tokens prefilled from 0; retained note: 636 new tokens; one-token API
      replay 20.489 -> 3.539 s; no whole-task speedup established"
lineage:
  origin: Original to the dsx gauntlet work (Codex sessions for the project team, 2026-10-24); found
    by checking exact tokenization of saved agent requests against the server's prefix-restore rule.
    No outside source.
  credit:
    - the project team
    - Codex gauntlet session
  confidence: high
  source_urls:
    - https://github.com/lxe/mgx
---

## What it does

Prefix caching on the server only helps when each new request extends the previous one token for token. A coding
agent harness that edits its own past (drops a temporary "functional feedback" note, rewrites a repair message,
reorders tool output) breaks the shared prefix at the edit point, and the server has to prefill everything after it
again. On a box where prefill runs at a few hundred tokens per second, that turns a sub-second continuation into tens
of seconds. The fix lives in the client: live notes go into stored tool messages and stay there, so history is
append-only.

## How it works

The dsx gauntlet harness injected a feedback note into the conversation when a renderer check failed, then removed it
on the next turn. The audit re-tokenized the saved requests with the exact GGUF chat template and applied the server's
prefix-restore rule offline:

| case | prompt tokens | last snapshot position | longest common prefix | prefill starts at | tokens prefilled |
|---|---:|---:|---:|---:|---:|
| note dropped (what the harness did) | 16,749 | 16,044 | 16,009 | 0 | 16,749 |
| note retained (counterfactual) | 16,781 | 16,044 | 16,145 | 16,145 | 636 |

The detail that makes this expensive: the dsx server restores from saved snapshot positions, not from an arbitrary
token. When the common prefix (16,009) fell 35 tokens short of the last snapshot (16,044), there was no usable restore
point, and the request prefilled from 0. A tiny edit near the end of history therefore cost the whole conversation.

The implemented fix writes the note into the tool result for that turn and never removes it. The live check then
followed each later request in a run (`workflow-v8-compact-d3-off-cube-01`) and recorded `prefix_replayed_tokens: 0`,
so nothing was re-prefilled.

Rule for any harness: treat sent history as immutable. If a note must stop influencing the model, add a later message
saying so instead of deleting the earlier one.

## Why it fits the hardware and the model

the test machine box serves DeepSeek-V4.1-Flash with experts split across two RTX 3090s and the CPU. The same gauntlet's pilots
measured new-prompt prefill at 337-446 tok/s, so re-prefilling 16K tokens costs tens of seconds, while a 636-token
tail costs under 2 s. Models with snapshot-based restore (compressed attention or recurrent state that can only be
saved at chosen positions) are hit hardest, since a divergence anywhere after the last snapshot costs the whole prompt.
A server with token-granular KV reuse would lose only the tail after the edit, but the client-side rule still applies.

## Results

| project | measurement | result |
|---|---|---|
| dsx | exact prefix check, saved gauntlet request | 16,749 tokens from 0 -> 636 new tokens |
| dsx | one-token API replay of the saved pair, ABBA order (dropped, retained, retained, dropped) | 20.489 -> 3.539 s |
| dsx | whole coding task | no speedup established; DECISIONS.md: "Fix the harness history" |
| mgx | Apple M5 Ultra, 67K-token multi-turn tool-calling session (`Muse-Glimmer-1.5-30B`) | Fixing per-turn `call_mgx_1` reuse with globally unique `AtomicU64` IDs + progressive lookup restored `cached_prompt_tokens` from `0` to near-100% (~41 s -> ~0.1 s/turn prefill) |

### Server-side chat-template pitfalls that break prefix caching (`mgx`, 2026-12-20)

Two server-side rendering bugs produce the exact same full-prefix invalidation even when the client harness is strictly append-only:

1. **Per-turn `tool_call_id` resets:** When an OpenAI-compatible server generates sequential `call_mgx_1` IDs starting at `1` on every turn and resolves `role: "tool"` messages via a single `HashMap<tool_call_id, fn_name>` populated over the whole conversation, switching tools on Turn $k$ (`bash -> read -> edit`) overwrites `call_mgx_1` in the map and retroactively mutates Turn 1's rendered tool response header—dropping `cached_prompt_tokens` to `0` and forcing a full 67K re-prefill (~41 s/turn). Fix: generate globally unique monotonic IDs (`AtomicU64`) AND resolve `tool_call_id -> fn_name` progressively while walking `messages` in chronological order so reused external IDs still bind to the most recent preceding assistant call without mutating earlier turns.
2. **Dynamic dates in upstream Jinja templates:** Templates that inject `Current date: {{ strftime_now("%Y-%m-%d") }}` at the top of the system prompt silently invalidate every resident KV prefix cache at midnight unless the engine omits dynamic date injection or pins `current_date` per conversation lineage.

The replay fixture excludes setup requests and measures latency and cache reuse only, not completion quality.

## Tradeoffs and pitfalls

- Retained notes grow the context by their own length (32 extra tokens here) on every later turn.
- The offline check is exact tokenization plus the restore rule, not a timed run; the receipt says the persisted-note
  fix "still needs live verification", which the later live run supplied for one task only.
- Identical shorter prompt replays do not reuse completed histories by design, so a cache-reuse test must replay the
  real continuation, not a truncated one.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [lxe/mgx](<https://github.com/lxe/mgx>)

## Related techniques

- [Prompt-boundary checkpoints (turn boundary, near-tail, root) with exact-retry logit reuse](<../kv-cache/prompt-boundary-checkpoints-exact-retry.md>)
- [Prompt prefix reuse by longest common token-id prefix across sessions](<../kv-cache/longest-common-token-prefix-reuse.md>)
- [Multi-session prefix cache: park idle conversation lineages' KV/state in host RAM and restore on return](<../kv-cache/multi-session-prefix-cache-host-parking.md>)
- [Agentic coding gauntlet as the end-to-end engine gate](<../methodology/agent-coding-gauntlet-e2e.md>)

<!-- END GENERATED REFERENCES -->
