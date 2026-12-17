---
id: ledger-audit-against-receipts
name: Audit the experiment ledger against primary result receipts
category: methodology
secondary_categories: []
summary: Before a lineage or experiment ledger replaces its archive or drives the next plan, have an
  independent agent check every number and every disposition word against the primary JSON receipts,
  judge records and git, and list kills that rest on predicted rather than GPU-measured numbers for
  re-test. Five admission tests decide what a row may claim at all - the claiming configuration's
  residency, whether the microbench measured the quantity it names, two rounds with a salt for a hash
  gate, the configuration header before a foreign engine number, and append-only rows. A read-only
  microbench that read 85.4 us and 85.7 us over every variant was measuring the wrong quantity, while a
  format with 11% fewer bytes ran 27% faster.
hardware:
  - n/a (process); results came from H200 serving runs
  - 2x AMD Instinct MI50 (gfx906) for the admission-test measurements
hardware_features: []
model_features: []
models:
  - Muse Spark Open 816B-A42B NVFP4 + DFlash2 drafter (serving challenge)
  - Qwen3.8-Flash-Next (IQ3_S)
bottleneck: other
related:
  - retro-prediction-ledger-assumption-citations
  - dead-end-map-of-killed-levers
  - predict-confirm-kill-lever-budget
  - independent-critics-before-code
  - aa-calibrated-keep-rule
  - local-judge-replica
  - lab-to-engine-transfer-pitfalls
  - latency-budget-atom-balance
projects:
  - project: muse-serving
    status: default
    date: 2026-11-15
    result: ~640 numbers checked (~520 against judge, Lium run data, hashes and git), 24 corrections;
      official best was 2.6793 (next5l), not the stale 2.527
  - project: muse-serving
    status: default
    date: 2026-11-16
    result: 42 kill or hold rows found to rest on predicted, not GPU-measured, numbers; listed as
      re-test leads
  - project: muse-serving
    status: default
    date: 2026-11-17
    result: "14 items: 10 match, 2 partly verifiable, 2 mismatches (a 20,480-token chunk result recorded
      as Held where the primary verdict was KILL; a pairing entry marked Killed whose omitted arm
      cleared the 6% bar)"
  - project: other:project-maya
    status: default
    date: 2026-11-23
    result: "Residency test: the claim only counts when the claiming configuration matches - layer split,
      12,288 slots, 0 RAM blobs. A percentage won in a RAM-tier configuration does not transfer to the
      resident layout, and most foreign +X% claims in this chain came from RAM-tier configurations"
  - project: other:project-maya
    status: rejected
    date: 2026-11-23
    result: "Quantity test: a microbench that only reads measured 85.4-85.7 us over every variant, so it
      was timing launch and dispatch, not bytes. Probing rows/block and two quant formats showed the
      point - a format with 11% fewer bytes was 27% faster, and the bandwidth conclusion from the
      constant reading was rejected"
  - project: other:project-maya
    status: rejected
    date: 2026-11-23
    result: "One-round hash gates rejected: a single round is a coin flip, and the P2 chunk trap passed
      a round it should not have. Every bit gate runs two rounds with a per-round salt, and a row that
      carries only a one-round hash is not admissible"
  - project: other:project-maya
    status: default
    date: 2026-11-23
    result: "Configuration-header test: a foreign engine number is read only after line 1 of its log,
      which carries the configuration; numbers quoted without that line were removed from the ledger
      instead of being re-derived"
  - project: other:project-maya
    status: default
    date: 2026-11-23
    result: "Append-only rows: new rows go to the end, IDs run on, nothing is renumbered - so an audit
      citation still finds the same row after a hundred additions"
lineage:
  origin: Original to the Muse serving Supervisor's practice (Nov 15-17 2026), run as independent
    audit subagents; no outside source. The five admission tests were added from the project's own
    MI50 ledger, where each of them came out of a row that looked right and was not.
  credit:
    - the project team
    - Muse serving Supervisor and its audit subagents
    - Bman0815 (@Bman0815, Project Maya MI50 measurements)
  confidence: high
  source_urls:
    - https://github.com/mw00/project-maya
---

## What it does

Long optimization campaigns keep a ledger: every lever tried, its number, and a disposition word (kept, killed,
parked, held). The ledger becomes the team's memory and decides what never gets tried again. It also drifts. Numbers
get copied from notes rather than receipts, statuses go stale as new runs land, and a "killed" can rest on a model's
prediction rather than a measurement. The audit checks the ledger line by line against primary evidence before it is
trusted, and separates kills that were measured on a GPU from kills that were only predicted.

Checking a number against a receipt is necessary but not sufficient: a number can match its receipt exactly and still
be inadmissible, because the receipt measures another configuration, another quantity, or a gate that passed by
chance. Five admission tests therefore run before the comparison, and each of them came out of a row that looked
right and was not.

## How it works

The Muse serving Supervisor ran three audits, each by an independent subagent that had not written the ledger.

1. **Rank the sources by authority.** The Nov 15 audit used, in order: the judge (`okc serve status` for all 18 jobs,
   with saved `checks/*.json` copies confirmed byte-identical in the fields used); the run records on the rented
   node (`runs/<run>/gauntlet/run.json` wall times, cycle p50, acceptance; `mem.json` peaks; recomputed
   damaged-answer counts by rerunning `final_check.py` on the same run directories); then the developers' notes,
   decision files, candidate diffs (sha256 and size recomputed) and git objects.
2. **Check every number.** About 640 numbers in `LINEAGE.md`, about 520 of them against judge results, run data,
   hashes and git, the rest text-verified against owners' notes. Each correction names the ledger line, the quoted
   text, the right value and the source file.
3. **Check every disposition word against its own evidence file.** "Killed" where the source says shelved, "Held"
   where the primary verdict was KILL, "Kept as cleanup" next to a large 1-user wall without the note that
   explains it. Flag family-level verdicts ("expert TP ruled out") that rest on one implementation's kill, and
   entries that give different states for closely related work.
4. **Separate predicted kills from measured kills.** A second audit (Nov 16) extracted every kill or hold row whose
   number came from a model, simulation or oracle rather than a GPU run: 42 rows, written to a JSONL of re-test
   leads with the ledger's exact verdict word and a note on which part was predicted.
5. **Spot-check drafts before they replace the archive.** The Nov 17 audit sampled 14 claims in the new draft and
   compared each with its primary JSON.

### The five admission tests

**Residency.** A number is only admissible with the configuration that produced it. The resident layout here is a
layer split with 12,288 slots and 0 RAM blobs; most of the foreign "+X%" claims in the chain were won in a RAM-tier
configuration, where the cold experts come over the host bus, so the same percentage does not describe the resident
path. A row that does not state its residency is not compared, it is re-measured.

**Quantity.** A microbench that only reads is not a bandwidth measurement. The D16 probe read 85.4 us and 85.7 us over every
variant it was given - the number did not move with the data, so it was timing launch and dispatch. Probing rows per
block and a second quant format exposed it: the format with 11% fewer bytes ran 27% faster, which cannot happen if
bytes were the constraint. The bandwidth conclusion drawn from the constant reading was killed, and the rule is to
probe the shape and a second format before any bandwidth claim enters the ledger.

**Gate rounds.** A hash gate needs two rounds with a per-round salt; one round is a coin flip. The P2 chunk trap is the case
that showed a single round can be a coin flip. A row whose bit-exactness rests on one round is not admissible, however
clean the hash looks.

**Configuration header.** A foreign engine number is read after line 1 of its log, which carries the configuration.
Numbers quoted without that line were removed from the ledger rather than re-derived - a re-derivation would have
smuggled in an assumption.

**Row identity.** New rows go to the end, IDs run on, nothing is renumbered. This is what makes the audit's
citations durable: a row cited by line number stays findable after a hundred additions, and a renumbered ledger
silently breaks every reference into it.

### What the audits found

The Nov 15 audit found 24 corrections. The most important: the ledger's headline "official best 2.527x" was stale
twice over (speed3 had scored 2.5694 on Nov 14 and next5l 2.6793 on Nov 15, per-load 2.5883 / 2.7071 / 2.7500 /
2.6744); a row said a trim build was armed for Nov 14 when it was never submitted; section 2 had no rows for the two
officially scored builds; five 1-user judge figures were labeled raw ratios when they were at-stock-point values; a
memory peak differed in the second decimal. Most of the ledger held up: 20 of 28 lineage rows, 33 of 40 serving-table
rows and all 27 sha/size pairs and git commits matched.

The Nov 16 audit listed 42 predicted kills. Examples: compact verify (from SGLang #46190: oracle +6%, realistic +2-3%
before costs, an FA3 fallback adding 2.4 ms/cycle at 32 users), an all-reduce fused into the norm-residual boundary
(TP4 exact test 0.26 us, 0 at 16/32 rows; TP8 predicted at most 0.06 ms/cycle), and later-turn rows mixed into
verify (+0.04, from a simulation that inflated the stall count).

The Nov 17 spot-check of `LINEAGE-draft-1117.md` found 2 mismatches in 14 items: a 20,480-token chunk result
recorded with the wrong sign ("Held" while the primary quick verdict was KILL and the stock70 audit failed), and a
two-stream pairing entry marked "Killed because both missed 6%" whose omitted arm (8.46% / 7.46%) cleared the 6%
bar. Verdict: the numbers were reliable against primaries, but both entries had to be fixed before the draft
replaced the archive.

## Why it fits the hardware and the model

This is process, not hardware. It pays most when scored runs are scarce (the serving challenge allowed about three
official checks and one scored run a day in the team's plan) and when many agents write to one ledger in parallel,
so each entry's provenance is far from the reader. The admission tests cost nothing to apply and each of them
retired a class of rows that the line-by-line check would have passed: a matching receipt from the wrong residency,
a matching number for the wrong quantity, a matching hash from one unlucky round.

## Results

| Audit | Scope | Finding |
|---|---|---|
| Nov 15 | ~640 numbers, ~520 against primaries | 24 corrections; headline best was 2.6793, not 2.527 |
| Nov 16 | kill and hold rows | 42 rows rested on predicted, not measured, numbers |
| Nov 17 | 14 draft claims | 10 match, 2 partly verifiable, 2 mismatches (wrong sign; omitted arm cleared the bar) |
| admission test, residency | layer split, 12,288 slots, 0 RAM blobs | foreign RAM-tier percentages do not transfer; rows without residency re-measured |
| admission test, quantity | D16 read-only probe | 85.4-85.7 us constant over variants; 11% fewer bytes ran 27% faster; bandwidth conclusion killed |
| admission test, gate rounds | P2 chunk trap | a single round passed a case it should not; two rounds plus salt required |
| admission test, config header | foreign engine logs | numbers without the header line removed, not re-derived |
| admission test, row identity | ledger maintenance | append-only, IDs increasing, no renumbering |

## Tradeoffs and pitfalls

- Line-number citations into notes files rot when those files grow at the top. Measured shifts in this audit were
  +2,171 to +2,901 lines within days. Cite a section heading or a git commit instead.
- A kill is only as good as its number. Predicted kills should be labeled as such in the ledger so they can be
  re-tested when conditions change.
- Family verdicts need family evidence. One implementation's failure does not rule out a technique, especially when
  the organizer explicitly allowed it.
- Holds for a missing test (no low-load run yet) are legitimate but should say so, so they are not read as failures.
- Some figures can only be text-verified (rounded in a board message, raw JSON not re-read); mark them.
- An admission test can also reject a true number: a residency mismatch means "not comparable", not "wrong". The row
  keeps its value, loses its rank, and goes to the re-measure list.
- The quantity test needs a second format, not a second run. Repeating the same read-only probe confirms its
  precision and says nothing about what it measures.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [mw00/project-maya](<https://github.com/mw00/project-maya>)

## Related techniques

- [Retro-prediction ledger, cited assumptions and realized/predicted discounts](<./retro-prediction-ledger-assumption-citations.md>)
- [Dead-end map of measured and killed levers](<./dead-end-map-of-killed-levers.md>)
- [Predicted gain, confirming measurement and kill line per lever](<./predict-confirm-kill-lever-budget.md>)
- [Independent critic review before implementation](<./independent-critics-before-code.md>)
- [A/A-calibrated keep rule with memory-placement pads](<./aa-calibrated-keep-rule.md>)
- [Private local judge replica](<./local-judge-replica.md>)
- [Lab-to-engine gain transfer pitfalls](<./lab-to-engine-transfer-pitfalls.md>)
- [Latency-budget atoms: one card, one window and one name per millisecond](<./latency-budget-atom-balance.md>)

<!-- END GENERATED REFERENCES -->
