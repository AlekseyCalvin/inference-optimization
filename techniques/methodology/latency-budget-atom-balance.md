---
id: latency-budget-atom-balance
name: "Latency-budget atoms: one card, one window and one name per millisecond"
category: methodology
secondary_categories:
  - multi-gpu
  - serving-system
summary: Attribute every millisecond of a decode window to exactly one atom - one card, one window,
  one bucket name - reconcile the atoms against the measured window, and price a kernel saving with
  a transfer factor measured in the same window. On 2x MI50 the MoE block that the first table ranked
  at 4.26 ms (18.8%) of the window was 2.14 ms (9.7%) once the 48 layer calls were split over both
  cards, a "fetch + wait = 49 %" profile share fell to at most 0.6 ms of 21.4 ms (about 3%) when the
  profiler-only path was switched off, and +0.67 ms of kernel time bought +0.29 ms of window (transfer
  factor 0.45). The table is only worth its sum if the atoms are counted once, the instrument is
  resolved before the lever, and a failed bundle is not read as a failed part.
hardware:
  - 2x AMD Instinct MI50 (gfx906, wave64, 32 GB VRAM)
  - PCIe host-to-device copies, no peer-to-peer
  - model pack on NVMe, active pack in a RAM disk
hardware_features:
  - wave64 execution model
  - layer split over two cards with a host lane
  - 4 MB L2 per card
model_features:
  - MoE expert routing with a RAM-resident cold tier
  - one layer call per card per window
  - greedy decode at temperature 0
models:
  - Qwen3.8-Flash-Next (IQ3_S)
bottleneck: measurement
related:
  - step-decomposition-vs-floors
  - trajectory-gate-bit-exact-ab-comparison
  - serving-throughput-accounting-rules
  - lab-to-engine-transfer-pitfalls
  - interleaved-paired-ab-order-swap
  - aa-calibrated-keep-rule
  - deterministic-fixed-order-reductions
projects:
  - project: other:project-maya
    status: default
    date: 2026-11-23
    result: "MoE share of the decode window: the table said 4.26 ms (18.8%), but the 48 layer calls
      run over both cards; 24 x 89.3 us = 2.14 ms (9.7%). Every table row with calls on both cards
      was double counted by the same factor"
  - project: other:project-maya
    status: default
    date: 2026-11-23
    result: "bucket accounting: the ranking counted the hyper-connection block twice (q_hc in two
      buckets); after the correction the window shares read GDN 6.11 ms (27.4%), MoE 5.88, HC 4.24,
      QSA 3.96, Router 1.72, and the per-card target marks were halved"
  - project: other:project-maya
    status: default
    date: 2026-11-23
    result: "report buckets summed by name, so hc* landed in two buckets at once and the head before
      'QSA layers' was added to GDN; fixed with a mandatory bucket column and the head as its own
      item, after which the named blocks reconcile with the window"
  - project: other:project-maya
    status: default
    date: 2026-11-23
    result: "transfer factor: WPE=3 added 0.67 ms of MoE kernel time and only 0.29 ms of window,
      because SPLIT_OVERLAP already hides about 55% of the MoE kernel time; transfer factor 0.45,
      a mandatory measurement before any build"
  - project: other:project-maya
    status: default
    date: 2026-11-23
    result: "node accounting: 4.6 us per graph node was the host dispatch rate, not GPU time - removing
      36 nodes measured 0.00 ms, so five kernel fusions were already inside the noise. The fix is a
      second real node in the test, not a gpu_noop"
  - project: other:project-maya
    status: default
    date: 2026-11-26
    result: "instrument artifact: 'fetch + wait = 49 %' was produced by fuse_wait_on()/fuse_rows_on()
      bound to !prof_on_, with a cache of 9,363 instead of 12,288 slots (24% smaller, a ghost engine
      holding +32.1 GB VRAM). Measured clean, both kernels together cost at most 0.6 ms of 21.4 ms
      (about 3%); a burn injection of +50 us per call moved the window by +0.09 ms per token
      (transfer factor 0.037), wait_flag transfer factor 0.046"
  - project: other:project-maya
    status: rejected
    date: 2026-11-26
    result: "position as a fixed offset: the same reference read 21.05 ms at position 1 and 21.32-21.35
      ms at position 3, a +-1.4% band larger than any 0.3% lever; deltas are only read position-paired,
      a single position-1 anchor is rejected as a comparison"
  - project: other:project-maya
    status: default
    date: 2026-11-26
    result: "measurement raster: ms_per_token = 1000/round(t,1) quantises to a 0.05 ms raster, the new
      metric predicted_ms/decode_n to 0.0005 ms; the four 'modes' 20.964 / 21.008 / 21.186 / 21.322 ms
      were four raster points. Inside one process start 0.005% (21.0325 / 21.0311 / 21.0329), between
      starts 0.50-1.86%; detection limit +-0.152% in the same draw (sd 0.061%), +-1.34% without the
      draw gate"
  - project: other:project-maya
    status: rejected
    date: 2026-12-02
    result: "anchor 19.6599 ms / 50.87 t/s (sd 0.0079 ms = 0.04%, 6 process starts) against the
      21.008 ms reference = -6.4%, but not reproducible: 0/10 later runs. ms_tok_fine equalled
      predicted_ms/decode_n in 10/10 runs, token count within 1.1%, fixture within 0.9%, and prefill
      fell 973 -> 807 t/s (-17.0%) while decode rose 21.01 -> 21.62 ms (+2.9%) inside one process
      start. The 19.66 anchor was a machine and power state, not a better metric"
  - project: other:project-maya
    status: default
    date: 2026-12-02
    result: "mode-paired harness: the harness detects the operating mode on two axes (ms cluster A
      below 21.05 / B above 21.15, and sclk) and pairs only A/A and B/B. Within mode A sd 0.0089 ms
      = 0.04% (0.74% over all runs); a warm-up does not help, sclk falls to 925 MHz in under 0.2 s;
      corr(ms, sclk_2s) = -0.52; the mode itself costs 1.0-1.8%. Fast path 98.7% (155,648 fast /
      2,048 generic). In epoch 15 only 1/4 pairs were mode-equal, so the epoch was not evaluable
      (R2 21.0203 -> 21.0000 = -0.10% on the anchor 21.0000 ms / 47.62 t/s)"
  - project: other:project-maya
    status: default
    date: 2026-12-02
    result: "transfer factor of a repeated call: STRATA_EXP_GU_REPEAT=2 added +2.03/+2.30 ms against
      2.05 ms of predicted kernel time (48 x 42.6 us at G=8), TF(gu) = 1.06 (0.94 in the second run);
      STRATA_EXP_DOWN_SKIP=1 gave -2.27/-2.11 ms against 1.27 ms of kernel time, TF at least 1.73 but
      contaminated. The serial balance accounts 12.10 ms of the window and leaves 8.91 ms"
  - project: other:project-maya
    status: default
    date: 2026-11-23
    result: "two references: the arithmetic-pillar path reads 45.4 t/s, the production path with the
      drafter 50.0 t/s; the 4.6 t/s difference is 10%. Every foreign comparison now names both numbers
      and the path they were measured on"
  - project: other:project-maya
    status: default
    date: 2026-11-23
    result: "bit accounting of the epoch-4 switches: six arms, each switch off and all four off, were
      bit-identical arm-internally, so none of them moved numbers. Effectiveness had to come from the
      gate t/s instead: A 47.3, B 46.8 (-0.8%), C 46.9 (-1.1%), D 43.4 (-8.2%), E 44.6 (-5.7%),
      F 40.0 (-15.4%). The trigger was the F16 prompt path, KL 0.00733 at +25% prefill"
  - project: other:project-maya
    status: rejected
    date: 2026-11-23
    result: "--dump-logits for KL measurement wrote 0 byte in 3 of 3 attempts, so the KL column was
      unmeasurable through it; KL was taken from the quant_quality path instead"
  - project: other:project-maya
    status: experimental
    date: 2026-11-23
    result: "getenv semantics in p0a_eager_windows(): the switch tests only != nullptr, so
      STRATA_VERIFY_EAGER=0 turns the path on instead of off; the one-line atoi fix is known, the
      switch cannot be disabled until it lands"
  - project: other:project-maya
    status: default
    date: 2026-11-23
    result: "content_sha stayed empty in the harness while the bit gate sat on reasoning_sha; full_sha
      = sha256(text + \\0 + reasoning) with reason_len 942/839, arm-equal per round, made the gate
      usable"
  - project: other:project-maya
    status: rejected
    date: 2026-11-23
    result: "rocblas-bench built against a newer rocBLAS with -DSKIP_LIBRARY=ON but -f gemm_ex
      segfaulted (client commit != library commit); -f gemm ran. Replaced by a 90-line harness on
      rocblas_gemm_ex"
  - project: other:project-maya
    status: experimental
    date: 2026-11-23
    result: "start watchdog for the harness: a spin signature of busy 100% plus membusy below 2% and
      no /health after 120 s triggers a backtrace instead of a hang"
lineage:
  origin: Written from this project's own measurement chain on 2x MI50, after four tables of the same
    decode window disagreed with each other and with the profiler. The rule set is the project's own;
    the related entries cover the measurement gate (text hash), the whole-step critical-path
    decomposition and capacity accounting in other projects.
  credit:
    - Bman0815 (@Bman0815, Project Maya MI50 measurements)
    - DeepSeek V4.1 Flash (1017), entry drafting from measured data
  confidence: high
  source_urls:
    - https://github.com/mw00/project-maya
---

## What it does

A decode window on two cards is a budget of about 21 ms, and four tables of the same window disagreed:
one put the MoE at 18.8% of it, one counted the hyper-connection block in two buckets, one read a
"fetch + wait = 49 %" share that was created by the profiler, and one priced a kernel saving at 1:1 when
the window only saw 0.45 of it. None of these were arithmetic mistakes in the narrow sense - each came
from a counted-twice atom, a mis-named bucket, a disturbed instrument or an unmeasured transfer.

The technique is a closed balance with five rules:

1. **One atom, one count.** An atom is a triple - card, window, bucket name. A layer that is called once
   per card is counted once per window, not once per call.
2. **The atoms must reconcile with the window.** Every millisecond is either an atom or an explicitly
   named rest; a rest of 8.91 ms out of 21.4 ms is a finding, not an omission.
3. **Price a saving with a measured transfer factor.** Kernel time is not window time;
   `+0.67 ms` of kernel bought `+0.29 ms` of window here.
4. **Resolve the instrument before the lever.** The raster, the position, the operating mode and the
   profiler's own path each move the number by more than the levers under test.
5. **Name the reference.** The arithmetic-pillar path (45.4 t/s) and the production path (50.0 t/s)
   are 10% apart; a comparison that does not say which one it used is not a comparison.

A sixth rule is about reading a campaign rather than a table: **count the brakes, not the attempts.**
A bundle that fails does not condemn its parts - the parts were each measured - and a bundle that
passes does not prove each part either.

## How it works

### Atoms: card, window, name

The first table ranked the MoE block at `4.26 ms (18.8%)` of the window. The block is called 48 times
per window - 24 layers, each layer once on each of the two cards - and 48 x 89 us is 4.26 ms. What the
window can spend is the time of the slower card, `24 x 89.3 us = 2.14 ms (9.7%)`. The same doubling
applied to every other row with calls on both cards, and it also inflated the per-card target marks,
which had to be halved.

The bucket error had the same shape one level up: `accounting()` summed over names, and the
hyper-connection kernels appear under two names, so `q_hc` was counted twice; separately, the head
that runs before the "QSA layers" marker was added to the GDN bucket. After the correction the window
reads GDN 6.11 ms (27.4%), MoE 5.88, HC 4.24, QSA 3.96, Router 1.72. The fix is structural, not
numerical: a mandatory bucket column, one name per kernel, and the head as its own item.

Node counts need the same suspicion. `4.6 us per node` looked like GPU time and was the host dispatch
rate; removing 36 nodes measured `0.00 ms`. The test for a node-removing fusion is a second real node,
not a `gpu_noop`.

### The reconciliation

The balance is only closed when the atoms and the named rest add up to the measured window. In the
serial-token-path measurement (`STRATA_EXP_GU_REPEAT=2`) the atoms accounted `12.10 ms` and left
`8.91 ms` - and the rest was the finding: the two cards do not overlap in the token path, so the
predicted kernel time and the measured window differ by the transfer factor, not by noise.

```
window = sum(atoms) + rest      12.10 ms + 8.91 ms = 21.01 ms of window
```

The sum is written out rather than as one "accounted" percentage, because the rest has to stay visible
as a named item.

### Transfer factor

A kernel saving reaches the window only through whatever was already hiding it. With `WPE=3` the MoE
kernel grew by `0.67 ms` and the window by `0.29 ms`, because `SPLIT_OVERLAP` had about 55% of the MoE
kernel time covered; the factor is 0.45. The factor is not a property of the kernel but of the post:
repeating the gate/up call (`STRATA_EXP_GU_REPEAT=2`) added `+2.03/+2.30 ms` against `2.05 ms` of
predicted kernel time (48 x 42.6 us at G=8), so TF(gu) = 1.06, and in the second run 0.94. The
down-projection skip gave `-2.27/-2.11 ms` against `1.27 ms` of kernel time, a factor of at least 1.73,
but that arm was contaminated and the number is only quoted as a bound.

Rule: the transfer factor is measured in the same window, with the same layout, before the build - a
1:1 assumption is how a 0.67 ms kernel win becomes a 0.29 ms window win and an unrelated regression.

### The instrument: raster, position, mode, profiler

**Raster.** `ms_per_token = 1000/round(t_s,1)` quantises to `0.05 ms`; the metric
`predicted_ms/decode_n` quantises to `0.0005 ms`. The four "modes" 20.964 / 21.008 / 21.186 / 21.322 ms
that a week of reports argued about were four raster points of the old metric. Inside one process start
the same reference repeated to 0.005% (21.0325 / 21.0311 / 21.0329), between starts to 0.50-1.86%, and
the detection limit was `+-0.152%` in the same draw (sd 0.061%) against `+-1.34%` without the draw gate.

**Position.** The same reference read `21.05 ms` at position 1 and `21.32-21.35 ms` at position 3 - a
`+-1.4%` band, larger than any 0.3% lever in the campaign. Deltas are read position-paired only.

**Mode.** The machine has two operating states that differ by 1.0-1.8%; a warm-up does not remove them
(sclk falls to 925 MHz in under 0.2 s), and `corr(ms, sclk_2s) = -0.52`. The harness detects the mode
on two axes (ms cluster A below 21.05 / B above 21.15, and sclk) and pairs only A/A and B/B. Within
mode A the sd is 0.0089 ms = 0.04%. This is also where a campaign dies quietly: in epoch 15 only 1/4
pairs were mode-equal, so the epoch was not evaluable even though every single run looked fine.

**Profiler.** The profiler changed what it measured. `fuse_wait_on()`/`fuse_rows_on()` were bound to
`!prof_on_`, so the profiling build ran a different path and a smaller cache (`9,363` instead of
`12,288` slots, 24% smaller, with a ghost engine holding `+32.1 GB` VRAM). The "fetch + wait = 49 %"
share was an artifact of that path; measured clean, both kernels together cost at most `0.6 ms` of
`21.4 ms`. What remained was small and measurable: a burn injection of `+50 us` per call moved the
window by `+0.09 ms` per token (transfer factor 0.037), and `wait_flag` by 0.046.

**Anchor.** The 19.6599 ms / 50.87 t/s anchor (sd 0.0079 ms = 0.04%, 6 process starts, 10 counter-runs)
was 6.4% below the 21.008 ms reference and looked like a better metric. It was not reproducible (0/10).
`ms_tok_fine` equalled `predicted_ms/decode_n` in 10/10 runs, the token count stayed within 1.1% and the
fixture within 0.9%, and inside one process start prefill fell 973 -> 807 t/s (-17.0%) while decode rose
21.01 -> 21.62 ms (+2.9%). The anchor was a machine and power state, and it was retired as an anchor.

### Two references

Every foreign comparison names the path: the arithmetic pillar reads 45.4 t/s, the production path with
the drafter 50.0 t/s, and the 4.6 t/s between them is 10%. A number quoted without one of the two is not
comparable, no matter how exact its decimal.

### Bit accounting as the precondition

Six epoch-4 switch arms - each switch off, and all four off - were bit-identical to the reference
arm-internally (same env set, same binary). None of them moved numbers, so the ranking had to come from
the gate t/s instead: A 47.3, B 46.8 (-0.8%), C 46.9 (-1.1%), D 43.4 (-8.2%), E 44.6 (-5.7%),
F 40.0 (-15.4%). The trigger of the epoch was the F16 prompt path, KL 0.00733 at +25% prefill. The
lesson is the order: a bit gate says whether an arm is comparable, a timing gate says whether it is
faster, and the two answer different questions.

### The tool chain is part of the balance

Four of the failures were in the instruments, and each cost a day: `--dump-logits` wrote `0 byte` in
3 of 3 attempts (KL had to come from the quant-quality path); `p0a_eager_windows()` tested only
`!= nullptr`, so `STRATA_VERIFY_EAGER=0` switched the path on (a one-line `atoi` fix, not yet landed);
`content_sha` stayed empty while the gate sat on `reasoning_sha` (full_sha = sha256(text + `\0` +
reasoning), reason_len 942/839, arm-equal per round); and `rocblas-bench` built from a different commit
than the installed library segfaulted on `-f gemm_ex` while `-f gemm` ran, replaced by a 90-line
harness on `rocblas_gemm_ex`. A start watchdog (busy 100% + membusy below 2% + no `/health` after 120 s
-> backtrace) turns a hang into a report.

## Why it fits the hardware and the model

The three conditions that produce double counting are all present on this box: a layer split over two
cards, so every per-layer cost exists twice; an MoE with a RAM-resident cold tier, so the work per
token depends on which experts the text selects; and a host lane that copies and computes off-card, so
part of the kernel time is hidden behind the split rather than in series. On a single card with a
single stream the same table would have been right by accident.

## Results

| project | variant | conditions | result |
|---|---|---|---|
| maya | MoE window share | 2x MI50, 24 layers, 48 calls per window | 4.26 ms (18.8%) -> 2.14 ms (9.7%) |
| maya | bucket accounting | same window | q_hc counted in two buckets; corrected GDN 6.11 ms (27.4%), MoE 5.88, HC 4.24, QSA 3.96, Router 1.72 |
| maya | transfer factor, MoE | WPE=3 | +0.67 ms kernel -> +0.29 ms window; factor 0.45 |
| maya | transfer factor, gate/up | GU_REPEAT=2 | +2.03/+2.30 ms against 2.05 ms predicted; TF 1.06 |
| maya | node removal | 36 nodes | 0.00 ms measured; 4.6 us/node was host dispatch |
| maya | profiler path | fuse_wait_on/fuse_rows_on off `!prof_on_` | 49% share -> at most 0.6 ms of 21.4 ms |
| maya | burn injection | +50 us per call | +0.09 ms per token, TF 0.037 |
| maya | position | same reference | 21.05 ms (pos 1) vs 21.32-21.35 ms (pos 3), +-1.4% |
| maya | raster | ms_per_token vs predicted_ms/decode_n | 0.05 ms vs 0.0005 ms; four "modes" were four raster points |
| maya | anchor 19.66 | 6 starts, 32k AR, 64 tokens | -6.4% against 21.008 ms, not reproducible (0/10) |
| maya | mode pairing | two-axis detection | sd 0.0089 ms (0.04%) within mode A; 1/4 pairs in epoch 15 |
| maya | AR vs production | pillar vs drafter | 45.4 vs 50.0 t/s, difference 4.6 t/s = 10% |

## Tradeoffs and pitfalls

- **The correction is cheaper than the campaign.** Two of these errors (MoE 18.8% -> 9.7%, q_hc twice)
  had already produced target marks and build plans before they were found; the tables were internally
  consistent and only the sum against the window exposed them.
- **A profiler that changes the path is worse than no profiler.** The `!prof_on_` binding was invisible
  in the code review and produced a 49% share that dominated a week of planning. Check that the
  profiling build executes the same branches as production before believing any share.
- **A raster can look like a discovery.** Four readings 0.05 ms apart are one number; the old metric's
  raster was 0.05 ms and the spread inside a start was 0.005%.
- **Position is a lever-sized effect.** +-1.4% is larger than most of the levers in this campaign;
  position-paired deltas are the only ones that survive.
- **A failed bundle is not a failed part.** Read the bundle as a list of brakes: each part was measured
  on its own, so the bundle's number prices the combination, and only the combination. Count brakes,
  not attempts - otherwise a single bad interaction retires three good levers.
- **The rest of the balance is the interesting part.** 8.91 ms unaccounted of 21.4 ms is where the next
  question lives; a table that sums to 100% by construction has usually absorbed its rest into a bucket.
- **Bit-exactness and speed are separate gates.** Six arms were bit-identical and still differed by
  15.4% in t/s; the bit gate decides comparability, not value.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [mw00/project-maya](<https://github.com/mw00/project-maya>)

## Related techniques

- [Whole-step critical-path decomposition against per-op floors](<./step-decomposition-vs-floors.md>)
- [Trajectory gate (compare only A/B arms that produced the same answer text)](<./trajectory-gate-bit-exact-ab-comparison.md>)
- [Serving benchmark accounting: one timing boundary, separate counts, labeled evidence](<./serving-throughput-accounting-rules.md>)
- [Lab-to-engine gain transfer pitfalls](<./lab-to-engine-transfer-pitfalls.md>)
- [Interleaved paired A/B with order swap and drift reporting](<./interleaved-paired-ab-order-swap.md>)
- [A/A-calibrated keep rule with memory-placement pads](<./aa-calibrated-keep-rule.md>)
- [Deterministic fixed-order reductions instead of float atomics](<../numerics/deterministic-fixed-order-reductions.md>)

<!-- END GENERATED REFERENCES -->
