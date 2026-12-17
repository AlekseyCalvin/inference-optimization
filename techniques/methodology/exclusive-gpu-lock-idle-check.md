---
id: exclusive-gpu-lock-idle-check
name: Exclusive GPU lock and idle check before benchmarks
category: methodology
secondary_categories:
  - hardware-os
summary: Serialize every GPU job on a shared box through an exclusive flock, refuse to benchmark
  while any other process holds the GPU (two CUDA contexts time-slice and halve timings), kill each
  run on timeout, and recheck the lock as a separate step right before restarting a server, because
  a stopped server looks like free GPUs to every other session. On a dedicated two-card box the same
  gate covers the start itself - a foreign engine on the serving port, foreign VRAM above 2,500 MiB,
  or a started engine with fewer than 12,288 slots each stop the run with exit 2 (5 negative tests
  green, including a slot mismatch of 16,384), and the start is timed in phases so that a 2.2 s win
  from a port poll could be separated from a 1.9 s loss from a pin-order change.
hardware:
  - 2x RTX 3090 (sm_86) on the test machine, i7-12700K, 4x32 GB DDR4-3200
  - H100 (rented)
  - H200
  - B200
  - RTX 5090
  - 2x AMD Instinct MI50 (gfx906, wave64, 32 GB VRAM) for the start gate
  - 3x AMD Instinct MI50 for the phase-timed start
hardware_features:
  - CUDA context time-slicing
  - clock64 counting while preempted
  - "gfx906: 24 layers x 512 experts = 12,288 expert slots per card, the whole pack at full residency"
model_features: []
models:
  - Qwen4-35B-A3B
  - Qwen3.8-27B
  - Qwen3.8-Flash-Next
  - DeepSeek-V4.1-Flash-1017
  - Qwen3.5 0.8B-9B
  - Qwen3.8-Flash-Next (IQ3_S)
  - GLM-5.3-Flash (IQ2_S tier)
bottleneck: other
related:
  - fixed-clock-ncu-replay-timing
  - gpu-power-cap-throttles-microbenchmarks
  - fair-cross-engine-benchmark-config
  - interleaved-paired-ab-order-swap
  - memory-placement-timing-noise
projects:
  - project: pocket-engine
    status: default
    date: 2026-10-13
    result: rule came from ~30 min of halved timings on a rented H100 misread as an L2 effect (an
      attention variant read 189 vs 342 TFLOPS); slow pods (B200 at 1,155 MHz, power-limited 5090,
      20-CPU quota) kept only for same-pod relative A/Bs
  - project: dsx
    status: default
    date: 2026-10-21
    result: "incident: chained stop->membw->restart script restarted serve 9 s after another session
      took GPU_LOCK"
  - project: other:hw-tuning
    status: default
    date: 2026-10-21
    result: same incident, written up with timestamps
  - project: q4x
    status: default
    date: 2026-12-03
    result: unmeasured (hygiene)
  - project: q38x
    status: default
    date: 2026-12-07
    result: unmeasured (hygiene)
  - project: qfnx
    status: default
    date: 2026-12-08
    result: unmeasured (hygiene)
  - project: sass
    status: default
    date: 2026-10-13
    result: unmeasured (hygiene)
  - project: muse-kernel
    status: default
    date: 2026-10-23
    result: Up to six Claude devs shared each box; builds ran outside the lock (parallel nvcc) and only
      timing ran under it; a build held under the lock was killed within ~2 min and moved out
  - project: other:project-maya
    status: default
    date: 2026-11-24
    result: "start gate on 2x MI50 (Qwen3.8-Flash-Next IQ3_S, layer split, 100% resident, 32k, 125 W):
      flock -> foreign engine on the serving port -> foreign VRAM above 2,500 MiB -> slot check after
      start (anything other than 12,288 per card stops the engine, exit 2, escape hatch available);
      5 negative tests green - foreign engine, lock held, foreign VRAM, slot mismatch 16,384
      stopped, production start with 200 tokens"
  - project: other:project-maya
    status: default
    date: 2026-11-24
    result: "the arm ledger asserts the slot count itself (12,288, env-overridable) and records
      slots_ok / arm_valid / invalid_reason, so an arm with a wrong slot count is discarded instead
      of averaged; the negative test with 16,384 passed"
  - project: other:project-maya
    status: opt-in
    date: 2026-12-03
    result: "phase-timed start, 14 starts, RAM-disk pack: reference 32.81 / 33.25 s; replacing the
      2 s sleep with a port poll 30.49 / 30.95 / 31.00 / 30.88 s = 2.2 s saved (adopted); pin order
      reversed 32.36 / 32.80 s = 1.9 s lost (rejected); prefill setup moved before the turn
      30.68 / 30.52 s = 0.3 s saved but rejected as below the 1 s gate; RAM tier 1.98 + 8.39 + 10.15
      GB = 2,547 slots; e2e gate 14/14 valid"
  - project: other:project-maya
    status: rejected
    date: 2026-12-05
    result: "the 1.003 ms per token that the kernel sum does not explain: 763.0 starts per token,
      32.246 ms of kernel time against a 33.249 ms span, 1.13 us per start; the only pure command is
      a 32-byte device-to-device copy at 42.6 per token x 3.68 us = 0.164 ms. A patch that removes it
      (1342 -> 1364 instructions, +22, one more store, 0 barriers, 0 VGPR, 0 spill) was priced at
      0.157 ms per token = 0.48% of the AR path and 0.73% of production, and was not adopted because
      it was never measured at the pillar"
lineage:
  origin: "Original to the project's projects, learned from incidents: a hung ablation kernel on a
    rented H100 (pocket-engine, 2026-10-13) and a GPU_LOCK collision on the test machine
    (2026-10-21)."
  credit:
    - the project team
    - pocket-engine Claude sessions
    - dsx and hw-tuning sessions
    - q4x / qfnx / q38x agents
  confidence: high
  source_urls: []
---

## What it does

Several agent sessions share the test machine box (two RTX 3090s), and rented pods sometimes keep a hung kernel from an earlier
run. Any second CUDA context on the GPU time-slices with the benchmark and silently halves its numbers. The rule set
has four parts: one exclusive lock that every GPU job takes, an idle check before any timing, a hard kill on timeout,
and a fresh lock check right before restarting a shared server.

## How it works

- **Exclusive lock.** Scripts wrap GPU work in `flock`. q38x's server launcher does it inline before `exec`, so the
  lock lives as long as the server:

  ```bash
  exec 9>[local path]
  flock 9
  exec "$BIN" serve --model "$MODEL" ...
  ```

  qfnx's `scripts/gpu-lock-102.sh` runs a remote command under `flock [local path]` and first refuses (exit 3)
  if q38x answers on `the test machine:8091`, unless `QFNX_GPU_WINDOW=1` is set by whoever owns a scheduled window. sass-gemm's
  `tools/ncutime.sh` takes `[local path]` and passes `GPU_LOCK_HELD=1` to the bench. dsx sessions on the test machine
  use a lock file at `[local path]`.
- **Idle check.** Bench scripts refuse to start if `nvidia-smi --query-compute-apps=pid` is non-empty. The
  pocket-engine-bench `gauntlet.sh` and `ab.sh` both do this.
- **Timeout kill.** Every run is wrapped in `timeout -s KILL`; after any deadlock-prone variant the script verifies the
  GPU is idle again. Kill by PID, never `pkill -f` over ssh (it can miss, or match itself).
- **Recheck before restart.** Stopping a shared server invites another session to take the lock within seconds. Check
  the lock as a separate step immediately before restarting; never chain stop -> test -> restart in one script. If a
  lock appeared, leave the server down and tell the lock holder that restarting it is theirs.
- **Fixed workloads.** q4x benches take `Q4X_EVAL_CHUNK` and `Q4X_BENCH_TOKENS` so runs under the lock are comparable.

### The start gate on a dedicated two-card box (2x MI50)

On the MI50 box there is no second tenant to time-slice with, but there is a previous engine that was
never shut down, a quantizer that still holds VRAM, and a start that can quietly fall back to a
smaller expert cache. The gate therefore checks state before and after the start, and each check
fails closed:

```
1  flock on the box lock                       -> wait / refuse
2  foreign engine: serving port answers?       -> stop
3  foreign VRAM: another process holds > 2,500 MiB? -> stop
4  after start: slot count == 12,288 per card? -> stop the engine, exit 2
```

The slot number is the invariant that matters. On this layout 24 layers x 512 experts is 12,288
expert pairs per card, and both cards together are 24,576 pairs = 46.83 of 46.84 GiB = the whole
pack. It is therefore not a cap but the 100% residency state: 13,312 / 15,360 / 16,384 produce a
warning and start with 12,288, because no further pair exists. A start that reports fewer slots is a
different machine - 9,363 slots meant the RAM arena did not fit and the engine fell back to the file
tier - so the arm is marked invalid instead of being averaged.

Five tests were run against the gate, all green: A a foreign engine on the port, B a held lock,
C foreign VRAM above the threshold, D a forced slot mismatch of 16,384 (the engine was stopped),
E a production start with 200 tokens. The arm ledger repeats the slot assertion on every arm
(env-overridable for deliberate experiments) and records `slots_ok`, `arm_valid` and
`invalid_reason`, so an invalid arm never enters a median.

### Phase-timed start (3x MI50)

The start itself was then timed per phase over 14 starts with the pack in the RAM disk, and every arm
passed the end-to-end gate (14/14). Reference 32.81 / 33.25 s. Replacing a fixed 2 s sleep with a poll on the serving port
read 30.49 / 30.95 / 31.00 / 30.88 s - 2.2 s saved, adopted. Reversing the pin order read 32.36 /
32.80 s - 1.9 s lost, rejected. Moving the prefill setup before the turn read 30.68 / 30.52 s, 0.3 s
saved and rejected, because the rule for a phase change was at least 1 s. The RAM tier at that point
was 1.98 + 8.39 + 10.15 GB = 2,547 slots. One of the three changes was adopted; the sum target of
27 s was not reached.

The pattern is worth keeping: on a 30 s start, two of the three "obvious" reorderings moved the
number by less than the run-to-run spread, and only the poll - which removes a fixed wait rather than
reordering work - produced a change larger than the gate.

### The gap the kernel sum does not explain

A start gate makes a run comparable; it does not make the trace close. On the AR path the trace read
763.0 kernel starts per token with 32.246 ms of kernel time against a 33.249 ms span - a 1.003 ms gap
that is 1.13 us per start. The only pure command in it was a 32-byte device-to-device copy at 42.6
per token x 3.68 us = 0.164 ms. A patch that folds the copy into the next kernel (1342 -> 1364
instructions, +22, one more store, 0 barriers, 0 VGPR, 0 spill) was priced at 0.157 ms per token =
0.48% of the AR path and 0.73% of production; it was not adopted, because it was never measured at
the pillar. The prediction is the reason the number is in this entry and not in a kernel entry: an
unmeasured 0.48% is exactly the size of effect the gate exists to protect.

## Why it fits the hardware and the model

Consumer and datacenter GPUs alike time-slice between contexts. Per-SM `clock64` keeps counting while a context is
preempted, so in-kernel instrumentation shows blocks "slow while not waiting", which looks like a memory effect rather
than contention. On the test machine the two 3090s are the only GPUs for several concurrent sessions, and serving, quantization
and benchmarks all want them.

## Results

- pocket-engine, 2026-10-13, rented H100: a deadlocked ablation kernel survived `pkill` and kept spinning for ~30 min;
  every timing in that window was halved, and clock64 data was misread as an L2 effect. The session transcript names
  one casualty: an attention variant read 189 TFLOPS against 342 because the leftover process had been contending since
  17:40 PT. A separate 658 TFLOPS reading in the same session came from a kernel version with the deadlock bug and was
  discarded too.
- the test machine, 2026-10-21: the hw-tuning session stopped serve at 14:37 for a memory-bandwidth run. DSX Dev 3 saw the server
  stopped and took GPU_LOCK at 14:38:38 for a T16 trellis GPU microbench. The chained script restarted serve at
  14:38:47 without re-checking, onto their GPUs. Serve was stopped again at ~14:40 and left down for the lock holder.
- 2x MI50, 2026-11-24: the gate's five negative tests were green before it was trusted - a foreign engine on
  the serving port, a held lock, foreign VRAM above 2,500 MiB, a forced slot mismatch of 16,384 (engine
  stopped, exit 2), and a production start with 200 tokens. The slot count itself is 12,288 per card (24
  layers x 512 experts), 24,576 pairs for both cards = 46.83 of 46.84 GiB.
- 3x MI50, 2026-12-03: 14 phase-timed starts. Reference 32.81 / 33.25 s; port poll 30.49 / 30.95 / 31.00 /
  30.88 s (2.2 s, adopted); pin order reversed 32.36 / 32.80 s (1.9 s lost, rejected); prefill setup before
  the turn 30.68 / 30.52 s (0.3 s, rejected); RAM tier 1.98 + 8.39 + 10.15 GB = 2,547 slots.
- 3x MI50, 2026-12-05: the AR trace read 763.0 starts per token and 32.246 ms of kernel time against a
  33.249 ms span (1.003 ms gap, 1.13 us per start); a 32-byte device-to-device copy at 42.6 per token x
  3.68 us accounted for 0.164 ms, and the patch that removes it was priced at 0.157 ms per token (0.48% of
  AR, 0.73% of production) and not adopted.

## Tradeoffs and pitfalls

- A lock only helps if every job takes it, including servers; q38x takes it in the launcher so a running server holds
  it.
- Different projects use different lock paths (`[local path]`, `[local path]`, `[local path]`,
  `[local path]`). Two jobs holding different locks still collide; qfnx adds the serve-port probe for exactly
  this reason.
- Slow rented pods are a separate hazard the idle check does not catch: a B200 held its SM clock at 1,155 MHz under
  load (max 1,965, no throttle reason) with a 20-CPU quota. Keep such pods only for same-pod relative A/Bs.
- Other slow-pod cases from the same sessions: a rented RTX 5090 ran 2-2.5x slower than the project's local one (attention
  60 vs 130 TFLOPS, FlashInfer recurrence 0.94 vs 0.41 ms), likely power-limited, so its numbers were not used; RunPod
  B200 secure pods capped containers at 20 CPUs (`/sys/fs/cgroup/cpu.max`), where the Python load client and vLLM are
  CPU-bound, so same-pod vLLM load numbers understate vLLM. Check `cpu.max` and one-stream rates before trusting a
  cross-engine comparison.
- Keep no unique data on pods: the bench kit hydrates models from Bullet Train's R2 shards (`r2fetch.py`), so a bad
  pod can be dropped at once.
- **Muse kernel team (2026-10-23): build outside the lock, time inside it.** Each rented H200 had one `gpurun -t SECS`
  wrapper and one `[local path]`; nvcc builds ran in parallel outside the lock and only the timed replay took it.
  Dev 2 once held the lock through a build and killed that run within about two minutes. Dev 5 also found that timing
  several kernel variants in one Python process hung or crashed twice, so variants ran one per process
  (`RS_ONLY=<name> gpurun -t 200 python c12/rs12.py`).
- **Many agents on one box can exhaust sshd.** The shared RunPod pod dropped ssh connections at random because
  sshd's default `MaxStartups 10:30:100` refuses new connections once more than 10 are mid-handshake, and four Claude
  devs opened many short ones. The Supervisor set `MaxStartups 100:30:200`, `MaxSessions 64` and
  `ClientAliveInterval 30` on the pod (reloaded with HUP so live sessions survived) and multiplexed every ssh/scp from
  the workstation over one connection (`ControlMaster`, `ControlPersist 30m`); 20 parallel connections then
  succeeded. A pod restart resets the sshd change. Dev 6 later hit a related trap while booting a new box: its own
  sshd HUP killed the bring-up script's session.
- **A start gate has to check after the start, not only before it.** The lock, the port and the VRAM read the
  machine before the engine exists; the slot count only exists after the load, and it is the check that catches a
  quiet fallback to the file tier (9,363 instead of 12,288 slots). Both halves are needed: a free box can still
  start the wrong engine.
- **The slot number is an invariant only at full residency.** 12,288 per card is 24 layers x 512 experts, and
  24,576 pairs is the whole 46.84 GiB pack. On a layout with a RAM tier deliberately smaller than the pack, the
  same assertion would reject a legal arm - keep the expected count next to the tier setting, and keep the escape
  hatch for experiments that intend to drop slots.
- **Two foreign-engine checks beat one.** The port probe catches a live server; the VRAM check catches a process
  that holds memory without listening. Each alone missed a case on this box.
- **Phase changes need a resolution gate.** 0.3 s on a 30 s start reproduced in both runs and was still rejected,
  because two reorderings moved the number by less than the spread between starts; the adopted change removed a
  fixed 2 s wait, not a reordering.
- **A gate certifies comparability, not accounting.** 1.003 ms per token stayed unexplained by the kernel sum after
  every check was green (763.0 starts per token, 1.13 us per start, 42.6 copies per token at 3.68 us = 0.164 ms).
  Name the rest in the report instead of letting it disappear into the median.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Fixed-clock kernel timing via Nsight Compute replay](<./fixed-clock-ncu-replay-timing.md>)
- [GPU power cap throttles back-to-back microbenchmarks](<./gpu-power-cap-throttles-microbenchmarks.md>)
- [Fair cross-engine benchmark configuration pitfalls](<./fair-cross-engine-benchmark-config.md>)
- [Interleaved paired A/B with order swap and drift reporting](<./interleaved-paired-ab-order-swap.md>)
- [Memory-placement (L2 slice / pad) noise model for small-shape timing](<./memory-placement-timing-noise.md>)

<!-- END GENERATED REFERENCES -->
