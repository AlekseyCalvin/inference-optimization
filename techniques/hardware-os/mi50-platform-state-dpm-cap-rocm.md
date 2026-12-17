---
id: mi50-platform-state-dpm-cap-rocm
name: Platform state on an MI50 box - DPM governor, power cap, voltage table and ROCm build
category: hardware-os
secondary_categories:
  - methodology
  - serving-system
summary: On 3x AMD Instinct MI50 the number a decode benchmark reports depends on the platform
  state before it depends on the kernel - forcing the DPM governor to high replaced the warm-up and
  removed a 5.1% start lottery (21.0 -> 19.92 ms per token, sd 0.74% -> 0.175%), and an idle profile
  saved 14.35 W (20.1%), while most of the other knobs were inert - vddgfx stayed 831 mV in every
  undervolting arm because AVFS in the SMU ignores the table, the board reports P2P NO with a 16 GB
  BAR, a higher DPM level was already active, and ROCm 6.1 was 7.60% slower than the 7.2.4 pin. The
  one throughput lever that did measure was a 150 W cap at prefill - 968-973 against 902 t/s (+7.5%).
hardware:
  - 3x AMD Instinct MI50 (gfx906, wave64, 32 GB VRAM), no peer-to-peer
  - X99 host, 256 GB RAM, RAM disk for the active model pack
hardware_features:
  - SMU DPM performance levels (auto / high / low)
  - power1_cap per card, asymmetric between cards
  - soft PowerPlay table (pp_table) with vddgfx and pp_od_clk_voltage
  - AVFS voltage control in the SMU
  - PCIe BAR of 16 GB and no peer-to-peer path
  - power1_input and pwm1 telemetry
model_features:
  - GLM-5.3-Flash MoE, 45 layers, 288 routed experts per layer
  - Qwen3.8-Flash-Next MoE (the two-card rows)
  - greedy decode at temperature 0, one request
models:
  - GLM-5.3-Flash (IQ2_S tier)
  - Qwen3.8-Flash-Next (IQ3_S tier)
bottleneck: other
related:
  - gpu-clock-locking-during-decode
  - gpu-power-cap-throttles-microbenchmarks
  - gpu-power-cap-software-fan-curve
  - fixed-clock-ncu-replay-timing
  - interleaved-paired-ab-order-swap
  - exclusive-gpu-lock-idle-check
  - never-wedge-host-resource-caps
  - prefill-gemm-power-throttling
projects:
  - project: other:project-maya
    status: default
    date: unknown
    result: "DPM forced to high instead of a warm-up, 6 byte-identical arms: 19.8719 / 19.8813 /
      19.9172 / 19.9344 / 19.9547 / 19.9656 ms per token, mean 19.9208, sd 0.0349 ms = 0.175%
      (span 0.47%), against sd 0.74% and a 21.00-21.40 ms range before: an absolute -5.1% (21.0 ->
      19.92 ms, 50.2 t/s) that is the disappearance of a start lottery, not more compute. sclk was
      not pinned to 1725 (mean 1305-1376, sd about 390 MHz) because the 150 W cap limits it"
  - project: other:project-maya
    status: rejected
    date: 2026-12-03
    result: "Soft PowerPlay undervolting, 1730-B table, 5 load arms x 30-34 samples, one f32 field per
      card, cap 125 W per arm: vddgfx read 831 mV in ALL arms (original 831, targets -0.045/+0.150
      would both give 831), detection limit 13 mV, sclk 1369-1432, mclk 1000 MHz under load. AVFS in
      the SMU ignores the table - the axis is closed"
  - project: other:project-maya
    status: experimental
    date: 2026-12-03
    result: "Idle-profile sweep, 5 arms, 1 s probe on power1_input: high+COMPUTE 71.22 W, auto 59.08,
      low 57.53, auto after 10 min 56.87, Z high 72.83 -> -14.35 W = -20.1% (4.4 / 6.0 / 4.0 W per
      card). sclk 925 MHz in both modes, the difference is mclk 1000 -> 350; the profile is not
      writable (EINVAL), the auto->high ramp is < 0.2 s, and the pillar costs +0.56% at high
      (23.361 against 23.230 ms/token)"
  - project: other:project-maya
    status: rejected
    date: 2026-11-24
    result: "Fan investigation corrected: pwm1 = 37/255 says nothing about the real fan speed, the
      fans are manually controlled, and the frequency dips are irrelevant for sub-second
      measurements. dp4a runs at full rate; the MoE instruction floor is 1.88 us per layer. No
      thermal brake existed"
  - project: other:project-maya
    status: rejected
    date: unknown
    result: "ROCm 6.1 built from jammy debs (rocBLAS 4.1, 156 native gfx906 Tensile) against the 7.2.4
      pin: decode 45.40/45.40 -> 42.10/41.80 = -7.60% (-11.2% after sclk normalisation), prefill
      964.7 -> 893.4 = -7.39%; the bit gate also moved, so the older stack changed numerics as well
      as speed. Cause noted as clang 17 against 22"
  - project: other:project-maya
    status: rejected
    date: unknown
    result: "Raising the DPM level / memory clock by hand: mclk was already on its highest level and
      sclk at 1606/1725 MHz - the state was already present, so the lever had nothing to give"
  - project: other:project-maya
    status: rejected
    date: unknown
    result: "P2P without a VBIOS flash: the board's ROM reports P2P: NO and a 16 GB BAR, so cross-card
      peer access does not exist on this host. A flash would be justified only at +100% expected
      gain"
  - project: other:project-maya
    status: experimental
    date: 2026-12-04
    result: "A third card measuring alongside a decode run: DRAM 0.3510 ms -> +0.54% (B) / +0.27% (C),
      ALU 1.9272 ms -> -0.02% / -0.02%, PCIe H2D 5.0735 ms -> +3.28% / +3.33%; the measuring card 0
      itself moved +2.64 / 4.12 / 23.37%. sclk 1720 MHz in all 60 runs. Device-local kernels tolerate
      a co-runner, host and PCIe paths do not"
  - project: other:project-maya
    status: experimental
    date: unknown
    result: "Prefill at a 150 W cap against 125 W, 6 constant runs: 968-973 against 902 t/s = +7.5%
      (epoch 4). Pending, not adopted - the decode path was not re-measured under the higher cap"
  - project: other:project-maya
    status: experimental
    date: unknown
    result: "ROCm 7.14 against the 7.2.4 pin: a foreign community table gives pp2048 +1.4% for 7.2.4
      against +8.9% for 7.14, and +8.9% prefill is unconfirmed on this box. Not scheduled - the
      6.1 test already showed the pin is worth more than a version bump"
lineage:
  origin: The platform axes were worked through one at a time on the project's own three-card box,
    because the decode numbers moved by several percent between runs that differed only in the state
    the card started in. The DPM-high protocol, the PowerPlay experiments, the idle sweep and the
    ROCm 6.1 build are this project's own; the ROCm 7.14 claim is a foreign community table and is
    labelled as unconfirmed.
  credit:
    - "@Bman0815 (Project Maya MI50 measurements)"
    - DeepSeek V4.1 Flash (1017), entry drafting from measured data
  confidence: high
  source_urls:
    - https://github.com/mw00/project-maya
---

## What it does

Before a kernel is changed, the card has to be in a known state. On an MI50 box the state has five axes that all
move the reported number: the **DPM performance level** the card starts in, the **power cap**, the **voltage table**,
the **ROCm build**, and whether **another process is using a card**. This entry measures each one on the same
three-card box and records which of them actually move a token.

Two of them do. Forcing DPM to high replaced the warm-up and collapsed the run-to-run spread from a 0.74% band with
a 21.00-21.40 ms range to **sd 0.0349 ms = 0.175% (span 0.47%)**, mean **19.9208 ms** - an absolute **-5.1% (21.0 ->
19.92 ms, 50.2 t/s)** that is the disappearance of a start lottery rather than more compute. A 150 W cap at prefill
measured **968-973 against 902 t/s (+7.5%)**.

The rest are inert or negative, and knowing that is worth as much: undervolting never moved `vddgfx` off **831 mV**
(detection limit **13 mV**), the board reports **P2P: NO** and a **16 GB BAR**, a higher DPM level was already
active, and ROCm 6.1 measured **-7.60%** decode against the 7.2.4 pin.

## How it works

### The governor: force high, do not warm up

The decode spread on this box came in two states, not from noise: six byte-identical arms measured **19.8719 /
19.8813 / 19.9172 / 19.9344 / 19.9547 / 19.9656 ms per token** once DPM was forced to high, mean **19.9208 ms**,
**sd 0.0349 ms = 0.175%**, span 0.47%. Before that, the same arms spread **0.74%** over a **21.00-21.40 ms** range.

The procedure is therefore part of the measurement protocol: set `power_dpm_force_performance_level` to `high`
before the first request instead of warming up, and keep it there for every arm. It does not pin sclk - the mean sat
at **1305-1376 MHz** with **sd about 390 MHz**, because the **150 W** cap was the limiter - so the gain is not clock
speed. It is that every run starts from the same place.

A separate attempt to raise clocks by hand was void: mclk was already on its highest level and sclk sat at
**1606/1725 MHz**, so the state the lever wanted was already the state the card was in.

### The power cap: 125 W against 150 W

The cap is the real clock limiter on this box, so it is also a throughput knob. At prefill, **6 constant runs** at
150 W measured **968-973 t/s against 902 t/s at 125 W (+7.5%)**, on the epoch-4 build. That is the largest positive
number on the whole platform axis, and it is still pending rather than adopted, because the decode path was not
re-measured under the higher cap and the production default stayed at 125 W.

### The voltage table: inert, and it resets the cap

A soft PowerPlay table (1730-B) was written with one float32 field per card, **5 load arms x 30-34 samples**, each
arm capped at 125 W. `vddgfx` read **831 mV in every arm**; the original was also 831, and both the -0.045 and the
+0.150 targets resolve to 831 at the table's resolution. The **detection limit is 13 mV**, sclk sat at **1369-1432**
and mclk at **1000 MHz** under load. The conclusion is that AVFS in the SMU controls the voltage and ignores the
table - the axis is closed, not "needs a better table".

Two side effects are worth recording because they corrupt measurements. **Every table write resets `power1_cap` to
225 W**: one card went **1455 -> 1702 MHz** and **120 -> 179 W** simply because its cap had been lifted, not because
the voltage had changed. And the caps are asymmetric on this host - **card 1 at 225 W against cards 2 and 3 at 125
W** - which showed up as **1654 MHz against 1437/1462 MHz** between cards. The OD8 field (`pp_od_clk_voltage`) does
not exist on this board. A control probe (`TedgeLimit 100 -> 98` moving `temp1_crit` from 100000 to 98000) confirmed
the write path itself worked, so the null result is the SMU's, not the tooling's.

### Idle power, and a fan reading that means nothing

Five idle arms with a 1 s probe on `power1_input`: high+COMPUTE **71.22 W**, auto **59.08**, low **57.53**, auto
after 10 min **56.87**, high with the Z profile **72.83**. The best arm saved **-14.35 W = -20.1%**, or **4.4 / 6.0 /
4.0 W** per card. sclk was **925 MHz** in both modes; the difference is mclk, **1000 -> 350**. The 40 W target was
missed, the profile is not writable (**EINVAL**), and the auto->high ramp is **< 0.2 s**, so there is no slow
transition to exploit. The pillar paid **+0.56%** for high (**23.361 against 23.230 ms/token**), which is why the
default was left on auto.

The fan reading is a trap: `pwm1 = 37/255` says nothing about real fan speed, because the fans are manually
controlled. The earlier report that read it as "cooling is the ceiling, factor 1.67 clock" was wrong, and the
correction stands - frequency dips are irrelevant for sub-second measurements, and dp4a runs at full rate with a
MoE instruction floor of **1.88 us per layer**. There was no thermal brake.

### The build: ROCm 6.1 against the 7.2.4 pin

An own 6.1 build from jammy debs (rocBLAS 4.1, **156 native gfx906 Tensile** kernels) measured decode **45.40/45.40
-> 42.10/41.80 = -7.60%**, or **-11.2%** after sclk normalisation, and prefill **964.7 -> 893.4 = -7.39%**. The
cause was noted as clang 17 against clang 22. The build also moved the bit gate: the production 3k gate differed
from the comparison gate, and 6.1 matched the other one - so a version change is a numerics change, not only a
speed change. The 7.2.4 pin stays.

The 7.14 direction is a foreign community table (**pp2048 +1.4% for 7.2.4 against +8.9% for 7.14**), unconfirmed on
this box and not scheduled.

### The hardware limits, and a card that measures along

P2P does not exist on this host: the board's ROM reports **P2P: NO** and a **16 GB BAR**, and a VBIOS flash would be
justified only at **+100%** expected gain, so the axis was closed unflashed.

The last axis is contention from the measurement itself. With the third card running three synthetic regimes beside
a decode run, device-local work barely moved - DRAM **0.3510 ms -> +0.54% (B) / +0.27% (C)**, ALU **1.9272 ms ->
-0.02% / -0.02%** - while the host and PCIe paths did: PCIe H2D **5.0735 ms -> +3.28% / +3.33%**, and the measuring
card 0 itself moved **+2.64 / 4.12 / 23.37%**. sclk was **1720 MHz in all 60 runs**. The rule is that a co-running
measurement is acceptable for device-local kernels and not for host or PCIe-bound ones.

## Why it fits the hardware and the model

The MI50 has no clock lock the way a datacenter NVIDIA card does (`nvidia-smi -lgc` has no counterpart here), so the
only way to a stable state is the DPM performance level, and the cap stays in charge of the actual frequency. That is
why the governor buys reproducibility (**0.74% -> 0.175%**) rather than speed, and why the cap is the axis that buys
throughput at prefill, where the work per byte is high enough to use the extra watts.

The inert axes follow the same logic. Voltage is closed-loop inside the SMU (AVFS), the board's P2P fuse is a
hardware property, and the ROCm build changes code generation - none of them is a knob the operator can turn at
runtime. The model matters only in that a batch-1 MoE decode is sensitive to the start state: it runs for about 20 ms
per token, so a card that begins a run one DPM step lower finishes the whole 200-token request there.

## Results

| lever | conditions | result | verdict |
|---|---|---|---|
| DPM forced high instead of warm-up | 6 byte-identical arms, 3x MI50 | mean 19.9208 ms/token, sd 0.0349 ms = 0.175% (span 0.47%); before sd 0.74%, 21.00-21.40 ms; -5.1% absolute (21.0 -> 19.92 ms, 50.2 t/s) | adopted as measurement protocol |
| DPM level / mclk raised by hand | same box | mclk already highest, sclk 1606/1725 MHz | void - state already present |
| 150 W cap at prefill | 6 constant runs, epoch 4 | 968-973 against 902 t/s = +7.5% | pending |
| soft PowerPlay undervolting | 5 arms x 30-34 samples, 1730-B table | vddgfx 831 mV in all arms, detection limit 13 mV; sclk 1369-1432, mclk 1000 MHz | rejected - AVFS inert |
| table write side effect | one card, cap lifted | 1455 -> 1702 MHz, 120 -> 179 W; every write resets the cap to 225 W | pitfall |
| idle profile | 5 arms, 1 s power1_input | 71.22 -> 56.87 W = -14.35 W (-20.1%); 4.4 / 6.0 / 4.0 W per card; sclk 925 MHz, mclk 1000 -> 350 | partial - 40 W target missed |
| fan as a thermal ceiling | manual fans | pwm1 37/255 says nothing about real speed; MoE instruction floor 1.88 us/layer; dp4a full rate | rejected - finding was wrong |
| ROCm 6.1 against 7.2.4 | own 6.1 build, 156 native gfx906 Tensile | decode -7.60% (-11.2% sclk-normalised), prefill -7.39%; bit gate moved | rejected - pin stays |
| ROCm 7.14 against 7.2.4 | foreign table | pp2048 +1.4% (7.2.4) against +8.9% (7.14), unconfirmed on the box | pending |
| P2P without VBIOS flash | X99 host, 2x MI50 | ROM reports P2P: NO, BAR 16 GB | rejected - hardware limit |
| card 3 measures along | 3 synthetic regimes, 10 process runs per card | DRAM +0.54% / +0.27%, ALU -0.02% / -0.02%, PCIe H2D +3.28% / +3.33%; card 0 +2.64 / 4.12 / 23.37% | partial - fine for device-local, not for host/PCIe |

## Tradeoffs and pitfalls

- **A stable start is worth 5.1%, and it is not a speedup.** Forcing DPM high moved the mean from 21.0 to 19.92 ms
  by removing the start lottery (sd 0.74% -> 0.175%). Report it as a protocol, not as an optimization.
- **The cap outranks the governor.** sclk sat at 1305-1376 MHz with sd about 390 MHz even at DPM high, because the
  150 W cap was the limiter. Any clock story has to name the cap.
- **Undervolting reads back what the SMU decides.** 831 mV in all arms with a 13 mV detection limit means the table
  never reached the voltage loop. A "no change" on a write-only interface is only meaningful with a control probe -
  here `TedgeLimit 100 -> 98` did move `temp1_crit` from 100000 to 98000.
- **Every table write resets the power cap.** One card went to 225 W and 179 W of draw without any intended change,
  and the caps were asymmetric to begin with (card 1 225 W, cards 2 and 3 125 W). Re-read the cap after any write.
- **Idle power has a floor that is not 40 W.** The best arm was 56.87 W (-14.35 W, -20.1%), the profile is not
  writable (EINVAL), and the ramp to high is < 0.2 s. The 40 W target was not reachable with these knobs.
- **`pwm1` is not a tachometer.** With manually controlled fans the register says nothing about real speed; the
  thermal-ceiling finding built on it was wrong, and the MoE floor (1.88 us per layer) shows the path was compute-
  bound, not throttled.
- **A build change is a numerics change.** ROCm 6.1 was 7.60% slower and matched a different bit gate. Pin the
  build and treat a version bump as an A/B with a text gate, not as an upgrade.
- **A co-running measurement is phase-dependent.** Device-local kernels moved 0.02-0.54%, PCIe H2D moved 3.28-3.33%,
  and the card doing the measuring moved up to 23.37%. Do not measure host or PCIe paths with a co-runner active.
- **Foreign tables are priors.** The 7.14 claim (+8.9% prefill) came from a community table and was never reproduced
  here; the 6.1 result is the local counter-evidence that a version bump is not automatically a win.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [mw00/project-maya](<https://github.com/mw00/project-maya>)

## Related techniques

- [Lock GPU clocks during bursty latency-bound decode](<./gpu-clock-locking-during-decode.md>)
- [GPU power cap throttles back-to-back microbenchmarks](<../methodology/gpu-power-cap-throttles-microbenchmarks.md>)
- [GPU power cap plus NVML software fan curve to stop GDDR6X thermal slowdown](<./gpu-power-cap-software-fan-curve.md>)
- [Fixed-clock kernel timing via Nsight Compute replay](<../methodology/fixed-clock-ncu-replay-timing.md>)
- [Interleaved paired A/B with order swap and drift reporting](<../methodology/interleaved-paired-ab-order-swap.md>)
- [Exclusive GPU lock and idle check before benchmarks](<../methodology/exclusive-gpu-lock-idle-check.md>)
- [Never-wedge resource caps for shared and unattended GPU boxes](<./never-wedge-host-resource-caps.md>)
- [Large prefill GEMMs run power-capped and slow under concurrent memory traffic](<./prefill-gemm-power-throttling.md>)

<!-- END GENERATED REFERENCES -->
