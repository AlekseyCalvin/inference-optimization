---
id: host-summed-tp-allreduce
name: Host-summed tensor-parallel all-reduce (publish, one host sum in rank order, pull) and its microsecond budget
category: multi-gpu
secondary_categories:
  - launch-fusion
  - numerics
summary: On three MI50s without peer-to-peer, tensor parallelism sends every layer's partial sums
  through a 16 KiB host mailbox - each member publishes, the host sums the three parts in
  member order, each member pulls the sum back - at 14.65 us per collective and 1.318 ms per token
  for 90 collectives. The budget says 72% of that is publish visibility and only 23% the host sum -
  vectorising the sum (8.10 -> 3.49 us, -57%) bought -0.2938 ms/token (-1.07%) and merging the two
  dispatches into one round kernel bought -0.16 ms (-0.59%), while a single device-side fused
  kernel cost +0.718 ms (+2.54%, 6/6 arms) and an fp64/Neumaier sum left the TP3 KL unchanged
  (6.8361e-01 -> 6.7988e-01). The whole chain is 1.278 ms of a 20.744 ms token (6.2%), so the
  5.9 ms of collective wait the campaign set out to remove was never there.
hardware:
  - 3x AMD Instinct MI50 (gfx906, wave64, 32 GB VRAM)
  - host with 256 GB RAM and a RAM disk for the active model pack
  - PCIe host-to-device copies, no peer-to-peer between the cards
hardware_features:
  - no peer-to-peer path, so every cross-device exchange meets in pinned host memory
  - wave64 execution model
  - host-side sum of the three partials, in member order
model_features:
  - MoE with 288 routed experts per layer and top-8 routing
  - 45 layers, expert FFN width 2048 (IQ2_S tier)
  - two reduction points per layer (mixer and FFN), 90 per token
models:
  - GLM-5.3-Flash (IQ2_S tier)
bottleneck: latency
related:
  - tensor-parallel-expert-split-without-p2p
  - nccl-free-allreduce-via-mapped-host-memory
  - tensor-parallel-tp2-over-pcie
  - deterministic-fixed-order-reductions
  - pipeline-parallel-layer-split
  - trajectory-gate-bit-exact-ab-comparison
projects:
  - project: other:project-maya
    status: default
    date: 2026-12-10
    result: "TP3 AR path, 90 collectives per token on 3x MI50: 14.65 us per collective, 1.318 ms per
      token (synthetic empty box, one host thread per member, 50 tokens, median); decomposition
      publish visibility 10.55 us (72%), host sum 3.35 us (23%), fin visibility 0.74 us (5%)"
  - project: other:project-maya
    status: default
    date: 2026-12-08
    result: "Vectorised (float4) host sum: 8.10 -> 3.49 us per collective (-57%), 90 x 4.61 =
      -0.415 ms/token ceiling; measured -0.2938 ms mean and -0.2955 median (-1.07%), 6/6 pairs
      negative, answer text hash equal in 6/6 pairs, 27.6280 -> 27.3325 ms/token"
  - project: other:project-maya
    status: default
    date: 2026-12-10
    result: "One dispatch instead of two per collective (each of four blocks publishes its quarter,
      waits on fin, pulls its quarter, sum stays on the host in member order): 27.119/27.040/27.051
      -> 26.814/26.880/26.891 ms/token, -0.16 ms median (-0.59%), 6/6 pairs, text byte-equal at all
      6 positions"
  - project: other:project-maya
    status: rejected
    date: 2026-12-08
    result: "Device-side fused reduction in one kernel: 28.233 -> 28.978 ms/token, median +0.718 ms
      (+2.54%), 6/6 pairs slower than the host-sum patch, although the reduction was bit-exact 9/9;
      expected -6.4 ms"
  - project: other:project-maya
    status: rejected
    date: 2026-12-09
    result: "fp64 and Neumaier summation of the 90 per-token sums: KL against the layer split
      6.8361e-01 (fp32, top-1 83.89%) -> 6.7988e-01 (fp64, top-1 85.11%), double and Neumaier
      bit-identical; a factor 34 above the 2e-02 gate, so rounding is not the cause of the TP3 KL"
  - project: other:project-maya
    status: rejected
    date: 2026-12-10
    result: "Overlapping the sum with the next kernel by injecting dead time after the pull: 20.744 ->
      23.195 ms/token at 800 ticks and 30.500 ms at 3000 ticks, +2.485 ms = +27.6 us per collective,
      slope 1.00 - the collective sits 1:1 in the path and no overlap slot exists"
lineage:
  origin: The tensor-parallel layout and the host mailbox are this project's own build on three
    MI50s; the upstream engine gives every member all 45 layers and a slice of each expert's width,
    but its cross-device exchange is the same rendezvous in host memory. The measurements here are
    this project's - the per-collective decomposition, the vectorised host sum, the round kernel,
    the device-side variant, the fp64/Neumaier variant and the dead-time perturbation.
  credit:
    - Bman0815 (@Bman0815, Project Maya MI50 measurements)
    - DeepSeek V4.1 Flash (1017), entry drafting from measured data
  confidence: high
  source_urls:
    - https://github.com/mw00/project-maya
---

## What it does

Three MI50s have no peer-to-peer path, so a tensor-parallel layout that keeps all 45 layers on
every card has to meet somewhere: every layer's two reduction points (the mixer's and the FFN's)
end in a rendezvous in pinned host memory, 90 times per token. The reduction is deliberately
simple - each member's publish kernel copies its 16 KiB partial into its own slot and raises a
flag, **the host side reads the three flags and sums the three parts in member order**, and each
member's pull kernel spins on the final flag and copies the sum back into its own buffer. There is
no tree, no ring and no device-side arithmetic in the path.

The chain is cheap per call and still adds up: **14.65 us per collective, 1.318 ms per token** for
90 of them. The interesting part is where those 14.65 us sit. A device-side clock decomposition
puts **10.55 us (72%) in publish visibility, 3.35 us (23%) in the host sum and 0.74 us in the fin
handshake**, with the 16 KiB copy at 3.2 us, the system fence at 0.10 us and an empty launch to
event at 11.3 us. The bytes are free, the fence is free, and the arithmetic is a quarter of the
cost; the handshake - kernel exit, dispatch, flag visibility - is the whole thing.

That budget predicts exactly what the levers did. Vectorising the host sum from 8.10 to 3.49 us
per collective (-57%, a -0.415 ms/token ceiling by the 90x arithmetic) moved the token by
**-0.2938 ms mean and -0.2955 ms median (-1.07%)**, 6/6 pairs, with the answer text hash equal in
6/6 pairs. Folding the publish and pull dispatches of one collective into a single four-block round
kernel moved it by **-0.16 ms median (-0.59%)**, 6/6 pairs, byte-equal text at all six positions.
Both are real and both are small, because the sum was never the cost.

The three bigger ideas all lost. A single fused kernel that reduces on the device cost
**+0.718 ms (+2.54%, 6/6)** against the host-sum patch - it was bit-exact (9/9), but it turned a
3.35 us host sum into per-block spinning and a second barrier inside the same launch. Summing in
fp64 or with Neumaier compensation changed the TP3 KL from **6.8361e-01 to 6.7988e-01** (top-1
83.89% to 85.11%) and left the two forms bit-identical to each other: a factor 34 above the 2e-02
gate, so the TP3 quality gap is not a rounding artefact. And overlapping the sum with the next
kernel has nowhere to go: injecting dead time after the pull raised the token by +27.6 us per
collective at 800 ticks and +108.4 us at 3000 ticks with a slope of **1.00**, i.e. the chain sits
in the path one for one.

The last number is the one that reframes the work. The campaign opened with a target of 5.9 ms of
collective wait per token. Measured, the chain is **1.278 ms of a 20.744 ms token = 6.2%**, and the
266 us that the profiler prints as "waited a sync" is the driver waiting for the members' compute
(~26 ms / 90), not the latency of the exchange. The collective is a measurement point, not a
serialisation point.

## How it works

### The mailbox and the three steps

One pinned, mapped host block holds three partial slots of 16 KiB (4096 floats), three flag lines
and one `fin` line. Per collective (the atom costs below come from the in-engine run, the chain
split further up from the synthetic loop, which is why the copy reads 5.7 us here and 3.2 us
there):

1. **Publish.** Each member's kernel copies its FP32 partial (4096 floats, 16 KiB) into its own
   slot, issues a system-scope fence and raises its flag line. Measured 5.7 us for the copy
   (7.7 us on the member with the x8 slot, 4.7 us on the other two) plus 0.9 us for the flag store
   and fence.
2. **Sum.** The host spins until all three flags are set, reads the three 16 KiB parts and
   sums them in member order into the output slot, then raises `fin`. Measured 8.5 us scalar, 3.49
   us with 16-byte (float4) loads.
3. **Pull.** Each member's kernel spins on `fin` (49.5 us mean; 18.3 us on the first member,
   64.9 and 65.2 us on the two that arrive last), then copies the sum back (8.9 us).

The order is fixed by construction - the host sums member 0, 1, 2 in that order - so the result is
reproducible for a given set of partials. That matters more than it sounds: the whole TP3 quality
question turned on whether a change moves the bits, and the fixed order is what makes an A/B pair
comparable at all.

### Variant A - vectorised host sum (adopted, default)

The scalar loop over 4096 floats becomes a float4 loop. Per-collective sum time **8.10 -> 3.49 us
(-57%)**, which by 90 x 4.61 us is a -0.415 ms/token ceiling. The measured token effect was
-0.2938 ms mean / -0.2955 ms median (-1.07%) over six paired starts of the same binary, with the
answer text hash equal in all six pairs. The gap between the 0.415 ceiling and the 0.294 measured
is the difference between "the sum disappears" and "the sum shrinks while the handshake stays".

### Variant B - one dispatch instead of two (adopted, default)

The publish and the pull of one collective were two launches. The round kernel
`<<<4,256>>>` gives each of four blocks one quarter of the 16 KiB payload: every block publishes
its quarter and sets its own flag line, then waits on `fin` and pulls its quarter. The sum itself
stays on the host, in member order - the kernel only removes the second dispatch and its
visibility round trip.

Measured at the TP3 AR pillar over three interleaved rounds: **27.119 / 27.040 / 27.051 ->
26.814 / 26.880 / 26.891 ms per token**, median -0.16 ms (-0.59%), 6/6 pairs with the same sign,
text byte-equal at all six positions. The decomposition explains the size: of the 14.65 us, the
part a dispatch merge can touch is the launch-plus-visibility constant (11.3 us empty launch to
event), and only part of that is actually removed because the blocks still have to see each other's
flags.

### Variant C - device-side fused reduction (rejected)

One kernel does publish, sum and pull, all arms in the same binary, selected by a flag. It is
bit-exact against the host sum (9/9 comparisons of the first three collectives per process, memcmp
after a device-to-host copy) and the generated texts are identical in 15/15 starts per request
index. It is also slower: **28.233 ms/token (host sum) against 28.978 ms (fused)**, paired deltas
+0.678 / +0.589 / +0.742 / +0.694 / +0.836 / +0.742, median **+0.718 ms = +2.54%**, 6/6 against the
patch. The expectation had been -6.4 ms. The in-engine phase profile puts the collective at
54.9-102.8 us per call in the engine (not the 131 us of the synthetic ping-pong bank, which has
empty streams), and 12.6-14.2 ms per token are host-link wait (fetch plus collective) - the fused
kernel does not remove that wait, it moves the spinning inside the launch.

### Variant D - fp64 / Neumaier sum (rejected)

The 90 host sums run in double, then with Neumaier compensation, against a 900-position KL dump
and the layer split as reference. KL(fp32) **6.8361e-01** (top-1 83.89%), KL(fp64)
**6.7988e-01** (85.11%); double and Neumaier are bit-identical, and a host model against a long
double reference puts both at 0 ulp while fp32 drifts up to 1024 ulp. The correction is real
arithmetic and irrelevant to the result: the class of the KL does not change, and a controlled
comparison of the two summation forms alone (same schedule, same reads) gives KL 4.6470e-02 with a
maximum logit difference of 5.690 - i.e. a 1e-7 relative change in 90 sums is amplified to O(1)
logits by the model, and a free-running greedy KL against a different placement has a floor around
5e-02. TP3 cannot be certified by a KL gate; only the raw logit dump is a bit gate.

### Variant E - overlapping the sum (rejected)

Injecting dead time after the pull (a spin on the realtime counter, bit-exact, zero by default)
prices the exposure instead of arguing about it. Four arms, two to five paired rounds, same text
hash and same counters in every round: 20.744 (baseline) / 20.817 (repeat) / 23.195 (800 ticks) /
30.500 ms per token (3000 ticks). The dose response is linear with **slope 1.00**; +2.485 ms at 800
ticks is +27.6 us per collective, and the chain figure 14.64 us x 90 = **1.278 ms = 6.2%** of the
20.744 ms token. There is no slot to overlap into: the first reader of the sum is the next kernel,
the next layer's fetch hangs on the route through the sum, and the prefetch already runs on a side
stream.

## Why it fits the hardware and the model

Without peer-to-peer, host memory is the only place three cards can meet, and the payload is tiny:
16 KiB per member per collective, 3.2 us of copy. That makes the exchange latency-shaped, not
bandwidth-shaped - which is why the copy, the fence and the sum are all minor and the flag
visibility dominates. A card pair with a real peer path would put the same 16 KiB through a
device-to-device copy and skip the host-side sum; the technique exists because that path does not
exist here.

The count is set by the model: 45 layers with two reduction points each, so 90 exchanges per token
no matter how small the payload. At 14.65 us each that is 1.3 ms of a 20.744 ms token - affordable
precisely because the rest of the token is 45 full weight passes. The same chain on a model with
more layers or more reduction points per layer would scale linearly and eventually matter; on this
one it does not.

## Results

| project | variant | conditions | result |
|---|---|---|---|
| maya | chain cost | TP3 AR, 3x MI50, synthetic empty box, one host thread per member, 50 tokens, median | 14.65 us per collective, 90 x = 1.318 ms/token |
| maya | decomposition | same, device clocks per collective | publish 10.55 us (72%), host sum 3.35 us (23%), fin 0.74 us (5%); 16 KiB copy 3.2 us, fence 0.10 us, empty launch to event 11.3 us |
| maya | float4 host sum | 6 starts per arm, TP3 AR pillar, 200 tokens, T=0, 4 discards | 8.10 -> 3.49 us per collective (-57%); measured -0.2938 ms mean, -0.2955 median (-1.07%), 6/6, text hash equal 6/6 |
| maya | one dispatch (round kernel) | 3 interleaved rounds, 4 discards + 1 measurement per process | 27.119/27.040/27.051 -> 26.814/26.880/26.891 ms/token, -0.16 ms median (-0.59%), 6/6, text byte-equal 6/6 |
| maya | device-side fused | one binary for all arms, 6 starts per arm | 28.233 -> 28.978 ms/token, median +0.718 ms (+2.54%), 6/6 slower; bit-exact 9/9 |
| maya | fp64 / Neumaier | 900 positions, KL dump, layer split as reference | KL 6.8361e-01 -> 6.7988e-01, top-1 83.89% -> 85.11%; double == Neumaier bit-identical |
| maya | dead-time perturbation | 4 arms, 2-5 paired rounds, same text hash per round | 20.744 -> 23.195 (800 ticks) / 30.500 ms (3000 ticks); +2.485 ms = +27.6 us per collective, slope 1.00; 1.278 ms/token = 6.2% |

## Tradeoffs and pitfalls

- **Do not price the exchange from the profiler's wait column.** The "waited a sync" counter reads
  266 us per collective and is the driver waiting for the members' compute (~26 ms / 90), not the
  latency of the collective. The chain is 14.65 us. Reading the wait column as exchange cost
  invents a 5.9 ms problem and then spends a campaign on it.
- **The sum is the smallest part of the sum.** 72% of the chain is publish visibility. Any work
  that optimises the arithmetic - vectorisation, fp64, Neumaier, a device-side reduction - is
  bounded by the remaining 23%, and the two device-side attempts both paid more in spinning and
  barriers than they saved.
- **A bit-exact device-side reduction can still lose.** The fused kernel was exact in 9/9 checks
  and 15/15 identical texts, and 2.54% slower. Exactness is a gate, not a win.
- **fp64 does not fix a placement KL.** 6.8361e-01 -> 6.7988e-01 with double, a factor 34 above
  the 2e-02 gate. The gap is a different arithmetic trajectory, and a free-running greedy KL has a
  floor around 5e-02 - so a KL number cannot certify or condemn a TP layout. Use the raw logit
  dump.
- **The A/B needs equal text.** The wins were read only on pairs with an equal answer-text hash
  (6/6 for the float4 patch, 6/6 positions for the round kernel); at temperature 0 this engine
  produces different texts between processes, so a pair with unequal text is not comparable.
- **Order is part of the contract.** The host sums in member order. Any change that permutes the
  sum changes the bits, and on this model a 1e-7 relative change in a sum becomes O(1) in the
  logits - the "deterministic fixed-order" rule is not cosmetic here.
- **Overlap needs a free consumer.** The first reader of the sum is the next kernel and the next
  fetch depends on the route through the sum, so the collective cannot be hidden. The linear dose
  response (slope 1.00) is the measurement that closed the idea, not an argument about streams.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [mw00/project-maya](<https://github.com/mw00/project-maya>)

## Related techniques

- [Tensor-parallel expert split across three GPUs without peer-to-peer (TP3, width-split experts)](<./tensor-parallel-expert-split-without-p2p.md>)
- [NCCL-free TP all-reduce through write-combined mapped host memory inside CUDA graphs](<./nccl-free-allreduce-via-mapped-host-memory.md>)
- [Tensor parallel TP=2 over PCIe without P2P (viable for a dense 27B, rejected for small-active MoE and for MLA q/o splits on x4)](<./tensor-parallel-tp2-over-pcie.md>)
- [Deterministic fixed-order reductions instead of float atomics](<../numerics/deterministic-fixed-order-reductions.md>)
- [Pipeline-parallel layer split across GPUs (PP2, contiguous layer blocks)](<./pipeline-parallel-layer-split.md>)
- [Trajectory gate (compare only A/B arms that produced the same answer text)](<../methodology/trajectory-gate-bit-exact-ab-comparison.md>)

<!-- END GENERATED REFERENCES -->
