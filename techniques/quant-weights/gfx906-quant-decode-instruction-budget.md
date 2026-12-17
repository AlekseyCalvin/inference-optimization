---
id: gfx906-quant-decode-instruction-budget
name: Quant format choice on gfx906 by its decode instruction path (no int8 dot, LUT decode over budget)
category: quant-weights
secondary_categories:
  - low-level-gpu
  - gemm-gemv
  - hardware-os
summary: On gfx906/wave64 there are no matrix cores and no packed byte dot, so a quant format's cost
  per weight is set by its ALU, LDS and stall path rather than by its bit width. On one and the same
  4096x2048 matrix, 8 experts, 25 rounds, the arithmetic IQ2_S decode measured 73.4 us / 292.7 GB/s
  (1.094 ns per weight) against 316.6 us / 109.3 GB/s (4.72 ns per weight) for a 4-bit LUT form -
  4.720 ns of which is 0.665 memory + 0.594 instructions + 3.460 stall. The int8 dot v_dot4_i32_i8
  returned garbage (4 instead of 20), a larger Q3_K_XL UD mix measured 646.4 / 34.50 t/s against
  IQ3_S 662.8 / 35.05 t/s, and MFMA emulation on the VALU needs at least 32 instructions per
  16x16x16 tile at 100% VALU occupancy, so none of the shortcut formats won.
hardware:
  - 2x and 3x AMD Instinct MI50 (gfx906, wave64, 32 GB VRAM)
  - PCIe host-to-device copies, no peer-to-peer
  - model pack on NVMe, active pack in a RAM disk
hardware_features:
  - wave64 execution model
  - no MFMA (matrix cores); v_pk_fma_f16 issues 256 FLOP per instruction
  - no packed int8 dot (gfx906 predates v_dot4_i32_i8)
  - bpermute / v_perm_b32 and per-lane LDS
  - 4 MiB L2 per card
model_features:
  - MoE expert kernels over 4-bit and 3-bit codebook tiers
  - IQ2_S / IQ3_S codebook formats against K-quant (Q3_K_XL) and LUT (HLUT4) classes
  - grouped expert GEMV (8 experts, one bundle)
models:
  - Qwen3.8-Flash-Next (IQ3_S)
  - GLM-5.3-Flash (IQ2_S tier)
bottleneck: compute
related:
  - byte-permute-register-lut-decode
  - low-bit-format-survey-batch1-gemv
  - exl3-qtip-trellis-quant
  - ggml-iq-codebook-expert-kernels
  - ik-llama-kt-trellis-types
  - gate-up-minimum-waves-gfx906
  - ram-tier-fetch-cost-gfx906
projects:
  - project: other:project-maya
    status: rejected
    date: 2026-11-22
    result: "v_dot4_i32_i8 as the decode dot: compile plus counter-check on 2x MI50, Qwen3.8-Flash-Next
      IQ3_S at 100% residency - the instruction is not supported on gfx906 and the path returned
      garbage, 4 instead of the expected 20; the int8 route stays fp16 unpack plus fdot2"
  - project: other:project-maya
    status: rejected
    date: 2026-11-22
    result: "a larger UD mix (Q3_K_XL pack) against IQ3_S, two rounds, same 2x MI50 layout, 32k, 125 W:
      646.4 / 34.50 t/s against 662.8 / 35.05 t/s - 2.5% slower, so IQ3_S stayed"
  - project: other:project-maya
    status: default
    date: 2026-11-22
    result: "the class of the format, not its bit count, decided the ranking: the K-quant class
      (Q3_K_XL) lost to the codebook class (IQ3_S) at equal or higher bit rate, and the decision
      'IQ3_S stays the fastest candidate' was kept"
  - project: other:project-maya
    status: rejected
    date: 2026-11-22
    result: "int8 activations for decode on top of the same instruction: the dot is broken (see the
      v_dot4 entry), so the activation path could not be priced at all"
  - project: other:project-maya
    status: experimental
    date: 2026-11-22
    result: "i4 decode through v_dot8_i32_i4 (sdot8) as the replacement for the struck int8 path:
      85-86 TOPS at ILP4 in the vendor figure, microbench and repack only planned, not measured -
      the strike of the int8 path was premature, the i4 claim is still open"
  - project: other:project-maya
    status: experimental
    date: 2026-11-22
    result: "draft vocabulary restricted to 65,536 of 256K IDs in the speculation path: +3.9% per
      window in the MTP path, not carried further because MTP was left out of scope - an
      instruction-count lever that was never priced on the AR path"
  - project: other:project-maya
    status: rejected
    date: 2026-11-22
    result: "MFMA emulation on the VALU: a 16x16x16 tile is 8.192 FLOP against 256 FLOP per
      v_pk_fma_f16 instruction, i.e. at least 32 instructions per tile at 100% VALU occupancy -
      emulation can never pay on this card"
  - project: other:project-maya
    status: rejected
    date: 2026-12-04
    result: "rocWMMA for an FP16 128x128x32 GEMM: the build stopped with 'static assertion failed:
      Unsupported architecture' (the header knows gfx908/90A/942/950/11xx/12xx only); without it the
      4096-cubed GEMM read 18.25 TFLOP/s (69% of 26.5), 2048-cubed 17.24, 512-cubed 7.81, and
      128x128x32 0.10"
  - project: other:project-maya
    status: experimental
    date: 2026-12-04
    result: "Walsh-Hadamard transform in three wave64 forms instead of the wave32 source: at N=256 the
      D form (wave64 + DPP/swizzle) needs 151 instructions, 16 VGPR, 4 bpermute, 12 swizzle and 8 dpp
      against A 263 / 19 / 40; at 24 rows A 3.007, B 2.790, D 2.783 us (B-A -7.2%, 74% of the time is
      the start floor), at 384 rows A 3.445 -> D 2.843 us (-17.5%), at 1 Mio elements 2589 against
      2730 us (-5.1%); bit gate maxrel 0.00e+00, 0 bad"
  - project: other:project-maya
    status: rejected
    date: 2026-12-07
    result: "LUT decode against arithmetic decode on one 4096x2048 matrix, 8 experts per bundle,
      25 rounds median: IQ2_S 73.4 us / 292.7 GB/s / 1.094 ns per weight, IQ4_XS 112.5 / 317.0 /
      1.676, HLUT4 316.6 / 109.3 / 4.72, HLUT4 plus LDS staging 359.0 / 96.4 / 5.35 - the LUT form
      is 2.9x slower and was rejected"
lineage:
  origin: The measurement chain is this project's own on MI50/gfx906, built after three formats
    promised a lower instruction count and none delivered it. The decomposition follows the same
    project's rule that a kernel is priced by its instruction and stall path, not by its bytes. The
    IQ4_NL/IQ2_S codebook family and the rocWMMA and Walsh-Hadamard questions come from the format
    documentation and from foreign issue reports that were re-tested here rather than quoted.
  credit:
    - Bman0815 (@Bman0815, Project Maya MI50 measurements)
    - DeepSeek V4.1 Flash (1017), entry drafting from measured data
  confidence: high
  source_urls:
    - https://github.com/mw00/project-maya
---

## What it does

On a card with matrix cores, a quant format is chosen by bit width and the matrix unit hides the
decode. On gfx906 there is no matrix unit and no packed byte dot, so every weight is decoded by
ordinary VALU and LDS instructions on a wave64 - and the decode, not the byte stream, becomes the
budget. This entry is the measured version of that rule: four formats were counted and timed on the
same card, three instruction shortcuts were tried, and the shortcuts lost.

Three results carry the entry:

- **The int8 dot does not exist.** `v_dot4_i32_i8` compiles but is unsupported on gfx906 and the
  counter-check returned garbage - `4` instead of `20`. The int8 route remains fp16 unpack plus
  `fdot2`, i.e. the instruction count the shortcut was supposed to halve.
- **A LUT is not cheaper than arithmetic when the table sits behind LDS.** On one matrix the
  arithmetic codebook decode read `292.7 GB/s` (1.094 ns per weight); the 4-bit LUT form read
  `109.3 GB/s` (4.72 ns per weight), and 3.460 of its 4.720 ns were stall.
- **A bigger pack is not a faster pack.** A `Q3_K_XL` UD mix measured `646.4 / 34.50 t/s` against
  `662.8 / 35.05 t/s` for IQ3_S over two rounds - 2.5% slower, at a higher bit rate.

## How it works

### Count the path, then pick the format

The method is an instruction census per weight plus a time decomposition of the decode kernel, both
on the card. The census gives instructions per weight and VGPR pressure; the decomposition splits the
measured nanoseconds per weight into memory, instructions and stall. A format is only a candidate if
its instruction count fits the issue budget at the achieved bandwidth - a byte-cheaper format that
stalls is a slower format.

The measured decomposition, same matrix and bundle for all four arms:

```
IQ2_S   1.094 ns/weight = 0.413 memory + 0.031 instructions + 0.650 stall
HLUT4   4.720 ns/weight = 0.665 memory + 0.594 instructions + 3.460 stall
```

The LUT arm pays nineteen times the instruction time (0.594 against 0.031) and five times the stall
(3.460 against 0.650) of the arithmetic arm, for the same bytes moved per weight. IQ2_S runs at
292.7 GB/s against the 317.0 GB/s the IQ4_XS arm reached on the same matrix, so the arithmetic format
is already close to the memory ceiling and its remaining cost is dependent-load stall, not issue.

### The int8 dot that does not exist

The hope was that `v_dot4_i32_i8` would halve the decode instructions. It is not supported on gfx906;
the counter-check on a known vector returned `4` where `20` was expected. That makes the instruction
not slow but wrong, and a wrong result cannot be priced - the post was struck rather than tuned. The
int8 activation path built on top of it fell with it.

The replacement candidate is the i4 dot `v_dot8_i32_i4` (vendor figure 85-86 TOPS at ILP4). It was
never measured here - microbench and repack were only planned - so this entry records the strike of
the int8 path as premature and the i4 claim as open, not as a result.

### Why the LUT form loses on wave64

A 4-bit codebook with 16 entries fits two registers and can be decoded by byte permute, which is why
the same trick wins on RDNA and on CDNA3 (see
[byte-permute-register-lut-decode](<../quant-weights/byte-permute-register-lut-decode.md>)). On gfx906 the winning variant
of that idea is not available: the packed signed dot that turns four decoded bytes into four products
does not exist, so the decoded bytes have to be widened and fed to `fdot2` one pair at a time, and the
LUT variant that stages its table through LDS pays a dependent LDS latency per group. The measured
stall share (3.460 of 4.720 ns) is that latency, not bandwidth.

### Format class, not bit width

The `Q3_K_XL` arm is the cleanest counter-example to "more bits, better": a larger UD mix of a
K-quant class at a higher bit rate lost 2.5% to the smaller codebook-class pack, in two rounds and on
the same layout. The class of the decoder - K-quant plane unpacking against IQ codebook arithmetic -
decided the ranking. That is why the working decision on this box is a format class (IQ3_S) and not a
bit target.

### What the card cannot emulate

Two "it just needs a shim" assumptions were tested and closed:

- **rocWMMA.** The header knows gfx908/90A/942/950/11xx/12xx; a build for gfx906 stops at
  `static assertion failed: Unsupported architecture`. The GEMM throughput that would have to be
  beaten without it is 18.25 TFLOP/s at 4096-cubed (69% of 26.5), 17.24 at 2048-cubed, 7.81 at
  512-cubed and 0.10 at 128x128x32 - the shape a WMMA tile would serve is launch-bound on this box, so
  a matrix instruction would have had nothing to win there.
- **MFMA on the VALU.** A 16x16x16 tile is 8.192 FLOP; one `v_pk_fma_f16` issues 256 FLOP. At 100%
  VALU occupancy that is at least 32 instructions per tile, so an emulated matrix instruction is
  always more work than the vector code it replaces.

### The one instruction win: WHT in wave64

The Walsh-Hadamard transform that the rotation step needs was written in three wave64 forms against
the wave32 source. At N=256 the D form (wave64 with DPP and swizzle) needs 151 instructions, 16 VGPR
and 4 bpermute against 263 instructions, 19 VGPR and 40 bpermute for form A. Times: at 24 rows
A 3.007, B 2.790, D 2.783 us - B is 7.2% below A but 74% of that time is the start floor; at 384 rows
A 3.445 -> D 2.843 us (-17.5%); at 1 Mio elements 2589 against 2730 us (-5.1%). The bit gate was
maxrel `0.00e+00` with 0 bad lanes over all arms, so the faster forms are exact.

## Why it fits the hardware and the model

gfx906 is a wave64 part with no matrix cores: `v_pk_fma_f16` at 256 FLOP per instruction is the
widest arithmetic available, there is no packed int8 dot, and the byte-permute table trick has no
consumer without one. In that regime the decode of a 4-bit weight costs the same kind of instruction
as a 3-bit weight, and the only cheap formats are the ones whose decode is a few ALU ops per group -
the IQ codebook arithmetic - while anything that needs a per-group lookup, a wider state or an
emulated matrix tile pays in stall.

The model side reinforces it: the MoE expert kernels run many small GEMVs (8 experts per bundle in
this measurement), so per-call overhead and VGPR pressure matter more than peak throughput, and a
format that raises instruction count per weight raises the whole decode window linearly.

## Results

| project | variant | conditions | result |
|---|---|---|---|
| maya | int8 dot `v_dot4_i32_i8` | 2x MI50, Qwen3.8-Flash-Next IQ3_S, 100% resident, 32k, 125 W | unsupported on gfx906, wrong result (4 instead of 20); int8 path stays fp16 unpack + fdot2 |
| maya | Q3_K_XL UD mix vs IQ3_S | same layout, two rounds | 646.4 / 34.50 t/s against 662.8 / 35.05 t/s; 2.5% slower |
| maya | format class decision | same layout | K-quant class loses to codebook class at equal/higher bit rate; IQ3_S stays |
| maya | draft vocabulary restricted to 65,536 of 256K IDs | MTP speculation path | +3.9% per window; not pursued further (MTP out of scope) |
| maya | i4 dot `v_dot8_i32_i4` | vendor figure 85-86 TOPS at ILP4 | not measured (microbench and repack planned) |
| maya | MFMA emulation on VALU | arithmetic | 16x16x16 = 8.192 FLOP against 256 FLOP per instruction, at least 32 instructions per tile |
| maya | rocWMMA 128x128x32 FP16 | gfx906 build | build stops: `Unsupported architecture`; plain GEMM 18.25 TFLOP/s at 4096-cubed (69% of 26.5) |
| maya | GEMM without rocWMMA | 2048-cubed / 512-cubed / 128x128x32 | 17.24 / 7.81 / 0.10 TFLOP/s |
| maya | WHT N=256 | three wave64 forms, ISA count | A 263 instr / 19 VGPR / 40 bpermute, B 187 / 19 / 24, D 151 / 16 / 4 bpermute + 12 swizzle + 8 dpp |
| maya | WHT timings | 24 / 384 rows / 1 Mio elements | 3.007 / 2.790 / 2.783 us at 24 rows (B-A -7.2%, 74% start floor); 3.445 -> 2.843 us at 384 (-17.5%); 2589 vs 2730 us at 1 Mio (-5.1%) |
| maya | LUT vs arithmetic decode | one 4096x2048 matrix, 8 experts, 25 rounds | IQ2_S 73.4 us / 292.7 GB/s / 1.094 ns per weight; IQ4_XS 112.5 / 317.0 / 1.676; HLUT4 316.6 / 109.3 / 4.72; HLUT4 + LDS 359.0 / 96.4 / 5.35 |

## Tradeoffs and pitfalls

- **A wrong instruction is not a slow instruction.** The int8 dot returned `4` instead of `20` before
  any timing was taken. Check one vector against a known result before building a kernel around an
  instruction the ISA reference lists but the part does not implement.
- **Bytes do not predict time on this card.** In the byte-matched comparison IQ2_S is faster than
  HLUT4 on the same matrix because it decodes arithmetically. A format comparison that only counts
  bpw will pick the LUT every time.
- **Stall is the hidden term.** The LUT arm's 3.460 ns of stall per weight is 73% of its cost; an ISA
  census alone (0.594 ns of instructions) would have predicted a much smaller loss.
- **The class effect can outrank the bit effect.** A larger, higher-bit K-quant pack lost 2.5% to a
  smaller codebook pack; budget the decoder class before the bit rate.
- **"Just add tensor cores" is a compile-time no.** rocWMMA refuses gfx906 at build time, and the
  emulated tile needs at least 32 instructions per 16x16x16 at full VALU occupancy. Neither is a
  tuning problem.
- **Wave32 source ported to wave64 changes the instruction count.** The WHT wave64 form cut the count
  from 263 to 151 and gained 17.5% at 384 rows, but at 24 rows 74% of the time was the start floor,
  so the same win is invisible in small-batch probes.
- **Pending is not a result.** The i4 dot is recorded as unmeasured; the vendor TOPS figure is not a
  decode speed and is not used as one here.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [mw00/project-maya](<https://github.com/mw00/project-maya>)

## Related techniques

- [Lookup-free small-codebook decode via byte permute (prmt / v_perm)](<./byte-permute-register-lut-decode.md>)
- [Survey of 1.5-2.5 bpw weight formats for batch-1 MoE GEMV](<./low-bit-format-survey-batch1-gemv.md>)
- [EXL3 / QTIP bitshift trellis quantization (mul1 codebook + Hadamard-128)](<./exl3-qtip-trellis-quant.md>)
- [ggml IQ1_S/IQ2 lattice codebook expert formats and decode kernels](<./ggml-iq-codebook-expert-kernels.md>)
- [ik_llama.cpp KT trellis types (IQ1_KT/IQ2_KT/IQ3_KT)](<./ik-llama-kt-trellis-types.md>)
- [Two blocks per CU on the gate/up expert kernel by moving a cold branch out, not by a declared wave count](<../moe/gate-up-minimum-waves-gfx906.md>)
- [RAM-tier fetch cost on gfx906 (host-computed misses, per-token round trips, RAM-disk pack)](<../offload-memory/ram-tier-fetch-cost-gfx906.md>)

<!-- END GENERATED REFERENCES -->
