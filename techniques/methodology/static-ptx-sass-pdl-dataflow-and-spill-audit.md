---
id: static-ptx-sass-pdl-dataflow-and-spill-audit
name: Static PTX + SASS/ELF register-spill and Blackwell PDL (ACQBULK / .CONSTANT) dataflow audit
category: methodology
secondary_categories:
  - low-level-gpu
  - launch-fusion
summary: "Verify compiled CUDA kernels directly on post-ptxas SASS/ELF cubins and PTX (laminar audit): parse ELF EIATTR_PARAM_CBANK (0x160 on Ampere/Ada, 0x380 on Hopper/Blackwell), EIATTR_REGCOUNT, and EIATTR_FRAME_SIZE; reject any local spills (frame=0B, spills=0B, SASS LDL=0 / STL=0) while distinguishing zero-spill CALL-guarded libdevice ABI frames; build the exact SASS CFG to ACQBULK (griddepcontrol.wait) and trace every global load backwards through registers, stack slots, LOP3/ULOP3 predicates, and c[0x0] parameter offsets back to named pointer parameters and struct fields, enforcing zero mutable loads before ACQBULK and zero non-coherent .CONSTANT (ld.global.nc) reads of mutable buffers."
hardware:
  - NVIDIA GeForce RTX 5090 (sm_120a)
  - NVIDIA GeForce RTX 4090 (sm_89)
  - NVIDIA GeForce RTX 3090 (sm_86)
  - NVIDIA A100 (sm_80)
  - NVIDIA H100 NVL (sm_90a)
  - NVIDIA GeForce RTX 2080 Ti (sm_75)
  - NVIDIA DGX Spark (GB10, sm_121a)
hardware_features:
  - Blackwell / Hopper Programmatic Dependent Launch (SASS ACQBULK / PREEXIT)
  - ELF EIATTR_PARAM_CBANK, EIATTR_REGCOUNT, EIATTR_FRAME_SIZE, EIATTR_MIN_STACK_SIZE
  - cuobjdump SASS disassembly and nvcc -Xptxas=-v
  - non-coherent read-only cache (.CONSTANT / ld.global.nc)
model_features:
  - PDL-chained batch-1 decode and speculative verify kernels
  - DSL-emitted / JIT-compiled multi-architecture CUDA kernels
models:
  - Qwen4-35B-A3B
  - Mistral-5-Nano-95B-A7B
  - Muse-Glimmer-1.5-30B
bottleneck: quality
projects:
  - project: other:laminar
    status: default
    date: 2026-12-20
    result: "CUDA 13.5 (V13.5.37) on NVIDIA GeForce RTX 5090 (sm_120a): laminar audit verified 0 violations across all 7 qwen4_decode.lam kernels (regs 32-107, frame=0B, local=0B, spills=0B, LDL=0, STL=0, ACQBULK pre_loads=0-40 traced strictly to read-only weights) and 100% of 88 emitted GEMM/GEMV kernels across sm_75/sm_80/sm_86/sm_89/sm_90a/sm_120a (0 B stack frames, 0 B spill stores/loads)."
  - project: other:siphon
    status: default
    date: 2026-12-18
    result: "Qwen4-35B-A3B full kernel suite on RTX 5090 (sm_120a) and RTX 4090 (sm_89): 213/213 audited kernels passed with 0 PDL dataflow failures and STACK:0 LOCAL:0 register spills; also caught a 28 B local spill in BlockIr RoPE lowering that was fixed by emitting hardware SFU __sinf/__cosf."
lineage:
  origin: "Builds on NVIDIA's Programmatic Dependent Launch specification and lessons from Hopper/Blackwell PDL race audits (such as bobrenjc93's pre-wait LDG baseline check in async-pdl-race-bug-classes); the combined Rust PTX + SASS CFG backwards pointer-origin dataflow verifier, ELF parameter-cbank decoder, and zero-spill/ABI-frame policy checker are original to Laminar (laminar audit) and Siphon."
  credit:
    - "Laminar and Siphon contributors"
    - "NVIDIA (CUDA PDL and cuobjdump ELF metadata)"
  source_urls:
    - https://github.com/hxyulin/laminar
    - https://github.com/hxyulin/siphon-engine
    - https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/programmatic-dependent-launch.html
  confidence: high
related:
  - async-pdl-race-bug-classes
  - pdl-trigger-wait-placement
  - pdl-weight-preload-before-wait
  - pdl-library-kernel-coverage
  - launch-bounds-register-cap-occupancy
  - stop-ptxas-load-reordering
---

## What it does

Under Programmatic Dependent Launch (PDL), source-level ordering in CUDA C++ does not guarantee machine-code safety: `ptxas` routinely hoists global loads above `griddepcontrol.wait` (`ACQBULK`) or routes `const __restrict__` pointer reads through the non-coherent texture/constant cache (`LDG.E.CONSTANT` / `ld.global.nc`), producing subtle first-replay or CUDA-graph race bugs that pass eager unit tests. Likewise, subtle template or compiler-version shifts can silently introduce local-memory register spills (`LDL`/`STL`) that collapse decode bandwidth.

**Static PTX + SASS/ELF PDL Dataflow & Spill Auditing (`laminar audit`)** replaces fragile manual disassembly and heuristic load-count baselines with an automated, compiler-integrated static verifier that inspects both PTX (post-NVRTC/`nvcc --ptx`) and ground-truth SASS + ELF cubin metadata (`cuobjdump --dump-sass` + `--dump-elf`):

1. **Zero-spill and register-budget enforcement:** Fails CI or kernel emission on any nonzero `ptxas` spill bytes, ELF `EIATTR_FRAME_SIZE` / `EIATTR_MIN_STACK_SIZE`, PTX `.local` / `ld.local` / `st.local`, or SASS `LDL`/`STL` instructions (reporting exact PC addresses), while optionally distinguishing zero-spill (`LOCAL:0`) `CALL`-guarded libdevice ABI stack frames.
2. **Exact SASS CFG + backwards pointer-origin PDL safety check:** Proves that **every** global load reachable before `ACQBULK` reads exclusively read-only weight/constant/address-table parameters, and that **no** `.CONSTANT` / `ld.global.nc` load anywhere in the kernel reads a mutable activation or scratch buffer.

## How it works

1. **ELF parameter layout extraction:** Parse `EIATTR_PARAM_CBANK` per kernel to determine the architecture-specific constant-bank-0 base offset (`0x160` on Ampere/Ada `sm_80..89`, `0x380` on Hopper/Blackwell `sm_90a..121a`), plus `EIATTR_REGCOUNT`, `EIATTR_FRAME_SIZE`, and `EIATTR_MIN_STACK_SIZE`. Map each byte offset in `c[0x0][base + off]` back to its named kernel parameter (or struct pointer field inside by-value segment structs), automatically marking parameters declared `ArgRole::ReadOnlyWeight` in `.lam` contracts (or listed in a JSON `AuditConfig`) as immutable.
2. **SASS CFG and `pre_wait` reachability:** Parse basic blocks, branch targets, and `ACQBULK` (`griddepcontrol.wait`) instructions from `cuobjdump --dump-sass`. Compute which basic blocks and instruction PCs are reachable from kernel entry without crossing `ACQBULK` (treating conditional branches that jump strictly around `ACQBULK` as wait-guarded under `assume_pdl`).
3. **Backwards address-origin dataflow:** For every global memory op (`LDG`, `LD`, `LDGSTS`, `ATOMG`, `ATOM`, `RED`, `REDG`, `LDGMC`, `UBLKCP`, `UTMALDG`), trace its base address register backwards across reaching register definitions, uniform registers (`UR*`), stack slots (`STL`/`LDL`), `LOP3`/`ULOP3` predicate destinations, `MOV`/`SEL` immediate index folding, and `c[0x0][...]` parameter loads to recover the exact set of source kernel parameter(s) or struct pointer fields.
4. **Two hard PDL invariants + spill gate:**
   - **Check 1 (Pre-wait load safety):** Any global load reachable before `ACQBULK` whose recovered parameter origin includes a mutable (non-read-only) parameter — or an unresolved/ambiguous origin — fails the audit with the exact SASS PC and parameter name.
   - **Check 2 (Non-coherent `.CONSTANT` safety):** Any `LDG.*.CONSTANT` (SASS) or `ld.global.nc` (PTX) anywhere in the kernel targeting a mutable parameter fails the audit, preventing stale L1 reads across PDL boundaries.
   - **Check 3 (Spill & stack gate):** Any `spill_stores + spill_loads > max_spills` (default `0`), `frame_size > max_stack` (default `0`), or SASS `LDL`/`STL` instruction fails with exact PC addresses.

## Results

### Live CUDA 13.5 (`V13.5.37`) RTX 5090 (`sm_120a`) audit of `stdlib/qwen4_decode.lam`

| Audited Kernel (`cuda-sm120a`) | Regs | SMEM | Frame / Spills | SASS `LDL`/`STL` | SASS `LDG` | `ACQBULK` (`pre_loads`) | Verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| `qwen4_nvfp4_gemv_k2048` | 98 | 1,024 B | 0 B / 0 B | 0 / 0 | 95 | 1 (`8` read-only weight loads) | PASS |
| `qwen4_nvfp4_gate_up_swiglu` | 107 | 1,024 B | 0 B / 0 B | 0 / 0 | 100 | 1 (`8` read-only weight loads) | PASS |
| `qwen4_experts_gate_up_nvfp4_decode` | 77 | 0 B | 0 B / 0 B | 0 / 0 | 30 | 1 (`0`) | PASS |
| `qwen4_experts_down_combine_nvfp4_decode` | 96 | 0 B | 0 B / 0 B | 0 / 0 | 69 | 2 (`40` read-only weight loads) | PASS |
| `qwen4_rms_norm_quant_mxfp8` | 32 | 1,056 B | 0 B / 0 B | 0 / 0 | 64 | 1 (`0`) | PASS |
| `qwen4_moe_down_combine_nvfp4` | 60 | 0 B | 0 B / 0 B | 0 / 0 | 150 | 1 (`0`) | PASS |
| `qwen4_qsa_decode_splitkv` | 64 | 9,280 B | 0 B / 0 B | 0 / 0 | 13 | 0 (`no_pdl_wait`) | PASS |

### Fleet-wide audit coverage (Siphon + Laminar)

- **Qwen4-35B-A3B full kernel suite (`sm_120a` RTX 5090 and `sm_89` RTX 4090):** `213/213` kernels pass with `0` PDL violations and `STACK:0 LOCAL:0` spills.
- **Laminar 6-architecture GEMM & decode GEMV suite (`sm_75`, `sm_80`, `sm_86`, `sm_89`, `sm_90a`, `sm_120a`):** `88/88` kernels (`9 + 12 + 12 + 18 + 18 + 19`) verified at `0 B` stack frames and `0 B` spill stores/loads via `nvcc -Xptxas=-v`.
- **Real compiler regressions caught:** Caught a silent `28 B` local stack spill in `BlockIr` CUDA RoPE lowering (caused by calling libdevice `sinf`/`cosf` instead of hardware SFU `__sinf`/`__cosf`) and caught register-indexed parameter loads in PDL prologues before deployment.

## Tradeoffs and pitfalls

- **Architecture-dependent parameter bank offsets:** Hardcoding `0x160` (Ampere/Ada) breaks on Hopper/Blackwell (`0x380`). Always parse `EIATTR_PARAM_CBANK` from the ELF cubin per kernel rather than assuming a fixed offset.
- **Indirect pointer tables and by-value structs:** Batched kernels often pass pointer tables or structs containing both read-only weight pointers and mutable output pointers. Without modeling struct byte strides/field offsets (`StructFieldLayout`) and whitelisted host-written address tables, backwards dataflow either produces false positives or misses mutable fields inside the same struct.
- **Distinguish ABI call frames from spills carefully:** A non-inlined libdevice math call can allocate a `CALL`-guarded ABI frame even with `0 B` spills (`LOCAL:0`). Flagging all nonzero frames by default (`--strict-abi-frame`) catches accidental non-inlined calls like `sinf`/`cosf` that hurt register pressure and occupancy.
- **Static dataflow complements, not replaces, proxy-fence verification:** Checking `ACQBULK` and `.CONSTANT` prevents PDL hoist and stale-L1 bugs, but shared-memory TMA/generic WAR hazards (`fence.proxy.async`) require separate CTA barrier-epoch analysis (`--check-shared-races`) and multi-replay CUDA-graph soak testing.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [hxyulin/laminar](<https://github.com/hxyulin/laminar>)
- [hxyulin/siphon-engine](<https://github.com/hxyulin/siphon-engine>)
- [4.5. Programmatic Dependent Launch and Synchronization — CUDA Programming Guide](<https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/programmatic-dependent-launch.html>)

## Related techniques

- [Async/PDL race bug classes that pass weak judges](<../low-level-gpu/async-pdl-race-bug-classes.md>)
- [PDL trigger and wait placement rules](<../launch-fusion/pdl-trigger-wait-placement.md>)
- [PDL: stream the consumer's weights before griddepcontrol.wait](<../launch-fusion/pdl-weight-preload-before-wait.md>)
- [PDL coverage for library and glue kernels (cuBLASLt, JIT norms)](<../launch-fusion/pdl-library-kernel-coverage.md>)
- [Register caps and smaller per-warp work to raise occupancy class](<../low-level-gpu/launch-bounds-register-cap-occupancy.md>)
- [Stopping ptxas from sinking or reordering prefetch loads](<../low-level-gpu/stop-ptxas-load-reordering.md>)

<!-- END GENERATED REFERENCES -->
