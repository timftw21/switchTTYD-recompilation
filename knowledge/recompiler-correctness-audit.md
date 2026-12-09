# Recompiler correctness audit

Paper Mario: The Thousand-Year Door 1.0.1 · Windows x64 · source revision `2fa4caf` plus the audit changes

The review covered all 25 implementation files and 17 headers in `src/recompiler`. The local base and update packages passed `ttyd-tool verify`. All five extracted ExeFS files matched the SHA-256 digests recorded for the supported target. The package supplies the actual instruction words, relocations and exception tables. LLVM supplies an independent decoder and Unicorn supplies an independent execution reference.

## Review coverage

| Area | Files |
|---|---|
| Instruction decoding, printing and comparison | `a64.cpp`, `a64.h`, `a64_internal.h`, `a64_simd.cpp`, `a64_text.cpp`, `a64_selftest.cpp`, `a64_selftest.h`, `disasm.cpp`, `disasm.h`, `decode_check.cpp`, `decode_check.h`, `census.cpp`, `census.h` |
| Executable loading and linking | `lz4.cpp`, `lz4.h`, `nso.cpp`, `nso.h`, `link.cpp`, `link.h`, `plt.cpp` |
| Function discovery, control flow and hints | `analysis.cpp`, `analysis.h`, `analysis_internal.h`, `discover.cpp`, `branch.cpp`, `constflow.cpp`, `eval.h`, `accounting.cpp`, `hints.cpp`, `hints.h` |
| Native code and test generation | `emit.h`, `emit_internal.h`, `emit_program.cpp`, `emit_function.cpp`, `emit_int.cpp`, `emit_fp.cpp`, `emit_tests.cpp` |
| Commands and reports | `recompile.cpp`, `recompile.h`, `inspect.cpp`, `analysis_report.cpp`, `analysis_report.h` |

## Findings and repairs

| Finding | Repair |
|---|---|
| The operand census grouped different vector shapes together, so an instruction form could pass with only one width sampled. | Preserve the element size and lane count, and strip disassembler comments before grouping. Rebuild the instruction tests from those groups. Census workers propagate failures to the command. |
| A valid unprivileged load could be rejected when its base and destination were the same register. | Limit the base-overlap check to instructions that write back their address. Add a same-register case to the existing decoder self-test. [Arm LDTR](https://www.scs.stanford.edu/~zyedidia/arm64/ldtr.html) |
| Discarding or overwriting a register result could also discard a memory read, a conditional store, a compare-and-swap or a floating-point conversion exception. | Keep guest reads observable at any alignment, perform indexed writeback after the memory operation, and retain side effects when the destination or status register is WZR or XZR. Preserve alignment faults and use the ordering required by each atomic form. [Arm STXR](https://www.scs.stanford.edu/~zyedidia/arm64/stxr.html) · [Arm LDAR](https://www.scs.stanford.edu/~zyedidia/arm64/ldar.html) · [Arm SWP](https://www.scs.stanford.edu/~zyedidia/arm64/swp.html) |
| Dead NZCV results could suppress floating-point exceptions. Inactive SIMD lanes could raise exceptions that the guest never requested. | Retain the conditional comparison and its exception behavior when the following instruction overwrites NZCV. Detect signalling NaNs explicitly. Restrict reciprocal estimates and indexed multiply inputs to active lanes, and clear the unused input of scalar round-to-odd narrowing. [Arm FCCMPE](https://www.scs.stanford.edu/~zyedidia/arm64/fccmpe_float.html) · [Arm FRECPE](https://www.scs.stanford.edu/~zyedidia/arm64/frecpe_advsimd.html) |
| A translated return could ignore the guest target. Some indirect branches, local labels, import stubs and native fall-through edges lost control flow or register effects. | Compare returns with the incoming link address, check predicted indirect targets at execution, and emit local branches or verified dispatch as appropriate. Preserve import scratch registers and the link register on stopping paths. Follow stub chains with cycle detection. Make flags available to native patch points. [Arm RET](https://www.scs.stanford.edu/~zyedidia/arm64/ret.html) |
| Branch analysis could equate unrelated unknown values or repeated memory reads, reuse flags after an instruction changed them, or prove an index bound at the wrong register width. | Track distinct unknown writes, invalidate state across calls and supervisor calls, preserve register width in bounds proofs, and recheck recovered tables against the final graph. Check hint ranges and sizes before use. Recognize the atomic capability check inside its entry block and invalidate overwritten registers. |
| Malformed module metadata could wrap segment arithmetic, let a variable-length integer overflow, or read past its unwind or relocation record. A requested hash check could be skipped. | Validate segment, symbol, string, relocation and unwind bounds. Honor mandatory segment hashes, decode relative and indirect unwind pointers within the enclosing record, and check the module identifiers for all three link inputs. [NSO0 layout](https://switchbrew.org/w/index.php?mobileaction=toggle_view_desktop&title=NSO0) · [GCC unwind pointer reader](https://github.com/gcc-mirror/gcc/blob/master/libgcc/unwind-pe.h) |
| A hidden or local definition could resolve another module's import. Absolute symbols could receive an extra module base. | Apply binding and visibility when selecting providers, preserve absolute values and check relocation destinations before access. [ELF symbol binding and visibility](https://gabi.xinuos.com/elf/05-symtab.html) · [AArch64 ELF ABI](https://github.com/ARM-software/abi-aa/blob/main/aaelf64/aaelf64.rst) |
| Test qualification, generation results and inspection could disagree with the translated program. The 64-bit carry builtin also used the wrong output pointer type on LP64 hosts. | Follow test callees and fall-through edges consistently, include analysis and generation failures in the command result, and limit stale-source removal to files marked by the generator. Inspect guest addresses and zero-filled BSS correctly, validate report columns, and use Clang's specified carry type. [Clang multiprecision arithmetic builtins](https://clang.llvm.org/docs/LanguageExtensions.html#multiprecision-arithmetic-builtins) |

## Game evidence

The full decoder check compared 5,217,672 text words across `rtld`, `main`, `subsdk0` and `sdk`. LLVM and the project decoder reported zero missing, extra or mismatched words under the command's Cortex-A57 and later-ISA rules. Aliases for uncommon named system registers are checked against the packed field and general register. LLVM-C does not expose an independent name-to-encoding table for those aliases.

Analysis found 73,709 functions and 1,596 jump tables across the two translated modules. It accounted for every text word and found no unresolved indirect branches, reachable undecodable instructions or reachable unpredictable instructions. Code generation emitted all 4,320,685 instructions assigned to translated bodies across 534 shards. The reachable census, which includes native replacements, counted 4,323,139 instructions. The analyzer identified a selecting branch for each of the 100 SDK functions containing later-ISA atomics.

One intermediate repair truncated the switch in the SDK's `GetDetailedTimingStereoMode`. The whole-function check reached the missing case. A targeted read of its 34-byte table showed that indices 2 through 31 point to an empty label at the end of the function, with valid cases at indices 32 and 33. The final analysis retains that end label as a hole and continues through both remaining cases. A temporary verification build of `ttyd-tool` selected this function explicitly and compared every possible byte argument, 0 through 255, against Unicorn. All 256 results and flags matched.

## Focused checks

Twenty-one execution checks passed against optimized C++ emitted from small AArch64 instruction sequences. They exercised faults from discarded and overwritten loads, unaligned vector loads, pair loads that overwrite the base register, exclusive stores with a discarded status, compare-and-swap, returns through an alternate register, dead floating-point comparisons, inactive SIMD lanes and integer carry. The generated 64-bit carry function also passed a Clang syntax check for x86-64 Linux, where `unsigned long` is 64 bits.

Additional fixtures exercised mandatory NSO hashes, segment overflow, ELF symbol visibility and absolute addresses, malformed hints, independent symbolic loads, the reachable-unpredictable gate and stale generated-file removal. The atomic checks also inspected the emitted memory orders for compare-and-swap with each operand in the zero register. The compare register determines acquire semantics, and a failed comparison still performs the load. [Arm CAS](https://www.scs.stanford.edu/~zyedidia/arm64/cas.html)

## Verification

| Windows release check | Result |
|---|---|
| Clang static analyzer | Completed all 25 implementation files with zero diagnostics. |
| `selftest` | All 248 checks passed. |
| `cpu --smoke` | 142,607 cases, zero mismatches. |
| `cpu --unicorn` | 1,229,856 instruction cases across 1,496 forms and 9,125 encodings. Zero result or flag mismatches, skipped cases or waived flag differences. Coverage increased by 134 forms and 90,352 cases from the pre-audit run. |
| `cpu --unicorn-functions` | 24,563 completed cases across 3,206 functions, including 159,695 comparisons of stores to global memory. Zero result or flag mismatches and zero unexpected writes. |
| `inspect` | Both a guest address and its module offset produced the expected five zero-filled words in BSS. |
| `run --headless --frames 700 --seconds 90 --skippable-opening off` | The game presented 700 frames and stopped with `frames_done`. |
| Repeat generation | A second generation changed zero files across 145 test-generation outputs and 574 program-generation outputs. |

The instruction oracle excludes three forms for the supported game. They read the platform counter, make supervisor calls or trigger the undefined-instruction trap. Later-ISA atomics are outside the Cortex-A57 instruction sample. The whole-function suite selected 3,991 functions. Unicorn discarded 23,225 generated inputs that faulted or violated alignment, 80 inputs reached its instruction limit and two selected entries had native replacements.

The analysis also lists 1,653 exception landing pads, three relocated pointers outside functions, four misaligned pointers into text and two ranges of decodable words inside unwind records that no known function entry reaches. These are recorded separately from unresolved control flow. Runtime verification covered Windows startup. Full-game playthroughs, exception unwinding and a complete Linux build were outside the checks performed.
