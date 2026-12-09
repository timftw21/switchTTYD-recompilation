# Common utility correctness audit

The review covered all 17 files in `src/common` and traced their use in installation, settings, diagnostics, memory-budget checks and guest timing. The reference game was Paper Mario: The Thousand-Year Door 1.0.1.

| Area | Files reviewed |
|---|---|
| Bytes, paths and file I/O | `bytes.h`, `bytes.cpp`, `file.h`, `file.cpp` |
| JSON | `json.h`, `json.cpp`, `json_read.h`, `json_read.cpp` |
| Cryptography and CPU feature selection | `aes.h`, `aes.cpp`, `sha256.h`, `sha256.cpp`, `cpu.h`, `cpu.cpp` |
| Memory and time | `memory.h`, `memory.cpp`, `time_scale.h` |

## Findings and repairs

| Area | Finding and repair |
|---|---|
| JSON numbers and strings | The reader accepted leading zeros, a decimal point without a following digit, malformed UTF-8 and isolated low surrogates. It now checks the number grammar and Unicode scalar boundaries. Valid surrogate pairs still decode to UTF-8. [RFC 8259](https://www.rfc-editor.org/rfc/rfc8259) · [RFC 3629](https://www.rfc-editor.org/rfc/rfc3629) |
| JSON document state | The writer could close an object with a missing value, append a second root or return an unfinished document. It now detects those states and produces valid JSON strings even when diagnostics contain malformed bytes. The reader publishes a new tree only after the complete document succeeds, clears old errors on success and handles CR, LF and CRLF in diagnostics. The 64-container limit also applies to empty containers. |
| JSON portability | The recursive object-member type failed to compile with Clang and GNU's C++ library. An explicitly declared member type preserves the order and values of object members on both platforms. |
| Hashing and crypto | Finalizing SHA-256 modified the accumulated state. A repeated digest or a subsequent update gave the wrong result. Finalization now pads a local copy of the state. Empty updates are safe, length accounting respects SHA-256's 64-bit bit count, and hardware selection is safe during initialization and concurrent hashing. XTS rejects an empty sector. The AES round functions, CTR byte order and CPU feature checks passed inspection and execution checks. [NIST Secure Hash Standard](https://csrc.nist.gov/pubs/fips/180-4/upd1/final) · [NIST block cipher modes](https://csrc.nist.gov/pubs/sp/800/38/a/final) · [Switch NCA sector format](https://switchbrew.org/wiki/NCA) |
| File and byte handling | A failed Linux file-size query leaked its descriptor, an interrupted positional read failed prematurely, and opening a special file could block. The file reader closes on failure, retries interrupted reads and checks for a regular file. Both platforms reject a write after close and file paths with an embedded NUL. Invalid native filenames can be displayed in diagnostics. Checked byte helpers also handle empty input, hex-output length and the singular byte label. [POSIX positional reads](https://man7.org/linux/man-pages/man2/pread.2.html) · [Windows positional reads](https://learn.microsoft.com/en-us/windows/win32/api/fileapi/nf-fileapi-readfile) |
| Memory | Windows classified execute-only pages as readable. The query now checks the actual read permissions. Linux reported peak virtual address space as peak private memory, so reserving the guest arena could fail a budget check before those pages were used. Linux now reports anonymous resident plus swapped bytes for current private usage and uses the kernel's peak resident size for the budget. Host accounting deducts device memory only on Windows. [Windows page protections](https://learn.microsoft.com/en-us/windows/win32/memory/memory-protection-constants) · [Linux process counters](https://www.man7.org/linux/man-pages/man5/proc_pid_status.5.html) |
| Guest time | Slow scales could wrap a long timeout, fast scales could round a positive wait down to zero, and a large scaled clock could move backwards on overflow. Conversions now round waits upward and saturate at the representable limit. Timed waits measure elapsed time without overflowing a deadline. Each run sets its scale before starting audio, including a return to 1×. The command rejects malformed and nonfinite scale arguments. |

## Verification

| Check | Result |
|---|---|
| Local base and update NSPs | `ttyd-tool verify` passed for both packages and all six content entries. All five extracted ExeFS files independently matched the supported target's SHA-256 digests. |
| Independent JSON corpus | The reader accepted all 95 required-valid inputs and rejected all 188 required-invalid inputs. It accepted 3 of the 35 inputs for which the suite permits either outcome. Fixture bytes were verified against the pinned Git objects. [JSONTestSuite revision 1ef36fa](https://github.com/nst/JSONTestSuite/tree/1ef36fa01286573e846ac449e8683f8833c5b26a/test_parsing) |
| Focused native checks | All 548 Windows checks and all 561 Linux checks passed. Windows checked SHA-256 against Windows CNG. Linux checked SHA-256 and 16 XTS sector cases against OpenSSL. Both checked CTR against the NIST vector, hashing across block boundaries, UTF-8, file offsets, concurrent reads and clock arithmetic. Linux also injected interrupted reads and a failing file-size query, and reserved 256 GiB without committing it. |
| Compiler checks | The Clang static analyzer completed all eight implementation files on both platforms without diagnostics. The Linux execution checks ran under AddressSanitizer and UndefinedBehaviorSanitizer. |
| Windows release | All 248 self-tests passed. The boot plan passed its memory budget. The CPU suite passed 142,607 smoke cases, 1,229,856 instruction cases and 24,563 whole-function cases. |
| End-to-end timing | Headless runs presented 120 frames at 0.5×, 120 at 2× and 700 at 1×. All three stopped with `frames_done`. |

Windows verification used the full release build with Clang 23.1.6. Linux verification compiled and executed the common utilities under WSL2 with Clang 19 and libstdc++ 13. It did not include a full Linux game build or playthrough. Host-region lookup remains a Windows-only diagnostic. Linux reports zero for the unavailable peak-private-commit counter and reports its measured resident peak separately.
