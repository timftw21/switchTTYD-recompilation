# System and audio correctness audit

November 29, 2026 · Paper Mario: The Thousand-Year Door 1.0.1 · Windows working tree based on `a72c881`

Reviewed all **48 files** in `src/system` and `src/audio`. All **39 findings are repaired**. Items 01–06 were addressed first. The table records the checks performed on the repaired code, including which failure paths were exercised directly.

## Repairs and verification

| Finding | Repair verification |
| --- | --- |
| 01 | Windows denied the directory rename for each recovery candidate in turn. Both candidates survived the failed attempt and were promoted after the deny handle closed. [Source](../src/system/save_tree.cpp#L243) |
| 02 | A missing import source left the previous committed file intact. The overlap check also rejected importing the committed tree into itself. [Source](../src/system/save_tree.cpp#L195) |
| 03 | Normal names passed. The component check rejected a reserved Windows device name, and the directory guard refused an existing junction. Save opens and recursive copies check their host handles. [Source](../src/system/bind_fs.cpp#L351) |
| 04 | Grew a 2 MiB heap to 4 MiB after protecting a 4 KiB page. The guest query and Windows both continued to report read-only access. [Source](../src/system/memory.cpp#L231) |
| 05 | Tested owner permissions None, Read and ReadWrite. Writes were visible between permitted views, the owner recovered full access after release, and a former stack mapping could be reused. A Linux probe also verified shared writes and zeroed pages on reuse. [Source](../src/system/memory.cpp#L446) |
| 06 | Held a sink callback open while another thread detached it. Detach waited for the callback to return before completing. [Source](../src/system/bind_audio.cpp#L904) |
| 07 | Created a file, unmounted without committing and remounted. The file disappeared and journal usage returned to zero. [Source](../src/system/bind_fs.cpp#L603) |
| 08 | A disposable file with a closed host descriptor made explicit flush, flush-on-write and commit each return an error. The committed file survived. [Source](../src/system/bind_fs.cpp#L896) |
| 09 | Forced resize and write failures against a disposable file. Journal use stayed at zero and the committed length stayed at 4 KiB. Reviewed partial writes and create rollback separately. [Source](../src/system/bind_fs.cpp#L444) |
| 10 | A Linux commit with a nested directory succeeded. The Linux probe observed directory syncs, injected a directory-sync I/O error into a settings replacement, verified the failure reached the caller, and retried successfully. [Source](../src/system/save_tree.cpp#L215) |
| 11 | Both a settings replacement and a save commit succeeded below a Japanese Windows directory name. [Source](../src/system/save_tree.cpp#L137) |
| 12 | Created and closed 80 consecutive unstarted threads. Their TLS slots were reused. The thread-limit suite still stopped at its limit with live threads. [Source](../src/system/threads.cpp#L165) |
| 13 | Two callers raced to start one thread. One started it, one received InvalidState, and the worker executed once. [Source](../src/system/threads.cpp#L109) |
| 14 | Raised a blocked waiter’s priority. The owner inherited it, handoff selected the promoted waiter first, equal-priority waiters retained arrival order, and the owner recovered its base priority. [Source](../src/system/sync.cpp#L36) |
| 15 | Restricted a thread with no preferred core to core 2. The processor and affinity queries agreed. Reviewed the single-bit mask set on creation and default-core selection. [Source](../src/system/threads.cpp#L144) |
| 16 | The event-pair suite checked signaling, clearing and waiting with both halves. A separate probe verified that an event cannot supply a process ID. Reviewed the waitable-object type checks. [Source](../src/system/sync.cpp#L304) |
| 17 | A ready event and a zero timeout each took precedence over pending cancellation. The next blocking wait consumed it once. Reviewed the guard against overwriting a selected wake. [Source](../src/system/sync.cpp#L341) |
| 18 | A mapped stack alias left the usage total unchanged. A physical allocation over the remaining budget failed without changing usage. Mapping and releasing one physical page changed usage by exactly one page. [Source](../src/system/memory.cpp#L357) |
| 19 | Queried a backed TLS page, an unused neighbor and an address above the 39-bit limit. The inaccessible interval covered the queried address. TLS allocation also leaves an existing transfer view intact. [Source](../src/system/memory.cpp#L253) |
| 20 | On Linux, asking for CPU time before publishing a host thread handle returned zero. [Source](../src/system/host.cpp#L164) |
| 21 | The hang report identified a blocked synchronization wait, its last SVC and a two-frame backtrace. Reviewed the epoch check that pairs a running thread’s published caller and site. [Source](../src/system/boot.cpp#L240) |
| 22 | The native completion signal leaves guest registers alone. The SDK fixture returned the original buffer addresses in order and reported the played frame count. [Source](../src/system/bind_audio.cpp#L444) |
| 23 | Closed the renderer, started standalone AudioOut, and waited on the guest event before reading each released buffer. All three events arrived on schedule and all three buffers reached the PCM collector. [Source](../src/system/bind_audio.cpp#L406) |
| 24 | A known PCM pair at half device volume produced the expected scaled values. Muting the active device produced zeros. [Source](../src/system/bind_audio.cpp#L261) |
| 25 | Decoded a real VP9 packet and flushed the decoder. Queued output and outstanding input ownership cleared together. Also exercised decode, flush and reporting concurrently. [Source](../src/system/bind_movie.cpp#L582) |
| 26 | Peeked at a packet in a two-track packaged movie, deselected its track, and received a packet from the remaining track. [Source](../src/system/movie.cpp#L480) |
| 27 | Normal end of stream had no read error. An injected FFmpeg I/O error stayed visible through end-of-stream handling. Reviewed the status mapping in all three extractor query bindings. [Source](../src/system/movie.cpp#L420) |
| 28 | Unmapped a range containing one backed and one free page, then unmapped the same free range again. Both calls succeeded and the charge was removed once. [Source](../src/system/memory.cpp#L417) |
| 29 | Changed the host button state after a controller read. The platform suite checked that a repeated sample kept its button bits and that the change appeared in a later sample. [Source](../src/system/bind_hid.cpp#L83) |
| 30 | Reused one extractor for two packaged movies after a peek and again after reaching EOF. The new source started with fresh packet state and supplied new samples. [Source](../src/system/movie.cpp#L440) |
| 31 | Live diagnostics reported the packet and decoded frame from a real movie. Concurrent reports during decode and flush read the published record. Decoder retirement moves its last record under the same statistics lock. [Source](../src/system/bind_movie.cpp#L866) |
| 32 | A changed mutex word returned success even when the previous owner handle was stale. [Source](../src/system/sync.cpp#L124) |
| 33 | Repeatedly woke a 30 ms event wait without setting the event. The wait timed out against its original deadline while wakeups were still being offered. [Source](../src/system/sync.cpp#L420) |
| 34 | While a stop was executing host shutdown, a second thread requested a different stop. The process produced one teardown and retained the first reason in the report. [Source](../src/system/boot.cpp#L306) |
| 35 | Measured the run’s played-frame total before and after closing an AudioOut. It retained the frames from the closed stream. [Source](../src/system/bind_audio.cpp#L757) |
| 36 | Checked the hash, peak, collected samples, frame count and WAV data against known final PCM. Changing sample rate ended the current WAV capture at the format boundary. [Source](../src/system/bind_audio.cpp#L261) |
| 37 | Rejected February 30 and a timestamp with trailing characters. An offset leap-day timestamp produced the expected Unix time and offset. The platform suite also ran with a nonzero fixed offset. [Source](../src/system/boot.cpp#L457) |
| 38 | Fed a 64 KiB line without a newline. The retained tail stayed bounded and carried the truncation marker. Completing the line preserved the same text. [Source](../src/system/log.cpp#L46) |
| 39 | The input parser rejected non-finite stick and touch coordinates and accepted an ordinary fractional stick position. [Source](../src/system/input.cpp#L223) |

The Windows release build produced both executables. The general self-test passed 211 checks, synchronization passed 69, platform passed 57 and audio passed 47. The graphics and Vulkan suites passed 74 and 64 checks respectively. The memory, thread, CPU and hang suites each produced their expected stop reason. A paced headless boot presented all 700 requested frames. The save fixtures and imported media checks used private test state.

On Windows the arena reserves address space with placeholders, then maps shared pages at the requested guest addresses. The Vulkan suite also checked that writes to these pages were detected. [Windows placeholder allocations](https://learn.microsoft.com/en-us/windows/win32/api/memoryapi/nf-memoryapi-virtualalloc2) · [Windows placeholder release](https://learn.microsoft.com/en-us/windows/win32/api/memoryapi/nf-memoryapi-virtualfree)

The Linux checks ran under WSL with Clang 19 and libc++. They exercised directory durability, error propagation, diagnostics for an unstarted thread, and live shared-memory views. Physical power loss, a physical audio-device teardown and a full Linux game boot remain outside the verification. The original audit observations follow.

## Original audit evidence

### What ran during the audit

| Check | Result |
| --- | --- |
| Local base and update NSPs | Both passed the repository’s package verifier. The symbol index, NACP, NPDM, RomFS index and targeted SDK function ranges provided the game-side reference. The index contains 9,959 files and 455 directories. |
| Windows release self-test | 211 checks passed. |
| Headless system suites | Synchronization 60/60, platform 55/55, audio 45/45. The memory, thread and CPU limit checks and the hang check each exited with their expected reason. |
| Paced Windows boot | Presented all 700 requested frames. Exercised 70 of 134 registered bindings and 25 distinct SVCs, with 475 native file opens and 957 reads. The game mounted its save and issued no save commit. |
| Audio in that boot | Rendered 5,280 quanta, totaling 1,267,200 six-channel frames at 48 kHz. The headless run had no physical output callback or movie AudioOut session. |
| Package media | Streamed the two smallest indexed WebMs, 5,009 and 47,235 bytes. FFmpeg decoded 16 and 31 video frames respectively, with zero decode errors. Both contain VP9 and Opus. The game’s own player selects Vorbis for movie audio, so these checks cover the demuxer and codecs. |
| Independent checks | Used a temporary program linked against the Windows release core for page queries, SVC results, an uncommitted save remount, a Unicode settings path, a same-sample HID update, AudioOut accounting and movie track selection. Used a separate CLI run for the calendar case. Ran all seven audio-ring checks under Linux with Clang 19 and libc++ 19. |

Source traces below identify a violated contract, the relevant call path and a repair or verification condition. The Windows probes used small ordinary inputs and a disposable save. Linux game boot, real power interruption, physical audio-device teardown, hardware parity and gameplay beyond the boot window were outside the executed checks. The 700-frame run completed without a new gameplay crash.

## High priority

### 01. Save recovery can discard the last complete copy

When the committed directory is absent, recovery tries to promote the completed candidate or restore the previous save. It ignores the rename result and then deletes both candidates, the completion marker and the working directory. An I/O or sharing error can therefore turn an interrupted commit into permanent loss. Make recovery return a result, preserve the recoverable copies on failure and stop startup before creating an empty save. Verify both promotion paths with an injected rename failure followed by a successful retry. Source trace.

[save_tree.cpp](../src/system/save_tree.cpp)

### 02. An unsuccessful import can erase the destination save

Import clears the destination before it establishes that the source can be copied. An unavailable source or a partial copy leaves the old destination empty or incomplete. Headless runs normally use their private save directory. Stage the import in a sibling directory, detect source/destination overlap and swap only after the copy succeeds. Source trace through the `--save` entry point.

[bind_fs.cpp](../src/system/bind_fs.cpp) · [boot.cpp](../src/system/boot.cpp)

### 03. Save paths can resolve outside their mount on Windows

Guest path normalization recognizes forward-slash components. The result is later interpreted as a native Windows path, which has additional separator and root forms. Consequently the root check at the guest level does not establish that the final host file is inside the working save. Validate components using the guest path grammar and enforce containment at filesystem access, including reparse points. Source trace. [Windows path rules](https://learn.microsoft.com/en-us/windows/win32/fileio/naming-a-file)

[bind_fs.cpp](../src/system/bind_fs.cpp)

### 04. Heap resizing loses protections on retained pages

A small Windows probe set one 4 KiB page read-only, then grew the heap from 2 to 4 MiB. `QueryMemory` changed its permission from 1 to 3 while `VirtualQuery` still reported read-only. The resize repaints the retained range and can also discard lock attributes. The physical-map overlap path similarly repaints existing pages even when only gaps needed backing. Update only added or removed intervals and check locks before releasing pages. [Mesosphère page table](https://github.com/Atmosphere-NX/Atmosphere/blob/master/libraries/libmesosphere/source/kern_k_page_table_base.cpp)

[memory.cpp](../src/system/memory.cpp)

### 05. Transfer memory ignores the owner’s requested access

Creating a read-permitted transfer object succeeded in the Windows probe. Its owner then had permission 0 and the locked attribute. Both creation and the copy-based mapping force the owner to no access. The reference applies the supplied owner permission and maps the same physical pages, so an owner allowed to read can observe changes while the other mapping is live. Preserve the requested protection and share backing for simultaneously accessible views. The boot used both create and map once. Its transfer permission was not recorded. [Mesosphère transfer memory](https://github.com/Atmosphere-NX/Atmosphere/blob/master/libraries/libmesosphere/source/kern_k_transfer_memory.cpp)

[memory.cpp](../src/system/memory.cpp)

### 06. Audio shutdown can race a callback that still owns the output

The renderer reads the callback and its user pointer from separate atomics. Play shutdown clears the user pointer first, then clears the callback and closes the output. An in-flight callback can receive the cleared pointer or retain an output that teardown has begun closing. Publish the pair together and join or acknowledge in-flight callbacks before retiring the device. The headless boot has no device callback. Source trace through [play shutdown](../src/ui/play_host.cpp) and [the audio sink](../src/ui/audio_output.cpp).

[bind_audio.cpp](../src/system/bind_audio.cpp)

## Medium priority

### 07. Unmounting a save leaves its uncommitted changes active

A private Windows fixture mounted a save, created a file, unmounted without committing, and mounted again. The file was visible on the second mount. Removing the mount name leaves `save.mounted` and the shared working tree live. On the final unmount, discard the transaction and dirty-block set and rebuild from the committed tree on the next mount. [libnx save commit and unmount contract](https://github.com/switchbrew/libnx/blob/master/nx/include/switch/runtime/devices/fs_dev.h)

[bind_fs.cpp](../src/system/bind_fs.cpp)

### 08. Save flush errors are reported as success

Both explicit flush and the flush-on-write option discard the host flush result and return success. Commit also ignores the pre-copy handle flush result. Carry the first writeback error through to the guest, preserving the existing committed save. Source trace through the Windows and Linux return values.

[bind_fs.cpp](../src/system/bind_fs.cpp)

### 09. Failed mutations still consume save journal space

`journal_blocks` publishes dirty blocks before a create, resize or write has succeeded. A failed create can additionally leave the newly created file behind when sizing fails. Later operations can see a smaller journal or an unexpected file after an error. Reserve changes provisionally and reconcile both the file and the journal with the actual result. The supported NACP specifies 4 MiB each for save and journal. Source trace.

[bind_fs.cpp](../src/system/bind_fs.cpp)

### 10. A power loss can undo an acknowledged Linux save

Files and the completion marker are flushed. The directories containing new entries, renames and the marker are never flushed. Atomic visibility of a rename while the system runs does not guarantee that its directory entry survives power loss. Persist directory changes in transaction order, including the final replacement for settings. The normal recovery self-test simulates process interruption, so a power-loss test is still needed. [Linux fsync documentation](https://man7.org/linux/man-pages/man2/fsync.2.html)

[save_tree.cpp](../src/system/save_tree.cpp)

### 11. Unicode Windows paths can prevent settings and save writes

The Windows probe attempted an ordinary settings write below a Japanese directory name. `atomic_write_file` threw during narrow path conversion. The marker and sibling-name helpers perform related narrow round trips. Append suffixes to a native `filesystem::path` and retain native path components end to end. Verify both settings and a committed save under a non-ASCII parent.

[save_tree.cpp](../src/system/save_tree.cpp) · [settings.cpp](../src/system/settings.cpp)

### 12. Thread resources and creation slots outlive their owners

The registry retains a strong reference to every thread. Closing the last handle to an unstarted thread leaves its live-count charge in place. Exited threads retain their TLS and host resources. Windows thread handles never close, and Linux joinable threads are neither joined nor detached. Reclaim the slot and TLS at the correct lifetime boundaries and keep only the diagnostic history required. Source trace. [Windows thread lifetime](https://learn.microsoft.com/en-us/windows/win32/procthread/terminating-a-thread)

[threads.cpp](../src/system/threads.cpp) · [host.cpp](../src/system/host.cpp) · [memory.cpp](../src/system/memory.cpp) · [kernel.cpp](../src/system/kernel.cpp)

### 13. Two callers can start the same guest thread

The created-state check runs under the kernel lock. Host thread creation and handle publication happen after releasing it, and the state remains Created until the new thread runs. Concurrent starts can both pass and execute the same register context. Reserve a starting state under the lock and undo the reservation on host failure. Source trace.

[threads.cpp](../src/system/threads.cpp)

### 14. Changing a priority leaves the mutex queue in the old order

Waiters are sorted only on insertion. Setting a blocked thread’s priority updates a scalar, and lock handoff selects the first saved entry. Contended locks also lack an owner wait chain to inherit and restore priority. Track base and effective priorities, reorder affected waiters and propagate changes through owners. The boot made 5,448 lock and 7,713 unlock arbitration calls. Its normal completion cannot establish handoff order. [Mesosphère thread scheduling](https://github.com/Atmosphere-NX/Atmosphere/blob/master/libraries/libmesosphere/source/kern_k_thread.cpp)

[sync.cpp](../src/system/sync.cpp) · [threads.cpp](../src/system/threads.cpp)

### 15. Affinity queries can report cores the thread cannot use

A thread created on core 2 reported mask 7 in the Windows probe. Its initial mask should be 4. Selecting the process default also sets every permitted bit. With no preferred core the processor query always returns zero, even when zero is excluded. Keep the initial/default mask to one core and select a logical processor within the active mask. [Mesosphère thread initialization](https://github.com/Atmosphere-NX/Atmosphere/blob/master/libraries/libmesosphere/source/kern_k_thread.cpp) and [core-mask SVC](https://github.com/Atmosphere-NX/Atmosphere/blob/master/libraries/libmesosphere/source/svc/kern_svc_thread.cpp).

[threads.cpp](../src/system/threads.cpp)

### 16. Several SVCs accept the wrong kernel object type

The Windows probe signalled a readable event handle successfully and obtained process ID 87 from that same event. WaitSynchronization also accepts transfer-memory objects, which cannot signal. Apply per-operation type checks before changing state or beginning a wait. ClearEvent legitimately accepts both event halves. [Event SVCs](https://github.com/Atmosphere-NX/Atmosphere/blob/master/libraries/libmesosphere/source/svc/kern_svc_event.cpp), [synchronization SVCs](https://github.com/Atmosphere-NX/Atmosphere/blob/master/libraries/libmesosphere/source/svc/kern_svc_synchronization.cpp) and [process-ID SVC](https://github.com/Atmosphere-NX/Atmosphere/blob/master/libraries/libmesosphere/source/svc/kern_svc_process.cpp).

[sync.cpp](../src/system/sync.cpp) · [threads.cpp](../src/system/threads.cpp)

### 17. A cancellation can override a completed or immediately ready wait

Pending cancellation is consumed before checking a ready object or zero timeout. A successful wake removes the waiter from the queue but leaves its state Blocked until the host thread resumes, so a subsequent cancel can overwrite the result already selected. Complete the wait once under the lock. Check readiness, then zero timeout, before consuming pending cancellation. Source trace. [Mesosphère wait ordering](https://github.com/Atmosphere-NX/Atmosphere/blob/master/libraries/libmesosphere/source/kern_k_synchronization_object.cpp)

[sync.cpp](../src/system/sync.cpp)

### 18. Memory usage charges aliases twice and omits physical mappings from admission

A stack alias charges the same source storage again in the reported process usage. Heap growth omits existing physical mappings from its budget calculation, and physical mapping admits new pages without reserving from that budget. Use one backing-page charge for aliases and reserve capacity for new backing before either mapping or heap growth. Source trace. [Mesosphère page table](https://github.com/Atmosphere-NX/Atmosphere/blob/master/libraries/libmesosphere/source/kern_k_page_table_base.cpp)

[memory.cpp](../src/system/memory.cpp)

### 19. QueryMemory describes unrelated or unbacked memory

Two Windows queries disagreed with the address space. An unused TLS page reported read/write while the host still reserved it without committed backing. At the 39-bit limit the returned free interval did not even contain the queried address. Publish TLS pages as allocated and represent the inaccessible upper interval explicitly. [Mesosphère QueryInfo](https://github.com/Atmosphere-NX/Atmosphere/blob/master/libraries/libmesosphere/source/kern_k_page_table_base.cpp)

[memory.cpp](../src/system/memory.cpp)

### 20. Linux diagnostics assume every thread has a host handle

Created threads are registered before a host thread exists. The report queries CPU time for every entry. On Linux that dereferences the absent `pthread_t` before calling the POSIX API, so even an otherwise successful run can lose its final report. Return an unavailable sample until the handle exists and synchronize its publication. Linux source trace.

[host.cpp](../src/system/host.cpp) · [boot.cpp](../src/system/boot.cpp) · [threads.cpp](../src/system/threads.cpp)

### 21. Thread reports read a running thread’s changing state

The registry lock protects the list copy only. Reports then read mutable wait fields and guest registers. Even on a Windows hang sample, the thread is resumed before the guest backtrace is copied. Ordinary end reports do not suspend it at all. A mixed snapshot can misidentify the call stack or wait owner. Capture at a safe point and format an immutable snapshot. The successful hang self-test checks the termination reason. Source trace.

[boot.cpp](../src/system/boot.cpp) · [threads.cpp](../src/system/threads.cpp)

### 22. An AudioOut query can lose its own handle during a release

Release notification calls translated `SignalSystemEvent` using the querying thread’s register context and places the event in x0. Three queries then reread x0 for the original AudioOut object. A call that releases a buffer can report zero or no buffer while a later call sees it. Save the object before pumping, as Start, Stop and Append already do. Source trace and package symbol check. The main executable imports the released-buffer query.

[bind_audio.cpp](../src/system/bind_audio.cpp) · [bindings.cpp](../src/system/bindings.cpp)

### 23. AudioOut playback and its release event depend on a running renderer or polling

The renderer’s DSP wait and calls into AudioOut are the only scheduling points that advance playback. The renderer command path is the only path that delivers accumulated samples to the output sink. A standalone output can start and queue a buffer, yet a client waiting solely on its event has no independent source of progress. Schedule output consumption and release on the device clock even when no renderer exists. In a Windows probe with a 240-frame standalone buffer, the counter stayed at zero after 25 ms. Calling the pump advanced it to 240. The startup run opened no AudioOut. [libnx AudioOut playback and completion](https://github.com/switchbrew/libnx/blob/master/nx/include/switch/services/audout.h)

[bind_audio.cpp](../src/system/bind_audio.cpp)

### 24. Setting a device’s volume changes its readback but not its sound

The device setter updates a map that only the getter reads. Neither renderer samples nor mixed movie samples use that value before sink delivery. The game called the setter once during the startup run. Apply active-device gain once to the final mix, independently of per-stream and player settings, and verify muted and fractional levels on delivered PCM. Source trace. [libnx audio-device interface](https://github.com/switchbrew/libnx/blob/master/nx/include/switch/services/auddev.h)

[bind_audio.cpp](../src/system/bind_audio.cpp)

### 25. Movie flush can return with pre-flush work still able to publish

Decoding and output publication use successive, separate lock scopes. A flush can reset the codec, output queues and free-input list between them. The earlier submission can then publish stale output and return an input slot a second time. The end-of-stream flag is also read and written under different locks. Serialize the transition or attach a generation to submissions and settle ownership before returning from flush. Source trace.

[bind_movie.cpp](../src/system/bind_movie.cpp)

### 26. A deselected movie track still supplies its cached packet

With the 5,009-byte shipped WebM, a Windows probe selected track 0, peeked the next sample, then deselected that track. With no track selected, the next query returned the same track and sample. Discard a cached packet belonging to a deselected track and reapply selection before returning a sample. [MediaExtractor track-selection model](https://developer.android.com/reference/android/media/MediaExtractor)

[movie.cpp](../src/system/movie.cpp) · [bind_movie.cpp](../src/system/bind_movie.cpp)

### 27. Movie read errors look like a normal end of stream

The playing extractor maps every negative `av_read_frame` result to its end flag. Its caller reports no buffer in both cases. A demux or read failure can therefore shorten playback without identifying a failure. Preserve the FFmpeg error separately and propagate it through the binding. The two small valid files decoded normally. [FFmpeg demuxing API](https://ffmpeg.org/doxygen/trunk/group__lavf__decoding.html)

[movie.cpp](../src/system/movie.cpp) · [bind_movie.cpp](../src/system/bind_movie.cpp)

### 28. Unmapping physical memory fails on already-free pages

A Windows probe mapped a single 4 KiB physical page, then requested unmapping of an 8 KiB range containing that page and its free neighbor. The SVC returned 54273 (`InvalidCurrentMemory`). The reference permits free gaps, removes only mapped pages and treats a completely free range as a successful no-op. Preflight each interval and debit only released backing. [Mesosphère UnmapPhysicalMemory](https://github.com/Atmosphere-NX/Atmosphere/blob/master/libraries/libmesosphere/source/kern_k_page_table_base.cpp)

[memory.cpp](../src/system/memory.cpp)

### 29. One controller sample number can describe two different inputs

Two reads in the same 5 ms sample interval returned the same sampling number and different button bits in the Windows probe. The number is derived from the clock while the payload comes from the latest host update. Code that deduplicates samples by number can miss that change. Latch a complete state per sample and publish its number with it. The boot read the controller 2,101 times. [libnx HID sample reader](https://github.com/switchbrew/libnx/blob/master/nx/source/services/hid.c)

[bind_hid.cpp](../src/system/bind_hid.cpp)

### 30. Reopening a movie extractor retains the previous source’s pending state

`SetDataSource` accepts a second source on the same extractor. `open` rebuilds the track list but retains `have_current`, `at_end` and the pending packet. A source opened after end-of-stream can immediately appear exhausted. A source opened after a peek can expose a packet from the old file. Replace the complete source state on successful open, or reject a second open if the guest contract forbids it. Source trace.

[movie.cpp](../src/system/movie.cpp) · [bind_movie.cpp](../src/system/bind_movie.cpp)

### 31. Movie diagnostics read decoder records without the writers’ locks

The report holds the global statistics lock while copying a live decoder’s record and reading its codec counters. Submission updates the record under the decoder state lock and decoding updates counters under the codec lock. The report can race these writes during playback and combine fields from different points in time. Publish a coherent diagnostic snapshot outside the decoder’s hot path. Source trace.

[bind_movie.cpp](../src/system/bind_movie.cpp)

### 32. Mutex arbitration can reject a lock that has already changed owners

The slow path resolves the old owner handle before checking whether the mutex still names it. If the owner released the lock and its handle closed in the interim, the caller receives InvalidHandle instead of successfully retrying the lock. Under the scheduler lock, compare the current mutex word first and resolve the owner only if it still matches. Source trace. [Mesosphère condition-variable arbitration](https://github.com/Atmosphere-NX/Atmosphere/blob/master/libraries/libmesosphere/source/kern_k_condition_variable.cpp)

[sync.cpp](../src/system/sync.cpp)

### 33. A timed event wait can restart its entire timeout

After a signal, `event_wait` rechecks the flag. If it has already been cleared, it blocks again with the original duration. Repetition can extend a finite timeout indefinitely. Keep one absolute deadline and pass only the remaining time on each retry. This helper is used by the [NVN fence wait](../src/graphics/nvn_queue.cpp) as well as by the applet notification path. Source trace.

[sync.cpp](../src/system/sync.cpp)

### 34. Competing stop reasons can write two reports and tear down the same run

The presenting thread, the faulting guest thread and the coordinator all call `finish`. Its watchdog has a once flag, but a second caller continues into the full report and host shutdown. The two callers can write the same JSON file and race to select the process exit code. Elect one reporting owner before teardown, preserve the first stop reason and park subsequent finishers. Source trace through the [watchdog entry](../src/cpu/report_watchdog.cpp).

[boot.cpp](../src/system/boot.cpp)

## Lower priority

### 35. Closing AudioOut removes its played frames from the run total

The 240-frame Windows probe reported 240 played frames before close and zero immediately afterward. Both `audio_stats` and the final report sum only open instances, while other counters cover the whole run. Accumulate completed sessions into a lifetime total once on close. Verify that two sequential sessions add up.

[bind_audio.cpp](../src/system/bind_audio.cpp)

### 36. Audio capture measures different samples from those it delivers

The output hash and peak are computed before AudioOut is mixed in. With an AudioOut-only quantum the sink may receive samples while the output count, last-buffer copy and WAV collection all skip it. The WAV appends same-channel quanta without validating a change in sample rate. Measure the final output at one defined point, and handle rate changes explicitly in the recording. Source trace. The 700-frame run had renderer audio only.

[bind_audio.cpp](../src/system/bind_audio.cpp)

### 37. The fixed-clock parser silently normalizes impossible dates

The command accepted February 30, 2026 and recorded March 2 in its JSON report. Its field checks permit any day through 31 for every month and do not fully consume a numeric timezone suffix. Fixed nonzero offsets also retain the initial zone abbreviation `UTC`. Validate the calendar date, numeric offset and complete input, and report a consistent zone label. [Timestamp grammar](https://www.rfc-editor.org/rfc/rfc3339)

[boot.cpp](../src/system/boot.cpp) · [bind_time.cpp](../src/system/bind_time.cpp)

### 38. An unfinished log line bypasses the report’s retention limit

The retained-line limit counts completed lines, but `g_partial` grows with every drained chunk until a newline arrives. Asking for the last lines copies that whole string. Keep a bounded tail and report truncation while continuing to stream the full bytes to disk. Source trace.

[log.cpp](../src/system/log.cpp)

### 39. Invalid input coordinates can pass the script’s numeric checks

The floating-point parser accepts non-finite values. Subsequent range comparisons do not reject NaN before rounding an axis or converting a touch coordinate to an integer. A script can therefore pass validation with a coordinate outside its documented domain. Require finite values before range checks and conversions. Source trace.

[input.cpp](../src/system/input.cpp)

## File coverage

| Files | What was checked |
| --- | --- |
| [audio_ring.cpp](../src/audio/audio_ring.cpp), [audio_ring.h](../src/audio/audio_ring.h) | Single-producer/single-consumer cursor publication, wraparound, gain, underrun silence, trimming and statistics. All seven ring checks passed on Linux, including 200,000 stereo frames crossed between threads. The device callback lifetime finding is upstream of the ring. |
| [audio_checks.cpp](../src/system/audio_checks.cpp), [audio_checks.h](../src/system/audio_checks.h) | Reviewed the real SDK renderer setup, circular-sink comparison, voice samples, stop/restart and AudioOut assertions. The 45-check Windows run passed. The standalone clock and device shutdown require separate coverage. |
| [bind_account.cpp](../src/system/bind_account.cpp), [bind_aoc.cpp](../src/system/bind_aoc.cpp), [bind_csrng.cpp](../src/system/bind_csrng.cpp), [bind_err.cpp](../src/system/bind_err.cpp), [bind_lm.cpp](../src/system/bind_lm.cpp), [bind_pctl.cpp](../src/system/bind_pctl.cpp) | Checked user selection against startup account policy, deterministic and host RNG paths, and the initialization-only services against package symbols and the intentional-binding ledger. |
| [bind_audio.cpp](../src/system/bind_audio.cpp) | Followed automatic and manual renderer registration, DSP deadlines, command-buffer processing, AudioOut queue/release, capture, gain and sink publication. |
| [bind_fiber.cpp](../src/system/bind_fiber.cpp) | Compared frame save/restore layout and lifecycle with the indexed SDK entry at 0x12f614. Windows restricts resumption to the same guest thread. The Linux switch path is an explicit unsupported stop. Startup recorded zero calls to that binding. |
| [bind_fs.cpp](../src/system/bind_fs.cpp) | Checked mount dispatch, RomFS index ordering, guest path handling, file and directory ownership, save transactions, byte counts, quota and host error propagation. Remount behavior was measured with a private save. |
| [bind_hid.cpp](../src/system/bind_hid.cpp), [input.cpp](../src/system/input.cpp), [input.h](../src/system/input.h) | Checked supported Npad IDs and styles, controller layout, sample numbering, sticks, mappings and script timing. Sample consistency was checked through the public bindings. The game imports no touch-screen reader. |
| [bind_movie.cpp](../src/system/bind_movie.cpp), [movie.cpp](../src/system/movie.cpp), [movie.h](../src/system/movie.h) | Followed extractor selection and source replacement, decoder slots, mutex ownership, EOS, timestamps, FFmpeg demux/decode, color conversion, audio conversion and reporting. Two package clips and a guest-facing track change were checked. |
| [bind_nv.cpp](../src/system/bind_nv.cpp), [bind_vi.cpp](../src/system/bind_vi.cpp) | Traced allocator registration, display, layer and native-window setup into the startup path. The evidence covers the single default display and layer used by the game. |
| [bind_oe.cpp](../src/system/bind_oe.cpp), [bind_time.cpp](../src/system/bind_time.cpp), [bind_settings.cpp](../src/system/bind_settings.cpp), [platform_config.cpp](../src/system/platform_config.cpp), [platform_config.h](../src/system/platform_config.h) | Checked applet modes and notification waits, fixed and host clocks, language packing and fallback, supported-language bits, and NACP save-size offsets. Verified the fixed-date parsing discrepancy through the CLI. [libnx NACP definition](https://github.com/switchbrew/libnx/blob/master/nx/include/switch/nacp.h) |
| [bindings.cpp](../src/system/bindings.cpp), [bindings.h](../src/system/bindings.h), [native.h](../src/system/native.h), [platform_state.h](../src/system/platform_state.h) | Checked registry order and uniqueness, wrapper/original calls, register marshalling and cross-module APIs. All 134 registered names occur in the package symbol index. All eight registry entries marked intentionally empty have ledger evidence. |
| [boot.cpp](../src/system/boot.cpp), [boot.h](../src/system/boot.h), [boot_plan.cpp](../src/system/boot_plan.cpp) | Reviewed platform setup, loader entry/finalizers, stop conditions and report concurrency. Reviewed the planner’s roots, direct edges, native cutoffs and indirect-site accounting. The boot measurements are runtime evidence for the path taken. |
| [host.cpp](../src/system/host.cpp), [host.h](../src/system/host.h), [kernel.cpp](../src/system/kernel.cpp), [kernel.h](../src/system/kernel.h), [threads.cpp](../src/system/threads.cpp), [sync.cpp](../src/system/sync.cpp) | Traced object type and lifetime, thread startup, affinity, priorities, arbitration, wakeup races and diagnostics across both host branches. Compared guest SVC returns in isolated probes and checked scheduling expectations against Mesosphère. |
| [memory.cpp](../src/system/memory.cpp) | Checked the block map, query gaps, demand paging, permissions, physical pages, transfer sharing, accounting and TLS. Compared guest metadata with Windows page state for the retained heap page and unused TLS. |
| [save_tree.cpp](../src/system/save_tree.cpp), [save_tree.h](../src/system/save_tree.h), [settings.cpp](../src/system/settings.cpp), [settings.h](../src/system/settings.h) | Checked commit/recovery order, native filename construction, durability, JSON validation, remapping, defaults and settings persistence. Verified the Windows path-conversion failure in a private directory. |
| [log.cpp](../src/system/log.cpp), [log.h](../src/system/log.h) | Reviewed producer slot reservation, reader publication and draining, dropped bytes and retained report lines. |
| [selftest.cpp](../src/system/selftest.cpp), [selftest.h](../src/system/selftest.h) | Checked expected exit reasons and substantive assertions. The limit and hang checks validate their named terminal condition. The platform and synchronization suites exercise ordinary success, contention and timeout paths. |

## Remaining reference questions

The wait-count broadcast in `signal_to_address` subtracts two when waiters are present. Mesosphère 1.4.1 subtracts one on that branch. This comparison establishes a reference discrepancy. The retail kernel word transition has not been independently measured, so the discrepancy is outside the 39 findings. [Local address arbiter](../src/system/sync.cpp) · [Mesosphère 1.4.1 address arbiter](https://github.com/Atmosphere-NX/Atmosphere/blob/1.4.1/libraries/libmesosphere/source/kern_k_address_arbiter.cpp)

The project already documents same-thread Windows fibers, Linux fiber support still pending, and the guest player’s codec selection. The package and boot measurements above establish which paths were exercised. [Project requirements](../DESIGN.txt) · [Package and movie findings](README.md) · [Intentional native bindings](platform-bindings.tsv)
