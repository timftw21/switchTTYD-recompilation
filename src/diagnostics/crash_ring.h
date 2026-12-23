#pragma once
// Crash forensics (DESIGN.txt section 6, M4d): what a process that dies leaves behind. A run that dies from a GPU fault, an access violation in a driver or anything else that kills
// it without a report used to leave nothing but its exit code. This file is a memory-mapped file under data/local/reports/ that the run writes as it goes; the operating system keeps
// the pages of a mapped file when the process dies, so the file is whole after any death except a crash of the machine.
//
// Layout (`crash-forensics.bin`, 208,896 bytes):
//   0     the header: "TTYDCRASH1\n", u32 record size (256) at 16, u32 record count (256) at 20, u32 process id at 24, u32 bytes used in the crash area at 40, u32 live pools the pool table has
//         no room for at 44, u32 bytes of text the crash area had no room for at 48
//   4096  the crash area, 8 KiB of text lines appended by the exception handlers, the device-lost report and the clean end marker (NUL where unused). Notes can fill the first 5 KiB only: the
//         last 3 KiB are for the lines that say how the run ended, and the last 768 bytes of those for the unhandled exception's
//   12288 256 records of 256 bytes, a ring: record n is at 12288 + 256 * (seq % 256), a u64 sequence number and then the text of the command; the sequence number is stored last, so a
//         record that is being written is never read as whole
//   77824 the pool table: 4096 entries of 32 bytes (u64 base, u64 end, two reserved), an entry with an end of 0 free
//
// Nothing here allocates or takes a lock on the path a command takes (a snprintf into the slot and one store), and the handlers use the stack only. `ttyd-tool crash-report` prints the
// file as JSON. `crash_ring_selftest` is the test without a GPU: a child process that notes 300 commands and dies by a deliberate fault, and the parent reads what is left.

#include <functional>
#include <string_view>

#include "common/file.h"
#include "common/json.h"

namespace ttyd {

inline constexpr u32 kCrashRingRecords = 256;
inline constexpr u32 kCrashRingRecordBytes = 256;

// Creates the file and the mapping and installs the handlers (a vectored exception handler that runs after the arena's, and the unhandled exception filter). False when the file
// cannot be made (the run goes on without forensics). Calling it again replaces the file.
bool crash_ring_start(const fs::path& file);
bool crash_ring_active();
// Command `seq` (from 1): its text, up to 247 characters.
void crash_ring_record(u64 seq, const char* text);
// The same for a record in a compact binary form (vk_diag.h's VkDiagCrashRecord: the first byte is its tag, never '#'): up to 248 bytes, turned into the text when the file is read. The
// hot path writes this form (the text of a record took 400 ns to make).
void crash_ring_record_binary(u64 seq, const void* bytes, size_t size);
// The live memory pools (the GPU addresses a shader may reach): added when a pool is created, removed when its memory is freed. The file keeps the table, so that the address a
// fault names can be placed (in a pool, past the end of one, in none) after the process is gone. Not for the hot path: a lock and a store, at pool creation.
void crash_ring_pool(u64 base, u64 size, bool added);
// A line in the crash area (a report text, a marker). Safe on any thread and in a handler. Also copied to stderr when `to_stderr`.
void crash_ring_append(const char* text, bool to_stderr = false);
// The run ended normally: a marker line, so that a file without one belongs to a run that died.
void crash_ring_end(const char* text);
// The file as JSON: the header facts, the crash area's lines, the records in order of sequence number.
bool crash_ring_read(const fs::path& file, JsonWriter& json);

// The tests: the child's deliberate faults (`ttyd-tool crash-test --child <own|other|lost> <file>`, hidden) and the parent that starts this executable as the child and checks what it
// leaves in `directory`.
[[noreturn]] void crash_ring_child(std::string_view mode, const fs::path& file);
void crash_ring_selftest(const fs::path& directory, const std::function<void(std::string_view, bool)>& check);

}  // namespace ttyd
