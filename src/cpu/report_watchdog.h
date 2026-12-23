#pragma once
// A report that cannot be finished still ends the process (DESIGN.txt section 8, "never fake success"; D1 item 6).
//
// A stop or the end of a run writes a long report: the stopping thread's registers, a backtrace of every thread, the graphics layer's counters, the guest log. Anything in it can fault
// (a pointer the guest handed over) or block (a lock the stopping thread already holds, a GPU that never answers), and a run that stops by name is only worth something when it ends
// with its name. Three layers, each of which needs nothing the one before it needed:
//
//  1. The reporting code reads guest memory only through checked reads (host_readable), and copies the text of a stop with a bound (stop.cpp).
//  2. On Windows, a fault inside the report ends the process through report_fail_exit. On Linux a fatal signal sends a fixed record to an already running
//     reporter thread. The interrupted thread enforces the deadline even if the reporter needs a lock that thread holds.
//  3. A watchdog thread, parked since report_watchdog_configure and woken when a report begins, ends the process through report_fail_exit when the report has not finished after
//     the limit (a lock that is never released, a driver that never returns), naming the phase the report was in.
//
// report_fail_exit takes no lock and allocates nothing (static buffers, the file and standard-error handles directly): it must work when the heap or the C library's locks are held by a
// thread that will never release them (on Windows it also skips the loader's lock and the DLLs' own exit code). The file it writes is the run report's own path, so a harness that
// reads data/local/reports/run.json finds the reason, the phase and "degraded": true instead of an old report.

#include <functional>
#include <string_view>

#include "common/file.h"

namespace ttyd {

// Where the minimal report goes ("" or null: standard error only) and how long a report may take (0: the default of 45 s). `unattended` (a headless run): a process that dies of a fault
// ends at once, without the operating system's "stopped working" window that no one is there to close. `command` (a string literal) is the report's "command". On Windows the file is
// opened here, without changing what it holds, and stays open: the failure path may not be able to open anything.
void report_watchdog_configure(const char* path, unsigned limit_ms, bool unattended = false, const char* command = "run");
// Starts the watchdog's time (once; a later call changes nothing). `reason` is the stop's or the run's end reason and `detail` its text, both copied.
void report_watchdog_start(const char* reason, const char* detail);
// The step the report is in (a string literal: the minimal report names it).
void report_watchdog_phase(const char* phase);
// Writes the minimal report and ends the process with `code`. Never returns, never blocks on a lock, never allocates.
[[noreturn]] void report_fail_exit(const char* what, int code);

#ifndef _WIN32
struct Context;
// Prepare before installing the signal handlers. The faulting thread remains parked while the reporter reads its context.
void prepare_signal_reporter();
[[noreturn]] void report_signal_fault(Context* context, u64 address, u64 ip, const char* access);
#endif

// The tests (`ttyd-tool selftest`): children of this executable that stop in ways that break a report, and the parent that checks that each one still ends with a report.
int run_report_test_child(const char* test, const char* mode, const fs::path& argument, const fs::path& stderr_file);
[[noreturn]] void stop_test_child(std::string_view mode, const fs::path& directory);
void stop_recovery_selftest(const fs::path& directory, const std::function<void(std::string_view, bool)>& check);

}  // namespace ttyd
