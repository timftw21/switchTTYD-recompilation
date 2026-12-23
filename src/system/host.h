#pragma once
// The few host services the kernel layer needs (DESIGN.txt section 3): threads with a chosen stack size, waiting on
// a word with a timeout (futex on Linux, WaitOnAddress on Windows), sleeping, and looking at a thread from outside
// for the hang report. Everything above this file is portable C++.

#include <atomic>

#include "common/bytes.h"

namespace ttyd {

struct HostThread {
    void* handle = nullptr;  // Windows: the thread HANDLE; POSIX: a heap-allocated pthread_t
    u64 id = 0;
};

// Starts a host thread running fn(arg) with `stack_bytes` of stack reserved (committed as it is used). False on failure.
bool host_thread_start(void (*fn)(void*), void* arg, u64 stack_bytes, HostThread& out);
[[noreturn]] void host_thread_exit();
void host_thread_close(HostThread& thread);

// Waits while `word` holds `undesired`, until another thread stores a different value and calls host_unpark, or until
// the timeout (nanoseconds; negative: none) passes. May return early; callers re-check the word.
void host_park(std::atomic<u32>& word, u32 undesired, s64 timeout_ns);
void host_unpark(std::atomic<u32>& word);

// Sleeps for at least this long. On Windows it wakes on a high-resolution timer of the thread's own, not at the system's timer tick.
void host_sleep_ns(u64 nanoseconds);
void host_yield();
// Asks the system for a 1 ms timer tick for the rest of the process, also while the user can neither see nor hear it (Windows only; timed waits are otherwise 15 ms steps).
void host_fine_timer();

// Looking at another thread, for the watchdog's dump: suspend it, read its instruction pointer and its CPU time, resume it.
// The instruction pointer is 0 when unknown. cpu_seconds is kernel plus user time.
void host_thread_suspend(const HostThread& thread);
void host_thread_resume(const HostThread& thread);
u64 host_thread_ip(const HostThread& thread);
double host_thread_cpu_seconds(const HostThread& thread);
// CPU seconds of the whole process, and its logical processor count.
double host_process_cpu_seconds();
u32 host_processor_count();
// Whether a host instruction address lies in this executable's own code (the generated functions and the runtime), as opposed to the
// operating system (a thread blocked in a wait sits in ntdll).
bool host_in_own_image(u64 address);
// Whether `size` bytes at `address` can be read right now (committed, readable), for walking guest frame chains.
bool host_readable(u64 address, u64 size);

}  // namespace ttyd
