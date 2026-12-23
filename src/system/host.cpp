#include "system/host.h"

#include <chrono>
#include <thread>

#ifdef _WIN32
#include <windows.h>
#include <synchapi.h>
#include <timeapi.h>
#pragma comment(lib, "Synchronization.lib")
#pragma comment(lib, "winmm.lib")
#ifndef STACK_SIZE_PARAM_IS_A_SIZE_PARAMETER
#define STACK_SIZE_PARAM_IS_A_SIZE_PARAMETER 0x00010000  // winbase.h: dwStackSize is the reservation, not the initial commit
#endif
#else
#include <linux/futex.h>
#include <pthread.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <time.h>
#include <unistd.h>
#endif

namespace ttyd {

#ifdef _WIN32

namespace {
struct StartPacket {
    void (*fn)(void*);
    void* arg;
};
DWORD WINAPI thread_main(LPVOID raw) {
    const StartPacket packet = *static_cast<StartPacket*>(raw);
    delete static_cast<StartPacket*>(raw);
    packet.fn(packet.arg);
    return 0;
}
u64 filetime_seconds_x1e7(const FILETIME& f) { return (static_cast<u64>(f.dwHighDateTime) << 32) | f.dwLowDateTime; }
}  // namespace

bool host_thread_start(void (*fn)(void*), void* arg, u64 stack_bytes, HostThread& out) {
    auto* packet = new StartPacket{fn, arg};
    DWORD id = 0;
    // The stack size is a reservation: Windows commits the pages as the thread touches them.
    HANDLE h = CreateThread(nullptr, static_cast<SIZE_T>(stack_bytes), thread_main, packet, STACK_SIZE_PARAM_IS_A_SIZE_PARAMETER, &id);
    if (!h) {
        delete packet;
        return false;
    }
    out.handle = h;
    out.id = id;
    return true;
}

void host_thread_close(HostThread& thread) { if (thread.handle) CloseHandle(thread.handle); }
void host_thread_exit() { ExitThread(0); }

void host_park(std::atomic<u32>& word, u32 undesired, s64 timeout_ns) {
    DWORD ms = INFINITE;
    if (timeout_ns >= 0) ms = static_cast<DWORD>(std::min<u64>((static_cast<u64>(timeout_ns) + 999'999) / 1'000'000, 0xFFFFFFFEull));
    WaitOnAddress(&word, &undesired, sizeof(u32), ms);
}
void host_unpark(std::atomic<u32>& word) { WakeByAddressAll(&word); }

namespace {
// The timer one thread sleeps on, made at its first sleep and closed when the thread ends. An ordinary sleep wakes at the system's timer tick; a high-resolution timer does not wait for it.
struct SleepTimer {
    HANDLE handle = CreateWaitableTimerExW(nullptr, nullptr, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_MODIFY_STATE | SYNCHRONIZE);
    SleepTimer() = default;
    SleepTimer(const SleepTimer&) = delete;
    ~SleepTimer() { if (handle) CloseHandle(handle); }
};
}  // namespace

void host_sleep_ns(u64 nanoseconds) {
    thread_local const SleepTimer timer;
    const auto start = std::chrono::steady_clock::now();
    for (u64 slept = 0; slept < nanoseconds; slept = static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start).count())) {
        const u64 left = nanoseconds - slept;
        LARGE_INTEGER due;
        due.QuadPart = -static_cast<s64>(left / 100 + 1);  // relative, in 100 ns units: never short
        if (!timer.handle || !SetWaitableTimer(timer.handle, &due, 0, nullptr, nullptr, FALSE) || WaitForSingleObject(timer.handle, INFINITE) != WAIT_OBJECT_0) {
            std::this_thread::sleep_for(std::chrono::nanoseconds(left));  // Windows before 10 1803 has no such timer
            return;
        }
    }
}
void host_yield() { SwitchToThread(); }
void host_fine_timer() {
    timeBeginPeriod(1);
    // Windows 11 can ignore that request for a process the user cannot see or hear (a headless run, a covered window), and every sleep and timed wait then takes a 15.6 ms step. This asks it not to.
    // An older Windows refuses the setting and always honours the request.
    PROCESS_POWER_THROTTLING_STATE state{PROCESS_POWER_THROTTLING_CURRENT_VERSION, PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION, 0};
    SetProcessInformation(GetCurrentProcess(), ProcessPowerThrottling, &state, sizeof state);
}

void host_thread_suspend(const HostThread& thread) { SuspendThread(thread.handle); }
void host_thread_resume(const HostThread& thread) { ResumeThread(thread.handle); }
u64 host_thread_ip(const HostThread& thread) {
    CONTEXT context{};
    context.ContextFlags = CONTEXT_CONTROL;
    return GetThreadContext(thread.handle, &context) ? context.Rip : 0;
}
double host_thread_cpu_seconds(const HostThread& thread) {
    FILETIME creation, exit, kernel, user;
    if (!GetThreadTimes(thread.handle, &creation, &exit, &kernel, &user)) return 0;
    return static_cast<double>(filetime_seconds_x1e7(kernel) + filetime_seconds_x1e7(user)) * 1e-7;
}
double host_process_cpu_seconds() {
    FILETIME creation, exit, kernel, user;
    if (!GetProcessTimes(GetCurrentProcess(), &creation, &exit, &kernel, &user)) return 0;
    return static_cast<double>(filetime_seconds_x1e7(kernel) + filetime_seconds_x1e7(user)) * 1e-7;
}
bool host_in_own_image(u64 address) {
    static const u64 begin = reinterpret_cast<u64>(GetModuleHandleW(nullptr));
    static const u64 end = begin + reinterpret_cast<const IMAGE_NT_HEADERS*>(begin + reinterpret_cast<const IMAGE_DOS_HEADER*>(begin)->e_lfanew)->OptionalHeader.SizeOfImage;
    return address >= begin && address < end;
}
bool host_readable(u64 address, u64 size) {
    if (size == 0) return true;
    if (address + size < address) return false;  // a range that wraps past the top of the address space (a pointer of -1 read from guest data)
    MEMORY_BASIC_INFORMATION info{};
    for (u64 at = address; at < address + size;) {
        if (VirtualQuery(reinterpret_cast<void*>(at), &info, sizeof info) == 0) return false;
        if (info.State != MEM_COMMIT || (info.Protect & (PAGE_NOACCESS | PAGE_GUARD)) != 0) return false;
        at = reinterpret_cast<u64>(info.BaseAddress) + info.RegionSize;
    }
    return true;
}

#else  // POSIX (Linux)

namespace {
struct StartPacket {
    void (*fn)(void*);
    void* arg;
};
void* thread_main(void* raw) {
    const StartPacket packet = *static_cast<StartPacket*>(raw);
    delete static_cast<StartPacket*>(raw);
    packet.fn(packet.arg);
    return nullptr;
}
double timespec_seconds(const timespec& t) { return static_cast<double>(t.tv_sec) + static_cast<double>(t.tv_nsec) * 1e-9; }
}  // namespace

bool host_thread_start(void (*fn)(void*), void* arg, u64 stack_bytes, HostThread& out) {
    auto* packet = new StartPacket{fn, arg};
    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_setstacksize(&attr, stack_bytes);
    auto* thread = new pthread_t;
    const int error = pthread_create(thread, &attr, thread_main, packet);
    pthread_attr_destroy(&attr);
    if (error != 0) {
        delete packet;
        delete thread;
        return false;
    }
    out.handle = thread;
    out.id = static_cast<u64>(*thread);
    return true;
}

void host_thread_close(HostThread& thread) {
    if (auto* handle = static_cast<pthread_t*>(thread.handle)) {
        pthread_detach(*handle);
        delete handle;
    }
}
void host_thread_exit() { pthread_exit(nullptr); }

void host_park(std::atomic<u32>& word, u32 undesired, s64 timeout_ns) {
    timespec timeout{};
    if (timeout_ns >= 0) {
        timeout.tv_sec = timeout_ns / 1'000'000'000;
        timeout.tv_nsec = timeout_ns % 1'000'000'000;
    }
    syscall(SYS_futex, reinterpret_cast<u32*>(&word), FUTEX_WAIT_PRIVATE, undesired, timeout_ns >= 0 ? &timeout : nullptr, nullptr, 0);
}
void host_unpark(std::atomic<u32>& word) { syscall(SYS_futex, reinterpret_cast<u32*>(&word), FUTEX_WAKE_PRIVATE, 0x7FFFFFFF, nullptr, nullptr, 0); }

void host_sleep_ns(u64 nanoseconds) { std::this_thread::sleep_for(std::chrono::nanoseconds(nanoseconds)); }
void host_yield() { std::this_thread::yield(); }
void host_fine_timer() {}

void host_thread_suspend(const HostThread&) {}
void host_thread_resume(const HostThread&) {}
u64 host_thread_ip(const HostThread&) { return 0; }
bool host_in_own_image(u64) { return true; }
double host_thread_cpu_seconds(const HostThread& thread) {
    if (!thread.handle) return 0;
    clockid_t clock;
    timespec t{};
    if (pthread_getcpuclockid(*static_cast<pthread_t*>(thread.handle), &clock) != 0 || clock_gettime(clock, &t) != 0) return 0;
    return timespec_seconds(t);
}
double host_process_cpu_seconds() {
    timespec t{};
    return clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &t) == 0 ? timespec_seconds(t) : 0;
}
bool host_readable(u64 address, u64 size) {
    if (size == 0) return true;
    if (address + size < address) return false;  // a range that wraps past the top of the address space
    u8 byte;
    iovec local{&byte, 1}, remote{reinterpret_cast<void*>(address), 1};
    return process_vm_readv(getpid(), &local, 1, &remote, 1, 0) == 1 && (size <= 1 || process_vm_readv(getpid(), &local, 1, &(remote = {reinterpret_cast<void*>(address + size - 1), 1}), 1, 0) == 1);
}

#endif

u32 host_processor_count() { return std::max(1u, std::thread::hardware_concurrency()); }

}  // namespace ttyd
