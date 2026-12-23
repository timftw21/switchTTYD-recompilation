// A report that cannot be finished still ends the process (report_watchdog.h).

#include "cpu/report_watchdog.h"

#include <atomic>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <format>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <cerrno>
#include <time.h>
#include <limits.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

#include "cpu/arena.h"
#include "cpu/context.h"
#include "cpu/stop.h"

namespace ttyd {

namespace {

constexpr unsigned kDefaultLimitMs = 45'000;

// Plain arrays and atomics: written before the watchdog thread starts, read by it and by report_fail_exit with no lock.
fs::path g_path;
const fs::path::value_type* g_native_path = nullptr;
char g_reason[96] = "";
char g_detail[512] = "";
std::atomic<unsigned> g_limit_ms{kDefaultLimitMs};
const char* g_command = "run";
#ifdef _WIN32
HANDLE g_file = INVALID_HANDLE_VALUE;  // opened by report_watchdog_configure: opening a file allocates, and the heap's lock may be lost
#endif
std::atomic<const char*> g_phase{"not started"};
std::atomic<bool> g_watching{false}, g_started{false}, g_published{false}, g_failing{false};

// `from` copied into `to` (at most `size - 1` characters) with what would break a JSON string made printable.
void copy_safe(char* to, size_t size, const char* from) {
    size_t i = 0;
    for (; from && from[i] && i + 1 < size; ++i) {
        const unsigned char c = static_cast<unsigned char>(from[i]);
        to[i] = (c == '"' || c == '\\' || c < 0x20 || c >= 0x7F) ? '\'' : static_cast<char>(c);
    }
    to[i] = 0;
}

void write_standard_error(const char* text, size_t length) {
#ifdef _WIN32
    DWORD written = 0;
    WriteFile(GetStdHandle(STD_ERROR_HANDLE), text, static_cast<DWORD>(length), &written, nullptr);
#else
    const ssize_t ignored = write(2, text, length);
    (void)ignored;
#endif
}

void write_report_file(const fs::path::value_type* path, const char* text, size_t length) {
    if (!path || !path[0]) return;
#ifdef _WIN32
    if (g_file == INVALID_HANDLE_VALUE) return;
    LARGE_INTEGER start{};
    DWORD written = 0;
    SetFilePointerEx(g_file, start, nullptr, FILE_BEGIN);
    WriteFile(g_file, text, static_cast<DWORD>(length), &written, nullptr);
    SetEndOfFile(g_file);
#else
    const int file = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (file < 0) return;
    const ssize_t ignored = write(file, text, length);
    (void)ignored;
    close(file);
#endif
}

void watchdog_main() {
    g_watching.store(true);
    g_watching.notify_all();
    g_started.wait(false);  // parked until a report begins
    const auto started = std::chrono::steady_clock::now();
    for (;;) {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        const unsigned limit = g_limit_ms.load();
        if (std::chrono::steady_clock::now() - started > std::chrono::milliseconds(limit)) {
            char what[160];
            std::snprintf(what, sizeof what, "the report did not finish within %u ms", limit);
            report_fail_exit(what, kStopExitCode);
        }
    }
}

}  // namespace

void report_watchdog_configure(const char* path, unsigned limit_ms, bool unattended, const char* command) {
    g_path = utf8_path(path ? path : "");
    std::error_code ec;
    if (g_path.has_parent_path()) fs::create_directories(g_path.parent_path(), ec);
    g_native_path = g_path.c_str();
    g_command = command;
    g_limit_ms.store(limit_ms ? limit_ms : kDefaultLimitMs);
#ifdef _WIN32
    // An earlier report stays as it is until this process writes its own, by this handle or by opening the path again (all sharing is allowed).
    if (g_file != INVALID_HANDLE_VALUE) CloseHandle(g_file);
    g_file = g_path.empty() ? INVALID_HANDLE_VALUE
                            : CreateFileW(g_native_path, GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (unattended) SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX);
#else
    (void)unattended;
#endif
    // The thread exists and runs before anything can go wrong: starting one allocates and takes the loader's lock.
    if (!g_watching.load()) {
        std::thread(watchdog_main).detach();
        g_watching.wait(false);
    }
}

void report_watchdog_start(const char* reason, const char* detail) {
    if (g_started.exchange(true)) return;
    copy_safe(g_reason, sizeof g_reason, reason);
    copy_safe(g_detail, sizeof g_detail, detail);
    g_phase.store("starting the report");
    g_published.store(true, std::memory_order_release);
    g_started.notify_all();
    if (!g_watching.load()) std::thread(watchdog_main).detach();  // a program that never configured the reports
}

void report_watchdog_phase(const char* phase) { g_phase.store(phase); }

void report_fail_exit(const char* what, int code) {
    // One failure at a time: a second thread that gets here (the watchdog and a faulting thread together) waits for the process to end.
    if (g_failing.exchange(true)) {
        for (;;) std::this_thread::sleep_for(std::chrono::seconds(1));
    }
    static char what_safe[256];
    copy_safe(what_safe, sizeof what_safe, what);
    static char line[2048];
    // The line standard error has always had for this case (stop.cpp), then the same facts as the run report's file.
    int n = std::snprintf(line, sizeof line, "{\"guest_stop_report_failed\": {\"note\": \"%s\", \"first_reason\": \"%s\", \"first_text\": \"%s\", \"phase\": \"%s\"}}\n", what_safe, g_reason, g_detail, g_phase.load());
    if (n > 0) write_standard_error(line, std::min<size_t>(static_cast<size_t>(n), sizeof line - 1));
    static char file[2048];
    n = std::snprintf(file, sizeof file,
                      "{\"command\": \"%s\", \"ok\": false, \"end\": {\"reason\": \"%s\", \"message\": \"the end of the run could not be reported in full: %s\", \"expected\": false, \"degraded\": true}, "
                      "\"report_failure\": {\"what\": \"%s\", \"phase\": \"%s\", \"reason\": \"%s\", \"text\": \"%s\"}}\n",
                      g_command, g_reason[0] ? g_reason : "unknown", what_safe, what_safe, g_phase.load(), g_reason, g_detail);
    if (n > 0) write_report_file(g_native_path, file, std::min<size_t>(static_cast<size_t>(n), sizeof file - 1));
#ifdef _WIN32
    // The C library's and Windows' ordinary exits take the exit lock and the loader lock, and then run every DLL's exit code.
    TerminateProcess(GetCurrentProcess(), static_cast<UINT>(code));
#endif
    std::_Exit(code);
}

#ifndef _WIN32
namespace {
int g_signal_pipe[2];
std::atomic_flag g_signal_received{};
thread_local bool t_signal_reporter = false;
static_assert(std::atomic<bool>::is_always_lock_free && std::atomic<unsigned>::is_always_lock_free &&
              std::atomic<const char*>::is_always_lock_free);

// All strings come from fixed literals or the bounded, sanitized fields published by the reporter.
struct SignalLine {
    char bytes[2048];
    size_t size{};
    void append(const char* p) {
        while (*p && size < sizeof(bytes)) bytes[size++] = *p++;
    }
    void hex(u64 value) {
        append("0x");
        for (int shift = 60; shift >= 0 && size < sizeof(bytes); shift -= 4) bytes[size++] = "0123456789abcdef"[(value >> shift) & 15];
    }
};
struct SignalFault {
    Context* context;
    u64 address, ip;
    const char* access;
    bool nested;
    SignalLine line;
};
static_assert(sizeof(SignalFault) <= PIPE_BUF);
}  // namespace

void prepare_signal_reporter() {
    if (pipe2(g_signal_pipe, O_CLOEXEC) != 0) fail("cannot prepare the signal report pipe");
    std::thread([] {
        t_signal_reporter = true;
        SignalFault fault{};
        ssize_t n;
        do { n = read(g_signal_pipe[0], &fault, sizeof fault); } while (n < 0 && errno == EINTR);
        if (n != sizeof fault) std::_Exit(kStopExitCode);
        write_report_file(g_native_path, fault.line.bytes, fault.line.size);
        write_standard_error(fault.line.bytes, fault.line.size);
        if (fault.nested) _exit(kStopExitCode);
        static Context fallback{};
        stop_set_current_context(fault.context);
        guest_stop(fault.context ? *fault.context : fallback, StopReason::MemoryFault, fault.address, fault.ip, fault.access);
    }).detach();
}

[[noreturn]] void report_signal_fault(Context* context, u64 address, u64 ip, const char* access) {
    const bool reporting = g_published.load(std::memory_order_acquire);
    const bool first = !g_signal_received.test_and_set(std::memory_order_relaxed);
    if (first || t_signal_reporter) {
        SignalFault fault{context, address, ip, access, reporting, {}};
        SignalLine& line = fault.line;
        line.append("{\"command\": \"run\", \"ok\": false, \"end\": {\"reason\": \"");
        line.append(reporting ? g_reason : "memory_fault");
        line.append(reporting ? "\", \"degraded\": true}, \"guest_stop_report_failed\": {" : "\", \"degraded\": true}, \"signal_fault\": {");
        line.append("\"phase\": \"");
        line.append(g_phase.load(std::memory_order_relaxed));
        line.append("\", \"address\": \"");
        line.hex(address);
        line.append("\", \"host_ip\": \"");
        line.hex(ip);
        line.append("\", \"access\": \"");
        line.append(access);
        line.append("\"}}\n");
        if (t_signal_reporter) {
            // The reporter itself faulted. The thread that sent the first packet still enforces the deadline.
            write_report_file(g_native_path, line.bytes, line.size);
            write_standard_error(line.bytes, line.size);
            _exit(kStopExitCode);
        }
        // Only the winning signal writes this pre-created, empty pipe. The fixed packet fits in one atomic write.
        ssize_t n;
        do { n = write(g_signal_pipe[1], &fault, sizeof fault); } while (n < 0 && errno == EINTR);
        if (n != sizeof fault) _exit(kStopExitCode);
    }
    // A fault can interrupt the thread that holds a lock the full reporter needs. Bound its wait independently.
    const unsigned ms = g_limit_ms.load(std::memory_order_relaxed);
    timespec left{ms / 1000, static_cast<long>(ms % 1000) * 1000000};
    while (nanosleep(&left, &left) == -1 && errno == EINTR) {}
    _exit(kStopExitCode);
}
#endif

// ---- the tests -----------------------------------------------------------------------------------------------------------------------------

namespace {

std::mutex g_blocker;  // locked by the helper thread of the "hook-hang" child, for ever

void hook_fault(const std::string&) { *static_cast<volatile int*>(reinterpret_cast<void*>(8)) = 1; }  // a fault of this executable's own code, inside the report

void hook_hang(const std::string&) {
    std::lock_guard lock(g_blocker);  // never granted
}

void hook_slow(const std::string&) { std::this_thread::sleep_for(std::chrono::milliseconds(150)); }

#ifdef _WIN32
// Another thread takes one of the process's own locks and never gives it back, and the hook never returns: only report_fail_exit can end this.
void block_behind(DWORD(WINAPI* holder)(void*)) {
    const HANDLE held = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    CreateThread(nullptr, 0, holder, held, 0, nullptr);
    WaitForSingleObject(held, INFINITE);
    Sleep(INFINITE);
}
void hook_heap_lock(const std::string&) {
    block_behind([](void* held) -> DWORD {
        HeapLock(GetProcessHeap());
        SetEvent(held);
        Sleep(INFINITE);
        return 0;
    });
}
void hook_loader_lock(const std::string&) {
    block_behind([](void* held) -> DWORD {
        using LockLoader = LONG(NTAPI*)(ULONG, ULONG*, ULONG_PTR*);
        ULONG state = 0;
        ULONG_PTR cookie = 0;
        reinterpret_cast<LockLoader>(reinterpret_cast<void*>(GetProcAddress(GetModuleHandleW(L"ntdll.dll"), "LdrLockLoaderLock")))(0, &state, &cookie);
        SetEvent(held);
        Sleep(INFINITE);
        return 0;
    });
}
#endif

}  // namespace

[[noreturn]] void stop_test_child(std::string_view mode, const fs::path& directory) {
#ifdef _WIN32
    SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX);  // the deliberate faults must not raise Windows Error Reporting's window
#endif
    static Context context{};
    context.thread_id = 7;
    const std::string file = display(directory / std::format("stop-selftest-{}.json", mode));
    report_watchdog_configure(file.c_str(), 700);
    arena_install_fault_handler();  // as in a run: a fault in this executable's own code is a stop
    if (mode == "bad-text") {
        guest_stop(context, StopReason::Trap, 0x4000, 7, reinterpret_cast<const char*>(0x10));  // a text pointer that points nowhere
    } else if (mode == "hook-fault") {
        stop_set_hook(hook_fault);
        guest_stop(context, StopReason::Trap, 0x4000, 7, "the hook faults");
    } else if (mode == "hook-hang") {
        std::thread([] {
            g_blocker.lock();  // held for good
            std::this_thread::sleep_for(std::chrono::hours(1));
        }).detach();
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        stop_set_hook(hook_hang);
        guest_stop(context, StopReason::Trap, 0x4000, 7, "the hook never returns");
#ifdef _WIN32
    } else if (mode == "heap-lock" || mode == "loader-lock") {
        stop_set_hook(mode == "heap-lock" ? hook_heap_lock : hook_loader_lock);
        guest_stop(context, StopReason::Trap, 0x4000, 7, "the hook blocks behind a lost process lock");
#endif
    } else if (mode == "runtime-copy") {
        stop_set_current_context(&context);
        volatile size_t size = 2;  // a size known at run time only, so that the C runtime's memcpy makes the access
        const u16 value = 7;
        std::memcpy(reinterpret_cast<void*>(0x3f), &value, size);
    } else if (mode == "two-threads") {
        stop_set_hook(hook_slow);
        std::thread other([] {
            static Context second{};
            second.thread_id = 8;
            guest_stop(second, StopReason::Break, 0x5000, 1, "the second thread stops too");
        });
        guest_stop(context, StopReason::Trap, 0x4000, 7, "the first thread stops");
        other.join();
    }
    std::_Exit(91);  // the stop did not end the process
}

// Run the same executable directly. Paths must survive Unicode and shell metacharacters.
int run_report_test_child(const char* test, const char* mode, const fs::path& argument, const fs::path& stderr_file) {
#ifdef _WIN32
    std::wstring exe(32768, L'\0');
    const DWORD length = GetModuleFileNameW(nullptr, exe.data(), static_cast<DWORD>(exe.size()));
    if (!length || length == exe.size()) return -1;
    exe.resize(length);
    std::wstring command = std::format(L"\"{}\" {} --child {} \"{}\"", exe, utf8_path(test).native(), utf8_path(mode).native(), argument.native());
    SECURITY_ATTRIBUTES sa{sizeof sa, nullptr, TRUE};
    const HANDLE err = CreateFileW(stderr_file.c_str(), GENERIC_WRITE, FILE_SHARE_READ, &sa, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (err == INVALID_HANDLE_VALUE) return -1;
    STARTUPINFOW start{};
    start.cb = sizeof start;
    start.dwFlags = STARTF_USESTDHANDLES;
    start.hStdInput = GetStdHandle(STD_INPUT_HANDLE);
    start.hStdOutput = GetStdHandle(STD_OUTPUT_HANDLE);
    start.hStdError = err;
    PROCESS_INFORMATION process{};
    const BOOL launched = CreateProcessW(exe.c_str(), command.data(), nullptr, nullptr, TRUE, CREATE_NO_WINDOW, nullptr, nullptr, &start, &process);
    CloseHandle(err);
    if (!launched) return -1;
    CloseHandle(process.hThread);
    DWORD code = 0;
    const bool exited = WaitForSingleObject(process.hProcess, 30'000) == WAIT_OBJECT_0 && GetExitCodeProcess(process.hProcess, &code);
    if (!exited) TerminateProcess(process.hProcess, 1);  // a child that cannot end is a failed test, not a hanging one
    CloseHandle(process.hProcess);
    return exited ? static_cast<int>(code) : -1;
#else
    const pid_t child = fork();
    if (child == 0) {
        const int fd = open(stderr_file.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
        if (fd < 0 || dup2(fd, STDERR_FILENO) < 0) _exit(127);
        if (fd != STDERR_FILENO) close(fd);
        execl("/proc/self/exe", "ttyd-tool", test, "--child", mode, argument.c_str(), static_cast<char*>(nullptr));
        _exit(127);
    }
    if (child < 0) return -1;
    int status;
    pid_t waited;
    do { waited = waitpid(child, &status, 0); } while (waited < 0 && errno == EINTR);
    if (waited != child) return -1;
    if (WIFEXITED(status)) return WEXITSTATUS(status);
    if (WIFSIGNALED(status)) return 128 + WTERMSIG(status);
    return -1;
#endif
}

void stop_recovery_selftest(const fs::path& directory, const std::function<void(std::string_view, bool)>& check) {
    std::error_code ec;
    fs::create_directories(directory, ec);
    struct Result {
        int code = -1;
        std::string error_text, file_text;
        double seconds = 0;
    };
    auto run_child = [&](const char* mode) {
        const fs::path err = directory / std::format("stop-selftest-{}.err", mode), json = directory / std::format("stop-selftest-{}.json", mode);
        fs::remove(json, ec);
        const auto started = std::chrono::steady_clock::now();
        Result r;
        r.code = run_report_test_child("stop-test", mode, directory, err);
        r.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        auto slurp = [&](const fs::path& p) {
            try {
                const std::vector<u8> bytes = read_file(p);
                return std::string(bytes.begin(), bytes.end());
            } catch (const std::exception&) {
                return std::string();
            }
        };
        r.error_text = slurp(err);
        r.file_text = slurp(json);
        fs::remove(err, ec);
        fs::remove(json, ec);
        return r;
    };
    auto has = [](const std::string& text, std::string_view needle) { return text.find(needle) != std::string::npos; };
    {
        const Result r = run_child("bad-text");
        check("stop: a stop whose text pointer points nowhere still reports (the text is read with checked reads) and ends the process with the stop exit code",
              r.code == kStopExitCode && has(r.error_text, "\"reason\": \"trap\"") && has(r.error_text, "unreadable") && !has(r.error_text, "guest_stop_report_failed"));
    }
    {
        const Result r = run_child("hook-fault");
        check("stop: a fault inside the report's hook ends the process with a minimal report (reason, phase, degraded) in the report file and on standard error",
              r.code == kStopExitCode && has(r.error_text, "guest_stop_report_failed") && has(r.file_text, "\"degraded\": true") && has(r.file_text, "\"reason\": \"trap\""));
    }
    {
        const Result r = run_child("hook-hang");
        check("stop: a hook that blocks for ever is ended by the watchdog (within 5 s) with the minimal report naming the phase",
              r.code == kStopExitCode && r.seconds < 5.0 && has(r.error_text, "did not finish") && has(r.file_text, "\"degraded\": true") && has(r.file_text, "\"phase\": \"the hook\""));
    }
#ifdef _WIN32
    for (const char* mode : {"heap-lock", "loader-lock"}) {
        const Result r = run_child(mode);
        check(std::format("stop: a report blocked while another thread holds the process's {} for ever is still ended (within 5 s) with the minimal report", mode[0] == 'h' ? "heap lock" : "loader lock"),
              r.code == kStopExitCode && r.seconds < 5.0 && has(r.error_text, "did not finish") && has(r.file_text, "\"degraded\": true"));
    }
#endif
    {
        const Result r = run_child("runtime-copy");
        check("stop: a copy to a bad guest address inside the C runtime is a memory fault stop", r.code == kStopExitCode && has(r.error_text, "\"reason\": \"memory_fault\""));
    }
    {
        const Result r = run_child("two-threads");
        check("stop: two threads that stop at the same time end the process once, with one report", r.code == kStopExitCode && r.seconds < 5.0 && has(r.error_text, "\"guest_stop\""));
    }
}

}  // namespace ttyd
