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
#include <unistd.h>
#endif

#include "cpu/arena.h"
#include "cpu/context.h"
#include "cpu/stop.h"

namespace ttyd {

namespace {

constexpr unsigned kDefaultLimitMs = 45'000;

// Plain arrays and atomics: written before the watchdog thread starts, read by it and by report_fail_exit with no lock.
char g_path[1024] = "";
char g_reason[96] = "";
char g_detail[512] = "";
std::atomic<unsigned> g_limit_ms{kDefaultLimitMs};
std::atomic<const char*> g_phase{"not started"};
std::atomic<bool> g_started{false}, g_failing{false};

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

void write_report_file(const char* path, const char* text, size_t length) {
    if (!path[0]) return;
#ifdef _WIN32
    const HANDLE file = CreateFileA(path, GENERIC_WRITE, FILE_SHARE_READ, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (file == INVALID_HANDLE_VALUE) return;
    DWORD written = 0;
    WriteFile(file, text, static_cast<DWORD>(length), &written, nullptr);
    CloseHandle(file);
#else
    const int file = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (file < 0) return;
    const ssize_t ignored = write(file, text, length);
    (void)ignored;
    close(file);
#endif
}

void watchdog_main() {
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

void report_watchdog_configure(const char* path, unsigned limit_ms, bool unattended) {
    std::snprintf(g_path, sizeof g_path, "%s", path ? path : "");  // a path is not JSON text: copied as it is
    g_limit_ms.store(limit_ms ? limit_ms : kDefaultLimitMs);
#ifdef _WIN32
    if (unattended) SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX);
#else
    (void)unattended;
#endif
}

void report_watchdog_start(const char* reason, const char* detail) {
    if (g_started.exchange(true)) return;
    copy_safe(g_reason, sizeof g_reason, reason);
    copy_safe(g_detail, sizeof g_detail, detail);
    g_phase.store("starting the report");
    std::thread(watchdog_main).detach();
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
                      "{\"command\": \"run\", \"ok\": false, \"end\": {\"reason\": \"%s\", \"message\": \"the end of the run could not be reported in full: %s\", \"expected\": false, \"degraded\": true}, "
                      "\"report_failure\": {\"what\": \"%s\", \"phase\": \"%s\", \"reason\": \"%s\", \"text\": \"%s\"}}\n",
                      g_reason[0] ? g_reason : "unknown", what_safe, what_safe, g_phase.load(), g_reason, g_detail);
    if (n > 0) write_report_file(g_path, file, std::min<size_t>(static_cast<size_t>(n), sizeof file - 1));
    std::_Exit(code);
}

// ---- the tests -----------------------------------------------------------------------------------------------------------------------------

namespace {

std::mutex g_blocker;  // locked by the helper thread of the "hook-hang" child, for ever

void hook_fault(const std::string&) { *static_cast<volatile int*>(reinterpret_cast<void*>(8)) = 1; }  // a fault of this executable's own code, inside the report

void hook_hang(const std::string&) {
    std::lock_guard lock(g_blocker);  // never granted
}

void hook_slow(const std::string&) { std::this_thread::sleep_for(std::chrono::milliseconds(150)); }

}  // namespace

[[noreturn]] void stop_test_child(std::string_view mode, const fs::path& directory) {
#ifdef _WIN32
    SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX);  // the deliberate faults must not raise Windows Error Reporting's window
#endif
    static Context context{};
    context.thread_id = 7;
    const std::string file = (directory / std::format("stop-selftest-{}.json", mode)).string();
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

void stop_recovery_selftest(const fs::path& directory, const std::function<void(std::string_view, bool)>& check) {
    std::error_code ec;
    fs::create_directories(directory, ec);
#ifdef _WIN32
    wchar_t exe_text[MAX_PATH * 2];
    const fs::path exe = GetModuleFileNameW(nullptr, exe_text, MAX_PATH * 2) ? fs::path(exe_text) : fs::path();
#else
    const fs::path exe = fs::read_symlink("/proc/self/exe", ec);
#endif
    struct Result {
        int code = -1;
        std::string error_text, file_text;
        double seconds = 0;
    };
    auto run_child = [&](const char* mode) {
        const fs::path err = directory / std::format("stop-selftest-{}.err", mode), json = directory / std::format("stop-selftest-{}.json", mode);
        fs::remove(json, ec);
#ifdef _WIN32
        const std::string command = std::format("\"\"{}\" stop-test --child {} \"{}\" 2> \"{}\"\"", display(exe), mode, display(directory), display(err));
#else
        const std::string command = std::format("\"{}\" stop-test --child {} \"{}\" 2> \"{}\"", display(exe), mode, display(directory), display(err));
#endif
        const auto started = std::chrono::steady_clock::now();
        Result r;
        r.code = std::system(command.c_str());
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
    {
        const Result r = run_child("two-threads");
        check("stop: two threads that stop at the same time end the process once, with one report", r.code == kStopExitCode && r.seconds < 5.0 && has(r.error_text, "\"guest_stop\""));
    }
}

}  // namespace ttyd
