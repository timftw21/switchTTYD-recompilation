#include "diagnostics/crash_ring.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <mutex>
#include <string>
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
#include <sys/mman.h>
#include <unistd.h>
#endif

#include "diagnostics/crash_ring.h"
#include "graphics/vk_diag.h"

namespace ttyd {

namespace {

constexpr u32 kHeaderBytes = 4096, kAreaBytes = 8192, kRecordsAt = kHeaderBytes + kAreaBytes;
constexpr u32 kPoolsAt = kRecordsAt + kCrashRingRecords * kCrashRingRecordBytes, kPoolEntries = 1024, kPoolBytes = 32;
constexpr u32 kFileBytes = kPoolsAt + kPoolEntries * kPoolBytes;
constexpr char kMagic[] = "TTYDCRASH1\n";
constexpr u32 kUsedAt = 40;  // the header's count of bytes used in the crash area

u8* g_map = nullptr;
std::atomic<u32> g_exceptions_logged{0};

u32* used_counter() { return reinterpret_cast<u32*>(g_map + kUsedAt); }

// Appends `length` bytes of text to the crash area; what does not fit is dropped.
void area_write(const char* text, size_t length) {
    if (!g_map || length == 0) return;
    std::atomic_ref<u32> used(*used_counter());
    const u32 at = used.fetch_add(static_cast<u32>(length));
    if (at >= kAreaBytes) return;
    const size_t room = std::min<size_t>(length, kAreaBytes - at);
    std::memcpy(g_map + kHeaderBytes + at, text, room);
}

#ifdef _WIN32

HANDLE g_file = INVALID_HANDLE_VALUE, g_mapping = nullptr;

const char* exception_name(DWORD code) {
    switch (code) {
        case EXCEPTION_ACCESS_VIOLATION: return "ACCESS_VIOLATION";
        case EXCEPTION_IN_PAGE_ERROR: return "IN_PAGE_ERROR";
        case EXCEPTION_ILLEGAL_INSTRUCTION: return "ILLEGAL_INSTRUCTION";
        case EXCEPTION_STACK_OVERFLOW: return "STACK_OVERFLOW";
        case EXCEPTION_INT_DIVIDE_BY_ZERO: return "INT_DIVIDE_BY_ZERO";
        case EXCEPTION_ARRAY_BOUNDS_EXCEEDED: return "ARRAY_BOUNDS_EXCEEDED";
        case EXCEPTION_PRIV_INSTRUCTION: return "PRIV_INSTRUCTION";
        case 0xC0000374: return "HEAP_CORRUPTION";
        default: return nullptr;
    }
}

// One exception as a line of text. Stack only: no allocation, no lock, no C++ runtime beyond snprintf (this may run in a thread that is dying inside a driver).
void log_exception(EXCEPTION_POINTERS* info, const char* how) {
    const EXCEPTION_RECORD& r = *info->ExceptionRecord;
    const u64 at = reinterpret_cast<u64>(r.ExceptionAddress);
    char module[MAX_PATH] = "?";
    u64 base = 0;
    HMODULE m = nullptr;
    if (GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, reinterpret_cast<LPCSTR>(r.ExceptionAddress), &m) && m) {
        base = reinterpret_cast<u64>(m);
        char path[MAX_PATH];
        if (GetModuleFileNameA(m, path, MAX_PATH)) {
            const char* name = std::strrchr(path, '\\');
            std::snprintf(module, sizeof module, "%s", name ? name + 1 : path);
        }
    }
    char kind[96] = "";
    if (r.ExceptionCode == EXCEPTION_ACCESS_VIOLATION && r.NumberParameters >= 2)
        std::snprintf(kind, sizeof kind, " %s of 0x%llx", r.ExceptionInformation[0] == 1 ? "write" : r.ExceptionInformation[0] == 8 ? "execute" : "read", static_cast<unsigned long long>(r.ExceptionInformation[1]));
    const CONTEXT& c = *info->ContextRecord;
    char line[720];
    const int n = std::snprintf(line, sizeof line,
                                "%s: exception 0x%08lx %s%s at 0x%llx in %s+0x%llx, thread %lu, last command noted %llu; rax=0x%llx rcx=0x%llx rdx=0x%llx r8=0x%llx r9=0x%llx rsp=0x%llx\n", how,
                                static_cast<unsigned long>(r.ExceptionCode), exception_name(r.ExceptionCode) ? exception_name(r.ExceptionCode) : "?", kind, static_cast<unsigned long long>(at), module,
                                static_cast<unsigned long long>(base ? at - base : 0), static_cast<unsigned long>(GetCurrentThreadId()), static_cast<unsigned long long>(vk_diag_commands_noted()),
                                static_cast<unsigned long long>(c.Rax), static_cast<unsigned long long>(c.Rcx), static_cast<unsigned long long>(c.Rdx), static_cast<unsigned long long>(c.R8),
                                static_cast<unsigned long long>(c.R9), static_cast<unsigned long long>(c.Rsp));
    if (n > 0) area_write(line, std::min<size_t>(static_cast<size_t>(n), sizeof line - 1));
    if (g_map) FlushViewOfFile(g_map, kFileBytes);
}

// After the arena's own handler (a demand fault continues, a guest fault stops the run with a report): what reaches this is not the guest's. Logged and passed on, so the process dies as
// it did before. First-chance faults in libraries that handle them themselves are logged too (at most 32 lines); the fatal one is the last line, marked by the unhandled filter.
LONG CALLBACK vectored(EXCEPTION_POINTERS* info) {
    if (!exception_name(info->ExceptionRecord->ExceptionCode)) return EXCEPTION_CONTINUE_SEARCH;
    if (g_exceptions_logged.fetch_add(1) < 32) log_exception(info, "first-chance");
    return EXCEPTION_CONTINUE_SEARCH;
}

// The device report (checkpoints, the commands around them, VK_EXT_device_fault) made from a thread of its own: the dying thread may hold the driver's locks, so it is never made there.
DWORD WINAPI device_report_thread(LPVOID) {
    const std::string report = vk_diag_device_lost_report();
    const std::string line = "device report after the fatal exception (the driver may not have reported the loss yet):" + report + "\n";
    area_write(line.data(), line.size());
    std::fprintf(stderr, "%s", line.c_str());
    if (g_map) FlushViewOfFile(g_map, kFileBytes);
    return 0;
}

LONG WINAPI unhandled(EXCEPTION_POINTERS* info) {
    log_exception(info, "UNHANDLED (the process dies)");
    // A fault inside the graphics driver usually follows a GPU fault that the driver has not yet returned as VK_ERROR_DEVICE_LOST, so the device-lost report would never be made. When
    // the back end has noted commands, ask for it now, from another thread, waiting at most 3 s (a driver lock the dying thread holds would block it).
    static std::atomic<bool> asked{false};
    if (vk_diag_commands_noted() > 0 && !asked.exchange(true)) {
        if (HANDLE t = CreateThread(nullptr, 0, device_report_thread, nullptr, 0, nullptr)) {
            if (WaitForSingleObject(t, 3000) != WAIT_OBJECT_0) {
                static const char timeout[] = "device report after the fatal exception: no answer from the driver within 3 s\n";
                area_write(timeout, sizeof timeout - 1);
                if (g_map) FlushViewOfFile(g_map, kFileBytes);
            }
            CloseHandle(t);
        }
    }
    return EXCEPTION_CONTINUE_SEARCH;
}

bool map_file(const fs::path& file) {
    if (g_map) {
        UnmapViewOfFile(g_map);
        CloseHandle(g_mapping);
        CloseHandle(g_file);
        g_map = nullptr;
    }
    g_file = CreateFileW(file.c_str(), GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (g_file == INVALID_HANDLE_VALUE) return false;
    g_mapping = CreateFileMappingW(g_file, nullptr, PAGE_READWRITE, 0, kFileBytes, nullptr);
    if (!g_mapping) return false;
    g_map = static_cast<u8*>(MapViewOfFile(g_mapping, FILE_MAP_WRITE, 0, 0, kFileBytes));
    return g_map != nullptr;
}

void install_handlers() {
    static bool installed = false;
    if (installed) return;
    installed = true;
    AddVectoredExceptionHandler(0, vectored);  // last: after the arena's handler (first = 1), which takes the guest's own faults
    SetUnhandledExceptionFilter(unhandled);
}

#else

bool map_file(const fs::path& file) {
    const int fd = open(file.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) return false;
    if (ftruncate(fd, kFileBytes) != 0) return false;
    void* view = mmap(nullptr, kFileBytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd);
    g_map = view == MAP_FAILED ? nullptr : static_cast<u8*>(view);
    return g_map != nullptr;
}

void install_handlers() {}  // Windows first: the signal handlers wait for Linux

#endif

}  // namespace

bool crash_ring_start(const fs::path& file) {
    std::error_code ec;
    if (!file.parent_path().empty()) fs::create_directories(file.parent_path(), ec);
    if (!map_file(file)) return false;
    std::memset(g_map, 0, kFileBytes);
    std::memcpy(g_map, kMagic, sizeof kMagic - 1);
    const u32 record = kCrashRingRecordBytes, count = kCrashRingRecords;
    std::memcpy(g_map + 16, &record, 4);
    std::memcpy(g_map + 20, &count, 4);
#ifdef _WIN32
    const u32 pid = GetCurrentProcessId();
#else
    const u32 pid = static_cast<u32>(getpid());
#endif
    std::memcpy(g_map + 24, &pid, 4);
    install_handlers();
    return true;
}

bool crash_ring_active() { return g_map != nullptr; }

void crash_ring_record(u64 seq, const char* text) {
    if (!g_map || seq == 0) return;
    u8* slot = g_map + kRecordsAt + kCrashRingRecordBytes * (seq % kCrashRingRecords);
    char buffer[kCrashRingRecordBytes - 8] = {};
    std::memcpy(buffer, text, strnlen(text, sizeof buffer - 1));  // the text cut to what fits and ended with a NUL, as snprintf("%s") did (without its call: it allocates)
    std::atomic_ref<u64> number(*reinterpret_cast<u64*>(slot));
    number.store(0, std::memory_order_relaxed);  // the slot is being rewritten: not whole until its number is back
    std::atomic_thread_fence(std::memory_order_release);
    std::memcpy(slot + 8, buffer, sizeof buffer);
    number.store(seq, std::memory_order_release);
}

void crash_ring_record_binary(u64 seq, const void* bytes, size_t size) {
    if (!g_map || seq == 0 || size > kCrashRingRecordBytes - 8) return;
    u8* slot = g_map + kRecordsAt + kCrashRingRecordBytes * (seq % kCrashRingRecords);
    std::atomic_ref<u64> number(*reinterpret_cast<u64*>(slot));
    number.store(0, std::memory_order_relaxed);  // the slot is being rewritten: not whole until its number is back
    std::atomic_thread_fence(std::memory_order_release);
    std::memcpy(slot + 8, bytes, size);
    number.store(seq, std::memory_order_release);
}

void crash_ring_pool(u64 base, u64 size, bool added) {
    static std::mutex lock;
    if (!g_map || size == 0) return;
    std::lock_guard guard(lock);
    u64* table = reinterpret_cast<u64*>(g_map + kPoolsAt);
    if (added) {
        for (u32 i = 0; i < kPoolEntries; ++i)
            if (table[4 * i + 1] == 0) {
                table[4 * i] = base;
                table[4 * i + 1] = base + size;
                return;
            }
    } else {
        for (u32 i = 0; i < kPoolEntries; ++i)
            if (table[4 * i] == base && table[4 * i + 1] != 0) {
                table[4 * i + 1] = 0;
                return;
            }
    }
}

void crash_ring_append(const char* text, bool to_stderr) {
    if (to_stderr) {
        // The standard handle, not stdio: a dying thread may be one that another thread's stdio lock (or a stopped thread's) would block, and this is the line that must get out.
#ifdef _WIN32
        DWORD written = 0;
        WriteFile(GetStdHandle(STD_ERROR_HANDLE), text, static_cast<DWORD>(std::strlen(text)), &written, nullptr);
#else
        const ssize_t ignored = write(2, text, std::strlen(text));
        (void)ignored;
#endif
    }
    area_write(text, std::strlen(text));
    if (g_map && std::strchr(text, '\n') == nullptr) area_write("\n", 1);
}

void crash_ring_end(const char* text) {
    if (!g_map) return;
    crash_ring_append(text);
#ifdef _WIN32
    FlushViewOfFile(g_map, kFileBytes);
#endif
}

// ---- reading ---------------------------------------------------------------------------------------------------------------------------------------

namespace {

struct CrashFile {
    u32 pid = 0, area_used = 0;
    std::vector<std::string> area_lines;
    std::vector<std::pair<u64, std::string>> records;
    std::vector<std::pair<u64, u64>> pools;
};

bool parse_file(const fs::path& file, CrashFile& out, std::string& why) {
    std::vector<u8> bytes;
    try {
        bytes = read_file(file);
    } catch (const std::exception& e) {
        why = e.what();
        return false;
    }
    if (bytes.size() < kFileBytes || std::memcmp(bytes.data(), kMagic, sizeof kMagic - 1) != 0) {
        why = "not a crash forensics file";
        return false;
    }
    std::memcpy(&out.pid, &bytes[24], 4);
    std::memcpy(&out.area_used, &bytes[kUsedAt], 4);
    const size_t used = std::min<size_t>(out.area_used, kAreaBytes);
    std::string area(reinterpret_cast<const char*>(&bytes[kHeaderBytes]), used);
    while (!area.empty() && area.back() == '\0') area.pop_back();
    for (size_t at = 0; at < area.size();) {
        size_t end = area.find('\n', at);
        if (end == std::string::npos) end = area.size();
        if (end > at) out.area_lines.push_back(area.substr(at, end - at));
        at = end + 1;
    }
    for (u32 i = 0; i < kCrashRingRecords; ++i) {
        const u8* slot = &bytes[kRecordsAt + kCrashRingRecordBytes * i];
        u64 seq;
        std::memcpy(&seq, slot, 8);
        if (seq == 0 || seq % kCrashRingRecords != i) continue;  // an empty or half-written slot
        if (slot[8] == VkDiagCrashRecord::kTag) {  // a compact record: its text is made now
            VkDiagCrashRecord record;
            std::memcpy(&record, slot + 8, sizeof record);
            record.kind[sizeof record.kind - 1] = 0;
            record.storage_count = std::min<u8>(record.storage_count, 4);
            record.uniform_count = std::min<u8>(record.uniform_count, 3);
            for (auto& hash : record.hash) hash[sizeof hash - 1] = 0;
            char text[kCrashRingRecordBytes];
            vk_diag_format_crash_record(text, sizeof text, seq, record);
            out.records.emplace_back(seq, std::string(text));
            continue;
        }
        out.records.emplace_back(seq, std::string(reinterpret_cast<const char*>(slot + 8), strnlen(reinterpret_cast<const char*>(slot + 8), kCrashRingRecordBytes - 8)));
    }
    std::sort(out.records.begin(), out.records.end());
    for (u32 i = 0; i < kPoolEntries; ++i) {
        u64 base, end;
        std::memcpy(&base, &bytes[kPoolsAt + kPoolBytes * i], 8);
        std::memcpy(&end, &bytes[kPoolsAt + kPoolBytes * i + 8], 8);
        if (end != 0) out.pools.emplace_back(base, end);
    }
    std::sort(out.pools.begin(), out.pools.end());
    return true;
}

}  // namespace

bool crash_ring_read(const fs::path& file, JsonWriter& json) {
    CrashFile f;
    std::string why;
    if (!parse_file(file, f, why)) {
        json.field("file", display(file)).field("readable", false).field("why", why);
        return false;
    }
    json.field("file", display(file)).field("readable", true).field("process_id", f.pid).field("crash_area_bytes_used", f.area_used);
    bool ended_cleanly = false, died = false;
    for (const std::string& line : f.area_lines) {
        ended_cleanly |= line.starts_with("clean end");
        died |= line.starts_with("UNHANDLED") || line.starts_with("DEVICE_LOST");
    }
    json.field("ended_cleanly", ended_cleanly).field("died", died);
    json.key("crash_area").begin_array();
    for (const std::string& line : f.area_lines) json.value(line);
    json.end_array();
    json.field("records", static_cast<u64>(f.records.size()));
    if (!f.records.empty()) json.field("first_sequence", f.records.front().first).field("last_sequence", f.records.back().first);
    json.key("commands").begin_array();
    for (const auto& [seq, text] : f.records) json.value(text);
    json.end_array();
    json.key("live_pools").begin_array();  // [base, end) of every pool that was alive at the end, in order of address: where a faulting address falls among them
    for (const auto& [base, end] : f.pools) json.begin_object().field("base", std::format("0x{:x}", base)).field("end", std::format("0x{:x}", end)).end_object();
    json.end_array();
    return true;
}

// ---- the tests ---------------------------------------------------------------------------------------------------------------------------------------

[[noreturn]] void crash_ring_child(std::string_view mode, const fs::path& file) {
#ifdef _WIN32
    SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX);  // the deliberate fault must not raise Windows Error Reporting's window
#endif
    if (!crash_ring_start(file)) std::_Exit(90);
    for (u64 seq = 1; seq <= 300; ++seq) {
        char text[200];
        std::snprintf(text, sizeof text, "#%llu present=%llu queue=0 kind=draw v=abcdef012345 f=0123456789ab a=%llu", static_cast<unsigned long long>(seq), static_cast<unsigned long long>(seq / 4 + 1),
                      static_cast<unsigned long long>(seq * 3));
        crash_ring_record(seq, text);
    }
    crash_ring_pool(0x47ff000, 0x10000, true);
    crash_ring_pool(0x3000000, 0x20000, true);
    crash_ring_pool(0x9000000, 0x30000, true);
    crash_ring_pool(0x3000000, 1, false);  // freed: not in the file's table at the end
    if (mode == "own") {
        *static_cast<volatile int*>(reinterpret_cast<void*>(8)) = 1;  // a write to address 8 from this executable's own code
    } else if (mode == "other") {
#ifdef _WIN32
        using Memset = void* (*)(void*, int, size_t);
        const Memset fill = reinterpret_cast<Memset>(GetProcAddress(GetModuleHandleA("ucrtbase.dll"), "memset"));
        fill(reinterpret_cast<void*>(0x10), 0, 64);  // the fault is inside the C library, not this executable
#endif
    } else if (mode == "lost") {
        vk_diag_note_device_lost("the self-test");
        crash_ring_end("clean end: the self-test's device-lost child ended itself");
        std::_Exit(0);
    }
    std::_Exit(91);  // the fault did not happen
}

void crash_ring_selftest(const fs::path& directory, const std::function<void(std::string_view, bool)>& check) {
    std::error_code ec;
    fs::create_directories(directory, ec);
#ifdef _WIN32
    wchar_t exe_text[MAX_PATH * 2];
    const fs::path exe = GetModuleFileNameW(nullptr, exe_text, MAX_PATH * 2) ? fs::path(exe_text) : fs::path();
#else
    const fs::path exe = fs::read_symlink("/proc/self/exe", ec);
#endif
    auto run_child = [&](const char* mode, const fs::path& file, const fs::path& stderr_file) {
#ifdef _WIN32
        const std::string command = std::format("\"\"{}\" crash-test --child {} \"{}\" 2> \"{}\"\"", display(exe), mode, display(file), display(stderr_file));
#else
        const std::string command = std::format("\"{}\" crash-test --child {} \"{}\" 2> \"{}\"", display(exe), mode, display(file), display(stderr_file));
#endif
        return std::system(command.c_str());
    };
    auto contains = [](const CrashFile& f, std::string_view text) {
        return std::any_of(f.area_lines.begin(), f.area_lines.end(), [&](const std::string& line) { return line.find(text) != std::string::npos; });
    };
    for (const char* mode : {"own", "other"}) {
        const fs::path file = directory / std::format("crash-selftest-{}.bin", mode), err = directory / std::format("crash-selftest-{}.err", mode);
        const int code = run_child(mode, file, err);
        CrashFile f;
        std::string why;
        const bool parsed = parse_file(file, f, why);
        const bool ring = parsed && f.records.size() == kCrashRingRecords && f.records.front().first == 300 - kCrashRingRecords + 1 && f.records.back().first == 300 &&
                          f.records.back().second.find("#300 present=76 queue=0 kind=draw v=abcdef012345") == 0;
        check(std::format("crash ring: a process that dies by a fault ({} the executable) leaves the file: the last 256 of 300 commands, in order, whole", mode), code != 0 && ring);
        check(std::format("crash ring: ... and the table of the live memory pools (three added, one freed: two left, by address) ({})", mode),
              parsed && f.pools.size() == 2 && f.pools[0] == std::make_pair<u64, u64>(0x47ff000, 0x47ff000 + 0x10000) && f.pools[1] == std::make_pair<u64, u64>(0x9000000, 0x9000000 + 0x30000));
        const bool is_other = std::string_view(mode) == "other";
        // (a vectorised memset's first fault is at its first aligned store, not at 0x10: the address of the other-module fault is only checked to be a write)
        const bool handled = parsed && contains(f, "UNHANDLED") && contains(f, "ACCESS_VIOLATION") && contains(f, is_other ? "write of 0x" : "write of 0x8 ") &&
                             contains(f, is_other ? "ucrtbase" : "ttyd-tool") && contains(f, "thread ") && contains(f, "last command noted");
        check(std::format("crash ring: the exception handler writes the fault's address, the module and offset and the thread into the file ({})", mode), handled);
    }
    {
        const fs::path file = directory / "crash-selftest-lost.bin", err = directory / "crash-selftest-lost.err";
        const int code = run_child("lost", file, err);
        CrashFile f;
        std::string why;
        const bool parsed = parse_file(file, f, why);
        std::string stderr_text;
        try {
            const std::vector<u8> bytes = read_file(err);
            stderr_text.assign(bytes.begin(), bytes.end());
        } catch (const std::exception&) {
        }
        check("crash ring: a device-lost report goes to the file and to stderr first", code == 0 && parsed && contains(f, "DEVICE_LOST") && stderr_text.find("DEVICE_LOST") != std::string::npos && contains(f, "clean end"));
    }
    for (const char* mode : {"own", "other", "lost"}) {
        fs::remove(directory / std::format("crash-selftest-{}.bin", mode), ec);
        fs::remove(directory / std::format("crash-selftest-{}.err", mode), ec);
    }
}

}  // namespace ttyd
