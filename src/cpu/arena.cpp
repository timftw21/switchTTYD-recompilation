#include "cpu/arena.h"
#include "system/mods.h"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <print>
#include <vector>

#include "common/sha256.h"
#include "cpu/report_watchdog.h"
#include "cpu/service_entries.h"
#include "cpu/stop.h"

#ifdef _WIN32
#include <windows.h>
#include <memoryapi.h>
#pragma comment(lib, "onecore.lib")
#else
#include <fcntl.h>
#include <linux/falloc.h>
#include <signal.h>
#include <ucontext.h>
#include <unistd.h>
#include <sys/mman.h>
#endif

namespace ttyd {

namespace {

bool protect_demand(u64 begin, u64 end, ArenaAccess access);

bool g_reserved = false;
u64 g_carve_next = 0;
bool g_handler_installed = false;

u64 page_down(u64 v) { return v & ~(kPageSize - 1); }
u64 page_up(u64 v) { return (v + kPageSize - 1) & ~(kPageSize - 1); }

void check_inside(u64 address, u64 size, const char* what) {
    if (size == 0 || address < layout::kArenaBase || address + size > layout::kArenaEnd || address + size < address)
        fail("{}: range 0x{:x}+0x{:x} is outside the guest arena", what, address, size);
}

#ifdef _WIN32
// Splitting a placeholder leaves both neighbours reserved. A returned view can later be
// replaced independently at guest page granularity, including unaligned transfer offsets.
SRWLOCK g_reservation_lock = SRWLOCK_INIT;
struct ReservationGuard {
    ReservationGuard() { AcquireSRWLockExclusive(&g_reservation_lock); }
    ~ReservationGuard() { ReleaseSRWLockExclusive(&g_reservation_lock); }
};
bool isolate_placeholder(u64 at, u64 bytes) {
    MEMORY_BASIC_INFORMATION info{};
    if (!VirtualQuery(reinterpret_cast<void*>(at), &info, sizeof info) || info.State != MEM_RESERVE || info.AllocationProtect != PAGE_NOACCESS) return false;
    if (reinterpret_cast<u64>(info.AllocationBase) == at && info.RegionSize == bytes) return true;
    return VirtualFree(reinterpret_cast<void*>(at), bytes, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER) != FALSE;
}
#endif

}  // namespace

bool arena_reserved() { return g_reserved; }

void arena_reserve() {
    if (g_reserved) return;
#ifdef _WIN32
    // Placeholders allow private write-watch allocations and views of shared guest pages at fixed addresses.
    void* p = VirtualAlloc2(GetCurrentProcess(), reinterpret_cast<void*>(layout::kArenaBase), layout::kArenaSize, MEM_RESERVE | MEM_RESERVE_PLACEHOLDER, PAGE_NOACCESS, nullptr, 0);
    if (p != reinterpret_cast<void*>(layout::kArenaBase)) {
        const DWORD error = GetLastError();
        if (p) VirtualFree(p, 0, MEM_RELEASE);
        // Name the first thing inside the range, so the failure says what is in the way.
        std::string culprit = "nothing found in the range (the reservation itself failed)";
        for (u64 at = layout::kArenaBase; at < layout::kArenaEnd;) {
            MEMORY_BASIC_INFORMATION info{};
            if (VirtualQuery(reinterpret_cast<void*>(at), &info, sizeof info) == 0) break;
            if (info.State != MEM_FREE) {
                culprit = std::format("0x{:x}+0x{:x} is {} memory ({})", reinterpret_cast<u64>(info.BaseAddress), static_cast<u64>(info.RegionSize),
                                      info.Type == MEM_IMAGE ? "image" : info.Type == MEM_MAPPED ? "mapped" : "private", info.State == MEM_RESERVE ? "reserved" : "committed");
                break;
            }
            at = reinterpret_cast<u64>(info.BaseAddress) + info.RegionSize;
        }
        fail("cannot reserve the guest arena at 0x{:x} ({} GiB): the address range is taken or unavailable (Windows error {}); {}",
             layout::kArenaBase, layout::kArenaSize >> 30, error, culprit);
    }
#else
    void* p = mmap(reinterpret_cast<void*>(layout::kArenaBase), layout::kArenaSize, PROT_NONE,
                   MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE | MAP_FIXED_NOREPLACE, -1, 0);
    if (p != reinterpret_cast<void*>(layout::kArenaBase)) {
        if (p != MAP_FAILED) munmap(p, layout::kArenaSize);
        fail("cannot reserve the guest arena at 0x{:x} ({} GiB): the address range is taken or unavailable", layout::kArenaBase,
             layout::kArenaSize >> 30);
    }
#endif
    g_reserved = true;
}

void arena_reserve_or_restart() {
    const char* attempt_text = std::getenv("TTYD_ARENA_ATTEMPT");
    const int attempt_now = attempt_text ? std::atoi(attempt_text) : 0;
    try {
        // Test hook for the restart path: TTYD_ARENA_TEST_TAKEN=n makes the first n attempts fail as if the range were taken.
        if (const char* test = std::getenv("TTYD_ARENA_TEST_TAKEN"); test && attempt_now < std::atoi(test)) fail("simulated: the address range is taken");
        arena_reserve();
        return;
    } catch (const Failure& failure) {
        const char* text = std::getenv("TTYD_ARENA_ATTEMPT");
        const int attempt = text ? std::atoi(text) : 0;
        if (attempt >= 16) throw;
        const std::string next = std::to_string(attempt + 1);
        std::println(stderr, "arena: {}; starting the command again (restart {} of 16)", failure.what(), attempt + 1);
        std::fflush(stderr);
#ifdef _WIN32
        SetEnvironmentVariableA("TTYD_ARENA_ATTEMPT", next.c_str());
        std::wstring command = GetCommandLineW();
        // This executable by its full path, so the search for the program name in the command line cannot
        // pick up another program.
        std::wstring self(32768, L'\0');
        self.resize(GetModuleFileNameW(nullptr, self.data(), static_cast<DWORD>(self.size())));
        if (self.empty()) throw;
        STARTUPINFOW startup{};
        startup.cb = sizeof startup;
        PROCESS_INFORMATION process{};
        if (!CreateProcessW(self.c_str(), command.data(), nullptr, nullptr, TRUE, 0, nullptr, nullptr, &startup, &process)) throw;
        WaitForSingleObject(process.hProcess, INFINITE);
        DWORD code = 1;
        GetExitCodeProcess(process.hProcess, &code);
        CloseHandle(process.hProcess);
        CloseHandle(process.hThread);
        std::fflush(stdout);
        std::_Exit(static_cast<int>(code));
#else
        setenv("TTYD_ARENA_ATTEMPT", next.c_str(), 1);
        std::vector<std::string> args;
        if (std::FILE* f = std::fopen("/proc/self/cmdline", "rb")) {
            std::string all;
            for (int ch; (ch = std::fgetc(f)) != EOF;) all += static_cast<char>(ch);
            std::fclose(f);
            for (size_t at = 0; at < all.size();) {
                args.emplace_back(all.c_str() + at);
                at += args.back().size() + 1;
            }
        }
        if (args.empty()) throw;
        std::vector<char*> argv;
        for (std::string& a : args) argv.push_back(a.data());
        argv.push_back(nullptr);
        execv("/proc/self/exe", argv.data());
        throw;
#endif
    }
}

void arena_commit(u64 address, u64 size) {
    check_inside(address, size, "arena_commit");
    if (!g_reserved) fail("arena_commit: the guest arena is not reserved");
    const u64 begin = page_down(address), end = page_up(address + size);
#ifdef _WIN32
    ReservationGuard guard;
    for (u64 at = begin; at < end;) {
        MEMORY_BASIC_INFORMATION info{};
        if (!VirtualQuery(reinterpret_cast<void*>(at), &info, sizeof info)) fail("cannot query guest memory");
        const u64 bytes = std::min(end, reinterpret_cast<u64>(info.BaseAddress) + info.RegionSize) - at;
        void* ptr = reinterpret_cast<void*>(at);
        if (info.State == MEM_RESERVE && info.AllocationProtect == PAGE_NOACCESS) {
            if (!isolate_placeholder(at, bytes) ||
                !VirtualAlloc2(GetCurrentProcess(), ptr, bytes, MEM_RESERVE | MEM_REPLACE_PLACEHOLDER | MEM_WRITE_WATCH, PAGE_READWRITE, nullptr, 0))
                fail("cannot reserve guest storage at 0x{:x} (Windows error {})", at, GetLastError());
        }
        if (!VirtualAlloc(ptr, bytes, MEM_COMMIT, PAGE_READWRITE)) fail("cannot commit guest storage at 0x{:x} (Windows error {})", at, GetLastError());
        at += bytes;
    }
#else
    if (mprotect(reinterpret_cast<void*>(begin), end - begin, PROT_READ | PROT_WRITE) != 0)
        fail("cannot commit guest memory 0x{:x}+0x{:x}", begin, end - begin);
#endif
}

namespace {
void protect_host(u64 begin, u64 end, ArenaAccess access) {
#ifdef _WIN32
    const DWORD protection = access == ArenaAccess::None ? PAGE_NOACCESS : access == ArenaAccess::ReadOnly ? PAGE_READONLY : PAGE_READWRITE;
    DWORD old = 0;
    while (begin < end) {
        MEMORY_BASIC_INFORMATION info{};
        if (!VirtualQuery(reinterpret_cast<void*>(begin), &info, sizeof info)) fail("cannot query guest protection");
        const u64 stop = std::min(end, reinterpret_cast<u64>(info.BaseAddress) + info.RegionSize);
        if (!VirtualProtect(reinterpret_cast<void*>(begin), stop - begin, protection, &old)) fail("cannot protect guest memory (Windows error {})", GetLastError());
        begin = stop;
    }
#else
    const int protection = access == ArenaAccess::None ? PROT_NONE : access == ArenaAccess::ReadOnly ? PROT_READ : PROT_READ | PROT_WRITE;
    if (mprotect(reinterpret_cast<void*>(begin), end - begin, protection) != 0)
        fail("cannot change the access of guest memory 0x{:x}+0x{:x}", begin, end - begin);
#endif
}
}  // namespace

void arena_protect(u64 address, u64 size, ArenaAccess access) {
    check_inside(address, size, "arena_protect");
    const u64 begin = page_down(address), end = page_up(address + size);
    if (!protect_demand(begin, end, access)) protect_host(begin, end, access);
}

void arena_map_images(const GuestTables& tables, const fs::path& image_dir, const ModPackage* mods) {
    arena_reserve();
    for (size_t i = 0; i < tables.module_count; ++i) {
        const GuestModuleInfo& m = tables.modules[i];
        const fs::path file = image_dir / m.image_file;
        if (!fs::exists(file)) fail("{} not found; run ttyd-tool recompile --stage link first", display(file));
        const std::vector<u8> image = read_file(file);
        if (image.size() != m.image_bytes)
            fail("{} has {} bytes, the generated code expects {}; regenerate with ttyd-tool recompile --stage all", display(file), image.size(), m.image_bytes);
        if (hex(Sha256::of(image)) != m.image_sha256)
            fail("{} does not match the image the code was generated from (SHA-256 differs); regenerate with ttyd-tool recompile --stage all", display(file));
        const u64 memory_size = m.data_offset + m.data_size + m.bss_size;
        arena_commit(m.base, memory_size);
        std::memcpy(reinterpret_cast<void*>(m.base), image.data(), image.size());  // .bss stays zero
        // Only the private guest copy changes. Executable edits already have matching native bodies.
        if (mods && std::string_view(m.name) == "main") {
            mods->validate(m.text_size, image.size());
            for (const auto& [offset, bytes] : mods->writes)
                std::memcpy(reinterpret_cast<void*>(m.base + offset), bytes.data(), bytes.size());
        }
        arena_protect(m.base, m.rodata_offset + m.rodata_size, ArenaAccess::ReadOnly);
    }
    if (g_carve_next == 0) g_carve_next = layout::align_up(tables.bindings_end, layout::kModuleAlignment);
}

u64 arena_carve(u64 size, u64 alignment) {
    if (g_carve_next == 0) fail("arena_carve: no modules are mapped yet");
    if (alignment < kPageSize) alignment = kPageSize;
    const u64 address = layout::align_up(g_carve_next, alignment);
    arena_commit(address, size);
    g_carve_next = address + page_up(size);
    return address;
}

static_assert(layout::kRuntimeEntrySlots == kRuntimeEntryCount, "layout.h and dispatch.h must agree on the runtime entries");
static_assert(layout::kServiceEntrySlots == kServiceEntryCapacity, "layout.h and service_entries.h must agree on the service entries");

namespace {

// Commit nearby mapped pages together. The guest can map and protect individual 4 KiB pages.
struct DemandGranule {
    std::atomic_flag busy{};
    u16 valid{}, committed{}, readable{}, writable{};
#ifdef _WIN32
    HANDLE backing{};
#endif

    struct Guard {
        DemandGranule& g;
        explicit Guard(DemandGranule& granule) : g(granule) {
            while (g.busy.test_and_set(std::memory_order_acquire)) __builtin_ia32_pause();
        }
        ~Guard() { g.busy.clear(std::memory_order_release); }
    };
};
struct DemandRange {
    std::atomic<u64> capacity{};
    u64 begin{};
    DemandGranule* granules{};
#ifndef _WIN32
    int backing = -1;
#endif
};
DemandRange g_demand[8];
std::atomic<u64> g_demand_bytes{};
static_assert(kDemandGranule == 16 * kPageSize);

DemandRange* demand_range(u64 address) {
    for (auto& r : g_demand) {
        const u64 size = r.capacity.load(std::memory_order_acquire);
        if (size && address - r.begin < size) return &r;
    }
    return nullptr;
}

template<class F>
void demand_visit(DemandRange& r, u64 begin, u64 end, F visit) {
    end = std::min(end, r.begin + r.capacity.load(std::memory_order_relaxed));
    while (begin < end) {
        const u64 base = begin & ~(kDemandGranule - 1);
        const u64 next = std::min(base + kDemandGranule, end);
        const unsigned first = static_cast<unsigned>((begin - base) / kPageSize);
        const unsigned count = static_cast<unsigned>((next - begin) / kPageSize);
        const auto mask = static_cast<u16>(((1u << count) - 1) << first);
        auto& g = r.granules[(base - r.begin) / kDemandGranule];
        DemandGranule::Guard guard(g);
        visit(g, base, mask);
        begin = next;
    }
}

template<class F>
bool demand_spans(u16 pages, u64 base, F operation) {
    while (pages) {
        const unsigned first = std::countr_zero(pages);
        const unsigned count = std::countr_one(static_cast<u16>(pages >> first));
        const auto mask = static_cast<u16>(((1u << count) - 1) << first);
        if (!operation(base + first * kPageSize, count * kPageSize, mask)) return false;
        pages &= ~mask;
    }
    return true;
}

bool protect_demand(u64 begin, u64 end, ArenaAccess access) {
    auto* r = demand_range(begin);
    if (!r) return false;
    if (end - r->begin > r->capacity.load()) fail("protection range crosses the end of demand memory");
    demand_visit(*r, begin, end, [&](DemandGranule& g, u64 base, u16 mask) {
        if ((g.committed & mask) != mask) fail("cannot protect uncommitted demand pages at 0x{:x}", base);
        demand_spans(mask, base, [&](u64 at, u64 size, u16) {
            protect_host(at, at + size, access);
            return true;
        });
        g.readable = (g.readable & ~mask) | (access == ArenaAccess::None ? 0 : mask);
        g.writable = (g.writable & ~mask) | (access == ArenaAccess::ReadWrite ? mask : 0);
    });
    return true;
}

// Called with the granule locked. Commit only fresh pages, leaving existing page protections intact.
bool commit_valid(DemandGranule& g, u64 base) {
#ifdef _WIN32
    if (!g.backing) {
        ReservationGuard guard;
        if (!isolate_placeholder(base, kDemandGranule)) return false;
        HANDLE section = CreateFileMappingW(INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE | SEC_RESERVE, 0, kDemandGranule, nullptr);
        if (!section) return false;
        if (!MapViewOfFile3(section, GetCurrentProcess(), reinterpret_cast<void*>(base), 0, kDemandGranule, MEM_REPLACE_PLACEHOLDER, PAGE_READWRITE, nullptr, 0)) {
            CloseHandle(section);
            return false;
        }
        g.backing = section;
    }
#endif
    return demand_spans(g.valid & ~g.committed, base, [&](u64 at, u64 size, u16 mask) {
#ifdef _WIN32
        if (!VirtualAlloc(reinterpret_cast<void*>(at), size, MEM_COMMIT, PAGE_READWRITE)) return false;
        DWORD old;
        if (!VirtualProtect(reinterpret_cast<void*>(at), size, PAGE_READWRITE, &old)) return false;
#else
        if (mprotect(reinterpret_cast<void*>(at), size, PROT_READ | PROT_WRITE) != 0) return false;
#endif
        g.committed |= mask;
        g_demand_bytes.fetch_add(size, std::memory_order_relaxed);
        return true;
    });
}

bool demand_fault(u64 address, bool write, bool execute) {
    auto* r = demand_range(address);
    if (!r || execute) return false;
    const u64 base = address & ~(kDemandGranule - 1);
    const u16 bit = 1u << ((address - base) / kPageSize);
    auto& g = r->granules[(base - r->begin) / kDemandGranule];
    DemandGranule::Guard guard(g);
    return ((write ? g.writable : g.readable) & g.valid & bit) && ((g.committed & bit) || commit_valid(g, base));
}

#ifdef _WIN32
[[noreturn]] void fault_stop(u64 fault_address, u64 host_ip, const char* access) {
    static Context fallback{};
    Context* c = stop_current_context();
    guest_stop(c ? *c : fallback, StopReason::MemoryFault, fault_address, host_ip, access);
}

// Whether `ip` lies in this executable's own image, where the generated code and the runtime are linked.
bool in_own_image(u64 ip) {
    static const u64 begin = reinterpret_cast<u64>(GetModuleHandleW(nullptr));
    static const u64 end = begin + reinterpret_cast<const IMAGE_NT_HEADERS*>(begin + reinterpret_cast<const IMAGE_DOS_HEADER*>(begin)->e_lfanew)->OptionalHeader.SizeOfImage;
    return ip >= begin && ip < end;
}

// The C runtime's own images: memcpy, memset and the string routines that native code runs on guest pointers are in these DLLs.
struct ImageRange { u64 begin = 0, end = 0; };
ImageRange g_c_runtime[4];
void find_c_runtime() {
    size_t k = 0;
    for (const wchar_t* name : {L"vcruntime140.dll", L"ucrtbase.dll", L"vcruntime140d.dll", L"ucrtbased.dll"})
        if (const u64 begin = reinterpret_cast<u64>(GetModuleHandleW(name)))
            g_c_runtime[k++] = {begin, begin + reinterpret_cast<const IMAGE_NT_HEADERS*>(begin + reinterpret_cast<const IMAGE_DOS_HEADER*>(begin)->e_lfanew)->OptionalHeader.SizeOfImage};
}
// A guest pointer handed to the C runtime: inside the arena, or a null pointer with an offset. Other libraries use the same DLLs on memory of their own.
bool guest_fault_in_c_runtime(u64 ip, u64 address) {
    if (address >= 0x1'0000 && (address < layout::kArenaBase || address >= layout::kArenaEnd)) return false;
    return std::ranges::any_of(g_c_runtime, [&](const ImageRange& r) { return ip >= r.begin && ip < r.end; });
}

LONG CALLBACK vectored_handler(EXCEPTION_POINTERS* info) {
    if (info->ExceptionRecord->ExceptionCode != EXCEPTION_ACCESS_VIOLATION || info->ExceptionRecord->NumberParameters < 2) return EXCEPTION_CONTINUE_SEARCH;
    // First touch of demand memory: from generated code, or from the runtime and the C library copying into guest memory.
    if (demand_fault(info->ExceptionRecord->ExceptionInformation[1], info->ExceptionRecord->ExceptionInformation[0] == 1, info->ExceptionRecord->ExceptionInformation[0] == 8)) return EXCEPTION_CONTINUE_EXECUTION;
    // A fault raised by another module is not a guest fault: a library that commits memory on demand through its own
    // handler (Unicorn does that for its translated-code buffer) must reach it. The C runtime copying through a guest pointer is still the guest's fault.
    const u64 ip = reinterpret_cast<u64>(info->ExceptionRecord->ExceptionAddress);
    if (!in_own_image(ip) && !guest_fault_in_c_runtime(ip, info->ExceptionRecord->ExceptionInformation[1])) return EXCEPTION_CONTINUE_SEARCH;
    fault_stop(info->ExceptionRecord->ExceptionInformation[1], ip,
               info->ExceptionRecord->ExceptionInformation[0] == 8 ? "execute" : info->ExceptionRecord->ExceptionInformation[0] == 1 ? "write" : "read");
}
#else
void signal_handler(int, siginfo_t* info, void* context) {
    const auto& regs = static_cast<ucontext_t*>(context)->uc_mcontext.gregs;
    const bool page_fault = info->si_code > 0 && regs[REG_TRAPNO] == 14;
    const bool write = (regs[REG_ERR] & 2) != 0, execute = (regs[REG_ERR] & 16) != 0;
    const u64 address = reinterpret_cast<u64>(info->si_addr);
    if (page_fault && demand_fault(address, write, execute)) return;
    const char* access = !page_fault ? "unknown" : execute ? "execute" : write ? "write" : "read";
    report_signal_fault(stop_current_context(), address, regs[REG_RIP], access);
}
#endif

}  // namespace

void arena_decommit(u64 address, u64 size) {
    check_inside(address, size, "arena_decommit");
    const u64 begin = page_down(address), end = page_up(address + size);
#ifdef _WIN32
    ReservationGuard guard;
    for (u64 at = begin; at < end;) {
        MEMORY_BASIC_INFORMATION info{};
        if (!VirtualQuery(reinterpret_cast<void*>(at), &info, sizeof info)) fail("cannot query guest storage at 0x{:x}", at);
        const u64 stop = std::min(end, reinterpret_cast<u64>(info.BaseAddress) + info.RegionSize);
        if (info.State == MEM_COMMIT) {
            if (!VirtualFree(reinterpret_cast<void*>(at), stop - at, MEM_DECOMMIT)) fail("cannot decommit guest pages at 0x{:x}", at);
            MEMORY_BASIC_INFORMATION first{}, next{};
            const auto base = static_cast<u8*>(info.AllocationBase);
            if (VirtualQuery(base, &first, sizeof first) && first.State == MEM_RESERVE &&
                VirtualQuery(base + first.RegionSize, &next, sizeof next) && next.AllocationBase != base &&
                !VirtualFree(base, first.RegionSize, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER)) fail("cannot restore guest placeholder at 0x{:x}", reinterpret_cast<u64>(base));
        }
        at = stop;
    }
#else
    if (mprotect(reinterpret_cast<void*>(begin), end - begin, PROT_NONE) != 0 || madvise(reinterpret_cast<void*>(begin), end - begin, MADV_DONTNEED) != 0)
        fail("cannot decommit guest pages at 0x{:x}", begin);
#endif
}

void arena_demand_create(u64 address, u64 capacity) {
    check_inside(address, capacity, "arena_demand_create");
    if (address % kDemandGranule != 0 || capacity % kDemandGranule != 0) fail("a demand range must be aligned to 64 KiB");
    for (DemandRange& r : g_demand) {
        if (r.capacity.load() != 0) continue;
        r.granules = new DemandGranule[capacity / kDemandGranule]{};
#ifndef _WIN32
        r.backing = memfd_create("ttyd guest memory", MFD_CLOEXEC);
        if (r.backing < 0 || ftruncate(r.backing, capacity) != 0 ||
            mmap(reinterpret_cast<void*>(address), capacity, PROT_NONE, MAP_SHARED | MAP_FIXED | MAP_NORESERVE, r.backing, 0) == MAP_FAILED)
            fail("cannot reserve shared guest memory");
#endif
        r.begin = address;
        r.capacity.store(capacity, std::memory_order_release);
        return;
    }
    fail("too many demand ranges");
}

void arena_demand_set_valid(u64 address, u64 size, bool valid) {
    DemandRange* r = demand_range(address);
    if (!r || address % kPageSize || size % kPageSize || size > r->capacity.load() - (address - r->begin))
        fail("arena_demand_set_valid: bad range 0x{:x}+0x{:x}", address, size);
    demand_visit(*r, address, address + size, [&](DemandGranule& g, u64 base, u16 mask) {
        if (valid) {
            const u16 fresh = mask & ~g.valid;
            g.valid |= fresh;
            g.readable |= fresh;
            g.writable |= fresh;
            return;
        }
        demand_spans(g.committed & mask, base, [&](u64 at, u64 bytes, u16 removed) {
#ifdef _WIN32
            protect_host(at, at + bytes, ArenaAccess::ReadWrite);
            std::memset(reinterpret_cast<void*>(at), 0, bytes);
            protect_host(at, at + bytes, ArenaAccess::None);
#else
            protect_host(at, at + bytes, ArenaAccess::None);
            if (fallocate(r->backing, FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE, at - r->begin, bytes) != 0) fail("cannot release shared guest pages");
#endif
            g.committed &= ~removed;
            g_demand_bytes.fetch_sub(bytes, std::memory_order_relaxed);
            return true;
        });
#ifdef _WIN32
        if (!g.committed && g.backing) {
            ReservationGuard reservation;
            if (!UnmapViewOfFile2(GetCurrentProcess(), reinterpret_cast<void*>(base), MEM_PRESERVE_PLACEHOLDER)) fail("cannot release guest backing");
            CloseHandle(g.backing);
            g.backing = nullptr;
        }
#endif
        g.valid &= ~mask;
        g.readable &= ~mask;
        g.writable &= ~mask;
    });
}

void arena_demand_touch(u64 address, u64 size) {
    auto* r = demand_range(address);
    if (!r || !size) return;
    const u64 bytes = std::min(size, r->capacity.load() - (address - r->begin));
    demand_visit(*r, page_down(address), page_up(address + bytes), [](DemandGranule& g, u64 base, u16 mask) {
        if ((mask & g.valid & ~g.committed) && !commit_valid(g, base)) fail("cannot commit demand pages at 0x{:x}", base);
    });
}

void arena_unmap_shared(u64 dst, u64 size) {
#ifdef _WIN32
    ReservationGuard guard;
    while (size) {
        MEMORY_BASIC_INFORMATION info{};
        if (!VirtualQuery(reinterpret_cast<void*>(dst), &info, sizeof info) || info.RegionSize > size || info.AllocationBase != reinterpret_cast<void*>(dst) ||
            !UnmapViewOfFile2(GetCurrentProcess(), info.AllocationBase, MEM_PRESERVE_PLACEHOLDER)) fail("cannot unmap guest transfer memory");
        dst += info.RegionSize;
        size -= info.RegionSize;
    }
#else
    if (mmap(reinterpret_cast<void*>(dst), size, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED | MAP_NORESERVE, -1, 0) == MAP_FAILED)
        fail("cannot release guest transfer mapping");
#endif
}

bool arena_map_shared(u64 src, u64 dst, u64 size) {
    auto* r = demand_range(src);
    if (!r || size > r->capacity.load() - (src - r->begin)) return false;
#ifdef _WIN32
    u64 mapped = 0;
    {
        ReservationGuard guard;
        while (mapped < size) {
            const u64 source = src + mapped, at = dst + mapped;
            const u64 offset = source % kDemandGranule;
            MEMORY_BASIC_INFORMATION info{};
            if (!VirtualQuery(reinterpret_cast<void*>(at), &info, sizeof info)) break;
            const u64 bytes = std::min({size - mapped, kDemandGranule - offset, reinterpret_cast<u64>(info.BaseAddress) + info.RegionSize - at});
            HANDLE section = r->granules[(source - r->begin) / kDemandGranule].backing;
            if (!section || !isolate_placeholder(at, bytes) ||
                !MapViewOfFile3(section, GetCurrentProcess(), reinterpret_cast<void*>(at), offset, bytes, MEM_REPLACE_PLACEHOLDER, PAGE_READWRITE, nullptr, 0)) break;
            mapped += bytes;
        }
    }
    if (mapped == size) return true;
    arena_unmap_shared(dst, mapped);
    return false;
#else
    return mmap(reinterpret_cast<void*>(dst), size, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED, r->backing, src - r->begin) != MAP_FAILED;
#endif
}

u64 arena_demand_committed() { return g_demand_bytes.load(std::memory_order_relaxed); }

void arena_install_fault_handler() {
    if (g_handler_installed) return;
    g_handler_installed = true;
#ifdef _WIN32
    find_c_runtime();
    AddVectoredExceptionHandler(1, vectored_handler);
#else
    prepare_signal_reporter();
    struct sigaction action {};
    action.sa_sigaction = signal_handler;
    action.sa_flags = SA_SIGINFO | SA_NODEFER;
    sigemptyset(&action.sa_mask);
    if (sigaction(SIGSEGV, &action, nullptr) != 0 || sigaction(SIGBUS, &action, nullptr) != 0) fail("cannot install the guest memory fault handlers");
#endif
}

}  // namespace ttyd
