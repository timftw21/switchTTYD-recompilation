#include "cpu/arena.h"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <print>
#include <vector>

#include "common/sha256.h"
#include "cpu/service_entries.h"
#include "cpu/stop.h"

#ifdef _WIN32
#include <windows.h>
#else
#include <signal.h>
#include <unistd.h>
#include <sys/mman.h>
#endif

namespace ttyd {

namespace {

bool g_reserved = false;
u64 g_carve_next = 0;
bool g_handler_installed = false;

u64 page_down(u64 v) { return v & ~(kPageSize - 1); }
u64 page_up(u64 v) { return (v + kPageSize - 1) & ~(kPageSize - 1); }

void check_inside(u64 address, u64 size, const char* what) {
    if (size == 0 || address < layout::kArenaBase || address + size > layout::kArenaEnd || address + size < address)
        fail("{}: range 0x{:x}+0x{:x} is outside the guest arena", what, address, size);
}

}  // namespace

bool arena_reserved() { return g_reserved; }

void arena_reserve() {
    if (g_reserved) return;
#ifdef _WIN32
    // MEM_WRITE_WATCH: the OS records which pages the CPU writes, which is how the Vulkan back end finds texture memory that changed (vk_resources.cpp).
    void* p = VirtualAlloc(reinterpret_cast<void*>(layout::kArenaBase), layout::kArenaSize, MEM_RESERVE | MEM_WRITE_WATCH, PAGE_NOACCESS);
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
    if (!VirtualAlloc(reinterpret_cast<void*>(begin), end - begin, MEM_COMMIT, PAGE_READWRITE))
        fail("cannot commit guest memory 0x{:x}+0x{:x} (Windows error {})", begin, end - begin, GetLastError());
#else
    if (mprotect(reinterpret_cast<void*>(begin), end - begin, PROT_READ | PROT_WRITE) != 0)
        fail("cannot commit guest memory 0x{:x}+0x{:x}", begin, end - begin);
#endif
}

void arena_protect(u64 address, u64 size, ArenaAccess access) {
    check_inside(address, size, "arena_protect");
    const u64 begin = page_down(address), end = page_up(address + size);
#ifdef _WIN32
    const DWORD protection = access == ArenaAccess::None ? PAGE_NOACCESS : access == ArenaAccess::ReadOnly ? PAGE_READONLY : PAGE_READWRITE;
    DWORD old = 0;
    if (!VirtualProtect(reinterpret_cast<void*>(begin), end - begin, protection, &old))
        fail("cannot change the access of guest memory 0x{:x}+0x{:x} (Windows error {})", begin, end - begin, GetLastError());
#else
    const int protection = access == ArenaAccess::None ? PROT_NONE : access == ArenaAccess::ReadOnly ? PROT_READ : PROT_READ | PROT_WRITE;
    if (mprotect(reinterpret_cast<void*>(begin), end - begin, protection) != 0)
        fail("cannot change the access of guest memory 0x{:x}+0x{:x}", begin, end - begin);
#endif
}

void arena_map_images(const GuestTables& tables, const fs::path& image_dir) {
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

// Demand ranges. The fault handler reads this table on any thread at any time, so a range is published with
// atomics: its bitmaps first, then `capacity`. Two bitmaps per range: which 4 KiB pages the guest has mapped (`valid`,
// set and cleared by the kernel layer under its lock) and which 64 KiB granules are committed (`committed`, set by the
// handler). A fault commits the granule around a valid page and resumes; a fault on a page that is not valid is a real one.
struct DemandRange {
    std::atomic<u64> begin{0}, capacity{0};
    std::atomic<std::atomic<u64>*> valid{nullptr};
    std::atomic<std::atomic<u64>*> committed{nullptr};
};
constexpr int kDemandRanges = 8;
DemandRange g_demand[kDemandRanges];
std::atomic<u64> g_demand_bytes{0};
constexpr u64 kPagesPerGranule = kDemandGranule / kPageSize;

DemandRange* demand_range(u64 address) {
    for (DemandRange& r : g_demand)
        if (r.capacity.load(std::memory_order_acquire) != 0 && address >= r.begin.load(std::memory_order_relaxed) && address < r.begin.load(std::memory_order_relaxed) + r.capacity.load(std::memory_order_relaxed)) return &r;
    return nullptr;
}

bool page_valid(const DemandRange& r, u64 page) {
    return r.valid.load(std::memory_order_acquire)[page / 64].load(std::memory_order_acquire) & (u64{1} << (page % 64));
}

// Commits granule `granule` of `r`. True when it is committed afterwards (by this call or another thread's).
bool commit_granule(DemandRange& r, u64 granule) {
    std::atomic<u64>& word = r.committed.load(std::memory_order_acquire)[granule / 64];
    const u64 bit = u64{1} << (granule % 64);
    if (word.load(std::memory_order_acquire) & bit) return true;
    const u64 start = r.begin.load(std::memory_order_relaxed) + granule * kDemandGranule;
#ifdef _WIN32
    if (!VirtualAlloc(reinterpret_cast<void*>(start), kDemandGranule, MEM_COMMIT, PAGE_READWRITE)) return false;
#else
    if (mprotect(reinterpret_cast<void*>(start), kDemandGranule, PROT_READ | PROT_WRITE) != 0) return false;
#endif
    if (!(word.fetch_or(bit, std::memory_order_acq_rel) & bit)) g_demand_bytes.fetch_add(kDemandGranule, std::memory_order_relaxed);
    return true;
}

// Commits the granule holding `address` when the page is one the guest has mapped. True when the access can be retried: the
// granule is committed now, or another thread just committed it.
bool demand_fault(u64 address) {
    DemandRange* r = demand_range(address);
    if (!r) return false;
    const u64 offset = address - r->begin.load(std::memory_order_relaxed);
    if (!page_valid(*r, offset / kPageSize)) return false;
    const u64 granule = offset / kDemandGranule;
    const bool was_committed = r->committed.load(std::memory_order_acquire)[granule / 64].load(std::memory_order_acquire) & (u64{1} << (granule % 64));
    if (was_committed) {
        // Committed already: another thread got there first, and a retry succeeds. A fault that keeps coming back at the same
        // address has another cause (the guest removed access to the page), so it is a real fault.
        thread_local u64 last_address = 0;
        thread_local u32 repeats = 0;
        repeats = address == last_address ? repeats + 1 : 0;
        last_address = address;
        return repeats < 1000;
    }
    return commit_granule(*r, granule);
}

[[noreturn]] void fault_stop(u64 fault_address, u64 host_ip, bool write) {
    static Context fallback{};
    Context* c = stop_current_context();
    guest_stop(c ? *c : fallback, StopReason::MemoryFault, fault_address, host_ip, write ? "write" : "read");
}

#ifdef _WIN32
// Whether `ip` lies in this executable's own image, where the generated code and the runtime are linked.
bool in_own_image(u64 ip) {
    static const u64 begin = reinterpret_cast<u64>(GetModuleHandleW(nullptr));
    static const u64 end = begin + reinterpret_cast<const IMAGE_NT_HEADERS*>(begin + reinterpret_cast<const IMAGE_DOS_HEADER*>(begin)->e_lfanew)->OptionalHeader.SizeOfImage;
    return ip >= begin && ip < end;
}

LONG CALLBACK vectored_handler(EXCEPTION_POINTERS* info) {
    if (info->ExceptionRecord->ExceptionCode != EXCEPTION_ACCESS_VIOLATION || info->ExceptionRecord->NumberParameters < 2) return EXCEPTION_CONTINUE_SEARCH;
    // First touch of demand memory: from generated code, or from the runtime and the C library copying into guest memory.
    if (demand_fault(info->ExceptionRecord->ExceptionInformation[1])) return EXCEPTION_CONTINUE_EXECUTION;
    // A fault raised by another module is not a guest fault: a library that commits memory on demand through its own
    // handler (Unicorn does that for its translated-code buffer) must reach it.
    if (!in_own_image(reinterpret_cast<u64>(info->ExceptionRecord->ExceptionAddress))) return EXCEPTION_CONTINUE_SEARCH;
    fault_stop(info->ExceptionRecord->ExceptionInformation[1], reinterpret_cast<u64>(info->ExceptionRecord->ExceptionAddress),
               info->ExceptionRecord->ExceptionInformation[0] == 1);
}
#else
void signal_handler(int, siginfo_t* info, void* context) {
    (void)context;
    if (demand_fault(reinterpret_cast<u64>(info->si_addr))) return;
    fault_stop(reinterpret_cast<u64>(info->si_addr), 0, false);
}
#endif

}  // namespace

void arena_decommit(u64 address, u64 size) {
    check_inside(address, size, "arena_decommit");
    const u64 begin = page_down(address), end = page_up(address + size);
#ifdef _WIN32
    VirtualFree(reinterpret_cast<void*>(begin), end - begin, MEM_DECOMMIT);  // pages that were never committed are fine
#else
    mprotect(reinterpret_cast<void*>(begin), end - begin, PROT_NONE);
    madvise(reinterpret_cast<void*>(begin), end - begin, MADV_DONTNEED);
#endif
}

void arena_demand_create(u64 address, u64 capacity) {
    check_inside(address, capacity, "arena_demand_create");
    if (address % kDemandGranule != 0 || capacity % kDemandGranule != 0) fail("a demand range must be aligned to 64 KiB");
    for (DemandRange& r : g_demand) {
        if (r.capacity.load() != 0) continue;
        const u64 pages = capacity / kPageSize, granules = capacity / kDemandGranule;
        r.valid.store(new std::atomic<u64>[(pages + 63) / 64](), std::memory_order_release);  // zero-initialised
        r.committed.store(new std::atomic<u64>[(granules + 63) / 64](), std::memory_order_release);
        r.begin.store(address, std::memory_order_release);
        r.capacity.store(capacity, std::memory_order_release);
        return;
    }
    fail("too many demand ranges");
}

void arena_demand_set_valid(u64 address, u64 size, bool valid) {
    DemandRange* r = demand_range(address);
    if (!r || address % kPageSize != 0 || size % kPageSize != 0 || address + size > r->begin.load() + r->capacity.load()) fail("arena_demand_set_valid: bad range 0x{:x}+0x{:x}", address, size);
    const u64 begin = r->begin.load();
    std::atomic<u64>* bits = r->valid.load();
    for (u64 page = (address - begin) / kPageSize, end = page + size / kPageSize; page < end; ++page) {
        if (valid) bits[page / 64].fetch_or(u64{1} << (page % 64), std::memory_order_release);
        else bits[page / 64].fetch_and(~(u64{1} << (page % 64)), std::memory_order_release);
    }
    if (valid) return;
    // Pages the guest unmapped give their memory back: whole granules with no valid page left are decommitted; in a granule that
    // stays, the unmapped pages are cleared, so mapping them again later reads zero.
    std::atomic<u64>* committed = r->committed.load();
    for (u64 granule = (address - begin) / kDemandGranule, last = (address + size - 1 - begin) / kDemandGranule; granule <= last; ++granule) {
        const u64 bit = u64{1} << (granule % 64);
        if (!(committed[granule / 64].load() & bit)) continue;
        bool any = false;
        for (u64 p = granule * kPagesPerGranule; p < (granule + 1) * kPagesPerGranule && !any; ++p) any = bits[p / 64].load() & (u64{1} << (p % 64));
        const u64 start = begin + granule * kDemandGranule;
        if (!any) {
            arena_decommit(start, kDemandGranule);
            committed[granule / 64].fetch_and(~bit);
            g_demand_bytes.fetch_sub(kDemandGranule);
            continue;
        }
        for (u64 p = std::max(address, start); p < std::min(address + size, start + kDemandGranule); p += kPageSize) std::memset(reinterpret_cast<void*>(p), 0, kPageSize);
    }
}

void arena_demand_touch(u64 address, u64 size) {
    DemandRange* r = demand_range(address);
    if (!r) return;
    const u64 begin = r->begin.load();
    for (u64 at = address & ~(kPageSize - 1); at < address + size; at += kPageSize)
        if (page_valid(*r, (at - begin) / kPageSize)) commit_granule(*r, (at - begin) / kDemandGranule);
}

u64 arena_demand_committed() { return g_demand_bytes.load(std::memory_order_relaxed); }

void arena_install_fault_handler() {
    if (g_handler_installed) return;
    g_handler_installed = true;
#ifdef _WIN32
    AddVectoredExceptionHandler(1, vectored_handler);
#else
    struct sigaction action {};
    action.sa_sigaction = signal_handler;
    action.sa_flags = SA_SIGINFO | SA_NODEFER;
    sigemptyset(&action.sa_mask);
    sigaction(SIGSEGV, &action, nullptr);
    sigaction(SIGBUS, &action, nullptr);
#endif
}

}  // namespace ttyd
