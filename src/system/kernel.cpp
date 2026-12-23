// The kernel layer's core (DESIGN.txt section 3): the handle table, the supervisor call entry, svcGetInfo, process exit and
// debug output. Memory is memory.cpp, threads threads.cpp, the synchronisation calls sync.cpp.
//
// The supervisor calls follow the Horizon ABI: x0..x7 carry the arguments, results come back in x0 (the result code) and x1..
// (outputs). Only the SVCs the NPDM allows are ever executed on the console, so only those are numbered here; a call outside the
// list, or inside it but not implemented, stops the run with its number, caller and thread. The IPC calls are not implemented
// by design: they stop with reason IpcReached.

#include <array>
#include <cstdio>

#include "cpu/stop.h"
#include "diagnostics/perf.h"
#include "system/kernel.h"

namespace ttyd {

u64 guest_cntpct();  // cpu/runtime.cpp: CNTPCT_EL0, 19.2 MHz

std::atomic<u64> g_progress{0};

const char* svc_name(u32 n) {
    switch (n) {
        case 0x01: return "SetHeapSize"; case 0x02: return "SetMemoryPermission"; case 0x03: return "SetMemoryAttribute";
        case 0x04: return "MapMemory"; case 0x05: return "UnmapMemory"; case 0x06: return "QueryMemory"; case 0x07: return "ExitProcess";
        case 0x08: return "CreateThread"; case 0x09: return "StartThread"; case 0x0A: return "ExitThread"; case 0x0B: return "SleepThread";
        case 0x0C: return "GetThreadPriority"; case 0x0D: return "SetThreadPriority"; case 0x0E: return "GetThreadCoreMask";
        case 0x0F: return "SetThreadCoreMask"; case 0x10: return "GetCurrentProcessorNumber"; case 0x11: return "SignalEvent";
        case 0x12: return "ClearEvent"; case 0x13: return "MapSharedMemory"; case 0x14: return "UnmapSharedMemory";
        case 0x15: return "CreateTransferMemory"; case 0x16: return "CloseHandle"; case 0x17: return "ResetSignal";
        case 0x18: return "WaitSynchronization"; case 0x19: return "CancelSynchronization"; case 0x1A: return "ArbitrateLock";
        case 0x1B: return "ArbitrateUnlock"; case 0x1C: return "WaitProcessWideKeyAtomic"; case 0x1D: return "SignalProcessWideKey";
        case 0x1E: return "GetSystemTick"; case 0x1F: return "ConnectToNamedPort"; case 0x20: return "SendSyncRequestLight";
        case 0x21: return "SendSyncRequest"; case 0x22: return "SendSyncRequestWithUserBuffer"; case 0x23: return "SendAsyncRequestWithUserBuffer";
        case 0x24: return "GetProcessId"; case 0x25: return "GetThreadId"; case 0x26: return "Break"; case 0x27: return "OutputDebugString";
        case 0x28: return "ReturnFromException"; case 0x29: return "GetInfo"; case 0x2C: return "MapPhysicalMemory";
        case 0x2D: return "UnmapPhysicalMemory"; case 0x2F: return "GetLastThreadInfo"; case 0x32: return "SetThreadActivity";
        case 0x33: return "GetThreadContext3"; case 0x34: return "WaitForAddress"; case 0x35: return "SignalToAddress";
        case 0x36: return "SynchronizePreemptionState"; case 0x5F: return "FlushProcessDataCache";
        case 0x45: return "CreateEvent"; case 0x51: return "MapTransferMemory"; case 0x52: return "UnmapTransferMemory";
        default: return "?";
    }
}

namespace {

struct Slot {
    std::shared_ptr<KObject> object;
    u32 generation = 0;
};

struct ProcessObject : KObject {
    ProcessObject() : KObject(Type::Process) {}
    bool signaled() const override { return false; }
};

std::mutex g_kernel_lock;
std::mutex g_handle_lock;  // ranks below the kernel lock: never take the kernel lock while holding it
std::vector<Slot> g_handles;
KernelConfig g_config;
std::shared_ptr<ProcessObject> g_process;
ProcessExit g_exit;
std::array<std::atomic<u64>, 256> g_svc_counts;
bool g_trace = false;

constexpr u32 kIndexBits = 15;
constexpr u32 kIndexMask = (1u << kIndexBits) - 1;

// The SVCs the NPDM allows (knowledge/supported_target.json): 0x01-0x29, 0x2C, 0x2D, 0x2F, 0x32-0x36 and 0x5F.
bool svc_allowed(u32 n) { return (n >= 0x01 && n <= 0x29) || n == 0x2C || n == 0x2D || n == 0x2F || (n >= 0x32 && n <= 0x36) || n == 0x5F; }

bool svc_is_ipc(u32 n) { return n == 0x1F || n == 0x20 || n == 0x21 || n == 0x22 || n == 0x23; }

// Uses of the extension SVCs, by (number, calling function): a handful of distinct places, so a small table under its own lock.
constexpr size_t kExtensionUseCapacity = 32;
std::mutex g_extension_lock;
SvcExtensionUse g_extension_uses[kExtensionUseCapacity];
size_t g_extension_use_count = 0;

// svcGetInfo(out, id0, handle, id1): outputs in x1.
u32 get_info(u64 type, u32 handle, u64 subtype, u64& out) {
    const bool process = handle == kPseudoCurrentProcess;
    switch (type) {
        case 0: if (!process) return result::kInvalidHandle; out = 0x7; return result::kSuccess;                    // CoreMask: cores 0 to 2
        case 1: if (!process) return result::kInvalidHandle; out = 0x0FFF'FFFF'F000'0000ull; return result::kSuccess;  // PriorityMask: 28 to 59
        case 2: case 3: case 4: case 5: case 6: case 7: case 12: case 13: case 14: case 15: case 20: case 21: case 22:
            if (!process) return result::kInvalidHandle;
            return memory_get_info(type, subtype, out) ? result::kSuccess : result::kInvalidEnumValue;
        case 8:  // DebuggerAttached, about the caller itself: the call takes no handle and no subtype (nn::diag::IsDebuggerAttached, sdk 0x915e0, aborts on an error)
            if (handle != 0) return result::kInvalidHandle;
            if (subtype != 0) return result::kInvalidCombination;
            out = 0;
            return result::kSuccess;
        case 11: {  // RandomEntropy: four 64-bit values per process. A fixed seed keeps headless runs repeatable.
            if (handle != 0) return result::kInvalidHandle;  // the call takes no handle
            if (subtype > 3) return result::kInvalidCombination;
            u64 z = 0x9E37'79B9'7F4A'7C15ull * (subtype + 1);
            z = (z ^ (z >> 30)) * 0xBF58'476D'1CE4'E5B9ull;
            z = (z ^ (z >> 27)) * 0x94D0'49BB'1331'11EBull;
            out = z ^ (z >> 31);
            return result::kSuccess;
        }
        case 16: if (!process) return result::kInvalidHandle; out = g_config.system_resource_size; return result::kSuccess;  // SystemResourceSizeTotal
        case 17: if (!process) return result::kInvalidHandle; out = 0; return result::kSuccess;                              // SystemResourceSizeUsed
        case 18: if (!process) return result::kInvalidHandle; out = g_config.program_id; return result::kSuccess;            // ProgramId
        case 23: if (!process) return result::kInvalidHandle; out = 1; return result::kSuccess;                              // IsApplication
        default: return ~u32{0};  // a type this layer has not implemented (the caller stops with its number)
    }
}

[[noreturn]] void park_forever() {
    for (;;) host_sleep_ns(1'000'000'000);
}

}  // namespace

std::mutex& kernel_lock() { return g_kernel_lock; }
const KernelConfig& kernel_config() { return g_config; }
ProcessExit& process_exit_state() { return g_exit; }

void kernel_set_trace(bool on) { g_trace = on; }

void kernel_init(const KernelConfig& config) {
    g_config = config;
    g_handles.assign(config.handle_table_size + 1, Slot{});
    g_process = std::make_shared<ProcessObject>();
    stop_set_svc_handler(kernel_svc);
}

u32 handle_create(std::shared_ptr<KObject> object) {
    std::lock_guard lock(g_handle_lock);
    for (u32 i = 1; i < g_handles.size(); ++i) {
        Slot& slot = g_handles[i];
        if (slot.object) continue;
        slot.object = std::move(object);
        slot.generation = (slot.generation + 1) & 0x7FFF;
        if (slot.generation == 0) slot.generation = 1;
        return i | (slot.generation << kIndexBits);
    }
    return 0;
}

std::shared_ptr<KObject> handle_get(u32 handle) {
    if (handle == kPseudoCurrentThread) {
        KThread* t = current_thread();
        return t ? t->shared_from_this() : nullptr;
    }
    if (handle == kPseudoCurrentProcess) return g_process;
    std::lock_guard lock(g_handle_lock);
    const u32 index = handle & kIndexMask;
    if (index == 0 || index >= g_handles.size()) return nullptr;
    const Slot& slot = g_handles[index];
    return slot.object && slot.generation == handle >> kIndexBits ? slot.object : nullptr;
}

std::shared_ptr<KThread> handle_get_thread(u32 handle) {
    const auto object = handle_get(handle);
    return object && object->type == KObject::Type::Thread ? std::static_pointer_cast<KThread>(object) : nullptr;
}

bool handle_close(u32 handle) {
    if (handle == kPseudoCurrentThread || handle == kPseudoCurrentProcess) return false;
    std::shared_ptr<KObject> closed;  // released after the handle lock: a transfer memory takes the kernel lock to give its range back
    {
        std::lock_guard lock(g_handle_lock);
        const u32 index = handle & kIndexMask;
        if (index == 0 || index >= g_handles.size()) return false;
        Slot& slot = g_handles[index];
        if (!slot.object || slot.generation != handle >> kIndexBits) return false;
        closed = std::move(slot.object);
    }
    return true;
}

void svc_counts(std::vector<std::pair<u32, u64>>& out) {
    for (u32 n = 0; n < g_svc_counts.size(); ++n)
        if (const u64 count = g_svc_counts[n].load(std::memory_order_relaxed)) out.emplace_back(n, count);
}

bool svc_extension_allowed(u32 n) { return n == 0x45 || n == 0x51 || n == 0x52; }

void svc_extension_uses(std::vector<SvcExtensionUse>& out) {
    std::lock_guard lock(g_extension_lock);
    out.assign(g_extension_uses, g_extension_uses + g_extension_use_count);
}

namespace {
void note_extension_use(u32 number, u64 site, u64 caller) {
    std::lock_guard lock(g_extension_lock);
    for (size_t i = 0; i < g_extension_use_count; ++i)
        if (g_extension_uses[i].number == number && g_extension_uses[i].caller == caller) {
            ++g_extension_uses[i].count;
            return;
        }
    if (g_extension_use_count < kExtensionUseCapacity) g_extension_uses[g_extension_use_count++] = {number, site, caller, 1};
}
}  // namespace

namespace {
void svc_dispatch(Context& c, u32 number, u64 site);
}  // namespace

void kernel_svc(Context& c, u32 number, u64 site) {
    PerfScope zone(PerfZone::Svc);
    if (!g_trace) {
        svc_dispatch(c, number, site);
        return;
    }
    using ull = unsigned long long;
    char line[200];
    int n = std::snprintf(line, sizeof line, "svc 0x%02x %s thread %llu site %llx: x0-x3 %llx %llx %llx %llx\n", number, svc_name(number), static_cast<ull>(c.thread_id),
                          static_cast<ull>(site), static_cast<ull>(c.x[0]), static_cast<ull>(c.x[1]), static_cast<ull>(c.x[2]), static_cast<ull>(c.x[3]));
    log_write(line, static_cast<u64>(n));
    svc_dispatch(c, number, site);
    n = std::snprintf(line, sizeof line, "  -> %llx %llx %llx\n", static_cast<ull>(c.x[0]), static_cast<ull>(c.x[1]), static_cast<ull>(c.x[2]));
    log_write(line, static_cast<u64>(n));
}

namespace {
void svc_dispatch(Context& c, u32 number, u64 site) {
    if (KThread* t = current_thread()) {
        t->report_epoch.fetch_add(1);
        t->report_lr.store(c.x[30]);
        t->svc_count.fetch_add(1, std::memory_order_relaxed);
        t->last_svc.store(number, std::memory_order_relaxed);
        t->last_svc_site.store(site, std::memory_order_relaxed);
        t->report_epoch.fetch_add(1);
    }
    g_svc_counts[number & 0xFF].fetch_add(1, std::memory_order_relaxed);
    if (!svc_allowed(number)) {
        if (!svc_extension_allowed(number)) guest_stop(c, StopReason::Svc, site, number, "supervisor call outside the NPDM's allowed list (and not one of the in-process audio server's)");
        note_extension_use(number, site, c.x[30]);
    }
    if (svc_is_ipc(number)) guest_stop(c, StopReason::IpcReached, site, number, svc_name(number));
    switch (number) {
        case 0x01: case 0x02: case 0x03: case 0x04: case 0x05: case 0x06: case 0x15: case 0x2C: case 0x2D: case 0x51: case 0x52: memory_svc(c, number, site); break;
        case 0x07:  // ExitProcess
            g_exit.code.store(0);
            g_exit.requested.store(true, std::memory_order_release);
            ++g_progress;
            park_forever();
        case 0x08: case 0x09: case 0x0A: case 0x0B: case 0x0C: case 0x0D: case 0x0E: case 0x0F: case 0x10: case 0x24: case 0x25: case 0x36:
            thread_svc(c, number, site);
            break;
        case 0x11: case 0x12: case 0x17: case 0x18: case 0x19: case 0x1A: case 0x1B: case 0x1C: case 0x1D: case 0x34: case 0x35: case 0x45:
            sync_svc(c, number, site);
            break;
        case 0x16: c.x[0] = handle_close(static_cast<u32>(c.x[0])) ? result::kSuccess : result::kInvalidHandle; break;  // CloseHandle
        case 0x1E: c.x[0] = guest_cntpct(); break;  // GetSystemTick
        case 0x26: {  // Break(reason, argument, size)
            const u32 reason = static_cast<u32>(c.x[0]);
            if (reason & 0x8000'0000u) {  // notification only: the kernel logs it and the thread goes on
                ++g_progress;
                c.x[0] = result::kSuccess;
                break;
            }
            guest_stop(c, StopReason::Break, site, reason, "svcBreak: x0 = reason, x1 = argument, x2 = size (see the registers)");
        }
        case 0x27: {  // OutputDebugString(string, size)
            log_write(reinterpret_cast<const char*>(c.x[0]), c.x[1]);
            ++g_progress;
            c.x[0] = result::kSuccess;
            break;
        }
        case 0x29: {  // GetInfo(_, type, handle, subtype) -> result, value
            u64 value = 0;
            const u32 r = get_info(c.x[1], static_cast<u32>(c.x[2]), c.x[3], value);
            if (r == ~u32{0}) guest_stop(c, StopReason::Svc, site, number, "svcGetInfo: this info type is not implemented");
            c.x[0] = r;
            c.x[1] = r == 0 ? value : 0;
            break;
        }
        default: guest_stop(c, StopReason::Svc, site, number, "supervisor call not implemented");
    }
}

}  // namespace

}  // namespace ttyd
