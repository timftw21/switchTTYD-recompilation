// Guest threads (DESIGN.txt section 3): every guest thread runs on its own host thread.
//
// Horizon schedules strictly by priority on three cores; host threads run freely, so priority and core mask are only
// recorded (and reported). The thread's own stack is guest memory the SDK allocated; the generated code keeps its call
// frames on the host stack instead, so each host thread, and each fiber (bind_fiber.cpp), reserves a large stack
// (kHostStackBytes, cpu/context.h). How large: a guest frame is at least 16 bytes and the SDK's default stack is 1 MiB, so a
// thread can nest at most 64 Ki calls, and 64 MiB covers 1 KiB per call at that depth. Host frames average 200 bytes. The
// compact shards keep every temporary on the stack (they build without optimization), so 2 % of the functions use more than
// 1 KiB and the largest 52 KiB: 64 MiB still holds more than 1,200 nested calls of that one. The game gives its room-loading
// fiber a 32 MiB guest stack, so a fiber needs the reservation as much as a thread. Windows commits it only as it is touched:
// it costs address space and no private memory.

#include <algorithm>
#include <bit>

#include "common/time_scale.h"
#include "cpu/arena.h"
#include "cpu/dispatch.h"
#include "cpu/stop.h"
#include "diagnostics/perf.h"
#include "system/kernel.h"

namespace ttyd {

void cpu_thread_init(Context& c);  // cpu/runtime_fp.cpp: the host floating-point state from c.fpcr

namespace {

constexpr u32 kCoreMaskAll = 0x7;  // the NPDM allows cores 0 to 2
constexpr s32 kLowestPriority = 59, kHighestPriority = 28;
constexpr u32 kEntryReturned = 0;  // runtime entry 0: x30 of a thread's entry function

std::vector<std::weak_ptr<KThread>> g_threads;  // diagnostics never own a thread
u64 g_created = 0;
std::atomic<u64> g_live_threads{0};
thread_local KThread* t_current = nullptr;

void entry_returned(Context& c) { guest_stop(c, StopReason::NoReturnReturned, c.x[30], 0, "a guest thread's entry function returned"); }

void host_main(void* raw) {
    KThread& t = *static_cast<KThread*>(raw);
    t_current = &t;
    perf_thread_register({}, t.id);  // the sampler of the performance capture sees it (diagnostics/perf.h)
    stop_set_current_context(&t.ctx);
    cpu_thread_init(t.ctx);
    t.state.store(ThreadState::Running, std::memory_order_release);
    const GuestFn fn = dispatch_find(t.entry);
    if (!fn) guest_stop(t.ctx, StopReason::DispatchMiss, t.entry, t.entry, "a thread's entry function is not a function");
    fn(t.ctx);
    entry_returned(t.ctx);
}

bool priority_allowed(s32 priority) { return priority >= kHighestPriority && priority <= kLowestPriority; }

// The thread object, its handle and its host thread (not started).
std::shared_ptr<KThread> make_thread(u64 entry, u64 arg, u64 stack_top, s32 priority, s32 ideal_core, u32* handle_out, Context& caller, u32* error) {
    auto thread = std::make_shared<KThread>();
    thread->tls = memory_alloc_tls();
    if (!thread->tls) { *error = result::kOutOfResource; return nullptr; }
    std::unique_lock lock(kernel_lock());
    if (g_live_threads.load() >= kMaxGuestThreads) {
        lock.unlock();
        guest_stop(caller, StopReason::ThreadLimit, caller.x[30], kMaxGuestThreads, "more than 64 guest threads");
    }
    *handle_out = handle_create(thread);
    if (!*handle_out) { *error = result::kOutOfHandles; return nullptr; }
    thread->id = ++g_created;
    ++g_live_threads;
    std::erase_if(g_threads, [](const auto& weak) { return weak.expired(); });
    g_threads.emplace_back(thread);
    thread->entry = entry;
    thread->arg = arg;
    thread->stack_top = stack_top;
    thread->base_priority = priority;
    thread->priority.store(priority);
    thread->ideal_core.store(ideal_core);
    thread->core_mask.store(u64{1} << ideal_core);
    thread->ctx = {};
    thread->ctx.sp = stack_top;
    thread->ctx.tpidrro_el0 = thread->tls;
    thread->ctx.thread_id = thread->id;
    thread->ctx.x[0] = arg;
    thread->ctx.x[1] = *handle_out;
    thread->ctx.x[30] = runtime_entry_address(kEntryReturned);
    return thread;
}

bool start_host_thread(KThread& thread) {  // kernel lock held until the native handle is published
    thread.execution = thread.shared_from_this();
    if (host_thread_start(host_main, &thread, kHostStackBytes, thread.host)) return true;
    thread.execution.reset();
    return false;
}

u32 create_thread(Context& c) {
    const u64 entry = c.x[1], arg = c.x[2], stack_top = c.x[3];
    const s32 priority = static_cast<s32>(c.x[4]);
    s32 core = static_cast<s32>(c.x[5]);
    if (priority < 0 || priority > 63 || !priority_allowed(priority)) return result::kInvalidPriority;
    if (core == -2) core = kernel_config().main_core;  // the process's default core
    if (core < 0 || core > 2) return result::kInvalidCoreId;
    u32 handle = 0, error = 0;
    auto thread = make_thread(entry, arg, stack_top, priority, core, &handle, c, &error);
    if (!thread) return error;
    c.x[1] = handle;
    ++g_progress;
    return result::kSuccess;
}

u32 start_thread(u32 handle) {
    const auto thread = handle_get_thread(handle);
    if (!thread) return result::kInvalidHandle;
    std::lock_guard lock(kernel_lock());
    if (thread->state.load() != ThreadState::Created || thread->execution || thread->host.handle) return result::kInvalidState;
    if (!start_host_thread(*thread)) return result::kOutOfResource;
    ++g_progress;
    return result::kSuccess;
}

[[noreturn]] void exit_thread() {
    KThread* t = t_current;
    perf_thread_exiting();
    std::unique_lock lock(kernel_lock());
    t->state.store(ThreadState::Exited, std::memory_order_release);
    --g_live_threads;
    // Whoever waits on this thread (WaitSynchronization) is woken by the check every waiter makes.
    sync_objects_changed();
    ++g_progress;
    auto execution = std::move(t->execution);
    lock.unlock();
    stop_set_current_context(nullptr);
    t_current = nullptr;
    execution.reset();
    host_thread_exit();
}

u32 sleep_thread(s64 nanoseconds) {
    PerfScope zone(PerfZone::KernelSleep);
    if (nanoseconds <= 0) host_yield();  // 0, -1 and -2 are the three kinds of yield
    else host_sleep_ns(guest_to_real_ns(static_cast<u64>(nanoseconds)));  // the guest's sleep in real time (run --time-scale)
    return result::kSuccess;
}

// Core ids and masks. The ideal core -2 means the process's default, -1 "any", -3 "leave it".
u32 set_core_mask(u32 handle, s32 ideal, u64 mask) {
    const auto thread = handle_get_thread(handle);
    if (!thread) return result::kInvalidHandle;
    std::lock_guard lock(kernel_lock());
    if (ideal == -2) {
        ideal = kernel_config().main_core;
        mask = u64{1} << ideal;
    } else if (ideal == -3) {
        ideal = thread->ideal_core.load();
    } else if (ideal != -1 && (ideal < 0 || ideal > 2)) {
        return result::kInvalidCoreId;
    }
    if (mask == 0 || (mask & ~u64{kCoreMaskAll}) != 0) return result::kInvalidCoreId;
    if (ideal >= 0 && (mask & (u64{1} << ideal)) == 0) return result::kInvalidCombination;
    thread->ideal_core.store(ideal);
    thread->core_mask.store(mask);
    return result::kSuccess;
}

}  // namespace

KThread::~KThread() {
    if (id && state.load() == ThreadState::Created) --g_live_threads;
    if (tls) memory_free_tls(tls);
    host_thread_close(host);
}

KThread* current_thread() { return t_current; }

std::shared_ptr<KThread> thread_by_id(u64 id) {
    std::lock_guard lock(kernel_lock());
    for (const auto& weak : g_threads) if (auto thread = weak.lock(); thread && thread->id == id) return thread;
    return {};
}

u64 thread_count() {
    std::lock_guard lock(kernel_lock());
    return g_created;
}

void threads_for_each(const std::function<void(KThread&)>& visit) {
    std::vector<std::shared_ptr<KThread>> copy;
    {
        std::lock_guard lock(kernel_lock());
        for (const auto& weak : g_threads) if (auto t = weak.lock()) copy.push_back(std::move(t));
    }
    for (const auto& t : copy) visit(*t);
}


std::shared_ptr<KThread> thread_create_main(u64 entry_address, u64 stack_top) {
    runtime_entry_set(kEntryReturned, entry_returned, "thread entry returned");
    const KernelConfig& config = kernel_config();
    // Registers at process start: the kernel passes x0 = 0 and x1 = the main thread's handle to rtld's entry.
    u32 handle = 0, error = 0;
    Context scratch{};
    auto thread = make_thread(entry_address, 0, stack_top, config.main_priority, config.main_core, &handle, scratch, &error);
    if (!thread) fail("cannot create the main thread (result 0x{:x})", error);
    thread->ctx.x[0] = 0;
    thread->ctx.x[1] = handle;
    std::lock_guard lock(kernel_lock());
    if (!start_host_thread(*thread)) fail("cannot start the main thread");
    return thread;
}

void thread_svc(Context& c, u32 number, u64 site) {
    switch (number) {
        case 0x08: c.x[0] = create_thread(c); break;  // CreateThread(_, entry, arg, stack_top, priority, core) -> result, handle
        case 0x09: c.x[0] = start_thread(static_cast<u32>(c.x[0])); break;
        case 0x0A: exit_thread();
        case 0x0B: c.x[0] = sleep_thread(static_cast<s64>(c.x[0])); break;
        case 0x0C: {  // GetThreadPriority(_, handle) -> result, priority
            const auto thread = handle_get_thread(static_cast<u32>(c.x[1]));
            c.x[0] = thread ? result::kSuccess : result::kInvalidHandle;
            c.x[1] = thread ? static_cast<u64>(thread->priority.load()) : 0;
            break;
        }
        case 0x0D: {  // SetThreadPriority(handle, priority)
            const auto thread = handle_get_thread(static_cast<u32>(c.x[0]));
            const s32 priority = static_cast<s32>(c.x[1]);
            if (!thread) c.x[0] = result::kInvalidHandle;
            else if (priority < 0 || priority > 63 || !priority_allowed(priority)) c.x[0] = result::kInvalidPriority;
            else {
                sync_set_priority(*thread, priority);
                c.x[0] = result::kSuccess;
            }
            break;
        }
        case 0x0E: {  // GetThreadCoreMask(_, _, handle) -> result, ideal core, affinity mask
            const auto thread = handle_get_thread(static_cast<u32>(c.x[2]));
            c.x[0] = thread ? result::kSuccess : result::kInvalidHandle;
            std::lock_guard lock(kernel_lock());
            c.x[1] = thread ? static_cast<u64>(static_cast<s64>(thread->ideal_core.load())) : 0;
            c.x[2] = thread ? thread->core_mask.load() : 0;
            break;
        }
        case 0x0F: c.x[0] = set_core_mask(static_cast<u32>(c.x[0]), static_cast<s32>(c.x[1]), c.x[2]); break;
        case 0x10: {  // GetCurrentProcessorNumber chooses one of the thread's allowed guest cores.
            std::lock_guard lock(kernel_lock());
            const s32 ideal = current_thread() ? current_thread()->ideal_core.load() : 0;
            c.x[0] = ideal >= 0 ? static_cast<u64>(ideal) : std::countr_zero(current_thread()->core_mask.load());
            break;
        }
        case 0x24: {
            const auto object = handle_get(static_cast<u32>(c.x[1]));
            const bool valid = object && (object->type == KObject::Type::Thread || object->type == KObject::Type::Process);
            c.x[0] = valid ? result::kSuccess : result::kInvalidHandle;
            c.x[1] = valid ? 0x57 : 0;
            break;
        }
        case 0x25: {  // GetThreadId(_, handle) -> result, id
            const auto thread = handle_get_thread(static_cast<u32>(c.x[1]));
            c.x[0] = thread ? result::kSuccess : result::kInvalidHandle;
            c.x[1] = thread ? thread->id : 0;
            break;
        }
        case 0x36:  // SynchronizePreemptionState: the kernel asks a thread to yield when it ended a user-disabled preemption section
            host_yield();
            break;
        default: guest_stop(c, StopReason::Svc, site, number, "thread supervisor call not implemented");
    }
}

}  // namespace ttyd
