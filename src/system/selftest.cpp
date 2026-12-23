// ttyd-tool run --headless --selftest <name>: checks of the kernel layer through its real entry, guest_svc.
//
// The boot path reaches only part of the kernel layer (threads and the address arbiter so far), and the SDK's mutexes,
// condition variables and events lean on the rest. These tests run native functions as guest threads and drive the supervisor
// calls exactly as the SDK does (libnx's mutex protocol, the SDK's wait calls), then check the results:
//
//   sync     the mutex handover, process-wide key, address arbiter, events, WaitSynchronization and priority order;
//            ends with ExitProcess when every check passes (exit 0)
//   hang     blocks the main thread forever: the watchdog must end the run with reason `hang` after 10 s (exit 0 when it does)
//   threads  asks for 70 threads: the run must stop with reason `thread_limit`
//   memory   maps and touches more than its limit (512 MiB for this check): the run must stop with reason `memory_limit`
//   cpu      keeps 6 threads spinning: the run must stop with reason `cpu_limit`
//   platform calls the platform bindings (oe, settings, time, csrng, hid, fs) as generated code does and checks their answers and the
//            files they write (in data/local/runs/selftest-save); ends with ExitProcess when every check passes (exit 0)
//   audio    opens a renderer through the SDK's own audio API, plays a voice through a device sink and a circular buffer sink and checks
//            the quanta, the events, the voice's progress and the output; then AudioOut (audio_checks.cpp); ends with ExitProcess
//   graphics the NVN front end through its entries (nvn_checks.cpp); ends with the fourth present (frames_done)
//   vulkan   the Vulkan back end through the same entries (vk_checks.cpp): pools, deswizzle, write watch, clears and copies, timelines, PNG; ends with ExitProcess
//
// A test passes when the run ends the way it names. The report carries the individual checks.

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <zstd.h>

#include "cpu/arena.h"
#include "cpu/dispatch.h"
#include "cpu/dispatch_hook.h"
#include "cpu/patch_points.h"
#include "cpu/stop.h"
#include "system/audio_checks.h"
#include "system/bindings.h"
#include "system/faster_loading.h"
#include "system/native.h"
#include "system/kernel.h"
#include "system/platform_state.h"
#include "graphics/nvn_selftest.h"
#include "graphics/vk_checks.h"
#include "system/selftest.h"

namespace ttyd {

namespace {

constexpr u64 kSite = 0xFFFF'0000'0000ull;  // the "guest address" the test's supervisor calls come from
constexpr u32 kEntryMain = 5, kEntryMutexWorker = 6, kEntryProducer = 7, kEntryConsumer = 8, kEntryWaiter = 9, kEntrySleeper = 10, kEntrySpinner = 11, kEntryPriority = 12, kEntryPoster = 13;

std::mutex g_results_lock;
std::vector<std::pair<std::string, std::string>> g_results;  // check name -> "ok" or what went wrong
std::atomic<int> g_failures{0};
std::string g_test;
u32 g_main_handle = 0;  // the main thread's handle: x1 holds it at entry only, svc outputs overwrite it

void check(const std::string& name, bool ok, const std::string& detail = {}) {
    std::lock_guard lock(g_results_lock);
    g_results.emplace_back(name, ok ? "ok" : (detail.empty() ? "FAILED" : "FAILED: " + detail));
    if (!ok) ++g_failures;
}

u32 svc(Context& c, u32 number, u64 a0 = 0, u64 a1 = 0, u64 a2 = 0, u64 a3 = 0, u64 a4 = 0, u64 a5 = 0) {
    c.x[0] = a0;
    c.x[1] = a1;
    c.x[2] = a2;
    c.x[3] = a3;
    c.x[4] = a4;
    c.x[5] = a5;
    guest_svc(c, number, kSite);
    return static_cast<u32>(c.x[0]);
}

double now_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// ---- libnx's mutex protocol over the kernel's ArbitrateLock/ArbitrateUnlock --------------------------------------------------

bool cas(u32* word, u32 expected, u32 desired) { return __atomic_compare_exchange_n(word, &expected, desired, false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE); }

void mutex_lock(Context& c, u32* word, u32 self) {
    for (;;) {
        u32 cur = __atomic_load_n(word, __ATOMIC_ACQUIRE);
        if (cur == 0) {
            if (cas(word, 0, self)) return;
            continue;
        }
        if (!(cur & kHandleWaitMask)) {
            if (!cas(word, cur, cur | kHandleWaitMask)) continue;
            cur |= kHandleWaitMask;
        }
        svc(c, 0x1A, cur & ~kHandleWaitMask, reinterpret_cast<u64>(word), self);
        if ((__atomic_load_n(word, __ATOMIC_ACQUIRE) & ~kHandleWaitMask) == self) return;  // the kernel handed the lock over
    }
}

void mutex_unlock(Context& c, u32* word, u32 self) {
    if (cas(word, self, 0)) return;  // nobody waited
    svc(c, 0x1B, reinterpret_cast<u64>(word));
}

// ---- shared test state, in guest heap memory (so the first touch also exercises the demand commit) ----------------------------------

struct Shared {
    u32 mutex;
    u32 pad0;
    volatile u64 counter;
    u32 cv_key;
    u32 pad1;
    volatile u64 slot;      // producer/consumer: the value in the slot, 0 when empty
    volatile u64 consumed;  // checksum of consumed values
    volatile u64 produced;
    u32 arbiter_word;
    u32 arbiter_woken;
    u32 order_mutex;
    u32 order_index;
    u32 order[8];
    u32 event_handle;
    u32 ready;              // threads that reached their wait
    u64 iterations;
};

struct Args {
    Shared* shared;
    u64 id;
};

u32 own_handle(const Context& c) { return static_cast<u32>(c.x[1]); }

void exit_thread(Context& c) { svc(c, 0x0A); }

void mutex_worker(Context& c) {
    auto* args = reinterpret_cast<Args*>(c.x[0]);
    const u32 self = own_handle(c);
    Shared& s = *args->shared;
    for (u64 i = 0; i < s.iterations; ++i) {
        mutex_lock(c, &s.mutex, self);
        s.counter = s.counter + 1;  // not atomic: only the lock keeps this exact
        mutex_unlock(c, &s.mutex, self);
    }
    exit_thread(c);
}

// The SDK's condition-variable signal: the supervisor call only while the kernel's "someone may wait" word is set.
void cv_broadcast(Context& c, u32* key) {
    if (__atomic_load_n(key, __ATOMIC_ACQUIRE) != 0) svc(c, 0x1D, reinterpret_cast<u64>(key), static_cast<u64>(-1));
}

// A one-slot queue with a mutex and a condition variable (the process-wide key), as nn::os::ConditionVariable uses them.
void producer(Context& c) {
    auto* args = reinterpret_cast<Args*>(c.x[0]);
    const u32 self = own_handle(c);
    Shared& s = *args->shared;
    for (u64 v = 1; v <= s.iterations; ++v) {
        mutex_lock(c, &s.mutex, self);
        while (s.slot != 0) {
            const u32 r = svc(c, 0x1C, reinterpret_cast<u64>(&s.mutex), reinterpret_cast<u64>(&s.cv_key), self, static_cast<u64>(-1));
            if (r != 0) mutex_lock(c, &s.mutex, self);  // a timeout leaves the mutex unowned
        }
        s.slot = v;
        s.produced += v;
        cv_broadcast(c, &s.cv_key);  // wake every waiter
        mutex_unlock(c, &s.mutex, self);
    }
    exit_thread(c);
}

void consumer(Context& c) {
    auto* args = reinterpret_cast<Args*>(c.x[0]);
    const u32 self = own_handle(c);
    Shared& s = *args->shared;
    for (u64 n = 0; n < s.iterations; ++n) {
        mutex_lock(c, &s.mutex, self);
        while (s.slot == 0) {
            const u32 r = svc(c, 0x1C, reinterpret_cast<u64>(&s.mutex), reinterpret_cast<u64>(&s.cv_key), self, static_cast<u64>(-1));
            if (r != 0) mutex_lock(c, &s.mutex, self);
        }
        s.consumed += s.slot;
        s.slot = 0;
        cv_broadcast(c, &s.cv_key);
        mutex_unlock(c, &s.mutex, self);
    }
    exit_thread(c);
}

// Waits on the address arbiter until the word is not 0, then records that it woke.
void arbiter_waiter(Context& c) {
    auto* args = reinterpret_cast<Args*>(c.x[0]);
    Shared& s = *args->shared;
    __atomic_fetch_add(&s.ready, 1, __ATOMIC_ACQ_REL);
    const u32 r = svc(c, 0x34, reinterpret_cast<u64>(&s.arbiter_word), 2 /* WaitIfEqual */, 0, static_cast<u64>(-1));
    if (r == 0 && s.arbiter_word != 0) __atomic_fetch_add(&s.arbiter_woken, 1, __ATOMIC_ACQ_REL);
    exit_thread(c);
}

// Takes the order mutex (held by the test) and records the order the kernel hands it out in.
void priority_waiter(Context& c) {
    auto* args = reinterpret_cast<Args*>(c.x[0]);
    const u32 self = own_handle(c);
    Shared& s = *args->shared;
    __atomic_fetch_add(&s.ready, 1, __ATOMIC_ACQ_REL);
    mutex_lock(c, &s.order_mutex, self);
    s.order[__atomic_fetch_add(&s.order_index, 1, __ATOMIC_ACQ_REL)] = static_cast<u32>(args->id);
    mutex_unlock(c, &s.order_mutex, self);
    exit_thread(c);
}

void sleeper(Context& c) {
    for (;;) svc(c, 0x0B, 100'000'000);
}

void spinner(Context&) {
    volatile u64 x = 0;
    for (;;) {
        x = x + 1;
        _mm_pause();
    }
}

// ---- helpers for the main test thread ---------------------------------------------------------------------------------------

struct Threads {
    Context& c;
    u64 heap;         // guest memory for stacks and arguments
    u64 next = 0x10000;
    u32 create(u32 entry_slot, Args* args, int priority = 44) {
        const u64 stack_top = heap + next + 0x4000;
        next += 0x4000;
        const u32 r = svc(c, 0x08, 0, runtime_entry_address(entry_slot), reinterpret_cast<u64>(args), stack_top, static_cast<u64>(priority), static_cast<u64>(-2));
        if (r != 0) return 0;
        const u32 handle = static_cast<u32>(c.x[1]);
        if (svc(c, 0x09, handle) != 0) return 0;
        return handle;
    }
};

bool wait_all(Context& c, const std::vector<u32>& handles, double timeout_ms) {
    for (const u32 h : handles) {
        u32 list[1] = {h};
        if (svc(c, 0x18, 0, reinterpret_cast<u64>(list), 1, static_cast<u64>(static_cast<s64>(timeout_ms * 1e6))) != 0) return false;
    }
    return true;
}

void test_sync(Context& c) {
    // Heap: the kernel's own first-touch commit.
    check("SetHeapSize returns the heap region", svc(c, 0x01, 0, 0x20'0000) == 0 && c.x[1] == address_space().heap_base);
    const u64 heap = c.x[1];
    check("a granule is committed only when touched", arena_demand_committed() == 0);
    auto* shared = reinterpret_cast<Shared*>(heap);
    std::memset(shared, 0, sizeof *shared);
    shared->iterations = 3000;
    check("heap memory is committed on the first touch", arena_demand_committed() == kDemandGranule);
    Threads threads{c, heap};
    Args args[8];
    for (u64 i = 0; i < 8; ++i) args[i] = {shared, i};

    // 1. mutex: four threads, one lock.
    {
        std::vector<u32> handles;
        for (int i = 0; i < 4; ++i) handles.push_back(threads.create(kEntryMutexWorker, &args[i]));
        check("four mutex workers started", std::none_of(handles.begin(), handles.end(), [](u32 h) { return h == 0; }));
        check("the workers exit and WaitSynchronization sees it", wait_all(c, handles, 20'000));
        check("the mutex keeps 4 x 3000 increments exact", shared->counter == 4 * 3000, std::format("counter {}", static_cast<u64>(shared->counter)));
        check("the mutex word is free afterwards", shared->mutex == 0, std::format("word 0x{:x}", shared->mutex));
    }
    // 2. condition variable: producer and consumer with a one-slot queue.
    {
        shared->iterations = 2000;
        const u32 p = threads.create(kEntryProducer, &args[0]), q = threads.create(kEntryConsumer, &args[1]);
        check("producer and consumer finish", p && q && wait_all(c, {p, q}, 20'000));
        check("every value arrived once", shared->consumed == shared->produced && shared->produced == 2000ull * 2001 / 2, std::format("{} of {}", static_cast<u64>(shared->consumed), static_cast<u64>(shared->produced)));
        check("the mutex word is free after the queue test", shared->mutex == 0, std::format("word 0x{:x}", shared->mutex));
        check("the condition variable's waiter word is clear once nobody waits", shared->cv_key == 0, std::format("word 0x{:x}", shared->cv_key));
    }
    // 3. address arbiter.
    {
        double t0 = now_ms();
        u32 r = svc(c, 0x34, reinterpret_cast<u64>(&shared->arbiter_word), 2, 5, 15'000'000);  // word is 0, not 5: nothing to wait for
        check("WaitForAddress(WaitIfEqual) returns InvalidState when the value differs", r == result::kInvalidState, std::format("0x{:x}", r));
        t0 = now_ms();
        r = svc(c, 0x34, reinterpret_cast<u64>(&shared->arbiter_word), 2, 0, 20'000'000);  // equal: waits 20 ms and times out
        const double waited = now_ms() - t0;
        check("WaitForAddress times out after the timeout", r == result::kTimedOut && waited >= 18, std::format("0x{:x} after {:.1f} ms", r, waited));
        check("WaitIfLessThan with a zero timeout times out at once", svc(c, 0x34, reinterpret_cast<u64>(&shared->arbiter_word), 0, 1, 0) == result::kTimedOut);
        shared->ready = 0;
        const u32 a = threads.create(kEntryWaiter, &args[0]), b = threads.create(kEntryWaiter, &args[1]);
        while (__atomic_load_n(&shared->ready, __ATOMIC_ACQUIRE) < 2) host_sleep_ns(200'000);
        host_sleep_ns(20'000'000);  // let both reach the kernel
        __atomic_store_n(&shared->arbiter_word, 1, __ATOMIC_RELEASE);
        check("SignalToAddress wakes one waiter when asked for one", svc(c, 0x35, reinterpret_cast<u64>(&shared->arbiter_word), 0, 0, 1) == 0);
        host_sleep_ns(50'000'000);
        check("exactly one waiter woke", __atomic_load_n(&shared->arbiter_woken, __ATOMIC_ACQUIRE) == 1, std::format("{} woke", shared->arbiter_woken));
        svc(c, 0x35, reinterpret_cast<u64>(&shared->arbiter_word), 0, 0, static_cast<u64>(-1));  // the rest
        check("the other waiter wakes on the next signal", a && b && wait_all(c, {a, b}, 5'000) && shared->arbiter_woken == 2);
        shared->arbiter_word = 4;
        check("SignalAndIncrementIfEqual increments an equal word", svc(c, 0x35, reinterpret_cast<u64>(&shared->arbiter_word), 1, 4, 0) == 0 && shared->arbiter_word == 5);
        check("SignalAndIncrementIfEqual fails on a different word", svc(c, 0x35, reinterpret_cast<u64>(&shared->arbiter_word), 1, 4, 0) == result::kInvalidState);
        shared->arbiter_word = 3;
        check("DecrementAndWaitIfLessThan decrements and waits", svc(c, 0x34, reinterpret_cast<u64>(&shared->arbiter_word), 1, 9, 10'000'000) == result::kTimedOut && shared->arbiter_word == 2);
    }
    // 4. events and WaitSynchronization.
    {
        auto event = std::make_shared<KEvent>();
        const u32 handle = handle_create(event);
        u32 list[1] = {handle};
        check("an unsignalled event times out", svc(c, 0x18, 0, reinterpret_cast<u64>(list), 1, 5'000'000) == result::kTimedOut);
        check("a readable event cannot signal itself", svc(c, 0x11, handle) == result::kInvalidHandle);
        event_signal(*event);
        check("a signalled event satisfies a wait", svc(c, 0x18, 0, reinterpret_cast<u64>(list), 1, 0) == 0 && c.x[1] == 0);
        check("ResetSignal clears a signalled event", svc(c, 0x17, handle) == 0 && svc(c, 0x18, 0, reinterpret_cast<u64>(list), 1, 0) == result::kTimedOut);
        check("ResetSignal on a clear event is InvalidState", svc(c, 0x17, handle) == result::kInvalidState);
        check("WaitSynchronization on a bad handle is InvalidHandle", svc(c, 0x18, 0, reinterpret_cast<u64>(std::array<u32, 1>{0x1234}.data()), 1, 0) == result::kInvalidHandle);
        check("an immediately ready event takes precedence over cancellation", svc(c, 0x19, kPseudoCurrentThread) == 0 &&
              (event_signal(*event), svc(c, 0x18, 0, reinterpret_cast<u64>(list), 1, 0)) == 0 && svc(c, 0x17, handle) == 0);
        check("zero timeout preserves cancellation for the next blocking wait", svc(c, 0x18, 0, reinterpret_cast<u64>(list), 1, 0) == result::kTimedOut &&
              svc(c, 0x18, 0, reinterpret_cast<u64>(list), 1, -1) == result::kCancelled);
        check("CancelSynchronization makes the next wait return Cancelled", svc(c, 0x19, kPseudoCurrentThread) == 0 && svc(c, 0x18, 0, reinterpret_cast<u64>(list), 1, 1'000'000) == result::kCancelled);
        check("the cancellation is used up", svc(c, 0x18, 0, reinterpret_cast<u64>(list), 1, 1'000'000) == result::kTimedOut);
        KThread* waiting = current_thread();
        std::atomic<bool> done{false};
        std::thread wakeups([&] {
            for (unsigned i = 0; i < 40 && !done.load(); ++i) {
                host_sleep_ns(5'000'000);
                std::lock_guard lock(kernel_lock());
                if (waiting->wait_kind == WaitKind::Synchronization && !waiting->wake.load()) thread_wake(*waiting, result::kSuccess);
            }
        });
        const double started = now_ms();
        const u32 timed = event_wait(*event, 30'000'000, true);
        const double elapsed = now_ms() - started;
        done = true;
        wakeups.join();
        check("repeated wakeups preserve an event wait's original deadline", timed == result::kTimedOut && elapsed < 150, std::format("{:.1f} ms", elapsed));
        check("CloseHandle closes it", svc(c, 0x16, handle) == 0 && svc(c, 0x16, handle) == result::kInvalidHandle);
    }
    // 5. priority order: the lock goes to the waiting thread of highest priority (lowest number), oldest first among equals.
    {
        const u32 self = g_main_handle;
        mutex_lock(c, &shared->order_mutex, self);
        shared->ready = 0;
        shared->order_index = 0;
        const int priorities[4] = {50, 30, 44, 30};
        std::vector<u32> handles;
        for (u64 i = 0; i < 4; ++i) {
            args[i].id = i;
            handles.push_back(threads.create(kEntryPriority, &args[i], priorities[i]));
            while (__atomic_load_n(&shared->ready, __ATOMIC_ACQUIRE) < i + 1) host_sleep_ns(200'000);
            host_sleep_ns(15'000'000);  // thread i is waiting in the kernel before thread i + 1 starts
        }
        check("the owner inherits the highest waiter's priority", svc(c, 0x0C, 0, self) == 0 && c.x[1] == 30);
        check("a blocked waiter's new priority propagates to its owner", svc(c, 0x0D, handles[2], 28) == 0 && svc(c, 0x0C, 0, self) == 0 && c.x[1] == 28);
        mutex_unlock(c, &shared->order_mutex, self);
        check("the four waiters finish", wait_all(c, handles, 10'000));
        // The newly promoted waiter wins, followed by the two equal-priority waiters in arrival order.
        const bool order_ok = shared->order[0] == 2 && shared->order[1] == 1 && shared->order[2] == 3 && shared->order[3] == 0;
        check("the lock goes by priority, then arrival", order_ok, std::format("{} {} {} {}", shared->order[0], shared->order[1], shared->order[2], shared->order[3]));
    }
    // 6. thread bookkeeping.
    {
        check("GetThreadPriority reports the NPDM's main priority", svc(c, 0x0C, 0, kPseudoCurrentThread) == 0 && c.x[1] == 44);
        check("SetThreadPriority rejects a priority the NPDM does not allow", svc(c, 0x0D, kPseudoCurrentThread, 10) == result::kInvalidPriority);
        check("GetThreadId of the current thread is 1", svc(c, 0x25, 0, kPseudoCurrentThread) == 0 && c.x[1] == 1);
        check("GetInfo(DebuggerAttached) takes no handle, as the SDK calls it", svc(c, 0x29, 0, 8, 0, 0) == 0 && c.x[1] == 0 && svc(c, 0x29, 0, 8, kPseudoCurrentProcess, 0) == result::kInvalidHandle);
        check("SetThreadCoreMask rejects a mask outside cores 0-2", svc(c, 0x0F, kPseudoCurrentThread, 0, 0x8) == result::kInvalidCoreId);
        check("an unrestricted ideal core still uses the selected affinity", svc(c, 0x0F, kPseudoCurrentThread, static_cast<u64>(-1), 4) == 0 &&
              svc(c, 0x10) == 2 && svc(c, 0x0E, 0, 0, kPseudoCurrentThread) == 0 && c.x[2] == 4);
        svc(c, 0x0F, kPseudoCurrentThread, static_cast<u64>(-2), 0);
        const u64 stack = heap + threads.next + 0x4000;
        auto create = [&] { return svc(c, 0x08, 0, runtime_entry_address(kEntryPriority), reinterpret_cast<u64>(&args[0]), stack, 44, 0); };
        bool reused = true;
        u64 previous_tls = 0;
        for (unsigned i = 0; i < 80 && reused; ++i) {
            reused = create() == 0;
            if (!reused) break;
            const u32 handle = static_cast<u32>(c.x[1]);
            const auto thread = handle_get_thread(handle);
            reused = (!previous_tls || previous_tls == thread->tls) && svc(c, 0x16, handle) == 0;
            previous_tls = thread->tls;
        }
        check("closing unstarted threads reclaims their slots and TLS", reused);
        if (create() == 0) {
            const u32 handle = static_cast<u32>(c.x[1]);
            std::atomic<bool> start{false};
            u32 other_result = 0;
            std::thread other([&] {
                Context caller{};
                while (!start.load()) std::this_thread::yield();
                caller.x[0] = handle;
                thread_svc(caller, 0x09, 0);
                other_result = static_cast<u32>(caller.x[0]);
            });
            start = true;
            const u32 this_result = svc(c, 0x09, handle);
            other.join();
            check("two simultaneous starts execute one worker", ((this_result == 0 && other_result == result::kInvalidState) ||
                  (other_result == 0 && this_result == result::kInvalidState)) && wait_all(c, {handle}, 1000) && shared->order_index == 5);
            svc(c, 0x16, handle);
        } else check("a worker for competing starts can be created", false);
        check("GetSystemTick runs at 19.2 MHz", [&] {
            svc(c, 0x1E);
            const u64 t0 = c.x[0];
            host_sleep_ns(50'000'000);
            svc(c, 0x1E);
            const double ticks = static_cast<double>(c.x[0] - t0);
            return ticks > 0.045 * 19.2e6 && ticks < 0.2 * 19.2e6;
        }());
    }
    check("the heap committed only what the test touched", arena_demand_committed() <= 8 * kDemandGranule, std::format("{} bytes", arena_demand_committed()));

    // 7. The calls beyond the NPDM's list that the in-process audio server makes (kernel.h): CreateEvent (0x45), MapTransferMemory (0x51) and
    // UnmapTransferMemory (0x52), with Mesosphere's results. UnmapSharedMemory (0x14) is in the NPDM's list and has no implementation:
    // it is not an extension, and a call to it stops the run ("supervisor call not implemented").
    {
        bool exactly_three = true;
        for (u32 n = 0; n < 256; ++n) exactly_three &= svc_extension_allowed(n) == (n == 0x45 || n == 0x51 || n == 0x52);
        check("the extension list is exactly CreateEvent, MapTransferMemory and UnmapTransferMemory (0x14 is not on it)", exactly_three && !svc_extension_allowed(0x14));
        constexpr u64 kShort = 5'000'000;  // ns
        // CreateEvent -> result, writable handle, readable handle.
        check("CreateEvent returns two different handles", svc(c, 0x45) == 0 && c.x[1] != 0 && c.x[2] != 0 && c.x[1] != c.x[2]);
        const u32 writable = static_cast<u32>(c.x[1]), readable = static_cast<u32>(c.x[2]);
        u32 readable_list[1] = {readable}, writable_list[1] = {writable};
        auto readable_state = [&](u64 timeout) { return svc(c, 0x18, 0, reinterpret_cast<u64>(readable_list), 1, timeout); };
        check("the readable half is clear until the writable half signals", readable_state(kShort) == result::kTimedOut);
        check("SignalEvent on the writable handle signals the readable one", svc(c, 0x11, writable) == 0 && readable_state(0) == 0);
        check("ResetSignal on the readable handle clears it", svc(c, 0x17, readable) == 0 && readable_state(kShort) == result::kTimedOut);
        check("ClearEvent on the writable handle clears it too", svc(c, 0x11, writable) == 0 && svc(c, 0x12, writable) == 0 && readable_state(kShort) == result::kTimedOut);
        check("the writable half cannot be waited on", svc(c, 0x18, 0, reinterpret_cast<u64>(writable_list), 1, kShort) == result::kInvalidHandle);
        check("both halves close", svc(c, 0x16, writable) == 0 && svc(c, 0x16, readable) == 0);
        check("a closed event is no handle any more", svc(c, 0x11, writable) == result::kInvalidHandle);
        // The transfer memory: a range of the heap with a pattern, mapped into the alias region and back.
        // The mapping goes to free address space the ASLR info describes, outside the heap and alias regions (memory.cpp).
        const u64 range = heap + 0x10'0000, bytes = 0x3000, alias = address_space().aslr_base + 0x30'0000'0000ull;
        auto* data = reinterpret_cast<u8*>(range);
        for (u64 i = 0; i < bytes; ++i) data[i] = static_cast<u8>(i * 7 + 3);
        check("CreateTransferMemory takes the range", svc(c, 0x15, 0, range, bytes, 0) == 0 && c.x[1] != 0);
        const u32 memory = static_cast<u32>(c.x[1]);
        check("MapTransferMemory refuses an unaligned address", svc(c, 0x51, memory, alias + 0x10, bytes, 0) == result::kInvalidAddress);
        check("MapTransferMemory refuses a size that is not the whole range", svc(c, 0x51, memory, alias, bytes - 0x1000, 0) == result::kInvalidSize);
        check("MapTransferMemory refuses an address in the heap region, in the alias region and past the address space",
              svc(c, 0x51, memory, range, bytes, 0) == result::kInvalidCurrentMemory && svc(c, 0x51, memory, address_space().alias_base + 0x100'0000, bytes, 0) == result::kInvalidCurrentMemory &&
                  svc(c, 0x51, memory, address_space().aslr_base + address_space().aslr_size, bytes, 0) == result::kInvalidCurrentMemory);
        check("MapTransferMemory refuses a permission other than the one the memory was created with", svc(c, 0x51, memory, alias, bytes, 1) == result::kInvalidState);
        check("MapTransferMemory refuses a handle that is no transfer memory", svc(c, 0x51, 0x1234, alias, bytes, 0) == result::kInvalidHandle);
        check("MapTransferMemory maps the range", svc(c, 0x51, memory, alias, bytes, 0) == 0);
        const auto* mapped = reinterpret_cast<u8*>(alias);
        bool pattern = true;
        for (u64 i = 0; i < bytes; ++i) pattern &= mapped[i] == static_cast<u8>(i * 7 + 3);
        check("the mapping holds the owner's bytes", pattern);
        reinterpret_cast<u8*>(alias)[5] = 0xEE;
        check("a second mapping of the same memory is InvalidState", svc(c, 0x51, memory, alias + 0x10'0000, bytes, 0) == result::kInvalidState);
        check("UnmapTransferMemory refuses another address", svc(c, 0x52, memory, alias + 0x1000, bytes) == result::kInvalidCurrentMemory);
        check("UnmapTransferMemory unmaps it", svc(c, 0x52, memory, alias, bytes) == 0);
        check("unmapping again is InvalidState", svc(c, 0x52, memory, alias, bytes) == result::kInvalidState);
        check("CloseHandle gives the range back to its owner", svc(c, 0x16, memory) == 0);
        check("the owner sees the bytes the mapping changed, and no others", data[5] == 0xEE && data[4] == static_cast<u8>(4 * 7 + 3) && data[bytes - 1] == static_cast<u8>((bytes - 1) * 7 + 3));
        // Every use is counted by number with the instruction and the caller: CreateEvent once, Map nine times (eight refused), Unmap three.
        std::vector<SvcExtensionUse> uses;
        svc_extension_uses(uses);
        u64 creates = 0, maps = 0, unmaps = 0;
        bool sites_ok = !uses.empty();
        for (const SvcExtensionUse& use : uses) {
            (use.number == 0x45 ? creates : use.number == 0x51 ? maps : unmaps) += use.count;
            sites_ok &= use.site == kSite && (use.number == 0x45 || use.number == 0x51 || use.number == 0x52);
        }
        check("the report counts each extension use with its site", sites_ok && creates == 1 && maps == 9 && unmaps == 3, std::format("CreateEvent {} Map {} Unmap {}", creates, maps, unmaps));
    }
}

void test_hang(Context& c) {
    // A wait nothing will end, with every other thread gone: the watchdog has to notice.
    auto event = std::make_shared<KEvent>();
    const u32 handle = handle_create(event);
    u32 list[1] = {handle};
    svc(c, 0x18, 0, reinterpret_cast<u64>(list), 1, static_cast<u64>(-1));
}

void test_threads(Context& c) {
    svc(c, 0x01, 0, 0x20'0000);
    const u64 heap = c.x[1];
    Threads threads{c, heap};
    for (int i = 0; i < 70; ++i) {
        Args* args = reinterpret_cast<Args*>(heap + 0x100);
        if (threads.create(kEntrySleeper, args) == 0) check("a thread could be created", false, std::format("thread {} failed", i));
    }
}

void test_memory(Context& c) {
    // 1 GiB at a time in the alias region, touched page by page: the run has to stop itself above its private-memory limit, which for this
    // check is 512 MiB (boot.cpp), so it stops well under 1 GB; the 8 GiB mapped would be over the game's own 4 GiB limit as well.
    const u64 base = address_space().alias_base;
    for (u64 chunk = 0; chunk < 8; ++chunk) {
        const u64 at = base + chunk * (u64{1} << 30);
        if (svc(c, 0x2C, at, u64{1} << 30) != 0) check("MapPhysicalMemory", false);
        for (u64 offset = 0; offset < (u64{1} << 30); offset += kDemandGranule) *reinterpret_cast<volatile u8*>(at + offset) = 1;
    }
}

void test_cpu(Context& c) {
    svc(c, 0x01, 0, 0x20'0000);
    const u64 heap = c.x[1];
    Threads threads{c, heap};
    Args* args = reinterpret_cast<Args*>(heap + 0x100);
    for (int i = 0; i < 6; ++i) threads.create(kEntrySpinner, args);
    for (;;) svc(c, 0x0B, 100'000'000);
}

// ---- the platform bindings (src/system/bind_*.cpp), called as the generated code calls them -----------------------------------

// Runs the registered native function for `symbol` with integer arguments in x0.. and returns x0.
u64 native(Context& c, const char* symbol, std::initializer_list<u64> args = {}) {
    const NativeBinding* binding = find_native_binding(symbol);
    if (!binding) {
        check(std::string("registered: ") + symbol, false, "no such binding");
        return 0;
    }
    unsigned i = 0;
    for (const u64 a : args) c.x[i++] = a;
    binding->fn(c);
    return c.x[0];
}

// Posts an operation-mode message after 100 ms, for the blocking PopNotificationMessage check.
void message_poster(Context& c) {
    svc(c, 0x0B, 100'000'000);
    oe_post_message(OeMessage::OperationModeChanged);
    exit_thread(c);
}

std::string text_at(u64 address, size_t length) {
    std::string out(reinterpret_cast<const char*>(address), length);
    return out.substr(0, out.find('\0'));
}

// Exercise the loader's decoder entries with a real asset split across worker calls.
void check_asset_decode(Context c, const std::vector<u8>& packed) {
    const u64 bytes = ZSTD_getFrameContentSize(packed.data(), packed.size());
    if (!bytes || bytes > 32 * 1024 * 1024) {
        check("asset decoder fixture has a bounded output size", false);
        return;
    }
    constexpr u32 alloc_slot = 14, free_slot = 15;  // local to the platform self-test
    runtime_entry_set(alloc_slot, [](Context& c) { set_result(c, reinterpret_cast<u64>(std::malloc(c.x[1]))); }, "selftest: zstd allocate");
    runtime_entry_set(free_slot, [](Context& c) { std::free(guest_ptr<void>(c.x[1])); }, "selftest: zstd free");
    u64 allocator[] = {runtime_entry_address(alloc_slot), runtime_entry_address(free_slot), 0};
    const u64 base = guest_module_base("main");
    auto entry = [&](u32 index) { return base + kPatchPoints[index].offset; };
    std::vector<u8> original(bytes), fast(bytes);
    auto run = [&](bool native, std::vector<u8>& out) {
        faster_loading_install(native);
        const u64 stream = guest_call(c, entry(patch_point_index("load_zstd_create")), {reinterpret_cast<u64>(allocator)});
        if (!stream) return false;
        size_t rc = guest_call(c, entry(patch_point_index("load_zstd_init")), {stream});
        ZSTD_outBuffer dst{out.data(), out.size(), 0};
        size_t at = 0;
        while (at < packed.size() && !ZSTD_isError(rc)) {
            const size_t chunk = std::min<size_t>(packed.size() - at, 64 * 1024);
            ZSTD_inBuffer src{packed.data() + at, chunk, 0};
            rc = guest_call(c, entry(patch_point_index("load_zstd_chunk")), {stream, reinterpret_cast<u64>(&dst), reinterpret_cast<u64>(&src)});
            if (src.pos != chunk) break;
            at += chunk;
        }
        guest_call(c, entry(patch_point_index("load_zstd_free")), {stream});
        return at == packed.size() && rc == 0 && dst.pos == out.size();
    };
    const double start = now_ms();
    const bool original_ok = run(false, original);
    const double middle = now_ms();
    const bool native_ok = run(true, fast);
    const double end = now_ms();
    check(std::format("native streaming asset decode matches the original byte for byte ({} bytes, original {:.2f} ms, native {:.2f} ms)", bytes, middle - start, end - middle),
          native_ok && original_ok && fast == original && patch_point_hits(patch_point_index("load_zstd_chunk")) > 1);
    std::fill(fast.begin(), fast.end(), 0);
    const double frame_start = now_ms();
    const u64 got = guest_call(c, entry(patch_point_index("load_zstd_frame")), {reinterpret_cast<u64>(fast.data()), bytes, reinterpret_cast<u64>(packed.data()), packed.size()});
    const double frame_ms = now_ms() - frame_start;
    check(std::format("native whole-frame asset decode matches original streaming output ({:.2f} ms)", frame_ms),
          original_ok && got == bytes && fast == original && patch_point_hits(patch_point_index("load_zstd_frame")) > 0);
    faster_loading_install(false);
}

void test_platform(Context& c) {
    check("SetHeapSize", svc(c, 0x01, 0, 0x40'0000) == 0);
    const u64 heap = c.x[1];
    std::memset(reinterpret_cast<void*>(heap), 0, 0x1000);
    const PlatformConfig& config = platform_config();
    auto put = [&](u64 at, std::string_view text) {
        std::memcpy(reinterpret_cast<void*>(heap + at), text.data(), text.size());
        reinterpret_cast<char*>(heap + at)[text.size()] = 0;
        return heap + at;
    };
    constexpr u64 kOut = 0x100, kBuffer = 0x1000, kBig = 0x10000;

    // oe: the launch state, the queue and the blocking pop.
    native(c, "_ZN2nn2oe10InitializeEv");
    native(c, "_ZN2nn2oe10InitializeEv");
    check("oe: docked reports operation mode Console (1)", native(c, "_ZN2nn2oe16GetOperationModeEv") == 1);
    check("oe: docked reports performance mode Boost (1)", native(c, "_ZN2nn2oe18GetPerformanceModeEv") == 1);
    check("oe: in focus after Initialize", native(c, "_ZN2nn2oe20GetCurrentFocusStateEv") == 1);
    const u64 language = native(c, "_ZN2nn2oe18GetDesiredLanguageEv");
    check("oe: desired language is the system language", std::string(reinterpret_cast<const char*>(&language), strnlen(reinterpret_cast<const char*>(&language), 8)) == config.language, std::format("0x{:x}", language));
    native(c, "_ZN2nn2oe42SetOperationModeChangedNotificationEnabledEb", {1});
    oe_post_message(OeMessage::PerformanceModeChanged);  // not enabled: AM does not queue it
    oe_post_message(OeMessage::OperationModeChanged);
    check("oe: an enabled message is delivered at once", native(c, "_ZN2nn2oe22PopNotificationMessageEv") == 30);
    {
        Threads threads{c, heap};
        Args args{};
        const double t0 = now_ms();
        const u32 poster = threads.create(kEntryPoster, &args);
        const u64 message = native(c, "_ZN2nn2oe22PopNotificationMessageEv");
        const double waited = now_ms() - t0;
        check("oe: PopNotificationMessage blocks until a message arrives", poster && message == 30 && waited > 60, std::format("message {} after {:.0f} ms", message, waited));
        wait_all(c, {poster}, 5000);
    }
    check("oe: the program has been active for a while", native(c, "_ZN2nn2oe25GetProgramTotalActiveTimeEv") > 0);
    {  // closing the window waits for a save: a stand-in for the game's save manager (bind_oe.cpp, oe_exit_allowed), whose three jobs each have an idle byte
        u64* const manager = reinterpret_cast<u64*>(tables_installed()->modules[0].base + 0x2525008);
        const u64 object = heap + kBig, owner = object + 0x100, queue = object + 0x200;
        native(c, "_ZN2nn2oe31EnterExitRequestHandlingSectionEv");
        check("oe: the game may be closed before it has a save manager", oe_exit_allowed());
        *reinterpret_cast<u64*>(object + 0x8) = owner;
        *reinterpret_cast<u64*>(owner + 0x28) = queue;
        for (const u64 idle : {0x260, 0x2a0, 0x2e0}) *reinterpret_cast<u8*>(queue + idle) = 1;
        *manager = object;
        bool each_job_holds = oe_exit_allowed();
        for (const u64 idle : {0x260, 0x2a0, 0x2e0}) {
            *reinterpret_cast<u8*>(queue + idle) = 0;
            each_job_holds = each_job_holds && !oe_exit_allowed();
            *reinterpret_cast<u8*>(queue + idle) = 1;
        }
        check("oe: each save job that is not idle holds the close back", each_job_holds);
        *reinterpret_cast<u8*>(queue + 0x260) = 0;
        native(c, "_ZN2nn2oe31LeaveExitRequestHandlingSectionEv");
        check("oe: outside the exit-request section nothing holds it back", oe_exit_allowed());
        *manager = 0;
        std::memset(reinterpret_cast<void*>(object), 0, 0x600);
    }

    // settings: the console's 18 language codes in Language order.
    const u64 codes = heap + kBuffer;
    check("settings: 18 language codes", native(c, "_ZN2nn8settings25GetAvailableLanguageCodesEPNS0_12LanguageCodeEi", {codes, 32}) == 18);
    check("settings: Language 1 is en-US, 12 en-GB", text_at(codes + 8, 8) == "en-US" && text_at(codes + 96, 8) == "en-GB");
    check("settings: LanguageCode::Make(14) is es-419", [&] {
        const u64 code = native(c, "_ZN2nn8settings12LanguageCode4MakeENS0_8LanguageE", {14});
        return std::string(reinterpret_cast<const char*>(&code), 6) == "es-419";
    }());

    // time: a frozen clock with an offset converts as the console does.
    native(c, "_ZN2nn4time10InitializeEv");
    PlatformConfig& writable = platform_config();
    const bool was_fixed = writable.clock_fixed;
    const s64 was_seconds = writable.clock_posix_seconds;
    const s32 was_offset = writable.clock_utc_offset_seconds;
    writable.clock_fixed = true;
    writable.clock_posix_seconds = 1700000000;  // 2023-11-14 22:13:20 UTC, a Tuesday
    writable.clock_utc_offset_seconds = 3600;
    check("time: GetCurrentTime returns the frozen clock", native(c, "_ZN2nn4time23StandardUserSystemClock14GetCurrentTimeEPNS0_9PosixTimeE", {heap + kOut}) == 0 && *reinterpret_cast<s64*>(heap + kOut) == 1700000000);
    *reinterpret_cast<s64*>(heap + kOut + 64) = 1700000000;
    check("time: ToCalendarTime succeeds", native(c, "_ZN2nn4time14ToCalendarTimeEPNS0_12CalendarTimeEPNS0_22CalendarAdditionalInfoERKNS0_9PosixTimeE", {heap + kOut + 16, heap + kOut + 32, heap + kOut + 64}) == 0);
    {
        const u8* calendar = reinterpret_cast<const u8*>(heap + kOut + 16);
        const u8* info = reinterpret_cast<const u8*>(heap + kOut + 32);
        s16 year;
        std::memcpy(&year, calendar, 2);
        s32 day_of_week, year_day, offset;
        std::memcpy(&day_of_week, info, 4);
        std::memcpy(&year_day, info + 4, 4);
        std::memcpy(&offset, info + 20, 4);
        check("time: 2023-11-14 23:13:20 at UTC+1", year == 2023 && calendar[2] == 11 && calendar[3] == 14 && calendar[4] == 23 && calendar[5] == 13 && calendar[6] == 20,
              std::format("{}-{}-{} {}:{}:{}", year, calendar[2], calendar[3], calendar[4], calendar[5], calendar[6]));
        check("time: Tuesday, day 317 of the year, offset 3600", day_of_week == 2 && year_day == 317 && offset == 3600, std::format("dow {} yday {} offset {}", day_of_week, year_day, offset));
    }
    writable.clock_fixed = was_fixed;
    writable.clock_posix_seconds = was_seconds;
    writable.clock_utc_offset_seconds = was_offset;

    // csrng: a fixed seed repeats from run to run and moves on from call to call.
    native(c, "_ZN2nn6crypto36GenerateCryptographicallyRandomBytesEPvm", {heap + kOut, 16});
    const u64 first = *reinterpret_cast<u64*>(heap + kOut);
    native(c, "_ZN2nn6crypto36GenerateCryptographicallyRandomBytesEPvm", {heap + kOut + 16, 16});
    const u64 second = *reinterpret_cast<u64*>(heap + kOut + 16);
    check("csrng: bytes come out and differ from call to call", first != 0 && second != 0 && first != second);

    // hid: the docked controller is a Pro Controller on npad No1, nothing pressed.
    native(c, "_ZN2nn3hid14InitializeNpadEv");
    *reinterpret_cast<u32*>(heap + kOut) = 0;
    *reinterpret_cast<u32*>(heap + kOut + 4) = 32;
    native(c, "_ZN2nn3hid22SetSupportedNpadIdTypeEPKjm", {heap + kOut, 2});
    native(c, "_ZN2nn3hid24SetSupportedNpadStyleSetENS_4util10BitFlagSetILi32ENS0_12NpadStyleTagEEE", {7});
    check("hid: npad No1 has the FullKey style, Handheld has none", native(c, "_ZN2nn3hid15GetNpadStyleSetERKj", {heap + kOut}) == 1 && native(c, "_ZN2nn3hid15GetNpadStyleSetERKj", {heap + kOut + 4}) == 0);
    {
        u8* state = reinterpret_cast<u8*>(heap + kOut + 64);
        std::memset(state, 0xEE, 40);
        native(c, "_ZN2nn3hid12GetNpadStateEPNS0_16NpadFullKeyStateERKj", {heap + kOut + 64, heap + kOut});
        s64 sampling;
        u32 attributes;
        std::memcpy(&sampling, state, 8);
        std::memcpy(&attributes, state + 32, 4);
        check("hid: the state is connected with nothing pressed", sampling >= 1 && attributes == 1 && *reinterpret_cast<u64*>(state + 8) == 0 && *reinterpret_cast<u64*>(state + 16) == 0);
        native(c, "_ZN2nn3hid12GetNpadStateEPNS0_17NpadHandheldStateERKj", {heap + kOut + 64, heap + kOut});
        check("hid: a Handheld state for the Pro Controller is the empty state", *reinterpret_cast<u64*>(state) == 0 && *reinterpret_cast<u32*>(state + 32) == 0);
        // The sampling number follows the guest's clock at one sample every 5 ms: reads inside one period agree, and a read 25 ms later is
        // 5 samples on (give or take the sleep's own error).
        auto sample = [&] {
            native(c, "_ZN2nn3hid12GetNpadStateEPNS0_16NpadFullKeyStateERKj", {heap + kOut + 64, heap + kOut});
            s64 value;
            std::memcpy(&value, state, 8);
            return value;
        };
        const s64 first = sample();
        const double t0 = now_ms();
        for (;;) {  // wait out the rest of the sampling period so the next read has a number of its own
            if (sample() != first) break;
            if (now_ms() - t0 > 100) break;
        }
        const s64 base = sample();
        hid_set_npad_values({.buttons = 1});
        const s64 after_update = sample();
        check("hid: an update cannot change buttons in a sample already returned", after_update != base || *reinterpret_cast<u64*>(state + 8) == 0);
        std::this_thread::sleep_for(std::chrono::milliseconds(25));
        const s64 later = sample();
        check("hid: the next sample includes the updated buttons", *reinterpret_cast<u64*>(state + 8) == 1);
        hid_set_npad_values({});
        check("hid: the sampling number advances with the clock, one per 5 ms (not once per read)", base > first && later - base >= 4 && later - base <= 9, std::format("{} -> {} after 25 ms", base, later));
    }
    *reinterpret_cast<u32*>(heap + kOut + 128) = 0x10001;  // the right device's handle
    native(c, "_ZN2nn3hid22GetVibrationDeviceInfoEPNS0_19VibrationDeviceInfoERKNS0_21VibrationDeviceHandleE", {heap + kOut + 132, heap + kOut + 128});
    check("hid: a right-hand vibration device reports position 2", *reinterpret_cast<s32*>(heap + kOut + 132) == 1 && *reinterpret_cast<s32*>(heap + kOut + 136) == 2);
    {  // rumble on conventional motors, polled every 5 ms as in play
        const u64 handles = heap + kOut + 160, values = heap + kOut + 176;
        const u32 left = platform_config().docked ? 3u : 4u | (0x20u << 8);
        reinterpret_cast<u32*>(handles)[0] = left;
        reinterpret_cast<u32*>(handles)[1] = left | 0x10000u;
        auto now = std::chrono::steady_clock::now();
        const auto play = [&](float low, float high) {  // one 5 ms sample of both actuators at their resonances
            for (u32 side = 0; side < 2; ++side) {
                float* const value = reinterpret_cast<float*>(values) + 4 * side;
                value[0] = low, value[1] = 160.0f, value[2] = high, value[3] = 320.0f;
            }
            native(c, "_ZN2nn3hid6detail19SendVibrationValuesEPKNS0_21VibrationDeviceHandleEPKNS0_14VibrationValueEi", {handles, values, 2});
            now += std::chrono::milliseconds(5);
            return hid_take_rumble(now).standard;
        };
        const auto share = [](u16 motor) { return motor / 65535.0; };
        for (u32 i = 0; i < 20; ++i) play(0, 0);
        const double first = share(play(0, 0.15f).high);
        double weakest = 1.0;
        u32 commands = 0;
        NpadRumble::Motors last{};
        for (u32 i = 0; i < 2000; ++i) {  // ten seconds of a held rumble that wavers by a tenth and has a silent sample in every ten
            const auto motors = play(0.05f, i % 10 == 9 ? 0.0f : 0.15f + 0.015f * static_cast<float>(i % 3 - 1.0));
            weakest = std::min(weakest, share(motors.high));
            commands += motors != last;
            last = motors;
        }
        check("hid: a held rumble keeps its strength for as long as it lasts, with no boost for a faint one", std::fabs(first - 0.15) < 1e-3 && weakest > 0.13, std::format("{:.3f} at the start, {:.3f} at the weakest", first, weakest));
        check("hid: a held rumble that wavers takes at most 25 commands a second", commands <= 250, std::format("{} in ten seconds", commands));
        for (u32 i = 0; i < 200; ++i) play(0, 0.15f);
        weakest = share(play(0, 0).high);
        for (u32 i = 0; i < 20; ++i) weakest = std::min(weakest, share(play(0, 0.15f).high));
        check("hid: one silent sample inside a constant rumble does not reach the motors", weakest > 0.13, std::format("{:.3f} at the weakest", weakest));
        const auto hit = play(1.0f, 1.0f);
        check("hid: a hit goes out at once, softened", share(hit.low) > 0.3 && share(hit.low) < 0.4 && hit.low == hit.high, std::format("{:.3f} and {:.3f}", share(hit.low), share(hit.high)));
        for (u32 i = 0; i < 25; ++i) last = play(0, 0);
        check("hid: the motors stop with the rumble", last == NpadRumble::Motors{});
    }

    // fs: the RomFS.
    native(c, "_ZN2nn2fs8MountRomEPKcPvm", {put(0x400, "contents"), 0, 0});
    check("fs: QueryMountRomCacheSize is a multiple of 8", native(c, "_ZN2nn2fs22QueryMountRomCacheSizeEPm", {heap + kOut}) == 0 && *reinterpret_cast<u64*>(heap + kOut) > 32 && *reinterpret_cast<u64*>(heap + kOut) % 8 == 0);
    {
        // The SDK's formula over the image header's four table sizes extract recorded: their sum rounded up to 8.
        const std::vector<u8> target = read_file(config.supported_target);
        const std::string_view json(reinterpret_cast<const char*>(target.data()), target.size());
        auto number = [&](std::string_view key) {
            size_t at = json.find("\"" + std::string(key) + "\"");
            at = at == std::string_view::npos ? at : json.find(':', at);
            u64 value = 0;
            for (++at; at < json.size() && json[at] == ' '; ++at) {}
            for (; at < json.size() && json[at] >= '0' && json[at] <= '9'; ++at) value = value * 10 + static_cast<u64>(json[at] - '0');
            return value;
        };
        const u64 expected = (number("directory_hash_table_size") + number("directory_meta_table_size") + number("file_hash_table_size") + number("file_meta_table_size") + 7) & ~u64{7};
        native(c, "_ZN2nn2fs22QueryMountRomCacheSizeEPm", {heap + kOut});
        check("fs: QueryMountRomCacheSize is the SDK's sum of the image header's four table sizes, rounded up to 8", expected > 0 && *reinterpret_cast<u64*>(heap + kOut) == expected,
              std::format("{} against {}", *reinterpret_cast<u64*>(heap + kOut), expected));
    }
    check("fs: MountRom twice is ResultMountNameAlreadyExists (0x7802)", native(c, "_ZN2nn2fs8MountRomEPKcPvm", {put(0x400, "contents"), 0, 0}) == 0x7802);
    {
        // The root listing follows the image's own sibling lists (extract recorded each entry's place in romfs_index.tsv: kind and order).
        const std::vector<u8> index = read_file(config.romfs_index);
        const std::string_view text(reinterpret_cast<const char*>(index.data()), index.size());
        std::vector<std::pair<u64, std::string>> root;
        for (size_t start = text.find('\n') + 1; start < text.size();) {
            size_t end = text.find('\n', start);
            if (end == std::string_view::npos) end = text.size();
            const std::string_view line = text.substr(start, end - start);
            start = end + 1;
            const size_t tab = line.find('\t');
            if (tab == std::string_view::npos || line.substr(0, tab).find('/') != std::string_view::npos) continue;
            const size_t last_tab = line.rfind('\t');
            root.emplace_back(std::strtoull(std::string(line.substr(last_tab + 1)).c_str(), nullptr, 10), std::string(line.substr(0, tab)));
        }
        std::sort(root.begin(), root.end());
        const u64 handle = heap + kOut + 16, count = heap + kOut + 24, entries = heap + kBig;
        native(c, "_ZN2nn2fs13OpenDirectoryEPNS0_15DirectoryHandleEPKci", {handle, put(0x500, "contents:/"), 3});
        native(c, "_ZN2nn2fs13ReadDirectoryEPlPNS0_14DirectoryEntryENS0_15DirectoryHandleEl", {count, entries, *reinterpret_cast<u64*>(handle), 64});
        bool same = !root.empty() && *reinterpret_cast<s64*>(count) == static_cast<s64>(root.size());
        for (size_t i = 0; same && i < root.size(); ++i) same = text_at(entries + i * 0x310, 64) == root[i].second;
        check("fs: the root of the RomFS lists its entries in the image's own order (child directories, then files)", same, std::format("{} entries read, {} in the index", *reinterpret_cast<s64*>(count), root.size()));
        native(c, "_ZN2nn2fs14CloseDirectoryENS0_15DirectoryHandleE", {*reinterpret_cast<u64*>(handle)});
    }
    const u64 type = heap + kOut;
    check("fs: a RomFS directory is a directory", native(c, "_ZN2nn2fs12GetEntryTypeEPNS0_18DirectoryEntryTypeEPKc", {type, put(0x500, "contents:/ui/icon")}) == 0 && *reinterpret_cast<s32*>(type) == 0);
    check("fs: a RomFS file is a file", native(c, "_ZN2nn2fs12GetEntryTypeEPNS0_18DirectoryEntryTypeEPKc", {type, put(0x500, "contents:/ui/icon/icon.bntx.zst")}) == 0 && *reinterpret_cast<s32*>(type) == 1);
    check("fs: a missing path is ResultPathNotFound (0x202)", native(c, "_ZN2nn2fs12GetEntryTypeEPNS0_18DirectoryEntryTypeEPKc", {type, put(0x500, "contents:/ui/icon/nothing.bin")}) == 0x202);
    check("fs: ../ climbs inside the mount", native(c, "_ZN2nn2fs12GetEntryTypeEPNS0_18DirectoryEntryTypeEPKc", {type, put(0x500, "contents:/ui/cmn/../icon/./icon.bntx.zst")}) == 0);
    {
        const u64 handle = heap + kOut + 16, count = heap + kOut + 24, entries = heap + kBig;
        check("fs: OpenDirectory lists files", native(c, "_ZN2nn2fs13OpenDirectoryEPNS0_15DirectoryHandleEPKci", {handle, put(0x500, "contents:/ui/icon"), 2}) == 0);
        native(c, "_ZN2nn2fs22GetDirectoryEntryCountEPlNS0_15DirectoryHandleE", {count, *reinterpret_cast<u64*>(handle)});
        const s64 total = *reinterpret_cast<s64*>(count);
        native(c, "_ZN2nn2fs13ReadDirectoryEPlPNS0_14DirectoryEntryENS0_15DirectoryHandleEl", {count, entries, *reinterpret_cast<u64*>(handle), 16});
        check("fs: ui/icon holds icon.bntx.zst, icon_3d.bntx.zst and monosiri.bntx.zst in name order", total == 3 && *reinterpret_cast<s64*>(count) == 3 && text_at(entries, 64) == "icon.bntx.zst" &&
              text_at(entries + 0x310, 64) == "icon_3d.bntx.zst" && text_at(entries + 2 * 0x310, 64) == "monosiri.bntx.zst" && *reinterpret_cast<s8*>(entries + 0x304) == 1 &&
              *reinterpret_cast<s64*>(entries + 0x308) > 0, std::format("{} entries", total));
        native(c, "_ZN2nn2fs14CloseDirectoryENS0_15DirectoryHandleE", {*reinterpret_cast<u64*>(handle)});
    }
    {
        const u64 handle = heap + kOut + 16, size = heap + kOut + 24, read = heap + kOut + 32, data = heap + kBig;
        check("fs: OpenFile on a RomFS file", native(c, "_ZN2nn2fs8OpenFileEPNS0_10FileHandleEPKci", {handle, put(0x500, "contents:/ui/icon/icon.bntx.zst"), 1}) == 0);
        native(c, "_ZN2nn2fs11GetFileSizeEPlNS0_10FileHandleE", {size, *reinterpret_cast<u64*>(handle)});
        std::vector<u8> host;
        try {
            host = read_file(config.romfs_root / "ui/icon/icon.bntx.zst");
        } catch (const Failure&) {
        }
        check_asset_decode(c, host);
        check("fs: the size is the file's", *reinterpret_cast<s64*>(size) == static_cast<s64>(host.size()), std::format("{}", *reinterpret_cast<s64*>(size)));
        check("fs: ReadFile returns the file's bytes", native(c, "_ZN2nn2fs8ReadFileEPmNS0_10FileHandleElPvm", {read, *reinterpret_cast<u64*>(handle), 16, data, 64}) == 0 && *reinterpret_cast<u64*>(read) == 64 &&
              host.size() >= 80 && std::memcmp(reinterpret_cast<void*>(data), host.data() + 16, 64) == 0);
        check("fs: the short read at the end gets what is there", native(c, "_ZN2nn2fs8ReadFileEPmNS0_10FileHandleElPvm", {read, *reinterpret_cast<u64*>(handle), host.size() - 10, data, 64}) == 0 && *reinterpret_cast<u64*>(read) == 10);
        check("fs: the exact ReadFile past the end is ResultOutOfRange (0x177a02)", native(c, "_ZN2nn2fs8ReadFileENS0_10FileHandleElPvm", {*reinterpret_cast<u64*>(handle), host.size() - 10, data, 64}) == 0x177A02);
        check("fs: a read that starts at the end gets nothing, one that starts after it is ResultOutOfRange",
              native(c, "_ZN2nn2fs8ReadFileEPmNS0_10FileHandleElPvm", {read, *reinterpret_cast<u64*>(handle), host.size(), data, 64}) == 0 && *reinterpret_cast<u64*>(read) == 0 &&
                  native(c, "_ZN2nn2fs8ReadFileEPmNS0_10FileHandleElPvm", {read, *reinterpret_cast<u64*>(handle), host.size() + 1, data, 64}) == 0x177A02);
        check("fs: opening a RomFS file for writing is ResultInvalidOpenMode (0x2f7002), creating one is refused by the RomFS (0x31b802)",
              native(c, "_ZN2nn2fs8OpenFileEPNS0_10FileHandleEPKci", {handle + 8, put(0x500, "contents:/ui/icon/icon.bntx.zst"), 2}) == 0x2F7002 && native(c, "_ZN2nn2fs10CreateFileEPKcl", {put(0x500, "contents:/new.bin"), 0}) == 0x31B802);
        check("fs: a path without a mount name, without its slash and above the root have the SDK's own results (0x2f6202, 0x2eea02, 0x2eec02)",
              native(c, "_ZN2nn2fs12GetEntryTypeEPNS0_18DirectoryEntryTypeEPKc", {size, put(0x500, "ui")}) == 0x2F6202 && native(c, "_ZN2nn2fs12GetEntryTypeEPNS0_18DirectoryEntryTypeEPKc", {size, put(0x500, "contents:ui")}) == 0x2EEA02 &&
                  native(c, "_ZN2nn2fs12GetEntryTypeEPNS0_18DirectoryEntryTypeEPKc", {size, put(0x500, "contents:/ui/../../ui")}) == 0x2EEC02);
        native(c, "_ZN2nn2fs9CloseFileENS0_10FileHandleE", {*reinterpret_cast<u64*>(handle)});
    }

    // fs: a mount the SDK serves itself (a RAM disk, say) goes to the translated original. The generator must have kept it, at the
    // function's address with the alias bit set, apart from the native function.
    {
        const u64 original = original_address("_ZN2nn2fs12GetEntryTypeEPNS0_18DirectoryEntryTypeEPKc");
        const GuestFn native_fn = find_native_binding("_ZN2nn2fs12GetEntryTypeEPNS0_18DirectoryEntryTypeEPKc")->fn;
        check("fs: the translated original of GetEntryType is in the dispatch tables", original != 0 && dispatch_find(original) && dispatch_find(original) != native_fn && dispatch_find(original & ~kOriginalAlias) == native_fn);
        // (Calling it here would fault inside nn::os::SdkMutexType::Lock: a test thread has no nn::os thread object. The call got that
        // far, through nn::fs::detail::FindFileSystem and MountTable::Find, which shows the hand-over works; the game's own threads run it.)
    }

    // fs: save data, atomic commit and limits.
    {
        const u64 uid = heap + kOut + 256;
        std::memcpy(reinterpret_cast<void*>(uid), config.user_id, 16);
        check("fs: MountSaveData for the user", native(c, "_ZN2nn2fs13MountSaveDataEPKcRKNS_7account3UidE", {put(0x600, "save"), uid}) == 0);
        const u64 handle = heap + kOut + 16, type_out = heap + kOut, free_out = heap + kOut + 24, size_out = heap + kOut + 32, option = heap + kOut + 40;
        *reinterpret_cast<s32*>(option) = 0;
        check("fs: a new save has no files (ResultPathNotFound)", native(c, "_ZN2nn2fs12GetEntryTypeEPNS0_18DirectoryEntryTypeEPKc", {type_out, put(0x500, "save:/a.bin")}) == 0x202);
        check("fs: GetFreeSpaceSize starts at the save's size", native(c, "_ZN2nn2fs16GetFreeSpaceSizeEPlPKc", {free_out, put(0x600, "save")}) == 0 && *reinterpret_cast<s64*>(free_out) == static_cast<s64>(config.control.user_save_size));
        check("fs: CreateFile with size 0", native(c, "_ZN2nn2fs10CreateFileEPKcl", {put(0x500, "save:/a.bin"), 0}) == 0);
        check("fs: CreateFile again is ResultPathAlreadyExists (0x402)", native(c, "_ZN2nn2fs10CreateFileEPKcl", {put(0x500, "save:/a.bin"), 0}) == 0x402);
        check("fs: CreateDirectory", native(c, "_ZN2nn2fs15CreateDirectoryEPKc", {put(0x500, "save:/dir")}) == 0 && native(c, "_ZN2nn2fs15CreateDirectoryEPKc", {put(0x500, "save:/dir")}) == 0x402);
        check("fs: OpenFile read-write append", native(c, "_ZN2nn2fs8OpenFileEPNS0_10FileHandleEPKci", {handle, put(0x500, "save:/a.bin"), 7}) == 0);
        const u64 data = heap + kBig;
        std::memcpy(reinterpret_cast<void*>(data), "hello save", 10);
        check("fs: WriteFile extends the file", native(c, "_ZN2nn2fs9WriteFileENS0_10FileHandleElPKvmRKNS0_11WriteOptionE", {*reinterpret_cast<u64*>(handle), 0, data, 10, option}) == 0);
        native(c, "_ZN2nn2fs11GetFileSizeEPlNS0_10FileHandleE", {size_out, *reinterpret_cast<u64*>(handle)});
        check("fs: the file is 10 bytes", *reinterpret_cast<s64*>(size_out) == 10);
        native(c, "_ZN2nn2fs9FlushFileENS0_10FileHandleE", {*reinterpret_cast<u64*>(handle)});
        native(c, "_ZN2nn2fs9CloseFileENS0_10FileHandleE", {*reinterpret_cast<u64*>(handle)});
        const fs::path committed = config.save_dir / "a.bin";
        check("fs: nothing is committed before Commit", !fs::exists(committed));
        check("fs: Commit", native(c, "_ZN2nn2fs6CommitEPKc", {put(0x600, "save")}) == 0);
        std::vector<u8> on_disk;
        try {
            on_disk = read_file(committed);
        } catch (const Failure&) {
        }
        check("fs: the committed tree holds the file", on_disk.size() == 10 && std::memcmp(on_disk.data(), "hello save", 10) == 0);
        check("fs: GetFreeSpaceSize shrank by a block", native(c, "_ZN2nn2fs16GetFreeSpaceSizeEPlPKc", {free_out, put(0x600, "save")}) == 0 && *reinterpret_cast<s64*>(free_out) == static_cast<s64>(config.control.user_save_size) - 16384);
        check("fs: a file bigger than the save is ResultUsableSpaceNotEnough", native(c, "_ZN2nn2fs10CreateFileEPKcl", {put(0x500, "save:/big.bin"), 5ll << 20}) == 0x4402);
        check("fs: a write without Write mode is ResultWriteNotPermitted (0x307602)", native(c, "_ZN2nn2fs8OpenFileEPNS0_10FileHandleEPKci", {handle, put(0x500, "save:/a.bin"), 1}) == 0 &&
              native(c, "_ZN2nn2fs9WriteFileENS0_10FileHandleElPKvmRKNS0_11WriteOptionE", {*reinterpret_cast<u64*>(handle), 0, data, 1, option}) == 0x307602);
        native(c, "_ZN2nn2fs9CloseFileENS0_10FileHandleE", {*reinterpret_cast<u64*>(handle)});
        {
            // 128 KiB of the heap that nothing has touched: its pages have no memory yet, and the write must still store their zeros
            constexpr u64 kUntouched = 0x30'0000, kZeros = 0x2'0000;
            const u64 path = put(0x500, "save:/zeros.bin");
            const bool opened = native(c, "_ZN2nn2fs10CreateFileEPKcl", {path, 0}) == 0 && native(c, "_ZN2nn2fs8OpenFileEPNS0_10FileHandleEPKci", {handle, path, 7}) == 0;
            const u64 committed_before = arena_demand_committed();
            const u64 wrote = native(c, "_ZN2nn2fs9WriteFileENS0_10FileHandleElPKvmRKNS0_11WriteOptionE", {*reinterpret_cast<u64*>(handle), 0, heap + kUntouched, kZeros, option});
            const bool untouched = arena_demand_committed() == committed_before + kZeros;
            native(c, "_ZN2nn2fs16GetFreeSpaceSizeEPlPKc", {free_out, put(0x600, "save")});
            check("fs: the free space counts what an open file has grown by", *reinterpret_cast<s64*>(free_out) == static_cast<s64>(config.control.user_save_size - 16384 - kZeros), std::format("{}", *reinterpret_cast<s64*>(free_out)));
            std::memset(reinterpret_cast<void*>(data), 0xEE, 64);
            const u64 read_back = native(c, "_ZN2nn2fs8ReadFileENS0_10FileHandleElPvm", {*reinterpret_cast<u64*>(handle), kZeros - 64, data, 64});
            bool zeros = true;
            for (u64 i = 0; i < 64; ++i) zeros = zeros && reinterpret_cast<const u8*>(data)[i] == 0;
            check("fs: WriteFile stores guest memory that was never touched, as zeros", opened && untouched && wrote == 0 && read_back == 0 && zeros, std::format("write 0x{:x}, read 0x{:x}", wrote, read_back));
            native(c, "_ZN2nn2fs9CloseFileENS0_10FileHandleE", {*reinterpret_cast<u64*>(handle)});
            native(c, "_ZN2nn2fs10DeleteFileEPKc", {put(0x500, "save:/zeros.bin")});
        }
        check("fs: DeleteFile", native(c, "_ZN2nn2fs10DeleteFileEPKc", {put(0x500, "save:/a.bin")}) == 0 && native(c, "_ZN2nn2fs10DeleteFileEPKc", {put(0x500, "save:/a.bin")}) == 0x202);
        check("fs: the delete is not committed yet", fs::exists(committed));
        native(c, "_ZN2nn2fs7UnmountEPKc", {put(0x600, "save")});
    }
}

void selftest_main(Context& c) {
    g_main_handle = static_cast<u32>(c.x[1]);
    if (g_test == "sync") {
        test_sync(c);
        process_exit_state().code.store(g_failures.load() == 0 ? 0 : 1);
        svc(c, 0x07);
    } else if (g_test == "platform") {
        test_platform(c);
        process_exit_state().code.store(g_failures.load() == 0 ? 0 : 1);
        svc(c, 0x07);
    } else if (g_test == "audio") {
        check("SetHeapSize", svc(c, 0x01, 0, 0x200'0000) == 0);
        const u64 heap = c.x[1];
        try {
            audio_selftest(c, g_main_handle, heap, 0x200'0000, [](const std::string& name, bool ok, const std::string& detail) { check(name, ok, detail); });
        } catch (const std::exception& error) {
            check("the audio self-test ran to its end", false, error.what());
        }
        process_exit_state().code.store(g_failures.load() == 0 ? 0 : 1);
        svc(c, 0x07);
    } else if (g_test == "graphics") {
        check("SetHeapSize", svc(c, 0x01, 0, 0x100'0000) == 0);
        nvn_selftest(c, c.x[1], 0x100'0000, [](const std::string& name, bool ok, const std::string& detail) { check(name, ok, detail); });
    } else if (g_test == "vulkan") {
        check("SetHeapSize", svc(c, 0x01, 0, 0x100'0000) == 0);
        const u64 heap = c.x[1];
        try {
            vk_selftest(c, heap, 0x100'0000, [](const std::string& name, bool ok, const std::string& detail) { check(name, ok, detail); });
        } catch (const std::exception& error) {
            check("the Vulkan self-test ran to its end", false, error.what());
        }
        process_exit_state().code.store(g_failures.load() == 0 ? 0 : 1);
        svc(c, 0x07);
    } else if (g_test == "hang") {
        test_hang(c);
    } else if (g_test == "threads") {
        test_threads(c);
    } else if (g_test == "memory") {
        test_memory(c);
    } else if (g_test == "cpu") {
        test_cpu(c);
    }
    check("the run should have ended before the test did", false);
    svc(c, 0x07);
}

}  // namespace

bool selftest_known(const std::string& name) { return name == "graphics" || name == "vulkan" || name == "sync" || name == "platform" || name == "audio" || name == "hang" || name == "threads" || name == "memory" || name == "cpu"; }

std::string selftest_expected_end(const std::string& name) {
    if (name == "sync" || name == "platform" || name == "audio" || name == "vulkan") return "process_exit";
    if (name == "graphics") return "frames_done";
    if (name == "hang") return "hang";
    if (name == "threads") return "thread_limit";
    if (name == "memory") return "memory_limit";
    return "cpu_limit";
}

u64 selftest_install(const std::string& name) {
    g_test = name;
    runtime_entry_set(kEntryMain, selftest_main, "selftest: main");
    runtime_entry_set(kEntryMutexWorker, mutex_worker, "selftest: mutex worker");
    runtime_entry_set(kEntryProducer, producer, "selftest: producer");
    runtime_entry_set(kEntryConsumer, consumer, "selftest: consumer");
    runtime_entry_set(kEntryWaiter, arbiter_waiter, "selftest: arbiter waiter");
    runtime_entry_set(kEntrySleeper, sleeper, "selftest: sleeper");
    runtime_entry_set(kEntrySpinner, spinner, "selftest: spinner");
    runtime_entry_set(kEntryPriority, priority_waiter, "selftest: priority waiter");
    runtime_entry_set(kEntryPoster, message_poster, "selftest: message poster");
    return runtime_entry_address(kEntryMain);
}

int selftest_failures() { return g_failures.load(); }

void selftest_report(JsonWriter& json) {
    std::lock_guard lock(g_results_lock);
    json.key("selftest").begin_object().field("name", g_test).field("expected_end", selftest_expected_end(g_test));
    json.key("checks").begin_array();
    for (const auto& [name, outcome] : g_results) json.begin_object().field("check", name).field("result", outcome).end_object();
    json.end_array().field("failed_checks", g_failures.load()).end_object();
}

}  // namespace ttyd
