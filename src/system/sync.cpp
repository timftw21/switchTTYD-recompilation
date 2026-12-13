// Synchronisation supervisor calls (DESIGN.txt section 3): the address arbiter, the process-wide key and the kernel
// events that the SDK's nn::os mutexes, condition variables, semaphores and events are built from, plus
// WaitSynchronization. The semantics follow Horizon's kernel (Atmosphere's Mesosphere is the written reference):
//
//   A user mutex is one 32-bit word: the owner's thread handle, with bit 30 set while someone waits for it. The kernel
//   hands a contended lock to the waiting thread of highest priority (oldest first among equals) by writing that thread's
//   tag into the word itself, so the woken thread owns the lock when it returns.
//
// The wait list records arrival order. Handoff selects by current effective priority and then by arrival.
// The list holds at most one entry per guest thread, so it needs no allocation.

#include <array>
#include <chrono>
#include <utility>

#include "common/time_scale.h"
#include "cpu/stop.h"
#include "cpu/guest.h"
#include "diagnostics/perf.h"
#include "system/kernel.h"

namespace ttyd {

namespace {

std::array<KThread*, kMaxGuestThreads + 1> g_waiting;
u32 g_waiting_count = 0;
u64 g_sequence = 0;

void wait_list_add(KThread& t) {
    t.wait_sequence = ++g_sequence;
    g_waiting[g_waiting_count++] = &t;
}

// Rebuild inheritance from base priorities. At most one edge per waiting thread.
void update_priorities(KThread& changed) {
    changed.priority = changed.base_priority;
    for (u32 i = 0; i < g_waiting_count; ++i) {
        KThread& t = *g_waiting[i];
        t.priority = t.base_priority;
        if (t.lock_owner) t.lock_owner->priority = t.lock_owner->base_priority;
    }
    for (u32 pass = 0; pass < g_waiting_count; ++pass) {
        bool updated = false;
        for (u32 i = 0; i < g_waiting_count; ++i) {
            KThread& t = *g_waiting[i];
            if (t.lock_owner && t.lock_owner->priority.load() > t.priority.load()) {
                t.lock_owner->priority = t.priority.load();
                updated = true;
            }
        }
        if (!updated) break;
    }
}

void wait_list_remove(KThread& t) {
    for (u32 i = 0; i < g_waiting_count; ++i)
        if (g_waiting[i] == &t) {
            for (u32 j = i + 1; j < g_waiting_count; ++j) g_waiting[j - 1] = g_waiting[j];
            --g_waiting_count;
            if (auto owner = std::move(t.lock_owner)) update_priorities(*owner);
            return;
        }
}

// The first waiter (in priority order) of `kind` on `key`; `after` counts the waiters of that kind and key behind it.
KThread* first_waiter(WaitKind kind, u64 key, u32* after = nullptr) {
    KThread* first = nullptr;
    u32 more = 0;
    for (u32 i = 0; i < g_waiting_count; ++i) {
        KThread* t = g_waiting[i];
        if (t->wait_kind != kind) continue;
        if ((kind == WaitKind::ConditionVariable ? t->wait_key : t->wait_address) != key) continue;
        if (first) ++more;
        if (!first || t->priority.load() < first->priority.load() || (t->priority.load() == first->priority.load() && t->wait_sequence < first->wait_sequence)) first = t;
    }
    if (after) *after = more;
    return first;
}

template<class T>
bool compare32(u64 address, T& expected, T desired) {
    const T previous = expected;
    expected = atomic_cas(address, previous, desired, __ATOMIC_ACQ_REL);
    return expected == previous;
}

u32 load32(u64 address) { return __atomic_load_n(reinterpret_cast<u32*>(address), __ATOMIC_ACQUIRE); }
void store32(u64 address, u32 value) { st_rel(address, value); }

// Hands the lock at `address` to its first waiter: the value the word takes, and the wake-up.
void hand_over_lock(u64 address) {
    u32 more = 0;
    KThread* next = first_waiter(WaitKind::Lock, address, &more);
    u32 value = 0;
    if (next) {
        value = next->wait_tag;
        if (more > 0) value |= kHandleWaitMask;
    }
    store32(address, value);
    if (next) {
        auto previous_owner = next->lock_owner;
        thread_wake(*next, result::kSuccess);
        for (u32 i = 0; i < g_waiting_count; ++i) {
            KThread& waiter = *g_waiting[i];
            if (waiter.wait_kind == WaitKind::Lock && waiter.wait_address == address) waiter.lock_owner = next->shared_from_this();
        }
        if (previous_owner) update_priorities(*previous_owner);
    }
}

bool wait_would_block(s64 timeout) { return timeout != 0; }

// Condition variables and arbiters arm the calling thread's wait with these.
void begin_wait(KThread& t, WaitKind kind, u64 address, u64 key, u32 tag) {
    t.wait_kind = kind;
    t.wait_address = address;
    t.wait_key = key;
    t.wait_tag = tag;
    t.wait_result = result::kTimedOut;
    wait_list_add(t);
}

u32 arbitrate_lock(u32 owner_handle, u64 address, u32 tag) {
    if (address & 3) return result::kInvalidAddress;
    KThread* self = current_thread();
    std::unique_lock lock(kernel_lock());
    // The lock may have been released since the caller looked: then there is nothing to wait for.
    if (load32(address) != (owner_handle | kHandleWaitMask)) return result::kSuccess;
    self->lock_owner = handle_get_thread(owner_handle);
    if (!self->lock_owner) return result::kInvalidHandle;
    begin_wait(*self, WaitKind::Lock, address, 0, tag);
    update_priorities(*self);
    return thread_block(lock, *self, -1);
}

u32 arbitrate_unlock(u64 address) {
    if (address & 3) return result::kInvalidAddress;
    std::lock_guard lock(kernel_lock());
    hand_over_lock(address);
    ++g_progress;
    return result::kSuccess;
}

u32 wait_process_wide_key(u64 address, u64 key, u32 tag, s64 timeout) {
    if (address & 3) return result::kInvalidAddress;
    KThread* self = current_thread();
    std::unique_lock lock(kernel_lock());
    // The condition variable's word says "someone may wait": the SDK's Signal and Broadcast skip the supervisor call while it
    // is 0 (nn::os InternalConditionVariableImplByHorizon), so the kernel sets it before the caller can be signalled.
    store32(key, 1);
    hand_over_lock(address);  // the call releases the mutex and waits, atomically
    if (!wait_would_block(timeout)) return result::kTimedOut;
    begin_wait(*self, WaitKind::ConditionVariable, address, key, tag);
    return thread_block(lock, *self, timeout);
}

u32 signal_process_wide_key(u64 key, s32 count) {
    std::lock_guard lock(kernel_lock());
    s32 woken = 0;
    while (count <= 0 || woken < count) {
        KThread* t = first_waiter(WaitKind::ConditionVariable, key);
        if (!t) break;
        // The woken thread must own the mutex again: take it if it is free, else queue behind its owner. One atomic update,
        // like the kernel's: the owner may release the lock in user space (a compare-exchange to 0) at the same moment.
        const u64 address = t->wait_address;
        u32 previous = load32(address);
        while (!compare32(address, previous, previous == 0 ? t->wait_tag : previous | kHandleWaitMask)) {}
        if (previous == 0) {
            thread_wake(*t, result::kSuccess);
        } else {
            wait_list_remove(*t);
            t->lock_owner = handle_get_thread(previous & ~kHandleWaitMask);
            if (!t->lock_owner) {
                thread_wake(*t, result::kInvalidState);  // the lock names a thread that does not exist
            } else {
                t->wait_kind = WaitKind::Lock;
                wait_list_add(*t);
                update_priorities(*t);
            }
        }
        ++woken;
    }
    // No waiter left on the key: clear its word, so the SDK skips the supervisor call until someone waits again.
    if (!first_waiter(WaitKind::ConditionVariable, key)) store32(key, 0);
    ++g_progress;
    return result::kSuccess;
}

// ---- the address arbiter --------------------------------------------------------------------------------------------

enum class ArbitrationType : u32 { WaitIfLessThan = 0, DecrementAndWaitIfLessThan = 1, WaitIfEqual = 2 };
enum class SignalType : u32 { Signal = 0, SignalAndIncrementIfEqual = 1, SignalAndModifyByWaitingCountIfEqual = 2 };

u32 wait_for_address(u64 address, u32 type, s32 value, s64 timeout) {
    if (address & 3) return result::kInvalidAddress;
    if (type > 2) return result::kInvalidEnumValue;
    KThread* self = current_thread();
    std::unique_lock lock(kernel_lock());
    auto* word = reinterpret_cast<s32*>(address);
    s32 user_value = __atomic_load_n(word, __ATOMIC_ACQUIRE);
    if (type == static_cast<u32>(ArbitrationType::DecrementAndWaitIfLessThan)) {
        // Atomically: if the word is below the value, decrement it; the value read decides whether to wait.
        while (user_value < value && !compare32(address, user_value, static_cast<s32>(user_value - 1u))) {}
    }
    const bool wait = type == static_cast<u32>(ArbitrationType::WaitIfEqual) ? user_value == value : user_value < value;
    if (!wait) return result::kInvalidState;
    if (!wait_would_block(timeout)) return result::kTimedOut;
    begin_wait(*self, WaitKind::Address, address, 0, 0);
    return thread_block(lock, *self, timeout);
}

u32 wake_address_waiters(u64 address, s32 count) {
    s32 woken = 0;
    while (count <= 0 || woken < count) {
        KThread* t = first_waiter(WaitKind::Address, address);
        if (!t) break;
        thread_wake(*t, result::kSuccess);
        ++woken;
    }
    return woken;
}

u32 signal_to_address(u64 address, u32 type, s32 value, s32 count) {
    if (address & 3) return result::kInvalidAddress;
    if (type > 2) return result::kInvalidEnumValue;
    std::lock_guard lock(kernel_lock());
    const u32 bits = static_cast<u32>(value);  // word arithmetic wraps at 32 bits
    if (type == static_cast<u32>(SignalType::SignalAndIncrementIfEqual)) {
        u32 expected = bits;
        if (!compare32(address, expected, bits + 1)) return result::kInvalidState;
    } else if (type == static_cast<u32>(SignalType::SignalAndModifyByWaitingCountIfEqual)) {
        u32 more = 0;
        const bool any = first_waiter(WaitKind::Address, address, &more) != nullptr;
        // A nonpositive count wakes everyone. A positive count covers the first waiter and up to count - 1 more.
        const bool wakes_all = count <= 0 || more < static_cast<u32>(count);
        const u32 new_value = !any ? bits + 1 : wakes_all ? bits - 1 : bits;
        u32 expected = bits;
        if (new_value == bits) {
            if (load32(address) != bits) return result::kInvalidState;
        } else if (!compare32(address, expected, new_value)) {
            return result::kInvalidState;
        }
    }
    wake_address_waiters(address, count);
    ++g_progress;
    return result::kSuccess;
}

// ---- events and WaitSynchronization -----------------------------------------------------------------------------------

// The event a SignalEvent or ClearEvent handle names: the writable half of a pair, or (kept for events the runtime makes itself, which
// have a single handle) the event.
std::shared_ptr<KEvent> signalled_event(u32 handle) {
    const auto object = handle_get(handle);
    if (!object) return nullptr;
    if (object->type == KObject::Type::WritableEvent) return static_cast<KWritableEvent&>(*object).parent;
    if (object->type == KObject::Type::Event) return std::static_pointer_cast<KEvent>(object);
    return nullptr;
}

u32 signal_event(u32 handle) {
    const auto event = handle_get(handle);
    if (!event || event->type != KObject::Type::WritableEvent) return result::kInvalidHandle;
    event_signal(*static_cast<KWritableEvent&>(*event).parent);
    return result::kSuccess;
}

u32 clear_event(u32 handle) {
    const auto event = signalled_event(handle);
    if (!event) return result::kInvalidHandle;
    event_clear(*event);
    return result::kSuccess;
}

// svcCreateEvent (0x45, beyond the NPDM's list: the in-process audio server's events, kernel.h) -> result, writable handle, readable
// handle (Mesosphere: w0, w1, w2). One event; the writable handle signals and clears it, the readable one is waited on and reset.
u32 create_event(u32& writable, u32& readable) {
    const auto event = std::make_shared<KEvent>();
    const u32 read_handle = handle_create(event);
    if (read_handle == 0) return result::kOutOfHandles;
    const u32 write_handle = handle_create(std::make_shared<KWritableEvent>(event));
    if (write_handle == 0) {
        handle_close(read_handle);
        return result::kOutOfHandles;
    }
    writable = write_handle;
    readable = read_handle;
    return result::kSuccess;
}

u32 reset_signal(u32 handle) {
    const auto object = handle_get(handle);
    if (!object || object->type != KObject::Type::Event) return result::kInvalidHandle;
    std::lock_guard lock(kernel_lock());
    KEvent& event = static_cast<KEvent&>(*object);
    if (!event.signaled_flag) return result::kInvalidState;
    event.signaled_flag = false;
    return result::kSuccess;
}

u32 wait_synchronization(u64 handles_address, s32 count, s64 timeout, s32& index_out) {
    if (count < 0 || count > 0x40) return result::kOutOfRange;
    std::array<std::shared_ptr<KObject>, 0x40> objects;  // keeps every object alive for the duration of the wait
    for (s32 i = 0; i < count; ++i) {
        const u32 handle = reinterpret_cast<const u32*>(handles_address)[i];
        if (handle == kPseudoCurrentThread || handle == kPseudoCurrentProcess) return result::kInvalidHandle;
        objects[static_cast<size_t>(i)] = handle_get(handle);
        const auto* o = objects[static_cast<size_t>(i)].get();
        if (!o || (o->type != KObject::Type::Event && o->type != KObject::Type::Thread && o->type != KObject::Type::Process)) return result::kInvalidHandle;  // the writable half cannot be waited on
    }
    KThread* self = current_thread();
    std::unique_lock lock(kernel_lock());
    for (;;) {
        for (s32 i = 0; i < count; ++i)
            if (objects[static_cast<size_t>(i)]->signaled()) {
                index_out = i;
                return result::kSuccess;
            }
        if (!wait_would_block(timeout)) return result::kTimedOut;
        if (self->cancel_pending) {
            self->cancel_pending = false;
            return result::kCancelled;
        }
        self->sync_count = count;
        for (s32 i = 0; i < count; ++i) self->sync_objects[i] = objects[static_cast<size_t>(i)].get();
        self->sync_index = -1;
        begin_wait(*self, WaitKind::Synchronization, 0, 0, 0);
        const u32 r = thread_block(lock, *self, timeout);
        self->sync_count = 0;
        if (r == result::kSuccess && self->sync_index >= 0) {
            index_out = self->sync_index;
            return r;
        }
        return r;  // TimedOut, or Cancelled
    }
}

u32 cancel_synchronization(u32 handle) {
    const auto thread = handle_get_thread(handle);
    if (!thread) return result::kInvalidHandle;
    std::lock_guard lock(kernel_lock());
    if (thread->wait_kind == WaitKind::Synchronization && thread->state.load() == ThreadState::Blocked && !thread->wake.load()) thread_wake(*thread, result::kCancelled);
    else thread->cancel_pending = true;  // the thread's next WaitSynchronization returns at once
    return result::kSuccess;
}

}  // namespace

void sync_set_priority(KThread& t, s32 priority) {
    std::lock_guard lock(kernel_lock());
    t.base_priority = priority;
    update_priorities(t);
}

u32 thread_block(std::unique_lock<std::mutex>& lock, KThread& t, s64 timeout_ns) {
    PerfScope zone(PerfZone::KernelBlocked);
    t.wake.store(0, std::memory_order_relaxed);
    t.state.store(ThreadState::Blocked, std::memory_order_release);
    lock.unlock();
    // the guest's timeout, in the real time it takes on the host (run --time-scale: the guest's clock runs faster than the host's)
    const auto start = std::chrono::steady_clock::now();
    const s64 duration = timeout_ns < 0 ? -1 : static_cast<s64>(guest_to_real_ns(static_cast<u64>(timeout_ns)));
    while (t.wake.load(std::memory_order_acquire) == 0) {
        if (timeout_ns < 0) {
            host_park(t.wake, 0, -1);
            continue;
        }
        const s64 left = duration - std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start).count();
        if (left <= 0) break;
        host_park(t.wake, 0, left);
    }
    lock.lock();
    if (t.wake.load(std::memory_order_acquire) == 0) {  // nobody woke it: the wait timed out
        wait_list_remove(t);
        t.wait_result = result::kTimedOut;
    }
    t.state.store(ThreadState::Running, std::memory_order_release);
    t.wait_kind = WaitKind::None;
    return t.wait_result;
}

void thread_wake(KThread& t, u32 result_code) {
    t.wait_result = result_code;
    wait_list_remove(t);
    t.wake.store(1, std::memory_order_release);
    host_unpark(t.wake);
}

void sync_objects_changed() {
    // Copy first: waking edits the list.
    KThread* waiting[kMaxGuestThreads + 1];
    u32 n = 0;
    for (u32 i = 0; i < g_waiting_count; ++i)
        if (g_waiting[i]->wait_kind == WaitKind::Synchronization) waiting[n++] = g_waiting[i];
    for (u32 k = 0; k < n; ++k) {
        KThread& t = *waiting[k];
        for (s32 i = 0; i < t.sync_count; ++i)
            if (t.sync_objects[i]->signaled()) {
                t.sync_index = i;
                thread_wake(t, result::kSuccess);
                break;
            }
    }
}

void event_signal(KEvent& event) {
    std::lock_guard lock(kernel_lock());
    event.signaled_flag = true;
    sync_objects_changed();
    ++g_progress;
}

void event_clear(KEvent& event) {
    std::lock_guard lock(kernel_lock());
    event.signaled_flag = false;
}

u32 event_wait(KEvent& event, s64 timeout_ns, bool clear) {
    KThread* self = current_thread();
    const auto start = std::chrono::steady_clock::now();
    const auto guest_now = [] (auto time) { return real_to_guest_clock_ns(static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(time.time_since_epoch()).count())); };
    std::unique_lock lock(kernel_lock());
    for (;;) {
        if (event.signaled_flag) {
            if (clear) event.signaled_flag = false;
            return result::kSuccess;
        }
        const u64 elapsed = guest_now(std::chrono::steady_clock::now()) - guest_now(start);
        if (timeout_ns >= 0 && elapsed >= static_cast<u64>(timeout_ns)) return result::kTimedOut;
        self->sync_count = 1;
        self->sync_objects[0] = &event;
        self->sync_index = -1;
        begin_wait(*self, WaitKind::Synchronization, 0, 0, 0);
        const u32 r = thread_block(lock, *self, timeout_ns < 0 ? -1 : timeout_ns - static_cast<s64>(elapsed));
        self->sync_count = 0;
        if (r != result::kSuccess) return r;  // timed out
    }
}

void sync_svc(Context& c, u32 number, u64 site) {
    switch (number) {
        case 0x11: c.x[0] = signal_event(static_cast<u32>(c.x[0])); break;
        case 0x12: c.x[0] = clear_event(static_cast<u32>(c.x[0])); break;
        case 0x45: {
            u32 writable = 0, readable = 0;
            c.x[0] = create_event(writable, readable);
            c.x[1] = c.x[0] == 0 ? writable : 0;
            c.x[2] = c.x[0] == 0 ? readable : 0;
            break;
        }
        case 0x17: c.x[0] = reset_signal(static_cast<u32>(c.x[0])); break;
        case 0x18: {  // WaitSynchronization(_, handles, count, timeout) -> result, index
            s32 index = 0;
            c.x[0] = wait_synchronization(c.x[1], static_cast<s32>(c.x[2]), static_cast<s64>(c.x[3]), index);
            c.x[1] = static_cast<u64>(static_cast<u32>(index));
            break;
        }
        case 0x19: c.x[0] = cancel_synchronization(static_cast<u32>(c.x[0])); break;
        case 0x1A: c.x[0] = arbitrate_lock(static_cast<u32>(c.x[0]), c.x[1], static_cast<u32>(c.x[2])); break;
        case 0x1B: c.x[0] = arbitrate_unlock(c.x[0]); break;
        case 0x1C: c.x[0] = wait_process_wide_key(c.x[0], c.x[1], static_cast<u32>(c.x[2]), static_cast<s64>(c.x[3])); break;
        case 0x1D: c.x[0] = signal_process_wide_key(c.x[0], static_cast<s32>(c.x[1])); break;
        case 0x34: c.x[0] = wait_for_address(c.x[0], static_cast<u32>(c.x[1]), static_cast<s32>(c.x[2]), static_cast<s64>(c.x[3])); break;
        case 0x35: c.x[0] = signal_to_address(c.x[0], static_cast<u32>(c.x[1]), static_cast<s32>(c.x[2]), static_cast<s32>(c.x[3])); break;
        default: guest_stop(c, StopReason::Svc, site, number, "synchronisation supervisor call not implemented");
    }
}

}  // namespace ttyd
