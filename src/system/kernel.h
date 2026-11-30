#pragma once
// The kernel layer (DESIGN.txt section 3): Horizon's non-IPC supervisor calls on host threads and host primitives.
//
// What lives here: threads, the handle table, events, the address arbiter and condition variables (the primitives
// the SDK's nn::os mutexes, condition variables and events are built from), memory (heap, aliasing, queries), time
// and debug output. The SDK's nn::os code stays translated and keeps its own structure layouts; it reaches this layer
// only through svc instructions (guest_svc). IPC supervisor calls are never emulated: they stop the run with
// reason IpcReached, and the nn:: function above them gets a native binding instead.
//
// Files: kernel.cpp (handles, svc dispatch, GetInfo), memory.cpp (address space and memory svcs), threads.cpp, sync.cpp.
// Locking: one kernel lock guards every table and wait list (Horizon's scheduler lock is the same shape). Waiting threads
// park on a word of their own outside the lock. Nothing on these paths allocates or logs after the process is up.

#include <atomic>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "common/bytes.h"
#include "cpu/context.h"
#include "cpu/dispatch.h"
#include "system/host.h"

namespace ttyd {

// Horizon result codes: module in the low 9 bits, description above.
namespace result {
constexpr u32 make(u32 module, u32 description) { return module | (description << 9); }
inline constexpr u32 kSuccess = 0;
inline constexpr u32 kNotImplemented = make(1, 33), kNoSynchronizationObject = make(1, 57), kTerminationRequested = make(1, 59);
inline constexpr u32 kInvalidSize = make(1, 101), kInvalidAddress = make(1, 102), kOutOfResource = make(1, 103), kOutOfMemory = make(1, 104);
inline constexpr u32 kOutOfHandles = make(1, 105), kInvalidCurrentMemory = make(1, 106), kInvalidNewMemoryPermission = make(1, 108);
inline constexpr u32 kInvalidMemoryRegion = make(1, 110), kInvalidPriority = make(1, 112), kInvalidCoreId = make(1, 113);
inline constexpr u32 kInvalidHandle = make(1, 114), kInvalidPointer = make(1, 115), kInvalidCombination = make(1, 116);
inline constexpr u32 kTimedOut = make(1, 117), kCancelled = make(1, 118), kOutOfRange = make(1, 119), kInvalidEnumValue = make(1, 120);
inline constexpr u32 kNotFound = make(1, 121), kBusy = make(1, 122), kInvalidState = make(1, 125), kNotSupported = make(1, 127);
inline constexpr u32 kLimitReached = make(1, 132);
}  // namespace result

inline constexpr u32 kHandleWaitMask = 0x4000'0000;  // set in a user mutex word while threads wait for it
inline constexpr u32 kPseudoCurrentThread = 0xFFFF'8000, kPseudoCurrentProcess = 0xFFFF'8001;
inline constexpr u32 kMaxGuestThreads = 64;           // the run stops with ThreadLimit beyond this
inline constexpr u64 kPrivateMemoryLimit = u64{4} << 30;  // a headless run stops itself beyond this many private bytes

struct KernelConfig {
    u64 main_stack_size = 0x10'0000;  // NPDM main_thread_stack_size
    s32 main_priority = 44;           // NPDM main_thread_priority
    s32 main_core = 0;                // NPDM main_thread_core
    u64 program_id = 0x0100ECD018EBE000ull;
    u64 system_resource_size = 8 << 20;  // NPDM system_resource_size
    u32 handle_table_size = 512;         // NPDM handle_table_size
};

// Kernel objects. Handles hold shared references; a running thread holds its own.
struct KObject {
    enum class Type : u8 { Thread, Event, Process, TransferMemory, WritableEvent } type;
    explicit KObject(Type t) : type(t) {}
    virtual ~KObject() = default;
    // WaitSynchronization: signalled now? (Called under the kernel lock.)
    virtual bool signaled() const = 0;
};

struct KEvent : KObject {
    KEvent() : KObject(Type::Event) {}
    bool signaled_flag = false;
    bool signaled() const override { return signaled_flag; }
};

// The writable half of an event pair (svcCreateEvent): its handle signals and clears the event, the readable half (a KEvent) is what
// is waited on. Mesosphere keeps the two apart, and so does this: the writable handle cannot be waited on.
struct KWritableEvent : KObject {
    explicit KWritableEvent(std::shared_ptr<KEvent> parent_) : KObject(Type::WritableEvent), parent(std::move(parent_)) {}
    bool signaled() const override { return false; }
    std::shared_ptr<KEvent> parent;
};

// A range of the process's memory lent to a service (svcCreateTransferMemory). While the object lives the range is locked: the
// owner retains the requested access. Releasing the last reference restores ordinary heap permissions.
struct KTransferMemory : KObject {
    KTransferMemory(u64 address_, u64 size_, u32 permission_) : KObject(Type::TransferMemory), address(address_), size(size_), permission(permission_) {}
    ~KTransferMemory() override;
    bool signaled() const override { return false; }
    u64 address, size;
    u32 permission;  // owner access while lent: None, Read or ReadWrite
    bool locked = false;  // the range is locked (set once the handle exists); only a locked one is given back
    u64 mapped_at = 0;    // where svcMapTransferMemory put it (0: not mapped); the object stays alive while it is
};

enum class WaitKind : u8 { None, Lock, ConditionVariable, Address, Synchronization, Sleep };
enum class ThreadState : u8 { Created, Running, Blocked, Exited };

struct KThread : KObject, std::enable_shared_from_this<KThread> {
    ~KThread() override;
    KThread() : KObject(Type::Thread) {}
    bool signaled() const override { return state.load(std::memory_order_acquire) == ThreadState::Exited; }

    u64 id = 0;
    Context ctx{};
    HostThread host;
    u64 entry = 0, arg = 0, stack_top = 0, tls = 0;
    s32 base_priority = 0;
    std::atomic<s32> priority{0};
    std::shared_ptr<KThread> lock_owner;  // protected by the kernel lock
    std::shared_ptr<KThread> execution;
    std::atomic<u64> report_epoch{0}, report_lr{0};
    std::atomic<u64> core_mask{0};
    std::atomic<s32> ideal_core{0};
    std::atomic<ThreadState> state{ThreadState::Created};

    // Blocking (under the kernel lock, except `wake`).
    std::atomic<u32> wake{0};  // the word the thread parks on: 0 while waiting, 1 once woken
    u32 wait_result = 0;
    WaitKind wait_kind = WaitKind::None;
    u64 wait_address = 0;      // mutex word (Lock, ConditionVariable) or address (Address)
    u64 wait_key = 0;          // condition variable key
    u32 wait_tag = 0;          // the thread's handle value the lock word takes when this thread gets the lock
    u64 wait_sequence = 0;     // arrival order, for equal priorities
    KObject* sync_objects[64] = {};
    s32 sync_count = 0, sync_index = -1;
    bool cancel_pending = false;

    // For reports.
    std::atomic<u64> svc_count{0};
    std::atomic<u32> last_svc{0};
    std::atomic<u64> last_svc_site{0};
};

// ---------------------------------------------------------------------------------------------------------------
// Kernel state: kernel.cpp
// ---------------------------------------------------------------------------------------------------------------

// One lock for every kernel table and wait list.
std::mutex& kernel_lock();

void kernel_init(const KernelConfig& config);
// Opt-in tracing (run --trace-svc): every supervisor call, its arguments x0..x3 and its results x0..x2 go to the guest log.
void kernel_set_trace(bool on);
const char* svc_name(u32 number);  // "ArbitrateLock", ... ("?" for a number the NPDM does not allow)
const KernelConfig& kernel_config();
// The thread running on this host thread (null on a host thread that is not a guest thread).
KThread* current_thread();

// Handles: index in the low 15 bits, a generation above (0 is never a valid handle).
u32 handle_create(std::shared_ptr<KObject> object);                   // 0 when the table is full
std::shared_ptr<KObject> handle_get(u32 handle);                      // null for an invalid handle; resolves the pseudo handles
bool handle_close(u32 handle);
std::shared_ptr<KThread> handle_get_thread(u32 handle);               // null unless the handle is a thread (pseudo handle included)
std::shared_ptr<KThread> thread_by_id(u64 id);

// The supervisor call entry (set as the svc handler by kernel_init).
void kernel_svc(Context& c, u32 number, u64 address);

// Per-svc counters for the report: svc number -> calls.
void svc_counts(std::vector<std::pair<u32, u64>>& out);

// Supervisor calls beyond the NPDM's list. The gate lets through the NPDM's list and nothing else, except these: the in-process audio
// renderer (the SDK's own server, bound by bind_audio.cpp) stands in for a system service, and the calls that service makes when it
// maps the client's memory or creates its events are the service's own (CreateEvent 0x45, MapTransferMemory 0x51, UnmapTransferMemory
// 0x52). The report lists every use with the instruction that made it and the function that called that stub.
bool svc_extension_allowed(u32 number);
struct SvcExtensionUse {
    u32 number = 0;
    u64 site = 0;    // the svc instruction
    u64 caller = 0;  // x30 at the call: the SDK function that called the stub
    u64 count = 0;
};
void svc_extension_uses(std::vector<SvcExtensionUse>& out);
// Progress: a counter every state-changing kernel call bumps, for the watchdog.
extern std::atomic<u64> g_progress;

// Debug output (svcOutputDebugString and the SDK's log): into the log ring (log.cpp).
void log_write(const char* data, u64 size);  // log.h

// A run's end by the guest's own ExitProcess.
struct ProcessExit {
    std::atomic<bool> requested{false};
    std::atomic<u32> code{0};
};
ProcessExit& process_exit_state();

// ---------------------------------------------------------------------------------------------------------------
// Memory: memory.cpp
// ---------------------------------------------------------------------------------------------------------------

// Where things live inside the guest arena (see memory.cpp for the picture). Filled by memory_init.
struct AddressSpace {
    u64 aslr_base = 0, aslr_size = 0;
    u64 alias_base = 0, alias_size = 0;
    u64 heap_base = 0, heap_size_max = 0;
    u64 stack_base = 0, stack_size = 0;
    u64 tls_base = 0, tls_size = 0;
    u64 exception_context = 0;  // the page svcGetInfo(UserExceptionContextAddress) reports
    u64 total_memory = 0;       // svcGetInfo(TotalMemorySize)
};
void memory_init(const GuestTables& tables);
const AddressSpace& address_space();
u64 memory_alloc_tls();
void memory_free_tls(u64 block);
void sync_set_priority(KThread& thread, s32 priority);                     // a zeroed 0x200-byte Horizon TLS block, 0 when the region is exhausted
u64 memory_alloc_main_stack(u64 size);      // the main thread's stack: committed, guard page below; returns the base
void memory_svc(Context& c, u32 number, u64 site);    // SetHeapSize, SetMemoryPermission, SetMemoryAttribute, MapMemory, UnmapMemory, QueryMemory, MapPhysicalMemory, CreateTransferMemory ...
void memory_unlock_transfer(u64 address, u64 size);   // a transfer memory's range goes back to its owner
u64 memory_used_bytes();                    // svcGetInfo(UsedMemorySize)
bool memory_get_info(u64 type, u64 subtype, u64& out);  // the memory-related GetInfo types

// ---------------------------------------------------------------------------------------------------------------
// Threads: threads.cpp
// ---------------------------------------------------------------------------------------------------------------

std::shared_ptr<KThread> thread_create_main(u64 entry_address, u64 stack_top);  // the process's first thread (handle in x1)
void thread_svc(Context& c, u32 number, u64 site);  // CreateThread, StartThread, ExitThread, SleepThread, priority, core mask, ids, activity
void threads_for_each(const std::function<void(KThread&)>& visit);
u64 thread_count();

// ---------------------------------------------------------------------------------------------------------------
// Synchronisation: sync.cpp
// ---------------------------------------------------------------------------------------------------------------

void sync_svc(Context& c, u32 number, u64 site);  // Arbitrate*, ProcessWideKey, WaitForAddress/SignalToAddress, events, WaitSynchronization
// Wakes the thread with `result` (kernel lock held).
void thread_wake(KThread& thread, u32 result);
// A waitable object (event, thread) changed state: wakes every WaitSynchronization it now satisfies (kernel lock held).
void sync_objects_changed();
// Signals or clears an event from native code (kernel lock not held).
void event_signal(KEvent& event);
void event_clear(KEvent& event);
// A guest thread waits in native code (a binding such as nn::oe::PopNotificationMessage) until `event` is signalled, clearing it
// when `clear`; TimedOut after `timeout_ns` (negative: no limit). The thread shows as waiting in WaitSynchronization in reports.
// The kernel lock must not be held.
u32 event_wait(KEvent& event, s64 timeout_ns, bool clear);
// Parks the calling thread until it is woken or the timeout (ns, negative: none) passes (kernel lock held on entry and exit).
u32 thread_block(std::unique_lock<std::mutex>& lock, KThread& thread, s64 timeout_ns);

}  // namespace ttyd
