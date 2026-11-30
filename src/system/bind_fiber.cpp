// nn::os fibers. The SDK's fibers (nn::os::InitializeFiber, SwitchToFiber, FinalizeFiber) keep a fiber's registers in a 240-byte frame on its own stack and switch with one assembly
// function, nn::os::detail::DispatchFiberContext (sdk 0x12f614): it pushes the callee-saved registers (x19 to x30, q8 to q15) as a frame on the current stack, stores the stack pointer in
// the slot it is given (FiberType + 0x50), loads the other slot's stack pointer, pops that frame and returns into it. Translated code keeps its frames on the host stack and returns
// through it, so a switch of guest stacks alone cannot return into another fiber's frames. Here every fiber runs on a host fiber of its own, on the same host thread (so the thread's
// kernel identity, its thread-local data and its guest Context are the ones the fibers share, as they share the guest thread), and DispatchFiberContext is native:
//   * the current fiber writes the same frame the assembly writes (so the SDK's own readers of a saved context see what they expect), stores its stack pointer in its slot and
//     waits as a host fiber that is registered under that slot;
//   * a target slot with a waiting host fiber is resumed; one without is a fiber that has not run yet (FiberImplByHorizon::Initialize left a frame whose x0 is the FiberType and whose
//     x30 is the entry), which gets a new host fiber that pops the frame and calls the entry on the fiber's own guest stack;
//   * a resumed fiber pops its own frame and returns, as the assembly's last instructions do.
// Windows first (the Win32 fiber API); a platform without it stops naming this function when a fiber is switched to.

#include <cstring>
#include <mutex>
#include <unordered_map>

#include "cpu/dispatch.h"
#include "cpu/stop.h"
#include "system/bindings.h"
#include "system/native.h"

#ifdef _WIN32
#include <windows.h>
#endif

namespace ttyd {

namespace {

constexpr u64 kFrameBytes = 0xF0;

#ifdef _WIN32

// A waiting fiber's host frames hold the guest Context of the thread it last ran on, so it can only be resumed on that thread. The table is shared by all threads so that a switch
// from another thread is seen (and stops by name) instead of being taken for a fiber that has not run.
struct WaitingFiber {
    void* host;
    u64 thread_id;  // the guest thread it waits on
};
struct Fibers {
    std::mutex lock;
    std::unordered_map<u64, WaitingFiber> waiting;  // context slot -> the host fiber waiting in DispatchFiberContext with its frame saved there
};
Fibers g_fibers;
thread_local void* t_root = nullptr;  // the thread's own host fiber

struct FreshStart {
    Context* context;
    u64 slot;
};
thread_local FreshStart t_fresh;

void write_frame(Context& c, u64 frame) {
    u64* f = reinterpret_cast<u64*>(frame);
    f[0] = 0;
    f[1] = c.x[19];
    for (int i = 0; i < 4; ++i) {  // x20/x21 ... x26/x27
        f[2 + 2 * i] = c.x[20 + 2 * i];
        f[3 + 2 * i] = c.x[21 + 2 * i];
    }
    f[10] = c.x[28];
    f[11] = c.x[29];
    f[12] = c.x[30];
    f[13] = 0;
    for (int i = 0; i < 8; ++i) std::memcpy(reinterpret_cast<u8*>(frame) + 0x70 + 16 * i, &c.v[8 + i], 16);
}

// Pops a frame into the context as the assembly's tail does: x0 and x19 to x29 and x30 from the frame, q8 to q15, and the stack pointer above the frame.
void pop_frame(Context& c, u64 frame) {
    const u64* f = reinterpret_cast<const u64*>(frame);
    c.x[0] = f[0];
    c.x[19] = f[1];
    for (int i = 0; i < 4; ++i) {
        c.x[20 + 2 * i] = f[2 + 2 * i];
        c.x[21 + 2 * i] = f[3 + 2 * i];
    }
    c.x[28] = f[10];
    c.x[29] = f[11];
    c.x[30] = f[12];
    for (int i = 0; i < 8; ++i) std::memcpy(&c.v[8 + i], reinterpret_cast<const u8*>(frame) + 0x70 + 16 * i, 16);
    c.sp = frame + kFrameBytes;
}

VOID CALLBACK fiber_start(LPVOID) {
    const FreshStart start = t_fresh;
    Context& c = *start.context;
    pop_frame(c, *reinterpret_cast<const u64*>(start.slot));
    const GuestFn entry = dispatch_find(c.x[30]);
    if (!entry) guest_stop(c, StopReason::DispatchMiss, c.x[30], c.x[30], "a new fiber's entry");
    FpScope fp(c, FpDomain::Guest);
    entry(c);
    guest_stop(c, StopReason::NoReturnReturned, c.x[30], 0, "a fiber's entry function returned (the SDK's entry switches away and never returns)");
}

#endif

}  // namespace

}  // namespace ttyd

using namespace ttyd;

// void nn::os::detail::DispatchFiberContext(FiberContext** from, FiberContext** to)
TTYD_NATIVE(_ZN2nn2os6detail20DispatchFiberContextEPPNS1_22FiberContextForHorizonES4_) {
#ifdef _WIN32
    u64* from = arg_ptr<u64>(c, 0);
    u64* to = arg_ptr<u64>(c, 1);
    if (!t_root) {
        t_root = IsThreadAFiber() ? GetCurrentFiber() : ConvertThreadToFiberEx(nullptr, FIBER_FLAG_FLOAT_SWITCH);
        if (!t_root) guest_stop(c, StopReason::UnsupportedInstruction, c.x[30], GetLastError(), "the host thread could not become a fiber (nn::os::SwitchToFiber)");
    }
    const u64 target_slot = reinterpret_cast<u64>(to);
    void* target = nullptr;
    {
        std::lock_guard lock(g_fibers.lock);
        if (const auto it = g_fibers.waiting.find(target_slot); it != g_fibers.waiting.end()) {
            if (it->second.thread_id != c.thread_id)
                guest_stop(c, StopReason::UnimplementedBinding, c.x[30], it->second.thread_id,
                           "nn::os::SwitchToFiber: the fiber last ran on another guest thread (the native fibers resume a fiber only on the thread it ran on)");
            target = it->second.host;
            g_fibers.waiting.erase(it);
        }
    }
    const u64 frame = c.sp - kFrameBytes;
    write_frame(c, frame);
    *from = frame;
    {
        std::lock_guard lock(g_fibers.lock);
        g_fibers.waiting[reinterpret_cast<u64>(from)] = {GetCurrentFiber(), c.thread_id};
    }
    if (target) {
        SwitchToFiber(target);
    } else {
        // a fiber that has not run: its frame is the one FiberImplByHorizon::Initialize wrote
        t_fresh = {&c, target_slot};
        void* const created = CreateFiberEx(64 * 1024, 4 * 1024 * 1024, FIBER_FLAG_FLOAT_SWITCH, fiber_start, nullptr);
        if (!created) guest_stop(c, StopReason::ThreadLimit, c.x[30], GetLastError(), "a host fiber could not be created for a new nn::os fiber");
        SwitchToFiber(created);
    }
    // resumed by another fiber's switch to this slot: pop this fiber's own frame and return into the SDK's caller, as the assembly's `ret` does
    pop_frame(c, frame);
    c.x[0] = 0;
#else
    guest_stop(c, StopReason::UnimplementedBinding, c.x[30], 0, "nn::os::detail::DispatchFiberContext: fibers are built for Windows only so far");
#endif
}

// void nn::os::FinalizeFiber(FiberType*): the SDK's own function first notes the fiber finished; the host fiber that waited in its slot is deleted here (it never runs again).
TTYD_NATIVE(_ZN2nn2os13FinalizeFiberEPNS0_9FiberTypeE) {
#ifdef _WIN32
    const u64 slot = arg(c, 0) + 0x50;
    void* finished = nullptr;
    {
        std::lock_guard lock(g_fibers.lock);
        if (const auto it = g_fibers.waiting.find(slot); it != g_fibers.waiting.end()) {
            finished = it->second.host;
            g_fibers.waiting.erase(it);
        }
    }
    if (finished && finished != GetCurrentFiber()) DeleteFiber(finished);
#endif
    TTYD_CALL_ORIGINAL(c, _ZN2nn2os13FinalizeFiberEPNS0_9FiberTypeE);
}
