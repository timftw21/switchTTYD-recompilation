#pragma once
// The one runtime stop (DESIGN.txt sections 2 and 3, "never fake success").
//
// Anything the generated code or the runtime cannot do correctly ends the run here: a bound but
// unimplemented import, an unknown system register, an SVC, a trap, a jump table index out of range, a
// dispatch miss, a null call. The stop writes a structured report (JSON, to stderr and to the report file
// when one is set) with the reason, module, guest address and symbol, the registers in the context, and
// then ends the process. It never throws and never returns.

#include <string>

#include "cpu/context.h"

namespace ttyd {

enum class StopReason : u32 {
    Trap,                    // UDF, BRK, HLT or a hinted trap word executed
    Svc,                     // SVC: no kernel behind it yet
    UnknownSystemRegister,   // MRS, MSR, SYS or SYSL with a register or operation nothing implements
    UnimplementedBinding,    // a bound import (nn::, movie::) without a native implementation
    NullCall,                // call or branch to address 0, or to a weak import nothing defines
    DispatchMiss,            // indirect call or branch to an address with no function entry
    JumpTableRange,          // a jump table branch whose computed target is not an entry of the table
    NoReturnReturned,        // a callee the analysis treats as noreturn returned
    FlowOffEnd,              // execution ran off the end of known code
    NotAnEntry,              // a direct branch or call into the middle of a function
    UnsupportedInstruction,  // an instruction with no defined behaviour here (HVC, SMC, ERET, DCPS, ...)
    UnpredictableEncoding,   // CONSTRAINED UNPREDICTABLE register combination
    ReturnToOtherRegister,   // RET through a register other than x30
    MemoryFault,             // the host faulted on a guest access
    UnsupportedFpMode,       // MSR FPCR selecting flush-to-zero or a rounding mode other than to nearest
    Break,                   // svcBreak: the SDK or the game aborted (reason, argument and size are in the report)
    IpcReached,              // an IPC supervisor call: the nn:: function that leads here has no native binding yet
    ThreadLimit,             // the guest asked for more threads than the run allows
};

const char* stop_reason_name(StopReason reason);
const char* stop_reason_text(StopReason reason);  // one sentence

// Writes the report and ends the process with kStopExitCode. `address` is the guest address the stop
// belongs to (the instruction, the function or the call site). `arg` and `text` carry reason-specific
// detail: the SVC number, the system register name, the target address, the import symbol.
[[noreturn]] void guest_stop(Context& c, StopReason reason, u64 address, u64 arg = 0, const char* text = nullptr);

inline constexpr int kStopExitCode = 1;

// SVC entry: hands the call to the kernel layer's handler (src/system/kernel.cpp) with the registers in the context
// (x0..x7 in, x0..x7 out, as the Horizon ABI says). Without a handler it stops with reason Svc.
void guest_svc(Context& c, u32 number, u64 address);
using SvcHandler = void (*)(Context& c, u32 number, u64 address);
void stop_set_svc_handler(SvcHandler handler);

// What the last stop was, for the hook (filled in before the hook runs).
struct StopInfo {
    StopReason reason = StopReason::Trap;
    u64 address = 0, arg = 0;
    std::string text;
    u64 thread = 0;
};
const StopInfo& stop_info();

// The report as JSON, for tests and tools that want to see it without ending the process.
std::string stop_report_json(const Context& c, StopReason reason, u64 address, u64 arg, const char* text);

// The context of the guest call running on this thread, for faults the host reports (see arena.cpp).
void stop_set_current_context(Context* c);
Context* stop_current_context();

// Where the report is also written (empty: stderr only).
void stop_set_report_file(const std::string& path);
// Called with the report text just before the process ends, so a harness can flush what it has.
using StopHook = void (*)(const std::string& report);
void stop_set_hook(StopHook hook);

}  // namespace ttyd
