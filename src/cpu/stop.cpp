#include "cpu/stop.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>

#include <format>

#include "common/file.h"
#include "common/json.h"
#include "cpu/dispatch.h"
#include "cpu/report_watchdog.h"
#include "system/host.h"

namespace ttyd {

namespace {

std::string g_report_file;
StopHook g_hook = nullptr;
SvcHandler g_svc_handler = nullptr;
StopInfo g_info;
std::atomic<bool> g_stopping{false};
char g_first_text[512] = "";  // the winning stop's text, copied before its report is built (for the line a failed report leaves)
thread_local Context* t_current_context = nullptr;

std::string hex(u64 v) { return std::format("0x{:016x}", v); }

}  // namespace

void stop_set_report_file(const std::string& path) { g_report_file = path; }
void stop_set_hook(StopHook hook) { g_hook = hook; }
void stop_set_svc_handler(SvcHandler handler) { g_svc_handler = handler; }
const StopInfo& stop_info() { return g_info; }
void stop_set_current_context(Context* c) { t_current_context = c; }
Context* stop_current_context() { return t_current_context; }

const char* stop_reason_name(StopReason reason) {
    switch (reason) {
        case StopReason::Trap: return "trap";
        case StopReason::Svc: return "svc";
        case StopReason::UnknownSystemRegister: return "unknown_system_register";
        case StopReason::UnimplementedBinding: return "unimplemented_binding";
        case StopReason::NullCall: return "null_call";
        case StopReason::DispatchMiss: return "dispatch_miss";
        case StopReason::JumpTableRange: return "jump_table_range";
        case StopReason::NoReturnReturned: return "noreturn_returned";
        case StopReason::FlowOffEnd: return "flow_off_end";
        case StopReason::NotAnEntry: return "not_an_entry";
        case StopReason::UnsupportedInstruction: return "unsupported_instruction";
        case StopReason::UnpredictableEncoding: return "unpredictable_encoding";
        case StopReason::ReturnToOtherRegister: return "return_to_other_register";
        case StopReason::MemoryFault: return "memory_fault";
        case StopReason::UnsupportedFpMode: return "unsupported_fp_mode";
        case StopReason::Break: return "break";
        case StopReason::IpcReached: return "ipc_reached";
        case StopReason::ThreadLimit: return "thread_limit";
    }
    return "?";
}

const char* stop_reason_text(StopReason reason) {
    switch (reason) {
        case StopReason::Trap: return "the guest executed a trap (UDF, BRK, HLT or the toolchain's trap word)";
        case StopReason::Svc: return "the guest executed SVC and no supervisor call is bound yet";
        case StopReason::UnknownSystemRegister: return "the guest accessed a system register or operation that nothing implements";
        case StopReason::UnimplementedBinding: return "the guest called an import that is bound to native code, and no native implementation exists yet";
        case StopReason::NullCall: return "the guest called or branched to address 0 (a weak import nothing defines, or a null function pointer)";
        case StopReason::DispatchMiss: return "the guest called or branched to an address that is not a function entry";
        case StopReason::JumpTableRange: return "a jump table branch computed a target that is not an entry of the recovered table";
        case StopReason::NoReturnReturned: return "a function the analysis treats as noreturn returned";
        case StopReason::FlowOffEnd: return "execution ran off the end of the known code of a function";
        case StopReason::NotAnEntry: return "a direct branch or call targets the middle of a function, not a function entry";
        case StopReason::UnsupportedInstruction: return "the guest executed an instruction that has no defined behaviour in this runtime";
        case StopReason::UnpredictableEncoding: return "the guest executed a CONSTRAINED UNPREDICTABLE register combination";
        case StopReason::ReturnToOtherRegister: return "RET through a register other than x30 cannot be translated to a host return";
        case StopReason::MemoryFault: return "the host faulted on a guest memory access";
        case StopReason::UnsupportedFpMode: return "the guest selected flush-to-zero or a directed rounding mode in FPCR, which the translated code does not reproduce exactly";
        case StopReason::Break: return "the guest executed svcBreak (an SDK abort or an assertion)";
        case StopReason::IpcReached: return "the guest reached an IPC supervisor call: the nn:: function that leads here needs a native binding (IPC is never emulated)";
        case StopReason::ThreadLimit: return "the guest created more threads than the run allows";
    }
    return "";
}

std::string stop_report_json(const Context& c, StopReason reason, u64 address, u64 arg, const char* text) {
    JsonWriter json;
    json.begin_object().key("guest_stop").begin_object();
    json.field("reason", stop_reason_name(reason)).field("message", stop_reason_text(reason));
    json.field("address", hex(address));
    if (const GuestModuleInfo* m = module_at(address)) {
        json.field("module", m->name).field("module_offset", std::format("0x{:08x}", address - m->base));
    } else if (const GuestTables* t = tables_installed(); t && address >= t->bindings_base && address < t->bindings_end) {
        json.field("module", "bindings");
    }
    u64 offset = 0;
    if (const char* symbol = symbol_at(address, &offset)) json.field("symbol", symbol).field("symbol_offset", offset);
    json.field("arg", hex(arg));
    if (text) json.field("text", text);
    json.field("thread", c.thread_id);
    json.key("x").begin_array();
    for (const u64 r : c.x) json.value(hex(r));
    json.end_array();
    json.field("sp", hex(c.sp)).field("nzcv", std::format("0x{:08x}", u32(c.nzcv)));
    json.field("note", "registers are as of the last call boundary of the stopping function (promoted registers are written back before a stop)");
    json.end_object().end_object();
    return json.text();
}

namespace {

// The text a stop carries, copied with checked reads: a pointer the guest handed over may point anywhere (D1 item 6: the report must not fault on it). Up to 16 KiB, read page by page
// where memory is readable.
std::string copy_text(const char* from) {
    if (!from) return {};
    const u64 base = reinterpret_cast<u64>(from);
    std::string out;
    for (size_t i = 0; i < 16384; ++i) {
        const u64 at = base + i;
        if ((i == 0 || (at & 0xFFF) == 0) && !host_readable(at, 1)) {
            if (i == 0) return std::format("(unreadable text pointer 0x{:x})", base);
            out += " ...(the text runs into unreadable memory)";
            return out;
        }
        if (from[i] == 0) break;
        out += from[i];
    }
    return out;
}

}  // namespace

void guest_stop(Context& c, StopReason reason, u64 address, u64 arg, const char* text) {
    // One stop wins; a second thread stopping at the same time waits for the process to end. A fault inside the winning stop's own report comes back here on the same thread: it
    // must not wait for itself (M4h: a run that sat for minutes with every thread parked), so it ends the process with what it has (report_watchdog.h). A waiting thread also
    // gives up after 60 s, and a report that blocks is ended by the watchdog thread that the winning stop starts.
    static thread_local bool t_stopping = false;
    if (t_stopping) {
        char what[256];
        std::snprintf(what, sizeof what, "a fault inside the stop's own report (the second stop: %s)", stop_reason_name(reason));
        report_fail_exit(what, kStopExitCode);
    }
    if (g_stopping.exchange(true)) {
        for (int waited = 0; waited < 60; ++waited) std::this_thread::sleep_for(std::chrono::seconds(1));
        report_fail_exit("the stop's report did not finish within 60 s", kStopExitCode);
    }
    t_stopping = true;
    const std::string safe_text = copy_text(text);
    std::snprintf(g_first_text, sizeof g_first_text, "%s", safe_text.c_str());
    for (char* p = g_first_text; *p; ++p)
        if (*p == '"' || *p == '\\' || static_cast<unsigned char>(*p) < 0x20) *p = '\'';  // kept printable inside the JSON line of a failed report
    report_watchdog_start(stop_reason_name(reason), g_first_text);
    g_info = {reason, address, arg, safe_text, c.thread_id};
    report_watchdog_phase("the stop's report");
    const std::string report = stop_report_json(c, reason, address, arg, text ? safe_text.c_str() : nullptr);
    report_watchdog_phase("standard error");
    std::fprintf(stderr, "%s\n", report.c_str());
    std::fflush(stderr);
    if (!g_report_file.empty()) {
        report_watchdog_phase("the stop's report file");
        try {
            write_text(utf8_path(g_report_file), report);
        } catch (...) {
            // The report on stderr is authoritative.
        }
    }
    report_watchdog_phase("the hook");
    if (g_hook) g_hook(report);
    std::fflush(stdout);
    std::_Exit(kStopExitCode);
}

void guest_svc(Context& c, u32 number, u64 address) {
    FpScope fp(c, FpDomain::Host);
    if (g_svc_handler) g_svc_handler(c, number, address);
    else guest_stop(c, StopReason::Svc, address, number);
}

}  // namespace ttyd
