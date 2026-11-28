#include "cpu/stop.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>

#include "common/file.h"
#include "common/json.h"
#include "cpu/dispatch.h"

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
    json.field("sp", hex(c.sp)).field("nzcv", std::format("0x{:08x}", c.nzcv));
    json.field("note", "registers are as of the last call boundary of the stopping function (promoted registers are written back before a stop)");
    json.end_object().end_object();
    return json.text();
}

void guest_stop(Context& c, StopReason reason, u64 address, u64 arg, const char* text) {
    // One stop wins; a second thread stopping at the same time waits for the process to end. A fault inside the winning stop's own report comes back here on the same thread: it
    // must not wait for itself (M4h: a run that sat for minutes with every thread parked), so it ends the process with what it has. A waiting thread also gives up after 60 s.
    static thread_local bool t_stopping = false;
    if (t_stopping) {
        std::fprintf(stderr, "{\"guest_stop_report_failed\": {\"note\": \"a fault inside the stop's own report\", \"first_reason\": \"%s\", \"first_text\": \"%s\", \"second_reason\": \"%s\"}}\n",
                     stop_reason_name(g_info.reason), g_first_text, stop_reason_name(reason));
        std::fflush(stderr);
        std::_Exit(kStopExitCode);
    }
    if (g_stopping.exchange(true)) {
        for (int waited = 0; waited < 60; ++waited) std::this_thread::sleep_for(std::chrono::seconds(1));
        std::fprintf(stderr, "{\"guest_stop_report_failed\": {\"note\": \"the stop's report did not finish within 60 s\", \"first_reason\": \"%s\", \"first_text\": \"%s\"}}\n", stop_reason_name(g_info.reason), g_first_text);
        std::fflush(stderr);
        std::_Exit(kStopExitCode);
    }
    t_stopping = true;
    std::snprintf(g_first_text, sizeof g_first_text, "%s", text ? text : "");
    for (char* p = g_first_text; *p; ++p)
        if (*p == '"' || *p == '\\' || static_cast<unsigned char>(*p) < 0x20) *p = '\'';  // kept printable inside the JSON line above
    g_info = {reason, address, arg, text ? text : "", c.thread_id};
    const std::string report = stop_report_json(c, reason, address, arg, text);
    std::fprintf(stderr, "%s\n", report.c_str());
    std::fflush(stderr);
    if (!g_report_file.empty()) {
        try {
            write_text(utf8_path(g_report_file), report);
        } catch (...) {
            // The report on stderr is authoritative.
        }
    }
    if (g_hook) g_hook(report);
    std::fflush(stdout);
    std::_Exit(kStopExitCode);
}

void guest_svc(Context& c, u32 number, u64 address) {
    if (g_svc_handler) g_svc_handler(c, number, address);
    else guest_stop(c, StopReason::Svc, address, number);
}

}  // namespace ttyd
