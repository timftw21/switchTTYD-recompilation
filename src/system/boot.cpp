// ttyd-tool run --headless (DESIGN.txt sections 3 and 8): the process start and the run report.
//
// The console's loader maps rtld, main, subsdk0 and sdk and starts the main thread at rtld's entry, which relocates the
// modules, links them in a list and calls nn::init::Start. This loader has already linked the modules (src/recompiler/link.cpp),
// so the start below does what rtld does after that, from rtld's own code (nnrtld, read with ttyd-tool inspect rtld):
//
//   at entry          x0 = 0, x1 = the main thread's handle; sp = top of the main thread's stack (the NPDM asks for 1 MiB);
//                     TPIDRRO_EL0 = the thread's TLS block (zero), TPIDR_EL0 = 0, FPCR = 0, every other register 0
//   rtld calls        nn::init::Start(x0 = main thread handle, x1 = the base of the module that follows rtld in memory (main),
//                     x2 = rtld+0x13b0, x3 = rtld+0x860, x4 = rtld+0x8b0)
//     x2 sets a flag in rtld's data that lets a user exception reach nn::os::detail::UserExceptionHandler (nothing here raises one)
//     x3 runs every module's DT_INIT in list order: sdk, subsdk0, main, rtld (modules are pushed at the front of the list as
//        they are found in address order). DT_INIT runs the module's init_array. subsdk0 is not loaded, rtld's own init is its own.
//     x4 runs DT_FINI in the reverse order: rtld, subsdk0, main, sdk.
//   after Start      rtld spins on `b .`: Start must not return.
//
// The three function pointers are runtime entries (cpu/dispatch.h): addresses in the bindings range that dispatch to the
// native functions below, so guest code can call them like any function pointer.

#include "system/boot.h"
#include "guest_config.h"
#include "system/exlaunch.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <print>
#include <thread>

#include "common/memory.h"
#include "cpu/arena.h"
#include "cpu/dispatch.h"
#include "common/time_scale.h"
#include "cpu/patch_points.h"
#include "cpu/report_watchdog.h"
#include "cpu/stop.h"
#include "diagnostics/perf.h"
#include "graphics/frame_rate.h"
#include "graphics/capture.h"
#include "graphics/nvn.h"
#include "graphics/nvn_window.h"
#include "graphics/vk_device.h"
#include "graphics/vk_draw.h"
#include "graphics/vk_framecap.h"
#include "graphics/vk_png.h"
#include "graphics/vk_recorder.h"
#include "graphics/vk_resources.h"
#include "graphics/vk_survey.h"
#include "system/bindings.h"
#include "system/input.h"
#include "system/kernel.h"
#include "system/log.h"
#include "system/selftest.h"
#include "system/native.h"
#include "system/opening_skip.h"
#include "system/faster_loading.h"
#include "system/platform_config.h"
#include "system/platform_state.h"
#include "system/render_resolution.h"
#include "system/save_tree.h"

namespace ttyd {

#ifdef TTYD_PROFILE_GENERATE
extern "C" int __llvm_profile_write_file();
#endif

#ifndef TTYD_HAVE_GUEST

int command_run(const InstallPaths&, const RunOptions&, JsonWriter& result) {
    result.field("ok", false);
    result.field("error", "the generated code is not part of this build: run ttyd-tool recompile --stage all, then build again");
    return 1;
}

[[noreturn]] void run_end_frames_done(u64) { std::_Exit(1); }  // nothing runs without the generated code
void run_presented(u64) {}
void run_step_begins(u64) {}

#else

const GuestTables& guest_tables();

namespace {

constexpr u32 kEntrySentinel = 0;  // x30 of guest_call and of thread entries (threads.cpp sets it)
constexpr u32 kEntryStart = 1, kEntryEnableExceptions = 2, kEntryRunInitializers = 3, kEntryRunFinalizers = 4;
constexpr const char* kStartSymbol = "_ZN2nn4init5StartEmmPFvvES2_S2_";

struct RunState {
    InstallPaths paths;
    RunOptions options;
    std::chrono::steady_clock::time_point boot_started, started;
    std::atomic<double> first_present_seconds{0};
    u64 start_function = 0;
    double cpu_at_start = 0;  // process CPU seconds when the guest started (the arena mapping before it is not the guest's)
    std::atomic<u64> calls[8]{};
    std::atomic<bool> exceptions_enabled{false};
} g_run;

// The private memory a run may use before it stops itself (reason memory_limit): kPrivateMemoryLimit for the game and the checks. The memory
// self-test proves the stop, and it only needs a limit the run can pass quickly, so it gets a smaller one (its peak stays well under 1 GB).
constexpr u64 kSelftestMemoryLimit = u64{512} << 20;
u64 private_memory_limit() { return g_run.options.selftest == "memory" ? kSelftestMemoryLimit : kPrivateMemoryLimit; }

// The limit is on HOST memory: the process's private bytes minus its device-local memory (on Windows, VRAM allocations count toward private bytes). VRAM has a
// budget of its own, with a named stop (reason vram_limit).
constexpr u64 kVramLimit = u64{8} << 30;
// The internal-resolution enhancement (graphics/vk_texture.h) makes the game's screen-sized targets N times larger in each direction: its images add N * N times their 1x size to the VRAM use.
// The limit is for the game as it is, so it is raised by what those images hold (measured, not estimated), not turned off: a leak in anything else still stops the run at 8 GiB past them.
u64 vram_limit() { return kVramLimit + nvn_scaled_vram_bytes(); }
std::atomic<u64> g_peak_host{0}, g_peak_vram{0};
// The host bytes now (and the VRAM they were measured with); keeps the peaks for the report.
u64 host_memory_now(u64* vram_out = nullptr) {
    const u64 vram = nvn_vram_use_bytes();
    u64 priv = memory_use().private_bytes;
#ifdef _WIN32
    priv -= std::min(priv, vram);  // Windows charges device-local allocations to private commit.
#endif
    // Pagefile sections on Windows and shared memfd mappings on Linux are outside the private counter.
    const u64 host = priv + arena_demand_committed();
    for (u64 seen = g_peak_host.load(); host > seen && !g_peak_host.compare_exchange_weak(seen, host);) {}
    for (u64 seen = g_peak_vram.load(); vram > seen && !g_peak_vram.compare_exchange_weak(seen, vram);) {}
    if (vram_out) *vram_out = vram;
    return host;
}

// ---- the stand-ins for rtld -----------------------------------------------------------------------------------------

void rtld_start(Context& c) {
    // A capture starting at the first present has no preceding present to start the sampler.
    if (g_run.options.perf_capture == 1) perf_present(0);
    const GuestTables& tables = *tables_installed();
    ++g_run.calls[kEntryStart];
    const u64 handle = static_cast<u32>(c.x[1]);  // rtld: w19 = w1
    guest_call(c, g_run.start_function,
               {handle, tables.modules[0].base, runtime_entry_address(kEntryEnableExceptions), runtime_entry_address(kEntryRunInitializers),
                runtime_entry_address(kEntryRunFinalizers)});
    guest_stop(c, StopReason::NoReturnReturned, g_run.start_function, 0, "nn::init::Start returned (rtld spins forever after it)");
}

void rtld_enable_exceptions(Context&) {
    ++g_run.calls[kEntryEnableExceptions];
    g_run.exceptions_enabled.store(true);
}

void rtld_run_initializers(Context& c) {
    ++g_run.calls[kEntryRunInitializers];
    const GuestTables& tables = *tables_installed();
    for (size_t i = tables.module_count; i-- > 0;)  // sdk, then main
        if (tables.modules[i].init_function) guest_call(c, tables.modules[i].init_function, {tables.modules[i].init_function});
}

void rtld_run_finalizers(Context& c) {
    ++g_run.calls[kEntryRunFinalizers];
    const GuestTables& tables = *tables_installed();
    for (size_t i = 0; i < tables.module_count; ++i)  // main, then sdk
        if (tables.modules[i].fini_function) guest_call(c, tables.modules[i].fini_function, {tables.modules[i].fini_function});
}

// ---- reports -----------------------------------------------------------------------------------------------------------------


std::string hex64(u64 v) { return std::format("0x{:016x}", v); }

// An address as the reports name it: module and offset, the function it is in (an exported symbol when it has one).
void write_address(JsonWriter& json, std::string_view key, u64 address) {
    json.key(key).begin_object().field("address", hex64(address));
    if (const GuestModuleInfo* m = module_at(address)) {
        json.field("module", m->name).field("module_offset", std::format("0x{:08x}", address - m->base));
        if (const u64 start = function_start_at(address)) {
            json.field("function", std::format("{}_{:08x}", m->name, start - m->base)).field("function_offset", address - start);
            u64 offset = 0;
            if (const char* symbol = symbol_at(address, &offset)) json.field("symbol", symbol).field("readable", symbol_readable(symbol));
        }
    } else if (const GuestTables* t = tables_installed(); t && address >= t->bindings_base && address < t->bindings_end) {
        json.field("module", "bindings");
        u64 offset = 0;
        if (const char* symbol = symbol_at(address, &offset)) json.field("symbol", symbol);
    }
    json.end_object();
}

std::string thread_name(const KThread& t) {
    if (!t.tls || !host_readable(t.tls + 0x1F8, 8)) return {};
    // nn::os::GetCurrentThread reads the ThreadType* at TLS+0x1F8, and GetThreadNamePointer the name pointer at ThreadType+0x1A0.
    const u64 type = *reinterpret_cast<const u64*>(t.tls + 0x1F8);
    if (!type || !host_readable(type + 0x1A0, 8)) return {};
    const u64 name = *reinterpret_cast<const u64*>(type + 0x1A0);
    std::string out;
    for (u64 i = 0; name && i < 64 && host_readable(name + i, 1); ++i) {
        const char ch = *reinterpret_cast<const char*>(name + i);
        if (ch == 0) break;
        out += ch;
    }
    return out;
}

// pc, the link register and then the frame-pointer chain (AAPCS64 frame records: [fp] = the caller's fp, [fp+8] = the return address).
void write_backtrace(JsonWriter& json, std::string_view key, u64 pc, const Context& c) {
    json.key(key).begin_array();
    std::vector<u64> frames;
    if (pc) frames.push_back(pc);
    if (c.x[30]) frames.push_back(c.x[30]);
    u64 fp = c.x[29];
    for (int depth = 0; depth < 48 && fp != 0 && (fp & 7) == 0 && fp >= layout::kArenaBase && fp < layout::kArenaEnd && host_readable(fp, 16); ++depth) {
        const u64 lr = *reinterpret_cast<const u64*>(fp + 8), next = *reinterpret_cast<const u64*>(fp);
        if (lr == 0) break;
        if (frames.empty() || frames.back() != lr) frames.push_back(lr);
        if (next <= fp) break;  // frame records go up the stack
        fp = next;
    }
    for (const u64 address : frames) {
        json.begin_object().field("address", hex64(address));
        if (const GuestModuleInfo* m = module_at(address)) {
            json.field("module", m->name).field("module_offset", std::format("0x{:08x}", address - m->base));
            if (const u64 start = function_start_at(address)) {
                json.field("function", std::format("{}_{:08x}", m->name, start - m->base));
                u64 offset = 0;
                if (const char* symbol = symbol_at(address, &offset)) json.field("symbol", symbol).field("readable", symbol_readable(symbol));
            }
        } else {
            u64 offset = 0;
            if (const char* symbol = symbol_at(address, &offset)) json.field("symbol", symbol);
        }
        json.end_object();
    }
    json.end_array();
}

struct HostFunctionIndex {
    std::vector<std::pair<u64, u64>> by_host;  // host function pointer -> guest address
    void build(const GuestTables& tables) {
        for (size_t p = 0; p < tables.part_count; ++p)
            for (size_t i = 0; i < tables.parts[p].count; ++i)
                by_host.emplace_back(reinterpret_cast<u64>(tables.parts[p].entries[i].fn), tables.parts[p].entries[i].address & ~kOriginalAlias);
        std::sort(by_host.begin(), by_host.end());
    }
    // The guest function whose host code starts at or before `ip` (the nearest one: close to right inside generated code).
    u64 find(u64 ip) const {
        auto it = std::upper_bound(by_host.begin(), by_host.end(), std::make_pair(ip, ~u64{0}));
        return it == by_host.begin() ? 0 : std::prev(it)->second;
    }
};

const char* wait_kind_name(WaitKind kind) {
    switch (kind) {
        case WaitKind::None: return "none";
        case WaitKind::Lock: return "arbitrate_lock";
        case WaitKind::ConditionVariable: return "process_wide_key";
        case WaitKind::Address: return "wait_for_address";
        case WaitKind::Synchronization: return "wait_synchronization";
        case WaitKind::Sleep: return "sleep";
    }
    return "?";
}

const char* thread_state_name(ThreadState s) {
    switch (s) {
        case ThreadState::Created: return "created";
        case ThreadState::Running: return "running";
        case ThreadState::Blocked: return "blocked";
        case ThreadState::Exited: return "exited";
    }
    return "?";
}

void write_threads(JsonWriter& json, bool sample_host) {
    HostFunctionIndex index;
    if (sample_host) index.build(*tables_installed());
    json.key("threads").begin_array();
    threads_for_each([&](KThread& t) {
        std::unique_lock state_lock(kernel_lock());
        const ThreadState state = t.state.load();
        const bool stable = state == ThreadState::Blocked || current_thread() == &t;
        const HostThread host = t.host;
        json.begin_object().field("id", t.id).field("state", thread_state_name(state));
        const std::string name = stable ? thread_name(t) : std::string{};
        if (!name.empty()) json.field("name", name);
        json.field("priority", static_cast<s64>(t.priority.load())).field("core_mask", t.core_mask.load()).field("ideal_core", static_cast<s64>(t.ideal_core.load()));
        write_address(json, "entry", t.entry);
        json.field("stack_top", hex64(t.stack_top)).field("tls", hex64(t.tls));
        if (state == ThreadState::Blocked) {
            json.key("waiting").begin_object().field("kind", wait_kind_name(t.wait_kind));
            if (t.wait_address) json.field("address", hex64(t.wait_address));
            if (t.wait_key) json.field("key", hex64(t.wait_key));
            json.end_object();
        }
        const u64 epoch = t.report_epoch.load();
        const u64 calls = t.svc_count.load();
        const u32 last = t.last_svc.load();
        const u64 site = t.last_svc_site.load(), lr = t.report_lr.load();
        const bool coherent = !(epoch & 1) && epoch == t.report_epoch.load();
        json.field("svc_count", calls);
        if (coherent && calls) {
            json.key("last_svc").begin_object().field("number", last).field("name", svc_name(last));
            write_address(json, "site", site);
            json.end_object();
        }
        if (stable) write_backtrace(json, "backtrace", site, t.ctx);
        else if (coherent && state == ThreadState::Running) {
            Context sampled{};
            sampled.x[30] = lr;
            write_backtrace(json, "backtrace", site, sampled);
        }
        state_lock.unlock();
        json.field("cpu_seconds", host.handle ? host_thread_cpu_seconds(host) : 0.0);
        if (sample_host && host.handle && &t != current_thread() && state != ThreadState::Exited) {
            host_thread_suspend(host);
            const u64 ip = host_thread_ip(host);
            host_thread_resume(host);
            if (ip) {
                json.key("host_ip").begin_object().field("rip", hex64(ip));
                json.field("in_translated_code_or_runtime", host_in_own_image(ip));
                if (host_in_own_image(ip))
                    if (const u64 guest = index.find(ip)) write_address(json, "nearest_guest_function", guest);
                json.end_object();
            }
        }
        json.end_object();
    });
    json.end_array();
}

struct Ending {
    std::string reason;   // stop reason name, or process_exit, timeout, hang, memory_limit, cpu_limit
    std::string message;
    bool expected = false;
    const Context* context = nullptr;  // the stopping thread's registers, when a guest thread stopped
    u64 address = 0, arg = 0;
    std::string text;
};

std::string screenshot_error(const RunOptions& options) {
    if (options.screenshots.empty() && !options.screenshot_every && options.screenshot_steps.empty()) return {};
    const auto shots = vk_png_shots();
    for (const auto& shot : shots)
        if (!shot.ok) return std::format("could not save screenshot for present {}", shot.frame);
    if (shots.size() != vk_counter(kVcScreenshots)) return "screenshot readback or writing did not finish";
    for (const u32 frame : options.screenshots)
        if (!std::ranges::binary_search(shots, frame, {}, &VkShot::frame)) return std::format("missing screenshot for present {}", frame);
    if (options.screenshot_every) {
        const auto count = std::ranges::count_if(shots, [&](const VkShot& s) { return s.frame % options.screenshot_every == 0; });
        if (static_cast<u64>(count) != nvn_present_count() / options.screenshot_every) return "missing periodic screenshot";
    }
    for (const auto& [from, to] : options.screenshot_steps) {
        u64 next = from;
        for (const auto& shot : shots)
            if (shot.step == next) ++next;
        if (next <= to) return std::format("missing screenshot for game step {}", next);
    }
    return {};
}

[[noreturn]] void finish(const Ending& ending) {
    static std::atomic_flag reporting;
    if (reporting.test_and_set(std::memory_order_acq_rel))
        for (;;) host_sleep_ns(1'000'000'000);
    Ending end = ending;
    if (!g_run.options.selftest.empty()) end.expected = end.reason == selftest_expected_end(g_run.options.selftest) && selftest_failures() == 0;
    report_watchdog_start(end.reason.c_str(), end.message.c_str());  // a report that blocks or never ends still ends the process (report_watchdog.h)
    report_watchdog_phase("the start of the run report");
    const MemoryUse memory = memory_use();
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - g_run.started).count();
    const double cpu = host_process_cpu_seconds() - g_run.cpu_at_start;
    JsonWriter json;
    json.begin_object().field("command", "run").field("mode", g_run.options.headless ? "headless" : "play");
    if (g_run.options.host) {  // play: the display thread and the audio stop here, before the graphics section counts what is left
        json.key("play").begin_object();
        g_run.options.host->stopping(json);
        json.end_object();
    }
    if (end.context) {
        const Context& c = *end.context;
        json.key("stop").begin_object().field("reason", end.reason).field("message", end.message);
        write_address(json, "site", end.address);
        json.field("arg", hex64(end.arg));
        if (!end.text.empty()) json.field("text", end.text);
        if (end.reason == "memory_fault" && host_in_own_image(end.arg)) {  // arg is the host instruction that faulted: the guest function whose code it is in
            HostFunctionIndex index;
            index.build(*tables_installed());
            if (const u64 guest = index.find(end.arg)) write_address(json, "faulting_guest_function", guest);
        }
        json.field("thread", c.thread_id);
        write_address(json, "caller", c.x[30]);
        json.key("x").begin_array();
        for (const u64 r : c.x) json.value(hex64(r));
        json.end_array();
        json.field("sp", hex64(c.sp)).end_object();
        write_backtrace(json, "backtrace", end.address, c);
    }
    report_watchdog_phase("the threads (backtraces read guest memory)");
    write_threads(json, end.reason == "hang");

    json.key("svcs").begin_array();
    std::vector<std::pair<u32, u64>> svcs;
    svc_counts(svcs);
    for (const auto& [number, count] : svcs) json.begin_object().field("number", number).field("name", svc_name(number)).field("count", count).end_object();
    json.end_array();

    // The supervisor calls beyond the NPDM's list that the in-process audio server made (kernel.h): each with the svc instruction and the
    // SDK function that called the stub, and how often.
    json.key("svc_extensions").begin_array();
    std::vector<SvcExtensionUse> extension_uses;
    svc_extension_uses(extension_uses);
    for (const SvcExtensionUse& use : extension_uses) {
        json.begin_object().field("number", use.number).field("name", svc_name(use.number));
        write_address(json, "site", use.site);
        write_address(json, "caller", use.caller);
        json.field("count", use.count).end_object();
    }
    json.end_array();

    json.key("bindings").begin_object();
    json.key("registered").begin_array();
    for (const NativeBinding& b : native_bindings()) {
        json.begin_object().field("symbol", b.symbol).field("status", b.status == BindingStatus::Implemented ? "implemented" : "intentionally_empty");
        if (b.calls) json.field("calls", b.calls->load()).field("first_use", binding_first_call_order(b));
        json.end_object();
    }
    json.end_array();
    json.key("runtime_entries").begin_array();
    const char* entries[] = {"thread entry returned (x30 marker)", "rtld: _start", "rtld: enable user exception handler", "rtld: run initializers", "rtld: run finalizers"};
    for (u32 i = kEntrySentinel; i < 5; ++i) json.begin_object().field("name", entries[i]).field("address", hex64(runtime_entry_address(i))).field("calls", g_run.calls[i].load()).end_object();
    json.end_array();
    json.end_object();

    report_watchdog_phase("the performance capture (an open window is ended and analysed)");
    perf_finish(10);
    const bool perf_saved = perf_report(json);
    report_watchdog_phase("the platform and graphics sections (the graphics layer waits for the GPU)");
    platform_report(json);
    if (g_run.options.selftest.empty() || g_run.options.selftest == "graphics" || g_run.options.selftest == "vulkan") nvn_report(json);
    if (const auto error = capture_error(); end.expected && !error.empty()) {
        end.expected = false;
        end.reason = "capture_write_error";
        end.message = error;
    } else if (end.expected && g_run.options.frame_capture && vk_framecap_completed_present() != g_run.options.frame_capture) {
        end.expected = false;
        end.reason = "capture_missing";
        end.message = std::format("no completed capture for present {}", g_run.options.frame_capture);
    } else if (end.expected && g_run.options.perf_capture && !perf_saved) {
        end.expected = false;
        end.reason = "capture_missing";
        end.message = "no performance capture was saved";
    } else if (end.expected && g_run.options.vk_validation && vk_validation_counts().errors != 0) {
        end.expected = false;
        end.reason = "validation_errors";
        end.message = "Vulkan validation reported errors";
    }
    if (end.expected) {
        if (const auto problem = screenshot_error(g_run.options); !problem.empty()) {
            end.expected = false;
            end.reason = "capture_missing";
            end.message = problem;
        }
    }
    json.field("ok", end.expected);
    json.key("end").begin_object().field("reason", end.reason).field("message", end.message).field("expected", end.expected).end_object();

    report_watchdog_phase("memory use");
    json.key("memory").begin_object();
    json.field("peak_private_bytes", memory.peak_private_bytes).field("private_bytes", memory.private_bytes).field("peak_working_set_bytes", memory.peak_working_set);
    u64 vram_final = 0;
    const u64 host_final = host_memory_now(&vram_final);
    json.field("host_bytes", host_final).field("peak_host_bytes", g_peak_host.load()).field("vram_bytes", vram_final).field("peak_vram_bytes", g_peak_vram.load());
    json.field("limit_bytes", private_memory_limit()).field("limit_is_on", "host_bytes (host private memory plus committed shared guest pages)").field("within_limit", g_peak_host.load() <= private_memory_limit());
    json.field("vram_limit_bytes", kVramLimit).field("vram_within_limit", g_peak_vram.load() <= kVramLimit + nvn_scaled_vram_bytes());
    json.field("vram_scaled_images_bytes", nvn_scaled_vram_bytes()).field("vram_limit_with_scaled_images_bytes", vram_limit());
    json.field("heap_committed_by_touch_bytes", arena_demand_committed()).field("guest_used_memory_bytes", memory_used_bytes()).end_object();
    json.key("timing").begin_object().field("seconds", seconds).field("limit_seconds", g_run.options.seconds).field("cpu_seconds", cpu).field("time_scale", g_run.options.time_scale_milli / 1000.0);
    if (const double first = g_run.first_present_seconds.load(); first > 0) json.field("first_present_seconds", first);
    json.field("average_cores", seconds > 0 ? cpu / seconds : 0.0).field("guest_threads", thread_count()).end_object();
    aspect_ratio_report(json);
    opening_skip_report(json);
    if (g_run.options.faster_loading) field_loading_report(json);
    // the text-speed enhancement (system/text_speed.h): the speed at the end and the characters the game revealed (each passes its patch point once)
    if (const u64 characters = patch_point_hits(patch_point_index("text_speed_character_cost")))
        json.key("text_speed").begin_object().field("speed", text_speed_name(text_speed_get())).field("characters_revealed", characters).end_object();

    report_watchdog_phase("the guest log");
    log_flush();
    json.key("guest_log").begin_object().field("file", display(g_run.paths.local / "reports" / "guest-log.txt"));
    json.field("bytes", log_bytes_written()).field("dropped_bytes", log_bytes_dropped()).key("last_lines").begin_array();
    for (const std::string& line : log_last_lines(40)) json.value(line);
    json.end_array().end_object();

    if (!g_run.options.selftest.empty()) selftest_report(json);
    json.key("process_start").begin_object();
    json.field("entry_x0", 0).field("entry_x1", "main thread handle").field("nn_init_Start_arguments", "x0 = main thread handle, x1 = main module base, x2 = rtld exception enable, x3 = run initializers, x4 = run finalizers");
    json.field("exceptions_enabled", g_run.exceptions_enabled.load()).end_object();
    json.end_object();

    report_watchdog_phase("the run report file");
    const std::string text = json.text();
    try {
        write_text(g_run.paths.local / "reports" / "run.json", text);
    } catch (...) {
    }
    report_watchdog_phase("standard output");
    std::print("{}", text);
    std::fflush(stdout);
#ifdef TTYD_PROFILE_GENERATE
    __llvm_profile_write_file();
#endif
    if (g_run.options.host) {
        report_watchdog_phase("the play host's exit (a restart starts the game again)");
        g_run.options.host->exiting();
    }
    std::_Exit(end.expected ? 0 : 1);
}

}  // namespace

// The graphics layer presented a frame: the controller takes the state the input script has for the next one. With the frame-rate enhancement the script counts game steps instead
// (run_step_begins), so that one script plays at every rate.
namespace {

// run --guest-scan / --guest-peek: guest memory read after a present (a diagnostic; the guest keeps running, so a hit may be mid-update).
std::string probe_word_line(u64 address, s64 relative, u32 bits) {
    float f;
    std::memcpy(&f, &bits, 4);
    std::string line = std::format("  {:+5d}  {:08x}  {:>14.6g}", relative, bits, f);
    if (address % 8 == 0) {
        u64 q;
        std::memcpy(&q, reinterpret_cast<const void*>(address), 8);
        if (q >= 0x10'0000'0000ull && q < 0x10'0000'0000ull + 0x261'0000ull) line += std::format("   qword main+0x{:x}", q - 0x10'0000'0000ull);
        else if (q >= 0x1'0000'0000ull && q < 0x7f'ffff'ffffull && (q & 7) == 0) line += std::format("   qword 0x{:x}", q);
    }
    return line;
}

void run_guest_probe(const RunOptions::GuestProbe& probe, const fs::path& file) {
    std::string out = std::format("== present {}: {}\n", probe.present, probe.scan ? "scan" : std::format("peek 0x{:x} {} bytes", probe.address, probe.bytes));
    HostRegion region;
    if (!probe.scan) {
        if (host_region(probe.address, region) && region.readable) {
            const u64 end = std::min<u64>(probe.address + probe.bytes, region.base + region.size);
            for (u64 a = probe.address & ~3ull; a + 4 <= end; a += 4) {
                u32 w;
                std::memcpy(&w, reinterpret_cast<const void*>(a), 4);
                out += std::format("0x{:x}{}\n", a, probe_word_line(a, static_cast<s64>(a - probe.address), w));
            }
        } else out += "  not committed or not readable\n";
    } else {
        const u64 count = probe.pattern.size();
        u64 hits = 0, scanned = 0;
        for (u64 at = layout::kArenaBase; at < layout::kArenaEnd;) {
            if (!host_region(at, region)) break;
            const u64 base = region.base, size = region.size;
            at = base + size;
            if (!region.readable || size < count * 4) continue;
            scanned += size;
            const u32* words = reinterpret_cast<const u32*>(base);
            const u64 n = size / 4;
            for (u64 i = 0; i + count <= n && hits < 40; ++i) {
                bool match = true;
                for (u64 k = 0; match && k < count; ++k) {
                    const auto& p = probe.pattern[k];
                    if (p.kind == 0) match = words[i + k] == p.bits;
                    else if (p.kind == 1) {
                        float a, b;
                        std::memcpy(&a, &words[i + k], 4);
                        std::memcpy(&b, &p.bits, 4);
                        match = std::fabs(a - b) <= 1e-4f * std::max(1.0f, std::fabs(b));
                    }
                }
                if (!match) continue;
                ++hits;
                const u64 hit = base + i * 4;
                out += std::format("hit {} at 0x{:x} (region 0x{:x}, {} KiB, protect 0x{:x}, type 0x{:x})\n", hits, hit, base, size / 1024, region.protect, region.type);
                const s64 from = -static_cast<s64>(std::min<u64>(probe.context, i)), to = static_cast<s64>(std::min<u64>(probe.context + count, n - i));
                for (s64 k = from; k < to; ++k) out += std::format("{}\n", probe_word_line(hit + k * 4, k, words[i + k]));
                i += count - 1;
            }
        }
        out += std::format("scanned {} MiB, {} hit(s){}\n", scanned >> 20, hits, hits >= 40 ? " (stopped at 40)" : "");
    }
    try {
        fs::create_directories(file.parent_path());
#ifdef _WIN32
        FILE* f = _wfopen(file.c_str(), L"ab");
#else
        FILE* f = std::fopen(file.c_str(), "ab");
#endif
        if (!f) fail("could not open the output file");
        const size_t written = std::fwrite(out.data(), 1, out.size(), f);
        if (std::fclose(f) != 0 || written != out.size()) fail("could not write the complete probe");
    } catch (const std::exception& e) {
        std::println(stderr, "run: guest probe at present {} failed for {}: {}", probe.present, display(file), e.what());
        return;
    }
    std::println(stderr, "run: guest probe at present {}: written to {}", probe.present, display(file));
}

}  // namespace

void run_presented(u64 presents) {
    if (presents == 1) g_run.first_present_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - g_run.boot_started).count();
    if (!frame_rate_scheduled()) input_script_after_present(presents);
    for (const auto& [present, hz] : g_run.options.frame_rate_at)
        if (present == presents) frame_rate_request(hz);
    for (const auto& [present, preset] : g_run.options.resolution_scale_at)
        if (present == presents) resolution_scale_request(render_resolution(preset).scale(!g_run.options.handheld));
    // run --operation-mode-at: the console is docked or undocked after the present; nn::oe posts OperationModeChanged (30) to a game that asked for it
    for (const auto& [present, docked] : g_run.options.operation_mode_at)
        if (present == presents) {
            oe_set_operation_mode(docked);
            std::println(stderr, "run: operation mode is now {} (present {})", docked ? "docked" : "handheld", presents);
        }
    for (const auto& probe : g_run.options.guest_probes)
        if (probe.present == presents) run_guest_probe(probe, g_run.paths.local / "reports" / "guest-probe.txt");
    // run --aspect-ratio-at: the ratio is requested after the present, through the call ttyd's play host makes when the settings change (the game applies it at its next apply task)
    for (const auto& [present, ratio] : g_run.options.aspect_ratio_at)
        if (present == presents) aspect_ratio_set(ratio);
    // run --anisotropic-filtering-at: the level is set after the present, through the call ttyd's play host makes when the settings change (so the present's own work, and its screenshot, are at the old one)
    for (const auto& [present, level] : g_run.options.anisotropic_filtering_at)
        if (present == presents) {
            vk_recorder_drain_other();  // (with the recording thread the present's items may still be recorded: they are at the old level)
            vk_set_anisotropic_filtering(level);
        }
}

// The game's step `step` (1 is the first, and its state was set before the guest started) is about to run: the controller takes the state the script has for it.
void run_step_begins(u64 step) {
    if (step > 1) input_script_after_present(step - 1);
}

// The graphics layer counted the presents the run asked for (--frames): the run ends here, with the report.
[[noreturn]] void run_end_frames_done(u64 frames) {
    Ending end;
    end.reason = "frames_done";
    end.message = std::format("the game presented {} frame(s), as many as the run asked for", frames);
    end.expected = true;
    finish(end);
}

namespace {

// Days since 1970-01-01 of a civil date (proleptic Gregorian), after Howard Hinnant's algorithm.
s64 days_from_civil(s64 year, s64 month, s64 day) {
    year -= month <= 2;
    const s64 era = (year >= 0 ? year : year - 399) / 400;
    const s64 yoe = year - era * 400;
    const s64 doy = (153 * (month + (month > 2 ? -3 : 9)) + 2) / 5 + day - 1;
    const s64 doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    return era * 146097 + doe - 719468;
}

// "2026-01-02T03:04:05Z", "2026-01-02T03:04:05+09:00" or the same without a zone (UTC): the instant and the offset it was given in.
bool parse_iso_time(const std::string& text, s64& posix, s32& offset) {
    if ((text.size() != 19 && text.size() != 20 && text.size() != 25) || text[4] != '-' || text[7] != '-' || text[10] != 'T' || text[13] != ':' || text[16] != ':') return false;
    auto number = [&](size_t at, size_t length) {
        int value = 0;
        for (size_t i = at; i < at + length; ++i) {
            if (text[i] < '0' || text[i] > '9') return -1;
            value = value * 10 + text[i] - '0';
        }
        return value;
    };
    const int year = number(0,4), month = number(5,2), day = number(8,2), hour = number(11,2), minute = number(14,2), second = number(17,2);
    if (year < 0 || month < 1 || day < 1 || !std::chrono::year_month_day{std::chrono::year(year), std::chrono::month(month), std::chrono::day(day)}.ok() ||
        hour < 0 || hour > 23 || minute < 0 || minute > 59 || second < 0 || second > 59) return false;
    offset = 0;
    if (text.size() == 20 && text[19] != 'Z') return false;
    if (text.size() == 25) {
        const int hours = number(20,2), minutes = number(23,2);
        if ((text[19] != '+' && text[19] != '-') || text[22] != ':' || hours < 0 || hours > 23 || minutes < 0 || minutes > 59) return false;
        offset = (hours * 3600 + minutes * 60) * (text[19] == '-' ? -1 : 1);
    }
    posix = days_from_civil(year, month, day) * 86400 + hour * 3600 + minute * 60 + second - offset;
    return true;
}

// The platform the game runs on: the defaults of platform_config.h, then the run's options, then the files the bindings serve.
void configure_platform(const InstallPaths& paths, const RunOptions& options) {
    PlatformConfig& config = platform_config();
    if (!options.language.empty()) {
        if (language_index(options.language) < 0)
            fail("--language {} is not one of the console's 18 language codes (ja, en-US, fr, de, it, es, zh-CN, ko, nl, pt, ru, zh-TW, en-GB, fr-CA, es-419, zh-Hans, zh-Hant, pt-BR)", options.language);
        config.language = options.language;
    }
    config.docked = !options.handheld;
    config.random_from_host = options.random;
    if (!options.clock.empty()) {
        config.clock_fixed = true;
        if (!parse_iso_time(options.clock, config.clock_posix_seconds, config.clock_utc_offset_seconds)) fail("--clock {} is not an ISO time such as 2026-01-02T03:04:05Z", options.clock);
    }
    config.romfs_root = paths.local / "romfs";
    for (const auto& dir : options.mods) {
        ModEntry mod{.folder = dir, .description = {}};
        mod.inspect(&config.mods);
        if (mod.needs_build) fail("Missing compiled code for {}. Enable the mod and restart through Settings.", dir);
    }
    config.romfs_index = paths.knowledge / "romfs_index.tsv";
    config.supported_target = paths.knowledge / "supported_target.json";
    config.control_nacp = paths.local / "control" / "control.nacp";
    // A headless run keeps its save in data/local/runs/save (its own copy of a console save); play keeps the player's in data/user/save (save_tree.h).
    config.save_dir = options.host ? save_tree_user_dir(paths.local.parent_path() / "user") : paths.local / "runs" / (options.selftest == "platform" ? "selftest-save" : "save");
    if (options.selftest == "platform") {  // the self-test starts from an empty save and never touches the run's own
        std::error_code ignored;
        fs::remove_all(config.save_dir, ignored);
    }
    if (!options.save.empty()) config.save_import = utf8_path(options.save);
    config.control = read_application_control(config.control_nacp);
    fs_start(config);
    time_start();
    if (!options.inputs.empty()) {  // run --inputs <file>: the scripted timeline of the controller (system/input.h)
        const std::vector<u8> bytes = read_file(utf8_path(options.inputs));
        InputScript script;
        std::string error;
        if (!input_script_parse(std::string_view(reinterpret_cast<const char*>(bytes.data()), bytes.size()), script, error)) fail("--inputs {}: {}", options.inputs, error);
        input_script_start(std::move(script));
    }
}

void on_stop(const std::string&) {
    const StopInfo& info = stop_info();
    Ending end;
    end.reason = stop_reason_name(info.reason);
    end.message = stop_reason_text(info.reason);
    end.context = stop_current_context();
    end.address = info.address;
    end.arg = info.arg;
    end.text = info.text;
    finish(end);
}

}  // namespace

int command_run(const InstallPaths& paths, const RunOptions& options, JsonWriter& result) {
    g_run.boot_started = std::chrono::steady_clock::now();  // include platform setup, image mapping and Vulkan in time to first present
    if (!options.headless && !options.host) fail("run needs --headless (windowed play is ttyd's job)");
    if (!options.selftest.empty() && !options.mods.empty()) fail("Self-tests require the original game");
    (void)result;  // the report is written by finish(), which ends the process
    if (!options.selftest.empty() && !selftest_known(options.selftest)) fail("unknown self-test {}: use sync, platform, audio, hang, threads, memory, cpu, graphics or vulkan", options.selftest);
    g_run.paths = paths;
    g_run.options = options;
    const GuestTables& tables = guest_tables();
    tables_install(&tables);
    if (options.selftest.empty() || options.selftest == "platform") configure_platform(paths, options);
    for (size_t i = 0; i < tables.symbol_count; ++i)
        if (std::strcmp(tables.symbols[i].name, kStartSymbol) == 0) g_run.start_function = tables.symbols[i].address;
    if (!g_run.start_function) fail("{} is not exported by the translated modules", kStartSymbol);

    stop_set_hook(on_stop);
    {  // a report that cannot be finished still ends the process, with the minimal report in the run report's own file (report_watchdog.h)
        static const std::string report_path = display(paths.local / "reports" / "run.json");
        report_watchdog_configure(report_path.c_str(), 0, options.headless);
    }
    std::println(stderr, "run: mapping the linked images into the guest arena");
    arena_reserve_or_restart();
    arena_map_images(tables, paths.local / "recompiler", &platform_config().mods);
    arena_install_fault_handler();
    host_fine_timer();
    log_start(paths.local / "reports" / "guest-log.txt");

    KernelConfig config;  // the NPDM's values (knowledge/supported_target.json "npdm"): priority 44, core 0, 1 MiB stack
    kernel_init(config);
    faster_loading_install(options.faster_loading);
    kernel_set_trace(options.trace_svc);
    memory_init(tables);
    if (platform_config().mods.initialize) start_exlaunch(platform_config().mods, tables);
    runtime_entry_set(kEntryStart, rtld_start, "rtld: _start");
    runtime_entry_set(kEntryEnableExceptions, rtld_enable_exceptions, "rtld: enable user exception handler");
    runtime_entry_set(kEntryRunInitializers, rtld_run_initializers, "rtld: run initializers");
    runtime_entry_set(kEntryRunFinalizers, rtld_run_finalizers, "rtld: run finalizers");
    if (options.selftest.empty() || options.selftest == "graphics" || options.selftest == "vulkan") {  // the graphics layer: the entries the game finds by name, and the captures of the frames it presents
        NvnOptions nvn;
        nvn.frames = options.host ? ~u32{0} : options.selftest.empty() ? options.frames : 4;  // the graphics self-test ends with its fourth present; play has no frame limit
        if (options.host) {
            nvn.instance_extensions = options.host->instance_extensions();
            nvn.present = true;
        }
        nvn.capture = options.host ? CaptureMode::Off : options.capture_full ? CaptureMode::Full : options.capture_off ? CaptureMode::Off : CaptureMode::Summary;  // play builds and writes nothing per frame
        nvn.zero_counters = options.zero_counters;
        nvn.selftest = !options.selftest.empty();
        nvn.shader_dir = paths.local / "shaders";
        nvn.faster_loading = options.faster_loading;
        nvn.capture_dir = paths.local / "captures" / "latest";
        nvn.shader_files = paths.knowledge / "shader_files.tsv";
        nvn.romfs_root = paths.local / "romfs";
        nvn.vk_validation = options.vk_validation;
        nvn.vk_validation_mode = options.vk_validation_mode;
        nvn.gpu_sync = options.gpu_sync == "submit"            ? NvnOptions::GpuSync::Submit
                       : options.gpu_sync == "command"         ? NvnOptions::GpuSync::Command
                       : options.gpu_sync == "before-dispatch" ? NvnOptions::GpuSync::BeforeDispatch
                       : options.gpu_sync == "after-dispatch"  ? NvnOptions::GpuSync::AfterDispatch
                                                                : NvnOptions::GpuSync::Off;
        nvn.gpu_sync_from = options.gpu_sync_from;
        nvn.gpu_sync_timeout_ms = options.gpu_sync_timeout_ms;
        nvn.trace_from = options.trace_from;
        nvn.trace_to = options.trace_to;
        nvn.trace_step_from = options.trace_step_from;
        nvn.trace_step_to = options.trace_step_to;
        nvn.screenshot_steps = options.screenshot_steps;
        nvn.trace_stage = options.trace_stage;
        nvn.lifetime_check = options.lifetime_check;
        nvn.nv_diagnostics = options.nv_diagnostics;
        nvn.robust_images = options.robust_images;
        nvn.recorder_priority_above = options.recorder_priority_above;
        nvn.recording_thread = options.recording_thread && options.guest_probes.empty();  // (--guest-scan and --guest-peek read the guest's memory after a present: the recording stays on the game's thread)
        nvn.breadcrumbs = options.breadcrumbs;
        if (options.gpu_split_next != ~0u) {
            nvn.gpu_split_first = options.gpu_split_first;
            nvn.gpu_split_next = options.gpu_split_next;
        }
        nvn.flip_queue = options.flip_queue;
        const RenderResolution& resolution = render_resolution(options.resolution_scale);
        nvn.resolution_scale = resolution.scale(!options.handheld);
        nvn.anisotropic_filtering = options.anisotropic_filtering;
        nvn.anti_aliasing = options.anti_aliasing;
        nvn.fake_display_ms = options.fake_display_ms;
        nvn.gpu_frame_timing = options.gpu_frame_timing;
        nvn.check_recording = options.check_recording;
        nvn.paced = !options.unpaced;
        nvn.present_interval = options.present_interval;
        // Live settings use the step boundary even if the game starts at its native rate.
        const bool live_display = options.host || !options.frame_rate_at.empty() || !options.resolution_scale_at.empty();
        const double hz = options.frame_rate_exact > 0 ? options.frame_rate_exact : options.frame_rate == 0 ? frame_rate_match_display(0.0) : static_cast<double>(options.frame_rate);
        frame_rate_install(hz, options.frame_interpolation, !options.unpaced, live_display, options.benchmark_updates);
        text_speed_set(options.text_speed);
        opening_skip_install(options.skippable_opening);  // the skip prompt and button of the opening movie after a new file (system/opening_skip.h); off: no handler is installed
        aspect_ratio_install(options.aspect_ratio);  // the aspect-ratio enhancement's patch points (system/aspect_ratio.h), with the ratio the game starts in; at 16:9 they change nothing
        nvn.shader_guard = options.shader_guard;
        nvn.shader_guard_dir = paths.local / "shaders-guard";
        nvn.screenshots = options.screenshots;
        std::sort(nvn.screenshots.begin(), nvn.screenshots.end());
        nvn.screenshot_every = options.screenshot_every;
        nvn.screenshot_dir = paths.local / "runs" / "latest" / "frames";
        nvn.dump_targets = options.dump_targets;
        nvn.dump_draws = options.dump_draws;
        nvn.debug_float_targets = options.debug_float_targets;
        nvn.debug_flip_front_face = options.debug_flip_front_face;
        nvn.dump_pixel_x = options.dump_pixel_x;
        nvn.dump_pixel_y = options.dump_pixel_y;
        nvn.probe_stage = options.probe_stage;
        nvn.probe_address = options.probe_address;
        nvn.probe_register = options.probe_register;
        nvn.dump_dir = paths.local / "runs" / "latest" / "targets";
        nvn.crash_file = paths.local / "reports" / "crash-forensics.bin";
        if (options.host) nvn.shader_progress = [host = options.host](u32 done, u32 total) { return host->shader_progress(done, total); };
        nvn.host_memory_available = [] {
            const u64 limit = private_memory_limit();
            return limit - std::min(limit, host_memory_now());
        };
        if (!options.texture_survey.empty()) vk_survey_start(options.texture_survey, paths.local / "runs" / "latest" / "texture-survey.json");  // run --texture-survey (off by default)
        nvn_start(nvn);
        if (options.host) options.host->graphics_ready();
        // run --frame-capture and --perf-capture: the debug captures ttyd takes with F9 and F10, armed for a present (data/local/debug)
        std::string why;
        if (options.frame_capture) {
            FrameCaptureRequest request;
            request.root = paths.local / "debug";
            request.present = options.frame_capture;
            request.deep = options.frame_capture_deep;
            request.vertices = options.frame_capture_vertices;
            request.probe_u = options.frame_probe_u;
            request.probe_v = options.frame_probe_v;
            request.trigger = std::format("run --frame-capture {}", options.frame_capture);
            if (!vk_framecap_request(request, why)) std::println(stderr, "run: no frame capture: {}", why);
        }
        if (options.perf_capture) {
            PerfRequest request;
            request.root = paths.local / "debug";
            request.start_present = options.perf_capture;
            request.frames = options.perf_capture_frames;
            request.complete_updates = options.benchmark_updates;
            request.profile = !options.benchmark_updates || options.benchmark_profile;
            request.trigger = options.benchmark_updates ? std::format("ttyd --benchmark-updates {} {} {}", options.frame_rate, options.perf_capture, options.perf_capture_frames)
                                                        : std::format("run --perf-capture {}:{}", options.perf_capture, options.perf_capture_frames);
            if (!perf_request(request, why)) std::println(stderr, "run: no performance capture: {}", why);
        }
    }

    AudioOptions audio;  // the SDK's renderer, driven natively (bind_audio.cpp); muted, with --capture full it also writes audio.wav
    audio.capture_full = options.capture_full;
    audio.capture_dir = paths.local / "captures" / "latest";
    g_run.started = std::chrono::steady_clock::now();
    time_scale_set(options.time_scale_milli, static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(g_run.started.time_since_epoch()).count()));
    if (options.time_scale_milli != 1000) {
        std::println(stderr, "run: the guest's clock runs {:.2f} times as fast as the host's", options.time_scale_milli / 1000.0);
    }
    audio_start(audio);
    g_run.cpu_at_start = host_process_cpu_seconds();
    const u64 stack_base = memory_alloc_main_stack(config.main_stack_size);
    const u64 entry = options.selftest.empty() ? runtime_entry_address(kEntryStart) : selftest_install(options.selftest);
    if (options.host) options.host->game_starting();
    thread_create_main(entry, stack_base + config.main_stack_size);
    if (options.host) std::println(stderr, "run: started the main thread; playing until the window closes");
    else std::println(stderr, "run: started the main thread; running up to {} s", options.seconds);

    // The coordinator: the guest runs on its own threads; this one watches the clock, the guest's progress, memory and CPU use.
    u64 last_progress = g_progress.load();
    auto last_progress_time = g_run.started;
    double cpu_before = host_process_cpu_seconds();
    auto cpu_before_time = g_run.started;
    int busy_windows = 0;
    auto last_loop = g_run.started;
    constexpr auto kSaveWait = std::chrono::seconds(5);  // the longest a close or restart waits for a save (the console gives an application 15 s)
    bool closing = false, restart = false;               // the player closed the window or asked for a restart, and the game is still writing a save
    std::chrono::steady_clock::time_point closed_at{};
    perf_thread_register(options.host ? "main (window events, coordinator)" : "main (coordinator)");
    for (;;) {
        std::this_thread::sleep_for(std::chrono::milliseconds(closing ? 1 : 5));
        const auto now = std::chrono::steady_clock::now();
        if (now - last_loop > std::chrono::seconds(1)) last_progress_time += now - last_loop;  // this loop did not run either (the PC slept, the process was suspended): the guest is not to blame
        last_loop = now;
        Ending end;
        if (process_exit_state().requested.load(std::memory_order_acquire)) {
            end.reason = "process_exit";
            end.message = "the guest called ExitProcess";
            end.expected = process_exit_state().code.load() == 0;
            finish(end);
        }
        if (options.host && (closing || !options.host->pump())) {
            // A save that is being written is finished first, as on the console. The other checks of this loop still end the run meanwhile.
            const bool saved = oe_exit_allowed();
            bool wait = !saved;
            if (!closing) {
                closing = true;
                closed_at = now;
                restart = options.host->restarting();
            } else if (wait) {
                wait = options.host->pump_closing() && now - closed_at < kSaveWait;
            }
            if (!wait) {
                const auto waited = std::chrono::duration_cast<std::chrono::milliseconds>(now - closed_at).count();
                end.reason = restart ? "restart" : "window_closed";
                end.message = restart ? "the player restarted the game (Restart game): ttyd starts again" : "the player closed the window";
                if (!saved) end.message += std::format(" (a save the game was writing was cut off after {} ms)", waited);
                else if (waited) end.message += std::format(" (the game finished writing its save first, {} ms)", waited);
                end.expected = saved || now - closed_at < kSaveWait;  // a save that never ends is a fault; a second close or a save import is not
                finish(end);
            }
        }
        if (options.seconds != 0 && now - g_run.started > std::chrono::seconds(options.seconds)) {
            end.reason = "timeout";
            end.message = std::format("the run reached its {} s limit without stopping", options.seconds);
            finish(end);
        }
        const u64 progress = g_progress.load();
        if (progress != last_progress) {
            last_progress = progress;
            last_progress_time = now;
        } else if (vk_framecap_busy() || perf_busy()) {
            last_progress_time = now;  // a debug capture slows the frame it records down: not a hang
        } else if (now - last_progress_time > std::chrono::seconds(10)) {
            end.reason = "hang";
            end.message = "no guest thread made progress for 10 s (every thread is blocked or spinning)";
            finish(end);
        }
        u64 vram_now = 0;
        const u64 host_now = host_memory_now(&vram_now);
        if (host_now > private_memory_limit()) {
            end.reason = "memory_limit";
            const u64 limit = private_memory_limit();
            end.message = limit % (u64{1} << 30) == 0 ? std::format("the run's host memory passed {} GiB", limit >> 30) : std::format("the run's host memory passed {} MiB", limit >> 20);
            finish(end);
        }
        if (vram_now > vram_limit()) {
            end.reason = "vram_limit";
            end.message = nvn_scaled_vram_bytes() ? std::format("the run's VRAM use passed {} GiB plus the {} MiB its scaled images (internal resolution) hold", kVramLimit >> 30, nvn_scaled_vram_bytes() >> 20) : std::format("the run's VRAM use passed {} GiB", kVramLimit >> 30);
            finish(end);
        }
        if (now - cpu_before_time >= std::chrono::seconds(1)) {
            const double cpu = host_process_cpu_seconds();
            const double cores = (cpu - cpu_before) / std::chrono::duration<double>(now - cpu_before_time).count();
            busy_windows = cores > 4.0 && !options.host ? busy_windows + 1 : 0;  // play has no CPU limit: the display thread and the audio use cores of their own
            cpu_before = cpu;
            cpu_before_time = now;
            if (busy_windows >= 3) {
                end.reason = "cpu_limit";
                end.message = std::format("the run kept more than 4 cores busy for 3 s (last second: {:.1f} cores)", cores);
                finish(end);
            }
        }
    }
}

#endif

}  // namespace ttyd
