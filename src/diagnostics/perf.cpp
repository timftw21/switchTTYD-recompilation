// The performance capture (perf.h).

#include "diagnostics/perf.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <ctime>
#include <format>
#include <map>
#include <memory>
#include <mutex>
#include <print>
#include <set>
#include <thread>
#include <unordered_map>

#include "common/memory.h"
#include "common/time_scale.h"
#include "cpu/dispatch.h"
#include "graphics/frame_rate.h"
#include "graphics/nvn_census.h"
#include "graphics/nvn_window.h"
#include "graphics/vk_device.h"
#include "graphics/vk_gpu_timing.h"
#include "graphics/vk_resources.h"
#include "system/bindings.h"
#include "system/host.h"
#include "system/kernel.h"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <dbghelp.h>
#include <intrin.h>
#pragma comment(lib, "dbghelp.lib")
#ifndef CREATE_WAITABLE_TIMER_HIGH_RESOLUTION
#define CREATE_WAITABLE_TIMER_HIGH_RESOLUTION 0x00000002
#endif
#endif

namespace ttyd {

std::atomic<bool> g_perf_zones_on{false};

namespace {

using Clock = std::chrono::steady_clock;

struct ZoneDef {
    const char* key;
    const char* name;
    bool waits;
};
constexpr ZoneDef kZoneDefs[kPerfZones] = {
    {"none", "(no zone)", false},
    {"svc", "kernel: supervisor calls", false},
    {"kernel_blocked", "kernel: blocked (locks, condition variables, waits)", true},
    {"kernel_sleep", "kernel: sleeping (svcSleepThread)", true},
    {"nvn_submit", "graphics: command translation (nvnQueueSubmitCommands)", false},
    {"vk_draw", "graphics: draw recording", false},
    {"vk_dispatch", "graphics: dispatch recording", false},
    {"vk_transfer", "graphics: clears, copies and buffer updates", false},
    {"vk_descriptors", "graphics: descriptors and per-stage sets", false},
    {"vk_texture_prepare", "graphics: texture uploads and layout changes", false},
    {"vk_shader_wait", "graphics: waiting for a shader object", true},
    {"vk_queue_submit", "graphics: vkQueueSubmit2", false},
    {"nvn_present", "graphics: present", false},
    {"nvn_acquire_wait", "pacing: waiting for a free window texture (the vblank)", true},
    {"nvn_sync_wait", "graphics: the CPU waiting for the GPU (nvnSyncWait)", true},
    {"nvn_queue_finish", "graphics: the CPU waiting for the GPU (nvnQueueFinish)", true},
    {"nvn_pool_create", "graphics: memory pool creation", false},
    {"fs_open", "files: opening", false},
    {"fs_read", "files: reading", false},
    {"movie", "movie: decoding", false},
    {"audio_mix", "audio: output", false},
    {"display_pass", "display: a pass of the display thread", false},
    {"display_wait", "display: waiting for a frame", true},
    {"display_acquire", "display: waiting for a swap chain image", true},
    {"display_present", "display: vkQueuePresentKHR", true},
    {"completion_wait", "completion: waiting for the GPU", true},
    {"completion_action", "completion: signalling syncs, reports, read-backs", false},
    {"shader_compile", "shaders: making a shader object", false},
    {"capture_work", "the captures' own work", false},
    {"recorder_idle", "recording thread: waiting for an item", true},
    {"recorder_wait", "graphics: waiting for the recording thread (the pass before, a drain)", true},
    {"vk_ring_wait", "graphics: waiting for the GPU to finish the command buffer a ring slot held", true},
};

constexpr const char* kCounterNames[kPerfCounters] = {"fs_opens", "fs_reads", "fs_read_bytes", "shader_objects_queued", "shader_objects_made", "shader_waits", "pools_created", "pool_bytes", "textures_created"};

constexpr u32 kMaxThreads = 192;
constexpr u32 kMaxDepth = 16;

struct ThreadRec {
    std::string name;
    u64 guest_id = 0;
    void* handle = nullptr;
    u32 os_id = 0;
    bool sampled = true;
    std::atomic<bool> alive{true};
    // the zone stack: written by the owner only; the sampler reads `top`
    u32 depth = 0;
    PerfZone stack[kMaxDepth] = {};
    u64 start[kMaxDepth] = {};
    u64 child[kMaxDepth] = {};
    std::atomic<u8> top{0};
    std::atomic<u64> self[kPerfZones], incl[kPerfZones], count[kPerfZones];
    // the sampler's
    u64 last_cycles = 0;
    u32 idle_ticks = 0;
    ThreadRec() {
        for (u32 z = 0; z < kPerfZones; ++z) {
            self[z].store(0);
            incl[z].store(0);
            count[z].store(0);
        }
    }
};

ThreadRec* g_threads[kMaxThreads] = {};
std::atomic<u32> g_thread_count{0};
std::mutex g_register_lock;
thread_local ThreadRec* t_rec = nullptr;
std::atomic<u64> g_window_start{0};  // the capture's window, in ticks: a zone entered before it (a thread that has slept since the last capture) counts from there
std::atomic<u64> g_counters[kPerfCounters];

u64 ticks_now() {
#ifdef _WIN32
    return __rdtsc();
#else
    return static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count());
#endif
}

u64 thread_cycles(const ThreadRec& r) {
#ifdef _WIN32
    ULONG64 cycles = 0;
    if (r.handle && QueryThreadCycleTime(static_cast<HANDLE>(r.handle), &cycles)) return cycles;
#else
    (void)r;
#endif
    return 0;
}

ThreadRec* register_now(const std::string& name, u64 guest_id, bool sampled) {
    if (t_rec) {
        if (!name.empty()) t_rec->name = name;
        t_rec->guest_id = guest_id ? guest_id : t_rec->guest_id;
        t_rec->sampled = sampled;
        return t_rec;
    }
    std::lock_guard lock(g_register_lock);
    const u32 index = g_thread_count.load();
    if (index >= kMaxThreads) return nullptr;
    auto* r = new ThreadRec();
    r->name = name;
    r->guest_id = guest_id;
    r->sampled = sampled;
#ifdef _WIN32
    HANDLE dup = nullptr;
    if (DuplicateHandle(GetCurrentProcess(), GetCurrentThread(), GetCurrentProcess(), &dup, THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT | THREAD_QUERY_INFORMATION, FALSE, 0)) r->handle = dup;
    r->os_id = GetCurrentThreadId();
#endif
    g_threads[index] = r;
    g_thread_count.store(index + 1, std::memory_order_release);
    t_rec = r;
    return r;
}

// ---- the capture ----------------------------------------------------------------------------------------------------------------------------

enum class State : u8 { Idle, Armed, Recording, Analysing };

struct FrameRec {
    u64 present = 0, tsc = 0;
    u64 game_step = 0;
    u32 pass_index = 0;  // the frame-rate enhancement's pass: 0 for a step's update pass, 1 and up for the render-only passes (always 0 with the enhancement off)
    double ms_since_start = 0;
    u32 zone_first = 0, zone_count = 0, cycle_first = 0, cycle_count = 0;
    std::array<u64, kVcCount> vk{};
    std::array<u64, kPerfCounters> perf{};
    u64 private_bytes = 0, vram = 0;
};
struct ZoneDelta {
    u16 thread;
    u8 zone;
    u32 count;
    u64 self, incl;
};
struct CycleDelta {
    u16 thread;
    u64 cycles;
};
struct SampleRec {
    u64 tsc = 0, cycles = 0;
    u32 first = 0;  // into ips
    u16 thread = 0;
    u8 zone = 0, depth = 0;
    bool on_cpu = false, stack = false;
};

struct Capture {
    PerfRequest request;
    fs::path dir;
    u64 first_present = 0, first_step = 0;
    std::string started_at;
    u64 tsc0 = 0, tsc1 = 0;
    Clock::time_point t0{}, t1{}, requested{};
    u64 tsc_requested = 0;
    double ticks_per_ms = 3.0e6;  // calibrated at the start, refined at the end
    double cpu0 = 0, cpu1 = 0;
    MemoryUse mem0, mem1;
    VkVramUse vram0, vram1;
    u64 peak_private = 0, peak_vram = 0;
    u32 presenting_thread = ~0u;
    u32 present_interval = 0;  // the window's present interval at the last present of the window (0: not known): the game's cadence is that many vblanks of the virtual clock (`display_hz`)
    double display_hz = 60.0;  // the virtual clock's rate: 60 Hz, or H Hz with the frame-rate enhancement (frame_rate.h), where every present is at interval 1
    bool enhanced = false;     // the frame-rate enhancement is on
    std::vector<FrameRec> frames;
    std::vector<ZoneDelta> zones;
    std::vector<CycleDelta> cycles;
    std::vector<u64> last_self, last_incl, last_count, last_cycles;
    std::array<u64, kVcCount> last_vk{};
    std::array<u64, kPerfCounters> last_perf{};
    // the sampler
    std::atomic<bool> sampling{false};
    std::thread sampler;
    std::vector<SampleRec> samples;
    std::vector<u64> ips;
    u64 dropped = 0, ticks = 0, suspend_ticks = 0, suspends = 0, suspend_failures = 0;
    u32 threads_at_end = 0;
    u32 frames_joined = 0;  // frames whose costs on the game's threads were taken at the game's own present (GameTotals)
    ~Capture() {
        sampling = false;
        if (sampler.joinable()) sampler.join();
    }
};

std::atomic<State> g_state{State::Idle};
std::mutex g_lock;  // the status, the bundles, the pending capture
std::string g_status;
Clock::time_point g_status_until{};
std::vector<std::string> g_bundles;
std::unique_ptr<Capture> g_cap;  // the presenting thread's while recording
std::atomic<bool> g_stop_requested{false};
std::atomic<u32> g_present_interval{0};  // perf_note_present_interval
std::atomic<double> g_present_display_hz{60.0};
std::atomic<bool> g_present_enhanced{false};
std::mutex g_cap_lock;  // g_cap: the presenting thread's, and the run's end (perf_finish)

void set_status(std::string text, double seconds = 0) {
    std::lock_guard lock(g_lock);
    g_status = std::move(text);
    g_status_until = seconds > 0 ? Clock::now() + std::chrono::milliseconds(static_cast<s64>(seconds * 1000)) : Clock::time_point{};
}

// ---- the sampler (Windows: suspend, copy the stack top, resume, unwind the copy) ----

#ifdef _WIN32
constexpr u64 kCopyBytes = 128 * 1024, kSlackBytes = 64 * 1024;
constexpr u32 kMaxFrames = 48;

inline void rebase(DWORD64& reg, u64 lo, u64 hi, s64 delta) {
    if (reg >= lo && reg < hi) reg = static_cast<DWORD64>(static_cast<s64>(reg) + delta);
}

void rebase_all(CONTEXT& ctx, u64 lo, u64 hi, s64 delta) {
    rebase(ctx.Rsp, lo, hi, delta);
    rebase(ctx.Rbp, lo, hi, delta);
    rebase(ctx.Rbx, lo, hi, delta);
    rebase(ctx.Rsi, lo, hi, delta);
    rebase(ctx.Rdi, lo, hi, delta);
    rebase(ctx.R12, lo, hi, delta);
    rebase(ctx.R13, lo, hi, delta);
    rebase(ctx.R14, lo, hi, delta);
    rebase(ctx.R15, lo, hi, delta);
}

// Unwinds the copied stack: `ctx` is the thread's context with its stack registers pointing into the copy (`lo`..`hi` the original range, `delta` from it to the copy).
// The unwinder reads the copy only; a register restored from it that points into the original stack is moved into the copy before the next step.
u32 unwind_copy(CONTEXT* ctx, u64 lo, u64 hi, s64 delta, u64 copy_lo, u64 copy_hi, u64* out, u32 max) {
    u32 count = 0;
    out[count++] = ctx->Rip;
    __try {
        while (count < max) {
            DWORD64 image_base = 0;
            PRUNTIME_FUNCTION fn = RtlLookupFunctionEntry(ctx->Rip, &image_base, nullptr);
            if (!fn) {  // a leaf function: the return address is at the top of the stack
                if (ctx->Rsp < copy_lo || ctx->Rsp + 8 > copy_hi) break;
                ctx->Rip = *reinterpret_cast<const DWORD64*>(ctx->Rsp);
                ctx->Rsp += 8;
            } else {
                void* handler_data = nullptr;
                DWORD64 establisher = 0;
                RtlVirtualUnwind(UNW_FLAG_NHANDLER, image_base, ctx->Rip, fn, ctx, &handler_data, &establisher, nullptr);
            }
            if (ctx->Rip == 0) break;
            rebase_all(*ctx, lo, hi, delta);
            out[count++] = ctx->Rip;
            if (ctx->Rsp < copy_lo || ctx->Rsp >= copy_hi) break;
        }
    } __except (EXCEPTION_EXECUTE_HANDLER) {
    }
    return count;
}

void sample_tick(Capture& cap, u8* copy) {
    const u64 now = ticks_now();
    const u32 count = g_thread_count.load(std::memory_order_acquire);
    const u64 tick_ticks = static_cast<u64>(cap.ticks_per_ms);
    ++cap.ticks;
    for (u32 i = 0; i < count; ++i) {
        ThreadRec* r = g_threads[i];
        if (!r || !r->sampled || !r->alive.load(std::memory_order_relaxed) || !r->handle || r->os_id == GetCurrentThreadId()) continue;
        if (cap.samples.size() >= cap.samples.capacity()) {
            ++cap.dropped;
            continue;
        }
        SampleRec s;
        s.tsc = now;
        s.thread = static_cast<u16>(i);
        s.zone = r->top.load(std::memory_order_relaxed);
        const u64 cycles = thread_cycles(*r);
        s.cycles = r->last_cycles ? cycles - r->last_cycles : 0;
        r->last_cycles = cycles;
        // On the CPU: its cycle counter moved by a fifth of a tick since the last one. A thread in a waiting zone is not, whatever it did before it entered the zone (the counter lags).
        s.on_cpu = s.cycles > tick_ticks / 5 && !perf_zone_waits(static_cast<PerfZone>(s.zone));
        bool want_stack = !perf_zone_waits(static_cast<PerfZone>(s.zone));
        if (want_stack && !s.on_cpu) want_stack = (++r->idle_ticks % 10) == 0;  // an idle thread's stack (what it waits in) every tenth tick
        if (want_stack && cap.ips.size() + kMaxFrames <= cap.ips.capacity()) {
            HANDLE h = static_cast<HANDLE>(r->handle);
            const u64 before = ticks_now();
            if (SuspendThread(h) == static_cast<DWORD>(-1)) {
                ++cap.suspend_failures;
            } else {
                CONTEXT ctx{};
                ctx.ContextFlags = CONTEXT_CONTROL | CONTEXT_INTEGER;
                u64 n = 0, rsp = 0;
                if (GetThreadContext(h, &ctx)) {
                    rsp = ctx.Rsp;
                    MEMORY_BASIC_INFORMATION mbi{};
                    if (VirtualQuery(reinterpret_cast<void*>(rsp), &mbi, sizeof mbi) && mbi.State == MEM_COMMIT) {
                        const u64 top = reinterpret_cast<u64>(mbi.BaseAddress) + mbi.RegionSize;
                        n = std::min<u64>(top - rsp, kCopyBytes);
                        std::memcpy(copy, reinterpret_cast<const void*>(rsp), n);
                    }
                }
                ResumeThread(h);
                cap.suspend_ticks += ticks_now() - before;
                ++cap.suspends;
                if (n) {
                    std::memset(copy + n, 0, kSlackBytes);
                    const s64 delta = static_cast<s64>(reinterpret_cast<u64>(copy)) - static_cast<s64>(rsp);
                    rebase_all(ctx, rsp, rsp + n, delta);
                    u64 frames[kMaxFrames];
                    const u32 depth = unwind_copy(&ctx, rsp, rsp + n, delta, reinterpret_cast<u64>(copy), reinterpret_cast<u64>(copy) + n, frames, kMaxFrames);
                    s.first = static_cast<u32>(cap.ips.size());
                    s.depth = static_cast<u8>(depth);
                    s.stack = depth > 0;
                    cap.ips.insert(cap.ips.end(), frames, frames + depth);
                }
            }
        }
        cap.samples.push_back(s);
    }
}

void sampler_main(Capture* cap) {
    perf_thread_register("perf sampler", 0, false);
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
    HANDLE timer = CreateWaitableTimerExW(nullptr, nullptr, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS);
    std::vector<u8> copy(kCopyBytes + kSlackBytes);
    while (cap->sampling.load(std::memory_order_acquire)) {
        if (timer) {
            LARGE_INTEGER due;
            due.QuadPart = -10000;  // 1 ms
            SetWaitableTimer(timer, &due, 0, nullptr, nullptr, FALSE);
            WaitForSingleObject(timer, 20);
        } else {
            Sleep(1);
        }
        sample_tick(*cap, copy.data());
    }
    if (timer) CloseHandle(timer);
}
#endif

// ---- recording ----

// The totals of the game's threads as they were at each of the game's own presents. With the recording thread, perf_present runs when the recorder reaches a present, and by then the game's thread
// is in its next pass (an update starts while the recorder is still on the render-only pass before it): read there, the start of the update was counted as the pass before. The game's
// thread fills a slot before it queues the present, so the recorder finds the present's slot full, and it is at most one present behind the slot being written.
struct GameTotals {
    std::atomic<u64> present{0};  // the present the slot is of; 0 while it is written
    std::array<bool, kMaxThreads> taken{};
    std::array<u64, kMaxThreads> cycles{};
    std::array<std::array<u64, kPerfZones>, kMaxThreads> self{}, incl{}, count{};
};
using GameTotalsRing = std::array<GameTotals, 4>;
std::atomic<GameTotalsRing*> g_game_totals{nullptr};  // made by the first request of a capture (600 KB) and kept
std::atomic<u64> g_game_totals_from{0};               // the first present a waiting capture needs them of

void take_game_totals(u64 frame) {
    GameTotalsRing* ring = g_game_totals.load(std::memory_order_acquire);
    if (!ring) return;
    GameTotals& s = (*ring)[frame % ring->size()];
    s.present.store(0, std::memory_order_release);
    const u32 count = g_thread_count.load(std::memory_order_acquire);
    for (u32 i = 0; i < kMaxThreads; ++i) {
        const ThreadRec* r = i < count ? g_threads[i] : nullptr;
        s.taken[i] = r && r->guest_id;
        if (!s.taken[i]) continue;
        for (u32 z = 1; z < kPerfZones; ++z) {
            s.self[i][z] = r->self[z].load(std::memory_order_relaxed);
            s.incl[i][z] = r->incl[z].load(std::memory_order_relaxed);
            s.count[i][z] = r->count[z].load(std::memory_order_relaxed);
        }
        s.cycles[i] = thread_cycles(*r);
    }
    s.present.store(frame, std::memory_order_release);
}

const GameTotals* game_totals_of(u64 frame) {
    const GameTotalsRing* ring = g_game_totals.load(std::memory_order_acquire);
    if (!ring || !frame) return nullptr;
    const GameTotals& s = (*ring)[frame % ring->size()];
    return s.present.load(std::memory_order_acquire) == frame ? &s : nullptr;
}

// Whether the thread that runs perf_present is the game's (no recording thread): what it reads is then of its own present.
bool on_game_thread() { return t_rec && t_rec->guest_id; }

// What each thread did since the last call: the game's threads up to the game's present `frame`, the others up to now.
void snapshot_zones(Capture& cap, u64 frame, bool emit) {
    const GameTotals* game = on_game_thread() ? nullptr : game_totals_of(frame);
    if (game && emit) ++cap.frames_joined;
    const u32 count = g_thread_count.load(std::memory_order_acquire);
    for (u32 i = 0; i < count; ++i) {
        ThreadRec* r = g_threads[i];
        if (!r) continue;
        const bool joined = game && game->taken[i];
        for (u32 z = 1; z < kPerfZones; ++z) {
            const size_t at = size_t{i} * kPerfZones + z;
            const u64 self = joined ? game->self[i][z] : r->self[z].load(std::memory_order_relaxed), incl = joined ? game->incl[i][z] : r->incl[z].load(std::memory_order_relaxed),
                      n = joined ? game->count[i][z] : r->count[z].load(std::memory_order_relaxed);
            if (n < cap.last_count[at] || self < cap.last_self[at] || incl < cap.last_incl[at]) continue;  // the recorder started within the window: the last totals are later than the game's present
            if (emit && (n != cap.last_count[at] || self != cap.last_self[at]))
                cap.zones.push_back({static_cast<u16>(i), static_cast<u8>(z), static_cast<u32>(n - cap.last_count[at]), self - cap.last_self[at], incl - cap.last_incl[at]});
            cap.last_self[at] = self;
            cap.last_incl[at] = incl;
            cap.last_count[at] = n;
        }
        const u64 cycles = joined ? game->cycles[i] : thread_cycles(*r);
        if (cycles < cap.last_cycles[i]) continue;
        if (emit && cycles > cap.last_cycles[i] && cap.last_cycles[i] != 0) cap.cycles.push_back({static_cast<u16>(i), cycles - cap.last_cycles[i]});
        cap.last_cycles[i] = cycles;
    }
}

void begin_window(Capture& cap, u64 frame) {
    cap.first_present = frame + 1;
    cap.first_step = frame_rate_on() ? frame_rate_step_number() + 1 : cap.first_present;
    cap.t0 = Clock::now();
    cap.tsc0 = ticks_now();
    const double ms = std::chrono::duration<double, std::milli>(cap.t0 - cap.requested).count();
    if (ms > 2.0) cap.ticks_per_ms = static_cast<double>(cap.tsc0 - cap.tsc_requested) / ms;
    cap.started_at = local_time_text();
    cap.dir = cap.request.root / capture_folder_name("perf", cap.first_present);
    cap.cpu0 = host_process_cpu_seconds();
    cap.mem0 = memory_use();
    cap.vram0 = vk_ready() ? vk_vram_use() : VkVramUse{};
    cap.presenting_thread = ~0u;
    for (u32 i = 0; i < g_thread_count.load(); ++i)
        if (g_threads[i] == t_rec) cap.presenting_thread = i;
    cap.last_self.assign(size_t{kMaxThreads} * kPerfZones, 0);
    cap.last_incl.assign(size_t{kMaxThreads} * kPerfZones, 0);
    cap.last_count.assign(size_t{kMaxThreads} * kPerfZones, 0);
    cap.last_cycles.assign(kMaxThreads, 0);
    snapshot_zones(cap, frame, false);
    g_window_start.store(cap.tsc0, std::memory_order_relaxed);
    for (u32 id = 0; id < kVcCount; ++id) cap.last_vk[id] = vk_counter(static_cast<VkCounterId>(id));
    for (u32 c = 0; c < kPerfCounters; ++c) cap.last_perf[c] = g_counters[c].load(std::memory_order_relaxed);
    if (!cap.request.profile) {
        vk_gpu_frame_timing_enable(true);
        cap.t0 = Clock::now();
        cap.tsc0 = ticks_now();
        return;
    }
    nvn_census_begin(cap.first_present, cap.request.frames);  // the NVN calls of each present of the window, by thread (before the zones are on: the threads count while they are)
    g_perf_zones_on.store(true, std::memory_order_release);
    vk_gpu_timing_enable(true);
#ifdef _WIN32
    cap.sampling = true;
    cap.sampler = std::thread(sampler_main, &cap);
#endif
}

void record_frame(Capture& cap, u64 frame) {
    FrameRec f;
    f.present = frame;
    f.game_step = frame_rate_on() ? frame_rate_step_number() : frame;
    f.pass_index = frame_rate_on() ? frame_rate_pass_index() : 0;  // perf_present runs inside the present, before the render task returns and the next pass is chosen
    f.tsc = ticks_now();
    f.ms_since_start = std::chrono::duration<double, std::milli>(Clock::now() - cap.t0).count();
    f.zone_first = static_cast<u32>(cap.zones.size());
    f.cycle_first = static_cast<u32>(cap.cycles.size());
    snapshot_zones(cap, frame, true);
    f.zone_count = static_cast<u32>(cap.zones.size()) - f.zone_first;
    f.cycle_count = static_cast<u32>(cap.cycles.size()) - f.cycle_first;
    for (u32 id = 0; id < kVcCount; ++id) {
        const u64 now = vk_counter(static_cast<VkCounterId>(id));
        f.vk[id] = now - cap.last_vk[id];
        cap.last_vk[id] = now;
    }
    for (u32 c = 0; c < kPerfCounters; ++c) {
        const u64 now = g_counters[c].load(std::memory_order_relaxed);
        f.perf[c] = now - cap.last_perf[c];
        cap.last_perf[c] = now;
    }
    if (cap.frames.size() % 10 == 0) {
        f.private_bytes = memory_use().private_bytes;
        f.vram = vk_vram_use().used;
        cap.peak_private = std::max(cap.peak_private, f.private_bytes);
        cap.peak_vram = std::max(cap.peak_vram, f.vram);
    }
    cap.frames.push_back(f);
    if (cap.request.profile) nvn_census_present(frame, f.pass_index);
}

void analyse(std::unique_ptr<Capture> cap);

void end_window() {
    Capture& cap = *g_cap;
    g_perf_zones_on.store(false, std::memory_order_release);
    if (cap.request.profile) {
        nvn_census_end();
        vk_gpu_timing_enable(false);
    } else {
        vk_gpu_frame_timing_enable(false);
    }
    cap.sampling = false;
    if (cap.sampler.joinable()) cap.sampler.join();
    cap.t1 = Clock::now();
    cap.tsc1 = ticks_now();
    const double ms = std::chrono::duration<double, std::milli>(cap.t1 - cap.t0).count();
    if (ms > 50) cap.ticks_per_ms = static_cast<double>(cap.tsc1 - cap.tsc0) / ms;
    cap.cpu1 = host_process_cpu_seconds();
    cap.mem1 = memory_use();
    cap.vram1 = vk_ready() ? vk_vram_use() : VkVramUse{};
    cap.threads_at_end = g_thread_count.load();
    g_stop_requested = false;
    g_state = State::Analysing;
    set_status("analysing");
    std::thread([c = std::move(g_cap)]() mutable { analyse(std::move(c)); }).detach();
}

// ---- the analysis ---------------------------------------------------------------------------------------------------------------------------

enum class FnKind : u8 { GuestMain, GuestSdk, GuestOther, Runtime, Driver, Os, Library, Unknown };

struct FnInfo {
    std::string name;    // short: no parameters
    std::string module;  // "main", "sdk", "ttyd.exe", "ntdll.dll", ...
    std::string file;    // the runtime's source file (relative), when known
    std::string system;  // the system a sample whose innermost frame this is is counted under
    FnKind kind = FnKind::Unknown;
    u64 guest = 0;
};

std::string short_name(std::string name) {
    // the parameters and the return type of a demangled C++ name go: "ttyd::(anonymous namespace)::foo(...)" -> "ttyd::foo"
    if (const size_t paren = name.find('('); paren != std::string::npos && paren > 0) name.resize(paren);
    for (const char* noise : {"(anonymous namespace)::", "`anonymous namespace'::"})
        for (size_t at; (at = name.find(noise)) != std::string::npos;) name.erase(at, std::strlen(noise));
    if (name.size() > 160) name = name.substr(0, 157) + "...";
    return name;
}

std::string sdk_family(const std::string& readable) {
    std::string name = readable;
    if (const size_t paren = name.find('('); paren != std::string::npos) name.resize(paren);
    std::vector<std::string> parts;
    size_t at = 0;
    while (at < name.size() && parts.size() < 3) {
        const size_t next = name.find("::", at);
        parts.push_back(name.substr(at, next == std::string::npos ? std::string::npos : next - at));
        if (next == std::string::npos) break;
        at = next + 2;
    }
    if (parts.size() >= 2 && (parts[0] == "nn" || parts[0] == "nw" || parts[0] == "nvn" || parts[0] == "std")) return "SDK " + parts[0] + "::" + parts[1];
    if (!parts.empty() && parts.size() >= 2) return "SDK " + parts[0];
    return "SDK (C library and unnamed)";
}

std::string system_of_file(const std::string& file, const std::string& name) {
    auto has = [&](const char* text) { return file.find(text) != std::string::npos; };
    if (has("graphics/vk_framecap") || has("graphics/vk_dump") || has("diagnostics/")) return "the captures' own work";
    if (has("graphics/vk_") || has("third_party/vma") || has("third_party\\vma")) return "graphics: Vulkan back end (runtime)";
    if (has("graphics/nvn_") || has("graphics/capture")) return "graphics: NVN front end (runtime)";
    if (has("graphics/shader") || has("graphics/spirv")) return "shaders (runtime)";
    if (has("system/bind_audio") || has("audio/") || has("ui/audio")) return "audio (runtime)";
    if (has("system/bind_fs") || has("install/romfs")) return "files (runtime)";
    if (has("system/bind_movie") || has("system/movie")) return "movie (runtime)";
    if (has("system/kernel") || has("system/sync") || has("system/threads") || has("system/host") || has("system/memory")) return "kernel layer (runtime)";
    if (has("system/bind_fiber")) return "fibers (runtime)";
    if (has("system/")) return "other nn:: bindings (runtime)";
    if (has("cpu/runtime") || has("cpu/guest")) return "CPU helpers (runtime)";
    if (has("cpu/dispatch")) return "indirect calls (dispatch)";
    if (has("ui/") || has("imgui")) return "display and settings UI";
    if (name.find("ttyd::") != std::string::npos) return "runtime (other)";
    return "runtime (other)";
}

// The kernel calls a waiting thread sits in (the innermost frame of its stack): the thread is off the CPU.
bool is_wait_call(const std::string& name) {
    for (const char* w : {"ntdll.dll!NtWait", "ntdll.dll!ZwWait", "ntdll.dll!NtDelayExecution", "ntdll.dll!ZwDelayExecution", "ntdll.dll!NtRemoveIoCompletion", "ntdll.dll!ZwRemoveIoCompletion",
                          "ntdll.dll!NtWaitForAlertByThreadId", "ntdll.dll!ZwWaitForAlertByThreadId", "ntdll.dll!NtSignalAndWaitForSingleObject", "win32u.dll!NtUserMsgWaitForMultipleObjectsEx",
                          "ntdll.dll!NtUserWaitMessage"})
        if (name.starts_with(w)) return true;
    return false;
}

std::string lower(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

#ifdef _WIN32
std::string utf8_of(const wchar_t* text) {
    if (!text || !*text) return {};
    const int n = WideCharToMultiByte(CP_UTF8, 0, text, -1, nullptr, 0, nullptr, nullptr);
    std::string out(static_cast<size_t>(std::max(n - 1, 0)), '\0');
    WideCharToMultiByte(CP_UTF8, 0, text, -1, out.data(), n, nullptr, nullptr);
    return out;
}

// The primary function of an unwind entry (a chained entry belongs to the function it continues).
u64 primary_begin(PRUNTIME_FUNCTION fn, u64 base) {
    for (int guard = 0; guard < 8; ++guard) {
        const u8* info = reinterpret_cast<const u8*>(base + fn->UnwindData);
        if (!((info[0] >> 3) & UNW_FLAG_CHAININFO)) break;
        const u32 codes = info[2];
        fn = reinterpret_cast<PRUNTIME_FUNCTION>(const_cast<u8*>(info + 4 + ((codes + 1) & ~1u) * 2));
    }
    return base + fn->BeginAddress;
}

struct Symbolizer {
    HANDLE process = GetCurrentProcess();
    bool ok = false;
    u64 own_base = reinterpret_cast<u64>(GetModuleHandleW(nullptr));
    std::vector<std::pair<u64, u64>> generated;  // host function -> guest address, sorted
    std::unordered_map<u64, u32> by_key;
    std::vector<FnInfo> fns;
    double seconds = 0;

    Symbolizer() {
        const auto start = Clock::now();
        if (const GuestTables* t = tables_installed()) {
            for (size_t p = 0; p < t->part_count; ++p)
                for (size_t i = 0; i < t->parts[p].count; ++i) generated.emplace_back(reinterpret_cast<u64>(t->parts[p].entries[i].fn), t->parts[p].entries[i].address);
            std::sort(generated.begin(), generated.end());
        }
        wchar_t exe[MAX_PATH] = {};
        GetModuleFileNameW(nullptr, exe, MAX_PATH);
        std::wstring dir = exe;
        if (const size_t slash = dir.find_last_of(L"\\/"); slash != std::wstring::npos) dir.resize(slash);
        DWORD options = SYMOPT_UNDNAME | SYMOPT_DEFERRED_LOADS | SYMOPT_NO_PROMPTS | SYMOPT_FAIL_CRITICAL_ERRORS | SYMOPT_LOAD_LINES;
#ifdef SYMOPT_IGNORE_NT_SYMPATH
        options |= SYMOPT_IGNORE_NT_SYMPATH;  // never the symbol server or the environment's path: the executable's own folder only
#endif
#ifdef SYMOPT_DISABLE_SYMSRV_AUTODETECTION
        options |= SYMOPT_DISABLE_SYMSRV_AUTODETECTION;
#endif
        SymSetOptions(options);
        ok = SymInitializeW(process, dir.c_str(), TRUE) != FALSE;
        seconds = std::chrono::duration<double>(Clock::now() - start).count();
    }
    ~Symbolizer() {
        if (ok) SymCleanup(process);
    }

    std::string dbghelp_name(u64 address, std::string* file) {
        if (!ok) return {};
        alignas(SYMBOL_INFOW) char buffer[sizeof(SYMBOL_INFOW) + 1024 * sizeof(wchar_t)] = {};
        auto* info = reinterpret_cast<SYMBOL_INFOW*>(buffer);
        info->SizeOfStruct = sizeof(SYMBOL_INFOW);
        info->MaxNameLen = 1023;
        DWORD64 displacement = 0;
        std::string name;
        if (SymFromAddrW(process, address, &displacement, info)) name = utf8_of(info->Name);
        if (file) {
            IMAGEHLP_LINEW64 line{};
            line.SizeOfStruct = sizeof line;
            DWORD line_displacement = 0;
            if (SymGetLineFromAddrW64(process, address, &line_displacement, &line)) {
                std::string path = utf8_of(line.FileName);
                for (char& c : path)
                    if (c == '\\') c = '/';
                for (const char* root : {"/src/", "/third_party/"})
                    if (const size_t at = path.rfind(root); at != std::string::npos) {
                        path = path.substr(at + 1);
                        break;
                    }
                *file = path;
            }
        }
        return name;
    }

    u32 resolve(u64 ip) {
        DWORD64 base = 0;
        PRUNTIME_FUNCTION rf = RtlLookupFunctionEntry(ip, &base, nullptr);
        const u64 key = rf ? primary_begin(rf, base) : ip;
        if (const auto it = by_key.find(key); it != by_key.end()) return it->second;
        FnInfo f;
        HMODULE module = nullptr;
        GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, reinterpret_cast<LPCWSTR>(ip), &module);
        const u64 module_base = reinterpret_cast<u64>(module);
        if (module_base == own_base && module_base) {
            const auto g = std::lower_bound(generated.begin(), generated.end(), std::make_pair(key, u64{0}));
            if (rf && g != generated.end() && g->first == key) {
                const u64 guest = g->second & ~kOriginalAlias;
                f.guest = guest;
                const GuestModuleInfo* m = module_at(guest);
                f.module = m ? m->name : "guest";
                u64 offset = 0;
                const char* symbol = symbol_at(guest, &offset);
                const std::string plain = std::format("{}_{:08x}", f.module, m ? guest - m->base : guest);
                if (symbol && offset == 0) {
                    const std::string readable = symbol_readable(symbol);
                    f.name = short_name(readable) + " [" + plain + "]";
                    f.system = f.module == "main" ? "game code (main)" : sdk_family(readable);
                } else {
                    f.name = plain;
                    f.system = f.module == "main" ? "game code (main)" : f.module == "sdk" ? "SDK (unnamed)" : "guest code";
                }
                f.kind = f.module == "main" ? FnKind::GuestMain : f.module == "sdk" ? FnKind::GuestSdk : FnKind::GuestOther;
            } else {
                f.module = "ttyd";
                f.name = short_name(dbghelp_name(key, &f.file));
                if (f.name.empty()) f.name = std::format("ttyd+0x{:x}", key - module_base);
                f.system = system_of_file(f.file, f.name);
                f.kind = FnKind::Runtime;
            }
        } else if (module_base) {
            wchar_t path[MAX_PATH] = {};
            GetModuleFileNameW(module, path, MAX_PATH);
            std::string file = utf8_of(path);
            if (const size_t slash = file.find_last_of("\\/"); slash != std::string::npos) file = file.substr(slash + 1);
            f.module = file;
            const std::string lowered = lower(file);
            const std::string symbol = short_name(dbghelp_name(rf ? key : ip, nullptr));
            f.name = symbol.empty() ? std::format("{}+0x{:x}", file, (rf ? key : ip) - module_base) : file + "!" + symbol;
            if (lowered.starts_with("nv") || lowered.starts_with("vulkan-1") || lowered.starts_with("amd") || lowered.starts_with("igvk")) {
                f.kind = FnKind::Driver;
                f.system = "GPU driver";
            } else if (lowered == "ntdll.dll" || lowered == "kernel32.dll" || lowered == "kernelbase.dll" || lowered == "win32u.dll" || lowered == "user32.dll" || lowered == "gdi32.dll") {
                f.kind = FnKind::Os;
                f.system = "operating system";
            } else {
                f.kind = FnKind::Library;
                f.system = lowered.starts_with("sdl3") ? "SDL" : lowered.starts_with("ucrt") || lowered.starts_with("msvcp") || lowered.starts_with("vcruntime") ? "C runtime" : "library " + file;
            }
        } else {
            f.module = "?";
            f.name = std::format("0x{:x}", ip);
            f.system = "unknown code";
        }
        const u32 index = static_cast<u32>(fns.size());
        fns.push_back(std::move(f));
        by_key.emplace(key, index);
        return index;
    }
};
#endif

double percentile(std::vector<double> v, double q) {
    if (v.empty()) return 0;
    std::sort(v.begin(), v.end());
    return v[std::min(v.size() - 1, static_cast<size_t>(q * static_cast<double>(v.size())))];
}

// The interval over which a frame is a hitch, by kind (0: an update pass, and every frame with the enhancement off; 1: a render-only pass): half as long again as the kind's median, and 5 ms more. An
// update pass takes longer than a render-only pass by design. (Not of the window's first frame, a partial interval.)
std::array<double, 2> hitch_limits(const std::vector<double>& intervals, const std::vector<u8>& kinds) {
    std::array<std::vector<double>, 2> of;
    for (size_t f = 1; f < intervals.size(); ++f) of[kinds[f]].push_back(intervals[f]);
    std::array<double, 2> limits{};
    for (u32 k = 0; k < 2; ++k) {
        const double median = percentile(of[k], 0.5);
        limits[k] = std::max(median * 1.5, median + 5.0);
    }
    return limits;
}

// Whether time in the zone can be what made a frame of `interval_ms` long. A zone's time is added when it ends, so a thread that slept through several frames and woke in this one shows its
// whole sleep here: a wait as long as the frame began before it.
bool can_cause(PerfZone zone, double ms, double interval_ms) { return !perf_zone_waits(zone) || ms < interval_ms; }

double mean_of(const std::vector<double>& v) {
    if (v.empty()) return 0;
    double s = 0;
    for (const double x : v) s += x;
    return s / static_cast<double>(v.size());
}

struct Count {
    u64 self = 0, incl = 0;
};

void analyse(std::unique_ptr<Capture> owned) {
    perf_thread_register("perf analysis", 0, false);
    Capture& cap = *owned;
    PerfScope zone(PerfZone::CaptureWork);
    try {
        const auto analysis_start = Clock::now();
        // the GPU's results of the window's last frames arrive a little later
        for (int i = 0; i < 300 && !vk_gpu_timing_settled(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(10));
        std::error_code ignored;
        fs::create_directories(cap.dir, ignored);
        const double tpm = cap.ticks_per_ms;
        const u32 nthreads = std::min<u32>(cap.threads_at_end, kMaxThreads);
        const u32 nframes = static_cast<u32>(cap.frames.size());
        if (!nframes) fail("performance capture ended before a frame was recorded");
        if (cap.request.complete_updates) {
            if (nframes != cap.request.frames || cap.first_present != cap.request.start_present) fail("incomplete benchmark window");
            for (u32 f = 0; f < nframes; ++f) {
                const auto& frame = cap.frames[f];
                if (frame.pass_index || frame.present != cap.first_present + f || frame.game_step != cap.first_step + f)
                    fail("benchmark requires consecutive full updates, interrupted at present {}", frame.present);
            }
        }
        const double window_ms = std::chrono::duration<double, std::milli>(cap.t1 - cap.t0).count();

        // threads: names
        std::vector<std::string> names(nthreads);
        for (u32 i = 0; i < nthreads; ++i) {
            const ThreadRec* r = g_threads[i];
            if (!r) continue;
            std::string name = r->name;
            if (r->guest_id) {
                const std::string guest = perf_guest_thread_name(r->guest_id);
                name = std::format("guest {} {}", r->guest_id, guest.empty() ? std::string("(unnamed)") : "\"" + guest + "\"");
            }
            names[i] = name.empty() ? std::format("thread {}", r->os_id) : name;
        }
        // frames: intervals, per-thread busy, per-zone time
        std::vector<double> intervals;
        std::vector<std::vector<double>> busy(nthreads, std::vector<double>(nframes, 0.0));
        std::vector<std::vector<std::vector<double>>> zone_ms(nthreads, std::vector<std::vector<double>>(kPerfZones));
        std::vector<std::array<double, kPerfZones>> zone_total(nthreads);
        std::vector<std::array<u64, kPerfZones>> zone_calls(nthreads);
        for (auto& z : zone_total) z.fill(0);
        for (auto& z : zone_calls) z.fill(0);
        for (u32 f = 0; f < nframes; ++f) {
            const FrameRec& fr = cap.frames[f];
            intervals.push_back(f == 0 ? fr.ms_since_start : fr.ms_since_start - cap.frames[f - 1].ms_since_start);
            for (u32 k = 0; k < fr.cycle_count; ++k) {
                const CycleDelta& d = cap.cycles[fr.cycle_first + k];
                if (d.thread < nthreads) busy[d.thread][f] = static_cast<double>(d.cycles) / tpm;
            }
            for (u32 k = 0; k < fr.zone_count; ++k) {
                const ZoneDelta& d = cap.zones[fr.zone_first + k];
                if (d.thread >= nthreads) continue;
                auto& series = zone_ms[d.thread][d.zone];
                series.resize(nframes, 0.0);
                series[f] += static_cast<double>(d.self) / tpm;
                zone_total[d.thread][d.zone] += static_cast<double>(d.self) / tpm;
                zone_calls[d.thread][d.zone] += d.count;
            }
        }
        const double median_interval = percentile(intervals, 0.5);
        const double target = perf_cadence_ms(cap.present_interval, median_interval, time_scale_milli(), cap.display_hz);  // the game's own cadence (perf.h)
        // GPU
        std::map<u64, VkGpuFrameTime> gpu;
        for (const VkGpuFrameTime& g : cap.request.profile ? vk_gpu_timing_frames() : vk_gpu_buffer_times())
            if (g.frame >= cap.first_present && g.frame < cap.first_present + nframes) gpu[g.frame] = g;
        std::vector<double> gpu_busy, gpu_span;
        for (const auto& [frame, g] : gpu) {
            gpu_busy.push_back(g.busy_ms);
            gpu_span.push_back(g.span_ms);
        }
        // when each present's flip copy completed against the start of its slot (nvn_window.h: the paced frame-rate enhancement only; the lags arrive after the presents, so they are joined by present
        // number from the window's ring here, waiting for the last few)
        std::vector<double> ready_lag;
        FlipReadiness ready;
        if (cap.enhanced && frame_rate_paced()) ready = nvn_flip_readiness_window(cap.first_present, nframes, &ready_lag);
        // samples
        struct ThreadSamples {
            u64 total = 0, on_cpu = 0, stacks = 0;
            std::map<u8, u64> waits;        // off-CPU by zone
            std::map<std::string, u64> systems;  // on-CPU by system
            std::unordered_map<u32, Count> fns;
            std::map<std::pair<u32, u32>, u64> waiting_in;  // off the CPU outside a waiting zone: (the innermost frame of our own or the game's code, its caller) -> weighted samples
        };
        std::vector<ThreadSamples> ts(nthreads);
        std::map<std::string, u64> systems_all;
        std::unordered_map<u32, Count> fns_all;
        std::map<std::string, u64> folded;
        std::map<u32, std::map<u32, u64>> callers;  // function -> caller -> samples
        double symbolize_seconds = 0;
        std::vector<FnInfo> fns;
        std::vector<u32> leaf_of(cap.samples.size(), ~0u);  // per sample: the innermost function of an on-CPU stack
#ifdef _WIN32
        {
            set_status("analysing: naming functions");
            Symbolizer sym;
            symbolize_seconds = sym.seconds;
            std::vector<u32> resolved;
            for (size_t index = 0; index < cap.samples.size(); ++index) {
                const SampleRec& s = cap.samples[index];
                if (s.thread >= nthreads) continue;
                ThreadSamples& t = ts[s.thread];
                ++t.total;
                if (!s.on_cpu) {
                    if (perf_zone_waits(static_cast<PerfZone>(s.zone)) || !s.stack) ++t.waits[s.zone];
                    else ++t.waits[0];
                }
                if (!s.stack) {
                    if (s.on_cpu) {
                        const std::string system = s.zone ? kZoneDefs[s.zone].name : "(no stack)";
                        ++t.systems[system];
                        ++systems_all[system];
                        ++t.on_cpu;
                    }
                    continue;
                }
                ++t.stacks;
                resolved.clear();
                for (u32 k = 0; k < s.depth; ++k) resolved.push_back(sym.resolve(cap.ips[s.first + k] - (k ? 1 : 0)));  // a return address names the call's function: one byte back
                // a stack whose innermost frame is a wait in the kernel waits, whatever its counter says (it may have run until a moment ago)
                const bool in_wait = !resolved.empty() && is_wait_call(sym.fns[resolved[0]].name);
                if (!s.on_cpu || in_wait) {
                    if (s.on_cpu) ++t.waits[0];  // the counter moved, but the thread waits now
                    // an idle thread's stack: what it waits in (an idle thread's stack is taken every tenth tick)
                    std::string line = names[s.thread] + ";(waiting)";
                    for (size_t k = resolved.size(); k-- > 0;) line += ";" + sym.fns[resolved[k]].name;
                    folded[line] += s.on_cpu ? 1 : 10;
                    if (s.zone != 0 && !perf_zone_waits(static_cast<PerfZone>(s.zone))) {  // off the CPU inside a zone that works (a wait the zones do not name): the innermost frame that is not the system's or the driver's
                        for (size_t k = 0; k < resolved.size(); ++k) {
                            const FnKind kind = sym.fns[resolved[k]].kind;
                            if (kind == FnKind::Os || kind == FnKind::Driver || kind == FnKind::Library) continue;
                            t.waiting_in[{resolved[k], k + 1 < resolved.size() ? resolved[k + 1] : ~0u}] += s.on_cpu ? 1 : 10;
                            break;
                        }
                    }
                    continue;
                }
                ++t.on_cpu;
                leaf_of[index] = resolved[0];
                const FnInfo& leaf = sym.fns[resolved[0]];
                const std::string system = s.zone && !kZoneDefs[s.zone].waits ? std::string(kZoneDefs[s.zone].name) : leaf.system;
                ++t.systems[system];
                ++systems_all[system];
                std::set<u32> seen;
                for (size_t k = 0; k < resolved.size(); ++k) {
                    const u32 fn = resolved[k];
                    if (k == 0) {
                        ++t.fns[fn].self;
                        ++fns_all[fn].self;
                    }
                    if (seen.insert(fn).second) {
                        ++t.fns[fn].incl;
                        ++fns_all[fn].incl;
                    }
                    if (k + 1 < resolved.size() && k < 8) ++callers[fn][resolved[k + 1]];
                }
                std::string line = names[s.thread];
                if (s.zone) line += std::string(";[") + kZoneDefs[s.zone].key + "]";
                for (size_t k = resolved.size(); k-- > 0;) line += ";" + sym.fns[resolved[k]].name;
                ++folded[line];
            }
            fns = sym.fns;
        }
#endif
        const double sample_ms = cap.ticks ? window_ms / static_cast<double>(cap.ticks) : 1.0;
        auto per_frame = [&](double total_ms) { return nframes ? total_ms / nframes : 0.0; };

        // ranking of threads by their median busy time
        std::vector<u32> order;  // the game's and the runtime's threads (the capture's own, which the sampler skips, are left out)
        for (u32 i = 0; i < nthreads; ++i)
            if (g_threads[i] && g_threads[i]->sampled) order.push_back(i);
        std::vector<double> busy_median(nthreads), busy_p95(nthreads), busy_max(nthreads);
        for (u32 i = 0; i < nthreads; ++i) {
            busy_median[i] = percentile(busy[i], 0.5);
            busy_p95[i] = percentile(busy[i], 0.95);
            busy_max[i] = busy[i].empty() ? 0 : *std::max_element(busy[i].begin(), busy[i].end());
        }
        std::sort(order.begin(), order.end(), [&](u32 a, u32 b) { return mean_of(busy[a]) > mean_of(busy[b]); });

        // the verdict
        const double gpu_median = percentile(gpu_busy, 0.5), gpu_p95 = percentile(gpu_busy, 0.95);
        const u32 top_thread = order.empty() ? 0 : order[0];
        const double cpu_median = order.empty() ? 0 : busy_median[top_thread];
        const double limiter_ms = std::max(cpu_median, gpu_median);
        std::vector<std::string> verdict;
        const double fps = mean_of(intervals) > 0 ? 1000.0 / mean_of(intervals) : 0;
        const bool paced = frame_rate_paced();
        const auto updates = std::count_if(cap.frames.begin(), cap.frames.begin() + nframes, [](const FrameRec& frame) { return frame.pass_index == 0; });
        const double steps_per_second = nframes ? fps * static_cast<double>(updates) / nframes : 0.0;
        verdict.push_back(std::format("{:.2f} fps over {} frames (median interval {:.2f} ms, p95 {:.2f}, p99 {:.2f}, max {:.2f}).", fps, nframes, median_interval,
                                      percentile(intervals, 0.95), percentile(intervals, 0.99), intervals.empty() ? 0.0 : *std::max_element(intervals.begin(), intervals.end())));
        if (paced) verdict.push_back(std::format("The configured presentation rate is {:.2f} Hz ({:.2f} ms per frame).", 1000.0 / target, target));
        else verdict.push_back("The benchmark runs without waiting for a display slot.");
        if (cap.enhanced) verdict.push_back(std::format("The capture included {} game updates ({:.2f} updates per second) and {} render-only frames.", updates, steps_per_second, nframes - updates));
        const u32 target_frames = static_cast<u32>(std::round(cap.display_hz));
        u32 over_budget = 0;
        double longest_ms = 0;
        u64 slowest_start = 0;
        if (cap.request.complete_updates) {
            verdict.push_back(std::format("The {:.0f} FPS preset has {:.3f} ms per frame. The busiest CPU thread took {:.2f} ms and the GPU {:.2f} ms (medians).", cap.display_hz, 1000.0 / cap.display_hz, cpu_median, gpu_median));
            // Check both individual intervals and every overlapping run of one
            // second's worth of full updates. Averages can hide short stalls.
            for (u32 i = 0; i < nframes; ++i) {
                if (intervals[i] > 1000.0 / cap.display_hz) ++over_budget;
                if (!target_frames || i + 1 < target_frames) continue;
                const u32 first = i + 1 - target_frames;
                const double ms = cap.frames[i].ms_since_start - (first ? cap.frames[first - 1].ms_since_start : 0.0);
                if (ms > longest_ms) {
                    longest_ms = ms;
                    slowest_start = cap.frames[first].present;
                }
            }
            verdict.push_back(std::format("{} of {} intervals exceeded the frame budget.", over_budget, nframes));
            if (longest_ms) verdict.push_back(std::format("The slowest {} consecutive updates took {:.2f} ms starting at present {}.", target_frames, longest_ms, slowest_start));
            if (cap.request.profile) verdict.push_back("Profiling includes CPU sampling and a GPU barrier around every command. Use a separate run without --profile to measure throughput.");
        } else if (!paced) {
            verdict.push_back(std::format("The measured throughput was {:.2f} fps against the 360 fps benchmark target. Median work per frame was {:.2f} ms on the busiest CPU thread and {:.2f} ms on the GPU.", fps, cpu_median, gpu_median));
        } else if (perf_below_cadence(median_interval, target)) {
            std::string why;
            if (gpu_median > median_interval * 0.85) why = std::format("the GPU: {:.2f} ms of GPU work per frame", gpu_median);
            else if (cpu_median > median_interval * 0.85) why = std::format("the CPU, on {} ({:.2f} ms busy per frame)", order.empty() ? std::string("?") : names[top_thread], cpu_median);
            else why = "neither the GPU nor one thread is saturated: waits between them (look at the waiting zones of the busiest threads) or hitches";
            verdict.push_back(std::format("BELOW THE CADENCE. Limited by {}.", why));
        } else {
            verdict.push_back(std::format("The cadence holds. Headroom: the busiest thread ({}) needs {:.2f} ms and the GPU {:.2f} ms of the {:.2f} ms a frame has.", order.empty() ? std::string("?") : names[top_thread], cpu_median, gpu_median, target));
        }
        if (ready.flips)
            verdict.push_back(std::format("Ready by their slot: {} of {} frames ({:.1f}%); lag p99 {:.2f} ms", ready.flips - ready.late, ready.flips, 100.0 * static_cast<double>(ready.flips - ready.late) / static_cast<double>(ready.flips), ready.p99_ms));
        if (paced && limiter_ms > 0)
            verdict.push_back(std::format("Unpaced, the frame would take about {:.2f} ms ({:.0f} fps), limited by {}; the benchmark target is 2.778 ms (360 fps): {:.1f}x away.", limiter_ms, 1000.0 / limiter_ms,
                                          gpu_median >= cpu_median ? std::string("the GPU") : names[top_thread], limiter_ms / 2.778));
        // hitches
        struct Hitch {
            u32 frame = 0;
            double ms = 0;
            std::vector<std::pair<double, std::string>> causes;
            std::vector<std::string> counters, hot;
        };
        std::vector<Hitch> hitches;
        std::vector<u8> kinds(nframes, 0);
        for (u32 f = 0; f < nframes; ++f) kinds[f] = cap.enhanced && cap.frames[f].pass_index != 0;
        const std::array<double, 2> hitch_over = hitch_limits(intervals, kinds);
        const auto usual_ms = [&](u32 thread, u32 zone, u8 kind) {  // the zone's median in the frames of the kind
            const auto& series = zone_ms[thread][zone];
            std::vector<double> of;
            for (u32 f = 1; f < nframes; ++f)
                if (kinds[f] == kind) of.push_back(f < series.size() ? series[f] : 0.0);
            return percentile(of, 0.5);
        };
        for (u32 f = 1; f < nframes; ++f) {
            if (intervals[f] <= hitch_over[kinds[f]]) continue;
            Hitch h;
            h.frame = f;
            h.ms = intervals[f];
            const FrameRec& fr = cap.frames[f];
            for (u32 k = 0; k < fr.zone_count; ++k) {
                const ZoneDelta& d = cap.zones[fr.zone_first + k];
                if (d.thread >= nthreads || d.zone == static_cast<u8>(PerfZone::CaptureWork)) continue;
                const double ms = static_cast<double>(d.self) / tpm;
                if (!can_cause(static_cast<PerfZone>(d.zone), ms, intervals[f])) continue;
                const double usual = usual_ms(d.thread, d.zone, kinds[f]);
                if (ms - usual > 1.0) h.causes.push_back({ms - usual, std::format("{} on {}: {:.2f} ms (usually {:.2f})", kZoneDefs[d.zone].name, names[d.thread], ms, usual)});
            }
            std::sort(h.causes.begin(), h.causes.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
            if (h.causes.size() > 6) h.causes.resize(6);
            auto counter = [&](const char* name, u64 value) {
                if (value) h.counters.push_back(std::format("{} {}", name, value));
            };
            counter("shader objects queued", fr.perf[static_cast<u32>(PerfCounter::ShaderObjectsQueued)]);
            counter("shader waits", fr.perf[static_cast<u32>(PerfCounter::ShaderWaits)]);
            counter("images created", fr.vk[kVcImagesCreated]);
            counter("uploads", fr.vk[kVcUploads]);
            counter("upload bytes", fr.vk[kVcUploadBytes]);
            counter("pools created", fr.perf[static_cast<u32>(PerfCounter::PoolsCreated)]);
            counter("pool bytes", fr.perf[static_cast<u32>(PerfCounter::PoolBytes)]);
            counter("file reads", fr.perf[static_cast<u32>(PerfCounter::FsReads)]);
            counter("file bytes", fr.perf[static_cast<u32>(PerfCounter::FsReadBytes)]);
            counter("ASTC blocks", fr.vk[kVcAstcBlocks]);
            // what ran on the CPU in the frame (the innermost functions of its samples)
            std::map<u32, u64> hot;
            const u64 from = cap.frames[f - 1].tsc, to = fr.tsc;
            for (size_t k = 0; k < cap.samples.size(); ++k)
                if (cap.samples[k].tsc > from && cap.samples[k].tsc <= to && leaf_of[k] != ~0u) ++hot[leaf_of[k]];
            std::vector<std::pair<u32, u64>> hot_rows(hot.begin(), hot.end());
            std::sort(hot_rows.begin(), hot_rows.end(), [](const auto& a, const auto& b) { return a.second > b.second; });
            for (size_t k = 0; k < hot_rows.size() && k < 5; ++k) h.hot.push_back(std::format("{} {:.1f} ms", fns[hot_rows[k].first].name, static_cast<double>(hot_rows[k].second) * sample_ms));
            hitches.push_back(std::move(h));
        }
        std::sort(hitches.begin(), hitches.end(), [](const Hitch& a, const Hitch& b) { return a.ms > b.ms; });

        // perf.json
        JsonWriter j;
        j.begin_object().field("format", "ttyd perf capture 1").field("first_present", cap.first_present).field("frames", nframes).field("started_at", cap.started_at).field("trigger", cap.request.trigger);
        j.field("window_ms", window_ms).field("cadence_ms", target).field("present_interval", cap.present_interval).field("display_hz", cap.display_hz).field("paced", paced).field("frame_rate_enhancement", cap.enhanced)
            .field("game_updates", static_cast<u64>(updates)).field("game_updates_per_second", steps_per_second).field("tsc_ticks_per_ms", tpm);
        j.key("context").begin_array();
        {
            size_t at = 0;
            const std::string& text = cap.request.context;
            while (at < text.size()) {
                const size_t end = text.find('\n', at);
                j.value(text.substr(at, end == std::string::npos ? std::string::npos : end - at));
                if (end == std::string::npos) break;
                at = end + 1;
            }
        }
        j.end_array();
        j.key("machine").begin_object().field("logical_processors", host_processor_count());
        if (vk_ready()) j.field("gpu", vk().properties.deviceName);
        j.end_object();
        j.key("verdict").begin_array();
        for (const std::string& v : verdict) j.value(v);
        j.end_array();
        j.key("frame_interval_ms").begin_object().field("median", median_interval).field("p95", percentile(intervals, 0.95)).field("p99", percentile(intervals, 0.99)).field("max", intervals.empty() ? 0.0 : *std::max_element(intervals.begin(), intervals.end())).field("mean", mean_of(intervals)).end_object();
        if (cap.request.complete_updates) {
            j.key("frame_budget").begin_object().field("ms", 1000.0 / cap.display_hz).field("intervals_over_budget", over_budget);
            if (longest_ms) j.field("consecutive_updates", target_frames).field("slowest_span_ms", longest_ms).field("slowest_first_present", slowest_start);
            j.end_object();
        }
        j.key("gpu_ms_per_frame").begin_object().field("frames_timed", static_cast<u64>(gpu.size())).field("busy_median", gpu_median).field("busy_p95", gpu_p95).field("span_median", percentile(gpu_span, 0.5)).end_object();
        if (ready.flips || ready.pending) {  // the flips' GPU completion against the start of their slots (negative lag: ready early); frames[].ready_lag_ms has each present's
            j.key("ready_by_slot").begin_object().field("flips_measured", ready.flips).field("frames_ready_late", ready.late).field("share_ready_late", ready.flips ? static_cast<double>(ready.late) / static_cast<double>(ready.flips) : 0.0);
            j.field("flips_pending", ready.pending).field("flips_waited_for_recording", ready.waited_for_recording).key("lag_ms").begin_object().field("min", ready.min_ms).field("median", ready.median_ms).field("p95", ready.p95_ms).field("p99", ready.p99_ms).field("max", ready.max_ms).end_object().end_object();
        }
        j.key("process").begin_object().field("cpu_cores_used", window_ms > 0 ? (cap.cpu1 - cap.cpu0) * 1000.0 / window_ms : 0.0).field("private_bytes_start", cap.mem0.private_bytes).field("private_bytes_end", cap.mem1.private_bytes);
        j.field("private_bytes_peak_sampled", cap.peak_private).field("vram_start", cap.vram0.used).field("vram_end", cap.vram1.used).field("vram_peak_sampled", cap.peak_vram).end_object();
        j.key("sampler").begin_object().field("ticks", cap.ticks).field("samples", static_cast<u64>(cap.samples.size())).field("dropped", cap.dropped).field("sample_ms", sample_ms);
        j.field("suspensions", cap.suspends).field("suspension_failures", cap.suspend_failures).field("mean_suspension_us", cap.suspends ? static_cast<double>(cap.suspend_ticks) / tpm * 1000.0 / static_cast<double>(cap.suspends) : 0.0);
        j.field("symbolizer_seconds", symbolize_seconds).field("method", "1 kHz: threads outside waiting zones are suspended, the top 128 KiB of the stack copied, resumed, and the copy unwound with the executable's unwind tables; a sample is on the CPU when the thread's cycle counter moved by a fifth of a tick").end_object();
        j.key("systems_on_cpu").begin_array();
        {
            std::vector<std::pair<std::string, u64>> rows(systems_all.begin(), systems_all.end());
            std::sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) { return a.second > b.second; });
            for (const auto& [name, n] : rows) j.begin_object().field("system", name).field("samples", n).field("ms_per_frame", per_frame(static_cast<double>(n) * sample_ms)).end_object();
        }
        j.end_array();
        auto write_fns = [&](const std::unordered_map<u32, Count>& map, bool self, u32 limit) {
            std::vector<std::pair<u32, Count>> rows(map.begin(), map.end());
            std::sort(rows.begin(), rows.end(), [&](const auto& a, const auto& b) { return self ? a.second.self > b.second.self : a.second.incl > b.second.incl; });
            j.begin_array();
            for (size_t i = 0; i < rows.size() && i < limit; ++i) {
                const FnInfo& f = fns[rows[i].first];
                const u64 n = self ? rows[i].second.self : rows[i].second.incl;
                if (n == 0) break;
                j.begin_object().field("function", f.name).field("module", f.module).field("system", f.system).field("samples", n).field("ms_per_frame", per_frame(static_cast<double>(n) * sample_ms));
                if (!f.file.empty()) j.field("file", f.file);
                if (f.guest) j.field("guest_address", std::format("0x{:x}", f.guest));
                if (self)
                    if (const auto c = callers.find(rows[i].first); c != callers.end()) {
                        std::vector<std::pair<u32, u64>> cs(c->second.begin(), c->second.end());
                        std::sort(cs.begin(), cs.end(), [](const auto& a, const auto& b) { return a.second > b.second; });
                        j.key("callers").begin_array();
                        for (size_t k = 0; k < cs.size() && k < 4; ++k) j.value(std::format("{} ({})", fns[cs[k].first].name, cs[k].second));
                        j.end_array();
                    }
                j.end_object();
            }
            j.end_array();
        };
        j.key("functions_self");
        write_fns(fns_all, true, 60);
        j.key("functions_inclusive");
        write_fns(fns_all, false, 60);
        j.key("threads").begin_array();
        for (const u32 i : order) {
            const ThreadSamples& t = ts[i];
            if (t.total == 0 && mean_of(busy[i]) < 0.01) continue;
            j.begin_object().field("thread", names[i]).field("index", i).field("presents", i == cap.presenting_thread);
            j.key("busy_ms_per_frame").begin_object().field("mean", mean_of(busy[i])).field("median", busy_median[i]).field("p95", busy_p95[i]).field("max", busy_max[i]).end_object();
            j.field("samples", t.total).field("on_cpu_samples", t.on_cpu);
            j.key("zones").begin_array();
            std::vector<u32> zs;
            for (u32 z = 1; z < kPerfZones; ++z)
                if (zone_calls[i][z]) zs.push_back(z);
            std::sort(zs.begin(), zs.end(), [&](u32 a, u32 b) { return zone_total[i][a] > zone_total[i][b]; });
            for (const u32 z : zs)
                j.begin_object().field("zone", kZoneDefs[z].key).field("name", kZoneDefs[z].name).field("waits", kZoneDefs[z].waits).field("calls", zone_calls[i][z]).field("ms_per_frame", per_frame(zone_total[i][z]))
                    .field("p95_ms", percentile(zone_ms[i][z], 0.95)).field("max_ms", zone_ms[i][z].empty() ? 0.0 : *std::max_element(zone_ms[i][z].begin(), zone_ms[i][z].end())).end_object();
            j.end_array();
            j.key("systems_on_cpu").begin_array();
            std::vector<std::pair<std::string, u64>> rows(t.systems.begin(), t.systems.end());
            std::sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) { return a.second > b.second; });
            for (const auto& [name, n] : rows) j.begin_object().field("system", name).field("samples", n).field("ms_per_frame", per_frame(static_cast<double>(n) * sample_ms)).end_object();
            j.end_array();
            j.key("functions_self");
            write_fns(t.fns, true, 25);
            j.key("functions_inclusive");
            write_fns(t.fns, false, 25);
            {
                std::vector<std::pair<std::pair<u32, u32>, u64>> rows(t.waiting_in.begin(), t.waiting_in.end());
                std::sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) { return a.second > b.second; });
                j.key("waiting_in").begin_array();
                for (size_t k = 0; k < rows.size() && k < 8; ++k)
                    j.begin_object().field("function", fns[rows[k].first.first].name).field("caller", rows[k].first.second == ~0u ? std::string() : fns[rows[k].first.second].name).field("ms_per_frame", per_frame(static_cast<double>(rows[k].second) * sample_ms)).end_object();
                j.end_array();
            }
            j.end_object();
        }
        j.end_array();
        if (cap.request.profile) vk_gpu_timing_report(j, nframes, 40);
        j.key("hitches_over_ms").begin_object().field(cap.enhanced ? "update_pass" : "frame", hitch_over[0]);
        if (cap.enhanced) j.field("render_only_pass", hitch_over[1]);
        j.end_object();
        j.key("hitches").begin_array();
        for (const Hitch& h : hitches) {
            j.begin_object().field("present", cap.frames[h.frame].present).field("ms", h.ms).field("gpu_ms", gpu.count(cap.frames[h.frame].present) ? gpu[cap.frames[h.frame].present].busy_ms : 0.0);
            j.key("causes").begin_array();
            for (const auto& [ms, text] : h.causes) j.value(text);
            j.end_array().key("events").begin_array();
            for (const std::string& c : h.counters) j.value(c);
            j.end_array().key("hot_functions").begin_array();
            for (const std::string& c : h.hot) j.value(c);
            j.end_array().end_object();
        }
        j.end_array();
        if (cap.enhanced) {
            // with the frame-rate enhancement: the cost of an update pass against a render-only pass (the frames are the passes), per thread and per zone, in milliseconds per frame (frame f is the
            // work between present f-1 and present f: on the game's threads between the game's presents, on the others between the recording thread's)
            j.field("frames_joined_at_the_games_present", cap.frames_joined);
            j.key("by_pass_kind").begin_array();
            for (const bool update : {true, false}) {
                std::vector<u32> frames_of;
                for (u32 f = 1; f < nframes; ++f)  // the first frame of the window is a partial interval
                    if ((cap.frames[f].pass_index == 0) == update) frames_of.push_back(f);
                if (frames_of.empty()) continue;
                std::vector<double> interval_of;
                for (const u32 f : frames_of) interval_of.push_back(intervals[f]);
                j.begin_object().field("kind", update ? "update pass" : "render-only pass").field("frames", static_cast<u64>(frames_of.size())).field("interval_ms_mean", mean_of(interval_of)).field("interval_ms_median", percentile(interval_of, 0.5));
                j.field("interval_ms_p95", percentile(interval_of, 0.95)).field("interval_ms_max", *std::max_element(interval_of.begin(), interval_of.end()));
                {
                    std::vector<double> gpu_of;
                    for (const u32 f : frames_of)
                        if (const auto g = gpu.find(cap.frames[f].present); g != gpu.end()) gpu_of.push_back(g->second.busy_ms);
                    j.field("gpu_busy_ms_mean", mean_of(gpu_of)).field("gpu_busy_ms_median", percentile(gpu_of, 0.5));
                    std::vector<double> draws_of;
                    for (const u32 f : frames_of) draws_of.push_back(static_cast<double>(cap.frames[f].vk[kVcDraws]));
                    j.field("draws_mean", mean_of(draws_of));
                }
                j.key("threads").begin_array();
                for (const u32 t : order) {
                    if (t >= nthreads) continue;
                    std::vector<double> busy_of;
                    for (const u32 f : frames_of) busy_of.push_back(busy[t][f]);
                    if (mean_of(busy_of) < 0.1) continue;
                    j.begin_object().field("thread", names[t]).field("busy_ms_mean", mean_of(busy_of)).field("busy_ms_median", percentile(busy_of, 0.5));
                    j.key("zones_self_ms_mean").begin_object();
                    for (u32 z = 1; z < kPerfZones; ++z) {
                        const auto& series = zone_ms[t][z];
                        if (series.empty()) continue;
                        double sum = 0;
                        for (const u32 f : frames_of) sum += f < series.size() ? series[f] : 0.0;
                        if (sum / static_cast<double>(frames_of.size()) >= 0.01) j.field(kZoneDefs[z].key, sum / static_cast<double>(frames_of.size()));
                    }
                    j.end_object().end_object();
                }
                j.end_array().end_object();
            }
            j.end_array();
        }
        j.key("frames").begin_array();
        for (u32 f = 0; f < nframes; ++f) {
            const FrameRec& fr = cap.frames[f];
            j.begin_object().field("present", fr.present).field("ms", intervals[f]);
            if (cap.enhanced) j.field("pass_index", fr.pass_index).field("game_step", fr.game_step);
            if (const auto g = gpu.find(fr.present); g != gpu.end()) j.field("gpu_ms", g->second.busy_ms).field(cap.request.profile ? "gpu_commands" : "gpu_buffers", g->second.commands);
            if (f < ready_lag.size() && !std::isnan(ready_lag[f])) j.field("ready_lag_ms", ready_lag[f]);
            if (PresentTimeline t; cap.enhanced && nvn_present_timeline(fr.present, t))
                j.field("queued_at_present", t.queued).field("acquire_to_present_ms", t.acquire_to_present_ms).field("present_to_slot_ms", t.present_to_slot_ms);
            j.key("busy_ms").begin_object();
            for (size_t k = 0; k < order.size() && k < 6; ++k)
                if (busy[order[k]][f] > 0.05) j.field(std::to_string(order[k]), busy[order[k]][f]);
            j.end_object();
            j.field("draws", fr.vk[kVcDraws]).field("dispatches", fr.vk[kVcDispatches]).field("submits", fr.vk[kVcSubmits]).field("gpu_splits", fr.vk[kVcSplitsForGpu]).field("descriptor_splits", fr.vk[kVcSplitsForDescriptors]).field("ring_waits", fr.vk[kVcCommandRingWaits]).field("ring_wait_us", fr.vk[kVcCommandRingWaitUs]).field("barriers", fr.vk[kVcBarriers]).field("render_passes", fr.vk[kVcRenderPasses]);
            if (fr.vk[kVcUploads]) j.field("uploads", fr.vk[kVcUploads]).field("upload_bytes", fr.vk[kVcUploadBytes]);
            if (fr.vk[kVcImagesCreated]) j.field("images_created", fr.vk[kVcImagesCreated]);
            for (u32 c = 0; c < kPerfCounters; ++c)
                if (fr.perf[c]) j.field(kCounterNames[c], fr.perf[c]);
            if (fr.private_bytes) j.field("private_bytes", fr.private_bytes).field("vram", fr.vram);
            j.end_object();
        }
        j.end_array();
        j.key("counters_total").begin_object();
        {
            std::array<u64, kVcCount> vk_total{};
            std::array<u64, kPerfCounters> perf_total{};
            for (const FrameRec& fr : cap.frames) {
                for (u32 id = 0; id < kVcCount; ++id) vk_total[id] += fr.vk[id];
                for (u32 c = 0; c < kPerfCounters; ++c) perf_total[c] += fr.perf[c];
            }
            for (u32 id = 0; id < kVcCount; ++id)
                if (vk_total[id]) j.field(vk_counter_name(static_cast<VkCounterId>(id)), vk_total[id]);
            for (u32 c = 0; c < kPerfCounters; ++c)
                if (perf_total[c]) j.field(kCounterNames[c], perf_total[c]);
        }
        j.end_object();
        if (cap.request.profile) nvn_census_report(j);
        j.field("analysis_seconds", std::chrono::duration<double>(Clock::now() - analysis_start).count());
        j.end_object();
        write_text(cap.dir / "perf.json", j.text());

        if (cap.request.profile) {
            std::string out;
            for (const auto& [line, n] : folded) out += std::format("{} {}\n", line, n);
            write_text(cap.dir / "stacks.folded", out);
        }

        // summary.txt
        std::string t;
        t += std::format("Performance capture: {} presents from present {} ({}, {:.2f} s), {}\n", nframes, cap.first_present, cap.started_at, window_ms / 1000.0, cap.request.trigger);
        if (!cap.request.context.empty()) t += cap.request.context + (cap.request.context.back() == '\n' ? "" : "\n");
        t += "\nVERDICT\n";
        for (const std::string& v : verdict) t += "  " + v + "\n";
        t += std::format("  GPU: {:.2f} ms busy per frame (median; p95 {:.2f}), {} frames timed. Process: {:.2f} cores busy, {:.0f} MiB private, {:.0f} MiB VRAM.\n", gpu_median, gpu_p95, gpu.size(),
                         window_ms > 0 ? (cap.cpu1 - cap.cpu0) * 1000.0 / window_ms : 0.0, static_cast<double>(cap.mem1.private_bytes) / 1048576.0, static_cast<double>(cap.vram1.used) / 1048576.0);
        t += "\nTHREADS (CPU time per frame: median / p95 / max; then where the time goes)\n";
        for (size_t k = 0; k < order.size() && k < 12; ++k) {
            const u32 i = order[k];
            if (mean_of(busy[i]) < 0.05 && ts[i].on_cpu == 0) continue;
            t += std::format("  {}{}: {:.2f} / {:.2f} / {:.2f} ms\n", names[i], i == cap.presenting_thread ? " (presents)" : "", busy_median[i], busy_p95[i], busy_max[i]);
            std::vector<u32> zs;
            for (u32 z = 1; z < kPerfZones; ++z)
                if (zone_calls[i][z] && zone_total[i][z] / std::max<u32>(nframes, 1) > 0.02) zs.push_back(z);
            std::sort(zs.begin(), zs.end(), [&](u32 a, u32 b) { return zone_total[i][a] > zone_total[i][b]; });
            for (size_t n = 0; n < zs.size() && n < 6; ++n)
                t += std::format("      zone {:<62} {:7.2f} ms/frame{}\n", kZoneDefs[zs[n]].name, per_frame(zone_total[i][zs[n]]), kZoneDefs[zs[n]].waits ? " (waiting)" : "");
            std::vector<std::pair<std::string, u64>> rows(ts[i].systems.begin(), ts[i].systems.end());
            std::sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) { return a.second > b.second; });
            for (size_t n = 0; n < rows.size() && n < 5; ++n) t += std::format("      on CPU: {:<58} {:7.2f} ms/frame\n", rows[n].first, per_frame(static_cast<double>(rows[n].second) * sample_ms));
            std::vector<std::pair<u32, Count>> hot(ts[i].fns.begin(), ts[i].fns.end());
            std::sort(hot.begin(), hot.end(), [](const auto& a, const auto& b) { return a.second.self > b.second.self; });
            for (size_t n = 0; n < hot.size() && n < 6 && hot[n].second.self; ++n)
                t += std::format("      hot: {:<61} {:7.2f} ms/frame\n", fns[hot[n].first].name, per_frame(static_cast<double>(hot[n].second.self) * sample_ms));
            // off the CPU inside a zone that works (a wait the zones do not name): where
            std::vector<std::pair<std::pair<u32, u32>, u64>> waits(ts[i].waiting_in.begin(), ts[i].waiting_in.end());
            std::sort(waits.begin(), waits.end(), [](const auto& a, const auto& b) { return a.second > b.second; });
            for (size_t n = 0; n < waits.size() && n < 3; ++n) {
                const double ms = per_frame(static_cast<double>(waits[n].second) * sample_ms);
                if (ms < 0.05) break;
                const std::string where = fns[waits[n].first.first].name + (waits[n].first.second == ~0u ? std::string() : " [" + fns[waits[n].first.second].name + "]");
                t += std::format("      waits in: {:<56} {:7.2f} ms/frame\n", where, ms);
            }
        }
        t += "\nSYSTEMS ON THE CPU (all threads, from the samples)\n";
        {
            std::vector<std::pair<std::string, u64>> rows(systems_all.begin(), systems_all.end());
            std::sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) { return a.second > b.second; });
            for (size_t n = 0; n < rows.size() && n < 16; ++n) t += std::format("  {:<70} {:7.2f} ms/frame\n", rows[n].first, per_frame(static_cast<double>(rows[n].second) * sample_ms));
        }
        t += "\nHOTTEST FUNCTIONS (self time, all threads; callers in brackets)\n";
        {
            std::vector<std::pair<u32, Count>> rows(fns_all.begin(), fns_all.end());
            std::sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) { return a.second.self > b.second.self; });
            for (size_t n = 0; n < rows.size() && n < 25 && rows[n].second.self; ++n) {
                std::string caller;
                if (const auto c = callers.find(rows[n].first); c != callers.end() && !c->second.empty()) {
                    const auto best = std::max_element(c->second.begin(), c->second.end(), [](const auto& a, const auto& b) { return a.second < b.second; });
                    caller = " [" + fns[best->first].name + "]";
                }
                t += std::format("  {:7.2f} ms/frame  {}{}\n", per_frame(static_cast<double>(rows[n].second.self) * sample_ms), fns[rows[n].first].name, caller);
            }
        }
        if (cap.request.profile) {
            t += "\nGPU PROGRAMS (time per frame)\n";
            const std::vector<VkGpuProgramTime> programs = vk_gpu_timing_programs();
            for (size_t n = 0; n < programs.size() && n < 15; ++n)
                t += std::format("  {:7.3f} ms/frame  {:<10} {} ({} commands, max {:.0f} us)\n", programs[n].total_ms / std::max<u32>(nframes, 1), programs[n].kind, programs[n].program, programs[n].count, programs[n].max_us);
        }
        t += cap.enhanced ? std::format("\nHITCHES (update passes over {:.1f} ms, render-only passes over {:.1f} ms)\n", hitch_over[0], hitch_over[1]) : std::format("\nHITCHES (frames over {:.1f} ms)\n", hitch_over[0]);
        if (hitches.empty()) t += "  none\n";
        for (size_t n = 0; n < hitches.size() && n < 12; ++n) {
            const Hitch& h = hitches[n];
            t += std::format("  present {}: {:.1f} ms\n", cap.frames[h.frame].present, h.ms);
            for (const auto& [ms, text] : h.causes) t += "      " + text + "\n";
            if (!h.counters.empty()) {
                t += "      events:";
                for (const std::string& c : h.counters) t += " " + c + ";";
                t += "\n";
            }
            if (!h.hot.empty()) {
                t += "      on the CPU:";
                for (const std::string& c : h.hot) t += " " + c + ";";
                t += "\n";
            }
        }
        if (cap.request.profile)
            t += std::format("\nThe capture's cost: {} suspensions, {:.1f} us each on average. perf.json has every number; stacks.folded the stacks (flame graph format).\n", cap.suspends,
                             cap.suspends ? static_cast<double>(cap.suspend_ticks) / tpm * 1000.0 / static_cast<double>(cap.suspends) : 0.0);
        write_text(cap.dir / "summary.txt", t);
        {
            std::lock_guard lock(g_lock);
            g_bundles.push_back(display(cap.dir));
        }
        set_status(std::format("saved {}", display(cap.dir)), 8);
        std::println(stderr, "perf capture: {} presents from {} written to {}", nframes, cap.first_present, display(cap.dir));
    } catch (const std::exception& e) {
        set_status(std::format("failed: {}", e.what()), 30);
        std::println(stderr, "perf capture: the analysis failed: {}", e.what());
    }
    g_state = State::Idle;
}

}  // namespace

// ---- zones, counters, threads ---------------------------------------------------------------------------------------------------------------

const char* perf_zone_name(PerfZone zone) { return kZoneDefs[static_cast<u32>(zone) % kPerfZones].name; }
const char* perf_zone_key(PerfZone zone) { return kZoneDefs[static_cast<u32>(zone) % kPerfZones].key; }
bool perf_zone_waits(PerfZone zone) { return kZoneDefs[static_cast<u32>(zone) % kPerfZones].waits; }

void perf_count(PerfCounter counter, u64 amount) { g_counters[static_cast<u32>(counter)].fetch_add(amount, std::memory_order_relaxed); }

void perf_thread_register(const std::string& name, u64 guest_thread_id, bool sampled) { register_now(name, guest_thread_id, sampled); }

void perf_thread_exiting() {
    if (t_rec) t_rec->alive.store(false, std::memory_order_release);
}

bool PerfScope::enter(PerfZone zone) {
    ThreadRec* r = t_rec ? t_rec : register_now({}, 0, true);
    if (!r || r->depth >= kMaxDepth) return false;
    const u32 i = r->depth++;
    r->stack[i] = zone;
    r->start[i] = ticks_now();
    r->child[i] = 0;
    r->top.store(static_cast<u8>(zone), std::memory_order_relaxed);
    return true;
}

void PerfScope::leave() {
    ThreadRec* r = t_rec;
    if (!r || r->depth == 0) return;
    const u64 now = ticks_now();
    const u32 i = --r->depth;
    const u32 z = static_cast<u32>(r->stack[i]);
    const u64 start = std::max(r->start[i], g_window_start.load(std::memory_order_relaxed)), incl = now > start ? now - start : 0;
    const u64 self = incl > r->child[i] ? incl - r->child[i] : 0;
    r->incl[z].store(r->incl[z].load(std::memory_order_relaxed) + incl, std::memory_order_relaxed);
    r->self[z].store(r->self[z].load(std::memory_order_relaxed) + self, std::memory_order_relaxed);
    r->count[z].store(r->count[z].load(std::memory_order_relaxed) + 1, std::memory_order_relaxed);
    if (i > 0) r->child[i - 1] += incl;
    r->top.store(i > 0 ? static_cast<u8>(r->stack[i - 1]) : 0, std::memory_order_relaxed);
}

std::string perf_guest_thread_name(u64 guest_thread_id) {
    std::string out;
    threads_for_each([&](KThread& t) {
        if (t.id != guest_thread_id || !t.tls || !host_readable(t.tls + 0x1F8, 8)) return;
        // nn::os::GetCurrentThread reads the ThreadType* at TLS+0x1F8, and GetThreadNamePointer the name pointer at ThreadType+0x1A0
        const u64 type = *reinterpret_cast<const u64*>(t.tls + 0x1F8);
        if (!type || !host_readable(type + 0x1A0, 8)) return;
        const u64 name = *reinterpret_cast<const u64*>(type + 0x1A0);
        for (u64 i = 0; name && i < 64 && host_readable(name + i, 1); ++i) {
            const char ch = *reinterpret_cast<const char*>(name + i);
            if (ch == 0) break;
            out += ch;
        }
    });
    return out;
}

namespace {
std::tm local_now() {
    const std::time_t now = std::time(nullptr);
    std::tm tm{};
#ifdef _WIN32
    localtime_s(&tm, &now);
#else
    localtime_r(&now, &tm);
#endif
    return tm;
}
}  // namespace

std::string capture_folder_name(const char* prefix, u64 present) {
    const std::tm tm = local_now();
    return std::format("{}-{:04}{:02}{:02}-{:02}{:02}{:02}-p{}", prefix, tm.tm_year + 1900, tm.tm_mon + 1, tm.tm_mday, tm.tm_hour, tm.tm_min, tm.tm_sec, present);
}

std::string local_time_text() {
    const std::tm tm = local_now();
    return std::format("{:04}-{:02}-{:02} {:02}:{:02}:{:02}", tm.tm_year + 1900, tm.tm_mon + 1, tm.tm_mday, tm.tm_hour, tm.tm_min, tm.tm_sec);
}

// ---- the capture's interface ----------------------------------------------------------------------------------------------------------------

bool perf_request(const PerfRequest& request, std::string& why) {
    const State state = g_state.load(std::memory_order_acquire);
    if (state == State::Recording) {
        g_stop_requested = true;  // a second request ends the window early
        why = "the recording ends at the next present";
        return true;
    }
    if (state == State::Analysing) {
        why = "the last capture is still being analysed";
        return false;
    }
    if (state == State::Armed) {
        why = "a capture is already waiting for the next present";
        return false;
    }
    auto cap = std::make_unique<Capture>();
    cap->request = request;
    cap->request.frames = std::clamp<u32>(request.frames, 1, 3600);
    cap->requested = Clock::now();
    cap->tsc_requested = ticks_now();
    // the sampler never allocates while a thread is suspended: room for 1 kHz on 24 threads, and 48 frames for each sample of 8 of them, over the window
    if (request.profile) {
        const u64 seconds = static_cast<u64>(cap->request.frames) / 30 + 2;
        cap->samples.reserve(seconds * 1000 * 24);
        cap->ips.reserve(seconds * 1000 * 8 * 32);
    }
    cap->frames.reserve(cap->request.frames + 8);
    cap->zones.reserve((cap->request.frames + 8) * 64);
    cap->cycles.reserve((cap->request.frames + 8) * 32);
    {
        std::lock_guard lock(g_cap_lock);
        g_cap = std::move(cap);
    }
    if (!g_game_totals.load(std::memory_order_acquire)) g_game_totals.store(new GameTotalsRing(), std::memory_order_release);
    g_game_totals_from.store(request.start_present ? request.start_present - 1 : 0, std::memory_order_relaxed);
    g_stop_requested = false;
    g_state = State::Armed;
    set_status("waiting for the next present");
    return true;
}

double perf_cadence_ms(u32 present_interval, double median_interval_ms, u32 time_scale, double display_hz) {
    const double vblank_ms = 1000.0 / (display_hz > 0 ? display_hz : 60.0) * 1000.0 / std::max<u32>(time_scale, 1);  // H Hz with the frame-rate enhancement, where every present is at interval 1: the cadence is the display period
    if (present_interval) return static_cast<double>(present_interval) * vblank_ms;
    return std::max(vblank_ms, std::round(median_interval_ms / vblank_ms) * vblank_ms);
}

bool perf_below_cadence(double median_interval_ms, double cadence_ms) { return median_interval_ms > cadence_ms * 1.05; }

void perf_selftest(const std::function<void(std::string_view, bool)>& check) {
    auto about = [](double a, double b) { return std::fabs(a - b) < 0.01; };
    check("perf cadence: a window at present interval 2 has the cadence of 2 vblanks (33.33 ms, 30 fps)", about(perf_cadence_ms(2, 41.8, 1000), 33.3333));
    check("perf cadence: 41.8 ms median at interval 2 is below the cadence (it was \"20 fps, the cadence holds\" when the cadence was the nearest multiple of 16.67 ms)",
          perf_below_cadence(41.8, perf_cadence_ms(2, 41.8, 1000)));
    check("perf cadence: 24 fps (41.7 ms) at interval 2 is below it, 30 fps (33.4 ms) and 29 fps (34.5 ms) are not", perf_below_cadence(41.7, perf_cadence_ms(2, 41.7, 1000)) && !perf_below_cadence(33.4, perf_cadence_ms(2, 33.4, 1000)) &&
                                                                                                        !perf_below_cadence(34.5, perf_cadence_ms(2, 34.5, 1000)));
    check("perf cadence: interval 1 is 60 fps, and a --time-scale 2 run has its vblanks twice as close", about(perf_cadence_ms(1, 16.7, 1000), 16.6667) && about(perf_cadence_ms(2, 16.7, 2000), 16.6667));
    check("perf cadence: without an interval the nearest multiple of the vblank is what is left", about(perf_cadence_ms(0, 41.8, 1000), 50.0) && about(perf_cadence_ms(0, 34.0, 1000), 33.3333) && about(perf_cadence_ms(0, 5.0, 1000), 16.6667));
    check("perf cadence: with the frame-rate enhancement every present is at interval 1 of the display clock: the cadence is the display period (60, 120, 144 and 165 Hz: 16.67, 8.33, 6.94 and 6.06 ms; 143.98 Hz: 6.945), and a time scale of 2 halves it",
          about(perf_cadence_ms(1, 16.7, 1000, 60.0), 16.6667) && about(perf_cadence_ms(1, 8.3, 1000, 120.0), 8.3333) && about(perf_cadence_ms(1, 7.0, 1000, 144.0), 6.9444) && about(perf_cadence_ms(1, 6.0, 1000, 165.0), 6.0606) &&
              about(perf_cadence_ms(1, 7.0, 1000, 143.98), 6.9454) && about(perf_cadence_ms(1, 8.3, 2000, 120.0), 4.1667) && perf_below_cadence(10.0, perf_cadence_ms(1, 10.0, 1000, 120.0)) && !perf_below_cadence(8.4, perf_cadence_ms(1, 8.4, 1000, 120.0)));
    {  // hitches
        std::vector<double> intervals{3.0};
        std::vector<u8> kinds{0};
        for (u32 i = 0; i < 40; ++i) {
            intervals.push_back(i % 5 ? 5.0 : 14.0);  // an update pass and four render-only passes, as a paced high-rate run has them
            kinds.push_back(i % 5 ? 1 : 0);
        }
        intervals[17] = 30.0;
        const std::array<double, 2> over = hitch_limits(intervals, kinds);
        u32 found = 0;
        for (size_t f = 1; f < intervals.size(); ++f) found += intervals[f] > over[kinds[f]];
        check("perf hitches: a frame is compared with the frames of its own kind (update passes of 14 ms among render-only passes of 5 ms are none, one of 30 ms is)", found == 1);
        check("perf hitches: a wait as long as the frame began before it and is no cause of it; a shorter wait, or work of any length, can be",
              !can_cause(PerfZone::KernelSleep, 500.0, 40.0) && can_cause(PerfZone::NvnSyncWait, 30.0, 40.0) && can_cause(PerfZone::FsRead, 41.0, 40.0));
    }
    // The zones' totals, on a thread of the game's. (No capture runs here.)
    if (!g_game_totals.load()) g_game_totals.store(new GameTotalsRing());
    const bool zones_were_on = g_perf_zones_on.exchange(true);
    const u64 window_was = g_window_start.load();
    Capture cap;
    cap.last_self.assign(size_t{kMaxThreads} * kPerfZones, 0);
    cap.last_incl = cap.last_count = cap.last_self;
    cap.last_cycles.assign(kMaxThreads, 0);
    const double ticks_per_ms = [] {
        const u64 ticks = ticks_now();
        const auto from = Clock::now();
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        return static_cast<double>(ticks_now() - ticks) / std::chrono::duration<double, std::milli>(Clock::now() - from).count();
    }();
    double clamped_ms = -1;
    u32 reads = 0, sleeps = 0, sleeps_after = 0;
    const auto count_of = [&](PerfZone zone) {
        u32 n = 0;
        for (const ZoneDelta& d : cap.zones)
            if (g_threads[d.thread]->guest_id == ~0ull && d.zone == static_cast<u8>(zone)) n += d.count;
        cap.zones.clear();
        return n;
    };
    std::mutex turn;
    std::condition_variable turned;
    u32 step = 0;
    const auto wait_for = [&](u32 wanted) {
        std::unique_lock lock(turn);
        turned.wait(lock, [&] { return step >= wanted; });
    };
    const auto advance = [&] {
        std::lock_guard lock(turn);
        ++step;
        turned.notify_all();
    };
    std::thread game([&] {
        perf_thread_register("perf self-test (a thread of the game)", ~0ull, false);
        {
            PerfScope zone(PerfZone::Movie);
            std::this_thread::sleep_for(std::chrono::milliseconds(40));
            g_window_start.store(ticks_now());  // a capture starts while the thread is in the zone
        }
        clamped_ms = static_cast<double>(t_rec->incl[static_cast<u32>(PerfZone::Movie)].load()) / ticks_per_ms;
        take_game_totals(1);
        advance();
        wait_for(2);
        { PerfScope zone(PerfZone::FsRead); }
        take_game_totals(2);  // the game's present 2; then, before the recorder reaches it, the start of the next pass
        { PerfScope zone(PerfZone::KernelSleep); }
        advance();
        wait_for(4);
        take_game_totals(3);
        advance();
        wait_for(6);
        perf_thread_exiting();
    });
    wait_for(1);
    snapshot_zones(cap, 1, false);
    advance();
    wait_for(3);
    snapshot_zones(cap, 2, true);
    {
        const std::vector<ZoneDelta> kept = cap.zones;
        reads = count_of(PerfZone::FsRead);
        cap.zones = kept;
        sleeps = count_of(PerfZone::KernelSleep);
    }
    advance();
    wait_for(5);
    snapshot_zones(cap, 3, true);
    sleeps_after = count_of(PerfZone::KernelSleep);
    advance();
    game.join();
    g_window_start.store(window_was);
    g_perf_zones_on.store(zones_were_on);
    check(std::format("perf zones: a zone entered before the window counts from the window's start ({:.2f} ms of 40)", clamped_ms), clamped_ms >= 0 && clamped_ms < 20.0);
    check("perf frames: what a game thread does after its present, before the recording thread reaches that present, belongs to the next frame", reads == 1 && sleeps == 0 && sleeps_after == 1 && cap.frames_joined == 2);
}

void perf_note_present_interval(u32 interval, double display_hz, bool enhanced) {
    g_present_enhanced.store(enhanced, std::memory_order_relaxed);
    g_present_interval.store(interval, std::memory_order_relaxed);
    g_present_display_hz.store(display_hz > 0 ? display_hz : 60.0, std::memory_order_relaxed);
}

void perf_game_present(u64 frame) {
    const State state = g_state.load(std::memory_order_relaxed);
    if (state != State::Armed && state != State::Recording) return;
    if (frame < g_game_totals_from.load(std::memory_order_relaxed)) return;
    PerfScope zone(PerfZone::CaptureWork);
    take_game_totals(frame);
    nvn_census_game_present(frame);
}

void perf_present(u64 frame) {
    const State state = g_state.load(std::memory_order_acquire);
    if (state == State::Armed) {
        std::lock_guard lock(g_cap_lock);
        if (!g_cap) return;
        if (g_cap->request.start_present && frame + 1 < g_cap->request.start_present) return;
        if (!on_game_thread() && !game_totals_of(frame)) return;  // the game was past this present when the capture was asked for: the window starts at the first present it has the game's side of
        begin_window(*g_cap, frame);
        g_cap->present_interval = g_present_interval.load(std::memory_order_relaxed);
        g_cap->display_hz = g_present_display_hz.load(std::memory_order_relaxed);
        g_cap->enhanced = g_present_enhanced.load(std::memory_order_relaxed);
        g_state = State::Recording;
        set_status("recording");
        return;
    }
    if (state != State::Recording) return;
    std::lock_guard cap_lock(g_cap_lock);
    if (!g_cap) return;
    PerfScope zone(PerfZone::CaptureWork);
    record_frame(*g_cap, frame);
    g_cap->present_interval = g_present_interval.load(std::memory_order_relaxed);
    g_cap->display_hz = g_present_display_hz.load(std::memory_order_relaxed);
    g_cap->enhanced = g_present_enhanced.load(std::memory_order_relaxed);
    if (g_cap->frames.size() >= g_cap->request.frames || g_stop_requested.load()) {
        end_window();
        return;
    }
    if (g_cap->frames.size() % 15 == 0) set_status(std::format("recording {:.1f} s ({} of {} frames)", g_cap->frames.back().ms_since_start / 1000.0, g_cap->frames.size(), g_cap->request.frames));
}

std::string perf_status() {
    std::lock_guard lock(g_lock);
    if (g_status_until != Clock::time_point{} && Clock::now() > g_status_until) g_status.clear();
    return g_status;
}

bool perf_busy() {
    const State s = g_state.load(std::memory_order_acquire);
    return s == State::Recording || s == State::Analysing;
}

void perf_finish(double seconds) {
    if (g_state.load() == State::Recording) {
        std::lock_guard lock(g_cap_lock);
        if (g_cap && g_state.load() == State::Recording) end_window();
    }
    const auto until = Clock::now() + std::chrono::milliseconds(static_cast<s64>(seconds * 1000));
    while (g_state.load() == State::Analysing && Clock::now() < until) std::this_thread::sleep_for(std::chrono::milliseconds(10));
}

bool perf_report(JsonWriter& json) {
    std::lock_guard lock(g_lock);
    if (g_bundles.empty()) return false;
    json.key("perf_captures").begin_array();
    for (const std::string& b : g_bundles) json.value(b);
    json.end_array();
    return true;
}

}  // namespace ttyd
