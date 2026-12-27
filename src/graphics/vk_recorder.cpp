// The recording thread (vk_recorder.h): a FIFO of the NVN calls that reach the Vulkan back end and the thread that runs them.

#include "graphics/vk_recorder.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <format>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "cpu/stop.h"
#include "diagnostics/perf.h"
#include "graphics/nvn.h"
#include "graphics/nvn_internal.h"
#include "graphics/vk_device.h"
#include "graphics/vk_queue.h"
#include "graphics/vk_survey.h"

#ifdef _WIN32
#include <windows.h>  // (last: its macros collide with the project's headers)
#endif

namespace ttyd {

namespace {

using Clock = std::chrono::steady_clock;

constexpr u32 kRing = 64;           // items in the FIFO: a pass makes about eight and one pass is in flight, so a producer does not wait for a place in the steady state
constexpr u32 kInlineHandles = 16;  // the handles of a submit an item holds (the game submits one)
constexpr u32 kDepthBuckets = 9;    // the histogram of items pending when one is enqueued: 0 to 7 and more
constexpr auto kWaitLimit = std::chrono::seconds(30);  // as every wait on the GPU has a limit (vk_queue.cpp): a wait for the recorder that would not end is a stop that says what it was doing
constexpr auto kEndLimit = std::chrono::seconds(10);

enum class Kind : u8 { Submit, FenceSync, WaitSync, Flush, AcquireArm, FlipCopy, Present, RegisterTexture, Count };
constexpr u32 kKinds = static_cast<u32>(Kind::Count);
constexpr const char* kKindNames[kKinds] = {"submit", "fence_sync", "wait_sync", "flush", "acquire_arm", "flip_copy", "present", "register_texture"};

struct Item {
    Kind kind = Kind::Submit;
    u32 count = 0, index = 0, flip = ~0u;
    u64 epoch = 0, frame = 0;
    NvnQueue* queue = nullptr;
    NvnSync* sync = nullptr;
    NvnWindow* window = nullptr;
    NvnDescriptorPool* textures = nullptr;
    u64 texture = 0, serial = 0;
    std::array<u8, 16> texture_view{};
    u32 crop[4] = {};
    Clock::time_point slot_start{};
    PresentNote note;
    Clock::time_point enqueued{};  // when the game's thread handed the item over: the recorder's start of it less this is how far behind the game it was (an idle recorder: its wake-up)
    FramePassView view;
    u64 handles[kInlineHandles] = {};
    Context ctx;  // the registers of the game's thread at the call: a stop on the recording thread names its thread and the caller of the NVN function
};

// What the game's thread spent waiting for the recorder, by what it waited for.
struct WaitStat {
    std::atomic<u64> calls{0}, blocked{0}, ns_total{0}, ns_max{0};
    void note(bool was_blocked, u64 ns) {
        calls.fetch_add(1, std::memory_order_relaxed);
        if (!was_blocked) return;
        blocked.fetch_add(1, std::memory_order_relaxed);
        ns_total.fetch_add(ns, std::memory_order_relaxed);
        u64 seen = ns_max.load(std::memory_order_relaxed);
        while (ns > seen && !ns_max.compare_exchange_weak(seen, ns, std::memory_order_relaxed)) {}
    }
};

struct Recorder {
    std::mutex producer;  // one thread fills an item at a time
    std::mutex lock;      // the indexes below, and the condition variables
    std::condition_variable work_cv, done_cv;
    u64 tail = 0, done = 0;  // items enqueued and items run (under `lock`)
    std::atomic<u64> tail_a{0}, done_a{0};  // the same, to look without the lock
    u64 previous_present = 0;               // the game's presenting thread's: the Present item of the pass before (vk_recorder_bound_pass)
    Item items[kRing];
    std::atomic<u32> running{~0u};  // the kind of the item the recorder is in, and since when (for the message of a wait that does not end)
    std::atomic<s64> running_since_ns{0};
    WaitStat pass_bound, drain_update, drain_entry, drain_other, drain_end, movie, ring_full;
    std::array<std::atomic<u32>, kNvnFunctionCount> entry_drains, entry_blocked;
    std::atomic<u64> items_run[kKinds], busy_ns[kKinds], busy_max_ns[kKinds], start_lag_ns[kKinds], start_lag_max_ns[kKinds];
    std::atomic<u64> depth[kDepthBuckets];
    std::atomic<u64> oversize_submits{0};
    // The recorder's time for a whole pass (every item from the one after the last present to this present, in ms), by the pass's kind: update passes and render-only passes. The recorder's own
    // thread fills them (reserved once: no allocation in a run of a few hours), the report reads them after a drain. What a pass costs the recording thread, with no capture running.
    std::vector<float> pass_ms[2];
    double pass_acc_ms = 0;
    Recorder() {
        pass_ms[0].reserve(1u << 17);
        pass_ms[1].reserve(1u << 17);
        for (auto& n : entry_drains) n.store(0);
        for (auto& n : entry_blocked) n.store(0);
        for (u32 k = 0; k < kKinds; ++k) items_run[k] = busy_ns[k] = busy_max_ns[k] = start_lag_ns[k] = start_lag_max_ns[k] = 0;
        for (auto& d : depth) d.store(0);
    }
};

// Never destroyed: the thread outlives the static destructors of a process that ends from any thread.
Recorder& R() {
    static Recorder* recorder = new Recorder();
    return *recorder;
}

std::atomic<bool> g_wanted{false}, g_started{false}, g_priority_above{false};
std::string g_why_not;  // written once at nvn_start
std::once_flag g_once;
thread_local bool t_recorder = false;
alignas(16) u8 g_guest_stack[1 << 16];

#ifdef _WIN32
// Avoid migrations and sharing an SMT core between the two serial parts
// of a frame. Leave placement to Windows on small or constrained machines.
struct FrameCores {
    DWORD_PTR update = 0, record = 0;
};
FrameCores frame_cores() {
    DWORD_PTR allowed, system;
    if (GetActiveProcessorGroupCount() != 1 || !GetProcessAffinityMask(GetCurrentProcess(), &allowed, &system) || allowed != system) return {};
    DWORD size = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &size);
    if (!size) return {};
    std::vector<u8> data(size);
    if (!GetLogicalProcessorInformationEx(RelationProcessorCore, reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(data.data()), &size)) return {};
    FrameCores pair;
    unsigned best = 0, cores = 0;
    for (DWORD offset = 0; offset < size;) {
        const auto* info = reinterpret_cast<const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(data.data() + offset);
        offset += info->Size;
        const auto& core = info->Processor;
        if (core.EfficiencyClass < best) continue;
        if (core.EfficiencyClass > best) {
            best = core.EfficiencyClass;
            cores = 0;
        }
        const DWORD_PTR mask = core.GroupMask[0].Mask;
        pair = {pair.record, mask & (~mask + 1)};
        ++cores;
    }
    return cores >= 6 ? pair : FrameCores{};
}
FrameCores g_cores;
thread_local DWORD_PTR t_original_mask = 0;
#endif

u64 ns_since(Clock::time_point t) { return static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - t).count()); }

void run(Recorder& r, Item& it) {
    stop_set_current_context(&it.ctx);
    frame_rate_set_pass_view(&it.view);
    const u32 kind = static_cast<u32>(it.kind);
    const auto started = Clock::now();
    const u64 start_lag = static_cast<u64>(std::max<s64>(0, std::chrono::duration_cast<std::chrono::nanoseconds>(started - it.enqueued).count()));
    r.start_lag_ns[kind].fetch_add(start_lag, std::memory_order_relaxed);
    for (u64 seen = r.start_lag_max_ns[kind].load(std::memory_order_relaxed); start_lag > seen && !r.start_lag_max_ns[kind].compare_exchange_weak(seen, start_lag, std::memory_order_relaxed);) {}
    r.running_since_ns.store(std::chrono::duration_cast<std::chrono::nanoseconds>(started.time_since_epoch()).count(), std::memory_order_relaxed);
    r.running.store(kind, std::memory_order_release);
    switch (it.kind) {
        case Kind::Submit: {
            PerfScope zone(PerfZone::NvnSubmit);
            nvn_queue_submit_body(it.ctx, *it.queue, it.count, it.handles);
            break;
        }
        case Kind::FenceSync: nvn_queue_fence_body(*it.queue, *it.sync, it.epoch); break;
        case Kind::WaitSync: nvn_queue_wait_body(it.ctx, *it.queue, *it.sync); break;
        case Kind::RegisterTexture: nvn_descriptor_write(*it.textures, it.index, it.texture, it.serial, it.texture_view.data(), it.texture_view.size()); break;
        case Kind::Flush: nvn_queue_flush_body(*it.queue); break;
        case Kind::AcquireArm: vk_window_acquire(*it.window, it.index, it.sync, it.epoch); break;
        case Kind::FlipCopy: nvn_queue_flip_copy_body(it.ctx, *it.queue, *it.window, it.index, it.flip, it.crop, it.frame, it.slot_start); break;
        case Kind::Present: {
            PerfScope zone(PerfZone::NvnPresent);
            nvn_queue_present_body(it.ctx, *it.queue, *it.window, it.index, it.frame, it.crop, it.note);
            break;
        }
        case Kind::Count: break;
    }
    const u64 ns = ns_since(started);
    r.running.store(~0u, std::memory_order_release);
    frame_rate_set_pass_view(nullptr);
    stop_set_current_context(nullptr);
    r.items_run[kind].fetch_add(1, std::memory_order_relaxed);
    r.busy_ns[kind].fetch_add(ns, std::memory_order_relaxed);
    r.pass_acc_ms += static_cast<double>(ns) / 1e6;
    if (it.kind == Kind::Present) {
        std::vector<float>& v = r.pass_ms[it.view.pass_index == 0 ? 0 : 1];
        if (v.size() < v.capacity()) v.push_back(static_cast<float>(r.pass_acc_ms));
        r.pass_acc_ms = 0;
    }
    u64 seen = r.busy_max_ns[kind].load(std::memory_order_relaxed);
    while (ns > seen && !r.busy_max_ns[kind].compare_exchange_weak(seen, ns, std::memory_order_relaxed)) {}
}

void recorder_main() {
    perf_thread_register("vk recorder");
#ifdef _WIN32
    if (g_priority_above.load(std::memory_order_relaxed)) SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL);
    if (g_cores.record) SetThreadAffinityMask(GetCurrentThread(), g_cores.record);
#endif
    t_recorder = true;
    Recorder& r = R();
    for (;;) {
        u64 at;
        {
            PerfScope idle(PerfZone::RecorderIdle);
            std::unique_lock lk(r.lock);
            r.work_cv.wait(lk, [&] { return r.done < r.tail; });
            at = r.done;
        }
        run(r, r.items[at % kRing]);
        {
            std::lock_guard lk(r.lock);
            r.done = at + 1;
            r.done_a.store(at + 1, std::memory_order_release);
        }
        r.done_cv.notify_all();
    }
}

void start() {
    std::call_once(g_once, [] {
        std::thread(recorder_main).detach();
        g_started.store(true, std::memory_order_release);
    });
}

struct WaitResult {
    bool done = true, blocked = false;
};

// Blocks the calling thread until item `seq` has run, or `limit` has passed. Never on the recorder (it cannot wait for itself).
WaitResult wait_for(u64 seq, WaitStat& stat, Clock::duration limit) {
    Recorder& r = R();
    WaitResult result;
    if (seq == 0 || t_recorder || r.done_a.load(std::memory_order_acquire) >= seq) {
        stat.note(false, 0);
        return result;
    }
    const auto started = Clock::now();
    result.blocked = true;
    {
        PerfScope zone(PerfZone::RecorderWait);
        std::unique_lock lk(r.lock);
        result.done = r.done_cv.wait_for(lk, limit, [&] { return r.done >= seq; });
    }
    stat.note(true, ns_since(started));
    return result;
}

// The wait that ends the run with a stop that says what the recorder was doing when it does not end.
void wait_or_stop(u64 seq, WaitStat& stat, const char* why) {
    if (wait_for(seq, stat, kWaitLimit).done) return;
    Recorder& r = R();
    const u32 kind = r.running.load(std::memory_order_acquire);
    const s64 since = r.running_since_ns.load(std::memory_order_relaxed);
    const s64 now = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count();
    vk_stop("recorder", std::format("the recording thread did not run item {} within {} s ({}): it has run {} of {} items and is {}", seq, std::chrono::duration_cast<std::chrono::seconds>(kWaitLimit).count(), why, r.done_a.load(),
                                    r.tail_a.load(), kind < kKinds ? std::format("in a {} item for {} ms", kKindNames[kind], (now - since) / 1'000'000) : std::string("between items")));
}

// Fills the next item of the FIFO with the registers of `c`, the pass view and `fill`, and hands it to the recorder.
template <class Fill>
u64 enqueue(Kind kind, Context& c, const FramePassView* view, Fill&& fill) {
    Recorder& r = R();
    start();
    std::lock_guard producing(r.producer);
    u64 at;
    {
        std::unique_lock lk(r.lock);
        if (r.tail - r.done >= kRing) {
            const auto started = Clock::now();
            {
                PerfScope zone(PerfZone::RecorderWait);
                r.done_cv.wait(lk, [&] { return r.tail - r.done < kRing; });
            }
            r.ring_full.note(true, ns_since(started));
        }
        at = r.tail;
        r.depth[std::min<u64>(at - r.done, kDepthBuckets - 1)].fetch_add(1, std::memory_order_relaxed);
    }
    Item& it = r.items[at % kRing];  // the place is free: the recorder has run the item that was here (done > at - kRing)
    it.kind = kind;
    it.count = 0;
    it.index = 0;
    it.flip = ~0u;
    it.epoch = it.frame = 0;
    it.queue = nullptr;
    it.sync = nullptr;
    it.window = nullptr;
    it.slot_start = {};
    it.ctx = c;
    it.view = view ? *view : frame_rate_pass_view();
    fill(it);
    it.enqueued = Clock::now();
    const bool movie = it.view.movie_epoch != 0 || it.view.movie_drawn;
    {
        std::lock_guard lk(r.lock);
        r.tail = at + 1;
        r.tail_a.store(at + 1, std::memory_order_release);
    }
    r.work_cv.notify_one();
    if (movie) wait_or_stop(at + 1, r.movie, "a movie is playing: its decoders write texture memory");  // synchronous, with the same code
    return at + 1;
}

void drain_with(WaitStat& stat, const char* why, u32 entry = ~0u) {
    if (!g_started.load(std::memory_order_acquire) || t_recorder) return;
    Recorder& r = R();
    const u64 target = r.tail_a.load(std::memory_order_acquire);
    if (entry < kNvnFunctionCount) r.entry_drains[entry].fetch_add(1, std::memory_order_relaxed);
    const WaitResult result = wait_for(target, stat, kWaitLimit);
    if (result.blocked && entry < kNvnFunctionCount) r.entry_blocked[entry].fetch_add(1, std::memory_order_relaxed);
    if (!result.done) wait_or_stop(target, stat, why);
}

}  // namespace

// ---- configuration --------------------------------------------------------------------------------------------------------------------------------------------------------------------------

void vk_recorder_configure(const NvnOptions& o) {
    std::string why;
    if (!o.recording_thread) why = "run --recording-thread off, or a run that needs the walk on the game's thread (--guest-scan, --guest-peek)";
    else if (o.capture != CaptureMode::Off) why = "a frame summary is asked for (--capture summary or full): it counts what the walk does";
    else if (o.trace_from || o.trace_to || o.trace_step_from || o.trace_step_to) why = "--trace-commands or --trace-steps";
    else if (o.dump_targets) why = "--dump-targets";
    else if (vk_survey_on()) why = "--texture-survey";
    else if (o.gpu_sync != NvnOptions::GpuSync::Off) why = "--gpu-sync";
    else if (!o.probe_stage.empty()) why = "--probe";
    g_why_not = why;
#ifdef _WIN32
    if (why.empty()) g_cores = frame_cores();
#endif
    g_priority_above.store(o.recorder_priority_above);
    g_wanted.store(why.empty(), std::memory_order_release);
}

bool vk_recorder_active() { return g_wanted.load(std::memory_order_relaxed) && frame_rate_on(); }
bool vk_recorder_started() { return g_started.load(std::memory_order_acquire); }
bool vk_recorder_on_thread() { return t_recorder; }
u64 vk_recorder_guest_stack() { return (reinterpret_cast<u64>(g_guest_stack) + sizeof g_guest_stack - 64) & ~u64{15}; }

// ---- the items ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

u64 vk_recorder_submit(Context& c, NvnQueue& queue, u32 count, const u64* handles) {
    if (count > kInlineHandles) {
        R().oversize_submits.fetch_add(1, std::memory_order_relaxed);
        return 0;
    }
    return enqueue(Kind::Submit, c, nullptr, [&](Item& it) {
        it.queue = &queue;
        it.count = count;
        std::copy_n(handles, count, it.handles);
    });
}

void vk_recorder_register_texture(Context& c, NvnDescriptorPool& pool, u32 id, u64 texture, u64 serial, const u8* view) {
    // Earlier submits still need the old descriptor. Snapshot the view (often on
    // the caller's stack) and publish in submit order. Pool finalization drains us.
    enqueue(Kind::RegisterTexture, c, nullptr, [&](Item& it) {
        it.textures = &pool;
        it.index = id;
        it.texture = texture;
        it.serial = serial;
        if (view) std::copy_n(view, it.texture_view.size(), it.texture_view.begin());
        else it.texture_view.fill(0);
    });
}

u64 vk_recorder_fence_sync(Context& c, NvnQueue& queue, NvnSync& sync, u64 epoch) {
    return enqueue(Kind::FenceSync, c, nullptr, [&](Item& it) {
        it.queue = &queue;
        it.sync = &sync;
        it.epoch = epoch;
    });
}

u64 vk_recorder_wait_sync(Context& c, NvnQueue& queue, NvnSync& sync) {
    return enqueue(Kind::WaitSync, c, nullptr, [&](Item& it) {
        it.queue = &queue;
        it.sync = &sync;
    });
}

u64 vk_recorder_flush(Context& c, NvnQueue& queue) {
    return enqueue(Kind::Flush, c, nullptr, [&](Item& it) { it.queue = &queue; });
}

u64 vk_recorder_acquire_arm(Context& c, NvnWindow& window, u32 index, NvnSync& sync, u64 epoch) {
    return enqueue(Kind::AcquireArm, c, nullptr, [&](Item& it) {
        it.window = &window;
        it.index = index;
        it.sync = &sync;
        it.epoch = epoch;
    });
}

u64 vk_recorder_flip_copy(Context& c, const FramePassView& view, NvnQueue& queue, NvnWindow& window, u32 index, u32 flip, u64 frame, Clock::time_point slot_start) {
    return enqueue(Kind::FlipCopy, c, &view, [&](Item& it) {
        it.queue = &queue;
        it.window = &window;
        it.index = index;
        it.flip = flip;
        it.frame = frame;
        it.slot_start = slot_start;
        std::copy_n(window.crop, 4, it.crop);
    });
}

u64 vk_recorder_present(Context& c, const FramePassView& view, NvnQueue& queue, NvnWindow& window, u32 index, u64 frame, const PresentNote& note) {
    perf_game_present(frame);
    return enqueue(Kind::Present, c, &view, [&](Item& it) {
        it.queue = &queue;
        it.window = &window;
        it.index = index;
        it.frame = frame;
        it.note = note;
        std::copy_n(window.crop, 4, it.crop);
    });
}

// ---- waiting ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------

bool vk_recorder_done(u64 item) { return item == 0 || R().done_a.load(std::memory_order_acquire) >= item; }

void vk_recorder_bound_pass(u64 present_item) {
    Recorder& r = R();
    const u64 previous = r.previous_present;
    r.previous_present = present_item;
    wait_or_stop(previous, r.pass_bound, "the pass before this one has not been recorded");
}

namespace {
std::atomic<u64> g_upload_barrier{0};
}
void vk_recorder_begin_update() {
#ifdef _WIN32
    if (g_cores.update) {
        if (!t_original_mask && vk_recorder_active())
            t_original_mask = SetThreadAffinityMask(GetCurrentThread(), g_cores.update);
        else if (t_original_mask && !vk_recorder_active()) {
            SetThreadAffinityMask(GetCurrentThread(), t_original_mask);
            t_original_mask = 0;
        }
    }
#endif
    if (g_started.load(std::memory_order_acquire))
        g_upload_barrier.store(R().tail_a.load(std::memory_order_acquire), std::memory_order_release);
}
bool vk_recorder_update_pending() { return !vk_recorder_done(g_upload_barrier.load(std::memory_order_acquire)); }
void vk_recorder_wait_previous_pass() {
    u64 target = g_upload_barrier.load(std::memory_order_acquire);
    if (!target) return;
    wait_or_stop(target, R().drain_update, "the update needs the preceding pass's buffers");
    g_upload_barrier.compare_exchange_strong(target, 0, std::memory_order_release);
}
void vk_recorder_drain_entry(u32 nvn_index) { drain_with(R().drain_entry, "an NVN entry point that needs the recorder idle", nvn_index); }
void vk_recorder_drain_other() { drain_with(R().drain_other, "a drain"); }

void vk_recorder_drain_for_end() {
    if (!g_started.load(std::memory_order_acquire) || t_recorder) return;
    Recorder& r = R();
    wait_for(r.tail_a.load(std::memory_order_acquire), r.drain_end, kEndLimit);
}

// ---- the report ----------------------------------------------------------------------------------------------------------------------------------------------------------------------

namespace {

void write_wait(JsonWriter& json, const char* name, const WaitStat& s) {
    const u64 blocked = s.blocked.load(), ns = s.ns_total.load();
    json.key(name).begin_object().field("calls", s.calls.load()).field("blocked", blocked).field("ms_total", static_cast<double>(ns) / 1e6);
    json.field("ms_mean_when_blocked", blocked ? static_cast<double>(ns) / 1e6 / static_cast<double>(blocked) : 0.0).field("ms_max", static_cast<double>(s.ns_max.load()) / 1e6).end_object();
}

}  // namespace

void vk_recorder_report(JsonWriter& json) {
    Recorder& r = R();
    json.key("recording_thread").begin_object();
    json.field("what", "the NVN calls that reach the Vulkan back end (submit, fence, wait, flush, the acquire's arm, the flip ring's copy and the present) run on a thread of their own with the frame-rate enhancement (vk_recorder.h)");
    json.field("wanted", g_wanted.load()).field("started", g_started.load()).field("priority", g_priority_above.load() ? "above normal" : "normal");
    if (!g_wanted.load()) json.field("off_because", g_why_not);
    if (g_started.load()) {
        json.field("ring_items", kRing).field("items_enqueued", r.tail_a.load()).field("items_run", r.done_a.load()).field("submits_too_large_for_an_item_run_on_the_game_thread", r.oversize_submits.load());
        double busy_ms = 0;
        json.key("items").begin_object();
        for (u32 k = 0; k < kKinds; ++k) {
            const u64 n = r.items_run[k].load(), ns = r.busy_ns[k].load();
            busy_ms += static_cast<double>(ns) / 1e6;
            json.key(kKindNames[k]).begin_object().field("count", n).field("ms_total", static_cast<double>(ns) / 1e6).field("ms_mean", n ? static_cast<double>(ns) / 1e6 / static_cast<double>(n) : 0.0);
            json.field("ms_max", static_cast<double>(r.busy_max_ns[k].load()) / 1e6);
            json.field("start_lag_ms_mean", n ? static_cast<double>(r.start_lag_ns[k].load()) / 1e6 / static_cast<double>(n) : 0.0).field("start_lag_ms_max", static_cast<double>(r.start_lag_max_ns[k].load()) / 1e6).end_object();
        }
        json.end_object();
        json.field("recorder_busy_ms_total", busy_ms);
        json.key("ms_per_pass").begin_object();  // the recorder's time for a whole pass (its items from the pass before's present to this one's): no capture is needed for this
        json.field("what", "the recording thread's CPU time for all the items of a pass, by the kind of the pass; the whole run, loads included (the median is the walk's)");
        for (u32 k = 0; k < 2; ++k) {
            std::vector<float> v = r.pass_ms[k];
            std::sort(v.begin(), v.end());
            double sum = 0;
            for (const float x : v) sum += x;
            const auto at = [&](double q) { return v.empty() ? 0.0 : static_cast<double>(v[std::min(v.size() - 1, static_cast<size_t>(q * static_cast<double>(v.size())))]); };
            json.key(k == 0 ? "update" : "render_only").begin_object().field("passes", static_cast<u64>(v.size())).field("mean", v.empty() ? 0.0 : sum / static_cast<double>(v.size())).field("median", at(0.5)).field("p95", at(0.95)).end_object();
        }
        json.end_object();
        json.key("items_pending_when_one_was_enqueued").begin_array();  // [k]: k items waiting (the last: that many or more)
        for (const auto& d : r.depth) json.value(d.load());
        json.end_array();
        json.key("game_thread_waits").begin_object();
        json.field("what", "the game's threads waiting for the recorder at buffer reuse or the render task, an NVN entry that needs it idle, a present, a full FIFO, a movie item or shutdown");
        write_wait(json, "pass_bound_at_present", r.pass_bound);
        write_wait(json, "wait_during_update", r.drain_update);
        write_wait(json, "drain_at_nvn_entry", r.drain_entry);
        write_wait(json, "drain_other", r.drain_other);
        write_wait(json, "movie_item", r.movie);
        write_wait(json, "fifo_full", r.ring_full);
        write_wait(json, "drain_at_the_end_of_the_run", r.drain_end);
        json.key("nvn_entries_that_drained").begin_array();
        for (u32 i = 0; i < kNvnFunctionCount; ++i)
            if (const u32 n = r.entry_drains[i].load()) json.begin_object().field("entry", std::string("nvn") + nvn_name(i)).field("calls", n).field("blocked", r.entry_blocked[i].load()).end_object();
        json.end_array();
        json.end_object();
    }
    json.end_object();
}

}  // namespace ttyd
