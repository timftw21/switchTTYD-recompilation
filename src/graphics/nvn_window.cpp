// NVN windows: the swap chain a game draws into and presents, and the display's virtual vblank (60 Hz, or H Hz with the frame-rate enhancement).
//
// The window's storage and builder are the game's (the builder is plain state, nvn_state.cpp). Facts from the driver (sdk, translated):
//   nvnWindowInitialize (0x460ff0) fails (returns false) without a native window; keeps at most 4 textures (the builder's count, capped
//   at 4: `subs w9, #4; csel`), points each texture back at the window, and starts with no texture on screen (index -1)
//   the builder stores the present interval minus one (WindowBuilderSetPresentInterval, 0x460dd0), the getter adds it back
//   nvnWindowAcquireTexture (0x4614e0) returns 0 for success and writes the texture index; the index goes round the swap chain
//   nvnWindowSetCrop (0x461370) with a zero width or height crops to the whole texture
//
// Pacing (DESIGN.txt section 3, last paragraph): frames follow the game's own present interval against a 60 Hz virtual vblank. With the frame-rate enhancement (frame_rate.h) the
// vblank is H Hz (any rate from 31 to 360, not only a multiple of 30) and every present is at interval 1 of it: the game's interval sets the pace of its steps, not of the flips (the
// step clock is frame_rate.cpp's, which asks nvn_display_clock for the slots). The vblank clock is the host's steady clock, independent of any monitor. nvnQueuePresentTexture
// never blocks: the flip happens at the first vblank that is at least `interval` vblanks after the previous flip, and nvnWindowAcquireTexture waits for a texture to be free (not on
// screen, not waiting for its flip, not already handed out), which is what holds the game's frame rate.
// With the frame-rate enhancement the flips are of the images of a flip ring (vk_queue.h), copies the GPU makes of the finished window texture at the present, and the game's texture is free
// at once: the acquire then waits only while `--flip-queue` presents are queued and not yet flipped, or no ring image is free (nvn_window_acquire, nvn_window_flip_take). The ring's code
// is behind frame_rate_on() or a null flip_ring throughout: the 30 Hz paths are the old ones.

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <deque>
#include <format>
#include <limits>
#include <map>
#include <vector>
#include <stop_token>
#include <thread>

#include <set>

#include "common/time_scale.h"
#include "graphics/frame_rate.h"
#include "diagnostics/perf.h"
#include "graphics/nvn_internal.h"
#include "graphics/nvn_objects.h"
#include "graphics/nvn_window.h"
#include "graphics/vk_display.h"
#include "graphics/vk_draw.h"
#include "graphics/vk_queue.h"
#include "graphics/vk_recorder.h"
#include "graphics/vk_texture.h"

namespace ttyd {

namespace {

constexpr double kVblankSeconds = 1.0 / 60.0;
// The vblank in real time: the 60 Hz of the guest's clock, or H Hz of it with the frame-rate enhancement (frame_rate.h: every present is at interval 1, one flip per slot of the clock).
// run --time-scale makes the guest's clock faster than the host's (common/time_scale.h).
inline double vblank_real_seconds() {
    if (frame_rate_on()) return 1000.0 / (frame_rate_display_hz() * time_scale_milli());
    return kVblankSeconds * 1000.0 / time_scale_milli();
}

struct Display {
    std::mutex lock;
    std::chrono::steady_clock::time_point epoch;
    bool paced = true;
    bool started = false;
    u64 flips = 0, late_flips = 0;
} g_display;

// ttyd's display hook and its headless display diagnostic.
std::atomic<DisplayHook> g_hook{nullptr};
DisplayResetHook g_reset_hook = nullptr;
std::mutex g_hook_lock;
void* g_hook_user = nullptr;  // under g_hook_lock, which also drains an in-flight mailbox callback at shutdown
// Windows with a texture on its way to the screen. Added to under g_display.lock and g_held_lock together (the flip, the window's finalize); vk_display_release_all takes g_held_lock
// alone. Every other holder of g_held_lock already holds g_display.lock and keeps it for a set insert or erase only, so a thread that holds g_display.lock (a stop that comes from inside
// a flip) can take g_held_lock without ever waiting on anything.
std::mutex g_held_lock;
std::set<NvnWindow*> g_held_windows;

}  // namespace

// The interval the window flips at: the game's, unless run --present-interval overrides it (the game still reads back its own: nvnWindowGetPresentInterval). With the frame-rate
// enhancement every pass flips at interval 1 of the H Hz clock (the game's interval is the step clock's, frame_rate.h; run --present-interval is refused with it).
u32 nvn_window_interval(const NvnWindow& window) {
    if (frame_rate_on()) return 1;
    const u32 forced = nvn_options().present_interval;
    // libnx nwindowSetSwapInterval: the compositor enforces a minimum of one refresh below three configured buffers.
    const u32 interval = forced ? forced : window.present_interval;
    return !interval && window.texture_count < 3 ? 1 : interval;
}

namespace {

u64 vblank_at(std::chrono::steady_clock::time_point t) {
    return static_cast<u64>(std::chrono::duration<double>(t - g_display.epoch).count() / vblank_real_seconds());
}

// What the flip ring's pacing did (the frame-rate enhancement only; the run report's nvn.windows[].flip_ring).
struct RingStats {
    u64 deliveries = 0, late_deliveries = 0, max_delivery_lag = 0;
    u64 presents_by_queued[kMaxFlipImages + 1] = {};  // the flips queued and not yet flipped when a present was made (before it joined them)
    u64 acquires = 0, waited = 0;                    // acquires, and the ones that had to wait
    u64 first_wait_queue = 0, first_wait_ring = 0, first_wait_texture = 0;  // what an acquire that waited first waited for: the queue (depth flips queued), a free ring image, the game's own texture
    u64 wait_ns = 0, wait_ns_max = 0;
    u32 free_images_min = ~0u;                       // the fewest free ring images an acquire went on with
    u64 take_waits = 0;                              // presents that had to wait for a ring image (the acquire leaves one free: only a slow release by the display thread)
    // With the recording thread (vk_recorder.h): flips that were due at their slot while the recorder had not yet recorded their copy (the display's frame is not known before), how late they were
    // delivered because of it (from their slot's start), and the flips that were delivered with their frame known when queued.
    u64 waited_for_recording = 0, recording_wait_ns = 0, recording_wait_ns_max = 0;
};

// One window's queue of presents, oldest first: the image index (the texture; with the frame-rate enhancement a flip ring image) and the vblank it flips at. Held in the window's own
// spare words so a window is still one structure; at most one entry per texture (four), or per ring image (kMaxFlipImages).
struct PendingFlips {
    u32 index[kMaxFlipImages];
    u64 vblank[kMaxFlipImages];
    PresentedFrame frames[kMaxFlipImages];  // ring image metadata captured with its GPU copy
    // With the recording thread the copy is recorded after the flip is queued: its frame is known when nvn_window_flip_publish says so (true at once without the recording thread).
    bool frame_ready[kMaxFlipImages] = {};
    u64 present_no[kMaxFlipImages] = {};  // the present (counted from 1, as capture_present's) each queued ring image is for: the readiness measure marks the ones that waited for the recording
    bool head_blocked = false;  // the first entry is due and waits for its frame: the flip timer does not look at its slot again, only at the publication
    u32 count = 0;
    u64 last_flip = 0;
    RingStats ring;
};
std::map<NvnWindow*, PendingFlips> g_pending;  // under g_display.lock
std::condition_variable_any g_flip_wake;
u64 g_flip_revision = 0;  // a newly queued deadline may precede the one the timer is waiting for

// The flip ring's pacing: the queue depth (run --flip-queue) and the ring images that are free (not queued, not on screen, not held by the display thread).
u32 flip_queue_depth() { return std::clamp<u32>(nvn_options().flip_queue, 1, kMaxFlipImages - 4); }

u32 flip_free_mask(const NvnWindow& window) {
    const u32 all = window.flip_count >= 32 ? ~0u : (1u << window.flip_count) - 1;
    u32 busy = window.queued_mask | window.display_hold.load();
    if (window.front >= 0) busy |= 1u << window.front;
    return all & ~busy;
}

PresentedFrame display_frame(NvnWindow& window, u32 index, const u32* crop);
bool deliver(PresentedFrame frame);
void ready_note_waited(u64 present);

void process_flips(NvnWindow& window, u64 now) {
    PendingFlips& pending = g_pending[&window];
    while (pending.count > 0 && pending.vblank[0] <= now) {
        const bool enhanced = frame_rate_on();
        // The display's frame of a ring image is known when its copy is recorded; with the recording thread that is after the present queued the flip. A due flip whose frame is not known
        // yet stays queued (the window's front, the queue and the free images do not change), and nvn_window_flip_publish goes on from here when the recorder has recorded the copy.
        if (enhanced && vk_display_active() && !pending.frame_ready[pending.index[0]]) {
            if (!pending.head_blocked) {
                pending.head_blocked = true;
                ++pending.ring.waited_for_recording;
            }
            return;
        }
        if (pending.head_blocked) {  // it was due since the start of its slot
            pending.head_blocked = false;
            const auto due = g_display.epoch + std::chrono::duration_cast<std::chrono::steady_clock::duration>(std::chrono::duration<double>(static_cast<double>(pending.vblank[0]) * vblank_real_seconds()));
            const u64 late = static_cast<u64>(std::max<s64>(0, std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - due).count()));
            pending.ring.recording_wait_ns += late;
            pending.ring.recording_wait_ns_max = std::max(pending.ring.recording_wait_ns_max, late);
            ready_note_waited(pending.present_no[pending.index[0]]);
        }
        window.front = static_cast<s32>(pending.index[0]);
        window.queued_mask &= ~(1u << pending.index[0]);
        pending.last_flip = pending.vblank[0];
        ++g_display.flips;
        if (vk_display_active()) {
            const u32 index = pending.index[0];
            if (deliver(enhanced ? pending.frames[index] : display_frame(window, index, window.crop)) && enhanced) {
                const u64 lag = now - pending.last_flip;
                ++pending.ring.deliveries;
                pending.ring.late_deliveries += lag > 0;
                pending.ring.max_delivery_lag = std::max(pending.ring.max_delivery_lag, lag);
            }
        }
        for (u32 i = 1; i < pending.count; ++i) {
            pending.index[i - 1] = pending.index[i];
            pending.vblank[i - 1] = pending.vblank[i];
        }
        --pending.count;
    }
}

// An update, a movie upload or a load can occupy the producer across multiple vblanks.
// Deliver queued images at their deadlines even while the guest is working on its next frame.
void notify_flip_timer() {
    static std::jthread timer([](std::stop_token stop) {
        perf_thread_register("display flips");
        std::unique_lock lock(g_display.lock);
        while (!stop.stop_requested()) {
            const u64 revision = g_flip_revision;
            u64 earliest = ~u64{0};
            const u64 now = vblank_at(std::chrono::steady_clock::now());
            for (auto& [window, pending] : g_pending) {
                process_flips(*window, now);
                if (pending.count && !pending.head_blocked) earliest = std::min(earliest, pending.vblank[0]);  // (a flip that waits for its frame is due already: the publication wakes the timer)
            }
            auto changed = [&] { return revision != g_flip_revision; };
            if (earliest == ~u64{0}) {
                g_flip_wake.wait(lock, stop, changed);
            } else {
                const auto delta = std::chrono::duration<double>(static_cast<double>(earliest) * vblank_real_seconds());
                g_flip_wake.wait_until(lock, stop, g_display.epoch + std::chrono::ceil<std::chrono::steady_clock::duration>(delta), changed);
            }
        }
    });
    ++g_flip_revision;
    g_flip_wake.notify_one();
}

}  // namespace

// ---- the display hook (vk_display.h) ---------------------------------------------------------------------------------------------------------------

void vk_display_set_hook(DisplayHook hook, void* user, DisplayResetHook reset) {
    std::lock_guard lock(g_hook_lock);
    g_hook_user = user;
    g_reset_hook = reset;
    g_hook.store(hook, std::memory_order_release);
}

bool vk_display_active() { return g_hook.load(std::memory_order_acquire) != nullptr; }

namespace {

// Read image, crop and orientation on the producing thread while they describe this frame.
PresentedFrame display_frame(NvnWindow& window, u32 index, const u32* crop) {
    PresentedFrame frame;
    if (window.flip_ring) {  // the frame-rate enhancement: `index` is a ring image, made by vk_flip_copy (the display thread waits for that copy on the game queue's timeline)
        const VkFlipRing& ring = *window.flip_ring;
        if (index >= ring.count) return frame;
        frame.timeline = window.flip_queue[index] ? window.flip_queue[index]->timeline : VK_NULL_HANDLE;
        frame.value = window.flip_value[index];
        frame.image = ring.image[index];
        frame.format = ring.format;
        frame.width = ring.width;
        frame.height = ring.height;
    } else {
        NvnTexture* texture = window.textures[index];
        if (!texture) return frame;
        VkImageRec& image = vk_texture_image(*texture);
        frame.timeline = window.ready_queue[index] ? window.ready_queue[index]->timeline : VK_NULL_HANDLE;
        frame.value = window.ready_value[index];
        frame.image = image.samples == VK_SAMPLE_COUNT_1_BIT ? image.image : image.resolved.image;
        frame.format = image.format;
        frame.width = image.width;
        frame.height = image.height;
    }
    NvnTexture* first = window.textures[0];
    const RenderScale scale = first ? vk_texture_image(*first).scale : RenderScale{};
    frame.set_crop(crop[0], crop[1], crop[2], crop[3], scale);
    frame.flip_y = vk_origin_lower_left();
    frame.interval = nvn_window_interval(window);
    frame.window = &window;
    frame.index = index;
    return frame;
}

bool deliver(PresentedFrame frame) {
    if (!frame.window) return false;
    std::lock_guard callback(g_hook_lock);
    const DisplayHook hook = g_hook.load(std::memory_order_relaxed);
    if (!hook) return false;
    frame.number = g_display.flips;
    frame.window->display_hold.fetch_or(1u << frame.index);
    {
        std::lock_guard held(g_held_lock);
        g_held_windows.insert(frame.window);
    }
    hook(g_hook_user, frame);
    return true;
}

}  // namespace

// No g_display.lock here, on purpose. A run can end from any thread, including one that holds g_display.lock (a stop inside a flip), and ending joins the display thread, which is
// releasing textures at the same moment: if releasing took g_display.lock the two would wait for each other. The hold is an atomic, so a release is one atomic AND and the game's
// acquire (which reads it under g_display.lock) sees it at its next look.
void vk_display_release(NvnWindow& window, u32 index) { window.display_hold.fetch_and(~(1u << index)); }

// Also safe from a thread that holds g_display.lock (see g_held_lock): it never takes that lock and never waits for one that a thread holding it could be the owner of.
void vk_display_release_all() {
    std::lock_guard held(g_held_lock);
    for (NvnWindow* window : g_held_windows) window->display_hold.store(0);
}


// ---- run --fake-display <ms> (a diagnostic): a display thread's holds without a window -------------------------------------------------------------------------------------
// ttyd's display thread cannot run headless, so the rules it works by are exercised here: the hook is set, every flip is reported to it as ttyd's is (a PresentedFrame of the ring
// image), the frame it replaces is released `ms` after the replacing flip (the display holds the frame on screen until the next one arrives and its own blit is done) and after the GPU
// work that made it has completed (the wait the display's blit makes on the frame's timeline value), and the last frame is held for ever. The flip ring's pacing then runs against holds
// like play's; the report's nvn.fake_display counts the frames and any frame whose image, timeline or value was missing.
namespace {
struct FakeDisplay {
    struct Held {
        std::chrono::steady_clock::time_point at;
        NvnWindow* window;
        u32 index;
        VkSemaphore timeline;
        u64 value;
    };
    std::mutex lock;
    std::condition_variable_any wake;
    std::deque<Held> held;
    bool have_current = false;
    PresentedFrame current;
    std::chrono::milliseconds hold{0};
    std::atomic<u64> frames{0}, bad_frames{0}, released{0}, gpu_waits_timed_out{0};
    std::atomic<u32> most_held{0};
    std::jthread thread;
} g_fake;

void fake_hook(void*, const PresentedFrame& frame) {
    ++g_fake.frames;
    if (frame.image == VK_NULL_HANDLE || frame.timeline == VK_NULL_HANDLE || frame.value == 0 || frame.width == 0 || frame.height == 0 || !frame.window || frame.window->display_hold.load() == 0) ++g_fake.bad_frames;
    {
        std::lock_guard lock(g_fake.lock);
        if (g_fake.have_current) g_fake.held.push_back({std::chrono::steady_clock::now() + g_fake.hold, g_fake.current.window, g_fake.current.index, g_fake.current.timeline, g_fake.current.value});
        g_fake.current = frame;
        g_fake.have_current = true;
        const u32 in_hold = static_cast<u32>(std::popcount(frame.window ? frame.window->display_hold.load() : 0u));
        u32 most = g_fake.most_held.load();
        while (in_hold > most && !g_fake.most_held.compare_exchange_weak(most, in_hold)) {}
    }
    g_fake.wake.notify_one();
}

void fake_loop(std::stop_token stop) {
    perf_thread_register("fake display");
    std::unique_lock lock(g_fake.lock);
    while (!stop.stop_requested()) {
        if (g_fake.held.empty()) {
            g_fake.wake.wait(lock, stop, [] { return !g_fake.held.empty(); });
            continue;
        }
        const auto next = g_fake.held.front();
        if (std::chrono::steady_clock::now() < next.at) {
            g_fake.wake.wait_until(lock, stop, next.at, [] { return false; });
            continue;
        }
        lock.unlock();
        VkSemaphoreWaitInfo wait{};
        wait.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
        VkSemaphore timeline = next.timeline;
        u64 value = next.value;
        wait.semaphoreCount = 1;
        wait.pSemaphores = &timeline;
        wait.pValues = &value;
        if (vkWaitSemaphores(vk().device, &wait, 2'000'000'000ull) != VK_SUCCESS) ++g_fake.gpu_waits_timed_out;
        vk_display_release(*next.window, next.index);
        ++g_fake.released;
        lock.lock();
        g_fake.held.pop_front();
        g_fake.wake.notify_all();
    }
}

bool fake_reset(void*) {
    std::unique_lock lock(g_fake.lock);
    g_fake.have_current = false;
    return g_fake.wake.wait_for(lock, std::chrono::seconds(3), [] { return g_fake.held.empty(); });
}
}  // namespace

// ---- the readiness measure (nvn_window.h): when did each flip's GPU work complete, against the start of its slot ----------------------------------------------------------------------------
// The game thread writes a ring entry for the present (its slot's start, the lag still pending) and registers one vk_queue_after on the flip copy's timeline value; the callback, on the queue's
// completion thread (or on the game thread, in the rare case that the value was already reached), computes the lag and adds it to the whole run's histogram (a mutex: its own thread). The capture's
// analysis reads the ring by present number (presents are at most a few hundred behind it) and the run report the histogram.
namespace {

constexpr u32 kReadyRing = 8192;                       // presents (a capture window is at most 3600, and its analysis runs within seconds of its end)
constexpr double kLagBucketMs = 0.02, kLagFromMs = -50.0;  // the whole run's histogram: 10,000 buckets of 0.02 ms from -50 to +150 ms (the ends take what lies beyond; the maximum and minimum are exact)
constexpr u32 kLagBuckets = 10000;
constexpr u32 kLagPending = 0x7fc00000u;               // a quiet NaN: the copy has not completed

struct ReadyEntry {
    std::atomic<u64> present{0};
    std::atomic<s64> slot_ns{0};                       // the slot's start, steady clock nanoseconds
    std::atomic<u32> lag_bits{kLagPending};            // the lag in ms as a float
    std::atomic<u8> waited{0};                         // the flip was due at its slot and waited for the recording thread's copy (vk_recorder.h)
};
ReadyEntry g_ready_ring[kReadyRing];

// Each ring present's timeline (the performance capture's frames[]: nvn_present_timeline): written by nvn_window_present under the display lock, read by present number.
struct PresentTimelineNote {
    std::atomic<u64> present{0};
    std::atomic<s64> present_ns{0}, acquire_ns{0}, slot_ns{0};
    std::atomic<u32> queued{0};
};
PresentTimelineNote g_present_notes[kReadyRing];
s64 g_last_acquire_ns = 0;  // (the display lock) when the game's last acquire of the ring's pacing returned

s64 steady_ns(std::chrono::steady_clock::time_point t) { return std::chrono::duration_cast<std::chrono::nanoseconds>(t.time_since_epoch()).count(); }

struct ReadyStats {
    std::mutex lock;
    std::atomic<u64> armed{0};
    u64 measured = 0, late = 0;
    double min_ms = 0, max_ms = 0;
    std::vector<u32> histogram = std::vector<u32>(kLagBuckets, 0);
    bool have_window = false;
    u64 window_first = 0, window_count = 0;
    FlipReadiness window;
} g_ready;

void ready_reset() {
    std::lock_guard lock(g_ready.lock);
    g_ready.armed = 0;
    g_ready.measured = g_ready.late = 0;
    g_ready.min_ms = g_ready.max_ms = 0;
    std::fill(g_ready.histogram.begin(), g_ready.histogram.end(), 0u);
    g_ready.have_window = false;
    g_ready.window = {};
    for (ReadyEntry& e : g_ready_ring) e.present.store(0, std::memory_order_relaxed);
}

void ready_complete(u64 present) {
    const s64 now_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
    ReadyEntry& e = g_ready_ring[present % kReadyRing];
    if (e.present.load(std::memory_order_acquire) != present) return;
    const double lag_ms = static_cast<double>(now_ns - e.slot_ns.load(std::memory_order_relaxed)) / 1e6;
    e.lag_bits.store(std::bit_cast<u32>(static_cast<float>(lag_ms)), std::memory_order_release);
    std::lock_guard lock(g_ready.lock);
    if (g_ready.measured == 0) g_ready.min_ms = g_ready.max_ms = lag_ms;
    g_ready.min_ms = std::min(g_ready.min_ms, lag_ms);
    g_ready.max_ms = std::max(g_ready.max_ms, lag_ms);
    ++g_ready.measured;
    g_ready.late += lag_ms > 0;
    const double bucket = std::floor((lag_ms - kLagFromMs) / kLagBucketMs);
    ++g_ready.histogram[bucket < 0 ? 0 : bucket >= kLagBuckets ? kLagBuckets - 1 : static_cast<u32>(bucket)];
}

// The value at rank floor(q * n) of the sorted lags (the performance capture's percentile), from the histogram: the middle of the bucket it falls in (the ends: the exact extreme).
double ready_quantile(double q) {
    if (g_ready.measured == 0) return 0;
    const u64 rank = std::min<u64>(g_ready.measured - 1, static_cast<u64>(q * static_cast<double>(g_ready.measured)));
    u64 seen = 0;
    for (u32 i = 0; i < kLagBuckets; ++i) {
        seen += g_ready.histogram[i];
        if (seen > rank) {
            if (i == 0) return g_ready.min_ms;
            if (i == kLagBuckets - 1) return g_ready.max_ms;
            return std::clamp(kLagFromMs + (static_cast<double>(i) + 0.5) * kLagBucketMs, g_ready.min_ms, g_ready.max_ms);
        }
    }
    return g_ready.max_ms;
}

void ready_write(JsonWriter& json, u64 flips, u64 late, double min_ms, double median_ms, double p95_ms, double p99_ms, double max_ms) {
    json.field("flips_measured", flips).field("frames_ready_late", late).field("share_ready_late", flips ? static_cast<double>(late) / static_cast<double>(flips) : 0.0);
    json.key("lag_ms").begin_object().field("min", min_ms).field("median", median_ms).field("p95", p95_ms).field("p99", p99_ms).field("max", max_ms).end_object();
}

// A flip that was due while the recording thread had not recorded its copy was delivered when it had: marks the present (a flip of the readiness measure's ring) for the capture window's count.
void ready_note_waited(u64 present) {
    ReadyEntry& e = g_ready_ring[present % kReadyRing];
    if (e.present.load(std::memory_order_acquire) == present) e.waited.store(1, std::memory_order_relaxed);
}

}  // namespace

void nvn_flip_readiness_arm(VkQueueData& queue, u64 value, u64 present, std::chrono::steady_clock::time_point slot_start) {
    if (slot_start == std::chrono::steady_clock::time_point{} || value == 0) return;
    ReadyEntry& e = g_ready_ring[present % kReadyRing];
    e.lag_bits.store(kLagPending, std::memory_order_relaxed);
    e.waited.store(0, std::memory_order_relaxed);
    e.slot_ns.store(std::chrono::duration_cast<std::chrono::nanoseconds>(slot_start.time_since_epoch()).count(), std::memory_order_relaxed);
    e.present.store(present, std::memory_order_release);
    g_ready.armed.fetch_add(1, std::memory_order_relaxed);
    vk_queue_after(queue, value, [present] { ready_complete(present); });  // one pointer-sized capture: no allocation of the function's own
}

bool nvn_present_timeline(u64 present, PresentTimeline& out) {
    const PresentTimelineNote& note = g_present_notes[present % kReadyRing];
    if (note.present.load(std::memory_order_acquire) != present) return false;
    const s64 at = note.present_ns.load(std::memory_order_relaxed), acquired = note.acquire_ns.load(std::memory_order_relaxed);
    out.queued = note.queued.load(std::memory_order_relaxed);
    out.acquire_to_present_ms = acquired ? static_cast<double>(at - acquired) / 1e6 : 0.0;
    out.present_to_slot_ms = static_cast<double>(note.slot_ns.load(std::memory_order_relaxed) - at) / 1e6;
    return note.present.load(std::memory_order_acquire) == present;
}

FlipReadiness nvn_flip_readiness_window(u64 first_present, u32 count, std::vector<double>* lags) {
    FlipReadiness out;
    std::vector<double> values;
    values.reserve(count);
    if (lags) lags->assign(count, std::numeric_limits<double>::quiet_NaN());
    const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    for (u32 i = 0; i < count; ++i) {
        const u64 present = first_present + i;
        const ReadyEntry& e = g_ready_ring[present % kReadyRing];
        for (;;) {
            if (e.present.load(std::memory_order_acquire) != present) break;  // no lag for this present (not a ring flip, an unpaced run), or the ring has moved on
            const u32 bits = e.lag_bits.load(std::memory_order_acquire);
            if (bits != kLagPending) {
                out.waited_for_recording += e.waited.load(std::memory_order_relaxed);
                values.push_back(static_cast<double>(std::bit_cast<float>(bits)));
                if (lags) (*lags)[i] = values.back();
                break;
            }
            if (std::chrono::steady_clock::now() >= until) {
                ++out.pending;
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }
    out.flips = values.size();
    for (const double v : values) out.late += v > 0;
    if (!values.empty()) {
        std::sort(values.begin(), values.end());
        auto at = [&](double q) { return values[std::min(values.size() - 1, static_cast<size_t>(q * static_cast<double>(values.size())))]; };
        out.min_ms = values.front();
        out.median_ms = at(0.5);
        out.p95_ms = at(0.95);
        out.p99_ms = at(0.99);
        out.max_ms = values.back();
    }
    std::lock_guard lock(g_ready.lock);
    g_ready.have_window = true;
    g_ready.window_first = first_present;
    g_ready.window_count = count;
    g_ready.window = out;
    return out;
}

void nvn_flip_readiness_report(JsonWriter& json) {
    std::lock_guard lock(g_ready.lock);
    const u64 armed = g_ready.armed.load(std::memory_order_relaxed);
    json.key("readiness").begin_object();
    json.field("what", "per flip of the ring in a paced run: the time its copy's GPU work completed (the queue's completion thread) minus the start of the slot it flips at; negative is ready early, positive is a frame that reaches the screen late");
    json.field("flips_armed", armed).field("flips_pending", armed - std::min(armed, g_ready.measured));
    ready_write(json, g_ready.measured, g_ready.late, g_ready.min_ms, ready_quantile(0.5), ready_quantile(0.95), ready_quantile(0.99), g_ready.max_ms);
    json.field("quantiles", "from a histogram of 0.02 ms buckets (the minimum and maximum are exact)");
    if (g_ready.have_window) {
        json.key("window").begin_object().field("first_present", g_ready.window_first).field("presents", g_ready.window_count).field("flips_pending", g_ready.window.pending);
        ready_write(json, g_ready.window.flips, g_ready.window.late, g_ready.window.min_ms, g_ready.window.median_ms, g_ready.window.p95_ms, g_ready.window.p99_ms, g_ready.window.max_ms);
        json.end_object();
    }
    json.end_object();
}

void nvn_fake_display_start(u32 hold_ms) {
    g_fake.hold = std::chrono::milliseconds(hold_ms);
    g_fake.thread = std::jthread(fake_loop);
    vk_display_set_hook(&fake_hook, nullptr, &fake_reset);
}

void nvn_display_start(bool paced) {
    std::lock_guard lock(g_display.lock);
    g_display.paced = paced;
    g_display.started = false;
    g_display.flips = 0;
    g_pending.clear();
    ready_reset();
}

u64 nvn_display_flips() {
    std::lock_guard lock(g_display.lock);
    return g_display.flips;
}

u64 nvn_display_late_flips() {
    std::lock_guard lock(g_display.lock);
    return g_display.late_flips;
}

void nvn_display_report(JsonWriter& json) {
    std::lock_guard lock(g_display.lock);
    json.key("windows").begin_array();
    for (const auto& [window, pending] : g_pending) {
        json.begin_object().field("textures", window->texture_count).field("active_textures", window->active_count).field("game_present_interval", window->present_interval).field("presents", window->presents);
        json.field("queued_flips_at_the_end", pending.count);
        if (window->flip_ring) {  // the frame-rate enhancement (only then is there a ring: a 30 Hz report has none of this)
            const VkFlipRing& ring = *window->flip_ring;
            const RingStats& s = pending.ring;
            json.key("flip_ring").begin_object().field("images", ring.count).field("width", ring.width).field("height", ring.height).field("vk_format", static_cast<u32>(ring.format)).field("image_bytes", ring.bytes_each);
            json.field("queue_depth", flip_queue_depth()).field("copies", ring.copies);
            json.field("frames_delivered", s.deliveries).field("delivered_at_least_one_slot_late", s.late_deliveries).field("max_delivery_lag_slots", s.max_delivery_lag);
            // (the recording thread, vk_recorder.h: a flip that was due while the recorder had not yet recorded its copy waits for it; how long after the start of its slot it was delivered)
            json.field("flips_waiting_for_recording", s.waited_for_recording).field("recording_wait_ms_total", static_cast<double>(s.recording_wait_ns) / 1e6).field("recording_wait_ms_max", static_cast<double>(s.recording_wait_ns_max) / 1e6);
            json.key("queued_flips_at_each_present").begin_array();  // [k]: presents made with k flips queued and not yet flipped (a 1 is the window's old two-texture pacing; deeper is the queue absorbing an overrun)
            for (u32 i = 0; i <= ring.count && i <= kMaxFlipImages; ++i) json.value(s.presents_by_queued[i]);
            json.end_array();
            json.key("acquire").begin_object().field("calls", s.acquires).field("waited", s.waited).field("wait_ms_total", static_cast<double>(s.wait_ns) / 1e6);
            json.field("wait_ms_mean_per_acquire", s.acquires ? static_cast<double>(s.wait_ns) / 1e6 / static_cast<double>(s.acquires) : 0.0).field("wait_ms_max", static_cast<double>(s.wait_ns_max) / 1e6);
            json.field("first_wait_for_queue", s.first_wait_queue).field("first_wait_for_ring_image", s.first_wait_ring).field("first_wait_for_game_texture", s.first_wait_texture);
            json.field("free_ring_images_min", s.free_images_min == ~0u ? 0u : s.free_images_min).field("presents_that_waited_for_a_ring_image", s.take_waits).end_object();
            json.end_object();
        }
        json.end_object();
    }
    json.end_array();
    if (g_fake.hold.count() || g_fake.frames.load()) {  // run --fake-display
        json.key("fake_display").begin_object().field("hold_ms", static_cast<u64>(g_fake.hold.count())).field("frames", g_fake.frames.load()).field("released", g_fake.released.load()).field("bad_frames", g_fake.bad_frames.load());
        json.field("most_images_held_at_a_flip", g_fake.most_held.load()).field("gpu_waits_timed_out", g_fake.gpu_waits_timed_out.load()).end_object();
    }
}

bool nvn_display_clock(u64& now_slot, u64& last_slot) {
    std::lock_guard lock(g_display.lock);
    if (!g_display.paced || !g_display.started) return false;
    now_slot = vblank_at(std::chrono::steady_clock::now());
    u64 last = 0;
    for (const auto& [window, pending] : g_pending) last = std::max(last, pending.count ? pending.vblank[pending.count - 1] : pending.last_flip);
    last_slot = last;
    return true;
}

double nvn_display_slot_seconds() { return vblank_real_seconds(); }

void nvn_display_reset(bool replace_images) {
    // Discard deadlines from the old clock before changing its period. No producer can queue a new flip between steps.
    {
        std::lock_guard lock(g_display.lock);
        g_display.started = false;
        for (auto& [window, pending] : g_pending) {
            pending.count = 0;
            pending.head_blocked = false;
            pending.last_flip = 0;
            window->queued_mask = 0;
            window->front = -1;
        }
        ++g_flip_revision;
        g_flip_wake.notify_one();
    }
    if (!replace_images) return;
    bool released;
    {
        std::lock_guard callback(g_hook_lock);
        released = !g_reset_hook || g_reset_hook(g_hook_user);
    }
    if (!released) vk_stop("display", "the display did not release its images for a settings change");
    vk_display_release_all();
    std::lock_guard lock(g_display.lock);
    for (auto& [window, pending] : g_pending) {
        vk_flip_ring_free(*window, true);
        std::fill_n(pending.frames, kMaxFlipImages, PresentedFrame{});
        std::fill_n(pending.frame_ready, kMaxFlipImages, false);
    }
}

std::chrono::steady_clock::time_point nvn_window_present(NvnWindow& window, u32 index, u32 flip, bool defer_frame) {
    // (A stop does not happen under the display lock: its report asks for the lock.) The ring image was taken for this present by nvn_window_flip_take and nothing else queues one.
    std::unique_lock lock(g_display.lock);
    if (flip != ~0u && (flip >= window.flip_count || (window.queued_mask & (1u << flip)))) {
        const u32 queued = window.queued_mask;
        lock.unlock();
        vk_stop("flip ring", std::format("a present of ring image {} that is not free (queued mask {:#x}, {} images)", flip, queued, window.flip_count));
    }
    if (!g_display.started) {
        g_display.started = true;
        g_display.epoch = std::chrono::steady_clock::now();
    }
    const u64 now = vblank_at(std::chrono::steady_clock::now());
    PendingFlips& pending = g_pending[&window];
    const u32 interval = nvn_window_interval(window);
    const u64 previous = pending.count ? pending.vblank[pending.count - 1] : pending.last_flip;
    const u64 target = !g_display.paced ? now : interval == 0 ? std::max(now, previous) : std::max(now + 1, previous + interval);
    if (g_display.paced && interval && now + 1 > previous + interval && previous != 0) ++g_display.late_flips;
    if (flip != ~0u) {  // the frame-rate enhancement: the ring image `flip` flips, and the game's texture is free at once
        if (vk_display_active()) {
            // The frame is known now (the copy is recorded: the present is on the game's thread), or, with the recording thread, when the recorder publishes it (nvn_window_flip_publish).
            pending.frame_ready[flip] = !defer_frame;
            pending.present_no[flip] = window.presents + 1;  // (++window.presents below: the present's number, as capture_present counts it)
            if (!defer_frame) pending.frames[flip] = display_frame(window, flip, window.crop);
            if (g_display.paced && pending.count == 0) notify_flip_timer();
        }
        ++pending.ring.presents_by_queued[pending.count];
        pending.index[pending.count] = flip;
        pending.vblank[pending.count] = target;
        ++pending.count;
        window.queued_mask |= 1u << flip;
    } else {
        if (pending.count < 4) {
            pending.index[pending.count] = index;
            pending.vblank[pending.count] = target;
            ++pending.count;
        }
        window.queued_mask |= 1u << index;
    }
    window.acquired_mask &= ~(1u << index);
    ++window.presents;
    frame_rate_note_present(target, std::max<u32>(window.present_interval, 1));
    // The readiness measure's reference: when the slot this flip is queued for starts (the clock of process_flips and the flip timer). Only a flip of the ring in a paced run has one.
    std::chrono::steady_clock::time_point slot_start{};
    if (flip != ~0u && g_display.paced) {
        slot_start = g_display.epoch + std::chrono::duration_cast<std::chrono::steady_clock::duration>(std::chrono::duration<double>(static_cast<double>(target) * vblank_real_seconds()));
        PresentTimelineNote& note = g_present_notes[window.presents % kReadyRing];
        note.present_ns.store(steady_ns(std::chrono::steady_clock::now()), std::memory_order_relaxed);
        note.acquire_ns.store(g_last_acquire_ns, std::memory_order_relaxed);
        note.slot_ns.store(steady_ns(slot_start), std::memory_order_relaxed);
        note.queued.store(pending.count - 1, std::memory_order_relaxed);  // the flips queued ahead of this one
        note.present.store(window.presents, std::memory_order_release);
    }
    process_flips(window, now);
    return slot_start;
}

// The index of the next texture the game may draw into; waits (sleeping until the next vblank) while every texture is busy.
u32 nvn_window_acquire(NvnWindow& window) {
    const u32 count = std::max<u32>(window.active_count ? window.active_count : window.texture_count, 1);
    const bool ring = frame_rate_on();
    std::chrono::steady_clock::time_point waited_from{};  // (the flip ring's pacing) when this call first had to wait, and for what
    int waited_for = 0;
    for (;;) {
        std::chrono::steady_clock::time_point wake;
        {
            std::lock_guard lock(g_display.lock);
            if (!g_display.started) {
                g_display.started = true;
                g_display.epoch = std::chrono::steady_clock::now();
            }
            const auto now = std::chrono::steady_clock::now();
            process_flips(window, vblank_at(now));
            const u32 next = static_cast<u32>((window.last_acquired + 1)) % count;
            if (ring) {
                // The game's texture is free once its present has been recorded (vk_flip_copy: the next draws into it are behind the copy on the same queue). What holds the game back is
                // the queue of flips: at most flip_queue_depth() presents queued and not yet flipped (the frames the game may be ahead of the screen by), and a ring image to copy into.
                PendingFlips& pending = g_pending[&window];
                const u32 free_images = window.flip_count ? flip_free_mask(window) : 1u;  // (no ring before the first present)
                const bool texture_free = (window.acquired_mask & (1u << next)) == 0;
                const bool queue_free = pending.count < flip_queue_depth();
                if (!g_display.paced || (texture_free && queue_free && free_images)) {
                    window.last_acquired = static_cast<s32>(next);
                    window.acquired_mask |= 1u << next;
                    g_last_acquire_ns = steady_ns(now);
                    RingStats& s = pending.ring;
                    ++s.acquires;
                    if (window.flip_count) s.free_images_min = std::min<u32>(s.free_images_min, static_cast<u32>(std::popcount(free_images)));
                    if (waited_for) {
                        const u64 ns = static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(now - waited_from).count());
                        ++s.waited;
                        s.wait_ns += ns;
                        s.wait_ns_max = std::max(s.wait_ns_max, ns);
                        ++(waited_for == 1 ? s.first_wait_queue : waited_for == 2 ? s.first_wait_ring : s.first_wait_texture);
                    }
                    return next;
                }
                if (!waited_for) {
                    waited_from = now;
                    waited_for = !queue_free ? 1 : !free_images ? 2 : 3;
                }
                // The oldest queued flip frees a place in the queue (and a ring image) at its vblank. A ring image only the display thread holds is released within a frame of the
                // display's: look again in a millisecond (and the game's own texture is not handed out again before its present: nothing to wait for but a look).
                const u64 due = pending.count ? pending.vblank[0] : vblank_at(now) + 1;
                wake = g_display.epoch + std::chrono::duration_cast<std::chrono::steady_clock::duration>(std::chrono::duration<double>(static_cast<double>(due) * vblank_real_seconds()));
                const bool poll = queue_free && (!free_images ? window.display_hold.load() != 0 : true);
                if (poll && wake > now + std::chrono::milliseconds(1)) wake = now + std::chrono::milliseconds(1);
            } else {
                const bool held = (window.display_hold.load() & (1u << next)) != 0;  // the display thread still reads it (never set in a headless run)
                const bool free = ((window.queued_mask | window.acquired_mask) & (1u << next)) == 0 && window.front != static_cast<s32>(next) && !held;
                if ((free || !g_display.paced) && !held) {
                    window.last_acquired = static_cast<s32>(next);
                    window.acquired_mask |= 1u << next;
                    return next;
                }
                // Busy: the front texture is released by the next flip, due at the vblank of the oldest queued present. A texture only the display holds is released within a frame of the
                // display's: look again in a millisecond.
                const PendingFlips& pending = g_pending[&window];
                const u64 due = pending.count ? pending.vblank[0] : vblank_at(now) + 1;
                wake = g_display.epoch + std::chrono::duration_cast<std::chrono::steady_clock::duration>(std::chrono::duration<double>(static_cast<double>(due) * vblank_real_seconds()));
                if (held && wake > now + std::chrono::milliseconds(1)) wake = now + std::chrono::milliseconds(1);
            }
        }
        PerfScope zone(PerfZone::NvnAcquireWait);
        std::this_thread::sleep_until(wake);
    }
}

u32 nvn_window_flip_images() { return std::min<u32>(kMaxFlipImages, flip_queue_depth() + 5); }

u32 nvn_window_flip_take(NvnWindow& window) {
    bool waited = false;
    for (;;) {
        std::chrono::steady_clock::time_point wake;
        {
            std::lock_guard lock(g_display.lock);
            if (!g_display.started) {
                g_display.started = true;
                g_display.epoch = std::chrono::steady_clock::now();
            }
            const auto now = std::chrono::steady_clock::now();
            process_flips(window, vblank_at(now));
            const u32 free = flip_free_mask(window);
            const u32 count = window.flip_count;
            if (free) {
                const u32 start = static_cast<u32>(window.flip_last + 1) % count;  // round robin: the image that has been free longest
                for (u32 k = 0; k < count; ++k) {
                    const u32 i = (start + k) % count;
                    if (free & (1u << i)) {
                        window.flip_last = static_cast<s32>(i);
                        if (waited) ++g_pending[&window].ring.take_waits;
                        return i;
                    }
                }
            }
            waited = true;
            const PendingFlips& pending = g_pending[&window];
            const u64 due = pending.count ? pending.vblank[0] : vblank_at(now) + 1;
            wake = g_display.epoch + std::chrono::duration_cast<std::chrono::steady_clock::duration>(std::chrono::duration<double>(static_cast<double>(due) * vblank_real_seconds()));
            if (window.display_hold.load() != 0 && wake > now + std::chrono::milliseconds(1)) wake = now + std::chrono::milliseconds(1);  // a held image is released at any time
        }
        PerfScope zone(PerfZone::NvnAcquireWait);
        std::this_thread::sleep_until(wake);
    }
}

void nvn_window_flip_reset(NvnWindow& window) {
    std::lock_guard lock(g_display.lock);
    PendingFlips& pending = g_pending[&window];
    pending.count = 0;
    pending.head_blocked = false;
    window.queued_mask = 0;
    window.front = -1;
}

void nvn_window_flip_publish(NvnWindow& window, u32 flip, const u32* crop) {
    std::lock_guard lock(g_display.lock);
    const auto found = g_pending.find(&window);
    if (found == g_pending.end()) return;
    PendingFlips& pending = found->second;
    if (vk_display_active()) pending.frames[flip] = display_frame(window, flip, crop);
    pending.frame_ready[flip] = true;
    // A flip that was due and waited for this frame goes now (and the ones behind it that are due), and the timer, which does not look at a waiting flip's slot again, looks at the queue.
    process_flips(window, vblank_at(std::chrono::steady_clock::now()));
    ++g_flip_revision;
    g_flip_wake.notify_one();
}

}  // namespace ttyd

using namespace ttyd;

// bool nvnWindowInitialize(NVNwindow*, const NVNwindowBuilder*)
NVN_FN(WindowInitialize) {
    const u64 storage = arg(c, 0), builder = arg(c, 1);
    const u64 native_window = nvn_driver_value(c, "WindowBuilderGetNativeWindow", {builder});
    if (native_window == 0) return set_result(c, 0);
    auto* window = new NvnWindow();
    window->device = nvn_driver_value(c, "WindowBuilderGetDevice", {builder});
    window->native_window = native_window;
    window->texture_count = std::min<u32>(static_cast<u32>(nvn_driver_value(c, "WindowBuilderGetNumTextures", {builder})), 4);
    for (u32 i = 0; i < window->texture_count; ++i) {
        window->texture_storage[i] = nvn_driver_value(c, "WindowBuilderGetTexture", {builder, i});
        window->textures[i] = window->texture_storage[i] ? nvn_object_at<NvnTexture>(window->texture_storage[i]) : nullptr;
    }
    const u32 active = static_cast<u32>(nvn_driver_value(c, "WindowBuilderGetNumActiveTextures", {builder}));
    window->active_count = active ? active : window->texture_count;
    window->present_interval = static_cast<u32>(nvn_driver_value(c, "WindowBuilderGetPresentInterval", {builder}));
    if (window->texture_count < 2 || window->active_count < 2 || window->active_count > window->texture_count ||
        std::any_of(window->textures, window->textures + window->texture_count, [](const NvnTexture* texture) { return !texture; })) {
        delete window;
        return set_result(c, 0);
    }
    window->crop[2] = window->textures[0]->width;
    window->crop[3] = window->textures[0]->height;
    nvn_register_object(*window, storage);
    if (frame_rate_scheduled())
        for (NvnTexture* texture : window->textures)
            if (texture) texture->window_id.store(window->id, std::memory_order_relaxed);
    std::memset(reinterpret_cast<void*>(storage), 0, 16);
    nvn_set_object(storage, window);
    set_result(c, 1);
}

NVN_FN(WindowFinalize) {
    const u64 storage = arg(c, 0);
    NvnWindow* window = nvn_object_at<NvnWindow>(storage);
    if (frame_rate_scheduled()) {
        const auto hold = nvn_texture_hold();
        for (u64 texture_storage : window->texture_storage) {
            if (NvnTexture* texture = nvn_texture_live_at_held(texture_storage)) {
                u32 id = window->id;
                texture->window_id.compare_exchange_strong(id, 0, std::memory_order_relaxed);
            }
        }
    }
    {
        std::lock_guard lock(g_display.lock);
        std::lock_guard held(g_held_lock);
        g_held_windows.erase(window);
        g_pending.erase(window);
    }
    nvn_unregister_object(*window);
    nvn_set_object<NvnWindow>(storage, nullptr);
    vk_flip_ring_free(*window);  // the frame-rate enhancement's flip ring (a no-op without one): destroyed after its copies complete, unless the display thread may still read it
    if (!vk_display_active()) delete window;  // with a display thread the structure stays (a few hundred bytes): its release list may still name this window, and a release is a store into it
}

// NVNwindowAcquireTextureResult nvnWindowAcquireTexture(NVNwindow*, NVNsync* textureAvailableSync, int* textureIndex): 0 is success.
// The index is chosen by the swap chain's own pacing (nvn_window_acquire); the sync signals when the GPU work that drew into that texture last has completed
// (at once for a texture nothing was drawn into).
NVN_FN(WindowAcquireTexture) {
    NvnWindow* window = nvn_object_at<NvnWindow>(arg(c, 0));
    const u64 sync_storage = arg(c, 1);
    const u32 index = nvn_window_acquire(*window);
    *arg_ptr<s32>(c, 2) = static_cast<s32>(index);
    if (sync_storage) {
        NvnSync* sync = nvn_object_at<NvnSync>(sync_storage);
        // With the recording thread the sync is armed with the queue and the value of the present that last drew into the texture (vk_present). When that item has run (it has, but for a texture
        // presented in the pass just before: the next present waits for the pass before it) they are final and the game's thread arms the sync as ever; else it is reset now and armed by an item.
        if (vk_recorder_active() && !vk_recorder_done(window->present_item[index])) vk_recorder_acquire_arm(c, *window, index, *sync, vk_sync_reset(*sync, 2));
        else vk_window_acquire(*window, index, sync);
    }
    set_result(c, 0);
}

NVN_FN(WindowGetNativeWindow) { set_result(c, nvn_object_at<NvnWindow>(arg(c, 0))->native_window); }
NVN_FN(WindowGetNumTextures) { set_result(c, nvn_object_at<NvnWindow>(arg(c, 0))->texture_count); }
NVN_FN(WindowGetNumActiveTextures) { set_result(c, nvn_object_at<NvnWindow>(arg(c, 0))->active_count); }
NVN_FN(WindowSetNumActiveTextures) {
    NvnWindow* window = nvn_object_at<NvnWindow>(arg(c, 0));
    const u32 active = arg32(c, 1);
    if (active < 2 || active > window->texture_count) nvn_unsupported(c, __func__, "active texture count outside the configured swap chain");
    window->active_count = active;
}

// The game asks once per present (main 0x204750, its present wrapper 0x204714) and sets the interval only when it differs from the one its graphics manager holds (+0x7448: 2).
NVN_FN(WindowGetPresentInterval) { set_result(c, nvn_object_at<NvnWindow>(arg(c, 0))->present_interval); }
NVN_FN(WindowSetPresentInterval) { nvn_object_at<NvnWindow>(arg(c, 0))->present_interval = arg32(c, 1); }

// void nvnWindowSetCrop(NVNwindow*, int x, int y, int w, int h): a zero width or height crops to the whole first texture (sdk 0x461370)
NVN_FN(WindowSetCrop) {
    NvnWindow* window = nvn_object_at<NvnWindow>(arg(c, 0));
    const u32 w = arg32(c, 3), h = arg32(c, 4);
    if (w != 0 && h != 0) {
        window->crop[0] = arg32(c, 1);
        window->crop[1] = arg32(c, 2);
        window->crop[2] = w;
        window->crop[3] = h;
    } else {
        window->crop[0] = window->crop[1] = 0;
        window->crop[2] = window->textures[0]->width;
        window->crop[3] = window->textures[0]->height;
    }
}

// void nvnWindowGetCrop(const NVNwindow*, NVNrectangle* crop): x, y, width, height as four ints
NVN_FN(WindowGetCrop) { std::memcpy(arg_ptr<u32>(c, 1), nvn_object_at<NvnWindow>(arg(c, 0))->crop, 16); }

namespace ttyd {
void nvn_link_window() {}
}  // namespace ttyd
