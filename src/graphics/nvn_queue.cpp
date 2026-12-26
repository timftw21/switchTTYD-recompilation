// NVN queues, syncs and events: the front end's side of submission.
//
// A submit walks the recorded stream and the Vulkan back end translates it into one command buffer per submit (vk_queue.cpp). Each NVN queue has a
// timeline semaphore; a fence's sync signals, from the queue's completion thread, when the timeline reaches the fence's value; nvnQueueFinish waits
// for the timeline and for what the completion thread had to do; a wait on a sync that another queue fenced is a GPU wait on that queue's value.
// The reports (values and timestamps) are written there too, in order, once the GPU has passed them.
//
// Facts from the driver (sdk, translated):
//   nvnSyncInitialize (0x45d8b0) keeps the device and returns true; nvnSyncWait (0x45dcc0) returns NVNsyncWaitResult: 0 when the sync is
//   signalled at the call (0x45dd7c), 1 when it became signalled during the wait (0x45decc and 0x45dedc), 2 when the time ran out (0x45de68,
//   0x45de9c), 3 on an error (the value it starts with), which is also the answer, at once, for a sync nothing has ever fenced (type 0 of the
//   table at 0xb38639, what nvnSyncInitialize leaves). Its timeout is in nanoseconds, converted to microseconds against the driver's clock
//   (0x45dd94 to 0x45ddb0); ~0 means no limit (adds x20, #1 tests for it, 0x45ddb4), and a timeout of 0 answers 2 after the one check.
//   nvnEventInitialize (0x4553f0): the event is a 32-bit word at the pool's CPU address plus the builder's offset (the pool must be
//   CPU-visible); nvnEventGetValue reads it, nvnEventSignal (0x455480) adds the value for mode 1 and stores it otherwise
//   a command handle has bit 0 set, its length above bit 48 and its address in between (nvnQueueSubmitCommands, 0x45c0d0)
//   nvnQueueGetError returns 0 when the queue has no error. A Vulkan failure stops the run at the failing call.

#include "diagnostics/perf.h"
#include "graphics/capture.h"
#include "graphics/nvn_commands.h"
#include "graphics/nvn_internal.h"
#include "graphics/nvn_objects.h"
#include "graphics/frame_rate.h"
#include "graphics/nvn_window.h"
#include "graphics/vk_interpolate.h"
#include "graphics/vk_queue.h"
#include "graphics/vk_recorder.h"
#include "graphics/vk_texture.h"
#include "system/kernel.h"

namespace ttyd {

namespace {

std::atomic<u64> g_signal_order{0};
std::mutex g_submit_lock;  // one submit at a time: the walk fills the frame's counters and records into the queue's command buffer

// What nvnSyncWait waited for (the report's nvn.sync_waits): the waits that did not find the sync signalled, by sync, with how many passes before the wait the sync was fenced and by what. The
// game waits twice a present; with the recording thread (vk_recorder.h) a fence is signalled later than it was (the recorder arms it, and the GPU gets the work later), and this says which
// of the game's waits that reaches.
struct SyncWaitTally {
    u32 id = 0;
    u8 fenced_by = 0;
    u64 waits = 0, ns_total = 0, ns_max = 0;
    u64 passes_back_min = ~u64{0}, passes_back_max = 0, passes_back_sum = 0;
};
constexpr u32 kSyncTallies = 16;
std::mutex g_tally_lock;
SyncWaitTally g_tallies[kSyncTallies];
u32 g_tally_count = 0;
u64 g_waits_blocked = 0, g_waits_blocked_ns = 0, g_waits_untallied = 0;

void note_sync_wait(const NvnSync& sync, u64 ns) {
    const u64 fenced = sync.state->fenced_pass.load(std::memory_order_relaxed), now = frame_rate_pass_number();
    const u64 back = now >= fenced ? now - fenced : 0;
    std::lock_guard lock(g_tally_lock);
    ++g_waits_blocked;
    g_waits_blocked_ns += ns;
    SyncWaitTally* tally = nullptr;
    for (u32 i = 0; i < g_tally_count; ++i)
        if (g_tallies[i].id == sync.id) tally = &g_tallies[i];
    if (!tally && g_tally_count < kSyncTallies) {
        tally = &g_tallies[g_tally_count++];
        tally->id = sync.id;
    }
    if (!tally) {
        ++g_waits_untallied;
        return;
    }
    tally->fenced_by = sync.state->fenced_by.load(std::memory_order_relaxed);
    ++tally->waits;
    tally->ns_total += ns;
    tally->ns_max = std::max(tally->ns_max, ns);
    tally->passes_back_min = std::min(tally->passes_back_min, back);
    tally->passes_back_max = std::max(tally->passes_back_max, back);
    tally->passes_back_sum += back;
}

}  // namespace

std::mutex& nvn_submit_lock() { return g_submit_lock; }

void nvn_sync_wait_report(JsonWriter& json) {
    std::lock_guard lock(g_tally_lock);
    json.key("sync_waits").begin_object();
    json.field("what", "the nvnSyncWait calls that did not find the sync signalled (they block the game's thread until it is), by sync: how many there were, the time, and how many passes before the wait the sync was fenced");
    json.field("blocked_waits", g_waits_blocked).field("blocked_ms_total", static_cast<double>(g_waits_blocked_ns) / 1e6).field("waits_of_syncs_beyond_the_table", g_waits_untallied);
    json.key("by_sync").begin_array();
    for (u32 i = 0; i < g_tally_count; ++i) {
        const SyncWaitTally& t = g_tallies[i];
        json.begin_object().field("sync", t.id).field("fenced_by", t.fenced_by == 1 ? "nvnQueueFenceSync" : t.fenced_by == 2 ? "nvnWindowAcquireTexture" : "a command in a stream").field("waits", t.waits);
        json.field("ms_total", static_cast<double>(t.ns_total) / 1e6).field("ms_mean", t.waits ? static_cast<double>(t.ns_total) / 1e6 / static_cast<double>(t.waits) : 0.0).field("ms_max", static_cast<double>(t.ns_max) / 1e6);
        json.field("passes_back_min", t.waits ? t.passes_back_min : 0).field("passes_back_max", t.passes_back_max).field("passes_back_mean", t.waits ? static_cast<double>(t.passes_back_sum) / static_cast<double>(t.waits) : 0.0).end_object();
    }
    json.end_array().end_object();
}

// ---- the bodies of the queue calls (nvn_internal.h) -----------------------------------------------------------------------------------------------------------------------------

void nvn_queue_submit_body(Context& c, NvnQueue& queue, u32 count, const u64* handles) {
    std::lock_guard lock(g_submit_lock);
    ++queue.submits;
    if (capture_counting()) capture_submit(queue.id);
    vk_submit_begin(c, queue);
    for (u32 i = 0; i < count; ++i) nvn_commands_submit(c, queue, handles[i]);
    vk_submit_end(c, queue);
}

void nvn_queue_fence_body(NvnQueue& queue, NvnSync& sync, u64 epoch) {
    std::lock_guard lock(g_submit_lock);
    vk_queue_fence_sync(queue, sync, epoch);
    if (capture_counting()) ++capture_stats().fences;
}

void nvn_queue_wait_body(Context& c, NvnQueue& queue, NvnSync& sync) {
    std::lock_guard lock(g_submit_lock);
    vk_queue_wait_sync(c, queue, sync);
    if (capture_counting()) ++capture_stats().waits;
}

void nvn_queue_flush_body(NvnQueue& queue) {
    std::lock_guard lock(g_submit_lock);
    vk_queue_flush(*queue.vk);
}

void nvn_queue_flip_copy_body(Context& c, NvnQueue& queue, NvnWindow& window, u32 index, u32 flip, const u32* crop, u64 frame, std::chrono::steady_clock::time_point slot_start) {
    {
        std::lock_guard lock(g_submit_lock);
        vk_flip_copy(c, queue, window, index, flip, crop);
    }
    if (window.flip_queue[flip]) nvn_flip_readiness_arm(*window.flip_queue[flip], window.flip_value[flip], frame, slot_start);  // when did the copy complete, against the start of the slot the flip is for (nvn_window.h)
    nvn_window_flip_publish(window, flip, crop);  // the flip's frame is now known: the flips that were due and waiting for it go
}

void nvn_queue_present_body(Context& c, NvnQueue& queue, NvnWindow& window, u32 index, u64 frame, const u32* crop, const PresentNote& note) {
    perf_note_present_interval(note.interval, note.display_hz, note.enhanced);  // the cadence for the performance capture's verdict (perf_present, called by vk_present)
    {
        std::lock_guard lock(g_submit_lock);
        vk_present(c, queue, window, index, frame, crop);
    }
}

bool nvn_reconfigure_display(bool rate_changed, bool switch_ring, RenderScale scale) {
    const bool resize = scale.sixths && scale != vk_resolution_scale();
    if (!resize && !rate_changed) return false;
    std::lock_guard lock(g_submit_lock);
    nvn_display_reset(resize || switch_ring);
    if (resize) {
        vk_finish_for_resize();
        vk_resize_targets(scale);
    }
    if (vk_interp_on()) vk_interp_reset_clock();
    return true;
}

void nvn_sync_signal(NvnSyncState& state, u64 epoch) {
    std::lock_guard lock(state.fence_lock);
    if (epoch && epoch != state.epoch) return;
    if (state.signaled.exchange(true, std::memory_order_acq_rel)) return;
    state.signal_order = ++g_signal_order;
    if (capture_counting() && state.fenced_by.load(std::memory_order_relaxed) != 2) capture_signal();
    event_signal(*state.event);  // wakes every thread waiting in nvnSyncWait
}

}  // namespace ttyd

using namespace ttyd;

// bool nvnQueueInitialize(NVNqueue*, const NVNqueueBuilder*)
NVN_FN(QueueInitialize) {
    const u64 storage = arg(c, 0), builder = arg(c, 1);
    auto* queue = new NvnQueue();
    queue->flags = static_cast<u32>(nvn_driver_value(c, "QueueBuilderGetFlags", {builder}));
    nvn_register_object(*queue, storage);
    vk_queue_create(*queue);
    std::memset(reinterpret_cast<void*>(storage), 0, 16);
    nvn_set_object(storage, queue);
    set_result(c, 1);
}

NVN_FN(QueueFinalize) {
    const u64 storage = arg(c, 0);
    NvnQueue* queue = nvn_object_at<NvnQueue>(storage);
    {
        std::lock_guard lock(g_submit_lock);
        vk_queue_destroy(*queue);  // submits what is open and waits for everything the queue was given
    }
    nvn_unregister_object(*queue);
    nvn_set_object<NvnQueue>(storage, nullptr);
    delete queue;
}

// void nvnQueueFinish(NVNqueue*): returns when everything submitted has completed (the timeline has passed it and the completion thread has done what it
// owed: syncs signalled, reports written). nvnQueueFlush: the work goes to the GPU now (it always does at the end of a submit here).
// (With the recording thread, QueueFinish and QueueFinalize are entries that run after the recorder has run every item enqueued before them: nvn_proc_table.cpp's drain list.)
NVN_FN(QueueFinish) {
    PerfScope zone(PerfZone::NvnQueueFinish);
    NvnQueue* queue = nvn_object_at<NvnQueue>(arg(c, 0));
    nvn_queue_flush_body(*queue);
    vk_queue_finish(*queue->vk);
}
NVN_FN(QueueFlush) {
    NvnQueue* queue = nvn_object_at<NvnQueue>(arg(c, 0));
    if (vk_recorder_active()) {
        vk_recorder_flush(c, *queue);
        return;
    }
    nvn_queue_flush_body(*queue);
}
NVN_FN(QueueGetError) {
    VkQueueData& queue = *nvn_object_at<NvnQueue>(arg(c, 0))->vk;
    u64 value;
    vk_check(vkGetSemaphoreCounterValue(vk().device, queue.timeline, &value), "vkGetSemaphoreCounterValue (QueueGetError)");
    set_result(c, 0);
}

// SDK 0x45c160..0x45c1d0 measures the driver's queue allocations, including pending chunks and compute work.
// The portable stream's word count measures something different. Never let a caller size a queue from it.
NVN_FN(QueueGetTotalCommandMemoryUsed) { nvn_unsupported(c, __func__, "the SDK queue's internal command allocations are unavailable"); }
NVN_FN(QueueGetTotalControlMemoryUsed) { nvn_unsupported(c, __func__, "the SDK queue's queued control records are unavailable"); }
NVN_FN(QueueGetTotalComputeMemoryUsed) { nvn_unsupported(c, __func__, "the SDK queue's compute allocation counter is unavailable"); }
NVN_FN(QueueResetMemoryUsageCounts) { nvn_unsupported(c, __func__, "the SDK queue's allocation counters are unavailable"); }

// void nvnQueueFenceSync(NVNqueue*, NVNsync*, NVNsyncCondition, int flags): the sync signals when the work submitted so far has completed (a queue with
// nothing in flight signals it at once)
NVN_FN(QueueFenceSync) {
    NvnQueue* queue = nvn_object_at<NvnQueue>(arg(c, 0));
    NvnSync* sync = nvn_object_at<NvnSync>(arg(c, 1));
    if (vk_recorder_active()) {  // the sync is unsignalled from here on; the recorder arms it when it has run the work before the fence
        vk_recorder_fence_sync(c, *queue, *sync, vk_sync_reset(*sync, 1));
        return;
    }
    nvn_queue_fence_body(*queue, *sync, 0);
}

// void nvnQueueWaitSync(NVNqueue*, const NVNsync*): the GPU waits for the sync, so the queue's later work waits on the timeline value the sync was fenced at.
// A sync that nothing fenced can never signal, so a wait on one is where the game would hang: it stops the run.
NVN_FN(QueueWaitSync) {
    NvnQueue* queue = nvn_object_at<NvnQueue>(arg(c, 0));
    NvnSync* sync = nvn_object_at<NvnSync>(arg(c, 1));
    if (vk_recorder_active()) {  // in the order of the items: it sees the fence the items before it armed
        vk_recorder_wait_sync(c, *queue, *sync);
        return;
    }
    nvn_queue_wait_body(c, *queue, *sync);
}

// void nvnQueueSubmitCommands(NVNqueue*, int numCommands, const NVNcommandHandle* handles)
NVN_FN(QueueSubmitCommands) {
    PerfScope zone(PerfZone::NvnSubmit);
    NvnQueue* queue = nvn_object_at<NvnQueue>(arg(c, 0));
    const s32 count = static_cast<s32>(arg32(c, 1));
    const u64* handles = arg_ptr<const u64>(c, 2);
    if (vk_recorder_active()) {  // the handles are copied into the item: the recorder walks the streams later
        if (vk_recorder_submit(c, *queue, static_cast<u32>(count), handles)) return;
        vk_recorder_drain_other();  // (more handles than an item holds: this submit is made here, after the items before it)
    }
    nvn_queue_submit_body(c, *queue, static_cast<u32>(count), handles);
}

// bool nvnSyncInitialize(NVNsync*, NVNdevice*)
NVN_FN(SyncInitialize) {
    const u64 storage = arg(c, 0);
    auto* sync = new NvnSync();
    sync->state = std::make_shared<NvnSyncState>();
    sync->state->event = std::make_shared<KEvent>();
    nvn_register_object(*sync, storage);
    std::memset(reinterpret_cast<void*>(storage), 0, 16);
    nvn_set_object(storage, sync);
    set_result(c, 1);
}

NVN_FN(SyncFinalize) {
    const u64 storage = arg(c, 0);
    NvnSync* sync = nvn_object_at<NvnSync>(storage);
    nvn_unregister_object(*sync);
    nvn_set_object<NvnSync>(storage, nullptr);
    delete sync;
}

// NVNsyncWaitResult nvnSyncWait(const NVNsync*, uint64_t timeoutNs): 0 already signalled at the call, 1 signalled during the wait, 2 the
// time ran out, 3 the sync was never fenced (the driver's codes, see the top). The thread waits on the sync's event, so a signal wakes it at once.
NVN_FN(SyncWait) {
    NvnSync* sync = nvn_object_at<NvnSync>(arg(c, 0));
    const std::shared_ptr<NvnSyncState> state = sync->state;
    if (state->signaled.load(std::memory_order_acquire)) return set_result(c, 0);
    const auto fenced = [&] {
        std::lock_guard lock(state->fence_lock);
        return state->epoch != 0;  // every fence, the acquire's and a stream's included, begins one
    };
    if (!fenced()) {
        vk_recorder_drain_other();  // a fence inside a submitted stream begins its epoch when the recording thread walks the stream (nothing to wait for without that thread)
        if (!fenced()) return set_result(c, 3);
        if (state->signaled.load(std::memory_order_acquire)) return set_result(c, 0);
    }
    const u64 timeout = arg(c, 1);
    constexpr u64 kLongest = u64{1} << 60;  // ~0 is no limit; so is anything longer than this (36 years: the host clock cannot add it to now)
    const s64 wait_ns = timeout >= kLongest ? -1 : static_cast<s64>(timeout);
    PerfScope zone(PerfZone::NvnSyncWait);
    const auto started = std::chrono::steady_clock::now();
    const bool signalled = event_wait(*state->event, wait_ns, false) == result::kSuccess;
    note_sync_wait(*sync, static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - started).count()));
    set_result(c, signalled ? 1 : 2);
}

// bool nvnEventInitialize(NVNevent*, const NVNeventBuilder*)
NVN_FN(EventInitialize) {
    const u64 storage = arg(c, 0), builder = arg(c, 1);
    const u64 pool_storage = nvn_driver_value(c, "EventBuilderGetMemoryPool", {builder});
    const u64 offset = nvn_driver_value(c, "EventBuilderGetMemoryOffset", {builder});
    NvnPool* pool = pool_storage ? nvn_object_at<NvnPool>(pool_storage) : nullptr;
    if (!pool || !pool->cpu_visible || pool->virtual_pool || offset + 4 > pool->size) return set_result(c, 0);
    auto* event = new NvnEvent();
    event->pool = pool->shared_from_this();
    event->offset = offset;
    event->value = reinterpret_cast<u32*>(pool->memory + offset);
    nvn_register_object(*event, storage);
    std::memset(reinterpret_cast<void*>(storage), 0, 16);
    nvn_set_object(storage, event);
    set_result(c, 1);
}

NVN_FN(EventFinalize) {
    const u64 storage = arg(c, 0);
    NvnEvent* event = nvn_object_at<NvnEvent>(storage);
    nvn_unregister_object(*event);
    nvn_set_object<NvnEvent>(storage, nullptr);
    delete event;
}

NVN_FN(EventGetValue) { set_result(c, *nvn_object_at<NvnEvent>(arg(c, 0))->value); }
NVN_FN(EventGetMemoryPool) { set_result(c, nvn_object_at<NvnEvent>(arg(c, 0))->pool->storage); }
NVN_FN(EventGetMemoryOffset) { set_result(c, nvn_object_at<NvnEvent>(arg(c, 0))->offset); }

// void nvnEventSignal(NVNevent*, NVNeventSignalMode mode, uint32_t value): mode 1 adds, anything else stores (sdk 0x455480)
NVN_FN(EventSignal) {
    const NvnEvent* event = nvn_object_at<NvnEvent>(arg(c, 0));
    *event->value = arg32(c, 1) == 1 ? *event->value + arg32(c, 2) : arg32(c, 2);
}

namespace ttyd {
namespace {

// nvnQueuePresentTexture with the recording thread (vk_recorder.h). The window's slots and flips, the present's number and the pass counts are the game's thread's at once, as they are what the
// scheduler and the next acquire wait on. The copy of the finished texture into the ring image, the publication of the flip's frame and the present itself are items. The flip is queued
// before the copy is recorded: it is delivered when the recorder has published its frame (nvn_window.cpp).
void present_recorded(Context& c, NvnQueue& queue, NvnWindow& window, u32 index) {
    if (!window.flip_ring) {  // the first present (or the first after the display was reset): the ring is made from the texture's image, which the first frame's items made
        vk_recorder_drain_other();
        std::lock_guard lock(g_submit_lock);
        vk_flip_ring_ensure(window, index, nvn_window_flip_images());
    }
    const FramePassView view = frame_rate_pass_view();  // the pass being presented: nvn_window_present counts it
    const u32 flip = nvn_window_flip_take(window);
    const auto slot_start = nvn_window_present(window, index, flip, true);
    const NvnTexture* texture = window.textures[index];
    const u64 frame = capture_present(window.storage, index, window.present_interval, texture ? texture->id : 0);
    PresentNote note;
    note.interval = nvn_window_interval(window);
    note.display_hz = frame_rate_display_hz();
    note.enhanced = true;
    vk_recorder_flip_copy(c, view, queue, window, index, flip, frame, slot_start);
    const u64 item = vk_recorder_present(c, view, queue, window, index, frame, note);
    window.present_item[index] = item;
    vk_recorder_bound_pass(item);  // one pass in flight: the recorder has run the present of the pass before
    run_presented(frame);
    if (frame >= nvn_options().frames) {
        vk_recorder_drain_other();  // the frames the run asked for have been recorded (the performance capture's window ends with them)
        run_end_frames_done(frame);
    }
}

}  // namespace
}  // namespace ttyd

// void nvnQueuePresentTexture(NVNqueue*, NVNwindow*, int textureIndex): queues the texture for the flip its interval allows, writes the
// frame's summary and counts the present; the run ends here when it asked for this many.
NVN_FN(QueuePresentTexture) {
    PerfScope zone(PerfZone::NvnPresent);
    NvnWindow* window = nvn_object_at<NvnWindow>(arg(c, 1));
    const u32 index = arg32(c, 2);
    if (index >= window->texture_count) nvn_unsupported(c, __func__, "a texture index the window does not have");
    NvnQueue* queue = nvn_object_at<NvnQueue>(arg(c, 0));
    if (vk_recorder_active()) return present_recorded(c, *queue, *window, index);
    u32 flip = ~0u;
    VkQueueData* flip_queue = nullptr;  // the readiness measure: the GPU work of the flip's copy
    u64 flip_value = 0;
    if (frame_rate_on()) {
        // The frame-rate enhancement (vk_queue.h, the flip ring): the finished texture is copied on the GPU, right behind the frame's work, into a ring image, and the ring image is what the
        // window flips and the display thread reads. The game's texture is free for its next frame as soon as this returns. The copy comes before the flip is queued: a flip that is already
        // due (or any flip, in an unpaced run) reports the image and the timeline value of its copy to the display thread.
        bool replaced;
        {
            std::lock_guard lock(g_submit_lock);
            replaced = vk_flip_ring_ensure(*window, index, nvn_window_flip_images());
        }
        if (replaced) nvn_window_flip_reset(*window);
        flip = nvn_window_flip_take(*window);
        std::lock_guard lock(g_submit_lock);
        vk_flip_copy(c, *queue, *window, index, flip, window->crop);
        flip_queue = window->flip_queue[flip];
        flip_value = window->flip_value[flip];
    }
    const auto slot_start = nvn_window_present(*window, index, flip);
    const NvnTexture* texture = window->textures[index];
    const u64 frame = capture_present(window->storage, index, window->present_interval, texture ? texture->id : 0);
    if (flip_queue) nvn_flip_readiness_arm(*flip_queue, flip_value, frame, slot_start);  // when did the copy complete, against the start of the slot the flip is for (nvn_window.h); nothing for an unpaced run
    perf_note_present_interval(nvn_window_interval(*window), frame_rate_on() ? frame_rate_display_hz() : 60.0, frame_rate_on());  // the cadence (the interval in the vblanks of the clock: 60 Hz, or H Hz at interval 1 with the frame-rate enhancement), for the performance capture's verdict (perf_present, called by vk_present below)
    {
        std::lock_guard lock(g_submit_lock);
        vk_present(c, *queue, *window, index, frame, window->crop);  // the texture is free again when the GPU work so far completes; a screenshot of it, when one is asked for
    }
    run_presented(frame);
    if (frame >= nvn_options().frames) run_end_frames_done(frame);
}

namespace ttyd {
void nvn_link_queue() {}
}  // namespace ttyd
