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
//   0x45de9c), 3 on an error (the value it starts with). Its timeout is in nanoseconds, converted to microseconds against the driver's clock
//   (0x45dd94 to 0x45ddb0); ~0 means no limit (adds x20, #1 tests for it, 0x45ddb4), and a timeout of 0 answers 2 after the one check.
//   nvnEventInitialize (0x4553f0): the event is a 32-bit word at the pool's CPU address plus the builder's offset (the pool must be
//   CPU-visible); nvnEventGetValue reads it, nvnEventSignal (0x455480) adds the value for mode 1 and stores it otherwise
//   a command handle has bit 0 set, its length above bit 48 and its address in between (nvnQueueSubmitCommands, 0x45c0d0)
//   nvnQueueGetError returns 0 (no error) when the GPU raised none, which it cannot here

#include "diagnostics/perf.h"
#include "graphics/capture.h"
#include "graphics/nvn_commands.h"
#include "graphics/nvn_internal.h"
#include "graphics/nvn_objects.h"
#include "graphics/frame_rate.h"
#include "graphics/nvn_window.h"
#include "graphics/vk_interpolate.h"
#include "graphics/vk_queue.h"
#include "graphics/vk_texture.h"
#include "system/kernel.h"

namespace ttyd {

namespace {

std::atomic<u64> g_signal_order{0};
std::mutex g_submit_lock;  // one submit at a time: the walk fills the frame's counters and records into the queue's command buffer

}  // namespace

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
NVN_FN(QueueFinish) {
    PerfScope zone(PerfZone::NvnQueueFinish);
    NvnQueue* queue = nvn_object_at<NvnQueue>(arg(c, 0));
    {
        std::lock_guard lock(g_submit_lock);
        vk_queue_flush(*queue->vk);
    }
    vk_queue_finish(*queue->vk);
}
NVN_FN(QueueFlush) {
    NvnQueue* queue = nvn_object_at<NvnQueue>(arg(c, 0));
    std::lock_guard lock(g_submit_lock);
    vk_queue_flush(*queue->vk);
}

// NVNqueueGetErrorResult nvnQueueGetError(NVNqueue*, NVNqueueErrorInfo*): none
NVN_FN(QueueGetError) { set_result(c, 0); }

NVN_FN(QueueGetTotalCommandMemoryUsed) { set_result(c, nvn_object_at<NvnQueue>(arg(c, 0))->command_memory_used); }
NVN_FN(QueueGetTotalControlMemoryUsed) { set_result(c, nvn_object_at<NvnQueue>(arg(c, 0))->control_memory_used); }
NVN_FN(QueueGetTotalComputeMemoryUsed) { set_result(c, 0); }
NVN_FN(QueueResetMemoryUsageCounts) {
    NvnQueue* queue = nvn_object_at<NvnQueue>(arg(c, 0));
    queue->command_memory_used = queue->control_memory_used = 0;
}

// void nvnQueueFenceSync(NVNqueue*, NVNsync*, NVNsyncCondition, int flags): the sync signals when the work submitted so far has completed (a queue with
// nothing in flight signals it at once)
NVN_FN(QueueFenceSync) {
    NvnQueue* queue = nvn_object_at<NvnQueue>(arg(c, 0));
    NvnSync* sync = nvn_object_at<NvnSync>(arg(c, 1));
    std::lock_guard lock(g_submit_lock);
    vk_queue_fence_sync(*queue, *sync);
    if (capture_counting()) {
        ++capture_stats().fences;
        ++capture_stats().syncs_signalled;
    }
}

// void nvnQueueWaitSync(NVNqueue*, const NVNsync*): the GPU waits for the sync, so the queue's later work waits on the timeline value the sync was fenced at.
// A sync that nothing fenced can never signal, so a wait on one is where the game would hang: it stops the run.
NVN_FN(QueueWaitSync) {
    NvnQueue* queue = nvn_object_at<NvnQueue>(arg(c, 0));
    NvnSync* sync = nvn_object_at<NvnSync>(arg(c, 1));
    std::lock_guard lock(g_submit_lock);
    vk_queue_wait_sync(c, *queue, *sync);
    if (capture_counting()) ++capture_stats().waits;
}

// void nvnQueueSubmitCommands(NVNqueue*, int numCommands, const NVNcommandHandle* handles)
NVN_FN(QueueSubmitCommands) {
    PerfScope zone(PerfZone::NvnSubmit);
    NvnQueue* queue = nvn_object_at<NvnQueue>(arg(c, 0));
    const s32 count = static_cast<s32>(arg32(c, 1));
    const u64* handles = arg_ptr<const u64>(c, 2);
    std::lock_guard lock(g_submit_lock);
    ++queue->submits;
    if (capture_counting()) ++capture_stats().submits;
    vk_submit_begin(c, *queue);
    for (s32 i = 0; i < count; ++i) nvn_commands_submit(c, *queue, handles[i]);
    vk_submit_end(c, *queue);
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
// time ran out (the driver's codes, see the top). The thread waits on the sync's event, so a signal wakes it at once; a sync nothing will
// ever fence waits for its whole time, or for ever with ~0 (the run's hang watchdog ends such a run, as it would on a GPU that never gets there).
NVN_FN(SyncWait) {
    NvnSync* sync = nvn_object_at<NvnSync>(arg(c, 0));
    const std::shared_ptr<NvnSyncState> state = sync->state;
    if (state->signaled.load(std::memory_order_acquire)) return set_result(c, 0);
    const u64 timeout = arg(c, 1);
    constexpr u64 kLongest = u64{1} << 60;  // ~0 is no limit; so is anything longer than this (36 years: the host clock cannot add it to now)
    const s64 wait_ns = timeout >= kLongest ? -1 : static_cast<s64>(timeout);
    PerfScope zone(PerfZone::NvnSyncWait);
    const bool signalled = event_wait(*state->event, wait_ns, false) == result::kSuccess;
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
    event->pool = pool;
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

// void nvnQueuePresentTexture(NVNqueue*, NVNwindow*, int textureIndex): queues the texture for the flip its interval allows, writes the
// frame's summary and counts the present; the run ends here when it asked for this many.
NVN_FN(QueuePresentTexture) {
    PerfScope zone(PerfZone::NvnPresent);
    NvnWindow* window = nvn_object_at<NvnWindow>(arg(c, 1));
    const u32 index = arg32(c, 2);
    if (index >= window->texture_count) nvn_unsupported(c, __func__, "a texture index the window does not have");
    NvnQueue* queue = nvn_object_at<NvnQueue>(arg(c, 0));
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
        vk_flip_copy(c, *queue, *window, index, flip);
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
        vk_present(c, *queue, *window, index, frame);  // the texture is free again when the GPU work so far completes; a screenshot of it, when one is asked for
    }
    nvn_pools_retire(frame);
    run_presented(frame);
    if (frame >= nvn_options().frames) run_end_frames_done(frame);
}

namespace ttyd {
void nvn_link_queue() {}
}  // namespace ttyd
