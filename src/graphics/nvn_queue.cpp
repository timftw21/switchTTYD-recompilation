// NVN queues, syncs and events: the capture back end's side of submission.
//
// The back end executes nothing on a GPU, so the work a queue is given is complete the moment it is submitted: a fence's sync signals when
// the fence is queued, nvnQueueFinish and Flush return at once, and a wait on a sync that was signalled passes. What a GPU would write for
// the CPU without drawing (fences, semaphore releases, report values, timestamps from the virtual GPU clock) is done by the submit that walks the
// stream (nvn_commands.cpp). Step 4 replaces the immediate completion with timeline semaphores.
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

#include "graphics/capture.h"
#include "graphics/nvn_commands.h"
#include "graphics/nvn_internal.h"
#include "graphics/nvn_objects.h"
#include "graphics/nvn_window.h"
#include "system/kernel.h"

namespace ttyd {

namespace {

std::atomic<u64> g_signal_order{0};
std::mutex g_submit_lock;  // one submit at a time: the walk fills the frame's counters

}  // namespace

void nvn_sync_signal(NvnSync& sync) {
    if (sync.signaled.exchange(true, std::memory_order_acq_rel)) return;
    sync.signal_order = ++g_signal_order;
    event_signal(*sync.event);  // wakes every thread waiting in nvnSyncWait
}

}  // namespace ttyd

using namespace ttyd;

// bool nvnQueueInitialize(NVNqueue*, const NVNqueueBuilder*)
NVN_FN(QueueInitialize) {
    const u64 storage = arg(c, 0), builder = arg(c, 1);
    auto* queue = new NvnQueue();
    queue->flags = static_cast<u32>(nvn_driver_value(c, "QueueBuilderGetFlags", {builder}));
    nvn_register_object(*queue, storage);
    std::memset(reinterpret_cast<void*>(storage), 0, 16);
    nvn_set_object(storage, queue);
    set_result(c, 1);
}

NVN_FN(QueueFinalize) {
    const u64 storage = arg(c, 0);
    NvnQueue* queue = nvn_object_at<NvnQueue>(storage);
    nvn_unregister_object(*queue);
    nvn_set_object<NvnQueue>(storage, nullptr);
    delete queue;
}

// void nvnQueueFinish(NVNqueue*) and nvnQueueFlush: everything submitted has completed already (rows in knowledge/platform-bindings.tsv)
NVN_FN(QueueFinish) { (void)c; }
NVN_FN(QueueFlush) { (void)c; }

// NVNqueueGetErrorResult nvnQueueGetError(NVNqueue*, NVNqueueErrorInfo*): none
NVN_FN(QueueGetError) { set_result(c, 0); }

NVN_FN(QueueGetTotalCommandMemoryUsed) { set_result(c, nvn_object_at<NvnQueue>(arg(c, 0))->command_memory_used); }
NVN_FN(QueueGetTotalControlMemoryUsed) { set_result(c, nvn_object_at<NvnQueue>(arg(c, 0))->control_memory_used); }
NVN_FN(QueueGetTotalComputeMemoryUsed) { set_result(c, 0); }
NVN_FN(QueueResetMemoryUsageCounts) {
    NvnQueue* queue = nvn_object_at<NvnQueue>(arg(c, 0));
    queue->command_memory_used = queue->control_memory_used = 0;
}

// void nvnQueueFenceSync(NVNqueue*, NVNsync*, NVNsyncCondition, int flags): the work before it is complete, so the sync signals now
NVN_FN(QueueFenceSync) {
    nvn_sync_signal(*nvn_object_at<NvnSync>(arg(c, 1)));
    std::lock_guard lock(g_submit_lock);
    ++capture_stats().fences;
    ++capture_stats().syncs_signalled;
}

// void nvnQueueWaitSync(NVNqueue*, const NVNsync*): the GPU waits for the sync. A sync that nothing fenced can never signal on a queue
// that executes at submit, so a wait on one is where the capture would hang: it stops the run.
NVN_FN(QueueWaitSync) {
    const NvnSync* sync = nvn_object_at<NvnSync>(arg(c, 1));
    if (!sync->signaled.load(std::memory_order_acquire)) nvn_unsupported(c, __func__, "a wait on a sync that was never fenced: the queue would never go on");
    std::lock_guard lock(g_submit_lock);
    ++capture_stats().waits;
}

// void nvnQueueSubmitCommands(NVNqueue*, int numCommands, const NVNcommandHandle* handles)
NVN_FN(QueueSubmitCommands) {
    NvnQueue* queue = nvn_object_at<NvnQueue>(arg(c, 0));
    const s32 count = static_cast<s32>(arg32(c, 1));
    const u64* handles = arg_ptr<const u64>(c, 2);
    std::lock_guard lock(g_submit_lock);
    ++queue->submits;
    ++capture_stats().submits;
    for (s32 i = 0; i < count; ++i) nvn_commands_submit(c, *queue, handles[i]);
}

// bool nvnSyncInitialize(NVNsync*, NVNdevice*)
NVN_FN(SyncInitialize) {
    const u64 storage = arg(c, 0);
    auto* sync = new NvnSync();
    sync->event = std::make_shared<KEvent>();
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
    if (sync->signaled.load(std::memory_order_acquire)) return set_result(c, 0);
    const u64 timeout = arg(c, 1);
    constexpr u64 kLongest = u64{1} << 60;  // ~0 is no limit; so is anything longer than this (36 years: the host clock cannot add it to now)
    const s64 wait_ns = timeout >= kLongest ? -1 : static_cast<s64>(timeout);
    const bool signalled = event_wait(*sync->event, wait_ns, false) == result::kSuccess;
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
    NvnWindow* window = nvn_object_at<NvnWindow>(arg(c, 1));
    const u32 index = arg32(c, 2);
    if (index >= window->texture_count) nvn_unsupported(c, __func__, "a texture index the window does not have");
    nvn_window_present(*window, index);
    const NvnTexture* texture = window->textures[index];
    const u64 frame = capture_present(window->storage, index, window->present_interval, texture ? texture->id : 0);
    if (frame >= nvn_options().frames) run_end_frames_done(frame);
}

namespace ttyd {
void nvn_link_queue() {}
}  // namespace ttyd
