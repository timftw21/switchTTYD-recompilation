// Vulkan queues, command translation, syncs, reports and present (vk_queue.h).

#include "graphics/vk_queue.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <format>
#include <optional>
#include <span>

#include "common/time_scale.h"
#include "diagnostics/perf.h"
#include "graphics/capture.h"
#include "graphics/frame_rate.h"
#include "graphics/nvn_commands.h"
#include "graphics/nvn_internal.h"
#include "graphics/vk_diag.h"
#include "graphics/vk_display.h"
#include "graphics/vk_lifetime.h"
#include "graphics/vk_draw.h"
#include "graphics/vk_dump.h"
#include "graphics/vk_framecap.h"
#include "graphics/vk_gpu_timing.h"
#include "graphics/vk_png.h"
#include "graphics/vk_recorder.h"
#include "graphics/vk_resources.h"
#include "graphics/vk_shaders.h"
#include "graphics/vk_smaa.h"
#include "graphics/vk_state.h"
#include "graphics/vk_survey.h"
#include "graphics/vk_texture.h"
#include "system/kernel.h"

namespace ttyd {

namespace {

std::mutex g_registry_lock;
// Slot timelines outlive guest queues. A value saved by an image, fence or window remains meaningful after reuse.
VkQueueData* g_slots[kMaxVkQueues] = {};
VkQueueData* g_queues[kMaxVkQueues] = {};
u32 g_queue_count = 0;

constexpr u32 kOcclusionSlots = 16384;
constexpr u32 kReportSlots = 4096;

}  // namespace

// The samples-passed counter (nvnCommandBufferResetCounter and ReportCounter of counter type 1: the samples that pass the depth and stencil tests of every draw since the last
// reset; a report writes its value). From the first reset the game makes, every rendering scope (begin_rendering to end_rendering) has an occlusion query of its own, a slot of a
// ring. When a command buffer is handed to the GPU an action registered for its value reads the results of its scopes and adds them to a running sum, on the completion thread;
// a reset zeroes the sum at its place in the stream; a report writes the sum behind the action of its own command buffer (the actions of one value run in the order they were
// registered). The sum and the epoch are the completion thread's alone.
struct VkOcclusion {
    VkQueryPool pool = VK_NULL_HANDLE;
    bool on = false;              // recording side: the game has used the counter, so a scope takes a query
    u64 begun = 0;                // recording side: the scopes that took a query
    u64 reset_until = 0;          // first query still needing a reset, in the same numbering
    u64 flushed = 0;              // recording side: the scopes of the command buffers handed to the GPU so far
    std::atomic<u64> retired{0};  // the scopes whose results are in `sum` (stored by the completion thread; a slot is reused only after its scope is retired)
    u64 epoch_start = 0;          // completion thread: the first scope the sum counts (a reset moves it)
    u64 sum = 0;                  // completion thread: the samples counted since the last reset, in scopes of the game's own resolution
    // Count scaled samples separately so converting back to guest pixels rounds the total only once.
    bool slot_scaled[16384] = {};
    u64 scaled_sum = 0;
};

// The report's second word is the time at the GPU command, even if the completion thread reads it much later.
// The recording side refreshes the correspondence between the two clocks. Each query keeps its own origin.
struct VkReportClock {
    VkQueryPool pool = VK_NULL_HANDLE;
    u64 issued = 0;
    std::atomic<u64> retired{0};
    u64 device_ticks = 0, guest_ns = 0;
    u64 last_ns = 0;  // ordered completion thread only
};

namespace {

// ---- registry, actions and completion ---------------------------------------------------------------------------------------------------

u64 timeline_value(VkQueueData& q) {
    u64 value = 0;
    vkGetSemaphoreCounterValue(vk().device, q.timeline, &value);  // (also called while a stop writes its report: it must not stop again)
    return value;
}

// The completion thread's read of the counter: it learns of a device loss here too, and a loss then stops the run with the forensics written first.
u64 timeline_value_checked(VkQueueData& q) {
    u64 value = 0;
    const VkResult r = vkGetSemaphoreCounterValue(vk().device, q.timeline, &value);
    if (r == VK_ERROR_DEVICE_LOST) vk_check(r, "vkGetSemaphoreCounterValue");
    return value;
}

// Every wait on the GPU has a limit: a wait that would be unbounded ends after this long with a stop that says so, so a hung GPU is a reported wait and not a frozen run. (The
// operating system resets a GPU that is hung for 2 seconds, and the wait then returns VK_ERROR_DEVICE_LOST at once; this is for the driver that never answers.)
constexpr u64 kWaitLimitNs = 30'000'000'000ull;

bool wait_timeline(VkQueueData& q, u64 value, u64 timeout_ns) {
    VkSemaphoreWaitInfo wait{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
    wait.semaphoreCount = 1;
    wait.pSemaphores = &q.timeline;
    wait.pValues = &value;
    const bool unbounded = timeout_ns == ~u64{0};
    const VkResult r = vkWaitSemaphores(vk().device, &wait, unbounded ? kWaitLimitNs : timeout_ns);
    if (r == VK_TIMEOUT && unbounded) {
        const std::string report = vk_diag_note_device_lost("a GPU wait that hit its limit");  // the same first step as a loss
        vk_stop("wait", std::format("queue {} did not reach timeline value {} within {} s (it had reached {}): a hang; the commands around the last one it ran:{}", q.index, value, kWaitLimitNs / 1'000'000'000ull,
                                    timeline_value(q), report));
    }
    if (r == VK_TIMEOUT) return false;
    vk_check(r, "vkWaitSemaphores");
    return true;
}

// run --gpu-sync (vk_diag.h): the wait after a submit, with the short limit; a timeout is a stop that names the commands (before the operating system resets the GPU).
void gpu_sync_wait(VkQueueData& q, u64 value) {
    const auto started = std::chrono::steady_clock::now();
    VkSemaphoreWaitInfo wait{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
    wait.semaphoreCount = 1;
    wait.pSemaphores = &q.timeline;
    wait.pValues = &value;
    const VkResult r = vkWaitSemaphores(vk().device, &wait, u64{vk_diag_gpu_sync_timeout_ms()} * 1'000'000);
    if (r == VK_TIMEOUT) vk_diag_gpu_sync_timeout(q.index, value, timeline_value(q), "the work just submitted did not finish within the limit");
    // A device lost at this wait names the same commands: each wait covers only the commands since the one before it.
    if (r == VK_ERROR_DEVICE_LOST) vk_diag_gpu_sync_timeout(q.index, value, 0, "the device was lost (VK_ERROR_DEVICE_LOST) while the work just submitted was waited for");
    if (r != VK_SUCCESS) vk_check(r, "vkWaitSemaphores (--gpu-sync)");
    vk_diag_gpu_sync_note_wait(static_cast<u64>(std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - started).count()));
    vk_diag_gpu_sync_done();
}

void completion_loop(VkQueueData* q) {
    perf_thread_register(std::format("vk completion {}", q->index));
    u64 last_completed = 0;
    auto last_progress = std::chrono::steady_clock::now();
    bool stalled = false;
    while (!q->stop.load()) {
        const u64 completed = timeline_value_checked(*q);
        // the stall gate (vk_diag.h): work pending and no progress for a while
        const auto now = std::chrono::steady_clock::now();
        if (completed != last_completed || completed >= q->submitted.load()) {
            last_completed = completed;
            last_progress = now;
            if (stalled) vk_diag_set_stalled(stalled = false);
        } else if (!stalled && now - last_progress > std::chrono::milliseconds(kVkDiagStallMs)) {
            vk_diag_set_stalled(stalled = true);
            vk_diag_stall_seen(q->index, completed, q->submitted.load(), static_cast<u64>(std::chrono::duration_cast<std::chrono::milliseconds>(now - last_progress).count()));
        }
        std::vector<std::function<void()>> ready;
        u64 next = 0;
        {
            std::unique_lock lock(q->action_lock);
            const auto end = q->actions.upper_bound(completed);
            for (auto it = q->actions.begin(); it != end; ++it) ready.push_back(std::move(it->second));
            q->actions.erase(q->actions.begin(), end);
            if (ready.empty()) {
                if (q->actions.empty()) {
                    q->done_cv.notify_all();
                    q->action_cv.wait_for(lock, std::chrono::milliseconds(20));
                    continue;
                }
                next = q->actions.begin()->first;
            } else {
                q->running += static_cast<u32>(ready.size());
            }
        }
        if (!ready.empty()) {
            {
                PerfScope zone(PerfZone::CompletionAction);
                for (auto& fn : ready) fn();
            }
            {
                std::lock_guard lock(q->action_lock);
                q->running -= static_cast<u32>(ready.size());
                q->done_value.store(completed);
            }
            q->done_cv.notify_all();
        } else if (next) {
            PerfScope zone(PerfZone::CompletionWait);
            wait_timeline(*q, next, 1'000'000);  // a smaller value may be registered meanwhile: it is found within a millisecond
        }
    }
}

// ---- the samples-passed counter -----------------------------------------------------------------------------------------------------------

// The samples a report says: the sum, and the samples of the scopes of each scale N > 1 divided by N * N (rounded to nearest).
u64 occlusion_total(const VkOcclusion& oc) {
    const u64 n = vk_resolution_scale().sixths, area = n * n;
    constexpr u64 unit_area = RenderScale::unit * RenderScale::unit;
    return oc.sum + oc.scaled_sum / area * unit_area + (oc.scaled_sum % area * unit_area + area / 2) / area;
}

// The completion thread, once a command buffer is done: the results of its scopes (scopes[first, last)) join the sum, unless they came before the last reset.
void occlusion_retire(VkQueueData& q, u64 first, u64 last) {
    VkOcclusion& oc = *q.occlusion;
    u64 from = std::max(first, oc.epoch_start);
    while (from < last) {
        const u32 slot = static_cast<u32>(from % kOcclusionSlots);
        const u32 count = static_cast<u32>(std::min<u64>({last - from, kOcclusionSlots - slot, 256}));
        u64 results[256];
        vk_check(vkGetQueryPoolResults(vk().device, oc.pool, slot, count, sizeof(u64) * count, results, sizeof(u64), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT), "vkGetQueryPoolResults (occlusion)");
        for (u32 i = 0; i < count; ++i) {
            if (oc.slot_scaled[(slot + i) % kOcclusionSlots]) oc.scaled_sum += results[i];
            else oc.sum += results[i];
        }
        from += count;
    }
    oc.retired.store(last, std::memory_order_release);
}

// The scopes recorded since the last call join the sum when the open command buffer is done: an ordered action of its value, so a reset or a report registered after it
// sees them, and one registered before it does not. Called at a samples-passed report and when the command buffer is handed to the GPU.
void occlusion_retire_recorded(VkQueueData& q) {
    VkOcclusion& oc = *q.occlusion;
    if (oc.begun <= oc.flushed) return;
    const u64 first = oc.flushed, last = oc.begun;
    oc.flushed = last;
    VkQueueData* queue = &q;
    vk_queue_after_ordered(q, vk_queue_open_value(q), [queue, first, last] { occlusion_retire(*queue, first, last); });
}

// Before vkCmdBeginRendering: a slot for the scope's query, reset here (a reset is not allowed inside a render pass instance). False when the counter is not in use.
bool occlusion_slot(VkQueueData& q) {
    VkOcclusion& oc = *q.occlusion;
    if (!oc.on) return false;
    q.record->query_slot = static_cast<u32>(oc.begun % kOcclusionSlots);
    if (oc.begun == oc.reset_until) {
        // Reset a contiguous batch of free slots. Never cross the end of the pool
        // or touch a result the completion thread has yet to read.
        const u64 pending = oc.begun - oc.retired.load(std::memory_order_acquire);
        if (pending + 16 >= kOcclusionSlots)
            vk_stop("occlusion", std::format("{} rendering scopes whose samples-passed results have not been read yet (the ring has {} slots)", pending, kOcclusionSlots));
        const u32 count = static_cast<u32>(std::min<u64>({256, kOcclusionSlots - q.record->query_slot, kOcclusionSlots - pending - 16}));
        vkCmdResetQueryPool(q.cb, oc.pool, q.record->query_slot, count);
        oc.reset_until += count;
    }
    oc.slot_scaled[q.record->query_slot] = q.record->pass_scale.scaled();  // (begin_rendering has set the scope's scale)
    ++oc.begun;
    vk_count(kVcOcclusionScopes);
    return true;
}

// ---- recording ----------------------------------------------------------------------------------------------------------------------------

void barrier_all(VkCommandBuffer cb) {
    VkMemoryBarrier2 b{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    b.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    b.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
    b.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    b.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
    VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dep.memoryBarrierCount = 1;
    dep.pMemoryBarriers = &b;
    vkCmdPipelineBarrier2(cb, &dep);
    vk_count(kVcBarriers);
}

void end_rendering(VkQueueData& q) {
    RecordState& r = *q.record;
    if (!r.rendering) return;
    {  // the scope is noted (and checkpointed) as a command: its occlusion query and its render targets are what a driver kernel at a scene change may be working on (D1)
        VkDiagCommand note;
        note.kind = "end rendering scope";
        note.queue = q.index;
        note.a = r.query_open ? r.query_slot : ~0u;
        vk_diag_mark(q.cb, note);
    }
    if (r.query_open) {
        vkCmdEndQuery(q.cb, q.occlusion->pool, r.query_slot);
        r.query_open = false;
    }
    vk_draw_end_rendering(q);
    barrier_all(q.cb);
    if (r.feedback & r.attachment_writes) {
        for (u32 i = 0; i < r.colors.size(); ++i)
            if (r.feedback & r.attachment_writes & (1u << i)) vk_feedback_copy(q.cb, *r.colors[i].texture, r.colors[i].view, true);
        if (r.feedback & r.attachment_writes & (1u << 8)) vk_feedback_copy(q.cb, *r.depth.texture, r.depth.view, true);
        barrier_all(q.cb);
    }
    vk_draw_save_particles(q);
    r.rendering = false;
    for (u32 i = 0; i < r.colors.size(); ++i)
        if (r.attachment_writes & (1u << i)) vk_texture_written(q, *r.colors[i].texture, r.feedback & (1u << i));
    if (r.attachment_writes & (1u << 8)) vk_texture_written(q, *r.depth.texture, r.feedback & (1u << 8));
    r.feedback = 0;
    r.attachment_writes = 0;
    if (vk_dump_recording()) {  // run --dump-targets: what the scope drew
        for (const Target& t : r.colors)
            if (t.texture) vk_dump_image(q, *t.texture, t.view, "scope-color");
        if (r.depth.texture) vk_dump_image(q, *r.depth.texture, r.depth.view, "scope-depth");
    }
}

// Begins dynamic rendering into the render targets the last SetRenderTargets set (contents kept), preparing their images first.
void begin_rendering(Context& c, VkQueueData& q, u32 feedback = 0) {
    RecordState& r = *q.record;
    // A draw that changes a separate attachment ends the scope immediately. Until then its
    // copy still matches the sampled image, even when other targets have been written.
    if (r.rendering && r.feedback == feedback) return;
    end_rendering(q);
    r.feedback = feedback;
    r.overlapping_targets = false;
    if (r.colors.empty() && !r.depth.texture) vk_stop("render targets", "a clear needs render targets and none are set");
    vk_queue_cb(q);
    if (r.colors.size() > 8) vk_stop("render targets", std::format("{} colour targets in one rendering scope (Vulkan's dynamic rendering here takes 8, as NVN does)", r.colors.size()));
    std::array<VkRenderingAttachmentInfo, 8> colors;  // (a scope begins about a hundred times a pass: no allocation)
    u32 color_count = 0;
    VkRenderingAttachmentInfo depth{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO}, stencil{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    bool has_depth = false, has_stencil = false;
    bool copied = false;
    u32 width = ~0u, height = ~0u, layers = 1;
    // The attachments of a scope are all scaled alike (internal resolution) or none is: the pass scale is the one factor, and the viewport, scissor, clears and push constants of the scope follow it.
    // A scope that mixes them has no one answer (the shaders divide FragCoord by it), so it stops the run, naming the two textures.
    RenderScale scale;
    const NvnTexture* scaled_by = nullptr;
    auto fit = [&](const VkImageRec& img, const VkViewInfo& v, const NvnTexture& texture) {
        r.overlapping_targets |= img.overlapping;
        width = std::min(width, std::max(img.width >> v.base_level, 1u));
        height = std::min(height, std::max(img.height >> v.base_level, 1u));
        layers = std::max(v.layer_count, 1u);
        if (!scaled_by) {
            scale = img.scale;
            scaled_by = &texture;
        } else if (scale != img.scale) {
            vk_stop("render targets", std::format("a rendering scope mixes scaled and unscaled attachments: texture {} ({}x{}) is {}x the game's size and texture {} ({}x{}) is {}x", scaled_by->id, scaled_by->width, scaled_by->height, scale.factor(), texture.id, texture.width, texture.height, img.scale.factor()));
        }
    };
    for (const Target& t : r.colors) {
        VkRenderingAttachmentInfo a{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        if (t.texture) {
            vk_texture_prepare(c, q, *t.texture, VkTexUse::RenderTarget, false);
            const VkImageRec& img = vk_texture_image(*t.texture);
            VkViewInfo v = t.view;
            v.attachment = true;
            const bool separate = (feedback & (1u << color_count)) != 0;
            if (separate) {
                copied |= vk_feedback_copy(q.cb, *t.texture, v, false);
                vk_framecap_separate_attachment(*t.texture, v);
            }
            a.imageView = vk_texture_view(*t.texture, v, separate);
            a.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
            a.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
            a.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            fit(img, t.view, *t.texture);
        }
        colors[color_count++] = a;
    }
    if (r.depth.texture) {
        vk_texture_prepare(c, q, *r.depth.texture, VkTexUse::RenderTarget, false);
        const VkImageRec& img = vk_texture_image(*r.depth.texture);
        VkViewInfo v = r.depth.view;
        v.attachment = true;
        const bool separate = (feedback & (1u << 8)) != 0;
        if (separate) {
            copied |= vk_feedback_copy(q.cb, *r.depth.texture, v, false);
            vk_framecap_separate_attachment(*r.depth.texture, v);
        }
        const VkImageView view = vk_texture_view(*r.depth.texture, v, separate);
        for (VkRenderingAttachmentInfo* a : {&depth, &stencil}) {
            a->imageView = view;
            a->imageLayout = VK_IMAGE_LAYOUT_GENERAL;
            a->loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
            a->storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        }
        // LOAD preserves the plane and NONE performs no store. Depth writes are
        // disabled for the entire scope, and stencil writes cannot touch depth.
        if (feedback & kSampledDepth) depth.storeOp = VK_ATTACHMENT_STORE_OP_NONE;
        has_depth = img.info.depth;
        has_stencil = img.info.stencil;
        fit(img, r.depth.view, *r.depth.texture);
    }
    if (width == ~0u) vk_stop("render targets", "every render target of a clear is missing its texture");
    r.pass_scale = scale;
    if (scale.scaled()) vk_scale_stats().scaled_passes.fetch_add(1, std::memory_order_relaxed);
    VkRenderingInfo info{VK_STRUCTURE_TYPE_RENDERING_INFO};
    info.renderArea = {{0, 0}, {width, height}};
    info.layerCount = layers;
    info.colorAttachmentCount = color_count;
    info.pColorAttachments = colors.data();
    info.pDepthAttachment = has_depth ? &depth : nullptr;
    info.pStencilAttachment = has_stencil ? &stencil : nullptr;
    if (copied) barrier_all(q.cb);
    const bool query = occlusion_slot(q);
    vkCmdBeginRendering(q.cb, &info);
    if (query) {
        vkCmdBeginQuery(q.cb, q.occlusion->pool, r.query_slot, VK_QUERY_CONTROL_PRECISE_BIT);
        r.query_open = true;
    }
    r.rendering = true;
    r.area = info.renderArea;
    r.layers = layers;
    vk_count(kVcRenderPasses);
    {
        VkDiagCommand note;
        note.kind = "begin rendering scope";
        note.queue = q.index;
        note.a = query ? r.query_slot : ~0u;
        note.b = color_count;
        note.c = width;
        note.d = height;
        vk_diag_mark(q.cb, note);
    }
}

// The rectangle a clear covers: the render area (the image's own size), or the first scissor, the one the draws use, which is in the game's texels, times the scope's scale (internal
// resolution). The scissor is the queue's state: it stays through a change of targets and from one submit to the next, as on the console (sdk 0x47ace0 writes no scissor).
VkClearRect clear_rect(const RecordState& r, VkRect2D area, RenderScale scale) {
    VkRect2D rect = area;
    if (r.draw.scissor_set) {
        const s32* scissor = r.draw.scissor[0];
        // (64-bit: the game's "no scissor" is 0, 0, 2147483647, 2147483647, which times the scale does not fit 32 bits)
        const s64 x0 = std::max<s64>(scale.edge(scissor[0]), 0), y0 = std::max<s64>(scale.edge(scissor[1]), 0);
        const s64 x1 = std::min<s64>(scale.edge(s64{scissor[0]} + scissor[2]), area.extent.width), y1 = std::min<s64>(scale.edge(s64{scissor[1]} + scissor[3]), area.extent.height);
        rect = {{static_cast<s32>(x0), static_cast<s32>(y0)}, {static_cast<u32>(std::max<s64>(x1 - x0, 0)), static_cast<u32>(std::max<s64>(y1 - y0, 0))}};
    }
    return {rect, 0, r.layers};
}
VkClearRect clear_rect(const RecordState& r) { return clear_rect(r, r.area, r.pass_scale); }

// ---- decoding the recorded commands -----------------------------------------------------------------------------------------------------

struct Region {
    s32 x, y, z, w, h, d;
};

NvnTexture* texture_at(const u32* words) {
    const u64 storage = u64{words[0]} | (u64{words[1]} << 32);
    return storage ? nvn_object_at<NvnTexture>(storage) : nullptr;
}

u64 u64_at(const u32* words) { return u64{words[0]} | (u64{words[1]} << 32); }

// A texture view recorded in the stream (16 bytes of the driver's own layout): the driver's getters say what it sets.
// The driver's own getters (three calls into the translated SDK a view: 100 ns each, and a render-target command has four views). What they read is decode_view's: kept for the check.
VkViewInfo decode_view_with_driver(Context& c, const u32* words, bool present) {
    VkViewInfo view;
    if (!present) return view;
    // On the recording thread (vk_recorder.h) `c` is a copy of the registers of a guest thread that is running on: the translated getters push their frames below its sp. They run on a stack of
    // the recording thread's own.
    Context own;
    Context* ctx = &c;
    if (vk_recorder_on_thread()) {
        own = c;
        own.sp = vk_recorder_guest_stack();
        ctx = &own;
    }
    const u64 ptr = reinterpret_cast<u64>(words);
    s32 base = 0, count = 0, value = 0;
    if (nvn_driver_value(*ctx, "TextureViewGetLevels", {ptr, reinterpret_cast<u64>(&base), reinterpret_cast<u64>(&count)}) & 1) {
        view.base_level = static_cast<u32>(base);
        view.level_count = static_cast<u32>(count);
    }
    if (nvn_driver_value(*ctx, "TextureViewGetLayers", {ptr, reinterpret_cast<u64>(&base), reinterpret_cast<u64>(&count)}) & 1) {
        view.base_layer = static_cast<u32>(base);
        view.layer_count = static_cast<u32>(count);
    }
    if (nvn_driver_value(*ctx, "TextureViewGetFormat", {ptr, reinterpret_cast<u64>(&value)}) & 1) view.format = static_cast<u32>(value);
    return view;
}

// What the getters (sdk 0x45ebc0 to 0x45ec84) read of the 16 bytes of an NVNtextureView: a 64-bit word of flags and fields (bit 56 the levels are set, 57 the layers, 58 the format), the
// first level in byte 4, the number of levels in bits 40 to 47 of the word, the first layer and the layer count as signed 16-bit fields in its low 32 bits, and the format word at byte 8
// (vk_draw.cpp decode_view_state has the same layout for the views of the texture pool). run --check-recording compares the two on every view.
VkViewInfo decode_view(Context& c, const u32* words, bool present) {
    VkViewInfo view;
    if (!present) return view;
    const u8* state = reinterpret_cast<const u8*>(words);
    u64 word;
    std::memcpy(&word, state, 8);
    if ((word >> 56) & 1) {
        view.base_level = state[4];
        view.level_count = static_cast<u32>((word >> 40) & 0xFF);
    }
    if ((word >> 57) & 1) {
        view.base_layer = static_cast<u32>(static_cast<s32>(static_cast<s16>(word & 0xFFFF)));
        view.layer_count = static_cast<u32>(static_cast<s32>(static_cast<s16>((word >> 16) & 0xFFFF)));
    }
    if ((word >> 58) & 1) std::memcpy(&view.format, state + 8, 4);
    if (vk_recording_check()) {
        const VkViewInfo driver = decode_view_with_driver(c, words, present);
        const bool same = driver.base_level == view.base_level && driver.level_count == view.level_count && driver.base_layer == view.base_layer && driver.layer_count == view.layer_count && driver.format == view.format;
        ++g_vk_view_checks;
        if (!same) vk_stop("recording check", std::format("a texture view decodes to levels {}+{} layers {}+{} format {} here and {}+{} {}+{} {} by the driver's getters", view.base_level, view.level_count, view.base_layer, view.layer_count, view.format,
                                                    driver.base_level, driver.level_count, driver.base_layer, driver.layer_count, driver.format));
    }
    return view;
}

// Which subresources and texels a copy region names.
struct Sub {
    VkImageSubresourceLayers layers{};
    VkOffset3D offset{};
    VkExtent3D extent{};
    u32 slices = 1;  // slices of a 3D image or layers of an array
    bool whole_level = false;
    VkViewInfo view(VkViewInfo v) const {
        v.base_level = layers.mipLevel;
        v.level_count = 1;
        v.base_layer = layers.baseArrayLayer;
        v.layer_count = layers.layerCount;
        return v;
    }
};

// A region with no texels: the driver returns without a command (sdk 0x47c760, 0x44e430, 0x44d810 and 0x44df80 test the sizes first), so the callers do too, before any barrier. The height of a
// 1D array's region is its number of layers, and its depth is not read.
constexpr u32 kTarget1DArray = 3;
bool empty_region(const NvnTexture& texture, const Region& r) { return r.w == 0 || r.h == 0 || (r.d == 0 && texture.target != kTarget1DArray); }

Sub subresource_for(const VkImageRec& img, const VkViewInfo& view, Region r, bool raw_samples = false) {
    Sub s;
    const bool array = img.layers > 1 && img.type != VK_IMAGE_TYPE_3D;
    const u32 level = view.base_level;
    if (level >= img.levels) vk_stop("copy", std::format("level {} of a texture with {} levels", level, img.levels));
    const bool line = img.type == VK_IMAGE_TYPE_1D;
    if (line) r.z = r.y, r.d = r.h;  // the layers of a 1D array are the region's y and height (the target 3 test of the driver's four functions), as they are the texture's height (img.layers)
    const bool volume = img.type == VK_IMAGE_TYPE_3D;
    if (r.w < 1 || r.h < 1 || r.d < 1) vk_stop("copy", std::format("a copy region of {}x{}x{} texels", r.w, r.h, r.d));
    // NVN layer selection is relative to the view. A 3D level occupies a
    // single Vulkan array layer, with the slice selected by the Z offset.
    const u32 ld = volume ? std::max(img.depth >> level, 1u) : 1;
    const s64 first = s64{view.base_layer} + r.z;
    if (r.z < 0 || first + r.d > (volume ? ld : img.layers) || (view.layer_count && s64{r.z} + r.d > view.layer_count))
        vk_stop("copy", std::format("a copy region names slices {}+{} outside the texture view", first, r.d));
    s.layers = {img.info.aspect, level, array ? static_cast<u32>(first) : 0u, array ? static_cast<u32>(r.d) : 1};
    s.offset = {r.x, r.y, volume ? static_cast<s32>(first) : 0};
    s.extent = {static_cast<u32>(r.w), static_cast<u32>(r.h), volume ? static_cast<u32>(r.d) : 1u};
    if (line) {
        s.offset.y = 0;
        s.extent.height = 1;
    }
    s.slices = array ? s.layers.layerCount : s.extent.depth;
    // The region is the game's: its bounds and whole_level are measured in the NVN texture's own texels (a scaled image, internal resolution, is `scale` times larger; the callers that
    // record Vulkan commands multiply the offset and extent by it: scaled_sub).
    const u32 lw = std::max(img.nvn_width >> level, 1u) * (raw_samples ? img.samples_x : 1);
    const u32 lh = std::max(img.nvn_height >> level, 1u) * (raw_samples ? img.samples_y : 1);
    if (s.offset.x < 0 || s.offset.y < 0 || static_cast<u32>(s.offset.x) + s.extent.width > lw || static_cast<u32>(s.offset.y) + s.extent.height > lh)
        vk_stop("copy", std::format("a copy region {}x{}x{} at ({}, {}, {}) is outside level {} of the texture ({}x{}x{})", s.extent.width, s.extent.height, s.extent.depth, s.offset.x, s.offset.y, s.offset.z, level, lw, lh, ld));
    const u32 bw = img.info.block_width, bh = img.info.block_height;
    if (img.info.compressed) {
        const bool aligned = s.offset.x % bw == 0 && s.offset.y % bh == 0 && (s.extent.width % bw == 0 || static_cast<u32>(s.offset.x) + s.extent.width == lw) &&
                             (s.extent.height % bh == 0 || static_cast<u32>(s.offset.y) + s.extent.height == lh);
        if (!aligned) vk_stop("copy", "a copy region of a block-compressed texture that is not aligned to its blocks");
    }
    s.whole_level = s.offset.x == 0 && s.offset.y == 0 && s.offset.z == 0 && s.extent.width == lw && s.extent.height == lh && s.extent.depth == ld &&
                    (!array || (s.layers.baseArrayLayer == 0 && s.layers.layerCount == img.layers));
    return s;
}

// The region as the image has it: x and y times the image's scale (1: as it is).
Sub scaled_sub(Sub s, const VkImageRec& image) {
    const VkOffset3D end = image.scaled_offset({s.offset.x + static_cast<s32>(s.extent.width), s.offset.y + static_cast<s32>(s.extent.height), s.offset.z}, s.layers.mipLevel);
    s.offset = image.scaled_offset(s.offset, s.layers.mipLevel);
    s.extent.width = static_cast<u32>(end.x - s.offset.x);
    s.extent.height = static_cast<u32>(end.y - s.offset.y);
    return s;
}

struct BufferLayout {
    u32 row_length = 0, image_height = 0;
    u64 required = 0, row_stride = 0, image_stride = 0;
    bool direct = false;
};

BufferLayout buffer_layout(const VkImageRec& img, const Sub& s, u64 row_stride, u64 image_stride) {
    const u32 bytes = img.info.bytes, bw = img.info.block_width, bh = img.info.block_height;
    const u64 blocks_w = (s.extent.width + bw - 1) / bw, blocks_h = (s.extent.height + bh - 1) / bh;
    const u64 row_bytes = blocks_w * bytes;
    if (row_stride == 0) row_stride = row_bytes;
    if (image_stride == 0) image_stride = row_stride * blocks_h;
    if (row_stride < row_bytes || image_stride < row_stride * (blocks_h - 1) + row_bytes || row_stride > UINT32_MAX)
        vk_stop("copy", std::format("a buffer copy with a row stride of {} and an image stride of {} bytes for rows of {} bytes and {} rows", row_stride, image_stride, row_bytes, blocks_h));
    BufferLayout l;
    l.row_stride = row_stride;
    l.image_stride = image_stride;
    l.direct = row_stride % bytes == 0 && image_stride % row_stride == 0 && row_stride / bytes * bw <= UINT32_MAX && image_stride / row_stride * bh <= UINT32_MAX;
    l.row_length = static_cast<u32>(row_stride / bytes * bw);
    l.image_height = static_cast<u32>(image_stride / row_stride * bh);
    l.required = (s.slices - 1) * image_stride + (blocks_h - 1) * row_stride + row_bytes;
    return l;
}

void note_range(VkQueueData& q, const VkBufferRange& range) { gpu_use_note(range.pool->use, q, vk_queue_open_value(q)); }

// Copies of encoded blocks operate on the same pool bytes that feed the decoder.
// An image write version makes all views decode the new contents on their next use.
VkBlockSurface encoded_surface(VkQueueData& q, NvnTexture& t, const VkImageRec& img, const Sub& s, VkBufferRange& range) {
    range = vk_resolve(t.gpu_address, t.size, "compressed texture copy");
    vk_texture_sync_buffer(q, range, t.size);
    note_range(q, range);
    VkBlockSurface surface{};
    surface.address = range.pool->address + range.offset;
    surface.x = static_cast<u32>(s.offset.x) / img.info.block_width;
    surface.y = static_cast<u32>(s.offset.y) / img.info.block_height;
    surface.z = img.type == VK_IMAGE_TYPE_3D ? static_cast<u32>(s.offset.z) : s.layers.baseArrayLayer;
    if (img.layout.levels.empty()) vk_stop("copy", "missing compressed texture layout");
    const VkLevelGeometry& g = img.layout.levels[s.layers.mipLevel];
    if (!g.gob_columns) {
        surface.pitch = t.stride ? t.stride : g.width_blocks * img.info.bytes;
    } else {
        surface.address += g.source_offset;
        surface.layer_stride = img.type == VK_IMAGE_TYPE_3D ? 0 : img.layout.layer_stride;
        surface.columns = static_cast<u32>(g.gob_columns);
        surface.rows = static_cast<u32>(g.blocks_down);
        surface.tall = g.gobs_tall;
        surface.deep = g.gobs_deep;
    }
    return surface;
}

VkBlockCopy block_copy(const VkImageRec& img, const Sub& s, u32 flags) {
    const u32 bw = img.info.block_width, bh = img.info.block_height;
    return {{}, {}, (s.extent.width + bw - 1) / bw, (s.extent.height + bh - 1) / bh, s.slices, img.info.bytes, flags & 0x1c};
}

VkOwnedBuffer transfer_buffer(VkQueueData& q, u64 bytes) {
    VkOwnedBuffer temp = vk_create_buffer(bytes, VkBufferKind::DeviceScratch);
    vk_queue_after(q, vk_queue_open_value(q), [temp]() mutable { vk_destroy_buffer(temp); });
    return temp;
}

void copy_encoded(VkQueueData& q, VkBlockCopy copy, const VkBufferRange& src, u64 src_bytes, const VkBufferRange& dst, u64 dst_bytes) {
    VkCommandBuffer cb = vk_queue_cb(q);
    if (capture_full()) capture_reference(src.pool->address + src.offset, src_bytes);
    if (src.buffer == dst.buffer && src.offset < dst.offset + dst_bytes && dst.offset < src.offset + src_bytes) {
        const u32 pitch = copy.width * copy.bytes;
        const u64 stride = u64{pitch} * copy.height;
        const VkBlockSurface temp{transfer_buffer(q, stride * copy.slices).address, stride, pitch};
        VkBlockCopy snapshot = copy;
        snapshot.dst = temp;
        snapshot.flips = 0;
        vk_copy_blocks(cb, snapshot);
        copy.src = temp;
    }
    vk_copy_blocks(cb, copy);
    vk_pool_gpu_write(q, dst, dst_bytes);
}

// ---- the command kinds --------------------------------------------------------------------------------------------------------------------

enum class Cmd : u8 { Unknown, State, Call, Barrier, ClearColor, ClearColori, ClearColorui, ClearDepthStencil, ClearTexture, ClearTexturei, ClearTextureui, ClearBuffer, CopyBB, CopyBT, CopyTB, CopyTT,
                      Update, Draw, Dispatch, SetRenderTargets, Fence, Wait, ReportValue, ReportCounter, ResetCounter, Discard };

Cmd classify(std::string_view name) {
    if (name == "CallCommands") return Cmd::Call;  // the walk has replaced it by the recordings it names
    // ResolveDepthBuffer emits Maxwell DECOMPRESS_ZETA_SURFACE (0x11fc).
    // Store the active depth attachment and make its writes available to
    // subsequent accesses. Vulkan owns the backing compression metadata.
    if (name == "Barrier" || name == "ResolveDepthBuffer") return Cmd::Barrier;
    if (name == "ClearColor") return Cmd::ClearColor;
    if (name == "ClearColori") return Cmd::ClearColori;
    if (name == "ClearColorui") return Cmd::ClearColorui;
    if (name == "ClearDepthStencil") return Cmd::ClearDepthStencil;
    if (name == "ClearTexture") return Cmd::ClearTexture;
    if (name == "ClearTexturei") return Cmd::ClearTexturei;
    if (name == "ClearTextureui") return Cmd::ClearTextureui;
    if (name == "ClearBuffer") return Cmd::ClearBuffer;
    if (name == "CopyBufferToBuffer") return Cmd::CopyBB;
    if (name == "CopyBufferToTexture") return Cmd::CopyBT;
    if (name == "CopyTextureToBuffer") return Cmd::CopyTB;
    if (name == "CopyTextureToTexture" || name == "Downsample" || name == "DownsampleTextureView") return Cmd::CopyTT;
    if (name == "UpdateUniformBuffer") return Cmd::Update;
    if (name == "SetRenderTargets") return Cmd::SetRenderTargets;
    if (name == "FenceSync") return Cmd::Fence;
    if (name == "WaitSync") return Cmd::Wait;
    if (name == "ReportValue") return Cmd::ReportValue;
    if (name == "ReportCounter") return Cmd::ReportCounter;
    if (name == "ResetCounter") return Cmd::ResetCounter;
    if (name.starts_with("Discard")) return Cmd::Discard;
    if (name.starts_with("Draw") || name.starts_with("MultiDraw")) return Cmd::Draw;
    if (name.starts_with("Dispatch")) return Cmd::Dispatch;
    if (name.starts_with("Bind") || name.starts_with("Set")) return Cmd::State;
    return Cmd::Unknown;
}

// The kind of each opcode: the table is made from the command names once (static initialisation is thread safe), and a command costs one load. It took a mutex and, the first time an
// opcode was seen, the string comparisons of classify, for every command. An opcode past the table is no command (name "?": Unknown).
u64 g_state_commands_pending = 0;  // the state commands since the last submit ended (the recording thread's: counted once a submit, not with a locked add each)

Cmd kind_of(u32 opcode) {
    static const std::vector<Cmd> table = nvn_opcode_table<Cmd>(classify);
    return opcode < table.size() ? table[opcode] : Cmd::Unknown;
}

// Partial writes use the attachment's own conversion and write masks. These tiny
// shaders are created with the device and shared by every format and sample count.
const u32 kClearVertex[] =
#include "clear.vert.spv.inc"
    ;
const u32 kClearFloat[] =
#include "clear_vec4.frag.spv.inc"
    ;
const u32 kClearInt[] =
#include "clear_ivec4.frag.spv.inc"
    ;
const u32 kClearUint[] =
#include "clear_uvec4.frag.spv.inc"
    ;
const u32 kExtendSidesSpirv[] =
#include "extend_sides.comp.spv.inc"
    ;
struct ImagePasses {
    VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline extend = VK_NULL_HANDLE;
    VkPipelineLayout clear_layout = VK_NULL_HANDLE;
    VkShaderEXT clear_vertex = VK_NULL_HANDLE, clear_float = VK_NULL_HANDLE, clear_int = VK_NULL_HANDLE, clear_uint = VK_NULL_HANDLE;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    struct Slot {
        VkDescriptorSet set = VK_NULL_HANDLE;
        u64 value = 0;
        VkImageView view = VK_NULL_HANDLE;
    } sides[kMaxVkQueues][kCommandRing];
} g_image_passes;

// The attachment's own level, with identity swizzle for storage access.
VkImageView storage_view(const Target& target) {
    VkViewInfo view = target.view;
    view.attachment = false;
    view.sampled = true;
    view.target = 4;  // 2D array
    view.level_count = 1;
    for (u32 i = 0; i < 4; ++i) view.swizzle[i] = 2 + i;
    return vk_texture_view(*target.texture, view);
}

// The Vulkan format a view of the texture has, as vk_texture_view resolves it: the view's own, else the texture's, which is not the image's when textures of two formats share one image.
VkFormat resolved_format(const NvnTexture& texture, const VkViewInfo& view, const VkImageRec& img) {
    const u32 format = view.format ? view.format : texture.format;
    if (format == img.nvn_format) return img.format;
    VkFormatInfo info;
    std::string why;
    if (!vk_format_info(format, info, why)) vk_stop("view format", why);
    return info.astc ? img.format : info.format;
}

void write_storage_view(VkDescriptorSet set, VkImageView view) {
    VkDescriptorImageInfo image_info{VK_NULL_HANDLE, view, VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    write.dstSet = set;
    write.dstBinding = 0;
    write.descriptorCount = 1;
    write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    write.pImageInfo = &image_info;
    vkUpdateDescriptorSets(vk().device, 1, &write, 0, nullptr);
}

void masked_clear(VkQueueData& q, NvnTexture& texture, VkViewInfo view, VkRect2D rect, const u32* value, u32 mask, bool stencil) {
    const VkImageRec& img = vk_texture_image(texture);
    const VkFormat format = resolved_format(texture, view, img);
    const VkCommandBuffer cb = q.cb;
    barrier_all(cb);
    vk_bind_solid_shaders(cb, format, stencil ? nullptr : value);
    vk_draw_attachment_state(q, rect, img.samples, stencil ? VK_IMAGE_ASPECT_STENCIL_BIT : VK_IMAGE_ASPECT_COLOR_BIT, mask, value[0] & 0xff);
    VkRenderingAttachmentInfo attachment{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    attachment.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
    attachment.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
    attachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    VkRenderingInfo info{VK_STRUCTURE_TYPE_RENDERING_INFO};
    info.renderArea = rect;
    info.layerCount = 1;
    if (stencil) info.pStencilAttachment = &attachment;
    else {
        info.colorAttachmentCount = 1;
        info.pColorAttachments = &attachment;
    }
    const u32 layers = std::max(1u, view.layer_count);
    view.attachment = true;
    view.level_count = view.layer_count = 1;
    for (u32 i = 0; i < layers; ++i, ++view.base_layer) {
        attachment.imageView = vk_texture_view(texture, view);
        vkCmdBeginRendering(cb, &info);
        vkCmdDraw(cb, 3, 1, 0, 0);
        vkCmdEndRendering(cb);
    }
    barrier_all(cb);
    vk_texture_written(q, texture);
}

void masked_attachment(Context& c, VkQueueData& q, const Target& target, const u32* value, u32 mask, bool stencil) {
    const VkImageRec& img = vk_texture_image(*target.texture);
    const VkExtent2D size{std::max(1u, img.width >> target.view.base_level), std::max(1u, img.height >> target.view.base_level)};
    const VkRect2D rect = clear_rect(*q.record, {{0, 0}, size}, img.scale).rect;
    if (!rect.extent.width || !rect.extent.height) return;
    end_rendering(q);
    vk_texture_prepare(c, q, *target.texture, VkTexUse::RenderTarget, false);
    masked_clear(q, *target.texture, target.view, rect, value, mask, stencil);
}

// run --texture-survey: a clear of an attachment (the scissor's rectangle inside the target's level, or all of it).
void survey_attachment_clear(const RecordState& r, const Target& t, SurveyUse use, u32 mask) {
    const VkImageRec& img = vk_texture_image(*t.texture);
    const s32 w = static_cast<s32>(std::max(img.nvn_width >> t.view.base_level, 1u)), h = static_cast<s32>(std::max(img.nvn_height >> t.view.base_level, 1u));  // the game's texels
    s32 x0 = 0, y0 = 0, x1 = w, y1 = h;
    if (r.draw.scissor_set) {
        const s32* scissor = r.draw.scissor[0];
        x0 = std::clamp(scissor[0], 0, w);
        y0 = std::clamp(scissor[1], 0, h);
        x1 = static_cast<s32>(std::clamp<s64>(s64{scissor[0]} + scissor[2], x0, w));  // (64-bit: "no scissor" is 2147483647 wide)
        y1 = static_cast<s32>(std::clamp<s64>(s64{scissor[1]} + scissor[3], y0, h));
    }
    vk_survey_clear(*t.texture, use, t.view, x0, y0, static_cast<u32>(x1 - x0), static_cast<u32>(y1 - y0), mask);
}

void clear_attachment(Context& c, VkQueueData& q, const u32* at, Cmd kind) {
    RecordState& r = *q.record;
    const u32 index = at[1];
    if (index >= r.colors.size() || !r.colors[index].texture) vk_stop("ClearColor", std::format("render target {} is not set", index));
    if ((at[6] & 0xF) == 0) return;  // no channel is written
    if (vk_survey_on()) survey_attachment_clear(r, r.colors[index], SurveyUse::ClearColor, at[6] & 0xF);
    if ((at[6] & 0xF) != 0xF) {
        masked_attachment(c, q, r.colors[index], at + 2, at[6] & 15, false);
        vk_count(kVcClears);
        return;
    }
    begin_rendering(c, q);
    VkClearAttachment a{};
    a.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    a.colorAttachment = index;
    std::memcpy(a.clearValue.color.float32, at + 2, 16);  // the same 16 bytes read as floats, signed or unsigned integers by the form of the command
    (void)kind;
    const VkClearRect rect = clear_rect(r);
    if (rect.rect.extent.width && rect.rect.extent.height) {
        vkCmdClearAttachments(q.cb, 1, &a, 1, &rect);
        r.attachment_writes |= 1u << index;
    }
    vk_count(kVcClears);
}

// Bit 0 selects depth, bit 1 selects stencil. Only the low byte of each argument is defined.
u32 clear_depth_stencil_mask(const u32* at) { return ((at[2] & 0xff) ? 1u : 0u) | ((at[4] & 0xff) ? 2u : 0u); }

void clear_depth_stencil(Context& c, VkQueueData& q, const u32* at) {
    RecordState& r = *q.record;
    if (!r.depth.texture) vk_stop("ClearDepthStencil", "no depth target is set");
    const u32 mask = clear_depth_stencil_mask(at);
    const u32 stencil_mask = at[4] & 0xFF;  // the game passes 0xffffffff for "every bit"; the stencil buffer has 8
    if (vk_survey_on()) survey_attachment_clear(r, r.depth, SurveyUse::ClearDepth, mask);
    const VkImageRec& img = vk_texture_image(*r.depth.texture);
    if (stencil_mask && stencil_mask != 0xFF && img.info.stencil) {
        masked_attachment(c, q, r.depth, at + 3, stencil_mask, true);
        if (!(mask & 1) || !img.info.depth) {
            vk_count(kVcClears);
            return;
        }
    }
    VkClearAttachment a{};
    a.aspectMask = ((mask & 1) && img.info.depth ? VK_IMAGE_ASPECT_DEPTH_BIT : 0) | (stencil_mask == 0xff && img.info.stencil ? VK_IMAGE_ASPECT_STENCIL_BIT : 0);
    if (!a.aspectMask) return;
    begin_rendering(c, q);
    float depth_value;
    std::memcpy(&depth_value, &at[1], 4);
    if ((a.aspectMask & VK_IMAGE_ASPECT_DEPTH_BIT) && !vk().unrestricted_depth && (depth_value < 0 || depth_value > 1))
        vk_stop("ClearDepthStencil", "device lacks unrestricted depth clears");
    a.clearValue.depthStencil = {depth_value, at[3] & 0xFF};
    const VkClearRect rect = clear_rect(r);
    if (rect.rect.extent.width && rect.rect.extent.height) {
        vkCmdClearAttachments(q.cb, 1, &a, 1, &rect);
        r.attachment_writes |= 1u << 8;
    }
    vk_count(kVcClears);
}

void clear_texture(Context& c, VkQueueData& q, const u32* at, Cmd kind) {
    NvnTexture* tex = texture_at(at + 1);
    if (!tex) vk_stop("ClearTexture", "no texture");
    const u32 mask = at[18] & 0xF;
    if (!mask) return;
    const VkViewInfo view = decode_view(c, at + 4, at[3] != 0);
    const Region region = *reinterpret_cast<const Region*>(at + 8);
    if (empty_region(*tex, region)) return;
    if (vk_survey_on()) vk_survey_clear(*tex, SurveyUse::ClearTexture, view, region.x, region.y, static_cast<u32>(region.w), static_cast<u32>(region.h), at[18] & 0xF);
    end_rendering(q);
    VkCommandBuffer cb = vk_queue_cb(q);
    const VkImageRec& probe = vk_texture_image(*tex);
    if (probe.info.depth || probe.info.stencil || probe.info.compressed) vk_stop("ClearTexture", "a depth, stencil or compressed texture (nvnCommandBufferClearTexture clears colour)");
    const Sub s = subresource_for(probe, view, region);
    vk_texture_prepare(c, q, *tex, VkTexUse::Dest, mask == 15 && s.whole_level && probe.levels == 1);
    if (vk_framecap_recording()) vk_framecap_writes(q, *tex, s.view(view));
    VkImageRec& img = vk_texture_image(*tex);
    VkClearColorValue value{};
    std::memcpy(value.float32, at + 14, 16);
    (void)kind;
    barrier_all(cb);
    // vkCmdClearColorImage encodes the colour in the image's format, which is another texture's when the two share the image: such a clear goes through a view of this texture's own format, as a
    // rectangle does. (The format of the command's view is not read: the driver's function leaves it out of the view it makes, sdk 0x47c7d4.)
    if (mask != 15) {
        VkViewInfo target = s.view({});
        if (img.type == VK_IMAGE_TYPE_3D) {
            target.base_layer = static_cast<u32>(s.offset.z);
            target.layer_count = s.extent.depth;
        }
        const Sub sub = scaled_sub(s, img);
        masked_clear(q, *tex, target, {{sub.offset.x, sub.offset.y}, {sub.extent.width, sub.extent.height}}, at + 14, mask, false);
        vk_count(kVcClears);
        return;
    }
    if (s.whole_level && resolved_format(*tex, {}, img) == img.format) {
        const VkImageSubresourceRange range{img.info.aspect, s.layers.mipLevel, 1, s.layers.baseArrayLayer, s.layers.layerCount};
        vkCmdClearColorImage(cb, img.image, VK_IMAGE_LAYOUT_GENERAL, &value, 1, &range);
    } else {
        // render into the level with a clear of the region
        VkViewInfo target;
        target.base_level = s.layers.mipLevel;
        target.level_count = 1;
        target.base_layer = img.type == VK_IMAGE_TYPE_3D ? static_cast<u32>(s.offset.z) : s.layers.baseArrayLayer;
        target.layer_count = s.slices;
        target.attachment = true;
        VkRenderingAttachmentInfo a{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        a.imageView = vk_texture_view(*tex, target);
        a.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
        a.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
        a.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        VkRenderingInfo info{VK_STRUCTURE_TYPE_RENDERING_INFO};
        info.renderArea = {{0, 0}, {std::max(img.width >> s.layers.mipLevel, 1u), std::max(img.height >> s.layers.mipLevel, 1u)}};
        info.layerCount = s.slices;
        info.colorAttachmentCount = 1;
        info.pColorAttachments = &a;
        vkCmdBeginRendering(cb, &info);
        VkClearAttachment clear{VK_IMAGE_ASPECT_COLOR_BIT, 0, {}};
        clear.clearValue.color = value;
        const Sub region = scaled_sub(s, img);  // the game's rectangle, in the image's texels
        const VkClearRect rect{{{region.offset.x, region.offset.y}, {region.extent.width, region.extent.height}}, 0, s.slices};
        vkCmdClearAttachments(cb, 1, &clear, 1, &rect);
        vkCmdEndRendering(cb);
        vk_count(kVcRenderPasses);
    }
    barrier_all(cb);
    vk_count(kVcClears);
    vk_texture_written(q, *tex);
    if (vk_dump_recording()) vk_dump_image(q, *tex, view, "clear-texture");
}

void copy_buffer_texture(Context& c, VkQueueData& q, const u32* at, bool to_texture) {
    // CopyBufferToTexture: src(2) texture(2) view?(1+4) region(6) flags strides(2); CopyTextureToBuffer: texture(2) view?(1+4) region(6) dst(2) flags strides(2)
    NvnTexture* tex = to_texture ? texture_at(at + 3) : texture_at(at + 1);
    const u32* view_at = to_texture ? at + 5 : at + 3;
    const u64 address = to_texture ? u64_at(at + 1) : u64_at(at + 14);
    const Region region = *reinterpret_cast<const Region*>(to_texture ? at + 10 : at + 8);
    const u32 flags = at[16];
    const u64 row_stride = at[17], image_stride = at[18];
    if (!tex) vk_stop("copy", "a buffer copy without a texture");
    // Bit 1 selects a transfer engine on upload. Bit 0 selects filtering, with no
    // effect on a 1:1 buffer copy. The remaining bits reverse the traversal axes.
    if (flags & ~0x1fu) vk_stop("copy", std::format("unknown buffer copy flags 0x{:x}", flags));
    if (empty_region(*tex, region)) return;
    const VkViewInfo view = decode_view(c, view_at + 1, view_at[0] != 0);
    end_rendering(q);
    VkCommandBuffer cb = vk_queue_cb(q);
    const VkImageRec& probe = vk_texture_image(*tex);
    if (view.format && view.format != tex->format) {
        VkFormatInfo copy_format;
        std::string why;
        if (!vk_format_info(view.format, copy_format, why)) vk_stop("copy view", why);
        if (copy_format.bytes != probe.info.bytes || copy_format.block_width != probe.info.block_width || copy_format.block_height != probe.info.block_height)
            vk_stop("copy view", "the texture and view have different texel block sizes");
    }
    // The buffer commands (sdk 0x44d8f0 and 0x44df80) address storage directly, in blocks or samples.
    const Sub s = subresource_for(probe, view, region, true);
    const BufferLayout layout = buffer_layout(probe, s, row_stride, image_stride);
    const VkBufferRange range = vk_resolve(address, layout.required, to_texture ? "CopyBufferToTexture" : "CopyTextureToBuffer");
    vk_texture_sync_buffer(q, range, layout.required);
    note_range(q, range);
    const VkBlockSurface linear{range.pool->address + range.offset, layout.image_stride, static_cast<u32>(layout.row_stride)};
    if (vk_survey_on())
        vk_survey_use(*tex, to_texture ? SurveyUse::BufferToTexture : SurveyUse::TextureToBuffer,
                      std::format("level {} layers {}+{} region {},{},{} {}x{}x{} buffer pool {} cpu_visible {}", s.layers.mipLevel, s.layers.baseArrayLayer, s.layers.layerCount, s.offset.x, s.offset.y, s.offset.z, s.extent.width,
                                  s.extent.height, s.extent.depth, range.pool->pool ? range.pool->pool->id : 0, range.pool->host_visible));
    if (probe.info.astc) {
        VkBufferRange backing;
        VkBlockCopy blocks = block_copy(probe, s, flags);
        blocks.src = linear;
        blocks.dst = encoded_surface(q, *tex, probe, s, backing);
        if (to_texture) copy_encoded(q, blocks, range, layout.required, backing, tex->size);
        else {
            std::swap(blocks.src, blocks.dst);
            copy_encoded(q, blocks, backing, tex->size, range, layout.required);
        }
        vk_count(to_texture ? kVcCopiesBufferTexture : kVcCopiesTextureBuffer);
        return;
    }
    if (capture_full() && to_texture) capture_reference(address, layout.required);
    vk_texture_prepare(c, q, *tex, to_texture ? VkTexUse::Dest : VkTexUse::Source, to_texture && s.whole_level && probe.levels == 1);
    if (to_texture && vk_framecap_recording()) vk_framecap_writes(q, *tex, s.view(view));
    VkImageRec& img = vk_texture_image(*tex);
    barrier_all(cb);
    VkBufferImageCopy2 copy{VK_STRUCTURE_TYPE_BUFFER_IMAGE_COPY_2};
    copy.bufferOffset = range.offset;
    copy.bufferRowLength = layout.row_length;
    copy.bufferImageHeight = layout.image_height;
    copy.imageSubresource = s.layers;
    copy.imageOffset = s.offset;
    copy.imageExtent = s.extent;
    const bool aligned = range.offset % img.info.bytes == 0 && (!(img.info.depth || img.info.stencil) || range.offset % 4 == 0);
    if (layout.direct && aligned && !(flags & 0x1c)) {
        vk_texture_buffer_copy(q, img, range.buffer, range.pool->address, {&copy, 1}, to_texture);
    } else {
        VkBlockCopy blocks = block_copy(img, s, flags);
        const u32 pitch = blocks.width * blocks.bytes;
        const u64 stride = u64{pitch} * blocks.height;
        const VkOwnedBuffer temp = transfer_buffer(q, stride * blocks.slices);
        blocks.src = linear;
        blocks.dst = {temp.address, stride, pitch};
        copy.bufferOffset = 0;
        copy.bufferRowLength = blocks.width * img.info.block_width;
        copy.bufferImageHeight = blocks.height * img.info.block_height;
        if (to_texture) vk_copy_blocks(cb, blocks);
        vk_texture_buffer_copy(q, img, temp.buffer, temp.address, {&copy, 1}, to_texture);
        if (!to_texture) {
            std::swap(blocks.src, blocks.dst);
            vk_copy_blocks(cb, blocks);
        }
    }
    if (!to_texture) vk_pool_gpu_write(q, range, layout.required);
    else vk_texture_written(q, *tex);
    vk_count(to_texture ? kVcCopiesBufferTexture : kVcCopiesTextureBuffer);
    barrier_all(cb);
    if (to_texture && vk_dump_recording()) vk_dump_image(q, *tex, view, "copy-buffer-to-texture");
}

// The copies between colour textures whose formats differ, by the pair of NVN formats, for the report. The driver gives the 2D engine a format for each side (sdk 0x44e4a0 to 0x44e6e0 and
// 0x44ea30), so the console converts the colour. Here a blit does, and a pair a blit cannot convert (a float and an integer format) moves the bits as they are.
struct FormatPairCopies {
    std::mutex lock;
    std::map<std::pair<u32, u32>, std::array<u64, 2>> counts;  // converted, moved as they are
} g_format_pairs;

// A blit converts between the two formats selected by the NVN views.
bool blit_converts(VkFormat from_format, VkFormat to_format) {
    if (vk_format_is_integer(from_format) != vk_format_is_integer(to_format) || vk_format_is_signed_integer(from_format) != vk_format_is_signed_integer(to_format)) return false;
    VkFormatProperties source, target;
    vkGetPhysicalDeviceFormatProperties(vk().physical, from_format, &source);
    vkGetPhysicalDeviceFormatProperties(vk().physical, to_format, &target);
    return (source.optimalTilingFeatures & VK_FORMAT_FEATURE_BLIT_SRC_BIT) && (target.optimalTilingFeatures & VK_FORMAT_FEATURE_BLIT_DST_BIT);
}

void copy_texture_texture(Context& c, VkQueueData& q, const u32* at, std::string_view name) {
    const bool downsample = name != "CopyTextureToTexture";
    const bool views = name != "Downsample";
    NvnTexture* src = texture_at(at + 1);
    NvnTexture* dst = texture_at(at + (!downsample ? 14 : views ? 8 : 3));
    if (!src || !dst) vk_stop("CopyTextureToTexture", "a copy without a texture");
    // The flags, from the driver's own function (sdk 0x44e430): bit 0 (0x1) filters when the regions differ in size (stored as the blit's filter byte), 0x4 and 0x8
    // run the source region backwards in x and in y (the driver negates the width or the height: sdk 0x44e5dc), 0x10 the same in depth. A copy with any of those, or
    // with regions of different sizes, is a blit; otherwise it is a plain image copy, unless the two formats differ (FormatPairCopies).
    const u32 flags = downsample ? 1 : at[27];
    // ENGINE_2D selects a transfer engine. The SDK already uses the 2D
    // path here (0x44e874..0x44e8d8). It does not change the filtering.
    constexpr u32 kLinear = 0x1, kEngine2D = 0x2, kFlipX = 0x4, kFlipY = 0x8, kFlipZ = 0x10, kKnownFlags = kLinear | kEngine2D | kFlipX | kFlipY | kFlipZ;
    if (flags & ~kKnownFlags) vk_stop("CopyTextureToTexture", std::format("unknown copy flags 0x{:x}", flags));
    const VkViewInfo src_view = views ? decode_view(c, at + 4, at[3] != 0) : VkViewInfo{};
    const u32 dst_offset = downsample ? 10 : 16;
    const VkViewInfo dst_view = views ? decode_view(c, at + dst_offset + 1, at[dst_offset] != 0) : VkViewInfo{};
    Region src_region, dst_region;
    if (downsample) {
        // sdk 0x44ee48 takes the smaller width/height of the two views.
        // 0x44ee78..0x44eef8 sets a 2D linear filter with one step per
        // sample grid, centred at half the step minus half a sample.
        if (src_view.base_level >= std::min(src->levels, 32u) || dst_view.base_level >= std::min(dst->levels, 32u) || src->samples <= 1 || dst->samples > 1)
            vk_stop("Downsample", "expected a multisample source and a single-sample destination at valid levels");
        const u32 w = std::min(src->width >> src_view.base_level, dst->width >> dst_view.base_level);
        const u32 h = std::min(src->height >> src_view.base_level, dst->height >> dst_view.base_level);
        src_region = dst_region = {0, 0, 0, static_cast<s32>(std::max(1u, w)), static_cast<s32>(std::max(1u, h)), 1};
    } else {
        src_region = *reinterpret_cast<const Region*>(at + 8);
        dst_region = *reinterpret_cast<const Region*>(at + 21);
    }
    if (empty_region(*dst, dst_region)) return;  // (the driver looks at the destination's sizes only)
    end_rendering(q);
    VkCommandBuffer cb = vk_queue_cb(q);
    const VkImageRec& sp = vk_texture_image(*src);
    const VkImageRec& dp = vk_texture_image(*dst);
    // Internal resolution: the regions are the game's; in the images each is its size times the image's scale. When those match and nothing is mirrored the copy stays a plain image copy (a
    // scaled image to a scaled one: the depth copy, the lighting output); otherwise it is a blit (a scaled image into an unscaled one: the thumbnails, flipped, are filtered downscales).
    const Sub ss = subresource_for(sp, src_view, src_region), ds = subresource_for(dp, dst_view, dst_region);
    if (sp.info.astc || dp.info.astc) {
        VkBlockCopy blocks = block_copy(sp, ss, flags);
        const auto dest = block_copy(dp, ds, flags);
        if (!sp.info.astc || !dp.info.astc || blocks.width != dest.width || blocks.height != dest.height || blocks.slices != dest.slices)
            vk_stop("CopyTextureToTexture", "an encoded ASTC copy requires equal block counts on both sides");
        VkBufferRange from, to;
        blocks.src = encoded_surface(q, *src, sp, ss, from);
        blocks.dst = encoded_surface(q, *dst, dp, ds, to);
        copy_encoded(q, blocks, from, src->size, to, dst->size);
        vk_count(kVcCopiesTextureTexture);
        return;
    }
    Sub ssv = scaled_sub(ss, sp), dsv = scaled_sub(ds, dp);
    const bool same_size = ssv.extent.width == dsv.extent.width && ssv.extent.height == dsv.extent.height && ss.slices == ds.slices && sp.samples == dp.samples;
    const bool flip_z = (flags & kFlipZ) && ss.slices > 1;
    bool blit = (flags & (kFlipX | kFlipY)) != 0 || !same_size, converts = false;
    const auto colour = [](const VkImageRec& image) { return !image.info.compressed && !image.info.depth && !image.info.stencil; };
    // sdk 0x44e47c and 0x44e4a8 check the view's format override on
    // each side independently before looking up the hardware formats.
    const auto copy_format = [&](const NvnTexture& t, const VkViewInfo& view, const VkImageRec& image) {
        const u32 requested = view.format ? view.format : t.format;
        if (requested == image.nvn_format) return image.format;
        VkFormatInfo info;
        std::string why;
        if (!vk_format_info(requested, info, why)) vk_stop("copy view", why);
        if (info.format != image.format && (info.depth || info.stencil || image.info.depth || image.info.stencil ||
            info.compressed != image.info.compressed || info.block_width != image.info.block_width || info.block_height != image.info.block_height || info.bytes != image.info.bytes))
            vk_stop("copy view", "texture and view have incompatible block sizes or aspects");
        return info.format;
    };
    const VkFormat source_format = copy_format(*src, src_view, sp), dest_format = copy_format(*dst, dst_view, dp);
    if (!blit && colour(sp) && colour(dp)) {
        if (source_format != dest_format) {
            blit = converts = blit_converts(source_format, dest_format);
            std::lock_guard lock(g_format_pairs.lock);
            ++g_format_pairs.counts[{src_view.format ? src_view.format : src->format, dst_view.format ? dst_view.format : dst->format}][converts ? 0 : 1];
        }
    }
    // sdk 0x44e638..0x44e6b0 applies the sample grid factors *before* computing
    // the scale and filter. A plain same-size copy already preserves every sample.
    const bool grid = blit && (sp.samples != VK_SAMPLE_COUNT_1_BIT || dp.samples != VK_SAMPLE_COUNT_1_BIT);
    if (grid) {
        auto expand = [](Sub& sub, const VkImageRec& img) {
            sub.offset.x *= static_cast<s32>(img.samples_x);
            sub.offset.y *= static_cast<s32>(img.samples_y);
            sub.extent.width *= img.samples_x;
            sub.extent.height *= img.samples_y;
        };
        expand(ssv, sp);
        expand(dsv, dp);
    }
    if (!blit) {
        const bool same_class = sp.info.bytes == dp.info.bytes && sp.info.block_width == dp.info.block_width && sp.info.block_height == dp.info.block_height && sp.info.depth == dp.info.depth && sp.info.stencil == dp.info.stencil;
        if (!same_class) vk_stop("CopyTextureToTexture", std::format("a copy from NVN format {} to {}: the formats are not the same size class", src->format, dst->format));
    } else {
        if (sp.info.compressed || dp.info.compressed)
            vk_stop("CopyTextureToTexture", "a block-compressed texture cannot be filtered as individual pixels");
        if ((sp.info.depth || sp.info.stencil || dp.info.depth || dp.info.stencil) && (sp.format != dp.format || (flags & kLinear)))
            vk_stop("CopyTextureToTexture", "depth and stencil blits require matching formats and nearest filtering");
        VkFormatProperties from, to;
        vkGetPhysicalDeviceFormatProperties(vk().physical, source_format, &from);
        vkGetPhysicalDeviceFormatProperties(vk().physical, dest_format, &to);
        if (vk_format_is_integer(source_format) != vk_format_is_integer(dest_format) || vk_format_is_signed_integer(source_format) != vk_format_is_signed_integer(dest_format))
            vk_stop("CopyTextureToTexture", "the blit formats have different numeric types");
        if ((flags & kLinear) && !converts && !(from.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT))
            vk_stop("CopyTextureToTexture", "the source format does not support linear filtering");
        if (!(from.optimalTilingFeatures & VK_FORMAT_FEATURE_BLIT_SRC_BIT) || !(to.optimalTilingFeatures & VK_FORMAT_FEATURE_BLIT_DST_BIT))
            vk_stop("CopyTextureToTexture", std::format("the device cannot blit from NVN format {} to {}", src->format, dst->format));
    }
    if (vk_survey_on())
        vk_survey_copy(*src, *dst, std::format("source level {} layers {}+{} {},{},{} {}x{}x{}; dest level {} layers {}+{} {},{},{} {}x{}x{}; flags 0x{:x}{}", ss.layers.mipLevel, ss.layers.baseArrayLayer, ss.layers.layerCount, ss.offset.x,
                                              ss.offset.y, ss.offset.z, ss.extent.width, ss.extent.height, ss.extent.depth, ds.layers.mipLevel, ds.layers.baseArrayLayer, ds.layers.layerCount, ds.offset.x, ds.offset.y,
                                              ds.offset.z, ds.extent.width, ds.extent.height, ds.extent.depth, flags, blit ? " (a blit)" : ""));
    {  // what Vulkan can pair: arrays layer for layer, or (a plain copy) the slices of a 3D image with the layers of an array
        const bool source_3d = sp.type == VK_IMAGE_TYPE_3D, target_3d = dp.type == VK_IMAGE_TYPE_3D;
        const bool paired = source_3d == target_3d ? ss.layers.layerCount == ds.layers.layerCount
                            : blit                 ? ss.slices == 1 && ds.slices == 1 && ss.layers.baseArrayLayer == 0 && ds.layers.baseArrayLayer == 0
                                                   : ss.slices == ds.slices;
        if (!paired) vk_stop("CopyTextureToTexture", std::format("a {} of {} layers or slices of texture {} to {} of texture {}: they do not pair up", blit ? "blit" : "copy", ss.slices, src->id, ds.slices, dst->id));
    }
    vk_texture_prepare(c, q, *src, VkTexUse::Source, false);
    vk_texture_prepare(c, q, *dst, VkTexUse::Dest, ds.whole_level && dp.levels == 1);
    if (vk_framecap_recording()) vk_framecap_writes(q, *dst, ds.view(dst_view));
    VkImageRec& si = vk_texture_image(*src);
    VkImageRec& di = vk_texture_image(*dst);
    barrier_all(cb);
    VkImage from_image = grid ? vk_texture_expand_samples(q, si, true) : si.image;
    VkImage to_image = grid ? vk_texture_expand_samples(q, di, !ds.whole_level && &si != &di) : di.image;
    const VkImage destination = to_image;
    if (blit && dest_format != di.format) to_image = vk_texture_blit_scratch(q, di, dest_format, true);
    if (blit && (source_format != si.format || (grid && from_image == to_image))) {
        // A Vulkan blit takes images, not views. Preserve every source bit
        // and let the blit interpret it in the selected view format. Include
        // the full source mip since linear filtering can reach its neighbors.
        const VkImage snapshot = vk_texture_blit_scratch(q, si, source_format, false);
        const u32 level = ssv.layers.mipLevel;
        VkImageCopy copy{};
        copy.srcSubresource = copy.dstSubresource = ssv.layers;
        copy.extent = {std::max(1u, si.width >> level) * si.samples_x, std::max(1u, si.height >> level) * si.samples_y, std::max(1u, si.depth >> level)};
        vkCmdCopyImage(cb, from_image, VK_IMAGE_LAYOUT_GENERAL, snapshot, VK_IMAGE_LAYOUT_GENERAL, 1, &copy);
        barrier_all(cb);
        from_image = snapshot;
    } else if (from_image == to_image) {
        VkViewInfo snapshot = ss.view(src_view);
        if (si.type == VK_IMAGE_TYPE_3D) {
            snapshot.base_layer = static_cast<u32>(ss.offset.z);
            snapshot.layer_count = ss.extent.depth;
        }
        if (vk_feedback_copy(cb, *src, snapshot, false)) barrier_all(cb);
        from_image = si.feedback;
    }
    if (!blit) {
        VkImageCopy2 copy{VK_STRUCTURE_TYPE_IMAGE_COPY_2};
        copy.srcSubresource = ssv.layers;
        copy.srcOffset = ssv.offset;
        copy.dstSubresource = dsv.layers;
        copy.dstOffset = dsv.offset;
        // Between a 3D image and an array the slices of one are the layers of the other: each side keeps its own layer count and the extent's depth is the number of slices.
        copy.extent = {ssv.extent.width, ssv.extent.height, std::max(ssv.extent.depth, dsv.extent.depth)};
        VkCopyImageInfo2 info{VK_STRUCTURE_TYPE_COPY_IMAGE_INFO_2};
        info.srcImage = from_image;
        info.srcImageLayout = VK_IMAGE_LAYOUT_GENERAL;
        info.dstImage = to_image;
        info.dstImageLayout = VK_IMAGE_LAYOUT_GENERAL;
        info.regionCount = 1;
        info.pRegions = &copy;
        if (!flip_z) vkCmdCopyImage2(cb, &info);
        else {
            copy.extent.depth = copy.srcSubresource.layerCount = copy.dstSubresource.layerCount = 1;
            for (u32 i = 0; i < ss.slices; ++i) {
                const u32 j = ss.slices - 1 - i;
                if (si.type == VK_IMAGE_TYPE_3D) copy.srcOffset.z = ssv.offset.z + static_cast<s32>(j);
                else copy.srcSubresource.baseArrayLayer = ssv.layers.baseArrayLayer + j;
                if (di.type == VK_IMAGE_TYPE_3D) copy.dstOffset.z = dsv.offset.z + static_cast<s32>(i);
                else copy.dstSubresource.baseArrayLayer = dsv.layers.baseArrayLayer + i;
                vkCmdCopyImage2(cb, &info);
            }
        }
    } else {
        // The source region is walked from its far edge when flipped: the destination's corners are swapped on that axis.
        VkImageBlit2 region{VK_STRUCTURE_TYPE_IMAGE_BLIT_2};
        region.srcSubresource = ssv.layers;
        region.dstSubresource = dsv.layers;
        region.srcOffsets[0] = ssv.offset;
        region.srcOffsets[1] = {ssv.offset.x + static_cast<s32>(ssv.extent.width), ssv.offset.y + static_cast<s32>(ssv.extent.height), ssv.offset.z + static_cast<s32>(std::max(ssv.extent.depth, 1u))};
        region.dstOffsets[0] = dsv.offset;
        region.dstOffsets[1] = {dsv.offset.x + static_cast<s32>(dsv.extent.width), dsv.offset.y + static_cast<s32>(dsv.extent.height), dsv.offset.z + static_cast<s32>(std::max(dsv.extent.depth, 1u))};
        if (flags & kFlipX) std::swap(region.dstOffsets[0].x, region.dstOffsets[1].x);
        if (flags & kFlipY) std::swap(region.dstOffsets[0].y, region.dstOffsets[1].y);
        VkBlitImageInfo2 info{VK_STRUCTURE_TYPE_BLIT_IMAGE_INFO_2};
        info.srcImage = from_image;
        info.srcImageLayout = VK_IMAGE_LAYOUT_GENERAL;
        info.dstImage = to_image;
        info.dstImageLayout = VK_IMAGE_LAYOUT_GENERAL;
        info.regionCount = 1;
        info.pRegions = &region;
        // The game's flag asks for a filter between regions of different sizes; a blit that is a resampling between scales (either image scaled) is filtered whenever the format can be (colour only
        // gets here), because a nearest-neighbour downscale of a scaled image is not the 1x picture the game reads back.
        VkFormatProperties source_properties;
        vkGetPhysicalDeviceFormatProperties(vk().physical, source_format, &source_properties);
        const bool can_filter = colour(sp) && (source_properties.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT) != 0;
        info.filter = converts ? VK_FILTER_NEAREST : (flags & kLinear) || ((sp.scale.scaled() || dp.scale.scaled()) && can_filter) ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
        if (flip_z && ss.layers.layerCount > 1) {
            region.srcSubresource.layerCount = region.dstSubresource.layerCount = 1;
            for (u32 i = 0; i < ss.slices; ++i) {
                region.srcSubresource.baseArrayLayer = ssv.layers.baseArrayLayer + ss.slices - 1 - i;
                region.dstSubresource.baseArrayLayer = dsv.layers.baseArrayLayer + i;
                vkCmdBlitImage2(cb, &info);
            }
        } else {
            if (flip_z) std::swap(region.srcOffsets[0].z, region.srcOffsets[1].z);
            vkCmdBlitImage2(cb, &info);
        }
        if (to_image != destination) {
            // Only the destination rectangle was written by the blit.
            VkImageCopy copy{};
            copy.srcSubresource = copy.dstSubresource = dsv.layers;
            copy.srcOffset = copy.dstOffset = dsv.offset;
            copy.extent = dsv.extent;
            barrier_all(cb);
            vkCmdCopyImage(cb, to_image, VK_IMAGE_LAYOUT_GENERAL, destination, VK_IMAGE_LAYOUT_GENERAL, 1, &copy);
        }
        if (grid) vk_texture_commit_samples(q, di);
    }
    barrier_all(cb);
    vk_texture_written(q, *dst);
    vk_count(kVcCopiesTextureTexture);
    if (vk_dump_recording()) vk_dump_image(q, *dst, dst_view, "copy-texture-to-texture");
}

void set_render_targets(VkQueueData& q, const u32* at, Context& c) {
    RecordState& r = *q.record;
    end_rendering(q);
    ++r.target_epoch;
    r.colors.clear();
    const u32 count = at[1];
    u32 index = 2;
    for (u32 i = 0; i < count; ++i, index += 7) {
        Target t;
        t.texture = texture_at(at + index);
        t.view = decode_view(c, at + index + 3, at[index + 2] != 0);
        if (t.view.level_count == 0) t.view.level_count = 1;
        if (t.view.layer_count == 0) t.view.layer_count = 1;
        r.colors.push_back(t);
    }
    r.depth = Target{};
    r.depth.texture = texture_at(at + index);
    r.depth.view = decode_view(c, at + index + 3, at[index + 2] != 0);
    if (r.depth.view.level_count == 0) r.depth.view.level_count = 1;
    if (r.depth.view.layer_count == 0) r.depth.view.layer_count = 1;
}

// nvnCommandBufferResetCounter: only the samples-passed counter (type 1) is served, by the queries of the rendering scopes (the other counters stop at their reports). `run --counters
// zero` leaves the counter off: a report then says 0, as before the queries existed.
void reset_counter(VkQueueData& q, u32 type) {
    if (type != 1 || nvn_options().zero_counters) return;
    VkOcclusion& oc = *q.occlusion;
    end_rendering(q);  // every scope is then wholly before or wholly after the reset
    oc.on = true;
    const u64 at = oc.begun;
    VkOcclusion* counter = &oc;
    vk_queue_after_ordered(q, vk_queue_open_value(q), [counter, at] {
        counter->epoch_start = at;
        counter->sum = 0;
        counter->scaled_sum = 0;
    });
    vk_count(kVcOcclusionResets);
}

auto record_report_time(VkQueueData& q) {
    VkReportClock& clock = *q.reports;
    VkContext& v = vk();
    if (!v.timestamp_bits || !v.calibrated_timestamps) vk_stop("report", "GPU reports require queue timestamps and VK_KHR_calibrated_timestamps or VK_EXT_calibrated_timestamps");
    if (clock.issued - clock.retired.load(std::memory_order_acquire) >= kReportSlots) vk_stop("report", "too many GPU reports awaiting retirement");
    const VkCommandBuffer cb = vk_queue_cb(q);
    const u64 now = nvn_gpu_time_ns();
    if (!clock.issued || now - clock.guest_ns >= u64{time_scale_milli()} * 1'000'000) {
        VkCalibratedTimestampInfoKHR domain{VK_STRUCTURE_TYPE_CALIBRATED_TIMESTAMP_INFO_KHR};
        domain.timeDomain = VK_TIME_DOMAIN_DEVICE_KHR;
        u64 deviation;
        vk_check(v.calibrated_timestamps(v.device, 1, &domain, &clock.device_ticks, &deviation), "vkGetCalibratedTimestamps (reports)");
        clock.guest_ns = now + (nvn_gpu_time_ns() - now) / 2;
    }
    const u32 slot = static_cast<u32>(clock.issued++ % kReportSlots);
    vkCmdResetQueryPool(cb, clock.pool, slot, 1);
    vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, clock.pool, slot);
    return [&clock, slot, ticks = clock.device_ticks, ns = clock.guest_ns] {
        u64 time;
        vk_check(vkGetQueryPoolResults(vk().device, clock.pool, slot, 1, sizeof time, &time, sizeof time, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT), "vkGetQueryPoolResults (report)");
        clock.retired.fetch_add(1, std::memory_order_release);
        const u64 mask = ~u64{0} >> (64 - vk().timestamp_bits);
        const double elapsed = static_cast<double>((time - ticks) & mask) * vk().timestamp_period;
        // The GPU stamp follows the calibration. Rounding at a calibration boundary must not reverse queue order.
        clock.last_ns = std::max(clock.last_ns, ns + static_cast<u64>(elapsed * time_scale_milli() / 1000.0));
        return clock.last_ns;
    };
}

void report_later(VkQueueData& q, bool value_form, u32 first, u64 address) {
    const bool samples = !value_form && first == 1 && !nvn_options().zero_counters;
    if (!(first == 16 || value_form || samples || nvn_options().zero_counters)) vk_stop("report", "a counter that counts rendering has no value here");
    void* host = nvn_gpu_memory(address, 16);
    if (!host) vk_stop("report", "a report address that is not in any memory pool");
    end_rendering(q);
    if (samples) q.occlusion->on = true;  // a report before any reset counts from here: the scopes before it are not known
    const auto timestamp = record_report_time(q);
    // A samples-passed report stays in the open command buffer: the scopes before it are retired as a group of their own, and the report is written behind them when the
    // command buffer is done (NVN makes a report visible only after a flush; a submit always ends with one here). Ending the command buffer at each report cost a submit per
    // report, and a burst of reports went round the ring of command buffers and waited for the frame's work. Other reports (a value or a timestamp) still end it, so their
    // value is written as soon as the work before them is done.
    u64 value;
    if (samples) {
        occlusion_retire_recorded(q);
        value = vk_queue_open_value(q);
    } else {
        value = vk_queue_flush(q);
        vk_count(kVcSplits);
    }
    VkOcclusion* counter = q.occlusion;
    auto write = [host, value_form, first, samples, counter, timestamp] {
        u64 report[2] = {value_form ? u64{first} : 0, timestamp()};
        if (samples) {
            const u64 total = occlusion_total(*counter);
            report[0] = total;
            vk_count(kVcOcclusionReports);
            if (total) {
                vk_count(kVcOcclusionReportsNonzero);
                vk_count(kVcOcclusionSamples, total);
            }
        }
        std::memcpy(host, report, sizeof report);
        vk_count(kVcReports);
    };
    vk_queue_after_ordered(q, value, std::move(write));  // in timestamp order and after the retirement of the preceding scopes
}

}  // namespace

// ---- the queue --------------------------------------------------------------------------------------------------------------------------

void vk_bind_solid_shaders(VkCommandBuffer cb, VkFormat format, const void* color) {
    const auto& m = g_image_passes;
    const VkShaderEXT fragment = !vk_format_is_integer(format) ? m.clear_float : vk_format_is_signed_integer(format) ? m.clear_int : m.clear_uint;
    const VkShaderStageFlagBits stages[] = {VK_SHADER_STAGE_VERTEX_BIT, VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT, VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT, VK_SHADER_STAGE_GEOMETRY_BIT, VK_SHADER_STAGE_FRAGMENT_BIT};
    const VkShaderEXT shaders[] = {m.clear_vertex, VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE, color ? fragment : VK_NULL_HANDLE};
    vkCmdBindShadersEXT(cb, 5, stages, shaders);
    if (color) {
        vkCmdPushConstants(cb, m.clear_layout, VK_SHADER_STAGE_FRAGMENT_BIT, 0, 16, color);
        vk_draw_foreign_push();
    }
}

void vk_image_passes_init() {
    VkContext& v = vk();
    ImagePasses& m = g_image_passes;
    if (m.extend) return;
    const VkPushConstantRange range{VK_SHADER_STAGE_FRAGMENT_BIT, 0, 16};
    VkPipelineLayoutCreateInfo clear_layout{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    clear_layout.pushConstantRangeCount = 1;
    clear_layout.pPushConstantRanges = &range;
    vk_check(vkCreatePipelineLayout(v.device, &clear_layout, nullptr, &m.clear_layout), "vkCreatePipelineLayout (masked clear)");
    auto clear_shader = [&](std::span<const u32> code, VkShaderStageFlagBits stage, VkShaderEXT& shader) {
        VkShaderCreateInfoEXT info{VK_STRUCTURE_TYPE_SHADER_CREATE_INFO_EXT};
        info.stage = stage;
        info.nextStage = stage == VK_SHADER_STAGE_VERTEX_BIT ? VK_SHADER_STAGE_FRAGMENT_BIT : 0;
        info.codeType = VK_SHADER_CODE_TYPE_SPIRV_EXT;
        info.codeSize = code.size_bytes();
        info.pCode = code.data();
        info.pName = "main";
        info.pushConstantRangeCount = 1;
        info.pPushConstantRanges = &range;
        vk_check(vkCreateShadersEXT(v.device, 1, &info, nullptr, &shader), "vkCreateShadersEXT (masked clear)");
    };
    clear_shader(kClearVertex, VK_SHADER_STAGE_VERTEX_BIT, m.clear_vertex);
    clear_shader(kClearFloat, VK_SHADER_STAGE_FRAGMENT_BIT, m.clear_float);
    clear_shader(kClearInt, VK_SHADER_STAGE_FRAGMENT_BIT, m.clear_int);
    clear_shader(kClearUint, VK_SHADER_STAGE_FRAGMENT_BIT, m.clear_uint);
    VkDescriptorSetLayoutBinding binding{0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo set_info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    set_info.bindingCount = 1;
    set_info.pBindings = &binding;
    vk_check(vkCreateDescriptorSetLayout(v.device, &set_info, nullptr, &m.set_layout), "vkCreateDescriptorSetLayout (image passes)");
    VkPipelineLayoutCreateInfo layout_info{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    layout_info.setLayoutCount = 1;
    layout_info.pSetLayouts = &m.set_layout;
    vk_check(vkCreatePipelineLayout(v.device, &layout_info, nullptr, &m.layout), "vkCreatePipelineLayout (image passes)");
    const auto make_pipeline = [&](std::span<const u32> code, VkPipeline& pipeline) {
        VkShaderModuleCreateInfo module_info{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        module_info.codeSize = code.size_bytes();
        module_info.pCode = code.data();
        VkShaderModule module;
        vk_check(vkCreateShaderModule(v.device, &module_info, nullptr, &module), "vkCreateShaderModule (image passes)");
        VkComputePipelineCreateInfo info{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        info.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, module, "main", nullptr};
        info.layout = m.layout;
        vk_check(vkCreateComputePipelines(v.device, VK_NULL_HANDLE, 1, &info, nullptr, &pipeline), "vkCreateComputePipelines (image passes)");
        vkDestroyShaderModule(v.device, module, nullptr);
    };
    make_pipeline(kExtendSidesSpirv, m.extend);
    VkDescriptorPoolSize size{VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, kMaxVkQueues * kCommandRing};
    VkDescriptorPoolCreateInfo pool_info{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pool_info.maxSets = size.descriptorCount;
    pool_info.poolSizeCount = 1;
    pool_info.pPoolSizes = &size;
    vk_check(vkCreateDescriptorPool(v.device, &pool_info, nullptr, &m.pool), "vkCreateDescriptorPool (image passes)");
    VkDescriptorSetAllocateInfo allocate{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    allocate.descriptorPool = m.pool;
    allocate.descriptorSetCount = 1;
    allocate.pSetLayouts = &m.set_layout;
    for (auto& queue : m.sides)
        for (auto& slot : queue) vk_check(vkAllocateDescriptorSets(v.device, &allocate, &slot.set), "vkAllocateDescriptorSets (side fill)");
}

// Extend the composited plate before any overlaid artwork, prompts or fades.
// The UI camera maps the central 1920 of its 2560 units to the source picture.
void vk_extend_sides(VkQueueData& q) {
    const RecordState& r = *q.record;
    const auto [width, height] = r.area.extent;
    if (r.colors.empty() || !r.colors[0].texture || width * 9 <= height * 16) return;
    const u32 side = (width + 4) / 8;
    if (!side) return;
    end_rendering(q);
    ImagePasses& m = g_image_passes;
    const Target& target = r.colors[0];
    const VkImageView view = storage_view(target);
    // Each slot is retired before reuse. Keep a bound descriptor intact if
    // another output needs the pass before this command buffer is submitted.
    const auto& bound = m.sides[q.index][q.open_slot];
    if (bound.value == q.open_value && bound.view != view) {
        vk_queue_flush(q);
        vk_count(kVcSplits);
    }
    vk_queue_cb(q);
    gpu_use_note(vk_texture_image(*target.texture).use, q, q.open_value);
    gpu_use_note(vk_pool_data(*target.texture->pool).use, q, q.open_value);
    auto& slot = m.sides[q.index][q.open_slot];
    if (slot.value != q.open_value) {
        write_storage_view(slot.set, view);
        slot.value = q.open_value;
        slot.view = view;
    }
    vkCmdBindPipeline(q.cb, VK_PIPELINE_BIND_POINT_COMPUTE, m.extend);
    vkCmdBindDescriptorSets(q.cb, VK_PIPELINE_BIND_POINT_COMPUTE, m.layout, 0, 1, &slot.set, 0, nullptr);
    vkCmdDispatch(q.cb, (side + 7) / 8, (height + 7) / 8, 2);
    barrier_all(q.cb);
    vk_texture_written(q, *target.texture);
}

void vk_end_rendering(VkQueueData& q) { end_rendering(q); }
void vk_begin_rendering(Context& c, VkQueueData& q, u32 feedback) { begin_rendering(c, q, feedback); }
void vk_barrier_all(VkCommandBuffer cb) { barrier_all(cb); }

void vk_barrier_readback(VkCommandBuffer cb) {
    VkMemoryBarrier2 host{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    host.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    host.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
    // Readback also reads the source. Order subsequent GPU writes after that transfer.
    host.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT | VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    host.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT;
    VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dep.memoryBarrierCount = 1;
    dep.pMemoryBarriers = &host;
    vkCmdPipelineBarrier2(cb, &dep);
}

void gpu_use_note(GpuUse& use, const VkQueueData& queue, u64 value) {
    if (vk_lifetime_on()) vk_lifetime_use_noted(use, queue.index, value);  // run --lifetime-check: a use of an object whose destruction is scheduled stops the run by name
    u64 seen = use.value[queue.index].load(std::memory_order_relaxed);
    while (value > seen && !use.value[queue.index].compare_exchange_weak(seen, value, std::memory_order_relaxed)) {}
}

void vk_defer_destroy(GpuUse& use, std::function<void()> destroy, const char* what, u64 id, const VkImageRec* image) {
    if (vk_lifetime_on()) destroy = vk_lifetime_wrap_destroy(use, what, id, image, std::move(destroy));  // run --lifetime-check: recorded dead now, destroyed late
    struct Shared {
        std::atomic<int> remaining{0};
        std::function<void()> fn;
    };
    auto shared = std::make_shared<Shared>();
    shared->fn = std::move(destroy);
    std::vector<std::pair<VkQueueData*, u64>> waits;
    {
        std::lock_guard lock(g_registry_lock);
        for (u32 i = 0; i < g_queue_count; ++i) {
            VkQueueData* q = g_queues[i];
            const u64 value = use.value[i].load(std::memory_order_relaxed);
            if (q && value != 0 && timeline_value(*q) < value) waits.emplace_back(q, value);
        }
    }
    if (waits.empty()) {
        shared->fn();
        return;
    }
    shared->remaining = static_cast<int>(waits.size());
    for (const auto& [q, value] : waits) vk_queue_after(*q, value, [shared] {
        if (--shared->remaining == 0) shared->fn();
    });
}

VkQueueData* vk_queue_registry(u32 index) {
    std::lock_guard lock(g_registry_lock);
    return index < g_queue_count ? g_queues[index] : nullptr;
}
u32 vk_queue_count() {
    std::lock_guard lock(g_registry_lock);
    return g_queue_count;
}

// NVN bindings persist across draws. Closing a mapping invalidates even a slot no shader currently reads.
// This changes future bindings only. Submitted descriptors keep referring to the original buffer.
u32 vk_unbind_pool(const NvnPool& pool) {
    u32 cleared = 0;
    auto invalidate = [&](BufferRange& range) {
        if (!range.bound || range.address - pool.gpu_base >= pool.size) return false;
        range = {.expired = true};
        ++cleared;
        return true;
    };
    std::lock_guard lock(g_registry_lock);
    for (u32 i = 0; i < g_queue_count; ++i) {
        if (!g_queues[i]) continue;
        DrawState& draw = g_queues[i]->record->draw;
        for (auto& range : draw.vertex_buffer) invalidate(range);
        for (auto& stage : draw.stage) {
            for (auto& range : stage.storage) invalidate(range);
            for (u32 slot = 0; slot < std::size(stage.uniform); ++slot) {
                if (!invalidate(stage.uniform[slot])) continue;
                if (slot == 7) stage.shape = {};
                if (slot == 9 || slot == 10) stage.batch[slot - 9] = {};
            }
        }
    }
    return cleared;
}

void vk_queue_create(NvnQueue& nq) {
    VkContext& v = vk();
    std::lock_guard lock(g_registry_lock);
    u32 index = 0;
    while (index < kMaxVkQueues && g_queues[index]) ++index;
    if (index == kMaxVkQueues) vk_stop("queue", std::format("more than {} NVN queues", kMaxVkQueues));
    if (!g_slots[index]) g_slots[index] = new VkQueueData();
    VkQueueData* q = g_slots[index];
    q->stop.store(false);
    q->index = index;
    q->nvn = &nq;
    VkSemaphoreTypeCreateInfo type{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
    type.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
    type.initialValue = 0;
    VkSemaphoreCreateInfo info{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    info.pNext = &type;
    if (!q->timeline) vk_check(vkCreateSemaphore(v.device, &info, nullptr, &q->timeline), "vkCreateSemaphore (timeline)");
    VkCommandPoolCreateInfo pool_info{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pool_info.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pool_info.queueFamilyIndex = v.queue_family;
    vk_check(vkCreateCommandPool(v.device, &pool_info, nullptr, &q->pool), "vkCreateCommandPool");
    VkCommandBuffer cbs[kCommandRing];
    VkCommandBufferAllocateInfo allocate{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    allocate.commandPool = q->pool;
    allocate.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    allocate.commandBufferCount = kCommandRing;
    vk_check(vkAllocateCommandBuffers(v.device, &allocate, cbs), "vkAllocateCommandBuffers");
    for (u32 i = 0; i < kCommandRing; ++i) q->ring[i].cb = cbs[i];
    q->record = new RecordState();
    vk_draw_queue_create(*q);
    q->occlusion = new VkOcclusion();
    VkQueryPoolCreateInfo queries{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    queries.queryType = VK_QUERY_TYPE_OCCLUSION;
    queries.queryCount = kOcclusionSlots;
    vk_check(vkCreateQueryPool(v.device, &queries, nullptr, &q->occlusion->pool), "vkCreateQueryPool (occlusion)");
    q->reports = new VkReportClock();
    queries.queryType = VK_QUERY_TYPE_TIMESTAMP;
    queries.queryCount = kReportSlots;
    vk_check(vkCreateQueryPool(v.device, &queries, nullptr, &q->reports->pool), "vkCreateQueryPool (reports)");
    g_queues[index] = q;
    g_queue_count = std::max(g_queue_count, index + 1);
    nq.vk = q;
    q->completion = std::thread(completion_loop, q);
}

void vk_queue_destroy(NvnQueue& nq) {
    VkQueueData* q = nq.vk;
    if (!q) return;
    vk_queue_flush(*q);
    vk_texture_release_queue(*q);
    vk_queue_flush(*q);
    vk_queue_finish(*q, 5'000'000'000ull);
    vk_texture_destroy_scratch(*q);
    q->stop.store(true);
    q->action_cv.notify_all();
    if (q->completion.joinable()) q->completion.join();
    std::lock_guard lock(g_registry_lock);
    VkContext& v = vk();
    vk_draw_queue_destroy(*q);
    vkDestroyCommandPool(v.device, q->pool, nullptr);
    vkDestroyQueryPool(v.device, q->occlusion->pool, nullptr);
    delete q->occlusion;
    vkDestroyQueryPool(v.device, q->reports->pool, nullptr);
    delete q->reports;
    q->reports = nullptr;
    delete q->record;
    q->nvn = nullptr;
    q->record = nullptr;
    q->occlusion = nullptr;
    g_queues[q->index] = nullptr;
    nq.vk = nullptr;
}

u64 vk_queue_completed(VkQueueData& queue) { return timeline_value(queue); }

void vk_queue_after_ordered(VkQueueData& q, u64 value, std::function<void()> fn) {
    std::lock_guard lock(q.action_lock);
    q.actions.emplace(value, std::move(fn));
    q.action_cv.notify_one();
}

void vk_queue_after(VkQueueData& q, u64 value, std::function<void()> fn) {
    {
        std::lock_guard lock(q.action_lock);
        // At once only when nothing it must follow is outstanding. The GPU can have reached the value while the completion thread has yet to run (or is running) what was registered before
        // this: a fence's signal that ran here then told the guest that a report recorded ahead of the fence was in memory before it was.
        const bool earlier = q.running != 0 || (!q.actions.empty() && q.actions.begin()->first <= value);
        if (earlier || value > timeline_value(q)) {
            q.actions.emplace(value, std::move(fn));
            q.action_cv.notify_one();
            return;
        }
        ++q.running;
    }
    // A concurrent finish must also drain a callback running on its registering thread.
    struct Completion {
        VkQueueData& queue;
        ~Completion() {
            {
                std::lock_guard lock(queue.action_lock);
                --queue.running;
            }
            queue.done_cv.notify_all();
        }
    } completion{q};
    fn();
}

VkCommandBuffer vk_queue_cb(VkQueueData& q) {
    if (q.cb) return q.cb;
    VkQueueData::Slot& slot = q.ring[q.ring_next];
    q.open_slot = q.ring_next;
    q.ring_next = (q.ring_next + 1) % kCommandRing;
    if (slot.value && timeline_value(q) < slot.value) {  // the ring has gone round: the GPU has not finished the command buffer this one replaces (counted: a split makes several a pass)
        PerfScope zone(PerfZone::VkRingWait);
        const auto started = std::chrono::steady_clock::now();
        wait_timeline(q, slot.value, ~u64{0});
        vk_count(kVcCommandRingWaits);
        vk_count(kVcCommandRingWaitUs, static_cast<u64>(std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - started).count()));
    }
    q.open_draws = 0;
    vk_check(vkResetCommandBuffer(slot.cb, 0), "vkResetCommandBuffer");
    vk_draw_slot_reset(q, q.open_slot);  // what the command buffer's last use held (descriptor sets, the driver banks' memory) is free
    vk_draw_state_invalidate(q);         // and a new command buffer holds no dynamic state, shader object or vertex buffer yet (vk_draw.cpp skips a call that repeats what it holds)
    VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vk_check(vkBeginCommandBuffer(slot.cb, &begin), "vkBeginCommandBuffer");
    q.open_value = ++q.last_value;
    q.cb = slot.cb;
    vk_gpu_frame_begin(q);  // run --gpu-frame-timing: the first timestamp (one relaxed load when off)
    return q.cb;
}

u64 vk_queue_open_value(VkQueueData& q) {
    vk_queue_cb(q);
    return q.open_value;
}

u64 vk_queue_flush(VkQueueData& q) {
    if (!q.cb) return q.submitted.load();
    end_rendering(q);
    PerfScope zone(PerfZone::VkQueueSubmit);
    occlusion_retire_recorded(q);  // the results of this command buffer's scopes are read when it is done
    if (vk_framecap_recording()) vk_framecap_submitting(q);
    vk_gpu_frame_end(q);           // run --gpu-frame-timing: the second timestamp
    vk_check(vkEndCommandBuffer(q.cb), "vkEndCommandBuffer");
    VkSemaphoreSubmitInfo signal{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
    signal.semaphore = q.timeline;
    signal.value = q.open_value;
    signal.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    VkCommandBufferSubmitInfo cb_info{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO};
    cb_info.commandBuffer = q.cb;
    VkSubmitInfo2 submit{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
    submit.waitSemaphoreInfoCount = static_cast<u32>(q.waits.size());
    submit.pWaitSemaphoreInfos = q.waits.data();
    submit.commandBufferInfoCount = 1;
    submit.pCommandBufferInfos = &cb_info;
    submit.signalSemaphoreInfoCount = 1;
    submit.pSignalSemaphoreInfos = &signal;
    {
        std::lock_guard lock(vk().queue_lock);
        vk_check(vkQueueSubmit2(vk().queue, 1, &submit, VK_NULL_HANDLE), "vkQueueSubmit2");
    }
    const u64 value = q.open_value;
    q.ring[q.open_slot].value = value;
    q.submitted.store(value);
    q.cb = VK_NULL_HANDLE;
    q.open_value = 0;
    q.waits.clear();
    if (vk_diag_gpu_sync_on()) gpu_sync_wait(q, value);  // run --gpu-sync: the work just submitted must be done within the limit, or the run stops naming it
    return value;
}

void vk_queue_wait(VkQueueData& q, u64 value) { wait_timeline(q, value, ~u64{0}); }

void vk_queue_finish(VkQueueData& q, u64 timeout_ns) {
    const auto start = std::chrono::steady_clock::now();
    const u64 target = q.submitted.load();
    if (target && !wait_timeline(q, target, timeout_ns)) vk_stop("queue finish", std::format("queue {} timed out waiting for timeline value {}", q.index, target));
    std::unique_lock lock(q.action_lock);
    const auto finished = [&] { return q.running == 0 && (q.actions.empty() || q.actions.begin()->first > target); };
    if (timeout_ns == ~u64{0}) q.done_cv.wait(lock, finished);
    else if (!q.done_cv.wait_until(lock, start + std::chrono::nanoseconds(timeout_ns), finished)) {
        lock.unlock();
        vk_stop("queue finish", std::format("queue {} timed out completing callbacks for value {}", q.index, target));
    }
}

void vk_finish_for_resize() {
    for (u32 i = 0; i < vk_queue_count(); ++i)
        if (auto* q = vk_queue_registry(i)) vk_queue_flush(*q);
    for (u32 i = 0; i < vk_queue_count(); ++i) {
        if (auto* q = vk_queue_registry(i)) {
            vk_queue_finish(*q, 5'000'000'000ull);
            VkOcclusion& oc = *q->occlusion;
            oc.sum = occlusion_total(oc);
            oc.scaled_sum = 0;
        }
    }
}

u64 g_vk_view_checks = 0;

namespace {
u32 g_gpu_split_first = 0, g_gpu_split_next = 0;  // the draws a command buffer holds before the GPU split hands it over (the first of a submit, then each): vk_gpu_split_configure
}  // namespace

void vk_gpu_split_configure(u32 first, u32 next) {
    g_gpu_split_first = next ? (first ? first : next) : 0;
    g_gpu_split_next = next;
}

// ---- called by the front end ----------------------------------------------------------------------------------------------------------------

void vk_submit_begin(Context&, NvnQueue& nq) {
    VkQueueData& q = *nq.vk;
    RecordState& r = *q.record;
    ++r.target_epoch;
    r.colors.clear();
    r.depth = Target{};
    r.rendering = false;
    r.query_open = false;
    q.submit_splits = 0;
    vk_framecap_first_submit(q);
    vk_diag_guard_check("submit");
    vk_queue_cb(q);
}

void vk_submit_end(Context&, NvnQueue& nq) {
    VkQueueData& q = *nq.vk;
    vk_count(kVcStateCommands, g_state_commands_pending);
    g_state_commands_pending = 0;
    vk_queue_flush(q);
    vk_count(kVcSubmits);
}

void vk_command(Context& c, NvnQueue& nq, u32 opcode, std::string_view name, const u32* at, u32 words) {
    VkQueueData& q = *nq.vk;
    const Cmd kind = kind_of(opcode);
    if (kind == Cmd::State && !vk_dump_recording()) {  // the commonest command (14 a draw) does nothing of what the rest of this function checks for the commands that do GPU work
        ++g_state_commands_pending;
        vk_state_command(c, q, opcode, name, at, words);
        return;
    }
    // run --gpu-sync before-dispatch (and command): the work recorded so far is finished before a dispatch is recorded
    if (kind == Cmd::Dispatch && vk_diag_gpu_sync_before_dispatch() && q.cb) vk_queue_flush(q);
    // One submit of the game's can hold more draws than one command buffer has descriptor sets and bank memory for (a submit of more than 1,024 draws in the prologue stopped the
    // run): the open command buffer goes first and the draw starts a new one. A draw records all its state into the buffer it is in (shaders, sets, push constants, dynamic
    // state; the global set is bound again in a new buffer), and an occlusion query ends with its rendering scope, so nothing spans the split.
    if ((kind == Cmd::Draw || kind == Cmd::Dispatch) && vk_draw_slot_full(q)) {
        vk_queue_flush(q);
        ++q.submit_splits;
        vk_count(kVcSplitsForDescriptors);
    } else if (kind == Cmd::Draw || kind == Cmd::Dispatch) {
        // The GPU split: no rendering scope is open (the last command that ended one was a SetRenderTargets, a clear, a copy or a barrier) and the open command buffer holds enough work: it goes to the GPU
        // now, and the draw starts a new one (the same path as the descriptor split above: a draw records all its state into the buffer it is in, a scope's occlusion query ends with it).
        if (g_gpu_split_next && q.cb && !q.record->rendering && q.open_draws >= (q.submit_splits ? g_gpu_split_next : g_gpu_split_first) && frame_rate_on()) {
            vk_queue_flush(q);
            ++q.submit_splits;
            vk_count(kVcSplitsForGpu);
        }
    }
    // The captures (vk_framecap.h, vk_gpu_timing.h, diagnostics/perf.h): commands that do GPU work are timed, and in a captured frame followed by the GPU diff of what they wrote.
    const bool work = kind >= Cmd::ClearColor && kind <= Cmd::Dispatch;
    std::optional<PerfScope> zone;
    if (work && g_perf_zones_on.load(std::memory_order_relaxed)) zone.emplace(kind == Cmd::Draw ? PerfZone::VkDraw : kind == Cmd::Dispatch ? PerfZone::VkDispatch : PerfZone::VkTransfer);
    const bool captured = work && vk_framecap_recording();
    if (captured) {
        FcCommand fc = FcCommand::Update;
        const char* label = "update";
        switch (kind) {
            case Cmd::Draw: fc = FcCommand::Draw; label = name.contains("Indirect") ? "draw indirect" : name == "DrawArrays" ? "draw" : name == "DrawArraysInstanced" ? "draw instanced" : name == "DrawElementsInstanced" ? "draw indexed instanced" : "draw indexed"; break;
            case Cmd::Dispatch: fc = FcCommand::Dispatch; label = name == "DispatchComputeIndirect" ? "dispatch indirect" : "dispatch"; break;
            case Cmd::ClearColor: case Cmd::ClearColori: case Cmd::ClearColorui: fc = FcCommand::ClearColor; label = "clear color target"; break;
            case Cmd::ClearDepthStencil: fc = FcCommand::ClearDepthStencil; label = "clear depth/stencil target"; break;
            case Cmd::ClearTexture: case Cmd::ClearTexturei: case Cmd::ClearTextureui: fc = FcCommand::ClearTexture; label = "clear texture"; break;
            case Cmd::CopyBT: fc = FcCommand::CopyToTexture; label = "copy buffer to texture"; break;
            case Cmd::CopyTT: fc = FcCommand::CopyToTexture; label = "copy texture to texture"; break;
            case Cmd::CopyTB: fc = FcCommand::CopyOther; label = "copy texture to buffer"; break;
            case Cmd::CopyBB: fc = FcCommand::CopyOther; label = "copy buffer to buffer"; break;
            case Cmd::ClearBuffer: label = "fill buffer"; break;
            default: label = "update uniform buffer"; break;
        }
        const u32 mask = fc == FcCommand::ClearColor ? at[6] & 15 : fc == FcCommand::ClearDepthStencil ? clear_depth_stencil_mask(at) : 0;
        vk_framecap_command_begin(q, fc, label, fc == FcCommand::ClearColor ? at[1] : 0, mask);
    }
    const u32 timing = work && !captured ? vk_gpu_timing_begin(q) : ~0u;
    switch (kind) {
        case Cmd::Unknown: vk_stop("command", std::format("nvnCommandBuffer{} has no Vulkan translation (and is not state a draw would use)", name));
        case Cmd::State:
            ++g_state_commands_pending;
            vk_state_command(c, q, opcode, name, at, words);
            break;
        case Cmd::Call: break;
        case Cmd::Discard: break;  // the contents are undefined after a discard: leaving them is one of the allowed results
        case Cmd::SetRenderTargets:
            set_render_targets(q, at, c);
            vk_draw_render_targets_set(q);
            if (vk_framecap_recording()) vk_framecap_targets_set(q);
            break;
        case Cmd::Draw:
            vk_draw_command(c, q, opcode, name, at, words);
            ++q.open_draws;
            break;
        case Cmd::Dispatch:
            vk_dispatch_command(c, q, at, name == "DispatchComputeIndirect");
            ++q.open_draws;
            break;
        case Cmd::Barrier:
            // Ending a rendering scope records the same barrier (end_rendering): a second one right behind it orders nothing more.
            if (q.record->rendering) end_rendering(q);
            else barrier_all(vk_queue_cb(q));
            break;
        case Cmd::ClearColor:
        case Cmd::ClearColori:
        case Cmd::ClearColorui: clear_attachment(c, q, at, kind); break;
        case Cmd::ClearDepthStencil: clear_depth_stencil(c, q, at); break;
        case Cmd::ClearTexture:
        case Cmd::ClearTexturei:
        case Cmd::ClearTextureui: clear_texture(c, q, at, kind); break;
        case Cmd::ClearBuffer: {
            const u64 address = u64_at(at + 1), size = u64_at(at + 3);
            if (size == 0) break;  // no command, as in the driver (sdk 0x4715e0)
            if (size % 4 != 0) vk_stop("ClearBuffer", "a size that is not a multiple of 4");
            end_rendering(q);
            const VkBufferRange range = vk_resolve(address, size, "ClearBuffer");
            vk_texture_sync_buffer(q, range, size);
            VkCommandBuffer cb = vk_queue_cb(q);
            note_range(q, range);
            barrier_all(cb);
            vkCmdFillBuffer(cb, range.buffer, range.offset, size, at[5]);
            vk_pool_gpu_write(q, range, size);
            barrier_all(cb);
            vk_count(kVcFills);
            break;
        }
        case Cmd::CopyBB: {
            const u64 src = u64_at(at + 1), dst = u64_at(at + 3), size = u64_at(at + 5);
            if (size == 0) break;
            end_rendering(q);
            const VkBufferRange from = vk_resolve(src, size, "CopyBufferToBuffer"), to = vk_resolve(dst, size, "CopyBufferToBuffer");
            if (capture_full()) capture_reference(src, size);
            vk_texture_sync_buffer(q, from, size);
            vk_texture_sync_buffer(q, to, size);
            VkCommandBuffer cb = vk_queue_cb(q);
            note_range(q, from);
            note_range(q, to);
            VkBufferCopy2 region{VK_STRUCTURE_TYPE_BUFFER_COPY_2};
            region.srcOffset = from.offset;
            region.dstOffset = to.offset;
            region.size = size;
            VkCopyBufferInfo2 info{VK_STRUCTURE_TYPE_COPY_BUFFER_INFO_2};
            info.srcBuffer = from.buffer;
            info.dstBuffer = to.buffer;
            info.regionCount = 1;
            info.pRegions = &region;
            barrier_all(cb);
            vkCmdCopyBuffer2(cb, &info);
            vk_pool_gpu_write(q, to, size);
            barrier_all(cb);
            vk_count(kVcCopiesBufferBuffer);
            break;
        }
        case Cmd::CopyBT: copy_buffer_texture(c, q, at, true); break;
        case Cmd::CopyTB: copy_buffer_texture(c, q, at, false); break;
        case Cmd::CopyTT: copy_texture_texture(c, q, at, name); break;
        case Cmd::Update: {  // address, buffer size, offset, size, then the data
            const u64 address = u64_at(at + 1), offset = u64_at(at + 5), size = u64_at(at + 7);
            if (size == 0) break;
            if (size % 4 != 0 || offset % 4 != 0) vk_stop("UpdateUniformBuffer", "an offset or size that is not a multiple of 4");
            end_rendering(q);
            const VkBufferRange range = vk_resolve(address + offset, size, "UpdateUniformBuffer");
            vk_texture_sync_buffer(q, range, size);
            VkCommandBuffer cb = vk_queue_cb(q);
            note_range(q, range);
            barrier_all(cb);
            for (u64 done = 0; done < size; done += 65536) {
                const u64 n = std::min<u64>(65536, size - done);
                vkCmdUpdateBuffer(cb, range.buffer, range.offset + done, n, reinterpret_cast<const u8*>(at + 9) + done);
            }
            vk_pool_gpu_write(q, range, size);
            barrier_all(cb);
            vk_count(kVcUniformUpdates);
            break;
        }
        case Cmd::Fence: {
            NvnSync* sync = nvn_object_at<NvnSync>(u64_at(at + 1));
            end_rendering(q);
            const u64 value = vk_queue_flush(q);
            vk_count(kVcSplits);
            vk_sync_arm(*sync, &q, value);
            break;
        }
        case Cmd::Wait: {
            NvnSync* sync = nvn_object_at<NvnSync>(u64_at(at + 1));
            vk_queue_wait_sync(c, nq, *sync);
            break;
        }
        case Cmd::ReportValue: report_later(q, true, at[1], u64_at(at + 2)); break;
        case Cmd::ReportCounter: report_later(q, false, at[1], u64_at(at + 2)); break;
        case Cmd::ResetCounter: reset_counter(q, at[1]); break;
    }
    if (timing != ~0u) {
        const DrawState& d = q.record->draw;
        const char* label = kind == Cmd::Draw ? "draw" : kind == Cmd::Dispatch ? "dispatch" : kind <= Cmd::ClearTextureui ? "clear" : kind == Cmd::ClearBuffer || kind == Cmd::Update ? "update" : "copy";
        vk_gpu_timing_end(q, timing, label, kind == Cmd::Draw ? d.program[0] : kind == Cmd::Dispatch ? d.program[5] : nullptr, kind == Cmd::Draw ? d.program[1] : nullptr);
    }
    if (captured) vk_framecap_command_end(q);
    // A clear, copy, fill or update is noted (and checkpointed) as a command: the driver may run it as a kernel of its own, and a fault in one is then told from a fault in the draw
    // that follows it in the same command buffer (D1: the faulting code of the scene-change resets is the same at every run, in every mode of the layer).
    if (kind >= Cmd::ClearColor && kind <= Cmd::Update && q.cb) {
        VkDiagCommand note;
        note.queue = q.index;
        u64 size = 0;
        switch (kind) {
            case Cmd::ClearColor: case Cmd::ClearColori: case Cmd::ClearColorui: note.kind = "clear color attachment"; break;
            case Cmd::ClearDepthStencil: note.kind = "clear depth stencil attachment"; break;
            case Cmd::ClearTexture: case Cmd::ClearTexturei: case Cmd::ClearTextureui: note.kind = "clear texture"; break;
            case Cmd::ClearBuffer: note.kind = "fill buffer"; size = u64_at(at + 3); break;
            case Cmd::CopyBB: note.kind = "copy buffer to buffer"; size = u64_at(at + 5); break;
            case Cmd::CopyBT: note.kind = "copy buffer to texture"; break;
            case Cmd::CopyTB: note.kind = "copy texture to buffer"; break;
            case Cmd::CopyTT: note.kind = "copy texture to texture"; break;
            default: note.kind = "update uniform buffer"; size = u64_at(at + 7); break;
        }
        note.a = static_cast<u32>(size);
        note.b = static_cast<u32>(size >> 32);
        vk_diag_mark(q.cb, note);
    }
    // run --gpu-sync command: each draw and dispatch is its own submit, waited for with the short limit (vk_queue_flush does the waiting); after-dispatch: only the dispatches
    if (((kind == Cmd::Draw || kind == Cmd::Dispatch) && vk_diag_gpu_sync_commands()) || (kind == Cmd::Dispatch && vk_diag_gpu_sync_after_dispatch())) {
        if (q.cb) vk_queue_flush(q);
    }
    if (vk_dump_recording()) {
        if (kind == Cmd::Draw && nvn_options().dump_draws) {  // run --dump-draws: the scope ends after each draw, so each draw's result is dumped, and the uniform buffers the draw had
            end_rendering(q);
            const DrawState& d = q.record->draw;
            for (const u32 s : {0u, 1u})
                for (u32 i = 0; i < 16; ++i) {
                    const BufferRange& u = d.stage[s].uniform[i];
                    if (!u.bound || u.size == 0) continue;
                    const VkBufferRange range = vk_resolve(u.address, std::min<u64>(u.size, 1024), "dump of a uniform buffer");
                    vk_dump_buffer(q, range.buffer, range.offset, std::min<u64>(u.size, 1024), std::format("after draw {}: {} uniform buffer {} (c{}), 0x{:x}, {} bytes", vk_dump_draw_ordinal(), s == 0 ? "vertex" : "pixel", i, 3 + i, u.address, u.size));
                }
        }
        vk_dump_throttle(q);
    }
}

u64 vk_sync_reset(NvnSync& sync, u8 kind) {
    NvnSyncState& state = *sync.state;
    std::lock_guard lock(state.fence_lock);
    const u64 epoch = ++state.epoch;
    state.signaled.store(false, std::memory_order_release);
    event_clear(*state.event);
    state.fenced_pass.store(frame_rate_pass_number(), std::memory_order_relaxed);
    state.fenced_by.store(kind, std::memory_order_relaxed);
    return epoch;
}

void vk_sync_arm(NvnSync& sync, VkQueueData* queue, u64 value, u64 epoch, u8 kind) {
    std::shared_ptr<NvnSyncState> state = sync.state;
    bool current;
    {
        std::lock_guard lock(state->fence_lock);
        if (epoch == 0) {
            epoch = ++state->epoch;
            state->signaled.store(false, std::memory_order_release);
            event_clear(*state->event);
            state->fenced_pass.store(frame_rate_pass_number(), std::memory_order_relaxed);
            state->fenced_by.store(kind, std::memory_order_relaxed);
        }
        state->fence_queue.store(queue, std::memory_order_release);
        state->fence_value.store(value, std::memory_order_release);
        state->ever_fenced.store(true, std::memory_order_release);
        current = epoch == state->epoch;
    }
    vk_count(kVcFences);
    if (!current) return;  // fenced again since the game's thread reset it for this fence: the signal would be dropped (nvn_sync_signal)
    if (!queue) {
        nvn_sync_signal(*state, epoch);
        return;
    }
    vk_queue_after(*queue, value, [state, epoch] {
        nvn_sync_signal(*state, epoch);
    });
}

void vk_queue_fence_sync(NvnQueue& nq, NvnSync& sync, u64 epoch) {
    VkQueueData& q = *nq.vk;
    vk_queue_flush(q);  // a wait recorded by nvnQueueWaitSync is in an open command buffer: it goes first, so the fence is behind it
    vk_sync_arm(sync, &q, q.submitted.load(), epoch, 1);  // what has been submitted so far; no work at all signals at once
}

void vk_queue_wait_sync(Context& c, NvnQueue& nq, NvnSync& sync) {
    VkQueueData& q = *nq.vk;
    NvnSyncState& state = *sync.state;
    std::unique_lock fence_lock(state.fence_lock);
    VkQueueData* source = state.fence_queue.load(std::memory_order_acquire);
    // (ever_fenced: with the recording thread the sync may have been reset again by the game's thread, for a later fence, while this wait is still to run: it is then not signalled, but it was fenced)
    if (!source && !state.signaled.load(std::memory_order_acquire) && !state.ever_fenced.load(std::memory_order_acquire)) nvn_unsupported(c, "nvnQueueWaitSync", "a wait on a sync that was never fenced: the queue would never go on");
    if (!source || source == &q || state.signaled.load(std::memory_order_acquire)) return;  // in order on the same queue, or done
    const u64 value = state.fence_value.load(std::memory_order_acquire);
    fence_lock.unlock();
    if (vk_queue_completed(*source) >= value) return;
    end_rendering(q);
    vk_queue_flush(q);  // the work before the wait must not wait
    VkSemaphoreSubmitInfo wait{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
    wait.semaphore = source->timeline;
    wait.value = value;
    wait.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    q.waits.push_back(wait);
    vk_count(kVcGpuWaits);
    vk_queue_cb(q);  // a command buffer to carry the wait, so a fence or a report right after it is ordered behind it too
}

void vk_window_acquire(NvnWindow& window, u32 index, NvnSync* available, u64 epoch) {
    if (!available) return;
    vk_sync_arm(*available, window.ready_queue[index], window.ready_value[index], epoch, 2);
}

// Frame timing (the benchmark's numbers): the time between two presents, and the time from a present until the GPU work behind it has completed (the completion thread's clock: it
// includes the wait for the GPU's queue, so it is how far behind the CPU the GPU runs, not the GPU's busy time).
namespace {
std::mutex g_timing_lock;
std::vector<double> g_present_intervals_ms, g_gpu_latency_ms;
std::chrono::steady_clock::time_point g_last_present{};

void note_present_time(const std::chrono::steady_clock::time_point now) {
    std::lock_guard lock(g_timing_lock);
    if (g_last_present.time_since_epoch().count() != 0 && g_present_intervals_ms.size() < 200000)
        g_present_intervals_ms.push_back(std::chrono::duration<double, std::milli>(now - g_last_present).count());
    g_last_present = now;
}

void note_gpu_latency(double ms) {
    std::lock_guard lock(g_timing_lock);
    if (g_gpu_latency_ms.size() < 200000) g_gpu_latency_ms.push_back(ms);
}

void write_distribution(JsonWriter& json, const char* name, std::vector<double> values) {
    json.key(name).begin_object().field("count", static_cast<u64>(values.size()));
    if (!values.empty()) {
        std::sort(values.begin(), values.end());
        auto at = [&](double q) { return values[std::min(values.size() - 1, static_cast<size_t>(q * static_cast<double>(values.size())))]; };
        double sum = 0;
        for (const double v : values) sum += v;
        json.field("median_ms", at(0.5));
        if (frame_rate_on()) json.field("p95_ms", at(0.95));  // (the 30 Hz report keeps the shape it had)
        json.field("p99_ms", at(0.99)).field("mean_ms", sum / static_cast<double>(values.size())).field("max_ms", values.back());
    }
    json.end_object();
}
}  // namespace

void vk_timing_report(JsonWriter& json) {
    std::vector<double> intervals, latency;
    {
        std::lock_guard lock(g_timing_lock);
        intervals = g_present_intervals_ms;
        latency = g_gpu_latency_ms;
    }
    json.key("frame_timing").begin_object();
    write_distribution(json, "present_to_present", std::move(intervals));
    write_distribution(json, "present_to_gpu_complete", std::move(latency));
    json.end_object();
}

void vk_present(Context& c, NvnQueue& nq, NvnWindow& window, u32 index, u64 frame, const u32* crop) {
    VkQueueData& q = *nq.vk;
    vk_framecap_present(c, q, window, index, frame, crop);  // the frame capture: ends the captured frame (its picture and sampled textures) or starts the next one
    vk_gpu_timing_present(frame);
    perf_present(frame);
    vk_dump_sampled_flush(q);     // run --dump-targets: the textures the dumped frame sampled, then the frame's work is behind us
    vk_dump_note_present(frame);
    if (vk_survey_on()) vk_survey_note_present(frame, window.textures[index], crop);
    if (NvnTexture* texture = window.textures[index]; texture && texture->samples > 1) {
        end_rendering(q);
        vk_texture_prepare(c, q, *texture, VkTexUse::Source, false);
        VkImageRec& img = vk_texture_image(*texture);
        vk_texture_resolve_picture(vk_queue_cb(q), img);
        gpu_use_note(img.use, q, q.open_value);
        vk_queue_flush(q);  // publish the resolve's completion value to the display thread
    }
    // The work submitted so far is what draws this frame: the texture is free again when it completes.
    window.ready_queue[index] = &q;
    window.ready_value[index] = q.submitted.load();
    {
        const auto now = std::chrono::steady_clock::now();
        note_present_time(now);
        if (window.ready_value[index]) vk_queue_after(q, window.ready_value[index], [now] { note_gpu_latency(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - now).count()); });
    }
    const NvnOptions& options = nvn_options();
    bool wanted = std::binary_search(options.screenshots.begin(), options.screenshots.end(), static_cast<u32>(frame)) || (options.screenshot_every && frame % options.screenshot_every == 0);
    if (!wanted && !options.screenshot_steps.empty()) {  // run --screenshot-steps: every present of the game steps listed (the step being presented)
        const u64 step = frame_rate_scheduled() ? frame_rate_step_number() : frame;
        for (const auto& [from, to] : options.screenshot_steps) wanted |= step >= from && step <= to;
    }
    if (frame % 60 == 0) vk_vram_sample();
    vk_diag_present(frame);
    vk_lifetime_present(frame);  // run --lifetime-check: the objects whose delayed destruction is due
    vk_diag_guard_check("present");
    if (!wanted) return;
    NvnTexture* texture = window.textures[index];
    if (!texture) return;
    VkFormatInfo info;
    std::string why;
    if (!vk_format_info(texture->format, info, why) || info.bytes != 4 || info.compressed || info.depth || (texture->format != 37 && texture->format != 55 && texture->format != 56))
        vk_stop("screenshot", std::format("the window texture's NVN format {} is not one of the 8-bit RGBA formats (37, 55, 56) the screenshot writer knows", texture->format));
    end_rendering(q);
    vk_texture_prepare(c, q, *texture, VkTexUse::Source, false);
    VkImageRec& img = vk_texture_image(*texture);
    // the crop is the game's (NVN texels); the window image is `img.scale` times larger (internal resolution)
    const u32 x = std::min(img.scale.pixels(crop[0]), img.width), y = std::min(img.scale.pixels(crop[1]), img.height);
    const u32 w = std::min(img.scale.span(crop[0], crop[2]), img.width - x), h = std::min(img.scale.span(crop[1], crop[3]), img.height - y);
    if (w == 0 || h == 0) return;
    VkCommandBuffer cb = vk_queue_cb(q);
    gpu_use_note(img.use, q, q.open_value);
    VkOwnedBuffer readback = vk_create_buffer(u64{w} * h * 4, VkBufferKind::Readback);
    VkBufferImageCopy2 copy{VK_STRUCTURE_TYPE_BUFFER_IMAGE_COPY_2};
    copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    copy.imageOffset = {static_cast<s32>(x), static_cast<s32>(y), 0};
    copy.imageExtent = {w, h, 1};
    VkCopyImageToBufferInfo2 copy_info{VK_STRUCTURE_TYPE_COPY_IMAGE_TO_BUFFER_INFO_2};
    copy_info.srcImage = img.samples == VK_SAMPLE_COUNT_1_BIT ? img.image : img.resolved.image;
    copy_info.srcImageLayout = VK_IMAGE_LAYOUT_GENERAL;
    copy_info.dstBuffer = readback.buffer;
    copy_info.regionCount = 1;
    copy_info.pRegions = &copy;
    barrier_all(cb);
    vkCmdCopyImageToBuffer2(cb, &copy_info);
    vk_barrier_readback(cb);
    const u64 value = vk_queue_flush(q);
    vk_count(kVcSplits);
    vk_count(kVcScreenshots);
    // A window whose origin is the lower left (NVN's default) is shown flipped vertically: row 0 of its memory is the bottom of the picture (the game renders with that
    // origin and is upright on the console; see vk_draw.cpp's viewport note), so the screenshot flips it.
    const bool flip = vk_origin_lower_left();
    const u64 step = frame_rate_scheduled() ? frame_rate_step_number() : frame;
    const u32 pass_index = frame_rate_pass_index();
    vk_queue_after(q, value, [readback, w, h, frame, step, pass_index, flip]() mutable {
        const u8* pixels = static_cast<const u8*>(readback.mapped);
        if (vmaInvalidateAllocation(vk().vma, readback.allocation, 0, VK_WHOLE_SIZE) != VK_SUCCESS) {
            vk_destroy_buffer(readback);
            return;  // the run reports the missing readback
        }
        std::vector<u8> rgb(static_cast<size_t>(w) * h * 3);
        for (size_t y = 0; y < h; ++y)
            for (size_t x = 0; x < w; ++x) {
                const size_t from = (flip ? h - 1 - y : y) * w + x, to = y * w + x;
                rgb[3 * to] = pixels[4 * from];
                rgb[3 * to + 1] = pixels[4 * from + 1];
                rgb[3 * to + 2] = pixels[4 * from + 2];
            }
        vk_destroy_buffer(readback);
        vk_png_submit(frame, step, pass_index, w, h, std::move(rgb));
    });
}

// ---- the flip ring (vk_queue.h) ------------------------------------------------------------------------------------------------------------------

namespace {
// Rings whose window went away (or whose textures changed) while the display thread may still read their images or hold views of them: left to the end of the run.
std::vector<VkFlipRing*> g_flip_rings_left;
static_assert(sizeof(NvnWindow::flip_value) / sizeof(u64) == kMaxFlipImages, "the window's flip arrays and the ring have the same size");

void flip_ring_destroy(VkFlipRing* ring) {
    for (u32 i = 0; i < ring->count; ++i)
        if (ring->image[i]) vmaDestroyImage(vk().vma, ring->image[i], ring->allocation[i]);
    delete ring;
}
}  // namespace

void vk_flip_ring_free(NvnWindow& window, bool display_released) {
    VkFlipRing* ring = window.flip_ring;
    if (!ring) return;
    window.flip_ring = nullptr;
    window.flip_count = 0;
    window.flip_last = -1;
    if (!display_released && vk_display_active()) {  // the display thread may still hold views of these images
        g_flip_rings_left.push_back(ring);
        return;
    }
    for (u32 i = 0; i < kMaxFlipImages; ++i)  // the copies that wrote the images are done before they go
        if (window.flip_queue[i] && window.flip_value[i]) vk_queue_wait(*window.flip_queue[i], window.flip_value[i]);
    for (u32 i = 0; i < kMaxFlipImages; ++i) {
        window.flip_queue[i] = nullptr;
        window.flip_value[i] = 0;
    }
    flip_ring_destroy(ring);
}

bool vk_flip_ring_ensure(NvnWindow& window, u32 index, u32 images) {
    NvnTexture* texture = window.textures[index];
    if (!texture) vk_stop("flip ring", std::format("window texture {} is not an NVN texture (the flip ring copies it)", index));
    const VkImageRec& img = vk_texture_image(*texture);
    if (window.flip_ring && window.flip_ring->format == img.format && window.flip_ring->width == img.width && window.flip_ring->height == img.height) return false;
    const bool replaced = window.flip_ring != nullptr;
    if (replaced) vk_flip_ring_free(window);  // the window's textures changed: a ring that fits them
    VkContext& v = vk();
    auto* ring = new VkFlipRing();
    ring->format = img.format;
    ring->width = img.width;
    ring->height = img.height;
    ring->count = std::clamp<u32>(images, 2, kMaxFlipImages);
    VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ci.flags = VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;  // the display thread reads the raw bytes of an sRGB image through its UNORM format
    ci.imageType = VK_IMAGE_TYPE_2D;
    ci.format = img.format;
    ci.extent = {img.width, img.height, 1};
    ci.mipLevels = 1;
    ci.arrayLayers = 1;
    ci.samples = VK_SAMPLE_COUNT_1_BIT;
    ci.tiling = VK_IMAGE_TILING_OPTIMAL;
    ci.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    VkImageFormatProperties limits;
    if (vkGetPhysicalDeviceImageFormatProperties(v.physical, ci.format, ci.imageType, ci.tiling, ci.usage, ci.flags, &limits) != VK_SUCCESS) {
        delete ring;
        vk_stop("flip ring", std::format("the device cannot make a sampled, copy-destination image of the window texture's format ({}) for the flip ring", static_cast<int>(img.format)));
    }
    VmaAllocationCreateInfo alloc{};
    alloc.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
    alloc.flags = VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT;
    for (u32 i = 0; i < ring->count; ++i) {
        VmaAllocationInfo info{};
        vk_check(vmaCreateImage(v.vma, &ci, &alloc, &ring->image[i], &ring->allocation[i], &info), "vmaCreateImage (flip ring)");
        ring->bytes_each = info.size;
    }
    window.flip_ring = ring;
    window.flip_count = ring->count;
    window.flip_last = -1;
    return replaced;
}

void vk_flip_copy(Context& c, NvnQueue& nq, NvnWindow& window, u32 index, u32 flip, const u32* crop) {
    VkQueueData& q = *nq.vk;
    VkFlipRing* ring = window.flip_ring;
    NvnTexture* texture = window.textures[index];
    if (!ring || flip >= ring->count || !texture) vk_stop("flip ring", std::format("a copy of window texture {} into ring image {} with no ring or texture to do it with", index, flip));
    end_rendering(q);
    vk_texture_prepare(c, q, *texture, VkTexUse::Source, false);  // (as the screenshot's: a texture nothing drew into is given its layout and zero contents)
    VkImageRec& img = vk_texture_image(*texture);
    if (img.format != ring->format || img.width != ring->width || img.height != ring->height) vk_stop("flip ring", std::format("window texture {} is {}x{} (format {}), the ring's images {}x{} (format {}); with the recording thread the ring is made at the first present only (run --recording-thread off remakes it when the textures change)", index, img.width, img.height, static_cast<int>(img.format), ring->width, ring->height, static_cast<int>(ring->format)));
    VkCommandBuffer cb = vk_queue_cb(q);
    gpu_use_note(img.use, q, q.open_value);
    {
        VkDiagCommand note;
        note.kind = "copy window texture to flip image";
        note.queue = q.index;
        note.a = index;
        note.b = flip;
        vk_diag_mark(cb, note);
    }
    if (!ring->laid_out[flip]) {  // the first copy into the image gives it its layout (its contents are not wanted)
        VkImageMemoryBarrier2 b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
        b.srcStageMask = VK_PIPELINE_STAGE_2_NONE;
        b.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        b.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
        b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = ring->image[flip];
        b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        dep.imageMemoryBarrierCount = 1;
        dep.pImageMemoryBarriers = &b;
        vkCmdPipelineBarrier2(cb, &dep);
        ring->laid_out[flip] = true;
    }
    // Only the picture the game shows, its crop (the image is as wide as the widest picture of the aspect-ratio enhancement, wider than a 16:9 picture); the display reads the crop and nothing
    // else (display_frame), in the same texels. A crop the game left empty is the whole image.
    const u32 x = std::min(img.scale.pixels(crop[0]), img.width), y = std::min(img.scale.pixels(crop[1]), img.height);
    u32 w = std::min(img.scale.span(crop[0], crop[2]), img.width - x), h = std::min(img.scale.span(crop[1], crop[3]), img.height - y);
    if (w == 0 || h == 0) w = img.width, h = img.height;
    VkImageCopy2 region{VK_STRUCTURE_TYPE_IMAGE_COPY_2};
    region.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    if (w != img.width || h != img.height) region.srcOffset = region.dstOffset = {static_cast<s32>(x), static_cast<s32>(y), 0};
    region.extent = {w, h, 1};
    VkCopyImageInfo2 info{VK_STRUCTURE_TYPE_COPY_IMAGE_INFO_2};
    info.srcImage = vk_texture_resolve_picture(cb, img);
    info.srcImageLayout = VK_IMAGE_LAYOUT_GENERAL;
    info.dstImage = ring->image[flip];
    info.dstImageLayout = VK_IMAGE_LAYOUT_GENERAL;
    info.regionCount = 1;
    info.pRegions = &region;
    barrier_all(cb);  // the frame's drawing is complete before the copy reads it
    vkCmdCopyImage2(cb, &info);
    barrier_all(cb);  // and the copy has read the texture before the next frame's drawing into it
    ++ring->copies;
    window.flip_queue[flip] = &q;
    window.flip_value[flip] = vk_queue_flush(q);  // at once: the display's frame is ready when this completes, and the next frame's first submit is not what carries it
}

void vk_drain() {
    if (vk_diag_gpu_hung()) return;  // the device is lost, or a command does not finish: a wait here would stop the run a second time, inside its own report, and lose the report
    vk_recorder_drain_for_end();     // the recording thread has run every item it was given (a report written from its own stop skips this: it cannot wait for itself)
    for (u32 i = 0; i < vk_queue_count(); ++i)
        if (VkQueueData* q = vk_queue_registry(i)) vk_queue_finish(*q, 5'000'000'000ull);
    vk_png_flush();
    vk_dump_finish();
    vk_survey_finish();
    vk_framecap_finish(30);  // a frame capture being written gets to finish (its files are listed in the report)
}

// ---- reports ------------------------------------------------------------------------------------------------------------------------------

namespace {
u64 g_last_counters[kVcCount];
std::mutex g_frame_lock;
}  // namespace

void vk_frame_report(JsonWriter& json) {
    std::lock_guard lock(g_frame_lock);
    json.key("vulkan").begin_object();
    for (u32 id = 0; id < kVcCount; ++id) {
        const u64 now = vk_counter(static_cast<VkCounterId>(id));
        if (const u64 delta = now - g_last_counters[id]) {
            const VkCounterId c = static_cast<VkCounterId>(id);
            if (c == kVcPoolsImported || c == kVcPoolBytesImported || c == kVcPoolsDevice || c == kVcPoolBytesDevice || c == kVcPoolInitialBytes || c == kVcPoolsShaderCodeDeferred || c == kVcImagesCreated ||
                c == kVcImagesShared || c == kVcAstcImages || c == kVcFences || c == kVcWriteWatchChecks || c == kVcWriteWatchDirtyPages || c == kVcReports || c == kVcUploadsSkippedClean || c == kVcOverlappingImages ||
                c == kVcStateCommands || delta > 0)
                json.field(vk_counter_name(c), delta);
        }
        g_last_counters[id] = now;
    }
    json.end_object();
}

void vk_queue_report(JsonWriter& json) {
    json.key("vulkan_backend").begin_object();
    json.key("queues").begin_array();
    for (u32 i = 0; i < vk_queue_count(); ++i) {
        VkQueueData* q = vk_queue_registry(i);
        if (!q) continue;
        json.begin_object().field("index", q->index).field("submitted_value", q->submitted.load()).field("completed_value", timeline_value(*q)).end_object();
    }
    json.end_array();
    json.key("counters").begin_object();
    for (u32 id = 0; id < kVcCount; ++id) json.field(vk_counter_name(static_cast<VkCounterId>(id)), vk_counter(static_cast<VkCounterId>(id)));
    json.end_object();
    json.key("samples_passed_counter").begin_object().field("served_by", nvn_options().zero_counters ? "run --counters zero (reports say 0)" : "occlusion queries, one per rendering scope after the first reset");
    json.field("precise_queries", true).field("ring_slots", kOcclusionSlots).end_object();
    json.key("gpu_split").begin_object().field("what", "with the frame-rate enhancement a submit's open command buffer goes to the GPU at a rendering scope's end once it holds this many draws and dispatches, so the GPU runs the first part of a pass while the rest is recorded");
    json.field("first_draws", g_gpu_split_first).field("next_draws", g_gpu_split_next).field("splits", vk_counter(kVcSplitsForGpu)).field("command_ring_slots", kCommandRing);
    json.field("ring_waits_that_blocked", vk_counter(kVcCommandRingWaits)).field("ring_wait_ms", static_cast<double>(vk_counter(kVcCommandRingWaitUs)) / 1e3).end_object();
    {
        std::lock_guard lock(g_format_pairs.lock);
        json.key("copies_between_formats").begin_object().field("what", "CopyTextureToTexture between colour textures of different formats at the same size, by the NVN formats: converted by a blit as the console converts, or moved as raw bits because a blit cannot convert the pair");
        json.key("pairs").begin_array();
        for (const auto& [pair, n] : g_format_pairs.counts) json.begin_object().field("from", pair.first).field("to", pair.second).field("converted", n[0]).field("moved_as_raw_bits", n[1]).end_object();
        json.end_array().end_object();
    }
    vk_timing_report(json);
    vk_gpu_frame_report(json);  // (run --gpu-frame-timing only)
    vk_dump_report(json);
    vk_survey_report(json);
    vk_framecap_report(json);
    json.key("not_rendered").begin_object().field("draws_not_rendered", vk_counter(kVcDrawsNotRendered)).field("dispatches_not_rendered", vk_counter(kVcDispatchesNotRendered));
    json.field("note", "only a self-test's draws (no program bound) are counted and not executed; the game's draws are in `draws`").end_object();
    vk_draw_report(json);
    vk_shaders_report(json);
    vk_diag_report(json);
    json.key("screenshots").begin_array();
    for (const VkShot& s : vk_png_shots())
        json.begin_object().field("frame", s.frame).field("game_step", s.step).field("pass_index", s.pass_index).field("path", s.path).field("width", s.width).field("height", s.height).field("file_bytes", s.file_bytes).field("written", s.ok).end_object();
    json.end_array();
    vk_texture_report(json);
    vk_resolution_scale_report(json);
    vk_anisotropic_filtering_report(json);
    vk_smaa_report(json);
    vk_pools_write_report(json);
    json.end_object();
}

}  // namespace ttyd
