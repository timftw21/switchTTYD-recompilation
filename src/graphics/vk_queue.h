#pragma once
// Vulkan queues behind NVN queues (DESIGN.txt sections 3 and 4, step 4 M2): command translation at submit, syncs, reports, present.
//
// One VkQueue serves every NVN queue; each NVN queue has its own timeline semaphore and a completion thread. A queue's submit walks the recorded NVN
// commands on the submitting thread and translates them into one VkCommandBuffer taken from a ring of the queue's own (nothing is allocated in the
// steady state). A fence, a value or timestamp report or a wait on another queue's work ends the command buffer there and submits it (a samples-passed
// report stays in it and is written when the whole command buffer is done), so each of them has a timeline
// value of its own; the completion thread waits for the queue's timeline to reach those values, in order, and then runs what was registered for
// them: it signals the NvnSync (and its kernel event, which wakes the guest threads waiting in nvnSyncWait), writes a report's value and
// the GPU timestamp taken at the report command into guest memory, hands a screenshot to the PNG writer and destroys what a finalized object left behind.
//
// Images are always in VK_IMAGE_LAYOUT_GENERAL, so only memory and execution barriers are needed between commands. Every command that reads or
// writes memory is surrounded by a full memory barrier (conservative: M4 narrows it where a draw's hazards are known).

#include <condition_variable>
#include <functional>
#include <map>
#include <thread>

#include "graphics/nvn_objects.h"
#include "graphics/vk_device.h"

namespace ttyd {

inline constexpr u32 kMaxVkQueues = 4;
inline constexpr u32 kCommandRing = 16;

struct VkQueueData;

// The newest timeline value, per queue, of a submit (or the recording in progress) that uses a resource. A resource is destroyed once every queue's
// timeline is past its value.
struct GpuUse {
    std::atomic<u64> value[kMaxVkQueues];
    GpuUse() {
        for (auto& v : value) v.store(0);
    }
};
void gpu_use_note(GpuUse& use, const VkQueueData& queue, u64 value);
// Runs `destroy` when no queue uses the resource any more: at once when none ever did, else on a completion thread after the last use.
// `what`, `id` and `image` name the object for run --lifetime-check (vk_lifetime.h); `image` is the VkImageRec of an image.
struct VkImageRec;
void vk_defer_destroy(GpuUse& use, std::function<void()> destroy, const char* what = "object", u64 id = 0, const VkImageRec* image = nullptr);

struct RecordState;  // vk_queue.cpp: the render targets, scissors and viewports the commands in a submit set
struct VkOcclusion;  // vk_queue.cpp: the queries behind the samples-passed counter
struct VkReportClock;

struct VkQueueData {
    u32 index = 0;
    NvnQueue* nvn = nullptr;
    VkSemaphore timeline = VK_NULL_HANDLE;
    std::atomic<u64> submitted{0};  // the highest timeline value of a command buffer handed to the GPU
    u64 last_value = 0;             // the last value handed out (under record_lock)
    u64 open_value = 0;             // the value the command buffer being recorded will signal (0: none open)
    std::mutex record_lock;         // one recording at a time
    VkCommandPool pool = VK_NULL_HANDLE;
    struct Slot {
        VkCommandBuffer cb = VK_NULL_HANDLE;
        u64 value = 0;  // the timeline value that signals this buffer's last use
    } ring[kCommandRing];
    u32 ring_next = 0;
    VkCommandBuffer cb = VK_NULL_HANDLE;  // the open recording
    u32 open_draws = 0;                   // the draws and dispatches recorded into it (the GPU split's count: vk_gpu_split_configure)
    u32 submit_splits = 0;                // the command buffers this submit has handed to the GPU before its end (descriptor room and the GPU split)
    std::vector<VkSemaphoreSubmitInfo> waits;  // GPU waits that the next submit carries
    u32 open_slot = 0;                         // the ring slot of the open command buffer
    RecordState* record = nullptr;
    VkOcclusion* occlusion = nullptr;
    VkReportClock* reports = nullptr;
    void* draw_data = nullptr;                 // the descriptor pools and constant-bank rings of the ring's command buffers (vk_draw.cpp)
    u32 running = 0;                           // completion actions being run (under action_lock)
    // completion
    std::mutex action_lock;
    std::multimap<u64, std::function<void()>> actions;  // by timeline value
    std::condition_variable action_cv;
    std::condition_variable done_cv;
    std::atomic<u64> done_value{0};  // the highest value whose actions have all run
    std::atomic<bool> stop{false};
    std::thread completion;
};

void vk_barrier_all(VkCommandBuffer cb);
void vk_barrier_readback(VkCommandBuffer cb);

// In-place image passes for masked clears and the sides of fixed-aspect pictures.
void vk_image_passes_init();
void vk_bind_solid_shaders(VkCommandBuffer cb, VkFormat format, const void* color);
void vk_extend_sides(VkQueueData& queue);
// Creates and destroys the queue behind an NVN queue.
void vk_queue_create(NvnQueue& queue);
void vk_queue_destroy(NvnQueue& queue);
u64 vk_queue_completed(VkQueueData& queue);  // the timeline's counter now
// Runs `fn` once the queue's timeline has reached `value`, after everything registered earlier for that value or a lower one: on the completion thread, or at once on this thread when the value has
// been reached and nothing registered earlier is outstanding.
void vk_queue_after(VkQueueData& queue, u64 value, std::function<void()> fn);
// Always runs on the completion thread, after earlier actions for the same timeline value.
void vk_queue_after_ordered(VkQueueData& queue, u64 value, std::function<void()> fn);
// The open command buffer and the value it signals (opens one if none is open).
VkCommandBuffer vk_queue_cb(VkQueueData& queue);
u64 vk_queue_open_value(VkQueueData& queue);
// Ends the open command buffer and submits it (signalling its value); the next vk_queue_cb opens a new one. Returns the value signalled.
u64 vk_queue_flush(VkQueueData& queue);
// Waits until the queue's timeline has reached `value` (a submitted command buffer's value; the wait has the limit every GPU wait has).
void vk_queue_wait(VkQueueData& queue, u64 value);
// The GPU split (the frame-rate enhancement only, vk_command): a submit's open command buffer is handed to the GPU at a rendering scope's end, before the next draw, once it holds
// `next` draws and dispatches (the first of a submit: `first`), so the GPU runs the first part of a pass while the rest is recorded. 0: off, as at 30 Hz.
void vk_gpu_split_configure(u32 first, u32 next);
// Waits until everything submitted has completed and its actions have run.
void vk_queue_finish(VkQueueData& queue, u64 timeout_ns = ~u64{0});
void vk_finish_for_resize();  // drain commands and account for samples at the previous scale
VkQueueData* vk_queue_registry(u32 index);
u32 vk_queue_count();
u32 vk_unbind_pool(const NvnPool& pool);  // caller holds the submit lock

// ---- called by the NVN front end --------------------------------------------------------------------------------------------------------

// A submit (nvnQueueSubmitCommands): vk_submit_begin before the walk of the handles, vk_submit_end after (the caller holds the submit lock).
void vk_submit_begin(Context& c, NvnQueue& queue);
void vk_submit_end(Context& c, NvnQueue& queue);
// One recorded command, during the walk: `name` is the NVN function's name without "nvnCommandBuffer", `at` its words.
void vk_command(Context& c, NvnQueue& queue, u32 opcode, std::string_view name, const u32* at, u32 words);
// run --check-recording: the texture views decoded from the command words and compared with what the driver's own getters say (the report counts them).
extern u64 g_vk_view_checks;
// nvnQueueFenceSync: the sync signals when everything submitted so far has completed. `epoch` 0: the sync is reset here too (the game's thread, or the recording thread off); else it was
// reset by vk_sync_reset when the call was made, and this is the recording thread arming it (vk_recorder.h).
void vk_queue_fence_sync(NvnQueue& queue, NvnSync& sync, u64 epoch = 0);
void vk_queue_wait_sync(Context& c, NvnQueue& queue, NvnSync& sync);  // nvnQueueWaitSync
// nvnQueuePresentTexture and nvnWindowAcquireTexture: the texture is ready for a new frame when the work that drew it has completed. `crop` is the window's crop (x, y, width, height in the
// game's texels) as it was when the present was made.
void vk_present(Context& c, NvnQueue& queue, NvnWindow& window, u32 index, u64 frame, const u32* crop);
void vk_window_acquire(NvnWindow& window, u32 index, NvnSync* available, u64 epoch = 0);  // `epoch` as above

// ---- the flip ring (the frame-rate enhancement only: nothing below is called without it) --------------------------------------------------------
// The game's window has two textures, so with the flips on the game's own textures a pass could not start drawing before the pass before it had flipped (a pass that overruns its slot
// costs two, and no queue absorbs an update pass). With the enhancement on, vk_flip_copy records a GPU copy of the finished window texture into an image of the window's ring, on the
// game's queue right behind the frame's work and submitted at once; the window's flips, the display thread (vk_display.h) and the pacing of the acquire then work on the ring images, and
// the game's texture is free for its next frame as soon as the present is recorded (the next draws into it are on the same queue, behind the copy).
inline constexpr u32 kMaxFlipImages = 8;
struct VkFlipRing {
    VkFormat format = VK_FORMAT_UNDEFINED;  // the window texture's format
    u32 width = 0, height = 0, count = 0;
    VkImage image[kMaxFlipImages] = {};
    VmaAllocation allocation[kMaxFlipImages] = {};
    bool laid_out[kMaxFlipImages] = {};     // the image has been given its layout (VK_IMAGE_LAYOUT_GENERAL) by the first copy into it
    u64 bytes_each = 0;
    u64 copies = 0;
};
// Makes the window's ring of `images` images (kMaxFlipImages at most) from the texture `index` it is about to present, or checks that the ring it has still fits that texture (a window
// whose textures changed gets a new ring: the old images go when no queue uses them and the display thread does not read them, else they are left to the end of the run). True when it
// replaced a ring the window had (the window's queue of flips then names images that are gone: nvn_window_flip_reset).
bool vk_flip_ring_ensure(NvnWindow& window, u32 index, u32 images);
// The copy of texture `index` into ring image `flip` (the picture inside `crop`: the window's crop, x, y, width, height in the game's texels), recorded on the queue and submitted (the caller
// holds the submit lock); sets window.flip_queue/flip_value[flip].
void vk_flip_copy(Context& c, NvnQueue& queue, NvnWindow& window, u32 index, u32 flip, const u32* crop);
// The window is finalized: the ring is destroyed when nothing can read it (no display thread), after the queue's work on it completed.
void vk_flip_ring_free(NvnWindow& window, bool display_released = false);

// Signals a sync, now or when `queue`'s timeline reaches `value`; the sync counts as fenced there (a wait on it is a GPU wait). `epoch` 0: the sync is reset here (epoch, signalled, event);
// else vk_sync_reset made the reset when the game called, and this arms the fence it made (a signal of an epoch the sync has moved past is dropped). `kind`: what fenced it (nvn_objects.h
// NvnSyncState::fenced_by, for the report of what a wait waited for).
void vk_sync_arm(NvnSync& sync, VkQueueData* queue, u64 value, u64 epoch = 0, u8 kind = 3);
// The game's thread, when the recording thread arms the sync later: the sync is unsignalled from this call on, as on the console. Returns the epoch to arm.
u64 vk_sync_reset(NvnSync& sync, u8 kind);

// The report section: counters of what the back end did.
void vk_queue_report(JsonWriter& json);
// The frame timing object (present to present, and present until the GPU work behind it completed: median, p99, mean, max in milliseconds).
void vk_timing_report(JsonWriter& json);
// The per-frame object of the frame summaries: what the back end executed since the last frame.
void vk_frame_report(JsonWriter& json);
// Ends every queue's work (waits for it) and flushes the PNG writer; called before the final report.
void vk_drain();

}  // namespace ttyd
