#pragma once
// The display side of NVN: the swap chain's flips against the virtual vblank (60 Hz, or H Hz with the frame-rate enhancement, frame_rate.h; nvn_window.cpp), used by the queue.

#include <chrono>
#include <vector>

#include "common/json.h"
#include "graphics/nvn_objects.h"
#include "graphics/render_scale.h"

namespace ttyd {

void nvn_display_start(bool paced);  // resets the vblank clock and the flips (run start)
void nvn_display_reset(bool replace_images);  // begin a new clock epoch, optionally releasing all display images
bool nvn_reconfigure_display(bool rate_changed, bool switch_ring, RenderScale scale);  // between steps, under the submit lock
u64 nvn_display_flips();             // flips so far
u64 nvn_display_late_flips();        // presents (paced runs) that the vblank they were due at had already passed when the game made them: the run was slower than the clock it is paced to (run --time-scale)
// QueuePresentTexture's effect on the swap chain: queues texture `index` for the flip its interval allows. With the frame-rate enhancement the flip is of the flip ring image `flip`
// (nvn_window_flip_take; vk_flip_copy has made it a copy of the texture): the game's texture is then free as soon as this returns. ~0u: the texture itself is what flips.
// Returns when the slot the flip is queued for starts (the host's steady clock) for a flip of the ring in a paced run, the readiness measure's reference below; time_point{} for any other present.
// `defer_frame` (the recording thread, vk_recorder.h): the copy into the ring image is not recorded yet, so the display's frame for the flip is not known: the flip waits for nvn_window_flip_publish.
std::chrono::steady_clock::time_point nvn_window_present(NvnWindow& window, u32 index, u32 flip = ~0u, bool defer_frame = false);
// The recording thread has recorded the copy into ring image `flip` (window.flip_queue/flip_value[flip] are set): the display's frame for the flip is now known. Delivers the flips that are due
// and were waiting for it. `crop`: the window's crop at the present.
void nvn_window_flip_publish(NvnWindow& window, u32 flip, const u32* crop);
// ---- the readiness measure (the frame-rate enhancement, paced runs; nvn_window.cpp) -------------------------------------------------------------------------------------------------
// A present only queues a flip: the frame's GPU work, and the flip ring's copy behind it (vk_flip_copy), complete later, and a frame whose work completes after the start of the slot it flips
// at reaches the screen late. For each such present the lag is the time the copy's timeline value was reached (the queue's completion thread, vk_queue_after) minus the start of its slot
// (negative: ready early). `queue` and `value` are the flip's (window.flip_queue/flip_value[flip], known right after vk_flip_copy), `present` the present's number (capture_present's), `slot_start`
// nvn_window_present's result. One vk_queue_after per present; nothing is allocated, and the lag is kept in a ring indexed by the present number for the performance capture's analysis.
void nvn_flip_readiness_arm(VkQueueData& queue, u64 value, u64 present, std::chrono::steady_clock::time_point slot_start);
struct FlipReadiness {
    u64 flips = 0;          // the presents of the window whose lag is known
    u64 late = 0;           // of them, lag > 0: the frame was not ready when its slot started
    u64 pending = 0;        // presents of the window whose copy had not completed when the wait for it ended
    u64 waited_for_recording = 0;  // of them, flips that were due at their slot while the recording thread had not yet recorded their copy (vk_recorder.h), so they were delivered later than their slot
    double min_ms = 0, median_ms = 0, p95_ms = 0, p99_ms = 0, max_ms = 0;
};
// The lags of presents [first_present, first_present + count) (the capture window), waiting up to 3 s for the ones still in flight; `lags` (when given) gets one value in ms per present, NaN for a
// present that has none (not a flip of the ring, a run that is not paced). The statistics are kept for the run report (nvn_flip_readiness_report). Any thread.
FlipReadiness nvn_flip_readiness_window(u64 first_present, u32 count, std::vector<double>* lags = nullptr);
// A ring present's timeline (the performance capture's frames[]): the flips queued ahead of it, the time from the game's acquire (the last one the ring's pacing let through) to the present, and
// from the present to the start of its slot. False when the ring has no note of it.
struct PresentTimeline {
    u32 queued = 0;
    double acquire_to_present_ms = 0, present_to_slot_ms = 0;
};
bool nvn_present_timeline(u64 present, PresentTimeline& out);
// The run report's nvn.frame_rate member "readiness": the whole run's lags, and the last window nvn_flip_readiness_window measured.
void nvn_flip_readiness_report(JsonWriter& json);
// ---- the flip ring's pacing (the frame-rate enhancement only, nvn_window.cpp; the images are vk_queue.h's) ------------------------------------------------------------------
// The images of a window's ring: the flips the game may have queued (run --flip-queue, 3 by default), what the display thread can hold at once (the frame on screen, the one it has been
// given and has not drawn yet, and two whose blits are still running: 4) and one to spare, so that a display thread that is slow to release does not at once stop the copy: the queue
// depth plus 5 (7 images of 1920x1080 RGBA8, 62 MB of device memory, by default; at most kMaxFlipImages, so the depth is 3 at most with that spare).
u32 nvn_window_flip_images();
// The ring image the next present copies into and flips: one that is not queued for a flip, not on screen and not held by the display thread (waits while there is none; the acquire's
// pacing leaves one free, so this only waits when the display thread is slow to release one).
u32 nvn_window_flip_take(NvnWindow& window);
// The window's ring was replaced (its textures changed): the queue of flips named the old images, which are gone.
void nvn_window_flip_reset(NvnWindow& window);
// The interval the window flips at, in vblanks of the virtual clock (60 Hz, or H Hz with the frame-rate enhancement, where every pass flips at interval 1): the game's own, or run --present-interval's.
u32 nvn_window_interval(const NvnWindow& window);
// WindowAcquireTexture's: the next texture to draw into, waiting for a free one. With the frame-rate enhancement the game's texture is free once its present is recorded, and the wait
// is the pacing of the flips: while run --flip-queue (3) presents are queued and not yet flipped, or while no ring image is free.
u32 nvn_window_acquire(NvnWindow& window);
// The run report's window facts: the swap chain's textures (the game's own count: with N textures a pass cannot start drawing before the flip of the pass N-1 passes ago), the game's present interval.
void nvn_display_report(JsonWriter& json);
// The display clock for the frame-rate scheduler (frame_rate.cpp): the slot that has started now (counted from the clock's epoch, the first texture the game asked for) and the last slot a
// present is queued to flip at. False when the run is unpaced or the clock has not started.
bool nvn_display_clock(u64& now_slot, u64& last_slot);
// run --fake-display <ms> (a diagnostic, headless): sets the display hook of ttyd's display thread with a thread of its own that holds each flipped frame until the next flip and `ms` more
// and until its GPU work has completed, then releases it (vk_display.h), so the rules the display thread works by run without a window; the last frame is held for ever.
void nvn_fake_display_start(u32 hold_ms);
// The length of one slot in seconds of host time (1/60 s of guest time, or 1/H s with the frame-rate enhancement, shortened by run --time-scale).
double nvn_display_slot_seconds();

}  // namespace ttyd
