#pragma once
// The display side of NVN: the swap chain's flips against the virtual vblank (60 Hz, or H Hz with the frame-rate enhancement, frame_rate.h; nvn_window.cpp), used by the queue.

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
void nvn_window_present(NvnWindow& window, u32 index, u32 flip = ~0u);
// ---- the flip ring's pacing (the frame-rate enhancement only, nvn_window.cpp; the images are vk_queue.h's) ------------------------------------------------------------------
// The images of a window's ring: the flips the game may have queued (run --flip-queue, 2 by default), what the display thread can hold at once (the frame on screen, the one it has been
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
// is the pacing of the flips: while run --flip-queue (2) presents are queued and not yet flipped, or while no ring image is free.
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
