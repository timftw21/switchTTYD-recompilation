#pragma once
// The display side of NVN: the swap chain's flips against the virtual vblank (60 Hz, or H Hz with the frame-rate enhancement, frame_rate.h; nvn_window.cpp), used by the queue.

#include "common/json.h"
#include "graphics/nvn_objects.h"

namespace ttyd {

void nvn_display_start(bool paced);  // resets the vblank clock and the flips (run start)
u64 nvn_display_flips();             // flips so far
u64 nvn_display_late_flips();        // presents (paced runs) that the vblank they were due at had already passed when the game made them: the run was slower than the clock it is paced to (run --time-scale)
// QueuePresentTexture's effect on the swap chain: queues texture `index` for the flip its interval allows.
void nvn_window_present(NvnWindow& window, u32 index);
// The interval the window flips at, in vblanks of the virtual clock (60 Hz, or H Hz with the frame-rate enhancement, where every pass flips at interval 1): the game's own, or run --present-interval's.
u32 nvn_window_interval(const NvnWindow& window);
// WindowAcquireTexture's: the next texture to draw into, waiting for a free one.
u32 nvn_window_acquire(NvnWindow& window);
// The run report's window facts: the swap chain's textures (the game's own count: with N textures a pass cannot start drawing before the flip of the pass N-1 passes ago), the game's present interval.
void nvn_display_report(JsonWriter& json);
// The display clock for the frame-rate scheduler (frame_rate.cpp): the slot that has started now (counted from the clock's epoch, the first texture the game asked for) and the last slot a
// present is queued to flip at. False when the run is unpaced or the clock has not started.
bool nvn_display_clock(u64& now_slot, u64& last_slot);
// The length of one slot in seconds of host time (1/60 s of guest time, or 1/H s with the frame-rate enhancement, shortened by run --time-scale).
double nvn_display_slot_seconds();

}  // namespace ttyd
