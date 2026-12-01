#pragma once
// The display side of NVN: the swap chain's flips against the 60 Hz virtual vblank (60 R Hz with the frame-rate enhancement, frame_rate.h; nvn_window.cpp), used by the queue.

#include "graphics/nvn_objects.h"

namespace ttyd {

void nvn_display_start(bool paced);  // resets the vblank clock and the flips (run start)
u64 nvn_display_flips();             // flips so far
u64 nvn_display_late_flips();        // presents (paced runs) that the vblank they were due at had already passed when the game made them: the run was slower than the 60 Hz it is paced to (run --time-scale)
// QueuePresentTexture's effect on the swap chain: queues texture `index` for the flip its interval allows.
void nvn_window_present(NvnWindow& window, u32 index);
// The interval the window flips at, in vblanks of the virtual clock (60 Hz, or 60 R Hz with the frame-rate enhancement): the game's own, or run --present-interval's.
u32 nvn_window_interval(const NvnWindow& window);
// WindowAcquireTexture's: the next texture to draw into, waiting for a free one.
u32 nvn_window_acquire(NvnWindow& window);

}  // namespace ttyd
