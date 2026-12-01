#pragma once
// The display side of NVN: the swap chain's flips against the 60 Hz virtual vblank (nvn_window.cpp), used by the queue.

#include "graphics/nvn_objects.h"

namespace ttyd {

void nvn_display_start(bool paced);  // resets the vblank clock and the flips (run start)
u64 nvn_display_flips();             // flips so far
u64 nvn_display_late_flips();        // presents (paced runs) that the vblank they were due at had already passed when the game made them: the run was slower than the 60 Hz it is paced to (run --time-scale)
// QueuePresentTexture's effect on the swap chain: queues texture `index` for the flip its interval allows.
void nvn_window_present(NvnWindow& window, u32 index);
// The interval the window flips at, in 60 Hz vblanks: the game's own, or run --present-interval's.
u32 nvn_window_interval(const NvnWindow& window);
// run --render-twice (an experiment, never in accuracy runs): every other pass of the game's main loop runs only its render task (nvn_window.cpp). Installed before guest code runs.
void nvn_render_twice_install();
u64 nvn_render_twice_passes();   // the passes that ran the render task alone
u64 nvn_render_twice_skipped();  // the task runs skipped in them
void nvn_render_twice_note_present();  // nvn_window_present: tells the hook which task presents
// WindowAcquireTexture's: the next texture to draw into, waiting for a free one.
u32 nvn_window_acquire(NvnWindow& window);

}  // namespace ttyd
