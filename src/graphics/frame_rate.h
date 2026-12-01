#pragma once
// The frame-rate enhancement (DESIGN.txt section 9, an enhancement: off by default, only with the Original switch off, never in accuracy runs).
//
// The game's logic is frame-locked at 30 Hz: one pass of its main loop (main 0x2e6d5c) is one game step, and its present interval is 2 vblanks of 60 Hz. At a frame rate of `hz` (a
// multiple of 30) the game still steps at 30 Hz, and every step is drawn R = hz / 30 times:
//   - pass 0 of a step runs every task of the main loop (the update) and then the render task, which presents;
//   - passes 1 to R-1 run only the render task (the call at main 0x2e6e54 is hooked, cpu/dispatch_hook.h); the other tasks stay in the loop and answer "still running";
//   - the window's virtual vblank is 60 * R Hz (nvn_window.cpp) and the game's own present interval n (2) is kept: a flip every n / (60 R) s, which is 1 / (30 R) s for the game's 2.
//     `run --present-interval` still forces an interval, in vblanks of that faster clock.
// What the render-only passes draw is the state the update left, so with nothing interpolated they show the frame before again (bit for bit in the movie scenes; in rooms a few
// pixels of time-driven shading differ, knowledge/README.md; the render task has no side effect on the game's logic). The interpolation of the state between steps is the Vulkan
// back end's job (graphics/vk_interpolate.h: it asks the functions below on the recording thread); this file only runs the passes.
//
// The render task is the task during whose run a present happens (found at the first present: the game's own render task, main 0x30dcac through the wrapper main 0x2e7428).
// A step ends when the render task has run, presenting or not. Should the render task ever be replaced (another task presents, and the old one is not called for several passes'
// worth of task calls) the passes start again from a full one; the report counts those recoveries.
// Nothing is hooked when the rate is 30: a run with the enhancement off is exactly the game as it was.

#include "common/json.h"

namespace ttyd {

constexpr u32 kFrameRateBase = 30;       // the game's own rate
constexpr u32 kFrameRateMaxPasses = 12;  // 360 Hz: the benchmark's target; the cap is only a sanity limit of the options

// Whether `hz` is a rate the passes can make: a multiple of 30 from 30 to 360.
bool frame_rate_valid(u32 hz);

// Before guest code runs. hz 30 installs nothing. `interpolate` is what frame_rate_interpolating() answers (false: the extra passes draw the same state again, bit for bit).
void frame_rate_install(u32 hz, bool interpolate);

// What the back end asks. Safe from any thread, one atomic load each.
u32 frame_rate_hz();            // 30 when off
u32 frame_rate_passes();        // R: render passes per game step (1 when off)
bool frame_rate_interpolating();  // R > 1 and interpolation on: the back end should draw the steps between the game's states
// The pass being recorded, valid on a guest thread from the start of the render task until it presents (nvnQueuePresentTexture advances the number; the index advances when the render
// task returns): the number of the pass counted from 0 (one per present, so monotonically increasing), and its index in the step (0 for the pass that ran the update, 1 to R-1 for
// the render-only ones). The index is the phase of the step and the number is the present count: they agree (index = number % R) unless a render task run made no present, which
// the report counts (phase_mismatches). With the rate at 30 the index is 0 and the number the present count.
u64 frame_rate_pass_number();
u32 frame_rate_pass_index();

// nvn_window_present: a present happened (tells the hook which task presents and counts the pass).
void frame_rate_note_present();

// The run report's nvn.frame_rate object (written only when the rate is above 30).
void frame_rate_report(JsonWriter& json);

}  // namespace ttyd
