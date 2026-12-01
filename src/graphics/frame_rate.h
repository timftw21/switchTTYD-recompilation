#pragma once
// The frame-rate enhancement (DESIGN.txt section 9, an enhancement: off by default, only with the Original switch off, never in accuracy runs).
//
// The game's logic is frame-locked at 30 Hz: one pass of its main loop (main 0x2e6d5c) is one game step, and its present interval n (2) is n vblanks of 60 Hz. At a display rate H (any
// number of Hz from 31 to 360, not only the multiples of 30) the game still steps 30 times a second of its own time, and the passes between its steps only draw:
//   - the display clock is a virtual vblank at H Hz (nvn_window.cpp) and every pass presents at interval 1 of it: one flip per slot of that clock;
//   - the step clock is the game's: a step is due every n / 60 s of guest time (n: the interval the game set on the window, 2). That is r = n H / 60 slots of the display clock, which
//     is 4 at 120 Hz, 4.8 at 144 Hz and 5.5 at 165 Hz;
//   - a pass is either the update pass (pass index 0: every task of the main loop runs, then the render task, which presents) or a render-only pass (index 1, 2, ...: the call at main
//     0x2e6e54 is hooked, cpu/dispatch_hook.h, and only the render task runs; the other tasks stay in the loop and answer "still running").
// When the render task returns, the next pass is chosen (frame_schedule_next, below, a pure function): its planned display slot is the next free slot after this pass's flip (and after
// now); it is the update pass when that slot is at or past the next step's due time minus half a slot, else a render-only pass. An update pass moves the due time on by one step period;
// when its planned slot is more than a step period past the due time (the machine cannot keep up even with no render-only pass) the due time restarts from the planned slot, so the
// game slows down as it would on the console and never makes up the lost time in a burst. A render-only pass that does not fit is therefore the first thing dropped, and the passes in
// a step vary (4 or 5 at 144 Hz): the game keeps its 30 steps per second for as long as its update and one render fit in a step.
// Without a display clock (run --unpaced, a benchmark) every step has a fixed round(H / 30) passes.
//
// What the render-only passes draw is the state the update left, so with nothing interpolated they show the frame before again (bit for bit in the movie scenes; in rooms a few
// pixels of time-driven shading differ, knowledge/README.md; the render task has no side effect on the game's logic). The interpolation of the state between steps is the Vulkan
// back end's job (graphics/vk_interpolate.h: it asks the functions below on the recording thread, in units of display slots); this file runs the passes.
//
// The render task is the task during whose run a present happens (found at the first present: the game's own render task, main 0x30dcac through the wrapper main 0x2e7428).
// A step ends when the render task has run, presenting or not. Should the render task ever be replaced (another task presents, and the old one is not called for several passes'
// worth of task calls) the passes start again from a full one; the report counts those recoveries.
// Nothing is hooked when the rate is 30: a run with the enhancement off is exactly the game as it was (and the window's clock stays 60 Hz with the game's own interval).
//
// run --inputs scripts count game steps (update passes) while the enhancement is on (system/input.h), so the same script plays at every rate.

#include <functional>
#include <string_view>

#include "common/json.h"

namespace ttyd {

constexpr u32 kFrameRateBase = 30;  // the game's own rate
constexpr u32 kFrameRateMax = 360;  // the benchmark's target; the largest rate the options take

// Whether `hz` is a rate `run --frame-rate` takes: an integer from 30 to 360 (30 is off).
bool frame_rate_valid(u32 hz);
// "Match display": the rate to use for a display of `refresh_hz` (0 when unknown): the refresh rate itself, from 31 to 360 Hz (59.94 stays 59.94); 60 when it is unknown or 30 or less.
double frame_rate_match_display(double refresh_hz);
// The passes of a step without a display clock: round(hz / 30), at least 1.
u32 frame_rate_fixed_passes(double hz);

// ---- the scheduler's decision (pure: no clock, no globals; checked by simulation in the self-test) --------------------------------------------------------------------------------
// Times are in slots of the display clock, as real numbers for the step clock and whole numbers for the passes.
struct FrameStepClock {
    bool started = false;  // false until the first decision (after the very first pass, which is an update pass presented at `last_slot`)
    double due = 0;        // the slot the next update pass is due at
};
struct FrameDecision {
    bool update = false;     // the next pass is the update pass (index 0); false: a render-only pass
    u64 slot = 0;            // the next pass's planned display slot: max(the slot after the pass that just flipped, the slot after now)
    double anchor = 0;       // update: the slot its step was due at (the old due time, or the planned slot after a restart); render-only: the due time of the step to come
    bool restarted = false;  // update: the due time restarted from the planned slot (the machine cannot keep up)
};
// The decision at the end of a render task. `last_slot`: the slot the pass that just presented flips at; `now_slot`: the display slot that has started now; `step_slots`: r.
FrameDecision frame_schedule_next(FrameStepClock& clock, u64 last_slot, u64 now_slot, double step_slots);
// The slots strictly between two consecutive flips (`previous_slot` and `slot`) that lie before `due` minus half a slot: the render-only passes the machine was too late for.
u64 frame_schedule_dropped(u64 previous_slot, u64 slot, double due);

// ---- the installation -----------------------------------------------------------------------------------------------------------------------------------------------------------
// Before guest code runs. hz is H (30 or less installs nothing); `interpolate` is what frame_rate_interpolating() answers (false: the extra passes draw the same state again, bit for
// bit); `paced` is false for run --unpaced (fixed passes per step).
void frame_rate_install(double hz, bool interpolate, bool paced);

// ---- what the rest of the program asks (safe from any thread, one atomic load each) ----------------------------------------------------------------------------------------------
bool frame_rate_on();                 // H above 30: the hook is installed and the display clock is H Hz
double frame_rate_display_hz();       // H (30 when off)
u32 frame_rate_hz();                  // H rounded to a whole number of Hz (30 when off)
// The nominal passes per step, H / 30 rounded (1 when off). The real number varies from step to step (4 or 5 at 144 Hz, fewer when the machine is slow): use it to size tables and to
// word a report, never as a count to wait for or to divide by (use frame_rate_step_slots for the step period in display periods).
u32 frame_rate_passes();
bool frame_rate_interpolating();      // the enhancement is on and interpolation is on: the back end should draw the steps between the game's states

// The pass being recorded, valid on a guest thread from the start of the render task until it presents (nvnQueuePresentTexture advances the number; the decision at the end of the
// render task sets the rest for the next pass):
u64 frame_rate_step_number();         // the game step being run (1 is the first): the update passes chosen so far; the present being built (pass number + 1) while the enhancement is off, where a step is a present
u64 frame_rate_pass_number();         // counted from 0, one per present, so monotonically increasing
u32 frame_rate_pass_index();          // passes since the step's update pass: 0 for the pass that ran the update, 1, 2, ... for the render-only passes
u64 frame_rate_pass_slot();           // the pass's planned display slot (the slot of the display clock it is expected to flip at; the pass number without a display clock)
u64 frame_rate_pass_expected_slot();  // the slot the pass is expected to flip at once it is being recorded: its planned slot, or later when it has taken longer than planned (the slot after now and after the last queued flip: what the window will give its present)
u64 frame_rate_flip_slot_of(u64 pass);  // the slot a recent pass (the last 4096) actually flipped at; 0 when it is not known (for traces)
double frame_rate_pass_anchor();      // the pass's nominal slot, where it would be if the step clock were exact: an update pass's is the slot its step was due at (a real number: the due time), a render-only pass's its planned slot less the update pass's rounding to a slot. Equal to the planned slot when slots hold whole steps (60, 120, 240, 360 Hz)
double frame_rate_step_slots();       // r: the step period in display periods (n H / 60, from the game's present interval n; round(H / 30) without a display clock)
double frame_rate_display_period_ns();  // d: the display period in nanoseconds of host time (a --time-scale run has them shorter); 1 without a display clock
double frame_rate_step_period_ns();     // T = r d

// nvn_window_present: a present happened, flipping at display slot `slot` (the game's own present interval is `game_interval`): tells the hook which task presents and counts the pass.
void frame_rate_note_present(u64 slot, u32 game_interval);

// The run report's nvn.frame_rate object (written only when the rate is above 30).
void frame_rate_report(JsonWriter& json);

// The scheduler's simulation checks (ttyd-tool selftest).
void frame_rate_selftest(const std::function<void(std::string_view, bool)>& check);

}  // namespace ttyd
