#pragma once
// The frame-rate enhancement (DESIGN.txt section 9, an enhancement: off by default, only with the Original switch off, never in accuracy runs).
//
// The game's logic is frame-locked at 30 Hz: one pass of its main loop (main 0x2e6d5c) is one game step, and its present interval n (2) is n vblanks of 60 Hz. At a display rate H (any
// number of Hz from 31 to 360, not only the multiples of 30) the game still steps 30 times a second of its own time, and the passes between its steps only draw:
//   - the display clock is a virtual vblank at H Hz (nvn_window.cpp) and every pass presents at interval 1 of it: one flip per slot of that clock;
//   - the step clock is the game's: a step is due every n / 60 s of guest time (n: the interval the game set on the window, 2). That is r = n H / 60 slots of the display clock, which
//     is 4 at 120 Hz, 4.8 at 144 Hz and 5.5 at 165 Hz;
//   - a pass is either the update pass (pass index 0: every task of the main loop runs, then the render task, which presents) or a render-only pass (index 1, 2, ...: the call at main
//     0x2e6e54 is hooked, cpu/dispatch_hook.h, and only the render task runs; the other tasks stay in the loop and answer "still running");
//   - the game's own frame counter (main 0x2520810) and the clock it measures its steps by (GameStepTime below) count steps too, not passes.
// When the render task returns, the next pass is chosen (frame_schedule_next, below, a pure function): its planned display slot is the next free slot after this pass's flip (and after
// now); it is the update pass when that slot is at or past the next step's due time minus half a slot, else a render-only pass. An update pass moves the due time on by one step period;
// when its planned slot is more than a step period past the due time (the machine cannot keep up even with no render-only pass) the due time restarts from the planned slot, so the
// game slows down as it would on the console and never makes up the lost time in a burst. A render-only pass that does not fit is therefore the first thing dropped, and the passes in
// a step vary (4 or 5 at 144 Hz): the game keeps its 30 steps per second for as long as its update and one render fit in a step.
// Without a display clock (run --unpaced), gameplay normally draws round(H / 30) passes per step. During a movie, game steps follow the guest clock at the game's vblank interval.
//
// Render-only passes rebuild draws from the state the update left. Paced movie renders reuse the selected picture. Unpaced renders select a new picture when its timestamp is due.
// The Vulkan back end interpolates game state between steps. It uses display slots for paced play, pass numbers for ordinary uncapped play, and guest ticks for uncapped movies.
//
// The render task is the task during whose run a present happens (found at the first present: the game's own render task, main 0x30dcac through the wrapper main 0x2e7428).
// A step ends when the render task has run, presenting or not. Should the render task ever be replaced (another task presents, and the old one is not called for several passes'
// worth of task calls) the passes start again from a full one; the report counts those recoveries.
// At 30 Hz every task runs normally. Play keeps the hook to apply settings between steps. Fixed 30 Hz tool runs install no hook.
//
// run --inputs scripts count game steps (update passes) while the enhancement is on (system/input.h), so the same script plays at every rate.

#include <functional>
#include <span>
#include <string_view>

#include "common/json.h"
#include "graphics/render_scale.h"

namespace ttyd {

struct Context;
struct NvnBuffer;
struct ShapePose;

constexpr u32 kFrameRateBase = 30;  // the game's own rate
constexpr u32 kFrameRateMax = 360;  // the benchmark's target; the largest rate the options take

// Whether `hz` is a rate `run --frame-rate` takes: an integer from 30 to 360 (30 is off).
bool frame_rate_valid(u32 hz);
// "Match display": the rate to use for a display of `refresh_hz` (0 when unknown): the refresh rate itself, from 31 to 360 Hz (59.94 stays 59.94); 60 when it is unknown or 30 or less.
double frame_rate_match_display(double refresh_hz);
// The passes of an ordinary gameplay step without a display clock: round(hz / 30), at least 1.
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
// Before guest code runs. hz is H (30 or less disables the enhancement). Without interpolation
// the extra passes draw the game's current values.
void frame_rate_install(double hz, bool interpolate, bool paced, bool live, bool benchmark_updates);
bool frame_rate_scheduled();  // the main loop counts steps, including across live changes
bool frame_rate_supports_interpolation();  // prepare shader metadata and queue resources even when play starts at 30
// The window thread requests changes. The render task takes the latest values together before the next game step.
void frame_rate_request(double hz);
void resolution_scale_request(RenderScale scale);

// ---- the time the game measures its steps by ---------------------------------------------------------------------------------------------------------------------------------------------
// The game's time task (main 0x2e7750) asks nn::oe::GetProgramTotalActiveTime once per step, adds the difference from its last call to the play time and rounds it to 60ths of a second, at
// least 2 and at most 4: the time step its scripts, text and fades run on. At 70 Hz a step is 2 or 3 slots, 28.6 or 42.9 ms, which that rounding makes 2 and 3 of them: 17% too fast. So a
// step that keeps the step clock's rhythm adds exactly its period, whatever slot it was rounded to. Every other step adds the time that was measured: at 30 Hz, without a display clock, when
// the due time restarted (the machine is behind, and the game makes up for it as on the console) and in the first step after a live change. Time only ever gets added, so a change of rate
// cannot make the clock jump, and a clock that never saw a kept step is the measured time itself.
struct GameStepTime {
    bool started = false;
    u64 measured = 0, time = 0;  // guest ticks: the measured time at the last call, and what the game was told
    u64 advance(u64 now, u64 step_ticks);  // `now`: the measured active time, never less than before; `step_ticks`: frame_rate_step_ticks()
};
u64 frame_rate_step_ticks();                       // the step being run kept the step clock's rhythm: its period in guest ticks (the game's present interval in 60ths of a second); else 0
bool frame_rate_is_time_task(const Context& c);    // the native call being made is the time task's (it returns to main 0x2e7764)

// ---- what the rest of the program asks (safe from any thread, one atomic load each) ----------------------------------------------------------------------------------------------
bool frame_rate_on();                 // H above 30: the hook is installed and the display clock is H Hz
bool frame_rate_paced();              // whether presentation waits for the display clock
double frame_rate_display_hz();       // H (30 when off)
u32 frame_rate_hz();                  // H rounded to a whole number of Hz (30 when off)
// The nominal passes per step, H / 30 rounded (1 when off). The real number varies from step to step (4 or 5 at 144 Hz, fewer when the machine is slow): use it to size tables and to
// word a report, never as a count to wait for or to divide by (use frame_rate_step_slots for the step period in display periods).
u32 frame_rate_passes();
bool frame_rate_interpolating();      // the enhancement is on and interpolation is on: the back end should draw the steps between the game's states
// The render producer's model and part, when this call is known to bind their uniform;
// zero lets the renderer use its ordinary draw identity.
u64 frame_rate_model_owner(const Context& c);
u64 frame_rate_decal_upload_owner(const Context& c);
void frame_rate_buffer_upload(const Context& c, NvnBuffer& buffer);
bool frame_rate_shape_binding(const Context& c, u64& owner, ShapePose& pose);
std::span<const u32> frame_rate_instance_binding(const Context& c, u64& owner);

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
double frame_rate_step_fraction();     // current presentation within this update, including its display-slot lead
double frame_rate_step_fraction_at(double sample, bool movie_clock);  // use the render pass's existing clock sample

// Uncapped movie interpolation uses the scheduled step and samples guest time once per render pass.
// An epoch of zero selects the ordinary display-slot or pass-count basis. A different nonzero epoch
// starts when the movie or interval changes. Read these within the same recording pass as the data above.
struct FrameMovieInterpolationTime {
    u64 sample_tick = 0, anchor_tick = 0, step_ticks = 0;
};
u64 frame_rate_movie_interpolation_epoch();
FrameMovieInterpolationTime frame_rate_movie_interpolation_time();

// ---- the pass as the recording thread sees it (vk_recorder.h) -----------------------------------------------------------------------------------------------------------------------
// The accessors above that the Vulkan back end reads while it records (pass number, index, slot, anchor and expected slot, the step number and period, the movie epoch and time, the
// interpolating flag) describe the pass the game's thread is in. The recording thread runs later, when the game's thread may be in the next pass, so every item it is given carries the view
// of the moment it was enqueued (a snapshot on the game's thread, one per item); while the recording thread executes an item it installs that view, and these accessors answer from it. Any
// other thread (the guest's) never has one installed and reads the live values.
struct FramePassView {
    u64 pass_number = 0, step_number = 0, pass_slot = 0, expected_slot = 0;
    u32 pass_index = 0;
    double pass_anchor = 0, step_slots = 1, update_anchor = 0, display_period_ns = 1;
    bool interpolating = false, paced = true;
    u64 movie_epoch = 0, movie_anchor = 0, movie_period = 0, movie_sample_tick = 0;  // the movie clock's epoch, anchor and period, and the guest clock at the snapshot (the sample of a movie pass)
    bool movie_drawn = false;  // paced play: the pass draws a movie's picture (the movie epoch above is only set without a display clock): the recorder is waited for after each item, as with an epoch
};
FramePassView frame_rate_pass_view();                      // the live values now (the expected slot is worked out against the display clock now)
void frame_rate_set_pass_view(const FramePassView* view);  // this thread's accessors answer from `view` until it is set to null

// nvn_window_present: a present happened, flipping at display slot `slot` (the game's own present interval is `game_interval`): tells the hook which task presents and counts the pass.
void frame_rate_note_present(u64 slot, u32 game_interval);

// The run report's nvn.frame_rate object (written only when the rate is above 30).
void frame_rate_report(JsonWriter& json);

// The scheduler's simulation checks (ttyd-tool selftest).
void frame_rate_selftest(const std::function<void(std::string_view, bool)>& check);

}  // namespace ttyd
