// The frame-rate enhancement's passes (frame_rate.h): the hook on the game's main loop that decides, when the render task returns, whether the next pass is a step's update pass or a
// render-only pass, against the display clock of nvn_window.cpp.
//
// Facts (knowledge/README.md, "The update/draw split"): the main loop main 0x2e6d5c runs about 30 tasks per pass in priority order through their run method (vtable slot 2), the call at
// main 0x2e6e54. One of them is the render task (main 0x30dcac through the wrapper main 0x2e7428): it acquires the window texture, builds and submits the frame and presents. A pass of
// only that task rebuilds the drawing commands. Its movie callback also consumes decoded frames, so extra passes select the current picture below.
//
// The order is cyclic: [tasks before the render task] [render task] [tasks after it]. A pass ends when the render task returns; the tasks that follow it belong to the next pass, so an
// update pass is the tasks after one render task, the tasks before the next one and then that render task. Every task still runs once per step, in its own order.

#include "graphics/frame_rate.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <format>
#include <string>
#include <tuple>
#include <vector>

#include "cpu/dispatch_hook.h"
#include "cpu/guest.h"
#include "cpu/patch_points.h"
#include "graphics/nvn.h"
#include "graphics/nvn_objects.h"
#include "graphics/nvn_window.h"
#include "graphics/vk_interpolate.h"
#include "graphics/vk_recorder.h"
#include "system/movie.h"
#include "system/text_speed.h"

namespace ttyd {

// ---- the decision ---------------------------------------------------------------------------------------------------------------------------------------------------------------

FrameDecision frame_schedule_next(FrameStepClock& clock, u64 last_slot, u64 now_slot, double step_slots) {
    FrameDecision d;
    d.slot = std::max(last_slot + 1, now_slot + 1);
    // the pass that just presented was an update pass at `last_slot`, or this is the very first decision: the next step is due one step period after it
    if (!clock.started) {
        clock.started = true;
        clock.due = static_cast<double>(last_slot) + step_slots;
    }
    const double due = clock.due;
    if (static_cast<double>(d.slot) >= due - 0.5) {
        d.update = true;
        d.restarted = static_cast<double>(d.slot) > due + step_slots;
        d.anchor = d.restarted ? static_cast<double>(d.slot) : due;
        clock.due = d.anchor + step_slots;
    } else {
        d.anchor = due;
    }
    return d;
}

u64 frame_schedule_dropped(u64 previous_slot, u64 slot, double due) {
    if (slot <= previous_slot + 1) return 0;
    const double first_update = std::ceil(due - 0.5);  // the first slot the next update pass could have flipped at
    const u64 limit = first_update <= 0 ? 0 : std::min(slot, static_cast<u64>(first_update));
    return limit > previous_slot + 1 ? limit - (previous_slot + 1) : 0;
}

bool frame_rate_valid(u32 hz) { return hz >= kFrameRateBase && hz <= kFrameRateMax; }

double frame_rate_match_display(double refresh_hz) {
    if (!(refresh_hz > static_cast<double>(kFrameRateBase))) return 60.0;  // unknown (0, NaN) or 30 and less
    return std::min(refresh_hz, static_cast<double>(kFrameRateMax));
}

u32 frame_rate_fixed_passes(double hz) { return std::max<u32>(1, static_cast<u32>(std::lround(hz / kFrameRateBase))); }

namespace {

constexpr u64 kMainLoopTaskCall = 0x2e6e54;  // main: the indirect call of each task's run method
constexpr u64 kTimeTaskReturn = 0x2e7764;    // main: where the time task's call of nn::oe::GetProgramTotalActiveTime returns
// main: the game's frame counter (u32), which its main loop raises before every pass (0x329854). Update code reads it as a count of 30 Hz frames: the crowd of the ship scene waits for 72 of
// them (nannpc_main_func, 0xa43a90, 0xa44610, 0xa458ec), the rainbow line of the scissors move takes its colour from it (gfx::models::PrimObj, 0x94edcc) and scripts read it as
// get_tick_count() (0x316c40). The time and camera steps, the emitters and the per-frame components (0x2e754c, 0x248618, 0x92fc34, 0xa83e80 and others) only ask whether it changed.
constexpr u64 kFrameCounter = 0x2520810;
constexpr u32 kPassHistogram = 17;           // passes per step: 1 to 16, and more in the last
constexpr u32 kSecondBuckets = 3600;

using Clock = std::chrono::steady_clock;

std::atomic<double> g_hz{static_cast<double>(kFrameRateBase)};
std::atomic<bool> g_interpolate{false}, g_paced{true};
bool g_scheduled = false, g_allow_interpolation = false, g_benchmark_updates = false;
std::atomic<double> g_requested_hz{0};
std::atomic<RenderScale> g_requested_scale{RenderScale{0}};
u64 g_uniform_main = 0;  // installed before the guest threads start
u64 g_palette_main = 0;
thread_local u64 g_decal_owner = 0;  // carried from the buffer selection to both shader binds on this worker
thread_local NvnBuffer* g_instance_buffer = nullptr;
thread_local const FramePassView* t_view = nullptr;  // the recording thread's: the pass of the item it executes (frame_rate.h, FramePassView); null on every other thread
std::atomic<u32> g_nominal_passes{1}, g_fixed_passes{1};
std::atomic<double> g_step_slots{1.0};                // r
std::atomic<u64> g_pass_number{0};                    // presents so far: the number of the pass being recorded until it presents
std::atomic<u32> g_index{0};
std::atomic<double> g_update_anchor{0.0};
std::atomic<u64> g_pass_slot{0};
std::atomic<double> g_pass_anchor{0.0};   // the pass's nominal slot: where it would be if the step clock were exact (its planned slot less the update pass's rounding to a slot)
std::atomic<double> g_pass_due{0.0};      // the step due time the pass was chosen against (an update pass: its own; a render-only pass: the next step's)
double g_step_shift = 0.0;                // the update pass's planned slot less the slot its step was due at
std::atomic<bool> g_render_only{false};               // the pass being run is a render-only one

// counters (relaxed: the guest's main thread writes them, the report reads them at the end)
std::atomic<u64> g_steps{0}, g_render_only_passes{0}, g_tasks_skipped{0}, g_render_task_changes{0}, g_recoveries{0}, g_restarts{0}, g_dropped{0}, g_late_passes{0};
std::atomic<u64> g_slots_without_frame{0}, g_runs_without_present{0}, g_extra_presents{0};
constexpr u32 kGapBuckets = 34;                       // the slots between a flip and the one before it: 1 (a frame in every slot) to 32, and more in the last
std::atomic<u64> g_gap_histogram[kGapBuckets] = {};
std::atomic<u64> g_pass_histogram[kPassHistogram] = {};
std::atomic<u64> g_pass_sum{0}, g_pass_steps{0};
std::atomic<u32> g_pass_min{~0u}, g_pass_max{0};
std::atomic<s64> g_first_present_ns{0}, g_last_present_ns{0};
std::atomic<u16> g_steps_by_second[kSecondBuckets] = {}, g_presents_by_second[kSecondBuckets] = {};
// the present (counted from 1, as the screenshots and --frames are) the update pass of every 50th step is, to tie a step of an input script to a present
constexpr u64 kCheckpointEvery = 50;
constexpr u32 kCheckpoints = 512;
std::atomic<u64> g_checkpoint_present[kCheckpoints] = {};
constexpr u32 kFlipLog = 4096;
std::atomic<u64> g_flip_log[kFlipLog] = {};  // the slot each recent pass flipped at, by pass number

// the scheduler's own state: the guest's main thread only (the hook and the presents it makes)
u64 g_render_task = 0;                                // the task whose run presented last
u64 g_calls_since_render = 0, g_calls_per_pass = 0;   // task calls since the render task last ran, and between its last two runs (about 30: every task of the loop is visited once a pass)
FrameStepClock g_clock;
struct MovieStepClock {
    u64 due = 0, period = 0, generation = 0;
} g_movie_clock;
std::atomic<u64> g_movie_seen{0}, g_movie_player{0};
std::atomic<u32> g_movie_game_interval{2};
std::atomic<u64> g_movie_interpolation_epoch{0}, g_movie_interpolation_anchor{0}, g_movie_interpolation_period{0};
std::atomic<u64> g_movie_drawn_pass{~u64{0}};  // the pass number of the last pass that drew a movie's picture in paced play (movie_reuse_picture)
std::atomic<u64> g_step_number{1};                    // the step being run (1-based): what run --inputs scripts count
std::atomic<u64> g_step_ticks{0};                     // frame_rate_step_ticks()
u32 g_frame_counter = 0;                              // the game's frame counter in the last update pass (while render-only passes follow it)
u32 g_passes_in_step = 0;
u32 g_presents_in_run = 0;                            // presents since the render task began its run
u64 g_flip_slot = 0, g_previous_flip_slot = 0;        // the slots of the last two flips

s64 now_ns() { return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count(); }

void bump_second(std::atomic<u16>* buckets, s64 at_ns) {
    const s64 first = g_first_present_ns.load(std::memory_order_relaxed);
    if (!first) return;
    const s64 second = (at_ns - first) / 1000000000;
    if (second >= 0 && second < kSecondBuckets) buckets[second].fetch_add(1, std::memory_order_relaxed);
}

void set_pass(bool update, u32 index, u64 slot, double due) {
    const double anchor = update ? due : static_cast<double>(slot) - g_step_shift;
    g_pass_due.store(due, std::memory_order_relaxed);
    g_render_only.store(!update, std::memory_order_relaxed);
    g_index.store(index, std::memory_order_relaxed);
    g_pass_slot.store(slot, std::memory_order_relaxed);
    g_pass_anchor.store(anchor, std::memory_order_relaxed);
    if (update) g_update_anchor.store(anchor, std::memory_order_relaxed);
}

// The render task has returned: close its pass and decide the next one.
void pass_finished() {
    const bool was_update = !g_render_only.load(std::memory_order_relaxed);
    const u32 index = g_index.load(std::memory_order_relaxed);
    const s64 now = now_ns();
    g_calls_per_pass = g_calls_since_render;
    g_calls_since_render = 0;
    if (g_presents_in_run == 0) g_runs_without_present.fetch_add(1, std::memory_order_relaxed);
    else if (g_presents_in_run > 1) g_extra_presents.fetch_add(g_presents_in_run - 1, std::memory_order_relaxed);
    const bool presented = g_presents_in_run != 0;
    g_presents_in_run = 0;
    if (was_update) {
        g_steps.fetch_add(1, std::memory_order_relaxed);
        bump_second(g_steps_by_second, now);
    } else {
        g_render_only_passes.fetch_add(1, std::memory_order_relaxed);
    }
    ++g_passes_in_step;

    const bool enhanced = frame_rate_on(), paced = g_paced.load(std::memory_order_relaxed);
    bool update = true;
    u64 slot = g_pass_number.load(std::memory_order_relaxed);
    double anchor = static_cast<double>(slot);
    bool restarted = false, kept = false;
    u64 now_slot = 0, last_slot = 0;
    if (enhanced && paced && nvn_display_clock(now_slot, last_slot)) {
        if (presented && g_clock.started) g_dropped.fetch_add(frame_schedule_dropped(g_previous_flip_slot, g_flip_slot, g_pass_due.load(std::memory_order_relaxed)), std::memory_order_relaxed);
        const FrameDecision d = frame_schedule_next(g_clock, last_slot, now_slot, g_step_slots.load(std::memory_order_relaxed));
        update = d.update;
        slot = d.slot;
        anchor = d.anchor;
        restarted = d.restarted;
        kept = d.update && !d.restarted;
    } else if (enhanced && !paced) {
        const u64 movie = g_movie_seen.exchange(0, std::memory_order_relaxed);
        const u64 previous_movie = g_movie_player.exchange(movie, std::memory_order_relaxed);
        if (movie) {
            // The scene can retire a movie after a fixed number of game steps.
            // Pace those steps by the game's vblank interval while the movie
            // is drawn. Extra renders continue without waiting for a vblank.
            const u64 ticks = guest_cntpct();
            const u64 period = guest_cntfrq() / 60 * g_movie_game_interval.load(std::memory_order_relaxed);
            if (movie != previous_movie || g_movie_clock.period != period) {
                g_movie_clock.due = ticks + period;
                g_movie_clock.period = period;
                g_movie_interpolation_anchor.store(ticks, std::memory_order_relaxed);
                g_movie_interpolation_period.store(period, std::memory_order_relaxed);
                g_movie_interpolation_epoch.store(++g_movie_clock.generation, std::memory_order_release);
            }
            update = ticks >= g_movie_clock.due;
            // Keep ordinary rounding error, but resume at normal speed after a stall.
            if (update) {
                g_movie_clock.due = std::max(g_movie_clock.due + period, ticks + period / 2);
                g_movie_interpolation_anchor.store(g_movie_clock.due - period, std::memory_order_relaxed);
            }
        } else {
            if (previous_movie) g_movie_interpolation_epoch.store(0, std::memory_order_release);
            update = index + 1 >= g_fixed_passes.load(std::memory_order_relaxed);
        }
    }  // else the display clock has not started (no pass has asked for a texture yet): a full pass
    if (restarted) g_restarts.fetch_add(1, std::memory_order_relaxed);
    g_step_ticks.store(kept ? static_cast<u64>(std::llround(g_step_slots.load(std::memory_order_relaxed) / frame_rate_display_hz() * static_cast<double>(guest_cntfrq()))) : 0, std::memory_order_relaxed);
    if (update) {
        // a step is complete: its passes
        if (g_passes_in_step) {
            g_pass_histogram[std::min(g_passes_in_step, kPassHistogram) - 1].fetch_add(1, std::memory_order_relaxed);
            g_pass_sum.fetch_add(g_passes_in_step, std::memory_order_relaxed);
            g_pass_steps.fetch_add(1, std::memory_order_relaxed);
            u32 low = g_pass_min.load(std::memory_order_relaxed), high = g_pass_max.load(std::memory_order_relaxed);
            while (g_passes_in_step < low && !g_pass_min.compare_exchange_weak(low, g_passes_in_step)) {}
            while (g_passes_in_step > high && !g_pass_max.compare_exchange_weak(high, g_passes_in_step)) {}
        }
        g_passes_in_step = 0;
        const u64 step = g_step_number.fetch_add(1, std::memory_order_relaxed) + 1;
        if (step % kCheckpointEvery == 0 && step / kCheckpointEvery < kCheckpoints) g_checkpoint_present[step / kCheckpointEvery].store(g_pass_number.load(std::memory_order_relaxed) + 1, std::memory_order_relaxed);
        g_step_shift = static_cast<double>(slot) - anchor;
        set_pass(true, 0, slot, anchor);
        run_step_begins(step);  // the input script's state for this step (boot.cpp)
    } else {
        // The main loop raises the game's frame counter again before the next pass. Take that one off now: nothing reads the counter in between, as the tasks after the render task are
        // skipped, and the render-only pass then shows the update pass's count.
        g_frame_counter = ld<u32>(g_palette_main + kFrameCounter);
        st<u32>(g_palette_main + kFrameCounter, g_frame_counter - 1);
        set_pass(false, index + 1, slot, anchor);
    }
}

void apply_frame_settings();

void scheduler_task(Context& c, u64 target, GuestFn fn) {
    (void)target;
    const u64 task = c.x[0];
    ++g_calls_since_render;
    if (g_render_only.load(std::memory_order_relaxed) && task != g_render_task) {
        // Render-only pass: the task stays in the loop (a run method that returns false is removed by it). A render task that is gone (the game made another) would leave every pass
        // skipping everything for good: when many more calls than a pass has went by without it, the passes start again from a full one, and the next present names the render task.
        if (g_calls_since_render <= 4 * g_calls_per_pass + 32) {
            c.x[0] = 1;
            g_tasks_skipped.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        g_recoveries.fetch_add(1, std::memory_order_relaxed);
        g_calls_since_render = 0;
        g_clock = FrameStepClock{};
        // The passes without the render task raised the frame counter with no update behind them: this update is the one after the last.
        st<u32>(g_palette_main + kFrameCounter, g_frame_counter + 1);
        g_step_ticks.store(0, std::memory_order_relaxed);
        g_passes_in_step = 0;
        g_step_shift = 0.0;
        if (g_movie_interpolation_epoch.load(std::memory_order_relaxed)) {
            g_movie_interpolation_anchor.store(guest_cntpct(), std::memory_order_relaxed);
            g_movie_interpolation_epoch.store(++g_movie_clock.generation, std::memory_order_release);
        }
        set_pass(true, 0, g_pass_slot.load(std::memory_order_relaxed), static_cast<double>(g_pass_slot.load(std::memory_order_relaxed)));
    }
    if (task == g_render_task && !g_render_only.load(std::memory_order_relaxed)) vk_recorder_wait_previous_pass();
    const u64 before = g_pass_number.load(std::memory_order_relaxed);
    fn(c);
    const bool presented = g_pass_number.load(std::memory_order_relaxed) != before;
    if (presented && task != g_render_task) {  // this task presented: it is the render task
        g_render_task = task;
        g_render_task_changes.fetch_add(1, std::memory_order_relaxed);
    }
    if (task != g_render_task || (!presented && !frame_rate_on())) return;
    pass_finished();
    if (!g_render_only.load(std::memory_order_relaxed)) {
        apply_frame_settings();
        // The next update can overlap the last recording. Bound the
        // overlap at reuse of shared storage or the next render task.
        vk_recorder_begin_update();
    }
}

// r, the step period in display periods, for the game's present interval n
double step_slots_for(u32 game_interval) {
    if (!g_paced.load(std::memory_order_relaxed)) return static_cast<double>(g_fixed_passes.load(std::memory_order_relaxed));
    const double r = static_cast<double>(std::max<u32>(game_interval, 1)) * g_hz.load(std::memory_order_relaxed) / 60.0;
    const double whole = std::round(r);
    return std::fabs(r - whole) < 1e-9 ? whole : r;  // 120 Hz and the interval 2 are exactly 4: the layer's blend is then the whole-pass one bit for bit
}

// For paced playback, follow the existing current-picture path on extra renders.
// Unpaced playback can select a picture on any pass, once its PTS is due.
void movie_reuse_picture(Context& c) {
    g_movie_drawn_pass.store(g_pass_number.load(std::memory_order_relaxed), std::memory_order_relaxed);
    if (g_render_only.load(std::memory_order_relaxed)) c.x[8] = 1;
}

void movie_note_render(Context& c) {
    const u64 player = ld<u64>(c.x[19] + 1560);
    if (player == g_movie_player.load(std::memory_order_relaxed)) {
        g_movie_seen.store(player, std::memory_order_relaxed);
    } else {
        u64 empty = 0;
        g_movie_seen.compare_exchange_strong(empty, player, std::memory_order_relaxed);
    }
}

void movie_unpaced_next_picture(Context& c) {
    if (!c.x[8]) return;
    const u64 first = ld<u64>(c.x[19] + 2848);
    const u32 flags = ld<u32>(first + 32);
    // The decoder's explicit EOS still goes through the original dequeue.
    if (flags != 4 && !movie_picture_due(c.x[19], ld<s64>(first + 24))) c.x[8] = 0;
}

void movie_unpaced_empty_queue(Context& c) { c.x[8] = 1; }

const NvnBuffer* ring_buffer(u64 ring, u32 slot) {
    const u64 storage = ld<u64>(ring + 0x18 + 0x48 * slot);
    return storage ? nvn_object_at<NvnBuffer>(storage) : nullptr;
}

void capture_render_item(Context& c) {
    // Follow the same ring selection and NVN buffer as the address getter at
    // 0x3a3f8c. Visible-list slots move when a preceding decal is culled.
    const u64 ring = c.x[22] + 0x1090;
    const auto* buffer = ring_buffer(ring, ld<u32>(ring));
    g_decal_owner = buffer ? buffer->decal_owner.load(std::memory_order_relaxed) : 0;
}

void capture_visible_instance(Context& c) {
    if (!g_instance_buffer || c.x[20] != g_instance_buffer->pool->memory + g_instance_buffer->offset) return;
    const u32 slot = ld<u32>(c.x[19] + 0x628);
    if (slot == g_instance_buffer->visible_instances.size() && slot < 512)
        g_instance_buffer->visible_instances.push_back(static_cast<u32>((c.x[26] - 0x50) / 0xb0));
}

void capture_sprite_instances(Context& c) {
    auto* buffer = g_instance_buffer;
    g_instance_buffer = nullptr;
    if (!buffer || c.x[24] != buffer->pool->memory + buffer->offset) return;
    // The writer appends the two lists in this order. x26 and x21 point
    // just past the last source index in each list, including empty lists.
    const u64 opaque = ld<u64>(c.sp + 0x28), translucent = ld<u64>(c.sp + 0x20);
    const u64 opaque_bytes = c.x[26] - opaque, translucent_bytes = c.x[21] - translucent;
    if (opaque_bytes % sizeof(u32) || translucent_bytes % sizeof(u32)) return;
    const u64 count = opaque_bytes / sizeof(u32) + translucent_bytes / sizeof(u32);
    if (!count || count > kSpriteInstanceCapacity) return;
    auto& ids = buffer->visible_instances;
    ids.reserve(count);
    for (u64 p = opaque; p < c.x[26]; p += sizeof(u32)) ids.push_back(ld<u32>(p));
    for (u64 p = translucent; p < c.x[21]; p += sizeof(u32)) ids.push_back(ld<u32>(p));
    buffer->sprite_owner = ld<u64>(c.x[28] + 0xa18);
}

void configure_rate(double hz) {
    if (!(hz > static_cast<double>(kFrameRateBase)) || hz > static_cast<double>(kFrameRateMax)) hz = static_cast<double>(kFrameRateBase);
    const bool enhanced = hz > kFrameRateBase, paced = frame_rate_paced();
    g_hz.store(hz);
    g_nominal_passes.store(frame_rate_fixed_passes(hz));
    // In the throughput benchmark each presentation includes a complete
    // game update. Keep the selected display preset and its renderer.
    g_fixed_passes.store(g_benchmark_updates ? 1u : frame_rate_fixed_passes(hz));
    g_interpolate.store(g_allow_interpolation && enhanced);
    g_step_slots.store(enhanced ? step_slots_for(2) : 1.0);
    g_movie_clock.period = 0;
    g_movie_seen.store(0, std::memory_order_relaxed);
    g_movie_player.store(0, std::memory_order_relaxed);
    g_movie_game_interval.store(2, std::memory_order_relaxed);
    g_movie_interpolation_epoch.store(0, std::memory_order_relaxed);
    const bool sample = frame_rate_interpolating();
    patch_point_set(patch_point_index("render_item_uniform"), sample ? &capture_render_item : nullptr);
    patch_point_set(patch_point_index("visible_instance_written"), sample ? &capture_visible_instance : nullptr);
    patch_point_set(patch_point_index("sprite_instance_lists"), sample ? &capture_sprite_instances : nullptr);
    // The foliage render task scrolls a persistent texture, damps it, adds
    // the queued contacts and ages them. Only a game update advances it.
    const PatchCondition repeat = [] { return g_render_only.load(std::memory_order_relaxed); };
    patch_branch_set(patch_point_index("foliage_update"), enhanced ? repeat : nullptr);
    patch_branch_set(patch_point_index("foliage_age_contacts"), enhanced ? repeat : nullptr);
    patch_point_set(patch_point_index("movie_check_reuse"), !enhanced ? nullptr : paced ? &movie_reuse_picture : &movie_note_render);
    patch_point_set(patch_point_index("movie_draw_current"), enhanced && paced ? &movie_reuse_picture : nullptr);
    patch_point_set(patch_point_index("movie_unpaced_next_picture"), enhanced && !paced ? &movie_unpaced_next_picture : nullptr);
    patch_point_set(patch_point_index("movie_unpaced_empty_queue"), enhanced && !paced ? &movie_unpaced_empty_queue : nullptr);
    text_speed_install();
}

void apply_frame_settings() {
    if (!g_requested_hz.load() && !g_requested_scale.load().sixths) return;
    vk_recorder_drain_other();
    const double hz = g_requested_hz.exchange(0);
    const RenderScale scale = g_requested_scale.exchange(RenderScale{0});
    const bool rate_changed = hz && hz != frame_rate_display_hz();
    const bool switch_ring = rate_changed && frame_rate_on() != (hz > kFrameRateBase);
    if (!nvn_reconfigure_display(rate_changed, switch_ring, scale)) return;
    if (rate_changed) configure_rate(hz);
    // The display has a fresh epoch. Keep the game step and present counts monotonic.
    g_clock = {};
    g_step_shift = 0;
    g_step_ticks.store(0, std::memory_order_relaxed);
    g_previous_flip_slot = g_flip_slot = 0;
    const u64 slot = frame_rate_paced() ? 1 : frame_rate_pass_number();
    set_pass(true, 0, slot, static_cast<double>(slot));
}

}  // namespace

void frame_rate_install(double hz, bool interpolate, bool paced, bool live, bool benchmark_updates) {
    g_scheduled = live || hz > kFrameRateBase;
    g_benchmark_updates = benchmark_updates;
    g_allow_interpolation = g_scheduled && interpolate;
    g_paced.store(paced);
    const u64 base = guest_module_base("main");
    g_uniform_main = g_allow_interpolation ? base : 0;
    g_palette_main = g_scheduled ? base : 0;
    configure_rate(hz);
    if (base && g_scheduled) dispatch_set_site_hook(base + kMainLoopTaskCall, &scheduler_task);
}

bool frame_rate_scheduled() { return g_scheduled; }
bool frame_rate_supports_interpolation() { return g_allow_interpolation; }
void frame_rate_request(double hz) { g_requested_hz.store(hz); }
void resolution_scale_request(RenderScale scale) { g_requested_scale.store(scale); }

u64 frame_rate_decal_upload_owner(const Context& c) {
    // The writer walks the source model's 0xe0-byte decal records in x22.
    // Only visible records get a slot. BufferMap returns that slot's storage.
    return g_uniform_main && c.x[30] - g_uniform_main == 0x3a0c74 ? c.x[22] : 0;
}

void frame_rate_buffer_upload(const Context& c, NvnBuffer& buffer) {
    // The scratch allocator at 0x1e7350 rotates and resets a whole arena.
    // It can contain c8 bindings from the preceding submission.
    if (g_palette_main && c.x[30] - g_palette_main == 0x1e73c4) vk_recorder_wait_previous_pass();
    // The skeleton writer at main 0x1fc244 maps its selected slot before
    // writing the new matrices. This is also the last chance to read a pose
    // the game is about to replace in-place.
    if (g_palette_main && c.x[30] - g_palette_main == 0x1fc27c) {
        const u64 skeleton = c.x[19], records = ld<u64>(skeleton + 64), resource = ld<u64>(skeleton);
        const u32 slots = ld<u8>(skeleton + 10), selected = static_cast<u32>(c.x[20]);
        const u64 bytes = ld<u64>(skeleton + 72);
        if (!records || !resource || selected >= slots || !bytes || bytes > buffer.size ||
            bytes != 48u * (ld<u16>(resource + 58) + ld<u16>(resource + 60))) return;
        const auto slot_at = [&](u32 index) {
            const u64 storage = ld<u64>(records + 0x48 * u64{index} + 8);
            return storage ? nvn_object_at<NvnBuffer>(storage) : nullptr;
        };
        const auto* first = slot_at(0);
        if (!first || slot_at(selected) != &buffer || !buffer.pool->cpu_visible || buffer.pool->virtual_pool) return;
        const u64 step = frame_rate_step_number();
        const std::lock_guard lock(buffer.pool->pose_lock);
        if (buffer.palette_step != step || buffer.palette_owner != first->id || buffer.palette_bytes != bytes) {
            // The previous pass can still be selecting either palette
            // slot. Preserve its two endpoints before the native write.
            if (buffer.palette_bytes && vk_recorder_update_pending()) {
                buffer.saved_step = buffer.palette_step;
                buffer.saved_owner = buffer.palette_owner;
                const auto* words = reinterpret_cast<const u32*>(buffer.pool->memory + buffer.offset);
                buffer.saved_palette.assign(words, words + buffer.palette_bytes / sizeof(u32));
                buffer.saved_previous.swap(buffer.previous_palette);
            }
            const bool reused = buffer.palette_owner == first->id && buffer.palette_step + 1 == step;
            const auto* previous = reused ? &buffer : slot_at(selected ? selected - 1 : slots - 1);
            buffer.previous_palette.clear();
            if (frame_rate_interpolating() && previous && previous->palette_owner == first->id &&
                previous->palette_bytes == bytes && previous->palette_step + 1 == step) {
                const auto* words = reinterpret_cast<const u32*>(previous->pool->memory + previous->offset);
                buffer.previous_palette.assign(words, words + bytes / sizeof(u32));
            }
            buffer.palette_step = step;
            buffer.palette_bytes = bytes;
            buffer.palette_owner = first->id;
            buffer.pool->pose_buffers[buffer.offset] = &buffer;
        }
        return;
    }
    const u64 caller = c.x[30] - g_uniform_main;
    if (g_uniform_main && (caller == 0x941e14 || caller == 0x389588)) {
        buffer.visible_instances.clear();
        if (caller == 0x389588) buffer.visible_instances.reserve(512);
        buffer.sprite_owner = 0;
        g_instance_buffer = &buffer;
        return;
    }
    if (!g_palette_main || c.x[30] - g_palette_main != 0x1f5d10) return;
    if (ld<u8>(c.x[19] + 0xf) == 1) vk_recorder_wait_previous_pass();
    if (!buffer.shape_uniform && buffer.size >= 0x100) {
        const std::lock_guard lock(buffer.pool->pose_lock);
        buffer.shape_uniform = true;
        buffer.pool->pose_buffers[buffer.offset] = &buffer;
    }
    if (!g_uniform_main) return;
    // ShapeObj::CalcBlock writes the first three rows of x21, transposed,
    // into the selected record. The model alternates its two slots at 0x265570.
    const u64 shape = c.x[19], records = ld<u64>(shape + 0x20), selected = c.x[20];
    const u32 slots = ld<u8>(shape + 0xf);
    if (!records || !slots || slots > 2 || (selected != records && !(slots == 2 && selected == records + 0x48))) return;
    const u64 previous_record = slots == 1 || selected != records ? records : records + 0x48;
    const u64 storage = ld<u64>(previous_record + 8);
    const auto* other = storage ? nvn_object_at<NvnBuffer>(storage) : nullptr;
    const u64 step = frame_rate_step_number();
    if (step != buffer.pose_step) {
        buffer.has_previous_pose = other && other->pose_step && other->pose_step + 1 == step;
        if (buffer.has_previous_pose) buffer.pose.previous = other->pose.current;
    }
    for (u32 r = 0; r < 3; ++r)
        for (u32 col = 0; col < 4; ++col)
            buffer.pose.current[4 * r + col] = ld<u32>(c.x[21] + 16 * col + 4 * r);
    buffer.pose_step = step;
}

bool frame_rate_shape_binding(const Context& c, u64& owner, ShapePose& pose) {
    if (!g_uniform_main || c.x[30] - g_uniform_main != 0x26672c || c.x[4] != 0x100) return false;
    const u64 shape = ld<u64>(c.x[23] + 0x640) + 0x70 * u64{static_cast<u32>(c.x[19])};
    const u32 slot = ld<u32>(c.x[23] + 0x840);
    const u64 records = ld<u64>(shape + 0x20);
    if (!records || slot >= ld<u8>(shape + 0xf)) return false;
    const u64 storage = ld<u64>(records + 0x48 * slot + 8);
    const auto* buffer = storage ? nvn_object_at<NvnBuffer>(storage) : nullptr;
    if (!buffer || !buffer->pose_step || buffer->pool->gpu_base + buffer->offset != c.x[3]) return false;
    const u64 first_storage = ld<u64>(records + 8);
    const auto* first = first_storage ? nvn_object_at<NvnBuffer>(first_storage) : nullptr;
    if (!first) return false;
    owner = first->id;
    pose.current = buffer->pose.current;
    pose.previous = buffer->has_previous_pose && frame_rate_step_number() - buffer->pose_step <= 1 ? buffer->pose.previous : pose.current;
    return true;
}

std::span<const u32> frame_rate_instance_binding(const Context& c, u64& owner) {
    if (!g_uniform_main || !frame_rate_interpolating()) return {};
    const u64 caller = c.x[30] - g_uniform_main;
    u64 batch;
    switch (caller) {
        case 0x943138: case 0x9437a8: case 0x943b50: {
            if (c.x[2] != 9 || c.x[4] != kSpriteBankWords * sizeof(u32)) return {};
            batch = caller == 0x9437a8 ? c.x[21] : c.x[23];
            const u64 ring = ld<u64>(batch + 8);
            if (!ring) return {};
            const u32 slot = ld<u32>(ring);
            if (slot > 1) return {};
            const auto* buffer = ring_buffer(ring, slot);
            if (!buffer || !buffer->sprite_owner || buffer->pool->gpu_base + buffer->offset != c.x[3] ||
                buffer->visible_instances.size() != ld<u32>(batch + 0x48)) return {};
            owner = buffer->sprite_owner;
            return buffer->visible_instances;
        }
        case 0x389c8c: case 0x389ca4: case 0x389ce4: case 0x389cfc: batch = c.x[20]; break;
        case 0x389de8: case 0x389e00: case 0x389e40: case 0x389e58: batch = c.x[22]; break;
        default: return {};
    }
    const u32 matrix_slot = ld<u32>(batch + 0x640), parameter_slot = ld<u32>(batch + 0x6e0);
    if (matrix_slot > 1 || parameter_slot > 1) return {};
    const auto* matrices = ring_buffer(batch + 0x640, matrix_slot);
    const auto* bound = c.x[2] == 9 ? matrices : ring_buffer(batch + 0x6e0, parameter_slot);
    if (!matrices || !bound || bound->pool->gpu_base + bound->offset != c.x[3] ||
        matrices->visible_instances.size() != ld<u32>(batch + 0x628)) return {};
    const auto* first = ring_buffer(batch + 0x640, 0);
    if (!first) return {};
    owner = first->id;
    return matrices->visible_instances;
}

u64 frame_rate_model_owner(const Context& c) {
    if (!g_uniform_main || !frame_rate_interpolating()) return 0;
    if (static_cast<u32>(c.x[1]) == 1) return c.x[30] - g_uniform_main == 0x3a3fdc ? g_decal_owner : 0;
    switch (c.x[30] - g_uniform_main) {
        case 0x26672c:  // main 0x2665c8 keeps the model in x23 and its part index in w19 across the call to model vtable slot 168
            return c.x[23] ^ (u64{static_cast<u32>(c.x[19])} * 0x9e3779b97f4a7c15ull);
        case 0x3a3fc0:  // the decal's vertex c10 bind precedes its pixel c10 bind
            return g_decal_owner;
        case 0x1d95dc:  // main 0x1d9594 selects a rotating buffer from the object in x21
            return c.x[21];
        case 0x9e8254:  // main 0x9e8200 selects the uniform ring of the object in x25
            return c.x[25];
        default:
            return 0;
    }
}

bool frame_rate_on() { return g_hz.load(std::memory_order_relaxed) > static_cast<double>(kFrameRateBase); }
bool frame_rate_paced() { return t_view ? t_view->paced : g_paced.load(std::memory_order_relaxed); }
double frame_rate_display_hz() { return g_hz.load(std::memory_order_relaxed); }
u32 frame_rate_hz() { return static_cast<u32>(std::lround(g_hz.load(std::memory_order_relaxed))); }
u32 frame_rate_passes() { return g_nominal_passes.load(std::memory_order_relaxed); }
bool frame_rate_interpolating() { return t_view ? t_view->interpolating : g_interpolate.load(std::memory_order_relaxed); }
u64 frame_rate_step_number() {
    if (t_view) return t_view->step_number;
    return g_scheduled ? g_step_number.load(std::memory_order_relaxed) : g_pass_number.load(std::memory_order_relaxed) + 1;
}
u64 GameStepTime::advance(u64 now, u64 step_ticks) {
    time = !started ? now : time + (step_ticks ? step_ticks : now - measured);
    started = true;
    measured = now;
    return time;
}
u64 frame_rate_step_ticks() { return g_step_ticks.load(std::memory_order_relaxed); }
bool frame_rate_is_time_task(const Context& c) {
    static const u64 main_base = guest_module_base("main");
    return main_base && c.x[30] == main_base + kTimeTaskReturn;
}
u64 frame_rate_pass_number() { return t_view ? t_view->pass_number : g_pass_number.load(std::memory_order_relaxed); }
u32 frame_rate_pass_index() { return t_view ? t_view->pass_index : g_index.load(std::memory_order_relaxed); }
u64 frame_rate_flip_slot_of(u64 pass) { return g_flip_log[pass % kFlipLog].load(std::memory_order_relaxed); }

u64 frame_rate_pass_expected_slot() {
    if (t_view) return t_view->expected_slot;
    const u64 planned = frame_rate_pass_slot();
    u64 now_slot = 0, last_slot = 0;
    if (!g_paced.load(std::memory_order_relaxed) || !nvn_display_clock(now_slot, last_slot)) return planned;
    return std::max({planned, now_slot + 1, last_slot + 1});
}

u64 frame_rate_pass_slot() {
    if (t_view) return t_view->pass_slot;
    return g_paced.load(std::memory_order_relaxed) ? g_pass_slot.load(std::memory_order_relaxed) : g_pass_number.load(std::memory_order_relaxed);
}
double frame_rate_pass_anchor() {
    if (t_view) return t_view->pass_anchor;
    return g_paced.load(std::memory_order_relaxed) ? g_pass_anchor.load(std::memory_order_relaxed) : static_cast<double>(g_pass_number.load(std::memory_order_relaxed));
}
double frame_rate_step_slots() { return t_view ? t_view->step_slots : g_step_slots.load(std::memory_order_relaxed); }
double frame_rate_display_period_ns() {
    if (t_view) return t_view->display_period_ns;
    return g_paced.load(std::memory_order_relaxed) && frame_rate_on() ? nvn_display_slot_seconds() * 1e9 : 1.0;
}
double frame_rate_step_period_ns() { return frame_rate_step_slots() * frame_rate_display_period_ns(); }

double frame_rate_step_fraction_at(double sample, bool movie_clock) {
    if (movie_clock) {
        const double anchor = t_view ? double(t_view->movie_anchor) : double(g_movie_interpolation_anchor.load(std::memory_order_relaxed));
        const double period = t_view ? double(t_view->movie_period) : double(g_movie_interpolation_period.load(std::memory_order_relaxed));
        return std::clamp((sample - anchor) / period, 0.0, 1.0);
    }
    const double elapsed = sample - (t_view ? t_view->update_anchor : g_update_anchor.load(std::memory_order_relaxed)) + 1.0;
    return std::clamp(elapsed / frame_rate_step_slots(), 0.0, 1.0);
}

double frame_rate_step_fraction() {
    const bool movie = frame_rate_movie_interpolation_epoch() != 0;
    const double movie_sample = t_view ? double(t_view->movie_sample_tick) : double(guest_cntpct());
    return frame_rate_step_fraction_at(movie ? movie_sample : double(frame_rate_pass_expected_slot()), movie);
}

u64 frame_rate_movie_interpolation_epoch() { return t_view ? t_view->movie_epoch : g_movie_interpolation_epoch.load(std::memory_order_acquire); }

static FrameMovieInterpolationTime movie_interpolation_time(u64 sampled, u64 scheduled, u64 period, bool update) {
    return {sampled, update ? std::min(sampled, scheduled) : sampled, period};
}

FrameMovieInterpolationTime frame_rate_movie_interpolation_time() {
    if (t_view) return movie_interpolation_time(t_view->movie_sample_tick, t_view->movie_anchor, t_view->movie_period, t_view->pass_index == 0);
    return movie_interpolation_time(guest_cntpct(), g_movie_interpolation_anchor.load(std::memory_order_relaxed), g_movie_interpolation_period.load(std::memory_order_relaxed), frame_rate_pass_index() == 0);
}

FramePassView frame_rate_pass_view() {
    FramePassView v;
    v.pass_number = frame_rate_pass_number();
    v.step_number = frame_rate_step_number();
    v.pass_index = frame_rate_pass_index();
    v.pass_slot = frame_rate_pass_slot();
    v.expected_slot = frame_rate_pass_expected_slot();
    v.pass_anchor = frame_rate_pass_anchor();
    v.step_slots = frame_rate_step_slots();
    v.update_anchor = g_update_anchor.load(std::memory_order_relaxed);
    v.display_period_ns = frame_rate_display_period_ns();
    v.interpolating = frame_rate_interpolating();
    v.paced = frame_rate_paced();
    v.movie_epoch = frame_rate_movie_interpolation_epoch();
    v.movie_drawn = g_movie_drawn_pass.load(std::memory_order_relaxed) == v.pass_number;
    if (v.movie_epoch) {  // (the sample is the guest clock now: what a movie pass reads when it begins)
        v.movie_anchor = g_movie_interpolation_anchor.load(std::memory_order_relaxed);
        v.movie_period = g_movie_interpolation_period.load(std::memory_order_relaxed);
        v.movie_sample_tick = guest_cntpct();
    }
    return v;
}

void frame_rate_set_pass_view(const FramePassView* view) { t_view = view; }

void frame_rate_note_present(u64 slot, u32 game_interval) {
    const u64 number = g_pass_number.fetch_add(1, std::memory_order_relaxed);
    if (!g_scheduled) return;
    const s64 now = now_ns();
    if (!g_first_present_ns.load(std::memory_order_relaxed)) g_first_present_ns.store(now);
    g_last_present_ns.store(now, std::memory_order_relaxed);
    bump_second(g_presents_by_second, now);
    ++g_presents_in_run;
    if (!frame_rate_on()) return;
    g_flip_log[number % kFlipLog].store(slot, std::memory_order_relaxed);
    g_step_slots.store(step_slots_for(game_interval), std::memory_order_relaxed);
    if (!g_paced.load(std::memory_order_relaxed)) {
        g_movie_game_interval.store(std::max(game_interval, 1u), std::memory_order_relaxed);
        return;
    }
    g_previous_flip_slot = g_flip_slot;
    g_flip_slot = slot;
    if (number > 0) {
        if (slot > g_pass_slot.load(std::memory_order_relaxed)) g_late_passes.fetch_add(1, std::memory_order_relaxed);  // the planned slot had passed when the pass presented
        if (slot > g_previous_flip_slot + 1) g_slots_without_frame.fetch_add(slot - g_previous_flip_slot - 1, std::memory_order_relaxed);
        if (slot > g_previous_flip_slot) g_gap_histogram[std::min<u64>(slot - g_previous_flip_slot, kGapBuckets - 1)].fetch_add(1, std::memory_order_relaxed);
    }
}

void frame_rate_report(JsonWriter& json) {
    if (!frame_rate_on()) return;
    const double display_ms = frame_rate_display_period_ns() / 1e6, step_ms = frame_rate_step_period_ns() / 1e6;
    const s64 first = g_first_present_ns.load(), last = g_last_present_ns.load();
    const double seconds = last > first ? static_cast<double>(last - first) / 1e9 : 0.0;
    const u64 presents = g_pass_number.load(), steps = g_steps.load();
    json.key("frame_rate").begin_object();
    json.field("hz", frame_rate_display_hz()).field("paced", g_paced.load()).field("interpolation", frame_rate_interpolating()).field("nominal_passes_per_step", frame_rate_passes());
    json.field("benchmark_updates", g_benchmark_updates);
    json.field("display_period_ms", display_ms).field("step_period_ms", step_ms).field("step_slots", frame_rate_step_slots());
    json.field("game_frame_counter", g_palette_main ? ld<u32>(g_palette_main + kFrameCounter) : 0u);  // the main loop's: it counts from the start of the loop, a few passes before the first present
    json.field("presents", presents).field("steps", steps).field("render_only_passes", g_render_only_passes.load()).field("seconds_first_to_last_present", seconds);
    json.field("steps_per_second", seconds > 0 ? static_cast<double>(steps) / seconds : 0.0).field("presents_per_second", seconds > 0 ? static_cast<double>(presents) / seconds : 0.0);
    json.key("passes_per_step").begin_object();
    const u64 counted = g_pass_steps.load();
    json.field("mean", counted ? static_cast<double>(g_pass_sum.load()) / static_cast<double>(counted) : 0.0).field("min", counted ? g_pass_min.load() : 0u).field("max", g_pass_max.load()).field("steps_counted", counted);
    json.key("histogram").begin_array();
    for (u32 i = 0; i < kPassHistogram; ++i) json.value(g_pass_histogram[i].load());
    json.end_array().end_object();
    json.field("render_only_dropped", g_dropped.load()).field("due_restarts", g_restarts.load()).field("late_passes", g_late_passes.load()).field("slots_without_a_new_frame", g_slots_without_frame.load());
    {  // what the screen sees: the slots between consecutive flips (1: a frame in every slot; 2: one slot without a new frame, ...), whole run, loads included
        u64 gaps = 0;
        for (u32 i = 0; i < kGapBuckets; ++i) gaps += g_gap_histogram[i].load();
        auto percentile = [&](double q) {
            u64 seen = 0;
            for (u32 i = 1; i < kGapBuckets; ++i) {
                seen += g_gap_histogram[i].load();
                if (static_cast<double>(seen) > q * static_cast<double>(gaps)) return i;
            }
            return kGapBuckets - 1;
        };
        u32 largest = 0;
        for (u32 i = 1; i < kGapBuckets; ++i)
            if (g_gap_histogram[i].load()) largest = i;
        json.key("flip_gaps").begin_object().field("flips", gaps).field("median_slots", percentile(0.5)).field("p95_slots", percentile(0.95)).field("p99_slots", percentile(0.99)).field("max_slots", largest);
        json.field("median_ms", percentile(0.5) * display_ms).field("p95_ms", percentile(0.95) * display_ms).field("p99_ms", percentile(0.99) * display_ms).field("max_ms", largest * display_ms);
        json.field("share_in_one_slot", gaps ? static_cast<double>(g_gap_histogram[1].load()) / static_cast<double>(gaps) : 0.0);
        json.key("histogram").begin_array();  // [i]: flips i slots after the one before (the last: that many or more)
        for (u32 i = 1; i < kGapBuckets; ++i) json.value(g_gap_histogram[i].load());
        json.end_array().end_object();
    }
    json.field("task_runs_skipped", g_tasks_skipped.load()).field("render_task_changes", g_render_task_changes.load()).field("recoveries", g_recoveries.load());
    json.field("render_runs_without_a_present", g_runs_without_present.load()).field("presents_beyond_one_per_render_run", g_extra_presents.load());
    json.key("present_of_every_50th_step").begin_array();  // [step, the present (counted from 1) its update pass makes]
    for (u32 i = 1; i < kCheckpoints; ++i)
        if (const u64 present = g_checkpoint_present[i].load()) json.begin_array().value(i * kCheckpointEvery).value(present).end_array();
    json.end_array();
    const u32 buckets = std::min<u32>(kSecondBuckets, static_cast<u32>(seconds));
    json.key("steps_per_second_by_second").begin_array();
    for (u32 i = 0; i < buckets; ++i) json.value(static_cast<u64>(g_steps_by_second[i].load()));
    json.end_array();
    json.key("presents_per_second_by_second").begin_array();
    for (u32 i = 0; i < buckets; ++i) json.value(static_cast<u64>(g_presents_by_second[i].load()));
    json.end_array();
    nvn_flip_readiness_report(json);  // when the flips' GPU work completed against the start of their slots (nvn_window.h)
    json.end_object();
}

// ---- the self-test --------------------------------------------------------------------------------------------------------------------------------------------------------------

namespace {

// A model of the pipeline the scheduler runs in: the game presents a pass at `now`, the window flips it at max(the slot after now, the slot after the last flip), the game waits before it
// renders until fewer than `depth` presents are queued and not yet flipped (the flip ring's queue, nvn_window.cpp: 2 by default; the game's own two textures were a depth of 1), and a
// pass takes `update_ms` before it asks for the texture (the update tasks: only update passes) and `render_ms` after.
struct SimPhase {
    double seconds, update_ms, render_ms;
};
struct SimResult {
    std::vector<u32> passes_per_step;       // of the steps that completed
    std::vector<u32> steps_per_second;      // by second of simulated time
    std::vector<double> step_seconds;       // the time each update pass flipped at
    std::vector<std::pair<double, bool>> updates;  // when each update pass began (ms), and whether its step kept the step clock's rhythm
    u64 restarts = 0, passes = 0, steps = 0;
    double elapsed = 0;
};

SimResult simulate(double hz, u32 game_interval, const std::vector<SimPhase>& phases, u32 depth = 2) {
    const double period_ms = 1000.0 / hz, step_slots = static_cast<double>(game_interval) * hz / 60.0;
    FrameStepClock clock;
    SimResult out;
    double now = 0, end = 0, phase_end = 0;
    for (const SimPhase& p : phases) end += p.seconds * 1000.0;
    u64 last_slot = 0;
    std::vector<double> flip_ms;  // when each present flips
    bool update = true, kept = false;
    u32 in_step = 0;
    size_t phase = 0;
    u32 seed = 12345;
    phase_end = phases[0].seconds * 1000.0;
    while (now < end) {
        while (phase + 1 < phases.size() && now >= phase_end) phase_end += phases[++phase].seconds * 1000.0;
        seed = seed * 1103515245u + 12345u;
        const double jitter = (static_cast<double>((seed >> 16) & 0x7fff) / 32767.0 - 0.5) * 0.1;  // +-5% on every pass
        if (update) out.updates.emplace_back(now, kept);
        double asks = now + (update ? phases[phase].update_ms : 0.0);
        const size_t k = flip_ms.size();
        if (k >= depth) asks = std::max(asks, flip_ms[k - depth]);  // the flip `depth` presents ago has happened: fewer than `depth` are queued
        now = asks + phases[phase].render_ms * (1.0 + jitter);
        const u64 now_slot = static_cast<u64>(std::floor(now / period_ms));
        last_slot = std::max(now_slot + 1, last_slot + 1);
        flip_ms.push_back(static_cast<double>(last_slot) * period_ms);
        ++in_step;
        ++out.passes;
        if (update) {
            ++out.steps;
            const size_t second = static_cast<size_t>(flip_ms.back() / 1000.0);
            if (out.steps_per_second.size() <= second) out.steps_per_second.resize(second + 1, 0);
            ++out.steps_per_second[second];
            out.step_seconds.push_back(flip_ms.back() / 1000.0);
        }
        const FrameDecision d = frame_schedule_next(clock, last_slot, now_slot, step_slots);
        out.restarts += d.restarted;
        if (d.update) {
            if (out.steps > 1) out.passes_per_step.push_back(in_step);  // the first step is the start-up: it has no earlier due time to be measured against
            in_step = 0;
        }
        update = d.update;
        kept = d.update && !d.restarted;
    }
    out.elapsed = now / 1000.0;
    return out;
}

// steps per second over the whole seconds from `from` to `to` (simulated time)
double steps_per_second(const SimResult& r, size_t from, size_t to) {
    u64 total = 0;
    for (size_t s = from; s < to && s < r.steps_per_second.size(); ++s) total += r.steps_per_second[s];
    return to > from ? static_cast<double>(total) / static_cast<double>(to - from) : 0.0;
}

double mean_of(const std::vector<u32>& v) {
    double sum = 0;
    for (const u32 x : v) sum += x;
    return v.empty() ? 0.0 : sum / static_cast<double>(v.size());
}

// The time step the game makes of the time since its last one (main 0x2e7768 to 0x2e77f8): 60ths of a second, 2 to 4.
u32 game_time_step(u64 ticks) { return static_cast<u32>(std::clamp<long>(std::lround(static_cast<double>(ticks) * 60.0 / static_cast<double>(guest_cntfrq())), 2, 4)); }

}  // namespace

void frame_rate_selftest(const std::function<void(std::string_view, bool)>& check) {
    check("frame rate: 30 to 360 whole Hz are the rates run takes (30 is off), nothing else", frame_rate_valid(30) && frame_rate_valid(31) && frame_rate_valid(144) && frame_rate_valid(165) && frame_rate_valid(360) && !frame_rate_valid(0) && !frame_rate_valid(29) &&
                                                                                                !frame_rate_valid(361));
    check("frame rate: match display is the display's own rate from 31 to 360 Hz (59.94 stays 59.94), and 60 when it is unknown or 30 or less",
          frame_rate_match_display(59.94) == 59.94 && frame_rate_match_display(143.98) == 143.98 && frame_rate_match_display(240.0) == 240.0 && frame_rate_match_display(31.0) == 31.0 && frame_rate_match_display(500.0) == 360.0 &&
              frame_rate_match_display(0.0) == 60.0 && frame_rate_match_display(30.0) == 60.0 && frame_rate_match_display(29.97) == 60.0 && frame_rate_match_display(std::nan("")) == 60.0 && frame_rate_match_display(-5.0) == 60.0);
    check("frame rate: without a display clock a step has round(hz / 30) passes (at least 1)", frame_rate_fixed_passes(60) == 2 && frame_rate_fixed_passes(120) == 4 && frame_rate_fixed_passes(144) == 5 && frame_rate_fixed_passes(165) == 6 &&
                                                                                                   frame_rate_fixed_passes(360) == 12 && frame_rate_fixed_passes(31) == 1);
    {
        const u64 step = guest_cntfrq() / 30, due = 10 * guest_cntfrq();
        bool guest_time_used = true;
        for (const u64 scale : {1u, 2u}) {
            const auto sample = [&](u64 host_us, bool update) {
                return movie_interpolation_time(due + host_us * scale * guest_cntfrq() / 1'000'000, due, step, update);
            };
            const FrameMovieInterpolationTime update = sample(2'000 / scale, true);
            const FrameMovieInterpolationTime early = sample(8'500 / scale, false), late = sample(19'500 / scale, false), end = sample(34'000 / scale, false);
            guest_time_used &= update.anchor_tick == due && update.step_ticks == step && early.anchor_tick == early.sample_tick &&
                               update.sample_tick < early.sample_tick && early.sample_tick < late.sample_tick && late.sample_tick < end.sample_tick &&
                               (early.sample_tick - due) * 1000 == step * 255 && (late.sample_tick - due) * 1000 == step * 585 && end.sample_tick - due >= step;
        }
        check("frame rate scheduler: irregular movie renders keep their guest-time interpolation phase at normal and double speed", guest_time_used);
    }
    {  // the rule by hand: 120 Hz (r = 4) with the first pass flipping at slot 10
        FrameStepClock clock;
        const FrameDecision a = frame_schedule_next(clock, 10, 8, 4.0), b = frame_schedule_next(clock, 11, 9, 4.0), c = frame_schedule_next(clock, 12, 10, 4.0), d = frame_schedule_next(clock, 13, 11, 4.0);
        check("frame rate scheduler: at 120 Hz a step has 4 passes: slots 11 to 13 are render-only, slot 14 is the update, due 4 slots after the first pass's flip",
              !a.update && a.slot == 11 && !b.update && b.slot == 12 && !c.update && c.slot == 13 && d.update && d.slot == 14 && !d.restarted && d.anchor == 14.0 && clock.due == 18.0);
        // the slot after now wins when the flip is behind: a machine that was late for 3 slots
        FrameStepClock late;
        frame_schedule_next(late, 10, 8, 4.0);
        const FrameDecision l = frame_schedule_next(late, 11, 20, 4.0);
        check("frame rate scheduler: the planned slot is the slot after now when the last flip is behind it; an update more than a step period late restarts the due time from its slot",
              l.update && l.slot == 21 && l.restarted && l.anchor == 21.0 && late.due == 25.0);
        FrameStepClock edge;
        frame_schedule_next(edge, 10, 8, 4.0);  // due 14
        const FrameDecision m = frame_schedule_next(edge, 17, 12, 4.0);
        check("frame rate scheduler: an update that is late by less than a step period keeps the due time's rhythm (it is not a restart)", m.update && m.slot == 18 && !m.restarted && m.anchor == 14.0 && edge.due == 18.0);
        check("frame rate scheduler: the slots a render-only pass was due in and the machine missed (before the due time only)", frame_schedule_dropped(10, 14, 20.0) == 3 && frame_schedule_dropped(10, 11, 20.0) == 0 && frame_schedule_dropped(10, 30, 14.0) == 3 &&
                                                                                                                         frame_schedule_dropped(10, 14, 12.0) == 1 && frame_schedule_dropped(10, 14, 5.0) == 0);
    }
    // the pipeline model: fast passes
    {
        std::string failures;
        for (const double hz : {60.0, 120.0, 144.0, 165.0, 240.0, 360.0}) {
            const SimResult r = simulate(hz, 2, {{40, 0.5, 0.5}});
            const double steps = steps_per_second(r, 2, 38), mean = mean_of(r.passes_per_step);
            u32 low = 99, high = 0;
            for (const u32 p : r.passes_per_step) {
                low = std::min(low, p);
                high = std::max(high, p);
            }
            const u32 expect_low = static_cast<u32>(std::floor(hz / 30.0)), expect_high = static_cast<u32>(std::ceil(hz / 30.0));
            if (std::fabs(steps - 30.0) > 0.05 || std::fabs(mean - hz / 30.0) > 0.01 || low != expect_low || high != expect_high || r.restarts != 0) failures += std::format(" {} Hz: {:.3f} steps/s, {:.3f} passes per step ({} to {}), {} restarts;", hz, steps, mean, low, high, r.restarts);
        }
        check(std::format("frame rate scheduler: with fast passes 60, 120, 144, 165, 240 and 360 Hz give 30.0 steps per second and hz/30 passes per step on average (144 Hz: 4 and 5; 165 Hz: 5 and 6; no restarts){}", failures), failures.empty());
        const SimResult r144 = simulate(144.0, 2, {{20, 0.5, 0.5}});
        u32 fours = 0, fives = 0, others = 0;
        for (const u32 p : r144.passes_per_step) (p == 4 ? fours : p == 5 ? fives : others) += 1;
        check("frame rate scheduler: at 144 Hz the steps have 4 or 5 passes, in the proportion 1 to 4 (4.8 on average)", others == 0 && fours > 0 && std::fabs(static_cast<double>(fives) / static_cast<double>(fours) - 4.0) < 0.1);
    }
    // slow passes: a machine that cannot make every slot keeps the steps and drops the render-only passes
    {
        std::string failures;
        for (const auto& [hz, update_ms, render_ms] : {std::tuple{120.0, 0.0, 12.0}, std::tuple{144.0, 0.0, 12.0}, std::tuple{120.0, 4.0, 9.0}, std::tuple{240.0, 4.0, 9.0}, std::tuple{60.0, 4.0, 9.0}}) {
            const SimResult r = simulate(hz, 2, {{40, update_ms, render_ms}});
            const double steps = steps_per_second(r, 2, 38), mean = mean_of(r.passes_per_step);
            if (std::fabs(steps - 30.0) > 0.1 || r.restarts != 0 || (hz > 60.0 && !(mean < hz / 30.0 - 0.3)) || mean < 1.0) failures += std::format(" {} Hz, passes of {}+{} ms: {:.3f} steps/s, {:.2f} passes per step, {} restarts;", hz, update_ms, render_ms, steps, mean, r.restarts);
        }
        check(std::format("frame rate scheduler: passes too slow for the display (12 ms at 120 and 144 Hz, 4+9 ms) keep the game at 30.0 steps per second with fewer passes per step and no restarts{}", failures), failures.empty());
    }
    // the flip ring's queue (nvn_window.cpp): a deeper queue changes nothing the rule decides on (the planned slot is the slot after the last queued flip), the game still steps 30 times a
    // second, and passes that the machine can make in a slot but not in the update pass's longer time are dropped less often the deeper the queue is
    {
        std::string failures;
        double mean[4] = {};
        for (const u32 depth : {1u, 2u, 3u}) {
            for (const double hz : {120.0, 144.0, 165.0}) {
                const SimResult fast = simulate(hz, 2, {{40, 0.5, 0.5}}, depth);
                if (std::fabs(steps_per_second(fast, 2, 38) - 30.0) > 0.05 || std::fabs(mean_of(fast.passes_per_step) - hz / 30.0) > 0.01 || fast.restarts != 0) failures += std::format(" depth {} at {} Hz with fast passes: {:.3f} steps/s, {:.3f} passes per step;", depth, hz, steps_per_second(fast, 2, 38), mean_of(fast.passes_per_step));
            }
            const SimResult busy = simulate(144.0, 2, {{40, 5.0, 5.5}}, depth);  // an update pass of 10.5 ms among render-only passes of 5.5 (the slot is 6.94)
            mean[depth] = mean_of(busy.passes_per_step);
            if (std::fabs(steps_per_second(busy, 2, 38) - 30.0) > 0.1 || busy.restarts != 0) failures += std::format(" depth {} with update passes of 10.5 ms: {:.3f} steps/s, {} restarts;", depth, steps_per_second(busy, 2, 38), busy.restarts);
        }
        check(std::format("frame rate scheduler: with the flip ring's queue 1, 2 and 3 deep the game keeps 30.0 steps per second at 120, 144 and 165 Hz (fast passes: hz/30 passes per step, no restarts), and an update pass longer than a slot loses fewer passes the deeper the queue (passes per step {:.2f}, {:.2f}, {:.2f} of 4.8){}", mean[1], mean[2], mean[3], failures),
              failures.empty() && mean[2] >= mean[1] && mean[3] >= mean[2]);
    }
    // an update and its render longer than a step: the game slows (to one step per update + render), the due time restarts, and a return to fast passes makes no burst of steps
    {
        const SimResult r = simulate(120.0, 2, {{10, 0.5, 0.5}, {10, 25.0, 15.0}, {10, 0.5, 0.5}});
        const double before = steps_per_second(r, 2, 9), slow = steps_per_second(r, 12, 19), after = steps_per_second(r, 22, 29);
        u32 busiest = 0;
        for (size_t s = 8; s < r.steps_per_second.size(); ++s) busiest = std::max(busiest, r.steps_per_second[s]);
        check(std::format("frame rate scheduler: an update and render longer than a step slow the steps ({:.1f} per second for 40 ms of work, 30.0 before, {:.1f} after) and restart the due time, with no burst afterwards (at most {} in any second)", slow, after, busiest),
              std::fabs(before - 30.0) < 0.1 && slow > 24.0 && slow < 26.0 && r.restarts > 0 && std::fabs(after - 30.0) < 0.1 && busiest <= 31);
    }
    {
        std::string apart;
        const bool together = vk_interp_selftest(apart);
        check(std::format("frame interpolation: a uniform and a model's pose follow one motion together from 50 to 240 Hz, stalls included{}", apart), together);
    }
    {
        std::string wrong;
        const bool right = vk_interp_depth_selftest(wrong);
        check(std::format("frame interpolation: depth reads back as the right distance in every pass while the near plane moves{}", wrong), right);
    }
    {  // the game's own time step: 2 at every rate while the machine keeps up, and the time the game counts stays the measured time
        const u64 step = guest_cntfrq() / 30;
        std::string failures;
        u32 measured_wrong = 0;
        for (const double hz : {40.0, 48.0, 50.0, 59.94, 60.0, 70.0, 72.0, 75.0, 95.0, 100.0, 144.0, 165.0, 240.0, 360.0}) {
            const SimResult r = simulate(hz, 2, {{40, 4.0, 3.0}});
            GameStepTime clock;
            u64 last = 0, first = 0, now = 0, wrong = 0;
            for (size_t i = 0; i < r.updates.size(); ++i) {
                const u64 before = now;
                now = static_cast<u64>(r.updates[i].first / 1000.0 * static_cast<double>(guest_cntfrq()));
                const u64 time = clock.advance(now, r.updates[i].second ? step : 0);
                if (i > 1) {
                    wrong += game_time_step(time - last) != 2;
                    measured_wrong += hz == 70.0 && game_time_step(now - before) != 2;
                } else first = now;
                last = time;
            }
            if (wrong || std::fabs(static_cast<double>(last) - static_cast<double>(now)) > 2.0 * static_cast<double>(step) || now - first < 38 * guest_cntfrq()) failures += std::format(" {} Hz: {} steps not 2, {} ticks off the measured time;", hz, wrong, static_cast<s64>(last - now));
        }
        check(std::format("frame rate: the game's time step is 2 60ths at every display rate from 40 to 360 Hz, and its clock stays with the measured time (at 70 Hz the measured time alone gives 3 in {} steps){}", measured_wrong, failures), failures.empty() && measured_wrong > 100);
        // measured steps (30 Hz), kept ones, a restart and measured ones again: the clock only moves on, by what each step is worth; without kept steps it is the measured time
        GameStepTime clock, plain;
        bool same = true, smooth = true;
        u64 now = 1000, last = clock.advance(now, 0);
        plain.advance(now, 0);
        for (u32 i = 0; i < 400; ++i) {
            const bool on = i >= 100 && i < 300, restart = i == 200;
            const u64 elapsed = restart ? 5 * step : step + (i % 2 ? step / 4 : 0) - (i % 2 ? 0 : step / 4);
            now += elapsed;
            const u64 time = clock.advance(now, on && !restart ? step : 0);
            smooth &= time - last == (on && !restart ? step : elapsed);
            last = time;
            same &= plain.advance(now, 0) == now;
        }
        check("frame rate: the game's clock does not jump when the rate changes live, takes the measured time when the due time restarts, and is the measured time itself at 30 Hz", smooth && same && last > now - step && last < now + step);
    }
    {  // the game's present interval sets the step period
        const SimResult a = simulate(144.0, 2, {{20, 0.5, 0.5}}), b = simulate(144.0, 1, {{20, 0.5, 0.5}});
        check("frame rate scheduler: the game's present interval sets the step period (interval 1 at 144 Hz is 2.4 slots, 60 steps per second)", std::fabs(steps_per_second(a, 2, 18) - 30.0) < 0.1 && std::fabs(steps_per_second(b, 2, 18) - 60.0) < 0.2);
    }
}

}  // namespace ttyd
