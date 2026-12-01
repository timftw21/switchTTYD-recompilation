// The frame-rate enhancement's passes (frame_rate.h): R render passes per game step, by hooking the call of the game's main loop that runs each task.
//
// Facts (knowledge/README.md, "The update/draw split"): the main loop main 0x2e6d5c runs about 30 tasks per pass in priority order through their run method (vtable slot 2), the call at
// main 0x2e6e54. One of them is the render task (main 0x30dcac through the wrapper main 0x2e7428): it acquires the window texture, builds and submits the frame and presents. A pass of
// only that task draws the state again and has no effect on the game's logic.
//
// The order is cyclic: [tasks before the render task] [render task] [tasks after it]. The pass counter advances when the render task presents, so a step is the tasks that follow one
// step's render task, the tasks before the next one and then that render task; the R-1 render-only passes come right after it. Every task still runs once per step, in its own order.

#include "graphics/frame_rate.h"

#include <algorithm>
#include <atomic>

#include "cpu/dispatch_hook.h"

namespace ttyd {

namespace {

constexpr u64 kMainLoopTaskCall = 0x2e6e54;  // main: the indirect call of each task's run method

std::atomic<u32> g_hz{kFrameRateBase}, g_passes{1}, g_index{0};
std::atomic<bool> g_interpolate{false};
std::atomic<u64> g_pass_number{0};           // presents so far: the number of the pass being recorded until it presents
std::atomic<u64> g_steps{0}, g_render_only_passes{0}, g_tasks_skipped{0}, g_render_task_changes{0}, g_phase_mismatches{0}, g_recoveries{0};
u64 g_render_task = 0;                       // the task whose run presented last (the guest's main thread only, as the rest)
u64 g_calls_since_render = 0, g_calls_per_pass = 0;  // task calls since the render task last ran, and between its last two runs (about 30: every task of the loop is visited once a pass)

void scheduler_task(Context& c, u64 target, GuestFn fn) {
    (void)target;
    const u64 task = c.x[0];
    u32 index = g_index.load(std::memory_order_relaxed);
    ++g_calls_since_render;
    if (index != 0 && task != g_render_task) {
        // Render-only pass: the task stays in the loop (a run method that returns false is removed by it). A render task that is gone (the game made another) would leave every pass
        // skipping everything for good: when many more calls than a pass has went by without it, the passes start again from a full one, and the next present names the render task.
        if (g_calls_since_render <= 4 * g_calls_per_pass + 32) {
            c.x[0] = 1;
            g_tasks_skipped.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        g_recoveries.fetch_add(1, std::memory_order_relaxed);
        g_calls_since_render = 0;
        g_index.store(index = 0, std::memory_order_relaxed);
    }
    const u64 before = g_pass_number.load(std::memory_order_relaxed);
    fn(c);
    if (g_pass_number.load(std::memory_order_relaxed) != before && task != g_render_task) {  // this task presented: it is the render task
        g_render_task = task;
        g_render_task_changes.fetch_add(1, std::memory_order_relaxed);
    }
    if (task != g_render_task) return;
    // The render task has run, presenting or not: the next pass is the one after it in the step.
    g_calls_per_pass = g_calls_since_render;
    g_calls_since_render = 0;
    if (index == 0) g_steps.fetch_add(1, std::memory_order_relaxed);
    else g_render_only_passes.fetch_add(1, std::memory_order_relaxed);
    g_index.store((index + 1) % g_passes.load(std::memory_order_relaxed), std::memory_order_relaxed);
}

}  // namespace

bool frame_rate_valid(u32 hz) { return hz >= kFrameRateBase && hz % kFrameRateBase == 0 && hz / kFrameRateBase <= kFrameRateMaxPasses; }

void frame_rate_install(u32 hz, bool interpolate) {
    if (!frame_rate_valid(hz)) hz = kFrameRateBase;
    g_hz.store(hz);
    g_passes.store(hz / kFrameRateBase);
    g_interpolate.store(interpolate && hz > kFrameRateBase);
    g_index.store(0);
    if (hz == kFrameRateBase) return;
    const u64 base = guest_module_base("main");
    if (base) dispatch_set_site_hook(base + kMainLoopTaskCall, &scheduler_task);
}

u32 frame_rate_hz() { return g_hz.load(std::memory_order_relaxed); }
u32 frame_rate_passes() { return g_passes.load(std::memory_order_relaxed); }
bool frame_rate_interpolating() { return g_interpolate.load(std::memory_order_relaxed); }
u64 frame_rate_pass_number() { return g_pass_number.load(std::memory_order_relaxed); }
u32 frame_rate_pass_index() { return g_index.load(std::memory_order_relaxed); }

void frame_rate_note_present() {
    const u64 number = g_pass_number.fetch_add(1, std::memory_order_relaxed);
    // The pass index the API gives must be the number's place in its step: a present made outside the render task's run would break it, and is counted
    const u32 passes = g_passes.load(std::memory_order_relaxed);
    if (passes > 1 && number % passes != g_index.load(std::memory_order_relaxed)) g_phase_mismatches.fetch_add(1, std::memory_order_relaxed);
}

void frame_rate_report(JsonWriter& json) {
    if (frame_rate_hz() == kFrameRateBase) return;
    json.key("frame_rate").begin_object();
    json.field("hz", frame_rate_hz()).field("passes_per_step", frame_rate_passes()).field("interpolation", frame_rate_interpolating());
    json.field("presents", g_pass_number.load()).field("steps", g_steps.load()).field("render_only_passes", g_render_only_passes.load()).field("task_runs_skipped", g_tasks_skipped.load());
    json.field("render_task_changes", g_render_task_changes.load()).field("recoveries", g_recoveries.load()).field("phase_mismatches", g_phase_mismatches.load()).end_object();
}

}  // namespace ttyd
