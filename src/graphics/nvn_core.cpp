// The NVN front end's start and report: ties the files of src/graphics together.

#include <print>

#include "cpu/dispatch.h"
#include "diagnostics/crash_ring.h"
#include "graphics/nvn_internal.h"
#include "graphics/capture.h"
#include "graphics/nvn_objects.h"
#include "graphics/nvn_programs.h"
#include "graphics/frame_rate.h"
#include "graphics/nvn_census.h"
#include "graphics/nvn_window.h"
#include "graphics/vk_device.h"
#include "graphics/vk_diag.h"
#include "graphics/vk_dump.h"
#include "graphics/vk_framecap.h"
#include "graphics/vk_gpu_timing.h"
#include "graphics/vk_lifetime.h"
#include "graphics/vk_draw.h"
#include "graphics/vk_png.h"
#include "graphics/vk_queue.h"
#include "graphics/vk_recorder.h"
#include "graphics/vk_shaders.h"
#include "graphics/vk_smaa.h"
#include "graphics/vk_texture.h"

namespace ttyd {

u64 guest_cntpct();  // cpu/runtime.cpp: CNTPCT_EL0, 19.2 MHz from the host clock

const char* nvn_kind_name(NvnKind kind) {
    static const char* const names[] = {"device", "queue", "memory_pool", "buffer", "texture", "texture_pool", "sampler", "sampler_pool", "program", "sync", "event", "window", "command_buffer"};
    return static_cast<size_t>(kind) < static_cast<size_t>(NvnKind::Count) ? names[static_cast<size_t>(kind)] : "?";
}

NvnRegistry& nvn_registry() {
    static NvnRegistry registry;
    return registry;
}

void nvn_register_object(NvnHeader& object, u64 storage) {
    NvnRegistry& registry = nvn_registry();
    std::lock_guard lock(registry.lock);
    object.id = static_cast<u32>(++registry.created[static_cast<size_t>(object.kind)]);
    object.storage = storage;
}

void nvn_unregister_object(NvnHeader& object) {
    NvnRegistry& registry = nvn_registry();
    std::lock_guard lock(registry.lock);
    ++registry.finalized[static_cast<size_t>(object.kind)];
}

namespace {
NvnOptions g_options;
u64 g_gpu_start_ticks = 0;
}  // namespace

const NvnOptions& nvn_options() { return g_options; }

// The guest's own clock, in nanoseconds since nvn_start (CNTPCT_EL0 runs at 19.2 MHz).
u64 nvn_gpu_time_ns() { return (guest_cntpct() - g_gpu_start_ticks) * 625 / 12; }  // 1e9 / 19.2e6 = 625 / 12

void nvn_start(const NvnOptions& options) {
    g_options = options;
    // Referencing each file's link function keeps its registrars in the static library.
    nvn_link_device();
    nvn_link_memory();
    nvn_link_texture();
    nvn_link_commands();
    nvn_link_command_defs();
    nvn_link_queue();
    nvn_link_window();
    nvn_link_program();
    nvn_link_state();
    nvn_install_entries();
    nvn_display_start(options.paced);
    capture_start(options);
    vk_gpu_split_configure(options.gpu_split_first, options.gpu_split_next);
    vk_recorder_configure(options);  // the recording thread (vk_recorder.h): whether the run records on a thread of its own with the frame-rate enhancement
    // Crash forensics: the file that outlives a process that dies (diagnostics/crash_ring.h). Before the device exists, so that a death in the driver's own start is on record.
    if (!options.crash_file.empty() && !crash_ring_start(options.crash_file)) std::fprintf(stderr, "run: the crash forensics file %s could not be made; going on without it\n", display(options.crash_file).c_str());
    // The one back end: Vulkan 1.3 on the discrete GPU, headless. A machine that lacks anything it needs stops here, with one message that lists it all.
    vk_init(options);
    vk_texture_init();
    vk_draw_init();
    vk_image_passes_init();
    vk_smaa_start(options);          // the anti-aliasing enhancement: the game's FXAA stages, the SMAA passes and their lookup textures
    vk_framecap_init();
    vk_diag_gpu_sync_start(options);  // run --gpu-sync (off by default)
    vk_lifetime_start(options);       // run --lifetime-check (off by default)
    vk_draw_start(options);           // run --check-recording (off by default)
    if (options.fake_display_ms) nvn_fake_display_start(options.fake_display_ms);  // run --fake-display (off by default): after the display clock started
    if (options.gpu_frame_timing) {   // run --gpu-frame-timing (off by default)
        vk_gpu_frame_timing_enable(true);
        if (!vk_gpu_timing_supported()) std::fprintf(stderr, "run: --gpu-frame-timing needs timestamps and host query reset on the queue family; going on without it\n");
    }
    if (!options.selftest && !options.shader_dir.empty()) {  // the game's translated stages: what `ttyd-tool shader --translate` wrote (a self-test has no game shaders)
        std::string why;
        // --shader-guard: the stages translated with the hang guard (`shader --translate --hang-guard <n>`), and the flag buffer their push constants point at
        vk_diag_guard_start(options.shader_guard);
        if (!vk_shaders_load(options.shader_guard ? options.shader_guard_dir : options.shader_dir, options.shader_guard, why)) fail("shader preparation: {}", why);
    }
    if (!options.screenshots.empty() || options.screenshot_every || !options.screenshot_steps.empty()) {
        std::error_code ignored;
        fs::remove_all(options.screenshot_dir, ignored);  // the files of an earlier run would be mistaken for this one's
        vk_png_start(options.screenshot_dir);
    }
    if (options.dump_targets) vk_dump_start(options.dump_targets, options.dump_dir);
    g_gpu_start_ticks = guest_cntpct();
}


// The totals by kind over the whole run: how many objects of each kind were created and finalized.
void nvn_objects_report(JsonWriter& json) {
    NvnRegistry& registry = nvn_registry();
    std::lock_guard lock(registry.lock);
    json.key("objects").begin_object();
    for (size_t k = 0; k < static_cast<size_t>(NvnKind::Count); ++k) {
        json.key(nvn_kind_name(static_cast<NvnKind>(k))).begin_object().field("created", registry.created[k]).field("finalized", registry.finalized[k]);
        json.field("alive", registry.created[k] - registry.finalized[k]).end_object();
    }
    json.end_object();
}
void nvn_report(JsonWriter& json) {
    if (vk_ready()) vk_drain();  // everything submitted has completed and its screenshots are written before the report lists them
    json.key("nvn").begin_object();
    capture_snapshot();
    json.field("frames_presented", capture_frames()).field("flips", nvn_display_flips()).field("late_flips", nvn_display_late_flips());
    if (nvn_options().present_interval) json.field("present_interval_forced", nvn_options().present_interval);
    nvn_display_report(json);
    frame_rate_report(json);  // the frame-rate enhancement's passes (only when it is on)
    if (frame_rate_scheduled()) {  // (a 30 Hz run's report keeps the shape it had)
        vk_recorder_report(json);  // the recording thread: what it ran and what the game's threads waited for it
        nvn_sync_wait_report(json);  // the nvnSyncWait calls that blocked, by sync
    }
    json.key("diagnostics").begin_object().field("counters_zero", nvn_options().zero_counters).field("deepest_call_commands_nesting", nvn_deepest_call());
    nvn_zeroed_counter_report(json);
    json.end_object();
    nvn_table_report(json);
    nvn_census_report(json);  // the NVN calls of each present of the performance capture's window, by entry point and thread (nothing without a window)
    nvn_device_report(json);
    nvn_objects_report(json);
    nvn_address_space_report(json);
    vk_lifetime_report(json);
    capture_report(json);
    nvn_shader_matches_report(json);
    if (vk_ready()) vk_queue_report(json);
    json.end_object();
    if (vk_ready()) vk_report(json);
    // the report is whole: the forensics file says the run got this far (a file without this line, or with an UNHANDLED or DEVICE_LOST line, belongs to a run that died)
    crash_ring_end(std::format("clean end: the run wrote its report after {} presents and {} commands noted\n", capture_frames(), vk_diag_commands_noted()).c_str());
}

u64 nvn_present_count() { return capture_frames(); }

u64 nvn_vram_use_bytes() { return vk_ready() ? vk_vram_use().used : 0; }
u64 nvn_scaled_vram_bytes() { return vk_scale_stats().bytes_live.load(std::memory_order_relaxed); }

}  // namespace ttyd
