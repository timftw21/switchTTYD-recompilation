// The NVN front end's start and report: ties the files of src/graphics together.

#include <print>

#include "cpu/dispatch.h"
#include "graphics/nvn_internal.h"
#include "graphics/capture.h"
#include "graphics/nvn_objects.h"
#include "graphics/nvn_programs.h"
#include "graphics/nvn_window.h"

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
    g_gpu_start_ticks = guest_cntpct();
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
    json.key("nvn").begin_object();
    capture_snapshot();
    json.field("frames_presented", capture_frames()).field("flips", nvn_display_flips());
    json.key("diagnostics").begin_object().field("counters_zero", nvn_options().zero_counters).field("deepest_call_commands_nesting", nvn_deepest_call());
    nvn_zeroed_counter_report(json);
    json.end_object();
    nvn_table_report(json);
    nvn_device_report(json);
    nvn_objects_report(json);
    capture_report(json);
    nvn_shader_matches_report(json);
    json.end_object();
}

u64 nvn_present_count() { return capture_frames(); }

}  // namespace ttyd
