#pragma once
// NVN on a headless back end (DESIGN.txt sections 3, 4 and 8): what the rest of the program sees of src/graphics.
//
// The game draws through nn::gfx, which main links statically and which calls NVN through function pointers. It loads them by name:
// nvnBootstrapLoader("nvnDeviceGetProcAddress"), then nvnDeviceGetProcAddress(device, name) for each of the console's 534 names.
// Both are native here, and every name has a native entry at a fixed address (cpu/service_entries.h), so the SDK's own driver
// code, and with it nvdrv, is never reached. An entry without an implementation stops the run when it is called.
//
// Command buffers hold commands in a compact encoding of our own. A queue's submit walks them (nvn_commands.cpp) and the one back end,
// Vulkan 1.3 on the discrete GPU (vk_*.cpp), translates them into command buffers: clears, copies, fills and updates execute on the GPU,
// fences and reports are written in order by each queue's completion thread, and draws and dispatches are counted but not rendered until the
// shader translator exists (step 4 M3, M4). Every present writes a frame summary (data/local/captures/<run>/frame-NNNNNN.json), which
// only observes, and the window texture can be written as a PNG (--screenshots).

#include <functional>
#include <string>
#include <vector>

#include "common/file.h"
#include "common/json.h"
#include "graphics/anti_aliasing.h"
#include "graphics/render_scale.h"

namespace ttyd {

// Summary: a JSON file per presented frame (the run default). Full: also the command streams. Off: nothing is built or written, the presents are only counted (play).
enum class CaptureMode : u8 { Summary, Full, Off };

struct NvnOptions {
    u32 frames = 1;                  // stop after this many presents (run --frames)
    CaptureMode capture = CaptureMode::Summary;
    fs::path capture_dir;            // data/local/captures/<run>
    u64 (*host_memory_available)() = nullptr;  // remaining run budget for sizing capture readbacks
    std::function<bool(u32, u32)> shader_progress;  // before boot, on the window thread; false cancels preparation
    fs::path shader_files;           // knowledge/shader_files.tsv (the BNSH files step 1 found)
    fs::path romfs_root;             // data/local/romfs
    bool paced = true;               // wait for the 60 Hz virtual vblank (the run's default)
    bool faster_loading = false;     // overlap initial GPU pool uploads with loading the next asset
    u32 present_interval = 0;        // run --present-interval (an experiment for higher frame rates, never in accuracy runs): the window flips at this interval whatever the game set; 0: the game's
    bool zero_counters = false;      // run --counters zero: counters that count rendering read 0 (a diagnostic; the default is to stop the run)
    bool selftest = false;           // a self-test runs instead of the game: its draws have no program to draw with, so they are counted and not executed
    fs::path shader_dir;             // data/local/shaders: the translated stages (index.tsv and <hash>.spv) the draws use
    bool vk_validation = false;      // run --vk-validation: the Khronos validation layer, its messages counted in the run report
    // run --vk-validation core|sync|gpu-av (bare = core): which part of the layer is on, set through VK_EXT_layer_settings (vk_device.cpp). core: the layer's standard checks (object
    // lifetime, state, SPIR-V); sync: synchronization validation only; gpu-av: GPU-assisted validation only (descriptor indexing and buffer device address bounds, in instrumented
    // shaders). Empty with vk_validation on means core.
    std::string vk_validation_mode;
    // run --gpu-sync submit|command (vk_diag.h): wait for the GPU after every submit, or after every draw and dispatch, with a short limit, and stop naming the command that did
    // not finish before the driver resets. gpu_sync_from: the first present the waiting starts at (earlier presents run as usual); gpu_sync_timeout_ms the limit.
    // Submit: every submit is waited for. Command: also every draw and dispatch ends its command buffer and is waited for. BeforeDispatch and AfterDispatch: a submit is waited for, and a
    // dispatch is preceded (or followed) by a command buffer end and a wait, draws are not: they tell whether a dispatch that follows the work of rendering scopes is the trigger.
    enum class GpuSync : u8 { Off, Submit, Command, BeforeDispatch, AfterDispatch };
    GpuSync gpu_sync = GpuSync::Off;
    u32 gpu_sync_from = 0;
    u32 gpu_sync_timeout_ms = 500;
    // run --trace-commands <from>[-<to>] [--trace-stage <hash prefix>] (vk_diag.h): every draw and dispatch of those presents (of the stages whose hash starts with the prefix) is written, with the
    // buffers and textures it binds and the first bytes of its uniform buffers, to data/local/reports/command-trace.txt. 0: off.
    u32 trace_from = 0, trace_to = 0;
    u32 trace_step_from = 0, trace_step_to = 0;            // run --trace-steps <from>[-<to>]: the same, for the presents of those game steps (frame_rate.h: the step is a present with the enhancement off)
    std::vector<std::pair<u32, u32>> screenshot_steps;      // run --screenshot-steps 100,1150-1166: a screenshot of every present of those game steps (ranges, inclusive)
    std::string trace_stage;
    // run --lifetime-check [stop|count] (vk_lifetime.h): every finalized object is recorded dead and the real destruction of its GPU side is delayed; a later use stops the run by name
    // (stop) or is counted in the report (count). 0 off, 1 stop, 2 count.
    u32 lifetime_check = 0;
    // run --nv-diagnostics: VK_NV_device_diagnostics_config with the checkpoint-related flags (an evaluation: the driver's own crash tracking, without NVIDIA's Aftermath library).
    bool nv_diagnostics = false;
    bool robust_images = true;       // run --robust-images on|off: robustImageAccess2 when the device has it (off to measure its cost)
    bool breadcrumbs = false;        // run --breadcrumbs: the GPU breadcrumbs (VK_AMD_buffer_marker, vk_diag.h) in a headless run, as in play: to measure what play pays for them
    // run --recording-thread on|off (the frame-rate enhancement only; default on, as in play): the walk of the game's command streams and its translation to Vulkan run on a thread of their own
    // (vk_recorder.h), so the game's main thread keeps only the game's work. Off: the game's thread records, as at 30 Hz. The run also records on the game's thread whatever this says when it
    // asks for something that needs the walk in the game's order: a frame summary (--capture summary|full), --trace-commands, --trace-steps, --dump-targets, --texture-survey, --gpu-sync,
    // --probe, --guest-scan and --guest-peek.
    bool recording_thread = true;
    bool recorder_priority_above = true;  // run --recorder-priority above|normal: the recording thread runs at THREAD_PRIORITY_ABOVE_NORMAL (Windows; no effect elsewhere)
    // The GPU split (the frame-rate enhancement only; run --gpu-split <first>[:<next>]|off, vk_queue.h vk_gpu_split_configure): the open command buffer of a submit is handed to the GPU at a rendering
    // scope's end once it holds `next` draws and dispatches (the first one of a submit: `first`), so the GPU runs the first part of a pass while the rest is recorded. 0: off.
    u32 gpu_split_first = 24, gpu_split_next = 128;
    u32 flip_queue = 3;              // run --flip-queue <1..4> (the frame-rate enhancement only): how many presents the game may have queued and not yet flipped when it starts a pass (nvn_window.cpp: the flip ring). 1 is the pacing of the game's own two textures
    u32 anisotropic_filtering = 0;   // run --anisotropic-filtering <0|2|4|8|16> (the enhancement only): the level the run starts at (vk_draw.h, nvn_enums.h effective_anisotropy); 0: the game's own anisotropy everywhere
    AntiAliasing anti_aliasing = AntiAliasing::GameFxaa;  // run --anti-aliasing (the enhancement only): what replaces the game's own FXAA pass at the start (graphics/anti_aliasing.h, vk_smaa.h)
    RenderScale resolution_scale;      // physical pixels per guest texel for screen-sized render targets
    u32 fake_display_ms = 0;         // run --fake-display <ms> (headless): a stand-in for ttyd's display thread that holds each flipped frame until the next flip and this long after (nvn_window.h); 0: off
    bool gpu_frame_timing = false;   // run --gpu-frame-timing: two timestamps around each command buffer (not around every command), the GPU time of a frame without the per-command barriers of the performance capture (vk_gpu_timing.h)
    bool check_recording = false;    // run --check-recording: every shortcut of the recording is checked against the work it replaces (vk_draw.h)
    // run --shader-guard <blocks>: a diagnostic, never on in accuracy runs. Every stage is the one translated with a hang guard (shader --translate --hang-guard <blocks>, written to
    // shader_guard_dir): an invocation that has run that many blocks sets a flag in a host-visible buffer and ends, so a loop that never ends is a reported stage and not a hung
    // GPU. The flag is checked after every submit and stops the run naming the stage.
    u32 shader_guard = 0;
    fs::path shader_guard_dir;       // data/local/shaders-guard
    std::vector<u32> screenshots;    // run --screenshots 1,60,246: the presents whose window texture is written as a PNG (sorted)
    u32 screenshot_every = 0;        // run --screenshot-every K: every K-th present too
    fs::path screenshot_dir;         // data/local/runs/latest/frames
    u32 dump_targets = 0;            // run --dump-targets <present>: every image a pass wrote in that present's work, as a PNG preview and statistics (vk_dump.h); 0: off
    fs::path dump_dir;               // data/local/runs/latest/targets
    // run --probe <stage>:<address>:<register>: the pixel stage whose hash starts with `probe_stage` is prepared from the installed game files before boot with the probe of shader_translate.h
    // after the instruction at the address the disassembly (ttyd-tool inspect --shader) prints; the stage's colour output 0 is then four registers from there. A diagnostic.
    std::string probe_stage;
    u32 probe_address = 0, probe_register = 0;
    u32 dump_pixel_x = ~0u, dump_pixel_y = 0;  // run --dump-pixel x,y: with --dump-targets, every dump also lists the values of the texel (x, y) of the image's memory (row 0 is the bottom of the picture)
    bool debug_flip_front_face = false;  // run --debug-flip-front-face: the opposite winding is the front face (a diagnostic, never in an accuracy run)
    bool debug_float_targets = false;// run --debug-float-targets: NVN format 61 (RGB10A2) is a half-float image, to see values past 1 (a diagnostic, never in an accuracy run)
    bool dump_draws = false;        // run --dump-draws (with --dump-targets): the rendering scope ends after every draw, so every draw's result is dumped
    fs::path crash_file;             // data/local/reports/crash-forensics.bin: the memory-mapped file that outlives a process that dies (diagnostics/crash_ring.h); empty: none
    // ttyd (play): the instance extensions the window's surface needs (SDL's list) and whether the device gets VK_KHR_swapchain and a queue of its own for the display thread. Left empty
    // and false, as in every headless run, the device is exactly the one the headless checks were made on.
    std::vector<std::string> instance_extensions;
    bool present = false;
};

// Registers the service entries and resets the graphics state. Called once, before the guest starts.
void nvn_start(const NvnOptions& options);
// The run ended: closes the capture files and writes the NVN section of the report.
void nvn_report(JsonWriter& json);
// Presents seen so far.
u64 nvn_present_count();
// The process's device-local (VRAM) memory in use now, bytes (VK_EXT_memory_budget's heap usage through VMA; 0 before Vulkan starts). On Windows it counts toward the
// process's private bytes, so the host memory of a run is private bytes minus this.
u64 nvn_vram_use_bytes();
// The video memory the scaled images of the internal-resolution enhancement hold now, bytes (0 with the enhancement off): part of nvn_vram_use_bytes, and what the run's VRAM limit is raised by.
u64 nvn_scaled_vram_bytes();

// The ways the run ends in the graphics layer, raised from a guest thread by nvn_queue.cpp (boot.cpp implements it).
[[noreturn]] void run_end_frames_done(u64 frames);
// A frame was presented (the number so far): the run's input script moves on to the state for the next one (boot.cpp).
void run_presented(u64 presents);
// With the frame-rate enhancement on, game step `step` (1 is the first) is about to run: its update pass was chosen (graphics/frame_rate.cpp). The run's input script counts steps
// then, not presents (boot.cpp).
void run_step_begins(u64 step);

}  // namespace ttyd
