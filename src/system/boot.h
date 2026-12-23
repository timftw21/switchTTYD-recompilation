#pragma once
// ttyd-tool run (headless game runs, DESIGN.txt section 8) and ttyd-tool boot (the boot plan).
//
//   run --headless [--seconds N]   starts the process the way the console does, until the first stop, the guest's ExitProcess
//                                   or N seconds of wall time (default 30). Exit 0 when the run ends at an IPC call or an
//                                   unbound native binding (the expected end while the bindings are being written) or at a
//                                   clean ExitProcess; 1 for any other end; 2 usage; 3 internal error.
//   boot --plan                     static analysis only: what the boot path reaches and which nn:: functions lead to IPC.

#include <string>
#include <utility>
#include <vector>

#include "install/install.h"
#include "graphics/anti_aliasing.h"
#include "system/aspect_ratio.h"
#include "system/text_speed.h"

namespace ttyd {

// The window side of ttyd's play mode (src/ui/play_host.cpp), which runs the same start as `run --headless` with a window, audio and a controller. The coordinator below calls it on the
// main thread (the thread that owns the window and its events), except `stopping`, which may come from the thread that ended the run. A headless run has no host.
struct PlayHost {
    virtual ~PlayHost() = default;
    // Before the graphics start: the Vulkan instance extensions the window's surface needs.
    virtual std::vector<std::string> instance_extensions() = 0;
    // After the Vulkan device exists: the surface, the swap chain, the display thread and the overlay.
    virtual void graphics_ready() = 0;
    virtual bool shader_progress(u32, u32) { return true; }
    // Just before the game's main thread starts: the audio output (bind_audio.cpp's sink) and the controller.
    virtual void game_starting() = 0;
    // Every 5 ms from the coordinator: the window's events, the controller and the overlay's requests. False once the player has closed the window.
    virtual bool pump() = 0;
    // After pump said false, every 1 ms while the game finishes a save it is writing (5 s at most): only the window's events. False ends the wait: the player asked to close again, or an import has
    // replaced the save.
    virtual bool pump_closing() { return true; }
    // The run is ending: stops the display thread and the audio, and writes the host's own numbers into the run report (inside an object the caller opened).
    virtual void stopping(JsonWriter& report) = 0;
    // After pump said false: whether the player asked to restart the game rather than closed the window (the report's end says which).
    virtual bool restarting() const { return false; }
    // Last, once the run report is written and just before the process ends (on the thread that ends the run): a restart starts the game again here.
    virtual void exiting() {}
};

struct RunOptions {
    std::vector<std::string> mods;  // extracted packages, lowest priority first
    bool headless = false;
    PlayHost* host = nullptr;  // ttyd: play with a window (headless is then false; seconds 0 means no time limit)
    u32 seconds = 30;
    bool trace_svc = false;  // every supervisor call into the guest log (opt in)
    std::string selftest;    // a kernel-layer check instead of the game (selftest.cpp)

    // The platform the game runs on (system/platform_config.h); the defaults are a docked console set to en-US.
    std::string language;    // --language <code>: the system language, e.g. ja, en-GB, es-419
    bool handheld = false;   // --handheld: Joy-Cons attached instead of docked
    std::string clock;       // --clock <ISO time>: freezes the wall clock, e.g. 2026-01-02T03:04:05Z or ...+09:00
    bool random = false;     // --random: host cryptographic random instead of the fixed seed
    std::string save;        // --save <dir>: a console save to copy into the run's save directory first
    u32 frames = 1;          // --frames <n>: stop after n presents (exit 0, reason frames_done); --until first-present is --frames 1
    u32 frame_rate = 30;       // --frame-rate <hz> (or the settings' enhancement): the frame-rate enhancement, a whole number of Hz from 30 to 360; 30 is the game as it shipped; 0 (the settings' "Match display") is resolved by the window to frame_rate_exact before the run starts (graphics/frame_rate.h)
    double frame_rate_exact = 0;  // the exact display rate (143.98) that "Match display" resolved to: when above 0 it is the rate, and frame_rate is its rounding
    bool skippable_opening = true;  // --skippable-opening on|off: the opening movie of a new file takes the game's skip prompt and Plus (system/opening_skip.h). Not an enhancement: on in ttyd always, and by default in a run; off is the game as it shipped (accuracy runs)
    TextSpeed text_speed = TextSpeed::Default;  // --text-speed default|fast|faster|instant (or the settings' enhancement): system/text_speed.h
    u32 anisotropic_filtering = 0;  // --anisotropic-filtering <0|2|4|8|16> (or the settings' enhancement): the anisotropic-filtering enhancement's level at the start; 0 is the game's own anisotropy everywhere (graphics/vk_draw.h, nvn_enums.h)
    std::vector<std::pair<u32, u32>> anisotropic_filtering_at;  // --anisotropic-filtering-at <present>:<level>[,...] (a test of the live change): after that present the level is set, as ttyd's play host sets it when the settings change
    AspectRatio aspect_ratio = AspectRatio::Ratio16x9;  // --aspect-ratio 16:9|21:9 (or the settings' enhancement): the aspect-ratio enhancement's ratio at the start; 16:9 is the game as it shipped (system/aspect_ratio.h)
    std::vector<std::pair<u32, AspectRatio>> aspect_ratio_at;  // --aspect-ratio-at <present>:<ratio>[,...] (a test of the live change): after that present the ratio is requested, as ttyd's play host requests it when the settings change
    AntiAliasing anti_aliasing = AntiAliasing::GameFxaa;  // --anti-aliasing off|fxaa|smaa_low|smaa_medium|smaa_high|smaa_ultra (or the settings' enhancement): the anti-aliasing enhancement at the start; fxaa is the game's own (graphics/anti_aliasing.h)
    u32 resolution_scale = 1;  // internal resolution preset (system/render_resolution.h)
    std::vector<std::pair<u32, u32>> frame_rate_at, resolution_scale_at;  // live requests after a given present
    bool faster_loading = false;
    bool frame_interpolation = true;  // --interpolation on|off: with a frame rate above 30, whether the back end draws the steps between the game's states
    u32 present_interval = 0;  // --present-interval <n>: the window flips every n vblanks of its virtual clock whatever the game set (an experiment; 0: the game's own)
    bool capture_full = false;  // --capture full: also write each submitted command stream and the memory it references
    bool capture_off = false;   // --capture off: no frame summaries and no per-command counting (play, which has a host, is always off)
    bool zero_counters = false; // --counters zero: a report of a counter that counts rendering (samples passed, ...) writes 0 instead of stopping the run.
                                // A diagnostic for surveying frames before step 4 renders; the run report says it was on.
    bool vk_validation = false; // --vk-validation: the Khronos validation layer, its messages counted in the run report
    std::string vk_validation_mode;  // --vk-validation core|sync|gpu-av (see nvn.h)
    std::string gpu_sync;       // --gpu-sync submit|command (see nvn.h)
    u32 gpu_sync_from = 0;      // --gpu-sync-from <present>
    u32 gpu_sync_timeout_ms = 500;  // --gpu-sync-timeout <ms>
    u32 trace_from = 0, trace_to = 0;  // --trace-commands <from>[-<to>]
    u32 trace_step_from = 0, trace_step_to = 0;            // --trace-steps <from>[-<to>]: the presents of those game steps
    std::vector<std::pair<u32, u32>> screenshot_steps;      // --screenshot-steps 100,1150-1166: every present of those game steps (ranges, inclusive)
    std::string trace_stage;        // --trace-stage <hash prefix>
    u32 lifetime_check = 0;     // --lifetime-check [stop|count]: 1 stop, 2 count
    bool nv_diagnostics = false;  // --nv-diagnostics
    u32 time_scale_milli = 1000;  // --time-scale <x>: the guest's clock runs x times as fast as the host's (common/time_scale.h); 1000 = 1.0, the default
    std::string inputs;         // --inputs <file>: a scripted controller timeline (system/input.h)
    bool robust_images = true;  // --robust-images on|off
    u32 gpu_split_first = ~0u, gpu_split_next = ~0u;  // --gpu-split <first>[:<next>]|off: the GPU split's draws (graphics/nvn.h); ~0u: the default
    bool recorder_priority_above = true;   // --recorder-priority above|normal
    bool recording_thread = true;   // --recording-thread on|off: with the frame-rate enhancement the Vulkan recording runs on a thread of its own (graphics/vk_recorder.h); play always does
    bool breadcrumbs = false;       // --breadcrumbs
    u32 flip_queue = 3;             // --flip-queue <n>: the flips the game may have queued (the frame-rate enhancement's flip ring, nvn.h)
    u32 fake_display_ms = 0;        // --fake-display <ms>
    bool gpu_frame_timing = false;  // --gpu-frame-timing
    bool check_recording = false;   // --check-recording
    bool unpaced = false;       // --unpaced: the window does not wait for the 60 Hz virtual vblank (a benchmark: the game runs as fast as it renders; never in accuracy runs)
    bool benchmark_updates = false;  // time complete game updates, with no extra presentations
    bool benchmark_profile = false;  // also sample stacks and time individual GPU commands
    u32 shader_guard = 0;       // --shader-guard <blocks>: the stages translated with a hang guard, a diagnostic (nvn.h)
    std::vector<u32> screenshots;  // --screenshots 1,60,246: presents whose window texture is written to data/local/runs/latest/frames
    u32 screenshot_every = 0;   // --screenshot-every <k>: every k-th present too
    bool debug_float_targets = false;  // --debug-float-targets: see NvnOptions
    bool debug_flip_front_face = false;  // --debug-flip-front-face: see NvnOptions
    u32 dump_pixel_x = ~0u, dump_pixel_y = 0;  // --dump-pixel x,y
    std::string probe_stage;           // --probe <stage>:<address>:<register>: see NvnOptions
    u32 probe_address = 0, probe_register = 0;
    bool dump_draws = false;   // --dump-draws: with --dump-targets, a dump after every draw
    u32 dump_targets = 0;      // --dump-targets <present>: every image a pass wrote in that present's work, to data/local/runs/latest/targets (0: off)
    u32 frame_capture = 0;     // --frame-capture <present>: the frame capture F9 takes in ttyd (graphics/vk_framecap.h), of that present's work, to data/local/debug
    bool frame_capture_deep = false;  // --frame-capture-deep: also a preview of each command's changed region
    bool frame_capture_vertices = false;  // --frame-capture-vertices: also the first 256 bytes of each draw's vertex streams and index buffer (the command's "uniform_buffers": "vertex stream N", "index buffer")
    std::vector<std::pair<u32, bool>> operation_mode_at;  // --operation-mode-at <present>:handheld|docked[,...]: after that present the platform's mode changes and nn::oe posts OperationModeChanged (30), as when the console is docked or undocked (a diagnostic)
    struct GuestProbe {   // --guest-scan / --guest-peek: guest memory read after a present, into data/local/reports/guest-probe.txt (a diagnostic)
        struct Word { u32 bits = 0; u8 kind = 0; };  // kind 0: exactly bits; 1: a float within 1e-4 (relative) of bits; 2: any word
        u32 present = 0;
        bool scan = false;            // scan every committed, readable page of the arena for the pattern; else dump [address, address + bytes)
        std::vector<Word> pattern;
        u64 address = 0, bytes = 0;
        u32 context = 24;             // words shown on each side of a scan hit
    };
    std::vector<GuestProbe> guest_probes;
    double frame_probe_u = -1, frame_probe_v = -1;  // --frame-probe <u>,<v>: the pixel followed through the frame, as fractions of the picture (default: the centre)
    u32 perf_capture = 0, perf_capture_frames = 150;  // --perf-capture <present>[:<frames>]: the performance capture F10 takes (diagnostics/perf.h), from that present
    std::vector<std::pair<u32, u32>> texture_survey;  // --texture-survey 1180-1183,1500: windows of presents (inclusive) the texture survey records commands for (graphics/vk_survey.h)
};

struct BootOptions {
    bool plan = false;
};

int command_run(const InstallPaths& paths, const RunOptions& options, JsonWriter& result);
int command_boot(const InstallPaths& paths, const BootOptions& options, JsonWriter& result);

}  // namespace ttyd
