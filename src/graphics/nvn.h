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

#include <string>
#include <vector>

#include "common/file.h"
#include "common/json.h"

namespace ttyd {

enum class CaptureMode : u8 { Summary, Full };

struct NvnOptions {
    u32 frames = 1;                  // stop after this many presents (run --frames)
    CaptureMode capture = CaptureMode::Summary;
    fs::path capture_dir;            // data/local/captures/<run>
    fs::path shader_files;           // knowledge/shader_files.tsv (the BNSH files step 1 found)
    fs::path romfs_root;             // data/local/romfs
    bool paced = true;               // wait for the 60 Hz virtual vblank (the run's default)
    bool zero_counters = false;      // run --counters zero: counters that count rendering read 0 (a diagnostic; the default is to stop the run)
    bool selftest = false;           // a self-test runs instead of the game: its draws have no program to draw with, so they are counted and not executed
    fs::path shader_dir;             // data/local/shaders: the translated stages (index.tsv and <hash>.spv) the draws use
    bool vk_validation = false;      // run --vk-validation: the Khronos validation layer, its messages counted in the run report
    bool robust_images = true;       // run --robust-images on|off: robustImageAccess2 when the device has it (off to measure its cost)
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
    // run --probe <stage>:<address>:<register>: the pixel stage whose hash starts with `probe_stage` is translated again from the game's memory with the probe of shader_translate.h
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

// The ways the run ends in the graphics layer, raised from a guest thread by nvn_queue.cpp (boot.cpp implements it).
[[noreturn]] void run_end_frames_done(u64 frames);
// A frame was presented (the number so far): the run's input script moves on to the state for the next one (boot.cpp).
void run_presented(u64 presents);

}  // namespace ttyd
