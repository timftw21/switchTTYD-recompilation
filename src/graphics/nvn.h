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
    bool vk_validation = false;      // run --vk-validation: the Khronos validation layer, its messages counted in the run report
    std::vector<u32> screenshots;    // run --screenshots 1,60,246: the presents whose window texture is written as a PNG (sorted)
    u32 screenshot_every = 0;        // run --screenshot-every K: every K-th present too
    fs::path screenshot_dir;         // data/local/runs/latest/frames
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

}  // namespace ttyd
