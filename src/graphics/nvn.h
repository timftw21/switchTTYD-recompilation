#pragma once
// NVN on a headless back end (DESIGN.txt sections 3, 4 and 8): what the rest of the program sees of src/graphics.
//
// The game draws through nn::gfx, which main links statically and which calls NVN through function pointers. It loads them by name:
// nvnBootstrapLoader("nvnDeviceGetProcAddress"), then nvnDeviceGetProcAddress(device, name) for each of the console's 534 names.
// Both are native here, and every name has a native entry at a fixed address (cpu/service_entries.h), so the SDK's own driver
// code, and with it nvdrv, is never reached. An entry without an implementation stops the run when it is called.
//
// The back end only records. Command buffers hold commands in a compact encoding of our own, a queue's submit walks them and does
// the effects a GPU would have that need no rendering (fences, semaphore and report writes, timestamps), and every present writes
// a frame summary (data/local/captures/<run>/frame-NNNNNN.json). Step 4 puts Vulkan behind the same front end.

#include <string>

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
};

// Registers the service entries and resets the graphics state. Called once, before the guest starts.
void nvn_start(const NvnOptions& options);
// The run ended: closes the capture files and writes the NVN section of the report.
void nvn_report(JsonWriter& json);
// Presents seen so far.
u64 nvn_present_count();

// The ways the run ends in the graphics layer, raised from a guest thread by nvn_queue.cpp (boot.cpp implements it).
[[noreturn]] void run_end_frames_done(u64 frames);

}  // namespace ttyd
