#pragma once
// ttyd-tool run (headless game runs, DESIGN.txt section 8) and ttyd-tool boot (the boot plan).
//
//   run --headless [--seconds N]   starts the process the way the console does, until the first stop, the guest's ExitProcess
//                                   or N seconds of wall time (default 30). Exit 0 when the run ends at an IPC call or an
//                                   unbound native binding (the expected end while the bindings are being written) or at a
//                                   clean ExitProcess; 1 for any other end; 2 usage; 3 internal error.
//   boot --plan                     static analysis only: what the boot path reaches and which nn:: functions lead to IPC.

#include <vector>

#include "install/install.h"

namespace ttyd {

struct RunOptions {
    bool headless = false;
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
    bool capture_full = false;  // --capture full: also write each submitted command stream and the memory it references
    bool zero_counters = false; // --counters zero: a report of a counter that counts rendering (samples passed, ...) writes 0 instead of stopping the run.
                                // A diagnostic for surveying frames before step 4 renders; the run report says it was on.
    bool vk_validation = false; // --vk-validation: the Khronos validation layer, its messages counted in the run report
    std::string inputs;         // --inputs <file>: a scripted controller timeline (system/input.h)
    bool robust_images = true;  // --robust-images on|off
    u32 shader_guard = 0;       // --shader-guard <blocks>: the stages translated with a hang guard, a diagnostic (nvn.h)
    std::vector<u32> screenshots;  // --screenshots 1,60,246: presents whose window texture is written to data/local/runs/latest/frames
    u32 screenshot_every = 0;   // --screenshot-every <k>: every k-th present too
};

struct BootOptions {
    bool plan = false;
};

int command_run(const InstallPaths& paths, const RunOptions& options, JsonWriter& result);
int command_boot(const InstallPaths& paths, const BootOptions& options, JsonWriter& result);

}  // namespace ttyd
