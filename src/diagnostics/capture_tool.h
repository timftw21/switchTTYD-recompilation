#pragma once
// ttyd-tool frame and ttyd-tool perf (DESIGN.txt section 8): the readers of the debug captures ttyd takes with F9 and F10 (graphics/vk_framecap.h, diagnostics/perf.h) and
// `run --frame-capture` / `--perf-capture` take headless. Both read a bundle in data/local/debug (the newest of its kind unless --bundle names one) and print JSON.
//
//   frame                       the capture's summary: the frame's commands and images, the problems found, the probed pixel's chain
//   frame --pixel <x>,<y>       a pixel of the presented picture (top-left origin) traced back: the command that last wrote it in each image, the images that command
//                               sampled which the frame wrote, their owners, ... until a value that the frame did not make or a command that samples nothing the frame wrote
//   frame --command <n>         one command whole (state, statistics, GPU time, what it changed, its uniform buffers)
//   perf                        the verdict, threads, systems, hot functions, GPU programs and hitches
//   perf --baseline <dir>       the same, with each number's change against an earlier capture
// Exit 0 with the answer, 1 when the bundle or what was asked for is not there, 2 usage.

#include "common/file.h"
#include "common/json.h"
#include "install/install.h"

namespace ttyd {

struct CaptureToolOptions {
    fs::path bundle, baseline;
    s32 pixel_x = -1, pixel_y = -1;
    s32 command = -1;
};

int command_frame(const InstallPaths& paths, const CaptureToolOptions& options, JsonWriter& result);
int command_perf(const InstallPaths& paths, const CaptureToolOptions& options, JsonWriter& result);

}  // namespace ttyd
