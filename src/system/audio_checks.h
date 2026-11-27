#pragma once
// The audio self-test (audio_checks.cpp), run by `ttyd-tool run --headless --selftest audio` through system/selftest.cpp.

#include <functional>
#include <string>

#include "cpu/context.h"

namespace ttyd {

using AudioCheck = std::function<void(const std::string&, bool, const std::string&)>;

// Runs the checks on the main self-test thread with `heap_size` bytes of guest memory at `heap` (page aligned); `main_handle` is the main
// thread's kernel handle (nn::os needs it to take the thread over). It takes about a second: quanta are real time.
void audio_selftest(Context& c, u64 main_handle, u64 heap, u64 heap_size, const AudioCheck& report);

}  // namespace ttyd
