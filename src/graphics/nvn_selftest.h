#pragma once
// The graphics self-test (nvn_checks.cpp), run by `ttyd-tool run --headless --selftest graphics` through system/selftest.cpp.

#include <functional>
#include <string>

#include "cpu/context.h"

namespace ttyd {

// Runs the checks on the main self-test thread with `heap` bytes of guest memory at `heap` (page aligned). The last thing it does is a present,
// which ends the run with frames_done (the run was started with four frames).
void nvn_selftest(Context& c, u64 heap, u64 heap_size, const std::function<void(const std::string&, bool, const std::string&)>& check);

}  // namespace ttyd
