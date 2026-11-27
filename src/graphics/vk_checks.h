#pragma once
// The Vulkan self-test (vk_checks.cpp), run by `ttyd-tool run --headless --selftest vulkan` through system/selftest.cpp.

#include <functional>
#include <string>

#include "cpu/context.h"

namespace ttyd {

// Runs the checks on the main self-test thread with `heap` bytes of guest memory at `heap` (page aligned): the device and its features, memory pools in both
// directions, the GPU deswizzle against the CPU block-linear rule, the write watch, clears and copies with read-back, the order of syncs and reports on the
// queues' timelines, and the PNG writer. It returns when the checks are done (the caller ends the run).
void vk_selftest(Context& c, u64 heap, u64 heap_size, const std::function<void(const std::string&, bool, const std::string&)>& check);

}  // namespace ttyd
