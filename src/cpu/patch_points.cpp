// Patch points (cpu/patch_points.h): the handler table and the call the generated code makes.

#include "cpu/patch_points.h"

#include <atomic>

namespace ttyd {

namespace {
std::atomic<PatchHandler> g_handlers[kPatchPointCount] = {};
std::atomic<u64> g_hits[kPatchPointCount] = {};
}  // namespace

void patch_point_set(u32 index, PatchHandler handler) {
    if (index < kPatchPointCount) g_handlers[index].store(handler, std::memory_order_release);
}

u64 patch_point_hits(u32 index) { return index < kPatchPointCount ? g_hits[index].load(std::memory_order_relaxed) : 0; }

}  // namespace ttyd

void guest_patch_point(::ttyd::Context& c, ::ttyd::u32 index) {
    using namespace ttyd;
    if (index >= kPatchPointCount) return;
    const PatchHandler handler = g_handlers[index].load(std::memory_order_acquire);
    if (!handler) return;  // the game as it shipped: nothing runs, nothing changes
    g_hits[index].fetch_add(1, std::memory_order_relaxed);
    FpScope fp(c, FpDomain::Host);
    handler(c);
}
