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

bool guest_try_patch_point(::ttyd::Context& c, ::ttyd::u32 index) {
    using namespace ttyd;
    if (index >= kPatchPointCount) return false;
    const PatchHandler handler = g_handlers[index].load(std::memory_order_acquire);
    if (!handler) return false;
    g_hits[index].fetch_add(1, std::memory_order_relaxed);
    FpScope fp(c, FpDomain::Host);
    handler(c);
    return true;
}

void guest_patch_point(::ttyd::Context& c, ::ttyd::u32 index) {
    guest_try_patch_point(c, index);
}
