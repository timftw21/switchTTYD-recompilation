#pragma once
// Patch points (for enhancements): native code that runs just before a chosen guest instruction, with the guest's registers in the Context, where it may read and change them. The
// recompiler emits `G_SAVE; guest_patch_point(c, <index>); G_LOAD;` before the instruction at each address listed below (`recompile --stage all`: only the shards that hold the
// addresses change), and fails when a listed address is not an instruction of an analysed function. A point with no handler returns at once and changes nothing, so the game runs as
// it shipped until an enhancement sets one; an enhancement's handler changes nothing while its setting is the game's own.
//
// Not included by cpu/guest.h (the precompiled header of every shard): changing this file does not rebuild the guest code by itself.

#include <cstddef>
#include <string_view>

#include "cpu/context.h"

namespace ttyd {

struct PatchPoint {
    const char* module;  // the module's name ("main")
    u64 offset;          // the instruction's offset in the module
    const char* name;    // what patch_point_index finds it by
};

// The list (a point's index is its place in it). Each entry names its user and what the registers hold there.
inline constexpr PatchPoint kPatchPoints[] = {
    // system/text_speed.cpp. msg::Message's text update (main 0x296604) reveals characters while an accumulator stays at 1 or more, and each character costs -2 / max(X, 1), X a global
    // time factor: 0x296cc0 `fdiv s0, s13, s0` makes the cost, 0x296cc4 `fadd s0, s1, s0` adds it to the accumulator (s1). Here s0 is the cost.
    {"main", 0x296cc4, "text_speed_character_cost"},
    // graphics/frame_rate.cpp. The movie renderer can reuse its current decoded picture. Its two
    // tests (cbz w8 and cbnz w8) precede the dequeue, texture rotation and end-of-stream handling.
    {"main", 0x9530ac, "movie_check_reuse"},
    {"main", 0x9530b4, "movie_draw_current"},
    // The drawing list's c10 buffer has one ring per item. At 0x3a3f70 x22 points
    // to the item record, before the renderer selects its current ring allocation.
    {"main", 0x3a3f70, "render_item_uniform"},
    // Unpaced movie playback: the video queue lock is held. The first branch
    // routes an early picture to the empty-queue path. Its EOF test then
    // releases the lock and reuses the current picture without counting a miss.
    {"main", 0x9530c8, "movie_unpaced_next_picture"},
    {"main", 0x953594, "movie_unpaced_empty_queue"},
};
inline constexpr u32 kPatchPointCount = static_cast<u32>(sizeof(kPatchPoints) / sizeof(kPatchPoints[0]));

using PatchHandler = void (*)(Context& c);
// Sets (or clears, with null) the handler of point `index`; any thread, at any time (an atomic store).
void patch_point_set(u32 index, PatchHandler handler);
// The index of the named point, at compile time: a name the list does not have does not compile.
consteval u32 patch_point_index(std::string_view name) {
    for (u32 i = 0; i < kPatchPointCount; ++i)
        if (std::string_view(kPatchPoints[i].name) == name) return i;
    throw "no patch point has this name";  // (a throw in a consteval function is a compile error)
}
// How often the point was reached with a handler set (the report).
u64 patch_point_hits(u32 index);

}  // namespace ttyd

// What the generated code calls (declared in the shards that have a patch point): the handler of point `index`, under the host's floating-point mode.
void guest_patch_point(::ttyd::Context& c, ::ttyd::u32 index);
