// movie::, NintendoSDK's movie library (WebM extractor and decoder) as the game sees it. main imports 26 functions of it from subsdk0
// (knowledge/symbols.tsv); subsdk0 is NVIDIA's multimedia stack and drives the video-decode hardware, so it is never translated
// (DESIGN.txt sections 2 and 3). The movies themselves (seven WebM files) are decoded natively when the game opens one; what is bound
// here is the library's start-up, which the game does once in its platform set-up.
//
// Evidence (main 0x3295f4 and 0x3295fc, in the game's platform set-up function main_003277f0, one after the other):
//   movie::SetAllocator(allocate, free, reallocate, user) hands the library the game's heap: main 0x849ec8, 0x849ee4 and 0x849f14 are
//   wrappers of nn::mem::StandardAllocator on the game's own allocator (Allocate, Free, Reallocate), the user pointer is 0. subsdk0's
//   function (0x129530) is one branch into the multimedia code, which keeps the four values for its own buffers.
//   movie::SetCoreMask(nn::os::GetThreadAvailableCoreMask()) tells the library which cores its threads may use; subsdk0's own function
//   (0x129540) calls the library's core-mask setter with an id of -1 (all of its threads) and that mask (0x337580, a branch into the
//   multimedia code).
// The native movie player allocates host memory for its decoders, so neither call has an effect the game can see; both only record
// their arguments for the report (the way nv::SetGraphicsAllocator does, bind_nv.cpp), and the rows in knowledge/platform-bindings.tsv
// say so. The game's own buffers (movie::Buffer over memory it allocated) are a separate part of the API, bound when the game reaches it.

#include <format>

#include "system/bindings.h"
#include "system/native.h"
#include "system/platform_state.h"

namespace ttyd {

namespace {

struct MovieSetup {
    bool allocator_set = false, core_mask_set = false;
    u64 allocate = 0, release = 0, reallocate = 0, user_data = 0;
    u64 core_mask = 0;
};
MovieSetup g_movie;

}  // namespace

void movie_report(JsonWriter& json) {
    json.key("movie").begin_object().field("allocator_set", g_movie.allocator_set);
    json.field("allocate", std::format("0x{:016x}", g_movie.allocate)).field("free", std::format("0x{:016x}", g_movie.release));
    json.field("reallocate", std::format("0x{:016x}", g_movie.reallocate)).field("user_data", std::format("0x{:016x}", g_movie.user_data));
    json.field("core_mask_set", g_movie.core_mask_set).field("core_mask", g_movie.core_mask).end_object();
}

}  // namespace ttyd

using namespace ttyd;

// movie::SetAllocator(void* (*allocate)(size_t size, size_t alignment, void* user), void (*free)(void* address, void* user),
//                     void* (*reallocate)(void* address, size_t size, void* user), void* user)
TTYD_NATIVE(_ZN5movie12SetAllocatorEPFPvmmS0_EPFvS0_S0_EPFS0_S0_mS0_ES0_) {
    g_movie.allocate = arg(c, 0);
    g_movie.release = arg(c, 1);
    g_movie.reallocate = arg(c, 2);
    g_movie.user_data = arg(c, 3);
    g_movie.allocator_set = true;
}

// movie::SetCoreMask(unsigned long mask)
TTYD_NATIVE(_ZN5movie11SetCoreMaskEm) {
    g_movie.core_mask = arg(c, 0);
    g_movie.core_mask_set = true;
}
