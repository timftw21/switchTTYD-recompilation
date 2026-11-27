// nv:: graphics set-up: the allocator and the memory the game gives the graphics driver before it creates an NVN device.
//
// The console's driver keeps the allocator for its own bookkeeping and maps the memory (a transfer memory) into the GPU service,
// which is nvdrv, never emulated. Here NVN is native and allocates its own host objects, so the two calls only record what the
// game gave, for the run report. The game's allocator functions are never called: the driver's host-side allocations are not
// guest memory.
//
// Evidence (main 0x30a0bc, the game's platform set-up): nv::SetGraphicsAllocator(alloc, free, realloc, user data) is called first,
// then 25 MiB (0x1900000) at a 4 KiB alignment are allocated from the game's own heap and handed to nv::InitializeGraphics(address,
// size). Both functions return nothing the game reads (the sdk's nv::SetGraphicsAllocator, 0x3f8d10 and InitializeGraphics are void).
// The game sees no effect, so both are IntentionallyEmpty rows (knowledge/platform-bindings.tsv has the evidence); what they record is for the report.

#include <atomic>

#include "system/bindings.h"
#include "system/native.h"
#include "system/platform_state.h"

namespace ttyd {

namespace {

GraphicsAllocation g_allocation;

}  // namespace

const GraphicsAllocation& graphics_allocation() { return g_allocation; }

void nv_report(JsonWriter& json) {
    json.key("nv").begin_object().field("allocator_set", g_allocation.allocator_set);
    json.field("allocate", std::format("0x{:016x}", g_allocation.allocate)).field("free", std::format("0x{:016x}", g_allocation.release));
    json.field("reallocate", std::format("0x{:016x}", g_allocation.reallocate)).field("user_data", std::format("0x{:016x}", g_allocation.user_data));
    json.field("graphics_initialized", g_allocation.initialized);
    json.field("graphics_memory", std::format("0x{:016x}", g_allocation.memory)).field("graphics_memory_size", g_allocation.memory_size).end_object();
}

}  // namespace ttyd

using namespace ttyd;

// nv::SetGraphicsAllocator(void* (*allocate)(size_t size, size_t alignment, void* user), void (*free)(void* address, void* user),
//                          void* (*reallocate)(void* address, size_t size, void* user), void* user)
TTYD_NATIVE(_ZN2nv20SetGraphicsAllocatorEPFPvmmS0_EPFvS0_S0_EPFS0_S0_mS0_ES0_) {
    g_allocation.allocate = arg(c, 0);
    g_allocation.release = arg(c, 1);
    g_allocation.reallocate = arg(c, 2);
    g_allocation.user_data = arg(c, 3);
    g_allocation.allocator_set = true;
}

// nv::InitializeGraphics(void* memory, size_t size)
TTYD_NATIVE(_ZN2nv18InitializeGraphicsEPvm) {
    g_allocation.memory = arg(c, 0);
    g_allocation.memory_size = arg(c, 1);
    g_allocation.initialized = true;
}
