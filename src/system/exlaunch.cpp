#include "system/exlaunch.h"

#include <memory_resource>

#include "cpu/arena.h"
#include "cpu/stop.h"
#include "recompiler/nso.h"
#include "system/mods.h"

namespace ttyd {
namespace {

// The module owns its allocations. Keep pointers inside the guest arena, including temporary strings.
std::pmr::memory_resource& module_heap() {
    constexpr size_t bytes = 1 << 20;
    static std::pmr::monotonic_buffer_resource storage(reinterpret_cast<void*>(arena_carve(bytes)), bytes, std::pmr::null_memory_resource());
    static std::pmr::synchronized_pool_resource pool(&storage);
    return pool;
}

}  // namespace

void start_exlaunch(const ModPackage& mod, const GuestTables& tables) {
    const auto module = load_nso(mod.executable, "exlaunch");
    const u64 base = arena_carve(module.image_end(), layout::kModuleAlignment);
    if (base != layout::align_up(tables.bindings_end, layout::kModuleAlignment)) fail("Unexpected exlaunch image placement");
    std::memcpy(reinterpret_cast<void*>(base), module.image.data(), module.image.size());
    arena_protect(base, module.rodata.memory_offset + module.rodata.size, ArenaAccess::ReadOnly);
    module_heap();  // reserve before any guest threads can allocate
    Context c{};
    c.sp = arena_carve(0x10000) + 0x10000;
    mod.initialize(c);
}
}  // namespace ttyd

// Local C++ runtime entry points in the mod. The game's SDK supplies the C string routines.
void bind_exl_new(ttyd::Context& c) {
    using namespace ttyd;
    const size_t size = c.x[0] + 16;
    auto* allocation = static_cast<u64*>(module_heap().allocate(size, 16));
    allocation[0] = size;
    c.x[0] = reinterpret_cast<u64>(allocation + 2);
}

void bind_exl_delete(ttyd::Context& c) {
    using namespace ttyd;
    if (!c.x[0]) return;
    auto* allocation = reinterpret_cast<u64*>(c.x[0]) - 2;
    module_heap().deallocate(allocation, allocation[0], 16);
}

void bind_exl_abort(ttyd::Context& c) {
    ttyd::guest_stop(c, ttyd::StopReason::Break, c.x[30] - 4, 0, "exlaunch module aborted");
}
