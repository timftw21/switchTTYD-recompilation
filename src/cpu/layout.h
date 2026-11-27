#pragma once
// Guest address layout (DESIGN.txt sections 2 and 9), shared by the recompiler and the runtime.
//
// One guest arena sits inside the 39-bit address space Horizon gives applications, and a guest
// pointer is the host pointer. Modules load in Horizon's order (main, then sdk; rtld is replaced
// by our loader and subsdk0 is not loaded). main starts at the arena base and every later module
// starts at the previous module's image end (text, rodata, data and bss) rounded up to 2 MiB.
//
// After the modules comes a reserved "bindings" range. Every import that resolves to native code
// gets its own address there, 16 bytes apart, so guest code can hold, store and call it like any
// function pointer. Dispatch maps these addresses to the native implementation. Nothing is ever
// stored or executed at them.

#include <span>
#include <vector>

#include "common/bytes.h"

namespace ttyd::layout {

inline constexpr u64 kArenaBase = 0x0000'0010'0000'0000;
inline constexpr u64 kArenaSize = 0x0000'0040'0000'0000;  // 256 GiB
inline constexpr u64 kArenaEnd = kArenaBase + kArenaSize;
inline constexpr u64 kAddressSpaceEnd = u64{1} << 39;  // Horizon's 39-bit application address space
static_assert(kArenaEnd <= kAddressSpaceEnd, "the arena must fit the 39-bit address space");

inline constexpr u64 kModuleAlignment = 0x20'0000;  // 2 MiB
inline constexpr u64 kBindingStride = 16;
inline constexpr u64 kBindingRangeSize = 0x20'0000;  // 2 MiB: 131072 bindings
inline constexpr u64 kBindingCapacity = kBindingRangeSize / kBindingStride;
// The last slots of the bindings range are not imports: the runtime hands them to guest code (cpu/dispatch.h, kRuntimeEntryCount).
inline constexpr u64 kRuntimeEntrySlots = 64;
// Below the runtime entries sit the service entries: native functions guest code finds by name at run time and calls through
// a function pointer (NVN's nvnDeviceGetProcAddress table, cpu/service_entries.h). Their addresses are fixed, so they do not
// move when imports are added or removed.
inline constexpr u64 kServiceEntrySlots = 1024;

constexpr u64 align_up(u64 value, u64 alignment) { return (value + alignment - 1) & ~(alignment - 1); }

struct ModulePlacement {
    u64 base = 0;
    u64 size = 0;  // image size: text, rodata, data and bss
    u64 end() const { return base + size; }
};

struct GuestLayout {
    std::vector<ModulePlacement> modules;  // in load order
    u64 bindings_base = 0;
    u64 bindings_end = 0;  // bindings_base + kBindingRangeSize

    bool in_binding_range(u64 address) const { return address >= bindings_base && address < bindings_end; }
    // Address of binding `index`; the caller checks index < kBindingCapacity.
    u64 binding_address(u64 index) const { return bindings_base + index * kBindingStride; }
    // Index of the binding at `address`, or ~0 when the address is outside the range or off the stride.
    u64 binding_index(u64 address) const {
        if (!in_binding_range(address) || (address - bindings_base) % kBindingStride != 0) return ~u64{0};
        return (address - bindings_base) / kBindingStride;
    }
    // The module whose image contains `address`, or -1.
    int module_at(u64 address) const {
        for (size_t i = 0; i < modules.size(); ++i)
            if (address >= modules[i].base && address < modules[i].end()) return static_cast<int>(i);
        return -1;
    }
};

// Places modules, given each image size (including bss) in load order. Fails when the result does
// not fit the arena.
inline GuestLayout compute_layout(std::span<const u64> image_sizes) {
    GuestLayout layout;
    u64 next = kArenaBase;
    for (const u64 size : image_sizes) {
        layout.modules.push_back({next, size});
        next = align_up(next + size, kModuleAlignment);
    }
    layout.bindings_base = next;
    layout.bindings_end = next + kBindingRangeSize;
    if (layout.bindings_end > kArenaEnd) fail("the modules and bindings do not fit the guest arena");
    return layout;
}

}  // namespace ttyd::layout
