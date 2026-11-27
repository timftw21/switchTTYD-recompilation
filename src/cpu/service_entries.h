#pragma once
// Service entries (DESIGN.txt sections 3 and 4): native functions that guest code does not import by name but looks up at run
// time and calls through a function pointer. NVN is the one user: the game asks nvnBootstrapLoader and nvnDeviceGetProcAddress
// for every NVN function by name and stores the pointers it gets.
//
// Each entry has an address of its own in the bindings range, below the runtime entries (cpu/layout.h, kServiceEntrySlots),
// 16 bytes apart like every binding, so guest code can hold and call it like any function pointer. The address does not depend on
// the imports, so it is the same in every build. Nothing is ever stored or executed at it: dispatch maps it to the native function.
// Kept apart from dispatch.h because that header is part of the generated code's precompiled header.

#include "cpu/context.h"

namespace ttyd {

inline constexpr u32 kServiceEntryCapacity = 1024;  // layout::kServiceEntrySlots (arena.cpp checks)

u64 service_entry_address(u32 index);  // needs tables_install
// Installs `count` entries (index = position); `names` are kept by pointer. dispatch_find, symbol_at and the stop reports know them.
void service_entries_set(const GuestFn* functions, const char* const* names, u32 count);

}  // namespace ttyd
