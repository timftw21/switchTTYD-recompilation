#pragma once
// The check of the constant-time lookup in cpu/dispatch.cpp (ttyd-tool selftest). Kept apart from dispatch.h because that header
// is part of the generated code's precompiled header.

#include <functional>
#include <string_view>

#include "cpu/dispatch.h"

namespace ttyd {

// The memory the lookup structures of the installed tables use, in bytes (0 before tables_install).
u64 dispatch_fast_bytes();

// Installs `tables` and compares dispatch_find with a binary search of the sorted entries (the lookup it replaced) on every entry
// address and its neighbours and on a deterministic sample of addresses in and around the modules. Reports through `check`.
void dispatch_selftest(const GuestTables& tables, const std::function<void(std::string_view, bool)>& check);

}  // namespace ttyd
