#include "cpu/dispatch.h"

#include <algorithm>

#include "cpu/stop.h"

namespace ttyd {

namespace {

const GuestTables* g_tables = nullptr;

// The entry with the greatest address not above `address`, or null.
const DispatchEntry* floor_entry(u64 address) {
    const GuestTables* t = g_tables;
    if (!t || t->part_count == 0) return nullptr;
    // The part that may hold it: the last part whose first address is not above `address`.
    size_t lo = 0, hi = t->part_count;
    while (lo < hi) {
        const size_t mid = lo + (hi - lo) / 2;
        if (t->parts[mid].entries[0].address <= address) lo = mid + 1;
        else hi = mid;
    }
    if (lo == 0) return nullptr;
    const DispatchPart& part = t->parts[lo - 1];
    const DispatchEntry* end = part.entries + part.count;
    const DispatchEntry* it = std::upper_bound(part.entries, end, address, [](u64 v, const DispatchEntry& e) { return v < e.address; });
    return it == part.entries ? nullptr : it - 1;
}

}  // namespace

void tables_install(const GuestTables* tables) { g_tables = tables; }
const GuestTables* tables_installed() { return g_tables; }

GuestFn dispatch_find(u64 address) {
    const DispatchEntry* e = floor_entry(address);
    return e && e->address == address ? e->fn : nullptr;
}

void dispatch_call(Context& c, u64 target, u64 site) {
    if (target == 0) guest_stop(c, StopReason::NullCall, site, target);
    const GuestFn fn = dispatch_find(target);
    if (!fn) guest_stop(c, StopReason::DispatchMiss, site, target);
    fn(c);
}

void dispatch_jump(Context& c) {
    const u64 target = c.jump_target;
    if (target == 0) guest_stop(c, StopReason::NullCall, c.jump_site, target);
    const GuestFn fn = dispatch_find(target);
    if (!fn) guest_stop(c, StopReason::DispatchMiss, c.jump_site, target);
    [[clang::musttail]] return fn(c);
}

const GuestModuleInfo* module_at(u64 address) {
    const GuestTables* t = g_tables;
    if (!t) return nullptr;
    for (size_t i = 0; i < t->module_count; ++i) {
        const GuestModuleInfo& m = t->modules[i];
        if (address >= m.base && address < m.base + m.data_offset + m.data_size + m.bss_size) return &m;
    }
    return nullptr;
}

u64 function_start_at(u64 address) {
    const GuestModuleInfo* m = module_at(address);
    if (!m) return 0;
    const DispatchEntry* e = floor_entry(address);
    return e && e->address >= m->base && address < m->base + m->text_size ? e->address : 0;
}

const char* symbol_at(u64 address, u64* offset) {
    const GuestTables* t = g_tables;
    if (!t) return nullptr;
    for (size_t i = 0; i < t->binding_count; ++i)
        if (t->bindings[i].address == address) {
            if (offset) *offset = 0;
            return t->bindings[i].symbol;
        }
    const u64 start = function_start_at(address);
    if (start == 0) return nullptr;
    if (offset) *offset = address - start;
    const GuestSymbol* begin = t->symbols;
    const GuestSymbol* end = begin + t->symbol_count;
    const GuestSymbol* it = std::lower_bound(begin, end, start, [](const GuestSymbol& s, u64 v) { return s.address < v; });
    return it != end && it->address == start ? it->name : nullptr;
}

}  // namespace ttyd
