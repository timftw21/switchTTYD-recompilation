#include "cpu/dispatch.h"

#include <algorithm>
#include <array>
#include <string_view>
#include <utility>

#include "cpu/dispatch_hook.h"
#include "cpu/service_entries.h"
#include "cpu/stop.h"

namespace ttyd {

namespace {

const GuestTables* g_tables = nullptr;

struct RuntimeEntry {
    GuestFn fn = nullptr;
    const char* name = nullptr;
};
RuntimeEntry g_runtime[kRuntimeEntryCount];
template<size_t I> void call_runtime(Context& c) {
    FpScope fp(c, FpDomain::Host);
    g_runtime[I].fn(c);
}
template<size_t... I> constexpr auto runtime_wrappers(std::index_sequence<I...>) {
    return std::array<GuestFn, sizeof...(I)>{&call_runtime<I>...};
}
constexpr auto kRuntimeWrappers = runtime_wrappers(std::make_index_sequence<kRuntimeEntryCount>{});
u64 g_runtime_lo = ~u64{0}, g_runtime_hi = 0;  // the address range of the runtime entries once any is set

// The service entries: set once before the guest starts, read by every guest thread afterwards.
const GuestFn* g_service_fns = nullptr;
const char* const* g_service_names = nullptr;
u64 g_service_lo = 0, g_service_size = 0;  // the byte range of the installed entries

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

u64 service_entry_address(u32 index) {
    const GuestTables* t = g_tables;
    return t ? runtime_entry_address(0) - u64{kServiceEntryCapacity} * 16 + u64{index} * 16 : 0;
}

void service_entries_set(const GuestFn* functions, const char* const* names, u32 count) {
    if (!g_tables || count > kServiceEntryCapacity) return;
    g_service_fns = functions;
    g_service_names = names;
    g_service_lo = service_entry_address(0);
    g_service_size = u64{count} * 16;
}

GuestFn dispatch_find(u64 address) {
    if (address - g_service_lo < g_service_size) return (address - g_service_lo) % 16 == 0 ? g_service_fns[(address - g_service_lo) / 16] : nullptr;
    if (address >= g_runtime_lo && address < g_runtime_hi) {
        const u64 slot = (address - g_runtime_lo) / 16;
        return (address - g_runtime_lo) % 16 == 0 && g_runtime[slot].fn ? kRuntimeWrappers[slot] : nullptr;
    }
    const DispatchEntry* e = floor_entry(address);
    return e && e->address == address ? e->fn : nullptr;
}

u64 runtime_entry_address(u32 index) {
    const GuestTables* t = g_tables;
    return t ? t->bindings_end - u64{kRuntimeEntryCount} * 16 + u64{index} * 16 : 0;
}

void runtime_entry_set(u32 index, GuestFn fn, const char* name) {
    if (index >= kRuntimeEntryCount || !g_tables) return;
    g_runtime_lo = runtime_entry_address(0);
    g_runtime_hi = g_tables->bindings_end;
    g_runtime[index] = {fn, name};
}

namespace {
u64 g_hook_site = 0;  // 0: no hook (no call is made from address 0)
DispatchSiteHook g_site_hook = nullptr;
}  // namespace

void dispatch_set_site_hook(u64 site, DispatchSiteHook hook) {
    g_site_hook = hook;
    g_hook_site = hook ? site : 0;
}

u64 guest_module_base(const char* name) {
    const GuestTables* t = g_tables;
    if (!t) return 0;
    for (size_t i = 0; i < t->module_count; ++i)
        if (std::string_view(t->modules[i].name) == name) return t->modules[i].base;
    return 0;
}

void dispatch_call(Context& c, u64 target, u64 site) {
    if (target == 0) guest_stop(c, StopReason::NullCall, site, target);
    const GuestFn fn = dispatch_find(target);
    if (!fn) guest_stop(c, StopReason::DispatchMiss, site, target);
    if (site == g_hook_site) [[unlikely]] {
        g_site_hook(c, target, fn);
        return;
    }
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
    if (address - g_service_lo < g_service_size) {
        if (offset) *offset = (address - g_service_lo) % 16;
        return g_service_names[(address - g_service_lo) / 16];
    }
    if (address >= g_runtime_lo && address < g_runtime_hi) {
        if (offset) *offset = (address - g_runtime_lo) % 16;
        return g_runtime[(address - g_runtime_lo) / 16].name;
    }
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
