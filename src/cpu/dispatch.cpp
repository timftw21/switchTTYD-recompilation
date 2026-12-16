#include "cpu/dispatch.h"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <new>
#include <string_view>
#include <utility>
#include <vector>

#include "common/bytes.h"
#include "cpu/dispatch_hook.h"
#include "cpu/dispatch_selftest.h"
#include "cpu/service_entries.h"
#include "cpu/stop.h"

namespace ttyd {

namespace {

const GuestTables* g_tables = nullptr;

// ---- the constant-time lookup ---------------------------------------------------------------------------------------
//
// dispatch_find answers from structures that tables_install builds once from the generated tables, before any guest thread
// exists, and that nothing writes afterwards:
//
//   windows   one per module text range: a dense array with one GuestFn per 4-byte instruction slot, set at the slots that
//             start a function (an AArch64 function is 4-byte aligned) and null elsewhere. Almost every indirect call lands here.
//   residual  every other entry (bindings, the translated originals behind the alias bit, exlaunch code, and any entry that is
//             not 4-byte aligned inside a text range): a small open-addressing hash table.
//
// The answer is the same as a search of the sorted entries: the exact entry's function, or null. The sorted entries stay for
// function_start_at and symbol_at (floor_entry), which are not hot.
constexpr size_t kWindowCapacity = 4;
struct Window {
    u64 base = 0;
    u64 size = 0;                   // bytes of the text range; a window with size 0 matches nothing
    const GuestFn* slots = nullptr;  // (size + 3) / 4 slots
};
struct ResidualSlot {
    u64 address = 0;
    GuestFn fn = nullptr;  // null: the slot is free (an entry's function is never null)
};
Window g_windows[kWindowCapacity];
size_t g_window_count = 0;
const ResidualSlot* g_residual = nullptr;
u64 g_residual_mask = 0;
unsigned g_residual_shift = 0;
u64 g_fast_bytes = 0;
const GuestTables* g_fast_for = nullptr;  // the tables the structures above were built from

inline size_t residual_home(u64 address) { return static_cast<size_t>((address * 0x9E3779B97F4A7C15ull) >> g_residual_shift); }

GuestFn residual_find(u64 address) {
    for (size_t i = residual_home(address);; i = (i + 1) & g_residual_mask) {
        const ResidualSlot& s = g_residual[i];
        if (!s.fn) return nullptr;
        if (s.address == address) return s.fn;
    }
}

void fast_release() {
    for (size_t i = 0; i < g_window_count; ++i) {
        std::free(const_cast<GuestFn*>(g_windows[i].slots));
        g_windows[i] = {};
    }
    std::free(const_cast<ResidualSlot*>(g_residual));
    g_window_count = 0;
    g_residual = nullptr;
    g_residual_mask = 0;
    g_residual_shift = 0;
    g_fast_bytes = 0;
    g_fast_for = nullptr;
}

// Builds the structures for `t`. Tables in address order with a function in every entry are the generated tables' contract;
// anything else stops here, because the lookup would answer differently from a search.
void fast_build(const GuestTables& t) {
    Window windows[kWindowCapacity];
    size_t window_count = 0;
    u64 bytes = 0;
    std::vector<DispatchEntry> residual;
    try {
        for (size_t m = 0; m < t.module_count && window_count < kWindowCapacity; ++m) {
            if (t.modules[m].text_size < 4) continue;
            const u64 slots = (t.modules[m].text_size + 3) / 4;
            void* memory = std::calloc(slots, sizeof(GuestFn));  // fresh pages come zeroed from the system, untouched until set
            if (!memory) throw std::bad_alloc();
            windows[window_count++] = {t.modules[m].base, t.modules[m].text_size, static_cast<const GuestFn*>(memory)};
            bytes += slots * sizeof(GuestFn);
        }
        bool first = true;
        u64 previous = 0;
        for (size_t p = 0; p < t.part_count; ++p) {
            for (size_t i = 0; i < t.parts[p].count; ++i) {
                const DispatchEntry& e = t.parts[p].entries[i];
                if (!e.fn || (!first && e.address <= previous))
                    fail("the dispatch tables are not in strictly increasing address order with a function at every entry (entry 0x{:x}): generate the code again", e.address);
                first = false;
                previous = e.address;
                bool placed = false;
                for (size_t w = 0; w < window_count; ++w) {
                    const u64 offset = e.address - windows[w].base;
                    if (offset >= windows[w].size) continue;
                    if ((offset & 3) == 0) {
                        const_cast<GuestFn*>(windows[w].slots)[offset >> 2] = e.fn;
                        placed = true;
                    }
                    break;  // the first window holding the address answers for it
                }
                if (!placed) residual.push_back(e);
            }
        }
    } catch (...) {
        for (size_t w = 0; w < window_count; ++w) std::free(const_cast<GuestFn*>(windows[w].slots));
        throw;
    }
    // At most a quarter of the residual slots are used, so a probe ends at a free slot after a step or two.
    size_t capacity = 16;
    while (capacity < residual.size() * 4) capacity *= 2;
    auto* hash = static_cast<ResidualSlot*>(std::calloc(capacity, sizeof(ResidualSlot)));
    if (!hash) {
        for (size_t w = 0; w < window_count; ++w) std::free(const_cast<GuestFn*>(windows[w].slots));
        throw std::bad_alloc();
    }
    bytes += capacity * sizeof(ResidualSlot);

    fast_release();  // the tables are installed before the guest runs: nothing reads the old structures any more
    for (size_t w = 0; w < window_count; ++w) g_windows[w] = windows[w];
    g_window_count = window_count;
    g_residual_mask = capacity - 1;
    g_residual_shift = static_cast<unsigned>(64 - std::countr_zero(capacity));
    for (const DispatchEntry& e : residual) {
        size_t i = residual_home(e.address);
        while (hash[i].fn) i = (i + 1) & g_residual_mask;
        hash[i] = {e.address, e.fn};
    }
    g_residual = hash;
    g_fast_bytes = bytes;
    g_fast_for = &t;
}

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

// Installs the tables and builds the lookup structures. Called before any guest thread exists (the structures are plain data that nothing
// writes afterwards); installing the tables already installed does nothing.
void tables_install(const GuestTables* tables) {
    if (!tables) fast_release();
    else if (tables != g_fast_for) fast_build(*tables);
    g_tables = tables;
}
const GuestTables* tables_installed() { return g_tables; }
u64 dispatch_fast_bytes() { return g_fast_bytes; }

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
    for (size_t i = 0; i < g_window_count; ++i) {
        const u64 offset = address - g_windows[i].base;
        if (offset < g_windows[i].size) {
            if (offset & 3) break;  // not at an instruction: only an entry placed in the residual (none, unless the tables are odd) can match
            return g_windows[i].slots[offset >> 2];
        }
    }
    return g_residual ? residual_find(address) : nullptr;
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
