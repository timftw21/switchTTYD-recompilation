#include "cpu/dispatch_selftest.h"

#include <algorithm>
#include <exception>
#include <format>

#include "common/bytes.h"
#include "cpu/service_entries.h"

namespace ttyd {

namespace {

// The lookup dispatch_find used before the constant-time structures: the part whose first address is not above `address`, then the
// entry with the greatest address not above it. The answer is that entry's function when its address is `address`.
GuestFn binary_search_find(const GuestTables& t, u64 address) {
    if (t.part_count == 0) return nullptr;
    size_t lo = 0, hi = t.part_count;
    while (lo < hi) {
        const size_t mid = lo + (hi - lo) / 2;
        if (t.parts[mid].entries[0].address <= address) lo = mid + 1;
        else hi = mid;
    }
    if (lo == 0) return nullptr;
    const DispatchPart& part = t.parts[lo - 1];
    const DispatchEntry* end = part.entries + part.count;
    const DispatchEntry* it = std::upper_bound(part.entries, end, address, [](u64 v, const DispatchEntry& e) { return v < e.address; });
    if (it == part.entries) return nullptr;
    return (it - 1)->address == address ? (it - 1)->fn : nullptr;
}

struct Random {
    u64 state = 0x2545F4914F6CDD1Dull;
    u64 next() {  // splitmix64
        u64 z = (state += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
};

}  // namespace

void dispatch_selftest(const GuestTables& tables, const std::function<void(std::string_view, bool)>& check) {
    try {
        tables_install(&tables);
    } catch (const std::exception&) {
        check("dispatch: the tables install (strictly increasing addresses, a function in every entry)", false);
        return;
    }
    check("dispatch: the tables install (strictly increasing addresses, a function in every entry)", true);

    // Entries the runtime may have set up (service and runtime entries sit at the end of the bindings range) answer from their own tables.
    const u64 special_lo = service_entry_address(0), special_hi = tables.bindings_end;
    u64 mismatches = 0, compared = 0, entries = 0, entries_found = 0, first_difference = 0;
    auto compare = [&](u64 address) {
        if (address >= special_lo && address < special_hi) return;
        ++compared;
        if (dispatch_find(address) != binary_search_find(tables, address) && mismatches++ == 0) first_difference = address;
    };

    for (size_t p = 0; p < tables.part_count; ++p)
        for (size_t i = 0; i < tables.parts[p].count; ++i) {
            const DispatchEntry& e = tables.parts[p].entries[i];
            ++entries;
            if (dispatch_find(e.address) == e.fn) ++entries_found;
            for (const u64 delta : {0ull, 4ull, ~3ull, 2ull, ~1ull, 1ull, ~0ull, 3ull, 8ull, ~7ull}) compare(e.address + delta);  // +0 +4 -4 +2 -2 +1 -1 +3 +8 -8
        }
    check("dispatch: every entry address answers with its own function", entries > 0 && entries_found == entries);
    check(mismatches == 0 ? "dispatch: the entries and their neighbours answer as a binary search does" : std::format("dispatch: the entries and their neighbours answer as a binary search does (first difference at 0x{:x})", first_difference), mismatches == 0);

    const u64 before = mismatches;
    Random random;
    const u64 alias = u64{1} << 62;
    for (size_t m = 0; m < tables.module_count; ++m) {
        const GuestModuleInfo& module = tables.modules[m];
        const u64 span = module.data_offset + module.data_size + module.bss_size + 0x20000;
        for (u64 i = 0; i < 400000; ++i) {
            const u64 address = module.base - 0x10000 + random.next() % span;
            const u64 aligned = i % 4 != 0 ? address & ~u64{3} : address;
            compare(aligned);
            if (i % 8 == 0) compare(aligned | alias);
        }
        for (s64 delta = -9; delta <= 9; ++delta) {  // the edges of the text range, aligned and not
            compare(module.base + static_cast<u64>(delta));
            compare(module.base + module.text_size + static_cast<u64>(delta));
            compare((module.base + static_cast<u64>(delta)) | alias);
            compare((module.base + module.text_size + static_cast<u64>(delta)) | alias);
        }
    }
    for (u64 i = 0; i < 200000; ++i) compare(tables.bindings_base - 0x10000 + (random.next() % (tables.bindings_end - tables.bindings_base + 0x1100000)));  // the bindings and what follows
    for (u64 i = 0; i < 200000; ++i) compare(random.next());
    for (u64 i = 0; i < 100000; ++i) compare(random.next() >> 20);
    for (const u64 value : {0ull, 1ull, 2ull, 3ull, 4ull, ~0ull, ~0ull - 3, 1ull << 63, alias, alias - 4, tables.bindings_base, tables.bindings_end, tables.bindings_end - 16}) compare(value);
    check(mismatches == before ? "dispatch: sampled addresses in, around and outside the modules answer as a binary search does" : std::format("dispatch: sampled addresses in, around and outside the modules answer as a binary search does (first difference at 0x{:x})", first_difference), mismatches == before && compared > 0);

    const u64 bytes = dispatch_fast_bytes();
    check("dispatch: the lookup structures fit in 64 MiB", bytes > 0 && bytes <= (u64{64} << 20));
}

}  // namespace ttyd
