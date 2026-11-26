#include "install/pfs0.h"

namespace ttyd {

std::vector<Pfs0Entry> read_pfs0(const Storage& partition) {
    const std::vector<u8> header = partition.read_vector(0, 16);
    if (c_string(slice(header, 0, 4)) != "PFS0") fail("not a PFS0 partition");
    const u32 count = load<u32>(header, 4);
    const u32 strings_size = load<u32>(header, 8);
    if (count > 0x10000 || strings_size > 0x100000) fail("PFS0 header is implausible ({} files)", count);
    const u64 table_size = 16 + u64{count} * 24 + strings_size;
    const std::vector<u8> table = partition.read_vector(0, table_size);
    const auto strings = slice(table, 16 + u64{count} * 24, strings_size);

    std::vector<Pfs0Entry> entries;
    for (u32 i = 0; i < count; ++i) {
        const u64 at = 16 + u64{i} * 24;
        const u64 offset = load<u64>(table, at);
        const u64 size = load<u64>(table, at + 8);
        const u32 name_offset = load<u32>(table, at + 16);
        if (name_offset >= strings.size()) fail("PFS0 name offset is out of range");
        Pfs0Entry entry{std::string(c_string(strings.subspan(name_offset))), table_size + offset, size};
        if (entry.offset > partition.size() || partition.size() - entry.offset < size)
            fail("PFS0 entry {} extends past its partition", entry.name);
        entries.push_back(std::move(entry));
    }
    return entries;
}

const Pfs0Entry* find_entry(const std::vector<Pfs0Entry>& entries, std::string_view name) {
    for (const auto& e : entries)
        if (e.name == name) return &e;
    return nullptr;
}

}  // namespace ttyd
