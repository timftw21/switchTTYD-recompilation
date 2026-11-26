#pragma once
// PFS0 partitions: NSP containers, ExeFS, logo and meta partitions.

#include "install/storage.h"

namespace ttyd {

struct Pfs0Entry {
    std::string name;
    u64 offset;  // from the start of the partition storage
    u64 size;
};

std::vector<Pfs0Entry> read_pfs0(const Storage& partition);
const Pfs0Entry* find_entry(const std::vector<Pfs0Entry>& entries, std::string_view name);

}  // namespace ttyd
