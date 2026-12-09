#pragma once
// Memory use of this process, for the budget checks of the heavy commands.

#include "common/bytes.h"

namespace ttyd {

struct MemoryUse {
    u64 working_set = 0;       // resident bytes now
    u64 peak_working_set = 0;  // largest resident size so far
    u64 private_bytes = 0;     // Windows private commit; Linux anonymous resident and swapped bytes
    u64 peak_private_bytes = 0;  // Windows private commit high-water mark, unavailable on Linux
    bool within_budget(u64 limit) const {
        const u64 peak = peak_private_bytes ? peak_private_bytes : peak_working_set;
        return peak != 0 && peak <= limit;
    }
};

// Reads the counters from the operating system (all zero where they are unavailable).
MemoryUse memory_use();

// The memory region that contains `address` (VirtualQuery on Windows; the guest-probe diagnostics scan with it): where it starts, how big it is, whether it is committed and readable
// (not guard or no-access pages), and the operating system's protect and type words. False past the end of the address space or where the query is unavailable.
struct HostRegion {
    u64 base = 0, size = 0;
    bool readable = false;
    u32 protect = 0, type = 0;
};
bool host_region(u64 address, HostRegion& out);

}  // namespace ttyd
