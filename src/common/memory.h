#pragma once
// Memory use of this process, for the budget checks of the heavy commands.

#include "common/bytes.h"

namespace ttyd {

struct MemoryUse {
    u64 working_set = 0;       // resident bytes now
    u64 peak_working_set = 0;  // largest resident size so far
    u64 private_bytes = 0;     // committed private bytes now
    u64 peak_private_bytes = 0;  // largest committed private size so far
};

// Reads the counters from the operating system (all zero where they are unavailable).
MemoryUse memory_use();

}  // namespace ttyd
