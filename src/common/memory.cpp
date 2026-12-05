#include "common/memory.h"

#ifdef _WIN32
#define PSAPI_VERSION 2
#include <windows.h>
#include <psapi.h>
#else
#include <cstdio>
#include <cstdlib>
#endif

namespace ttyd {

MemoryUse memory_use() {
    MemoryUse use;
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS_EX counters{};
    counters.cb = sizeof counters;
    if (GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&counters), sizeof counters)) {
        use.working_set = counters.WorkingSetSize;
        use.peak_working_set = counters.PeakWorkingSetSize;
        use.private_bytes = counters.PrivateUsage;
        use.peak_private_bytes = counters.PeakPagefileUsage;
    }
#else
    // /proc/self/status: VmRSS and VmHWM are resident sizes, VmData and VmPeak approximate the private commit.
    if (std::FILE* f = std::fopen("/proc/self/status", "r")) {
        char line[256];
        while (std::fgets(line, sizeof line, f)) {
            unsigned long long kb = 0;
            if (std::sscanf(line, "VmRSS: %llu", &kb) == 1) use.working_set = kb * 1024;
            else if (std::sscanf(line, "VmHWM: %llu", &kb) == 1) use.peak_working_set = kb * 1024;
            else if (std::sscanf(line, "VmData: %llu", &kb) == 1) use.private_bytes = kb * 1024;
            else if (std::sscanf(line, "VmPeak: %llu", &kb) == 1) use.peak_private_bytes = kb * 1024;
        }
        std::fclose(f);
    }
#endif
    return use;
}

bool host_region(u64 address, HostRegion& out) {
#ifdef _WIN32
    MEMORY_BASIC_INFORMATION info{};
    if (!VirtualQuery(reinterpret_cast<void*>(address), &info, sizeof info)) return false;
    out.base = reinterpret_cast<u64>(info.BaseAddress);
    out.size = info.RegionSize;
    out.protect = info.Protect;
    out.type = info.Type;
    out.readable = info.State == MEM_COMMIT && !(info.Protect & (PAGE_NOACCESS | PAGE_GUARD));
    return true;
#else
    (void)address;
    (void)out;
    return false;
#endif
}

}  // namespace ttyd
