#include "common/cpu.h"

#ifdef _WIN32
#include <intrin.h>
#else
#include <cpuid.h>
#endif

namespace ttyd {

static void cpuid(int leaf, int subleaf, unsigned out[4]) {
#ifdef _WIN32
    int regs[4];
    __cpuidex(regs, leaf, subleaf);
    for (int i = 0; i < 4; ++i) out[i] = static_cast<unsigned>(regs[i]);
#else
    __cpuid_count(leaf, subleaf, out[0], out[1], out[2], out[3]);
#endif
}

bool cpu_has_aes() {
    unsigned regs[4];
    cpuid(1, 0, regs);
    return (regs[2] >> 25) & 1;
}

bool cpu_has_sha() {
    unsigned regs[4];
    cpuid(0, 0, regs);
    if (regs[0] < 7) return false;
    cpuid(7, 0, regs);
    return (regs[1] >> 29) & 1;
}

}  // namespace ttyd
