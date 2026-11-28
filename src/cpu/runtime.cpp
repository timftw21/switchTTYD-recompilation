// Small runtime services of the guest CPU: the system counter and CRC32.

#include <chrono>

#include "common/time_scale.h"
#include "cpu/guest.h"

namespace ttyd {

// CNTPCT_EL0 at CNTFRQ_EL0 = 19.2 MHz, derived from the host's monotonic clock.
u64 guest_cntpct() {
    const auto now = std::chrono::steady_clock::now().time_since_epoch();
    const u64 ns = real_to_guest_clock_ns(static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(now).count()));  // run --time-scale: the host clock, scaled (common/time_scale.h)
    // ns * 19.2e6 / 1e9 = ns * 12 / 625, in 128 bits.
    return static_cast<u64>(static_cast<unsigned __int128>(ns) * 12 / 625);
}

// CRC32 with the reflected polynomial 0xEDB88320, byte by byte, least significant byte first, no inversion.
u32 guest_crc32(u32 acc, u64 data, u32 bytes) {
    for (u32 i = 0; i < bytes; ++i) {
        acc ^= static_cast<u32>((data >> (8 * i)) & 0xFF);
        for (int k = 0; k < 8; ++k) acc = (acc >> 1) ^ (0xEDB88320u & (0u - (acc & 1u)));
    }
    return acc;
}

}  // namespace ttyd
