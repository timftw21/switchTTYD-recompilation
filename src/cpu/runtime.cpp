// Small runtime services of the guest CPU: the system counter and CRC32.

#include <chrono>

#include "common/time_scale.h"
#include "cpu/guest.h"

namespace ttyd {

ReservationSlot reservation_slots[kReservationSlots];

template void st(u64, u8);
template void st(u64, u16);
template void st(u64, u32);
template void st(u64, u64);
template void st(u64, V128);
template void stp(u64, u32, u32);
template void stp(u64, u64, u64);
template void stp(u64, V128, V128);

void guest_store_crossing(u64 a, const void* value, u32 size) {
    auto& first = reservation_slot(a);
    auto& last = reservation_slot(a + size - 1);
    auto& low = *std::min(&first, &last);
    auto& high = *std::max(&first, &last);
    low.lock();
    high.lock();
    std::memcpy(reinterpret_cast<void*>(a), value, size);
    ++low.generation;
    ++high.generation;
    high.unlock();
    low.unlock();
}

void guest_alignment_fault(u64 address) {
    static Context empty{};
    auto* c = stop_current_context();
    guest_stop(c ? *c : empty, StopReason::MemoryFault, address, 0, "misaligned atomic access");
}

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
