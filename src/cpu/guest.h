#pragma once
// The header every generated shard includes (as a precompiled header): inline semantic helpers for
// the AArch64 instructions the emitter translates (DESIGN.txt section 2).
//
//  - memory: loads and stores are plain host accesses at the guest address (guest pointer == host
//    pointer), with unaligned loads and memcpy stores; generated code builds with -fno-strict-aliasing
//    and -fwrapv
//  - integer: shifts masked like AArch64, division with AArch64 results (x/0 = 0, INT_MIN/-1 = INT_MIN),
//    multiply-high, bit counting and reversal, CRC32
//  - atomics: the exclusive monitor (LDXR/STXR families) and the LSE read-modify-write forms
//  - system: counters, barriers, system register access
//  - floating point and NEON: guest_fp.h and guest_simd.h
//
// Keep it lean: it is parsed into every shard. Large or rarely used operations live in the runtime
// library (src/cpu/runtime*.cpp) and are only declared here.

#include <immintrin.h>

#include <atomic>
#include <cstdint>
#include <cstring>
#include <type_traits>

#include "cpu/context.h"
#include "cpu/dispatch.h"
#include "cpu/stop.h"

namespace ttyd {

// With optimizations off, forcing inlining duplicates the helpers' temporaries
// at every use. Let the compact shards share the out-of-line definitions.
#ifdef TTYD_COMPACT
#define G_INLINE inline
#else
#define G_INLINE inline __attribute__((always_inline))
#endif

// ---------------------------------------------------------------------------------------------
// Memory
// ---------------------------------------------------------------------------------------------

// Each reservation granule has a generation. A colliding granule may cause a spurious
// exclusive-store failure, as Arm permits. Writers spanning two granules lock them in order.
struct alignas(64) ReservationSlot {
    std::atomic_flag busy{};
    u64 generation{};
    void lock() { while (__builtin_expect(busy.test_and_set(std::memory_order_acquire), 0)) _mm_pause(); }
    void unlock() { busy.clear(std::memory_order_release); }
};
constexpr u64 kReservationSlots = 4096;
extern ReservationSlot reservation_slots[kReservationSlots];
G_INLINE ReservationSlot& reservation_slot(u64 a) { return reservation_slots[(a >> 6) % kReservationSlots]; }
struct ReservationGuard {
    ReservationSlot& slot;
    explicit ReservationGuard(u64 a) : slot(reservation_slot(a)) { slot.lock(); }
    ~ReservationGuard() { slot.unlock(); }
};
void guest_store_crossing(u64 address, const void* value, u32 size);
void guest_alignment_fault(u64 address);
template<class T> G_INLINE void check_atomic_alignment(u64 address) {
    if (__builtin_expect((address & (sizeof(T) - 1)) != 0, 0)) guest_alignment_fault(address);
}

template <class T>
G_INLINE T ld(u64 address) {
    // A guest read must still fault when the destination is discarded or immediately overwritten.
    using Unaligned [[gnu::aligned(1), gnu::may_alias]] = T;
    return *reinterpret_cast<const volatile Unaligned*>(address);
}

// Keep vector values in registers across the call on Windows. Only the
// uncommon two-slot path needs an address for the value.
#ifdef _WIN32
#define G_STORE [[gnu::noinline, clang::vectorcall]]
#else
#define G_STORE [[gnu::noinline]]
#endif

template <class T>
G_STORE void guest_store_crossing(u64 a, T v) {
    guest_store_crossing(a, &v, sizeof(T));
}

// Share the reservation check and lock loop instead of expanding them at every guest store.
template <class T>
G_STORE void st(u64 a, T v) {
    static_assert(sizeof(T) <= 16);
    if (__builtin_expect((a & 63) + sizeof(T) > 64, 0)) return guest_store_crossing(a, v);
    ReservationGuard guard(a);
    __builtin_memcpy(reinterpret_cast<void*>(a), &v, sizeof(T));
    ++guard.slot.generation;
}

// Loop back-edges carry this, so that polling loops keep their loads.
G_INLINE void cbar() { __asm__ volatile("" ::: "memory"); }

// Keep the second value live across the first store only on the slow path.
template <class T>
G_STORE void guest_store_pair_crossing(u64 a, T first, T second) {
    st(a, first);
    st(a + sizeof(T), second);
}

// STP has two ordered stores. Both invalidate the same reservation when
// the pair fits in one granule, so acquire it once for the pair.
template <class T>
G_STORE void stp(u64 a, T first, T second) {
    if (__builtin_expect((a & 63) + 2 * sizeof(T) > 64, 0)) return guest_store_pair_crossing(a, first, second);
    ReservationGuard guard(a);
    __builtin_memcpy(reinterpret_cast<void*>(a), &first, sizeof(T));
    cbar();
    __builtin_memcpy(reinterpret_cast<void*>(a + sizeof(T)), &second, sizeof(T));
    guard.slot.generation += 2;
}

#undef G_STORE

extern template void st(u64, u8);
extern template void st(u64, u16);
extern template void st(u64, u32);
extern template void st(u64, u64);
extern template void st(u64, V128);
extern template void stp(u64, u32, u32);
extern template void stp(u64, u64, u64);
extern template void stp(u64, V128, V128);

// ---------------------------------------------------------------------------------------------
// Integer
// ---------------------------------------------------------------------------------------------

G_INLINE u32 ror32(u32 x, u32 n) { return __builtin_rotateright32(x, n & 31); }
G_INLINE u64 ror64(u64 x, u32 n) { return __builtin_rotateright64(x, n & 63); }

G_INLINE u32 udiv32(u32 a, u32 b) { return b ? a / b : 0; }
G_INLINE u64 udiv64(u64 a, u64 b) { return b ? a / b : 0; }
G_INLINE u32 sdiv32(u32 a, u32 b) {
    const s32 x = static_cast<s32>(a), y = static_cast<s32>(b);
    if (y == 0) return 0;
    if (y == -1) return 0u - a;  // INT_MIN / -1 = INT_MIN, like the hardware
    return static_cast<u32>(x / y);
}
G_INLINE u64 sdiv64(u64 a, u64 b) {
    const s64 x = static_cast<s64>(a), y = static_cast<s64>(b);
    if (y == 0) return 0;
    if (y == -1) return 0ull - a;
    return static_cast<u64>(x / y);
}
G_INLINE u64 umulh(u64 a, u64 b) { return static_cast<u64>((static_cast<unsigned __int128>(a) * b) >> 64); }
G_INLINE u64 smulh(u64 a, u64 b) { return static_cast<u64>((static_cast<__int128>(static_cast<s64>(a)) * static_cast<s64>(b)) >> 64); }

G_INLINE u32 clz32(u32 x) { return _lzcnt_u32(x); }
G_INLINE u64 clz64(u64 x) { return _lzcnt_u64(x); }
G_INLINE u32 cls32(u32 x) { return _lzcnt_u32(x ^ static_cast<u32>(static_cast<s32>(x) >> 1)) - 1; }
G_INLINE u64 cls64(u64 x) { return _lzcnt_u64(x ^ static_cast<u64>(static_cast<s64>(x) >> 1)) - 1; }
G_INLINE u32 rbit32(u32 x) { return __builtin_bitreverse32(x); }
G_INLINE u64 rbit64(u64 x) { return __builtin_bitreverse64(x); }
G_INLINE u32 rev32(u32 x) { return __builtin_bswap32(x); }
G_INLINE u64 rev64(u64 x) { return __builtin_bswap64(x); }
G_INLINE u32 rev16_32(u32 x) { return ((x & 0xFF00FF00u) >> 8) | ((x & 0x00FF00FFu) << 8); }
G_INLINE u64 rev16_64(u64 x) { return ((x & 0xFF00FF00FF00FF00ull) >> 8) | ((x & 0x00FF00FF00FF00FFull) << 8); }
G_INLINE u64 rev32_64(u64 x) { return (static_cast<u64>(__builtin_bswap32(static_cast<u32>(x >> 32))) << 32) | __builtin_bswap32(static_cast<u32>(x)); }

// EXTR: the 2N-bit value hi:lo shifted right by `lsb`, low N bits.
G_INLINE u32 extr32(u32 hi, u32 lo, u32 lsb) { return lsb ? (hi << (32 - lsb)) | (lo >> lsb) : lo; }
G_INLINE u64 extr64(u64 hi, u64 lo, u32 lsb) { return lsb ? (hi << (64 - lsb)) | (lo >> lsb) : lo; }

// CRC32 (polynomial 0x04C11DB7, reflected) and CRC32C (Castagnoli). The accumulator is the value of Wn;
// there is no pre- or post-inversion, like the instructions. `bytes` is 1, 2, 4 or 8.
u32 guest_crc32(u32 acc, u64 data, u32 bytes);  // runtime
G_INLINE u32 crc32c(u32 acc, u64 data, u32 bytes) {
    switch (bytes) {
        case 1: return _mm_crc32_u8(acc, static_cast<u8>(data));
        case 2: return _mm_crc32_u16(acc, static_cast<u16>(data));
        case 4: return _mm_crc32_u32(acc, static_cast<u32>(data));
        default: return static_cast<u32>(_mm_crc32_u64(acc, data));
    }
}

// ---------------------------------------------------------------------------------------------
// Atomics
// ---------------------------------------------------------------------------------------------

G_INLINE void fence_full() { __atomic_thread_fence(__ATOMIC_SEQ_CST); }
G_INLINE void fence_acquire() { __atomic_thread_fence(__ATOMIC_ACQUIRE); }
G_INLINE void fence_release() { __atomic_thread_fence(__ATOMIC_RELEASE); }

template <class T, int Order>
G_INLINE T ld_ordered(u64 a) {
    check_atomic_alignment<T>(a);
    return __atomic_load_n(reinterpret_cast<const volatile T*>(a), Order);
}
// Arm keeps a store-release and a later load-acquire in order (how C++ compiles seq_cst atomics). x86 lets a
// load overtake an ordinary store, and the lock's barrier comes before the store, so the store itself is a barrier.
template <class T>
G_INLINE void st_rel(u64 a, T v) {
    check_atomic_alignment<T>(a);
    ReservationGuard guard(a);
    __atomic_store_n(reinterpret_cast<T*>(a), v, __ATOMIC_SEQ_CST);
    ++guard.slot.generation;
}

// LDXR / LDAXR: loads, and records the address, size and value in the exclusive monitor.
template <class T>
G_INLINE T ldxr(Context& c, u64 a, int order) {
    check_atomic_alignment<T>(a);
    ReservationGuard guard(a);
    c.excl_generation = guard.slot.generation;
    const T v = __atomic_load_n(reinterpret_cast<T*>(a), order);
    c.excl_addr = a;
    c.excl_size = sizeof(T);
    c.excl_lo = static_cast<u64>(v);
    c.excl_valid = 1;
    return v;
}
// STXR / STLXR: the status result (0 = stored, 1 = failed). It stores only when the monitor holds this
// address and size and a compare-exchange from the recorded value succeeds. Always clears the monitor.
template <class T>
G_INLINE u32 stxr(Context& c, u64 a, T value, int order) {
    check_atomic_alignment<T>(a);
    ReservationGuard guard(a);
    bool ok = false;
    if (guard.slot.generation == c.excl_generation && c.excl_valid && c.excl_addr == a && c.excl_size == sizeof(T)) {
        T expected = static_cast<T>(c.excl_lo);
        ok = __atomic_compare_exchange_n(reinterpret_cast<T*>(a), &expected, value, false, order, __ATOMIC_RELAXED);
    }
    if (ok) ++guard.slot.generation;
    c.excl_valid = 0;
    return ok ? 0 : 1;
}
// LDXP / LDAXP: a pair of N-bit registers; `lo` is the lower address. N = 32 or 64.
template <class T>
G_INLINE void ldxp(Context& c, u64 a, int order, u64& lo, u64& hi) {
    using P = std::conditional_t<sizeof(T) == 4, u64, unsigned __int128>;
    check_atomic_alignment<P>(a);
    ReservationGuard guard(a);
    c.excl_generation = guard.slot.generation;
    const P v = __atomic_load_n(reinterpret_cast<P*>(a), order);
    c.excl_addr = a;
    c.excl_size = 2 * sizeof(T);
    c.excl_lo = static_cast<u64>(v);
    c.excl_valid = 1;
    if constexpr (sizeof(T) == 4) {
        c.excl_hi = 0;
        lo = static_cast<u32>(v);
        hi = static_cast<u32>(v >> 32);
    } else {
        c.excl_hi = static_cast<u64>(v >> 64);
        lo = static_cast<u64>(v);
        hi = static_cast<u64>(v >> 64);
    }
}
template <class T>
G_INLINE u32 stxp(Context& c, u64 a, u64 lo, u64 hi, int order) {
    using P = std::conditional_t<sizeof(T) == 4, u64, unsigned __int128>;
    check_atomic_alignment<P>(a);
    ReservationGuard guard(a);
    bool ok = false;
    if (guard.slot.generation == c.excl_generation && c.excl_valid && c.excl_addr == a && c.excl_size == 2 * sizeof(T)) {
        constexpr int kBits = sizeof(T) * 8;
        P expected = static_cast<P>(c.excl_lo);
        P value = static_cast<P>(static_cast<T>(lo)) | (static_cast<P>(static_cast<T>(hi)) << kBits);
        if constexpr (sizeof(T) == 8) expected |= static_cast<P>(c.excl_hi) << kBits;
        ok = __atomic_compare_exchange_n(reinterpret_cast<P*>(a), &expected, value, false, order, __ATOMIC_RELAXED);
    }
    if (ok) ++guard.slot.generation;
    c.excl_valid = 0;
    return ok ? 0 : 1;
}
G_INLINE void clrex(Context& c) { c.excl_valid = 0; }

// LSE: read-modify-write returning the old value.
enum class Rmw { Add, Clr, Eor, Set, Smax, Smin, Umax, Umin, Swp };
template <class T, Rmw Op>
G_INLINE T atomic_rmw(u64 a, T v, int order) {
    check_atomic_alignment<T>(a);
    ReservationGuard guard(a);
    ++guard.slot.generation;
    T* p = reinterpret_cast<T*>(a);
    if constexpr (Op == Rmw::Add) return __atomic_fetch_add(p, v, order);
    else if constexpr (Op == Rmw::Clr) return __atomic_fetch_and(p, static_cast<T>(~v), order);
    else if constexpr (Op == Rmw::Eor) return __atomic_fetch_xor(p, v, order);
    else if constexpr (Op == Rmw::Set) return __atomic_fetch_or(p, v, order);
    else if constexpr (Op == Rmw::Swp) return __atomic_exchange_n(p, v, order);
    else {
        using S = std::make_signed_t<T>;
        T old = __atomic_load_n(p, __ATOMIC_RELAXED);
        for (;;) {
            T next;
            if constexpr (Op == Rmw::Smax) next = static_cast<S>(old) >= static_cast<S>(v) ? old : v;
            else if constexpr (Op == Rmw::Smin) next = static_cast<S>(old) <= static_cast<S>(v) ? old : v;
            else if constexpr (Op == Rmw::Umax) next = old >= v ? old : v;
            else next = old <= v ? old : v;
            if (__atomic_compare_exchange_n(p, &old, next, false, order, __ATOMIC_RELAXED)) return old;
        }
    }
}
// CAS: compares *a with `expected`, stores `desired` when equal; returns the value read.
G_INLINE int cas_load_order(int order) {
    return order == __ATOMIC_ACQUIRE || order == __ATOMIC_ACQ_REL ? __ATOMIC_ACQUIRE : __ATOMIC_RELAXED;
}
template <class T>
G_INLINE T atomic_cas(u64 a, T expected, T desired, int order) {
    check_atomic_alignment<T>(a);
    ReservationGuard guard(a);
    if (__atomic_compare_exchange_n(reinterpret_cast<T*>(a), &expected, desired, false, order, cas_load_order(order))) ++guard.slot.generation;
    return expected;
}
// CASP: the same for a pair of registers (32-bit pairs use 64-bit compare-exchange, 64-bit pairs 128-bit).
template <class T>
G_INLINE void atomic_casp(u64 a, u64 exp_lo, u64 exp_hi, u64 new_lo, u64 new_hi, int order, u64& old_lo, u64& old_hi) {
    using P = std::conditional_t<sizeof(T) == 4, u64, unsigned __int128>;
    constexpr int kBits = sizeof(T) * 8;
    P expected = static_cast<P>(exp_lo) | (static_cast<P>(exp_hi) << kBits);
    const P desired = static_cast<P>(new_lo) | (static_cast<P>(new_hi) << kBits);
    check_atomic_alignment<P>(a);
    ReservationGuard guard(a);
    if (__atomic_compare_exchange_n(reinterpret_cast<P*>(a), &expected, desired, false, order, cas_load_order(order))) ++guard.slot.generation;
    old_lo = static_cast<T>(expected);
    old_hi = static_cast<T>(expected >> kBits);
}

// ---------------------------------------------------------------------------------------------
// System
// ---------------------------------------------------------------------------------------------

u64 guest_cntpct();                 // runtime: CNTPCT_EL0, 19.2 MHz from the host clock
G_INLINE u64 guest_cntfrq() { return 19'200'000; }
u32 guest_fpsr_read(Context& c);                 // runtime: QC from the context, exception flags from the host
void guest_fpsr_write(Context& c, u64 value);    // runtime
void guest_fpcr_write(Context& c, u64 value);    // runtime: also programs the host rounding mode and flush-to-zero
void cpu_thread_init(Context& c);                // runtime: a thread's first call: the host MXCSR from c.fpcr, flags clear
G_INLINE void spin_hint() { _mm_pause(); }

// NZCV <-> flag bits.
G_INLINE u32 nzcv_pack(bool n, bool z, bool cf, bool v) {
    return (static_cast<u32>(n) << 31) | (static_cast<u32>(z) << 30) | (static_cast<u32>(cf) << 29) | (static_cast<u32>(v) << 28);
}

}  // namespace ttyd

#include "cpu/guest_fp.h"
#include "cpu/guest_simd.h"

using namespace ttyd;
