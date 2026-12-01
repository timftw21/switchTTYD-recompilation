#pragma once
// The estimate tables of FRECPE, FRSQRTE, URECPE and URSQRTE (Arm ARM DDI 0487, "RecipEstimate" and "RecipSqrtEstimate").
//
// The reference is the pseudo-code's own arithmetic: for the square root a search for the largest b whose square, scaled, stays below 2^28, which is a loop of up to ~500 steps. The
// estimate depends only on the 8 or 9 top bits of the operand, so the loop is run by the compiler, once per possible input, and the tables hold its results: the result of a lookup is the
// loop's by construction. `recip_estimate_reference` and `recip_sqrt_estimate_reference` stay as the loops themselves, and `ttyd-tool cpu --smoke` compares every table entry with them.
//
// Not included by cpu/guest.h (the precompiled header of every shard): changing this file does not rebuild the guest code.

#include <array>

#include "common/bytes.h"

namespace ttyd {

// a in 256..511 (a 9-bit fixed point value 0.5 <= x < 1.0); the result is in 256..511.
constexpr u32 recip_estimate_reference(u32 a) {
    a = a * 2 + 1;
    const u32 b = (1u << 19) / a;
    return (b + 1) / 2;
}

// a in 128..511 (128..255 for an odd exponent, 256..511 for an even one); the result is in 256..511.
constexpr u32 recip_sqrt_estimate_reference(u32 a) {
    if (a < 256) {
        a = a * 2 + 1;
    } else {
        a = (a >> 1) << 1;
        a = (a + 1) * 2;
    }
    u32 b = 512;
    while (static_cast<u64>(a) * (b + 1) * (b + 1) < (1ull << 28)) ++b;
    return (b + 1) / 2;
}

namespace fp_estimate_detail {

constexpr u32 kRecipFirst = 256, kRecipCount = 256;       // the inputs 256..511
constexpr u32 kRsqrtFirst = 128, kRsqrtCount = 384;       // the inputs 128..511

consteval std::array<u16, kRecipCount> make_recip_table() {
    std::array<u16, kRecipCount> table{};
    for (u32 i = 0; i < kRecipCount; ++i) table[i] = static_cast<u16>(recip_estimate_reference(kRecipFirst + i));
    return table;
}

consteval std::array<u16, kRsqrtCount> make_rsqrt_table() {
    std::array<u16, kRsqrtCount> table{};
    for (u32 i = 0; i < kRsqrtCount; ++i) table[i] = static_cast<u16>(recip_sqrt_estimate_reference(kRsqrtFirst + i));
    return table;
}

}  // namespace fp_estimate_detail

inline constexpr std::array<u16, fp_estimate_detail::kRecipCount> kRecipEstimateTable = fp_estimate_detail::make_recip_table();
inline constexpr std::array<u16, fp_estimate_detail::kRsqrtCount> kRecipSqrtEstimateTable = fp_estimate_detail::make_rsqrt_table();

// The same results as the reference loops, by lookup. a in 256..511, and in 128..511.
constexpr u32 recip_estimate_lookup(u32 a) { return kRecipEstimateTable[a - fp_estimate_detail::kRecipFirst]; }
constexpr u32 recip_sqrt_estimate_lookup(u32 a) { return kRecipSqrtEstimateTable[a - fp_estimate_detail::kRsqrtFirst]; }

}  // namespace ttyd
