#pragma once
// Helpers shared by the A64 decoder's translation units (not part of the public API).

#include <bit>

#include "recompiler/a64.h"

namespace ttyd::a64::detail {

// Bits [hi:lo] of w.
constexpr u32 field(u32 w, unsigned hi, unsigned lo) { return (w >> lo) & (0xffffffffu >> (31 - (hi - lo))); }
constexpr u32 bit(u32 w, unsigned i) { return (w >> i) & 1; }
constexpr s64 sext(u64 value, unsigned width) { return static_cast<s64>(value << (64 - width)) >> (64 - width); }
constexpr u32 log2_exact(u32 v) { return static_cast<u32>(std::countr_zero(v)); }

constexpr Reg gpr(u32 n, bool wide) { return {static_cast<u8>(n), wide ? RegKind::X : RegKind::W, Arr::None, -1}; }
constexpr Reg gpr_sp(u32 n, bool wide) { return {static_cast<u8>(n), wide ? RegKind::Xsp : RegKind::Wsp, Arr::None, -1}; }
// Scalar SIMD&FP register of `bits` = 8, 16, 32, 64 or 128 bits.
constexpr Reg fpr(u32 n, u32 bits) {
    const RegKind kind = bits == 8 ? RegKind::B : bits == 16 ? RegKind::H : bits == 32 ? RegKind::S : bits == 64 ? RegKind::D : RegKind::Q;
    return {static_cast<u8>(n), kind, Arr::None, -1};
}
constexpr Reg vreg(u32 n, Arr arr, int idx = -1) { return {static_cast<u8>(n), RegKind::V, arr, static_cast<s8>(idx)}; }

// Decoders for the groups in a64_simd.cpp. They return false for unallocated encodings.
bool decode_fp_simd(Insn& i);          // "Data processing - scalar floating point and Advanced SIMD"
bool decode_simd_ldst_structure(Insn& i);  // Advanced SIMD load/store structures

}  // namespace ttyd::a64::detail
