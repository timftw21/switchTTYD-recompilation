#pragma once
// Scalar floating point for guest code (included by guest.h).
//
// Arithmetic runs on the host's SSE unit, so the results are the IEEE results the Arm hardware gives, with
// these differences handled here:
//  - NaN results. x86 produces a negative default NaN and picks operands by its own rule. After every
//    operation `r != r` catches a NaN result and the slow path (runtime_fp.cpp) computes what the Arm
//    ARM's FPProcessNaNs / FPDefaultNaN give, including FPCR.DN.
//  - FMIN/FMAX/FMINNM/FMAXNM: written out (signed zeros, QNaN handling for the NM forms).
//  - FCVT* to integers saturate; NaN gives 0. FPSR exception flags come from the host (see the
//    open questions in the milestone report).
// FPCR rounding mode and flush-to-zero are programmed into the host MXCSR when the guest writes FPCR.

#include "cpu/context.h"

namespace ttyd {

// ---- raw bits and register lanes ------------------------------------------------------------

template <class F>
using FBits = std::conditional_t<sizeof(F) == 4, u32, u64>;

G_INLINE u32 fb(f32 x) { return __builtin_bit_cast(u32, x); }
G_INLINE u64 fb(f64 x) { return __builtin_bit_cast(u64, x); }
G_INLINE f32 fv(u32 x) { return __builtin_bit_cast(f32, x); }
G_INLINE f64 fv(u64 x) { return __builtin_bit_cast(f64, x); }

// Keep expressions passed to fv in u64, which is unsigned long on Linux.
inline constexpr u64 kF64Sign = 0x8000000000000000ull;
inline constexpr u64 kF64Exponent = 0x7FF0000000000000ull;

// A scalar register write: lane 0 holds the value and the rest of the 128 bits are zero.
G_INLINE V128 mk8(u8 x) { return V128{x, 0}; }
G_INLINE V128 mk16(u16 x) { return V128{x, 0}; }
G_INLINE V128 mk32(u32 x) { return V128{x, 0}; }
G_INLINE V128 mk64(u64 x) { return V128{x, 0}; }
G_INLINE V128 mkf(f32 x) { return V128{fb(x), 0}; }
G_INLINE V128 mkf(f64 x) { return V128{fb(x), 0}; }
G_INLINE f32 rf32(V128 v) { return fv(static_cast<u32>(v[0])); }
G_INLINE f64 rf64(V128 v) { return fv(static_cast<u64>(v[0])); }

// ---- NaN slow paths (runtime_fp.cpp) ---------------------------------------------------------

u32 fp_nan1_32(Context& c, u32 a);
u64 fp_nan1_64(Context& c, u64 a);
u32 fp_nan2_32(Context& c, u32 a, u32 b);
u64 fp_nan2_64(Context& c, u64 a, u64 b);
u32 fp_nan3_32(Context& c, u32 op1, u32 op2, u32 addend);
u64 fp_nan3_64(Context& c, u64 op1, u64 op2, u64 addend);
// FPConvertNaN: the NaN `bits` of a `src_bits`-wide format as a `dst_bits`-wide NaN.
u64 fp_convert_nan(Context& c, u64 bits, u32 src_bits, u32 dst_bits);
// FRECPE / FRSQRTE estimates (Arm ARM RecipEstimate / RecipSqrtEstimate) on raw bits, FPCR rounding aware.
u32 fp_recpe_32(Context& c, u32 a);
u64 fp_recpe_64(Context& c, u64 a);
u32 fp_rsqrte_32(Context& c, u32 a);
u64 fp_rsqrte_64(Context& c, u64 a);
u32 fp_recpx_32(Context& c, u32 a);
u64 fp_recpx_64(Context& c, u64 a);
u32 guest_urecpe(u32 a);
u32 guest_ursqrte(u32 a);
// FCVT to half precision from double (a single rounding, which f64 -> f32 -> f16 would not give).
u16 fp_f64_to_f16(Context& c, u64 bits);

template <class F>
G_INLINE F nan1(Context& c, F a) {
    if constexpr (sizeof(F) == 4) return fv(fp_nan1_32(c, fb(a)));
    else return fv(fp_nan1_64(c, fb(a)));
}
template <class F>
G_INLINE F nan2(Context& c, F a, F b) {
    if constexpr (sizeof(F) == 4) return fv(fp_nan2_32(c, fb(a), fb(b)));
    else return fv(fp_nan2_64(c, fb(a), fb(b)));
}
template <class F>
G_INLINE F nan3(Context& c, F op1, F op2, F addend) {
    if constexpr (sizeof(F) == 4) return fv(fp_nan3_32(c, fb(op1), fb(op2), fb(addend)));
    else return fv(fp_nan3_64(c, fb(op1), fb(op2), fb(addend)));
}

template<class F> G_INLINE bool is_nan_bits(F value) {
    using U = FBits<F>;
    return (fb(value) & (~U{0} >> 1)) > fb(static_cast<F>(__builtin_inf()));
}

enum class FpProduct { Multiply, Divide, Fused };
void check_tininess(Context& c, f32 a, f32 b, f32 addend, FpProduct op);
void check_tininess(Context& c, f64 a, f64 b, f64 addend, FpProduct op);
template<class F> G_INLINE bool minimum_normal(F result) {
    using U = FBits<F>;
    return (fb(result) & (~U{0} >> 1)) == (U{1} << (sizeof(F) == 4 ? 23 : 52));
}

// FPSR is observable even when a numeric result is constant or discarded.
// ---- arithmetic -------------------------------------------------------------------------------

template <class F>
G_INLINE F fadd(Context& c, F a, F b) {
#pragma clang fp exceptions(strict)
    F r = a + b;
    if (__builtin_expect(is_nan_bits(r), 0)) r = nan2(c, a, b);
    return r;
}
template <class F>
G_INLINE F fsub(Context& c, F a, F b) {
#pragma clang fp exceptions(strict)
    F r = a - b;
    if (__builtin_expect(is_nan_bits(r), 0)) r = nan2(c, a, b);
    return r;
}
template <class F>
G_INLINE F fmul(Context& c, F a, F b) {
#pragma clang fp exceptions(strict)
    F r = a * b;
    if (__builtin_expect(minimum_normal(r), 0)) check_tininess(c, a, b, F{0}, FpProduct::Multiply);
    if (__builtin_expect(is_nan_bits(r), 0)) r = nan2(c, a, b);
    return r;
}
template <class F>
G_INLINE F fdiv(Context& c, F a, F b) {
#pragma clang fp exceptions(strict)
    F r = a / b;
    if (__builtin_expect(minimum_normal(r), 0)) check_tininess(c, a, b, F{0}, FpProduct::Divide);
    if (__builtin_expect(is_nan_bits(r), 0)) r = nan2(c, a, b);
    return r;
}
template <class F>
G_INLINE F fsqrt(Context& c, F a) {
#pragma clang fp exceptions(strict)
    F r;
    if constexpr (sizeof(F) == 4) r = __builtin_sqrtf(a);
    else r = __builtin_sqrt(a);
    if (__builtin_expect(is_nan_bits(r), 0)) r = nan1(c, a);
    return r;
}
// FMADD and friends: op1 * op2 + addend with one rounding. The caller negates the operands (by flipping
// the sign bit) for FMSUB, FNMADD and FNMSUB exactly like the Arm ARM's FPNeg before FPMulAdd.
template <class F>
G_INLINE F fmuladd(Context& c, F op1, F op2, F addend) {
#pragma clang fp exceptions(strict)
    F r;
    if constexpr (sizeof(F) == 4) r = __builtin_fmaf(op1, op2, addend);
    else r = __builtin_fma(op1, op2, addend);
    if (__builtin_expect(minimum_normal(r), 0)) check_tininess(c, op1, op2, addend, FpProduct::Fused);
    if (__builtin_expect(is_nan_bits(r), 0)) r = nan3(c, op1, op2, addend);
    return r;
}
template <class F>
G_INLINE F fneg(F a) {
    if constexpr (sizeof(F) == 4) return fv(fb(a) ^ 0x80000000u);
    else return fv(fb(a) ^ kF64Sign);
}
template <class F>
G_INLINE F fabsv(F a) {
    if constexpr (sizeof(F) == 4) return fv(fb(a) & 0x7FFFFFFFu);
    else return fv(fb(a) & ~kF64Sign);
}

template <class F>
G_INLINE bool is_qnan(F a) {
    if constexpr (sizeof(F) == 4) return (fb(a) & 0x7FC00000u) == 0x7FC00000u;
    else return (fb(a) & 0x7FF8000000000000ull) == 0x7FF8000000000000ull;
}

// FPCR.FZ: a denormal operand reads as a zero of the same sign (the Arm ARM's FPUnpack). The host's DAZ does this
// inside the SSE arithmetic; the routines below choose between their operands instead of computing, so they flush first.
template <class F>
G_INLINE F flush_input(Context& c, F a) {
    if (__builtin_expect((c.fpcr & kFpcrFz) != 0, 0)) {
        if constexpr (sizeof(F) == 4) {
            if ((fb(a) & 0x7F800000u) == 0) return fv(fb(a) & 0x80000000u);
        } else {
            if ((fb(a) & kF64Exponent) == 0) return fv(fb(a) & kF64Sign);
        }
    }
    return a;
}

template <class F>
G_INLINE F fpmax(Context& c, F a, F b) {
    a = flush_input(c, a);
    b = flush_input(c, b);
    if (__builtin_expect(a != a || b != b, 0)) return nan2(c, a, b);
    if (a == b) return __builtin_signbit(a) ? b : a;  // +0 beats -0
    return a > b ? a : b;
}
template <class F>
G_INLINE F fpmin(Context& c, F a, F b) {
    a = flush_input(c, a);
    b = flush_input(c, b);
    if (__builtin_expect(a != a || b != b, 0)) return nan2(c, a, b);
    if (a == b) return __builtin_signbit(a) ? a : b;  // -0 beats +0
    return a < b ? a : b;
}
template <class F>
G_INLINE F fpmaxnm(Context& c, F a, F b) {
    const F inf = __builtin_inf();
    if (is_qnan(a) && !is_qnan(b)) a = -inf;
    else if (is_qnan(b) && !is_qnan(a)) b = -inf;
    return fpmax(c, a, b);
}
template <class F>
G_INLINE F fpminnm(Context& c, F a, F b) {
    const F inf = __builtin_inf();
    if (is_qnan(a) && !is_qnan(b)) a = inf;
    else if (is_qnan(b) && !is_qnan(a)) b = inf;
    return fpmin(c, a, b);
}

// FCMP / FCMPE: the NZCV nibble (N = bit 3) for a compared with b. FCMPE (`signalling`) raises IOC for any NaN; FCMP only
// for a signalling NaN. Record the exception even if the caller discards NZCV.
template <class F>
G_INLINE u32 fcmp_nzcv(Context& c, F a, F b, bool signalling) {
    if (__builtin_expect(is_nan_bits(a) || is_nan_bits(b), 0)) {
        if (signalling || (is_nan_bits(a) && !is_qnan(a)) || (is_nan_bits(b) && !is_qnan(b))) c.fpsr |= kFpsrIoc;
        return 0x3;
    }
    if (a == b) return 0x6;
    return a < b ? 0x8 : 0x2;
}

// Round to nearest, ties away from zero (FRINTA, FCVTAS, FCVTAU). The library's round() adds 0.5 - epsilon, which follows the
// FPCR rounding mode and overflows near the largest finite value. This takes round-to-nearest-even (an instruction with
// its own rounding mode) and moves the exact halfway cases, the only places the two differ, away from zero: x - r is
// exact, and so is x + 0.5 there. (Written as a sum of an integer and a conditional 1.0, the optimizer turns it into
// "integer + -0.0", which is -0.0 for +0.0 in the round-down mode; and the halfway sum itself is computed out of line, or
// the optimizer would compute it for every input and the host would flag the inexact ones.)
f32 fp_tie_away_32(f32 x);  // runtime: x + 0.5 away from zero
f64 fp_tie_away_64(f64 x);
template <class F>
G_INLINE F round_away(F x) {
    if constexpr (sizeof(F) == 4) {
        if (!(__builtin_fabsf(x) < 8388608.0f)) return x;  // an integer already (or infinity, or NaN)
        const F r = __builtin_roundevenf(x);
        return __builtin_expect(__builtin_fabsf(x - r) == 0.5f, 0) ? fp_tie_away_32(x) : r;
    } else {
        if (!(__builtin_fabs(x) < 4503599627370496.0)) return x;
        const F r = __builtin_roundeven(x);
        return __builtin_expect(__builtin_fabs(x - r) == 0.5, 0) ? fp_tie_away_64(x) : r;
    }
}

// FRINT*: Mode 0 nearest even, 1 +inf, 2 -inf, 3 zero, 4 nearest away, 5 FPCR mode (FRINTI), 6 FPCR mode, inexact (FRINTX).
template <int Mode, class F>
G_INLINE F frint(Context& c, F a) {
    F r;
    if constexpr (sizeof(F) == 4) {
        if constexpr (Mode == 0) r = __builtin_roundevenf(a);
        else if constexpr (Mode == 1) r = __builtin_ceilf(a);
        else if constexpr (Mode == 2) r = __builtin_floorf(a);
        else if constexpr (Mode == 3) r = __builtin_truncf(a);
        else if constexpr (Mode == 4) r = round_away(a);
        else if constexpr (Mode == 5) r = __builtin_nearbyintf(a);
        else r = __builtin_rintf(a);
    } else {
        if constexpr (Mode == 0) r = __builtin_roundeven(a);
        else if constexpr (Mode == 1) r = __builtin_ceil(a);
        else if constexpr (Mode == 2) r = __builtin_floor(a);
        else if constexpr (Mode == 3) r = __builtin_trunc(a);
        else if constexpr (Mode == 4) r = round_away(a);
        else if constexpr (Mode == 5) r = __builtin_nearbyint(a);
        else r = __builtin_rint(a);
    }
    if (__builtin_expect(is_nan_bits(r), 0)) r = nan1(c, a);
    return r;
}

// 2^n as a float of type F (n in -126..127 for f32).
template <class F>
G_INLINE F pow2(int n) {
    if constexpr (sizeof(F) == 4) return fv(static_cast<u32>(127 + n) << 23);
    else return fv(static_cast<u64>(1023 + n) << 52);
}

// x * 2^n for finite x without the host raising overflow: a result too large for a double becomes an infinity (the
// conversion below saturates it anyway). The multiplication otherwise is exact.
G_INLINE f64 scale_pow2(f64 x, u32 n) {
#pragma clang fp exceptions(strict)
    const u64 bits = fb(x);
    const u32 exponent = static_cast<u32>(bits >> 52) & 0x7FF;
    if (exponent != 0 && exponent + n >= 0x7FF) return fv((bits & kF64Sign) | kF64Exponent);
    return x * pow2<f64>(static_cast<int>(n));
}

// FCVTxS / FCVTxU: float to integer, rounded per Mode (0 nearest even, 1 +inf, 2 -inf, 3 zero, 4 nearest
// away), saturating, NaN -> 0. `fbits` fractional bits (0 for the plain forms). A NaN or a result outside the range raises
// IOC, an inexact one IXC (in Context::fpsr; SSE has no such conversion to raise them).
template <class I, int Mode, class F>
G_INLINE I fp_to_int(Context& c, F a, u32 fbits) {
    f64 x = static_cast<f64>(a);
    if (__builtin_expect(x != x, 0)) {
        c.fpsr |= kFpsrIoc;
        return 0;
    }
    if (fbits) x = scale_pow2(x, fbits);
    const f64 exact = x;
    if constexpr (Mode == 0) x = __builtin_roundeven(x);
    else if constexpr (Mode == 1) x = __builtin_ceil(x);
    else if constexpr (Mode == 2) x = __builtin_floor(x);
    else if constexpr (Mode == 3) x = __builtin_trunc(x);
    else x = round_away(x);
    I result;
    bool in_range = true;
    if constexpr (std::is_same_v<I, s32>) {
        if (x >= 2147483648.0) result = INT32_MAX, in_range = false;
        else if (x < -2147483648.0) result = INT32_MIN, in_range = false;
        else result = static_cast<s32>(x);
    } else if constexpr (std::is_same_v<I, u32>) {
        if (x >= 4294967296.0) result = UINT32_MAX, in_range = false;
        else if (x < 0.0) result = 0, in_range = false;
        else result = static_cast<u32>(x);
    } else if constexpr (std::is_same_v<I, s64>) {
        if (x >= 9223372036854775808.0) result = INT64_MAX, in_range = false;
        else if (x < -9223372036854775808.0) result = INT64_MIN, in_range = false;
        else result = static_cast<s64>(x);
    } else {
        if (x >= 18446744073709551616.0) result = UINT64_MAX, in_range = false;
        else if (x < 0.0) result = 0, in_range = false;
        else {
            // x is a whole number below 2^64, and the compiler's usual sequence subtracts 2^63 on a path it also
            // computes speculatively (inexact for most inputs, which the host would flag). Two exact halves instead.
            const s64 high = static_cast<s64>(__builtin_trunc(x * 2.3283064365386963e-10));  // x / 2^32
            result = (static_cast<u64>(high) << 32) | static_cast<u64>(static_cast<s64>(x - static_cast<f64>(high) * 4294967296.0));
        }
    }
    if (__builtin_expect(!in_range, 0)) c.fpsr |= kFpsrIoc;
    else if (x != exact) c.fpsr |= kFpsrIxc;
    return result;
}

// SCVTF / UCVTF: integer to float, rounded per the host (FPCR) rounding mode, `fbits` fractional bits.
template <class F, class I>
G_INLINE F int_to_fp(I v, u32 fbits) {
    // The value goes through a general register: without that the optimizer may convert the whole vector register the
    // value came from (all its lanes, with the host flagging the inexact ones) or fold a conversion of a constant using
    // round-to-nearest whatever the FPCR says.
    __asm__("" : "+r"(v));
    F r;
    if constexpr (std::is_same_v<I, u64>) {
        // x86 converts signed 64-bit integers only (AVX-512 has the unsigned form), and the usual sequence for a value
        // with the top bit set rounds twice and gives -0.0 for 0 in the round-down mode. Halving it with the lost bit
        // kept as a sticky bit gives one rounding in any mode.
        if (static_cast<s64>(v) >= 0) r = static_cast<F>(static_cast<s64>(v));
        else r = static_cast<F>(static_cast<s64>((v >> 1) | (v & 1))) * static_cast<F>(2.0);
    } else {
        r = static_cast<F>(v);
    }
    if (fbits) r *= pow2<F>(-static_cast<int>(fbits));
    return r;
}

// FCVT between precisions. NaNs go through FPConvertNaN. Arm judges underflow before rounding and x86 after it, so a
// narrowing that rounds up to the smallest normal raises UFC here (its operand is compared as bits, which raises nothing).
G_INLINE f64 fcvt_to_f64(Context& c, f32 a) {
    const f64 r = static_cast<f64>(a);
    if (__builtin_expect(r != r, 0)) return fv(fp_convert_nan(c, fb(a), 32, 64));
    return r;
}
G_INLINE f32 fcvt_to_f32(Context& c, f64 a) {
#pragma clang fp exceptions(strict)
    const f32 r = static_cast<f32>(a);
    if (__builtin_expect(minimum_normal(r), 0) && (fb(a) & ~kF64Sign) < 0x3810000000000000ull) c.fpsr |= kFpsrUfc | kFpsrIxc;  // below 2^-126
    if (__builtin_expect(r != r, 0)) return fv(static_cast<u32>(fp_convert_nan(c, fb(a), 64, 32)));
    return r;
}
G_INLINE f32 fcvt_f16_to_f32(Context& c, u16 h) {
    if ((c.fpcr & kFpcrAhp) && (h & 0x7c00) == 0x7c00)
        return fv((u32(h & 0x8000) << 16) | (143u << 23) | (u32(h & 0x3ff) << 13));
    const f32 r = _cvtsh_ss(h);
    if (__builtin_expect(r != r, 0)) return fv(static_cast<u32>(fp_convert_nan(c, h, 16, 32)));
    return r;
}
G_INLINE f64 fcvt_f16_to_f64(Context& c, u16 h) {
    if (c.fpcr & kFpcrAhp) return static_cast<f64>(fcvt_f16_to_f32(c, h));
    const f64 r = static_cast<f64>(_cvtsh_ss(h));
    if (__builtin_expect(r != r, 0)) return fv(fp_convert_nan(c, h, 16, 64));
    return r;
}
G_INLINE u16 fcvt_f32_to_f16(Context& c, f32 a) {
    if (c.fpcr & kFpcrAhp) {
        if (is_nan_bits(a)) { c.fpsr |= kFpsrIoc; return static_cast<u16>((fb(a) >> 16) & 0x8000); }
        return fp_f64_to_f16(c, fb(static_cast<f64>(a)));
    }
    const u16 r = _cvtss_sh(a, _MM_FROUND_CUR_DIRECTION);
    if (__builtin_expect((r & 0x7FFF) == 0x0400, 0) && (fb(a) & 0x7FFFFFFFu) < 0x38800000u) c.fpsr |= kFpsrUfc | kFpsrIxc;  // below 2^-14
    if (__builtin_expect(a != a, 0)) return static_cast<u16>(fp_convert_nan(c, fb(a), 32, 16));
    return r;
}

// FRECPS / FRSQRTS: the fused Newton steps (2 - a*b, (3 - a*b) / 2); infinity times zero gives the constant.
template <class F>
G_INLINE F frecps(Context& c, F a, F b) {
    a = fneg(a);
    if (__builtin_expect(a != a || b != b, 0)) return nan2(c, a, b);
    if ((__builtin_isinf(a) && b == 0) || (a == 0 && __builtin_isinf(b))) return static_cast<F>(2.0);
    return fmuladd(c, a, b, static_cast<F>(2.0));
}
template <class F>
G_INLINE F frsqrts(Context& c, F a, F b) {
    a = fneg(a);
    if (__builtin_expect(a != a || b != b, 0)) return nan2(c, a, b);
    if ((__builtin_isinf(a) && b == 0) || (a == 0 && __builtin_isinf(b))) return static_cast<F>(1.5);
    // (3 - a*b) / 2 with one rounding. Rounding 3 - a*b first and halving it is the same unless the sum overflows while
    // the half does not, so a product of 2^126 or more (float; 2^1022 for double), judged from the exponent fields
    // without raising a host flag, is computed as (a/2)*b + 1.5 (a is then large enough to halve exactly).
    constexpr int fraction_bits = sizeof(F) == 4 ? 23 : 52, exponent_mask = sizeof(F) == 4 ? 0xFF : 0x7FF, threshold = sizeof(F) == 4 ? 380 : 3068;
    const int ea = static_cast<int>((fb(a) >> fraction_bits) & exponent_mask), eb = static_cast<int>((fb(b) >> fraction_bits) & exponent_mask);
    if (__builtin_expect(ea + eb >= threshold, 0)) return fmuladd(c, a * static_cast<F>(0.5), b, static_cast<F>(1.5));
    return fmuladd(c, a, b, static_cast<F>(3.0)) * static_cast<F>(0.5);
}
template <class F>
G_INLINE F frecpe(Context& c, F a) {
    if constexpr (sizeof(F) == 4) return fv(fp_recpe_32(c, fb(a)));
    else return fv(fp_recpe_64(c, fb(a)));
}
template <class F>
G_INLINE F frsqrte(Context& c, F a) {
    if constexpr (sizeof(F) == 4) return fv(fp_rsqrte_32(c, fb(a)));
    else return fv(fp_rsqrte_64(c, fb(a)));
}
template <class F>
G_INLINE F frecpx(Context& c, F a) {
    if constexpr (sizeof(F) == 4) return fv(fp_recpx_32(c, fb(a)));
    else return fv(fp_recpx_64(c, fb(a)));
}
// FMULX: like FMUL, but infinity times zero gives 2.0 (with the sign of the product's operands).
template <class F>
G_INLINE F fmulx(Context& c, F a, F b) {
    if (__builtin_expect(a != a || b != b, 0)) return nan2(c, a, b);
    if ((__builtin_isinf(a) && b == 0) || (a == 0 && __builtin_isinf(b))) return __builtin_signbit(a) != __builtin_signbit(b) ? static_cast<F>(-2.0) : static_cast<F>(2.0);
    return fmul(c, a, b);
}

}  // namespace ttyd
