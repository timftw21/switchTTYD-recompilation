// Floating-point slow paths for guest code: NaN results, FRECPE/FRSQRTE/FRECPX, narrowing conversions, FPCR and
// FPSR. The inline fast paths are in guest_fp.h; the Arm ARM pseudo-code each function follows is named in
// its comment (DDI 0487, "FPProcessNaNs", "FPRecipEstimate", "FPRSqrtEstimate", "FPConvertNaN", "FPRecipX").

#include <cmath>

#include "cpu/fp_estimate.h"
#include "cpu/guest.h"

namespace ttyd {

namespace {

constexpr u32 kDefaultNan32 = 0x7FC00000u;
constexpr u64 kDefaultNan64 = 0x7FF8000000000000ull;
constexpr u32 kFpcrDn = 1u << 25;

void raise_invalid() { _mm_setcsr(_mm_getcsr() | 0x1u); }
void raise_divide_by_zero() { _mm_setcsr(_mm_getcsr() | 0x4u); }
void raise_overflow() { _mm_setcsr(_mm_getcsr() | 0x28u); }  // overflow and inexact

bool dn(const Context& c) { return (c.fpcr & kFpcrDn) != 0; }
u32 rmode(const Context& c) { return (c.fpcr >> 22) & 3; }  // 0 nearest, 1 +inf, 2 -inf, 3 zero

bool nan32(u32 a) { return (a & 0x7FFFFFFFu) > 0x7F800000u; }
bool snan32(u32 a) { return nan32(a) && (a & 0x00400000u) == 0; }
bool nan64(u64 a) { return (a & 0x7FFFFFFFFFFFFFFFull) > 0x7FF0000000000000ull; }
bool snan64(u64 a) { return nan64(a) && (a & 0x0008000000000000ull) == 0; }

// FPProcessNaN for one operand known to be a NaN.
u32 process32(const Context& c, u32 a) {
    if (snan32(a)) raise_invalid();
    return dn(c) ? kDefaultNan32 : (a | 0x00400000u);
}
u64 process64(const Context& c, u64 a) {
    if (snan64(a)) raise_invalid();
    return dn(c) ? kDefaultNan64 : (a | 0x0008000000000000ull);
}

}  // namespace

u32 fp_nan1_32(Context& c, u32 a) {
    if (nan32(a)) return process32(c, a);
    raise_invalid();
    return kDefaultNan32;
}
u64 fp_nan1_64(Context& c, u64 a) {
    if (nan64(a)) return process64(c, a);
    raise_invalid();
    return kDefaultNan64;
}
u32 fp_nan2_32(Context& c, u32 a, u32 b) {
    if (snan32(a)) return process32(c, a);
    if (snan32(b)) return process32(c, b);
    if (nan32(a)) return process32(c, a);
    if (nan32(b)) return process32(c, b);
    raise_invalid();
    return kDefaultNan32;
}
u64 fp_nan2_64(Context& c, u64 a, u64 b) {
    if (snan64(a)) return process64(c, a);
    if (snan64(b)) return process64(c, b);
    if (nan64(a)) return process64(c, a);
    if (nan64(b)) return process64(c, b);
    raise_invalid();
    return kDefaultNan64;
}

// FPMulAdd: the Arm ARM calls FPProcessNaNs3 with the addend first (FPMulAdd(addend, op1, op2)), so a signalling NaN
// is taken from the addend, then op1, then op2, and the quiet NaNs in the same order. A quiet NaN addend loses to the
// invalid operation infinity * zero.
u32 fp_nan3_32(Context& c, u32 op1, u32 op2, u32 addend) {
    const bool fz = (c.fpcr & kFpcrFz) != 0;  // a denormal operand is a zero under FZ
    const auto is_inf = [](u32 v) { return (v & 0x7FFFFFFFu) == 0x7F800000u; };
    const auto is_zero = [fz](u32 v) { return (v & 0x7FFFFFFFu) == 0 || (fz && (v & 0x7F800000u) == 0); };
    if (nan32(addend) && !snan32(addend) && !nan32(op1) && !nan32(op2) && ((is_inf(op1) && is_zero(op2)) || (is_zero(op1) && is_inf(op2)))) {
        raise_invalid();
        return kDefaultNan32;
    }
    for (const u32 v : {addend, op1, op2})
        if (snan32(v)) return process32(c, v);
    for (const u32 v : {addend, op1, op2})
        if (nan32(v)) return process32(c, v);
    raise_invalid();
    return kDefaultNan32;
}
u64 fp_nan3_64(Context& c, u64 op1, u64 op2, u64 addend) {
    const bool fz = (c.fpcr & kFpcrFz) != 0;
    const auto is_inf = [](u64 v) { return (v & 0x7FFFFFFFFFFFFFFFull) == 0x7FF0000000000000ull; };
    const auto is_zero = [fz](u64 v) { return (v & 0x7FFFFFFFFFFFFFFFull) == 0 || (fz && (v & 0x7FF0000000000000ull) == 0); };
    if (nan64(addend) && !snan64(addend) && !nan64(op1) && !nan64(op2) && ((is_inf(op1) && is_zero(op2)) || (is_zero(op1) && is_inf(op2)))) {
        raise_invalid();
        return kDefaultNan64;
    }
    for (const u64 v : {addend, op1, op2})
        if (snan64(v)) return process64(c, v);
    for (const u64 v : {addend, op1, op2})
        if (nan64(v)) return process64(c, v);
    raise_invalid();
    return kDefaultNan64;
}

// FPConvertNaN: sign and payload kept (the top bits when narrowing), converted to a quiet NaN.
u64 fp_convert_nan(Context& c, u64 bits, u32 src_bits, u32 dst_bits) {
    const bool signalling = src_bits == 64 ? snan64(bits) : src_bits == 32 ? snan32(static_cast<u32>(bits)) : (bits & 0x7E00u) == 0x7C00u;
    if (signalling) raise_invalid();
    const u64 sign = (bits >> (src_bits - 1)) & 1;
    u64 frac51;  // fraction bits 50:0 in the double layout
    if (src_bits == 64) frac51 = bits & ((1ull << 51) - 1);
    else if (src_bits == 32) frac51 = (bits & 0x3FFFFFull) << 29;
    else frac51 = (bits & 0x1FFull) << 42;
    if (dn(c)) return dst_bits == 64 ? kDefaultNan64 : dst_bits == 32 ? kDefaultNan32 : 0x7E00u;
    if (dst_bits == 64) return (sign << 63) | 0x7FF8000000000000ull | frac51;
    if (dst_bits == 32) return (sign << 31) | 0x7FC00000u | (frac51 >> 29);
    return (sign << 15) | 0x7E00u | (frac51 >> 42);
}

namespace {

// The estimates of the Arm ARM's RecipEstimate and RecipSqrtEstimate are looked up in tables the compiler made from the reference loops (fp_estimate.h; the square root's loop took up
// to ~500 steps per call). `ttyd-tool cpu --smoke` compares every entry with the loops.
u32 recip_estimate(u32 a) { return recip_estimate_lookup(a); }           // a in 256..511
u32 recip_sqrt_estimate(u32 a) { return recip_sqrt_estimate_lookup(a); }  // a in 128..511

// True when a result of magnitude overflow goes to infinity under the FPCR rounding mode.
bool overflow_to_inf(const Context& c, bool sign) {
    switch (rmode(c)) {
        case 0: return true;
        case 1: return !sign;
        case 2: return sign;
        default: return false;
    }
}

template <int Bits>
struct Fmt;
template <> struct Fmt<32> { using U = u32; static constexpr int frac = 23, exp = 8; static constexpr u32 bias_x2 = 253, rsqrt_k = 380; };
template <> struct Fmt<64> { using U = u64; static constexpr int frac = 52, exp = 11; static constexpr u32 bias_x2 = 2045, rsqrt_k = 3068; };

template <int Bits>
typename Fmt<Bits>::U recpe(Context& c, typename Fmt<Bits>::U a) {
    using U = typename Fmt<Bits>::U;
    constexpr int fracbits = Fmt<Bits>::frac, expbits = Fmt<Bits>::exp;
    constexpr U fracmask = (static_cast<U>(1) << fracbits) - 1;
    constexpr U expmask = (static_cast<U>(1) << expbits) - 1;
    const U sign = a >> (Bits - 1);
    s64 exp = static_cast<s64>((a >> fracbits) & expmask);
    U frac = a & fracmask;
    const bool flush = (c.fpcr & kFpcrFz) != 0;
    if (exp == static_cast<s64>(expmask) && frac != 0) {
        if constexpr (Bits == 32) return fp_nan1_32(c, a);
        else return fp_nan1_64(c, a);
    }
    if (exp == static_cast<s64>(expmask)) return sign << (Bits - 1);  // infinity -> zero
    if (exp == 0 && (frac == 0 || flush)) {                           // zero (or flushed denormal) -> infinity
        raise_divide_by_zero();
        return (sign << (Bits - 1)) | (expmask << fracbits);
    }
    // A denormal below 2^-128 (2^-1024): the reciprocal overflows.
    const bool tiny = exp == 0 && (frac >> (fracbits - 2)) == 0;
    if (tiny) {
        raise_overflow();
        const bool inf = overflow_to_inf(c, sign != 0);
        return inf ? (sign << (Bits - 1)) | (expmask << fracbits) : (sign << (Bits - 1)) | ((expmask - 1) << fracbits) | fracmask;
    }
    // With flush-to-zero a result that would be denormal is flushed (|value| >= 2^126, 2^1022), and that raises UFC.
    if (flush && exp >= static_cast<s64>(Fmt<Bits>::bias_x2)) {
        _mm_setcsr(_mm_getcsr() | 0x10u);
        return sign << (Bits - 1);
    }
    // Scale to a 9-bit fixed point value 0.5 <= x < 1.0 and compute the result exponent.
    u64 f52 = Bits == 64 ? frac : static_cast<u64>(frac) << 29;
    if (exp == 0) {
        if (((f52 >> 51) & 1) == 0) {
            exp = -1;
            f52 = (f52 & ((1ull << 50) - 1)) << 2;
        } else {
            f52 = (f52 & ((1ull << 51) - 1)) << 1;
        }
    }
    const u32 scaled = 0x100u | static_cast<u32>((f52 >> 44) & 0xFF);
    s64 result_exp = static_cast<s64>(Fmt<Bits>::bias_x2) - exp;
    const u32 estimate = recip_estimate(scaled);
    u64 fraction = static_cast<u64>(estimate & 0xFF) << 44;
    if (result_exp == 0) {
        fraction = (1ull << 51) | (fraction >> 1);
    } else if (result_exp == -1) {
        fraction = (1ull << 50) | (fraction >> 2);
        result_exp = 0;
    }
    if constexpr (Bits == 32) return static_cast<u32>((sign << 31) | (static_cast<u32>(result_exp & 0xFF) << 23) | static_cast<u32>(fraction >> 29));
    else return (sign << 63) | (static_cast<u64>(result_exp & 0x7FF) << 52) | fraction;
}

template <int Bits>
typename Fmt<Bits>::U rsqrte(Context& c, typename Fmt<Bits>::U a) {
    using U = typename Fmt<Bits>::U;
    constexpr int fracbits = Fmt<Bits>::frac, expbits = Fmt<Bits>::exp;
    constexpr U fracmask = (static_cast<U>(1) << fracbits) - 1;
    constexpr U expmask = (static_cast<U>(1) << expbits) - 1;
    const U sign = a >> (Bits - 1);
    s64 exp = static_cast<s64>((a >> fracbits) & expmask);
    U frac = a & fracmask;
    const bool flush = (c.fpcr & kFpcrFz) != 0;
    if (exp == static_cast<s64>(expmask) && frac != 0) {
        if constexpr (Bits == 32) return fp_nan1_32(c, a);
        else return fp_nan1_64(c, a);
    }
    if (exp == 0 && (frac == 0 || flush)) {
        raise_divide_by_zero();
        return (sign << (Bits - 1)) | (expmask << fracbits);
    }
    if (sign) {
        raise_invalid();
        return Bits == 32 ? static_cast<U>(kDefaultNan32) : static_cast<U>(kDefaultNan64);
    }
    if (exp == static_cast<s64>(expmask)) return 0;  // +infinity -> +0
    u64 f52 = Bits == 64 ? frac : static_cast<u64>(frac) << 29;
    if (exp == 0) {
        while (((f52 >> 51) & 1) == 0) {
            f52 = (f52 & ((1ull << 51) - 1)) << 1;
            --exp;
        }
        f52 = (f52 & ((1ull << 51) - 1)) << 1;
    }
    u32 scaled;
    if ((exp & 1) == 0) scaled = 0x100u | static_cast<u32>((f52 >> 44) & 0xFF);
    else scaled = 0x80u | static_cast<u32>((f52 >> 45) & 0x7F);
    const s64 result_exp = (static_cast<s64>(Fmt<Bits>::rsqrt_k) - exp) / 2;
    const u32 estimate = recip_sqrt_estimate(scaled);
    const u64 fraction = static_cast<u64>(estimate & 0xFF) << 44;
    if constexpr (Bits == 32) return static_cast<u32>((static_cast<u32>(result_exp & 0xFF) << 23) | static_cast<u32>(fraction >> 29));
    else return (static_cast<u64>(result_exp & 0x7FF) << 52) | fraction;
}

template <int Bits>
typename Fmt<Bits>::U recpx(Context& c, typename Fmt<Bits>::U a) {
    using U = typename Fmt<Bits>::U;
    constexpr int fracbits = Fmt<Bits>::frac, expbits = Fmt<Bits>::exp;
    constexpr U expmask = (static_cast<U>(1) << expbits) - 1;
    const U fracmask = (static_cast<U>(1) << fracbits) - 1;
    if (((a >> fracbits) & expmask) == expmask && (a & fracmask) != 0) {
        if constexpr (Bits == 32) return fp_nan1_32(c, a);
        else return fp_nan1_64(c, a);
    }
    const U sign = a >> (Bits - 1);
    const U exp = (a >> fracbits) & expmask;
    const U result_exp = exp == 0 ? expmask - 1 : (~exp & expmask);
    return (sign << (Bits - 1)) | (result_exp << fracbits);
}

}  // namespace

u32 fp_recpe_32(Context& c, u32 a) { return recpe<32>(c, a); }
u64 fp_recpe_64(Context& c, u64 a) { return recpe<64>(c, a); }
u32 fp_rsqrte_32(Context& c, u32 a) { return rsqrte<32>(c, a); }
u64 fp_rsqrte_64(Context& c, u64 a) { return rsqrte<64>(c, a); }
u32 fp_recpx_32(Context& c, u32 a) { return recpx<32>(c, a); }
u64 fp_recpx_64(Context& c, u64 a) { return recpx<64>(c, a); }

// The halfway case of round_away (guest_fp.h): x is n + 0.5, so the sum is exact.
f32 fp_tie_away_32(f32 x) { return x + __builtin_copysignf(0.5f, x); }
f64 fp_tie_away_64(f64 x) { return x + __builtin_copysign(0.5, x); }

// URECPE / URSQRTE: unsigned estimates on the top bits of a 32-bit integer.
u32 guest_urecpe(u32 a) {
    if ((a >> 31) == 0) return 0xFFFFFFFFu;
    return (recip_estimate(a >> 23) & 0x1FFu) << 23;
}
u32 guest_ursqrte(u32 a) {
    if ((a >> 30) == 0) return 0xFFFFFFFFu;
    return (recip_sqrt_estimate(a >> 23) & 0x1FFu) << 23;
}

// FCVTXN: double to single, rounding to odd: an exact result is kept; an inexact one is truncated toward zero with its
// low bit set (overflow gives the largest finite value, not infinity).
f32 guest_fcvtxn(Context& c, f64 a) {
    if (a != a) return fv(static_cast<u32>(fp_convert_nan(c, fb(a), 64, 32)));
    const f32 nearest = static_cast<f32>(a);
    if (__builtin_isinf(a) || static_cast<f64>(nearest) == a) return nearest;
    f32 truncated = nearest;
    if (__builtin_isinf(nearest)) truncated = __builtin_copysignf(3.4028234663852886e+38f, nearest);  // overflow
    else if (std::fabs(static_cast<f64>(nearest)) > std::fabs(a)) truncated = std::nextafter(nearest, 0.0f);
    return fv(fb(truncated) | 1u);
}

// FCVT half <- double with one rounding, honouring FPCR.RMode.
u16 fp_f64_to_f16(Context& c, u64 bits) {
    const u32 sign = static_cast<u32>(bits >> 63) << 15;
    const u32 exp = static_cast<u32>((bits >> 52) & 0x7FF);
    const u64 frac = bits & ((1ull << 52) - 1);
    const bool alternate = (c.fpcr & kFpcrAhp) != 0;
    if (exp == 0x7FF) {
        if (alternate) { c.fpsr |= kFpsrIoc; return static_cast<u16>(sign | (frac ? 0 : 0x7fff)); }
        if (frac) return static_cast<u16>(fp_convert_nan(c, bits, 64, 16));
        return static_cast<u16>(sign | 0x7C00u);
    }
    if (exp == 0 && frac == 0) return static_cast<u16>(sign);
    u64 mant = exp == 0 ? frac : (frac | (1ull << 52));
    const s32 e = exp == 0 ? -1022 : static_cast<s32>(exp) - 1023;
    // Half normals have e in [-14, 15] and keep 11 bits; below that the shift grows (denormals).
    s32 shift = 42;
    if (e < -14) shift += -14 - e;
    u64 keep, rem, half;
    if (shift >= 64) {
        keep = 0;
        rem = mant;
        half = shift == 64 ? (1ull << 63) : ~0ull;  // beyond 2^64 the remainder is always below half
        if (shift > 64) half = ~0ull;
    } else {
        keep = mant >> shift;
        rem = mant & ((1ull << shift) - 1);
        half = 1ull << (shift - 1);
    }
    const bool negative = sign != 0;
    bool up = false;
    switch (rmode(c)) {
        case 0: up = shift > 64 ? false : (rem > half || (rem == half && (keep & 1))); break;
        case 1: up = !negative && rem != 0; break;
        case 2: up = negative && rem != 0; break;
        default: up = false; break;
    }
    if (alternate && (e > 16 || (e == 16 && keep + up >= 2048))) {
        c.fpsr |= kFpsrIoc;
        return static_cast<u16>(sign | 0x7fff);
    }
    if (rem != 0) {
        if (shift >= 64 || e < -14) _mm_setcsr(_mm_getcsr() | 0x30u);  // underflow, inexact
        else _mm_setcsr(_mm_getcsr() | 0x20u);
    }
    u32 result;
    if (e >= -14) {
        const u32 value = static_cast<u32>(((e + 15) << 10) + (static_cast<u32>(keep) - 1024u)) + (up ? 1u : 0u);
        result = value;
        if (!alternate && result >= 0x7C00u) {  // overflow
            raise_overflow();
            const bool inf = overflow_to_inf(c, negative);
            result = inf ? 0x7C00u : 0x7BFFu;
        }
    } else {
        result = static_cast<u32>(keep) + (up ? 1u : 0u);  // a carry into bit 10 gives the smallest normal
    }
    return static_cast<u16>(sign | result);
}

// Only rounding up to the smallest normal can hide an Arm underflow. Recompute
// toward zero to locate the exact result relative to that boundary.
template<class F>
static void test_tininess(Context& c, F a, F b, F addend, FpProduct op) {
#pragma STDC FENV_ACCESS ON
    const auto saved = _mm_getcsr();
    _mm_setcsr(saved | 0x6000u);
    volatile F truncated;
    if (op == FpProduct::Multiply) truncated = a * b;
    else if (op == FpProduct::Divide) truncated = a / b;
    else truncated = std::fma(a, b, addend);
    const F value = truncated;
    _mm_setcsr(saved);
    if (!minimum_normal(value)) c.fpsr |= 0x18u;
}
void check_tininess(Context& c, f32 a, f32 b, f32 d, FpProduct op) { test_tininess(c, a, b, d, op); }
void check_tininess(Context& c, f64 a, f64 b, f64 d, FpProduct op) { test_tininess(c, a, b, d, op); }

// ---- FPCR and FPSR ---------------------------------------------------------------------------------

namespace {

constexpr u32 kFpcrMask = 0x07C00000u;  // AHP, DN, FZ and RMode; the Cortex-A57 has no trap enables

u32 mxcsr_from_fpcr(u32 fpcr, u32 mxcsr) {
    static constexpr u32 rc[4] = {0, 2, 1, 3};  // Arm RMode -> x86 rounding control
    mxcsr &= ~(0x6000u | 0x8000u | 0x0040u);
    mxcsr |= rc[(fpcr >> 22) & 3] << 13;
    if (fpcr & kFpcrFz) mxcsr |= 0x8000u | 0x0040u;  // flush results and denormal inputs
    return mxcsr;
}

}  // namespace

void guest_fpcr_write(Context& c, u64 value) {
    c.fpcr = static_cast<u32>(value) & kFpcrMask;
    _mm_setcsr(mxcsr_from_fpcr(c.fpcr, _mm_getcsr()));
}

// The host's MXCSR is per thread, and a new thread starts with the operating system's default. Every thread that runs
// guest code calls this first: it programs the rounding mode and flush-to-zero from the context's FPCR and starts the
// exception flags at zero, with every host exception masked.
void cpu_thread_init(Context& c) {
    c.fpcr &= kFpcrMask;
    _mm_setcsr(mxcsr_from_fpcr(c.fpcr, 0x1F80u));
}

// IDC (an input denormal was flushed under FZ) is never taken from the host: its DE flag is raised for denormal operands
// when DAZ is off (where Arm raises nothing) and not at all when DAZ, our FZ, flushes them (where Arm raises IDC). It
// stays in Context::fpsr, which the guest can write; nothing raises it yet (see the milestone report).
u32 guest_fpsr_read(Context& c) {
    const u32 m = _mm_getcsr();
    u32 r = c.fpsr & (kFpsrQc | kFpsrFlags);  // QC and the flags the helpers raised themselves
    r |= (m & 0x1u);                // IE -> IOC
    r |= ((m >> 2) & 0x1u) << 1;    // ZE -> DZC
    r |= ((m >> 3) & 0x1u) << 2;    // OE -> OFC
    r |= ((m >> 4) & 0x1u) << 3;    // UE -> UFC
    r |= ((m >> 5) & 0x1u) << 4;    // PE -> IXC
    return r;
}

namespace {
void write_status(Context& c, u32 v, u32 m) {
    c.fpsr = v & (kFpsrQc | 0x80u);  // QC and IDC stay in the context; the other flags go to the host
    m |= (v & 0x1u);                 // IOC -> IE
    m |= ((v >> 1) & 1u) << 2;       // DZC -> ZE
    m |= ((v >> 2) & 1u) << 3;       // OFC -> OE
    m |= ((v >> 3) & 1u) << 4;       // UFC -> UE
    m |= ((v >> 4) & 1u) << 5;       // IXC -> PE
    _mm_setcsr(m);
}

// At a native call boundary both control and status come from the guest.
// Restore them with one MXCSR write, without reading the host's flags.
void restore_guest_fp(Context& c) {
    c.fpcr &= kFpcrMask;
    write_status(c, c.fpsr, mxcsr_from_fpcr(c.fpcr, 0x1F80u));
}

thread_local FpDomain current_domain = FpDomain::Guest;
}
void guest_fpsr_write(Context& c, u64 value) {
    write_status(c, static_cast<u32>(value), _mm_getcsr() & ~0x3Fu);
}

FpScope::FpScope(Context& context, FpDomain domain) : c(context), target(domain), changed(current_domain != domain) {
    if (!changed) return;
    current_domain = target;
    if (target == FpDomain::Host) {
        c.fpsr = guest_fpsr_read(c);
        _mm_setcsr(0x1f80);
    } else {
        saved = _mm_getcsr();
        restore_guest_fp(c);
    }
}
FpScope::~FpScope() {
    if (!changed) return;
    if (target == FpDomain::Guest) {
        c.fpsr = guest_fpsr_read(c);
        _mm_setcsr(saved);
        current_domain = FpDomain::Host;
    } else {
        restore_guest_fp(c);
        current_domain = FpDomain::Guest;
    }
}

}  // namespace ttyd
