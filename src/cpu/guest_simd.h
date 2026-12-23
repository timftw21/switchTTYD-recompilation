#pragma once
// Advanced SIMD (NEON) for guest code (included by guest.h).
//
// A vector register is a V128. Every helper takes and returns whole V128 values and works on lanes of
// the element type T (u8, s8, ..., u64, s64, f32, f64), so the signedness of an operation is chosen by the
// instruction (SMAX versus UMAX) when the emitter picks T. Instructions on a 64-bit arrangement (Q = 0)
// are emitted as m64(op(m64(a), m64(b))): the unused half of the inputs is zeroed first (so it cannot
// saturate or raise QC) and the result's upper half is cleared like the hardware does.
// Operations that depend on the lane count of the arrangement (pairwise, across lanes, permutes) take N.
//
// Saturating operations set FPSR.QC through the context. Floating-point lane operations use the scalar
// helpers' NaN rules (guest_fp.h).

#include "cpu/context.h"

namespace ttyd {

template <class T>
using Vec = T __attribute__((vector_size(16)));

template <class T>
inline constexpr int Lanes = 16 / static_cast<int>(sizeof(T));

template <class T>
struct WideOf;
template <> struct WideOf<s8> { using type = s16; };
template <> struct WideOf<u8> { using type = u16; };
template <> struct WideOf<s16> { using type = s32; };
template <> struct WideOf<u16> { using type = u32; };
template <> struct WideOf<s32> { using type = s64; };
template <> struct WideOf<u32> { using type = u64; };
template <class T>
using Wide = typename WideOf<T>::type;

template <class T>
using Sg = std::make_signed_t<T>;
template <class T>
using Un = std::make_unsigned_t<T>;

template <class T>
G_INLINE Vec<T> as(V128 v) {
    return __builtin_bit_cast(Vec<T>, v);
}
template <class T>
G_INLINE V128 fr(Vec<T> v) {
    return __builtin_bit_cast(V128, v);
}
G_INLINE V128 m64(V128 v) { return V128{v[0], 0}; }
G_INLINE V128 hi64(V128 v) { return V128{v[1], 0}; }         // the upper half as a 64-bit value (the "2" instructions)
G_INLINE V128 ins_hi64(V128 d, V128 low64) { return V128{d[0], low64[0]}; }  // narrow "2" forms: result goes to the upper half
G_INLINE bool any_set(V128 m) { return (m[0] | m[1]) != 0; }
G_INLINE void qc(Context& c) { c.fpsr |= kFpsrQc; }

// ---- lane move, dup, insert, extract --------------------------------------------------------------

template <class T>
G_INLINE T lane(V128 v, int i) {
    return as<T>(v)[i];
}
template <class T>
G_INLINE V128 vdup(V128 v, int i) {
    return fr<T>(Vec<T>{} + as<T>(v)[i]);
}
template <class T>
G_INLINE V128 vdup_gpr(u64 x) {
    return fr<T>(Vec<T>{} + static_cast<T>(x));
}
template <class T>
G_INLINE V128 vins(V128 d, int i, T x) {
    Vec<T> r = as<T>(d);
    r[i] = x;
    return fr<T>(r);
}
// A scalar register holding lane 0 of T-sized results.
template <class T>
using BitsOf = std::conditional_t<sizeof(T) == 1, u8, std::conditional_t<sizeof(T) == 2, u16, std::conditional_t<sizeof(T) == 4, u32, u64>>>;
template <class T>
G_INLINE V128 sc(V128 v) {
    return V128{static_cast<u64>(__builtin_bit_cast(BitsOf<T>, as<T>(v)[0])), 0};
}

// ---- three-same integer ----------------------------------------------------------------------------

template <class T> G_INLINE V128 vadd(V128 a, V128 b) { return fr<T>(as<T>(a) + as<T>(b)); }
template <class T> G_INLINE V128 vsub(V128 a, V128 b) { return fr<T>(as<T>(a) - as<T>(b)); }
template <class T> G_INLINE V128 vmul(V128 a, V128 b) { return fr<T>(as<T>(a) * as<T>(b)); }
template <class T> G_INLINE V128 vmla(V128 acc, V128 a, V128 b) { return fr<T>(as<T>(acc) + as<T>(a) * as<T>(b)); }
template <class T> G_INLINE V128 vmls(V128 acc, V128 a, V128 b) { return fr<T>(as<T>(acc) - as<T>(a) * as<T>(b)); }
G_INLINE V128 vand(V128 a, V128 b) { return a & b; }
G_INLINE V128 vorr(V128 a, V128 b) { return a | b; }
G_INLINE V128 veor(V128 a, V128 b) { return a ^ b; }
G_INLINE V128 vbic(V128 a, V128 b) { return a & ~b; }
G_INLINE V128 vorn(V128 a, V128 b) { return a | ~b; }
G_INLINE V128 vnot(V128 a) { return ~a; }
G_INLINE V128 vbsl(V128 d, V128 n, V128 m) { return (d & n) | (~d & m); }  // d selects
G_INLINE V128 vbit(V128 d, V128 n, V128 m) { return d ^ ((d ^ n) & m); }    // insert n where m is set
G_INLINE V128 vbif(V128 d, V128 n, V128 m) { return d ^ ((d ^ n) & ~m); }   // insert n where m is clear

template <class T> G_INLINE V128 vcmeq(V128 a, V128 b) { return __builtin_bit_cast(V128, as<T>(a) == as<T>(b)); }
template <class T> G_INLINE V128 vcmgt(V128 a, V128 b) { return __builtin_bit_cast(V128, as<T>(a) > as<T>(b)); }
template <class T> G_INLINE V128 vcmge(V128 a, V128 b) { return __builtin_bit_cast(V128, as<T>(a) >= as<T>(b)); }
template <class T> G_INLINE V128 vcmtst(V128 a, V128 b) { return __builtin_bit_cast(V128, (as<T>(a) & as<T>(b)) != Vec<T>{}); }

template <class T> G_INLINE V128 vmax(V128 a, V128 b) { return fr<T>(__builtin_elementwise_max(as<T>(a), as<T>(b))); }
template <class T> G_INLINE V128 vmin(V128 a, V128 b) { return fr<T>(__builtin_elementwise_min(as<T>(a), as<T>(b))); }
template <class T> G_INLINE V128 vabd(V128 a, V128 b) {
    const Vec<T> x = as<T>(a), y = as<T>(b);
    return fr<T>(__builtin_elementwise_max(x, y) - __builtin_elementwise_min(x, y));
}
template <class T> G_INLINE V128 vaba(V128 acc, V128 a, V128 b) { return fr<T>(as<T>(acc) + as<T>(vabd<T>(a, b))); }
// Halving add, rounding halving add and halving subtract without widening.
template <class T> G_INLINE V128 vhadd(V128 a, V128 b) {
    const Vec<T> x = as<T>(a), y = as<T>(b);
    return fr<T>((x & y) + ((x ^ y) >> 1));
}
template <class T> G_INLINE V128 vrhadd(V128 a, V128 b) {
    const Vec<T> x = as<T>(a), y = as<T>(b);
    return fr<T>((x | y) - ((x ^ y) >> 1));
}
template <class T> G_INLINE V128 vhsub(V128 a, V128 b) {
    const Vec<T> x = as<T>(a), y = as<T>(b);
    return fr<T>((x >> 1) - (y >> 1) - ((~x) & y & 1));
}
template <class T> G_INLINE V128 vabs(V128 a) {
    const Vec<T> x = as<T>(a);
    const Vec<T> m = x >> (sizeof(T) * 8 - 1);
    return fr<T>((x ^ m) - m);
}
template <class T> G_INLINE V128 vneg(V128 a) { return fr<T>(Vec<T>{} - as<T>(a)); }

// ---- saturation --------------------------------------------------------------------------------------

template <class T>
G_INLINE T clamp_to(__int128 v, bool& sat) {
    constexpr __int128 lo = std::is_signed_v<T> ? -(static_cast<__int128>(1) << (sizeof(T) * 8 - 1)) : 0;
    constexpr __int128 hi = std::is_signed_v<T> ? (static_cast<__int128>(1) << (sizeof(T) * 8 - 1)) - 1 : (static_cast<__int128>(1) << (sizeof(T) * 8)) - 1;
    if (v < lo) { sat = true; return static_cast<T>(lo); }
    if (v > hi) { sat = true; return static_cast<T>(hi); }
    return static_cast<T>(v);
}

template <class T> G_INLINE V128 vqadd(Context& c, V128 a, V128 b) {
    const Vec<T> x = as<T>(a), y = as<T>(b);
    const Vec<T> r = __builtin_elementwise_add_sat(x, y);
    if (__builtin_expect(any_set(__builtin_bit_cast(V128, r != x + y)), 0)) qc(c);
    return fr<T>(r);
}
template <class T> G_INLINE V128 vqsub(Context& c, V128 a, V128 b) {
    const Vec<T> x = as<T>(a), y = as<T>(b);
    const Vec<T> r = __builtin_elementwise_sub_sat(x, y);
    if (__builtin_expect(any_set(__builtin_bit_cast(V128, r != x - y)), 0)) qc(c);
    return fr<T>(r);
}
// SUQADD (T signed): signed accumulator + unsigned operand; USQADD (T unsigned): the reverse.
template <class T> G_INLINE V128 vsqadd(Context& c, V128 acc, V128 a) {
    using O = std::conditional_t<std::is_signed_v<T>, Un<T>, Sg<T>>;
    Vec<T> r = as<T>(acc);
    const Vec<T> x = as<T>(acc);
    const Vec<O> y = as<O>(a);
    bool sat = false;
    for (int i = 0; i < Lanes<T>; ++i) r[i] = clamp_to<T>(static_cast<__int128>(x[i]) + static_cast<__int128>(y[i]), sat);
    if (sat) qc(c);
    return fr<T>(r);
}
template <class T> G_INLINE V128 vqabs(Context& c, V128 a) {
    Vec<T> r = as<T>(a);
    bool sat = false;
    for (int i = 0; i < Lanes<T>; ++i) r[i] = clamp_to<T>(r[i] < 0 ? -static_cast<__int128>(r[i]) : static_cast<__int128>(r[i]), sat);
    if (sat) qc(c);
    return fr<T>(r);
}
template <class T> G_INLINE V128 vqneg(Context& c, V128 a) {
    Vec<T> r = as<T>(a);
    bool sat = false;
    for (int i = 0; i < Lanes<T>; ++i) r[i] = clamp_to<T>(-static_cast<__int128>(r[i]), sat);
    if (sat) qc(c);
    return fr<T>(r);
}

// ---- shifts ------------------------------------------------------------------------------------------

// Shift by the signed low byte of each lane of b (SSHL, USHL, SRSHL, URSHL and the saturating forms).
// Positive shifts left, negative shifts right (rounding for the R forms). Done in 128-bit arithmetic.
template <class T, bool Round, bool Sat>
G_INLINE V128 vshl_reg_impl(Context* c, V128 a, V128 b) {
    Vec<T> x = as<T>(a), r = x;
    const Vec<T> sh = as<T>(b);
    bool sat = false;
    for (int i = 0; i < Lanes<T>; ++i) {
        const int s = static_cast<s8>(sh[i]);
        const __int128 v = x[i];
        __int128 w;
        if (s >= 0) {
            constexpr int width = sizeof(T) * 8;
            if (s < width) w = v << s;
            else if constexpr (Sat) {
                const __int128 limit = static_cast<__int128>(1) << width;
                w = v == 0 ? 0 : v < 0 ? -limit : limit;
            } else w = 0;
        } else {
            const int n = -s > 100 ? 100 : -s;
            w = Round ? (v + (static_cast<__int128>(1) << (n - 1))) >> n : v >> n;
        }
        if constexpr (Sat) r[i] = clamp_to<T>(w, sat);
        else r[i] = static_cast<T>(w);
            }
    if constexpr (Sat) {
        if (sat) qc(*c);
    }
    return fr<T>(r);
}
template <class T> G_INLINE V128 vshl_reg(V128 a, V128 b) {
    return vshl_reg_impl<T, false, false>(nullptr, a, b);
}
template <class T> G_INLINE V128 vrshl_reg(V128 a, V128 b) {
    return vshl_reg_impl<T, true, false>(nullptr, a, b);
}
template <class T> G_INLINE V128 vqshl_reg(Context& c, V128 a, V128 b) { return vshl_reg_impl<T, false, true>(&c, a, b); }
template <class T> G_INLINE V128 vqrshl_reg(Context& c, V128 a, V128 b) { return vshl_reg_impl<T, true, true>(&c, a, b); }

// Shifts by an immediate. T selects arithmetic (signed) or logical (unsigned) right shifts.
template <class T> G_INLINE V128 vshl_imm(V128 a, int n) { return fr<T>(as<T>(a) << n); }
template <class T> G_INLINE V128 vshr(V128 a, int n) {
    constexpr int bits = sizeof(T) * 8;
    if (n >= bits) {
        if constexpr (std::is_signed_v<T>) return fr<T>(as<T>(a) >> (bits - 1));
        else return V128{0, 0};
    }
    return fr<T>(as<T>(a) >> n);
}
template <class T> G_INLINE V128 vsra(V128 acc, V128 a, int n) { return fr<T>(as<T>(acc) + as<T>(vshr<T>(a, n))); }
template <class T> G_INLINE V128 vrshr(V128 a, int n) {
    Vec<T> r = as<T>(a);
    for (int i = 0; i < Lanes<T>; ++i) r[i] = static_cast<T>((static_cast<__int128>(r[i]) + (static_cast<__int128>(1) << (n - 1))) >> n);
    return fr<T>(r);
}
template <class T> G_INLINE V128 vrsra(V128 acc, V128 a, int n) { return fr<T>(as<T>(acc) + as<T>(vrshr<T>(a, n))); }
// SRI: shift right and insert (keeps the top n bits of each destination lane). SLI: shift left and insert.
template <class T> G_INLINE V128 vsri(V128 d, V128 a, int n) {
    constexpr int bits = sizeof(T) * 8;
    using U = Un<T>;
    const Vec<U> x = as<U>(a), dv = as<U>(d);
    const U keep = n >= bits ? static_cast<U>(~static_cast<U>(0)) : static_cast<U>(~(static_cast<U>(~static_cast<U>(0)) >> n));
    return fr<U>((dv & keep) | (n >= bits ? Vec<U>{} : (x >> n)));
}
template <class T> G_INLINE V128 vsli(V128 d, V128 a, int n) {
    using U = Un<T>;
    const Vec<U> x = as<U>(a), dv = as<U>(d);
    const U keep = static_cast<U>((static_cast<U>(1) << n) - 1);
    return fr<U>((dv & keep) | (x << n));
}
template <class T> G_INLINE V128 vqshl_imm(Context& c, V128 a, int n) {
    Vec<T> r = as<T>(a);
    bool sat = false;
    for (int i = 0; i < Lanes<T>; ++i) r[i] = clamp_to<T>(static_cast<__int128>(r[i]) << n, sat);
    if (sat) qc(c);
    return fr<T>(r);
}
// SQSHLU: signed input, unsigned saturated result.
template <class T> G_INLINE V128 vqshlu(Context& c, V128 a, int n) {
    using U = Un<T>;
    const Vec<T> x = as<T>(a);
    Vec<U> r{};
    bool sat = false;
    for (int i = 0; i < Lanes<T>; ++i) r[i] = clamp_to<U>(static_cast<__int128>(x[i]) << n, sat);
    if (sat) qc(c);
    return fr<U>(r);
}

// ---- pairwise, across lanes ----------------------------------------------------------------------------

template <class T, int N, class F>
G_INLINE V128 pairwise(V128 a, V128 b, F f) {
    const Vec<T> x = as<T>(a), y = as<T>(b);
    Vec<T> r{};
    for (int i = 0; i < N / 2; ++i) {
        r[i] = f(x[2 * i], x[2 * i + 1]);
        r[N / 2 + i] = f(y[2 * i], y[2 * i + 1]);
    }
    return fr<T>(r);
}
template <class T, int N> G_INLINE V128 vaddp(V128 a, V128 b) { return pairwise<T, N>(a, b, [](T p, T q) { return static_cast<T>(p + q); }); }
template <class T, int N> G_INLINE V128 vmaxp(V128 a, V128 b) { return pairwise<T, N>(a, b, [](T p, T q) { return p > q ? p : q; }); }
template <class T, int N> G_INLINE V128 vminp(V128 a, V128 b) { return pairwise<T, N>(a, b, [](T p, T q) { return p < q ? p : q; }); }
template <class F, int N> G_INLINE V128 vfaddp(Context& c, V128 a, V128 b) { return pairwise<F, N>(a, b, [&](F p, F q) { return fadd(c, p, q); }); }
template <class F, int N> G_INLINE V128 vfmaxp(Context& c, V128 a, V128 b) { return pairwise<F, N>(a, b, [&](F p, F q) { return fpmax(c, p, q); }); }
template <class F, int N> G_INLINE V128 vfminp(Context& c, V128 a, V128 b) { return pairwise<F, N>(a, b, [&](F p, F q) { return fpmin(c, p, q); }); }
template <class F, int N> G_INLINE V128 vfmaxnmp(Context& c, V128 a, V128 b) { return pairwise<F, N>(a, b, [&](F p, F q) { return fpmaxnm(c, p, q); }); }
template <class F, int N> G_INLINE V128 vfminnmp(Context& c, V128 a, V128 b) { return pairwise<F, N>(a, b, [&](F p, F q) { return fpminnm(c, p, q); }); }

// Reductions over the first N lanes. The floating-point ones reduce as a tree like the Arm ARM's Reduce().
template <class T, int N>
G_INLINE u64 vaddv(V128 a) {
    const Vec<T> x = as<T>(a);
    T r = 0;
    for (int i = 0; i < N; ++i) r = static_cast<T>(r + x[i]);
    return static_cast<u64>(static_cast<Un<T>>(r));
}
// SADDLV / UADDLV: the sum in twice the element width (T selects the signedness).
template <class T, int N>
G_INLINE u64 vaddlv(V128 a) {
    const Vec<T> x = as<T>(a);
    s64 r = 0;
    for (int i = 0; i < N; ++i) r += static_cast<s64>(x[i]);
    return static_cast<u64>(r);
}
template <class T, int N>
G_INLINE u64 vmaxv(V128 a) {
    const Vec<T> x = as<T>(a);
    T r = x[0];
    for (int i = 1; i < N; ++i) r = x[i] > r ? x[i] : r;
    return static_cast<u64>(static_cast<Un<T>>(r));
}
template <class T, int N>
G_INLINE u64 vminv(V128 a) {
    const Vec<T> x = as<T>(a);
    T r = x[0];
    for (int i = 1; i < N; ++i) r = x[i] < r ? x[i] : r;
    return static_cast<u64>(static_cast<Un<T>>(r));
}
template <int Op, class F>
G_INLINE F fp_reduce4(Context& c, V128 a) {  // Op: 0 max, 1 min, 2 maxnm, 3 minnm (four lanes)
    const Vec<F> x = as<F>(a);
    auto f = [&](F p, F q) {
        if constexpr (Op == 0) return fpmax(c, p, q);
        else if constexpr (Op == 1) return fpmin(c, p, q);
        else if constexpr (Op == 2) return fpmaxnm(c, p, q);
        else return fpminnm(c, p, q);
    };
    return f(f(x[0], x[1]), f(x[2], x[3]));
}

// ---- permutes ---------------------------------------------------------------------------------------------

template <class T, int N> G_INLINE V128 vzip1(V128 a, V128 b) {
    const Vec<T> x = as<T>(a), y = as<T>(b);
    Vec<T> r{};
    for (int i = 0; i < N / 2; ++i) { r[2 * i] = x[i]; r[2 * i + 1] = y[i]; }
    return fr<T>(r);
}
template <class T, int N> G_INLINE V128 vzip2(V128 a, V128 b) {
    const Vec<T> x = as<T>(a), y = as<T>(b);
    Vec<T> r{};
    for (int i = 0; i < N / 2; ++i) { r[2 * i] = x[N / 2 + i]; r[2 * i + 1] = y[N / 2 + i]; }
    return fr<T>(r);
}
template <class T, int N> G_INLINE V128 vuzp1(V128 a, V128 b) {
    const Vec<T> x = as<T>(a), y = as<T>(b);
    Vec<T> r{};
    for (int i = 0; i < N / 2; ++i) { r[i] = x[2 * i]; r[N / 2 + i] = y[2 * i]; }
    return fr<T>(r);
}
template <class T, int N> G_INLINE V128 vuzp2(V128 a, V128 b) {
    const Vec<T> x = as<T>(a), y = as<T>(b);
    Vec<T> r{};
    for (int i = 0; i < N / 2; ++i) { r[i] = x[2 * i + 1]; r[N / 2 + i] = y[2 * i + 1]; }
    return fr<T>(r);
}
template <class T, int N> G_INLINE V128 vtrn1(V128 a, V128 b) {
    const Vec<T> x = as<T>(a), y = as<T>(b);
    Vec<T> r{};
    for (int i = 0; i < N / 2; ++i) { r[2 * i] = x[2 * i]; r[2 * i + 1] = y[2 * i]; }
    return fr<T>(r);
}
template <class T, int N> G_INLINE V128 vtrn2(V128 a, V128 b) {
    const Vec<T> x = as<T>(a), y = as<T>(b);
    Vec<T> r{};
    for (int i = 0; i < N / 2; ++i) { r[2 * i] = x[2 * i + 1]; r[2 * i + 1] = y[2 * i + 1]; }
    return fr<T>(r);
}
// EXT: `bytes` is 8 (Q = 0) or 16; the result is bytes n[imm..] followed by m.
template <int Bytes>
G_INLINE V128 vext(V128 n, V128 m, int imm) {
    const Vec<u8> x = as<u8>(n), y = as<u8>(m);
    Vec<u8> r{};
    for (int i = 0; i < Bytes; ++i) r[i] = imm + i < Bytes ? x[imm + i] : y[imm + i - Bytes];
    return fr<u8>(r);
}
// REV64, REV32, REV16: reverse the elements inside each group of `Group` bytes.
template <class T, int Group>
G_INLINE V128 vrev(V128 a) {
    constexpr int per = Group / static_cast<int>(sizeof(T));
    const Vec<T> x = as<T>(a);
    Vec<T> r{};
    for (int i = 0; i < Lanes<T>; ++i) r[i ^ (per - 1)] = x[i];
    return fr<T>(r);
}
// TBL / TBX over `Regs` table registers (t0..t3); out-of-range indexes give zero (TBL) or keep d (TBX).
template <int Regs, bool Ext>
G_INLINE V128 vtbl(V128 d, V128 idx, V128 t0, V128 t1, V128 t2, V128 t3) {
    const __m128i index = __builtin_bit_cast(__m128i, idx);
    const V128 tables[4] = {t0, t1, t2, t3};
    __m128i r = _mm_setzero_si128();
    for (int k = 0; k < Regs; ++k) {
        const __m128i adj = _mm_adds_epu8(_mm_sub_epi8(index, _mm_set1_epi8(static_cast<char>(16 * k))), _mm_set1_epi8(0x70));
        r = _mm_or_si128(r, _mm_shuffle_epi8(__builtin_bit_cast(__m128i, tables[k]), adj));
    }
    if constexpr (Ext) {
        const __m128i limit = _mm_set1_epi8(static_cast<char>(16 * Regs - 1));
        const __m128i inrange = _mm_cmpeq_epi8(_mm_min_epu8(index, limit), index);
        r = _mm_or_si128(_mm_and_si128(inrange, r), _mm_andnot_si128(inrange, __builtin_bit_cast(__m128i, d)));
    }
    return __builtin_bit_cast(V128, r);
}

// ---- counting and reversal per lane ---------------------------------------------------------------------

template <class T> G_INLINE V128 vclz(V128 a) {
    constexpr int bits = sizeof(T) * 8;
    Vec<T> r = as<T>(a);
    for (int i = 0; i < Lanes<T>; ++i) {
        const Un<T> v = static_cast<Un<T>>(r[i]);
        r[i] = static_cast<T>(v == 0 ? bits : __builtin_clzll(static_cast<u64>(v)) - (64 - bits));
    }
    return fr<T>(r);
}
template <class T> G_INLINE V128 vcls(V128 a) {
    constexpr int bits = sizeof(T) * 8;
    Vec<T> r = as<T>(a);
    for (int i = 0; i < Lanes<T>; ++i) {
        const Sg<T> s = static_cast<Sg<T>>(r[i]);
        const Un<T> v = static_cast<Un<T>>(s ^ (s >> (bits - 1)));
        r[i] = static_cast<T>((v == 0 ? bits : __builtin_clzll(static_cast<u64>(v)) - (64 - bits)) - 1);
    }
    return fr<T>(r);
}
G_INLINE V128 vcnt(V128 a) { return fr<u8>(__builtin_elementwise_popcount(as<u8>(a))); }
G_INLINE V128 vrbit8(V128 a) { return fr<u8>(__builtin_elementwise_bitreverse(as<u8>(a))); }

// ---- multiply-high and friends ------------------------------------------------------------------------------

template <class T, bool Round> G_INLINE V128 vqdmulh_impl(Context& c, V128 a, V128 b) {
    constexpr int bits = sizeof(T) * 8;
    Vec<T> x = as<T>(a), r = x;
    const Vec<T> y = as<T>(b);
    bool sat = false;
    for (int i = 0; i < Lanes<T>; ++i) {
        __int128 p = static_cast<__int128>(x[i]) * y[i] * 2;
        if (Round) p += static_cast<__int128>(1) << (bits - 1);
        r[i] = clamp_to<T>(p >> bits, sat);
    }
    if (sat) qc(c);
    return fr<T>(r);
}
template <class T> G_INLINE V128 vqdmulh(Context& c, V128 a, V128 b) { return vqdmulh_impl<T, false>(c, a, b); }
template <class T> G_INLINE V128 vqrdmulh(Context& c, V128 a, V128 b) { return vqdmulh_impl<T, true>(c, a, b); }
// PMUL: polynomial multiply of bytes (carry-less, low 8 bits).
G_INLINE V128 vpmul8(V128 a, V128 b) {
    const Vec<u8> x = as<u8>(a), y = as<u8>(b);
    Vec<u8> r{};
    for (int i = 0; i < 16; ++i) {
        u8 acc = 0;
        for (int k = 0; k < 8; ++k)
            if ((y[i] >> k) & 1) acc ^= static_cast<u8>(x[i] << k);
        r[i] = acc;
    }
    return fr<u8>(r);
}

// ---- long, wide and narrow ---------------------------------------------------------------------------------------
// "Long" operations read the lower (or, for the "2" forms, the upper) half of their narrow operands: the
// caller passes the 64-bit half in lanes 0.. (m64 or hi64) and the result has Wide<T> lanes.

template <class T, class F>
G_INLINE V128 long_op(V128 a, V128 b, F f) {
    using W = Wide<T>;
    const Vec<T> x = as<T>(a), y = as<T>(b);
    Vec<W> r{};
    for (int i = 0; i < Lanes<W>; ++i) r[i] = f(static_cast<W>(x[i]), static_cast<W>(y[i]));
    return fr<W>(r);
}
template <class T> G_INLINE V128 vaddl(V128 a, V128 b) { return long_op<T>(a, b, [](auto p, auto q) { return p + q; }); }
template <class T> G_INLINE V128 vsubl(V128 a, V128 b) { return long_op<T>(a, b, [](auto p, auto q) { return p - q; }); }
template <class T> G_INLINE V128 vmull(V128 a, V128 b) { return long_op<T>(a, b, [](auto p, auto q) { return p * q; }); }
template <class T> G_INLINE V128 vabdl(V128 a, V128 b) { return long_op<T>(a, b, [](auto p, auto q) { return p > q ? p - q : q - p; }); }
// The accumulating forms: acc is wide.
template <class T> G_INLINE V128 vmlal(V128 acc, V128 a, V128 b) { return fr<Wide<T>>(as<Wide<T>>(acc) + as<Wide<T>>(vmull<T>(a, b))); }
template <class T> G_INLINE V128 vmlsl(V128 acc, V128 a, V128 b) { return fr<Wide<T>>(as<Wide<T>>(acc) - as<Wide<T>>(vmull<T>(a, b))); }
template <class T> G_INLINE V128 vabal(V128 acc, V128 a, V128 b) { return fr<Wide<T>>(as<Wide<T>>(acc) + as<Wide<T>>(vabdl<T>(a, b))); }
// The "wide" forms: the first operand is already wide.
template <class T> G_INLINE V128 vaddw(V128 a, V128 b) {
    using W = Wide<T>;
    const Vec<W> x = as<W>(a);
    const Vec<T> y = as<T>(b);
    Vec<W> r{};
    for (int i = 0; i < Lanes<W>; ++i) r[i] = x[i] + static_cast<W>(y[i]);
    return fr<W>(r);
}
template <class T> G_INLINE V128 vsubw(V128 a, V128 b) {
    using W = Wide<T>;
    const Vec<W> x = as<W>(a);
    const Vec<T> y = as<T>(b);
    Vec<W> r{};
    for (int i = 0; i < Lanes<W>; ++i) r[i] = x[i] - static_cast<W>(y[i]);
    return fr<W>(r);
}
// SQDMULL / SQDMLAL / SQDMLSL: T is s16 or s32 (the narrow element); acc is added or subtracted when Acc != 0.
template <class T, int Acc> G_INLINE V128 vqdmull(Context& c, V128 acc, V128 a, V128 b) {
    using W = Wide<T>;
    const Vec<T> x = as<T>(a), y = as<T>(b);
    Vec<W> r = as<W>(acc);
    bool sat = false;
    for (int i = 0; i < Lanes<W>; ++i) {
        const __int128 prod = clamp_to<W>(static_cast<__int128>(x[i]) * y[i] * 2, sat);
        __int128 v = prod;
        if (Acc > 0) v = static_cast<__int128>(r[i]) + prod;
        else if (Acc < 0) v = static_cast<__int128>(r[i]) - prod;
        r[i] = clamp_to<W>(v, sat);
    }
    if (sat) qc(c);
    return fr<W>(r);
}
// PMULL: polynomial multiply of bytes to 16-bit lanes.
G_INLINE V128 vpmull8(V128 a, V128 b) {
    const Vec<u8> x = as<u8>(a), y = as<u8>(b);
    Vec<u16> r{};
    for (int i = 0; i < 8; ++i) {
        u16 acc = 0;
        for (int k = 0; k < 8; ++k)
            if ((y[i] >> k) & 1) acc ^= static_cast<u16>(static_cast<u16>(x[i]) << k);
        r[i] = acc;
    }
    return fr<u16>(r);
}
V128 guest_pmull64(V128 a, V128 b);  // runtime: 64 x 64 -> 128 polynomial multiply of lane 0

// Narrowing: the result's Narrow lanes fill the low half; the caller merges it for the "2" forms.
template <class W> struct NarrowOf;
template <> struct NarrowOf<s16> { using type = s8; };
template <> struct NarrowOf<u16> { using type = u8; };
template <> struct NarrowOf<s32> { using type = s16; };
template <> struct NarrowOf<u32> { using type = u16; };
template <> struct NarrowOf<s64> { using type = s32; };
template <> struct NarrowOf<u64> { using type = u32; };
template <class W>
using Narrow = typename NarrowOf<W>::type;

template <class W> G_INLINE V128 vxtn(V128 a) {
    using N = Narrow<W>;
    const Vec<W> x = as<W>(a);
    Vec<N> r{};
    for (int i = 0; i < Lanes<W>; ++i) r[i] = static_cast<N>(x[i]);
    return fr<N>(r);
}
// SQXTN (W signed, Dst signed), UQXTN (both unsigned), SQXTUN (W signed, Dst unsigned).
template <class W, class Dst> G_INLINE V128 vqxtn(Context& c, V128 a) {
    using N = Narrow<W>;
    static_assert(sizeof(Dst) == sizeof(N));
    const Vec<W> x = as<W>(a);
    Vec<Dst> r{};
    bool sat = false;
    for (int i = 0; i < Lanes<W>; ++i) r[i] = clamp_to<Dst>(static_cast<__int128>(x[i]), sat);
    if (sat) qc(c);
    return fr<Dst>(r);
}
// Narrowing shifts right: Round, and saturation to Dst (SHRN, RSHRN: Sat = false; SQSHRN, UQSHRN,
// SQSHRUN, SQRSHRN, UQRSHRN, SQRSHRUN).
template <class W, class Dst, bool Round, bool Sat> G_INLINE V128 vnshr(Context& c, V128 a, int n) {
    const Vec<W> x = as<W>(a);
    Vec<Dst> r{};
    bool sat = false;
    for (int i = 0; i < Lanes<W>; ++i) {
        __int128 v = x[i];
        if (Round) v += static_cast<__int128>(1) << (n - 1);
        v >>= n;
        if (Sat) r[i] = clamp_to<Dst>(v, sat);
        else r[i] = static_cast<Dst>(v);
    }
    if (Sat && sat) qc(c);
    return fr<Dst>(r);
}
// ADDHN, RADDHN, SUBHN, RSUBHN: high half of the sum or difference. W is the wide source lane type.
template <class W, bool Sub, bool Round> G_INLINE V128 vaddhn(V128 a, V128 b) {
    using N = Narrow<W>;
    constexpr int bits = sizeof(N) * 8;
    const Vec<W> x = as<W>(a), y = as<W>(b);
    Vec<N> r{};
    for (int i = 0; i < Lanes<W>; ++i) {
        W v = Sub ? static_cast<W>(x[i] - y[i]) : static_cast<W>(x[i] + y[i]);
        if (Round) v = static_cast<W>(v + (static_cast<W>(1) << (bits - 1)));
        r[i] = static_cast<N>(v >> bits);
    }
    return fr<N>(r);
}
// SSHLL / USHLL / SHLL: widen the narrow lanes then shift left.
template <class T> G_INLINE V128 vshll(V128 a, int n) {
    using W = Wide<T>;
    const Vec<T> x = as<T>(a);
    Vec<W> r{};
    for (int i = 0; i < Lanes<W>; ++i) r[i] = static_cast<W>(static_cast<W>(x[i]) << n);
    return fr<W>(r);
}
// SADDLP / UADDLP and the accumulating SADALP / UADALP: sum of adjacent pairs into wide lanes.
template <class T> G_INLINE V128 vaddlp(V128 a) {
    using W = Wide<T>;
    const Vec<T> x = as<T>(a);
    Vec<W> r{};
    for (int i = 0; i < Lanes<W>; ++i) r[i] = static_cast<W>(static_cast<W>(x[2 * i]) + static_cast<W>(x[2 * i + 1]));
    return fr<W>(r);
}
template <class T> G_INLINE V128 vadalp(V128 acc, V128 a) { return fr<Wide<T>>(as<Wide<T>>(acc) + as<Wide<T>>(vaddlp<T>(a))); }

// ---- floating-point lanes ----------------------------------------------------------------------------------------------

template <class F> G_INLINE bool any_nan(Vec<F> r) {
    using U = FBits<F>;
    const Vec<U> mag = as<U>(fr<F>(r)) & static_cast<U>(~U{0} >> 1);
    return any_set(__builtin_bit_cast(V128, mag > fb(static_cast<F>(__builtin_inf()))));
}
template<class F> G_INLINE bool any_minimum_normal(Vec<F> r) {
    using U = FBits<F>;
    const Vec<U> mag = as<U>(fr<F>(r)) & static_cast<U>(~U{0} >> 1);
    return any_set(__builtin_bit_cast(V128, mag == (U{1} << (sizeof(F) == 4 ? 23 : 52))));
}

template <class F> G_INLINE V128 vfadd(Context& c, V128 a, V128 b) {
    const Vec<F> x = as<F>(a), y = as<F>(b);
    Vec<F> r = x + y;
    if (__builtin_expect(any_nan<F>(r), 0))
        for (int i = 0; i < Lanes<F>; ++i)
            if (r[i] != r[i]) r[i] = nan2(c, x[i], y[i]);
    return fr<F>(r);
}
template <class F> G_INLINE V128 vfsub(Context& c, V128 a, V128 b) {
    const Vec<F> x = as<F>(a), y = as<F>(b);
    Vec<F> r = x - y;
    if (__builtin_expect(any_nan<F>(r), 0))
        for (int i = 0; i < Lanes<F>; ++i)
            if (r[i] != r[i]) r[i] = nan2(c, x[i], y[i]);
    return fr<F>(r);
}
template <class F> G_INLINE V128 vfmul(Context& c, V128 a, V128 b) {
    const Vec<F> x = as<F>(a), y = as<F>(b);
    Vec<F> r = x * y;
    if (__builtin_expect(any_minimum_normal<F>(r), 0))
        for (int i = 0; i < Lanes<F>; ++i)
            if (minimum_normal(r[i])) check_tininess(c, x[i], y[i], F{0}, FpProduct::Multiply);
    if (__builtin_expect(any_nan<F>(r), 0))
        for (int i = 0; i < Lanes<F>; ++i)
            if (r[i] != r[i]) r[i] = nan2(c, x[i], y[i]);
    return fr<F>(r);
}
template <class F> G_INLINE V128 vfdiv(Context& c, V128 a, V128 b) {
    const Vec<F> x = as<F>(a), y = as<F>(b);
    Vec<F> r = x / y;
    if (__builtin_expect(any_minimum_normal<F>(r), 0))
        for (int i = 0; i < Lanes<F>; ++i)
            if (minimum_normal(r[i])) check_tininess(c, x[i], y[i], F{0}, FpProduct::Divide);
    if (__builtin_expect(any_nan<F>(r), 0))
        for (int i = 0; i < Lanes<F>; ++i)
            if (r[i] != r[i]) r[i] = nan2(c, x[i], y[i]);
    return fr<F>(r);
}
template <class F> G_INLINE V128 vfsqrt(Context& c, V128 a) {
    const Vec<F> x = as<F>(a);
    Vec<F> r = __builtin_elementwise_sqrt(x);
    if (__builtin_expect(any_nan<F>(r), 0))
        for (int i = 0; i < Lanes<F>; ++i)
            if (is_nan_bits(r[i])) r[i] = nan1(c, x[i]);
    return fr<F>(r);
}
// FMLA / FMLS: acc + n*m (FMLS negates n first), fused.
template <class F> G_INLINE V128 vfmla(Context& c, V128 acc, V128 n, V128 m) {
    const Vec<F> x = as<F>(n), y = as<F>(m), z = as<F>(acc);
    Vec<F> r = __builtin_elementwise_fma(x, y, z);
    if (__builtin_expect(any_minimum_normal<F>(r), 0))
        for (int i = 0; i < Lanes<F>; ++i)
            if (minimum_normal(r[i])) check_tininess(c, x[i], y[i], z[i], FpProduct::Fused);
    if (__builtin_expect(any_nan<F>(r), 0))
        for (int i = 0; i < Lanes<F>; ++i)
            if (r[i] != r[i]) r[i] = nan3(c, x[i], y[i], z[i]);
    return fr<F>(r);
}
template <class F> G_INLINE V128 vfmls(Context& c, V128 acc, V128 n, V128 m) {
    const Vec<F> x = as<F>(n), y = as<F>(m), z = as<F>(acc);
    Vec<F> nx = x;
    for (int i = 0; i < Lanes<F>; ++i) nx[i] = fneg(x[i]);
    Vec<F> r = __builtin_elementwise_fma(nx, y, z);
    if (__builtin_expect(any_minimum_normal<F>(r), 0))
        for (int i = 0; i < Lanes<F>; ++i)
            if (minimum_normal(r[i])) check_tininess(c, nx[i], y[i], z[i], FpProduct::Fused);
    if (__builtin_expect(any_nan<F>(r), 0))
        for (int i = 0; i < Lanes<F>; ++i)
            if (r[i] != r[i]) r[i] = nan3(c, nx[i], y[i], z[i]);
    return fr<F>(r);
}
template <class F> G_INLINE V128 vfabd(Context& c, V128 a, V128 b) {
    Vec<F> r = as<F>(vfsub<F>(c, a, b));
    for (int i = 0; i < Lanes<F>; ++i) r[i] = fabsv(r[i]);
    return fr<F>(r);
}
template <class F> G_INLINE V128 vfabs(V128 a) {
    Vec<F> r = as<F>(a);
    for (int i = 0; i < Lanes<F>; ++i) r[i] = fabsv(r[i]);
    return fr<F>(r);
}
template <class F> G_INLINE V128 vfneg(V128 a) {
    Vec<F> r = as<F>(a);
    for (int i = 0; i < Lanes<F>; ++i) r[i] = fneg(r[i]);
    return fr<F>(r);
}
template <class F, class Fn>
G_INLINE V128 flane2(V128 a, V128 b, Fn f) {
    const Vec<F> x = as<F>(a), y = as<F>(b);
    Vec<F> r{};
    for (int i = 0; i < Lanes<F>; ++i) r[i] = f(x[i], y[i]);
    return fr<F>(r);
}
template <class F, int N = Lanes<F>, class Fn>
G_INLINE V128 flane1(V128 a, Fn f) {
    const Vec<F> x = as<F>(a);
    Vec<F> r{};
    for (int i = 0; i < N; ++i) r[i] = f(x[i]);
    return fr<F>(r);
}
template <class F> G_INLINE V128 vfmax(Context& c, V128 a, V128 b) { return flane2<F>(a, b, [&](F p, F q) { return fpmax(c, p, q); }); }
template <class F> G_INLINE V128 vfmin(Context& c, V128 a, V128 b) { return flane2<F>(a, b, [&](F p, F q) { return fpmin(c, p, q); }); }
template <class F> G_INLINE V128 vfmaxnm(Context& c, V128 a, V128 b) { return flane2<F>(a, b, [&](F p, F q) { return fpmaxnm(c, p, q); }); }
template <class F> G_INLINE V128 vfminnm(Context& c, V128 a, V128 b) { return flane2<F>(a, b, [&](F p, F q) { return fpminnm(c, p, q); }); }
template <class F> G_INLINE V128 vfmulx(Context& c, V128 a, V128 b) { return flane2<F>(a, b, [&](F p, F q) { return fmulx(c, p, q); }); }
template <class F> G_INLINE V128 vfrecps(Context& c, V128 a, V128 b) { return flane2<F>(a, b, [&](F p, F q) { return frecps(c, p, q); }); }
template <class F> G_INLINE V128 vfrsqrts(Context& c, V128 a, V128 b) {
    // The normal Newton step is one packed FMA and an exact halving.
    // Bound both exponents before doing any arithmetic. This excludes
    // infinities, NaNs and products that need the scaled FMA in frsqrts.
    using U = FBits<F>;
    constexpr U limit = sizeof(F) == 4 ? U{190} << 23 : static_cast<U>(1534ull << 52);
    const Vec<U> x = as<U>(a) & (~U{0} >> 1), y = as<U>(b) & (~U{0} >> 1);
    if (__builtin_expect(any_set(__builtin_bit_cast(V128, (x >= limit) | (y >= limit))), 0))
        return flane2<F>(a, b, [&](F p, F q) { return frsqrts(c, p, q); });
    const Vec<F> three = Vec<F>{} + F{3};
    return fr<F>(__builtin_elementwise_fma(-as<F>(a), as<F>(b), three) * F{0.5});
}
template <class F, int N = Lanes<F>> G_INLINE V128 vfrecpe(Context& c, V128 a) { return flane1<F, N>(a, [&](F p) { return frecpe(c, p); }); }
template <class F, int N = Lanes<F>> G_INLINE V128 vfrsqrte(Context& c, V128 a) { return flane1<F, N>(a, [&](F p) { return frsqrte(c, p); }); }
template <int Mode, class F> G_INLINE V128 vfrint(Context& c, V128 a) { return flane1<F>(a, [&](F p) { return frint<Mode>(c, p); }); }
// Strict, so that a NaN raises its exception in every lane, also in those whose result nothing reads (the optimizer would compare just the others).
template <class F> G_INLINE V128 vfcmeq(V128 a, V128 b) {
#pragma clang fp exceptions(strict)
    return __builtin_bit_cast(V128, as<F>(a) == as<F>(b));
}
template <class F> G_INLINE V128 vfcmge(V128 a, V128 b) {
#pragma clang fp exceptions(strict)
    return __builtin_bit_cast(V128, as<F>(a) >= as<F>(b));
}
template <class F> G_INLINE V128 vfcmgt(V128 a, V128 b) {
#pragma clang fp exceptions(strict)
    return __builtin_bit_cast(V128, as<F>(a) > as<F>(b));
}
template <class F> G_INLINE V128 vfacge(V128 a, V128 b) { return vfcmge<F>(vfabs<F>(a), vfabs<F>(b)); }
template <class F> G_INLINE V128 vfacgt(V128 a, V128 b) { return vfcmgt<F>(vfabs<F>(a), vfabs<F>(b)); }
// Float to integer lanes (I is the same-width integer type) and back.
template <class I, int Mode, class F> G_INLINE V128 vfcvt_int(Context& c, V128 a, u32 fbits) {
    const Vec<F> x = as<F>(a);
    Vec<I> r{};
    for (int i = 0; i < Lanes<F>; ++i) r[i] = fp_to_int<I, Mode>(c, x[i], fbits);
    return fr<I>(r);
}
template <class F, class I> G_INLINE V128 vint_cvtf(V128 a, u32 fbits) {
    const Vec<I> x = as<I>(a);
    Vec<F> r{};
    for (int i = 0; i < Lanes<F>; ++i) r[i] = int_to_fp<F>(x[i], fbits);
    return fr<F>(r);
}
G_INLINE V128 vurecpe(V128 a) {
    Vec<u32> r = as<u32>(a);
    for (int i = 0; i < 4; ++i) r[i] = guest_urecpe(r[i]);
    return fr<u32>(r);
}
G_INLINE V128 vursqrte(V128 a) {
    Vec<u32> r = as<u32>(a);
    for (int i = 0; i < 4; ++i) r[i] = guest_ursqrte(r[i]);
    return fr<u32>(r);
}
// FCVTN / FCVTL / FCVTXN: the narrow lanes are in the low half.
G_INLINE V128 vfcvtn_f32_f16(Context& c, V128 a) {
    const Vec<f32> x = as<f32>(a);
    Vec<u16> r{};
    for (int i = 0; i < 4; ++i) r[i] = fcvt_f32_to_f16(c, x[i]);
    return fr<u16>(r);
}
G_INLINE V128 vfcvtn_f64_f32(Context& c, V128 a) {
    const Vec<f64> x = as<f64>(a);
    Vec<f32> r{};
    for (int i = 0; i < 2; ++i) r[i] = fcvt_to_f32(c, x[i]);
    return fr<f32>(r);
}
G_INLINE V128 vfcvtl_f16_f32(Context& c, V128 a) {
    const Vec<u16> x = as<u16>(a);
    Vec<f32> r{};
    for (int i = 0; i < 4; ++i) r[i] = fcvt_f16_to_f32(c, x[i]);
    return fr<f32>(r);
}
G_INLINE V128 vfcvtl_f32_f64(Context& c, V128 a) {
    const Vec<f32> x = as<f32>(a);
    Vec<f64> r{};
    for (int i = 0; i < 2; ++i) r[i] = fcvt_to_f64(c, x[i]);
    return fr<f64>(r);
}
f32 guest_fcvtxn(Context& c, f64 a);  // runtime: round to odd
G_INLINE V128 vfcvtxn(Context& c, V128 a) {
    const Vec<f64> x = as<f64>(a);
    Vec<f32> r{};
    for (int i = 0; i < 2; ++i) r[i] = guest_fcvtxn(c, x[i]);
    return fr<f32>(r);
}

// ---- crypto (runtime_crypto.cpp) ------------------------------------------------------------------------------------------

V128 guest_aese(V128 d, V128 n);
V128 guest_aesd(V128 d, V128 n);
V128 guest_aesmc(V128 a);
V128 guest_aesimc(V128 a);
V128 guest_sha1c(V128 d, u32 e, V128 m);
V128 guest_sha1p(V128 d, u32 e, V128 m);
V128 guest_sha1m(V128 d, u32 e, V128 m);
u32 guest_sha1h(u32 a);
V128 guest_sha1su0(V128 d, V128 n, V128 m);
V128 guest_sha1su1(V128 d, V128 n);
V128 guest_sha256h(V128 d, V128 n, V128 m);
V128 guest_sha256h2(V128 d, V128 n, V128 m);
V128 guest_sha256su0(V128 d, V128 n);
V128 guest_sha256su1(V128 d, V128 n, V128 m);

// ---- structure loads and stores -----------------------------------------------------------------------------------------------
// LD2, LD3, LD4 and ST2, ST3, ST4 on whole registers: the elements are interleaved in memory.

template <class T, bool Q, int R, class... Regs>
G_INLINE void ldn(u64 a, Regs&... d) {
    constexpr int n = (Q ? 16 : 8) / static_cast<int>(sizeof(T));
    Vec<T> r[R] = {};
    for (int i = 0; i < n; ++i)
        for (int k = 0; k < R; ++k) r[k][i] = ld<T>(a + (static_cast<u64>(i) * R + k) * sizeof(T));
    int k = 0;
    ((d = fr<T>(r[k++])), ...);
}
template <class T, bool Q, int R, class... Regs>
G_INLINE void stn(u64 a, Regs... s) {
    constexpr int n = (Q ? 16 : 8) / static_cast<int>(sizeof(T));
    const V128 src[R] = {s...};
    for (int i = 0; i < n; ++i)
        for (int k = 0; k < R; ++k) st<T>(a + (static_cast<u64>(i) * R + k) * sizeof(T), as<T>(src[k])[i]);
}

}  // namespace ttyd
