// ttyd-tool shader --check-enc: the encoding audit of the translator (DESIGN.txt step 4; written 2026-11-28 after the comparison with envytools found that the translator and the
// evaluators of --check-alu share their reading of the instruction bits).
//
// The check tools of --check-alu, --check-mem and --check-tex build their words with the decoder's opcode table and read the modifier fields with the layouts of the translator, so a
// misread bit passes both sides. This check takes its bit positions from one independent source, envytools' gm107 table (gm107.c, MIT; the line of the row is in each comment:
// "L2006" is the FADD row), through an encoder of its own (namespace enc): a case says what the instruction is meant to do ("FADD, A negated, B absolute, saturated"), the encoder
// writes the word from the table, and a model written from that intent (plain C++ on the values; no decoding of the word, nothing shared with the translator or the other
// evaluators) gives the expected registers, predicates and flags. The translated module runs on the GPU over 256 random inputs and the two are compared.
//
// What is and is not independent. Bit positions and the names of the values of a field (which code is floor, which byte, which comparison) come from envytools. What an instruction
// computes comes from the instruction's name and the usual definitions of the operation; where envytools names a field and nothing else tells what it does (the polarity of the
// predicate of FMNMX and SEL, the two predicates of a SETP, the register ICMP and FCMP test, the unit of MUFU.SIN, the memory ordering of a funnel shift), the model takes the
// usual reading and the case's comment says so. Those cases show disagreements of position and of obvious meaning; a case that passes proves nothing about a meaning that was only
// assumed.
//
// A failing case is a finding, not something to fix here: its first mismatch is in the report with the word, the inputs and what was expected. The cases that exercise a field
// the game uses in one setting only (HADD2's operand codes, HSETP2's H_AND bit, SHF's flags, LOP's predicate result modes, FMUL's negation) are the reason the check exists.
//
// Besides the GPU cases: the decoder's opcode patterns against envytools' rows (every form the game uses), words the translator must decline (a bit it does not model must not be
// translated as if it were clear), what a pixel stage's outputs and IPA's sample modes become (read from the module, without the GPU), and the barrier programs: invocations that leave a workgroup through a conditional EXIT before one to three BAR.SYNCs while the others write
// shared memory, wait at the barriers and read each other's words. They run as a real compute stage (8 by 8 invocations: two warps of 32), so that whole warps can leave as well as
// some lanes of each warp.

#pragma clang fp contract(off)

#include "graphics/shader_check_enc.h"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <format>
#include <functional>
#include <map>
#include <print>
#include <random>
#include <string>
#include <string_view>
#include <vector>

#include <spirv.hpp11>

#include "graphics/shader_translate.h"

namespace ttyd {

namespace {

constexpr u32 kRegs = 8;                 // R0 to R7 are the test registers; RZ is 255
constexpr u32 kStride = kRegs + 11 + 3;  // the test buffer's words per invocation (shader_translate.h: registers, P0 to P6, Z S C O, then the flow test's words)
constexpr u32 kCases = 256;              // invocations per module: 8 workgroups of 32
constexpr u32 kBank = 3;                 // the constant bank the cbuf forms read
constexpr u32 kBankWords = 64;

struct Rng {
    std::mt19937_64 gen;
    explicit Rng(u64 seed) : gen(seed) {}
    u64 next() { return gen(); }
    u32 below(u32 n) { return static_cast<u32>(next() % n); }
    bool chance(u32 percent) { return below(100) < percent; }
    u64 bits(unsigned n) { return next() & ((u64{1} << n) - 1); }
};

// ---- values -------------------------------------------------------------------------------------------------------------------------------------------

float F(u32 bits) { return std::bit_cast<float>(bits); }
u32 U(float f) { return std::bit_cast<u32>(f); }

u32 special_float(Rng& r, bool denormals, bool big) {
    static const u32 special[] = {0x00000000, 0x80000000, 0x3F800000, 0xBF800000, 0x3F000000, 0x40000000, 0x7F800000, 0xFF800000, 0x7FC00000, 0x40600000, 0xC0E80000, 0x3DCCCCCD, 0x437F0000, 0x3F800001};
    static const u32 tiny[] = {0x00000001, 0x007FFFFF, 0x80000001, 0x80400000};
    static const u32 large[] = {0x4F000000, 0xCF000000, 0x4F800000, 0x4EFFFFFF, 0xC7000000, 0x47800000};
    const u32 pick = r.below(8);
    if (pick < 3) return special[r.below(sizeof special / sizeof special[0])];
    if (pick == 3 && denormals) return tiny[r.below(4)];
    if (pick == 4 && big) return large[r.below(6)];
    const u32 exponent = 127 - 12 + r.below(26);  // magnitudes from 2^-12 to 2^13: sums and products of two stay exact in a double
    return (static_cast<u32>(r.below(2)) << 31) | (exponent << 23) | static_cast<u32>(r.bits(23));
}
u32 special_int(Rng& r) {
    static const u32 special[] = {0, 1, 0xFFFFFFFFu, 0x7FFFFFFFu, 0x80000000u, 0xFFFFu, 0x10000u, 0xFFFF0000u, 2, 31, 32, 33, 0x80u, 0xFFu, 0x100u};
    switch (r.below(3)) {
        case 0: return special[r.below(sizeof special / sizeof special[0])];
        case 1: return static_cast<u32>(r.next());
        default: return static_cast<u32>(r.bits(r.below(33)));
    }
}
u32 special_half_pair(Rng& r, bool denormals) {
    static const u32 special[] = {0x0000, 0x8000, 0x3C00, 0xBC00, 0x3800, 0x4000, 0x7BFF, 0xFBFF, 0x7C00, 0xFC00, 0x7E00, 0x0400, 0x5640, 0x3555};
    static const u32 tiny[] = {0x0001, 0x8001, 0x03FF};
    auto lane = [&]() -> u32 {
        const u32 pick = r.below(4);
        if (pick == 0) return special[r.below(sizeof special / sizeof special[0])];
        if (pick == 1 && denormals) return tiny[r.below(3)];
        return (static_cast<u32>(r.below(2)) << 15) | ((8 + r.below(14)) << 10) | static_cast<u32>(r.bits(10));
    };
    return lane() | (lane() << 16);
}

// ---- the encoder: intent to word, from envytools' bit positions (gm107.c; the comments give the line of the row) ---------------------------------------------

namespace enc {

constexpr u64 mask(unsigned n) { return n >= 64 ? ~u64{0} : (u64{1} << n) - 1; }

// A word being built: the 16 opcode bits (bits 63..48 of the row's value) and then fields at the positions the rows name.
struct W {
    u64 v = 0;
    explicit W(u32 opcode) : v(u64{opcode} << 48) {}
    W& f(unsigned lo, unsigned n, u64 x) {
        v = (v & ~(mask(n) << lo)) | ((x & mask(n)) << lo);
        return *this;
    }
    W& b(unsigned bit, bool on) { return f(bit, 1, on ? 1 : 0); }
    W& guard(u32 pred, bool neg) { return f(16, 3, pred).b(19, neg); }  // tabpred (L408): the predicate at 16 and its negation at 19
    W& rd(u32 r) { return f(0, 8, r); }                                // REG_00
    W& ra(u32 r) { return f(8, 8, r); }                                // REG_08
    W& rb(u32 r) { return f(20, 8, r); }                               // REG_20
    W& rc(u32 r) { return f(39, 8, r); }                               // REG_39
    W& cbuf(u32 bank, u32 word) { return f(20, 14, word).f(34, 5, bank); }  // C34_RZ_O14_20 (L305): the word index (byte offset >> 2) at 20, the bank at 34
    W& imm20(u32 field) { return f(20, 19, field & 0x7FFFF).b(56, ((field >> 19) & 1) != 0); }  // S20_20 and F20_20 (L253, L256): 19 bits at 20 and the top bit at 56; a float's field is its bits >> 12
    W& imm32(u32 x) { return f(20, 32, x); }                           // U32_20 / S32_20 / F32_20
    W& pc(u32 pred, bool not_) { return f(39, 3, pred).b(42, not_); }  // T(pred39) (L405): the predicate at 39 and its negation at 42
};

}  // namespace enc

// ---- the state a model works on and the guard -------------------------------------------------------------------------------------------------------------

struct St {
    u32 r[kRegs] = {};
    bool p[7] = {};
    bool cc[4] = {};  // Z, S, C, O
    u32 cb[kBankWords] = {};
};
u32 gets(const St& s, u32 reg) { return reg < kRegs ? s.r[reg] : 0; }  // RZ reads 0 (the cases never name another register past R7)
void puts(St& s, u32 reg, u32 v) {
    if (reg < kRegs) s.r[reg] = v;
}
bool pget(const St& s, u32 index, bool not_) { return (index >= 7 ? true : s.p[index]) != not_; }
void pput(St& s, u32 index, bool v) {
    if (index < 7) s.p[index] = v;
}
void set_flags(St& s, u32 result, bool carry, bool overflow) {
    s.cc[0] = result == 0;
    s.cc[1] = (result >> 31) != 0;
    s.cc[2] = carry;
    s.cc[3] = overflow;
}

struct Guard {
    u32 pred = 7;
    bool neg = false;
    bool holds(const St& s) const { return pget(s, pred, neg); }
};
Guard pick_guard(Rng& r) {
    Guard g;
    if (r.chance(12)) {
        g.pred = r.chance(20) ? 7 : r.below(7);
        g.neg = g.pred == 7 ? true : r.chance(50);  // PT negated never runs
    }
    return g;
}
u32 rreg(Rng& r) { return r.chance(8) ? 255u : r.below(kRegs); }
u32 rreg_not(Rng& r, u32 other) {  // a register that is neither RZ nor `other`
    u32 x = r.below(kRegs);
    while (x == other) x = r.below(kRegs);
    return x;
}

// ---- the operand B of the forms ------------------------------------------------------------------------------------------------------------------------

enum class Form : u8 { Reg, Cbuf, Imm20, Imm32 };
const char* form_name(Form f) {
    static const char* const names[] = {"reg", "cbuf", "imm", "imm32"};
    return names[static_cast<u32>(f)];
}
struct Bsrc {
    Form form = Form::Reg;
    u32 reg = 255;
    u32 word = 0;
    u32 value = 0;  // an immediate as the 32-bit value it means: a float with its low 12 bits clear, a sign-extended 20-bit integer, or the 32-bit word
};
u32 bval(const St& s, const Bsrc& b) {
    switch (b.form) {
        case Form::Reg: return gets(s, b.reg);
        case Form::Cbuf: return s.cb[b.word];
        default: return b.value;
    }
}
Bsrc pick_b(Rng& r, Form f, bool is_float, bool big = false, bool denormals = false) {
    Bsrc b;
    b.form = f;
    switch (f) {
        case Form::Reg: b.reg = rreg(r); break;
        case Form::Cbuf: b.word = r.below(kBankWords); break;
        case Form::Imm20:
            if (is_float) {
                b.value = special_float(r, false, big) & 0xFFFFF000u;
            } else {
                const u32 v20 = special_int(r) & 0xFFFFF;
                b.value = static_cast<u32>(static_cast<s32>(v20 << 12) >> 12);
            }
            break;
        default: b.value = is_float ? special_float(r, denormals, big) : special_int(r); break;
    }
    return b;
}
void put_b(enc::W& w, const Bsrc& b, bool is_float) {
    switch (b.form) {
        case Form::Reg: w.rb(b.reg); break;
        case Form::Cbuf: w.cbuf(kBank, b.word); break;
        case Form::Imm20: w.imm20(is_float ? b.value >> 12 : (b.value & 0xFFFFF)); break;
        default: w.imm32(b.value); break;
    }
}

// ---- the models' float, integer and half helpers (written here; nothing shared with the translator or the other checks) -----------------------------

bool is_nan(u32 b) { return (b & 0x7FFFFFFFu) > 0x7F800000u; }
float flush_f(float f) { return (U(f) & 0x7F800000u) == 0 ? F(U(f) & 0x80000000u) : f; }
float modf_(float f, bool neg, bool abs_, bool ftz) {
    if (ftz) f = flush_f(f);
    if (abs_) f = std::fabs(f);
    if (neg) f = -f;
    return f;
}
float sat_f(float f) { return std::isnan(f) ? 0.0f : (f < 0.0f ? 0.0f : (f > 1.0f ? 1.0f : f)); }
// The float nearest an exact value in the direction `mode` says (0 nearest even, 1 toward -inf, 2 toward +inf, 3 toward zero).
float round_dir(double exact, u32 mode) {
    const float n = static_cast<float>(exact);
    if (mode == 0 || std::isnan(exact) || std::isinf(exact) || std::isinf(n) || static_cast<double>(n) == exact) return n;
    const double nd = n;
    switch (mode) {
        case 1: return nd > exact ? std::nextafter(n, -INFINITY) : n;
        case 2: return nd < exact ? std::nextafter(n, INFINITY) : n;
        default: return std::fabs(nd) > std::fabs(exact) ? std::nextafter(n, 0.0f) : n;
    }
}
// envytools' comparison codes (tab5bb0_0, L1410): F LT EQ LE GT NE GE NUM NAN LTU EQU LEU GTU NEU GEU T
bool fcmp_code(u32 code, float a, float b) {
    const bool nan = std::isnan(a) || std::isnan(b);
    const bool lt = a < b, eq = a == b, gt = a > b;
    switch (code & 15) {
        case 0: return false;
        case 1: return lt;
        case 2: return eq;
        case 3: return lt || eq;
        case 4: return gt;
        case 5: return lt || gt;
        case 6: return gt || eq;
        case 7: return !nan;
        case 8: return nan;
        case 9: return nan || lt;
        case 10: return nan || eq;
        case 11: return nan || lt || eq;
        case 12: return nan || gt;
        case 13: return nan || lt || gt;
        case 14: return nan || gt || eq;
        default: return true;
    }
}
// the integer codes (tab5b60_0, L1445): F LT EQ LE GT NE GE T
bool icmp_code(u32 code, bool is_signed, u32 a, u32 b) {
    const s32 sa = static_cast<s32>(a), sb = static_cast<s32>(b);
    const bool lt = is_signed ? sa < sb : a < b, eq = a == b;
    switch (code & 7) {
        case 0: return false;
        case 1: return lt;
        case 2: return eq;
        case 3: return lt || eq;
        case 4: return !lt && !eq;
        case 5: return !eq;
        case 6: return !lt;
        default: return true;
    }
}
bool bop(u32 op, bool a, bool b) { return op == 0 ? (a && b) : (op == 1 ? (a || b) : (a != b)); }  // tab5bb0_1 (L1430): and, or, xor
float half_to_float(u32 h) {
    const u32 sign = (h >> 15) & 1, exponent = (h >> 10) & 31, mantissa = h & 1023;
    float v;
    if (exponent == 31) return mantissa ? std::nanf("") : (sign ? -INFINITY : INFINITY);
    if (exponent == 0) v = std::ldexp(static_cast<float>(mantissa), -24);
    else v = std::ldexp(static_cast<float>(mantissa | 1024), static_cast<int>(exponent) - 25);
    return sign ? -v : v;
}
u32 double_to_half(double v) {  // nearest even
    if (std::isnan(v)) return 0x7E00;
    const u32 sign = std::signbit(v) ? 0x8000u : 0u;
    const double a = std::fabs(v);
    if (std::isinf(a)) return sign | 0x7C00u;
    if (a == 0) return sign;
    int e;
    std::frexp(a, &e);  // a in [2^(e-1), 2^e)
    int unbiased = e - 1;
    if (unbiased < -14) return sign | static_cast<u32>(std::nearbyint(std::ldexp(a, 24)));  // a denormal half (a result of 1024 is the smallest normal)
    double q = std::nearbyint(std::ldexp(a, 10 - unbiased));  // 1024 to 2048
    if (q >= 2048.0) {
        q = 1024.0;
        ++unbiased;
    }
    if (unbiased > 15) return sign | 0x7C00u;
    return sign | (static_cast<u32>(unbiased + 15) << 10) | static_cast<u32>(q - 1024.0);
}
u32 half_flush(u32 h) { return (h & 0x7C00u) == 0 ? (h & 0x8000u) : h; }

// ---- cases ----------------------------------------------------------------------------------------------------------------------------------------------------

// How the destination register is compared: Exact bits; Float (any NaN is any NaN); Loose (also a zero of either sign); Approx (a number of ulps or an absolute error: the device's
// own transcendental functions); Half (a register of two halves: lanes equal, both NaN, or both zero or denormal).
enum class Cmp : u8 { Exact, Float, Loose, Approx, Half };

struct Case {
    std::string family;
    std::vector<u64> words;  // the program: no EXIT (the harness adds it)
    bool floats = false;     // the registers and the bank hold floats
    bool halves = false;     // the registers and the bank hold pairs of halves
    bool denormals = false;  // float inputs may be denormal (a case with FTZ)
    bool big = false;        // float inputs may go up to 2^32 (conversions)
    Cmp cmp = Cmp::Exact;
    u32 dst = 255;           // the register compared with `cmp`; the others exactly
    u32 flag_mask = 0xF;     // the flags (bit 0 Z, 1 S, 2 C, 3 O) the case compares
    u32 ignore = 0;          // the registers (bit n: Rn) the case does not compare: temporaries of a program of several words
    u32 ulps = 0;
    float abs_tol = 0;
    std::function<void(Rng&, St&)> inputs;  // a case with its own ranges (MUFU, BFE) fixes the registers after the random fill
    std::function<void(St&)> model;         // the expected state from the input state
};

struct Family {
    std::string name;
    u32 modules;
    std::function<Case(Rng&, u32)> make;
};

s64 ordered(u32 v) { return (v & 0x80000000u) ? -static_cast<s64>(v & 0x7FFFFFFFu) : static_cast<s64>(v); }

bool result_ok(u32 got, u32 want, const Case& c) {
    if (got == want) return true;
    switch (c.cmp) {
        case Cmp::Exact: return false;
        case Cmp::Half:
            for (int lane = 0; lane < 2; ++lane) {
                const u32 g = (got >> (16 * lane)) & 0xFFFF, w = (want >> (16 * lane)) & 0xFFFF;
                if (g == w) continue;
                if ((g & 0x7C00) == 0x7C00 && (g & 0x3FF) && (w & 0x7C00) == 0x7C00 && (w & 0x3FF)) continue;
                if ((g & 0x7C00) == 0 && (w & 0x7C00) == 0) continue;
                return false;
            }
            return true;
        default: break;
    }
    if (is_nan(got) && is_nan(want)) return true;
    if (is_nan(got) || is_nan(want)) return false;
    if (c.cmp == Cmp::Loose && ((got | want) & 0x7FFFFFFFu) == 0) return true;
    if (c.cmp == Cmp::Approx) {
        if (std::isinf(F(got)) || std::isinf(F(want))) return false;
        if (std::fabs(F(got) - F(want)) <= c.abs_tol) return true;
        return std::llabs(ordered(got) - ordered(want)) <= static_cast<s64>(c.ulps);
    }
    return false;
}

// ---- the cases: floating point ----------------------------------------------------------------------------------------------------------------------------

Case gen_fadd(Rng& r, u32 k, Form f) {
    static const u32 opc[4] = {0x5c58, 0x4c58, 0x3858, 0x0800};  // L2006 (reg), L2080 (cbuf), L2126 (imm), L2167 (FADD32I)
    Case c;
    c.family = std::format("FADD.{}", form_name(f));
    c.floats = true;
    const Guard g = pick_guard(r);
    const u32 rd = rreg(r), ra = rreg(r);
    const Bsrc b = pick_b(r, f, true);
    const bool na = k & 1, aa = (k >> 1) & 1, nb = (k >> 2) & 1, ab = (k >> 3) & 1;  // the sixteen combinations of A's and B's negate and absolute value
    const bool wide = f == Form::Imm32;
    const bool ftz = r.chance(50), sat = !wide && r.chance(30);
    const u32 rnd = wide ? 0 : r.below(4);
    c.denormals = ftz;
    enc::W w(opc[static_cast<u32>(f)]);
    w.guard(g.pred, g.neg).rd(rd).ra(ra);
    put_b(w, b, true);
    if (wide) w.b(56, na).b(54, aa).b(53, nb).b(57, ab).b(55, ftz);                        // L2167: neg A 56, abs A 54, neg B 53, abs B 57, ftz 55
    else w.b(48, na).b(46, aa).b(45, nb).b(49, ab).b(50, sat).b(44, ftz).f(39, 2, rnd);    // L2006: neg A 48, abs A 46, neg B 45, abs B 49, sat 50, ftz 44, rounding 39 (rm 1, rp 2, rz 3: tab5cb8_2, L1275)
    c.words = {w.v};
    c.dst = rd;
    c.cmp = (rnd != 0 || sat) ? Cmp::Loose : Cmp::Float;
    c.model = [=](St& s) {
        if (!g.holds(s)) return;
        const float a = modf_(F(gets(s, ra)), na, aa, ftz), bb = modf_(F(bval(s, b)), nb, ab, ftz);
        float res = round_dir(static_cast<double>(a) + static_cast<double>(bb), rnd);
        if (ftz) res = flush_f(res);
        if (sat) res = sat_f(res);
        puts(s, rd, U(res));
    };
    return c;
}

Case gen_fmul(Rng& r, u32 k, Form f) {
    static const u32 opc[4] = {0x5c68, 0x4c68, 0x3868, 0x1e00};  // L2004, L2078, L2124, L2160
    static const int exponent_of[7] = {0, -1, -2, -3, 3, 2, 1};   // tab5c68_1 (L1338): d2, d4, d8 divide, m8, m4, m2 multiply: the codes 1 to 6
    const bool wide = f == Form::Imm32;
    Case c;
    c.family = std::format("FMUL.{}", form_name(f));
    c.floats = true;
    const Guard g = pick_guard(r);
    const u32 rd = rreg(r), ra = rreg(r);
    const Bsrc b = pick_b(r, f, true);
    const u32 code = wide ? 0 : k % 7;
    const bool negb = !wide && ((k / 7) & 1);  // envytools negates B (REG_20: L2004), not A
    const bool ftz = r.chance(50), sat = r.chance(25);
    const u32 rnd = wide ? 0 : (r.chance(40) ? 3 : r.below(4));
    c.denormals = ftz;
    enc::W w(opc[static_cast<u32>(f)]);
    w.guard(g.pred, g.neg).rd(rd).ra(ra);
    put_b(w, b, true);
    if (wide) w.b(53, ftz).b(55, sat);                                                          // L2160: ftz 53 (tab5980_0), sat 55
    else w.b(48, negb).f(41, 3, code).b(44, ftz).b(50, sat).f(39, 2, rnd);                       // L2004: neg B 48, post factor 41, ftz 44 (tab5c68_0), sat 50, rounding 39
    c.words = {w.v};
    c.dst = rd;
    c.cmp = (rnd != 0 || sat) ? Cmp::Loose : Cmp::Float;
    const int exponent = exponent_of[code];
    c.model = [=](St& s) {
        if (!g.holds(s)) return;
        float a = F(gets(s, ra)), bb = F(bval(s, b));
        if (ftz) {
            a = flush_f(a);
            bb = flush_f(bb);
        }
        if (negb) bb = -bb;
        float res = round_dir(std::ldexp(static_cast<double>(a) * static_cast<double>(bb), exponent), rnd);
        if (ftz) res = flush_f(res);
        if (sat) res = sat_f(res);
        puts(s, rd, U(res));
    };
    return c;
}

Case gen_ffma(Rng& r, u32 k, u32 which) {  // which: 0 reg, 1 "rc", 2 "cr", 3 imm, 4 FFMA32I
    static const u32 opc[5] = {0x5980, 0x5180, 0x4980, 0x3280, 0x0c00};  // L2034, L2049, L2104, L2152, L2166
    static const char* const names[5] = {"reg", "rc", "cr", "imm", "imm32"};
    Case c;
    c.family = std::format("FFMA.{}", names[which]);
    c.floats = true;
    const Guard g = pick_guard(r);
    const u32 rd = rreg(r), ra = rreg(r), breg = rreg(r), creg = rreg(r);
    const u32 bword = r.below(kBankWords), cword = r.below(kBankWords);
    u32 bimm = special_float(r, false, false);
    if (which == 3) bimm &= 0xFFFFF000u;
    const bool neg1 = k & 1, negc = (k >> 1) & 1, sat = (k >> 2) & 1, ftz = r.chance(50);
    c.denormals = ftz;
    enc::W w(opc[which]);
    w.guard(g.pred, g.neg).rd(rd).ra(ra);
    switch (which) {
        case 0: w.rb(breg).rc(creg); break;
        case 1: w.rc(breg).cbuf(kBank, cword); break;  // B is the register at 39 and C the constant word (L2049: REG_39, C34)
        case 2: w.cbuf(kBank, bword).rc(creg); break;  // B the constant word, C the register at 39 (L2104)
        case 3: w.imm20(bimm >> 12).rc(creg); break;
        default: w.imm32(bimm); break;
    }
    if (which == 4) w.b(56, neg1).b(57, negc).b(55, sat).b(53, ftz);  // L2166: neg of A 56, neg of C 57, sat 55, ftz 53 (the register at 0 is C)
    else w.b(48, neg1).b(49, negc).b(50, sat).b(53, ftz);             // L2034: neg of B 48, neg of C 49, sat 50, ftz 53 (tab5980_0)
    c.words = {w.v};
    c.dst = rd;
    c.cmp = sat ? Cmp::Loose : Cmp::Float;
    c.model = [=](St& s) {
        if (!g.holds(s)) return;
        float a = F(gets(s, ra));
        float b = (which == 0 || which == 1) ? F(gets(s, breg)) : (which == 2 ? F(s.cb[bword]) : F(bimm));
        float cv = which == 1 ? F(s.cb[cword]) : (which == 4 ? F(gets(s, rd)) : F(gets(s, creg)));
        if (ftz) {
            a = flush_f(a);
            b = flush_f(b);
            cv = flush_f(cv);
        }
        if (which == 4) {
            if (neg1) a = -a;
        } else if (neg1) {
            b = -b;
        }
        if (negc) cv = -cv;
        float res = std::fma(a, b, cv);
        if (ftz) res = flush_f(res);
        if (sat) res = sat_f(res);
        puts(s, rd, U(res));
    };
    return c;
}

Case gen_fmnmx(Rng& r, u32 k, Form f) {
    static const u32 opc[3] = {0x5c60, 0x4c60, 0x3860};  // L2005, L2079, L2125
    Case c;
    c.family = std::format("FMNMX.{}", form_name(f));
    c.floats = true;
    const Guard g = pick_guard(r);
    const u32 rd = rreg(r), ra = rreg(r);
    const Bsrc b = pick_b(r, f, true);
    const bool na = k & 1, aa = (k >> 1) & 1, nb = (k >> 2) & 1, ab = (k >> 3) & 1;
    const bool ftz = r.chance(50);
    const u32 pred = r.chance(50) ? 7 : r.below(7);
    const bool pnot = r.chance(50);
    c.denormals = ftz;
    enc::W w(opc[static_cast<u32>(f)]);
    w.guard(g.pred, g.neg).rd(rd).ra(ra).b(48, na).b(46, aa).b(45, nb).b(49, ab).b(44, ftz).pc(pred, pnot);  // L2005
    put_b(w, b, true);
    c.words = {w.v};
    c.dst = rd;
    c.cmp = Cmp::Loose;
    c.model = [=](St& s) {
        if (!g.holds(s)) return;
        const float a = modf_(F(gets(s, ra)), na, aa, ftz), bb = modf_(F(bval(s, b)), nb, ab, ftz);
        // Assumed, not from envytools: the minimum when the predicate (negated by its bit) is true, the maximum when false (the usual FMNMX: PT gives the minimum).
        const bool want_min = pget(s, pred, pnot);
        float res;
        if (std::isnan(a)) res = bb;
        else if (std::isnan(bb)) res = a;
        else res = want_min ? (a < bb ? a : bb) : (a > bb ? a : bb);
        if (ftz) res = flush_f(res);
        puts(s, rd, U(res));
    };
    return c;
}

Case gen_fset(Rng& r, u32 k, Form f) {
    static const u32 opc[3] = {0x5800, 0x4800, 0x3000};  // L2036, L2106, L2154
    Case c;
    c.family = std::format("FSET.{}", form_name(f));
    c.floats = true;
    const Guard g = pick_guard(r);
    const u32 rd = rreg(r), ra = rreg(r);
    const Bsrc b = pick_b(r, f, true);
    const u32 cmp = f == Form::Reg ? k & 15 : r.below(16), op = r.below(3);
    const bool bf = r.chance(50), ftz = r.chance(50), na = r.chance(30), aa = r.chance(30), nb = r.chance(30), ab = r.chance(30);
    const u32 pred = r.chance(50) ? 7 : r.below(7);
    const bool pnot = r.chance(30);
    c.denormals = ftz;
    enc::W w(opc[static_cast<u32>(f)]);
    // L2036: bf 52, comparison 48, bop 45, ftz 55, neg A 43, abs A 54, neg B 53, abs B 44, Pc 39 (not 42)
    w.guard(g.pred, g.neg).rd(rd).ra(ra).b(52, bf).f(48, 4, cmp).f(45, 2, op).b(55, ftz).b(43, na).b(54, aa).b(53, nb).b(44, ab).pc(pred, pnot);
    put_b(w, b, true);
    c.words = {w.v};
    c.model = [=](St& s) {
        if (!g.holds(s)) return;
        const float a = modf_(F(gets(s, ra)), na, aa, ftz), bb = modf_(F(bval(s, b)), nb, ab, ftz);
        const bool pass = bop(op, fcmp_code(cmp, a, bb), pget(s, pred, pnot));
        puts(s, rd, pass ? (bf ? 0x3F800000u : 0xFFFFFFFFu) : 0u);
    };
    return c;
}

Case gen_fsetp(Rng& r, u32 k, Form f) {
    static const u32 opc[3] = {0x5bb0, 0x4bb0, 0x36b0};  // L2024, L2095, L2142
    Case c;
    c.family = std::format("FSETP.{}", form_name(f));
    c.floats = true;
    const Guard g = pick_guard(r);
    const u32 ra = rreg(r);
    const Bsrc b = pick_b(r, f, true);
    const u32 cmp = f == Form::Reg ? k & 15 : r.below(16), op = r.below(3);
    u32 pd = r.chance(10) ? 7 : r.below(7), pd2 = r.chance(30) ? 7 : r.below(7);
    if (pd2 == pd) pd2 = 7;
    const bool ftz = r.chance(50), na = r.chance(30), aa = r.chance(30), nb = r.chance(30), ab = r.chance(30);
    const u32 pred = r.chance(50) ? 7 : r.below(7);
    const bool pnot = r.chance(30);
    c.denormals = ftz;
    enc::W w(opc[static_cast<u32>(f)]);
    // L2024: Pd 3, Pd2 0, neg B 6, abs A 7, Pc 39 (not 42), neg A 43, abs B 44, bop 45, ftz 47, comparison 48
    w.guard(g.pred, g.neg).ra(ra).f(0, 3, pd2).f(3, 3, pd).b(6, nb).b(7, aa).pc(pred, pnot).b(43, na).b(44, ab).f(45, 2, op).b(47, ftz).f(48, 4, cmp);
    put_b(w, b, true);
    c.words = {w.v};
    c.model = [=](St& s) {
        if (!g.holds(s)) return;
        const float a = modf_(F(gets(s, ra)), na, aa, ftz), bb = modf_(F(bval(s, b)), nb, ab, ftz);
        const bool res = fcmp_code(cmp, a, bb), pcv = pget(s, pred, pnot);
        const bool first = bop(op, res, pcv), second = bop(op, !res, pcv);  // assumed: the first predicate is the result, the second its complement
        pput(s, pd, first);
        pput(s, pd2, second);
    };
    return c;
}

Case gen_fcmp(Rng& r, u32 k, Form f) {
    static const u32 opc[3] = {0x5ba0, 0x4ba0, 0x36a0};  // L2025 (reg), L2096 ("cr": B the constant), L2143 (imm)
    Case c;
    c.family = std::format("FCMP.{}", f == Form::Cbuf ? "cr" : form_name(f));
    c.floats = true;
    const Guard g = pick_guard(r);
    const u32 rd = rreg(r), ra = rreg(r), rcv = rreg(r);
    const Bsrc b = pick_b(r, f, true);
    const u32 cmp = k & 15;
    const bool ftz = r.chance(50);
    c.denormals = ftz;
    enc::W w(opc[static_cast<u32>(f)]);
    w.guard(g.pred, g.neg).rd(rd).ra(ra).rc(rcv).f(48, 4, cmp).b(47, ftz);  // L2025: comparison 48, ftz 47, B, then the register at 39
    put_b(w, b, true);
    c.words = {w.v};
    c.dst = rd;
    c.cmp = Cmp::Float;
    c.model = [=](St& s) {
        if (!g.holds(s)) return;
        float tested = F(gets(s, rcv));
        if (ftz) tested = flush_f(tested);
        // Assumed, not from envytools: the register at 39 is compared with zero and chooses between A and B.
        puts(s, rd, fcmp_code(cmp, tested, 0.0f) ? gets(s, ra) : bval(s, b));
    };
    return c;
}

// MUFU and RRO. The sine and cosine go through RRO.SINCOS (the translator and the game do): the pair has to give sin(x) and cos(x) for x in radians, whatever the unit between them.
// `rro_imm`: only those that take an RRO, with its operand an immediate (L2120: F20_20, the top 20 bits of a float).
Case gen_mufu(Rng& r, u32 k, bool rro_imm) {
    struct Fn {
        const char* name;
        u32 code;
        bool via_rro;      // RRO.SINCOS or RRO.EX2 before it
        bool rro_ex2;
    };
    static const Fn fns[] = {{"COS", 0, true, false}, {"SIN", 1, true, false}, {"EX2", 2, true, true}, {"LG2", 3, false, false}, {"RCP", 4, false, false}, {"RSQ", 5, false, false}, {"SQRT", 8, false, false},
                             {"EX2.direct", 2, false, false}};
    const Fn& fn = fns[k % (rro_imm ? 3 : 8)];
    Case c;
    c.family = std::format("MUFU.{}{}", fn.name, rro_imm ? ".imm" : "");
    c.floats = true;
    c.cmp = Cmp::Approx;
    c.ulps = 8;
    const Guard g = pick_guard(r);
    const u32 imm = U(static_cast<float>((r.chance(50) ? -1.0 : 1.0) * (0.25 + r.below(10000) / 2000.0))) & 0xFFFFF000u;
    const u32 rd = r.below(6), rb = r.below(6), tmp = rd;  // RRO writes the destination, MUFU reads and rewrites it: only that register is left to compare
    const bool abs_ = r.chance(40), neg = (fn.code == 4 || fn.code <= 2) && r.chance(40), sat = r.chance(15);
    c.abs_tol = (fn.code == 0 || fn.code == 1) ? 2e-4f : (fn.code == 3 ? 5e-7f : 0.0f);
    c.dst = rd;
    // L2000: RRO.SINCOS / EX2 (tab5c90_0: bit 39), neg 45, abs 49, B at 20. L2062: MUFU function at 20 (tab5080_0, L1691), sat 50, neg 48, abs 46, A at 8.
    // The sine, cosine and exponential take their modifiers on the RRO, the other functions on the MUFU.
    enc::W mufu(0x5080);
    mufu.guard(g.pred, g.neg).rd(rd).f(20, 4, fn.code).b(50, sat);
    if (fn.via_rro) {
        enc::W rro(rro_imm ? 0x3890 : 0x5c90);
        rro.guard(g.pred, g.neg).rd(tmp).b(39, fn.rro_ex2).b(45, neg).b(49, abs_);
        if (rro_imm) rro.imm20(imm >> 12);
        else rro.rb(rb);
        mufu.ra(tmp);
        c.words = {rro.v, mufu.v};
    } else {
        mufu.ra(rb).b(48, neg).b(46, abs_);
        c.words = {mufu.v};
    }
    c.inputs = [=](Rng& rr, St& s) {
        for (u32 i = 0; i < kRegs; ++i) {
            const double mag = 0.05 + (rr.below(10000) / 10000.0) * (fn.code <= 1 ? 6.0 : (fn.code == 2 ? 20.0 : 500.0));
            const bool negative = (fn.code <= 2) && !abs_ && rr.chance(50);
            s.r[i] = U(static_cast<float>(negative ? -mag : mag));
        }
    };
    c.model = [=](St& s) {
        if (!g.holds(s)) return;
        double x = F(rro_imm ? imm : gets(s, rb));
        if (abs_) x = std::fabs(x);
        if (neg) x = -x;
        double y;
        switch (fn.code) {
            case 0: y = std::cos(x); break;
            case 1: y = std::sin(x); break;
            case 2: y = std::exp2(x); break;
            case 3: y = std::log2(x); break;
            case 4: y = 1.0 / x; break;
            case 5: y = 1.0 / std::sqrt(x); break;
            default: y = std::sqrt(x); break;
        }
        float res = static_cast<float>(y);
        if (sat) res = sat_f(res);
        puts(s, rd, U(res));
    };
    return c;
}

// ---- the cases: conversions ------------------------------------------------------------------------------------------------------------------------------------

float round_int(float f, u32 mode) {  // tab5cb0_1 (L1302) and tab5ca8_0 (L1310): 0 nearest even, 1 floor, 2 ceil, 3 trunc
    switch (mode & 3) {
        case 0: return std::nearbyint(f);
        case 1: return std::floor(f);
        case 2: return std::ceil(f);
        default: return std::trunc(f);
    }
}

Case gen_f2i(Rng& r, u32 k, Form f) {
    static const u32 opc[3] = {0x5cb0, 0x4cb0, 0x38b0};  // L1996, L2070, L2116
    Case c;
    c.family = std::format("F2I.{}", form_name(f));
    c.floats = true;
    c.big = true;
    const Guard g = pick_guard(r);
    const u32 rd = rreg(r);
    const Bsrc b = pick_b(r, f, true, true);
    const u32 size = (k & 8) ? 1 : 2;  // tab5cb0_2 (L1283): the destination at 8 (0 8 bits, 1 16, 2 32), signed at 12
    const bool is_signed = (k >> 2) & 1;
    const u32 rnd = k & 3;
    const bool ftz = r.chance(50), neg = r.chance(25), abs_ = r.chance(25);
    c.denormals = ftz;
    enc::W w(opc[static_cast<u32>(f)]);
    w.guard(g.pred, g.neg).rd(rd).f(8, 2, size).f(10, 2, 2).b(12, is_signed).f(39, 2, rnd).b(44, ftz).b(45, neg).b(49, abs_);  // L1996: source f32 (tab5cb0_0: 2 at 10), rounding 39, ftz 44, neg 45, abs 49
    put_b(w, b, true);
    c.words = {w.v};
    c.dst = rd;
    c.model = [=](St& s) {
        if (!g.holds(s)) return;
        float x = modf_(F(bval(s, b)), neg, abs_, ftz);
        if (std::isnan(x)) {
            puts(s, rd, 0);
            return;
        }
        const double y = round_int(x, rnd);
        const double bitsn = size == 1 ? 16 : 32;
        const double lo = is_signed ? -std::ldexp(1.0, static_cast<int>(bitsn) - 1) : 0.0, hi = is_signed ? std::ldexp(1.0, static_cast<int>(bitsn) - 1) - 1.0 : std::ldexp(1.0, static_cast<int>(bitsn)) - 1.0;
        const double clamped = y < lo ? lo : (y > hi ? hi : y);
        puts(s, rd, static_cast<u32>(static_cast<s64>(clamped)));  // a signed result is the two's complement (a 16-bit one sign-extended)
    };
    return c;
}

Case gen_i2f(Rng& r, u32 k, Form f) {
    static const u32 opc[3] = {0x5cb8, 0x4cb8, 0x38b8};  // L1995, L2069, L2115
    Case c;
    c.family = std::format("I2F.{}", form_name(f));
    const Guard g = pick_guard(r);
    const u32 rd = rreg(r);
    const Bsrc b = pick_b(r, f, false);
    const u32 size = k % 3;  // tab5cb8_1 (L1263): the source at 10 (0 8 bits, 1 16, 2 32), signed at 13
    const bool is_signed = (k / 3) & 1;
    const u32 rnd = r.below(4);
    const u32 selector = size == 0 ? r.below(4) : 0;  // tab5cf0_1 (L1200): bits 41-42 name the byte b1 to b3
    const bool neg = is_signed && r.chance(25), abs_ = is_signed && r.chance(25);
    enc::W w(opc[static_cast<u32>(f)]);
    w.guard(g.pred, g.neg).rd(rd).f(8, 2, 2).f(10, 2, size).b(13, is_signed).f(39, 2, rnd).f(41, 2, selector).b(45, neg).b(49, abs_);  // L1995: destination f32 (tab5cb8_0: 2 at 8), rounding 39 (tab5cb8_2), neg 45, abs 49
    put_b(w, b, false);
    c.words = {w.v};
    c.dst = rd;
    c.cmp = rnd != 0 ? Cmp::Loose : Cmp::Float;
    if (is_signed && size == 2 && (neg || abs_)) {  // the absolute value or negation of the most negative integer is not asserted (the 32-bit wrap and the exact value differ)
        c.inputs = [](Rng&, St& s) {
            for (u32& v : s.r) if (v == 0x80000000u) v = 0x7FFFFFFFu;
            for (u32& v : s.cb) if (v == 0x80000000u) v = 0x7FFFFFFFu;
        };
    }
    c.model = [=](St& s) {
        if (!g.holds(s)) return;
        const u32 raw = bval(s, b);
        s64 v;
        if (size == 0) {
            const u32 byte = (raw >> (8 * selector)) & 0xFF;
            v = is_signed ? static_cast<s64>(static_cast<s8>(byte)) : static_cast<s64>(byte);
        } else if (size == 1) {
            const u32 half = raw & 0xFFFF;
            v = is_signed ? static_cast<s64>(static_cast<s16>(half)) : static_cast<s64>(half);
        } else {
            v = is_signed ? static_cast<s64>(static_cast<s32>(raw)) : static_cast<s64>(raw);
        }
        if (abs_ && v < 0) v = -v;
        if (neg) v = -v;
        puts(s, rd, U(round_dir(static_cast<double>(v), rnd)));
    };
    return c;
}

Case gen_i2i(Rng& r, u32 k, Form f) {
    static const u32 opc[3] = {0x5ce0, 0x4ce0, 0x38e0};  // L1993, L2067, L2113
    Case c;
    c.family = std::format("I2I.{}", form_name(f));
    const Guard g = pick_guard(r);
    const u32 rd = rreg(r);
    const Bsrc b = pick_b(r, f, false);
    const u32 src_size = k % 3;               // tab5ce0_1 (L1218): the source size at 10, signed at 13; tab5ce0_0 (L1208): the destination size at 8, signed at 12
    const bool src_signed = (k / 3) & 1, dst_signed = (k / 6) & 1;
    const u32 selector = src_size == 0 ? r.below(4) : 0;
    const bool abs_ = src_signed && r.chance(40), neg = src_signed && r.chance(20), cc = r.chance(40);
    enc::W w(opc[static_cast<u32>(f)]);
    w.guard(g.pred, g.neg).rd(rd).f(8, 2, 2).f(10, 2, src_size).b(12, dst_signed).b(13, src_signed).f(41, 2, selector).b(45, neg).b(47, cc).b(49, abs_);  // L1993
    put_b(w, b, false);
    c.words = {w.v};
    c.flag_mask = 0x3;
    c.model = [=](St& s) {
        if (!g.holds(s)) return;
        const u32 raw = bval(s, b);
        s64 v;
        if (src_size == 0) {
            const u32 byte = (raw >> (8 * selector)) & 0xFF;
            v = src_signed ? static_cast<s64>(static_cast<s8>(byte)) : static_cast<s64>(byte);
        } else if (src_size == 1) {
            const u32 half = raw & 0xFFFF;
            v = src_signed ? static_cast<s64>(static_cast<s16>(half)) : static_cast<s64>(half);
        } else {
            v = src_signed ? static_cast<s64>(static_cast<s32>(raw)) : static_cast<s64>(raw);
        }
        if (abs_ && v < 0) v = -v;
        if (neg) v = -v;
        (void)dst_signed;  // a 32-bit destination takes the low 32 bits whatever its signedness
        const u32 res = static_cast<u32>(v);
        puts(s, rd, res);
        if (cc) set_flags(s, res, false, false);
    };
    return c;
}

Case gen_f2f(Rng& r, u32 k, Form f) {
    static const u32 opc[3] = {0x5ca8, 0x4ca8, 0x38a8};  // L1997, L2071, L2117
    Case c;
    c.family = std::format("F2F.{}", form_name(f));
    c.floats = true;
    const Guard g = pick_guard(r);
    const u32 rd = rreg(r);
    const Bsrc b = pick_b(r, f, true);
    const bool to_int = (k & 4) != 0;  // bit 42: round to an integer value (tab5ca8_0: with 39-40 the mode)
    const u32 rnd = k & 3;
    const bool ftz = r.chance(50), neg = r.chance(30), abs_ = r.chance(30), sat = r.chance(30);
    c.denormals = ftz;
    enc::W w(opc[static_cast<u32>(f)]);
    w.guard(g.pred, g.neg).rd(rd).f(8, 2, 2).f(10, 2, 2).b(42, to_int).f(39, 2, rnd).b(44, ftz).b(45, neg).b(49, abs_).b(50, sat);  // L1997
    put_b(w, b, true);
    c.words = {w.v};
    c.dst = rd;
    c.cmp = Cmp::Loose;
    c.model = [=](St& s) {
        if (!g.holds(s)) return;
        float x = modf_(F(bval(s, b)), neg, abs_, ftz);
        if (to_int) x = round_int(x, rnd);
        if (ftz) x = flush_f(x);
        if (sat) x = sat_f(x);
        puts(s, rd, U(x));
    };
    return c;
}

// ---- the cases: integer arithmetic and logic ------------------------------------------------------------------------------------------------------------------

Case gen_iadd(Rng& r, u32 k, Form f) {
    static const u32 opc[4] = {0x5c10, 0x4c10, 0x3810, 0x1c00};  // L2015, L2089, L2135, L2162 (IADD32I)
    const bool wide = f == Form::Imm32;
    Case c;
    c.family = std::format("IADD.{}", form_name(f));
    const Guard g = pick_guard(r);
    const u32 rd = rreg(r), ra = rreg(r);
    const Bsrc b = pick_b(r, f, false);
    // Both negation bits are one mode, "plus one" (.PO: the row does not name it; the row of IADD32I, L2161, does, and Mesa NAK's sm50.rs says of this one "encodes as iadd.po"). What it does
    // with the extend, the saturation or the flags is written nowhere: those words are among the declined ones.
    const bool na = (k & 1) != 0, nb = !wide && ((k >> 1) & 1), po = na && nb, sat = k >= 16 && !po;
    const bool x = !sat && !po && ((k >> 2) & 1), cc = !sat && !po && ((k >> 3) & 1);
    enc::W w(opc[static_cast<u32>(f)]);
    w.guard(g.pred, g.neg).rd(rd).ra(ra);
    put_b(w, b, false);
    if (wide) w.b(56, na).b(53, x).b(54, sat).b(52, cc);                      // L2162: neg A 56, x 53, sat 54, cc 52
    else w.b(49, na).b(48, nb).b(43, x).b(50, sat).b(47, cc);                  // L2015: neg A 49, neg B 48, x 43, sat 50, cc 47
    c.words = {w.v};
    c.flag_mask = (na || nb || x) ? 0x3 : 0xF;
    c.model = [=](St& s) {
        if (!g.holds(s)) return;
        const u32 a = gets(s, ra), bv = bval(s, b);
        // A negation is an inversion and one more. In the upper half of a wide subtraction (the extend) the one is the lower half's carry, so there it is the inversion alone (NAK's
        // OpIAdd2X takes these bits as a bitwise NOT, and its hw_tests.rs compares that with the hardware).
        const u32 aa = na && !po ? ~a : a, bb = nb && !po ? ~bv : bv;
        const u32 cin = x ? (s.cc[2] ? 1u : 0u) : (na || nb ? 1u : 0u);
        const u64 sum = static_cast<u64>(aa) + bb + cin;
        u32 res = static_cast<u32>(sum);
        if (sat) {
            const s64 ta = static_cast<s32>(a), tb = static_cast<s32>(bv), t = (na ? -ta : ta) + (nb ? -tb : tb);
            res = static_cast<u32>(static_cast<s32>(t > 2147483647ll ? 2147483647ll : (t < -2147483648ll ? -2147483648ll : t)));
        }
        puts(s, rd, res);
        if (cc) set_flags(s, res, (sum >> 32) != 0, (((aa ^ res) & (bb ^ res)) >> 31) != 0);
    };
    return c;
}

Case gen_iadd3(Rng& r, u32 k, Form f) {
    static const u32 opc[3] = {0x5cc0, 0x4cc0, 0x38c0};  // L1994, L2068, L2114
    Case c;
    c.family = std::format("IADD3.{}", form_name(f));
    const Guard g = pick_guard(r);
    const u32 rd = rreg(r), ra = rreg(r), rcv = rreg(r);
    const Bsrc b = pick_b(r, f, false);
    const bool na = k & 1, nb = (k >> 1) & 1, nc = (k >> 2) & 1;  // neg A 51, neg B 50, neg C 49 (the game: A = RZ, B and C negated)
    enc::W w(opc[static_cast<u32>(f)]);
    w.guard(g.pred, g.neg).rd(rd).ra(ra).rc(rcv).b(51, na).b(50, nb).b(49, nc);
    put_b(w, b, false);
    c.words = {w.v};
    c.model = [=](St& s) {
        if (!g.holds(s)) return;
        const u32 a = gets(s, ra), bv = bval(s, b), cv = gets(s, rcv);
        puts(s, rd, (na ? 0u - a : a) + (nb ? 0u - bv : bv) + (nc ? 0u - cv : cv));
    };
    return c;
}

Case gen_iscadd(Rng& r, u32 k, Form f) {
    static const u32 opc[3] = {0x5c18, 0x4c18, 0x3818};  // L2014, L2088, L2134
    Case c;
    c.family = std::format("ISCADD.{}", form_name(f));
    const Guard g = pick_guard(r);
    const u32 rd = rreg(r), ra = rreg(r);
    const Bsrc b = pick_b(r, f, false);
    const u32 shift = r.below(32);
    const bool na = k & 1, nb = (k >> 1) & 1, po = na && nb, cc = !po && ((k >> 2) & 1);  // both negation bits: .PO, as in IADD (its flags are declined)
    enc::W w(opc[static_cast<u32>(f)]);
    w.guard(g.pred, g.neg).rd(rd).ra(ra).b(49, na).b(48, nb).f(39, 5, shift).b(47, cc);  // L2014: neg A 49, neg B 48, shift 39 (U05_39), cc 47
    put_b(w, b, false);
    c.words = {w.v};
    c.flag_mask = (na || nb) ? 0x3 : 0xF;
    c.model = [=](St& s) {
        if (!g.holds(s)) return;
        const u32 x = gets(s, ra) << shift, bv = bval(s, b);
        const u32 xx = na && !po ? 0u - x : x, bb = po ? bv + 1 : (nb ? 0u - bv : bv);
        const u32 res = xx + bb;
        puts(s, rd, res);
        if (cc) set_flags(s, res, (static_cast<u64>(xx) + bb) >> 32 != 0, ((~(xx ^ bb) & (xx ^ res)) >> 31) != 0);
    };
    return c;
}

Case gen_imnmx(Rng& r, u32 k, Form f) {
    static const u32 opc[3] = {0x5c20, 0x4c20, 0x3820};  // L2013, L2087, L2133
    Case c;
    c.family = std::format("IMNMX.{}", form_name(f));
    const Guard g = pick_guard(r);
    const u32 rd = rreg(r), ra = rreg(r);
    const Bsrc b = pick_b(r, f, false);
    const bool is_signed = k & 1;
    const u32 pred = r.chance(50) ? 7 : r.below(7);
    const bool pnot = r.chance(50);
    enc::W w(opc[static_cast<u32>(f)]);
    w.guard(g.pred, g.neg).rd(rd).ra(ra).b(48, is_signed).pc(pred, pnot);  // L2013: signed 48 (tab5c30_0), Pc 39 (not 42)
    put_b(w, b, false);
    c.words = {w.v};
    c.model = [=](St& s) {
        if (!g.holds(s)) return;
        const u32 a = gets(s, ra), bv = bval(s, b);
        const bool less = is_signed ? static_cast<s32>(a) < static_cast<s32>(bv) : a < bv;
        const bool want_min = pget(s, pred, pnot);  // assumed, as FMNMX: the minimum when the predicate holds
        puts(s, rd, want_min == less ? a : bv);
    };
    return c;
}

Case gen_isetp(Rng& r, u32 k, Form f) {
    static const u32 opc[3] = {0x5b60, 0x4b60, 0x3660};  // L2028, L2099, L2146
    Case c;
    c.family = std::format("ISETP.{}", form_name(f));
    const Guard g = pick_guard(r);
    const u32 ra = rreg(r);
    const Bsrc b = pick_b(r, f, false);
    const u32 code = (k >> 1) & 7, op = r.below(3);
    const bool is_signed = k & 1;
    u32 pd = r.chance(10) ? 7 : r.below(7), pd2 = r.chance(30) ? 7 : r.below(7);
    if (pd2 == pd) pd2 = 7;
    const u32 pred = r.chance(50) ? 7 : r.below(7);
    const bool pnot = r.chance(30);
    enc::W w(opc[static_cast<u32>(f)]);
    // L2028: Pd 3, Pd2 0, Pc 39 (not 42), bop 45 (tab5bb0_1), signed 48 (tab5c30_0), comparison 49 (tab5b60_0)
    w.guard(g.pred, g.neg).ra(ra).f(0, 3, pd2).f(3, 3, pd).pc(pred, pnot).f(45, 2, op).b(48, is_signed).f(49, 3, code);
    put_b(w, b, false);
    c.words = {w.v};
    c.model = [=](St& s) {
        if (!g.holds(s)) return;
        const bool res = icmp_code(code, is_signed, gets(s, ra), bval(s, b)), pcv = pget(s, pred, pnot);
        pput(s, pd, bop(op, res, pcv));
        pput(s, pd2, bop(op, !res, pcv));
    };
    return c;
}

Case gen_iset(Rng& r, u32 k, Form f) {
    static const u32 opc[3] = {0x5b50, 0x4b50, 0x3650};  // L2029, L2100, L2147
    Case c;
    c.family = std::format("ISET.{}", form_name(f));
    const Guard g = pick_guard(r);
    const u32 rd = rreg(r), ra = rreg(r);
    const Bsrc b = pick_b(r, f, false);
    const u32 code = (k >> 1) & 7, op = r.below(3);
    const bool is_signed = k & 1, bf = r.chance(50);
    const u32 pred = r.chance(50) ? 7 : r.below(7);
    const bool pnot = r.chance(30);
    enc::W w(opc[static_cast<u32>(f)]);
    w.guard(g.pred, g.neg).rd(rd).ra(ra).b(44, bf).pc(pred, pnot).f(45, 2, op).b(48, is_signed).f(49, 3, code);  // L2029: bf 44
    put_b(w, b, false);
    c.words = {w.v};
    c.model = [=](St& s) {
        if (!g.holds(s)) return;
        const bool pass = bop(op, icmp_code(code, is_signed, gets(s, ra), bval(s, b)), pget(s, pred, pnot));
        puts(s, rd, pass ? (bf ? 0x3F800000u : 0xFFFFFFFFu) : 0u);
    };
    return c;
}

Case gen_icmp(Rng& r, u32 k, Form f) {
    static const u32 opc[3] = {0x5b40, 0x4b40, 0x3640};  // L2030 (reg), L2101 ("cr"), L2148 (imm)
    Case c;
    c.family = std::format("ICMP.{}", f == Form::Cbuf ? "cr" : form_name(f));
    const Guard g = pick_guard(r);
    const u32 rd = rreg(r), ra = rreg(r), rcv = rreg(r);
    const Bsrc b = pick_b(r, f, false);
    const u32 code = (k >> 1) & 7;
    const bool is_signed = k & 1;
    enc::W w(opc[static_cast<u32>(f)]);
    w.guard(g.pred, g.neg).rd(rd).ra(ra).rc(rcv).b(48, is_signed).f(49, 3, code);
    put_b(w, b, false);
    c.words = {w.v};
    c.model = [=](St& s) {
        if (!g.holds(s)) return;
        // Assumed, not from envytools: the register at 39 is compared with zero and chooses between A and B.
        puts(s, rd, icmp_code(code, is_signed, gets(s, rcv), 0) ? gets(s, ra) : bval(s, b));
    };
    return c;
}

Case gen_sel(Rng& r, u32, Form f) {
    static const u32 opc[3] = {0x5ca0, 0x4ca0, 0x38a0};  // L1998, L2072, L2118
    Case c;
    c.family = std::format("SEL.{}", form_name(f));
    const Guard g = pick_guard(r);
    const u32 rd = rreg(r), ra = rreg(r);
    const Bsrc b = pick_b(r, f, false);
    const u32 pred = r.chance(30) ? 7 : r.below(7);
    const bool pnot = r.chance(50);
    enc::W w(opc[static_cast<u32>(f)]);
    w.guard(g.pred, g.neg).rd(rd).ra(ra).pc(pred, pnot);
    put_b(w, b, false);
    c.words = {w.v};
    c.model = [=](St& s) {
        if (!g.holds(s)) return;
        puts(s, rd, pget(s, pred, pnot) ? gets(s, ra) : bval(s, b));  // assumed: A when the predicate holds
    };
    return c;
}

Case gen_lea(Rng& r, u32, Form f) {
    static const u32 opc[3] = {0x5bd0, 0x4bd0, 0x36d0};  // L2022, L2093, L2140
    Case c;
    c.family = std::format("LEA.LO.{}", form_name(f));
    const Guard g = pick_guard(r);
    const u32 rd = rreg(r), ra = rreg(r);
    const Bsrc b = pick_b(r, f, false);
    const u32 shift = r.below(32);
    enc::W w(opc[static_cast<u32>(f)]);
    w.guard(g.pred, g.neg).rd(rd).ra(ra).f(39, 5, shift).f(48, 3, 7);  // L2022: shift 39 (U05_39), the predicate out at 48 (PT: none)
    put_b(w, b, false);
    c.words = {w.v};
    c.model = [=](St& s) {
        if (!g.holds(s)) return;
        puts(s, rd, (gets(s, ra) << shift) + bval(s, b));
    };
    return c;
}

u32 logic_op(u32 op, u32 a, u32 b) {  // tab5c40_0 (L1349): and, or, xor, pass_b
    switch (op & 3) {
        case 0: return a & b;
        case 1: return a | b;
        case 2: return a ^ b;
        default: return b;
    }
}

// LOP: the predicate result modes of tab5c40_1 (L1357: 0 none, 1 "t", 2 "z", 3 "nz"). The cases take 0, 2 (the predicate says the result is zero) and 3 (non-zero); the meaning of 1 is
// not given.
Case gen_lop(Rng& r, u32 k, Form f) {
    static const u32 opc[3] = {0x5c40, 0x4c40, 0x3840};  // L2009, L2083, L2129
    Case c;
    c.family = std::format("LOP.{}", form_name(f));
    const Guard g = pick_guard(r);
    const u32 rd = rreg(r), ra = rreg(r);
    const Bsrc b = pick_b(r, f, false);
    const u32 op = k & 3, mode_index = (k >> 2) & 3, mode = mode_index == 1 ? 2 : (mode_index == 2 ? 3 : 0);  // 0, 2, 3, 0
    const bool inva = (k >> 4) & 1, invb = (k >> 5) & 1;
    const u32 pd = mode_index == 0 ? 7 : (r.chance(15) ? 7 : r.below(7));  // mode_index 3: mode 0 with a destination
    const bool cc = r.chance(15);
    enc::W w(opc[static_cast<u32>(f)]);
    // L2009: op 41, inv A 39, inv B 40, x 43, predicate result 44, Pd 48, cc 47
    w.guard(g.pred, g.neg).rd(rd).ra(ra).f(41, 2, op).b(39, inva).b(40, invb).f(44, 2, mode).f(48, 3, pd).b(47, cc);
    put_b(w, b, false);
    c.words = {w.v};
    c.flag_mask = 0x3;
    c.model = [=](St& s) {
        if (!g.holds(s)) return;
        const u32 a = gets(s, ra), bv = bval(s, b);
        const u32 res = logic_op(op, inva ? ~a : a, invb ? ~bv : bv);
        puts(s, rd, res);
        // The row (tab5c40_1, L1357) names t, z and nz and leaves mode 0 blank: false (Ryujinx's PredicateOp.F, yuzu's False).
        pput(s, pd, mode == 2 ? res == 0 : (mode == 3 && res != 0));
        if (cc) set_flags(s, res, false, false);
    };
    return c;
}

Case gen_lop32i(Rng& r, u32 k) {
    Case c;
    c.family = "LOP32I.imm32";
    const Guard g = pick_guard(r);
    const u32 rd = rreg(r), ra = rreg(r), imm = special_int(r);
    const u32 op = k & 3;
    const bool inva = (k >> 2) & 1, invb = (k >> 3) & 1, cc = r.chance(20);
    enc::W w(0x0400);  // L2168: op 53 (tab0400_0, L1807), cc 52, inv A 55, inv B 56, the immediate at 20
    w.guard(g.pred, g.neg).rd(rd).ra(ra).imm32(imm).f(53, 2, op).b(52, cc).b(55, inva).b(56, invb);
    c.words = {w.v};
    c.flag_mask = 0x3;
    c.model = [=](St& s) {
        if (!g.holds(s)) return;
        const u32 a = gets(s, ra);
        const u32 res = logic_op(op, inva ? ~a : a, invb ? ~imm : imm);
        puts(s, rd, res);
        if (cc) set_flags(s, res, false, false);
    };
    return c;
}

Case gen_lop3(Rng& r, u32 k) {
    Case c;
    c.family = "LOP3.reg";
    const Guard g = pick_guard(r);
    const u32 rd = rreg(r), ra = rreg(r), rb = rreg(r), rcv = rreg(r);
    const u32 lut = static_cast<u32>(r.bits(8));
    const u32 mode_index = k % 3, mode = mode_index == 0 ? 0 : mode_index + 1;  // 0, 2 (z), 3 (nz): tab5be0_0 (L1391)
    const u32 pd = mode == 0 ? 7 : r.below(7);
    enc::W w(0x5be0);  // L2020: lut 28, x 38, predicate result 36, Pd 48, cc 47
    w.guard(g.pred, g.neg).rd(rd).ra(ra).rb(rb).rc(rcv).f(28, 8, lut).f(36, 2, mode).f(48, 3, pd);
    c.words = {w.v};
    c.model = [=](St& s) {
        if (!g.holds(s)) return;
        const u32 a = gets(s, ra), bv = gets(s, rb), cv = gets(s, rcv);
        u32 res = 0;
        for (u32 bit = 0; bit < 32; ++bit) {
            const u32 index = (((a >> bit) & 1) << 2) | (((bv >> bit) & 1) << 1) | ((cv >> bit) & 1);  // the table's index: A the high bit (assumed: the usual order, A = 0xF0, B = 0xCC, C = 0xAA)
            res |= ((lut >> index) & 1) << bit;
        }
        puts(s, rd, res);
        if (mode == 2) pput(s, pd, res == 0);
        if (mode == 3) pput(s, pd, res != 0);
    };
    return c;
}

Case gen_shl(Rng& r, u32 k, Form f) {
    static const u32 opc[3] = {0x5c48, 0x4c48, 0x3848};  // L2008, L2082, L2128
    Case c;
    c.family = std::format("SHL.{}", form_name(f));
    const Guard g = pick_guard(r);
    const u32 rd = rreg(r), ra = rreg(r);
    const Bsrc b = pick_b(r, f, false);
    const bool wrap = k & 1, cc = (k >> 1) & 1;
    enc::W w(opc[static_cast<u32>(f)]);
    w.guard(g.pred, g.neg).rd(rd).ra(ra).b(39, wrap).b(47, cc);  // L2008: w 39, x 43, cc 47
    put_b(w, b, false);
    c.words = {w.v};
    c.flag_mask = 0x3;
    c.model = [=](St& s) {
        if (!g.holds(s)) return;
        const u32 a = gets(s, ra), n = bval(s, b);
        const u32 res = wrap ? (a << (n & 31)) : (n < 32 ? (a << n) : 0u);
        puts(s, rd, res);
        if (cc) set_flags(s, res, false, false);
    };
    return c;
}

Case gen_shr(Rng& r, u32 k, Form f) {
    static const u32 opc[3] = {0x5c28, 0x4c28, 0x3828};  // L2012, L2086, L2132
    Case c;
    c.family = std::format("SHR.{}", form_name(f));
    const Guard g = pick_guard(r);
    const u32 rd = rreg(r), ra = rreg(r);
    const Bsrc b = pick_b(r, f, false);
    const bool wrap = k & 1, is_signed = (k >> 1) & 1, cc = (k >> 2) & 1;
    enc::W w(opc[static_cast<u32>(f)]);
    w.guard(g.pred, g.neg).rd(rd).ra(ra).b(39, wrap).b(48, is_signed).b(47, cc);  // L2012: signed 48 (tab5c30_0), w 39, x 44, brev 40, cc 47
    put_b(w, b, false);
    c.words = {w.v};
    c.flag_mask = 0x3;
    c.model = [=](St& s) {
        if (!g.holds(s)) return;
        const u32 a = gets(s, ra), n = bval(s, b);
        const u32 amount = wrap ? (n & 31) : (n < 32 ? n : 32);
        u32 res;
        if (is_signed) res = static_cast<u32>(static_cast<s32>(a) >> (amount >= 32 ? 31 : amount));
        else res = amount >= 32 ? 0u : (a >> amount);
        puts(s, rd, res);
        if (cc) set_flags(s, res, false, false);
    };
    return c;
}

Case gen_bfe(Rng& r, u32 k, Form f) {
    static const u32 opc[3] = {0x5c00, 0x4c00, 0x3800};  // L2017, L2091, L2137
    Case c;
    c.family = std::format("BFE.{}", form_name(f));
    const Guard g = pick_guard(r);
    const u32 rd = rreg(r), ra = r.below(kRegs);
    Bsrc b = pick_b(r, f, false);
    if (f == Form::Reg) b.reg = rreg_not(r, ra);
    const bool is_signed = k & 1;
    const bool past = (k >> 1) & 1;  // a field that starts past bit 31
    const u32 pos = past ? 32 + r.below(32) : r.below(32), len = past ? 1 + r.below(32) : r.below(33);
    if (f == Form::Imm20) b.value = pos | (len << 8);
    enc::W w(opc[static_cast<u32>(f)]);
    w.guard(g.pred, g.neg).rd(rd).ra(ra).b(48, is_signed);  // L2017: signed 48 (tab5c30_0), brev 40, cc 47
    put_b(w, b, false);
    c.words = {w.v};
    const u32 breg = b.reg;
    c.inputs = [=](Rng& rr, St& s) {
        if (f == Form::Reg) s.r[breg] = rr.below(64) | (rr.below(33) << 8);
        if (f == Form::Cbuf) for (u32 i = 0; i < kBankWords; ++i) s.cb[i] = (past ? 32 + rr.below(32) : rr.below(64)) | ((1 + rr.below(32)) << 8);
    };
    c.model = [=](St& s) {
        if (!g.holds(s)) return;
        const u32 bv = bval(s, b);
        const u32 p = bv & 0xFF, l = (bv >> 8) & 0xFF;  // the position is B's low byte, the length its second byte
        // A without end: its sign (or zeros) above bit 31, which is what a field that reaches or starts past the top takes (PTX's bfe: the sign is the field's last bit or, past the top,
        // A's own, and "if the start position is beyond the msb of the input, the destination d is filled with the replicated sign bit"). An empty field is zero.
        const u32 a = gets(s, ra);
        const s64 endless = is_signed ? static_cast<s64>(static_cast<s32>(a)) : static_cast<s64>(a);
        const s64 from = endless >> std::min<u32>(p, 63);
        u32 res = 0;
        if (l >= 32) res = static_cast<u32>(from);
        else if (l > 0) res = is_signed ? static_cast<u32>(static_cast<s32>(static_cast<u32>(from) << (32 - l)) >> (32 - l)) : static_cast<u32>(from) & ((1u << l) - 1);
        puts(s, rd, res);
    };
    return c;
}

Case gen_popc_flo(Rng& r, u32 k, bool flo) {
    Case c;
    c.family = flo ? "FLO.reg" : "POPC.reg";
    const Guard g = pick_guard(r);
    const u32 rd = rreg(r), rb = rreg(r);
    const bool inv = k & 1, sh = flo && ((k >> 1) & 1), is_signed = flo && ((k >> 2) & 1);
    enc::W w(flo ? 0x5c30 : 0x5c08);  // L2011 (FLO: sh 41, inv 40, signed 48) and L2016 (POPC: inv 40)
    w.guard(g.pred, g.neg).rd(rd).rb(rb).b(40, inv).b(41, sh).b(48, is_signed);
    c.words = {w.v};
    c.model = [=](St& s) {
        if (!g.holds(s)) return;
        u32 v = gets(s, rb);
        if (inv) v = ~v;
        if (!flo) {
            puts(s, rd, static_cast<u32>(std::popcount(v)));
            return;
        }
        if (is_signed && static_cast<s32>(v) < 0) v = ~v;
        u32 pos = v == 0 ? 0xFFFFFFFFu : static_cast<u32>(31 - std::countl_zero(v));
        if (sh && pos != 0xFFFFFFFFu) pos = 31 - pos;
        puts(s, rd, pos);
    };
    return c;
}

// SHF (L1990, L2018, L2110, L2138): the 64-bit value Rc:Ra shifted by B, the high word for a left shift (the low word for a right shift) unless HI (48) is set, which takes the other word; W (50) wraps the amount; the type at 37 (tab5cf8_1,
// L1179: none, 2 u64, 3 s64: the cases take none, the 32-bit one) and X (49) are not set. The 32-bit funnel clamps the amount at 32 (W: modulo 32). The model is the funnel shift of the
// definition (PTX shf.l and shf.r: Rc is the high word, Ra the low one); where Maxwell's U32 type with HI clear returns something else, this shows it.
Case gen_shf(Rng& r, u32 k, bool left, Form f) {
    static const u32 opc_left[3] = {0x5bf8, 0x0, 0x36f8}, opc_right[3] = {0x5cf8, 0x0, 0x38f8};
    Case c;
    c.family = std::format("SHF.{}.{}", left ? "L" : "R", form_name(f));
    const Guard g = pick_guard(r);
    const u32 rd = rreg(r), ra = r.below(kRegs), rcv = rreg_not(r, ra);
    const u32 amount = r.below(40);  // past 31: the clamp (to 32) and the wrap (modulo 32) differ
    Bsrc b = pick_b(r, f, false);
    if (f == Form::Reg) {
        b.reg = r.below(kRegs);
        while (b.reg == ra || b.reg == rcv) b.reg = r.below(kRegs);
    }
    if (f == Form::Imm20) b.value = amount;
    const bool hi = !left && (k & 1), wrap = (k >> 1) & 1;  // SHF.L with HI is illegal (Mesa NAK sm50.rs: the encoder rejects .high on a left shift): a decline case below
    enc::W w(left ? opc_left[static_cast<u32>(f)] : opc_right[static_cast<u32>(f)]);
    w.guard(g.pred, g.neg).rd(rd).ra(ra).rc(rcv).b(48, hi).b(50, wrap);
    if (f == Form::Reg) w.rb(b.reg);
    else w.f(20, 6, amount);  // L2110: U06_20
    c.words = {w.v};
    c.inputs = [=](Rng&, St& s) {
        if (f == Form::Reg && b.reg < kRegs) s.r[b.reg] = amount;
    };
    c.model = [=](St& s) {
        if (!g.holds(s)) return;
        const u64 value = (static_cast<u64>(gets(s, rcv)) << 32) | gets(s, ra);
        const u32 n_raw = f == Form::Reg ? amount : b.value, n = wrap ? (n_raw & 31) : std::min<u32>(n_raw, 32);
        const u64 shifted = left ? (value << n) : (value >> n);
        // A left shift returns the upper word of the shifted funnel and a right shift the lower one (PTX shf.l and shf.r; Mesa NAK sm50.rs for the SM50 encoding), HI on a right shift
        // the upper one. The game's only SHF word, SHF.L Rd, RZ, 7, Rd (every flag clear), is then Rd = Rd << 7, what a 128-byte record index needs.
        const bool take_high = hi != left;
        puts(s, rd, static_cast<u32>(take_high ? (shifted >> 32) : shifted));
    };
    return c;
}

// ---- XMAD (L2031 reg, L2050 "rc", L2064 constant B, L2149 imm). Fields as the rows give them; the product of the selected 16-bit halves plus C, PSL shifts the product up by 16, MRG puts B's low
// half above the result's, CBCC adds B << 16 to C (the semantics are those of the instruction as the game's 32-bit multiplies use it: see the multiply idioms below). ---

Case gen_xmad(Rng& r, u32 k, u32 which) {  // which: 0 reg, 1 imm, 2 constant B
    Case c;
    static const char* const names[3] = {"reg", "imm", "cr"};
    c.family = std::format("XMAD.{}", names[which]);
    const Guard g = pick_guard(r);
    const u32 rd = rreg(r), ra = rreg(r), rcv = rreg(r), rbreg = rreg(r);
    const u32 word = r.below(kBankWords);
    const u32 imm16 = static_cast<u32>(r.bits(16));
    const bool sa = (k & 1) != 0, sb = ((k >> 1) & 1) != 0, h1a = ((k >> 2) & 1) != 0, h1b = which != 1 && ((k >> 3) & 1);
    const bool psl = r.chance(40), mrg = r.chance(40), cbcc = r.chance(40);
    enc::W w(which == 0 ? 0x5b00 : (which == 1 ? 0x3600 : 0x4e00));
    w.guard(g.pred, g.neg).rd(rd).ra(ra).rc(rcv).b(48, sa).b(49, sb).b(53, h1a);  // tab5b00_0 (L1458): A signed 48, B signed 49; A.H1 at 53
    if (which == 0) w.rb(rbreg).b(35, h1b).b(36, psl).b(37, mrg).f(50, 3, cbcc ? 4 : 0);                // L2031: B.H1 35, PSL 36, MRG 37, mode 50 (tab5b00_1: CBCC is 4)
    else if (which == 1) w.f(20, 16, imm16).b(36, psl).b(37, mrg).f(50, 3, cbcc ? 4 : 0);              // L2149: the 16-bit immediate at 20
    else w.cbuf(kBank, word).b(52, h1b).b(55, psl).b(56, mrg);                                          // L2064: B.H1 52, PSL 55, MRG 56; the mode (tab5100_0, bits 50 to 51) stays "none": this form has no CBCC
    c.words = {w.v};
    c.model = [=](St& s) {
        if (!g.holds(s)) return;
        const u32 a = gets(s, ra), cv = gets(s, rcv);
        const u32 bfull = which == 0 ? gets(s, rbreg) : (which == 1 ? imm16 : s.cb[word]);
        auto half = [](u32 v, bool high, bool is_signed) -> s64 {
            const u32 h = (v >> (high ? 16 : 0)) & 0xFFFF;
            return is_signed ? static_cast<s64>(static_cast<s16>(h)) : static_cast<s64>(h);
        };
        const s64 product = half(a, h1a, sa) * half(bfull, h1b, sb);
        u32 p = static_cast<u32>(product);
        if (psl) p <<= 16;
        const bool use_cbcc = which != 2 && cbcc;
        const u32 addend = use_cbcc ? cv + (bfull << 16) : cv;
        u32 res = p + addend;
        if (mrg) res = (bfull << 16) | (res & 0xFFFF);
        puts(s, rd, res);
    };
    return c;
}

// The 32-bit multiply of the game's code, written with envytools' fields: t = XMAD.MRG a, b.H1, RZ; u = XMAD a, b, RZ; r = XMAD.PSL.CBCC a.H1, t.H1, u. It has to give a * b modulo
// 2^32 whatever the operands: this checks the fields (B.H1, MRG, PSL, A.H1, CBCC) against an identity instead of a reading. `constant`: b comes from the bank (the "cr" form).
Case gen_mul32(Rng& r, u32 k) {
    const bool constant = (k & 1) != 0;
    Case c;
    c.family = constant ? "XMAD.multiply32.cr" : "XMAD.multiply32.reg";
    const u32 ra = r.below(5), rbv = r.below(5), tmp = 5, u = 6, rd = 7;
    const u32 word = r.below(kBankWords);
    enc::W t(constant ? 0x4e00 : 0x5b00), uu(constant ? 0x4e00 : 0x5b00), rr(0x5b00);
    t.guard(7, false).rd(tmp).ra(ra).rc(255);
    uu.guard(7, false).rd(u).ra(ra).rc(255);
    if (constant) {
        t.cbuf(kBank, word).b(52, true).b(56, true);  // XMAD.MRG with B.H1: B.H1 52, MRG 56 (L2064)
        uu.cbuf(kBank, word);
    } else {
        t.rb(rbv).b(35, true).b(37, true);            // B.H1 35, MRG 37 (L2031)
        uu.rb(rbv);
    }
    rr.guard(7, false).rd(rd).ra(ra).rc(u).rb(tmp).b(53, true).b(35, true).b(36, true).f(50, 3, 4);  // A.H1 53, B.H1 35 of t, PSL 36, CBCC 4 (tab5b00_1: bit 52)
    c.words = {t.v, uu.v, rr.v};
    c.ignore = (1u << tmp) | (1u << u);  // the two partial results
    c.model = [=](St& s) {
        const u32 a = gets(s, ra), bv = constant ? s.cb[word] : gets(s, rbv);
        puts(s, rd, a * bv);
    };
    return c;
}

// ---- predicates ------------------------------------------------------------------------------------------------------------------------------------------------

Case gen_r2p(Rng& r, u32) {
    Case c;
    c.family = "R2P.imm";
    const Guard g = pick_guard(r);
    const u32 ra = rreg(r), byte = r.below(4);
    const u32 mask = static_cast<u32>(r.bits(7));
    enc::W w(0x38f0);  // L2111: pr/cc 40, the byte 41, Ra, the mask S20_20
    w.guard(g.pred, g.neg).ra(ra).f(41, 2, byte).imm20(mask);
    c.words = {w.v};
    c.model = [=](St& s) {
        if (!g.holds(s)) return;
        const u32 value = gets(s, ra) >> (8 * byte);
        for (u32 bit = 0; bit < 7; ++bit)
            if ((mask >> bit) & 1) s.p[bit] = ((value >> bit) & 1) != 0;
    };
    return c;
}

Case gen_psetp(Rng& r, u32 k, bool set) {
    Case c;
    c.family = set ? "PSET.none" : "PSETP.none";
    const Guard g = pick_guard(r);
    const u32 rd = rreg(r);
    const u32 pa = r.below(8), pb = r.below(8), pcn = r.below(8);
    const bool na = r.chance(40), nb = r.chance(40), nc = r.chance(40), bf = k & 1;
    const u32 op1 = r.below(3), op2 = r.below(3);
    u32 pd = r.chance(10) ? 7 : r.below(7), pd2 = r.chance(30) ? 7 : r.below(7);
    if (pd2 == pd) pd2 = 7;
    enc::W w(set ? 0x5088 : 0x5090);  // L2061 (PSET: bf 44), L2060 (PSETP): Pa 12 (not 15), the first operation 24, Pb 29 (not 32), Pc 39 (not 42), the second 45
    w.guard(g.pred, g.neg).f(12, 3, pa).b(15, na).f(24, 2, op1).f(29, 3, pb).b(32, nb).pc(pcn, nc).f(45, 2, op2);
    if (set) w.rd(rd).b(44, bf);
    else w.f(0, 3, pd2).f(3, 3, pd);
    c.words = {w.v};
    c.model = [=](St& s) {
        if (!g.holds(s)) return;
        const bool first = bop(op1, pget(s, pa, na), pget(s, pb, nb)), pcv = pget(s, pcn, nc);
        if (set) {
            puts(s, rd, bop(op2, first, pcv) ? (bf ? 0x3F800000u : 0xFFFFFFFFu) : 0u);
            return;
        }
        pput(s, pd, bop(op2, first, pcv));
        pput(s, pd2, bop(op2, !first, pcv));
    };
    return c;
}

Case gen_csetp(Rng& r, u32 k) {
    static const u32 codes[] = {0, 2, 5, 10, 13, 15};  // F EQ NE EQU NEU T: the codes that are the zero flag alone (tab50b0_0, L1647)
    Case c;
    c.family = "CSETP.none";
    const Guard g = pick_guard(r);
    const u32 code = codes[k % 6], op = r.below(3);
    u32 pd = r.chance(10) ? 7 : r.below(7), pd2 = r.chance(30) ? 7 : r.below(7);
    if (pd2 == pd) pd2 = 7;
    const u32 pcn = r.below(8);
    const bool nc = r.chance(40);
    enc::W w(0x50a0);  // L2058: the code at 8, Pd 3, Pd2 0, bop 45, Pc 39 (not 42)
    w.guard(g.pred, g.neg).f(0, 3, pd2).f(3, 3, pd).f(8, 5, code).pc(pcn, nc).f(45, 2, op);
    c.words = {w.v};
    c.model = [=](St& s) {
        if (!g.holds(s)) return;
        const bool z = s.cc[0];
        const bool res = code == 0 ? false : (code == 15 ? true : (code == 2 || code == 10 ? z : !z));
        const bool pcv = pget(s, pcn, nc);
        pput(s, pd, bop(op, res, pcv));
        pput(s, pd2, bop(op, !res, pcv));
    };
    return c;
}

// ---- half precision ----------------------------------------------------------------------------------------------------------------------------------------------

// The operand swizzle codes of tab5d10_1 (L1141: 0 none, 1 f32, 2 h0_h0, 3 h1_h1; bits 47 to 48) and tab5d10_2 (L1149: bits 28 to 29), the merge codes of tab5d10_0 (L1133: 0 none, 1 f32,
// 2 mrg_h0, 3 mrg_h1; bits 49 to 50). "none" is the register as its two halves; "f32" is the register as one float converted to a half in both lanes.
void half_source(u32 value, u32 swizzle, double out[2]) {
    switch (swizzle & 3) {
        case 0:
            out[0] = half_to_float(value & 0xFFFF);
            out[1] = half_to_float(value >> 16);
            break;
        case 1: out[0] = out[1] = half_to_float(double_to_half(static_cast<double>(F(value)))); break;
        case 2: out[0] = out[1] = half_to_float(value & 0xFFFF); break;
        default: out[0] = out[1] = half_to_float(value >> 16); break;
    }
}
double half_mod(double v, bool neg, bool abs_, bool ftz) {
    if (ftz && std::fabs(v) < 6.103515625e-05) v = std::copysign(0.0, v);
    if (abs_) v = std::fabs(v);
    return neg ? -v : v;
}

Case gen_hadd2(Rng& r, u32 k, bool imm) {
    Case c;
    c.family = imm ? "HADD2.imm" : "HADD2.reg";
    c.halves = true;
    const Guard g = pick_guard(r);
    const u32 rd = rreg(r), ra = rreg(r), rbv = rreg(r);
    const u32 swz_a = k & 3, swz_b = imm ? 0 : (k >> 2) & 3;  // every code of A (and of B in the register form): the game only has 2
    u32 merge = imm ? (k >> 2) & 3 : (k >> 4) % 3;           // 0, 1, 2 (the register form), 0 to 3 (the immediate form)
    const bool na = r.chance(30), aa = r.chance(30), nb = !imm && r.chance(30), ab = !imm && r.chance(30), ftz = r.chance(50), sat = r.chance(25);
    if (merge == 3 && (swz_a < 2 || imm || swz_b < 2)) merge = 2;  // the lane that MRG_H1 takes is not stated: both lanes alike (the register form with both operands one half)
    u32 lo = 0, hi = 0;
    if (imm) {
        lo = static_cast<u32>(r.bits(16)) & 0xFFC0u;
        hi = static_cast<u32>(r.bits(16)) & 0xFFC0u;
        if (r.chance(50)) lo = 0x3C00;
    }
    c.denormals = ftz;
    enc::W w(imm ? 0x7a00 : 0x5d10);
    // L1987 (reg): ftz 39, sat 32, merge 49, neg A 43, abs A 44, A's swizzle 47, neg B 31, abs B 30, B's swizzle 28, B at 20.
    // L1977 (imm): ftz 39, sat 52, neg A 43, abs A 44, the two lanes of B at 20 to 28 and 29 (low lane, its sign), 30 to 38 and 56 (high lane).
    w.guard(g.pred, g.neg).rd(rd).ra(ra).b(39, ftz).b(43, na).b(44, aa).f(47, 2, swz_a).f(49, 2, merge);
    if (imm) w.b(52, sat).f(20, 9, lo >> 6).b(29, (lo >> 15) & 1).f(30, 9, hi >> 6).b(56, (hi >> 15) & 1);
    else w.b(32, sat).rb(rbv).f(28, 2, swz_b).b(30, ab).b(31, nb);
    c.words = {w.v};
    c.dst = rd;
    c.cmp = Cmp::Half;
    c.model = [=](St& s) {
        if (!g.holds(s)) return;
        double a[2], bb[2];
        half_source(gets(s, ra), swz_a, a);
        if (imm) {
            bb[0] = half_to_float(lo);
            bb[1] = half_to_float(hi);
        } else {
            half_source(gets(s, rbv), swz_b, bb);
        }
        u32 h[2];
        for (int lane = 0; lane < 2; ++lane) {
            const double x = half_mod(a[lane], na, aa, ftz);
            const double y = imm ? half_mod(bb[lane], false, false, ftz) : half_mod(bb[lane], nb, ab, ftz);
            double sum = x + y;
            if (sat) sum = sum > 0.0 ? std::min(sum, 1.0) : 0.0;  // SAT maps negative zero and NaN to positive zero
            h[lane] = double_to_half(sum);
            if (ftz) h[lane] = half_flush(h[lane]);
        }
        u32 value;
        switch (merge) {
            case 0: value = h[0] | (h[1] << 16); break;
            case 1: value = U(half_to_float(h[0])); break;
            case 2: value = (gets(s, rd) & 0xFFFF0000u) | h[0]; break;
            default: value = (gets(s, rd) & 0xFFFFu) | (h[1] << 16); break;
        }
        puts(s, rd, value);
    };
    if (merge == 1) c.cmp = Cmp::Float;
    return c;
}

// HSETP2 (L1985, the register form): compare 35 (the FSETP codes of tab5d18_0, L1113), Pc 39 (not 42), neg A 43, abs A 44, bop 45, A's swizzle 47, H_AND at bit 49 (the constant and
// immediate forms have it at 53: L1973; in the register form bit 53 belongs to the opcode, 0x5d20), neg B 31, abs B 30, B's swizzle 28, ftz 6, Pd 3, Pd2 0.
Case gen_hsetp2(Rng& r, u32 k) {
    Case c;
    c.family = "HSETP2.reg";
    c.halves = true;
    const Guard g = pick_guard(r);
    const u32 ra = rreg(r), rbv = rreg(r);
    const u32 swz_a = k & 3, swz_b = (k >> 2) & 3, code = r.below(16), op = r.below(3);
    const bool h_and = (k >> 4) & 1;
    u32 pd = r.chance(10) ? 7 : r.below(7), pd2 = r.chance(30) ? 7 : r.below(7);
    if (pd2 == pd) pd2 = 7;
    const u32 pred = r.chance(50) ? 7 : r.below(7);
    const bool pnot = r.chance(30), na = r.chance(25), aa = r.chance(25), nb = r.chance(25), ab = r.chance(25);
    enc::W w(0x5d20);
    w.guard(g.pred, g.neg).ra(ra).rb(rbv).f(0, 3, pd2).f(3, 3, pd).f(28, 2, swz_b).b(30, ab).b(31, nb).f(35, 4, code).pc(pred, pnot).b(43, na).b(44, aa).f(45, 2, op).f(47, 2, swz_a).b(49, h_and);
    c.words = {w.v};
    c.model = [=](St& s) {
        if (!g.holds(s)) return;
        double a[2], bb[2];
        half_source(gets(s, ra), swz_a, a);
        half_source(gets(s, rbv), swz_b, bb);
        bool res[2];
        for (int lane = 0; lane < 2; ++lane)
            res[lane] = fcmp_code(code, static_cast<float>(half_mod(a[lane], na, aa, false)), static_cast<float>(half_mod(bb[lane], nb, ab, false)));
        const bool pcv = pget(s, pred, pnot);
        // Assumed: with H_AND both predicates come from the AND of the two lanes (Pd2 from its negation); without it Pd comes from lane 0 and Pd2 from lane 1.
        if (h_and) {
            const bool both = res[0] && res[1];
            pput(s, pd, bop(op, both, pcv));
            pput(s, pd2, bop(op, !both, pcv));
        } else {
            pput(s, pd, bop(op, res[0], pcv));
            pput(s, pd2, bop(op, res[1], pcv));
        }
    };
    return c;
}

// ---- the table of cases ---------------------------------------------------------------------------------------------------------------------------------------------

std::vector<Family> make_families() {
    std::vector<Family> fams;
    const Form three[3] = {Form::Reg, Form::Cbuf, Form::Imm20};
    auto each_form = [&](const char* name, u32 modules, std::function<Case(Rng&, u32, Form)> make) {
        for (Form f : three) fams.push_back({std::format("{}.{}", name, f == Form::Cbuf && (std::string_view(name) == "ICMP" || std::string_view(name) == "FCMP") ? "cr" : form_name(f)), modules, [make, f](Rng& r, u32 k) { return make(r, k, f); }});
    };
    auto add = [&](std::string name, u32 modules, std::function<Case(Rng&, u32)> make) { fams.push_back({std::move(name), modules, std::move(make)}); };

    each_form("FADD", 16, gen_fadd);
    add("FADD.imm32", 16, [](Rng& r, u32 k) { return gen_fadd(r, k, Form::Imm32); });
    each_form("FMUL", 14, gen_fmul);
    add("FMUL.imm32", 4, [](Rng& r, u32 k) { return gen_fmul(r, k, Form::Imm32); });
    for (u32 which = 0; which < 5; ++which) add(std::format("FFMA.{}", std::array<const char*, 5>{"reg", "rc", "cr", "imm", "imm32"}[which]), 8, [which](Rng& r, u32 k) { return gen_ffma(r, k, which); });
    each_form("FMNMX", 16, gen_fmnmx);
    each_form("FSET", 16, gen_fset);
    each_form("FSETP", 16, gen_fsetp);
    each_form("FCMP", 16, gen_fcmp);
    add("MUFU", 16, [](Rng& r, u32 k) { return gen_mufu(r, k, false); });
    add("RRO.imm", 9, [](Rng& r, u32 k) { return gen_mufu(r, k, true); });
    each_form("F2I", 16, gen_f2i);
    each_form("I2F", 12, gen_i2f);
    each_form("I2I", 12, gen_i2i);
    each_form("F2F", 8, gen_f2f);
    each_form("IADD", 20, gen_iadd);
    add("IADD.imm32", 20, [](Rng& r, u32 k) { return gen_iadd(r, k, Form::Imm32); });
    for (Form f : {Form::Reg, Form::Imm20}) add(std::format("IADD3.{}", form_name(f)), 8, [f](Rng& r, u32 k) { return gen_iadd3(r, k, f); });  // the translator builds no constant form
    each_form("ISCADD", 8, gen_iscadd);
    each_form("IMNMX", 4, gen_imnmx);
    each_form("ISETP", 16, gen_isetp);
    each_form("ISET", 16, gen_iset);
    each_form("ICMP", 16, gen_icmp);
    each_form("SEL", 6, gen_sel);
    each_form("LEA.LO", 6, gen_lea);
    each_form("LOP", 64, gen_lop);
    add("LOP32I.imm32", 16, gen_lop32i);
    add("LOP3.reg", 12, gen_lop3);
    each_form("SHL", 4, gen_shl);
    each_form("SHR", 8, gen_shr);
    each_form("BFE", 4, gen_bfe);
    add("POPC.reg", 2, [](Rng& r, u32 k) { return gen_popc_flo(r, k, false); });
    add("FLO.reg", 8, [](Rng& r, u32 k) { return gen_popc_flo(r, k, true); });
    for (bool left : {true, false})
        for (Form f : {Form::Reg, Form::Imm20}) add(std::format("SHF.{}.{}", left ? "L" : "R", form_name(f)), 4, [left, f](Rng& r, u32 k) { return gen_shf(r, k, left, f); });
    for (u32 which = 0; which < 3; ++which) add(std::format("XMAD.{}", std::array<const char*, 3>{"reg", "imm", "cr"}[which]), 16, [which](Rng& r, u32 k) { return gen_xmad(r, k, which); });
    add("XMAD.multiply32", 8, gen_mul32);
    add("R2P.imm", 6, gen_r2p);
    add("PSETP.none", 8, [](Rng& r, u32 k) { return gen_psetp(r, k, false); });
    add("PSET.none", 4, [](Rng& r, u32 k) { return gen_psetp(r, k, true); });
    add("CSETP.none", 6, gen_csetp);
    add("HADD2.reg", 48, [](Rng& r, u32 k) { return gen_hadd2(r, k, false); });
    add("HADD2.imm", 16, [](Rng& r, u32 k) { return gen_hadd2(r, k, true); });
    add("HSETP2.reg", 32, gen_hsetp2);
    return fams;
}

// ---- running the cases --------------------------------------------------------------------------------------------------------------------------------------------

u32 inst_offset(u32 k) { return 32 * (k / 3) + 8 * (k % 3 + 1); }
constexpr u64 kExitWord = 0xE30000000007000Full;  // L1925: EXIT, always (the condition code field 15)

struct Tally {
    u64 modules = 0, cases = 0, mismatches = 0, declined = 0, refused = 0;
    std::string example, declined_why;
};

u32 fill_value(Rng& r, const Case& c) { return c.halves ? special_half_pair(r, c.denormals) : (c.floats ? special_float(r, c.denormals, c.big) : special_int(r)); }

// Runs one module: its program over 256 random inputs on the GPU, against the model. Returns the failures it counts.
u64 run_case(CheckGpu& gpu, Rng& rng, const Case& c, Tally& t) {
    ++t.modules;
    ShaderStage stage;
    stage.kind = ShaderKind::Compute;
    for (u32 k = 0; k < c.words.size(); ++k) stage.code.insts.push_back(mx_decode(c.words[k], inst_offset(k)));
    stage.code.insts.push_back(mx_decode(kExitWord, inst_offset(static_cast<u32>(c.words.size()))));
    TranslateOptions topt;
    topt.alu_test = true;
    topt.test_register_count = kRegs;
    const TranslateResult tr = translate_shader(stage, topt);
    if (!tr.ok) {
        ++t.declined;
        if (t.declined_why.empty()) t.declined_why = std::format("word 0x{:016x}: {}", c.words[0], tr.iface.unsupported.empty() ? tr.error : tr.iface.unsupported[0].what);
        return 1;
    }
    std::vector<St> states(kCases);
    for (u32 i = 0; i < kCases; ++i) {
        St& s = states[i];
        for (u32 k = 0; k < kRegs; ++k) s.r[k] = fill_value(rng, c);
        if (!c.floats && !c.halves && rng.chance(15)) s.r[rng.below(kRegs)] = special_float(rng, false, false);
        for (u32 k = 0; k < 7; ++k) s.p[k] = rng.below(2) != 0;
        for (u32 k = 0; k < 4; ++k) s.cc[k] = rng.below(2) != 0;
        if (i == 0)
            for (u32 k = 0; k < kBankWords; ++k) s.cb[k] = fill_value(rng, c);
        else
            std::memcpy(s.cb, states[0].cb, sizeof s.cb);
        if (c.inputs) c.inputs(rng, s);
    }
    if (c.inputs)  // a case that sets the bank itself does it from the first state's draw
        for (u32 i = 1; i < kCases; ++i) std::memcpy(states[i].cb, states[0].cb, sizeof states[0].cb);
    u32* mapped = gpu.test_words();
    std::memcpy(gpu.bank_words(kBank), states[0].cb, sizeof states[0].cb);
    for (u32 i = 0; i < kCases; ++i) {
        u32* at = mapped + u64{i} * kStride;
        for (u32 k = 0; k < kRegs; ++k) at[k] = states[i].r[k];
        for (u32 k = 0; k < 7; ++k) at[kRegs + k] = states[i].p[k];
        for (u32 k = 0; k < 4; ++k) at[kRegs + 7 + k] = states[i].cc[k];
    }
    std::string error;
    if (!gpu.run(tr.spirv, kCases / 32, error)) {
        ++t.refused;
        if (t.declined_why.empty()) t.declined_why = error;
        return 1;
    }
    u64 bad = 0;
    for (u32 i = 0; i < kCases; ++i) {
        St want = states[i];
        c.model(want);
        const u32* at = mapped + u64{i} * kStride;
        ++t.cases;
        std::string why;
        for (u32 k = 0; k < kRegs && why.empty(); ++k) {
            const bool ok = ((c.ignore >> k) & 1) || (k == c.dst ? result_ok(at[k], want.r[k], c) : at[k] == want.r[k]);
            if (!ok) why = std::format("R{}: gpu 0x{:08x}, expected 0x{:08x}", k, at[k], want.r[k]);
        }
        for (u32 k = 0; k < 7 && why.empty(); ++k)
            if ((at[kRegs + k] != 0) != want.p[k]) why = std::format("P{}: gpu {}, expected {}", k, at[kRegs + k] != 0, want.p[k]);
        for (u32 k = 0; k < 4 && why.empty(); ++k)
            if (((c.flag_mask >> k) & 1) && (at[kRegs + 7 + k] != 0) != want.cc[k]) why = std::format("flag {}: gpu {}, expected {}", "ZSCO"[k], at[kRegs + 7 + k] != 0, want.cc[k]);
        if (why.empty()) continue;
        ++t.mismatches;
        ++bad;
        if (t.example.empty()) {
            std::string inputs;
            for (u32 k = 0; k < kRegs; ++k) inputs += std::format(" {:08x}", states[i].r[k]);
            t.example = std::format("word 0x{:016x}{}: {}; inputs R0-R7{}; P {}{}{}{}{}{}{} flags {}{}{}{}", c.words[0], c.words.size() > 1 ? std::format(" (+{} more)", c.words.size() - 1) : "", why, inputs, states[i].p[0], states[i].p[1],
                                    states[i].p[2], states[i].p[3], states[i].p[4], states[i].p[5], states[i].p[6], states[i].cc[0], states[i].cc[1], states[i].cc[2], states[i].cc[3]);
        }
    }
    return bad;
}

// ---- the opcode patterns of the decoder against envytools' rows ---------------------------------------------------------------------------------------------------

struct OpcodeRow {
    u32 value, mask;  // bits 63..48 of the row's value and mask in gm107.c's root table
    MxOp op;
    MxForm form;
    int line;         // the row's line in gm107.c
};

// Every form the game uses (knowledge/shader_instructions.tsv). A word with the row's value and its free bits clear, every other bit random, has to decode to the form.
const OpcodeRow kRows[] = {
    {0xefd8, 0xfff8, MxOp::ALD, MxForm::None, 1885},      {0xeff0, 0xfff8, MxOp::AST, MxForm::None, 1883},       {0xec00, 0xff00, MxOp::ATOMS, MxForm::None, 1904},   {0xf0a8, 0xfff8, MxOp::BAR, MxForm::None, 1882},
    {0x3800, 0xfef8, MxOp::BFE, MxForm::Imm, 2137},       {0xe240, 0xfff0, MxOp::BRA, MxForm::None, 1944},       {0xe340, 0xfff0, MxOp::BRK, MxForm::None, 1921},     {0xe250, 0xfff0, MxOp::BRX, MxForm::None, 1943},
    {0x50a0, 0xfff8, MxOp::CSETP, MxForm::None, 2058},    {0xf0f0, 0xfff8, MxOp::DEPBAR, MxForm::None, 1878},    {0xe300, 0xfff0, MxOp::EXIT, MxForm::None, 1925},    {0x4ca8, 0xfff8, MxOp::F2F, MxForm::Cbuf, 2071},
    {0x5ca8, 0xfff8, MxOp::F2F, MxForm::Reg, 1997},       {0x4cb0, 0xfff8, MxOp::F2I, MxForm::Cbuf, 2070},       {0x5cb0, 0xfff8, MxOp::F2I, MxForm::Reg, 1996},      {0x4c58, 0xfff8, MxOp::FADD, MxForm::Cbuf, 2080},
    {0x3858, 0xfef8, MxOp::FADD, MxForm::Imm, 2126},      {0x5c58, 0xfff8, MxOp::FADD, MxForm::Reg, 2006},       {0x0800, 0xfc00, MxOp::FADD32I, MxForm::Imm32, 2167}, {0x4ba0, 0xfff0, MxOp::FCMP, MxForm::CbufReg, 2096},
    {0x5ba0, 0xfff0, MxOp::FCMP, MxForm::Reg, 2025},      {0x4980, 0xff80, MxOp::FFMA, MxForm::CbufReg, 2104},   {0x3280, 0xfe80, MxOp::FFMA, MxForm::Imm, 2152},     {0x5180, 0xff80, MxOp::FFMA, MxForm::RegCbuf, 2049},
    {0x5980, 0xff80, MxOp::FFMA, MxForm::Reg, 2034},      {0x5c30, 0xfff8, MxOp::FLO, MxForm::Reg, 2011},        {0x4c60, 0xfff8, MxOp::FMNMX, MxForm::Cbuf, 2079},   {0x3860, 0xfef8, MxOp::FMNMX, MxForm::Imm, 2125},
    {0x5c60, 0xfff8, MxOp::FMNMX, MxForm::Reg, 2005},     {0x4c68, 0xfff8, MxOp::FMUL, MxForm::Cbuf, 2078},      {0x3868, 0xfef8, MxOp::FMUL, MxForm::Imm, 2124},     {0x5c68, 0xfff8, MxOp::FMUL, MxForm::Reg, 2004},
    {0x1e00, 0xff00, MxOp::FMUL32I, MxForm::Imm32, 2160}, {0x4800, 0xff00, MxOp::FSET, MxForm::Cbuf, 2106},     {0x3000, 0xfe00, MxOp::FSET, MxForm::Imm, 2154},     {0x5800, 0xff00, MxOp::FSET, MxForm::Reg, 2036},
    {0x4bb0, 0xfff0, MxOp::FSETP, MxForm::Cbuf, 2095},    {0x36b0, 0xfef0, MxOp::FSETP, MxForm::Imm, 2142},      {0x5bb0, 0xfff0, MxOp::FSETP, MxForm::Reg, 2024},    {0x50f8, 0xfff8, MxOp::FSWZADD, MxForm::None, 2051},
    {0x7a00, 0xfe80, MxOp::HADD2, MxForm::Imm, 1977},     {0x5d20, 0xfff8, MxOp::HSETP2, MxForm::Reg, 1985},     {0x4cb8, 0xfff8, MxOp::I2F, MxForm::Cbuf, 2069},     {0x5cb8, 0xfff8, MxOp::I2F, MxForm::Reg, 1995},
    {0x5ce0, 0xfff8, MxOp::I2I, MxForm::Reg, 1993},       {0x4c10, 0xfff8, MxOp::IADD, MxForm::Cbuf, 2089},      {0x5c10, 0xfff8, MxOp::IADD, MxForm::Reg, 2015},     {0x38c0, 0xfef0, MxOp::IADD3, MxForm::Imm, 2114},
    {0x5cc0, 0xfff0, MxOp::IADD3, MxForm::Reg, 1994},     {0x1c00, 0xfe80, MxOp::IADD32I, MxForm::Imm32, 2162},  {0x4b40, 0xfff0, MxOp::ICMP, MxForm::CbufReg, 2101}, {0x3640, 0xfef0, MxOp::ICMP, MxForm::Imm, 2148},
    {0x4c20, 0xfff8, MxOp::IMNMX, MxForm::Cbuf, 2087},    {0x3820, 0xfef8, MxOp::IMNMX, MxForm::Imm, 2133},      {0x5c20, 0xfff8, MxOp::IMNMX, MxForm::Reg, 2013},    {0xe000, 0xff00, MxOp::IPA, MxForm::None, 1953},
    {0xefd0, 0xfff8, MxOp::ISBERD, MxForm::None, 1886},   {0x4c18, 0xfff8, MxOp::ISCADD, MxForm::Cbuf, 2088},    {0x3818, 0xfef8, MxOp::ISCADD, MxForm::Imm, 2134},   {0x5c18, 0xfff8, MxOp::ISCADD, MxForm::Reg, 2014},
    {0x4b50, 0xfff0, MxOp::ISET, MxForm::Cbuf, 2100},     {0x3650, 0xfef0, MxOp::ISET, MxForm::Imm, 2147},       {0x5b50, 0xfff0, MxOp::ISET, MxForm::Reg, 2029},     {0x4b60, 0xfff0, MxOp::ISETP, MxForm::Cbuf, 2099},
    {0x3660, 0xfef0, MxOp::ISETP, MxForm::Imm, 2146},     {0x5b60, 0xfff0, MxOp::ISETP, MxForm::Reg, 2028},      {0xe330, 0xfff0, MxOp::KIL, MxForm::None, 1922},     {0xef90, 0xfff8, MxOp::LDC, MxForm::None, 1889},
    {0xeed0, 0xfff8, MxOp::LDG, MxForm::None, 1899},      {0xef40, 0xfff8, MxOp::LDL, MxForm::None, 1895},       {0xef48, 0xfff8, MxOp::LDS, MxForm::None, 1894},     {0x36d0, 0xfef8, MxOp::LEA_LO, MxForm::Imm, 2140},
    {0x5bd0, 0xfff8, MxOp::LEA_LO, MxForm::Reg, 2022},    {0x4c40, 0xfff8, MxOp::LOP, MxForm::Cbuf, 2083},       {0x3840, 0xfef8, MxOp::LOP, MxForm::Imm, 2129},      {0x5c40, 0xfff8, MxOp::LOP, MxForm::Reg, 2009},
    {0x5be0, 0xfff8, MxOp::LOP3, MxForm::Reg, 2020},      {0x0400, 0xfc00, MxOp::LOP32I, MxForm::Imm32, 2168},   {0x4c98, 0xfff8, MxOp::MOV, MxForm::Cbuf, 2073},     {0x5c98, 0xfff8, MxOp::MOV, MxForm::Reg, 1999},
    {0x0100, 0xfff0, MxOp::MOV32I, MxForm::Imm32, 2170},  {0x5080, 0xfff8, MxOp::MUFU, MxForm::None, 2062},      {0x50b0, 0xfff8, MxOp::NOP, MxForm::None, 2057},     {0xe2a0, 0xfff0, MxOp::PBK, MxForm::None, 1933},
    {0x5c08, 0xfff8, MxOp::POPC, MxForm::Reg, 2016},      {0x5088, 0xfff8, MxOp::PSET, MxForm::None, 2061},      {0x5090, 0xfff8, MxOp::PSETP, MxForm::None, 2060},   {0x38f0, 0xfef8, MxOp::R2P, MxForm::Imm, 2111},
    {0x4c90, 0xfff8, MxOp::RRO, MxForm::Cbuf, 2074},      {0x5c90, 0xfff8, MxOp::RRO, MxForm::Reg, 2000},        {0xf0c8, 0xfff8, MxOp::S2R, MxForm::None, 1879},     {0x4ca0, 0xfff8, MxOp::SEL, MxForm::Cbuf, 2072},
    {0x38a0, 0xfef8, MxOp::SEL, MxForm::Imm, 2118},       {0x5ca0, 0xfff8, MxOp::SEL, MxForm::Reg, 1998},        {0xef10, 0xfff8, MxOp::SHFL, MxForm::None, 1896},    {0x36f8, 0xfef8, MxOp::SHF_L, MxForm::Imm, 2138},
    {0x3848, 0xfef8, MxOp::SHL, MxForm::Imm, 2128},       {0x5c48, 0xfff8, MxOp::SHL, MxForm::Reg, 2008},        {0x3828, 0xfef8, MxOp::SHR, MxForm::Imm, 2132},      {0x5c28, 0xfff8, MxOp::SHR, MxForm::Reg, 2012},
    {0xe290, 0xfff0, MxOp::SSY, MxForm::None, 1935},      {0xeed8, 0xfff8, MxOp::STG, MxForm::None, 1898},       {0xef50, 0xfff8, MxOp::STL, MxForm::None, 1893},     {0xef58, 0xfff8, MxOp::STS, MxForm::None, 1892},
    {0xeb20, 0xffe0, MxOp::SUST, MxForm::None, 1909},     {0xf0f8, 0xfff8, MxOp::SYNC, MxForm::None, 1877},      {0xdeb8, 0xfff8, MxOp::TEX, MxForm::Bindless, 1962}, {0xc038, 0xfc38, MxOp::TEX, MxForm::None, 1970},
    {0xd000, 0xf600, MxOp::TEXS, MxForm::None, 1968},     {0xdd38, 0xff38, MxOp::TLD, MxForm::Bindless, 1965},   {0xdc38, 0xff38, MxOp::TLD, MxForm::None, 1966},     {0xc838, 0xfc38, MxOp::TLD4, MxForm::None, 1969},
    {0xdf00, 0xff40, MxOp::TLD4S, MxForm::None, 1960},    {0xd200, 0xf600, MxOp::TLDS, MxForm::None, 1967},      {0xdf58, 0xfff8, MxOp::TMML, MxForm::None, 1956},    {0xdf50, 0xfff8, MxOp::TXQ, MxForm::Bindless, 1957},
    {0xdf48, 0xfff8, MxOp::TXQ, MxForm::None, 1958},      {0x5f00, 0xff00, MxOp::VMAD, MxForm::None, 1984},      {0x3a00, 0xfe00, MxOp::VMNMX, MxForm::None, 2109},   {0x50d8, 0xfff8, MxOp::VOTE, MxForm::None, 2054},
    {0x50f0, 0xfff8, MxOp::VSETP, MxForm::None, 2052},    {0x4e00, 0xfe00, MxOp::XMAD, MxForm::CbufReg, 2064},   {0x3600, 0xfec0, MxOp::XMAD, MxForm::Imm, 2149},     {0x5b00, 0xffc0, MxOp::XMAD, MxForm::Reg, 2031},
};

u64 check_opcodes(Rng& rng, JsonWriter& result) {
    u64 checked = 0, bad = 0;
    std::vector<std::string> examples;
    for (const OpcodeRow& row : kRows) {
        for (int trial = 0; trial < 4; ++trial) {
            ++checked;
            // the opcode bits are the row's value (free bits clear); everything below bit 48 is operand fields: random
            const u64 word = (u64{row.value} << 48) | (rng.next() & ((u64{1} << 48) - 1));
            const MxInst i = mx_decode(word, 8);
            if (i.known() && i.op == row.op && i.form == row.form) continue;
            ++bad;
            if (examples.size() < 12) examples.push_back(std::format("gm107.c L{}: opcode 0x{:04x} should be {}.{}, the decoder says {}.{}", row.line, row.value, mx_name(row.op), mx_form_name(row.form), i.known() ? mx_name(i.op) : "(unknown)", i.known() ? mx_form_name(i.form) : ""));
        }
    }
    result.key("opcodes").begin_object().field("rows", sizeof kRows / sizeof kRows[0]).field("decodes", checked).field("disagreements", bad);
    result.key("examples").begin_array();
    for (const std::string& e : examples) result.value(e);
    result.end_array().end_object();
    return bad;
}

// ---- words the translator must decline -----------------------------------------------------------------------------------------------------------------------------

struct Decline {
    const char* what;
    u64 word;
    bool must_decline;  // false: the translator has to accept it
};

u64 check_declines(JsonWriter& result) {
    using enc::W;
    const u32 pt = 7;
    auto bar = [&](u32 id, u32 count, bool reg_id, bool reg_count) { return W(0xf0a8).guard(pt, false).ra(id).f(20, 12, count).f(39, 3, 7).b(43, !reg_count).b(44, !reg_id).v; };
    std::vector<Decline> list = {
        // BAR (L1882): the barrier id at 8 (a register or, with 44 set, an immediate), the thread count at 20 (register or, with 43 set, immediate), the mode at 32 and 39 (sync: 39 set)
        {"BAR.SYNC 0 with all threads (the form the game has)", bar(0, 0, false, false), false},
        {"BAR.SYNC 1: a barrier other than 0 is a different barrier", bar(1, 0, false, false), true},
        {"BAR.SYNC 0 with a thread count of 64", bar(0, 64, false, false), true},
        {"BAR.SYNC with the barrier id in a register", bar(0, 0, true, false), true},
        {"BAR.SYNC with the thread count in a register", bar(0, 0, false, true), true},
        {"BAR.SYNC under the predicate P0", W(0xf0a8).guard(pt, false).f(39, 3, 0).b(43, true).b(44, true).v, true},
        {"BAR.ARV (arrive, bit 32 with the sync bit)", W(0xf0a8).guard(pt, false).f(39, 3, 7).b(32, true).b(43, true).b(44, true).v, true},
        // SHF (L1990): the type at 37 (2 u64, 3 s64) and X at 49 are not built
        {"SHF.R.U64 (type bit 38)", W(0x5cf8).guard(pt, false).rd(0).ra(1).rb(2).rc(3).b(38, true).v, true},
        {"SHF.R.S64 (type bits 37 and 38)", W(0x5cf8).guard(pt, false).rd(0).ra(1).rb(2).rc(3).f(37, 2, 3).v, true},
        {"SHF.L.W with the X bit (49)", W(0x5bf8).guard(pt, false).rd(0).ra(1).rb(2).rc(3).b(49, true).v, true},
        {"SHF.R.U64 with an immediate (L2110: the type is above the 6-bit amount)", W(0x38f8).guard(pt, false).rd(0).ra(1).f(20, 6, 4).rc(3).f(37, 2, 2).v, true},
        {"SHF.L.S64 with an immediate", W(0x36f8).guard(pt, false).rd(0).ra(1).f(20, 6, 4).rc(3).f(37, 2, 3).v, true},
        {"SHF.R with the flags (bit 47)", W(0x5cf8).guard(pt, false).rd(0).ra(1).rb(2).rc(3).b(47, true).v, true},
        {"SHF.L with an immediate and the flags", W(0x36f8).guard(pt, false).rd(0).ra(1).f(20, 6, 4).rc(3).b(47, true).v, true},
        {"SHF.L with HI (bit 48): illegal on a left shift (Mesa NAK sm50.rs)", W(0x5bf8).guard(pt, false).rd(0).ra(1).rb(2).rc(3).b(48, true).v, true},
        // IADD (L2015) and ISCADD (L2014): .PO (both negations) with the extend, the saturation or the flags, and the extend with the saturation: no public description says what they do
        {"IADD.PO.X", W(0x5c10).guard(pt, false).rd(0).ra(1).rb(2).f(48, 2, 3).b(43, true).v, true},
        {"IADD.PO.SAT", W(0x5c10).guard(pt, false).rd(0).ra(1).rb(2).f(48, 2, 3).b(50, true).v, true},
        {"IADD.PO.CC", W(0x5c10).guard(pt, false).rd(0).ra(1).rb(2).f(48, 2, 3).b(47, true).v, true},
        {"IADD.X.SAT", W(0x5c10).guard(pt, false).rd(0).ra(1).rb(2).b(43, true).b(50, true).v, true},
        {"ISCADD.PO.CC", W(0x5c18).guard(pt, false).rd(0).ra(1).rb(2).f(48, 2, 3).b(47, true).v, true},
        // LOP (L2009) and IADD3 (L1994): X, and the shift and half selects of IADD3
        {"LOP.X (bit 43)", W(0x5c40).guard(pt, false).rd(0).ra(1).rb(2).b(43, true).f(48, 3, 7).v, true},
        {"IADD3.RS (shift right, bit 37)", W(0x5cc0).guard(pt, false).rd(0).ra(1).rb(2).rc(3).b(37, true).v, true},
        {"IADD3 with the carry out (bit 47)", W(0x5cc0).guard(pt, false).rd(0).ra(1).rb(2).rc(3).b(47, true).v, true},
        // the conversions: 64-bit sides (L1996: destination 8 = 3)
        {"F2I with a 64-bit destination", W(0x5cb0).guard(pt, false).rd(0).f(8, 2, 3).f(10, 2, 2).rb(2).v, true},
        {"I2F to f64 (destination format 3)", W(0x5cb8).guard(pt, false).rd(0).f(8, 2, 3).f(10, 2, 2).rb(2).v, true},
        // XMAD (L2031): CSFU (mode 3) is not built
        {"XMAD.CSFU", W(0x5b00).guard(pt, false).rd(0).ra(1).rb(2).rc(3).f(50, 3, 3).v, true},
        // HSETP2 (L1985): the flush bit (6) is not built
        {"HSETP2 with FTZ (bit 6)", W(0x5d20).guard(pt, false).ra(1).rb(2).f(0, 3, 7).f(3, 3, 0).f(39, 3, 7).b(6, true).v, true},
        // FMUL's post factor 7 (tab5c68_1: the codes 1 to 6 only)
        {"FMUL with the post factor 7", W(0x5c68).guard(pt, false).rd(0).ra(1).rb(2).f(41, 3, 7).v, true},
        // SUST (L1909): the dimension at 33 (tab eb40_1, L759: 0 t1d, 1 b1d (a buffer), 2 a1d, 3 t2d, 4 a2d, 5 t3d)
        {"SUST.P.B1D (a buffer image, dimension 1)", W(0xeb20).guard(pt, false).rd(4).ra(8).f(20, 4, 0xF).f(33, 3, 1).rc(1).v, true},
        {"SUST.P.T2D with the handle in a register (the form the game has)", W(0xeb20).guard(pt, false).rd(4).ra(8).f(20, 4, 0xF).f(33, 3, 3).rc(1).v, false},
        // the float ops: a flag result of a float instruction (cc, bit 47) is not built
        {"FADD.CC", W(0x5c58).guard(pt, false).rd(0).ra(1).rb(2).b(47, true).v, true},
    };
    u64 bad = 0;
    result.key("declines").begin_array();
    for (const Decline& d : list) {
        ShaderStage stage;
        stage.kind = ShaderKind::Compute;
        stage.code.insts.push_back(mx_decode(d.word, 8));
        stage.code.insts.push_back(mx_decode(kExitWord, 16));
        TranslateOptions topt;
        topt.alu_test = true;
        topt.test_register_count = 16;
        const TranslateResult tr = translate_shader(stage, topt);
        const bool ok = tr.ok ? !d.must_decline : d.must_decline;
        if (!ok) ++bad;
        result.begin_object().field("case", d.what).field("word", std::format("0x{:016x}", d.word)).field("translated", tr.ok).field("expected", d.must_decline ? "declined" : "translated").field("ok", ok);
        if (!tr.ok && !tr.iface.unsupported.empty()) result.field("declined_because", tr.iface.unsupported[0].what);
        result.end_object();
    }
    result.end_array();
    return bad;
}

// ---- pixel stages: the sample modes of IPA and the registers of the outputs -------------------------------------------------------------------------------------------

// Which registers a pixel stage's outputs come from, as text ("RT1.r=R4 depth=R5"). The stage is MOV32I Rn, kMark + n for every register and an EXIT, so the module is one run of stores
// (the alpha test comes after them) and a linear walk that carries each constant through the stores, loads and bitcasts names the register behind every output word.
std::string pixel_output_registers(u32 omap, bool sample_mask, bool depth) {
    constexpr u32 kMark = 0x1000, kRegisters = 36;
    ShaderStage stage;
    stage.kind = ShaderKind::Pixel;
    stage.has_sph = true;
    stage.sph.type = 2;
    stage.sph.ps_omap_targets = omap;
    stage.sph.ps_sample_mask = sample_mask;
    stage.sph.ps_depth = depth;
    for (u32 n = 0; n < kRegisters; ++n) stage.code.insts.push_back(mx_decode(enc::W(0x0100).guard(7, false).rd(n).f(12, 4, 0xF).imm32(kMark + n).v, inst_offset(n)));  // L2170
    stage.code.insts.push_back(mx_decode(kExitWord, inst_offset(kRegisters)));
    const TranslateResult tr = translate_shader(stage);
    if (!tr.ok) return "declined: " + (tr.iface.unsupported.empty() ? tr.error : tr.iface.unsupported[0].what);
    std::map<u32, u32> value, held, location, builtin;               // the known constant of an id and of a variable; the decorations of a variable
    std::map<u32, std::pair<u32, u32>> element;                      // an access chain: its variable and its last index
    std::map<std::pair<u32, u32>, u32> out;                          // (target, component), then (8, 0) the sample mask and (9, 0) depth -> the register
    const std::vector<u32>& w = tr.spirv;
    for (size_t at = 5; at < w.size() && (w[at] >> 16) != 0; at += w[at] >> 16) {
        const u32* a = &w[at + 1];
        switch (static_cast<spv::Op>(w[at] & 0xFFFF)) {
            case spv::Op::OpDecorate:
                if (a[1] == static_cast<u32>(spv::Decoration::Location)) location[a[0]] = a[2];
                if (a[1] == static_cast<u32>(spv::Decoration::BuiltIn)) builtin[a[0]] = a[2];
                break;
            case spv::Op::OpConstant: value[a[1]] = a[2]; break;
            case spv::Op::OpAccessChain: element[a[1]] = {a[2], value.contains(w[at + (w[at] >> 16) - 1]) ? value[w[at + (w[at] >> 16) - 1]] : ~0u}; break;
            case spv::Op::OpBitcast:
                if (value.contains(a[2])) value[a[1]] = value[a[2]];
                break;
            case spv::Op::OpLoad:
                if (held.contains(a[2])) value[a[1]] = held[a[2]];
                break;
            case spv::Op::OpStore: {
                if (!value.contains(a[1])) break;
                const u32 v = value[a[1]], reg = v - kMark;
                held[a[0]] = v;
                const auto [variable, index] = element.contains(a[0]) ? element[a[0]] : std::pair<u32, u32>{a[0], 0};
                if (location.contains(variable)) out[{location[variable], index}] = reg;
                else if (builtin.contains(variable)) out[{builtin[variable] == static_cast<u32>(spv::BuiltIn::SampleMask) ? 8u : 9u, 0}] = reg;
                break;
            }
            default: break;
        }
    }
    std::string text;
    for (const auto& [where, reg] : out)
        text += std::format("{}{}=R{}", text.empty() ? "" : " ", where.first == 8 ? "mask" : where.first == 9 ? "depth" : std::format("RT{}.{}", where.first, "rgba"[where.second & 3]), reg);
    return text;
}

u64 check_pixel(JsonWriter& result) {
    u64 bad = 0;
    result.key("pixel").begin_array();
    // The output map (SPH words 18 and 19) and the registers it means: four for each target the map names, whether or not it enables all four components, then the sample mask and depth.
    // From Mesa NAK (from_nir.rs: "even though the mask is per-component, the actual output space is per-output vec4s", "these always come together for some reason"), and yuzu's and
    // Ryujinx's EXIT. The game has only whole targets (the first, third and fifth rows).
    struct Outputs {
        u32 omap;
        bool sample_mask, depth;
        const char* registers;
    };
    static const Outputs outputs[] = {{0xF, false, false, "RT0.r=R0 RT0.g=R1 RT0.b=R2 RT0.a=R3"},
                                      {0x17, false, false, "RT0.r=R0 RT0.g=R1 RT0.b=R2 RT1.r=R4"},
                                      {0xF0F, false, true, "RT0.r=R0 RT0.g=R1 RT0.b=R2 RT0.a=R3 RT2.r=R4 RT2.g=R5 RT2.b=R6 RT2.a=R7 depth=R9"},
                                      {0x81, true, true, "RT0.r=R0 RT1.a=R7 mask=R8 depth=R9"},
                                      {0, false, true, "depth=R1"}};
    for (const Outputs& o : outputs) {
        const std::string got = pixel_output_registers(o.omap, o.sample_mask, o.depth);
        const bool ok = got == o.registers;
        bad += !ok;
        result.begin_object().field("case", std::format("outputs of the map 0x{:x}{}{}", o.omap, o.sample_mask ? ", sample mask" : "", o.depth ? ", depth" : "")).field("got", got).field("expected", o.registers).field("ok", ok).end_object();
    }
    // IPA (L1953): the sample mode at 52 (tabe000_1, L867: 0 none, 1 centroid, 2 offset; 3 is not in the table). The offset register is not read, so 2 has to be declined.
    for (u32 mode = 0; mode < 4; ++mode) {
        ShaderStage stage;
        stage.kind = ShaderKind::Pixel;
        stage.has_sph = true;
        stage.sph.type = 2;
        stage.sph.ps_omap_targets = 0xF;
        stage.sph.words[6] = 2;  // the input map: location 0's x is a perspective input
        const u64 word = enc::W(0xe000).guard(7, false).rd(0).ra(255).rb(255).f(28, 10, 0x80).rc(255).f(47, 3, 7).f(52, 2, mode).v;
        stage.code.insts.push_back(mx_decode(word, inst_offset(0)));
        stage.code.insts.push_back(mx_decode(kExitWord, inst_offset(1)));
        const TranslateResult tr = translate_shader(stage);
        const bool expected = mode < 2, ok = tr.ok == expected;
        bad += !ok;
        result.begin_object().field("case", std::format("IPA with the sample mode {}", mode)).field("word", std::format("0x{:016x}", word)).field("translated", tr.ok).field("expected", expected ? "translated" : "declined").field("ok", ok);
        if (!tr.ok) result.field("declined_because", tr.iface.unsupported.empty() ? tr.error : tr.iface.unsupported[0].what);
        result.end_object();
    }
    result.end_array();
    return bad;
}

// ---- the barrier programs ------------------------------------------------------------------------------------------------------------------------------------------

// Translator change m4i.1: a conditional EXIT in a stage with barriers runs the barriers the rest of the workgroup still has ahead before it returns, because Maxwell counts an exited
// invocation as arrived and a Vulkan barrier waits for every invocation. The program, for one scenario (who leaves) and one to three barriers after the exit:
//   every invocation writes its word of shared memory, then those that leave exit under P0; the others, for k = 1 to B: write word k, BAR.SYNC 0, read word k of a partner that stays;
//   after the first barrier they also read the partner's first word (written by everyone before the exit), and store four words to the output: [pre, post 1, post 2, post 3].
// It runs as a real compute stage (8 by 8 invocations by default: two warps), one workgroup per ctaid, so the scenarios can be whole warps (the second or the first), lanes of each
// warp (the odd ones, the lowest eight) or both together. A leaver stores nothing: its output words keep the sentinel the host wrote.
struct Scenario {
    const char* name;
    std::function<bool(u32 idx)> leaves;
    u32 masks[3];  // the partner of the k-th post read is idx ^ masks[k]: always an invocation that stays
};

u64 s2r_word(u32 rd, u32 sr) { return enc::W(0xf0c8).guard(7, false).rd(rd).f(20, 8, sr).v; }                                 // L1879: the special register at 20
u64 iscadd_word(u32 rd, u32 ra, u32 rb, u32 shift) { return enc::W(0x5c18).guard(7, false).rd(rd).ra(ra).rb(rb).f(39, 5, shift).v; }  // L2014: (Ra << shift) + Rb
u64 shl_word(u32 rd, u32 ra, u32 n) { return enc::W(0x3848).guard(7, false).rd(rd).ra(ra).imm20(n).b(39, true).v; }              // L2128: wrap
u64 iadd32i_word(u32 rd, u32 ra, u32 imm) { return enc::W(0x1c00).guard(7, false).rd(rd).ra(ra).imm32(imm).v; }                   // L2162
u64 mov32i_word(u32 rd, u32 imm) { return enc::W(0x0100).guard(7, false).rd(rd).imm32(imm).f(12, 4, 0xF).v; }                     // L2170: the lane mask at 12
u64 mov_word(u32 rd, u32 rb) { return enc::W(0x5c98).guard(7, false).rd(rd).rb(rb).f(39, 4, 0xF).v; }                             // L1999: the lane mask at 39
u64 lop32i_word(u32 rd, u32 ra, u32 op, u32 imm) { return enc::W(0x0400).guard(7, false).rd(rd).ra(ra).imm32(imm).f(53, 2, op).v; }  // L2168
u64 isetp_imm_word(u32 pd, u32 ra, u32 imm, u32 code) { return enc::W(0x3660).guard(7, false).f(0, 3, 7).f(3, 3, pd).ra(ra).imm20(imm).f(39, 3, 7).f(49, 3, code).v; }  // L2146, unsigned
u64 isetp_reg_word(u32 pd, u32 ra, u32 rb, u32 code, u32 op, u32 pc) { return enc::W(0x5b60).guard(7, false).f(0, 3, 7).f(3, 3, pd).ra(ra).rb(rb).f(39, 3, pc).f(45, 2, op).f(49, 3, code).v; }  // L2028
u64 sts_word(u32 data, u32 ra, u32 offset) { return enc::W(0xef58).guard(7, false).rd(data).ra(ra).f(20, 24, offset).f(48, 3, 4).v; }  // L1892: [Ra + offset], b32 (4)
u64 lds_word(u32 rd, u32 ra, u32 offset) { return enc::W(0xef48).guard(7, false).rd(rd).ra(ra).f(20, 24, offset).f(48, 3, 4).v; }    // L1894
u64 bar_sync_word() { return enc::W(0xf0a8).guard(7, false).f(39, 3, 7).b(43, true).b(44, true).v; }                                // L1882: sync (39 set), the predicate PT, immediate id 0 and count 0
u64 exit_word(u32 pred) { return enc::W(0xe300).guard(pred, false).f(0, 5, 0xF).v; }                                                // L1925
u64 ldc64_word(u32 rd, u32 bank, u32 offset) { return enc::W(0xef90).guard(7, false).rd(rd).ra(255).f(20, 16, offset).f(36, 5, bank).f(48, 3, 5).v; }  // L1889: c[bank][offset], b64
u64 stg128_word(u32 addr, u32 data) { return enc::W(0xeed8).guard(7, false).rd(data).ra(addr).b(45, true).f(48, 3, 6).v; }         // L1898: E, b128

constexpr u32 kSentinel = 0xDEADBEEF, kUnused = 0xA5A5A5A5;
constexpr u32 kOutBytesPerInvocation = 16;
constexpr u32 kGroups = 4, kInvocations = 64;

u64 check_barriers(CheckGpu& gpu, const ShaderOptions& options, JsonWriter& result) {
    const Scenario scenarios[] = {
        {"the second warp leaves", [](u32 idx) { return idx >= 32; }, {1, 2, 4}},
        {"the first warp leaves", [](u32 idx) { return idx < 32; }, {1, 2, 4}},
        {"the odd lanes of each warp leave", [](u32 idx) { return (idx & 1) != 0; }, {2, 4, 6}},
        {"the lowest eight lanes of each warp leave", [](u32 idx) { return (idx & 31) < 8; }, {1, 2, 4}},
        {"the second warp and the odd lanes of the first leave", [](u32 idx) { return idx >= 32 || (idx & 1) != 0; }, {2, 4, 6}},
    };
    CheckGpu::Buffer buffer = gpu.make_buffer(u64{1} << 20);
    const u64 out_bytes = u64{kGroups} * kInvocations * kOutBytesPerInvocation;
    u64 base = buffer.address;
    if ((base >> 32) != ((base + out_bytes) >> 32)) base = ((base >> 32) + 1) << 32;  // the program adds offsets to the low word only: stay inside one 4 GiB block
    const u64 start = base - buffer.address;
    u64 failures = 0, cases = 0, modules = 0;
    std::vector<std::string> notes;
    result.key("barriers").begin_array();
    if (start + out_bytes > buffer.size) {
        result.value("skipped: the buffer's address range does not leave room before a 4 GiB boundary");
        result.end_array();
        gpu.destroy(buffer);
        return 1;
    }
    for (const Scenario& scenario : scenarios) {
        for (u32 bars = 1; bars <= 3; ++bars) {
            for (u32 dispatcher = 0; dispatcher < 2; ++dispatcher) {
                const std::string name = std::format("{}, {} barrier{} after the exit, {}", scenario.name, bars, bars == 1 ? "" : "s", dispatcher ? "dispatcher" : "structured");
                if (options.only.starts_with("barrier:") && name.find(options.only.substr(8)) == std::string::npos) continue;
                std::vector<u64> words;
                words.push_back(s2r_word(0, 0x21));                 // R0 = thread id x
                words.push_back(s2r_word(1, 0x22));                 // R1 = thread id y
                words.push_back(s2r_word(2, 0x25));                 // R2 = workgroup id x
                words.push_back(iscadd_word(4, 1, 0, 3));           // R4 = idx = y * 8 + x
                words.push_back(lop32i_word(3, 4, 0, 31));          // R3 = idx & 31: the lane of a warp of 32 (the invocations of a workgroup are numbered x first)
                words.push_back(iscadd_word(5, 2, 4, 6));           // R5 = gidx = ctaid * 64 + idx
                words.push_back(shl_word(6, 4, 2));                 // R6 = idx * 4: the byte address of this invocation's word
                words.push_back(iscadd_word(7, 4, 4, 1));           // R7 = 3 * idx
                words.push_back(iadd32i_word(7, 7, 1));             // R7 = 3 * idx + 1: the word every invocation writes before the exit
                words.push_back(sts_word(7, 6, 0));
                // P0: this invocation leaves
                const u32 lane_odd_mask = 1;
                if (std::string_view(scenario.name) == "the second warp leaves") words.push_back(isetp_imm_word(0, 4, 32, 6));                          // idx >= 32 (GE is 6)
                else if (std::string_view(scenario.name) == "the first warp leaves") words.push_back(isetp_imm_word(0, 4, 32, 1));                      // idx < 32 (LT is 1)
                else if (std::string_view(scenario.name) == "the odd lanes of each warp leave") {
                    words.push_back(lop32i_word(8, 3, 0, lane_odd_mask));                                                                            // R8 = lane & 1
                    words.push_back(isetp_reg_word(0, 8, 255, 5, 0, 7));                                                                             // P0 = R8 != 0
                } else if (std::string_view(scenario.name) == "the lowest eight lanes of each warp leave") words.push_back(isetp_imm_word(0, 3, 8, 1));  // lane < 8
                else {
                    words.push_back(isetp_imm_word(1, 4, 32, 6));                                                                                    // P1 = idx >= 32
                    words.push_back(lop32i_word(8, 3, 0, lane_odd_mask));
                    words.push_back(isetp_reg_word(0, 8, 255, 5, 1, 1));                                                                             // P0 = (R8 != 0) OR P1
                }
                words.push_back(exit_word(0));                                                                                                       // @P0 EXIT
                for (u32 k = 1; k <= 3; ++k) {
                    if (k > bars) {
                        words.push_back(mov32i_word(16 + k, kUnused));
                        continue;
                    }
                    words.push_back(iadd32i_word(9, 7, 1000 * k));        // R9 = 3 * idx + 1 + 1000 k
                    words.push_back(sts_word(9, 6, 256 * k));             // word 64 k + idx
                    words.push_back(bar_sync_word());
                    if (k == 1) {
                        words.push_back(lop32i_word(14, 4, 2, 1));        // R14 = idx ^ 1
                        words.push_back(shl_word(14, 14, 2));
                        words.push_back(lds_word(16, 14, 0));             // R16 = the first word of that invocation (written by everyone before the exit)
                    }
                    words.push_back(lop32i_word(10, 4, 2, scenario.masks[k - 1]));  // R10 = idx ^ mask: a partner that stays
                    words.push_back(shl_word(12, 10, 2));
                    words.push_back(lds_word(16 + k, 12, 256 * k));
                }
                words.push_back(ldc64_word(20, kBank, 0));            // R20:R21 = the output buffer's address (from the host)
                words.push_back(iscadd_word(22, 5, 20, 4));           // R22 = low + gidx * 16
                words.push_back(mov_word(23, 21));                    // R23 = high
                words.push_back(stg128_word(22, 16));                 // [R22:R23] = R16..R19
                ShaderStage stage;
                stage.kind = ShaderKind::Compute;
                stage.group = {8, 8, 1};
                stage.shared_bytes = 4 * 256;  // initial values and one block of results per barrier
                for (u32 k = 0; k < words.size(); ++k) stage.code.insts.push_back(mx_decode(words[k], inst_offset(k)));
                stage.code.insts.push_back(mx_decode(kExitWord, inst_offset(static_cast<u32>(words.size()))));
                TranslateOptions topt;
                topt.force_dispatcher = dispatcher != 0;
                const TranslateResult tr = translate_shader(stage, topt);
                ++modules;
                result.begin_object().field("case", name);
                if (!tr.ok) {
                    ++failures;
                    result.field("ok", false).field("problem", std::format("the translator declined: {}", tr.iface.unsupported.empty() ? tr.error : tr.iface.unsupported[0].what));
                    result.end_object();
                    continue;
                }
                result.field("exit_barrier_sites", tr.iface.exit_barrier_sites).field("exit_barriers_added", tr.iface.exit_barriers_added).field("unbalanced_sites", tr.iface.exit_barrier_sites_unbalanced);
                // the host's side: the sentinel everywhere, the output address in the bank
                u32* out = static_cast<u32*>(buffer.mapped);
                for (u64 w = 0; w < buffer.size / 4; ++w) out[w] = kSentinel;
                vmaFlushAllocation(vk().vma, buffer.allocation, 0, VK_WHOLE_SIZE);
                u32* bank = gpu.bank_words(kBank);
                bank[0] = static_cast<u32>(base);
                bank[1] = static_cast<u32>(base >> 32);
                std::println(stderr, "check-enc: barrier program: {}", name);  // a hang is a device loss that stops the process: this is the line to look at
                std::string error;
                if (!gpu.run(tr.spirv, kGroups, error)) {
                    ++failures;
                    result.field("ok", false).field("problem", error);
                    result.end_object();
                    continue;
                }
                vmaInvalidateAllocation(vk().vma, buffer.allocation, 0, VK_WHOLE_SIZE);
                const u32* got = reinterpret_cast<const u32*>(static_cast<const u8*>(buffer.mapped) + start);
                u64 bad = 0;
                std::string first;
                for (u32 group = 0; group < kGroups; ++group) {
                    for (u32 idx = 0; idx < kInvocations; ++idx) {
                        ++cases;
                        const u32* at = got + (u64{group} * kInvocations + idx) * 4;
                        u32 want[4];
                        if (scenario.leaves(idx)) {
                            for (u32& w : want) w = kSentinel;
                        } else {
                            want[0] = 3 * (idx ^ 1) + 1;
                            for (u32 k = 1; k <= 3; ++k) want[k] = k <= bars ? 3 * (idx ^ scenario.masks[k - 1]) + 1 + 1000 * k : kUnused;
                        }
                        for (u32 w = 0; w < 4; ++w) {
                            if (at[w] == want[w]) continue;
                            ++bad;
                            if (first.empty()) first = std::format("group {} invocation {}: word {} is 0x{:08x}, expected 0x{:08x}", group, idx, w, at[w], want[w]);
                            break;
                        }
                    }
                }
                failures += bad;
                result.field("ok", bad == 0).field("wrong_invocations", bad);
                if (!first.empty()) result.field("first", first);
                result.end_object();
            }
        }
    }
    result.end_array();
    result.field("barrier_modules", modules).field("barrier_invocations_compared", cases);
    gpu.destroy(buffer);
    return failures + (modules == 0);
}

}  // namespace

// ---- the entry points ----------------------------------------------------------------------------------------------------------------------------------------------------

u64 shader_check_enc(CheckGpu& gpu, const ShaderOptions& options, JsonWriter& result) {
    using Clock = std::chrono::steady_clock;
    const auto started = Clock::now();
    Rng rng(0x0E1C0DE5);
    u64 failures = 0;
    const bool everything = options.only.empty();
    const bool barrier_only = options.only == "barrier" || options.only.starts_with("barrier:");  // "barrier:<text>" runs the barrier programs whose name contains the text
    auto wanted = [&](std::string_view section) { return everything || options.only == section; };
    result.key("check_enc").begin_object();
    if (wanted("opcodes")) failures += check_opcodes(rng, result);
    if (wanted("declines")) failures += check_declines(result);
    if (wanted("pixel")) failures += check_pixel(result);
    u64 total_cases = 0, total_mismatches = 0, total_declined = 0, total_refused = 0, families_run = 0;
    if (everything || (options.only != "opcodes" && options.only != "declines" && options.only != "pixel" && !barrier_only)) {
        std::map<std::string, Tally> by_family;
        for (const Family& fam : make_families()) {
            if (!options.only.empty() && fam.name.find(options.only) == std::string::npos) continue;
            ++families_run;
            Tally& tally = by_family[fam.name];
            for (u32 k = 0; k < fam.modules; ++k) {
                const Case c = fam.make(rng, k);
                failures += run_case(gpu, rng, c, tally);
            }
        }
        for (const auto& [name, t] : by_family) {
            total_cases += t.cases;
            total_mismatches += t.mismatches;
            total_declined += t.declined;
            total_refused += t.refused;
        }
        if (families_run == 0) ++failures;
        result.field("families", families_run).field("cases_compared", total_cases).field("mismatching_cases", total_mismatches).field("modules_the_translator_declined", total_declined).field("modules_the_driver_refused", total_refused);
        result.key("forms").begin_array();
        for (const auto& [name, t] : by_family) {
            result.begin_object().field("form", name).field("modules", t.modules).field("cases", t.cases).field("mismatches", t.mismatches).field("declined", t.declined).field("refused", t.refused);
            if (!t.example.empty()) result.field("first_mismatch", t.example);
            if (!t.declined_why.empty()) result.field("declined_because", t.declined_why);
            result.end_object();
        }
        result.end_array();
    }
    if (everything || barrier_only) failures += check_barriers(gpu, options, result);
    result.field("failures", failures).field("seconds", std::chrono::duration<double>(Clock::now() - started).count());
    result.end_object();
    std::println(stderr, "shader check-enc: {} failures ({} mismatching cases, {} modules declined, {} refused)", failures, total_mismatches, total_declined, total_refused);
    return failures;
}

int command_shader_check_enc(const InstallPaths&, const ShaderOptions& options, JsonWriter& result) {
    CheckGpu gpu;
    result.field("mode", "check_enc");
    const u64 failures = shader_check_enc(gpu, options, result);
    result.field("ok", failures == 0);
    return failures == 0 ? 0 : 1;
}

}  // namespace ttyd
