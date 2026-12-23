// ttyd-tool shader --check-alu: the differential test of the translator's arithmetic (shader_census.h, DESIGN.txt step 4 M3a).
//
// For each instruction form it generates words with random registers, modifiers and immediates, wraps each in a synthetic compute stage (the translator's test mode:
// the registers R0 to R7, P0 to P6 and the condition flags are loaded from a storage buffer, the instruction runs, the state is stored back), runs the module on
// the GPU over hundreds of random inputs, and compares every register, predicate and flag with a C++ evaluator of the same opcode semantics. The evaluator below is
// written apart from the emitter: it reads the fields of a word with its own shifts and computes with plain C++ (no SPIR-V, no shared helpers). Game shader words are
// never used here.
//
// What it proves: the emitter does what it was meant to do. It cannot prove that the reading of the ISA (the bit layouts) is right: that is checked against the game's
// own code by the survey and by the translation of every stage.
//
// Comparison: integer, logic and predicate results are exact. Float results are exact for FADD, FMUL, FFMA, FMNMX, FSET, conversions and compares, except that a
// result that is denormal (magnitude below 2^-126) matches zero or the denormal (the device may or may not flush it where the word has no .FTZ), a result of NaN
// matches any NaN, and the sign of a zero result matches either sign where the semantics leave it open (saturation, min and max). The directed rounding of FFMA is
// within 1 ulp. MUFU is the device's transcendental: 8 ulps for EX2, LG2, RCP, RSQ and SQRT, an absolute error of 1e-4 for SIN and COS over the test range.

#pragma clang fp contract(off)

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#include <format>
#include <functional>
#include <string_view>
#include <map>
#include <memory>
#include <print>
#include <random>

#include "graphics/shader_census.h"
#include "graphics/shader_check_gpu.h"
#include "graphics/shader_translate.h"

namespace ttyd {

namespace {

constexpr u32 kRegs = 8;
constexpr u32 kStride = kRegs + 11 + 3;  // registers, predicates, flags, then the flow test's sink and timeout words (unused here)
constexpr u32 kCases = 256;       // invocations per module
constexpr u32 kModules = 40;      // modules (instruction words) per form
constexpr u32 kBank = 3;
constexpr u32 kBankWords = 64;

struct State {
    u32 r[kRegs] = {};
    bool p[7] = {};
    bool cc[4] = {};  // Z, S, C, O
    u32 cbuf[kBankWords] = {};
};

// ---- the evaluator ------------------------------------------------------------------------------------------------------------------------------

float as_f(u32 v) { return std::bit_cast<float>(v); }
u32 as_u(float v) { return std::bit_cast<u32>(v); }
u64 field(u64 w, unsigned lo, unsigned n) { return (w >> lo) & ((u64{1} << n) - 1); }

u32 reg(const State& s, u32 index) { return index >= 255 ? 0 : (index < kRegs ? s.r[index] : 0); }
void set_reg(State& s, u32 index, u32 v) {
    if (index < kRegs) s.r[index] = v;
}
bool pred(const State& s, u32 index, bool neg) {
    const bool v = index >= 7 ? true : s.p[index];
    return v != neg;
}
void set_pred(State& s, u32 index, bool v) {
    if (index < 7) s.p[index] = v;
}

// The device does not preserve denormals (shaderDenormPreserveFloat32 is false on the reference machine), so an instruction without .FTZ behaves on it as if it had the
// flag. The check accepts a result that matches either Maxwell's semantics (flush only where the word says) or this flush-everywhere behaviour, and counts the cases that
// needed the second (the game's code is compiled with .FTZ on every float instruction, so it never depends on the difference).
bool g_flush_all = false;
bool flush(bool flag) { return flag || g_flush_all; }
bool g_tiny_operand = false;  // set by evaluate: an operand of the float add, multiply or fused multiply-add is a nonzero value below 2^-100
void note_tiny(float v) {
    if ((std::bit_cast<u32>(v) & 0x7FFFFFFFu) != 0 && ((std::bit_cast<u32>(v) >> 23) & 0xFF) < 27) g_tiny_operand = true;
}
// The exact product of two floats has its lowest set bit 46 places below its top: a product below 2^-79 can have a rounding residual below 2^-126.
void note_tiny_product(float x, float y) {
    const double p = std::fabs(static_cast<double>(x) * static_cast<double>(y));
    if (p != 0 && p < 1.65e-24) g_tiny_operand = true;  // 2^-79 is 1.65e-24
}

float ftz(float f) {
    const u32 b = as_u(f);
    return (b & 0x7F800000u) == 0 ? as_f(b & 0x80000000u) : f;
}
float fmod(float f, bool neg, bool abs, bool flush_flag) {
    if (flush(flush_flag)) f = ftz(f);
    if (abs) f = std::fabs(f);
    if (neg) f = -f;
    return f;
}
float sat(float f) { return std::isnan(f) ? 0.0f : std::min(std::max(f, 0.0f), 1.0f); }

// An exact real value as the sum of two doubles (s + e, e the rounding error of s): TwoSum is error-free for doubles, a product of two floats is exact in one double (48
// bits), so sums, products and fused multiply-adds of floats are exact here for any exponents. Directed rounding to float is then decided on the exact value.
struct Exact {
    double s, e;
};
Exact two_sum(double a, double b) {
    const double s = a + b;
    const double bb = s - a;
    return {s, (a - (s - bb)) + (b - bb)};
}
float round_exact(Exact v, u32 mode) {  // mode 0 nearest even, 1 toward -inf, 2 toward +inf, 3 toward zero
    const float nearest = static_cast<float>(v.s);
    if (mode == 0 || std::isnan(nearest)) return nearest;
    int side;  // the sign of (exact - nearest)
    const double n = nearest;
    if (n < v.s) side = 1;
    else if (n > v.s) side = -1;
    else side = (v.e > 0) - (v.e < 0);
    const float down = side >= 0 ? nearest : std::nextafter(nearest, -INFINITY);
    const float up = side <= 0 ? nearest : std::nextafter(nearest, INFINITY);
    if (mode == 1) return down;
    if (mode == 2) return up;
    const bool negative = v.s != 0 ? v.s < 0 : v.e < 0;
    return negative ? up : down;
}
float round_to(double exact, u32 mode) { return round_exact({exact, 0.0}, mode); }

void write_cc_float(State& s, float v) {
    const u32 b = as_u(v);
    s.cc[0] = (b & 0x7FFFFFFFu) == 0;
    s.cc[1] = (b & 0x80000000u) != 0;
    s.cc[2] = false;
    s.cc[3] = false;
}
void write_cc_int(State& s, u32 v, bool carry, bool overflow) {
    s.cc[0] = v == 0;
    s.cc[1] = (v & 0x80000000u) != 0;
    s.cc[2] = carry;
    s.cc[3] = overflow;
}

bool fcompare(u32 code, float a, float b) {
    const bool nan = std::isnan(a) || std::isnan(b);
    switch (code & 15) {
        case 0: return false;
        case 1: return !nan && a < b;
        case 2: return !nan && a == b;
        case 3: return !nan && a <= b;
        case 4: return !nan && a > b;
        case 5: return !nan && a != b;
        case 6: return !nan && a >= b;
        case 7: return !nan;
        case 8: return nan;
        case 9: return nan || a < b;
        case 10: return nan || a == b;
        case 11: return nan || a <= b;
        case 12: return nan || a > b;
        case 13: return nan || a != b;
        case 14: return nan || a >= b;
        default: return true;
    }
}
bool icompare(u32 code, bool sg, u32 a, u32 b) {
    const s32 sa = static_cast<s32>(a), sb = static_cast<s32>(b);
    switch (code & 7) {
        case 0: return false;
        case 1: return sg ? sa < sb : a < b;
        case 2: return a == b;
        case 3: return sg ? sa <= sb : a <= b;
        case 4: return sg ? sa > sb : a > b;
        case 5: return a != b;
        case 6: return sg ? sa >= sb : a >= b;
        default: return true;
    }
}
bool bop(u32 op, bool a, bool b) { return op == 0 ? (a && b) : (op == 1 ? (a || b) : (a != b)); }

// the operand B of the forms (form: 0 reg, 1 cbuf, 2 imm20, 3 imm32; the mixed forms are handled by their ops)
u32 operand_b(const State& s, u64 w, int form) {
    switch (form) {
        case 0: return reg(s, static_cast<u32>(field(w, 20, 8)));
        case 1: return s.cbuf[(field(w, 20, 14)) % kBankWords];
        case 2: return static_cast<u32>(static_cast<s32>((field(w, 20, 19) | (field(w, 56, 1) << 19)) << 12) >> 12);
        default: return static_cast<u32>(field(w, 20, 32));
    }
}
u32 operand_b_float(const State& s, u64 w, int form) {
    if (form == 2) return static_cast<u32>((field(w, 20, 19) << 12) | (field(w, 56, 1) << 31));
    return operand_b(s, w, form);
}

struct Carry {
    u32 value;
    bool carry, overflow;
};
Carry add3(u32 a, u32 b, u32 cin) {
    const u64 sum = u64{a} + u64{b} + u64{cin};
    const u32 v = static_cast<u32>(sum);
    return {v, (sum >> 32) != 0, ((((a ^ v) & (b ^ v)) >> 31) & 1) != 0};
}

float round_to_integer(float f, u32 mode) {
    switch (mode & 3) {
        case 0: return std::nearbyint(f);  // the default rounding mode is nearest even
        case 1: return std::floor(f);
        case 2: return std::ceil(f);
        default: return std::trunc(f);
    }
}

// ---- half precision: written out here from the format's definition (no library) ------------------------------------------------------------------------

double half_to_double(u32 h) {
    const u32 sign = (h >> 15) & 1, exponent = (h >> 10) & 31, mantissa = h & 1023;
    double v;
    if (exponent == 31) return mantissa ? std::nan("") : (sign ? -HUGE_VAL : HUGE_VAL);
    if (exponent == 0) v = std::ldexp(static_cast<double>(mantissa), -24);
    else v = std::ldexp(static_cast<double>(mantissa | 1024), static_cast<int>(exponent) - 25);
    return sign ? -v : v;
}

// Round to nearest even (the exact double value is the operation's exact result: the sum of two halves needs at most 51 bits).
u32 double_to_half(double v) {
    if (std::isnan(v)) return 0x7E00;
    const u32 sign = std::signbit(v) ? 0x8000u : 0u;
    const double a = std::fabs(v);
    if (std::isinf(a)) return sign | 0x7C00u;
    if (a == 0) return sign;
    int e;
    std::frexp(a, &e);  // a in [2^(e-1), 2^e)
    const int exponent = std::max(e - 1, -14);
    const double quantum = std::ldexp(1.0, exponent - 10);
    const double value = std::nearbyint(a / quantum) * quantum;
    if (value > 65504.0) return sign | 0x7C00u;
    if (value < std::ldexp(1.0, -14)) return sign | static_cast<u32>(std::llround(value * 16777216.0));
    int e2;
    std::frexp(value, &e2);
    const int unbiased = e2 - 1;
    const u32 mantissa = static_cast<u32>(std::llround((value / std::ldexp(1.0, unbiased) - 1.0) * 1024.0));
    return sign | (static_cast<u32>(unbiased + 15) << 10) | mantissa;
}
u32 half_flush(u32 h) { return (h & 0x7C00u) == 0 ? (h & 0x8000u) : h; }

// HADD2 (is_add) and HSETP2 on the state: the operand layouts are those of shader_translate_alu.cpp's comments (register form 0, immediate form 2).
void evaluate_half(u64 w, bool is_add, int form, State& s) {
    auto fl = [&](unsigned bit) { return field(w, bit, 1) != 0; };
    const u32 rd = static_cast<u32>(field(w, 0, 8));
    auto source = [&](u32 value, u32 mode, double out[2]) {
        switch (mode & 3) {
            case 1: out[0] = out[1] = half_to_double(double_to_half(static_cast<double>(as_f(value)))); break;
            case 0: out[0] = half_to_double(value & 0xFFFF); out[1] = half_to_double(value >> 16); break;
            case 2: out[0] = out[1] = half_to_double(value & 0xFFFF); break;
            default: out[0] = out[1] = half_to_double(value >> 16); break;
        }
    };
    auto modify = [&](double v, bool neg, bool abs, bool flush_flag) {
        if (flush_flag && std::fabs(v) < 6.103515625e-05) v = std::copysign(0.0, v);
        if (abs) v = std::fabs(v);
        return neg ? -v : v;
    };
    const bool ftz_flag = is_add && fl(39);
    double a[2], b[2];
    source(reg(s, static_cast<u32>(field(w, 8, 8))), static_cast<u32>(field(w, 47, 2)), a);
    for (double& v : a) v = modify(v, fl(43), fl(44), ftz_flag);
    if (is_add && form == 2) {
        const u32 packed = static_cast<u32>((field(w, 20, 9) << 6) | (field(w, 29, 1) << 15) | (field(w, 30, 9) << 22) | (field(w, 56, 1) << 31));
        b[0] = modify(half_to_double(packed & 0xFFFF), false, false, ftz_flag);
        b[1] = modify(half_to_double(packed >> 16), false, false, ftz_flag);
    } else {
        source(reg(s, static_cast<u32>(field(w, 20, 8))), static_cast<u32>(field(w, 28, 2)), b);
        for (double& v : b) v = modify(v, fl(31), fl(30), ftz_flag);
    }
    if (is_add) {
        u32 h[2];
        for (int i = 0; i < 2; ++i) {
            double sum = a[i] + b[i];
            if (fl(form == 2 ? 52 : 32)) sum = sum > 0.0 ? std::min(sum, 1.0) : 0.0;
            h[i] = double_to_half(sum);
            if (ftz_flag) h[i] = half_flush(h[i]);
        }
        u32 value;
        switch (field(w, 49, 2)) {
            case 0: value = h[0] | (h[1] << 16); break;
            case 1: value = as_u(static_cast<float>(half_to_double(h[0]))); break;
            case 2: value = (reg(s, rd) & 0xFFFF0000u) | h[0]; break;
            default: value = (reg(s, rd) & 0xFFFFu) | (h[1] << 16); break;
        }
        set_reg(s, rd, value);
        return;
    }
    const u32 code = static_cast<u32>(field(w, 35, 4));
    const bool first = fcompare(code, static_cast<float>(a[0]), static_cast<float>(b[0])), second = fcompare(code, static_cast<float>(a[1]), static_cast<float>(b[1]));
    const bool pc = pred(s, static_cast<u32>(field(w, 39, 3)), fl(42));
    const u32 op = static_cast<u32>(field(w, 45, 2));
    if (fl(49)) {
        const bool both = first && second;
        set_pred(s, static_cast<u32>(field(w, 3, 3)), bop(op, both, pc));
        set_pred(s, static_cast<u32>(field(w, 0, 3)), bop(op, !both, pc));
    } else {
        set_pred(s, static_cast<u32>(field(w, 3, 3)), bop(op, first, pc));
        set_pred(s, static_cast<u32>(field(w, 0, 3)), bop(op, second, pc));
    }
}

// A video operand: the part of a register the 3-bit selector names (0 to 3 a byte, 4 the low half, 5 the high half, 6 the whole word), sign- or zero-extended to 32 bits.
u32 video_part(u32 v, u32 selector, bool is_signed) {
    switch (selector) {
        case 0: case 1: case 2: case 3: {
            const u32 b = (v >> (8 * selector)) & 0xFF;
            return is_signed ? static_cast<u32>(static_cast<s32>(static_cast<s8>(b))) : b;
        }
        case 4: return is_signed ? static_cast<u32>(static_cast<s32>(static_cast<s16>(v & 0xFFFF))) : (v & 0xFFFF);
        case 5: return is_signed ? static_cast<u32>(static_cast<s32>(static_cast<s16>(v >> 16))) : (v >> 16);
        default: return v;
    }
}
// A of the video forms is Ra (selector 36..38, sign 48); B is Rb (selector 28..30, sign 49) when bit 50 is set, else the 16-bit immediate at 20..35.
void video_operands(const State& s, u64 w, u32& a, u32& b, bool& sa, bool& sb) {
    sa = field(w, 48, 1) != 0;
    sb = field(w, 49, 1) != 0;
    a = video_part(reg(s, static_cast<u32>(field(w, 8, 8))), static_cast<u32>(field(w, 36, 3)), sa);
    if (field(w, 50, 1)) b = video_part(reg(s, static_cast<u32>(field(w, 20, 8))), static_cast<u32>(field(w, 28, 3)), sb);
    else b = sb ? static_cast<u32>(static_cast<s32>(static_cast<s16>(field(w, 20, 16)))) : static_cast<u32>(field(w, 20, 16));
}

// Evaluates one instruction word on the state. `kind` is the form: 0 reg, 1 cbuf, 2 imm20, 3 imm32 (-1: not applicable).
void evaluate(u64 w, const char* op, int form, State& s) {
    const std::string_view name(op);
    const u32 rd = static_cast<u32>(field(w, 0, 8)), ra = static_cast<u32>(field(w, 8, 8));
    if (!pred(s, static_cast<u32>(field(w, 16, 3)), field(w, 19, 1) != 0)) return;  // a false guard changes nothing
    const u32 a = reg(s, ra);
    auto fl = [&](unsigned bit) { return field(w, bit, 1) != 0; };
    if (name == "FADD" || name == "FADD32I") {
        const bool wide = name == "FADD32I";
        const bool f = flush(fl(wide ? 55 : 44));
        // A: neg 48 (wide 56), abs 46 (54); B: neg 45 (53), abs 49 (57): envytools gm107.c. The evaluator had the translator's swap of 45 and 48 until M4f.2.
        const float x = fmod(as_f(a), fl(wide ? 56 : 48), fl(wide ? 54 : 46), f);
        const float y = fmod(as_f(operand_b_float(s, w, form)), fl(wide ? 53 : 45), fl(wide ? 57 : 49), f);
        const u32 mode = wide ? 0 : static_cast<u32>(field(w, 39, 2));
        note_tiny(x);
        note_tiny(y);
        float r;
        if (std::isnan(x) || std::isnan(y) || (std::isinf(x) && std::isinf(y) && (x > 0) != (y > 0))) r = std::nanf("");
        else if (std::isinf(x) || std::isinf(y)) r = std::isinf(x) ? x : y;
        else if (mode == 0) r = x + y;
        else r = round_exact(two_sum(x, y), mode);
        if (f) r = ftz(r);
        if (!wide && fl(50)) r = sat(r);
        set_reg(s, rd, as_u(r));
        if (fl(wide ? 52 : 47)) write_cc_float(s, r);
        return;
    }
    if (name == "FMUL" || name == "FMUL32I") {
        const bool wide = name == "FMUL32I";
        const u32 fmz = static_cast<u32>(field(w, wide ? 53 : 44, 2));
        const bool f = flush(fmz != 0);
        const float x = fmod(as_f(a), !wide && fl(48), false, f), y = fmod(as_f(operand_b_float(s, w, form)), false, false, f);
        const u32 mode = wide ? 0 : static_cast<u32>(field(w, 39, 2));
        const u32 scale = wide ? 0 : static_cast<u32>(field(w, 41, 3));
        // the post factor (envytools gm107.c, nouveau's emitter agrees): 1 /2, 2 /4, 3 /8, 4 x8, 5 x4, 6 x2 (7 is not an encoding); until M4f.2 the evaluator and the translator both
        // had the reverse reading (1 x2 ... 7 /2), so the check could not see it
        static const double factors[8] = {1.0, 0.5, 0.25, 0.125, 8.0, 4.0, 2.0, 1.0};
        note_tiny_product(x, y);
        float r;
        if (fmz == 2 && (x == 0 || y == 0)) {
            r = as_f((as_u(x) ^ as_u(y)) & 0x80000000u);
        } else if (std::isnan(x) || std::isnan(y) || (std::isinf(x) && y == 0) || (std::isinf(y) && x == 0)) {
            r = std::nanf("");
        } else if (std::isinf(x) || std::isinf(y)) {
            r = ((x < 0) != (y < 0)) ? -INFINITY : INFINITY;
        } else {  // the product and the factor are exact in a double: one rounding to float
            r = round_exact({static_cast<double>(x) * static_cast<double>(y) * factors[scale], 0.0}, mode);
        }
        if (f) r = ftz(r);
        if (fl(wide ? 55 : 50)) r = sat(r);
        set_reg(s, rd, as_u(r));
        if (fl(wide ? 52 : 47)) write_cc_float(s, r);
        return;
    }
    if (name == "FFMA") {
        const u32 fmz = static_cast<u32>(field(w, 53, 2));
        const bool f = flush(fmz != 0);
        u32 b_bits, c_bits;
        if (form == 3) {  // "rc": B the register at 39, C the constant
            b_bits = reg(s, static_cast<u32>(field(w, 39, 8)));
            c_bits = s.cbuf[field(w, 20, 14) % kBankWords];
        } else {
            b_bits = operand_b_float(s, w, form == 4 ? 1 : form);  // 4: "cr", B the constant
            c_bits = reg(s, static_cast<u32>(field(w, 39, 8)));
        }
        const float x = fmod(as_f(a), fl(48), false, f), y = fmod(as_f(b_bits), false, false, f), z = fmod(as_f(c_bits), fl(49), false, f);
        note_tiny_product(x, y);
        note_tiny(z);
        float r;
        if (fmz == 2 && (x == 0 || y == 0)) {
            r = z + 0.0f;
        } else if (std::isnan(x) || std::isnan(y) || std::isnan(z)) {
            r = std::nanf("");
        } else if (std::isinf(x) || std::isinf(y) || std::isinf(z)) {
            r = std::fma(x, y, z);
        } else if (field(w, 51, 2) == 0) {
            r = std::fma(x, y, z);
        } else {
            r = round_exact(two_sum(static_cast<double>(x) * static_cast<double>(y), z), static_cast<u32>(field(w, 51, 2)));
        }
        if (f) r = ftz(r);
        if (fl(50)) r = sat(r);
        set_reg(s, rd, as_u(r));
        if (fl(47)) write_cc_float(s, r);
        return;
    }
    if (name == "FMNMX") {
        const bool f = flush(fl(44));
        const float x = fmod(as_f(a), fl(48), fl(46), f), y = fmod(as_f(operand_b_float(s, w, form)), fl(45), fl(49), f);  // as FADD (envytools gm107.c)
        const bool p = pred(s, static_cast<u32>(field(w, 39, 3)), fl(42));
        float r = p ? (std::isnan(x) ? y : (std::isnan(y) ? x : std::min(x, y))) : (std::isnan(x) ? y : (std::isnan(y) ? x : std::max(x, y)));
        if (f) r = ftz(r);
        set_reg(s, rd, as_u(r));
        if (fl(47)) write_cc_float(s, r);
        return;
    }
    if (name == "FSET") {
        const bool f = flush(fl(55));
        const float x = fmod(as_f(a), fl(43), fl(54), f), y = fmod(as_f(operand_b_float(s, w, form)), fl(53), fl(44), f);
        const bool c = fcompare(static_cast<u32>(field(w, 48, 4)), x, y);
        const bool pass = bop(static_cast<u32>(field(w, 45, 2)), c, pred(s, static_cast<u32>(field(w, 39, 3)), fl(42)));
        const u32 v = pass ? (fl(52) ? 0x3F800000u : 0xFFFFFFFFu) : 0;
        set_reg(s, rd, v);
        if (fl(47)) write_cc_int(s, v, false, false);
        return;
    }
    if (name == "FSETP") {
        const bool f = flush(fl(47));
        const float x = fmod(as_f(a), fl(43), fl(7), f), y = fmod(as_f(operand_b_float(s, w, form)), fl(6), fl(44), f);
        const bool c = fcompare(static_cast<u32>(field(w, 48, 4)), x, y);
        const bool pc = pred(s, static_cast<u32>(field(w, 39, 3)), fl(42));
        const u32 op = static_cast<u32>(field(w, 45, 2));
        set_pred(s, static_cast<u32>(field(w, 3, 3)), bop(op, c, pc));
        set_pred(s, static_cast<u32>(field(w, 0, 3)), bop(op, !c, pc));
        return;
    }
    if (name == "MUFU") {
        float x = fmod(as_f(a), fl(48), fl(46), true);
        double r;
        switch (field(w, 20, 4)) {
            case 0: r = std::cos(static_cast<double>(x) * 6.283185307179586); break;
            case 1: r = std::sin(static_cast<double>(x) * 6.283185307179586); break;
            case 2: r = std::exp2(static_cast<double>(x)); break;
            case 3: r = std::log2(static_cast<double>(x)); break;
            case 4: r = 1.0 / static_cast<double>(x); break;
            case 5: r = 1.0 / std::sqrt(static_cast<double>(x)); break;
            default: r = std::sqrt(static_cast<double>(x)); break;
        }
        float f = static_cast<float>(r);
        f = ftz(f);
        if (fl(50)) f = sat(f);
        set_reg(s, rd, as_u(f));
        return;
    }
    if (name == "RRO") {
        float x = fmod(as_f(operand_b_float(s, w, form)), fl(45), fl(49), false);
        if (!fl(39)) x = x * 0.15915494309189535f;
        set_reg(s, rd, as_u(x));
        return;
    }
    if (name == "F2I") {
        const u32 dst = static_cast<u32>(field(w, 8, 2));
        const bool sg = fl(12);
        float x = fmod(as_f(operand_b_float(s, w, form)), fl(45), fl(49), fl(44));
        x = round_to_integer(x, static_cast<u32>(field(w, 39, 2)));
        double lo = sg ? (dst == 0 ? -128.0 : dst == 1 ? -32768.0 : -2147483648.0) : 0.0;
        double hi = sg ? (dst == 0 ? 127.0 : dst == 1 ? 32767.0 : 2147483647.0) : (dst == 0 ? 255.0 : dst == 1 ? 65535.0 : 4294967295.0);
        u32 v;
        if (std::isnan(x)) v = 0;
        else if (static_cast<double>(x) <= lo) v = sg ? static_cast<u32>(static_cast<s32>(lo)) : 0u;
        else if (static_cast<double>(x) >= hi) v = static_cast<u32>(static_cast<s64>(hi));
        else v = sg ? static_cast<u32>(static_cast<s32>(x)) : static_cast<u32>(x);
        set_reg(s, rd, v);
        if (fl(47)) write_cc_int(s, v, false, false);
        return;
    }
    if (name == "I2F") {
        const u32 src = static_cast<u32>(field(w, 10, 2));
        const bool sg = fl(13);
        const u32 sel = static_cast<u32>(field(w, 41, 2));
        u32 v = operand_b(s, w, form);
        if (src == 0) v = sg ? static_cast<u32>(static_cast<s32>(static_cast<s8>(v >> (sel * 8)))) : ((v >> (sel * 8)) & 0xFF);
        else if (src == 1) v = sg ? static_cast<u32>(static_cast<s32>(static_cast<s16>(v >> ((sel & 2) * 8)))) : ((v >> ((sel & 2) * 8)) & 0xFFFF);
        if (fl(49) && sg && static_cast<s32>(v) < 0) v = 0u - v;
        if (fl(45)) v = 0u - v;
        const double exact = sg ? static_cast<double>(static_cast<s32>(v)) : static_cast<double>(v);
        const float r = round_to(exact, static_cast<u32>(field(w, 39, 2)));
        set_reg(s, rd, as_u(r));
        if (fl(47)) write_cc_float(s, r);
        return;
    }
    if (name == "I2I") {
        const u32 dst = static_cast<u32>(field(w, 8, 2)), src = static_cast<u32>(field(w, 10, 2));
        const bool ds = fl(12), ss = fl(13);
        const u32 sel = static_cast<u32>(field(w, 41, 2));
        u32 v = operand_b(s, w, form);
        if (src == 0) v = ss ? static_cast<u32>(static_cast<s32>(static_cast<s8>(v >> (sel * 8)))) : ((v >> (sel * 8)) & 0xFF);
        else if (src == 1) v = ss ? static_cast<u32>(static_cast<s32>(static_cast<s16>(v >> ((sel & 2) * 8)))) : ((v >> ((sel & 2) * 8)) & 0xFFFF);
        if (fl(49) && ss && static_cast<s32>(v) < 0) v = 0u - v;
        if (fl(45)) v = 0u - v;
        const s64 lo = ds ? (dst == 0 ? -128 : dst == 1 ? -32768 : INT32_MIN) : 0;
        const s64 hi = ds ? (dst == 0 ? 127 : dst == 1 ? 32767 : INT32_MAX) : (dst == 0 ? 255 : dst == 1 ? 65535 : 4294967295ll);
        if (fl(50) && dst < 2) {
            const s64 value = ss ? static_cast<s64>(static_cast<s32>(v)) : static_cast<s64>(v);
            v = static_cast<u32>(std::min(std::max(value, lo), hi));
        } else if (fl(50) && dst == 2 && ss != ds) {
            if (ds) v = v > 0x7FFFFFFFu ? 0x7FFFFFFFu : v;
            else v = static_cast<s32>(v) < 0 ? 0u : v;
        }
        if (dst == 0) v = ds ? static_cast<u32>(static_cast<s32>(static_cast<s8>(v))) : (v & 0xFF);
        else if (dst == 1) v = ds ? static_cast<u32>(static_cast<s32>(static_cast<s16>(v))) : (v & 0xFFFF);
        set_reg(s, rd, v);
        if (fl(47)) write_cc_int(s, v, false, false);
        return;
    }
    if (name == "F2F") {
        float x = fmod(as_f(operand_b_float(s, w, form)), fl(45), fl(49), fl(44));
        if (fl(42)) x = round_to_integer(x, static_cast<u32>(field(w, 39, 2)));
        if (flush(fl(44))) x = ftz(x);
        if (fl(50)) x = sat(x);
        set_reg(s, rd, as_u(x));
        if (fl(47)) write_cc_float(s, x);
        return;
    }
    if (name == "IADD" || name == "IADD32I") {
        // Both negations together are .PO, a + b + 1. A negation with the extend is the inversion alone (the carry brings the one). The references are in the translator's op_iadd.
        const bool wide = name == "IADD32I";
        const bool na = fl(wide ? 56 : 49), nb = !wide && fl(48), extend = fl(wide ? 53 : 43);
        u32 x = a, y = operand_b(s, w, form), cin = extend && s.cc[2] ? 1 : 0;
        if (na && nb) {
            cin = 1;
        } else if (na || nb) {
            (na ? x : y) = na ? ~x : ~y;
            if (!extend) cin = 1;
        }
        const Carry c = add3(x, y, cin);
        u32 v = c.value;
        if (fl(wide ? 54 : 50)) {  // the exact sum of the operands as they enter it, limited to 32 signed bits
            const s64 exact = (na ? -static_cast<s64>(static_cast<s32>(a)) : static_cast<s64>(static_cast<s32>(a))) + (nb ? -static_cast<s64>(static_cast<s32>(~y)) : static_cast<s64>(static_cast<s32>(y)));
            v = static_cast<u32>(static_cast<s32>(std::clamp<s64>(exact, INT32_MIN, INT32_MAX)));
        }
        set_reg(s, rd, v);
        if (fl(wide ? 52 : 47)) write_cc_int(s, v, c.carry, c.overflow);
        return;
    }
    if (name == "IADD3") {
        // Rd = +-Ra +- B +- Rc, the negations at bits 51 (A), 50 (B) and 49 (C); no flags, no carry in
        u32 x = a, y = operand_b(s, w, form), z = reg(s, static_cast<u32>(field(w, 39, 8)));
        if (fl(51)) x = 0u - x;
        if (fl(50)) y = 0u - y;
        if (fl(49)) z = 0u - z;
        set_reg(s, rd, x + y + z);
        return;
    }
    if (name == "ISCADD") {
        u32 x = a << field(w, 39, 5), y = operand_b(s, w, form);
        const u32 cin = fl(49) || fl(48) ? 1 : 0;  // the one of a negation, or the one of .PO (both bits: a + b + 1, no negation)
        if (fl(49) && !fl(48)) x = ~x;
        if (fl(48) && !fl(49)) y = ~y;
        const Carry c = add3(x, y, cin);
        set_reg(s, rd, c.value);
        if (fl(47)) write_cc_int(s, c.value, c.carry, c.overflow);
        return;
    }
    if (name == "IMNMX") {
        const u32 y = operand_b(s, w, form);
        const bool sg = fl(48), p = pred(s, static_cast<u32>(field(w, 39, 3)), fl(42));
        const bool less = sg ? static_cast<s32>(a) < static_cast<s32>(y) : a < y;
        set_reg(s, rd, p ? (less ? a : y) : (less ? y : a));
        return;
    }
    if (name == "ISETP" || name == "ISET") {
        const u32 y = operand_b(s, w, form);
        bool c;
        if (fl(43)) {  // the extended compare, with the carry and zero flags of the step before
            const Carry d = add3(a, ~y, s.cc[2] ? 1 : 0);
            const bool sign = (d.value & 0x80000000u) != 0;
            const bool lt = fl(48) ? (sign != d.overflow) : !d.carry;
            const bool eq = a == y && s.cc[0];
            switch (field(w, 49, 3)) {
                case 0: c = false; break;
                case 1: c = lt; break;
                case 2: c = eq; break;
                case 3: c = lt || eq; break;
                case 4: c = !(lt || eq); break;
                case 5: c = !eq; break;
                case 6: c = !lt; break;
                default: c = true; break;
            }
        } else {
            c = icompare(static_cast<u32>(field(w, 49, 3)), fl(48), a, y);
        }
        const bool pc = pred(s, static_cast<u32>(field(w, 39, 3)), fl(42));
        const u32 op = static_cast<u32>(field(w, 45, 2));
        if (name == "ISETP") {
            set_pred(s, static_cast<u32>(field(w, 3, 3)), bop(op, c, pc));
            set_pred(s, static_cast<u32>(field(w, 0, 3)), bop(op, !c, pc));
        } else {
            const u32 v = bop(op, c, pc) ? (fl(44) ? 0x3F800000u : 0xFFFFFFFFu) : 0;
            set_reg(s, rd, v);
            if (fl(47)) write_cc_int(s, v, false, false);
        }
        return;
    }
    if (name == "ICMP") {
        const u32 c = reg(s, static_cast<u32>(field(w, 39, 8)));
        const u32 y = operand_b(s, w, form == 4 ? 1 : form);
        set_reg(s, rd, icompare(static_cast<u32>(field(w, 49, 3)), fl(48), c, 0) ? a : y);
        return;
    }
    if (name == "SEL") {
        set_reg(s, rd, pred(s, static_cast<u32>(field(w, 39, 3)), fl(42)) ? a : operand_b(s, w, form));
        return;
    }
    if (name == "MOV" || name == "MOV32I") {
        set_reg(s, rd, operand_b(s, w, form));
        return;
    }
    if (name == "FCMP") {
        const float c = fmod(as_f(reg(s, static_cast<u32>(field(w, 39, 8)))), false, false, fl(47));
        const u32 y = operand_b_float(s, w, form == 4 ? 1 : form);
        set_reg(s, rd, fcompare(static_cast<u32>(field(w, 48, 4)), c, 0.0f) ? a : y);
        return;
    }
    if (name == "LEA_LO") {
        set_reg(s, rd, (a << field(w, 39, 5)) + operand_b(s, w, form));
        return;
    }
    if (name == "HADD2" || name == "HSETP2") {
        evaluate_half(w, name == "HADD2", form, s);
        return;
    }
    if (name == "LOP" || name == "LOP32I") {
        const bool wide = name == "LOP32I";
        u32 x = a, y = operand_b(s, w, form);
        if (fl(wide ? 55 : 39)) x = ~x;
        if (fl(wide ? 56 : 40)) y = ~y;
        const u32 op = static_cast<u32>(field(w, wide ? 53 : 41, 2));
        const u32 v = op == 0 ? (x & y) : op == 1 ? (x | y) : op == 2 ? (x ^ y) : y;
        set_reg(s, rd, v);
        if (!wide) {
            const u32 mode = static_cast<u32>(field(w, 44, 2)), pd = static_cast<u32>(field(w, 48, 3));
            set_pred(s, pd, mode == 1 || (mode == 2 && v == 0) || (mode == 3 && v != 0));  // mode 0 is false
        }
        if (fl(wide ? 52 : 47)) write_cc_int(s, v, false, false);
        return;
    }
    if (name == "LOP3") {
        const u32 b = reg(s, static_cast<u32>(field(w, 20, 8))), c = reg(s, static_cast<u32>(field(w, 39, 8)));
        const u32 lut = static_cast<u32>(field(w, 28, 8));
        u32 v = 0;
        for (int bit = 0; bit < 32; ++bit) {
            const u32 index = (((a >> bit) & 1) << 2) | (((b >> bit) & 1) << 1) | ((c >> bit) & 1);
            v |= ((lut >> index) & 1u) << bit;
        }
        set_reg(s, rd, v);
        const u32 mode = static_cast<u32>(field(w, 36, 2)), pd = static_cast<u32>(field(w, 48, 3));
        if (mode != 0 && pd != 7) set_pred(s, pd, mode == 1 || (mode == 2 ? v == 0 : v != 0));
        if (fl(47)) write_cc_int(s, v, false, false);
        return;
    }
    if (name == "SHL") {
        const u32 n = operand_b(s, w, form);
        const u32 v = fl(39) ? (a << (n & 31)) : (n < 32 ? (a << n) : 0);
        set_reg(s, rd, v);
        if (fl(47)) write_cc_int(s, v, false, false);
        return;
    }
    if (name == "SHR") {
        const u32 n = operand_b(s, w, form);
        u32 v;
        if (fl(48)) v = fl(39) ? static_cast<u32>(static_cast<s32>(a) >> (n & 31)) : static_cast<u32>(static_cast<s32>(a) >> (n < 32 ? n : 31));
        else v = fl(39) ? (a >> (n & 31)) : (n < 32 ? (a >> n) : 0);
        set_reg(s, rd, v);
        if (fl(47)) write_cc_int(s, v, false, false);
        return;
    }
    if (name == "SHF_L" || name == "SHF_R") {
        const u64 wide = (u64{reg(s, static_cast<u32>(field(w, 39, 8)))} << 32) | a;
        u32 n = form == 2 ? static_cast<u32>(field(w, 20, 6)) : operand_b(s, w, form);  // the immediate is 6 bits: the type is at 37 and 38
        n = fl(50) ? (n & 31) : std::min<u32>(n, 32);  // the 32-bit funnel: clamp at 32, or modulo 32 with .W (Mesa NAK SM50, PTX shf.b32)
        const u64 shifted = name == "SHF_L" ? (wide << n) : (wide >> n);
        set_reg(s, rd, static_cast<u32>((name == "SHF_L" || fl(48)) ? (shifted >> 32) : shifted));  // SHF.L gives the high word; SHF.R the low one, or the high one with .HI
        return;
    }
    if (name == "BFE") {
        // PTX's definition of bfe, bit by bit: the field's bits up to bit 31, then the sign: the field's last bit, or A's bit 31 where the field reaches past it (0 for an unsigned or
        // an empty field)
        const u32 b = operand_b(s, w, form);
        const u32 pos = b & 0xFF, len = (b >> 8) & 0xFF;
        const u32 sign = fl(48) && len != 0 ? (a >> std::min<u32>(pos + len - 1, 31)) & 1 : 0;
        u32 v = 0;
        for (u32 bit = 0; bit < 32; ++bit) v |= (bit < len && pos + bit <= 31 ? (a >> (pos + bit)) & 1 : sign) << bit;
        set_reg(s, rd, v);
        return;
    }
    if (name == "POPC") {
        u32 v = operand_b(s, w, form);
        if (fl(40)) v = ~v;
        set_reg(s, rd, static_cast<u32>(std::popcount(v)));
        return;
    }
    if (name == "FLO") {
        u32 v = operand_b(s, w, form);
        if (fl(40)) v = ~v;
        const bool sg = fl(48);
        u32 pos;
        if (sg) {
            const u32 u = static_cast<s32>(v) < 0 ? ~v : v;
            pos = u == 0 ? 0xFFFFFFFFu : static_cast<u32>(31 - std::countl_zero(u));
        } else {
            pos = v == 0 ? 0xFFFFFFFFu : static_cast<u32>(31 - std::countl_zero(v));
        }
        if (fl(41)) pos = pos == 0xFFFFFFFFu ? pos : 31 - pos;
        set_reg(s, rd, pos);
        return;
    }
    if (name == "PSETP") {
        const bool pa = pred(s, static_cast<u32>(field(w, 12, 3)), fl(15)), pb = pred(s, static_cast<u32>(field(w, 29, 3)), fl(32)), pc = pred(s, static_cast<u32>(field(w, 39, 3)), fl(42));
        const bool first = bop(static_cast<u32>(field(w, 24, 2)), pa, pb);
        const u32 op2 = static_cast<u32>(field(w, 45, 2));
        set_pred(s, static_cast<u32>(field(w, 3, 3)), bop(op2, first, pc));
        set_pred(s, static_cast<u32>(field(w, 0, 3)), bop(op2, !first, pc));
        return;
    }
    if (name == "PSET") {
        const bool pa = pred(s, static_cast<u32>(field(w, 12, 3)), fl(15)), pb = pred(s, static_cast<u32>(field(w, 29, 3)), fl(32)), pc = pred(s, static_cast<u32>(field(w, 39, 3)), fl(42));
        const bool result = bop(static_cast<u32>(field(w, 45, 2)), bop(static_cast<u32>(field(w, 24, 2)), pa, pb), pc);
        const u32 v = result ? (fl(44) ? 0x3F800000u : 0xFFFFFFFFu) : 0;
        set_reg(s, rd, v);
        if (fl(47)) write_cc_int(s, v, false, false);
        return;
    }
    if (name == "CSETP") {
        // The five-bit code: 0 to 15 the comparison family (the flags come from integer results, so an unordered code reads as its ordered twin and NUM and NAN are
        // true and false), 16 to 23 the flag family. (Codes 24 to 31 are not modelled: the translator declines them, and the declined-forms test below says so.)
        const u32 code = static_cast<u32>(field(w, 8, 5));
        const bool z = s.cc[0], sg = s.cc[1], cy = s.cc[2], o = s.cc[3];
        const bool lt = sg != o;
        bool c;
        if (code < 16) {
            switch (code) {
                case 0: c = false; break;
                case 1: case 9: c = lt; break;
                case 2: case 10: c = z; break;
                case 3: case 11: c = lt || z; break;
                case 4: case 12: c = !(lt || z); break;
                case 5: case 13: c = !z; break;
                case 6: case 14: c = !lt; break;
                case 7: c = true; break;
                case 8: c = false; break;
                default: c = true; break;
            }
        } else {
            switch (code) {
                case 16: c = !o; break;
                case 17: c = !cy; break;
                case 18: c = !sg; break;
                case 19: c = !cy || z; break;
                case 20: c = cy && !z; break;
                case 21: c = sg; break;
                case 22: c = cy; break;
                default: c = o; break;
            }
        }
        const bool pc = pred(s, static_cast<u32>(field(w, 39, 3)), fl(42));
        const u32 op = static_cast<u32>(field(w, 45, 2));
        set_pred(s, static_cast<u32>(field(w, 3, 3)), bop(op, c, pc));
        set_pred(s, static_cast<u32>(field(w, 0, 3)), bop(op, !c, pc));
        return;
    }
    if (name == "VMNMX") {
        // the minimum or maximum (bit 56) of the two operands, then combined with Rc by the operation at 51..53: 0 to 3 insert the low 16 bits at bit 16, the low 16 at 0,
        // the low 8 at 0, the low 8 at 16 into Rc; 4 add; 5 min; 6 max; 7 the first result alone. The second operation compares as signed when bit 54 is set.
        u32 x, y;
        bool sa, sb;
        video_operands(s, w, x, y, sa, sb);
        const bool second_signed = fl(54);
        const u32 first = fl(56) ? (sa ? static_cast<u32>(std::max(static_cast<s32>(x), static_cast<s32>(y))) : std::max(x, y)) : (sa ? static_cast<u32>(std::min(static_cast<s32>(x), static_cast<s32>(y))) : std::min(x, y));
        const u32 c = reg(s, static_cast<u32>(field(w, 39, 8)));
        auto insert = [&](unsigned offset, unsigned count) {
            const u32 mask = (count == 32 ? 0xFFFFFFFFu : ((1u << count) - 1)) << offset;
            return (c & ~mask) | ((first << offset) & mask);
        };
        u32 v;
        switch (field(w, 51, 3)) {
            case 0: v = insert(16, 16); break;
            case 1: v = insert(0, 16); break;
            case 2: v = insert(0, 8); break;
            case 3: v = insert(16, 8); break;
            case 4: v = first + c; break;
            case 5: v = second_signed ? static_cast<u32>(std::min(static_cast<s32>(first), static_cast<s32>(c))) : std::min(first, c); break;
            case 6: v = second_signed ? static_cast<u32>(std::max(static_cast<s32>(first), static_cast<s32>(c))) : std::max(first, c); break;
            default: v = first; break;
        }
        set_reg(s, rd, v);
        return;
    }
    if (name == "VMAD") {
        // (A * B + Rc) in 64 bits (a negated Rc for mode 1, a negated product for mode 2, plus one for mode 3), shifted right by 7 or 15 (scale 1 or 2); the low 32 bits
        u32 x, y;
        bool sa, sb;
        video_operands(s, w, x, y, sa, sb);
        const u64 a64 = sa ? static_cast<u64>(static_cast<s64>(static_cast<s32>(x))) : u64{x};
        const u64 b64 = sb ? static_cast<u64>(static_cast<s64>(static_cast<s32>(y))) : u64{y};
        u64 product = a64 * b64;
        u32 c = reg(s, static_cast<u32>(field(w, 39, 8)));
        const u32 mode = static_cast<u32>(field(w, 53, 2));
        if (mode == 1) c = 0u - c;
        if (mode == 2) product = 0 - product;
        u64 sum = product + c;
        if (mode == 3) sum += 1;
        const u32 scale = static_cast<u32>(field(w, 51, 2));
        if (scale == 1) sum = static_cast<u64>(static_cast<s64>(sum) >> 7);
        if (scale == 2) sum = static_cast<u64>(static_cast<s64>(sum) >> 15);
        set_reg(s, rd, static_cast<u32>(sum));
        return;
    }
    if (name == "VSETP") {
        u32 x, y;
        bool sa, sb;
        video_operands(s, w, x, y, sa, sb);
        const bool c = icompare(static_cast<u32>(field(w, 43, 2)) | (fl(47) ? 4u : 0u), sa, x, y);
        const bool pc = pred(s, static_cast<u32>(field(w, 39, 3)), fl(42));
        const u32 bop_code = static_cast<u32>(field(w, 45, 2));
        set_pred(s, static_cast<u32>(field(w, 3, 3)), bop(bop_code, c, pc));
        set_pred(s, static_cast<u32>(field(w, 0, 3)), bop(bop_code, !c, pc));
        return;
    }
    if (name == "R2P") {
        const u32 value = a >> (field(w, 41, 2) * 8);
        const u32 mask = operand_b(s, w, form);
        for (u32 k = 0; k < 7; ++k)
            if (mask & (1u << k)) s.p[k] = ((value >> k) & 1) != 0;
        return;
    }
    if (name == "XMAD") {
        const bool cb = form == 4;  // the constant form (envytools gm107.c): mode 50..51, B.H1 52, extend 54, PSL 55, MRG 56 (until M4f.2 read with the register form's layout)
        const u32 mode = static_cast<u32>(field(w, 50, cb ? 2 : 3));
        const bool psl = fl(cb ? 55 : 36), mrg = fl(cb ? 56 : 37), ext = fl(cb ? 54 : 38);
        const bool sa = fl(48), sb = fl(49);
        u32 b, c = reg(s, static_cast<u32>(field(w, 39, 8)));
        unsigned b_hi_bit = 35;
        if (form == 2) b = static_cast<u32>(field(w, 20, 16));
        else if (cb) { b = s.cbuf[field(w, 20, 14) % kBankWords]; b_hi_bit = 52; }
        else b = reg(s, static_cast<u32>(field(w, 20, 8)));
        auto half = [](u32 v, bool hi, bool sg) -> s64 { const u32 h = hi ? (v >> 16) : (v & 0xFFFF); return sg ? static_cast<s64>(static_cast<s16>(h)) : static_cast<s64>(h); };
        const s64 x = half(a, fl(53), sa);
        const s64 y = form == 2 ? (sb ? static_cast<s64>(static_cast<s16>(b)) : static_cast<s64>(b)) : half(b, fl(b_hi_bit), sb);
        u32 product = static_cast<u32>(x * y);
        if (psl) product <<= 16;
        u32 addend = c;
        if (mode == 1) addend = c & 0xFFFF;
        else if (mode == 2) addend = c >> 16;
        else if (mode == 4) addend = c + (b << 16);
        const Carry sum = add3(product, addend, ext ? (s.cc[2] ? 1 : 0) : 0);
        u32 v = sum.value;
        if (mrg) v = ((b & 0xFFFF) << 16) | (v & 0xFFFF);
        set_reg(s, rd, v);
        if (fl(47)) write_cc_int(s, v, sum.carry, sum.overflow);
        return;
    }
}

// ---- generation ------------------------------------------------------------------------------------------------------------------------------------

struct Rng {
    std::mt19937_64 gen;
    explicit Rng(u64 seed) : gen(seed) {}
    u64 next() { return gen(); }
    u32 below(u32 n) { return static_cast<u32>(next() % n); }
    bool chance(u32 percent) { return below(100) < percent; }
    u64 bits(unsigned n) { return next() & ((u64{1} << n) - 1); }
};

u32 special_float(Rng& r) {
    static const u32 special[] = {0x00000000, 0x80000000, 0x3F800000, 0xBF800000, 0x3F000000, 0x40000000, 0x7F800000, 0xFF800000, 0x7FC00000, 0x00000001, 0x007FFFFF, 0x00800000, 0x7F7FFFFF,
                                  0x4F000000, 0xCF000000, 0x4B000000, 0x41200000, 0xC1200000, 0x3DCCCCCD, 0x437F0000};
    switch (r.below(4)) {
        case 0: return special[r.below(sizeof special / sizeof special[0])];
        case 1: return static_cast<u32>(r.next());
        default: {  // an ordinary float: random exponent near 0, random mantissa and sign
            const u32 exponent = 127 - 12 + r.below(26);
            return (static_cast<u32>(r.below(2)) << 31) | (exponent << 23) | static_cast<u32>(r.bits(23));
        }
    }
}
u32 special_int(Rng& r) {
    static const u32 special[] = {0, 1, 0xFFFFFFFFu, 0x7FFFFFFFu, 0x80000000u, 0xFFFFu, 0x10000u, 0xFFFF0000u, 2, 31, 32, 33, 0x80u, 0xFFu, 0x100u};
    switch (r.below(3)) {
        case 0: return special[r.below(sizeof special / sizeof special[0])];
        case 1: return static_cast<u32>(r.next());
        default: return static_cast<u32>(r.bits(r.below(33)));
    }
}

// A form of a test: the mnemonic the evaluator knows, the decoder's op and form (for the opcode bits), what to randomize, and how the result is judged.
enum class Judge : u8 { Exact, FloatExact, FloatRounded, Mufu, MufuTrig, MufuLog, Sat, Half };
struct Spec {
    const char* eval_name;
    MxOp op;
    MxForm form;
    int form_code;  // evaluate()'s form: 0 reg, 1 cbuf, 2 imm20, 3 imm32 (3 also "rc" for FFMA), 4 "cr"
    Judge judge;
    bool float_inputs;
    std::function<u64(Rng&)> modifiers;  // the modifier bits of one word (bit positions of the layout the handler models)
    bool half_inputs = false;            // the registers hold pairs of halves
};

// A register of two halves: each lane an ordinary value, a special one (zero of either sign, one, the largest, infinity, NaN, the smallest normal, a denormal) or random bits.
u32 special_half(Rng& r) {
    static const u32 special[] = {0x0000, 0x8000, 0x3C00, 0xBC00, 0x3800, 0x4000, 0x7BFF, 0xFBFF, 0x7C00, 0xFC00, 0x7E00, 0x0400, 0x03FF, 0x0001, 0x8001, 0x5640, 0x3555};
    auto lane = [&]() -> u32 {
        switch (r.below(4)) {
            case 0: return special[r.below(sizeof special / sizeof special[0])];
            case 1: return static_cast<u32>(r.bits(16));
            default: return (static_cast<u32>(r.below(2)) << 15) | ((8 + r.below(14)) << 10) | static_cast<u32>(r.bits(10));
        }
    };
    return lane() | (lane() << 16);
}

u64 operand_bits(Rng& r, MxForm form) {
    auto rg = [&]() -> u64 { return r.chance(8) ? 255 : r.below(kRegs); };
    u64 w = 0;
    switch (form) {
        case MxForm::Reg: w |= rg() << 20; break;
        case MxForm::Cbuf: w |= (u64{r.below(kBankWords)} << 20) | (u64{kBank} << 34); break;
        case MxForm::Imm: w |= (r.bits(19) << 20) | (r.bits(1) << 56); break;
        case MxForm::Imm32: w |= r.bits(32) << 20; break;
        case MxForm::RegCbuf: w |= (u64{r.below(kBankWords)} << 20) | (u64{kBank} << 34) | (rg() << 39); break;
        case MxForm::CbufReg: w |= (u64{r.below(kBankWords)} << 20) | (u64{kBank} << 34) | (rg() << 39); break;
        default: break;
    }
    return w;
}

u64 pick(Rng& r, std::initializer_list<u64> values) { return *(values.begin() + r.below(static_cast<u32>(values.size()))); }
u64 flag(Rng& r, unsigned bit, u32 percent = 30) { return r.chance(percent) ? (u64{1} << bit) : 0; }

std::vector<Spec> make_specs() {
    std::vector<Spec> s;
    auto add = [&](const char* name, MxOp op, MxForm form, int code, Judge j, bool floats, std::function<u64(Rng&)> mods) { s.push_back({name, op, form, code, j, floats, std::move(mods)}); };
    const MxForm three[3] = {MxForm::Reg, MxForm::Cbuf, MxForm::Imm};
    const int three_code[3] = {0, 1, 2};
    for (int k = 0; k < 3; ++k) {
        add("FADD", MxOp::FADD, three[k], three_code[k], Judge::FloatExact, true, [](Rng& r) { return (r.bits(2) << 39) | flag(r, 44, 50) | flag(r, 45) | flag(r, 46) | flag(r, 48) | flag(r, 49) | flag(r, 50); });
        add("FMUL", MxOp::FMUL, three[k], three_code[k], Judge::FloatExact, true, [](Rng& r) {
            return (r.bits(2) << 39) | (u64{pick(r, {0, 0, 1, 2, 3, 4, 5, 6})} << 41) | (u64{pick(r, {0, 1, 2})} << 44) | flag(r, 48) | flag(r, 50);
        });
        add("FMNMX", MxOp::FMNMX, three[k], three_code[k], Judge::Sat, true, [](Rng& r) { return (r.bits(3) << 39) | flag(r, 42) | flag(r, 44, 50) | flag(r, 45) | flag(r, 46) | flag(r, 48) | flag(r, 49); });
        add("FSET", MxOp::FSET, three[k], three_code[k], Judge::Exact, true, [](Rng& r) {
            return (r.bits(3) << 39) | flag(r, 42) | flag(r, 43) | flag(r, 44) | (r.bits(2) % 3 << 45) | flag(r, 47, 10) | (r.bits(4) << 48) | flag(r, 52, 50) | flag(r, 53) | flag(r, 54) | flag(r, 55, 60);
        });
        add("FSETP", MxOp::FSETP, three[k], three_code[k], Judge::Exact, true, [](Rng& r) {
            return (r.bits(3) << 0) | (r.bits(3) << 3) | flag(r, 6) | flag(r, 7) | (r.bits(3) << 39) | flag(r, 42) | flag(r, 43) | flag(r, 44) | (r.bits(2) % 3 << 45) | flag(r, 47, 50) | (r.bits(4) << 48);
        });
        // The combinations a word can have (op_iadd declines the others): plain or one negation, with the extend or the saturation or neither, and the flags; or .PO alone. The two
        // cases a random draw of single bits hardly makes, .PO and the saturation of a negated A, get their share.
        add("IADD", MxOp::IADD, three[k], three_code[k], Judge::Exact, false, [](Rng& r) {
            const u64 sign = r.below(4);  // 0 none, 1 -B, 2 -A, 3 .PO
            if (sign == 3) return sign << 48;
            return (sign << 48) | flag(r, 47, 40) | pick(r, {0, u64{1} << 43, u64{1} << 50});
        });
        add("ISCADD", MxOp::ISCADD, three[k], three_code[k], Judge::Exact, false, [](Rng& r) {
            const u64 sign = r.below(4);
            return (r.bits(5) << 39) | (sign << 48) | (sign == 3 ? 0 : flag(r, 47, 20));
        });
        add("IMNMX", MxOp::IMNMX, three[k], three_code[k], Judge::Exact, false, [](Rng& r) { return (r.bits(3) << 39) | flag(r, 42) | flag(r, 48); });
        add("ISETP", MxOp::ISETP, three[k], three_code[k], Judge::Exact, false, [](Rng& r) {
            return (r.bits(3) << 0) | (r.bits(3) << 3) | (r.bits(3) << 39) | flag(r, 42) | flag(r, 43, 20) | (r.bits(2) % 3 << 45) | flag(r, 48) | (r.bits(3) << 49);
        });
        add("ISET", MxOp::ISET, three[k], three_code[k], Judge::Exact, false, [](Rng& r) {
            return (r.bits(3) << 39) | flag(r, 42) | flag(r, 43, 20) | flag(r, 44) | (r.bits(2) % 3 << 45) | flag(r, 47, 20) | flag(r, 48) | (r.bits(3) << 49);
        });
        add("SEL", MxOp::SEL, three[k], three_code[k], Judge::Exact, false, [](Rng& r) { return (r.bits(3) << 39) | flag(r, 42); });
        add("MOV", MxOp::MOV, three[k], three_code[k], Judge::Exact, false, [](Rng&) { return u64{0xF} << 39; });
        add("LOP", MxOp::LOP, three[k], three_code[k], Judge::Exact, false, [](Rng& r) { return flag(r, 39) | flag(r, 40) | (r.bits(2) << 41) | (u64{pick(r, {0, 1, 2, 3})} << 44) | flag(r, 47, 30) | (r.bits(3) << 48); });
        add("SHL", MxOp::SHL, three[k], three_code[k], Judge::Exact, false, [](Rng& r) { return flag(r, 39) | flag(r, 47, 20); });
        add("SHR", MxOp::SHR, three[k], three_code[k], Judge::Exact, false, [](Rng& r) { return flag(r, 39) | flag(r, 47, 20) | flag(r, 48); });
        add("BFE", MxOp::BFE, three[k], three_code[k], Judge::Exact, false, [](Rng& r) { return flag(r, 48); });
        add("POPC", MxOp::POPC, MxForm::Reg, 0, Judge::Exact, false, [](Rng& r) { return flag(r, 40); });
        add("FLO", MxOp::FLO, MxForm::Reg, 0, Judge::Exact, false, [](Rng& r) { return flag(r, 40, 20) | flag(r, 41) | flag(r, 48); });
        add("F2I", MxOp::F2I, three[k], three_code[k], Judge::Exact, true, [](Rng& r) { return (u64{r.below(3)} << 8) | (u64{2} << 10) | flag(r, 12, 60) | (r.bits(2) << 39) | flag(r, 44, 60) | flag(r, 45) | flag(r, 47, 10) | flag(r, 49); });
        add("I2F", MxOp::I2F, three[k], three_code[k], Judge::FloatExact, false, [](Rng& r) { return (u64{2} << 8) | (u64{r.below(3)} << 10) | flag(r, 13, 60) | (r.bits(2) << 39) | (r.bits(2) << 41) | flag(r, 45) | flag(r, 49); });
        add("I2I", MxOp::I2I, three[k], three_code[k], Judge::Exact, false, [](Rng& r) { return (u64{r.below(3)} << 8) | (u64{r.below(3)} << 10) | flag(r, 12) | flag(r, 13) | (r.bits(2) << 41) | flag(r, 45) | flag(r, 47, 10) | flag(r, 49) | flag(r, 50); });
        add("F2F", MxOp::F2F, three[k], three_code[k], Judge::FloatExact, true, [](Rng& r) { return (u64{2} << 8) | (u64{2} << 10) | (r.bits(2) << 39) | (r.chance(60) ? u64{1} << 42 : 0) | flag(r, 44, 60) | flag(r, 45) | flag(r, 49) | flag(r, 50); });
        add("RRO", MxOp::RRO, three[k], three_code[k], Judge::FloatExact, true, [](Rng& r) { return flag(r, 39) | flag(r, 45) | flag(r, 49); });
        add("R2P", MxOp::R2P, three[k], three_code[k], Judge::Exact, false, [](Rng& r) { return u64{r.below(4)} << 41; });
    }
    add("FADD32I", MxOp::FADD32I, MxForm::Imm32, 3, Judge::FloatExact, true, [](Rng& r) { return flag(r, 53) | flag(r, 54) | flag(r, 55, 60) | flag(r, 56) | flag(r, 57); });
    add("FMUL32I", MxOp::FMUL32I, MxForm::Imm32, 3, Judge::FloatExact, true, [](Rng& r) { return (u64{pick(r, {0, 1, 2})} << 53) | flag(r, 55); });
    add("IADD32I", MxOp::IADD32I, MxForm::Imm32, 3, Judge::Exact, false, [](Rng& r) { return flag(r, 52, 30) | pick(r, {0, u64{1} << 53, u64{1} << 54}) | flag(r, 56, 50); });
    add("LOP32I", MxOp::LOP32I, MxForm::Imm32, 3, Judge::Exact, false, [](Rng& r) { return flag(r, 52, 30) | (r.bits(2) << 53) | flag(r, 55) | flag(r, 56); });
    add("FFMA", MxOp::FFMA, MxForm::Reg, 0, Judge::FloatExact, true, [](Rng& r) { return flag(r, 48) | flag(r, 49) | flag(r, 50) | (r.bits(2) << 51) | (u64{pick(r, {0, 1, 2})} << 53); });
    add("FFMA", MxOp::FFMA, MxForm::Imm, 2, Judge::FloatExact, true, [](Rng& r) { return flag(r, 48) | flag(r, 49) | flag(r, 50) | (r.bits(2) << 51) | (u64{pick(r, {0, 1, 2})} << 53); });
    add("FFMA", MxOp::FFMA, MxForm::CbufReg, 4, Judge::FloatExact, true, [](Rng& r) { return flag(r, 48) | flag(r, 49) | flag(r, 50) | (r.bits(2) << 51) | (u64{pick(r, {0, 1, 2})} << 53); });
    add("FFMA", MxOp::FFMA, MxForm::RegCbuf, 3, Judge::FloatExact, true, [](Rng& r) { return flag(r, 48) | flag(r, 49) | flag(r, 50) | (r.bits(2) << 51) | (u64{pick(r, {0, 1, 2})} << 53); });
    add("ICMP", MxOp::ICMP, MxForm::Reg, 0, Judge::Exact, false, [](Rng& r) { return flag(r, 48) | (r.bits(3) << 49); });
    add("ICMP", MxOp::ICMP, MxForm::Imm, 2, Judge::Exact, false, [](Rng& r) { return flag(r, 48) | (r.bits(3) << 49); });
    add("ICMP", MxOp::ICMP, MxForm::CbufReg, 4, Judge::Exact, false, [](Rng& r) { return flag(r, 48) | (r.bits(3) << 49); });
    add("SHF_R", MxOp::SHF_R, MxForm::Imm, 2, Judge::Exact, false, [](Rng& r) { return (r.bits(8) << 39) | flag(r, 48) | flag(r, 50); });
    add("FCMP", MxOp::FCMP, MxForm::Reg, 0, Judge::Exact, true, [](Rng& r) { return flag(r, 47) | (r.bits(4) << 48); });
    add("FCMP", MxOp::FCMP, MxForm::CbufReg, 4, Judge::Exact, true, [](Rng& r) { return flag(r, 47) | (r.bits(4) << 48); });
    add("MOV32I", MxOp::MOV32I, MxForm::Imm32, 3, Judge::Exact, false, [](Rng&) { return u64{0xF} << 12; });
    add("LOP3", MxOp::LOP3, MxForm::Reg, 0, Judge::Exact, false, [](Rng& r) {
        const u64 mode = r.below(4), dest = mode == 0 ? 7 : r.below(8);  // a destination without a result mode is declined by the translator
        return (r.bits(8) << 28) | (mode << 36) | flag(r, 47, 20) | (dest << 48);
    });
    for (int k = 0; k < 3; ++k) add("LEA_LO", MxOp::LEA_LO, three[k], three_code[k], Judge::Exact, false, [](Rng& r) { return (r.bits(5) << 39) | (u64{7} << 48); });
    add("HADD2", MxOp::HADD2, MxForm::Reg, 0, Judge::Half, false, [](Rng& r) {
        return (r.bits(2) << 28) | flag(r, 30) | flag(r, 31) | flag(r, 32) | flag(r, 39) | flag(r, 43) | flag(r, 44) | (r.bits(2) << 47) | (r.bits(2) << 49);
    });
    add("HADD2", MxOp::HADD2, MxForm::Imm, 2, Judge::Half, false, [](Rng& r) { return flag(r, 39) | flag(r, 43) | flag(r, 44) | (r.bits(2) << 47) | (r.bits(2) << 49) | flag(r, 52); });
    add("HSETP2", MxOp::HSETP2, MxForm::Reg, 0, Judge::Exact, false, [](Rng& r) {
        return (r.bits(3) << 0) | (r.bits(3) << 3) | (r.bits(2) << 28) | flag(r, 30) | flag(r, 31) | (r.bits(4) << 35) | (r.bits(3) << 39) | flag(r, 42) | flag(r, 43) | flag(r, 44) | (u64{r.below(3)} << 45) |
               (r.bits(2) << 47) | flag(r, 49, 60);
    });
    s[s.size() - 3].half_inputs = s[s.size() - 2].half_inputs = s[s.size() - 1].half_inputs = true;
    for (int k : {0, 2}) add("IADD3", MxOp::IADD3, k == 0 ? MxForm::Reg : MxForm::Imm, k, Judge::Exact, false, [](Rng& r) { return flag(r, 49, 50) | flag(r, 50, 50) | flag(r, 51, 50); });
    add("SHF_L", MxOp::SHF_L, MxForm::Reg, 0, Judge::Exact, false, [](Rng& r) { return (r.bits(8) << 39) | flag(r, 50); });  // no .HI: an illegal encoding on a left shift
    add("SHF_R", MxOp::SHF_R, MxForm::Reg, 0, Judge::Exact, false, [](Rng& r) { return (r.bits(8) << 39) | flag(r, 48) | flag(r, 50); });
    add("SHF_L", MxOp::SHF_L, MxForm::Imm, 2, Judge::Exact, false, [](Rng& r) { return (r.bits(8) << 39) | flag(r, 50); });
    add("XMAD", MxOp::XMAD, MxForm::Reg, 0, Judge::Exact, false, [](Rng& r) {
        return flag(r, 35) | flag(r, 36) | flag(r, 37) | flag(r, 38, 15) | flag(r, 47, 20) | flag(r, 48) | flag(r, 49) | (u64{pick(r, {0, 1, 2, 4})} << 50) | flag(r, 53);
    });
    add("XMAD", MxOp::XMAD, MxForm::Imm, 2, Judge::Exact, false, [](Rng& r) { return flag(r, 36) | flag(r, 37) | flag(r, 38, 15) | flag(r, 47, 20) | flag(r, 48) | flag(r, 49) | (u64{pick(r, {0, 1, 2, 4})} << 50) | flag(r, 53); });
    add("XMAD", MxOp::XMAD, MxForm::CbufReg, 4, Judge::Exact, false,
        [](Rng& r) { return flag(r, 47, 20) | flag(r, 48) | flag(r, 49) | (u64{pick(r, {0, 1, 2})} << 50) | flag(r, 52) | flag(r, 53) | flag(r, 54, 15) | flag(r, 55) | flag(r, 56); });
    add("PSETP", MxOp::PSETP, MxForm::None, -1, Judge::Exact, false, [](Rng& r) {
        return (r.bits(3) << 0) | (r.bits(3) << 3) | (r.bits(3) << 12) | flag(r, 15) | (u64{r.below(3)} << 24) | (r.bits(3) << 29) | flag(r, 32) | (r.bits(3) << 39) | flag(r, 42) | (u64{r.below(3)} << 45);
    });
    add("PSET", MxOp::PSET, MxForm::None, -1, Judge::Exact, false, [](Rng& r) {
        return (r.bits(3) << 12) | flag(r, 15) | (u64{r.below(3)} << 24) | (r.bits(3) << 29) | flag(r, 32) | (r.bits(3) << 39) | flag(r, 42) | flag(r, 44) | (u64{r.below(3)} << 45) | flag(r, 47, 20);
    });
    add("CSETP", MxOp::CSETP, MxForm::None, -1, Judge::Exact, false, [](Rng& r) { return (r.bits(3) << 0) | (r.bits(3) << 3) | (u64{r.below(24)} << 8) | (r.bits(3) << 39) | flag(r, 42) | (u64{r.below(3)} << 45); });
    // The video forms: A's selector (36..38, never 7) and the sign of both operands (48, 49: the translator declines mixed signedness), B a register with its selector
    // (bit 50 set: Rb at 20, selector 28..30) or a 16-bit immediate, and for VMNMX and VMAD the third register at 39.
    auto video = [](Rng& r, bool with_rc) -> u64 {
        u64 w = r.chance(50) ? (u64{3} << 48) : 0;
        w |= u64{r.below(7)} << 36;
        if (with_rc) w |= u64{r.chance(8) ? 255 : r.below(kRegs)} << 39;
        if (r.chance(70)) w |= (u64{1} << 50) | (u64{r.chance(8) ? 255 : r.below(kRegs)} << 20) | (u64{r.below(7)} << 28);
        else w |= r.bits(16) << 20;
        return w;
    };
    add("VMNMX", MxOp::VMNMX, MxForm::None, -1, Judge::Exact, false, [video](Rng& r) { return video(r, true) | (u64{r.below(8)} << 51) | flag(r, 54) | flag(r, 56); });
    add("VMAD", MxOp::VMAD, MxForm::None, -1, Judge::Exact, false, [video](Rng& r) { return video(r, true) | (u64{r.below(3)} << 51) | (u64{r.below(4)} << 53); });
    add("VSETP", MxOp::VSETP, MxForm::None, -1, Judge::Exact, false, [video](Rng& r) {
        return video(r, false) | (r.bits(3) << 0) | (r.bits(3) << 3) | (r.bits(3) << 39) | flag(r, 42) | (u64{r.below(4)} << 43) | (u64{r.below(3)} << 45) | flag(r, 47);
    });
    for (u32 fn : {0u, 1u, 2u, 3u, 4u, 5u, 8u}) {
        s.push_back({"MUFU", MxOp::MUFU, MxForm::None, -1, fn < 2 ? Judge::MufuTrig : (fn == 3 ? Judge::MufuLog : Judge::Mufu), true, [fn](Rng& r) { return (u64{fn} << 20) | flag(r, 46) | flag(r, 48) | flag(r, 50, 10); }});
    }
    return s;
}

u16 opcode_value(MxOp op, MxForm form) {
    for (const MxEncoding& e : mx_encodings())
        if (e.op == op && e.form == form) return e.value;
    return 0;
}

// Ulp distance between two finite floats on the ordered-integer line.
s64 ordered(u32 v) { return (v & 0x80000000u) ? -static_cast<s64>(v & 0x7FFFFFFFu) : static_cast<s64>(v); }

struct Verdict {
    bool ok = true;
    std::string text;
};

bool float_close(u32 gpu, u32 ref, Judge judge, u32 mode_hint) {
    if (gpu == ref) return true;
    const float g = as_f(gpu), r = as_f(ref);
    if (std::isnan(g) && std::isnan(r)) return true;
    if (std::isnan(g) || std::isnan(r)) return false;
    if ((gpu & 0x7FFFFFFFu) == 0 && (ref & 0x7FFFFFFFu) == 0) return true;  // the sign of a zero
    if ((gpu & 0x7F800000u) == 0 && (ref & 0x7F800000u) == 0) return true;  // both denormal or zero: the device may flush where the word has no .FTZ
    // A directed rounding whose exact result is a hair below the smallest normal float: the emulation (from the residual of the operation, which the device flushes when it is below
    // the smallest denormal) answers the smallest normal where the exact rounding is the largest denormal, which .FTZ turns into zero. One ulp away, before the flush.
    if (mode_hint != 0 && (ref & 0x7F800000u) == 0 && (gpu & 0x7FFFFFFFu) == 0x00800000u) return true;
    if (judge == Judge::MufuTrig) return std::fabs(g - r) <= 1e-4f;
    const s64 distance = std::llabs(ordered(gpu) - ordered(ref));
    if (judge == Judge::MufuLog) return distance <= 8 || std::fabs(g - r) <= 4.8e-7f;  // log2 near 1 is accurate in absolute terms (2^-21), not in ulps
    if (judge == Judge::Mufu) return distance <= 8;
    return distance <= static_cast<s64>(mode_hint);
}

// Two halves of a register: each lane equal, both NaN, or both zero or denormal (the sign of a zero and the flush of a denormal are not fixed by the word).
bool half_pair_close(u32 gpu, u32 ref) {
    for (int lane = 0; lane < 2; ++lane) {
        const u32 g = (gpu >> (lane * 16)) & 0xFFFF, r = (ref >> (lane * 16)) & 0xFFFF;
        if (g == r) continue;
        if ((g & 0x7C00) == 0x7C00 && (g & 0x3FF) != 0 && (r & 0x7C00) == 0x7C00 && (r & 0x3FF) != 0) continue;
        if ((g & 0x7C00) == 0 && (r & 0x7C00) == 0) continue;
        return false;
    }
    return true;
}

}  // namespace

int command_shader_check_alu(const InstallPaths&, const ShaderOptions& options, JsonWriter& result) {
    using Clock = std::chrono::steady_clock;
    const auto started = Clock::now();
    CheckGpu gpu;
    const std::vector<Spec> specs = make_specs();
    struct Tally {
        u64 cases = 0, mismatches = 0, translate_failures = 0, driver_failures = 0, modules = 0, flush_only = 0;
        std::string example;
        std::string unsupported;
    };
    std::map<std::string, Tally> by_form;
    u64 total_cases = 0, total_mismatches = 0, total_unsupported = 0, total_driver = 0, total_flush_only = 0;
    Rng rng(0x5EEDF00D);
    for (const Spec& spec : specs) {
        const std::string form_name = std::format("{}.{}", spec.eval_name, mx_form_name(spec.form));
        std::string display_name = form_name;
        if (spec.op == MxOp::MUFU) display_name = std::format("MUFU.fn{}", static_cast<u32>(spec.modifiers(rng) >> 20 & 15));
        if (spec.op == MxOp::FFMA) display_name += spec.form_code == 4 ? "(cr)" : spec.form_code == 3 ? "(rc)" : "";
        if (!options.only.empty() && display_name.find(options.only) == std::string::npos) continue;
        Tally& tally = by_form[display_name];
        const u16 opcode = opcode_value(spec.op, spec.form);
        for (u32 module = 0; module < kModules; ++module) {
            // one word: opcode, guard (mostly always), registers, operands, modifiers
            u64 word = u64{opcode} << 48;
            const bool guarded = rng.chance(12);
            word |= (guarded ? rng.bits(3) : 7) << 16;
            if (guarded) word |= rng.bits(1) << 19;
            auto rg = [&]() -> u64 { return rng.chance(8) ? 255 : rng.below(kRegs); };
            word |= rg() | (rg() << 8);
            if (spec.form != MxForm::None) word |= operand_bits(rng, spec.form);
            // three-source ops and XMAD keep their third register in 39..46, which operand_bits fills only for the mixed forms
            if (spec.op == MxOp::FFMA || spec.op == MxOp::XMAD || spec.op == MxOp::ICMP || spec.op == MxOp::FCMP || spec.op == MxOp::IADD3 || spec.op == MxOp::SHF_L || spec.op == MxOp::SHF_R) {
                if (spec.form == MxForm::Reg || spec.form == MxForm::Imm || spec.form == MxForm::Cbuf) word &= ~(u64{0xFF} << 39);
                if (spec.op != MxOp::SHF_L && spec.op != MxOp::SHF_R) word |= rg() << 39;
            }
            // the conversions have no Ra: bits 8 to 13 hold their formats; XMAD's immediate form has a 16-bit immediate and no bit 56
            if (spec.op == MxOp::F2F || spec.op == MxOp::F2I || spec.op == MxOp::I2F || spec.op == MxOp::I2I) word &= ~(u64{0xFF} << 8);
            if (spec.op == MxOp::XMAD && spec.form == MxForm::Imm) word &= ~(u64{1} << 56) & ~(u64{7} << 36);
            // SHF's immediate is 6 bits: the type is at 37 and 38, inside the others' 20-bit field, and only type 0 is translated (the declined words below)
            if ((spec.op == MxOp::SHF_L || spec.op == MxOp::SHF_R) && spec.form == MxForm::Imm) word &= ~(((u64{1} << 13) - 1) << 26) & ~(u64{1} << 56);
            if (spec.op == MxOp::HSETP2) word &= ~u64{0xFF};  // predicate destinations are encoded by modifiers
            if (spec.op == MxOp::CSETP) word &= ~(u64{0xFF} << 8);  // the condition code is at 8..12, not a register
            word |= spec.modifiers(rng);
            if (spec.op == MxOp::SHF_L || spec.op == MxOp::SHF_R) {
                word &= ~(u64{0xFF} << 39);
                word |= rg() << 39;
            }
            // the words of one module: this instruction alone (the carry chain forms run as the test's own two instructions below)
            ShaderStage stage;
            stage.kind = ShaderKind::Compute;
            stage.code.insts.push_back(mx_decode(word, 8));
            stage.code.insts.push_back(mx_decode(0xE30000000007000Full, 16));  // EXIT
            TranslateOptions topt;
            topt.alu_test = true;
            topt.test_register_count = kRegs;
            const TranslateResult tr = translate_shader(stage, topt);
            ++tally.modules;
            if (!tr.ok) {
                ++tally.translate_failures;
                ++total_unsupported;
                if (tally.unsupported.empty() && !tr.iface.unsupported.empty()) tally.unsupported = tr.iface.unsupported[0].what;
                continue;
            }
            // inputs
            std::vector<State> states(kCases);
            u32* mapped = gpu.test_words();
            for (u32 c = 0; c < kCases; ++c) {
                State& s = states[c];
                for (u32 r = 0; r < kRegs; ++r) s.r[r] = spec.half_inputs ? special_half(rng) : (spec.float_inputs ? special_float(rng) : special_int(rng));
                if (!spec.float_inputs && !spec.half_inputs && rng.chance(20)) s.r[rng.below(kRegs)] = special_float(rng);
                if (spec.op == MxOp::MUFU) {
                    const u32 fn = static_cast<u32>(field(word, 20, 4));
                    for (u32 r = 0; r < kRegs; ++r) {
                        float f = std::fabs(as_f(s.r[r]));
                        if (std::isnan(f) || std::isinf(f)) f = 1.5f;
                        if (fn < 2) f = std::fmod(f, 4.0f) * (rng.below(2) ? 1 : -1);
                        else if (fn == 2 || fn == 3) f = std::fmod(f, 30.0f) + (fn == 3 ? 0.001f : 0.0f);
                        s.r[r] = as_u(f);
                    }
                }
                for (u32 p = 0; p < 7; ++p) s.p[p] = rng.below(2);
                for (u32 f = 0; f < 4; ++f) s.cc[f] = rng.below(2);
                for (u32 k = 0; k < kBankWords; ++k) s.cbuf[k] = spec.half_inputs ? special_half(rng) : (spec.float_inputs ? special_float(rng) : special_int(rng));
            }
            // one bank for the whole dispatch: the cases share it, so every case uses case 0's bank contents
            for (u32 c = 1; c < kCases; ++c) std::memcpy(states[c].cbuf, states[0].cbuf, sizeof states[0].cbuf);
            std::memcpy(gpu.bank_words(kBank), states[0].cbuf, sizeof states[0].cbuf);
            for (u32 c = 0; c < kCases; ++c) {
                u32* at = mapped + u64{c} * kStride;
                for (u32 r = 0; r < kRegs; ++r) at[r] = states[c].r[r];
                for (u32 p = 0; p < 7; ++p) at[kRegs + p] = states[c].p[p];
                for (u32 f = 0; f < 4; ++f) at[kRegs + 7 + f] = states[c].cc[f];
            }
            std::string error;
            if (!gpu.run(tr.spirv, kCases / 32, error)) {
                ++tally.driver_failures;
                ++total_driver;
                if (tally.unsupported.empty()) tally.unsupported = error;
                continue;
            }
            const u32 rd = static_cast<u32>(field(word, 0, 8));
            // The first difference between the GPU's state and an expected one, or "" when they agree within the bounds.
            auto difference = [&](const u32* at, const State& input, const State& expected, bool tiny_operand) -> std::string {
                for (u32 r = 0; r < kRegs; ++r) {
                    const bool is_dst = r == rd;
                    bool close;
                    u32 hint = 0;
                    // Directed rounding (RM, RP, RZ) is emulated from the exact residual of the operation, which is a float that underflows on this device when the result or an operand
                    // is tiny (below about 2^-100): the result may then be the nearest one, 1 ulp away. A fused multiply-add's residual is only within one unit of the exact one anyway.
                    const bool tiny = ((expected.r[r] >> 23) & 0xFF) < 27 || tiny_operand;
                    if ((spec.op == MxOp::FADD || spec.op == MxOp::FMUL) && field(word, 39, 2) != 0 && tiny) hint = 1;
                    if (spec.op == MxOp::FFMA && field(word, 51, 2) != 0) hint = 1;
                    if (is_dst && spec.judge == Judge::Half) close = field(word, 49, 2) == 1 ? float_close(at[r], expected.r[r], Judge::FloatExact, 0) : half_pair_close(at[r], expected.r[r]);
                    else if (is_dst && (spec.judge == Judge::FloatExact || spec.judge == Judge::Mufu || spec.judge == Judge::MufuTrig || spec.judge == Judge::MufuLog || spec.judge == Judge::Sat))
                        close = float_close(at[r], expected.r[r], spec.judge, hint);
                    else close = at[r] == expected.r[r];
                    if (!close)
                        return std::format("R{}: gpu 0x{:08x}, expected 0x{:08x}; inputs R0-R7 = {:08x} {:08x} {:08x} {:08x} {:08x} {:08x} {:08x} {:08x}", r, at[r], expected.r[r], input.r[0], input.r[1], input.r[2], input.r[3],
                                           input.r[4], input.r[5], input.r[6], input.r[7]);
                }
                for (u32 p = 0; p < 7; ++p)
                    if ((at[kRegs + p] != 0) != expected.p[p]) return std::format("P{}: gpu {}, expected {}", p, at[kRegs + p] != 0, expected.p[p]);
                // the Z and S flags follow the result: where a float result was accepted without being bit-identical (the sign of a zero or a NaN, a denormal or a flushed one),
                // they may differ with it
                const bool inexact = spec.judge != Judge::Exact && at[rd < kRegs ? rd : 0] != expected.r[rd < kRegs ? rd : 0];
                for (u32 f = 0; f < 4; ++f) {
                    if (inexact && f < 2) continue;
                    if ((at[kRegs + 7 + f] != 0) != expected.cc[f]) return std::format("flag {}: gpu {}, expected {}", "ZSCO"[f], at[kRegs + 7 + f] != 0, expected.cc[f]);
                }
                return {};
            };
            for (u32 c = 0; c < kCases; ++c) {
                State expected = states[c], flushed = states[c];
                g_flush_all = false;
                g_tiny_operand = false;
                evaluate(word, spec.eval_name, spec.form_code, expected);
                const bool tiny_operand = g_tiny_operand;
                g_flush_all = true;
                g_tiny_operand = false;
                evaluate(word, spec.eval_name, spec.form_code, flushed);
                const bool tiny_flushed = g_tiny_operand;
                g_flush_all = false;
                const u32* at = mapped + u64{c} * kStride;
                ++tally.cases;
                ++total_cases;
                const std::string why = difference(at, states[c], expected, tiny_operand);
                if (why.empty()) continue;
                if (difference(at, states[c], flushed, tiny_flushed).empty()) {  // the device's flush-everywhere behaviour (see g_flush_all)
                    ++tally.flush_only;
                    ++total_flush_only;
                    continue;
                }
                ++tally.mismatches;
                ++total_mismatches;
                if (tally.example.empty()) tally.example = std::format("word 0x{:016x}: {}", word, why);
            }
        }
    }

    // Forms the translator must decline rather than guess: the flags of a float result (they cannot say a NaN from a number), the condition codes 24 to 31 of CSETP, SHF's flags and
    // 64-bit types (in the immediate form the type lies where the other ops have the top of their immediate), and the sums whose modifiers no public description combines.
    u64 declined_checked = 0, declined_accepted = 0;
    std::string first_accepted;
    {
        struct Case {
            MxOp op;
            MxForm form;
            u64 extra;
        };
        std::vector<Case> cases = {{MxOp::FADD, MxForm::Reg, u64{1} << 47}, {MxOp::FMUL, MxForm::Reg, u64{1} << 47}, {MxOp::FFMA, MxForm::Reg, u64{1} << 47}, {MxOp::FMNMX, MxForm::Reg, u64{1} << 47},
                                   {MxOp::F2F, MxForm::Reg, (u64{2} << 8) | (u64{2} << 10) | (u64{1} << 47)}, {MxOp::I2F, MxForm::Reg, (u64{2} << 8) | (u64{1} << 47)},
                                   {MxOp::FADD32I, MxForm::Imm32, u64{1} << 52}, {MxOp::FMUL32I, MxForm::Imm32, u64{1} << 52}};
        for (u64 code = 24; code < 32; ++code) cases.push_back({MxOp::CSETP, MxForm::None, code << 8});
        for (const MxOp op : {MxOp::SHF_L, MxOp::SHF_R})
            for (const MxForm form : {MxForm::Reg, MxForm::Imm})
                for (const u64 bits : {u64{2} << 37, u64{3} << 37, u64{1} << 47}) cases.push_back({op, form, bits | (u64{4} << 20)});  // .U64, .S64, .CC
        const u64 po = u64{3} << 48;
        for (const u64 bits : {po | (u64{1} << 43), po | (u64{1} << 50), po | (u64{1} << 47), (u64{1} << 43) | (u64{1} << 50)}) cases.push_back({MxOp::IADD, MxForm::Reg, bits});  // .PO.X, .PO.SAT, .PO.CC, .X.SAT
        cases.push_back({MxOp::ISCADD, MxForm::Reg, po | (u64{1} << 47)});
        cases.push_back({MxOp::IADD32I, MxForm::Imm32, (u64{1} << 53) | (u64{1} << 54)});
        for (const Case& c : cases) {
            ShaderStage stage;
            stage.kind = ShaderKind::Compute;
            stage.code.insts.push_back(mx_decode((u64{opcode_value(c.op, c.form)} << 48) | (u64{7} << 16) | 0x01 | (c.form == MxForm::Reg ? u64{2} << 20 : 0) | c.extra, 8));
            stage.code.insts.push_back(mx_decode(0xE30000000007000Full, 16));
            TranslateOptions topt;
            topt.alu_test = true;
            topt.test_register_count = kRegs;
            ++declined_checked;
            if (translate_shader(stage, topt).ok && declined_accepted++ == 0) first_accepted = std::format("{} 0x{:016x}", shader_op_name(stage.code.insts[0]), stage.code.insts[0].word);
        }
        total_mismatches += declined_accepted;
    }

    const bool ok = total_cases != 0 && total_mismatches == 0 && total_driver == 0 && total_unsupported == 0;
    result.field("mode", "check_alu").field("ok", ok);
    result.field("declined_forms_checked", declined_checked).field("declined_forms_accepted_wrongly", declined_accepted);
    if (!first_accepted.empty()) result.field("first_accepted_wrongly", first_accepted);
    result.field("forms_tested", by_form.size()).field("cases_compared", total_cases).field("mismatching_cases", total_mismatches).field("modules_the_translator_declined", total_unsupported).field("modules_the_driver_refused", total_driver);
    result.field("cases_matching_only_the_device_flush_behaviour", total_flush_only);
    result.field("seconds", std::chrono::duration<double>(Clock::now() - started).count());
    result.key("float_bounds").begin_object();
    result.field("fadd_fmul_ffma_fmnmx_fset_fcmp_conversions", "exact (a zero of either sign, any NaN and a pair of denormal or zero results match each other)");
    result.field("denormals", "an instruction without .FTZ may match the flush-everywhere behaviour of the device instead (shaderDenormPreserveFloat32 is false): counted in cases_matching_only_the_device_flush_behaviour");
    result.field("ffma_and_i2f_directed_rounding", "1 ulp (and the smallest normal where the exact rounding is the largest denormal, which .FTZ flushes)").field("mufu_ex2_rcp_rsq_sqrt", "8 ulp").field("mufu_lg2", "8 ulp or 4.8e-7 absolute").field("mufu_sin_cos", "absolute 1e-4 for arguments up to 4 revolutions");
    result.field("half_precision", "each lane equal, both NaN, or both zero or denormal").end_object();
    result.key("forms").begin_array();
    for (const auto& [name, t] : by_form) {
        result.begin_object().field("form", name).field("cases", t.cases).field("modules", t.modules).field("mismatches", t.mismatches).field("device_flush_only", t.flush_only).field("translate_declined", t.translate_failures).field("driver_refused", t.driver_failures);
        if (!t.example.empty()) result.field("first_mismatch", t.example);
        if (!t.unsupported.empty()) result.field("declined_because", t.unsupported);
        result.end_object();
    }
    result.end_array();
    std::println(stderr, "shader check-alu: {} forms, {} cases, {} mismatches ({} matched only the device's flush behaviour), {} modules declined by the translator, {} refused by the driver", by_form.size(), total_cases,
                 total_mismatches, total_flush_only, total_unsupported, total_driver);
    return ok ? 0 : 1;
}

}  // namespace ttyd
