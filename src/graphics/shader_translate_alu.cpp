// The arithmetic of the translator: Maxwell's float, conversion, integer, logic, shift, bitfield, move and predicate instructions as SPIR-V (shader_translate.h).
//
// Layouts (bit positions of the 64-bit word) are those of the public descriptions of the Maxwell ISA and are checked against the game's own words:
// `ttyd-tool shader --survey` prints which bits each form's words use, and an instruction with a bit set that its handler does not model is recorded as
// unsupported (Tx::bits_ok) instead of being translated wrongly. Where a layout is a reading and not a certainty, the comment says so.
//
// Exactness. Integer, logic, shift, bitfield and predicate results are exact. FADD, FMUL and FFMA round to nearest even natively; the other rounding modes are
// emulated from the exact residual of the operation (within one ulp for FFMA). The game's shaders are compiled with .FTZ everywhere (the survey shows the flag
// always set), so denormals are flushed where the flag says; without the flag the device's own float behaviour applies (this device preserves them or not
// as the driver chooses: shader --check-alu reports what it does). MUFU is the device's own transcendental, not Maxwell's.

#include <GLSL.std.450.h>

#include <bit>
#include <cmath>
#include <cstring>
#include <format>

#include "graphics/shader_translate_internal.h"

namespace ttyd {

namespace {

constexpr unsigned kNoBit = 64;  // "this form has no such flag": never reaches mx_bits or a shift (bit() and flag() treat it as absent)
constexpr u64 bit(unsigned n) { return n >= 64 ? 0 : u64{1} << n; }
constexpr u64 span(unsigned lo, unsigned n) { return ((u64{1} << n) - 1) << lo; }
bool flag(const MxInst& i, unsigned n) { return n < 64 && mx_bits(i.word, n, 1) != 0; }

// The bits that hold B (and, in the mixed forms, the third source) of a form.
u64 operand_mask(MxForm form) {
    switch (form) {
        case MxForm::Reg: return span(20, 8);
        case MxForm::Cbuf: return span(20, 19);
        case MxForm::Imm: return span(20, 19) | bit(56);
        case MxForm::Imm32: return span(20, 32);
        case MxForm::RegCbuf:
        case MxForm::CbufReg: return span(20, 19) | span(39, 8);
        default: return 0;
    }
}

// B of the form, with the 20-bit immediate read as a float's top bits when `float_imm` says so.
u32 operand_b(Tx& t, const MxInst& i, bool float_imm) {
    if (i.form == MxForm::Imm && float_imm) return t.cu(i.imm20_float_bits());
    return t.src_b_u32();
}

struct Srcs {
    u32 a, b, c;
};
// The three sources of the three-source forms: A the register at 8; B and C by form (Reg: B at 20, C at 39; Cbuf "cr": B the constant, C at 39; RegCbuf "rc": B at 39,
// C the constant; Imm: B the immediate, C at 39; Imm32: B the 32-bit immediate, C the destination register).
Srcs srcs3(Tx& t, const MxInst& i, bool float_imm) {
    Srcs s{};
    s.a = t.ld_reg(i.ra());
    switch (i.form) {
        case MxForm::RegCbuf:
            s.b = t.ld_reg(i.rc());
            s.c = t.cbuf_word(i.cbuf_bank(), i.cbuf_offset());
            break;
        case MxForm::Imm32:
            s.b = t.cu(i.imm32());
            s.c = t.ld_reg(i.rd());
            break;
        default:
            s.b = operand_b(t, i, float_imm);
            s.c = t.ld_reg(i.rc());
            break;
    }
    return s;
}

// ---- floats ------------------------------------------------------------------------------------------------------------------------------------

u32 fin(Tx& t, u32 f, bool neg, bool abs, bool ftz) {
    if (ftz) f = t.ftz(f);
    if (abs) f = t.fabs_(f);
    if (neg) f = t.fneg(f);
    return f;
}

// A register operand: its flush is skipped where the register holds a flushed value already (Tx::reg_flushed).
u32 fin_reg(Tx& t, u32 reg, bool neg, bool abs, bool ftz) {
    u32 f = t.ld_reg_f(reg);
    const bool known = t.tracking() && reg < kMxRZ && t.reg_flushed[reg];
    if (ftz && !known) f = t.ftz(f);  // (RZ is a constant: folded)
    if (abs) f = t.fabs_(f);
    if (neg) f = t.fneg(f);
    return f;
}

// B of the forms: a register (tracked), or a constant or immediate (folded at translation time when its value is known, else flushed).
u32 fin_b(Tx& t, const MxInst& i, bool neg, bool abs, bool ftz) {
    if (i.form == MxForm::Reg) return fin_reg(t, i.rb(), neg, abs, ftz);
    return fin(t, t.bits_to_f(operand_b(t, i, true)), neg, abs, ftz);
}

void write_f(Tx& t, const MxInst& i, u32 f, bool ftz, bool sat, bool cc) {
    if (ftz) f = t.ftz(f);
    if (sat) f = t.fsat(f);
    t.st_reg_f(i.rd(), f);
    if (ftz) t.set_flushed(i.rd());
    // A flag set from a float result cannot say whether the result was a NaN (Tx::cc_test): not modelled, and the game has no such word.
    if (cc) t.note_unsupported(shader_op_name(i) + ".CC (flags from a float result)");
}

}  // namespace

// .FTZ: a magnitude below the smallest normal float becomes a zero of the same sign (f * 0.0 is that for a finite f; NaN and infinity are not below it). A value known to be
// flushed already (a normal or zero constant, or the result of this function) is returned as it is, and a constant that is denormal is folded to its zero.
u32 Tx::ftz(u32 f) {
    if (tracking()) {
        if (flushed_f.count(f)) return f;
        if (const auto it = float_const.find(f); it != float_const.end()) {
            const u32 bits = it->second;
            return (bits & 0x7F800000u) != 0 || (bits & 0x7FFFFFFFu) == 0 ? f : cf(std::bit_cast<float>(bits & 0x80000000u));
        }
    }
    const u32 small = m.op(spv::Op::OpFOrdLessThan, t_bool, {fabs_(f), cf(1.17549435e-38f)});
    const u32 signed_zero = m.op(spv::Op::OpFMul, t_f32, {f, f_zero});
    if (options.draw_formats) {
        ftz_operations.push_back(small);
        ftz_operations.push_back(signed_zero);
    }
    const u32 result = selb_f(small, signed_zero, f);
    if (tracking()) flushed_f.insert(result);
    return result;
}

// Saturate: NaN is 0 as on Maxwell. GLSL.std.450's NClamp says so too (NMax(NaN, 0) is 0), but the driver does not keep to it: one stage of the game (`--check-flow`) got 1.0 for the same
// NaN in its dispatcher form and 0 in its structured form, so the NaN is selected out explicitly and FClamp (defined for every other value) does the rest.
u32 Tx::fsat(u32 f) { return selb_f(m.op(spv::Op::OpIsNan, t_bool, {f}), f_zero, ext(GLSLstd450FClamp, t_f32, {f, f_zero, f_one})); }

// -x for a mode of 0 RN; the other modes correct the nearest result by one unit when the exact residual says the true value lies on the other side.
namespace {

// The result p of an operation with the exact residual `err` (exact = p + err), rounded as `mode` asks (1 toward -inf, 2 toward +inf, 3 toward zero).
u32 apply_direction(Tx& t, u32 p, u32 err, u32 mode, u32 finite_inputs) {
    const u32 bits = t.f_to_bits(p);
    const u32 negative = t.ine(t.and_(bits, t.c0x80000000), t.c0);
    const u32 up = t.m.op(spv::Op::OpFOrdGreaterThan, t.t_bool, {err, t.f_zero});
    const u32 down = t.m.op(spv::Op::OpFOrdLessThan, t.t_bool, {err, t.f_zero});
    const u32 finite = t.band(t.bnot(t.m.op(spv::Op::OpIsInf, t.t_bool, {p})), t.bnot(t.m.op(spv::Op::OpIsNan, t.t_bool, {p})));
    const u32 is_zero = t.ieq(t.and_(bits, t.c0x7FFFFFFF), t.c0);
    u32 want_up, want_down;
    if (mode == 2) {
        want_up = up;
        want_down = t.c_false;
    } else if (mode == 1) {
        want_up = t.c_false;
        want_down = down;
    } else {  // toward zero: the result moves toward zero when the residual has the other sign
        want_up = t.band(negative, up);
        want_down = t.band(t.bnot(negative), down);
    }
    // one unit up: a positive value's bits + 1, a negative value's bits - 1 (toward zero); down is the reverse; from zero the first denormal of either sign
    const u32 plus = t.iadd(bits, t.c1), minus = t.isub(bits, t.c1);
    const u32 up_bits = t.sel(is_zero, t.c1, t.sel(negative, minus, plus));
    const u32 down_bits = t.sel(is_zero, t.cu(0x80000001u), t.sel(negative, plus, minus));
    u32 out = bits;
    out = t.sel(t.band(finite, want_up), up_bits, out);
    out = t.sel(t.band(finite, want_down), down_bits, out);
    // an overflow of finite operands is infinity from the nearest rounding; a direction that points back to zero gives the largest finite value instead
    const u32 overflowed = t.band(t.m.op(spv::Op::OpIsInf, t.t_bool, {p}), finite_inputs);
    const u32 toward_zero = mode == 3 ? overflowed : (mode == 1 ? t.band(overflowed, t.bnot(negative)) : t.band(overflowed, negative));
    out = t.sel(toward_zero, t.or_(t.and_(bits, t.c0x80000000), t.cu(0x7F7FFFFFu)), out);
    return t.bits_to_f(out);
}

u32 not_inf(Tx& t, u32 f) { return t.bnot(t.m.op(spv::Op::OpIsInf, t.t_bool, {f})); }

}  // namespace

u32 Tx::round_fadd(u32 a, u32 b, u32 mode) {
    const u32 s = fadd(a, b);
    if (mode == 0) return s;
    const u32 bb = fsub(s, a);
    const u32 err = fadd(fsub(a, fsub(s, bb)), fsub(b, bb));  // TwoSum: the exact residual
    return apply_direction(*this, s, err, mode, band(not_inf(*this, a), not_inf(*this, b)));
}

u32 Tx::round_fmul(u32 a, u32 b, u32 mode, u32 finite_inputs) {
    const u32 p = fmul(a, b);
    if (mode == 0) return p;
    const u32 err = ffma(a, b, fneg(p));  // the exact residual of the product
    return apply_direction(*this, p, err, mode, finite_inputs ? finite_inputs : band(not_inf(*this, a), not_inf(*this, b)));
}

u32 Tx::round_ffma(u32 a, u32 b, u32 c, u32 mode) {
    const u32 r = ffma(a, b, c);
    if (mode == 0) return r;
    const u32 ph = fmul(a, b), pl = ffma(a, b, fneg(ph));
    const u32 sh = fadd(ph, c), bb = fsub(sh, ph);
    const u32 sl = fadd(fsub(ph, fsub(sh, bb)), fsub(c, bb));
    const u32 err = fadd(fadd(fsub(sh, r), sl), pl);  // within one unit of the exact residual
    return apply_direction(*this, r, err, mode, band(band(not_inf(*this, a), not_inf(*this, b)), not_inf(*this, c)));
}

namespace {

// FMZ: a product with a zero factor is zero (also with an infinite or NaN other factor).
u32 fmz_mul(Tx& t, u32 a, u32 b, u32 mode, bool fmz, u32 finite_inputs = 0) {
    if (!fmz) return t.round_fmul(a, b, mode, finite_inputs);
    const u32 either_zero = t.bor(t.m.op(spv::Op::OpFOrdEqual, t.t_bool, {a, t.f_zero}), t.m.op(spv::Op::OpFOrdEqual, t.t_bool, {b, t.f_zero}));
    const u32 sign = t.and_(t.xor_(t.f_to_bits(a), t.f_to_bits(b)), t.c0x80000000);
    return t.selb_f(either_zero, t.bits_to_f(sign), t.round_fmul(a, b, mode, finite_inputs));
}

// FMUL's post factor (bits 41..43): 0 none, 1 /2, 2 /4, 3 /8, 4 x8, 5 x4, 6 x2; 7 is not an encoding (envytools gm107.c; nouveau's emitter writes 7 - n for x 2^n and n for
// / 2^n). Until M4f.2 this was read the other way round (1 x2 ... 7 /2), in check-alu's evaluator too: about 28,000 of the game's FMUL words carry a factor.
u32 scale_factor(u32 code) {
    static const float f[8] = {1.0f, 0.5f, 0.25f, 0.125f, 8.0f, 4.0f, 2.0f, 1.0f};
    u32 bits;
    std::memcpy(&bits, &f[code & 7], 4);
    return bits;
}

void op_fadd(Tx& t, const MxInst& i) {
    const bool wide = i.op == MxOp::FADD32I;
    // Operand modifiers as envytools (gm107.c, MIT) lists them: A is negated by bit 48 and B by bit 45 (an `a - b` sets 45); before M4f.2 these two were swapped here and in
    // check-alu's evaluator alike, so every subtraction came out reversed and the check could not see it.
    unsigned neg_a = 48, abs_a = 46, neg_b = 45, abs_b = 49, sat = 50, ftz = 44, cc = 47;
    u64 mask;
    if (wide) {
        neg_a = 56; abs_a = 54; neg_b = 53; abs_b = 57; sat = kNoBit; ftz = 55; cc = 52;
        mask = operand_mask(i.form) | bit(neg_a) | bit(abs_a) | bit(neg_b) | bit(abs_b) | bit(ftz) | bit(cc);
    } else {
        mask = operand_mask(i.form) | span(39, 2) | bit(neg_a) | bit(abs_a) | bit(neg_b) | bit(abs_b) | bit(sat) | bit(ftz) | bit(cc);
    }
    if (!t.bits_ok(i, mask)) return;
    const bool f = flag(i, ftz);
    const u32 rnd = wide ? 0 : static_cast<u32>(mx_bits(i.word, 39, 2));
    const u32 a = fin_reg(t, i.ra(), flag(i, neg_a), flag(i, abs_a), f);
    const u32 b = fin_b(t, i, flag(i, neg_b), flag(i, abs_b), f);
    write_f(t, i, t.round_fadd(a, b, rnd), f, flag(i, sat), flag(i, cc));
}

void op_fmul(Tx& t, const MxInst& i) {
    const bool wide = i.op == MxOp::FMUL32I;
    u64 mask;
    unsigned cc = 47, neg = 48, sat = 50, fmz_lo = 44;
    if (wide) {
        cc = 52; sat = 55; fmz_lo = 53; neg = kNoBit;
        mask = operand_mask(i.form) | bit(cc) | bit(sat) | span(53, 2);
    } else {
        mask = operand_mask(i.form) | span(39, 2) | span(41, 3) | span(44, 2) | bit(cc) | bit(neg) | bit(sat);
    }
    if (!t.bits_ok(i, mask)) return;
    const u32 fmz_mode = static_cast<u32>(mx_bits(i.word, fmz_lo, 2));  // 0 none, 1 FTZ, 2 FMZ
    const bool ftz = fmz_mode != 0, fmz = fmz_mode == 2;
    const u32 rnd = wide ? 0 : static_cast<u32>(mx_bits(i.word, 39, 2));
    const u32 scale = wide ? 0 : static_cast<u32>(mx_bits(i.word, 41, 3));
    if (scale == 7) {
        t.note_unsupported("FMUL with post factor 7 (not an encoding)");
        return;
    }
    u32 a = fin_reg(t, i.ra(), flag(i, neg), false, ftz);
    u32 b = fin_b(t, i, false, false, ftz);
    u32 finite_inputs = 0;
    if (scale) {
        // The factor is a power of two applied before the rounding and the flush: on an operand, which is exact unless the result is out of range anyway. A factor that
        // enlarges goes on the smaller operand (it overflows only when the product does), one that shrinks on the larger (it underflows only when the product does).
        finite_inputs = t.band(t.bnot(t.m.op(spv::Op::OpIsInf, t.t_bool, {a})), t.bnot(t.m.op(spv::Op::OpIsInf, t.t_bool, {b})));
        const u32 f = t.bits_to_f(t.cu(scale_factor(scale)));
        const u32 a_smaller = t.m.op(spv::Op::OpFOrdLessThanEqual, t.t_bool, {t.fabs_(a), t.fabs_(b)});
        const bool enlarges = scale >= 4;  // 4, 5 and 6 multiply; 1, 2 and 3 divide
        const u32 on_a = enlarges ? a_smaller : t.bnot(a_smaller);
        const u32 scaled_a = t.selb_f(on_a, t.fmul(a, f), a), scaled_b = t.selb_f(on_a, b, t.fmul(b, f));
        a = scaled_a;
        b = scaled_b;
    }
    const u32 r = fmz_mul(t, a, b, rnd, fmz, finite_inputs);
    write_f(t, i, r, ftz, flag(i, sat), flag(i, cc));
}

void op_ffma(Tx& t, const MxInst& i) {
    const bool wide = i.op == MxOp::FFMA32I;
    unsigned cc = 47, neg_p = 48, neg_c = 49, sat = 50, rnd_lo = 51, fmz_lo = 53;
    // FFMA32I (envytools gm107.c): FMZ 53-54, sat 55, neg of the product 56, neg of C 57 (before M4f.2: 55, 56 and 57 were read as neg_p, neg_c and sat)
    if (wide) { cc = 52; fmz_lo = 53; neg_p = 56; neg_c = 57; sat = 55; rnd_lo = kNoBit; }
    const u64 mask = operand_mask(i.form) | bit(cc) | bit(neg_p) | bit(neg_c) | bit(sat) | span(fmz_lo, 2) | (wide ? 0 : span(rnd_lo, 2)) | (wide ? 0 : span(39, 8));
    if (!t.bits_ok(i, mask)) return;
    const u32 fmz_mode = static_cast<u32>(mx_bits(i.word, fmz_lo, 2));
    const bool ftz = fmz_mode != 0, fmz = fmz_mode == 2;
    const u32 rnd = wide ? 0 : static_cast<u32>(mx_bits(i.word, rnd_lo, 2));
    const Srcs s = srcs3(t, i, true);
    // which of the three come from registers (their flush is tracked): A always; B and C by the form (Reg: Rb and Rc; "rc": B is the register at 39 and C the constant; the
    // 32-bit immediate form: C is Rd; the others: B is a constant or immediate and C is Rc)
    const u32 none = 0xFFFF;
    const u32 b_reg = i.form == MxForm::Reg ? i.rb() : (i.form == MxForm::RegCbuf ? i.rc() : none);
    const u32 c_reg = i.form == MxForm::RegCbuf ? none : (i.form == MxForm::Imm32 ? i.rd() : i.rc());
    auto src = [&](u32 bits, u32 reg, bool neg) {
        u32 f = t.bits_to_f(bits);
        const bool known = t.tracking() && reg < kMxRZ && t.reg_flushed[reg];
        if (ftz && !known) f = t.ftz(f);
        return neg ? t.fneg(f) : f;
    };
    u32 a = src(s.a, i.ra(), flag(i, neg_p));
    const u32 b = src(s.b, b_reg, false);
    const u32 c = src(s.c, c_reg, flag(i, neg_c));
    u32 r;
    if (fmz) {
        // the product with FMZ semantics, then the add (a fused result is only exact when no factor is zero)
        const u32 either_zero = t.bor(t.m.op(spv::Op::OpFOrdEqual, t.t_bool, {a, t.f_zero}), t.m.op(spv::Op::OpFOrdEqual, t.t_bool, {b, t.f_zero}));
        r = t.selb_f(either_zero, t.round_fadd(t.f_zero, c, rnd), t.round_ffma(a, b, c, rnd));
    } else {
        r = t.round_ffma(a, b, c, rnd);
    }
    write_f(t, i, r, ftz, flag(i, sat), flag(i, cc));
}

void op_fmnmx(Tx& t, const MxInst& i) {
    if (!t.bits_ok(i, operand_mask(i.form) | span(39, 4) | span(44, 7) | bit(48) | bit(49))) return;
    const bool ftz = mx_bits(i.word, 44, 1);
    // A: neg 48, abs 46; B: neg 45, abs 49 (envytools gm107.c, as FADD's; the negations were swapped before M4f.2)
    const u32 a = fin_reg(t, i.ra(), mx_bits(i.word, 48, 1), mx_bits(i.word, 46, 1), ftz);
    const u32 b = fin_b(t, i, mx_bits(i.word, 45, 1), mx_bits(i.word, 49, 1), ftz);
    const u32 p = t.ld_pred(static_cast<u32>(mx_bits(i.word, 39, 3)), mx_bits(i.word, 42, 1));
    const u32 r = t.selb_f(p, t.ext(GLSLstd450NMin, t.t_f32, {a, b}), t.ext(GLSLstd450NMax, t.t_f32, {a, b}));
    write_f(t, i, r, ftz, false, mx_bits(i.word, 47, 1));
}

// A float comparison by the 4-bit code of FSET and FSETP (0 F, 1 LT, 2 EQ, 3 LE, 4 GT, 5 NE, 6 GE, 7 NUM, 8 NAN, 9 LTU, 10 EQU, 11 LEU, 12 GTU, 13 NEU, 14 GEU, 15 T).
u32 fcompare(Tx& t, u32 code, u32 a, u32 b) {
    auto cmp = [&](spv::Op op) { return t.m.op(op, t.t_bool, {a, b}); };
    const u32 nan = t.bor(t.m.op(spv::Op::OpIsNan, t.t_bool, {a}), t.m.op(spv::Op::OpIsNan, t.t_bool, {b}));
    switch (code & 15) {
        case 0: return t.c_false;
        case 1: return cmp(spv::Op::OpFOrdLessThan);
        case 2: return cmp(spv::Op::OpFOrdEqual);
        case 3: return cmp(spv::Op::OpFOrdLessThanEqual);
        case 4: return cmp(spv::Op::OpFOrdGreaterThan);
        case 5: return cmp(spv::Op::OpFOrdNotEqual);
        case 6: return cmp(spv::Op::OpFOrdGreaterThanEqual);
        case 7: return t.bnot(nan);
        case 8: return nan;
        case 9: return cmp(spv::Op::OpFUnordLessThan);
        case 10: return cmp(spv::Op::OpFUnordEqual);
        case 11: return cmp(spv::Op::OpFUnordLessThanEqual);
        case 12: return cmp(spv::Op::OpFUnordGreaterThan);
        case 13: return cmp(spv::Op::OpFUnordNotEqual);
        case 14: return cmp(spv::Op::OpFUnordGreaterThanEqual);
        default: return t.c_true;
    }
}

u32 bool_op(Tx& t, u32 op, u32 a, u32 b) { return op == 0 ? t.band(a, b) : (op == 1 ? t.bor(a, b) : t.bxor(a, b)); }

void op_fset(Tx& t, const MxInst& i) {
    // FSET Rd, Ra, B: bop predicate 39..41 (negate 42), neg a 43, abs b 44, bop 45..46, cc 47, cmp 48..51, bf 52, neg b 53, abs a 54, ftz 55
    if (!t.bits_ok(i, operand_mask(i.form) | span(39, 17) | span(52, 4))) return;
    const bool ftz = mx_bits(i.word, 55, 1);
    const u32 a = fin_reg(t, i.ra(), mx_bits(i.word, 43, 1), mx_bits(i.word, 54, 1), ftz);
    const u32 b = fin_b(t, i, mx_bits(i.word, 53, 1), mx_bits(i.word, 44, 1), ftz);
    const u32 c = fcompare(t, static_cast<u32>(mx_bits(i.word, 48, 4)), a, b);
    const u32 pass = bool_op(t, static_cast<u32>(mx_bits(i.word, 45, 2)), c, t.ld_pred(static_cast<u32>(mx_bits(i.word, 39, 3)), mx_bits(i.word, 42, 1)));
    const u32 value = t.sel(pass, mx_bits(i.word, 52, 1) ? t.cu(0x3F800000u) : t.cffff_ffff, t.c0);
    t.st_reg(i.rd(), value);
    t.set_flushed(i.rd());  // 0, 1.0 or all ones (a NaN)
    if (mx_bits(i.word, 47, 1)) t.st_cc(t.ieq(value, t.c0), t.ine(t.and_(value, t.c0x80000000), t.c0), t.c_false, t.c_false);
}

void op_fsetp(Tx& t, const MxInst& i) {
    // FSETP Pd, Pd2, Ra, B, Pc: Pd2 0..2, Pd 3..5, neg b 6, abs a 7, bop predicate 39..41 (negate 42), neg a 43, abs b 44, bop 45..46, ftz 47, cmp 48..51
    if (!t.bits_ok(i, operand_mask(i.form) | span(0, 8) | span(39, 13))) return;
    const bool ftz = mx_bits(i.word, 47, 1);
    const u32 a = fin_reg(t, i.ra(), mx_bits(i.word, 43, 1), mx_bits(i.word, 7, 1), ftz);
    const u32 b = fin_b(t, i, mx_bits(i.word, 6, 1), mx_bits(i.word, 44, 1), ftz);
    const u32 c = fcompare(t, static_cast<u32>(mx_bits(i.word, 48, 4)), a, b);
    const u32 pc = t.ld_pred(static_cast<u32>(mx_bits(i.word, 39, 3)), mx_bits(i.word, 42, 1));
    const u32 op = static_cast<u32>(mx_bits(i.word, 45, 2));
    t.st_pred(static_cast<u32>(mx_bits(i.word, 3, 3)), bool_op(t, op, c, pc));
    t.st_pred(static_cast<u32>(mx_bits(i.word, 0, 3)), bool_op(t, op, t.bnot(c), pc));
}

void op_fcmp(Tx& t, const MxInst& i) {
    // FCMP Rd, Ra, B, Rc: Rd = (Rc cmp 0) ? Ra : B; ftz 47, cmp 48..51
    if (!t.bits_ok(i, operand_mask(i.form) | span(39, 8) | bit(47) | span(48, 4))) return;
    const bool ftz = mx_bits(i.word, 47, 1);
    const Srcs s = srcs3(t, i, true);
    const u32 c = fin(t, t.bits_to_f(s.c), false, false, ftz);
    const u32 pass = fcompare(t, static_cast<u32>(mx_bits(i.word, 48, 4)), c, t.f_zero);
    t.st_reg(i.rd(), t.sel(pass, s.a, s.b));
}

// ---- special functions and conversions -----------------------------------------------------------------------------------------------------

void op_rro(Tx& t, const MxInst& i) {
    // RRO.SINCOS (bit 39 clear): the angle in revolutions, a / 2pi; RRO.EX2 (set): the argument as it is. Negate 45, absolute value 49.
    if (!t.bits_ok(i, operand_mask(i.form) | bit(39) | bit(45) | bit(49))) return;
    u32 v = fin(t, t.bits_to_f(operand_b(t, i, true)), mx_bits(i.word, 45, 1), mx_bits(i.word, 49, 1), false);
    if (!mx_bits(i.word, 39, 1)) v = t.fmul(v, t.cf(0.15915494309189535f));
    t.st_reg_f(i.rd(), v);
}

void op_mufu(Tx& t, const MxInst& i) {
    // MUFU.<fn> Rd, Ra: function 20..23, abs a 46, neg a 48, saturate 50
    if (!t.bits_ok(i, span(20, 4) | bit(46) | bit(48) | bit(50))) return;
    const u32 fn = static_cast<u32>(mx_bits(i.word, 20, 4));
    u32 x = fin_reg(t, i.ra(), mx_bits(i.word, 48, 1), mx_bits(i.word, 46, 1), true);
    u32 r;
    switch (fn) {
        case 0: r = t.ext(GLSLstd450Cos, t.t_f32, {t.fmul(x, t.cf(6.2831853071795864769f))}); break;
        case 1: r = t.ext(GLSLstd450Sin, t.t_f32, {t.fmul(x, t.cf(6.2831853071795864769f))}); break;
        case 2: r = t.ext(GLSLstd450Exp2, t.t_f32, {x}); break;
        case 3: r = t.ext(GLSLstd450Log2, t.t_f32, {x}); break;
        case 4: r = t.m.op(spv::Op::OpFDiv, t.t_f32, {t.f_one, x}); break;
        case 5: r = t.ext(GLSLstd450InverseSqrt, t.t_f32, {x}); break;
        case 8: r = t.ext(GLSLstd450Sqrt, t.t_f32, {x}); break;
        default: t.note_unsupported(std::format("MUFU function {}", fn)); return;
    }
    write_f(t, i, r, true, mx_bits(i.word, 50, 1), false);
}

// The rounding of an integer-valued conversion: 0 nearest even, 1 floor, 2 ceil, 3 trunc.
u32 round_to_integer(Tx& t, u32 f, u32 mode) {
    static const unsigned inst[4] = {GLSLstd450RoundEven, GLSLstd450Floor, GLSLstd450Ceil, GLSLstd450Trunc};
    return t.ext(inst[mode & 3], t.t_f32, {f});
}

void op_f2i(Tx& t, const MxInst& i) {
    // F2I.<dst size 8..9><signed 12> Rd, B: source format 10..11 (2 = f32), rounding 39..40, ftz 44, neg 45, cc 47, abs 49
    if (!t.bits_ok(i, operand_mask(i.form) | span(8, 8) | span(39, 2) | bit(44) | bit(45) | bit(47) | bit(49))) return;
    const u32 dst_size = static_cast<u32>(mx_bits(i.word, 8, 2)), src_fmt = static_cast<u32>(mx_bits(i.word, 10, 2));
    const bool is_signed = mx_bits(i.word, 12, 1);
    if (src_fmt != 2 || dst_size == 3) {
        t.note_unsupported(std::format("F2I from format {} to {} bits", src_fmt, 8u << dst_size));
        return;
    }
    u32 x = fin(t, t.bits_to_f(operand_b(t, i, true)), mx_bits(i.word, 45, 1), mx_bits(i.word, 49, 1), mx_bits(i.word, 44, 1));
    x = round_to_integer(t, x, static_cast<u32>(mx_bits(i.word, 39, 2)));
    const u32 nan = t.m.op(spv::Op::OpIsNan, t.t_bool, {x});
    double lo, hi;
    if (is_signed) {
        lo = dst_size == 0 ? -128.0 : dst_size == 1 ? -32768.0 : -2147483648.0;
        hi = dst_size == 0 ? 127.0 : dst_size == 1 ? 32767.0 : 2147483647.0;
    } else {
        lo = 0.0;
        hi = dst_size == 0 ? 255.0 : dst_size == 1 ? 65535.0 : 4294967295.0;
    }
    // clamp in the integer domain: out of range values take the limits, NaN is 0
    const u32 below = t.m.op(spv::Op::OpFOrdLessThanEqual, t.t_bool, {x, t.cf(static_cast<float>(lo))});
    const u32 above = t.m.op(spv::Op::OpFOrdGreaterThanEqual, t.t_bool, {x, t.cf(static_cast<float>(hi >= 2147483647.0 ? hi + 1.0 : hi))});
    u32 converted = is_signed ? t.as_u(t.m.op(spv::Op::OpConvertFToS, t.t_s32, {x})) : t.m.op(spv::Op::OpConvertFToU, t.t_u32, {x});
    const u32 low_value = t.cu(is_signed ? static_cast<u32>(static_cast<s32>(lo)) : 0u);
    const u32 high_value = t.cu(static_cast<u32>(is_signed ? static_cast<s32>(hi) : static_cast<s64>(hi)));
    converted = t.sel(below, low_value, t.sel(above, high_value, converted));
    converted = t.sel(nan, t.c0, converted);  // the 8 and 16 bit signed limits are sign-extended already
    t.st_reg(i.rd(), converted);
    if (mx_bits(i.word, 47, 1)) t.st_cc(t.ieq(converted, t.c0), t.ine(t.and_(converted, t.c0x80000000), t.c0), t.c_false, t.c_false);
}

void op_i2f(Tx& t, const MxInst& i) {
    // I2F.<dst format 8..9> Rd, B: source size 10..11 (0 8, 1 16, 2 32 bit), signed 13, rounding 39..40, selector 41..42, neg 45, cc 47, abs 49
    if (!t.bits_ok(i, operand_mask(i.form) | span(8, 8) | span(39, 2) | span(41, 2) | bit(45) | bit(47) | bit(49))) return;
    const u32 dst_fmt = static_cast<u32>(mx_bits(i.word, 8, 2)), src_size = static_cast<u32>(mx_bits(i.word, 10, 2));
    const bool is_signed = mx_bits(i.word, 13, 1);
    if (dst_fmt != 2 || src_size == 3) {
        t.note_unsupported(std::format("I2F to format {} from {} bits", dst_fmt, 8u << src_size));
        return;
    }
    u32 v = t.src_b_u32();
    const u32 selector = static_cast<u32>(mx_bits(i.word, 41, 2));
    if (src_size == 0) v = is_signed ? t.bit_extract_s(v, t.cu(selector * 8), t.cu(8)) : t.bit_extract(v, t.cu(selector * 8), t.cu(8));
    else if (src_size == 1) v = is_signed ? t.bit_extract_s(v, t.cu((selector & 2) * 8), t.cu(16)) : t.bit_extract(v, t.cu((selector & 2) * 8), t.cu(16));
    // abs and negate act on the integer
    if (mx_bits(i.word, 49, 1) && is_signed) v = t.sel(t.slt(v, t.c0), t.neg(v), v);
    if (mx_bits(i.word, 45, 1)) v = t.neg(v);
    const u32 mode = static_cast<u32>(mx_bits(i.word, 39, 2));
    u32 f = is_signed ? t.m.op(spv::Op::OpConvertSToF, t.t_f32, {t.as_s(v)}) : t.m.op(spv::Op::OpConvertUToF, t.t_f32, {v});
    if (mode != 0) {
        // the conversion rounds to nearest even; step it by one unit when the exact value lies on the other side (checked in the integer domain)
        t.m.capability(spv::Capability::Int64);
        if (!t.t_u64) t.t_u64 = t.m.type_int(64, false);
        // 2^32 does not convert to a u32 (undefined in SPIR-V): the rounded value is clamped to the largest float below it for the round trip, and a rounded value above that
        // is 2^32 itself, which is above every magnitude it can come from
        const u32 f_above = t.m.op(spv::Op::OpFOrdGreaterThan, t.t_bool, {t.fabs_(f), t.cf(4294967040.0f)});
        const u32 back = t.m.op(spv::Op::OpConvertFToU, t.t_u32, {t.ext(GLSLstd450Trunc, t.t_f32, {t.ext(GLSLstd450NMin, t.t_f32, {t.fabs_(f), t.cf(4294967040.0f)})})});
        const u32 mag = is_signed ? t.sel(t.slt(v, t.c0), t.neg(v), v) : v;
        const u32 negative = is_signed ? t.slt(v, t.c0) : t.c_false;
        const u32 too_high = t.bor(f_above, t.ult(mag, back));                    // the rounded value is above the magnitude
        const u32 too_low = t.band(t.ult(back, mag), t.bnot(f_above));            // below the magnitude
        // rounding up the magnitude is "away from zero": RZ takes the lower magnitude, RM the lower for positive and the higher for negative, RP the reverse
        const u32 want_lower_mag = mode == 3 ? too_high : (mode == 1 ? t.band(t.bnot(negative), too_high) : t.band(negative, too_high));
        const u32 want_higher_mag = mode == 3 ? t.c_false : (mode == 1 ? t.band(negative, too_low) : t.band(t.bnot(negative), too_low));
        const u32 bits = t.f_to_bits(f);
        f = t.bits_to_f(t.sel(want_lower_mag, t.isub(bits, t.c1), t.sel(want_higher_mag, t.iadd(bits, t.c1), bits)));
    }
    write_f(t, i, f, false, false, mx_bits(i.word, 47, 1));
    t.set_flushed(i.rd());  // a converted integer is zero or a normal number
}

void op_i2i(Tx& t, const MxInst& i) {
    // I2I.<dst size 8..9><dst signed 12><src signed 13> Rd, B: source size 10..11, selector 41..42, neg 45, cc 47, abs 49, saturate 50
    if (!t.bits_ok(i, operand_mask(i.form) | span(8, 8) | span(41, 2) | bit(45) | bit(47) | bit(49) | bit(50))) return;
    const u32 dst_size = static_cast<u32>(mx_bits(i.word, 8, 2)), src_size = static_cast<u32>(mx_bits(i.word, 10, 2));
    const bool dst_signed = mx_bits(i.word, 12, 1), src_signed = mx_bits(i.word, 13, 1);
    if (dst_size == 3 || src_size == 3) {
        t.note_unsupported("I2I with a 64-bit side");
        return;
    }
    u32 v = t.src_b_u32();
    const u32 selector = static_cast<u32>(mx_bits(i.word, 41, 2));
    if (src_size == 0) v = src_signed ? t.bit_extract_s(v, t.cu(selector * 8), t.cu(8)) : t.bit_extract(v, t.cu(selector * 8), t.cu(8));
    else if (src_size == 1) v = src_signed ? t.bit_extract_s(v, t.cu((selector & 2) * 8), t.cu(16)) : t.bit_extract(v, t.cu((selector & 2) * 8), t.cu(16));
    if (mx_bits(i.word, 49, 1) && src_signed) v = t.sel(t.slt(v, t.c0), t.neg(v), v);
    if (mx_bits(i.word, 45, 1)) v = t.neg(v);
    // the signedness of the value being clamped is the source's
    const bool saturate = mx_bits(i.word, 50, 1);
    const s64 lo = dst_signed ? (dst_size == 0 ? -128 : dst_size == 1 ? -32768 : INT32_MIN) : 0;
    const s64 hi = dst_signed ? (dst_size == 0 ? 127 : dst_size == 1 ? 32767 : INT32_MAX) : (dst_size == 0 ? 255 : dst_size == 1 ? 65535 : 4294967295ll);
    if (saturate && dst_size < 2) {
        if (src_signed) {
            const u32 too_low = t.slt(v, t.cu(static_cast<u32>(lo))), too_high = t.slt(t.cu(static_cast<u32>(hi)), v);
            v = t.sel(too_low, t.cu(static_cast<u32>(lo)), t.sel(too_high, t.cu(static_cast<u32>(hi)), v));
        } else {
            v = t.sel(t.ult(t.cu(static_cast<u32>(hi)), v), t.cu(static_cast<u32>(hi)), v);
        }
    } else if (saturate && dst_size == 2 && src_signed != dst_signed) {
        if (dst_signed) v = t.sel(t.ult(t.cu(0x7FFFFFFFu), v), t.cu(0x7FFFFFFFu), v);   // unsigned source into signed
        else v = t.sel(t.slt(v, t.c0), t.c0, v);                                       // signed source into unsigned
    }
    // the result is the low bits of the converted value, extended as the destination says
    if (dst_size == 0) v = dst_signed ? t.bit_extract_s(v, t.c0, t.cu(8)) : t.bit_extract(v, t.c0, t.cu(8));
    else if (dst_size == 1) v = dst_signed ? t.bit_extract_s(v, t.c0, t.cu(16)) : t.bit_extract(v, t.c0, t.cu(16));
    t.st_reg(i.rd(), v);
    if (mx_bits(i.word, 47, 1)) t.st_cc(t.ieq(v, t.c0), t.ine(t.and_(v, t.c0x80000000), t.c0), t.c_false, t.c_false);
}

void op_f2f(Tx& t, const MxInst& i) {
    // F2F.<dst format 8..9><src format 10..11> Rd, B: rounding 39..40, round-to-integer 42, ftz 44, neg 45, cc 47, abs 49, saturate 50
    if (!t.bits_ok(i, operand_mask(i.form) | span(8, 8) | span(39, 2) | bit(42) | bit(44) | bit(45) | bit(47) | bit(49) | bit(50))) return;
    const u32 dst_fmt = static_cast<u32>(mx_bits(i.word, 8, 2)), src_fmt = static_cast<u32>(mx_bits(i.word, 10, 2));
    if (dst_fmt != 2 || src_fmt != 2) {
        t.note_unsupported(std::format("F2F from format {} to format {}", src_fmt, dst_fmt));
        return;
    }
    u32 x = fin(t, t.bits_to_f(operand_b(t, i, true)), mx_bits(i.word, 45, 1), mx_bits(i.word, 49, 1), mx_bits(i.word, 44, 1));
    const u32 mode = static_cast<u32>(mx_bits(i.word, 39, 2));
    if (mx_bits(i.word, 42, 1)) x = round_to_integer(t, x, mode);  // without the integer rounding a float to the same format is exact, whatever the mode
    write_f(t, i, x, mx_bits(i.word, 44, 1), mx_bits(i.word, 50, 1), mx_bits(i.word, 47, 1));
}

}  // namespace

// ---- integers --------------------------------------------------------------------------------------------------------------------------------------

namespace {

struct Sum {
    u32 value, carry, overflow;
};

// a + b + cin in 64 bits: the low word, the carry out and the signed overflow of the two operands.
Sum add_with_carry(Tx& t, u32 a, u32 b, u32 cin) {
    t.m.capability(spv::Capability::Int64);
    if (!t.t_u64) t.t_u64 = t.m.type_int(64, false);
    const u32 wa = t.m.op(spv::Op::OpUConvert, t.t_u64, {a}), wb = t.m.op(spv::Op::OpUConvert, t.t_u64, {b}), wc = t.m.op(spv::Op::OpUConvert, t.t_u64, {cin});
    const u32 sum = t.m.op(spv::Op::OpIAdd, t.t_u64, {t.m.op(spv::Op::OpIAdd, t.t_u64, {wa, wb}), wc});
    const u32 value = t.m.op(spv::Op::OpUConvert, t.t_u32, {sum});
    const u32 high = t.m.op(spv::Op::OpUConvert, t.t_u32, {t.m.op(spv::Op::OpShiftRightLogical, t.t_u64, {sum, t.cu(32)})});
    const u32 carry = t.ine(high, t.c0);
    // signed overflow of a + b (the carry in cannot overflow it by itself): the operands agree in sign and the result does not
    const u32 overflow = t.ine(t.and_(t.and_(t.xor_(a, value), t.xor_(b, value)), t.c0x80000000), t.c0);
    return {value, carry, overflow};
}

void set_cc_result(Tx& t, u32 value, u32 carry, u32 overflow) {
    t.st_cc(t.ieq(value, t.c0), t.ine(t.and_(value, t.c0x80000000), t.c0), carry, overflow);
}

void set_cc_logic(Tx& t, u32 value) { set_cc_result(t, value, t.c_false, t.c_false); }

void op_iadd(Tx& t, const MxInst& i) {
    // IADD Rd, Ra, B: extend (carry in) 43, cc 47, neg b 48, neg a 49, saturate 50. IADD32I: cc 52, extend 53, saturate 54, neg a 56.
    // Both negations together are not a negation of both: they are .PO, a + b + 1 (Mesa NAK sm50.rs, Ryujinx's AvgMode, yuzu). With the extend a negation is the inversion alone,
    // the one it needs comes in as the carry (NAK's OpIAdd2X, which its hw_tests.rs runs on the hardware). No public description says what .PO does with the extend, the
    // saturation or the flags, nor what the saturation does with the extend: declined. The game has none of these combinations.
    const bool wide = i.op == MxOp::IADD32I;
    const unsigned x_bit = wide ? 53 : 43, cc_bit = wide ? 52 : 47, sat_bit = wide ? 54 : 50, neg_a_bit = wide ? 56 : 49, neg_b_bit = wide ? kNoBit : 48;
    if (!t.bits_ok(i, operand_mask(i.form) | bit(x_bit) | bit(cc_bit) | bit(sat_bit) | bit(neg_a_bit) | bit(neg_b_bit))) return;
    const bool neg_a = flag(i, neg_a_bit), neg_b = flag(i, neg_b_bit), plus_one = neg_a && neg_b, extend = flag(i, x_bit), saturate = flag(i, sat_bit);
    if ((plus_one && (extend || saturate || flag(i, cc_bit))) || (extend && saturate)) {
        t.note_unsupported(shader_op_name(i) + (plus_one ? ".PO with .X, .SAT or .CC" : ".X.SAT"));
        return;
    }
    u32 a = t.ld_reg(i.ra()), b = t.src_b_u32(), cin = t.c0;
    if (plus_one) {
        cin = t.iadd(cin, t.c1);
    } else if (neg_a) {
        a = t.not_(a);
        if (!extend) cin = t.iadd(cin, t.c1);
    } else if (neg_b) {
        b = t.not_(b);
        if (!extend) cin = t.iadd(cin, t.c1);
    }
    if (extend) cin = t.iadd(cin, t.sel(t.ld_cc(2), t.c1, t.c0));
    const Sum s = add_with_carry(t, a, b, cin);
    u32 result = s.value;
    if (saturate) {
        // signed saturation of the true sum: an overflow takes the limit on the side of the operands' sign (A's after its negation: the register's own is the other one then)
        const u32 limit = t.sel(t.slt(a, t.c0), t.c0x80000000, t.c0x7FFFFFFF);
        result = t.sel(s.overflow, limit, result);
    }
    t.st_reg(i.rd(), result);
    if (flag(i, cc_bit)) set_cc_result(t, result, s.carry, s.overflow);
}

void op_iadd3(Tx& t, const MxInst& i) {
    // IADD3 Rd, [-]Ra, [-]B, [-]Rc: negate A at 51, B at 50 and C at 49 (the public encoding tables and Ryujinx's decoder agree; the game's 5,305 register words all have Ra = RZ
    // and bits 49 and 50 set: Rd = -(Rb + Rc), which M3a had read as plain Rb + Rc). B is a register, or the 20-bit immediate. The extend (48), the carry out (47), the shift
    // (37 to 38) and the half selects (31 to 36) are not built: none of the game's words has one.
    if (i.form != MxForm::Reg && i.form != MxForm::Imm) {
        t.note_unsupported(shader_op_name(i));
        return;
    }
    if (!t.bits_ok(i, operand_mask(i.form) | span(39, 8) | span(49, 3))) return;
    u32 a = t.ld_reg(i.ra()), b = t.src_b_u32(), c = t.ld_reg(i.rc());
    if (flag(i, 51)) a = t.neg(a);
    if (flag(i, 50)) b = t.neg(b);
    if (flag(i, 49)) c = t.neg(c);
    t.st_reg(i.rd(), t.iadd(t.iadd(a, b), c));
}

void op_iscadd(Tx& t, const MxInst& i) {
    // ISCADD Rd, Ra, B, shift: (Ra << shift) + B; shift 39..43, cc 47, neg b 48, neg a 49; both negations together are .PO, as in IADD: (Ra << shift) + B + 1
    if (i.op != MxOp::ISCADD) {
        t.note_unsupported(shader_op_name(i));
        return;
    }
    if (!t.bits_ok(i, operand_mask(i.form) | span(39, 5) | bit(47) | bit(48) | bit(49))) return;
    u32 a = t.shl(t.ld_reg(i.ra()), t.cu(static_cast<u32>(mx_bits(i.word, 39, 5))));
    u32 b = t.src_b_u32(), cin = t.c0;
    if (mx_bits(i.word, 48, 2) == 3) {
        if (mx_bits(i.word, 47, 1)) {
            t.note_unsupported(shader_op_name(i) + ".PO.CC");
            return;
        }
        cin = t.iadd(cin, t.c1);
    } else if (mx_bits(i.word, 49, 1)) {
        a = t.not_(a);
        cin = t.iadd(cin, t.c1);
    } else if (mx_bits(i.word, 48, 1)) {
        b = t.not_(b);
        cin = t.iadd(cin, t.c1);
    }
    const Sum s = add_with_carry(t, a, b, cin);
    t.st_reg(i.rd(), s.value);
    if (mx_bits(i.word, 47, 1)) set_cc_result(t, s.value, s.carry, s.overflow);
}

// An integer comparison by the 3-bit code of ISETP, ISET and ICMP (0 F, 1 LT, 2 EQ, 3 LE, 4 GT, 5 NE, 6 GE, 7 T).
u32 icompare(Tx& t, u32 code, bool is_signed, u32 a, u32 b) {
    auto cmp = [&](spv::Op s, spv::Op u) { return t.m.op(is_signed ? s : u, t.t_bool, {a, b}); };
    switch (code & 7) {
        case 0: return t.c_false;
        case 1: return cmp(spv::Op::OpSLessThan, spv::Op::OpULessThan);
        case 2: return t.ieq(a, b);
        case 3: return cmp(spv::Op::OpSLessThanEqual, spv::Op::OpULessThanEqual);
        case 4: return cmp(spv::Op::OpSGreaterThan, spv::Op::OpUGreaterThan);
        case 5: return t.ine(a, b);
        case 6: return cmp(spv::Op::OpSGreaterThanEqual, spv::Op::OpUGreaterThanEqual);
        default: return t.c_true;
    }
}

// The extended compare (.X) of a 64-bit comparison done in two steps: the high words, with the carry and zero flags of the step before (set by an instruction with .CC)
// as the carry in and the equality so far. a - b - (1 - C) is a + ~b + C; the unsigned order is the carry out, the signed order the sign of the result against the
// overflow, and equality needs both words equal.
u32 xcompare(Tx& t, u32 code, bool is_signed, u32 a, u32 b) {
    const Sum s = add_with_carry(t, a, t.not_(b), t.sel(t.ld_cc(2), t.c1, t.c0));
    const u32 sign = t.ine(t.and_(s.value, t.c0x80000000), t.c0);
    const u32 lt = is_signed ? t.bxor(sign, s.overflow) : t.bnot(s.carry);
    const u32 eq = t.band(t.ieq(a, b), t.ld_cc(0));
    switch (code & 7) {
        case 0: return t.c_false;
        case 1: return lt;
        case 2: return eq;
        case 3: return t.bor(lt, eq);
        case 4: return t.bnot(t.bor(lt, eq));
        case 5: return t.bnot(eq);
        case 6: return t.bnot(lt);
        default: return t.c_true;
    }
}

void op_isetp(Tx& t, const MxInst& i) {
    // ISETP Pd, Pd2, Ra, B, Pc: Pd2 0..2, Pd 3..5, Pc 39..41 (negate 42), extend 43, bop 45..46, signed 48, cmp 49..51
    if (!t.bits_ok(i, operand_mask(i.form) | span(0, 8) | span(39, 5) | span(45, 2) | bit(48) | span(49, 3))) return;
    const u32 code = static_cast<u32>(mx_bits(i.word, 49, 3));
    const bool sg = mx_bits(i.word, 48, 1);
    const u32 c = mx_bits(i.word, 43, 1) ? xcompare(t, code, sg, t.ld_reg(i.ra()), t.src_b_u32()) : icompare(t, code, sg, t.ld_reg(i.ra()), t.src_b_u32());
    const u32 pc = t.ld_pred(static_cast<u32>(mx_bits(i.word, 39, 3)), mx_bits(i.word, 42, 1));
    const u32 op = static_cast<u32>(mx_bits(i.word, 45, 2));
    t.st_pred(static_cast<u32>(mx_bits(i.word, 3, 3)), bool_op(t, op, c, pc));
    t.st_pred(static_cast<u32>(mx_bits(i.word, 0, 3)), bool_op(t, op, t.bnot(c), pc));
}

void op_iset(Tx& t, const MxInst& i) {
    // ISET Rd, Ra, B: Pc 39..41 (negate 42), extend 43 (not built), bf 44, bop 45..46, cc 47, signed 48, cmp 49..51
    if (!t.bits_ok(i, operand_mask(i.form) | span(39, 5) | bit(44) | span(45, 2) | bit(47) | bit(48) | span(49, 3))) return;
    const u32 code = static_cast<u32>(mx_bits(i.word, 49, 3));
    const bool sg = mx_bits(i.word, 48, 1);
    const u32 c = mx_bits(i.word, 43, 1) ? xcompare(t, code, sg, t.ld_reg(i.ra()), t.src_b_u32()) : icompare(t, code, sg, t.ld_reg(i.ra()), t.src_b_u32());
    const u32 pass = bool_op(t, static_cast<u32>(mx_bits(i.word, 45, 2)), c, t.ld_pred(static_cast<u32>(mx_bits(i.word, 39, 3)), mx_bits(i.word, 42, 1)));
    const u32 value = t.sel(pass, mx_bits(i.word, 44, 1) ? t.cu(0x3F800000u) : t.cffff_ffff, t.c0);
    t.st_reg(i.rd(), value);
    if (mx_bits(i.word, 47, 1)) set_cc_logic(t, value);
}

void op_icmp(Tx& t, const MxInst& i) {
    // ICMP.<cmp> Rd, Ra, B, Rc: Rd = (Rc cmp 0) ? Ra : B; signed 48, cmp 49..51
    if (!t.bits_ok(i, operand_mask(i.form) | span(39, 8) | bit(48) | span(49, 3))) return;
    const Srcs s = srcs3(t, i, false);
    const u32 pass = icompare(t, static_cast<u32>(mx_bits(i.word, 49, 3)), mx_bits(i.word, 48, 1), s.c, t.c0);
    t.st_reg(i.rd(), t.sel(pass, s.a, s.b));
}

void op_imnmx(Tx& t, const MxInst& i) {
    // IMNMX Rd, Ra, B, P: P 39..41 (negate 42): true takes the minimum; signed 48
    if (!t.bits_ok(i, operand_mask(i.form) | span(39, 4) | bit(48))) return;
    const bool is_signed = mx_bits(i.word, 48, 1);
    const u32 a = t.ld_reg(i.ra()), b = t.src_b_u32();
    const u32 p = t.ld_pred(static_cast<u32>(mx_bits(i.word, 39, 3)), mx_bits(i.word, 42, 1));
    const u32 less = t.m.op(is_signed ? spv::Op::OpSLessThan : spv::Op::OpULessThan, t.t_bool, {a, b});
    const u32 min_value = t.sel(less, a, b), max_value = t.sel(less, b, a);
    t.st_reg(i.rd(), t.sel(p, min_value, max_value));
}

void op_sel(Tx& t, const MxInst& i) {
    if (!t.bits_ok(i, operand_mask(i.form) | span(39, 4))) return;
    t.st_reg(i.rd(), t.sel(t.ld_pred(static_cast<u32>(mx_bits(i.word, 39, 3)), mx_bits(i.word, 42, 1)), t.ld_reg(i.ra()), t.src_b_u32()));
}

void op_mov(Tx& t, const MxInst& i) {
    if (i.op == MxOp::MOV32I) {
        if (!t.bits_ok(i, operand_mask(i.form))) return;
        if (mx_bits(i.word, 12, 4) != 0xF) {
            t.note_unsupported("MOV32I with a lane mask");
            return;
        }
        t.st_reg(i.rd(), t.cu(i.imm32()));
        if ((i.imm32() & 0x7F800000u) != 0 || (i.imm32() & 0x7FFFFFFFu) == 0) t.set_flushed(i.rd());  // a normal number, or a zero
        t.set_known(i.rd(), i.imm32());
        return;
    }
    if (!t.bits_ok(i, operand_mask(i.form) | span(39, 4))) return;
    if (mx_bits(i.word, 39, 4) != 0xF) {
        t.note_unsupported("MOV with a lane mask");
        return;
    }
    const bool source_flushed = i.form == MxForm::Reg && i.rb() < kMxRZ && t.reg_flushed[i.rb()];
    u32 known = 0;
    const bool source_known = i.form == MxForm::Reg ? t.known_value(i.rb(), known) : i.form == MxForm::Imm && ((known = static_cast<u32>(i.imm20())), true);
    t.st_reg(i.rd(), t.src_b_u32());
    if (source_flushed) t.set_flushed(i.rd());
    if (source_known) t.set_known(i.rd(), known);
}

u32 lop_combine(Tx& t, u32 op, u32 a, u32 b) {
    switch (op & 3) {
        case 0: return t.and_(a, b);
        case 1: return t.or_(a, b);
        case 2: return t.xor_(a, b);
        default: return b;  // PASS_B
    }
}

void op_lop(Tx& t, const MxInst& i) {
    if (i.op == MxOp::LOP32I) {
        // LOP32I.<op 53..54> Rd, Ra, imm32: cc 52, invert a 55, invert b 56
        if (!t.bits_ok(i, operand_mask(i.form) | bit(52) | span(53, 2) | bit(55) | bit(56))) return;
        u32 a = t.ld_reg(i.ra()), b = t.cu(i.imm32());
        if (mx_bits(i.word, 55, 1)) a = t.not_(a);
        if (mx_bits(i.word, 56, 1)) b = t.not_(b);
        const u32 r = lop_combine(t, static_cast<u32>(mx_bits(i.word, 53, 2)), a, b);
        t.st_reg(i.rd(), r);
        if (mx_bits(i.word, 52, 1)) set_cc_logic(t, r);
        return;
    }
    // LOP.<op 41..42> Rd, Ra, B: invert a 39, invert b 40, extend 43 (not built), predicate result 44..45 (0 false, 1 true, 2 zero, 3 non-zero), cc 47, predicate destination 48..50
    if (!t.bits_ok(i, operand_mask(i.form) | span(39, 3) | span(41, 2) | span(44, 2) | bit(47) | span(48, 3))) return;
    if (mx_bits(i.word, 43, 1)) {
        t.note_unsupported("LOP.X");
        return;
    }
    u32 a = t.ld_reg(i.ra()), b = t.src_b_u32();
    if (mx_bits(i.word, 39, 1)) a = t.not_(a);
    if (mx_bits(i.word, 40, 1)) b = t.not_(b);
    const u32 r = lop_combine(t, static_cast<u32>(mx_bits(i.word, 41, 2)), a, b);
    t.st_reg(i.rd(), r);
    const u32 mode = static_cast<u32>(mx_bits(i.word, 44, 2)), pd = static_cast<u32>(mx_bits(i.word, 48, 3));
    if (pd != kMxPT) t.st_pred(pd, mode == 0 ? t.c_false : mode == 1 ? t.c_true : mode == 2 ? t.ieq(r, t.c0) : t.ine(r, t.c0));
    if (mx_bits(i.word, 47, 1)) set_cc_logic(t, r);
}

void op_lop3(Tx& t, const MxInst& i) {
    // LOP3.LUT Rd, Ra, Rb, Rc, lut: the 8-bit table at 28..35 (register form), predicate result mode 36..37 (1 zero, 2 and 3 non-zero: as LOP's), extend 38 (not built), cc 47,
    // predicate destination 48..50. The game's words set both mode bits with the destination PT, so the mode has no effect on them.
    if (i.form != MxForm::Reg || !t.bits_ok(i, span(20, 8) | span(28, 8) | span(36, 2) | span(39, 8) | bit(47) | span(48, 3))) {
        if (i.form != MxForm::Reg) t.note_unsupported(shader_op_name(i));
        return;
    }
    const u32 result_mode = static_cast<u32>(mx_bits(i.word, 36, 2)), pred_dest = static_cast<u32>(mx_bits(i.word, 48, 3));
    if (pred_dest != kMxPT && result_mode == 0) {
        t.note_unsupported("LOP3 with a predicate destination and no result mode");
        return;
    }
    const u32 lut = static_cast<u32>(mx_bits(i.word, 28, 8));
    const u32 a = t.ld_reg(i.ra()), b = t.ld_reg(i.rb()), c = t.ld_reg(i.rc());
    u32 r = t.c0;
    for (u32 k = 0; k < 8; ++k) {
        if (!(lut & (1u << k))) continue;
        const u32 term = t.and_(t.and_(k & 4 ? a : t.not_(a), k & 2 ? b : t.not_(b)), k & 1 ? c : t.not_(c));
        r = t.or_(r, term);
    }
    t.st_reg(i.rd(), r);
    if (pred_dest != kMxPT) t.st_pred(pred_dest, result_mode == 1 ? t.c_true : result_mode == 2 ? t.ieq(r, t.c0) : t.ine(r, t.c0));
    if (mx_bits(i.word, 47, 1)) set_cc_logic(t, r);
}

void op_shl(Tx& t, const MxInst& i) {
    // SHL Rd, Ra, B: wrap 39 (the amount modulo 32; without it 32 or more gives 0), cc 47
    if (!t.bits_ok(i, operand_mask(i.form) | bit(39) | bit(47))) return;
    const u32 a = t.ld_reg(i.ra());
    u32 n = t.src_b_u32();
    u32 r;
    if (mx_bits(i.word, 39, 1)) {
        r = t.shl(a, t.and_(n, t.cu(31)));
    } else {
        r = t.sel(t.ult(n, t.cu(32)), t.shl(a, t.and_(n, t.cu(31))), t.c0);
    }
    t.st_reg(i.rd(), r);
    if (mx_bits(i.word, 47, 1)) set_cc_logic(t, r);
}

void op_shr(Tx& t, const MxInst& i) {
    // SHR Rd, Ra, B: wrap 39, reverse 40 (not built), cc 47, signed 48 (arithmetic)
    if (!t.bits_ok(i, operand_mask(i.form) | bit(39) | bit(47) | bit(48))) return;
    const u32 a = t.ld_reg(i.ra());
    const u32 n = t.src_b_u32();
    const bool is_signed = mx_bits(i.word, 48, 1);
    const u32 amount = t.and_(n, t.cu(31));
    u32 r;
    if (is_signed) {
        const u32 shifted = t.sar(a, amount);
        r = mx_bits(i.word, 39, 1) ? shifted : t.sel(t.ult(n, t.cu(32)), shifted, t.sar(a, t.c31));
    } else {
        const u32 shifted = t.shr(a, amount);
        r = mx_bits(i.word, 39, 1) ? shifted : t.sel(t.ult(n, t.cu(32)), shifted, t.c0);
    }
    t.st_reg(i.rd(), r);
    if (mx_bits(i.word, 47, 1)) set_cc_logic(t, r);
}

void op_bfe(Tx& t, const MxInst& i) {
    // BFE.<U32|S32> Rd, Ra, B: the position is B's low byte, the length its second byte; reverse 40 (not built), signed 48. A signed field that starts past bit 31 is the sign of A
    // (PTX bfe: "the destination is filled with the replicated sign bit"; yuzu's translator too); a length of zero gives zero.
    if (!t.bits_ok(i, operand_mask(i.form) | bit(48))) return;
    const bool is_signed = mx_bits(i.word, 48, 1);
    const u32 a = t.ld_reg(i.ra()), b = t.src_b_u32();
    const u32 pos = t.and_(b, t.cu(0xFF));
    const u32 asked = t.and_(t.shr(b, t.cu(8)), t.cu(0xFF));
    const u32 room = t.sel(t.ult(pos, t.cu(32)), t.isub(t.cu(32), pos), t.c0);  // the bits from the position to the top
    const u32 len = t.sel(t.ult(asked, room), asked, room);
    const u32 shifted = t.sel(t.ult(pos, t.cu(32)), t.shr(a, t.and_(pos, t.cu(31))), is_signed ? t.sel(t.slt(a, t.c0), t.cffff_ffff, t.c0) : t.c0);
    u32 r;
    if (is_signed) {
        // sign-extend from bit len - 1
        const u32 up = t.isub(t.c31, t.and_(t.isub(len, t.c1), t.cu(31)));
        r = t.sar(t.shl(shifted, up), up);
        r = t.sel(t.ult(pos, t.cu(32)), r, shifted);  // past the top: the sign, which `shifted` holds there
        r = t.sel(t.ieq(asked, t.c0), t.c0, r);
    } else {
        const u32 mask = t.sel(t.ieq(len, t.cu(32)), t.cffff_ffff, t.isub(t.shl(t.c1, t.and_(len, t.cu(31))), t.c1));
        r = t.and_(shifted, mask);
    }
    t.st_reg(i.rd(), r);
}

void op_popc(Tx& t, const MxInst& i) {
    if (!t.bits_ok(i, operand_mask(i.form) | bit(40))) return;
    u32 v = t.src_b_u32();
    if (mx_bits(i.word, 40, 1)) v = t.not_(v);
    t.st_reg(i.rd(), t.m.op(spv::Op::OpBitCount, t.t_u32, {v}));
}

void op_flo(Tx& t, const MxInst& i) {
    // FLO.<U32|S32>[.SH] Rd, B: the position of the highest set bit (of the highest zero bit for a negative signed value) from bit 0, or all ones for none; .SH 41 counts
    // from the top (31 - position); invert 40; signed 48
    if (!t.bits_ok(i, operand_mask(i.form) | bit(40) | bit(41) | bit(48))) return;
    u32 v = t.src_b_u32();
    if (mx_bits(i.word, 40, 1)) v = t.not_(v);
    const bool is_signed = mx_bits(i.word, 48, 1);
    u32 pos = t.as_u(t.ext(is_signed ? GLSLstd450FindSMsb : GLSLstd450FindUMsb, t.t_s32, {is_signed ? t.as_s(v) : v}));
    if (!is_signed) pos = t.as_u(t.m.op(spv::Op::OpBitcast, t.t_s32, {pos}));
    const u32 none = t.ieq(pos, t.cffff_ffff);
    if (mx_bits(i.word, 41, 1)) pos = t.sel(none, t.cffff_ffff, t.isub(t.c31, pos));
    t.st_reg(i.rd(), pos);
}

void op_shf(Tx& t, const MxInst& i) {
    // SHF.<L|R> Rd, Ra, B, Rc: a funnel shift of the 64-bit value Rc:Ra (Ra the low word at 8..15, Rc the high word at 39..46) by B, a register or a 6-bit immediate at 20..25 (the
    // type is inside the field of the other ops' 20-bit immediate). The data type at 37..38 is 0 for the 32-bit funnel (the only one the game uses: a word with bits 37..38, or
    // with the flags' 47, is declined), whose shift amount clamps at 32 (wrap 50: modulo 32), as PTX's shf.b32 does. SHF.L
    // gives the HIGH word of the shifted value; .HI (48) on a left shift is an illegal encoding. SHF.R gives the low word, or the high word with .HI. Independent sources: Mesa
    // NAK's SM50 encoder (MIT: "if we're shifting left, the HW will throw an illegal instruction encoding error if we set .high and will give us the high part anyway") and
    // PTX's shf.l/shf.r (upper and lower 32 bits). All 1,357 SHF words of the game are SHF.L Rx, RZ, 7, Rx: Rx << 7 (before m4j.1 the translator gave the low word: 0).
    const bool imm = i.form == MxForm::Imm;
    if (!t.bits_ok(i, (imm ? span(20, 6) : operand_mask(i.form)) | span(39, 8) | bit(48) | bit(50))) return;
    const bool left = i.op == MxOp::SHF_L, hi = mx_bits(i.word, 48, 1), wrap = mx_bits(i.word, 50, 1);
    if (left && hi) {
        t.note_unsupported("SHF.L with .HI (bit 48): an illegal encoding on Maxwell");
        return;
    }
    t.m.capability(spv::Capability::Int64);
    if (!t.t_u64) t.t_u64 = t.m.type_int(64, false);
    const u32 lo = t.ld_reg(i.ra()), hi_word = t.ld_reg(i.rc());
    u32 n = imm ? t.cu(static_cast<u32>(mx_bits(i.word, 20, 6))) : t.src_b_u32();
    n = wrap ? t.and_(n, t.cu(31)) : t.sel(t.ult(n, t.cu(32)), n, t.cu(32));
    const u32 wide = t.m.op(spv::Op::OpBitwiseOr, t.t_u64,
                            {t.m.op(spv::Op::OpShiftLeftLogical, t.t_u64, {t.m.op(spv::Op::OpUConvert, t.t_u64, {hi_word}), t.cu(32)}), t.m.op(spv::Op::OpUConvert, t.t_u64, {lo})});
    const u32 shifted = t.m.op(left ? spv::Op::OpShiftLeftLogical : spv::Op::OpShiftRightLogical, t.t_u64, {wide, n});
    const u32 word = (left || hi) ? t.m.op(spv::Op::OpShiftRightLogical, t.t_u64, {shifted, t.cu(32)}) : shifted;
    t.st_reg(i.rd(), t.m.op(spv::Op::OpUConvert, t.t_u32, {word}));
}

// ---- predicates -------------------------------------------------------------------------------------------------------------------------------

void op_psetp(Tx& t, const MxInst& i) {
    // PSETP.<bop>.<bop> Pd, Pd2, Pa, Pb, Pc: Pd2 0..2, Pd 3..5, Pa 12..14 (negate 15), first op 24..25, Pb 29..31 (negate 32), Pc 39..41 (negate 42), second op 45..46.
    // PSET additionally writes Rd (bf 44: 1.0, else all ones) and has cc 47.
    const bool set = i.op == MxOp::PSET;
    if (!t.bits_ok(i, span(0, 6) | span(12, 4) | span(24, 2) | span(29, 4) | span(39, 4) | span(45, 2) | (set ? bit(44) | bit(47) : 0))) return;
    const u32 pa = t.ld_pred(static_cast<u32>(mx_bits(i.word, 12, 3)), mx_bits(i.word, 15, 1));
    const u32 pb = t.ld_pred(static_cast<u32>(mx_bits(i.word, 29, 3)), mx_bits(i.word, 32, 1));
    const u32 pc = t.ld_pred(static_cast<u32>(mx_bits(i.word, 39, 3)), mx_bits(i.word, 42, 1));
    const u32 op1 = static_cast<u32>(mx_bits(i.word, 24, 2)), op2 = static_cast<u32>(mx_bits(i.word, 45, 2));
    const u32 first = bool_op(t, op1, pa, pb);
    const u32 result = bool_op(t, op2, first, pc);
    if (set) {
        const u32 value = t.sel(result, mx_bits(i.word, 44, 1) ? t.cu(0x3F800000u) : t.cffff_ffff, t.c0);
        t.st_reg(i.rd(), value);
        if (mx_bits(i.word, 47, 1)) set_cc_logic(t, value);
        return;
    }
    t.st_pred(static_cast<u32>(mx_bits(i.word, 3, 3)), result);
    t.st_pred(static_cast<u32>(mx_bits(i.word, 0, 3)), bool_op(t, op2, t.bnot(first), pc));
}

void op_csetp(Tx& t, const MxInst& i) {
    // CSETP.<cc> Pd, Pd2, Pc: the condition code test at 8..12, Pd2 0..2, Pd 3..5, Pc 39..41 (negate 42), bop 45..46
    if (!t.bits_ok(i, span(0, 13) | span(39, 4) | span(45, 2))) return;
    const u32 c = t.cc_test(static_cast<u32>(mx_bits(i.word, 8, 5)));
    const u32 pc = t.ld_pred(static_cast<u32>(mx_bits(i.word, 39, 3)), mx_bits(i.word, 42, 1));
    const u32 op = static_cast<u32>(mx_bits(i.word, 45, 2));
    t.st_pred(static_cast<u32>(mx_bits(i.word, 3, 3)), bool_op(t, op, c, pc));
    t.st_pred(static_cast<u32>(mx_bits(i.word, 0, 3)), bool_op(t, op, t.bnot(c), pc));
}

void op_r2p(Tx& t, const MxInst& i) {
    // R2P.PR Ra, mask: P0..P6 take the bits of Ra (byte 41..42) selected by the mask (B's low 7 bits); bit 40 would select the condition codes (not built)
    if (!t.bits_ok(i, operand_mask(i.form) | span(40, 3))) return;
    if (mx_bits(i.word, 40, 1)) {
        t.note_unsupported("R2P.CC");
        return;
    }
    const u32 value = t.shr(t.ld_reg(i.ra()), t.cu(static_cast<u32>(mx_bits(i.word, 41, 2)) * 8));
    const u32 mask = t.src_b_u32();
    for (u32 k = 0; k < 7; ++k) {
        const u32 selected = t.ine(t.and_(mask, t.cu(1u << k)), t.c0);
        const u32 bit_value = t.ine(t.and_(value, t.cu(1u << k)), t.c0);
        const u32 old = t.m.op(spv::Op::OpLoad, t.t_bool, {t.pred_ptr(k)});
        t.st_pred(k, t.selb(selected, bit_value, old));
    }
}

// ---- XMAD: the 16 by 16 bit multiply-add the compiler builds 32-bit products from ------------------------------------------------------------------

void op_xmad(Tx& t, const MxInst& i) {
    // XMAD Rd, Ra, B, Rc: (Ra half) * (B half) + the addend. Reading of the layouts, established from the game's own 32-bit multiply sequences
    // (XMAD, XMAD.MRG with B.H1, XMAD.PSL.CBCC with A.H1 and B.H1 give a * b modulo 2^32): B.H1 at 35 (register form) or 56 (the constant form), PSL 36, MRG 37,
    // extend 38, cc 47, signed a 48, signed b 49, mode 50..52 (0 none, 1 CLO, 2 CHI, 3 CSFU, 4 CBCC), A.H1 53. The immediate form has a 16-bit immediate at 20..35.
    // The constant form (B from a bank, C the register at 39) has its own layout (envytools gm107.c): B.H1 52, mode 50..51 (no CBCC), extend 54, PSL 55, MRG 56, because the bank
    // field takes 34..38. Before M4f.2 that form was read with the register form's layout and B.H1 at 56, so its 1,024 game words (B.H1 and MRG together) ran as CBCC without the
    // merge: exact only while the constant or the register stayed below 65,536.
    const bool cbuf_form = i.form == MxForm::CbufReg;
    u64 mask = bit(47) | bit(48) | bit(49) | bit(53) | (cbuf_form ? span(50, 2) | bit(52) | bit(54) | bit(55) | bit(56) : span(50, 3) | bit(36) | bit(37) | bit(38));
    unsigned b_h1_bit = 35;
    switch (i.form) {
        case MxForm::Reg: mask |= span(20, 8) | span(39, 8) | bit(35); break;
        case MxForm::Imm: mask |= span(20, 16) | span(39, 8); break;
        case MxForm::CbufReg: mask |= span(20, 19) | span(39, 8); b_h1_bit = 52; break;
        default: t.note_unsupported(shader_op_name(i)); return;
    }
    if (!t.bits_ok(i, mask)) return;
    const u32 mode = static_cast<u32>(mx_bits(i.word, 50, cbuf_form ? 2 : 3));
    const bool psl = mx_bits(i.word, cbuf_form ? 55 : 36, 1), mrg = mx_bits(i.word, cbuf_form ? 56 : 37, 1), extend = mx_bits(i.word, cbuf_form ? 54 : 38, 1);
    if (mode == 3) {
        t.note_unsupported("XMAD.CSFU");
        return;
    }
    const bool sign_a = mx_bits(i.word, 48, 1), sign_b = mx_bits(i.word, 49, 1);
    const u32 a = t.ld_reg(i.ra());
    u32 b, c;
    if (i.form == MxForm::Imm) {
        b = t.cu(static_cast<u32>(mx_bits(i.word, 20, 16)));
        c = t.ld_reg(i.rc());
    } else {
        b = t.src_b_u32();
        c = t.ld_reg(i.rc());
    }
    auto half = [&](u32 v, bool high, bool is_signed) {
        if (high) return is_signed ? t.bit_extract_s(v, t.cu(16), t.cu(16)) : t.bit_extract(v, t.cu(16), t.cu(16));
        return is_signed ? t.bit_extract_s(v, t.c0, t.cu(16)) : t.bit_extract(v, t.c0, t.cu(16));
    };
    const u32 a16 = half(a, mx_bits(i.word, 53, 1), sign_a);
    const u32 b16 = i.form == MxForm::Imm ? (sign_b ? t.bit_extract_s(b, t.c0, t.cu(16)) : b) : half(b, mx_bits(i.word, b_h1_bit, 1), sign_b);
    u32 product = t.imul(a16, b16);
    if (psl) product = t.shl(product, t.cu(16));
    u32 addend = c;
    if (mode == 1) addend = t.and_(c, t.c0xFFFF);
    else if (mode == 2) addend = t.shr(c, t.cu(16));
    else if (mode == 4) addend = t.iadd(c, t.shl(b, t.cu(16)));
    const u32 cin = extend ? t.sel(t.ld_cc(2), t.c1, t.c0) : t.c0;
    const Sum s = add_with_carry(t, product, addend, cin);
    u32 result = s.value;
    if (mrg) result = t.or_(t.shl(t.and_(b, t.c0xFFFF), t.cu(16)), t.and_(result, t.c0xFFFF));
    t.st_reg(i.rd(), result);
    if (mx_bits(i.word, 47, 1)) set_cc_result(t, result, s.carry, s.overflow);
}

// ---- LEA ----------------------------------------------------------------------------------------------------------------------------------------------

void op_lea(Tx& t, const MxInst& i) {
    // LEA.LO Rd, Ra, B, shift: (Ra << shift) + B (the low word). The shift is at 39..43 (the position of ISCADD's). The game's words (118 stages) have shift 3, no carry flag
    // and bits 48..50 all set; those three bits are part of the opcode here, and the carry out (.CC), the extend and LEA.HI are not built (nothing in the game uses them).
    if (i.op != MxOp::LEA_LO) {
        t.note_unsupported(shader_op_name(i));
        return;
    }
    if (!t.bits_ok(i, operand_mask(i.form) | span(39, 5) | span(48, 3))) return;
    if (mx_bits(i.word, 48, 3) != 7) {
        t.note_unsupported("LEA.LO with bits 48-50 other than all set");
        return;
    }
    t.st_reg(i.rd(), t.iadd(t.shl(t.ld_reg(i.ra()), t.cu(static_cast<u32>(mx_bits(i.word, 39, 5)))), t.src_b_u32()));
}

// ---- half precision: two f16 lanes in a register ----------------------------------------------------------------------------------------------------

// The lanes are computed in f32 on the unpacked halves (an f16 operand is exact in f32) and packed back with the device's round to nearest (PackHalf2x16): a sum of two
// halves whose exponents are far apart is rounded twice (to f32, then to f16), the one place where this can differ from a single rounding; shader --check-alu bounds it.

u32 unpack_half2(Tx& t, u32 packed) { return t.ext(GLSLstd450UnpackHalf2x16, t.t_v2f32, {packed}); }
u32 pack_half2(Tx& t, u32 pair) { return t.ext(GLSLstd450PackHalf2x16, t.t_u32, {pair}); }
u32 lane_of(Tx& t, u32 pair, u32 index) { return t.m.op(spv::Op::OpCompositeExtract, t.t_f32, {pair, index}); }
u32 make_pair(Tx& t, u32 x, u32 y) { return t.m.op(spv::Op::OpCompositeConstruct, t.t_v2f32, {x, y}); }

// Swizzle of an operand register: 0 the register holds an f32 (converted to f16, in both lanes), 1 the halves as they are, 2 the low half in both lanes, 3 the high half in both.
u32 half_source(Tx& t, u32 value, u32 swizzle) {
    switch (swizzle & 3) {
        case 1: {
            const u32 f = t.bits_to_f(value);
            return unpack_half2(t, pack_half2(t, make_pair(t, f, f)));
        }
        case 0: return unpack_half2(t, value);
        case 2: {
            const u32 x = lane_of(t, unpack_half2(t, value), 0);
            return make_pair(t, x, x);
        }
        default: {
            const u32 y = lane_of(t, unpack_half2(t, value), 1);
            return make_pair(t, y, y);
        }
    }
}

// FTZ on a half: magnitudes below the smallest normal f16 (2^-14) become a zero of the same sign.
u32 ftz_half_lane(Tx& t, u32 x) {
    const u32 small = t.m.op(spv::Op::OpFOrdLessThan, t.t_bool, {t.fabs_(x), t.cf(6.103515625e-05f)});
    return t.selb_f(small, t.bits_to_f(t.and_(t.f_to_bits(x), t.c0x80000000)), x);
}

template <class Fn>
u32 map_lanes(Tx& t, u32 pair, Fn fn) {
    return make_pair(t, fn(lane_of(t, pair, 0)), fn(lane_of(t, pair, 1)));
}

u32 modify_half_pair(Tx& t, u32 pair, bool neg, bool abs, bool ftz) {
    if (ftz) pair = map_lanes(t, pair, [&](u32 x) { return ftz_half_lane(t, x); });
    if (abs) pair = map_lanes(t, pair, [&](u32 x) { return t.fabs_(x); });
    if (neg) pair = t.m.op(spv::Op::OpFNegate, t.t_v2f32, {pair});
    return pair;
}

void op_hadd2(Tx& t, const MxInst& i) {
    // HADD2.<merge> Rd, Ra, B: lane-wise a + b on two halves. Register form: swizzle b 28..29, abs b 30, neg b 31, saturate 32, ftz 39, neg a 43, abs a 44, swizzle a 47..48
    // (0 halves, 1 f32, 2 low in both, 3 high in both), merge 49..50 (0 both lanes, 1 f32 of lane 0, 2 lane 0 into the low half keeping the high half of Rd, 3 lane 1 into the
    // high half). Immediate form: the lanes of B are f16 values with their low 6 bits zero: low lane = bits 20..28 << 6 | bit 29 << 15, high lane = bits 30..38 << 6 |
    // bit 56 << 15; saturate is bit 52. The game's 372 words are -RZ + (1.0, 1.0) with merge 2: bit positions checked against them (the constant form, HMUL2, HFMA2, HSET2 and
    // the 32I forms are not built: no word of the game uses them).
    if (i.form != MxForm::Reg && i.form != MxForm::Imm) {
        t.note_unsupported(shader_op_name(i));
        return;
    }
    const bool imm = i.form == MxForm::Imm;
    u64 mask = bit(39) | bit(43) | bit(44) | span(47, 4) | bit(imm ? 52 : 32);
    mask |= imm ? (span(20, 19) | bit(56)) : (span(20, 8) | span(28, 4));
    if (!t.bits_ok(i, mask)) return;
    const bool ftz = mx_bits(i.word, 39, 1);
    u32 a = half_source(t, t.ld_reg(i.ra()), static_cast<u32>(mx_bits(i.word, 47, 2)));
    a = modify_half_pair(t, a, mx_bits(i.word, 43, 1), mx_bits(i.word, 44, 1), ftz);
    u32 b;
    if (imm) {
        const u32 packed = static_cast<u32>((mx_bits(i.word, 20, 9) << 6) | (mx_bits(i.word, 29, 1) << 15) | (mx_bits(i.word, 30, 9) << 22) | (mx_bits(i.word, 56, 1) << 31));
        b = unpack_half2(t, t.cu(packed));
        b = modify_half_pair(t, b, false, false, ftz);
    } else {
        b = half_source(t, t.ld_reg(i.rb()), static_cast<u32>(mx_bits(i.word, 28, 2)));
        b = modify_half_pair(t, b, mx_bits(i.word, 31, 1), mx_bits(i.word, 30, 1), ftz);
    }
    u32 r = t.m.op(spv::Op::OpFAdd, t.t_v2f32, {a, b});
    if (mx_bits(i.word, imm ? 52 : 32, 1)) r = map_lanes(t, r, [&](u32 x) { return t.fsat(x); });
    // the result is rounded to f16 by the packing; a flush applies to what the half would hold
    u32 packed = pack_half2(t, r);
    if (ftz) packed = pack_half2(t, map_lanes(t, unpack_half2(t, packed), [&](u32 x) { return ftz_half_lane(t, x); }));
    u32 value;
    switch (mx_bits(i.word, 49, 2)) {
        case 0: value = packed; break;
        case 1: value = t.f_to_bits(lane_of(t, unpack_half2(t, packed), 0)); break;
        case 2: value = t.or_(t.and_(t.ld_reg(i.rd()), t.c0xFFFF0000), t.and_(packed, t.c0xFFFF)); break;
        default: value = t.or_(t.and_(t.ld_reg(i.rd()), t.c0xFFFF), t.and_(packed, t.c0xFFFF0000)); break;
    }
    t.st_reg(i.rd(), value);
}

void op_hsetp2(Tx& t, const MxInst& i) {
    // HSETP2.<cmp>.<bop>[.H_AND] Pd, Pd2, Ra, Rb, Pc (register form): compares the two lanes. Pd2 0..2, Pd 3..5, swizzle b 28..29, abs b 30, neg b 31, comparison 35..38 (the
    // FSETP codes), Pc 39..41 (negate 42), neg a 43, abs a 44, bop 45..46, swizzle a 47..48, H_AND 49. With H_AND both predicates come from the AND of the two lanes' results
    // (Pd2 from its negation); without it Pd comes from lane 0 and Pd2 from lane 1. The game's 372 words compare a half against RZ for equality (the bit
    // positions of those are checked against them); the flush flag (bit 6), the constant and immediate forms are not built.
    if (i.form != MxForm::Reg) {
        t.note_unsupported(shader_op_name(i));
        return;
    }
    if (!t.bits_ok(i, span(0, 6) | span(20, 8) | span(28, 4) | span(35, 4) | span(39, 4) | bit(43) | bit(44) | span(45, 2) | span(47, 2) | bit(49))) return;
    if (mx_bits(i.word, 6, 1)) {
        t.note_unsupported("HSETP2 with half-subnormal flushing");
        return;
    }
    u32 a = half_source(t, t.ld_reg(i.ra()), static_cast<u32>(mx_bits(i.word, 47, 2)));
    a = modify_half_pair(t, a, mx_bits(i.word, 43, 1), mx_bits(i.word, 44, 1), false);
    u32 b = half_source(t, t.ld_reg(i.rb()), static_cast<u32>(mx_bits(i.word, 28, 2)));
    b = modify_half_pair(t, b, mx_bits(i.word, 31, 1), mx_bits(i.word, 30, 1), false);
    const u32 code = static_cast<u32>(mx_bits(i.word, 35, 4));
    const u32 first = fcompare(t, code, lane_of(t, a, 0), lane_of(t, b, 0)), second = fcompare(t, code, lane_of(t, a, 1), lane_of(t, b, 1));
    const u32 pc = t.ld_pred(static_cast<u32>(mx_bits(i.word, 39, 3)), mx_bits(i.word, 42, 1));
    const u32 op = static_cast<u32>(mx_bits(i.word, 45, 2));
    u32 p_d, p_d2;
    if (mx_bits(i.word, 49, 1)) {
        const u32 both = t.band(first, second);
        p_d = bool_op(t, op, both, pc);
        p_d2 = bool_op(t, op, t.bnot(both), pc);
    } else {
        p_d = bool_op(t, op, first, pc);
        p_d2 = bool_op(t, op, second, pc);
    }
    t.st_pred(static_cast<u32>(mx_bits(i.word, 3, 3)), p_d);
    t.st_pred(static_cast<u32>(mx_bits(i.word, 0, 3)), p_d2);
}

}  // namespace

// ---- the dispatch ------------------------------------------------------------------------------------------------------------------------------

bool Tx::translate_alu(const MxInst& i) {
    switch (i.op) {
        case MxOp::FADD:
        case MxOp::FADD32I: op_fadd(*this, i); return true;
        case MxOp::FMUL:
        case MxOp::FMUL32I: op_fmul(*this, i); return true;
        case MxOp::FFMA:
        case MxOp::FFMA32I: op_ffma(*this, i); return true;
        case MxOp::FMNMX: op_fmnmx(*this, i); return true;
        case MxOp::FSET: op_fset(*this, i); return true;
        case MxOp::FSETP: op_fsetp(*this, i); return true;
        case MxOp::FCMP: op_fcmp(*this, i); return true;
        case MxOp::MUFU: op_mufu(*this, i); return true;
        case MxOp::RRO: op_rro(*this, i); return true;
        case MxOp::F2F: op_f2f(*this, i); return true;
        case MxOp::F2I: op_f2i(*this, i); return true;
        case MxOp::I2F: op_i2f(*this, i); return true;
        case MxOp::I2I: op_i2i(*this, i); return true;
        case MxOp::IADD:
        case MxOp::IADD32I: op_iadd(*this, i); return true;
        case MxOp::IADD3: op_iadd3(*this, i); return true;
        case MxOp::ISCADD:
        case MxOp::ISCADD32I: op_iscadd(*this, i); return true;
        case MxOp::ISETP: op_isetp(*this, i); return true;
        case MxOp::ISET: op_iset(*this, i); return true;
        case MxOp::ICMP: op_icmp(*this, i); return true;
        case MxOp::IMNMX: op_imnmx(*this, i); return true;
        case MxOp::SEL: op_sel(*this, i); return true;
        case MxOp::MOV:
        case MxOp::MOV32I: op_mov(*this, i); return true;
        case MxOp::LOP:
        case MxOp::LOP32I: op_lop(*this, i); return true;
        case MxOp::LOP3: op_lop3(*this, i); return true;
        case MxOp::SHL: op_shl(*this, i); return true;
        case MxOp::SHR: op_shr(*this, i); return true;
        case MxOp::SHF_L:
        case MxOp::SHF_R: op_shf(*this, i); return true;
        case MxOp::BFE: op_bfe(*this, i); return true;
        case MxOp::POPC: op_popc(*this, i); return true;
        case MxOp::FLO: op_flo(*this, i); return true;
        case MxOp::PSETP:
        case MxOp::PSET: op_psetp(*this, i); return true;
        case MxOp::CSETP: op_csetp(*this, i); return true;
        case MxOp::R2P: op_r2p(*this, i); return true;
        case MxOp::XMAD: op_xmad(*this, i); return true;
        case MxOp::LEA_LO:
        case MxOp::LEA_HI: op_lea(*this, i); return true;
        case MxOp::HADD2: op_hadd2(*this, i); return true;
        case MxOp::HSETP2: op_hsetp2(*this, i); return true;
        default: return false;
    }
}

// ---- the check tool's test mode --------------------------------------------------------------------------------------------------------------------------

// Set 0, binding 0: a storage buffer of words. Invocation g (the workgroup id) owns the words from g * stride: the registers R0 to R(n-1), P0 to P6 (as 0 or 1), the
// condition flags Z, S, C, O; the shader loads them first and stores them last.
u32 Tx::alu_test_prologue() {
    const u32 n = options.test_register_count;
    const u32 stride = n + 11 + 3;
    const u32 array = m.type_runtime_array(t_u32);
    m.decorate(array, spv::Decoration::ArrayStride, {4});
    const u32 block = m.type_struct({array});
    m.decorate(block, spv::Decoration::Block);
    m.member_decorate(block, 0, spv::Decoration::Offset, {0});
    test_buffer = m.global_variable(m.type_pointer(spv::StorageClass::StorageBuffer, block), spv::StorageClass::StorageBuffer);
    m.decorate(test_buffer, spv::Decoration::DescriptorSet, {7});
    m.decorate(test_buffer, spv::Decoration::Binding, {0});
    const u32 gid = m.op(spv::Op::OpCompositeExtract, t_u32, {builtin_uvec3(spv::BuiltIn::GlobalInvocationId, global_id_var), 0});
    test_base = imul(gid, cu(stride));
    auto slot = [&](u32 index) { return m.op(spv::Op::OpAccessChain, m.type_pointer(spv::StorageClass::StorageBuffer, t_u32), {test_buffer, c0, iadd(test_base, cu(index))}); };
    for (u32 r = 0; r < n; ++r) m.op_void(spv::Op::OpStore, {reg_ptr(r), m.op(spv::Op::OpLoad, t_u32, {slot(r)})});
    for (u32 p = 0; p < 7; ++p) m.op_void(spv::Op::OpStore, {pred_ptr(p), ine(m.op(spv::Op::OpLoad, t_u32, {slot(n + p)}), c0)});
    for (u32 f = 0; f < 4; ++f) m.op_void(spv::Op::OpStore, {cc_ptr(f), ine(m.op(spv::Op::OpLoad, t_u32, {slot(n + 7 + f)}), c0)});
    if (options.flow_test) {
        test_sink_var = m.local_variable(p_func_u32, c0);
        test_timeout_var = m.local_variable(p_func_u32, c0);
        test_path_var = m.local_variable(p_func_u32, c0);
        test_budget_var = m.local_variable(p_func_u32, cu(options.test_budget ? options.test_budget : 4096));
    }
    return test_base;
}

void Tx::alu_test_epilogue() {
    const u32 n = options.test_register_count;
    auto slot = [&](u32 index) { return m.op(spv::Op::OpAccessChain, m.type_pointer(spv::StorageClass::StorageBuffer, t_u32), {test_buffer, c0, iadd(test_base, cu(index))}); };
    for (u32 r = 0; r < n; ++r) m.op_void(spv::Op::OpStore, {slot(r), m.op(spv::Op::OpLoad, t_u32, {reg_ptr(r)})});
    for (u32 p = 0; p < 7; ++p) m.op_void(spv::Op::OpStore, {slot(n + p), sel(m.op(spv::Op::OpLoad, t_bool, {pred_ptr(p)}), c1, c0)});
    for (u32 f = 0; f < 4; ++f) m.op_void(spv::Op::OpStore, {slot(n + 7 + f), sel(m.op(spv::Op::OpLoad, t_bool, {cc_ptr(f)}), c1, c0)});
    if (options.flow_test) {
        m.op_void(spv::Op::OpStore, {slot(n + 11), m.op(spv::Op::OpLoad, t_u32, {test_sink_var})});
        m.op_void(spv::Op::OpStore, {slot(n + 12), m.op(spv::Op::OpLoad, t_u32, {test_timeout_var})});
        m.op_void(spv::Op::OpStore, {slot(n + 13), m.op(spv::Op::OpLoad, t_u32, {test_path_var})});  // the hash of the sequence of blocks the invocation executed
    }
}

// A stage that has run out of its block budget stores only these three words (the registers stay as the buffer had them): the epilogue is repeated at every block start, so
// it has to be short for the module to be of a size the driver compiles in reasonable time.
void Tx::alu_test_timeout_exit() {
    const u32 n = options.test_register_count;
    auto slot = [&](u32 index) { return m.op(spv::Op::OpAccessChain, m.type_pointer(spv::StorageClass::StorageBuffer, t_u32), {test_buffer, c0, iadd(test_base, cu(index))}); };
    m.op_void(spv::Op::OpStore, {slot(n + 11), m.op(spv::Op::OpLoad, t_u32, {test_sink_var})});
    m.op_void(spv::Op::OpStore, {slot(n + 12), c1});
    m.op_void(spv::Op::OpStore, {slot(n + 13), m.op(spv::Op::OpLoad, t_u32, {test_path_var})});
}

}  // namespace ttyd
