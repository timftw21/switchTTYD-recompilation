#include "recompiler/a64_internal.h"

// Scalar floating point, Advanced SIMD (vector and scalar), the AES/SHA crypto extensions
// and the Advanced SIMD structure loads and stores of ARMv8.0-A. Encoding tables follow
// DDI 0487 section C4.1.67 "Data Processing -- Scalar Floating-Point and Advanced SIMD" and
// the Advanced SIMD load/store structure tables. ARMv8.1+ additions (RDM, dot product,
// FP16 arithmetic, FCMLA, SHA3, ...) are unallocated here and decode to Op::Invalid.

namespace ttyd::a64::detail {

namespace {

using O = Op;

constexpr Arr arr_sq(u32 size, bool q) {
    switch (size) {
    case 0: return q ? Arr::B16 : Arr::B8;
    case 1: return q ? Arr::H8 : Arr::H4;
    case 2: return q ? Arr::S4 : Arr::S2;
    default: return q ? Arr::D2 : Arr::D1;
    }
}
constexpr Arr elem_arr(u32 size) { return size == 0 ? Arr::B : size == 1 ? Arr::H : size == 2 ? Arr::S : Arr::D; }
// The 128-bit arrangement whose elements are twice as wide as `size` (8H, 4S, 2D).
constexpr Arr double_arr(u32 size) { return size == 0 ? Arr::H8 : size == 1 ? Arr::S4 : Arr::D2; }
// Single (sz = 0) or double (sz = 1) precision vector; the 64-bit double form does not exist.
constexpr Arr fp_arr(u32 sz, bool q) { return sz ? (q ? Arr::D2 : Arr::None) : (q ? Arr::S4 : Arr::S2); }

// Fills the registers of a vector instruction and the element size.
void vec_regs(Insn& i, Arr d, Arr n, Arr m = Arr::None) {
    const u32 w = i.word;
    i.rd = vreg(field(w, 4, 0), d);
    i.rn = vreg(field(w, 9, 5), n);
    if (m != Arr::None) i.rm = vreg(field(w, 20, 16), m);
    i.size = static_cast<u8>(arr_element_bits(d));
}

// Scalar SIMD&FP registers; `bits` selects B, H, S or D.
void scalar_regs(Insn& i, u32 d_bits, u32 n_bits, u32 m_bits = 0) {
    const u32 w = i.word;
    i.rd = fpr(field(w, 4, 0), d_bits);
    i.rn = fpr(field(w, 9, 5), n_bits);
    if (m_bits) i.rm = fpr(field(w, 20, 16), m_bits);
    i.size = static_cast<u8>(d_bits);
}

// ---------------------------------------------------------------------------------------
// Advanced SIMD three same
// ---------------------------------------------------------------------------------------

bool simd_three_same(Insn& i) {
    const u32 w = i.word;
    const bool q = bit(w, 30), u = bit(w, 29);
    const u32 size = field(w, 23, 22), opcode = field(w, 15, 11);
    i.form = Form::Reg;
    auto integer = [&](O op0, O op1, bool allow_d = true) {  // U selects between two ops
        if (size == 3 && (!allow_d || !q)) return false;
        i.op = u ? op1 : op0;
        vec_regs(i, arr_sq(size, q), arr_sq(size, q), arr_sq(size, q));
        return true;
    };
    switch (opcode) {
    case 0b00000: return integer(O::Shadd, O::Uhadd, false);
    case 0b00001: return integer(O::Sqadd, O::Uqadd);
    case 0b00010: return integer(O::Srhadd, O::Urhadd, false);
    case 0b00011: {  // bitwise: size selects the operation
        static constexpr O ops[2][4] = {{O::And, O::Bic, O::Orr, O::Orn}, {O::Eor, O::Bsl, O::Bit, O::Bif}};
        i.op = ops[u][size];
        vec_regs(i, q ? Arr::B16 : Arr::B8, q ? Arr::B16 : Arr::B8, q ? Arr::B16 : Arr::B8);
        return true;
    }
    case 0b00100: return integer(O::Shsub, O::Uhsub, false);
    case 0b00101: return integer(O::Sqsub, O::Uqsub);
    case 0b00110: return integer(O::Cmgt, O::Cmhi);
    case 0b00111: return integer(O::Cmge, O::Cmhs);
    case 0b01000: return integer(O::Sshl, O::Ushl);
    case 0b01001: return integer(O::Sqshl, O::Uqshl);
    case 0b01010: return integer(O::Srshl, O::Urshl);
    case 0b01011: return integer(O::Sqrshl, O::Uqrshl);
    case 0b01100: return integer(O::Smax, O::Umax, false);
    case 0b01101: return integer(O::Smin, O::Umin, false);
    case 0b01110: return integer(O::Sabd, O::Uabd, false);
    case 0b01111: return integer(O::Saba, O::Uaba, false);
    case 0b10000: return integer(O::Add, O::Sub);
    case 0b10001: return integer(O::Cmtst, O::Cmeq);
    case 0b10010: return integer(O::Mla, O::Mls, false);
    case 0b10011:
        if (u && size != 0) return false;  // PMUL: bytes only
        return integer(O::Mul, O::Pmul, false);
    case 0b10100: return integer(O::Smaxp, O::Umaxp, false);
    case 0b10101: return integer(O::Sminp, O::Uminp, false);
    case 0b10110:
        if (size != 1 && size != 2) return false;
        return integer(O::Sqdmulh, O::Sqrdmulh, false);
    case 0b10111:
        if (u) return false;
        return integer(O::Addp, O::Addp);
    default: break;
    }
    // Floating point: size<1> selects the operation, size<0> the precision.
    const u32 sz = size & 1, hi = size >> 1;
    const Arr arr = fp_arr(sz, q);
    if (arr == Arr::None) return false;
    O op = O::Invalid;
    switch (opcode) {
    case 0b11000: op = u ? (hi ? O::Fminnmp : O::Fmaxnmp) : (hi ? O::Fminnm : O::Fmaxnm); break;
    case 0b11001: op = u ? O::Invalid : (hi ? O::Fmls : O::Fmla); break;
    case 0b11010: op = u ? (hi ? O::Fabd : O::Faddp) : (hi ? O::Fsub : O::Fadd); break;
    case 0b11011: op = hi ? O::Invalid : (u ? O::Fmul : O::Fmulx); break;
    case 0b11100: op = u ? (hi ? O::Fcmgt : O::Fcmge) : (hi ? O::Invalid : O::Fcmeq); break;
    case 0b11101: op = u ? (hi ? O::Facgt : O::Facge) : O::Invalid; break;
    case 0b11110: op = u ? (hi ? O::Fminp : O::Fmaxp) : (hi ? O::Fmin : O::Fmax); break;
    case 0b11111: op = u ? (hi ? O::Invalid : O::Fdiv) : (hi ? O::Frsqrts : O::Frecps); break;
    default: break;
    }
    if (op == O::Invalid) return false;
    i.op = op;
    vec_regs(i, arr, arr, arr);
    return true;
}

bool scalar_three_same(Insn& i) {
    const u32 w = i.word;
    const bool u = bit(w, 29);
    const u32 size = field(w, 23, 22), opcode = field(w, 15, 11);
    i.form = Form::Reg;
    auto integer = [&](O op0, O op1, bool only_d) {
        if (only_d && size != 3) return false;
        i.op = u ? op1 : op0;
        scalar_regs(i, 8u << size, 8u << size, 8u << size);
        return true;
    };
    switch (opcode) {
    case 0b00001: return integer(O::Sqadd, O::Uqadd, false);
    case 0b00101: return integer(O::Sqsub, O::Uqsub, false);
    case 0b00110: return integer(O::Cmgt, O::Cmhi, true);
    case 0b00111: return integer(O::Cmge, O::Cmhs, true);
    case 0b01000: return integer(O::Sshl, O::Ushl, true);
    case 0b01001: return integer(O::Sqshl, O::Uqshl, false);
    case 0b01010: return integer(O::Srshl, O::Urshl, true);
    case 0b01011: return integer(O::Sqrshl, O::Uqrshl, false);
    case 0b10000: return integer(O::Add, O::Sub, true);
    case 0b10001: return integer(O::Cmtst, O::Cmeq, true);
    case 0b10110:
        if (size != 1 && size != 2) return false;
        return integer(O::Sqdmulh, O::Sqrdmulh, false);
    default: break;
    }
    const u32 sz = size & 1, hi = size >> 1;
    O op = O::Invalid;
    switch (opcode) {
    case 0b11010: op = u && hi ? O::Fabd : O::Invalid; break;
    case 0b11011: op = !u && !hi ? O::Fmulx : O::Invalid; break;
    case 0b11100: op = u ? (hi ? O::Fcmgt : O::Fcmge) : (hi ? O::Invalid : O::Fcmeq); break;
    case 0b11101: op = u ? (hi ? O::Facgt : O::Facge) : O::Invalid; break;
    case 0b11111: op = u ? O::Invalid : (hi ? O::Frsqrts : O::Frecps); break;
    default: break;
    }
    if (op == O::Invalid) return false;
    i.op = op;
    scalar_regs(i, sz ? 64 : 32, sz ? 64 : 32, sz ? 64 : 32);
    return true;
}

// ---------------------------------------------------------------------------------------
// Advanced SIMD three different
// ---------------------------------------------------------------------------------------

enum class Wide : u8 { Long, Wide, Narrow };

bool simd_three_different(Insn& i) {
    const u32 w = i.word;
    const bool q = bit(w, 30), u = bit(w, 29);
    const u32 size = field(w, 23, 22), opcode = field(w, 15, 12);
    O op = O::Invalid;
    Wide kind = Wide::Long;
    switch (opcode) {
    case 0: op = u ? O::Uaddl : O::Saddl; break;
    case 1: op = u ? O::Uaddw : O::Saddw; kind = Wide::Wide; break;
    case 2: op = u ? O::Usubl : O::Ssubl; break;
    case 3: op = u ? O::Usubw : O::Ssubw; kind = Wide::Wide; break;
    case 4: op = u ? O::Raddhn : O::Addhn; kind = Wide::Narrow; break;
    case 5: op = u ? O::Uabal : O::Sabal; break;
    case 6: op = u ? O::Rsubhn : O::Subhn; kind = Wide::Narrow; break;
    case 7: op = u ? O::Uabdl : O::Sabdl; break;
    case 8: op = u ? O::Umlal : O::Smlal; break;
    case 9: op = u ? O::Invalid : O::Sqdmlal; break;
    case 10: op = u ? O::Umlsl : O::Smlsl; break;
    case 11: op = u ? O::Invalid : O::Sqdmlsl; break;
    case 12: op = u ? O::Umull : O::Smull; break;
    case 13: op = u ? O::Invalid : O::Sqdmull; break;
    case 14: op = u ? O::Invalid : O::Pmull; break;
    default: break;
    }
    if (op == O::Invalid) return false;
    if (op == O::Pmull) {
        if (size == 0) {  // PMULL Vd.8H, Vn.8B, Vm.8B
            vec_regs(i, Arr::H8, q ? Arr::B16 : Arr::B8, q ? Arr::B16 : Arr::B8);
        } else if (size == 3) {  // PMULL Vd.1Q, Vn.1D, Vm.1D (64-bit polynomial multiply)
            vec_regs(i, Arr::Q1, q ? Arr::D2 : Arr::D1, q ? Arr::D2 : Arr::D1);
            i.feature = Feature::Pmull64;
        } else {
            return false;
        }
    } else {
        if (size == 3) return false;
        if (op == O::Sqdmlal || op == O::Sqdmlsl || op == O::Sqdmull)
            if (size == 0) return false;
        switch (kind) {
        case Wide::Long: vec_regs(i, double_arr(size), arr_sq(size, q), arr_sq(size, q)); break;
        case Wide::Wide: vec_regs(i, double_arr(size), double_arr(size), arr_sq(size, q)); break;
        case Wide::Narrow: vec_regs(i, arr_sq(size, q), double_arr(size), double_arr(size)); break;
        }
    }
    i.op = op;
    i.form = Form::Reg;
    i.part2 = q;
    return true;
}

bool scalar_three_different(Insn& i) {
    const u32 w = i.word;
    const u32 size = field(w, 23, 22), opcode = field(w, 15, 12);
    if (bit(w, 29) || (size != 1 && size != 2)) return false;
    switch (opcode) {
    case 9: i.op = O::Sqdmlal; break;
    case 11: i.op = O::Sqdmlsl; break;
    case 13: i.op = O::Sqdmull; break;
    default: return false;
    }
    i.form = Form::Reg;
    scalar_regs(i, 32u << (size - 1), 16u << (size - 1), 16u << (size - 1));
    return true;
}

// ---------------------------------------------------------------------------------------
// Advanced SIMD two-register miscellaneous and across lanes
// ---------------------------------------------------------------------------------------

bool simd_two_reg_misc(Insn& i) {
    const u32 w = i.word;
    const bool q = bit(w, 30), u = bit(w, 29);
    const u32 size = field(w, 23, 22), opcode = field(w, 16, 12);
    const u32 sz = size & 1, hi = size >> 1;
    O op = O::Invalid;
    enum { Same, Pairwise, Narrow, Shll, Cvtn, Cvtl, Fp } shape = Same;
    bool zero = false;
    switch (opcode) {
    case 0b00000: op = u ? O::Rev32 : O::Rev64; if (size == 3 || (u && size == 2)) return false; break;
    case 0b00001: if (u || size != 0) return false; op = O::Rev16; break;
    case 0b00010: op = u ? O::Uaddlp : O::Saddlp; shape = Pairwise; break;
    case 0b00011: op = u ? O::Usqadd : O::Suqadd; break;
    case 0b00100: op = u ? O::Clz : O::Cls; if (size == 3) return false; break;
    case 0b00101:
        if (!u) {
            if (size != 0) return false;
            op = O::Cnt;
        } else if (size == 0) {
            op = O::Not;
        } else if (size == 1) {
            op = O::Rbit;
        } else {
            return false;
        }
        break;
    case 0b00110: op = u ? O::Uadalp : O::Sadalp; shape = Pairwise; break;
    case 0b00111: op = u ? O::Sqneg : O::Sqabs; break;
    case 0b01000: op = u ? O::Cmge : O::Cmgt; zero = true; break;
    case 0b01001: op = u ? O::Cmle : O::Cmeq; zero = true; break;
    case 0b01010: if (u) return false; op = O::Cmlt; zero = true; break;
    case 0b01011: op = u ? O::Neg : O::Abs; break;
    case 0b10010: op = u ? O::Sqxtun : O::Xtn; shape = Narrow; break;
    case 0b10011: if (!u) return false; op = O::Shll; shape = Shll; break;
    case 0b10100: op = u ? O::Uqxtn : O::Sqxtn; shape = Narrow; break;
    case 0b10110: if (hi) return false; op = u ? O::Fcvtxn : O::Fcvtn; shape = Cvtn; break;
    case 0b10111: if (u || hi) return false; op = O::Fcvtl; shape = Cvtl; break;
    // Floating point: size<1> selects between the pair of operations, size<0> is the precision.
    case 0b11000: op = u ? (hi ? O::Invalid : O::Frinta) : (hi ? O::Frintp : O::Frintn); shape = Fp; break;
    case 0b11001: op = u ? (hi ? O::Frinti : O::Frintx) : (hi ? O::Frintz : O::Frintm); shape = Fp; break;
    case 0b11010: op = u ? (hi ? O::Fcvtpu : O::Fcvtnu) : (hi ? O::Fcvtps : O::Fcvtns); shape = Fp; break;
    case 0b11011: op = u ? (hi ? O::Fcvtzu : O::Fcvtmu) : (hi ? O::Fcvtzs : O::Fcvtms); shape = Fp; break;
    case 0b11100:
        if (size == 2) {  // URECPE, URSQRTE: 32-bit integers
            op = u ? O::Ursqrte : O::Urecpe;
            break;
        }
        if (hi) return false;
        op = u ? O::Fcvtau : O::Fcvtas;
        shape = Fp;
        break;
    case 0b11101: op = u ? (hi ? O::Frsqrte : O::Ucvtf) : (hi ? O::Frecpe : O::Scvtf); shape = Fp; break;
    case 0b01100: if (!hi) return false; op = u ? O::Fcmge : O::Fcmgt; shape = Fp; zero = true; break;
    case 0b01101: if (!hi) return false; op = u ? O::Fcmle : O::Fcmeq; shape = Fp; zero = true; break;
    case 0b01110: if (!hi || u) return false; op = O::Fcmlt; shape = Fp; zero = true; break;
    case 0b01111: if (!hi) return false; op = u ? O::Fneg : O::Fabs; shape = Fp; break;
    case 0b11111: if (!hi || !u) return false; op = O::Fsqrt; shape = Fp; break;
    default: return false;
    }
    if (op == O::Invalid) return false;
    if (op == O::Ursqrte || op == O::Urecpe) {
        i.op = op;
        vec_regs(i, q ? Arr::S4 : Arr::S2, q ? Arr::S4 : Arr::S2);
        return true;
    }
    i.op = op;
    i.form = zero ? Form::Zero : Form::Reg;
    switch (shape) {
    case Same:
        if (size == 3 && !q) return false;
        if (op == O::Cnt || op == O::Not || op == O::Rbit) {
            vec_regs(i, q ? Arr::B16 : Arr::B8, q ? Arr::B16 : Arr::B8);
        } else {
            vec_regs(i, arr_sq(size, q), arr_sq(size, q));
        }
        return true;
    case Pairwise:
        if (size == 3) return false;
        vec_regs(i, arr_sq(size + 1, q), arr_sq(size, q));
        i.size = static_cast<u8>(8u << size);
        return true;
    case Narrow:
        if (size == 3) return false;
        vec_regs(i, arr_sq(size, q), double_arr(size));
        i.part2 = q;
        return true;
    case Shll:
        if (size == 3) return false;
        vec_regs(i, double_arr(size), arr_sq(size, q));
        i.part2 = q;
        i.form = Form::Imm;
        i.imm = 8 << size;
        return true;
    case Cvtn:  // FCVTN: 4S -> 4H or 2D -> 2S; FCVTXN: 2D -> 2S only
        if (op == O::Fcvtxn && !sz) return false;
        vec_regs(i, sz ? (q ? Arr::S4 : Arr::S2) : (q ? Arr::H8 : Arr::H4), sz ? Arr::D2 : Arr::S4);
        i.part2 = q;
        return true;
    case Cvtl:
        vec_regs(i, sz ? Arr::D2 : Arr::S4, sz ? (q ? Arr::S4 : Arr::S2) : (q ? Arr::H8 : Arr::H4));
        i.part2 = q;
        return true;
    case Fp: {
        const Arr arr = fp_arr(sz, q);
        if (arr == Arr::None) return false;
        vec_regs(i, arr, arr);
        return true;
    }
    }
    return false;
}

bool scalar_two_reg_misc(Insn& i) {
    const u32 w = i.word;
    const bool u = bit(w, 29);
    const u32 size = field(w, 23, 22), opcode = field(w, 16, 12);
    const u32 sz = size & 1, hi = size >> 1;
    O op = O::Invalid;
    enum { Int, OnlyD, Narrow, Fp, Cvtxn } shape = Int;
    bool zero = false;
    switch (opcode) {
    case 0b00011: op = u ? O::Usqadd : O::Suqadd; break;
    case 0b00111: op = u ? O::Sqneg : O::Sqabs; break;
    case 0b01000: op = u ? O::Cmge : O::Cmgt; shape = OnlyD; zero = true; break;
    case 0b01001: op = u ? O::Cmle : O::Cmeq; shape = OnlyD; zero = true; break;
    case 0b01010: if (u) return false; op = O::Cmlt; shape = OnlyD; zero = true; break;
    case 0b01011: op = u ? O::Neg : O::Abs; shape = OnlyD; break;
    case 0b10010: if (!u) return false; op = O::Sqxtun; shape = Narrow; break;
    case 0b10100: op = u ? O::Uqxtn : O::Sqxtn; shape = Narrow; break;
    case 0b10110: if (!u || size != 1) return false; op = O::Fcvtxn; shape = Cvtxn; break;
    case 0b11010: op = u ? (hi ? O::Fcvtpu : O::Fcvtnu) : (hi ? O::Fcvtps : O::Fcvtns); shape = Fp; break;
    case 0b11011: op = u ? (hi ? O::Fcvtzu : O::Fcvtmu) : (hi ? O::Fcvtzs : O::Fcvtms); shape = Fp; break;
    case 0b11100: if (hi) return false; op = u ? O::Fcvtau : O::Fcvtas; shape = Fp; break;
    case 0b11101: op = u ? (hi ? O::Frsqrte : O::Ucvtf) : (hi ? O::Frecpe : O::Scvtf); shape = Fp; break;
    case 0b11111: if (u || !hi) return false; op = O::Frecpx; shape = Fp; break;
    case 0b01100: if (!hi) return false; op = u ? O::Fcmge : O::Fcmgt; shape = Fp; zero = true; break;
    case 0b01101: if (!hi) return false; op = u ? O::Fcmle : O::Fcmeq; shape = Fp; zero = true; break;
    case 0b01110: if (!hi || u) return false; op = O::Fcmlt; shape = Fp; zero = true; break;
    default: return false;
    }
    i.op = op;
    i.form = zero ? Form::Zero : Form::Reg;
    switch (shape) {
    case Int: scalar_regs(i, 8u << size, 8u << size); return true;
    case OnlyD:
        if (size != 3) return false;
        scalar_regs(i, 64, 64);
        return true;
    case Narrow:
        if (size == 3) return false;
        scalar_regs(i, 8u << size, 16u << size);
        return true;
    case Cvtxn: scalar_regs(i, 32, 64); return true;
    case Fp: scalar_regs(i, sz ? 64 : 32, sz ? 64 : 32); return true;
    }
    return false;
}

bool scalar_pairwise(Insn& i) {
    const u32 w = i.word;
    const bool u = bit(w, 29);
    const u32 size = field(w, 23, 22), opcode = field(w, 16, 12), sz = size & 1, hi = size >> 1;
    O op = O::Invalid;
    if (!u) {
        if (opcode != 0b11011 || size != 3) return false;
        i.op = O::Addp;
        i.form = Form::Reg;
        i.rd = fpr(field(w, 4, 0), 64);
        i.rn = vreg(field(w, 9, 5), Arr::D2);
        i.size = 64;
        return true;
    }
    switch (opcode) {
    case 0b01100: op = hi ? O::Fminnmp : O::Fmaxnmp; break;
    case 0b01101: op = hi ? O::Invalid : O::Faddp; break;
    case 0b01111: op = hi ? O::Fminp : O::Fmaxp; break;
    default: return false;
    }
    if (op == O::Invalid) return false;
    i.op = op;
    i.form = Form::Reg;
    i.rd = fpr(field(w, 4, 0), sz ? 64 : 32);
    i.rn = vreg(field(w, 9, 5), sz ? Arr::D2 : Arr::S2);
    i.size = sz ? 64 : 32;
    return true;
}

bool simd_across_lanes(Insn& i) {
    const u32 w = i.word;
    const bool q = bit(w, 30), u = bit(w, 29);
    const u32 size = field(w, 23, 22), opcode = field(w, 16, 12), sz = size & 1, hi = size >> 1;
    i.form = Form::Reg;
    switch (opcode) {
    case 0b00011: i.op = u ? O::Uaddlv : O::Saddlv; break;
    case 0b01010: i.op = u ? O::Umaxv : O::Smaxv; break;
    case 0b11010: i.op = u ? O::Uminv : O::Sminv; break;
    case 0b11011:
        if (u) return false;
        i.op = O::Addv;
        break;
    case 0b01100:
    case 0b01111:
        // FMAXNMV, FMINNMV, FMAXV, FMINV: single precision, four lanes only
        if (!u || sz || !q) return false;
        i.op = opcode == 0b01100 ? (hi ? O::Fminnmv : O::Fmaxnmv) : (hi ? O::Fminv : O::Fmaxv);
        i.rd = fpr(field(w, 4, 0), 32);
        i.rn = vreg(field(w, 9, 5), Arr::S4);
        i.size = 32;
        return true;
    default: return false;
    }
    if (size == 3 || (size == 2 && !q)) return false;
    const u32 result_bits = i.op == O::Saddlv || i.op == O::Uaddlv ? 16u << size : 8u << size;
    i.rd = fpr(field(w, 4, 0), result_bits);
    i.rn = vreg(field(w, 9, 5), arr_sq(size, q));
    i.size = static_cast<u8>(result_bits);
    return true;
}

// ---------------------------------------------------------------------------------------
// Advanced SIMD copy, extract, permute, table lookup, modified immediate
// ---------------------------------------------------------------------------------------

bool simd_copy(Insn& i) {
    const u32 w = i.word;
    const bool q = bit(w, 30), op = bit(w, 29);
    const u32 imm5 = field(w, 20, 16), imm4 = field(w, 14, 11);
    if (imm5 == 0 || imm5 == 16) return false;
    const u32 size = log2_exact(imm5);  // 0..3 for B, H, S, D
    const u32 index = imm5 >> (size + 1);
    const u32 rd = field(w, 4, 0), rn = field(w, 9, 5);
    if (op) {  // INS (element)
        if (!q) return false;
        i.op = O::Ins;
        i.form = Form::Element;
        i.rd = vreg(rd, elem_arr(size), static_cast<int>(index));
        i.rn = vreg(rn, elem_arr(size), static_cast<int>(imm4 >> size));
        i.size = static_cast<u8>(8u << size);
        // imm4<size-1:0> are ignored by the instruction; LLVM accepts any value.
        return true;
    }
    i.size = static_cast<u8>(8u << size);
    switch (imm4) {
    case 0b0000:  // DUP (element)
        if (size == 3 && !q) return false;
        i.op = O::Dup;
        i.form = Form::Element;
        i.rd = vreg(rd, arr_sq(size, q));
        i.rn = vreg(rn, elem_arr(size), static_cast<int>(index));
        return true;
    case 0b0001:  // DUP (general)
        if (size == 3 && !q) return false;
        i.op = O::Dup;
        i.form = Form::GprToFp;
        i.rd = vreg(rd, arr_sq(size, q));
        i.rn = gpr(rn, size == 3);
        return true;
    case 0b0011:  // INS (general)
        if (!q) return false;
        i.op = O::Ins;
        i.form = Form::GprToFp;
        i.rd = vreg(rd, elem_arr(size), static_cast<int>(index));
        i.rn = gpr(rn, size == 3);
        return true;
    case 0b0101:  // SMOV
        if (size == 3 || (!q && size == 2)) return false;
        i.op = O::Smov;
        i.form = Form::FpToGpr;
        i.rd = gpr(rd, q);
        i.rn = vreg(rn, elem_arr(size), static_cast<int>(index));
        return true;
    case 0b0111:  // UMOV
        if (q ? size != 3 : size == 3) return false;
        i.op = O::Umov;
        i.form = Form::FpToGpr;
        i.rd = gpr(rd, q);
        i.rn = vreg(rn, elem_arr(size), static_cast<int>(index));
        return true;
    default: return false;
    }
}

bool scalar_copy(Insn& i) {
    const u32 w = i.word;
    const u32 imm5 = field(w, 20, 16);
    if (bit(w, 29) || field(w, 14, 11) != 0 || imm5 == 0 || imm5 == 16) return false;  // DUP (element) only
    const u32 size = log2_exact(imm5);
    i.op = O::Dup;
    i.form = Form::Element;
    i.rd = fpr(field(w, 4, 0), 8u << size);
    i.rn = vreg(field(w, 9, 5), elem_arr(size), static_cast<int>(imm5 >> (size + 1)));
    i.size = static_cast<u8>(8u << size);
    return true;
}

bool simd_extract(Insn& i) {
    const u32 w = i.word;
    const bool q = bit(w, 30);
    const u32 imm4 = field(w, 14, 11);
    if (field(w, 23, 22) != 0 || (!q && bit(imm4, 3))) return false;
    i.op = O::Ext;
    i.form = Form::Imm;
    i.imm = imm4;
    vec_regs(i, q ? Arr::B16 : Arr::B8, q ? Arr::B16 : Arr::B8, q ? Arr::B16 : Arr::B8);
    return true;
}

bool simd_permute(Insn& i) {
    const u32 w = i.word;
    const bool q = bit(w, 30);
    const u32 size = field(w, 23, 22);
    static constexpr O ops[8] = {O::Invalid, O::Uzp1, O::Trn1, O::Zip1, O::Invalid, O::Uzp2, O::Trn2, O::Zip2};
    i.op = ops[field(w, 14, 12)];
    if (i.op == O::Invalid || (size == 3 && !q)) return false;
    i.form = Form::Reg;
    vec_regs(i, arr_sq(size, q), arr_sq(size, q), arr_sq(size, q));
    return true;
}

bool simd_table_lookup(Insn& i) {
    const u32 w = i.word;
    const bool q = bit(w, 30);
    if (field(w, 23, 22) != 0) return false;
    i.op = bit(w, 12) ? O::Tbx : O::Tbl;
    i.form = Form::Reg;
    i.nregs = static_cast<u8>(field(w, 14, 13) + 1);
    vec_regs(i, q ? Arr::B16 : Arr::B8, Arr::B16, q ? Arr::B16 : Arr::B8);
    return true;
}

bool simd_modified_immediate(Insn& i) {
    const u32 w = i.word;
    const bool q = bit(w, 30);
    const u32 op = bit(w, 29), cmode = field(w, 15, 12);
    const u32 imm8 = field(w, 18, 16) << 5 | field(w, 9, 5);
    if (bit(w, 11)) return false;  // o2: half-precision FMOV needs ARMv8.2
    const u32 rd = field(w, 4, 0);
    i.form = Form::VecImm;
    i.imm2 = imm8;
    i.bits = simd_expand_imm(op, cmode, imm8);
    Arr arr;
    if (cmode == 0b1111) {
        if (op && !q) return false;
        i.op = O::Fmov;
        arr = op ? Arr::D2 : (q ? Arr::S4 : Arr::S2);
    } else if (cmode == 0b1110) {
        i.op = O::Movi;
        if (!op) {
            arr = q ? Arr::B16 : Arr::B8;
        } else if (q) {
            arr = Arr::D2;
        } else {  // MOVI Dd, #imm64
            i.rd = fpr(rd, 64);
            i.size = 64;
            return true;
        }
    } else if (field(cmode, 3, 1) == 0b110) {  // shifting ones
        i.op = op ? O::Mvni : O::Movi;
        arr = q ? Arr::S4 : Arr::S2;
        i.shift = Shift::Msl;
        i.shift_amount = bit(cmode, 0) ? 16 : 8;
    } else if (!bit(cmode, 3)) {  // 32-bit shifted
        i.op = bit(cmode, 0) ? (op ? O::Bic : O::Orr) : (op ? O::Mvni : O::Movi);
        arr = q ? Arr::S4 : Arr::S2;
        i.shift_amount = static_cast<u8>(8 * field(cmode, 2, 1));
    } else {  // 16-bit shifted
        i.op = bit(cmode, 0) ? (op ? O::Bic : O::Orr) : (op ? O::Mvni : O::Movi);
        arr = q ? Arr::H8 : Arr::H4;
        i.shift_amount = static_cast<u8>(8 * bit(cmode, 1));
    }
    i.rd = vreg(rd, arr);
    i.size = static_cast<u8>(arr_element_bits(arr));
    return true;
}

// ---------------------------------------------------------------------------------------
// Advanced SIMD shift by immediate
// ---------------------------------------------------------------------------------------

struct ShiftOp {
    O op;
    enum Kind { Right, Left, NarrowRight, Widen, Fixed } kind;
};

ShiftOp shift_op(bool u, u32 opcode) {
    using K = ShiftOp::Kind;
    switch (opcode) {
    case 0b00000: return {u ? O::Ushr : O::Sshr, K::Right};
    case 0b00010: return {u ? O::Usra : O::Ssra, K::Right};
    case 0b00100: return {u ? O::Urshr : O::Srshr, K::Right};
    case 0b00110: return {u ? O::Ursra : O::Srsra, K::Right};
    case 0b01000: return {u ? O::Sri : O::Invalid, K::Right};
    case 0b01010: return {u ? O::Sli : O::Shl, K::Left};
    case 0b01100: return {u ? O::Sqshlu : O::Invalid, K::Left};
    case 0b01110: return {u ? O::Uqshl : O::Sqshl, K::Left};
    case 0b10000: return {u ? O::Sqshrun : O::Shrn, K::NarrowRight};
    case 0b10001: return {u ? O::Sqrshrun : O::Rshrn, K::NarrowRight};
    case 0b10010: return {u ? O::Uqshrn : O::Sqshrn, K::NarrowRight};
    case 0b10011: return {u ? O::Uqrshrn : O::Sqrshrn, K::NarrowRight};
    case 0b10100: return {u ? O::Ushll : O::Sshll, K::Widen};
    case 0b11100: return {u ? O::Ucvtf : O::Scvtf, K::Fixed};
    case 0b11111: return {u ? O::Fcvtzu : O::Fcvtzs, K::Fixed};
    default: return {O::Invalid, K::Right};
    }
}

bool simd_shift_immediate(Insn& i) {
    using K = ShiftOp::Kind;
    const u32 w = i.word;
    const bool q = bit(w, 30), u = bit(w, 29);
    const u32 immh = field(w, 22, 19), immhb = field(w, 22, 16), opcode = field(w, 15, 11);
    const ShiftOp sop = shift_op(u, opcode);
    if (sop.op == O::Invalid || immh == 0) return false;
    const u32 size = 31 - static_cast<u32>(std::countl_zero(immh));  // 0..3: B, H, S, D
    const u32 esize = 8u * std::bit_floor(immh);
    i.op = sop.op;
    i.form = Form::Imm;
    switch (sop.kind) {
    case K::Right:
    case K::Left:
    case K::Fixed:
        if (size == 3 && !q) return false;
        if (sop.kind == K::Fixed && size < 2) return false;  // half precision needs ARMv8.2
        i.imm = sop.kind == K::Left ? static_cast<s64>(immhb) - esize : 2 * static_cast<s64>(esize) - immhb;
        if (sop.kind == K::Fixed) i.form = Form::FixedPoint;
        vec_regs(i, arr_sq(size, q), arr_sq(size, q));
        return true;
    case K::NarrowRight:
        if (size == 3) return false;
        i.imm = 2 * static_cast<s64>(esize) - immhb;
        vec_regs(i, arr_sq(size, q), double_arr(size));
        i.part2 = q;
        return true;
    case K::Widen:
        if (size == 3) return false;
        i.imm = static_cast<s64>(immhb) - esize;
        vec_regs(i, double_arr(size), arr_sq(size, q));
        i.part2 = q;
        return true;
    }
    return false;
}

bool scalar_shift_immediate(Insn& i) {
    using K = ShiftOp::Kind;
    const u32 w = i.word;
    const bool u = bit(w, 29);
    const u32 immh = field(w, 22, 19), immhb = field(w, 22, 16), opcode = field(w, 15, 11);
    const ShiftOp sop = shift_op(u, opcode);
    if (sop.op == O::Invalid || immh == 0 || sop.kind == K::Widen) return false;
    if ((sop.op == O::Shrn || sop.op == O::Rshrn)) return false;  // vector only
    const u32 size = 31 - static_cast<u32>(std::countl_zero(immh));
    const u32 esize = 8u * std::bit_floor(immh);
    i.op = sop.op;
    i.form = Form::Imm;
    switch (sop.kind) {
    case K::Right:
    case K::Left:
        // Only the 64-bit forms exist, except SQSHL, UQSHL and SQSHLU, which also take B, H and S.
        if (size != 3 && sop.op != O::Sqshl && sop.op != O::Uqshl && sop.op != O::Sqshlu) return false;
        i.imm = sop.kind == K::Left ? static_cast<s64>(immhb) - esize : 2 * static_cast<s64>(esize) - immhb;
        scalar_regs(i, esize, esize);
        return true;
    case K::NarrowRight:
        if (size == 3) return false;
        i.imm = 2 * static_cast<s64>(esize) - immhb;
        scalar_regs(i, esize, 2 * esize);
        return true;
    case K::Fixed:
        if (size < 2) return false;
        i.form = Form::FixedPoint;
        i.imm = 2 * static_cast<s64>(esize) - immhb;
        scalar_regs(i, esize, esize);
        return true;
    case K::Widen: return false;
    }
    return false;
}

// ---------------------------------------------------------------------------------------
// Advanced SIMD x indexed element
// ---------------------------------------------------------------------------------------

bool indexed_element(Insn& i, bool scalar) {
    const u32 w = i.word;
    const bool q = bit(w, 30), u = bit(w, 29);
    const u32 size = field(w, 23, 22), l = bit(w, 21), m = bit(w, 20), rm4 = field(w, 19, 16), opcode = field(w, 15, 12), h = bit(w, 11);
    O op = O::Invalid;
    bool fp = false, wide = false;  // wide: long forms (result elements twice the width)
    if (!u) {
        switch (opcode) {
        case 0b0001: op = O::Fmla; fp = true; break;
        case 0b0010: op = O::Smlal; wide = true; break;
        case 0b0011: op = O::Sqdmlal; wide = true; break;
        case 0b0101: op = O::Fmls; fp = true; break;
        case 0b0110: op = O::Smlsl; wide = true; break;
        case 0b0111: op = O::Sqdmlsl; wide = true; break;
        case 0b1000: op = O::Mul; break;
        case 0b1001: op = O::Fmul; fp = true; break;
        case 0b1010: op = O::Smull; wide = true; break;
        case 0b1011: op = O::Sqdmull; wide = true; break;
        case 0b1100: op = O::Sqdmulh; break;
        case 0b1101: op = O::Sqrdmulh; break;
        default: return false;
        }
    } else {
        switch (opcode) {
        case 0b0000: op = O::Mla; break;
        case 0b0010: op = O::Umlal; wide = true; break;
        case 0b0100: op = O::Mls; break;
        case 0b0110: op = O::Umlsl; wide = true; break;
        case 0b1001: op = O::Fmulx; fp = true; break;
        case 0b1010: op = O::Umull; wide = true; break;
        default: return false;
        }
    }
    if (scalar) {
        // Scalar forms: FMLA, FMLS, FMUL, FMULX and the saturating doubling multiplies.
        const bool allowed = fp || op == O::Sqdmlal || op == O::Sqdmlsl || op == O::Sqdmull || op == O::Sqdmulh || op == O::Sqrdmulh;
        if (!allowed) return false;
    }
    i.op = op;
    i.form = Form::Element;
    u32 index, rm;
    Arr elem;
    if (fp) {
        if (!(size & 2)) return false;  // half precision needs ARMv8.2
        const u32 sz = size & 1;
        if (sz) {
            if (l) return false;
            index = h;
            if (!scalar && !q) return false;
        } else {
            index = h << 1 | l;
        }
        rm = m << 4 | rm4;
        elem = sz ? Arr::D : Arr::S;
        if (scalar) {
            scalar_regs(i, sz ? 64 : 32, sz ? 64 : 32);
        } else {
            const Arr arr = fp_arr(sz, q);
            vec_regs(i, arr, arr);
        }
        i.rm = vreg(rm, elem, static_cast<int>(index));
        return true;
    }
    if (size == 1) {
        index = h << 2 | l << 1 | m;
        rm = rm4;
    } else if (size == 2) {
        index = h << 1 | l;
        rm = m << 4 | rm4;
    } else {
        return false;
    }
    elem = elem_arr(size);
    if (scalar) {
        if (wide) scalar_regs(i, 32u << (size - 1), 16u << (size - 1));
        else scalar_regs(i, 8u << size, 8u << size);
    } else if (wide) {
        vec_regs(i, double_arr(size), arr_sq(size, q));
        i.part2 = q;
    } else {
        vec_regs(i, arr_sq(size, q), arr_sq(size, q));
    }
    i.rm = vreg(rm, elem, static_cast<int>(index));
    return true;
}

// ---------------------------------------------------------------------------------------
// Cryptographic extensions: AES, SHA-1, SHA-256
// ---------------------------------------------------------------------------------------

bool crypto_aes(Insn& i) {
    const u32 w = i.word;
    if (field(w, 23, 22) != 0) return false;
    switch (field(w, 16, 12)) {
    case 0b00100: i.op = O::Aese; break;
    case 0b00101: i.op = O::Aesd; break;
    case 0b00110: i.op = O::Aesmc; break;
    case 0b00111: i.op = O::Aesimc; break;
    default: return false;
    }
    i.feature = Feature::Aes;
    i.form = Form::Reg;
    vec_regs(i, Arr::B16, Arr::B16);
    return true;
}

bool crypto_sha_three(Insn& i) {
    const u32 w = i.word;
    if (field(w, 23, 22) != 0) return false;
    const u32 rd = field(w, 4, 0), rn = field(w, 9, 5), rm = field(w, 20, 16);
    i.form = Form::Reg;
    switch (field(w, 14, 12)) {
    case 0b000: i.op = O::Sha1c; i.feature = Feature::Sha1; i.rd = fpr(rd, 128); i.rn = fpr(rn, 32); i.rm = vreg(rm, Arr::S4); break;
    case 0b001: i.op = O::Sha1p; i.feature = Feature::Sha1; i.rd = fpr(rd, 128); i.rn = fpr(rn, 32); i.rm = vreg(rm, Arr::S4); break;
    case 0b010: i.op = O::Sha1m; i.feature = Feature::Sha1; i.rd = fpr(rd, 128); i.rn = fpr(rn, 32); i.rm = vreg(rm, Arr::S4); break;
    case 0b011: i.op = O::Sha1su0; i.feature = Feature::Sha1; i.rd = vreg(rd, Arr::S4); i.rn = vreg(rn, Arr::S4); i.rm = vreg(rm, Arr::S4); break;
    case 0b100: i.op = O::Sha256h; i.feature = Feature::Sha256; i.rd = fpr(rd, 128); i.rn = fpr(rn, 128); i.rm = vreg(rm, Arr::S4); break;
    case 0b101: i.op = O::Sha256h2; i.feature = Feature::Sha256; i.rd = fpr(rd, 128); i.rn = fpr(rn, 128); i.rm = vreg(rm, Arr::S4); break;
    case 0b110: i.op = O::Sha256su1; i.feature = Feature::Sha256; i.rd = vreg(rd, Arr::S4); i.rn = vreg(rn, Arr::S4); i.rm = vreg(rm, Arr::S4); break;
    default: return false;
    }
    i.size = 128;
    return true;
}

bool crypto_sha_two(Insn& i) {
    const u32 w = i.word;
    if (field(w, 23, 22) != 0) return false;
    const u32 rd = field(w, 4, 0), rn = field(w, 9, 5);
    i.form = Form::Reg;
    switch (field(w, 16, 12)) {
    case 0b00000: i.op = O::Sha1h; i.feature = Feature::Sha1; i.rd = fpr(rd, 32); i.rn = fpr(rn, 32); i.size = 32; return true;
    case 0b00001: i.op = O::Sha1su1; i.feature = Feature::Sha1; break;
    case 0b00010: i.op = O::Sha256su0; i.feature = Feature::Sha256; break;
    default: return false;
    }
    i.rd = vreg(rd, Arr::S4);
    i.rn = vreg(rn, Arr::S4);
    i.size = 128;
    return true;
}

// ---------------------------------------------------------------------------------------
// Scalar floating point
// ---------------------------------------------------------------------------------------

// Precision of the `type` field: 32 or 64 bits; 0 for reserved and for half precision.
u32 fp_bits(u32 type) { return type == 0 ? 32 : type == 1 ? 64 : 0; }

bool fp_one_source(Insn& i) {
    const u32 w = i.word;
    const u32 type = field(w, 23, 22), opcode = field(w, 20, 15);
    const u32 rd = field(w, 4, 0), rn = field(w, 9, 5);
    if (field(opcode, 5, 2) == 0b0001) {  // FCVT between half, single and double precision
        const u32 opc = field(opcode, 1, 0);
        auto bits_of = [](u32 t) { return t == 0 ? 32u : t == 1 ? 64u : t == 3 ? 16u : 0u; };
        if (opc == 2 || type == 2 || opc == type) return false;
        i.op = O::Fcvt;
        i.rd = fpr(rd, bits_of(opc));
        i.rn = fpr(rn, bits_of(type));
        i.size = static_cast<u8>(bits_of(opc));
        return true;
    }
    const u32 bits = fp_bits(type);
    if (!bits) return false;
    switch (opcode) {
    case 0b000000: i.op = O::Fmov; i.form = Form::Reg; break;
    case 0b000001: i.op = O::Fabs; break;
    case 0b000010: i.op = O::Fneg; break;
    case 0b000011: i.op = O::Fsqrt; break;
    case 0b001000: i.op = O::Frintn; break;
    case 0b001001: i.op = O::Frintp; break;
    case 0b001010: i.op = O::Frintm; break;
    case 0b001011: i.op = O::Frintz; break;
    case 0b001100: i.op = O::Frinta; break;
    case 0b001110: i.op = O::Frintx; break;
    case 0b001111: i.op = O::Frinti; break;
    default: return false;
    }
    scalar_regs(i, bits, bits);
    return true;
}

bool fp_two_source(Insn& i) {
    const u32 w = i.word;
    const u32 bits = fp_bits(field(w, 23, 22));
    if (!bits) return false;
    static constexpr O ops[16] = {O::Fmul, O::Fdiv, O::Fadd, O::Fsub, O::Fmax, O::Fmin, O::Fmaxnm, O::Fminnm, O::Fnmul,
                                  O::Invalid, O::Invalid, O::Invalid, O::Invalid, O::Invalid, O::Invalid, O::Invalid};
    i.op = ops[field(w, 15, 12)];
    if (i.op == O::Invalid) return false;
    scalar_regs(i, bits, bits, bits);
    return true;
}

bool fp_three_source(Insn& i) {
    const u32 w = i.word;
    const u32 bits = fp_bits(field(w, 23, 22));
    if (!bits) return false;
    static constexpr O ops[2][2] = {{O::Fmadd, O::Fmsub}, {O::Fnmadd, O::Fnmsub}};
    i.op = ops[bit(w, 21)][bit(w, 15)];
    scalar_regs(i, bits, bits, bits);
    i.ra = fpr(field(w, 14, 10), bits);
    return true;
}

bool fp_compare(Insn& i) {
    const u32 w = i.word;
    const u32 bits = fp_bits(field(w, 23, 22)), opcode2 = field(w, 4, 0);
    if (!bits || field(w, 15, 14) != 0 || (opcode2 & 7) != 0) return false;
    i.op = bit(opcode2, 4) ? O::Fcmpe : O::Fcmp;
    i.rn = fpr(field(w, 9, 5), bits);
    i.size = static_cast<u8>(bits);
    if (bit(opcode2, 3)) {
        i.form = Form::Zero;
        i.unpredictable = field(w, 20, 16) != 0;
    } else {
        i.form = Form::Reg;
        i.rm = fpr(field(w, 20, 16), bits);
    }
    return true;
}

bool fp_immediate(Insn& i) {
    const u32 w = i.word;
    const u32 bits = fp_bits(field(w, 23, 22));
    if (!bits || field(w, 9, 5) != 0) return false;
    i.op = O::Fmov;
    i.form = Form::Imm8;
    i.imm2 = field(w, 20, 13);
    i.bits = vfp_expand_imm(i.imm2, bits);
    i.rd = fpr(field(w, 4, 0), bits);
    i.size = static_cast<u8>(bits);
    return true;
}

bool fp_conditional_compare(Insn& i) {
    const u32 w = i.word;
    const u32 bits = fp_bits(field(w, 23, 22));
    if (!bits) return false;
    i.op = bit(w, 4) ? O::Fccmpe : O::Fccmp;
    i.form = Form::Reg;
    i.cond = static_cast<Cond>(field(w, 15, 12));
    i.imm2 = field(w, 3, 0);
    i.rn = fpr(field(w, 9, 5), bits);
    i.rm = fpr(field(w, 20, 16), bits);
    i.size = static_cast<u8>(bits);
    return true;
}

bool fp_conditional_select(Insn& i) {
    const u32 w = i.word;
    const u32 bits = fp_bits(field(w, 23, 22));
    if (!bits) return false;
    i.op = O::Fcsel;
    i.cond = static_cast<Cond>(field(w, 15, 12));
    scalar_regs(i, bits, bits, bits);
    return true;
}

bool fp_integer_conversion(Insn& i) {
    const u32 w = i.word;
    const bool sf = bit(w, 31);
    const u32 type = field(w, 23, 22), rmode = field(w, 20, 19), opcode = field(w, 18, 16);
    const u32 rd = field(w, 4, 0), rn = field(w, 9, 5);
    if (opcode >= 0b110) {  // FMOV between general and SIMD&FP registers
        const bool to_gpr = opcode == 0b110;
        if (rmode == 0) {
            if (type != (sf ? 1u : 0u)) return false;  // Wd/Sn or Xd/Dn
            const u32 bits = sf ? 64 : 32;
            i.op = O::Fmov;
            i.size = static_cast<u8>(bits);
            if (to_gpr) {
                i.form = Form::FpToGpr;
                i.rd = gpr(rd, sf);
                i.rn = fpr(rn, bits);
            } else {
                i.form = Form::GprToFp;
                i.rd = fpr(rd, bits);
                i.rn = gpr(rn, sf);
            }
            return true;
        }
        if (rmode == 1 && sf && type == 2) {  // FMOV Xd, Vn.D[1] and FMOV Vd.D[1], Xn
            i.op = O::Fmov;
            i.size = 64;
            if (to_gpr) {
                i.form = Form::FpToGpr;
                i.rd = gpr(rd, true);
                i.rn = vreg(rn, Arr::D, 1);
            } else {
                i.form = Form::GprToFp;
                i.rd = vreg(rd, Arr::D, 1);
                i.rn = gpr(rn, true);
            }
            return true;
        }
        return false;  // FJCVTZS needs ARMv8.3
    }
    const u32 bits = fp_bits(type);
    if (!bits) return false;
    O op = O::Invalid;
    bool to_fp = false;
    if (rmode == 0) {
        static constexpr O ops[6] = {O::Fcvtns, O::Fcvtnu, O::Scvtf, O::Ucvtf, O::Fcvtas, O::Fcvtau};
        op = ops[opcode];
        to_fp = opcode == 2 || opcode == 3;
    } else if (opcode <= 1) {
        static constexpr O ops[4][2] = {{O::Invalid, O::Invalid}, {O::Fcvtps, O::Fcvtpu}, {O::Fcvtms, O::Fcvtmu}, {O::Fcvtzs, O::Fcvtzu}};
        op = ops[rmode][opcode];
    }
    if (op == O::Invalid) return false;
    i.op = op;
    i.size = static_cast<u8>(sf ? 64 : 32);
    if (to_fp) {
        i.rd = fpr(rd, bits);
        i.rn = gpr(rn, sf);
    } else {
        i.rd = gpr(rd, sf);
        i.rn = fpr(rn, bits);
    }
    return true;
}

bool fp_fixed_conversion(Insn& i) {
    const u32 w = i.word;
    const bool sf = bit(w, 31);
    const u32 bits = fp_bits(field(w, 23, 22)), rmode = field(w, 20, 19), opcode = field(w, 18, 16), scale = field(w, 15, 10);
    if (!bits || (!sf && !bit(scale, 5))) return false;
    O op = O::Invalid;
    bool to_fp = false;
    if (rmode == 0 && opcode == 2) { op = O::Scvtf; to_fp = true; }
    else if (rmode == 0 && opcode == 3) { op = O::Ucvtf; to_fp = true; }
    else if (rmode == 3 && opcode == 0) op = O::Fcvtzs;
    else if (rmode == 3 && opcode == 1) op = O::Fcvtzu;
    if (op == O::Invalid) return false;
    i.op = op;
    i.form = Form::FixedPoint;
    i.imm = 64 - static_cast<s64>(scale);
    i.size = static_cast<u8>(sf ? 64 : 32);
    if (to_fp) {
        i.rd = fpr(field(w, 4, 0), bits);
        i.rn = gpr(field(w, 9, 5), sf);
    } else {
        i.rd = gpr(field(w, 4, 0), sf);
        i.rn = fpr(field(w, 9, 5), bits);
    }
    return true;
}

bool scalar_fp_group(Insn& i) {
    const u32 w = i.word;
    i.feature = Feature::Fp;
    if (bit(w, 29)) return false;  // S
    if (bit(w, 24)) return !bit(w, 31) && fp_three_source(i);
    if (!bit(w, 21)) return fp_fixed_conversion(i);
    switch (field(w, 11, 10)) {
    case 1: return !bit(w, 31) && fp_conditional_compare(i);
    case 2: return !bit(w, 31) && fp_two_source(i);
    case 3: return !bit(w, 31) && fp_conditional_select(i);
    default: break;
    }
    if (bit(w, 12)) return !bit(w, 31) && fp_immediate(i);
    if (bit(w, 13)) return !bit(w, 31) && fp_compare(i);
    if (bit(w, 14)) return !bit(w, 31) && fp_one_source(i);
    return !bit(w, 15) && fp_integer_conversion(i);
}

}  // namespace

// ---------------------------------------------------------------------------------------
// Entry points
// ---------------------------------------------------------------------------------------

bool decode_fp_simd(Insn& i) {
    const u32 w = i.word;
    i.feature = Feature::AdvSimd;
    // Cryptographic AES and SHA live between the vector groups.
    if ((w & 0xff3e0c00) == 0x4e280800) return crypto_aes(i);
    if ((w & 0xff3e0c00) == 0x5e280800) return crypto_sha_two(i);
    if ((w & 0xff208c00) == 0x5e000000) return crypto_sha_three(i);

    if (bit(w, 28)) {
        if (!bit(w, 30)) return scalar_fp_group(i);
        // Advanced SIMD scalar: 01 U 11110/11111 ...
        if (bit(w, 31)) return false;
        if (bit(w, 24)) {
            if (!bit(w, 10)) return indexed_element(i, true);
            return !bit(w, 23) && scalar_shift_immediate(i);
        }
        if (!bit(w, 21)) return field(w, 23, 21) == 0 && !bit(w, 15) && bit(w, 10) && scalar_copy(i);
        if (bit(w, 10)) return scalar_three_same(i);
        if (!bit(w, 11)) return scalar_three_different(i);
        switch (field(w, 21, 17)) {
        case 0b10000: return scalar_two_reg_misc(i);
        case 0b11000: return scalar_pairwise(i);
        default: return false;
        }
    }
    // Advanced SIMD vector: 0 Q U 01110/01111 ...
    if (bit(w, 31)) return false;
    if (bit(w, 24)) {
        if (!bit(w, 10)) return indexed_element(i, false);
        if (bit(w, 23)) return false;
        return field(w, 22, 19) == 0 ? simd_modified_immediate(i) : simd_shift_immediate(i);
    }
    if (bit(w, 21)) {
        if (bit(w, 10)) return simd_three_same(i);
        if (!bit(w, 11)) return simd_three_different(i);
        switch (field(w, 21, 17)) {
        case 0b10000: return simd_two_reg_misc(i);
        case 0b11000: return simd_across_lanes(i);
        default: return false;
        }
    }
    if (bit(w, 15)) return false;
    if (bit(w, 29)) {
        if (!bit(w, 10)) return simd_extract(i);
        return field(w, 23, 21) == 0 && simd_copy(i);
    }
    if (bit(w, 10)) return field(w, 23, 21) == 0 && simd_copy(i);
    return bit(w, 11) ? simd_permute(i) : simd_table_lookup(i);
}

// ---------------------------------------------------------------------------------------
// Advanced SIMD load/store structures
// ---------------------------------------------------------------------------------------

bool decode_simd_ldst_structure(Insn& i) {
    const u32 w = i.word;
    if (bit(w, 31)) return false;
    i.feature = Feature::AdvSimd;
    // bit 24 selects single structures, bit 23 the post-indexed forms, bit 22 loads.
    const bool q = bit(w, 30), post = bit(w, 23), load = bit(w, 22), single = bit(w, 24);
    const u32 rm = field(w, 20, 16), rn = field(w, 9, 5), rt = field(w, 4, 0);
    const u32 size = field(w, 11, 10);
    static constexpr O loads[4] = {O::Ld1, O::Ld2, O::Ld3, O::Ld4};
    static constexpr O stores[4] = {O::St1, O::St2, O::St3, O::St4};
    u32 bytes;  // bytes transferred, which is the post-index immediate
    if (!single) {  // LD1..LD4, ST1..ST4 (multiple structures)
        if (bit(w, 21) || (!post && rm != 0)) return false;
        u32 nregs, selem;
        switch (field(w, 15, 12)) {
        case 0b0000: nregs = 4; selem = 4; break;
        case 0b0010: nregs = 4; selem = 1; break;
        case 0b0100: nregs = 3; selem = 3; break;
        case 0b0110: nregs = 3; selem = 1; break;
        case 0b0111: nregs = 1; selem = 1; break;
        case 0b1000: nregs = 2; selem = 2; break;
        case 0b1010: nregs = 2; selem = 1; break;
        default: return false;
        }
        if (size == 3 && !q && selem != 1) return false;  // no 1D arrangement for LD2..LD4
        i.op = (load ? loads : stores)[selem - 1];
        i.nregs = static_cast<u8>(nregs);
        i.rt = vreg(rt, arr_sq(size, q));
        i.access = static_cast<u8>(1u << size);
        i.size = static_cast<u8>(q ? 128 : 64);
        bytes = nregs * (q ? 16 : 8);
    } else {
        const u32 r = bit(w, 21), opcode = field(w, 15, 13), s = bit(w, 12);
        if (!post && rm != 0) return false;
        const u32 selem = ((opcode & 1) << 1 | r) + 1;  // LD1..LD4
        const u32 scale = opcode >> 1;
        i.nregs = static_cast<u8>(selem);
        u32 esize;  // log2 of the element size in bytes
        if (scale == 3) {  // LDnR: load one structure and replicate it to all lanes
            if (!load || s) return false;
            static constexpr O replicate[4] = {O::Ld1r, O::Ld2r, O::Ld3r, O::Ld4r};
            i.op = replicate[selem - 1];
            i.rt = vreg(rt, arr_sq(size, q));
            i.size = static_cast<u8>(q ? 128 : 64);
            esize = size;
        } else {
            u32 index;
            if (scale == 0) {
                index = q << 3 | s << 2 | size;
                esize = 0;
            } else if (scale == 1) {
                if (size & 1) return false;
                index = q << 2 | s << 1 | (size >> 1);
                esize = 1;
            } else if (size == 0) {  // word: size is 00
                index = q << 1 | s;
                esize = 2;
            } else {
                if (size != 1 || s) return false;  // doubleword: size is 01 and S is 0
                index = q;
                esize = 3;
            }
            i.op = (load ? loads : stores)[selem - 1];
            i.rt = vreg(rt, elem_arr(esize), static_cast<int>(index));
            i.size = static_cast<u8>(8u << esize);
        }
        i.access = static_cast<u8>(1u << esize);
        bytes = selem << esize;
    }
    i.rn = gpr_sp(rn, true);
    if (!post) {
        i.addr = AddrMode::Offset;
    } else if (rm == 31) {
        i.addr = AddrMode::PostIndex;
        i.imm = bytes;
    } else {
        i.addr = AddrMode::PostIndexReg;
        i.rm = gpr(rm, true);
    }
    return true;
}

}  // namespace ttyd::a64::detail
