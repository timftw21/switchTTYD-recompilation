#include "recompiler/a64.h"

#include "recompiler/a64_internal.h"

// Encoding tables follow the Arm Architecture Reference Manual for A-profile (DDI 0487),
// chapter C4 "The A64 Instruction Set Encoding". The top-level split is on bits [28:25].
// Every group function returns false for unallocated encodings.

namespace ttyd::a64 {

using namespace detail;

namespace {

constexpr u64 ones(unsigned n) { return n >= 64 ? ~0ull : (1ull << n) - 1; }

constexpr u64 ror_element(u64 value, unsigned amount, unsigned esize) {
    amount %= esize;
    if (amount == 0) return value;
    return ((value >> amount) | (value << (esize - amount))) & ones(esize);
}

constexpr u64 replicate(u64 element, unsigned esize, unsigned datasize) {
    u64 out = 0;
    for (unsigned at = 0; at < datasize; at += esize) out |= element << at;
    return out;
}

// ---------------------------------------------------------------------------------------
// Data processing, immediate
// ---------------------------------------------------------------------------------------

bool dp_imm(Insn& i) {
    const u32 w = i.word;
    const bool sf = bit(w, 31);
    const u32 rd = field(w, 4, 0), rn = field(w, 9, 5);
    i.size = sf ? 64 : 32;
    switch (field(w, 25, 23)) {
    case 0b000:
    case 0b001: {  // PC-relative addressing
        const u64 immlo = field(w, 30, 29), immhi = field(w, 23, 5);
        i.op = sf ? Op::Adrp : Op::Adr;
        i.size = 64;
        i.rd = gpr(rd, true);
        i.imm = sext(immhi << 2 | immlo, 21);
        if (sf) i.imm *= 4096;
        return true;
    }
    case 0b010: {  // Add/subtract (immediate)
        i.op = bit(w, 30) ? Op::Sub : Op::Add;
        i.form = Form::Imm;
        i.setflags = bit(w, 29);
        i.shift_amount = bit(w, 22) ? 12 : 0;
        i.imm = static_cast<s64>(field(w, 21, 10)) << i.shift_amount;
        i.rn = gpr_sp(rn, sf);
        i.rd = i.setflags ? gpr(rd, sf) : gpr_sp(rd, sf);
        return true;
    }
    case 0b100: {  // Logical (immediate)
        const u32 n = bit(w, 22);
        if (!sf && n) return false;
        u64 wmask, tmask;
        if (!decode_bit_masks(n, field(w, 15, 10), field(w, 21, 16), true, i.size, wmask, tmask)) return false;
        static constexpr Op ops[4] = {Op::And, Op::Orr, Op::Eor, Op::And};
        const u32 opc = field(w, 30, 29);
        i.op = ops[opc];
        i.form = Form::Imm;
        i.setflags = opc == 3;
        i.bits = wmask;
        i.rn = gpr(rn, sf);
        i.rd = i.setflags ? gpr(rd, sf) : gpr_sp(rd, sf);
        return true;
    }
    case 0b101: {  // Move wide (immediate)
        const u32 opc = field(w, 30, 29), hw = field(w, 22, 21);
        if (opc == 1 || (!sf && hw >= 2)) return false;
        i.op = opc == 0 ? Op::Movn : opc == 2 ? Op::Movz : Op::Movk;
        i.imm = field(w, 20, 5);
        i.shift_amount = static_cast<u8>(hw * 16);
        i.rd = gpr(rd, sf);
        return true;
    }
    case 0b110: {  // Bitfield
        const u32 opc = field(w, 30, 29), n = bit(w, 22);
        const u32 immr = field(w, 21, 16), imms = field(w, 15, 10);
        if (opc == 3 || n != static_cast<u32>(sf)) return false;
        if (!sf && (bit(immr, 5) || bit(imms, 5))) return false;
        if (!decode_bit_masks(n, imms, immr, false, i.size, i.bits, i.bits2)) return false;
        i.op = opc == 0 ? Op::Sbfm : opc == 1 ? Op::Bfm : Op::Ubfm;
        i.imm = immr;
        i.imm2 = imms;
        i.rd = gpr(rd, sf);
        i.rn = gpr(rn, sf);
        return true;
    }
    case 0b111: {  // Extract
        const u32 imms = field(w, 15, 10);
        if (field(w, 30, 29) != 0 || bit(w, 22) != static_cast<u32>(sf) || bit(w, 21) != 0) return false;
        if (!sf && bit(imms, 5)) return false;
        i.op = Op::Extr;
        i.imm = imms;
        i.rd = gpr(rd, sf);
        i.rn = gpr(rn, sf);
        i.rm = gpr(field(w, 20, 16), sf);
        return true;
    }
    default:
        return false;  // 011: add/subtract with tags (ARMv8.5 MTE)
    }
}

// ---------------------------------------------------------------------------------------
// Data processing, register
// ---------------------------------------------------------------------------------------

bool dp_reg_two_source(Insn& i, bool sf) {
    const u32 w = i.word;
    const u32 opcode = field(w, 15, 10);
    i.rd = gpr(field(w, 4, 0), sf);
    i.rn = gpr(field(w, 9, 5), sf);
    i.rm = gpr(field(w, 20, 16), sf);
    switch (opcode) {
    case 0b000010: i.op = Op::Udiv; return true;
    case 0b000011: i.op = Op::Sdiv; return true;
    case 0b001000: i.op = Op::Lslv; return true;
    case 0b001001: i.op = Op::Lsrv; return true;
    case 0b001010: i.op = Op::Asrv; return true;
    case 0b001011: i.op = Op::Rorv; return true;
    default: break;
    }
    if (field(opcode, 5, 3) == 0b010) {  // CRC32{B,H,W,X}, CRC32C{B,H,W,X}
        const u32 sz = field(opcode, 1, 0);
        if (sf != (sz == 3)) return false;
        i.op = bit(opcode, 2) ? Op::Crc32c : Op::Crc32;
        i.feature = Feature::Crc32;
        i.access = static_cast<u8>(1u << sz);
        i.rd = gpr(field(w, 4, 0), false);
        i.rn = gpr(field(w, 9, 5), false);
        i.rm = gpr(field(w, 20, 16), sz == 3);
        return true;
    }
    return false;  // PACGA, SUBP, IRG, GMI, SMAX, ... need later extensions
}

bool dp_reg_one_source(Insn& i, bool sf) {
    const u32 w = i.word;
    if (field(w, 20, 16) != 0) return false;  // pointer authentication variants
    i.rd = gpr(field(w, 4, 0), sf);
    i.rn = gpr(field(w, 9, 5), sf);
    switch (field(w, 15, 10)) {
    case 0b000000: i.op = Op::Rbit; return true;
    case 0b000001: i.op = Op::Rev16; return true;
    case 0b000010: i.op = sf ? Op::Rev32 : Op::Rev; return true;
    case 0b000011: i.op = Op::Rev; return sf;
    case 0b000100: i.op = Op::Clz; return true;
    case 0b000101: i.op = Op::Cls; return true;
    default: return false;
    }
}

bool dp_reg_three_source(Insn& i, bool sf) {
    const u32 w = i.word;
    const u32 op31 = field(w, 23, 21), o0 = bit(w, 15);
    if (field(w, 30, 29) != 0) return false;
    i.rd = gpr(field(w, 4, 0), sf);
    i.rn = gpr(field(w, 9, 5), sf);
    i.rm = gpr(field(w, 20, 16), sf);
    i.ra = gpr(field(w, 14, 10), sf);
    switch (op31) {
    case 0b000:
        i.op = o0 ? Op::Msub : Op::Madd;
        return true;
    case 0b001:
    case 0b101:  // SMADDL, SMSUBL, UMADDL, UMSUBL: 64-bit result from 32-bit operands
        if (!sf) return false;
        i.op = op31 == 0b001 ? (o0 ? Op::Smsubl : Op::Smaddl) : (o0 ? Op::Umsubl : Op::Umaddl);
        i.rn = gpr(field(w, 9, 5), false);
        i.rm = gpr(field(w, 20, 16), false);
        return true;
    case 0b010:
    case 0b110:  // SMULH, UMULH: Ra is a should-be-one field
        if (!sf || o0) return false;
        i.op = op31 == 0b010 ? Op::Smulh : Op::Umulh;
        i.ra = Reg{};
        if (field(w, 14, 10) != 31) return false;
        return true;
    default:
        return false;
    }
}

bool dp_reg(Insn& i) {
    const u32 w = i.word;
    const bool sf = bit(w, 31);
    const u32 rd = field(w, 4, 0), rn = field(w, 9, 5), rm = field(w, 20, 16);
    i.size = sf ? 64 : 32;
    if (!bit(w, 28)) {
        const u32 imm6 = field(w, 15, 10);
        if (!bit(w, 24)) {  // Logical (shifted register)
            if (!sf && bit(imm6, 5)) return false;
            static constexpr Op ops[4][2] = {{Op::And, Op::Bic}, {Op::Orr, Op::Orn}, {Op::Eor, Op::Eon}, {Op::And, Op::Bic}};
            const u32 opc = field(w, 30, 29);
            i.op = ops[opc][bit(w, 21)];
            i.form = Form::Shifted;
            i.setflags = opc == 3;
            i.shift = static_cast<Shift>(field(w, 23, 22));
            i.shift_amount = static_cast<u8>(imm6);
            i.rd = gpr(rd, sf);
            i.rn = gpr(rn, sf);
            i.rm = gpr(rm, sf);
            return true;
        }
        i.op = bit(w, 30) ? Op::Sub : Op::Add;
        i.setflags = bit(w, 29);
        if (!bit(w, 21)) {  // Add/subtract (shifted register)
            const u32 shift = field(w, 23, 22);
            if (shift == 3 || (!sf && bit(imm6, 5))) return false;
            i.form = Form::Shifted;
            i.shift = static_cast<Shift>(shift);
            i.shift_amount = static_cast<u8>(imm6);
            i.rd = gpr(rd, sf);
            i.rn = gpr(rn, sf);
            i.rm = gpr(rm, sf);
            return true;
        }
        // Add/subtract (extended register)
        const u32 option = field(w, 15, 13), imm3 = field(w, 12, 10);
        if (field(w, 23, 22) != 0 || imm3 > 4) return false;
        i.form = Form::Extended;
        i.extend = static_cast<Extend>(option);
        i.extend_amount = static_cast<u8>(imm3);
        i.rd = i.setflags ? gpr(rd, sf) : gpr_sp(rd, sf);
        i.rn = gpr_sp(rn, sf);
        i.rm = gpr(rm, sf && (option & 3) == 3);
        return true;
    }
    if (bit(w, 24)) return dp_reg_three_source(i, sf);
    switch (field(w, 23, 21)) {
    case 0b000: {  // Add/subtract (with carry)
        if (field(w, 15, 10) != 0) return false;  // RMIF, SETF8, SETF16 need ARMv8.4
        i.op = bit(w, 30) ? Op::Sbc : Op::Adc;
        i.setflags = bit(w, 29);
        i.rd = gpr(rd, sf);
        i.rn = gpr(rn, sf);
        i.rm = gpr(rm, sf);
        return true;
    }
    case 0b010: {  // Conditional compare (register and immediate)
        if (!bit(w, 29) || bit(w, 10) || bit(w, 4)) return false;
        i.op = bit(w, 30) ? Op::Ccmp : Op::Ccmn;
        i.setflags = true;
        i.cond = static_cast<Cond>(field(w, 15, 12));
        i.imm2 = field(w, 3, 0);
        i.rn = gpr(rn, sf);
        if (bit(w, 11)) {
            i.form = Form::Imm;
            i.imm = rm;
        } else {
            i.form = Form::Reg;
            i.rm = gpr(rm, sf);
        }
        return true;
    }
    case 0b100: {  // Conditional select
        if (bit(w, 29)) return false;
        const u32 op = bit(w, 30), op2 = field(w, 11, 10);
        if (op2 > 1) return false;
        i.op = op ? (op2 ? Op::Csneg : Op::Csinv) : (op2 ? Op::Csinc : Op::Csel);
        i.cond = static_cast<Cond>(field(w, 15, 12));
        i.rd = gpr(rd, sf);
        i.rn = gpr(rn, sf);
        i.rm = gpr(rm, sf);
        return true;
    }
    case 0b110:  // Data processing (2 source) and (1 source)
        if (bit(w, 29)) return false;
        return bit(w, 30) ? dp_reg_one_source(i, sf) : dp_reg_two_source(i, sf);
    default:
        return false;
    }
}

// ---------------------------------------------------------------------------------------
// Branches, exception generation and system instructions
// ---------------------------------------------------------------------------------------

bool system_group(Insn& i) {
    const u32 w = i.word;
    const u32 l = bit(w, 21), op0 = field(w, 20, 19), op1 = field(w, 18, 16);
    const u32 crn = field(w, 15, 12), crm = field(w, 11, 8), op2 = field(w, 7, 5), rt = field(w, 4, 0);
    i.sysreg = static_cast<u16>(field(w, 19, 5));
    if (op0 >= 2) {  // MRS, MSR (register)
        i.op = l ? Op::Mrs : Op::Msr;
        i.rt = gpr(rt, true);
        return true;
    }
    if (op0 == 1) {  // SYS, SYSL
        i.op = l ? Op::Sysl : Op::Sys;
        i.rt = gpr(rt, true);
        return true;
    }
    if (l || rt != 31) return false;
    switch (crn) {
    case 0b0100:  // MSR (immediate): the ARMv8.0 PSTATE fields SPSel, DAIFSet and DAIFClr
        if (!((op1 == 0 && op2 == 5) || (op1 == 3 && (op2 == 6 || op2 == 7)))) return false;
        i.op = Op::MsrImm;
        i.imm = crm;
        i.sysreg = static_cast<u16>(op1 << 3 | op2);
        return true;
    case 0b0010:  // HINT
        if (op1 != 3) return false;
        i.op = Op::Hint;
        i.imm = crm << 3 | op2;
        return true;
    case 0b0011:  // barriers and CLREX
        if (op1 != 3) return false;
        switch (op2) {
        case 0b010: i.op = Op::Clrex; break;
        case 0b100: i.op = Op::Dsb; break;
        case 0b101: i.op = Op::Dmb; break;
        case 0b110: i.op = Op::Isb; break;
        default: return false;
        }
        i.imm = crm;
        return true;
    default:
        return false;
    }
}

bool branch(Insn& i) {
    const u32 w = i.word;
    switch (field(w, 31, 29)) {
    case 0b000:
    case 0b100:  // Unconditional branch (immediate)
        i.op = bit(w, 31) ? Op::Bl : Op::B;
        i.imm = sext(field(w, 25, 0), 26) * 4;
        return true;
    case 0b001:
    case 0b101: {
        const bool sf = bit(w, 31), op = bit(w, 24);
        if (!bit(w, 25)) {  // Compare and branch (immediate)
            i.op = op ? Op::Cbnz : Op::Cbz;
            i.size = sf ? 64 : 32;
            i.rt = gpr(field(w, 4, 0), sf);
            i.imm = sext(field(w, 23, 5), 19) * 4;
            return true;
        }
        // Test and branch (immediate): b5 selects a 64-bit register for bit numbers 32..63
        i.op = op ? Op::Tbnz : Op::Tbz;
        i.size = sf ? 64 : 32;
        i.rt = gpr(field(w, 4, 0), sf);
        i.imm2 = (static_cast<u32>(sf) << 5) | field(w, 23, 19);
        i.imm = sext(field(w, 18, 5), 14) * 4;
        return true;
    }
    case 0b010:  // Conditional branch (immediate)
        if (bit(w, 25) || bit(w, 24) || bit(w, 4)) return false;
        i.op = Op::BCond;
        i.cond = static_cast<Cond>(field(w, 3, 0));
        i.imm = sext(field(w, 23, 5), 19) * 4;
        return true;
    case 0b110:
        if (bit(w, 25)) {  // Unconditional branch (register)
            if (field(w, 31, 25) != 0b1101011 || field(w, 20, 10) != 0b11111000000 || field(w, 4, 0) != 0) return false;
            const u32 opc = field(w, 24, 21), rn = field(w, 9, 5);
            switch (opc) {
            case 0b0000: i.op = Op::Br; break;
            case 0b0001: i.op = Op::Blr; break;
            case 0b0010: i.op = Op::Ret; break;
            case 0b0100: i.op = Op::Eret; break;
            case 0b0101: i.op = Op::Drps; break;
            default: return false;
            }
            if (opc >= 0b0100) return rn == 31;
            i.rn = gpr(rn, true);
            return true;
        }
        if (field(w, 31, 24) == 0xd4) {  // Exception generation
            const u32 opc = field(w, 23, 21), op2 = field(w, 4, 2), ll = field(w, 1, 0);
            if (op2 != 0) return false;
            i.imm = field(w, 20, 5);
            if (opc == 0 && ll >= 1) i.op = ll == 1 ? Op::Svc : ll == 2 ? Op::Hvc : Op::Smc;
            else if (opc == 1 && ll == 0) i.op = Op::Brk;
            else if (opc == 2 && ll == 0) i.op = Op::Hlt;
            else if (opc == 5 && ll >= 1) i.op = ll == 1 ? Op::Dcps1 : ll == 2 ? Op::Dcps2 : Op::Dcps3;
            else return false;
            return true;
        }
        if (field(w, 31, 22) == 0b1101010100) return system_group(i);
        return false;
    default:
        return false;
    }
}

// ---------------------------------------------------------------------------------------
// Loads and stores
// ---------------------------------------------------------------------------------------

// Load/store exclusive, ordered (LDAR, STLR) and, from ARMv8.1, compare-and-swap. The register
// fields these forms do not use (Rs, Rt2) are should-be-one fields in the Arm ARM: LLVM refuses
// words where they are not 31, and so does this decoder. Data registers are 32-bit unless the
// access is 64-bit.
bool ldst_exclusive(Insn& i) {
    const u32 w = i.word;
    if (bit(w, 24)) return false;
    const u32 size = field(w, 31, 30), o2 = bit(w, 23), l = bit(w, 22), o1 = bit(w, 21), o0 = bit(w, 15);
    const u32 rs = field(w, 20, 16), rt2 = field(w, 14, 10), rn = field(w, 9, 5), rt = field(w, 4, 0);
    const bool wide = size == 3;
    i.rn = gpr_sp(rn, true);
    i.access = static_cast<u8>(1u << size);
    i.size = wide ? 64 : 32;
    if (o2 && o1) {  // CAS (ARMv8.1 LSE)
        i.op = Op::Cas;
        i.feature = Feature::Lse;
        i.acquire = l;
        i.release = o0;
        i.rs = gpr(rs, wide);
        i.rt = gpr(rt, wide);
        if (rt2 != 31) return false;
        return true;
    }
    if (!o2 && o1 && size < 2) {  // CASP (ARMv8.1 LSE): size bit 0 selects 32 or 64-bit pairs
        const bool pair_wide = size == 1;
        if ((rs & 1) || (rt & 1)) return false;
        i.op = Op::Casp;
        i.feature = Feature::Lse;
        i.acquire = l;
        i.release = o0;
        i.size = pair_wide ? 64 : 32;
        i.access = pair_wide ? 8 : 4;
        i.rs = gpr(rs, pair_wide);
        i.rt = gpr(rt, pair_wide);
        i.rt2 = gpr(rt + 1, pair_wide);
        i.nregs = 2;
        if (rt2 != 31) return false;
        return true;
    }
    if (!o2 && !o1) {  // STXR, STLXR, LDXR, LDAXR
        i.exclusive = true;
        i.rt = gpr(rt, wide);
        if (l) {
            i.op = Op::Ldxr;
            i.acquire = o0;
            if (rs != 31 || rt2 != 31) return false;
        } else {
            i.op = Op::Stxr;
            i.release = o0;
            i.rs = gpr(rs, false);
            if (rt2 != 31) return false;
            i.unpredictable = rs == rt || (rs == rn && rn != 31);
        }
        return true;
    }
    if (!o2 && o1) {  // STXP, STLXP, LDXP, LDAXP (size is 32 or 64 bits here)
        i.exclusive = true;
        i.rt = gpr(rt, wide);
        i.rt2 = gpr(rt2, wide);
        if (l) {
            i.op = Op::Ldxp;
            i.acquire = o0;
            if (rs != 31 || rt == rt2) return false;  // Rt == Rt2 is UNPREDICTABLE; LLVM refuses it
        } else {
            i.op = Op::Stxp;
            i.release = o0;
            i.rs = gpr(rs, false);
            i.unpredictable = rs == rt || rs == rt2 || (rs == rn && rn != 31);
        }
        return true;
    }
    // o2 = 1, o1 = 0: ordered loads and stores (LDAR, STLR); LDLAR, STLLR need ARMv8.1 LOR
    if (!o0) return false;
    i.op = l ? Op::Ldar : Op::Stlr;
    i.acquire = l;
    i.release = !l;
    i.rt = gpr(rt, wide);
    if (rs != 31 || rt2 != 31) return false;
    return true;
}

bool ldst_literal(Insn& i) {
    const u32 w = i.word;
    if (field(w, 25, 24) != 0) return false;  // RCPC2 (ARMv8.4) unscaled forms
    const u32 opc = field(w, 31, 30), v = bit(w, 26), rt = field(w, 4, 0);
    i.addr = AddrMode::Literal;
    i.imm = sext(field(w, 23, 5), 19) * 4;
    if (!v) {
        if (opc == 3) {
            i.op = Op::Prfm;
            i.imm2 = rt;
            return true;
        }
        i.op = Op::Ldr;
        i.access = opc == 0 ? 4 : opc == 1 ? 8 : 4;
        i.sign_extend = opc == 2;
        i.size = opc == 0 ? 32 : 64;
        i.rt = gpr(rt, opc != 0);
        return true;
    }
    if (opc == 3) return false;
    i.op = Op::Ldr;
    i.size = 32u << opc;
    i.access = static_cast<u8>(4u << opc);
    i.rt = fpr(rt, i.size);
    return true;
}

bool ldst_pair(Insn& i) {
    const u32 w = i.word;
    if (bit(w, 25)) return false;  // load/store memory tags (ARMv8.5)
    const u32 opc = field(w, 31, 30), v = bit(w, 26), type = field(w, 24, 23), l = bit(w, 22);
    const u32 rt2 = field(w, 14, 10), rn = field(w, 9, 5), rt = field(w, 4, 0);
    u32 scale;  // log2 of the element size
    if (!v) {
        if (opc == 0 || opc == 2) {
            const bool wide = opc == 2;
            scale = wide ? 3 : 2;
            i.size = wide ? 64 : 32;
            i.rt = gpr(rt, wide);
            i.rt2 = gpr(rt2, wide);
        } else if (opc == 1) {  // LDPSW; STGP needs MTE and there is no LDNPSW
            if (!l || type == 0) return false;
            scale = 2;
            i.size = 64;
            i.sign_extend = true;
            i.rt = gpr(rt, true);
            i.rt2 = gpr(rt2, true);
        } else {
            return false;
        }
    } else {
        if (opc == 3) return false;
        scale = 2 + opc;
        i.size = 32u << opc;
        i.rt = fpr(rt, i.size);
        i.rt2 = fpr(rt2, i.size);
    }
    i.op = l ? Op::Ldp : Op::Stp;
    i.access = static_cast<u8>(1u << scale);
    i.nontemporal = type == 0;
    i.addr = type == 1 ? AddrMode::PostIndex : type == 3 ? AddrMode::PreIndex : AddrMode::Offset;
    i.imm = sext(field(w, 21, 15), 7) * (1 << scale);
    i.rn = gpr_sp(rn, true);
    const bool writeback = type == 1 || type == 3;
    // LDP with Rt == Rt2, and writeback onto a data register, are CONSTRAINED UNPREDICTABLE; LLVM refuses them.
    if ((l && rt == rt2) || (writeback && i.rt.is_gpr() && (rt == rn || rt2 == rn) && rn != 31)) return false;
    return true;
}

// Decodes (size, V, opc) as shared by the single-register encodings.
bool ldst_kind(Insn& i, u32 size, u32 v, u32 opc, u32 rt, bool allow_prfm) {
    i.access = static_cast<u8>(1u << size);
    if (!v) {
        if (opc <= 1) {
            i.op = opc ? Op::Ldr : Op::Str;
            i.size = size == 3 ? 64 : 32;
            i.rt = gpr(rt, size == 3);
            return true;
        }
        if (opc == 2 && size == 3) {
            if (!allow_prfm) return false;
            i.op = Op::Prfm;
            i.imm2 = rt;
            i.access = 8;
            return true;
        }
        if (size == 3 || (opc == 3 && size == 2)) return false;
        i.op = Op::Ldr;
        i.sign_extend = true;
        i.size = opc == 2 ? 64 : 32;
        i.rt = gpr(rt, opc == 2);
        return true;
    }
    if (opc >= 2 && size != 0) return false;
    i.op = (opc & 1) ? Op::Ldr : Op::Str;
    i.size = opc >= 2 ? 128 : 8u << size;
    if (opc >= 2) i.access = 16;
    i.rt = fpr(rt, i.size);
    return true;
}

bool ldst_atomic(Insn& i) {
    const u32 w = i.word;
    if (bit(w, 26)) return false;
    const u32 size = field(w, 31, 30), o3 = bit(w, 15), opc = field(w, 14, 12);
    static constexpr Op ops[8] = {Op::Ldadd, Op::Ldclr, Op::Ldeor, Op::Ldset, Op::Ldsmax, Op::Ldsmin, Op::Ldumax, Op::Ldumin};
    if (o3) {
        if (opc != 0) return false;  // LDAPR (ARMv8.3), ST64B... need later extensions
        i.op = Op::Swp;
    } else {
        i.op = ops[opc];
    }
    i.feature = Feature::Lse;
    i.acquire = bit(w, 23);
    i.release = bit(w, 22);
    i.access = static_cast<u8>(1u << size);
    i.size = size == 3 ? 64 : 32;
    i.rs = gpr(field(w, 20, 16), size == 3);
    i.rt = gpr(field(w, 4, 0), size == 3);
    i.rn = gpr_sp(field(w, 9, 5), true);
    return true;
}

bool ldst_register(Insn& i) {
    const u32 w = i.word;
    const u32 size = field(w, 31, 30), v = bit(w, 26), opc = field(w, 23, 22);
    const u32 rn = field(w, 9, 5), rt = field(w, 4, 0);
    if (bit(w, 24)) {  // Load/store register (unsigned immediate)
        if (!ldst_kind(i, size, v, opc, rt, true)) return false;
        i.addr = AddrMode::Offset;
        i.rn = gpr_sp(rn, true);
        i.imm = static_cast<s64>(field(w, 21, 10)) << (i.op == Op::Prfm ? 3 : log2_exact(i.access));
        return true;
    }
    const u32 mode = field(w, 11, 10);
    if (bit(w, 21)) {
        if (mode == 0) return ldst_atomic(i);
        if (mode != 2 || !bit(w, 14)) return false;  // register offset needs option<1> = 1
        if (!ldst_kind(i, size, v, opc, rt, true)) return false;
        // PRFM (register) with prfop<4:3> = 11 is where ARMv8.9 puts RPRFM, which LLVM decodes as such;
        // an ARMv8.0 core treats those prefetch operations as a NOP. Not decoded either way.
        if (i.op == Op::Prfm && (rt >> 3) == 3) return false;
        const u32 option = field(w, 15, 13);
        i.addr = AddrMode::RegOffset;
        i.rn = gpr_sp(rn, true);
        i.rm = gpr(field(w, 20, 16), bit(option, 0));
        i.extend = static_cast<Extend>(option);
        i.extend_s = bit(w, 12);
        i.extend_amount = i.extend_s ? static_cast<u8>(i.op == Op::Prfm ? 3 : log2_exact(i.access)) : 0;
        return true;
    }
    // imm9 forms: unscaled, post-index, unprivileged, pre-index
    if (mode == 2 && v) return false;  // no LDTR/STTR for SIMD&FP
    if (!ldst_kind(i, size, v, opc, rt, mode == 0)) return false;
    i.imm = sext(field(w, 20, 12), 9);
    i.rn = gpr_sp(rn, true);
    i.addr = mode == 1 ? AddrMode::PostIndex : mode == 3 ? AddrMode::PreIndex : AddrMode::Unscaled;
    i.unprivileged = mode == 2;
    if (rt == rn && rn != 31 && i.rt.is_gpr() && mode != 0) {
        // Writeback onto the data register is CONSTRAINED UNPREDICTABLE (LDTR and STTR have no
        // writeback, so the Arm ARM allows Rt == Rn there). LLVM refuses loads into W registers and
        // LDR X, in all three forms; everything else it decodes, so those set `unpredictable`.
        const bool refused = i.op == Op::Ldr && !(i.sign_extend && i.rt.wide());
        if (refused) return false;
        i.unpredictable = mode != 2;
    }
    return true;
}

bool ldst(Insn& i) {
    const u32 w = i.word;
    bool ok;
    switch (field(w, 29, 27)) {
    case 0b001: return bit(w, 26) ? decode_simd_ldst_structure(i) : ldst_exclusive(i);
    case 0b011: ok = ldst_literal(i); break;
    case 0b101: ok = ldst_pair(i); break;
    case 0b111: ok = ldst_register(i); break;
    default: return false;
    }
    // Loads and stores of SIMD&FP registers belong to the floating-point feature.
    if (ok && i.rt.kind >= RegKind::B && i.rt.kind <= RegKind::Q) i.feature = Feature::Fp;
    return ok;
}

}  // namespace

// ---------------------------------------------------------------------------------------
// Public helpers
// ---------------------------------------------------------------------------------------

bool decode_bit_masks(u32 n, u32 imms, u32 immr, bool immediate, u32 datasize, u64& wmask, u64& tmask) {
    // len = HighestSetBit(immN:NOT(imms)); the element size is 2^len, and len must be at least 1.
    const u32 pattern = (n << 6) | (~imms & 0x3f);
    if (pattern < 2) return false;
    const u32 len = 31 - static_cast<u32>(std::countl_zero(pattern));
    const u32 esize = 1u << len;
    if (esize > datasize) return false;
    const u32 levels = esize - 1;
    if (immediate && (imms & levels) == levels) return false;
    const u32 s = imms & levels, r = immr & levels;
    const u32 d = (s - r) & levels;
    const u64 welem = ones(s + 1);
    const u64 telem = ones(d + 1);
    wmask = replicate(ror_element(welem, r, esize), esize, datasize);
    tmask = replicate(telem, esize, datasize);
    return true;
}

u64 vfp_expand_imm(u32 imm8, u32 bits) {
    const u32 e = bits == 16 ? 5 : bits == 32 ? 8 : 11;  // exponent width
    const u32 f = bits - e - 1;                           // fraction width
    const u64 b6 = bit(imm8, 6);
    u64 exponent = (b6 ^ 1) << (e - 1);                    // NOT(imm8<6>)
    exponent |= (b6 ? ones(e - 3) : 0) << 2;               // Replicate(imm8<6>, E-3)
    exponent |= field(imm8, 5, 4);
    return (static_cast<u64>(bit(imm8, 7)) << (bits - 1)) | (exponent << f) | (static_cast<u64>(field(imm8, 3, 0)) << (f - 4));
}

u64 simd_expand_imm(u32 op, u32 cmode, u32 imm8) {
    switch (field(cmode, 3, 1)) {
    case 0: return replicate(imm8, 32, 64);
    case 1: return replicate(static_cast<u64>(imm8) << 8, 32, 64);
    case 2: return replicate(static_cast<u64>(imm8) << 16, 32, 64);
    case 3: return replicate(static_cast<u64>(imm8) << 24, 32, 64);
    case 4: return replicate(imm8, 16, 64);
    case 5: return replicate(static_cast<u64>(imm8) << 8, 16, 64);
    case 6: return bit(cmode, 0) ? replicate(static_cast<u64>(imm8) << 16 | 0xffff, 32, 64) : replicate(static_cast<u64>(imm8) << 8 | 0xff, 32, 64);
    default:
        if (!bit(cmode, 0)) {
            if (!op) return replicate(imm8, 8, 64);
            u64 out = 0;
            for (u32 b = 0; b < 8; ++b)
                if (bit(imm8, b)) out |= 0xffull << (8 * b);
            return out;
        }
        return op ? vfp_expand_imm(imm8, 64) : replicate(vfp_expand_imm(imm8, 32), 32, 64);
    }
}

Insn decode(u32 word) {
    Insn insn;
    insn.word = word;
    bool ok = false;
    switch (field(word, 28, 25)) {
    case 0b0000:  // Reserved: UDF is the only allocated encoding
        if (field(word, 31, 16) == 0) {
            insn.op = Op::Udf;
            insn.imm = field(word, 15, 0);
            ok = true;
        }
        break;
    case 0b1000:
    case 0b1001: ok = dp_imm(insn); break;
    case 0b1010:
    case 0b1011: ok = branch(insn); break;
    case 0b0100:
    case 0b0110:
    case 0b1100:
    case 0b1110: ok = ldst(insn); break;
    case 0b0101:
    case 0b1101: ok = dp_reg(insn); break;
    case 0b0111:
    case 0b1111: ok = decode_fp_simd(insn); break;
    default: break;  // 0001, 0011 unallocated; 0010 is SVE (ARMv8.2+)
    }
    if (!ok) {
        insn = Insn{};
        insn.word = word;
    }
    return insn;
}

}  // namespace ttyd::a64
