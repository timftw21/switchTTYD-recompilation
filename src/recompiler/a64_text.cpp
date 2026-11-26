#include <format>

#include "recompiler/a64.h"
#include "recompiler/a64_internal.h"

namespace ttyd::a64 {

using namespace detail;

namespace {

constexpr const char* kOpNames[] = {
#define TTYD_A64_NAME(name, text) text,
    TTYD_A64_OPS(TTYD_A64_NAME)
#undef TTYD_A64_NAME
};
static_assert(sizeof(kOpNames) / sizeof(kOpNames[0]) == static_cast<size_t>(Op::Count));

std::string dec(s64 value) { return std::format("#{}", value); }
std::string hexu(u64 value) { return std::format("#0x{:x}", value); }

std::string suffix_bh(const Insn& i) { return i.access == 1 ? "b" : i.access == 2 ? "h" : ""; }

// "a", "l" or "al" for the acquire and release forms of atomic instructions.
std::string order_suffix(const Insn& i) { return i.acquire && i.release ? "al" : i.acquire ? "a" : i.release ? "l" : ""; }

bool is_fp_zero_compare(Op op) {
    return op == Op::Fcmp || op == Op::Fcmpe || op == Op::Fcmeq || op == Op::Fcmgt || op == Op::Fcmge || op == Op::Fcmle || op == Op::Fcmlt;
}

// Floating-point immediate from its IEEE pattern: "#1.00000000".
std::string fp_literal(u64 pattern, u32 element_bits) {
    const double value = element_bits == 64 ? std::bit_cast<double>(pattern) : static_cast<double>(std::bit_cast<float>(static_cast<u32>(pattern)));
    return std::format("#{:.8f}", value);
}

std::string reg_list(const Insn& i, const Reg& first) {
    std::string out = "{ ";
    for (u32 k = 0; k < i.nregs; ++k) {
        if (k) out += ", ";
        Reg r = first;
        r.num = static_cast<u8>((first.num + k) & 31);
        r.idx = -1;
        out += reg_name(r);
    }
    out += " }";
    if (first.idx >= 0) out += std::format("[{}]", first.idx);
    return out;
}

std::string memory(const Insn& i) {
    const std::string base = reg_name(i.rn);
    switch (i.addr) {
    case AddrMode::Offset:
    case AddrMode::Unscaled:
        return i.imm != 0 ? std::format("[{}, {}]", base, dec(i.imm)) : std::format("[{}]", base);
    case AddrMode::PreIndex: return std::format("[{}, {}]!", base, dec(i.imm));
    case AddrMode::PostIndex: return std::format("[{}], {}", base, dec(i.imm));
    case AddrMode::PostIndexReg: return std::format("[{}], {}", base, reg_name(i.rm));
    case AddrMode::RegOffset: {
        std::string out = std::format("[{}, {}", base, reg_name(i.rm));
        if (i.extend == Extend::Uxtx) {
            if (i.extend_s) out += std::format(", lsl #{}", i.extend_amount);
        } else {
            out += ", ";
            out += extend_name(i.extend);
            if (i.extend_s) out += std::format(" #{}", i.extend_amount);
        }
        return out + "]";
    }
    case AddrMode::Literal: return dec(i.imm);
    default: return "";
    }
}

// ", <shift> #amount" for shifted registers (omitted for LSL #0).
std::string shift_suffix(const Insn& i) {
    if (i.shift == Shift::Lsl && i.shift_amount == 0) return "";
    return std::format(", {} #{}", shift_name(i.shift), i.shift_amount);
}

// ", <extend> #amount" for extended registers; LSL replaces UXTX/UXTW when SP is involved.
std::string extend_suffix(const Insn& i) {
    // The Arm ARM and LLVM print LSL for UXTX (64-bit) or UXTW (32-bit) when Rd or Rn is the
    // stack pointer, and omit a zero amount in that form.
    const bool lsl_form = (i.rd.wide() ? i.extend == Extend::Uxtx : i.extend == Extend::Uxtw) && (i.rd.is_sp() || i.rn.is_sp());
    if (lsl_form) return i.extend_amount ? std::format(", lsl #{}", i.extend_amount) : "";
    return i.extend_amount ? std::format(", {} #{}", extend_name(i.extend), i.extend_amount) : std::format(", {}", extend_name(i.extend));
}

std::string hint_name(u32 imm) {
    switch (imm) {
    case 0: return "nop";
    case 1: return "yield";
    case 2: return "wfe";
    case 3: return "wfi";
    case 4: return "sev";
    case 5: return "sevl";
    case 20: return "csdb";
    default: return "";
    }
}

std::string pstate_name(u32 sel) {
    switch (sel) {
    case 0 << 3 | 5: return "spsel";
    case 3 << 3 | 6: return "daifset";
    case 3 << 3 | 7: return "daifclr";
    default: return std::format("#{}", sel);
    }
}

std::string sysreg_name(u32 enc) {  // enc = bits 19:5 = o0:op1:CRn:CRm:op2; op0 = 2 + o0
    return std::format("s{}_{}_c{}_c{}_{}", 2 + ((enc >> 14) & 1), (enc >> 11) & 7, (enc >> 7) & 15, (enc >> 3) & 15, enc & 7);
}

}  // namespace

std::string_view op_name(Op op) { return kOpNames[static_cast<size_t>(op)]; }

const char* feature_name(Feature feature) {
    switch (feature) {
    case Feature::Base: return "base";
    case Feature::Fp: return "fp";
    case Feature::AdvSimd: return "advsimd";
    case Feature::Crc32: return "crc32";
    case Feature::Aes: return "aes";
    case Feature::Sha1: return "sha1";
    case Feature::Sha256: return "sha256";
    case Feature::Pmull64: return "pmull64";
    case Feature::Lse: return "lse";
    }
    return "?";
}

u32 arr_lanes(Arr arr) {
    switch (arr) {
    case Arr::B8: return 8;
    case Arr::B16: return 16;
    case Arr::H4: return 4;
    case Arr::H8: return 8;
    case Arr::S2: return 2;
    case Arr::S4: return 4;
    case Arr::D2: return 2;
    default: return 1;
    }
}

u32 arr_element_bits(Arr arr) {
    switch (arr) {
    case Arr::B8:
    case Arr::B16:
    case Arr::B: return 8;
    case Arr::H4:
    case Arr::H8:
    case Arr::H: return 16;
    case Arr::S2:
    case Arr::S4:
    case Arr::S: return 32;
    case Arr::D1:
    case Arr::D2:
    case Arr::D: return 64;
    case Arr::Q1: return 128;
    default: return 0;
    }
}

u32 arr_bits(Arr arr) {
    switch (arr) {
    case Arr::B8:
    case Arr::H4:
    case Arr::S2:
    case Arr::D1: return 64;
    case Arr::B16:
    case Arr::H8:
    case Arr::S4:
    case Arr::D2:
    case Arr::Q1: return 128;
    default: return 0;
    }
}

std::string_view arr_suffix(Arr arr) {
    switch (arr) {
    case Arr::B8: return "8b";
    case Arr::B16: return "16b";
    case Arr::H4: return "4h";
    case Arr::H8: return "8h";
    case Arr::S2: return "2s";
    case Arr::S4: return "4s";
    case Arr::D1: return "1d";
    case Arr::D2: return "2d";
    case Arr::Q1: return "1q";
    case Arr::B: return "b";
    case Arr::H: return "h";
    case Arr::S: return "s";
    case Arr::D: return "d";
    default: return "";
    }
}

std::string reg_name(const Reg& r) {
    switch (r.kind) {
    case RegKind::None: return "";
    case RegKind::W: return r.num == 31 ? "wzr" : std::format("w{}", r.num);
    case RegKind::X: return r.num == 31 ? "xzr" : std::format("x{}", r.num);
    case RegKind::Wsp: return r.num == 31 ? "wsp" : std::format("w{}", r.num);
    case RegKind::Xsp: return r.num == 31 ? "sp" : std::format("x{}", r.num);
    case RegKind::B: return std::format("b{}", r.num);
    case RegKind::H: return std::format("h{}", r.num);
    case RegKind::S: return std::format("s{}", r.num);
    case RegKind::D: return std::format("d{}", r.num);
    case RegKind::Q: return std::format("q{}", r.num);
    case RegKind::V: {
        std::string out = std::format("v{}", r.num);
        if (r.arr != Arr::None) {
            out += '.';
            out += arr_suffix(r.arr);
        }
        if (r.idx >= 0) out += std::format("[{}]", r.idx);
        return out;
    }
    }
    return "?";
}

std::string cond_name(Cond cond) {
    static constexpr const char* names[16] = {"eq", "ne", "hs", "lo", "mi", "pl", "vs", "vc", "hi", "ls", "ge", "lt", "gt", "le", "al", "nv"};
    return names[static_cast<u32>(cond) & 15];
}

std::string_view prefetch_name(u32 prfop) {
    // pld/pli/pst x l1/l2/l3/slc x keep/strm. The slc (system level cache) targets and IR (24) are
    // later additions that LLVM also names; the other values print as plain numbers.
    static constexpr const char* names[3][4][2] = {
        {{"pldl1keep", "pldl1strm"}, {"pldl2keep", "pldl2strm"}, {"pldl3keep", "pldl3strm"}, {"pldslckeep", "pldslcstrm"}},
        {{"plil1keep", "plil1strm"}, {"plil2keep", "plil2strm"}, {"plil3keep", "plil3strm"}, {"plislckeep", "plislcstrm"}},
        {{"pstl1keep", "pstl1strm"}, {"pstl2keep", "pstl2strm"}, {"pstl3keep", "pstl3strm"}, {"pstslckeep", "pstslcstrm"}},
    };
    const u32 type = (prfop >> 3) & 3, target = (prfop >> 1) & 3;
    if (type == 3) return prfop == 24 ? "ir" : "";
    return names[type][target][prfop & 1];
}

std::string_view barrier_option_name(u32 option) {
    switch (option) {
    case 1: return "oshld";
    case 2: return "oshst";
    case 3: return "osh";
    case 5: return "nshld";
    case 6: return "nshst";
    case 7: return "nsh";
    case 9: return "ishld";
    case 10: return "ishst";
    case 11: return "ish";
    case 13: return "ld";
    case 14: return "st";
    case 15: return "sy";
    default: return {};
    }
}

std::string_view extend_name(Extend extend) {
    static constexpr const char* names[8] = {"uxtb", "uxth", "uxtw", "uxtx", "sxtb", "sxth", "sxtw", "sxtx"};
    return names[static_cast<u32>(extend) & 7];
}

std::string_view shift_name(Shift shift) {
    static constexpr const char* names[5] = {"lsl", "lsr", "asr", "ror", "msl"};
    return names[static_cast<u32>(shift) % 5];
}

std::string mnemonic(const Insn& i) {
    switch (i.op) {
    case Op::Invalid: return "invalid";
    case Op::BCond: return "b." + cond_name(i.cond);
    case Op::Ldr:
    case Op::Str: {
        std::string base = i.op == Op::Ldr ? "ldr" : "str";
        if (i.unprivileged) base = i.op == Op::Ldr ? "ldtr" : "sttr";
        else if (i.addr == AddrMode::Unscaled) base = i.op == Op::Ldr ? "ldur" : "stur";
        if (!i.rt.is_gpr()) return base;
        if (i.sign_extend) return base + (i.access == 1 ? "sb" : i.access == 2 ? "sh" : "sw");
        return base + suffix_bh(i);
    }
    case Op::Ldp:
    case Op::Stp:
        if (i.sign_extend) return "ldpsw";
        if (i.nontemporal) return i.op == Op::Ldp ? "ldnp" : "stnp";
        return std::string(op_name(i.op));
    case Op::Prfm: return i.addr == AddrMode::Unscaled ? "prfum" : "prfm";
    case Op::Ldxr: return std::string(i.acquire ? "ldaxr" : "ldxr") + suffix_bh(i);
    case Op::Stxr: return std::string(i.release ? "stlxr" : "stxr") + suffix_bh(i);
    case Op::Ldxp: return i.acquire ? "ldaxp" : "ldxp";
    case Op::Stxp: return i.release ? "stlxp" : "stxp";
    case Op::Ldar: return "ldar" + suffix_bh(i);
    case Op::Stlr: return "stlr" + suffix_bh(i);
    case Op::Ldadd:
    case Op::Ldclr:
    case Op::Ldeor:
    case Op::Ldset:
    case Op::Ldsmax:
    case Op::Ldsmin:
    case Op::Ldumax:
    case Op::Ldumin:
    case Op::Swp:
    case Op::Cas: return std::string(op_name(i.op)) + order_suffix(i) + suffix_bh(i);
    case Op::Casp: return "casp" + order_suffix(i);
    case Op::Crc32:
    case Op::Crc32c: return std::string(op_name(i.op)) + (i.access == 1 ? "b" : i.access == 2 ? "h" : i.access == 4 ? "w" : "x");
    case Op::Hint: {
        const std::string name = hint_name(static_cast<u32>(i.imm));
        return name.empty() ? "hint" : name;
    }
    case Op::Add:
    case Op::Sub:
    case Op::And:
    case Op::Bic:
    case Op::Adc:
    case Op::Sbc:
        if (i.rd.is_gpr() || i.rd.kind == RegKind::None) return std::string(op_name(i.op)) + (i.setflags ? "s" : "");
        break;
    default: break;
    }
    return std::string(op_name(i.op)) + (i.part2 ? "2" : "");
}

// AdvSIMD modified immediate: MOVI, MVNI, ORR, BIC and FMOV (vector, immediate).
static std::string vector_immediate_operands(const Insn& i) {
    std::string s = reg_name(i.rd);
    if (i.op == Op::Fmov) return s + ", " + fp_literal(i.bits, i.size);
    if (i.op == Op::Movi && i.size == 64) return s + ", " + hexu(i.bits);  // 64-bit byte mask
    s += ", " + dec(i.imm2);
    if (i.shift_amount) s += std::format(", {} #{}", shift_name(i.shift), i.shift_amount);
    return s;
}

std::string operands(const Insn& i) {
    if (i.form == Form::VecImm) return vector_immediate_operands(i);
    std::string s;
    auto add = [&](const std::string& token) {
        if (token.empty()) return;
        if (!s.empty()) s += ", ";
        s += token;
    };
    auto regs = [&](bool d, bool n, bool m, bool a) {
        if (d) add(reg_name(i.rd));
        if (n) add(reg_name(i.rn));
        if (m) add(reg_name(i.rm));
        if (a) add(reg_name(i.ra));
    };
    switch (i.op) {
    case Op::Invalid: break;
    case Op::Adr:
    case Op::Adrp:
        add(reg_name(i.rd));
        add(dec(i.imm));
        break;
    case Op::Add:
    case Op::Sub:
    case Op::And:
    case Op::Orr:
    case Op::Eor:
    case Op::Bic:
    case Op::Orn:
    case Op::Eon:
        if (i.rd.is_gpr() || i.rd.kind == RegKind::None) {
            regs(true, true, false, false);
            if (i.form == Form::Imm) {
                if (i.op == Op::Add || i.op == Op::Sub) {
                    add(dec(i.imm >> i.shift_amount));
                    if (i.shift_amount) s += std::format(", lsl #{}", i.shift_amount);
                } else {
                    add(hexu(i.bits));
                }
            } else if (i.form == Form::Shifted) {
                add(reg_name(i.rm));
                s += shift_suffix(i);
            } else {
                add(reg_name(i.rm));
                s += extend_suffix(i);
            }
            break;
        }
        regs(true, true, true, false);  // AdvSIMD register forms
        break;
    case Op::Adc:
    case Op::Sbc:
    case Op::Lslv:
    case Op::Lsrv:
    case Op::Asrv:
    case Op::Rorv:
    case Op::Udiv:
    case Op::Sdiv:
    case Op::Smulh:
    case Op::Umulh:
    case Op::Crc32:
    case Op::Crc32c: regs(true, true, true, false); break;
    case Op::Madd:
    case Op::Msub:
    case Op::Smaddl:
    case Op::Smsubl:
    case Op::Umaddl:
    case Op::Umsubl: regs(true, true, true, true); break;
    case Op::Movn:
    case Op::Movz:
    case Op::Movk:
        add(reg_name(i.rd));
        add(dec(i.imm));
        if (i.shift_amount) s += std::format(", lsl #{}", i.shift_amount);
        break;
    case Op::Sbfm:
    case Op::Bfm:
    case Op::Ubfm:
        regs(true, true, false, false);
        add(dec(i.imm));
        add(dec(i.imm2));
        break;
    case Op::Extr:
        regs(true, true, true, false);
        add(dec(i.imm));
        break;
    case Op::Rbit:
    case Op::Rev16:
    case Op::Rev:
    case Op::Rev32:
    case Op::Clz:
    case Op::Cls: regs(true, true, false, false); break;
    case Op::Csel:
    case Op::Csinc:
    case Op::Csinv:
    case Op::Csneg:
        regs(true, true, true, false);
        add(cond_name(i.cond));
        break;
    case Op::Ccmp:
    case Op::Ccmn:
        add(reg_name(i.rn));
        add(i.form == Form::Imm ? dec(i.imm) : reg_name(i.rm));
        add(dec(i.imm2));
        add(cond_name(i.cond));
        break;
    case Op::B:
    case Op::Bl:
    case Op::BCond: add(dec(i.imm)); break;
    case Op::Cbz:
    case Op::Cbnz:
        add(reg_name(i.rt));
        add(dec(i.imm));
        break;
    case Op::Tbz:
    case Op::Tbnz:
        add(reg_name(i.rt));
        add(dec(i.imm2));
        add(dec(i.imm));
        break;
    case Op::Br:
    case Op::Blr: add(reg_name(i.rn)); break;
    case Op::Ret:
        if (i.rn.num != 30) add(reg_name(i.rn));
        break;
    case Op::Eret:
    case Op::Drps: break;
    case Op::Svc:
    case Op::Hvc:
    case Op::Smc:
    case Op::Brk:
    case Op::Hlt:
    case Op::Dcps1:
    case Op::Dcps2:
    case Op::Dcps3:
    case Op::Udf: add(dec(i.imm)); break;
    case Op::Hint:
        if (hint_name(static_cast<u32>(i.imm)).empty()) add(dec(i.imm));
        break;
    case Op::Clrex:
        if (i.imm != 15) add(dec(i.imm));
        break;
    case Op::Dsb:
    case Op::Dmb: {
        const auto name = barrier_option_name(static_cast<u32>(i.imm));
        add(name.empty() ? dec(i.imm) : std::string(name));
        break;
    }
    case Op::Isb:
        if (i.imm != 15) add(dec(i.imm));
        break;
    case Op::MsrImm:
        add(pstate_name(i.sysreg));
        add(dec(i.imm));
        break;
    case Op::Sys:
        add(dec((i.sysreg >> 11) & 7));
        add(std::format("c{}", (i.sysreg >> 7) & 15));
        add(std::format("c{}", (i.sysreg >> 3) & 15));
        add(dec(i.sysreg & 7));
        if (i.rt.num != 31) add(reg_name(i.rt));  // Xt defaults to XZR
        break;
    case Op::Sysl:
        add(reg_name(i.rt));
        add(dec((i.sysreg >> 11) & 7));
        add(std::format("c{}", (i.sysreg >> 7) & 15));
        add(std::format("c{}", (i.sysreg >> 3) & 15));
        add(dec(i.sysreg & 7));
        break;
    case Op::Mrs:
        add(reg_name(i.rt));
        add(sysreg_name(i.sysreg));
        break;
    case Op::Msr:
        add(sysreg_name(i.sysreg));
        add(reg_name(i.rt));
        break;
    case Op::Ldr:
    case Op::Str:
        add(reg_name(i.rt));
        add(memory(i));
        break;
    case Op::Ldp:
    case Op::Stp:
        add(reg_name(i.rt));
        add(reg_name(i.rt2));
        add(memory(i));
        break;
    case Op::Prfm: {
        const auto name = prefetch_name(i.imm2);
        add(name.empty() ? dec(i.imm2) : std::string(name));
        add(memory(i));
        break;
    }
    case Op::Ldxr:
    case Op::Ldar:
    case Op::Stlr:
        add(reg_name(i.rt));
        add(std::format("[{}]", reg_name(i.rn)));
        break;
    case Op::Stxr:
        add(reg_name(i.rs));
        add(reg_name(i.rt));
        add(std::format("[{}]", reg_name(i.rn)));
        break;
    case Op::Ldxp:
        add(reg_name(i.rt));
        add(reg_name(i.rt2));
        add(std::format("[{}]", reg_name(i.rn)));
        break;
    case Op::Stxp:
        add(reg_name(i.rs));
        add(reg_name(i.rt));
        add(reg_name(i.rt2));
        add(std::format("[{}]", reg_name(i.rn)));
        break;
    case Op::Ldadd:
    case Op::Ldclr:
    case Op::Ldeor:
    case Op::Ldset:
    case Op::Ldsmax:
    case Op::Ldsmin:
    case Op::Ldumax:
    case Op::Ldumin:
    case Op::Swp:
    case Op::Cas:
        add(reg_name(i.rs));
        add(reg_name(i.rt));
        add(std::format("[{}]", reg_name(i.rn)));
        break;
    case Op::Casp: {
        Reg rs2 = i.rs;
        rs2.num = static_cast<u8>(i.rs.num + 1);
        add(reg_name(i.rs));
        add(reg_name(rs2));
        add(reg_name(i.rt));
        add(reg_name(i.rt2));
        add(std::format("[{}]", reg_name(i.rn)));
        break;
    }
    case Op::Ld1:
    case Op::Ld2:
    case Op::Ld3:
    case Op::Ld4:
    case Op::St1:
    case Op::St2:
    case Op::St3:
    case Op::St4:
    case Op::Ld1r:
    case Op::Ld2r:
    case Op::Ld3r:
    case Op::Ld4r:
        add(reg_list(i, i.rt));
        add(memory(i));
        break;
    case Op::Tbl:
    case Op::Tbx:
        add(reg_name(i.rd));
        add(reg_list(i, i.rn));
        add(reg_name(i.rm));
        break;
    default:  // scalar floating point and Advanced SIMD: registers, then the trailing operand
        regs(true, true, true, true);
        switch (i.form) {
        case Form::Zero: add(is_fp_zero_compare(i.op) ? "#0.0" : "#0"); break;
        case Form::Imm:
        case Form::FixedPoint: add(dec(i.imm)); break;
        case Form::Imm8: add(fp_literal(i.bits, i.size)); break;
        default: break;
        }
        if (i.op == Op::Fccmp || i.op == Op::Fccmpe) add(dec(i.imm2));
        if (i.op == Op::Fccmp || i.op == Op::Fccmpe || i.op == Op::Fcsel) add(cond_name(i.cond));
        break;
    }
    return s;
}

std::string to_string(const Insn& insn) {
    if (!insn.valid()) return std::format(".word 0x{:08x}", insn.word);
    const std::string ops = operands(insn);
    std::string text = mnemonic(insn);
    if (!ops.empty()) {
        text += ' ';
        text += ops;
    }
    return text;
}

}  // namespace ttyd::a64
