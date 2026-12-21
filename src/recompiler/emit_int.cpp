// Integer, load/store, atomic and system instructions of the C++ emitter, and the register and operand helpers
// every instruction group uses.
//
// Conventions of the generated expressions: a 32-bit (W) operand has C++ type u32 and a 64-bit (X) operand u64;
// writing a W register zero-extends, which the assignment to the u64 local does. Flags are the bool locals
// nf, zf, cf and vf. Temporaries live in braces and are named a, b, r, s, t, m so they cannot clash with guest
// registers (x0..x30, sp, v0..v31) or the context `c`.

#include <algorithm>

#include "recompiler/emit_internal.h"

namespace ttyd::emit {

using a64::AddrMode;
using a64::Cond;
using a64::Extend;
using a64::Form;
using a64::RegKind;
using a64::Shift;

// ---------------------------------------------------------------------------------------------------------
// Registers and operands
// ---------------------------------------------------------------------------------------------------------

std::string FunctionEmitter::imm_lit(u64 v, bool wide) const {
    return wide ? std::format("0x{:x}ull", v) : std::format("0x{:x}u", static_cast<u32>(v));
}

std::string FunctionEmitter::pc_lit(const Inst& in, s64 delta) const { return std::format("0x{:x}ull", static_cast<u64>(static_cast<s64>(abs(in.off)) + delta)); }

std::string FunctionEmitter::xreg(u32 n) const {
    if (n == 31) return compact_ ? "c.sp" : "sp";
    return compact_ ? std::format("c.x[{}]", n) : std::format("x{}", n);
}

std::string FunctionEmitter::rd_gpr(const Reg& r) {
    if (r.num == 31 && (r.kind == RegKind::W || r.kind == RegKind::X)) return r.wide() ? "0ull" : "0u";
    if (r.num == 31) sp_read_ = true;
    else x_read_ |= 1u << r.num;
    return r.wide() ? xreg(r.num) : "(u32)" + xreg(r.num);
}

std::string FunctionEmitter::rd_gpr64(const Reg& r) {
    if (r.num == 31 && (r.kind == RegKind::W || r.kind == RegKind::X)) return "0ull";
    if (r.num == 31) sp_read_ = true;
    else x_read_ |= 1u << r.num;
    return r.wide() ? xreg(r.num) : "(u64)(u32)" + xreg(r.num);
}

void FunctionEmitter::wr_gpr(const Reg& r, const std::string& expr) {
    if (r.num == 31 && (r.kind == RegKind::W || r.kind == RegKind::X)) return;  // the zero register discards writes
    const auto dest = xreg(r.num);
    if (r.wide() && expr == dest) return;  // x = x (an ADD of zero)
    if (r.num == 31) sp_written_ = true;
    else x_written_ |= 1u << r.num;
    line(r.wide() ? std::format("{} = {};", dest, expr) : std::format("{} = (u32)({});", dest, expr));
}

void FunctionEmitter::wr_effect(const Reg& r, const std::string& expr) {
    if (r.is_zero()) line(std::format("(void)({});", expr));
    else wr_gpr(r, expr);
}

std::string FunctionEmitter::vreg(u32 n, bool read, bool write) {
    if (read) v_read_ |= 1u << n;
    if (write) v_written_ |= 1u << n;
    return compact_ ? std::format("c.v[{}]", n) : std::format("v{}", n);
}

std::string FunctionEmitter::rd_vec(const Reg& r) {
    const std::string v = vreg(r.num, true, false);
    return a64::arr_bits(r.arr) == 64 ? std::format("m64({})", v) : v;
}

void FunctionEmitter::wr_vec(const Reg& r, const std::string& expr) {
    const std::string v = vreg(r.num, false, true);
    line(a64::arr_bits(r.arr) == 64 ? std::format("{} = m64({});", v, expr) : std::format("{} = {};", v, expr));
}

std::string FunctionEmitter::rd_fp(const Reg& r) {
    const std::string v = vreg(r.num, true, false);
    switch (r.kind) {
        case RegKind::B: return std::format("(u8){}[0]", v);
        case RegKind::H: return std::format("(u16){}[0]", v);
        case RegKind::S: return std::format("(u32){}[0]", v);
        case RegKind::D: return std::format("(u64){}[0]", v);
        default: return v;
    }
}

void FunctionEmitter::wr_fp(const Reg& r, const std::string& bits) {
    const std::string v = vreg(r.num, false, true);
    switch (r.kind) {
        case RegKind::B: line(std::format("{} = mk8({});", v, bits)); break;
        case RegKind::H: line(std::format("{} = mk16({});", v, bits)); break;
        case RegKind::S: line(std::format("{} = mk32({});", v, bits)); break;
        case RegKind::D: line(std::format("{} = mk64({});", v, bits)); break;
        default: line(std::format("{} = {};", v, bits)); break;
    }
}

void FunctionEmitter::use_flags(u32 mask) { flags_read_ |= mask; }

std::string FunctionEmitter::cond_expr(Cond cond) {
    switch (cond) {
        case Cond::Eq: return "zf";
        case Cond::Ne: return "!zf";
        case Cond::Hs: return "cf";
        case Cond::Lo: return "!cf";
        case Cond::Mi: return "nf";
        case Cond::Pl: return "!nf";
        case Cond::Vs: return "vf";
        case Cond::Vc: return "!vf";
        case Cond::Hi: return "cf && !zf";
        case Cond::Ls: return "!cf || zf";
        case Cond::Ge: return "nf == vf";
        case Cond::Lt: return "nf != vf";
        case Cond::Gt: return "!zf && nf == vf";
        case Cond::Le: return "zf || nf != vf";
        case Cond::Al: case Cond::Nv: return "true";
    }
    return "true";
}

std::string FunctionEmitter::shifted_operand(const Reg& rm, Shift shift, u32 amount, bool wide) {
    const std::string m = rd_gpr(rm);
    if (amount == 0) return m;
    switch (shift) {
        case Shift::Lsl: return std::format("({} << {})", m, amount);
        case Shift::Lsr: return std::format("({} >> {})", m, amount);
        case Shift::Asr: return wide ? std::format("(u64)((s64){} >> {})", m, amount) : std::format("(u32)((s32){} >> {})", m, amount);
        case Shift::Ror: return wide ? std::format("ror64({}, {})", m, amount) : std::format("ror32({}, {})", m, amount);
        default: return m;
    }
}

std::string FunctionEmitter::extended_operand(const Reg& rm, Extend ext, u32 amount, bool wide) {
    const std::string m = rd_gpr64(rm);
    std::string e;
    switch (ext) {
        case Extend::Uxtb: e = std::format("(u64)(u8){}", m); break;
        case Extend::Uxth: e = std::format("(u64)(u16){}", m); break;
        case Extend::Uxtw: e = std::format("(u64)(u32){}", m); break;
        case Extend::Uxtx: e = m; break;
        case Extend::Sxtb: e = std::format("(u64)(s64)(s8){}", m); break;
        case Extend::Sxth: e = std::format("(u64)(s64)(s16){}", m); break;
        case Extend::Sxtw: e = std::format("(u64)(s64)(s32){}", m); break;
        case Extend::Sxtx: e = m; break;
    }
    if (amount) e = std::format("(({}) << {})", e, amount);
    return wide ? e : std::format("(u32)({})", e);
}

// ---- flags -------------------------------------------------------------------------------------------------

std::string FunctionEmitter::flags_add_sub(bool sub, bool wide, u8 need, const std::string& a, const std::string& b, const std::string& r) const {
    const char* s = wide ? "s64" : "s32";
    std::string t;
    if (need & kN) t += std::format("nf = ({}){} < 0; ", s, r);
    if (need & kZ) t += std::format("zf = {} == 0; ", r);
    if (need & kC) t += sub ? std::format("cf = {} >= {}; ", a, b) : std::format("cf = {} < {}; ", r, a);
    if (need & kV) t += sub ? std::format("vf = ({})(({} ^ {}) & ({} ^ {})) < 0; ", s, a, b, a, r) : std::format("vf = ({})(({} ^ {}) & ({} ^ {})) < 0; ", s, a, r, b, r);
    return t;
}

std::string FunctionEmitter::flags_logic(bool wide, u8 need, const std::string& r) const {
    std::string t;
    if (need & kN) t += std::format("nf = ({}){} < 0; ", wide ? "s64" : "s32", r);
    if (need & kZ) t += std::format("zf = {} == 0; ", r);
    if (need & kC) t += "cf = false; ";
    if (need & kV) t += "vf = false; ";
    return t;
}

std::string FunctionEmitter::flags_const(u8 need, u32 nzcv) const {
    std::string t;
    if (need & kN) t += std::format("nf = {}; ", (nzcv >> 3) & 1 ? "true" : "false");
    if (need & kZ) t += std::format("zf = {}; ", (nzcv >> 2) & 1 ? "true" : "false");
    if (need & kC) t += std::format("cf = {}; ", (nzcv >> 1) & 1 ? "true" : "false");
    if (need & kV) t += std::format("vf = {}; ", nzcv & 1 ? "true" : "false");
    return t;
}

// ---- addressing --------------------------------------------------------------------------------------------

std::string FunctionEmitter::addr_of(const Inst& in, std::string& post) {
    const Insn& i = in.insn;
    const std::string base = rd_gpr64(i.rn);
    auto add_to_base = [&](const std::string& amount, bool minus) {
        if (i.rn.is_sp()) sp_written_ = true;
        else x_written_ |= 1u << i.rn.num;
        return std::format("{} {}= {};", xreg(i.rn.num), minus ? "-" : "+", amount);
    };
    switch (i.addr) {
        case AddrMode::PreIndex:
            post = add_to_base(std::format("{}ull", i.imm < 0 ? -i.imm : i.imm), i.imm < 0);
            [[fallthrough]];
        case AddrMode::Offset: case AddrMode::Unscaled:
            if (i.imm == 0) return base;
            return i.imm > 0 ? std::format("{} + {}ull", base, i.imm) : std::format("{} - {}ull", base, -i.imm);
        case AddrMode::PostIndex:
            post = add_to_base(std::format("{}ull", i.imm < 0 ? -i.imm : i.imm), i.imm < 0);
            return base;
        case AddrMode::PostIndexReg:
            post = add_to_base(rd_gpr64(i.rm), false);
            return base;
        case AddrMode::RegOffset: {
            const std::string off = extended_operand(i.rm, i.extend, i.extend_amount, true);
            return std::format("{} + {}", base, off);
        }
        default: return base;
    }
}

// ---------------------------------------------------------------------------------------------------------
// Dispatcher
// ---------------------------------------------------------------------------------------------------------

void FunctionEmitter::emit_unsupported(const Inst& in, const std::string& why) {
    const Insn& i = in.insn;
    stats_.add_unsupported(std::string(a64::op_name(i.op)) + " " + why, std::format("{} 0x{:08x} {:08x} {}", program_.module_name(module_), in.off, i.word, a64::to_string(i)));
    emit_stop(in, "UnsupportedInstruction", pc_lit(in), "0", std::format("emitter has no semantics for {}", a64::to_string(i)));
}

void FunctionEmitter::emit_insn(const Inst& in) {
    cur_ = &in;
    ends_flow_ = false;
    ++stats_.instructions;
    const Insn& i = in.insn;
    if (in.trap_word) {
        ++stats_.ops["(trap word)"];
        ++stats_.trap_words;
        emit_stop(in, "Trap", pc_lit(in), "0", "the toolchain's trap word");
        return;
    }
    ++stats_.ops[std::string(a64::op_name(i.op))];
    if (i.unpredictable) {
        emit_stop(in, "UnpredictableEncoding", pc_lit(in), "0", a64::to_string(i));
        return;
    }
    switch (i.op) {
        case Op::B: case Op::Bl: case Op::BCond: case Op::Cbz: case Op::Cbnz: case Op::Tbz: case Op::Tbnz: case Op::Br: case Op::Blr: case Op::Ret:
            emit_branch(in);
            return;
        case Op::Adr: case Op::Adrp:
            wr_gpr(i.rd, imm_lit(i.op == Op::Adrp ? (abs(in.off) & ~u64{0xFFF}) + static_cast<u64>(i.imm) : abs(in.off) + static_cast<u64>(i.imm), true));
            return;
        case Op::Add: case Op::Sub: case Op::Adc: case Op::Sbc:
            if (i.rd.is_gpr()) emit_arith(in);
            else emit_simd(in);
            return;
        case Op::And: case Op::Orr: case Op::Eor: case Op::Bic: case Op::Orn: case Op::Eon:
            if (i.rd.is_gpr()) emit_logic(in);
            else emit_simd(in);
            return;
        case Op::Movn: case Op::Movz: case Op::Movk: emit_move_wide(in); return;
        case Op::Sbfm: case Op::Bfm: case Op::Ubfm: emit_bitfield(in); return;
        case Op::Extr: case Op::Lslv: case Op::Lsrv: case Op::Asrv: case Op::Rorv: case Op::Madd: case Op::Msub: case Op::Smaddl: case Op::Smsubl:
        case Op::Umaddl: case Op::Umsubl: case Op::Smulh: case Op::Umulh: case Op::Udiv: case Op::Sdiv: case Op::Crc32: case Op::Crc32c:
            emit_dp_misc(in);
            return;
        case Op::Rbit: case Op::Rev16: case Op::Rev32: case Op::Clz: case Op::Cls:
            if (i.rd.is_gpr()) emit_dp_misc(in);
            else emit_simd(in);
            return;
        case Op::Rev:
            emit_dp_misc(in);
            return;
        case Op::Csel: case Op::Csinc: case Op::Csinv: case Op::Csneg: case Op::Ccmp: case Op::Ccmn: emit_cond_select(in); return;
        case Op::Ldr: case Op::Str: emit_ldst(in); return;
        case Op::Ldp: case Op::Stp: emit_pair(in); return;
        case Op::Prfm: ++stats_.noops["prfm"]; return;
        case Op::Ldxr: case Op::Stxr: case Op::Ldxp: case Op::Stxp: case Op::Ldar: case Op::Stlr: emit_exclusive(in); return;
        case Op::Ldadd: case Op::Ldclr: case Op::Ldeor: case Op::Ldset: case Op::Ldsmax: case Op::Ldsmin: case Op::Ldumax: case Op::Ldumin:
        case Op::Swp: case Op::Cas: case Op::Casp:
            emit_lse(in);
            return;
        case Op::Ld1: case Op::Ld2: case Op::Ld3: case Op::Ld4: case Op::St1: case Op::St2: case Op::St3: case Op::St4:
        case Op::Ld1r: case Op::Ld2r: case Op::Ld3r: case Op::Ld4r:
            emit_ldst_simd_struct(in);
            return;
        case Op::Svc: case Op::Hvc: case Op::Smc: case Op::Brk: case Op::Hlt: case Op::Dcps1: case Op::Dcps2: case Op::Dcps3: case Op::Udf:
        case Op::Eret: case Op::Drps: case Op::Hint: case Op::Clrex: case Op::Dsb: case Op::Dmb: case Op::Isb: case Op::MsrImm: case Op::Sys:
        case Op::Sysl: case Op::Mrs: case Op::Msr:
            emit_system(in);
            return;
        default: break;
    }
    // Floating point and Advanced SIMD.
    if (i.feature == a64::Feature::Fp || i.feature == a64::Feature::AdvSimd || i.feature == a64::Feature::Aes || i.feature == a64::Feature::Sha1 ||
        i.feature == a64::Feature::Sha256 || i.feature == a64::Feature::Pmull64) {
        switch (i.op) {
            case Op::Aese: case Op::Aesd: case Op::Aesmc: case Op::Aesimc: case Op::Sha1c: case Op::Sha1p: case Op::Sha1m: case Op::Sha1h:
            case Op::Sha1su0: case Op::Sha1su1: case Op::Sha256h: case Op::Sha256h2: case Op::Sha256su0: case Op::Sha256su1:
                emit_crypto(in);
                return;
            default: break;
        }
        emit_fp(in);
        return;
    }
    emit_unsupported(in, "unhandled group");
}

// ---------------------------------------------------------------------------------------------------------
// Integer data processing
// ---------------------------------------------------------------------------------------------------------

void FunctionEmitter::emit_arith(const Inst& in) {
    const Insn& i = in.insn;
    const bool wide = i.size == 64;
    const std::string ty = wide ? "u64" : "u32";
    if (i.op == Op::Adc || i.op == Op::Sbc) {
        const bool sbc = i.op == Op::Sbc;
        use_flags(kC);
        std::string a = rd_gpr(i.rn), b = rd_gpr(i.rm);
        if (sbc) b = "~" + b;
        const u8 need = i.setflags ? in.need : 0;
        if (!i.setflags) {
            wr_gpr(i.rd, std::format("{} + {} + ({}){}", a, b, ty, "cf"));
            return;
        }
        ++stats_.flag_defs_total;
        if (need == 0) {
            if (!(i.rd.num == 31)) wr_gpr(i.rd, std::format("{} + {} + ({})cf", a, b, ty));
            return;
        }
        ++stats_.flag_defs_emitted;
        line(std::format("{{ {} a = {}, b = {}, r; {} co; r = __builtin_{}(a, b, ({})cf, &co);",
                         ty, a, b, wide ? "unsigned long long" : "unsigned int", wide ? "addcll" : "addc", ty));
        std::string t = flags_logic(wide, static_cast<u8>(need & (kN | kZ)), "r");
        if (need & kC) t += "cf = co != 0; ";
        if (need & kV) t += std::format("vf = ({})((a ^ r) & (b ^ r)) < 0; ", wide ? "s64" : "s32");
        line("  " + t);
        wr_gpr(i.rd, "r");
        line("}");
        return;
    }
    const bool sub = i.op == Op::Sub;
    const std::string a = rd_gpr(i.rn);
    std::string b;
    switch (i.form) {
        case Form::Imm: b = imm_lit(static_cast<u64>(i.imm), wide); break;
        case Form::Shifted: b = shifted_operand(i.rm, i.shift, i.shift_amount, wide); break;
        default: b = extended_operand(i.rm, i.extend, i.extend_amount, wide); break;
    }
    const char* op = sub ? "-" : "+";
    const u8 need = i.setflags ? in.need : 0;
    if (i.setflags) ++stats_.flag_defs_total;
    if (need == 0) {
        if (i.setflags && i.rd.num == 31) return;  // CMP / CMN whose flags nobody reads
        if (i.form == Form::Imm && i.imm == 0) wr_gpr(i.rd, a);
        else wr_gpr(i.rd, std::format("{} {} {}", a, op, b));
        return;
    }
    ++stats_.flag_defs_emitted;
    line(std::format("{{ {} a = {}, b = {}, r = a {} b;", ty, a, b, op));
    line("  " + flags_add_sub(sub, wide, need, "a", "b", "r"));
    wr_gpr(i.rd, "r");
    line("}");
}

void FunctionEmitter::emit_logic(const Inst& in) {
    const Insn& i = in.insn;
    const bool wide = i.size == 64;
    const std::string ty = wide ? "u64" : "u32";
    const std::string a = rd_gpr(i.rn);
    std::string b = i.form == Form::Imm ? imm_lit(i.bits, wide) : shifted_operand(i.rm, i.shift, i.shift_amount, wide);
    std::string expr;
    switch (i.op) {
        case Op::And: expr = std::format("{} & {}", a, b); break;
        case Op::Orr: expr = i.rn.num == 31 && i.rn.kind != RegKind::Xsp && i.rn.kind != RegKind::Wsp ? b : std::format("{} | {}", a, b); break;
        case Op::Eor: expr = std::format("{} ^ {}", a, b); break;
        case Op::Bic: expr = std::format("{} & ~{}", a, b); break;
        case Op::Orn: expr = std::format("{} | ~{}", a, b); break;
        default: expr = std::format("{} ^ ~{}", a, b); break;  // Eon
    }
    const u8 need = i.setflags ? in.need : 0;
    if (i.setflags) ++stats_.flag_defs_total;
    if (!i.setflags || need == 0) {
        if (i.setflags && i.rd.num == 31) return;  // TST whose flags nobody reads
        wr_gpr(i.rd, expr);
        return;
    }
    ++stats_.flag_defs_emitted;
    line(std::format("{{ {} r = {};", ty, expr));
    line("  " + flags_logic(wide, need, "r"));
    wr_gpr(i.rd, "r");
    line("}");
}

void FunctionEmitter::emit_move_wide(const Inst& in) {
    const Insn& i = in.insn;
    const bool wide = i.size == 64;
    const u64 imm = static_cast<u64>(i.imm) & 0xFFFF;
    const u64 shifted = imm << i.shift_amount;
    const u64 mask = wide ? ~u64{0} : 0xFFFFFFFFull;
    if (i.op == Op::Movz) {
        wr_gpr(i.rd, imm_lit(shifted, wide));
    } else if (i.op == Op::Movn) {
        wr_gpr(i.rd, imm_lit(~shifted & mask, wide));
    } else {  // MOVK keeps the other bits
        const std::string d = rd_gpr(i.rd);
        const u64 keep = ~(u64{0xFFFF} << i.shift_amount) & mask;
        wr_gpr(i.rd, std::format("({} & {}) | {}", d, imm_lit(keep, wide), imm_lit(shifted, wide)));
    }
}

void FunctionEmitter::emit_bitfield(const Inst& in) {
    const Insn& i = in.insn;
    const bool wide = i.size == 64;
    const u32 datasize = wide ? 64 : 32;
    const u32 immr = static_cast<u32>(i.imm), imms = i.imm2;
    const u64 mask = wide ? ~u64{0} : 0xFFFFFFFFull;
    const u64 wmask = i.bits & mask, tmask = i.bits2 & mask;
    const std::string ty = wide ? "u64" : "u32";
    const std::string src = rd_gpr(i.rn);
    auto rot = [&](const std::string& v) { return immr == 0 ? v : (wide ? std::format("ror64({}, {})", v, immr) : std::format("ror32({}, {})", v, immr)); };
    if (i.op == Op::Ubfm) {
        if (imms == datasize - 1) wr_gpr(i.rd, immr == 0 ? src : std::format("{} >> {}", src, immr));                   // LSR
        else if (imms + 1 == immr) wr_gpr(i.rd, std::format("{} << {}", src, datasize - immr));                         // LSL
        else wr_gpr(i.rd, std::format("{} & {}", rot(src), imm_lit(wmask & tmask, wide)));
    } else if (i.op == Op::Sbfm) {
        if (imms == datasize - 1) {
            wr_gpr(i.rd, immr == 0 ? src : std::format("({})((s{}){} >> {})", ty, datasize, src, immr));                // ASR
        } else if (immr == 0 && (imms == 7 || imms == 15 || imms == 31)) {                                              // SXTB, SXTH, SXTW
            wr_gpr(i.rd, wide ? std::format("(u64)(s64)(s{}){}", imms + 1, src) : std::format("(u32)(s32)(s{}){}", imms + 1, src));
        } else {
            line(std::format("{{ {} s = {}; {} bot = {} & {}; {} top = ((s >> {}) & 1) ? ({})~0ull : 0;", ty, src, ty, rot("s"), imm_lit(wmask, wide), ty, imms, ty));
            wr_gpr(i.rd, std::format("(top & {}) | (bot & {})", imm_lit(~tmask & mask, wide), imm_lit(tmask, wide)));
            line("}");
        }
    } else {  // BFM: inserts into the destination
        const std::string d = rd_gpr(i.rd);
        line(std::format("{{ {} s = {}, d = {}; {} bot = (d & {}) | ({} & {});", ty, src, d, ty, imm_lit(~wmask & mask, wide), rot("s"), imm_lit(wmask, wide)));
        wr_gpr(i.rd, std::format("(d & {}) | (bot & {})", imm_lit(~tmask & mask, wide), imm_lit(tmask, wide)));
        line("}");
    }
}

void FunctionEmitter::emit_dp_misc(const Inst& in) {
    const Insn& i = in.insn;
    const bool wide = i.size == 64;
    switch (i.op) {
        case Op::Extr: {
            const std::string hi = rd_gpr(i.rn), lo = rd_gpr(i.rm);
            wr_gpr(i.rd, std::format("{}({}, {}, {})", wide ? "extr64" : "extr32", hi, lo, i.imm));
            return;
        }
        case Op::Lslv: case Op::Lsrv: case Op::Asrv: case Op::Rorv: {
            const std::string a = rd_gpr(i.rn), b = rd_gpr(i.rm), m = wide ? "63" : "31";
            const std::string amount = std::format("({} & {})", b, m);
            if (i.op == Op::Lslv) wr_gpr(i.rd, std::format("{} << {}", a, amount));
            else if (i.op == Op::Lsrv) wr_gpr(i.rd, std::format("{} >> {}", a, amount));
            else if (i.op == Op::Asrv) wr_gpr(i.rd, wide ? std::format("(u64)((s64){} >> {})", a, amount) : std::format("(u32)((s32){} >> {})", a, amount));
            else wr_gpr(i.rd, std::format("{}({}, {})", wide ? "ror64" : "ror32", a, amount));
            return;
        }
        case Op::Madd: case Op::Msub: {
            const std::string a = rd_gpr(i.rn), b = rd_gpr(i.rm), acc = rd_gpr(i.ra);
            const bool zero_acc = i.ra.num == 31 && (i.ra.kind == RegKind::X || i.ra.kind == RegKind::W);
            if (i.op == Op::Madd) wr_gpr(i.rd, zero_acc ? std::format("{} * {}", a, b) : std::format("{} + {} * {}", acc, a, b));
            else wr_gpr(i.rd, std::format("{} - {} * {}", acc, a, b));
            return;
        }
        case Op::Smaddl: case Op::Smsubl: case Op::Umaddl: case Op::Umsubl: {
            const bool is_signed = i.op == Op::Smaddl || i.op == Op::Smsubl, sub = i.op == Op::Smsubl || i.op == Op::Umsubl;
            const std::string a = rd_gpr64(i.rn), b = rd_gpr64(i.rm), acc = rd_gpr64(i.ra);
            const std::string prod = is_signed ? std::format("(u64)((s64)(s32){} * (s64)(s32){})", a, b) : std::format("(u64)(u32){} * (u64)(u32){}", a, b);
            wr_gpr(i.rd, std::format("{} {} {}", acc, sub ? "-" : "+", prod));
            return;
        }
        case Op::Smulh: case Op::Umulh:
            wr_gpr(i.rd, std::format("{}({}, {})", i.op == Op::Smulh ? "smulh" : "umulh", rd_gpr64(i.rn), rd_gpr64(i.rm)));
            return;
        case Op::Udiv: case Op::Sdiv:
            wr_gpr(i.rd, std::format("{}{}({}, {})", i.op == Op::Udiv ? "udiv" : "sdiv", wide ? "64" : "32", rd_gpr(i.rn), rd_gpr(i.rm)));
            return;
        case Op::Rbit: wr_gpr(i.rd, std::format("rbit{}({})", wide ? "64" : "32", rd_gpr(i.rn))); return;
        case Op::Rev16: wr_gpr(i.rd, std::format("rev16_{}({})", wide ? "64" : "32", rd_gpr(i.rn))); return;
        case Op::Rev32: wr_gpr(i.rd, std::format("rev32_64({})", rd_gpr(i.rn))); return;
        case Op::Rev: wr_gpr(i.rd, std::format("rev{}({})", wide ? "64" : "32", rd_gpr(i.rn))); return;
        case Op::Clz: wr_gpr(i.rd, std::format("clz{}({})", wide ? "64" : "32", rd_gpr(i.rn))); return;
        case Op::Cls: wr_gpr(i.rd, std::format("cls{}({})", wide ? "64" : "32", rd_gpr(i.rn))); return;
        case Op::Crc32: case Op::Crc32c: {
            const std::string acc = rd_gpr(i.rn), data = rd_gpr64(i.rm);
            wr_gpr(i.rd, std::format("{}({}, {}, {})", i.op == Op::Crc32 ? "guest_crc32" : "crc32c", acc, data, i.access));
            return;
        }
        default: emit_unsupported(in, "dp"); return;
    }
}

void FunctionEmitter::emit_cond_select(const Inst& in) {
    const Insn& i = in.insn;
    const bool wide = i.size == 64;
    const std::string ty = wide ? "u64" : "u32";
    use_flags(i.cond == Cond::Al || i.cond == Cond::Nv ? 0 : static_cast<u32>(in.flag_use));
    const std::string cond = cond_expr(i.cond);
    if (i.op == Op::Ccmp || i.op == Op::Ccmn) {
        const bool sub = i.op == Op::Ccmp;
        ++stats_.flag_defs_total;
        const u8 need = in.need;
        if (need == 0) return;
        ++stats_.flag_defs_emitted;
        const std::string a = rd_gpr(i.rn);
        const std::string b = i.form == Form::Imm ? imm_lit(static_cast<u64>(i.imm), wide) : rd_gpr(i.rm);
        line(std::format("if ({}) {{ {} a = {}, b = {}, r = a {} b;", cond, ty, a, b, sub ? "-" : "+"));
        line("  " + flags_add_sub(sub, wide, need, "a", "b", "r"));
        line(std::format("}} else {{ {}}}", flags_const(need, i.imm2)));
        return;
    }
    const std::string n = rd_gpr(i.rn), m = rd_gpr(i.rm);
    std::string other;
    switch (i.op) {
        case Op::Csel: other = m; break;
        case Op::Csinc: other = std::format("{} + 1", m); break;
        case Op::Csinv: other = std::format("~{}", m); break;
        default: other = std::format("{} - {}", wide ? "0ull" : "0u", m); break;  // Csneg
    }
    wr_gpr(i.rd, std::format("{} ? {} : {}", cond, n, other));
}

// ---------------------------------------------------------------------------------------------------------
// Loads and stores
// ---------------------------------------------------------------------------------------------------------

namespace {

u32 simd_reg_bytes(const Reg& r) {
    switch (r.kind) {
        case RegKind::B: return 1;
        case RegKind::H: return 2;
        case RegKind::S: return 4;
        case RegKind::D: return 8;
        default: return 16;
    }
}

}  // namespace

void FunctionEmitter::emit_ldst(const Inst& in) {
    const Insn& i = in.insn;
    const bool load = i.op == Op::Ldr;
    const bool gpr = i.rt.is_gpr();
    const u32 bytes = gpr ? i.access : simd_reg_bytes(i.rt);
    const u32 bits = bytes * 8;
    if (load && i.addr == AddrMode::Literal) {
        const u64 target = in.off + static_cast<u64>(i.imm);
        const auto& lm = *program_.analysis.modules[module_].module;
        if (target <= lm.text_size() && bytes <= lm.text_size() - target) {  // the text is read-only: fold the literal
            const u8* p = lm.nso.image.data() + target;
            if (gpr) {
                u64 v = 0;
                std::memcpy(&v, p, bytes);
                if (i.sign_extend) v = static_cast<u64>(static_cast<s64>(static_cast<s32>(v)));
                wr_gpr(i.rt, imm_lit(v, i.rt.wide()));
            } else if (bytes == 16) {
                u64 lo, hi;
                std::memcpy(&lo, p, 8);
                std::memcpy(&hi, p + 8, 8);
                line(std::format("{} = V128{{0x{:x}ull, 0x{:x}ull}};", vreg(i.rt.num, false, true), lo, hi));
            } else {
                u64 v = 0;
                std::memcpy(&v, p, bytes);
                wr_fp(i.rt, std::format("0x{:x}ull", v));
            }
        } else {
            const std::string ea = std::format("0x{:x}ull", abs(target));
            if (gpr) wr_effect(i.rt, i.sign_extend ? std::format("(u64)(s64)ld<s32>({})", ea) : std::format("ld<u{}>({})", bits, ea));
            else wr_fp(i.rt, bytes == 16 ? std::format("ld<V128>({})", ea) : std::format("ld<u{}>({})", bits, ea));
        }
        return;
    }
    std::string post;
    const std::string ea = addr_of(in, post);
    if (load) {
        if (gpr) {
            if (i.sign_extend) wr_effect(i.rt, i.rt.wide() ? std::format("(u64)(s64)ld<s{}>({})", bits, ea) : std::format("(u32)(s32)ld<s{}>({})", bits, ea));
            else wr_effect(i.rt, std::format("ld<u{}>({})", bits, ea));
        } else {
            wr_fp(i.rt, bytes == 16 ? std::format("ld<V128>({})", ea) : std::format("ld<u{}>({})", bits, ea));
        }
    } else {
        if (gpr) line(std::format("st<u{}>({}, (u{}){});", bits, ea, bits, rd_gpr64(i.rt)));
        else if (bytes == 16) line(std::format("st<V128>({}, {});", ea, vreg(i.rt.num, true, false)));
        else line(std::format("st<u{}>({}, (u{}){}[0]);", bits, ea, bits, vreg(i.rt.num, true, false)));
    }
    if (!post.empty()) line(post);
}

void FunctionEmitter::emit_pair(const Inst& in) {
    const Insn& i = in.insn;
    const bool load = i.op == Op::Ldp;
    const bool gpr = i.rt.is_gpr();
    const u32 bytes = gpr ? (i.sign_extend ? 4 : (i.rt.wide() ? 8 : 4)) : simd_reg_bytes(i.rt);
    const u32 bits = bytes * 8;
    std::string post;
    const std::string ea = addr_of(in, post);
    if (!load) {
        const std::string type = bytes == 16 ? "V128" : std::format("u{}", bits);
        auto value = [&](const Reg& r) {
            if (gpr) return rd_gpr64(r);
            return vreg(r.num, true, false) + (bytes == 16 ? "" : "[0]");
        };
        line(std::format("stp<{}>({}, {}, {});", type, ea, value(i.rt), value(i.rt2)));
        if (!post.empty()) line(post);
        return;
    }
    line(std::format("{{ u64 a = {};", ea));
    auto one = [&](const Reg& r, u32 index) {
        const std::string at = index == 0 ? "a" : std::format("a + {}", bytes);
        if (gpr) {
            if (i.sign_extend) wr_effect(r, std::format("(u64)(s64)ld<s32>({})", at));
            else wr_effect(r, std::format("ld<u{}>({})", bits, at));
        } else {
            wr_fp(r, bytes == 16 ? std::format("ld<V128>({})", at) : std::format("ld<u{}>({})", bits, at));
        }
    };
    one(i.rt, 0);
    one(i.rt2, 1);
    if (!post.empty()) line(post);
    line("}");
}

// ---- atomics ------------------------------------------------------------------------------------------------

namespace {

const char* order_load(bool acquire) { return acquire ? "__ATOMIC_ACQUIRE" : "__ATOMIC_RELAXED"; }
const char* order_store(bool release) { return release ? "__ATOMIC_RELEASE" : "__ATOMIC_RELAXED"; }
const char* order_rmw(bool acquire, bool release) {
    return acquire && release ? "__ATOMIC_ACQ_REL" : acquire ? "__ATOMIC_ACQUIRE" : release ? "__ATOMIC_RELEASE" : "__ATOMIC_RELAXED";
}

}  // namespace

// A counter update that retries unconditionally on exclusive-store failure
// can use the same atomic fetch-add as LDADD. No reservation or failed
// attempt is observable outside this block. Still emit the arithmetic on
// the old value for its register result and flags, and a successful status.
bool FunctionEmitter::emit_exclusive_add() {
    if (test_mode_ || cur_index_ + 3 >= insts_.size()) return false;
    const Inst* p = &insts_[cur_index_];
    const Insn& load = p[0].insn;
    const Insn& add = p[1].insn;
    const Insn& store = p[2].insn;
    const Insn& retry = p[3].insn;
    if ((add.op != Op::Add && add.op != Op::Sub) || add.form != Form::Imm ||
        store.op != Op::Stxr || retry.op != Op::Cbnz || retry.imm != -12 || retry.rt != store.rs ||
        store.rs.is_zero() || load.access != store.access || load.rn != store.rn || load.rt.is_zero() ||
        load.rt.num != add.rn.num || load.rt.wide() != add.rn.wide() || add.rd.num != store.rt.num || store.rt.is_zero() ||
        load.rt.num == load.rn.num || add.rd.num == load.rn.num ||
        store.rs.num == load.rn.num || store.rs.num == store.rt.num) return false;
    // No branch or mod can enter or inspect the middle of the sequence.
    for (size_t n = 0; n < 4; ++n) {
        const Inst& step = p[n];
        if (step.off != p->off + 4 * n || step.patch >= 0 || step.trap_word || inline_hooks_.contains(step.off) ||
            (n && is_block_start(step.off))) return false;
    }
    const u32 bits = load.access * 8;
    const u64 delta = static_cast<u64>(add.op == Op::Sub ? -add.imm : add.imm);
    wr_gpr(load.rt, std::format("atomic_rmw<u{}, Rmw::Add>({}, (u{}){}, {})", bits, rd_gpr64(load.rn), bits,
                                imm_lit(delta, load.rt.wide()), order_rmw(load.acquire, store.release)));
    folded_store_ = &p[2];
    return true;
}

void FunctionEmitter::emit_exclusive(const Inst& in) {
    const Insn& i = in.insn;
    if (i.op == Op::Ldxr && emit_exclusive_add()) return;
    if (&in == folded_store_) {
        line("clrex(c);");
        wr_gpr(i.rs, "0u");
        return;
    }
    const std::string ea = std::format("{}", rd_gpr64(i.rn));
    const u32 bits = (i.op == Op::Ldxp || i.op == Op::Stxp) ? (i.rt.wide() ? 64 : 32) : i.access * 8;
    switch (i.op) {
        case Op::Ldar:
            wr_effect(i.rt, std::format("ld_ordered<u{}, {}>({})", bits, order_load(!i.rt.is_zero()), ea));
            break;
        case Op::Stlr:
            line(std::format("st_rel<u{}>({}, (u{}){});", bits, ea, bits, rd_gpr64(i.rt)));
            break;
        case Op::Ldxr:
            wr_effect(i.rt, std::format("ldxr<u{}>(c, {}, {})", bits, ea, order_load(i.acquire && !i.rt.is_zero())));
            break;
        case Op::Stxr:
            wr_effect(i.rs, std::format("stxr<u{}>(c, {}, (u{}){}, {})", bits, ea, bits, rd_gpr64(i.rt), order_store(i.release)));
            break;
        case Op::Ldxp:
            line(std::format("{{ u64 lo, hi; ldxp<u{}>(c, {}, {}, lo, hi);", bits, ea, order_load(i.acquire)));
            wr_gpr(i.rt, "lo");
            wr_gpr(i.rt2, "hi");
            line("}");
            break;
        default:  // Stxp
            wr_effect(i.rs, std::format("stxp<u{}>(c, {}, {}, {}, {})", bits, ea, rd_gpr64(i.rt), rd_gpr64(i.rt2), order_store(i.release)));
            break;
    }
}

void FunctionEmitter::emit_lse(const Inst& in) {
    const Insn& i = in.insn;
    const std::string ea = rd_gpr64(i.rn);
    const bool compare_swap = i.op == Op::Cas || i.op == Op::Casp;
    const Reg& result = compare_swap ? i.rs : i.rt;
    const std::string order = order_rmw(i.acquire && !result.is_zero(), i.release);
    if (i.op == Op::Casp) {
        const u32 bits = i.rt.wide() ? 64 : 32;
        Reg rs2 = i.rs;
        rs2.num = static_cast<u8>(i.rs.num + 1);
        line(std::format("{{ u64 olo, ohi; atomic_casp<u{}>({}, {}, {}, {}, {}, {}, olo, ohi);", bits, ea, rd_gpr64(i.rs), rd_gpr64(rs2), rd_gpr64(i.rt), rd_gpr64(i.rt2), order));
        wr_gpr(i.rs, "olo");
        wr_gpr(rs2, "ohi");
        line("}");
        return;
    }
    const u32 bits = i.access * 8;
    if (i.op == Op::Cas) {
        wr_effect(i.rs, std::format("atomic_cas<u{}>({}, (u{}){}, (u{}){}, {})", bits, ea, bits, rd_gpr64(i.rs), bits, rd_gpr64(i.rt), order));
        return;
    }
    const char* rmw;
    switch (i.op) {
        case Op::Ldadd: rmw = "Add"; break;
        case Op::Ldclr: rmw = "Clr"; break;
        case Op::Ldeor: rmw = "Eor"; break;
        case Op::Ldset: rmw = "Set"; break;
        case Op::Ldsmax: rmw = "Smax"; break;
        case Op::Ldsmin: rmw = "Smin"; break;
        case Op::Ldumax: rmw = "Umax"; break;
        case Op::Ldumin: rmw = "Umin"; break;
        default: rmw = "Swp"; break;
    }
    const std::string expr = std::format("atomic_rmw<u{}, Rmw::{}>({}, (u{}){}, {})", bits, rmw, ea, bits, rd_gpr64(i.rs), order);
    wr_effect(i.rt, expr);
}

// ---- Advanced SIMD structure loads and stores ---------------------------------------------------------------------

void FunctionEmitter::emit_ldst_simd_struct(const Inst& in) {
    const Insn& i = in.insn;
    const u32 regs = i.nregs;
    const u32 bytes = i.access;
    const std::string ty = std::format("u{}", bytes * 8);
    const bool is_load = i.op == Op::Ld1 || i.op == Op::Ld2 || i.op == Op::Ld3 || i.op == Op::Ld4 || i.op == Op::Ld1r || i.op == Op::Ld2r || i.op == Op::Ld3r || i.op == Op::Ld4r;
    std::string post;
    const std::string ea = addr_of(in, post);
    auto reg = [&](u32 k, bool read, bool write) { return vreg((i.rt.num + k) & 31, read, write); };
    line(std::format("{{ u64 a = {};", ea));
    const bool replicate = i.op == Op::Ld1r || i.op == Op::Ld2r || i.op == Op::Ld3r || i.op == Op::Ld4r;
    const bool single = i.rt.idx >= 0;
    const bool q = a64::arr_bits(i.rt.arr) == 128;
    if (replicate) {
        for (u32 k = 0; k < regs; ++k) {
            const std::string v = reg(k, false, true);
            const std::string e = std::format("vdup_gpr<{}>(ld<{}>(a + {}))", ty, ty, k * bytes);
            line(std::format("{} = {};", v, q ? e : "m64(" + e + ")"));
        }
    } else if (single) {
        for (u32 k = 0; k < regs; ++k) {
            if (is_load) {
                const std::string v = reg(k, true, true);
                line(std::format("{} = vins<{}>({}, {}, ld<{}>(a + {}));", v, ty, v, i.rt.idx, ty, k * bytes));
            } else {
                line(std::format("st<{}>(a + {}, lane<{}>({}, {}));", ty, k * bytes, ty, reg(k, true, false), i.rt.idx));
            }
        }
    } else if (i.op == Op::Ld1 || i.op == Op::St1) {
        for (u32 k = 0; k < regs; ++k) {
            if (is_load) line(std::format("{} = {};", reg(k, false, true), q ? std::format("ld<V128>(a + {})", 16 * k) : std::format("mk64(ld<u64>(a + {}))", 8 * k)));
            else line(q ? std::format("st<V128>(a + {}, {});", 16 * k, reg(k, true, false)) : std::format("st<u64>(a + {}, (u64){}[0]);", 8 * k, reg(k, true, false)));
        }
    } else {
        std::string list;
        for (u32 k = 0; k < regs; ++k) list += ", " + reg(k, !is_load, is_load);
        line(std::format("{}n<{}, {}, {}>(a{});", is_load ? "ld" : "st", ty, q ? "true" : "false", regs, list));
    }
    if (!post.empty()) line(post);
    line("}");
}

// ---------------------------------------------------------------------------------------------------------
// System instructions
// ---------------------------------------------------------------------------------------------------------

namespace {

constexpr u16 kTpidrEl0 = sysreg(3, 3, 13, 0, 2), kTpidrroEl0 = sysreg(3, 3, 13, 0, 3), kCntpctEl0 = sysreg(3, 3, 14, 0, 1),
              kCntfrqEl0 = sysreg(3, 3, 14, 0, 0), kFpcr = sysreg(3, 3, 4, 4, 0), kFpsr = sysreg(3, 3, 4, 4, 1), kNzcv = sysreg(3, 3, 4, 2, 0),
              kCtrEl0 = sysreg(3, 3, 0, 0, 1);

// CTR_EL0 of the Cortex-A57 (and so of the Switch): 64-byte cache lines, VIPT instruction caches. Guest code reads it to
// size its cache maintenance loops (DC CVAU, IC IVAU), which are no-ops here.
constexpr u64 kCtrEl0Value = 0x8444C004;

std::string sysreg_name(u32 enc) {
    return std::format("s{}_{}_c{}_c{}_{}", 2 + ((enc >> 14) & 1), (enc >> 11) & 7, (enc >> 7) & 15, (enc >> 3) & 15, enc & 7);
}

}  // namespace

void FunctionEmitter::emit_system(const Inst& in) {
    const Insn& i = in.insn;
    switch (i.op) {
        case Op::Svc:
            line(std::format("G_SAVE; guest_svc(c, {}, {}); G_LOAD;", i.imm, pc_lit(in)));
            stats_.add_stop("Svc", std::format("{} 0x{:08x}", program_.module_name(module_), in.off));
            return;
        case Op::Brk: case Op::Hlt: case Op::Udf: case Op::Dcps1: case Op::Dcps2: case Op::Dcps3:
            emit_stop(in, "Trap", pc_lit(in), std::format("{}", i.imm), std::string(a64::mnemonic(i)));
            return;
        case Op::Hvc: case Op::Smc: case Op::Eret: case Op::Drps: case Op::MsrImm:
            emit_stop(in, "UnsupportedInstruction", pc_lit(in), "0", a64::to_string(i));
            return;
        case Op::Hint: {
            const u32 h = static_cast<u32>(i.imm);
            if (h == 1 || h == 2 || h == 3) {  // YIELD, WFE, WFI: a spin-loop hint
                line("spin_hint();");
                ++stats_.noops[h == 1 ? "yield" : h == 2 ? "wfe" : "wfi"];
            } else {
                ++stats_.noops[h == 0 ? "nop" : h == 4 ? "sev" : h == 5 ? "sevl" : h == 20 ? "csdb" : "hint"];
            }
            return;
        }
        case Op::Clrex: line("clrex(c);"); return;
        case Op::Dmb: case Op::Dsb: {
            const u32 o = static_cast<u32>(i.imm);
            // LD variants (ishld, ld) order loads: an acquire fence. ST variants (ishst, st) order stores: a release fence
            // (x86 keeps stores in order, so this is a compiler barrier there). Everything else is a full fence.
            if (o == 9 || o == 13 || o == 5 || o == 1) line("fence_acquire();");
            else if (o == 10 || o == 14 || o == 6 || o == 2) line("fence_release();");
            else line("fence_full();");
            return;
        }
        case Op::Isb: line("cbar();"); ++stats_.noops["isb"]; return;
        case Op::Sys: {
            const u32 op1 = (i.sysreg >> 11) & 7, crn = (i.sysreg >> 7) & 15, crm = (i.sysreg >> 3) & 15, op2 = i.sysreg & 7;
            if (op1 == 3 && crn == 7 && op2 == 1 && (crm == 10 || crm == 11 || crm == 14)) {  // DC CVAC, CVAU, CIVAC
                if (i.rt.num != 31) rd_gpr(i.rt);
                ++stats_.noops["dc (cache maintenance by address)"];
                return;
            }
            if (op1 == 3 && crn == 7 && crm == 5 && op2 == 1) {  // IC IVAU
                if (i.rt.num != 31) rd_gpr(i.rt);
                ++stats_.noops["ic ivau"];
                return;
            }
            emit_stop(in, "UnknownSystemRegister", pc_lit(in), "0", "sys " + a64::to_string(i));
            return;
        }
        case Op::Sysl:
            emit_stop(in, "UnknownSystemRegister", pc_lit(in), "0", "sysl " + a64::to_string(i));
            return;
        case Op::Mrs: {
            std::string value;
            if (i.sysreg == kTpidrEl0) value = "c.tpidr_el0";
            else if (i.sysreg == kTpidrroEl0) value = "c.tpidrro_el0";
            else if (i.sysreg == kCntpctEl0) value = "guest_cntpct()";
            else if (i.sysreg == kCntfrqEl0) value = "guest_cntfrq()";
            else if (i.sysreg == kCtrEl0) value = std::format("0x{:x}ull", kCtrEl0Value);
            else if (i.sysreg == kFpcr) value = "c.fpcr";
            else if (i.sysreg == kFpsr) value = "guest_fpsr_read(c)";
            else if (i.sysreg == kNzcv) {
                use_flags(kAllFlags);
                value = "nzcv_pack(nf, zf, cf, vf)";
            } else {
                emit_stop(in, "UnknownSystemRegister", pc_lit(in), std::format("0x{:x}", i.sysreg), "mrs " + sysreg_name(i.sysreg));
                return;
            }
            if (i.rt.num == 31 && i.rt.kind == RegKind::X) return;
            wr_gpr(i.rt, value);
            return;
        }
        default: {  // Msr
            const std::string v = rd_gpr64(i.rt);
            if (i.sysreg == kTpidrEl0) line(std::format("c.tpidr_el0 = {};", v));
            else if (i.sysreg == kFpcr) {
                // Threads start with FPCR = 0 and nothing reachable changes it. Flush-to-zero and the directed rounding
                // modes are not exact here (the host judges tininess after rounding, and the compiler folds constant
                // operations to nearest), so a write that selects one stops instead of running on approximately.
                line(std::format("{{ u64 t = {}; if (t & (kFpcrFz | kFpcrRMode)) {{ G_SAVE; guest_stop(c, StopReason::UnsupportedFpMode, {}, t); }} guest_fpcr_write(c, t); }}", v, pc_lit(in)));
                stats_.add_stop("UnsupportedFpMode", std::format("{} 0x{:08x}", program_.module_name(module_), in.off));
            }
            else if (i.sysreg == kFpsr) line(std::format("guest_fpsr_write(c, {});", v));
            else if (i.sysreg == kNzcv) {
                const u8 need = in.need;
                line(std::format("{{ u64 t = {};", v));
                std::string t;
                if (need & kN) t += "nf = (t >> 31) & 1; ";
                if (need & kZ) t += "zf = (t >> 30) & 1; ";
                if (need & kC) t += "cf = (t >> 29) & 1; ";
                if (need & kV) t += "vf = (t >> 28) & 1; ";
                line("  " + t + "}");
            } else {
                emit_stop(in, "UnknownSystemRegister", pc_lit(in), std::format("0x{:x}", i.sysreg), "msr " + sysreg_name(i.sysreg));
            }
            return;
        }
    }
}

}  // namespace ttyd::emit
