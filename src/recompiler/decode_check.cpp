#include "recompiler/decode_check.h"

#include <charconv>
#include <map>
#include <print>
#include <unordered_map>

#include "recompiler/a64.h"
#include "recompiler/census.h"

namespace ttyd {

namespace {

// ---------------------------------------------------------------------------------------
// Canonical text. LLVM and the decoder both print operands in the same syntax, except for
// number formats (LLVM prints hexadecimal, decimals and "%.8f" floating point) and
// spacing. canon() maps both to one spelling so the strings can be compared directly.
// ---------------------------------------------------------------------------------------

bool is_hex_digit(char c) { return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F'); }
bool is_digit(char c) { return c >= '0' && c <= '9'; }

// `bare_hex`: LLVM prints the 64-bit MOVI immediate as 16 hexadecimal digits with no prefix.
std::string canon(std::string_view in, bool bare_hex) {
    std::string out;
    out.reserve(in.size() + 4);
    for (size_t k = 0; k < in.size();) {
        const char c = in[k];
        if (c == '#') {
            size_t j = k + 1;
            const bool negative = j < in.size() && in[j] == '-';
            if (negative) ++j;
            const size_t start = j;
            if (j + 1 < in.size() && in[j] == '0' && (in[j + 1] == 'x' || in[j + 1] == 'X')) {
                j += 2;
                const size_t digits = j;
                while (j < in.size() && is_hex_digit(in[j])) ++j;
                u64 value = 0;
                std::from_chars(in.data() + digits, in.data() + j, value, 16);
                out += negative ? std::format("#-{}", value) : std::format("#{}", value);
                k = j;
                continue;
            }
            while (j < in.size() && (is_digit(in[j]) || in[j] == '.' || in[j] == 'e' || in[j] == 'E' || (bare_hex && is_hex_digit(in[j])) ||
                                     ((in[j] == '+' || in[j] == '-') && j > start && (in[j - 1] == 'e' || in[j - 1] == 'E'))))
                ++j;
            const std::string_view literal = in.substr(start, j - start);
            if (literal.empty()) {
                out += c;
                ++k;
                continue;
            }
            if (bare_hex && literal.size() == 16 && literal.find_first_not_of("0123456789abcdefABCDEF") == std::string_view::npos) {
                u64 value = 0;
                std::from_chars(literal.data(), literal.data() + literal.size(), value, 16);
                out += std::format("#{}", value);
            } else if (literal.find_first_of(".eE") != std::string_view::npos) {
                double value = 0;
                std::from_chars(literal.data(), literal.data() + literal.size(), value);
                out += std::format("#{:.8f}", negative ? -value : value);
            } else {
                u64 value = 0;
                std::from_chars(literal.data(), literal.data() + literal.size(), value);
                out += negative ? std::format("#-{}", value) : std::format("#{}", value);
            }
            k = j;
            continue;
        }
        if (c == ' ' && (out.empty() || out.back() == '{' || (k + 1 < in.size() && in[k + 1] == '}'))) {
            ++k;
            continue;
        }
        out += (c >= 'A' && c <= 'Z') ? static_cast<char>(c + 32) : c;
        ++k;
    }
    return out;
}

std::vector<std::string> split_top(std::string_view text) {
    std::vector<std::string> tokens;
    int depth = 0;
    size_t start = 0;
    for (size_t k = 0; k <= text.size(); ++k) {
        if (k == text.size() || (text[k] == ',' && depth == 0)) {
            if (k > start || k < text.size()) tokens.emplace_back(text.substr(start, k - start));
            start = k + 1;
            while (start < text.size() && text[start] == ' ') ++start;
            k = start - 1;
            continue;
        }
        if (text[k] == '[' || text[k] == '{') ++depth;
        if (text[k] == ']' || text[k] == '}') --depth;
    }
    if (!tokens.empty() && tokens.back().empty()) tokens.pop_back();
    return tokens;
}

std::string join(const std::vector<std::string>& tokens) {
    std::string out;
    for (size_t k = 0; k < tokens.size(); ++k) {
        if (k) out += ", ";
        out += tokens[k];
    }
    return out;
}

std::string num(s64 value) { return std::format("#{}", value); }

// ---------------------------------------------------------------------------------------
// LLVM prints some instructions under their preferred alias (MOV, CMP, LSL, ...). Each rule
// below rebuilds the operands of the alias from the decoded base instruction and returns
// false when the decoded instruction cannot be that alias, which makes the word a mismatch.
// This is the one place where operands legitimately differ between LLVM's text and
// a64::operands(): the alias drops an operand that is implied (a zero register), replaces
// one by a derived value (shift amounts, bitfield positions, inverted conditions) or
// narrows a register (SXTB Xd, Wn).
// ---------------------------------------------------------------------------------------

using a64::Cond;
using a64::Form;
using a64::Insn;
using a64::Op;
using a64::Reg;
using a64::RegKind;

enum class Alias : u8 {
    None, Mov, Cmp, Cmn, Tst, Neg, Negs, Ngc, Ngcs, Mvn, Lsl, Lsr, Asr, Ror, Ubfx, Sbfx, Bfxil, Bfi, Bfc, Ubfiz, Sbfiz,
    Sxtb, Sxth, Sxtw, Uxtb, Uxth, Cset, Csetm, Cinc, Cinv, Cneg, Mul, Mneg, Smull, Smnegl, Umull, Umnegl,
    SysAlias, Sxtl, Uxtl, Sxtl2, Uxtl2, Ssbb, Pssbb, Stshh, Shuh,
};

Alias lookup_alias(std::string_view m) {
    static const std::unordered_map<std::string_view, Alias> table = {
        {"mov", Alias::Mov}, {"cmp", Alias::Cmp}, {"cmn", Alias::Cmn}, {"tst", Alias::Tst}, {"neg", Alias::Neg}, {"negs", Alias::Negs},
        {"ngc", Alias::Ngc}, {"ngcs", Alias::Ngcs}, {"mvn", Alias::Mvn}, {"lsl", Alias::Lsl}, {"lsr", Alias::Lsr}, {"asr", Alias::Asr},
        {"ror", Alias::Ror}, {"ubfx", Alias::Ubfx}, {"sbfx", Alias::Sbfx}, {"bfxil", Alias::Bfxil}, {"bfi", Alias::Bfi}, {"bfc", Alias::Bfc},
        {"ubfiz", Alias::Ubfiz}, {"sbfiz", Alias::Sbfiz}, {"sxtb", Alias::Sxtb}, {"sxth", Alias::Sxth}, {"sxtw", Alias::Sxtw},
        {"uxtb", Alias::Uxtb}, {"uxth", Alias::Uxth}, {"cset", Alias::Cset}, {"csetm", Alias::Csetm}, {"cinc", Alias::Cinc},
        {"cinv", Alias::Cinv}, {"cneg", Alias::Cneg}, {"mul", Alias::Mul}, {"mneg", Alias::Mneg}, {"smull", Alias::Smull},
        {"smnegl", Alias::Smnegl}, {"umull", Alias::Umull}, {"umnegl", Alias::Umnegl},
        {"sxtl", Alias::Sxtl}, {"uxtl", Alias::Uxtl}, {"sxtl2", Alias::Sxtl2}, {"uxtl2", Alias::Uxtl2},
        {"dc", Alias::SysAlias}, {"ic", Alias::SysAlias}, {"at", Alias::SysAlias}, {"tlbi", Alias::SysAlias}, {"apas", Alias::SysAlias},
        {"ssbb", Alias::Ssbb}, {"pssbb", Alias::Pssbb}, {"stshh", Alias::Stshh}, {"shuh", Alias::Shuh},
    };
    const auto it = table.find(m);
    return it == table.end() ? Alias::None : it->second;
}

// LLVM prints MOV immediates as signed numbers of the operand size.
s64 signed_value(u64 value, s64 datasize) {
    return datasize == 64 ? static_cast<s64>(value) : static_cast<s64>(static_cast<s32>(static_cast<u32>(value)));
}

Reg as_w(const Reg& r) { return Reg{r.num, RegKind::W, a64::Arr::None, -1}; }

Cond invert(Cond c) { return static_cast<Cond>(static_cast<u32>(c) ^ 1); }

// Rewrites `t` (the decoded base instruction's operand tokens) into the alias's operands.
bool alias_operands(const Insn& i, Alias alias, std::vector<std::string>& t) {
    const s64 ds = i.size;
    const s64 immr = i.imm, imms = i.imm2;
    auto erase = [&](size_t at) { t.erase(t.begin() + static_cast<std::ptrdiff_t>(at)); };
    switch (alias) {
    case Alias::Mov:
        if (i.rd.kind == RegKind::V || i.rn.kind == RegKind::V) {  // Advanced SIMD aliases of MOV
            if (i.op == Op::Orr && i.form == Form::Reg) return i.rn == i.rm ? (erase(2), true) : false;  // ORR Vd.T, Vn.T, Vn.T
            if (i.op == Op::Ins) return true;                                                           // INS (element, general)
            if (i.op == Op::Umov) return i.rn.arr == (i.rd.wide() ? a64::Arr::D : a64::Arr::S);         // UMOV Wd, Vn.S[i] and Xd, Vn.D[i]
            if (i.op == Op::Dup && i.form == Form::Element && i.rd.kind != RegKind::V) return true;  // DUP Bd, Vn.B[i] (scalar)
            return false;
        }
        if (i.op == Op::Orr && i.form == Form::Shifted)  // ORR Rd, ZR, Rm
            return i.rn.is_zero() && i.shift == a64::Shift::Lsl && i.shift_amount == 0 ? (erase(1), true) : false;
        if (i.op == Op::Orr && i.form == Form::Imm) {  // ORR Rd, ZR, #bitmask: LLVM prints the mask as a signed number
            if (!i.rn.is_zero()) return false;
            t = {a64::reg_name(i.rd), num(signed_value(i.bits, ds))};
            return true;
        }
        if (i.op == Op::Movz) {                                                                         // MOVZ with a non-zero immediate or no shift
            if (i.imm == 0 && i.shift_amount != 0) return false;
            t = {a64::reg_name(i.rd), num(signed_value(static_cast<u64>(i.imm) << i.shift_amount, ds))};
            return true;
        }
        if (i.op == Op::Movn) {  // MOVN: LLVM prints the inverted value as a signed number
            if (i.imm == 0 && i.shift_amount != 0) return false;
            t = {a64::reg_name(i.rd), num(signed_value(~(static_cast<u64>(i.imm) << i.shift_amount), ds))};
            return true;
        }
        if (i.op == Op::Add && i.form == Form::Imm && !i.setflags)  // ADD Rd|SP, Rn|SP, #0
            return i.imm == 0 && i.shift_amount == 0 && (i.rd.is_sp() || i.rn.is_sp()) ? (t.pop_back(), true) : false;
        return false;
    case Alias::Cmp: return i.op == Op::Sub && i.setflags && i.rd.is_zero() && i.form != Form::None ? (erase(0), true) : false;
    case Alias::Cmn: return i.op == Op::Add && i.setflags && i.rd.is_zero() && i.form != Form::None ? (erase(0), true) : false;
    case Alias::Tst: return i.op == Op::And && i.setflags && i.rd.is_zero() ? (erase(0), true) : false;
    case Alias::Neg: return i.op == Op::Sub && !i.setflags && i.form == Form::Shifted && i.rn.is_zero() ? (erase(1), true) : false;
    case Alias::Negs: return i.op == Op::Sub && i.setflags && i.form == Form::Shifted && i.rn.is_zero() ? (erase(1), true) : false;
    case Alias::Ngc: return i.op == Op::Sbc && !i.setflags && i.rn.is_zero() ? (erase(1), true) : false;
    case Alias::Ngcs: return i.op == Op::Sbc && i.setflags && i.rn.is_zero() ? (erase(1), true) : false;
    case Alias::Mvn:
        if (i.op == Op::Not) return true;  // NOT Vd.T, Vn.T
        return i.op == Op::Orn && i.form == Form::Shifted && i.rn.is_zero() ? (erase(1), true) : false;
    case Alias::Sxtl:
    case Alias::Uxtl:
    case Alias::Sxtl2:
    case Alias::Uxtl2:  // SSHLL, USHLL with a zero shift
        if (i.op != (alias == Alias::Sxtl || alias == Alias::Sxtl2 ? Op::Sshll : Op::Ushll) || i.imm != 0) return false;
        if (i.part2 != (alias == Alias::Sxtl2 || alias == Alias::Uxtl2)) return false;
        t.pop_back();
        return true;
    case Alias::Lsl:
        if (i.op == Op::Lslv) return true;
        if (i.op != Op::Ubfm || imms == ds - 1 || imms + 1 != immr) return false;
        t = {a64::reg_name(i.rd), a64::reg_name(i.rn), num(ds - immr)};
        return true;
    case Alias::Lsr:
        if (i.op == Op::Lsrv) return true;
        if (i.op != Op::Ubfm || imms != ds - 1) return false;
        t = {a64::reg_name(i.rd), a64::reg_name(i.rn), num(immr)};
        return true;
    case Alias::Asr:
        if (i.op == Op::Asrv) return true;
        if (i.op != Op::Sbfm || imms != ds - 1) return false;
        t = {a64::reg_name(i.rd), a64::reg_name(i.rn), num(immr)};
        return true;
    case Alias::Ror:
        if (i.op == Op::Rorv) return true;
        if (i.op != Op::Extr || i.rn != i.rm) return false;
        t = {a64::reg_name(i.rd), a64::reg_name(i.rn), num(i.imm)};
        return true;
    case Alias::Ubfx:
    case Alias::Sbfx:
    case Alias::Bfxil:
        if (i.op != (alias == Alias::Ubfx ? Op::Ubfm : alias == Alias::Sbfx ? Op::Sbfm : Op::Bfm) || imms < immr) return false;
        t = {a64::reg_name(i.rd), a64::reg_name(i.rn), num(immr), num(imms - immr + 1)};
        return true;
    case Alias::Ubfiz:
    case Alias::Sbfiz:
    case Alias::Bfi:
        if (i.op != (alias == Alias::Ubfiz ? Op::Ubfm : alias == Alias::Sbfiz ? Op::Sbfm : Op::Bfm) || imms >= immr) return false;
        t = {a64::reg_name(i.rd), a64::reg_name(i.rn), num((ds - immr) % ds), num(imms + 1)};
        return true;
    case Alias::Bfc:
        if (i.op != Op::Bfm || imms >= immr || !i.rn.is_zero()) return false;
        t = {a64::reg_name(i.rd), num((ds - immr) % ds), num(imms + 1)};
        return true;
    case Alias::Sxtb:
    case Alias::Sxth:
    case Alias::Sxtw:
        if (i.op != Op::Sbfm || immr != 0 || imms != (alias == Alias::Sxtb ? 7 : alias == Alias::Sxth ? 15 : 31)) return false;
        if (alias == Alias::Sxtw && ds != 64) return false;
        t = {a64::reg_name(i.rd), a64::reg_name(as_w(i.rn))};
        return true;
    case Alias::Uxtb:
    case Alias::Uxth:
        if (i.op != Op::Ubfm || ds != 32 || immr != 0 || imms != (alias == Alias::Uxtb ? 7 : 15)) return false;
        t = {a64::reg_name(i.rd), a64::reg_name(i.rn)};
        return true;
    case Alias::Cset:
    case Alias::Csetm:
        if (i.op != (alias == Alias::Cset ? Op::Csinc : Op::Csinv) || !i.rn.is_zero() || !i.rm.is_zero() || i.cond >= Cond::Al) return false;
        t = {a64::reg_name(i.rd), a64::cond_name(invert(i.cond))};
        return true;
    case Alias::Cinc:
    case Alias::Cinv:
    case Alias::Cneg:
        // CINC and CINV need Rn != ZR (otherwise CSET and CSETM apply); CNEG does not.
        if (i.op != (alias == Alias::Cinc ? Op::Csinc : alias == Alias::Cinv ? Op::Csinv : Op::Csneg) || i.rn != i.rm ||
            (alias != Alias::Cneg && i.rn.is_zero()) || i.cond >= Cond::Al)
            return false;
        t = {a64::reg_name(i.rd), a64::reg_name(i.rn), a64::cond_name(invert(i.cond))};
        return true;
    case Alias::Mul:
    case Alias::Mneg:
    case Alias::Smull:
    case Alias::Smnegl:
    case Alias::Umull:
    case Alias::Umnegl: {
        const Op base = alias == Alias::Mul ? Op::Madd : alias == Alias::Mneg ? Op::Msub : alias == Alias::Smull ? Op::Smaddl
                        : alias == Alias::Smnegl ? Op::Smsubl : alias == Alias::Umull ? Op::Umaddl : Op::Umsubl;
        if (i.op != base || !i.ra.is_zero()) return false;
        erase(3);
        return true;
    }
    case Alias::SysAlias: return i.op == Op::Sys;
    case Alias::Ssbb: return i.op == Op::Dsb && i.imm == 0 ? (t.clear(), true) : false;   // DSB #0
    case Alias::Pssbb: return i.op == Op::Dsb && i.imm == 4 ? (t.clear(), true) : false;  // DSB #4
    case Alias::Stshh:                                                                    // HINT #48, #49
        if (i.op != Op::Hint || (i.imm != 48 && i.imm != 49)) return false;
        t = {i.imm == 48 ? "keep" : "strm"};
        return true;
    case Alias::Shuh: return i.op == Op::Hint && i.imm == 50 ? (t.clear(), true) : false;  // HINT #50
    default: return false;
    }
}

// ---------------------------------------------------------------------------------------

struct LlvmText {
    std::string_view mnemonic, operands;
};

LlvmText split_llvm(std::string_view text) {
    // LLVM appends notes such as "// acquire semantics dropped since destination is zero".
    if (const size_t note = text.find("//"); note != std::string_view::npos) text = text.substr(0, note);
    while (!text.empty() && (text.back() == ' ' || text.back() == '\t')) text.remove_suffix(1);
    while (!text.empty() && (text.front() == '\t' || text.front() == ' ')) text.remove_prefix(1);
    const size_t gap = text.find_first_of("\t ");
    LlvmText out;
    out.mnemonic = text.substr(0, gap);
    if (gap != std::string_view::npos) {
        out.operands = text.substr(gap + 1);
        while (!out.operands.empty() && (out.operands.front() == '\t' || out.operands.front() == ' ')) out.operands.remove_prefix(1);
    }
    return out;
}

// Named system registers. LLVM-C offers no name table, so only these well-known registers,
// whose encodings are fixed by the Arm ARM, are checked by name; for every other name the
// packed field is checked against the instruction bits. Generic S<op0>_<op1>_C<n>_C<m>_<op2>
// spellings are compared directly.
struct KnownSysreg {
    std::string_view name;
    u32 op0, op1, crn, crm, op2;
};
constexpr KnownSysreg kKnownSysregs[] = {
    {"nzcv", 3, 3, 4, 2, 0},        {"daif", 3, 3, 4, 2, 1},        {"fpcr", 3, 3, 4, 4, 0},       {"fpsr", 3, 3, 4, 4, 1},
    {"tpidr_el0", 3, 3, 13, 0, 2},  {"tpidrro_el0", 3, 3, 13, 0, 3}, {"cntfrq_el0", 3, 3, 14, 0, 0}, {"cntpct_el0", 3, 3, 14, 0, 1},
    {"cntvct_el0", 3, 3, 14, 0, 2}, {"ctr_el0", 3, 3, 0, 0, 1},     {"dczid_el0", 3, 3, 0, 0, 7},  {"sp_el0", 3, 0, 4, 1, 0},
    {"midr_el1", 3, 0, 0, 0, 0},    {"mpidr_el1", 3, 0, 0, 0, 5},
};

bool is_generic_sysreg(std::string_view t) { return t.size() > 3 && t[0] == 's' && is_digit(t[1]) && t[2] == '_'; }

// MRS and MSR (register): the mnemonic matches; compare the register and the system register.
Verdict compare_sysreg(const Insn& insn, std::string_view llvm_ops) {
    const std::vector<std::string> theirs = split_top(llvm_ops);
    if (theirs.size() != 2) return Verdict::OperandMismatch;
    const size_t reg_at = insn.op == Op::Mrs ? 0 : 1, sys_at = 1 - reg_at;
    if (theirs[reg_at] != a64::reg_name(insn.rt)) return Verdict::OperandMismatch;
    const std::string& name = theirs[sys_at];
    if (is_generic_sysreg(name)) {
        const u32 enc = insn.sysreg;
        const std::string generic = std::format("s{}_{}_c{}_c{}_{}", 2 + ((enc >> 14) & 1), (enc >> 11) & 7, (enc >> 7) & 15, (enc >> 3) & 15, enc & 7);
        return name == generic ? Verdict::Matched : Verdict::OperandMismatch;
    }
    for (const KnownSysreg& k : kKnownSysregs)
        if (k.name == name) {
            const u32 enc = (k.op0 - 2) << 14 | k.op1 << 11 | k.crn << 7 | k.crm << 3 | k.op2;
            return enc == insn.sysreg ? Verdict::Matched : Verdict::OperandMismatch;
        }
    return insn.sysreg == ((insn.word >> 5) & 0x7fff) ? Verdict::Matched : Verdict::OperandMismatch;
}

// Mnemonic and operands agree, possibly through an alias. Returns the verdict.
Verdict compare_text(const Insn& insn, std::string_view llvm_text) {
    const LlvmText llvm = split_llvm(llvm_text);
    const std::string our_mnemonic = a64::mnemonic(insn);
    const bool bare_hex = llvm.mnemonic == "movi";
    const std::string llvm_ops = canon(llvm.operands, bare_hex);
    const std::string our_text = a64::operands(insn);
    if (llvm.mnemonic == our_mnemonic && (insn.op == Op::Mrs || insn.op == Op::Msr)) return compare_sysreg(insn, llvm_ops);
    if (llvm.mnemonic == our_mnemonic) return canon(our_text, bare_hex) == llvm_ops ? Verdict::Matched : Verdict::OperandMismatch;

    // ST<op>{L}{B,H} Rs, [Xn]: LD<op> without acquire semantics whose result register is ZR (LSE).
    const bool is_ld_op = insn.op >= Op::Ldadd && insn.op <= Op::Ldumin;
    if (is_ld_op && llvm.mnemonic.starts_with("st") && llvm.mnemonic.substr(2) == std::string_view(our_mnemonic).substr(2)) {
        if (!insn.rt.is_zero() || insn.acquire) return Verdict::MnemonicMismatch;
        std::vector<std::string> tokens = split_top(our_text);
        tokens.erase(tokens.begin() + 1);
        return join(tokens) == llvm_ops ? Verdict::Matched : Verdict::OperandMismatch;
    }

    const Alias alias = lookup_alias(llvm.mnemonic);
    if (alias == Alias::None) return Verdict::MnemonicMismatch;
    std::vector<std::string> tokens = split_top(our_text);
    for (auto& t : tokens) t = canon(t, bare_hex);
    if (!alias_operands(insn, alias, tokens)) return Verdict::MnemonicMismatch;
    if (alias == Alias::SysAlias) {
        if (insn.sysreg != ((insn.word >> 5) & 0x7fff)) return Verdict::OperandMismatch;
        // DC, IC, AT, TLBI name the (op1, CRn, CRm, op2) operation, which is not checked by name
        // (exemption, see above); LLVM shows Xt only when it is not XZR.
        const std::vector<std::string> theirs = split_top(llvm_ops);
        const bool has_reg = !theirs.empty() && ((theirs.back().size() > 1 && theirs.back()[0] == 'x' && is_digit(theirs.back()[1])) || theirs.back() == "xzr");
        if (has_reg) return theirs.back() == a64::reg_name(insn.rt) ? Verdict::Matched : Verdict::OperandMismatch;
        return insn.rt.num == 31 ? Verdict::Matched : Verdict::OperandMismatch;
    }
    return join(tokens) == llvm_ops ? Verdict::Matched : Verdict::OperandMismatch;
}

}  // namespace

// ---------------------------------------------------------------------------------------
// WordComparer
// ---------------------------------------------------------------------------------------

namespace {
// The Switch CPU decodes ARMv8.0-A. A second decoder with later extensions tells
// instructions the A57 lacks apart from data embedded in .text (same list as census.cpp).
constexpr const char* kLaterFeatures = "+v8.5a,+lse,+rcpc,+fullfp16,+dotprod,+crc,+aes,+sha2,+sha3,+sm4,+sve,+sve2";

bool is_later_isa(a64::Feature f) { return f == a64::Feature::Lse; }
}  // namespace

WordComparer::WordComparer() : a57_(), later_("generic", kLaterFeatures) {}

void WordComparer::compare(u32 word, u64 pc, Outcome& out) {
    const a64::Insn insn = a64::decode(word);
    const bool llvm_ok = a57_.disassemble(word, pc, out.llvm);
    if (!llvm_ok) {
        const bool later_ok = later_.disassemble(word, pc, out.llvm);
        if (!insn.valid()) {
            out.verdict = later_ok ? Verdict::LaterIsaUndecoded : Verdict::BothReject;
            out.ours.clear();
            return;
        }
        out.ours = a64::to_string(insn);
        if (!is_later_isa(insn.feature) || !later_ok) {
            out.verdict = Verdict::Extra;
            return;
        }
        out.verdict = compare_text(insn, out.llvm) == Verdict::Matched ? Verdict::LaterIsa : Verdict::LaterIsaMismatch;
        return;
    }
    if (!insn.valid()) {
        out.verdict = Verdict::Missing;
        out.ours.clear();
        return;
    }
    out.verdict = compare_text(insn, out.llvm);
    if (out.verdict != Verdict::Matched) out.ours = a64::to_string(insn);
    else out.ours.clear();
}

// ---------------------------------------------------------------------------------------
// The sweep and its report
// ---------------------------------------------------------------------------------------

namespace {

struct Example {
    u64 offset;
    u32 word;
    std::string llvm, ours;
};

struct Group {
    std::string kind, form;
    u64 count = 0;
    std::vector<Example> examples;
};

struct Stats {
    u64 words = 0, llvm_decoded = 0, ours_decoded = 0, both = 0, matched = 0, missing = 0, extra = 0;
    u64 mnemonic_mismatch = 0, operand_mismatch = 0, later_isa = 0, later_isa_mismatch = 0, later_isa_undecoded = 0;
    std::unordered_map<std::string, Group> groups;  // key: kind + '\t' + form
};

const char* kind_name(Verdict v) {
    switch (v) {
    case Verdict::Missing: return "missing";
    case Verdict::Extra: return "extra";
    case Verdict::MnemonicMismatch: return "mnemonic";
    case Verdict::OperandMismatch: return "operands";
    case Verdict::LaterIsaMismatch: return "later-isa";
    default: return "";
    }
}

Stats sweep(const NsoModule& m) {
    Stats s;
    WordComparer comparer;
    WordComparer::Outcome out;
    for (u64 at = 0; at + 4 <= m.text.size; at += 4) {
        const u32 word = load<u32>(m.image.data() + at);
        comparer.compare(word, at, out);
        ++s.words;
        switch (out.verdict) {
        case Verdict::BothReject: continue;
        case Verdict::LaterIsaUndecoded: ++s.later_isa_undecoded; continue;
        case Verdict::LaterIsa:
            ++s.later_isa;
            ++s.ours_decoded;
            continue;
        case Verdict::Matched:
            ++s.llvm_decoded;
            ++s.ours_decoded;
            ++s.both;
            ++s.matched;
            continue;
        case Verdict::Missing:
            ++s.llvm_decoded;
            ++s.missing;
            break;
        case Verdict::Extra:
            ++s.ours_decoded;
            ++s.extra;
            break;
        case Verdict::MnemonicMismatch:
            ++s.llvm_decoded;
            ++s.ours_decoded;
            ++s.both;
            ++s.mnemonic_mismatch;
            break;
        case Verdict::OperandMismatch:
            ++s.llvm_decoded;
            ++s.ours_decoded;
            ++s.both;
            ++s.operand_mismatch;
            break;
        case Verdict::LaterIsaMismatch:
            ++s.ours_decoded;
            ++s.later_isa_mismatch;
            break;
        }
        // Group by LLVM's instruction form; words LLVM rejects are grouped by ours.
        const std::string_view basis = out.verdict == Verdict::Extra ? std::string_view(out.ours) : std::string_view(out.llvm);
        std::string form = instruction_form(basis);
        const std::string key = std::string(kind_name(out.verdict)) + '\t' + form;
        Group& g = s.groups[key];
        if (g.count++ == 0) {
            g.kind = kind_name(out.verdict);
            g.form = std::move(form);
        }
        if (g.examples.size() < 3) g.examples.push_back({at, word, out.llvm, out.ours});
    }
    return s;
}

}  // namespace

bool run_decode_check(const std::vector<NsoModule>& modules, JsonWriter& result) {
    // One module after another on this thread: the sweep is CPU-bound, and a minute is fast enough.
    std::vector<Stats> stats(modules.size());
    for (size_t i = 0; i < modules.size(); ++i) {
        std::println(stderr, "decode-check: {} ({} words)", modules[i].name, modules[i].text.size / 4);
        stats[i] = sweep(modules[i]);
    }

    // Main and sdk gate the result; rtld and subsdk0 (not translated) are reported only.
    const auto gated = [](const NsoModule& m) { return m.name == "main" || m.name == "sdk"; };
    bool ok = true;
    for (size_t i = 0; i < modules.size(); ++i) {
        const Stats& s = stats[i];
        if (gated(modules[i]) && (s.missing || s.extra || s.mnemonic_mismatch || s.operand_mismatch || s.later_isa_mismatch)) ok = false;
    }

    result.field("ok", ok);
    result.field("reference", "LLVM-C AArch64 disassembler, cpu cortex-a57; later-ISA words checked with a second decoder");
    result.key("gating_modules").begin_array().value("main").value("sdk").end_array();
    result.key("modules").begin_array();
    for (size_t i = 0; i < modules.size(); ++i) {
        const Stats& s = stats[i];
        result.begin_object().field("name", modules[i].name).field("gating", gated(modules[i]));
        result.field("words", s.words).field("llvm_decoded", s.llvm_decoded).field("decoded", s.ours_decoded);
        result.field("both_decoded", s.both).field("matched", s.matched).field("missing", s.missing).field("extra", s.extra);
        result.field("mnemonic_mismatches", s.mnemonic_mismatch).field("operand_mismatches", s.operand_mismatch);
        result.field("later_isa_words", s.later_isa).field("later_isa_mismatches", s.later_isa_mismatch);
        result.field("later_isa_not_decoded", s.later_isa_undecoded);
        result.end_object();
    }
    result.end_array();

    // The ranked queue: groups across modules, largest first.
    struct Merged {
        Group group;
        std::vector<u64> per_module;
        std::vector<std::vector<Example>> examples_by_module;
    };
    std::map<std::string, Merged> merged;
    for (size_t i = 0; i < modules.size(); ++i)
        for (auto& [key, g] : stats[i].groups) {
            Merged& m = merged[key];
            if (m.per_module.empty()) {
                m.per_module.assign(modules.size(), 0);
                m.examples_by_module.resize(modules.size());
                m.group.kind = g.kind;
                m.group.form = g.form;
            }
            m.group.count += g.count;
            m.per_module[i] = g.count;
            m.examples_by_module[i] = g.examples;
        }
    std::vector<const Merged*> ranked;
    for (const auto& [key, m] : merged) ranked.push_back(&m);
    std::stable_sort(ranked.begin(), ranked.end(), [](const Merged* a, const Merged* b) { return a->group.count > b->group.count; });

    result.key("queue").begin_array();
    for (const Merged* m : ranked) {
        result.begin_object().field("kind", m->group.kind).field("form", m->group.form).field("count", m->group.count);
        result.key("modules").begin_object();
        for (size_t i = 0; i < modules.size(); ++i)
            if (m->per_module[i]) result.field(modules[i].name, m->per_module[i]);
        result.end_object();
        result.key("examples").begin_array();
        size_t shown = 0;
        for (size_t i = 0; i < modules.size() && shown < 3; ++i)
            for (const Example& e : m->examples_by_module[i]) {
                if (shown++ == 3) break;
                result.begin_object().field("module", modules[i].name).field("offset", std::format("0x{:08x}", e.offset));
                result.field("word", std::format("{:08x}", e.word)).field("llvm", e.llvm).field("ours", e.ours).end_object();
            }
        result.end_array();
        result.end_object();
    }
    result.end_array();
    return ok;
}

}  // namespace ttyd
