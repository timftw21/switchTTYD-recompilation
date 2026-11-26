#include "cpu/cpu_cases.h"

namespace ttyd {

namespace {

using a64::Op;
using a64::Reg;
using a64::RegKind;

// FPCR and FPSR as Insn::sysreg holds them (o0 - 2, op1, CRn, CRm, op2 packed from bit 14).
constexpr u16 kSysFpcr = (1 << 14) | (3 << 11) | (4 << 7) | (4 << 3) | 0;
constexpr u16 kSysFpsr = (1 << 14) | (3 << 11) | (4 << 7) | (4 << 3) | 1;

bool is_float_op(Op op) {
    switch (op) {
        case Op::Fmov: case Op::Fabs: case Op::Fneg: case Op::Fsqrt: case Op::Fcvt: case Op::Frintn: case Op::Frintp: case Op::Frintm:
        case Op::Frintz: case Op::Frinta: case Op::Frintx: case Op::Frinti: case Op::Fadd: case Op::Fsub: case Op::Fmul: case Op::Fdiv:
        case Op::Fmax: case Op::Fmin: case Op::Fmaxnm: case Op::Fminnm: case Op::Fnmul: case Op::Fmadd: case Op::Fmsub: case Op::Fnmadd:
        case Op::Fnmsub: case Op::Fcmp: case Op::Fcmpe: case Op::Fccmp: case Op::Fccmpe: case Op::Fcsel: case Op::Scvtf: case Op::Ucvtf:
        case Op::Fcvtns: case Op::Fcvtnu: case Op::Fcvtms: case Op::Fcvtmu: case Op::Fcvtps: case Op::Fcvtpu: case Op::Fcvtzs: case Op::Fcvtzu:
        case Op::Fcvtas: case Op::Fcvtau: case Op::Fmaxnmp: case Op::Fminnmp: case Op::Fmla: case Op::Fmls: case Op::Faddp: case Op::Fabd:
        case Op::Fmulx: case Op::Fcmeq: case Op::Fcmge: case Op::Fcmgt: case Op::Fcmle: case Op::Fcmlt: case Op::Facge: case Op::Facgt:
        case Op::Fmaxp: case Op::Fminp: case Op::Frecps: case Op::Frsqrts: case Op::Fcvtn: case Op::Fcvtl: case Op::Fcvtxn: case Op::Urecpe:
        case Op::Ursqrte: case Op::Frecpe: case Op::Frsqrte: case Op::Frecpx: case Op::Fmaxnmv: case Op::Fminnmv: case Op::Fmaxv: case Op::Fminv:
            return true;
        default:
            return false;
    }
}

// The floating-point lane width of a register operand, 0 for the others.
int lane_bits(const Reg& r) {
    switch (r.kind) {
        case RegKind::H: return 16;
        case RegKind::S: return 32;
        case RegKind::D: return 64;
        case RegKind::V: {
            const u32 bits = a64::arr_element_bits(r.arr);
            return bits == 16 || bits == 32 || bits == 64 ? static_cast<int>(bits) : 0;
        }
        default: return 0;
    }
}

struct FloatFormat {
    int exp_bits, man_bits, bias;
};

FloatFormat format_of(int bits) {
    if (bits == 16) return {5, 10, 15};
    if (bits == 32) return {8, 23, 127};
    return {11, 52, 1023};
}

u64 mask_of(int bits) { return bits >= 64 ? ~0ull : (1ull << bits) - 1; }

u64 compose(const FloatFormat& f, int bits, u64 sign, u64 exp, u64 man) { return (sign << (bits - 1)) | (exp << f.man_bits) | man; }

// n * 2^scale as a float of `bits` bits (exact when n has few enough bits), infinity when it does not fit.
u64 from_integer(const FloatFormat& f, int bits, u64 n, int scale, u64 sign) {
    if (n == 0) return compose(f, bits, sign, 0, 0);
    const int top = 63 - std::countl_zero(n);
    const s64 exp = f.bias + top + scale;
    const s64 max = (1ll << f.exp_bits) - 1;
    if (exp >= max) return compose(f, bits, sign, static_cast<u64>(max), 0);
    if (exp <= 0) return compose(f, bits, sign, 0, 1);
    const u64 man = top <= f.man_bits ? n << (f.man_bits - top) : n >> (top - f.man_bits);
    return compose(f, bits, sign, static_cast<u64>(exp), man & mask_of(f.man_bits));
}

u32 random_fpsr(Rng& rng) {
    const u32 pick = rng.below(10);
    if (pick < 6) return 0;
    if (pick < 8) return kFpsrQc;
    return static_cast<u32>(rng.next()) & (kFpsrQc | kFpsrFlags);
}

}  // namespace

u64 random_integer(Rng& rng) {
    switch (rng.below(20)) {
        case 0: return 0;
        case 1: return 1;
        case 2: return ~0ull;
        case 3: return 0x7FFFFFFFFFFFFFFFull;
        case 4: return 0x8000000000000000ull;
        case 5: return 0x7FFFFFFFull;
        case 6: return 0x80000000ull;
        case 7: return 0xFFFFFFFFull;
        case 8: return static_cast<u64>(static_cast<s64>(rng.below(601)) - 300);
        case 9: return (1ull << rng.below(64)) + static_cast<u64>(static_cast<s64>(rng.below(3)) - 1);
        case 10: return rng.next() & 0xFFFFFFFFull;
        case 11: return static_cast<u64>(static_cast<s64>(static_cast<s32>(rng.next())));
        case 12: return rng.next() & mask_of(1 + static_cast<int>(rng.below(64)));
        case 13: return ~(rng.next() & mask_of(1 + static_cast<int>(rng.below(64))));
        default: return rng.next();
    }
}

u64 random_float(Rng& rng, int bits) {
    const FloatFormat f = format_of(bits);
    const u64 exp_max = (1ull << f.exp_bits) - 1, man_mask = mask_of(f.man_bits), quiet = 1ull << (f.man_bits - 1);
    const u64 sign = rng.next() & 1;
    switch (rng.below(16)) {
        case 0: return compose(f, bits, sign, 0, 0);
        case 1: return compose(f, bits, sign, 0, 1 + rng.next() % man_mask);  // a denormal
        case 2: return compose(f, bits, sign, 0, rng.chance(50) ? 1 : man_mask);
        case 3: return compose(f, bits, sign, exp_max, 0);
        case 4: return compose(f, bits, sign, exp_max, quiet | (rng.next() & (quiet - 1)));  // quiet NaN, random payload
        case 5: {                                                                              // signalling NaN
            u64 payload = rng.next() & (quiet - 1);
            if (payload == 0) payload = 1;
            return compose(f, bits, sign, exp_max, payload);
        }
        case 6: return compose(f, bits, sign, exp_max - 1, rng.chance(50) ? man_mask : man_mask - 1);
        case 7: return compose(f, bits, sign, 1, rng.chance(34) ? 0 : rng.chance(50) ? 1 : man_mask);
        case 8: return rng.next() & mask_of(bits);
        case 9: return compose(f, bits, sign, static_cast<u64>(f.bias + static_cast<int>(rng.below(9)) - 4), rng.next() & man_mask);
        case 10: return from_integer(f, bits, rng.below(2000), 0, sign);
        case 11: return from_integer(f, bits, 2 * rng.below(1000) + 1, -1, sign);  // n + 0.5
        case 12: {                                                                  // around 2^k: integer conversion limits
            static constexpr int ks[] = {7, 8, 15, 16, 23, 24, 31, 32, 52, 53, 63, 64};
            const int k = ks[rng.below(12)];
            const s64 exp = f.bias + k;
            if (exp >= static_cast<s64>(exp_max)) return compose(f, bits, sign, exp_max - 1, man_mask);
            switch (rng.below(3)) {
                case 0: return compose(f, bits, sign, static_cast<u64>(exp), 0);
                case 1: return compose(f, bits, sign, static_cast<u64>(exp - 1), man_mask);
                default: return compose(f, bits, sign, static_cast<u64>(exp), 1);
            }
        }
        case 13: return compose(f, bits, sign, 1 + rng.next() % (exp_max - 1), rng.next() & man_mask);
        case 14: {  // magnitudes where the last bit of the significand is the 1, 0.5 or 0.25 place
            const s64 exp = f.bias + f.man_bits - static_cast<s64>(rng.below(3));
            return exp >= static_cast<s64>(exp_max) ? compose(f, bits, sign, exp_max - 1, 0) : compose(f, bits, sign, static_cast<u64>(exp), rng.next() & man_mask);
        }
        default: {
            static constexpr s64 steps[] = {0, -1, 1};  // 1.0, 0.5, 2.0
            return compose(f, bits, sign, static_cast<u64>(f.bias + steps[rng.below(3)]), 0);
        }
    }
}

// Only the modes translated code can run in: an MSR that selects flush-to-zero or a directed rounding mode stops
// (UnsupportedFpMode), so DN and AHP are the bits that vary.
u32 random_fpcr(Rng& rng) { return rng.chance(40) ? 0 : static_cast<u32>(rng.next()) & kFpcrImplemented & ~(kFpcrFz | kFpcrRMode); }

V128 random_vector(Rng& rng, int fp_bits) {
    V128 v{};
    for (int half = 0; half < 2; ++half) {
        int width;
        if (fp_bits) {
            static constexpr int widths[] = {16, 32, 64};
            width = rng.chance(85) ? fp_bits : widths[rng.below(3)];
        } else {
            static constexpr int widths[] = {8, 16, 32, 64};
            width = widths[rng.below(4)];
        }
        u64 bits = 0;
        for (int shift = 0; shift < 64; shift += width) {
            const u64 lane = fp_bits && rng.chance(75) ? random_float(rng, width) : random_integer(rng);
            bits |= (lane & mask_of(width)) << shift;
        }
        v[half] = bits;
    }
    return v;
}

CaseProfile profile_of(const a64::Insn& i) {
    CaseProfile p;
    auto name_vector = [&](u32 first, u32 count) {
        for (u32 k = 0; k < count; ++k) p.v_used |= 1u << ((first + k) & 31);
    };
    for (const Reg* r : {&i.rd, &i.rn, &i.rm, &i.ra, &i.rt, &i.rt2, &i.rs}) {
        if (!r->present()) continue;
        if (r->kind == RegKind::V || (r->kind >= RegKind::B && r->kind <= RegKind::Q)) p.v_used |= 1u << r->num;
        else if (r->is_sp()) p.sp_used = true;
        else if (r->is_gpr() && r->num != 31) p.x_used |= 1u << r->num;
    }
    if (i.nregs > 1) {
        if (i.op == Op::Tbl || i.op == Op::Tbx) name_vector(i.rn.num, i.nregs);
        else if (i.op != Op::Casp) name_vector(i.rt.num, i.nregs);
    }
    if (i.op == Op::Msr) {
        if (i.sysreg == kSysFpcr) p.msr_kind = 1;
        else if (i.sysreg == kSysFpsr) p.msr_kind = 2;
        if (p.msr_kind != 0 && i.rt.num < 31) p.msr_reg = i.rt.num;
    }
    switch (i.op) {
        case Op::Ldr: case Op::Str: case Op::Ldp: case Op::Stp: case Op::Prfm: case Op::Ldxr: case Op::Stxr: case Op::Ldxp: case Op::Stxp:
        case Op::Ldar: case Op::Stlr: case Op::Ld1: case Op::Ld2: case Op::Ld3: case Op::Ld4: case Op::St1: case Op::St2: case Op::St3:
        case Op::St4: case Op::Ld1r: case Op::Ld2r: case Op::Ld3r: case Op::Ld4r:
            if (i.addr == a64::AddrMode::Literal) break;  // exclusive and ordered accesses have no addressing mode: just [Xn]
            p.memory = true;
            p.base = i.rn.is_sp() ? 31 : i.rn.num;
            if (i.addr == a64::AddrMode::Offset || i.addr == a64::AddrMode::Unscaled || i.addr == a64::AddrMode::PreIndex) p.offset = i.imm;
            if (i.addr == a64::AddrMode::RegOffset || i.addr == a64::AddrMode::PostIndexReg) p.index = i.rm.num;
            if (i.addr == a64::AddrMode::RegOffset) {
                p.index_in_address = true;
                p.index_shift = i.extend_amount;
                p.index_signed = i.extend == a64::Extend::Sxtw || i.extend == a64::Extend::Sxtx;
                p.index_word = i.extend == a64::Extend::Uxtw || i.extend == a64::Extend::Sxtw;
            }
            if (i.op == Op::Ldxr || i.op == Op::Stxr || i.op == Op::Ldar || i.op == Op::Stlr) p.alignment = i.access;
            if (i.op == Op::Ldxp || i.op == Op::Stxp) p.alignment = i.rt.wide() ? 16 : 8;
            break;
        default: break;
    }
    if (is_float_op(i.op)) {
        p.fp_bits = lane_bits(i.rn) ? lane_bits(i.rn) : lane_bits(i.rd) ? lane_bits(i.rd) : lane_bits(i.rm) ? lane_bits(i.rm) : (i.size == 16 || i.size == 64 ? i.size : 32);
        p.cases = 400;
    }
    return p;
}

void make_input(Rng& rng, const CaseProfile& p, u64 window, u64 window_size, Context& c) {
    c = Context{};
    for (u64& x : c.x) x = p.fp_bits && rng.chance(20) ? random_float(rng, p.fp_bits) : random_integer(rng);
    c.sp = random_integer(rng) & ~15ull;
    c.nzcv = rng.below(16) << 28;
    c.fpcr = random_fpcr(rng);
    c.fpsr = random_fpsr(rng);
    c.tpidr_el0 = random_integer(rng);
    c.tpidrro_el0 = random_integer(rng);
    for (V128& v : c.v) v = random_vector(rng, p.fp_bits);
    if (p.msr_reg >= 0) c.x[p.msr_reg] = p.msr_kind == 1 ? random_fpcr(rng) : random_fpsr(rng);
    if (!p.memory) return;
    // The address goes near the middle of the window, aligned as the instruction needs (mostly to 16 bytes otherwise).
    u64 address = window + window_size / 2 + rng.below(4096) - 2048;
    if (p.alignment > 1) address &= ~(u64{p.alignment} - 1);
    else if (rng.chance(70)) address &= ~15ull;
    s64 index_offset = 0;
    if (p.index >= 0) {  // a small index, so the scaled offset stays inside the window
        const s64 value = p.index_signed ? static_cast<s64>(rng.below(1024)) - 512 : static_cast<s64>(rng.below(512));
        u64 reg = static_cast<u64>(value);
        if (p.index_word) reg = (rng.next() & 0xFFFFFFFF00000000ull) | (reg & 0xFFFFFFFFull);  // the upper half is ignored
        c.x[p.index] = reg;
        if (p.index_in_address) index_offset = value * (1ll << p.index_shift);
    }
    u64 base = address - static_cast<u64>(p.offset) - static_cast<u64>(index_offset);
    if (p.base == 31) {
        base &= ~15ull;
        c.sp = base;
    } else {
        c.x[p.base] = base;
    }
}

std::string hex64(u64 value) { return std::format("0x{:016x}", value); }
std::string hex128(V128 value) { return std::format("0x{:016x}{:016x}", static_cast<u64>(value[1]), static_cast<u64>(value[0])); }

void compare_states(const Context& a, const Context& b, StateDiff& diff) {
    auto note = [&](std::vector<std::string>& to, const std::string& name, u64 reference, u64 translated) {
        to.push_back(std::format("{}: unicorn {} translated {}", name, hex64(reference), hex64(translated)));
    };
    for (int n = 0; n < 31; ++n)
        if (a.x[n] != b.x[n]) note(diff.results, std::format("x{}", n), a.x[n], b.x[n]);
    if (a.sp != b.sp) note(diff.results, "sp", a.sp, b.sp);
    if (a.nzcv != b.nzcv) note(diff.results, "nzcv", a.nzcv, b.nzcv);
    if (a.jump_target != b.jump_target) note(diff.results, "pc", a.jump_target, b.jump_target);
    for (int n = 0; n < 32; ++n)
        if (a.v[n][0] != b.v[n][0] || a.v[n][1] != b.v[n][1])
            diff.results.push_back(std::format("v{}: unicorn {} translated {}", n, hex128(a.v[n]), hex128(b.v[n])));
    if (a.fpcr != b.fpcr) note(diff.results, "fpcr", a.fpcr, b.fpcr);
    if ((a.fpsr & ~kFpsrFlags) != (b.fpsr & ~kFpsrFlags)) note(diff.results, "fpsr (qc)", a.fpsr & ~kFpsrFlags, b.fpsr & ~kFpsrFlags);
    if ((a.fpsr & kFpsrFlags) != (b.fpsr & kFpsrFlags)) {
        note(diff.flags, "fpsr flags", a.fpsr & kFpsrFlags, b.fpsr & kFpsrFlags);
        diff.flags_missing = a.fpsr & ~b.fpsr & kFpsrFlags;
        diff.flags_extra = b.fpsr & ~a.fpsr & kFpsrFlags;
    }
    if (a.tpidr_el0 != b.tpidr_el0) note(diff.results, "tpidr_el0", a.tpidr_el0, b.tpidr_el0);
    if (a.tpidrro_el0 != b.tpidrro_el0) note(diff.results, "tpidrro_el0", a.tpidrro_el0, b.tpidrro_el0);
}

std::vector<std::string> flag_difference_names(const StateDiff& diff) {
    static constexpr struct {
        u32 bit;
        const char* name;
    } flags[] = {{0x01, "IOC"}, {0x02, "DZC"}, {0x04, "OFC"}, {0x08, "UFC"}, {0x10, "IXC"}, {0x80, "IDC"}};
    std::vector<std::string> names;
    for (const auto& f : flags) {
        if (diff.flags_missing & f.bit) names.push_back(std::string(f.name) + " missing");
        if (diff.flags_extra & f.bit) names.push_back(std::string(f.name) + " extra");
    }
    return names;
}

namespace {

constexpr FlagRule kFlagRules[] = {
    {"IDC missing", "FPCR.FZ = 1",
     "The host flushes denormal inputs with DAZ and then does not raise its own denormal flag, where Arm raises IDC."},
    {"IXC extra", "FPCR.FZ = 1", "The host raises inexact together with underflow for a result it flushes (FTZ); Arm raises only UFC."},
    {"UFC missing", "a multiply, divide or fused multiply-add",
     "A result just below the smallest normal number that rounds up to it: Arm judges tininess before rounding and raises UFC (and flushes the result under FZ), the host judges it after rounding."},
    {"IOC extra", "vector FDIV on a 64-bit arrangement, or vector FSQRT",
     "FDIV on 2S also divides the zeroed upper lanes (0/0 is invalid); for FSQRT the optimizer turns the NaN test of the result into a signalling compare of the input, which raises invalid for a quiet NaN."},
    {"IOC, DZC, OFC, UFC or IXC missing", "function level: an operation on constants",
     "The optimizer folds an operation whose operands are known at compile time (a division by a constant zero, a multiplication of two constants), rounding to nearest, and the host raises no flag for it."},
};

bool multiply_family(a64::Op op) {
    switch (op) {
        case a64::Op::Fmul: case a64::Op::Fnmul: case a64::Op::Fdiv: case a64::Op::Fmulx: case a64::Op::Fmla: case a64::Op::Fmls: case a64::Op::Fmadd:
        case a64::Op::Fmsub: case a64::Op::Fnmadd: case a64::Op::Fnmsub:
            return true;
        default:
            return false;
    }
}

bool vector_divide_or_root(const a64::Insn& insn) {
    if (insn.rd.kind != a64::RegKind::V) return false;
    return insn.op == a64::Op::Fsqrt || (insn.op == a64::Op::Fdiv && a64::arr_bits(insn.rd.arr) == 64);
}

}  // namespace

std::span<const FlagRule> flag_rules() { return kFlagRules; }

bool flag_differences_known(const a64::Insn* insn, const Context& input, const StateDiff& diff, std::vector<u64>& hits) {
    hits.resize(std::size(kFlagRules));
    const bool fz = (input.fpcr & kFpcrFz) != 0;
    std::vector<size_t> used;
    for (const std::string& name : flag_difference_names(diff)) {
        size_t rule = std::size(kFlagRules);
        for (size_t k = 0; k + 1 < std::size(kFlagRules); ++k)
            if (name == kFlagRules[k].difference) rule = k;
        // A flag the translated code did not raise, other than IDC: the last rule, at function level only.
        if (rule == std::size(kFlagRules) && !insn && name.ends_with(" missing") && !name.starts_with("IDC")) rule = std::size(kFlagRules) - 1;
        if (rule == std::size(kFlagRules)) return false;
        // At function level (no instruction) the rules that depend on the instruction apply to any function.
        const bool applies = rule <= 1 ? fz : rule == 2 ? (!insn || multiply_family(insn->op)) : rule == 3 ? (!insn || vector_divide_or_root(*insn)) : true;
        if (!applies) return false;
        used.push_back(rule);
    }
    for (const size_t rule : used) ++hits[rule];
    return true;
}

std::string describe_input(const CaseProfile& p, const Context& c) {
    std::string text;
    for (int n = 0; n < 31; ++n)
        if ((p.x_used >> n) & 1) text += std::format("x{}={} ", n, hex64(c.x[n]));
    if (p.sp_used || p.base == 31) text += std::format("sp={} ", hex64(c.sp));
    for (int n = 0; n < 32; ++n)
        if ((p.v_used >> n) & 1) text += std::format("v{}={} ", n, hex128(c.v[n]));
    text += std::format("nzcv=0x{:x} fpcr=0x{:08x} fpsr=0x{:08x}", c.nzcv >> 28, c.fpcr, c.fpsr);
    return text;
}

}  // namespace ttyd
