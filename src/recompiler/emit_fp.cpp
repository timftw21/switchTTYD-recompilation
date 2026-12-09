// Floating point and Advanced SIMD instructions of the C++ emitter.
//
// Scalar floating point calls the scalar helpers of guest_fp.h; vector and scalar-SIMD instructions call the lane
// helpers of guest_simd.h, which are templates over the lane type T (u8..u64, s8..s64, f32, f64) chosen here, so the
// signedness of an operation is fixed by the instruction. A 64-bit arrangement is emitted as
// m64(op(m64(a), m64(b))): the unused half of the inputs is cleared first and the result's upper half is zeroed.
// The SIMD scalar forms (ADD Dd, Dn, Dm; FABD Sd, Sn, Sm; ...) read scalar registers as lane 0 and write lane 0 with
// the rest of the register cleared.

#include "recompiler/emit_internal.h"

namespace ttyd::emit {

using a64::Arr;
using a64::Form;
using a64::RegKind;

namespace {

std::string U(u32 bits) { return std::format("u{}", bits); }
std::string S(u32 bits) { return std::format("s{}", bits); }
std::string F(u32 bits) { return bits == 64 ? "f64" : "f32"; }

bool is_vec(const Reg& r) { return r.kind == RegKind::V; }
u32 reg_bits(const Reg& r) {
    switch (r.kind) {
        case RegKind::B: return 8;
        case RegKind::H: return 16;
        case RegKind::S: return 32;
        case RegKind::D: return 64;
        default: return 128;
    }
}

const char* mk_name(u32 bits) {
    return bits == 8 ? "mk8" : bits == 16 ? "mk16" : bits == 32 ? "mk32" : "mk64";
}

// Rounding mode letter of an FCVT* / FRINT* instruction: 0 nearest even, 1 +inf, 2 -inf, 3 zero, 4 ties away.
int round_mode(Op op) {
    switch (op) {
        case Op::Fcvtns: case Op::Fcvtnu: case Op::Frintn: return 0;
        case Op::Fcvtps: case Op::Fcvtpu: case Op::Frintp: return 1;
        case Op::Fcvtms: case Op::Fcvtmu: case Op::Frintm: return 2;
        case Op::Fcvtzs: case Op::Fcvtzu: case Op::Frintz: return 3;
        default: return 4;  // Fcvtas, Fcvtau, Frinta
    }
}
bool cvt_unsigned(Op op) { return op == Op::Fcvtnu || op == Op::Fcvtpu || op == Op::Fcvtmu || op == Op::Fcvtzu || op == Op::Fcvtau; }

}  // namespace

// ---------------------------------------------------------------------------------------------------------
// Scalar floating point
// ---------------------------------------------------------------------------------------------------------

void FunctionEmitter::emit_fp(const Inst& in) {
    const Insn& i = in.insn;
    auto rdf = [&](const Reg& r) {
        const std::string v = vreg(r.num, true, false);
        return r.kind == RegKind::D ? std::format("rf64({})", v) : std::format("rf32({})", v);
    };
    auto wrf = [&](const Reg& r, const std::string& expr) { line(std::format("{} = mkf({});", vreg(r.num, false, true), expr)); };
    const bool scalar = !is_vec(i.rd);

    switch (i.op) {
        case Op::Fmov:
            switch (i.form) {
                case Form::Reg: wr_fp(i.rd, rd_fp(i.rn)); return;
                case Form::Imm8: wr_fp(i.rd, std::format("0x{:x}ull", i.bits)); return;
                case Form::FpToGpr:
                    if (is_vec(i.rn)) wr_gpr(i.rd, std::format("{}[{}]", vreg(i.rn.num, true, false), i.rn.idx));
                    else wr_gpr(i.rd, rd_fp(i.rn));
                    return;
                case Form::GprToFp:
                    if (is_vec(i.rd)) {
                        const std::string v = vreg(i.rd.num, true, true);
                        line(std::format("{} = vins<u64>({}, {}, {});", v, v, i.rd.idx, rd_gpr64(i.rn)));
                    } else {
                        wr_fp(i.rd, rd_gpr(i.rn));
                    }
                    return;
                case Form::VecImm: {
                    const bool q = a64::arr_bits(i.rd.arr) == 128;
                    wr_vec(i.rd, q ? std::format("V128{{0x{:x}ull, 0x{:x}ull}}", i.bits, i.bits) : std::format("V128{{0x{:x}ull, 0}}", i.bits));
                    return;
                }
                default: break;
            }
            break;
        case Op::Fabs: case Op::Fneg:
            if (scalar) {
                wrf(i.rd, std::format("{}({})", i.op == Op::Fabs ? "fabsv" : "fneg", rdf(i.rn)));
                return;
            }
            break;
        case Op::Fsqrt:
            if (scalar) {
                wrf(i.rd, std::format("fsqrt(c, {})", rdf(i.rn)));
                return;
            }
            break;
        case Op::Fadd: case Op::Fsub: case Op::Fmul: case Op::Fdiv:
            if (scalar && i.form != Form::Element) {
                const char* fn = i.op == Op::Fadd ? "fadd" : i.op == Op::Fsub ? "fsub" : i.op == Op::Fmul ? "fmul" : "fdiv";
                wrf(i.rd, std::format("{}(c, {}, {})", fn, rdf(i.rn), rdf(i.rm)));
                return;
            }
            break;
        case Op::Fmax: case Op::Fmin: case Op::Fmaxnm: case Op::Fminnm:
            if (scalar) {
                const char* fn = i.op == Op::Fmax ? "fpmax" : i.op == Op::Fmin ? "fpmin" : i.op == Op::Fmaxnm ? "fpmaxnm" : "fpminnm";
                wrf(i.rd, std::format("{}(c, {}, {})", fn, rdf(i.rn), rdf(i.rm)));
                return;
            }
            break;
        case Op::Fnmul:
            wrf(i.rd, std::format("fneg(fmul(c, {}, {}))", rdf(i.rn), rdf(i.rm)));
            return;
        case Op::Fmadd: case Op::Fmsub: case Op::Fnmadd: case Op::Fnmsub: {
            const std::string n = rdf(i.rn), m = rdf(i.rm), a = rdf(i.ra);
            const bool neg_n = i.op == Op::Fmsub || i.op == Op::Fnmadd, neg_a = i.op == Op::Fnmadd || i.op == Op::Fnmsub;
            wrf(i.rd, std::format("fmuladd(c, {}, {}, {})", neg_n ? "fneg(" + n + ")" : n, m, neg_a ? "fneg(" + a + ")" : a));
            return;
        }
        case Op::Fcmp: case Op::Fcmpe: {
            ++stats_.flag_defs_total;
            const u8 need = in.need;
            const std::string a = rdf(i.rn), b = i.form == Form::Zero ? std::format("({})0.0", F(i.size)) : rdf(i.rm);
            if (!need) {
                line(std::format("(void)fcmp_nzcv(c, {}, {}, {});", a, b, i.op == Op::Fcmpe));
                return;
            }
            ++stats_.flag_defs_emitted;
            std::string t = std::format("{{ u32 t = fcmp_nzcv(c, {}, {}, {}); ", a, b, i.op == Op::Fcmpe);
            if (need & kN) t += "nf = (t >> 3) & 1; ";
            if (need & kZ) t += "zf = (t >> 2) & 1; ";
            if (need & kC) t += "cf = (t >> 1) & 1; ";
            if (need & kV) t += "vf = t & 1; ";
            line(t + "}");
            return;
        }
        case Op::Fccmp: case Op::Fccmpe: {
            ++stats_.flag_defs_total;
            const u8 need = in.need;
            if (!need) {
                line(std::format("if ({}) (void)fcmp_nzcv(c, {}, {}, {});", cond_expr(i.cond), rdf(i.rn), rdf(i.rm), i.op == Op::Fccmpe));
                return;
            }
            ++stats_.flag_defs_emitted;
            use_flags(static_cast<u32>(in.flag_use));
            std::string t = std::format("if ({}) {{ u32 t = fcmp_nzcv(c, {}, {}, {}); ", cond_expr(i.cond), rdf(i.rn), rdf(i.rm), i.op == Op::Fccmpe);
            if (need & kN) t += "nf = (t >> 3) & 1; ";
            if (need & kZ) t += "zf = (t >> 2) & 1; ";
            if (need & kC) t += "cf = (t >> 1) & 1; ";
            if (need & kV) t += "vf = t & 1; ";
            line(t + std::format("}} else {{ {}}}", flags_const(need, i.imm2)));
            return;
        }
        case Op::Fcsel:
            wr_fp(i.rd, std::format("{} ? {} : {}", cond_expr(i.cond), rd_fp(i.rn), rd_fp(i.rm)));
            return;
        case Op::Fcvt:
            emit_fp_convert(in);
            return;
        case Op::Frintn: case Op::Frintp: case Op::Frintm: case Op::Frintz: case Op::Frinta: case Op::Frintx: case Op::Frinti:
            if (scalar) {
                const int mode = i.op == Op::Frintx ? 6 : i.op == Op::Frinti ? 5 : round_mode(i.op);
                wrf(i.rd, std::format("frint<{}>(c, {})", mode, rdf(i.rn)));
                return;
            }
            break;
        case Op::Scvtf: case Op::Ucvtf:
            if (i.rn.is_gpr()) {  // integer register to float
                const bool sg = i.op == Op::Scvtf, w = i.rn.wide();
                const std::string src = std::format("({}){}", sg ? S(w ? 64 : 32) : U(w ? 64 : 32), rd_gpr(i.rn));
                const u32 fbits = i.form == Form::FixedPoint ? static_cast<u32>(i.imm) : 0;
                wrf(i.rd, std::format("int_to_fp<{}>({}, {})", F(reg_bits(i.rd)), src, fbits));
                return;
            }
            if (scalar) {  // SIMD scalar form: the integer is in the register
                const bool sg = i.op == Op::Scvtf;
                const u32 bits = reg_bits(i.rn);
                const u32 fbits = i.form == Form::FixedPoint ? static_cast<u32>(i.imm) : 0;
                wrf(i.rd, std::format("int_to_fp<{}>(({}){}, {})", F(bits), sg ? S(bits) : U(bits), rd_fp(i.rn), fbits));
                return;
            }
            break;
        case Op::Fcvtns: case Op::Fcvtnu: case Op::Fcvtps: case Op::Fcvtpu: case Op::Fcvtms: case Op::Fcvtmu: case Op::Fcvtzs: case Op::Fcvtzu:
        case Op::Fcvtas: case Op::Fcvtau:
            if (i.rd.is_gpr()) {  // float to integer register
                const bool un = cvt_unsigned(i.op), w = i.rd.wide();
                const std::string ity = un ? U(w ? 64 : 32) : S(w ? 64 : 32);
                const u32 fbits = i.form == Form::FixedPoint ? static_cast<u32>(i.imm) : 0;
                wr_effect(i.rd, std::format("fp_to_int<{}, {}>(c, {}, {})", ity, round_mode(i.op), rdf(i.rn), fbits));
                return;
            }
            if (scalar) {  // SIMD scalar form: the integer lands in the register
                const bool un = cvt_unsigned(i.op);
                const u32 bits = reg_bits(i.rd);
                const u32 fbits = i.form == Form::FixedPoint ? static_cast<u32>(i.imm) : 0;
                line(std::format("{} = {}(({})fp_to_int<{}, {}>(c, {}, {}));", vreg(i.rd.num, false, true), mk_name(bits), U(bits), un ? U(bits) : S(bits), round_mode(i.op), rdf(i.rn), fbits));
                return;
            }
            break;
        default: break;
    }
    emit_simd(in);
}

void FunctionEmitter::emit_fp_convert(const Inst& in) {
    const Insn& i = in.insn;
    const u32 dst = reg_bits(i.rd), src = reg_bits(i.rn);
    const std::string v = vreg(i.rn.num, true, false);
    std::string expr;
    if (src == 32 && dst == 64) expr = std::format("mkf(fcvt_to_f64(c, rf32({})))", v);
    else if (src == 64 && dst == 32) expr = std::format("mkf(fcvt_to_f32(c, rf64({})))", v);
    else if (src == 16 && dst == 32) expr = std::format("mkf(fcvt_f16_to_f32(c, (u16){}[0]))", v);
    else if (src == 16 && dst == 64) expr = std::format("mkf(fcvt_f16_to_f64(c, (u16){}[0]))", v);
    else if (src == 32 && dst == 16) expr = std::format("mk16(fcvt_f32_to_f16(c, rf32({})))", v);
    else expr = std::format("mk16(fp_f64_to_f16(c, (u64){}[0]))", v);
    line(std::format("{} = {};", vreg(i.rd.num, false, true), expr));
}

// ---------------------------------------------------------------------------------------------------------
// Advanced SIMD
// ---------------------------------------------------------------------------------------------------------

namespace {

struct BinOp {
    Op op;
    const char* helper;
    char sign;  // 'u' or 's': the lane type
    bool ctx;   // takes the Context (saturation sets QC)
    bool acc;   // accumulates into the destination
};

constexpr BinOp kBinOps[] = {
    {Op::Add, "vadd", 'u', false, false},     {Op::Sub, "vsub", 'u', false, false},     {Op::Mul, "vmul", 'u', false, false},
    {Op::Mla, "vmla", 'u', false, true},      {Op::Mls, "vmls", 'u', false, true},      {Op::Cmeq, "vcmeq", 'u', false, false},
    {Op::Cmgt, "vcmgt", 's', false, false},   {Op::Cmge, "vcmge", 's', false, false},   {Op::Cmhi, "vcmgt", 'u', false, false},
    {Op::Cmhs, "vcmge", 'u', false, false},   {Op::Cmtst, "vcmtst", 'u', false, false}, {Op::Smax, "vmax", 's', false, false},
    {Op::Umax, "vmax", 'u', false, false},    {Op::Smin, "vmin", 's', false, false},    {Op::Umin, "vmin", 'u', false, false},
    {Op::Sabd, "vabd", 's', false, false},    {Op::Uabd, "vabd", 'u', false, false},    {Op::Saba, "vaba", 's', false, true},
    {Op::Uaba, "vaba", 'u', false, true},     {Op::Shadd, "vhadd", 's', false, false},  {Op::Uhadd, "vhadd", 'u', false, false},
    {Op::Srhadd, "vrhadd", 's', false, false}, {Op::Urhadd, "vrhadd", 'u', false, false}, {Op::Shsub, "vhsub", 's', false, false},
    {Op::Uhsub, "vhsub", 'u', false, false},  {Op::Sqadd, "vqadd", 's', true, false},   {Op::Uqadd, "vqadd", 'u', true, false},
    {Op::Sqsub, "vqsub", 's', true, false},   {Op::Uqsub, "vqsub", 'u', true, false},   {Op::Sshl, "vshl_reg", 's', false, false},
    {Op::Ushl, "vshl_reg", 'u', false, false}, {Op::Srshl, "vrshl_reg", 's', false, false}, {Op::Urshl, "vrshl_reg", 'u', false, false},
    {Op::Sqrshl, "vqrshl_reg", 's', true, false}, {Op::Uqrshl, "vqrshl_reg", 'u', true, false},
    {Op::Sqdmulh, "vqdmulh", 's', true, false}, {Op::Sqrdmulh, "vqrdmulh", 's', true, false},
    {Op::Sqshl, "vqshl_reg", 's', true, false}, {Op::Uqshl, "vqshl_reg", 'u', true, false},
};

const BinOp* find_bin(Op op) {
    for (const BinOp& b : kBinOps)
        if (b.op == op) return &b;
    return nullptr;
}

}  // namespace

void FunctionEmitter::emit_crypto(const Inst& in) {
    const Insn& i = in.insn;
    const std::string d = vreg(i.rd.num, true, true);
    const std::string n = vreg(i.rn.num, true, false);
    switch (i.op) {
        case Op::Aese: line(std::format("{} = guest_aese({}, {});", d, d, n)); break;
        case Op::Aesd: line(std::format("{} = guest_aesd({}, {});", d, d, n)); break;
        case Op::Aesmc: line(std::format("{} = guest_aesmc({});", vreg(i.rd.num, false, true), n)); break;
        case Op::Aesimc: line(std::format("{} = guest_aesimc({});", vreg(i.rd.num, false, true), n)); break;
        case Op::Sha1c: case Op::Sha1p: case Op::Sha1m: {
            const char* fn = i.op == Op::Sha1c ? "guest_sha1c" : i.op == Op::Sha1p ? "guest_sha1p" : "guest_sha1m";
            line(std::format("{} = {}({}, (u32){}[0], {});", d, fn, d, n, vreg(i.rm.num, true, false)));
            break;
        }
        case Op::Sha1h: line(std::format("{} = mk32(guest_sha1h((u32){}[0]));", vreg(i.rd.num, false, true), n)); break;
        case Op::Sha1su0: line(std::format("{} = guest_sha1su0({}, {}, {});", d, d, n, vreg(i.rm.num, true, false))); break;
        case Op::Sha1su1: line(std::format("{} = guest_sha1su1({}, {});", d, d, n)); break;
        case Op::Sha256h: line(std::format("{} = guest_sha256h({}, {}, {});", d, d, n, vreg(i.rm.num, true, false))); break;
        case Op::Sha256h2: line(std::format("{} = guest_sha256h2({}, {}, {});", d, d, n, vreg(i.rm.num, true, false))); break;
        case Op::Sha256su0: line(std::format("{} = guest_sha256su0({}, {});", d, d, n)); break;
        default: line(std::format("{} = guest_sha256su1({}, {}, {});", d, d, n, vreg(i.rm.num, true, false))); break;
    }
}

void FunctionEmitter::emit_simd(const Inst& in) {
    const Insn& i = in.insn;
    const bool scalar = !is_vec(i.rd) && i.rd.kind != RegKind::None;
    const bool q = !scalar && a64::arr_bits(i.rd.arr) == 128;
    const u32 esz = scalar ? reg_bits(i.rd) : a64::arr_element_bits(i.rd.arr);  // element bits of the destination
    const u32 sesz = i.rn.kind == RegKind::V ? a64::arr_element_bits(i.rn.arr) : reg_bits(i.rn);  // of the first source
    // A source operand as a whole vector: scalar registers become lane 0 with the rest cleared; 64-bit arrangements
    // clear their upper half.
    auto in_vec = [&](const Reg& r) -> std::string {
        if (!is_vec(r)) return std::format("{}({})", mk_name(reg_bits(r)), rd_fp(r));
        return rd_vec(r);
    };
    auto out_vec = [&](const std::string& expr, u32 lane_bits) {
        if (scalar) line(std::format("{} = sc<{}>({});", vreg(i.rd.num, false, true), U(lane_bits), expr));
        else wr_vec(i.rd, expr);
    };
    // The second operand of a by-element instruction: the element broadcast to every lane.
    auto elem_vec = [&](const Reg& rm, u32 bits) { return std::format("vdup<{}>({}, {})", U(bits), vreg(rm.num, true, false), rm.idx); };
    auto zero = []() { return std::string("V128{0, 0}"); };

    // ----- three-same integer family, by-element forms and the compare-with-zero forms -----------------------------
    if (const BinOp* b = find_bin(i.op); b && !(i.form == Form::Imm)) {
        const u32 bits = esz;
        const std::string T = b->sign == 's' ? S(bits) : U(bits);
        std::string second;
        if (i.form == Form::Element) second = elem_vec(i.rm, bits);
        else if (i.form == Form::Zero) second = zero();
        else second = in_vec(i.rm);
        const std::string first = in_vec(i.rn);
        std::string args = b->ctx ? "c, " : "";
        if (b->acc) args += in_vec(i.rd) + ", ";
        args += first + ", " + second;
        out_vec(std::format("{}<{}>({})", b->helper, T, args), bits);
        return;
    }

    switch (i.op) {
        // ----- bitwise --------------------------------------------------------------------------------------------
        case Op::And: case Op::Orr: case Op::Eor: case Op::Bic: case Op::Orn:
            if (i.form == Form::VecImm) {  // ORR / BIC with an immediate
                const std::string pat = q ? std::format("V128{{0x{:x}ull, 0x{:x}ull}}", i.bits, i.bits) : std::format("V128{{0x{:x}ull, 0}}", i.bits);
                const std::string d = rd_vec(i.rd);
                wr_vec(i.rd, i.op == Op::Orr ? std::format("{} | {}", d, pat) : std::format("{} & ~{}", d, pat));
                return;
            } else {
                const char* fn = i.op == Op::And ? "vand" : i.op == Op::Orr ? "vorr" : i.op == Op::Eor ? "veor" : i.op == Op::Bic ? "vbic" : "vorn";
                wr_vec(i.rd, std::format("{}({}, {})", fn, rd_vec(i.rn), rd_vec(i.rm)));
                return;
            }
        case Op::Bsl: case Op::Bit: case Op::Bif: {
            const char* fn = i.op == Op::Bsl ? "vbsl" : i.op == Op::Bit ? "vbit" : "vbif";
            wr_vec(i.rd, std::format("{}({}, {}, {})", fn, rd_vec(i.rd), rd_vec(i.rn), rd_vec(i.rm)));
            return;
        }
        case Op::Not: wr_vec(i.rd, std::format("vnot({})", rd_vec(i.rn))); return;
        case Op::Movi: case Op::Mvni: {
            const u64 pat = i.op == Op::Mvni ? ~i.bits : i.bits;
            if (scalar) line(std::format("{} = mk64(0x{:x}ull);", vreg(i.rd.num, false, true), pat));
            else wr_vec(i.rd, q ? std::format("V128{{0x{:x}ull, 0x{:x}ull}}", pat, pat) : std::format("V128{{0x{:x}ull, 0}}", pat));
            return;
        }
        // ----- compares with zero, which have no register second operand ------------------------------------------------
        case Op::Cmle: case Op::Cmlt: {
            const std::string a = in_vec(i.rn);
            out_vec(std::format("{}<{}>({}, {})", i.op == Op::Cmle ? "vcmge" : "vcmgt", S(esz), zero(), a), esz);
            return;
        }
        case Op::Abs: out_vec(std::format("vabs<{}>({})", S(esz), in_vec(i.rn)), esz); return;
        case Op::Neg: out_vec(std::format("vneg<{}>({})", U(esz), in_vec(i.rn)), esz); return;
        case Op::Cls: out_vec(std::format("vcls<{}>({})", S(esz), in_vec(i.rn)), esz); return;
        case Op::Clz: out_vec(std::format("vclz<{}>({})", U(esz), in_vec(i.rn)), esz); return;
        case Op::Cnt: out_vec(std::format("vcnt({})", in_vec(i.rn)), 8); return;
        case Op::Rbit: out_vec(std::format("vrbit8({})", in_vec(i.rn)), 8); return;
        case Op::Rev16: wr_vec(i.rd, std::format("vrev<{}, 2>({})", U(esz), rd_vec(i.rn))); return;
        case Op::Rev32: wr_vec(i.rd, std::format("vrev<{}, 4>({})", U(esz), rd_vec(i.rn))); return;
        case Op::Rev64: wr_vec(i.rd, std::format("vrev<{}, 8>({})", U(esz), rd_vec(i.rn))); return;
        case Op::Sqabs: case Op::Sqneg: out_vec(std::format("{}<{}>(c, {})", i.op == Op::Sqabs ? "vqabs" : "vqneg", S(esz), in_vec(i.rn)), esz); return;
        case Op::Suqadd: out_vec(std::format("vsqadd<{}>(c, {}, {})", S(esz), in_vec(i.rd), in_vec(i.rn)), esz); return;
        case Op::Usqadd: out_vec(std::format("vsqadd<{}>(c, {}, {})", U(esz), in_vec(i.rd), in_vec(i.rn)), esz); return;
        case Op::Pmul: wr_vec(i.rd, std::format("vpmul8({}, {})", rd_vec(i.rn), rd_vec(i.rm))); return;
        // ----- pairwise integer --------------------------------------------------------------------------------------------
        case Op::Addp:
            if (scalar) {  // ADDP Dd, Vn.2D
                line(std::format("{} = sc<u64>(vaddp<u64, 2>({}, {}));", vreg(i.rd.num, false, true), rd_vec(i.rn), rd_vec(i.rn)));
            } else {
                wr_vec(i.rd, std::format("vaddp<{}, {}>({}, {})", U(esz), a64::arr_lanes(i.rd.arr), rd_vec(i.rn), rd_vec(i.rm)));
            }
            return;
        case Op::Smaxp: case Op::Umaxp: case Op::Sminp: case Op::Uminp: {
            const bool sg = i.op == Op::Smaxp || i.op == Op::Sminp, mx = i.op == Op::Smaxp || i.op == Op::Umaxp;
            wr_vec(i.rd, std::format("{}<{}, {}>({}, {})", mx ? "vmaxp" : "vminp", sg ? S(esz) : U(esz), a64::arr_lanes(i.rd.arr), rd_vec(i.rn), rd_vec(i.rm)));
            return;
        }
        case Op::Saddlp: case Op::Uaddlp:
            wr_vec(i.rd, std::format("vaddlp<{}>({})", i.op == Op::Saddlp ? S(sesz) : U(sesz), rd_vec(i.rn)));
            return;
        case Op::Sadalp: case Op::Uadalp:
            wr_vec(i.rd, std::format("vadalp<{}>({}, {})", i.op == Op::Sadalp ? S(sesz) : U(sesz), rd_vec(i.rd), rd_vec(i.rn)));
            return;
        // ----- across lanes ------------------------------------------------------------------------------------------------------
        case Op::Addv: case Op::Smaxv: case Op::Umaxv: case Op::Sminv: case Op::Uminv: case Op::Saddlv: case Op::Uaddlv: {
            const u32 lanes = a64::arr_lanes(i.rn.arr);
            const bool sg = i.op == Op::Smaxv || i.op == Op::Sminv || i.op == Op::Saddlv;
            const std::string T = sg ? S(sesz) : U(sesz);
            const char* fn = i.op == Op::Addv ? "vaddv" : (i.op == Op::Smaxv || i.op == Op::Umaxv) ? "vmaxv" : (i.op == Op::Sminv || i.op == Op::Uminv) ? "vminv" : "vaddlv";
            line(std::format("{} = {}({}<{}, {}>({}));", vreg(i.rd.num, false, true), mk_name(reg_bits(i.rd)), fn, T, lanes, rd_vec(i.rn)));
            return;
        }
        case Op::Fmaxv: case Op::Fminv: case Op::Fmaxnmv: case Op::Fminnmv: {
            const int k = i.op == Op::Fmaxv ? 0 : i.op == Op::Fminv ? 1 : i.op == Op::Fmaxnmv ? 2 : 3;
            line(std::format("{} = mkf(fp_reduce4<{}, f32>(c, {}));", vreg(i.rd.num, false, true), k, rd_vec(i.rn)));
            return;
        }
        // ----- copies ----------------------------------------------------------------------------------------------------------------
        case Op::Dup:
            if (i.form == Form::GprToFp) wr_vec(i.rd, std::format("vdup_gpr<{}>({})", U(esz), rd_gpr64(i.rn)));
            else if (scalar) line(std::format("{} = {}(lane<{}>({}, {}));", vreg(i.rd.num, false, true), mk_name(esz), U(esz), vreg(i.rn.num, true, false), i.rn.idx));
            else wr_vec(i.rd, std::format("vdup<{}>({}, {})", U(esz), vreg(i.rn.num, true, false), i.rn.idx));
            return;
        case Op::Ins: {
            const std::string d = vreg(i.rd.num, true, true);
            const std::string T = U(i.size);
            if (i.form == Form::GprToFp) line(std::format("{} = vins<{}>({}, {}, {});", d, T, d, i.rd.idx, rd_gpr64(i.rn)));
            else line(std::format("{} = vins<{}>({}, {}, lane<{}>({}, {}));", d, T, d, i.rd.idx, T, vreg(i.rn.num, true, false), i.rn.idx));
            return;
        }
        case Op::Umov:
            wr_gpr(i.rd, std::format("lane<{}>({}, {})", U(i.size), vreg(i.rn.num, true, false), i.rn.idx));
            return;
        case Op::Smov:
            wr_gpr(i.rd, i.rd.wide() ? std::format("(u64)(s64)lane<{}>({}, {})", S(i.size), vreg(i.rn.num, true, false), i.rn.idx)
                                     : std::format("(u32)(s32)lane<{}>({}, {})", S(i.size), vreg(i.rn.num, true, false), i.rn.idx));
            return;
        case Op::Ext: wr_vec(i.rd, std::format("vext<{}>({}, {}, {})", q ? 16 : 8, rd_vec(i.rn), rd_vec(i.rm), i.imm)); return;
        case Op::Zip1: case Op::Zip2: case Op::Uzp1: case Op::Uzp2: case Op::Trn1: case Op::Trn2: {
            const char* fn = i.op == Op::Zip1 ? "vzip1" : i.op == Op::Zip2 ? "vzip2" : i.op == Op::Uzp1 ? "vuzp1" : i.op == Op::Uzp2 ? "vuzp2" : i.op == Op::Trn1 ? "vtrn1" : "vtrn2";
            wr_vec(i.rd, std::format("{}<{}, {}>({}, {})", fn, U(esz), a64::arr_lanes(i.rd.arr), rd_vec(i.rn), rd_vec(i.rm)));
            return;
        }
        case Op::Tbl: case Op::Tbx: {
            std::string t[4];
            for (u32 k = 0; k < 4; ++k) t[k] = k < i.nregs ? vreg((i.rn.num + k) & 31, true, false) : "V128{0, 0}";
            const bool ext = i.op == Op::Tbx;
            wr_vec(i.rd, std::format("vtbl<{}, {}>({}, {}, {}, {}, {}, {})", i.nregs, ext ? "true" : "false", ext ? rd_vec(i.rd) : "V128{0, 0}", rd_vec(i.rm), t[0], t[1], t[2], t[3]));
            return;
        }
        default: break;
    }
    emit_simd_shift(in);
}

// ---- shifts by immediate and the long, wide and narrow forms -------------------------------------------------------------

void FunctionEmitter::emit_simd_shift(const Inst& in) {
    const Insn& i = in.insn;
    const bool scalar = !is_vec(i.rd) && i.rd.kind != RegKind::None;
    const u32 esz = scalar ? reg_bits(i.rd) : a64::arr_element_bits(i.rd.arr);
    const u32 sesz = i.rn.kind == RegKind::V ? a64::arr_element_bits(i.rn.arr) : reg_bits(i.rn);
    auto in_vec = [&](const Reg& r) -> std::string { return is_vec(r) ? rd_vec(r) : std::format("{}({})", mk_name(reg_bits(r)), rd_fp(r)); };
    auto out_vec = [&](const std::string& expr, u32 lane_bits) {
        if (scalar) line(std::format("{} = sc<{}>({});", vreg(i.rd.num, false, true), U(lane_bits), expr));
        else wr_vec(i.rd, expr);
    };
    auto half = [&](const Reg& r) { return i.part2 ? std::format("hi64({})", vreg(r.num, true, false)) : std::format("m64({})", vreg(r.num, true, false)); };
    const s64 n = i.imm;
    switch (i.op) {
        case Op::Shl: out_vec(std::format("vshl_imm<{}>({}, {})", U(esz), in_vec(i.rn), n), esz); return;
        case Op::Sshr: out_vec(std::format("vshr<{}>({}, {})", S(esz), in_vec(i.rn), n), esz); return;
        case Op::Ushr: out_vec(std::format("vshr<{}>({}, {})", U(esz), in_vec(i.rn), n), esz); return;
        case Op::Ssra: out_vec(std::format("vsra<{}>({}, {}, {})", S(esz), in_vec(i.rd), in_vec(i.rn), n), esz); return;
        case Op::Usra: out_vec(std::format("vsra<{}>({}, {}, {})", U(esz), in_vec(i.rd), in_vec(i.rn), n), esz); return;
        case Op::Srshr: out_vec(std::format("vrshr<{}>({}, {})", S(esz), in_vec(i.rn), n), esz); return;
        case Op::Urshr: out_vec(std::format("vrshr<{}>({}, {})", U(esz), in_vec(i.rn), n), esz); return;
        case Op::Srsra: out_vec(std::format("vrsra<{}>({}, {}, {})", S(esz), in_vec(i.rd), in_vec(i.rn), n), esz); return;
        case Op::Ursra: out_vec(std::format("vrsra<{}>({}, {}, {})", U(esz), in_vec(i.rd), in_vec(i.rn), n), esz); return;
        case Op::Sri: out_vec(std::format("vsri<{}>({}, {}, {})", U(esz), in_vec(i.rd), in_vec(i.rn), n), esz); return;
        case Op::Sli: out_vec(std::format("vsli<{}>({}, {}, {})", U(esz), in_vec(i.rd), in_vec(i.rn), n), esz); return;
        case Op::Sqshl: out_vec(std::format("vqshl_imm<{}>(c, {}, {})", S(esz), in_vec(i.rn), n), esz); return;
        case Op::Uqshl: out_vec(std::format("vqshl_imm<{}>(c, {}, {})", U(esz), in_vec(i.rn), n), esz); return;
        case Op::Sqshlu: out_vec(std::format("vqshlu<{}>(c, {}, {})", S(esz), in_vec(i.rn), n), esz); return;
        case Op::Sshll: wr_vec(i.rd, std::format("vshll<{}>({}, {})", S(sesz), half(i.rn), n)); return;
        case Op::Ushll: wr_vec(i.rd, std::format("vshll<{}>({}, {})", U(sesz), half(i.rn), n)); return;
        case Op::Shll: wr_vec(i.rd, std::format("vshll<{}>({}, {})", U(sesz), half(i.rn), n)); return;
        // narrowing shifts right: the narrow result fills the low half, or the upper half for the "2" forms
        case Op::Shrn: case Op::Rshrn: case Op::Sqshrn: case Op::Uqshrn: case Op::Sqshrun: case Op::Sqrshrun: case Op::Sqrshrn: case Op::Uqrshrn: {
            const bool is_signed_src = i.op == Op::Sqshrn || i.op == Op::Sqshrun || i.op == Op::Sqrshrun || i.op == Op::Sqrshrn;
            const bool unsigned_dst = i.op == Op::Sqshrun || i.op == Op::Sqrshrun || i.op == Op::Uqshrn || i.op == Op::Uqrshrn;
            const bool round = i.op == Op::Rshrn || i.op == Op::Sqrshrun || i.op == Op::Sqrshrn || i.op == Op::Uqrshrn;
            const bool sat = !(i.op == Op::Shrn || i.op == Op::Rshrn);
            const u32 wb = sesz, nb = wb / 2;
            const std::string W = is_signed_src ? S(wb) : U(wb);
            const std::string Dst = (unsigned_dst || !sat) ? U(nb) : S(nb);
            const std::string r = std::format("vnshr<{}, {}, {}, {}>(c, {}, {})", W, Dst, round ? "true" : "false", sat ? "true" : "false", in_vec(i.rn), n);
            if (scalar) line(std::format("{} = sc<{}>({});", vreg(i.rd.num, false, true), U(nb), r));  // SQSHRN Hd, Sn and friends: lane 0 only
            else if (i.part2) line(std::format("{} = ins_hi64({}, {});", vreg(i.rd.num, true, true), vreg(i.rd.num, true, false), r));
            else line(std::format("{} = {};", vreg(i.rd.num, false, true), r));
            return;
        }
        // narrowing moves
        case Op::Xtn: case Op::Sqxtn: case Op::Uqxtn: case Op::Sqxtun: {
            const u32 wb = scalar ? reg_bits(i.rn) : sesz;
            const bool src_signed = i.op == Op::Sqxtn || i.op == Op::Sqxtun;
            const bool dst_signed = i.op == Op::Sqxtn;
            const std::string W = src_signed ? S(wb) : U(wb);
            std::string r;
            if (i.op == Op::Xtn) r = std::format("vxtn<{}>({})", U(wb), rd_vec(i.rn));
            else r = std::format("vqxtn<{}, {}>(c, {})", W, dst_signed ? S(wb / 2) : U(wb / 2), scalar ? std::format("{}({})", mk_name(wb), rd_fp(i.rn)) : rd_vec(i.rn));
            if (scalar) line(std::format("{} = sc<{}>({});", vreg(i.rd.num, false, true), U(wb / 2), r));
            else if (i.part2) line(std::format("{} = ins_hi64({}, {});", vreg(i.rd.num, true, true), vreg(i.rd.num, true, false), r));
            else line(std::format("{} = {};", vreg(i.rd.num, false, true), r));
            return;
        }
        // three different: long, wide and narrow
        case Op::Saddl: case Op::Uaddl: case Op::Ssubl: case Op::Usubl: case Op::Smull: case Op::Umull: case Op::Sabdl: case Op::Uabdl:
        case Op::Smlal: case Op::Umlal: case Op::Smlsl: case Op::Umlsl: case Op::Sabal: case Op::Uabal: {
            const bool sg = i.op == Op::Saddl || i.op == Op::Ssubl || i.op == Op::Smull || i.op == Op::Sabdl || i.op == Op::Smlal || i.op == Op::Smlsl || i.op == Op::Sabal;
            const std::string T = sg ? S(sesz) : U(sesz);
            const char* fn;
            bool acc = false;
            switch (i.op) {
                case Op::Saddl: case Op::Uaddl: fn = "vaddl"; break;
                case Op::Ssubl: case Op::Usubl: fn = "vsubl"; break;
                case Op::Smull: case Op::Umull: fn = "vmull"; break;
                case Op::Sabdl: case Op::Uabdl: fn = "vabdl"; break;
                case Op::Smlal: case Op::Umlal: fn = "vmlal"; acc = true; break;
                case Op::Smlsl: case Op::Umlsl: fn = "vmlsl"; acc = true; break;
                default: fn = "vabal"; acc = true; break;
            }
            const std::string second = i.form == Form::Element ? std::format("vdup<{}>({}, {})", U(sesz), vreg(i.rm.num, true, false), i.rm.idx) : half(i.rm);
            wr_vec(i.rd, std::format("{}<{}>({}{}, {})", fn, T, acc ? rd_vec(i.rd) + ", " : "", half(i.rn), second));
            return;
        }
        case Op::Saddw: case Op::Uaddw: case Op::Ssubw: case Op::Usubw: {
            const bool sg = i.op == Op::Saddw || i.op == Op::Ssubw;
            const bool add = i.op == Op::Saddw || i.op == Op::Uaddw;
            const u32 nb = a64::arr_element_bits(i.rm.arr);
            wr_vec(i.rd, std::format("{}<{}>({}, {})", add ? "vaddw" : "vsubw", sg ? S(nb) : U(nb), rd_vec(i.rn), half(i.rm)));
            return;
        }
        case Op::Addhn: case Op::Raddhn: case Op::Subhn: case Op::Rsubhn: {
            const u32 wb = sesz;
            const bool sub = i.op == Op::Subhn || i.op == Op::Rsubhn, round = i.op == Op::Raddhn || i.op == Op::Rsubhn;
            const std::string r = std::format("vaddhn<{}, {}, {}>({}, {})", U(wb), sub ? "true" : "false", round ? "true" : "false", rd_vec(i.rn), rd_vec(i.rm));
            if (i.part2) line(std::format("{} = ins_hi64({}, {});", vreg(i.rd.num, true, true), vreg(i.rd.num, true, false), r));
            else line(std::format("{} = {};", vreg(i.rd.num, false, true), r));
            return;
        }
        case Op::Sqdmull: case Op::Sqdmlal: case Op::Sqdmlsl: {
            const int acc = i.op == Op::Sqdmull ? 0 : i.op == Op::Sqdmlal ? 1 : -1;
            const u32 nb = scalar ? reg_bits(i.rn) : sesz;
            if (scalar) {  // SQDMULL Sd, Hn, Hm: scalar operands in lane 0
                const std::string a = std::format("{}({})", mk_name(nb), rd_fp(i.rn));
                const std::string b = i.form == Form::Element ? std::format("vdup<{}>({}, {})", U(nb), vreg(i.rm.num, true, false), i.rm.idx)
                                                              : std::format("{}({})", mk_name(nb), rd_fp(i.rm));
                const std::string accv = acc != 0 ? std::format("{}({})", mk_name(nb * 2), rd_fp(i.rd)) : "V128{0, 0}";
                line(std::format("{} = sc<{}>(vqdmull<{}, {}>(c, {}, {}, {}));", vreg(i.rd.num, acc != 0, true), U(nb * 2), S(nb), acc, accv, a, b));
            } else {
                const std::string b = i.form == Form::Element ? std::format("vdup<{}>({}, {})", U(nb), vreg(i.rm.num, true, false), i.rm.idx) : half(i.rm);
                wr_vec(i.rd, std::format("vqdmull<{}, {}>(c, {}, {}, {})", S(nb), acc, acc != 0 ? rd_vec(i.rd) : "V128{0, 0}", half(i.rn), b));
            }
            return;
        }
        case Op::Pmull:
            if (i.rd.arr == Arr::Q1) {
                wr_vec(i.rd, i.part2 ? std::format("guest_pmull64(hi64({}), hi64({}))", vreg(i.rn.num, true, false), vreg(i.rm.num, true, false))
                                     : std::format("guest_pmull64({}, {})", vreg(i.rn.num, true, false), vreg(i.rm.num, true, false)));
            } else {
                wr_vec(i.rd, std::format("vpmull8({}, {})", half(i.rn), half(i.rm)));
            }
            return;
        default: break;
    }
    emit_simd_float(in);
}

// ---- floating point lanes ----------------------------------------------------------------------------------------------------------

void FunctionEmitter::emit_simd_float(const Inst& in) {
    const Insn& i = in.insn;
    const bool scalar = !is_vec(i.rd) && i.rd.kind != RegKind::None;
    const u32 bits = scalar ? reg_bits(i.rd) : a64::arr_element_bits(i.rd.arr);  // 32 or 64
    const std::string Fp = F(bits);
    auto sfp = [&](const Reg& r) { return std::format("{}({})", bits == 64 ? "rf64" : "rf32", vreg(r.num, true, false)); };
    auto wsf = [&](const std::string& expr) { line(std::format("{} = mkf({});", vreg(i.rd.num, false, true), expr)); };
    // Mask result of a scalar compare: all ones or zero in a lane of `bits` bits.
    auto wmask = [&](const std::string& cond) { line(std::format("{} = {}({} ? ~({})0 : 0);", vreg(i.rd.num, false, true), mk_name(bits), cond, U(bits))); };
    auto wv = [&](const std::string& expr) { wr_vec(i.rd, expr); };
    const bool elem = i.form == Form::Element;
    // Operands of the vector forms.
    auto vn = [&]() { return rd_vec(i.rn); };
    auto vm = [&]() {
        if (!elem) return rd_vec(i.rm);
        const std::string v = std::format("vdup<{}>({}, {})", U(bits), vreg(i.rm.num, true, false), i.rm.idx);
        return a64::arr_bits(i.rd.arr) == 64 ? "m64(" + v + ")" : v;
    };
    // The scalar second operand of a by-element scalar form.
    auto sm = [&]() { return elem ? std::format("fv(lane<{}>({}, {}))", U(bits), vreg(i.rm.num, true, false), i.rm.idx) : sfp(i.rm); };
    const u32 lanes = scalar ? 1 : a64::arr_lanes(i.rd.arr);

    switch (i.op) {
        case Op::Fadd: case Op::Fsub: case Op::Fdiv: {
            const char* fn = i.op == Op::Fadd ? "vfadd" : i.op == Op::Fsub ? "vfsub" : "vfdiv";
            const auto operand = i.op == Op::Fdiv && bits == 32 && lanes == 2
                ? std::format("({} | V128{{0, 0x3f8000003f800000ull}})", vm()) : vm();
            wv(std::format("{}<{}>(c, {}, {})", fn, Fp, vn(), operand));
            return;
        }
        case Op::Fmax: case Op::Fmin: case Op::Fmaxnm: case Op::Fminnm: {
            const char* fn = i.op == Op::Fmax ? "vfmax" : i.op == Op::Fmin ? "vfmin" : i.op == Op::Fmaxnm ? "vfmaxnm" : "vfminnm";
            wv(std::format("{}<{}>(c, {}, {})", fn, Fp, vn(), vm()));
            return;
        }
        default: break;
    }
    switch (i.op) {
        case Op::Fmla: case Op::Fmls:
            if (scalar) {
                const bool neg = i.op == Op::Fmls;
                wsf(std::format("fmuladd(c, {}, {}, {})", neg ? "fneg(" + sfp(i.rn) + ")" : sfp(i.rn), sm(), sfp(i.rd)));
            } else {
                wv(std::format("{}<{}>(c, {}, {}, {})", i.op == Op::Fmla ? "vfmla" : "vfmls", Fp, rd_vec(i.rd), vn(), vm()));
            }
            return;
        case Op::Fmul:  // by element
            if (scalar) wsf(std::format("fmul(c, {}, {})", sfp(i.rn), sm()));
            else wv(std::format("vfmul<{}>(c, {}, {})", Fp, vn(), vm()));
            return;
        case Op::Fmulx:
            if (scalar) wsf(std::format("fmulx(c, {}, {})", sfp(i.rn), sm()));
            else wv(std::format("vfmulx<{}>(c, {}, {})", Fp, vn(), vm()));
            return;
        case Op::Fabd:
            if (scalar) wsf(std::format("fabsv(fsub(c, {}, {}))", sfp(i.rn), sfp(i.rm)));
            else wv(std::format("vfabd<{}>(c, {}, {})", Fp, vn(), vm()));
            return;
        case Op::Frecps: case Op::Frsqrts: {
            const bool rs = i.op == Op::Frsqrts;
            if (scalar) wsf(std::format("{}(c, {}, {})", rs ? "frsqrts" : "frecps", sfp(i.rn), sfp(i.rm)));
            else wv(std::format("{}<{}>(c, {}, {})", rs ? "vfrsqrts" : "vfrecps", Fp, vn(), vm()));
            return;
        }
        case Op::Frecpe: case Op::Frsqrte: case Op::Frecpx: {
            const char* sfn = i.op == Op::Frecpe ? "frecpe" : i.op == Op::Frsqrte ? "frsqrte" : "frecpx";
            if (scalar) wsf(std::format("{}(c, {})", sfn, sfp(i.rn)));
            else wv(std::format("{}<{}, {}>(c, {})", i.op == Op::Frecpe ? "vfrecpe" : "vfrsqrte", Fp, lanes, vn()));
            return;
        }
        case Op::Urecpe: wv(std::format("vurecpe({})", vn())); return;
        case Op::Ursqrte: wv(std::format("vursqrte({})", vn())); return;
        case Op::Fabs: wv(std::format("vfabs<{}>({})", Fp, vn())); return;
        case Op::Fneg: wv(std::format("vfneg<{}>({})", Fp, vn())); return;
        case Op::Fsqrt: wv(std::format("vfsqrt<{}>(c, {})", Fp, vn())); return;
        case Op::Frintn: case Op::Frintp: case Op::Frintm: case Op::Frintz: case Op::Frinta: case Op::Frintx: case Op::Frinti: {
            const int mode = i.op == Op::Frintx ? 6 : i.op == Op::Frinti ? 5 : round_mode(i.op);
            wv(std::format("vfrint<{}, {}>(c, {})", mode, Fp, vn()));
            return;
        }
        // compares: lanes become all ones or zero
        case Op::Fcmeq: case Op::Fcmge: case Op::Fcmgt: case Op::Fcmle: case Op::Fcmlt: case Op::Facge: case Op::Facgt: {
            const bool zero = i.form == Form::Zero;
            if (scalar) {
                const std::string a = sfp(i.rn), b = zero ? std::format("({})0.0", Fp) : sfp(i.rm);
                std::string cond;
                switch (i.op) {
                    case Op::Fcmeq: cond = std::format("{} == {}", a, b); break;
                    case Op::Fcmge: cond = std::format("{} >= {}", a, b); break;
                    case Op::Fcmgt: cond = std::format("{} > {}", a, b); break;
                    case Op::Fcmle: cond = std::format("{} <= {}", a, b); break;
                    case Op::Fcmlt: cond = std::format("{} < {}", a, b); break;
                    case Op::Facge: cond = std::format("fabsv({}) >= fabsv({})", a, b); break;
                    default: cond = std::format("fabsv({}) > fabsv({})", a, b); break;
                }
                wmask(cond);
            } else {
                const std::string a = vn(), b = zero ? std::string("V128{0, 0}") : rd_vec(i.rm);
                switch (i.op) {
                    case Op::Fcmeq: wv(std::format("vfcmeq<{}>({}, {})", Fp, a, b)); break;
                    case Op::Fcmge: wv(std::format("vfcmge<{}>({}, {})", Fp, a, b)); break;
                    case Op::Fcmgt: wv(std::format("vfcmgt<{}>({}, {})", Fp, a, b)); break;
                    case Op::Fcmle: wv(std::format("vfcmge<{}>({}, {})", Fp, b, a)); break;
                    case Op::Fcmlt: wv(std::format("vfcmgt<{}>({}, {})", Fp, b, a)); break;
                    case Op::Facge: wv(std::format("vfacge<{}>({}, {})", Fp, a, b)); break;
                    default: wv(std::format("vfacgt<{}>({}, {})", Fp, a, b)); break;
                }
            }
            return;
        }
        // pairwise
        case Op::Faddp: case Op::Fmaxp: case Op::Fminp: case Op::Fmaxnmp: case Op::Fminnmp: {
            const char* fn = i.op == Op::Faddp ? "vfaddp" : i.op == Op::Fmaxp ? "vfmaxp" : i.op == Op::Fminp ? "vfminp" : i.op == Op::Fmaxnmp ? "vfmaxnmp" : "vfminnmp";
            if (scalar) {  // FADDP Sd, Vn.2S: the pair of lane 0 and 1
                const u32 sb = a64::arr_element_bits(i.rn.arr);
                line(std::format("{} = sc<{}>({}<{}, 2>(c, {}, {}));", vreg(i.rd.num, false, true), U(sb), fn, F(sb), rd_vec(i.rn), rd_vec(i.rn)));
            } else {
                wv(std::format("{}<{}, {}>(c, {}, {})", fn, Fp, lanes, vn(), rd_vec(i.rm)));
            }
            return;
        }
        // conversions between integer and float lanes
        case Op::Scvtf: case Op::Ucvtf: {
            const bool sg = i.op == Op::Scvtf;
            const u32 fbits = i.form == Form::FixedPoint ? static_cast<u32>(i.imm) : 0;
            wv(std::format("vint_cvtf<{}, {}>({}, {})", Fp, sg ? S(bits) : U(bits), vn(), fbits));
            return;
        }
        case Op::Fcvtns: case Op::Fcvtnu: case Op::Fcvtps: case Op::Fcvtpu: case Op::Fcvtms: case Op::Fcvtmu: case Op::Fcvtzs: case Op::Fcvtzu:
        case Op::Fcvtas: case Op::Fcvtau: {
            const bool un = cvt_unsigned(i.op);
            const u32 fbits = i.form == Form::FixedPoint ? static_cast<u32>(i.imm) : 0;
            wv(std::format("vfcvt_int<{}, {}, {}>(c, {}, {})", un ? U(bits) : S(bits), round_mode(i.op), Fp, vn(), fbits));
            return;
        }
        case Op::Fcvtn: case Op::Fcvtxn: {
            const bool half_dst = i.rd.arr == Arr::H4 || i.rd.arr == Arr::H8;
            std::string r;
            if (i.op == Op::Fcvtxn) r = std::format("vfcvtxn(c, {})", scalar ? std::format("mk64({})", rd_fp(i.rn)) : rd_vec(i.rn));
            else r = half_dst ? std::format("vfcvtn_f32_f16(c, {})", rd_vec(i.rn)) : std::format("vfcvtn_f64_f32(c, {})", rd_vec(i.rn));
            if (scalar) line(std::format("{} = sc<u32>({});", vreg(i.rd.num, false, true), r));  // FCVTXN Sd, Dn
            else if (i.part2) line(std::format("{} = ins_hi64({}, {});", vreg(i.rd.num, true, true), vreg(i.rd.num, true, false), r));
            else line(std::format("{} = {};", vreg(i.rd.num, false, true), r));
            return;
        }
        case Op::Fcvtl: {
            const bool half_src = i.rn.arr == Arr::H4 || i.rn.arr == Arr::H8;
            const std::string src = i.part2 ? std::format("hi64({})", vreg(i.rn.num, true, false)) : std::format("m64({})", vreg(i.rn.num, true, false));
            wv(std::format("{}({}, {})", half_src ? "vfcvtl_f16_f32" : "vfcvtl_f32_f64", "c", src));
            return;
        }
        default: break;
    }
    emit_unsupported(in, "simd");
}

}  // namespace ttyd::emit
