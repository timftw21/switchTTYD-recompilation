#pragma once
// AArch64 (A64) instruction decoder.
//
// decode() turns one 32-bit instruction word into a flat Insn that holds everything the
// C++ emitter needs: the base instruction (named as in the Arm Architecture Reference
// Manual, DDI 0487, never a disassembler alias such as MOV or CMP), operand sizes,
// registers (with the zero-register versus stack-pointer distinction made explicit),
// fully decoded immediates, shifts, extends, conditions, addressing modes and the
// architecture feature the encoding belongs to.
//
// Words that are not an allocated instruction of ARMv8.0-A (plus the ARMv8.1 LSE atomics)
// decode to Op::Invalid. Nothing is guessed: later extensions that are not implemented
// (pointer authentication, SVE, FP16 arithmetic, dot product, ...) are Invalid too.
//
// ttyd-tool decode-check verifies this decoder against LLVM for every word of every module.

#include <string>

#include "common/bytes.h"

namespace ttyd::a64 {

// Architecture feature an encoding needs. Everything except Lse is part of ARMv8.0-A
// as implemented by the Cortex-A57; Lse (ARMv8.1) is decoded so that the SDK's atomic
// alternates are recognised, but the Switch CPU cannot execute it.
enum class Feature : u8 { Base, Fp, AdvSimd, Crc32, Aes, Sha1, Sha256, Pmull64, Lse };

// One enumerator per base instruction. The decoder fills Insn::form where one mnemonic
// has several encodings with different operand shapes. See each group for the fields used.
//
// (Name, lower-case mnemonic as in the Arm ARM)
#define TTYD_A64_OPS(X)                                                                           \
    X(Invalid, "invalid")                                                                         \
    /* Data processing, immediate and register (integer) */                                       \
    X(Adr, "adr") X(Adrp, "adrp")                                                                 \
    X(Add, "add") X(Sub, "sub") X(Adc, "adc") X(Sbc, "sbc")                                       \
    X(And, "and") X(Orr, "orr") X(Eor, "eor") X(Bic, "bic") X(Orn, "orn") X(Eon, "eon")           \
    X(Movn, "movn") X(Movz, "movz") X(Movk, "movk")                                               \
    X(Sbfm, "sbfm") X(Bfm, "bfm") X(Ubfm, "ubfm") X(Extr, "extr")                                 \
    X(Lslv, "lslv") X(Lsrv, "lsrv") X(Asrv, "asrv") X(Rorv, "rorv")                               \
    X(Madd, "madd") X(Msub, "msub") X(Smaddl, "smaddl") X(Smsubl, "smsubl")                       \
    X(Umaddl, "umaddl") X(Umsubl, "umsubl") X(Smulh, "smulh") X(Umulh, "umulh")                   \
    X(Udiv, "udiv") X(Sdiv, "sdiv")                                                               \
    X(Rbit, "rbit") X(Rev16, "rev16") X(Rev, "rev") X(Rev32, "rev32") X(Clz, "clz") X(Cls, "cls") \
    X(Csel, "csel") X(Csinc, "csinc") X(Csinv, "csinv") X(Csneg, "csneg")                         \
    X(Ccmp, "ccmp") X(Ccmn, "ccmn") X(Crc32, "crc32") X(Crc32c, "crc32c")                        \
    /* Branches, exceptions, system */                                                            \
    X(B, "b") X(Bl, "bl") X(BCond, "b.cond") X(Cbz, "cbz") X(Cbnz, "cbnz")                        \
    X(Tbz, "tbz") X(Tbnz, "tbnz") X(Br, "br") X(Blr, "blr") X(Ret, "ret")                         \
    X(Eret, "eret") X(Drps, "drps")                                                               \
    X(Svc, "svc") X(Hvc, "hvc") X(Smc, "smc") X(Brk, "brk") X(Hlt, "hlt")                         \
    X(Dcps1, "dcps1") X(Dcps2, "dcps2") X(Dcps3, "dcps3") X(Udf, "udf")                           \
    X(Hint, "hint") X(Clrex, "clrex") X(Dsb, "dsb") X(Dmb, "dmb") X(Isb, "isb")                   \
    X(MsrImm, "msr") X(Sys, "sys") X(Sysl, "sysl") X(Mrs, "mrs") X(Msr, "msr")                    \
    /* Loads and stores */                                                                        \
    X(Ldr, "ldr") X(Str, "str") X(Ldp, "ldp") X(Stp, "stp") X(Prfm, "prfm")                       \
    X(Ldxr, "ldxr") X(Stxr, "stxr") X(Ldxp, "ldxp") X(Stxp, "stxp") X(Ldar, "ldar")               \
    X(Stlr, "stlr")                                                                               \
    X(Ldadd, "ldadd") X(Ldclr, "ldclr") X(Ldeor, "ldeor") X(Ldset, "ldset")                       \
    X(Ldsmax, "ldsmax") X(Ldsmin, "ldsmin") X(Ldumax, "ldumax") X(Ldumin, "ldumin")               \
    X(Swp, "swp") X(Cas, "cas") X(Casp, "casp")                                                   \
    X(Ld1, "ld1") X(Ld2, "ld2") X(Ld3, "ld3") X(Ld4, "ld4")                                       \
    X(St1, "st1") X(St2, "st2") X(St3, "st3") X(St4, "st4")                                       \
    X(Ld1r, "ld1r") X(Ld2r, "ld2r") X(Ld3r, "ld3r") X(Ld4r, "ld4r")                               \
    /* Floating point (scalar) */                                                                 \
    X(Fmov, "fmov") X(Fabs, "fabs") X(Fneg, "fneg") X(Fsqrt, "fsqrt") X(Fcvt, "fcvt")             \
    X(Frintn, "frintn") X(Frintp, "frintp") X(Frintm, "frintm") X(Frintz, "frintz")               \
    X(Frinta, "frinta") X(Frintx, "frintx") X(Frinti, "frinti")                                   \
    X(Fadd, "fadd") X(Fsub, "fsub") X(Fmul, "fmul") X(Fdiv, "fdiv") X(Fmax, "fmax")               \
    X(Fmin, "fmin") X(Fmaxnm, "fmaxnm") X(Fminnm, "fminnm") X(Fnmul, "fnmul")                     \
    X(Fmadd, "fmadd") X(Fmsub, "fmsub") X(Fnmadd, "fnmadd") X(Fnmsub, "fnmsub")                   \
    X(Fcmp, "fcmp") X(Fcmpe, "fcmpe") X(Fccmp, "fccmp") X(Fccmpe, "fccmpe") X(Fcsel, "fcsel")     \
    X(Scvtf, "scvtf") X(Ucvtf, "ucvtf")                                                           \
    X(Fcvtns, "fcvtns") X(Fcvtnu, "fcvtnu") X(Fcvtms, "fcvtms") X(Fcvtmu, "fcvtmu")               \
    X(Fcvtps, "fcvtps") X(Fcvtpu, "fcvtpu") X(Fcvtzs, "fcvtzs") X(Fcvtzu, "fcvtzu")               \
    X(Fcvtas, "fcvtas") X(Fcvtau, "fcvtau")                                                       \
    /* Advanced SIMD (vector and scalar) */                                                       \
    X(Shadd, "shadd") X(Uhadd, "uhadd") X(Sqadd, "sqadd") X(Uqadd, "uqadd")                       \
    X(Srhadd, "srhadd") X(Urhadd, "urhadd") X(Bsl, "bsl") X(Bit, "bit") X(Bif, "bif")             \
    X(Shsub, "shsub") X(Uhsub, "uhsub") X(Sqsub, "sqsub") X(Uqsub, "uqsub")                       \
    X(Cmgt, "cmgt") X(Cmhi, "cmhi") X(Cmge, "cmge") X(Cmhs, "cmhs") X(Cmeq, "cmeq")               \
    X(Cmle, "cmle") X(Cmlt, "cmlt") X(Cmtst, "cmtst")                                             \
    X(Sshl, "sshl") X(Ushl, "ushl") X(Sqshl, "sqshl") X(Uqshl, "uqshl")                           \
    X(Srshl, "srshl") X(Urshl, "urshl") X(Sqrshl, "sqrshl") X(Uqrshl, "uqrshl")                   \
    X(Smax, "smax") X(Umax, "umax") X(Smin, "smin") X(Umin, "umin")                               \
    X(Sabd, "sabd") X(Uabd, "uabd") X(Saba, "saba") X(Uaba, "uaba")                               \
    X(Mla, "mla") X(Mls, "mls") X(Mul, "mul") X(Pmul, "pmul")                                     \
    X(Smaxp, "smaxp") X(Umaxp, "umaxp") X(Sminp, "sminp") X(Uminp, "uminp")                       \
    X(Sqdmulh, "sqdmulh") X(Sqrdmulh, "sqrdmulh") X(Addp, "addp")                                 \
    X(Fmaxnmp, "fmaxnmp") X(Fminnmp, "fminnmp") X(Fmla, "fmla") X(Fmls, "fmls")                   \
    X(Faddp, "faddp") X(Fabd, "fabd") X(Fmulx, "fmulx") X(Fcmeq, "fcmeq") X(Fcmge, "fcmge")       \
    X(Fcmgt, "fcmgt") X(Fcmle, "fcmle") X(Fcmlt, "fcmlt") X(Facge, "facge") X(Facgt, "facgt")     \
    X(Fmaxp, "fmaxp") X(Fminp, "fminp") X(Frecps, "frecps") X(Frsqrts, "frsqrts")                 \
    X(Saddl, "saddl") X(Uaddl, "uaddl") X(Saddw, "saddw") X(Uaddw, "uaddw")                       \
    X(Ssubl, "ssubl") X(Usubl, "usubl") X(Ssubw, "ssubw") X(Usubw, "usubw")                       \
    X(Addhn, "addhn") X(Raddhn, "raddhn") X(Subhn, "subhn") X(Rsubhn, "rsubhn")                   \
    X(Sabal, "sabal") X(Uabal, "uabal") X(Sabdl, "sabdl") X(Uabdl, "uabdl")                       \
    X(Smlal, "smlal") X(Umlal, "umlal") X(Smlsl, "smlsl") X(Umlsl, "umlsl")                       \
    X(Smull, "smull") X(Umull, "umull") X(Sqdmlal, "sqdmlal") X(Sqdmlsl, "sqdmlsl")               \
    X(Sqdmull, "sqdmull") X(Pmull, "pmull")                                                       \
    X(Rev64, "rev64") X(Saddlp, "saddlp") X(Uaddlp, "uaddlp") X(Suqadd, "suqadd")                 \
    X(Usqadd, "usqadd") X(Cnt, "cnt") X(Not, "not") X(Sadalp, "sadalp") X(Uadalp, "uadalp")       \
    X(Sqabs, "sqabs") X(Sqneg, "sqneg") X(Abs, "abs") X(Neg, "neg")                               \
    X(Xtn, "xtn") X(Sqxtn, "sqxtn") X(Uqxtn, "uqxtn") X(Sqxtun, "sqxtun") X(Shll, "shll")         \
    X(Fcvtn, "fcvtn") X(Fcvtl, "fcvtl") X(Fcvtxn, "fcvtxn")                                       \
    X(Urecpe, "urecpe") X(Ursqrte, "ursqrte") X(Frecpe, "frecpe") X(Frsqrte, "frsqrte")           \
    X(Frecpx, "frecpx")                                                                           \
    X(Saddlv, "saddlv") X(Uaddlv, "uaddlv") X(Smaxv, "smaxv") X(Umaxv, "umaxv")                   \
    X(Sminv, "sminv") X(Uminv, "uminv") X(Addv, "addv") X(Fmaxnmv, "fmaxnmv")                     \
    X(Fminnmv, "fminnmv") X(Fmaxv, "fmaxv") X(Fminv, "fminv")                                     \
    X(Dup, "dup") X(Smov, "smov") X(Umov, "umov") X(Ins, "ins") X(Ext, "ext")                     \
    X(Uzp1, "uzp1") X(Uzp2, "uzp2") X(Trn1, "trn1") X(Trn2, "trn2") X(Zip1, "zip1")               \
    X(Zip2, "zip2") X(Tbl, "tbl") X(Tbx, "tbx")                                                   \
    X(Movi, "movi") X(Mvni, "mvni")                                                               \
    X(Sshr, "sshr") X(Ushr, "ushr") X(Ssra, "ssra") X(Usra, "usra") X(Srshr, "srshr")             \
    X(Urshr, "urshr") X(Srsra, "srsra") X(Ursra, "ursra") X(Sri, "sri") X(Shl, "shl")             \
    X(Sli, "sli") X(Sqshlu, "sqshlu") X(Shrn, "shrn") X(Sqshrun, "sqshrun") X(Rshrn, "rshrn")     \
    X(Sqrshrun, "sqrshrun") X(Sqshrn, "sqshrn") X(Uqshrn, "uqshrn") X(Sqrshrn, "sqrshrn")         \
    X(Uqrshrn, "uqrshrn") X(Sshll, "sshll") X(Ushll, "ushll")                                     \
    X(Aese, "aese") X(Aesd, "aesd") X(Aesmc, "aesmc") X(Aesimc, "aesimc")                         \
    X(Sha1c, "sha1c") X(Sha1p, "sha1p") X(Sha1m, "sha1m") X(Sha1h, "sha1h")                       \
    X(Sha1su0, "sha1su0") X(Sha1su1, "sha1su1") X(Sha256h, "sha256h") X(Sha256h2, "sha256h2")     \
    X(Sha256su0, "sha256su0") X(Sha256su1, "sha256su1")

enum class Op : u16 {
#define TTYD_A64_ENUM(name, text) name,
    TTYD_A64_OPS(TTYD_A64_ENUM)
#undef TTYD_A64_ENUM
        Count
};

// Operand shape, for mnemonics with several encodings. None when there is only one.
// Whether an instruction is the integer, scalar SIMD&FP or vector form follows from the
// register kinds (W/X, B/H/S/D/Q, V); the same Op serves all of them (ADD, AND, FADD, ...).
enum class Form : u8 {
    None,
    Imm,       // last source is an immediate: ADD, SUB, AND, ORR, EOR, CCMP, CCMN (integer); SIMD shifts,
               // SHLL, EXT (imm = shift amount or byte index)
    Shifted,   // shifted register (ADD, SUB, AND, ORR, EOR, BIC, ORN, EON)
    Extended,  // extended register (ADD, SUB)
    Reg,       // plain registers: CCMP/CCMN, FCMP, FCCMP and the SIMD/FP register-register forms
    Zero,      // compare with zero: FCMP/FCMPE #0.0, CMEQ/CMGT/... #0, FCMEQ/... #0.0
    Element,   // SIMD "by element": rm (or, for DUP and INS, rn) names a vector element via Reg::idx
    VecImm,    // AdvSIMD modified immediate (MOVI, MVNI, ORR, BIC, FMOV): bits = AdvSIMDExpandImm
    Imm8,      // FMOV (scalar immediate): imm2 = imm8, bits = the IEEE pattern of the immediate
    FpToGpr,   // FMOV, SMOV, UMOV: rd is a general register
    GprToFp,   // FMOV, INS, DUP: rn is a general register
    FixedPoint // SCVTF, UCVTF, FCVTZS, FCVTZU with fractional bits in imm (1..64)
};

// A general or SIMD&FP register operand.
//  W/X      32/64-bit general register; number 31 is WZR/XZR
//  Wsp/Xsp  32/64-bit general register; number 31 is WSP/SP
//  B,H,S,D,Q  scalar SIMD&FP register of 8/16/32/64/128 bits
//  V        vector register, with the arrangement in `arr` (and the element in `idx`)
enum class RegKind : u8 { None, W, X, Wsp, Xsp, B, H, S, D, Q, V };

// Vector arrangement. The element forms (B, H, S, D) name an element of a vector
// register, as in "v1.s[2]" (see Reg::idx).
enum class Arr : u8 { None, B8, B16, H4, H8, S2, S4, D1, D2, Q1, B, H, S, D };

struct Reg {
    u8 num = 0;
    RegKind kind = RegKind::None;
    Arr arr = Arr::None;
    s8 idx = -1;  // element index for "v1.s[2]"; -1 when not an element reference

    bool present() const { return kind != RegKind::None; }
    bool is_gpr() const { return kind >= RegKind::W && kind <= RegKind::Xsp; }
    bool is_zero() const { return (kind == RegKind::W || kind == RegKind::X) && num == 31; }
    bool is_sp() const { return (kind == RegKind::Wsp || kind == RegKind::Xsp) && num == 31; }
    bool wide() const { return kind == RegKind::X || kind == RegKind::Xsp; }
    friend bool operator==(const Reg&, const Reg&) = default;
};

enum class Shift : u8 { Lsl, Lsr, Asr, Ror, Msl };  // Msl only in SIMD modified immediates
enum class Extend : u8 { Uxtb, Uxth, Uxtw, Uxtx, Sxtb, Sxth, Sxtw, Sxtx };  // Uxtx is also LSL
// 0..15 as encoded: EQ NE CS CC MI PL VS VC HI LS GE LT GT LE AL NV. CS/CC print as HS/LO.
enum class Cond : u8 { Eq, Ne, Hs, Lo, Mi, Pl, Vs, Vc, Hi, Ls, Ge, Lt, Gt, Le, Al, Nv };

enum class AddrMode : u8 {
    None,
    Offset,        // [Rn, #imm] (scaled unsigned for LDR/STR, signed scaled for pairs); imm in bytes
    Unscaled,      // [Rn, #simm] (LDUR, STUR, PRFUM); imm in bytes
    PreIndex,      // [Rn, #simm]!
    PostIndex,     // [Rn], #simm (SIMD structure loads: imm = bytes transferred)
    PostIndexReg,  // [Rn], Xm (SIMD structure loads)
    RegOffset,     // [Rn, Rm{, extend {#amount}}]
    Literal        // PC-relative: imm = byte offset from this instruction
};

// One decoded instruction. Fields not mentioned for an Op are left at their defaults.
struct Insn {
    Op op = Op::Invalid;
    Form form = Form::None;
    Feature feature = Feature::Base;
    u32 word = 0;

    // Operand size in bits. Integer instructions: 32 or 64 (the sf bit). Scalar floating
    // point: the precision, 16/32/64. Vector instructions: the element size of the
    // destination (8/16/32/64; 128 for PMULL Vd.1Q). Loads and stores: the size of the data
    // register (32/64 for general registers, 8..128 for SIMD&FP registers); the memory access
    // size is `access`. Pairs (LDP, LDXP, CASP) use the size of one register.
    u8 size = 0;
    bool setflags = false;  // the S bit: ADDS, SUBS, ANDS, BICS, ADCS, SBCS
    bool part2 = false;     // "2" variant: operates on the upper half (SADDL2, XTN2, ...)
    // A register combination the Arm ARM calls CONSTRAINED UNPREDICTABLE (LDP with Rt == Rt2,
    // a load or store with writeback whose base is also the data register, STXR with Rs == Rt,
    // FCMP #0.0 with a non-zero Rm field). Combinations that LLVM refuses to decode are Invalid
    // instead; the ones it accepts decode normally with this flag set, so translation can report them.
    bool unpredictable = false;

    Reg rd, rn, rm, ra, rt, rt2, rs;
    u8 nregs = 0;  // register list length (LD1..LD4, ST1..ST4, TBL, TBX); 2 for CASP
    // CASP: rs and rt are the first register of the compare and data pairs, rt2 = rt + 1, and the
    // second compare register is rs + 1.

    // Immediates. Per group:
    //  ADR, ADRP, B, BL, B.cond, CBZ, CBNZ, TBZ, TBNZ, literal loads: byte offset from the
    //      instruction (ADRP: from the 4 KiB page of the instruction, already shifted).
    //  ADD, SUB (immediate): value after the optional LSL #12 (shift_amount holds 0 or 12).
    //  MOVN, MOVZ, MOVK: the 16-bit value; shift_amount holds 16 * hw.
    //  SBFM, BFM, UBFM: immr; imm2 = imms; bits = wmask; bits2 = tmask (DecodeBitMasks).
    //  EXTR: the lsb. AND, ORR, EOR (immediate): bits = the decoded bitmask.
    //  CCMP, CCMN: imm = imm5 for the immediate form; imm2 = nzcv.
    //  TBZ, TBNZ: imm2 = bit number. SVC, HVC, SMC, BRK, HLT, DCPSn, UDF: imm16.
    //  HINT: CRm:op2 (7 bits). CLREX, DSB, DMB, ISB: CRm. MSR (immediate): imm = CRm,
    //      sysreg = op1:op2.
    //  Loads and stores: imm = byte offset (see AddrMode). PRFM: imm2 = the prefetch op.
    //  SIMD shifts: imm = the shift amount as written in assembly (left or right). Fixed-point
    //      conversions: imm = fractional bits. SHLL: imm = the element size in bits. EXT: imm =
    //      the byte index.
    //  SIMD modified immediate: imm2 = imm8, bits = AdvSIMDExpandImm (MVNI writes NOT(bits), BIC
    //      clears bits; shift/shift_amount hold the LSL or MSL). FMOV (immediate): imm2 = imm8,
    //      bits = the IEEE pattern for the precision in `size`.
    //  FCCMP, FCCMPE: imm2 = nzcv.
    s64 imm = 0;
    u32 imm2 = 0;
    u64 bits = 0, bits2 = 0;
    u16 sysreg = 0;  // MRS, MSR, SYS, SYSL: bits 19..5 of the word (o0:op1:CRn:CRm:op2)

    Shift shift = Shift::Lsl;  // shifted register, SIMD modified immediate (LSL, MSL)
    u8 shift_amount = 0;
    Extend extend = Extend::Uxtx;  // extended register, register-offset addressing
    u8 extend_amount = 0;
    bool extend_s = false;  // register-offset addressing: the S bit (amount shown even if 0)
    Cond cond = Cond::Eq;   // B.cond, CSEL..., CCMP..., FCSEL, FCCMP...

    // Loads and stores.
    AddrMode addr = AddrMode::None;
    u8 access = 0;  // memory access size in bytes: 1, 2, 4, 8, 16
    bool sign_extend = false;  // LDRSB, LDRSH, LDRSW, LDPSW
    bool acquire = false, release = false, exclusive = false;
    bool unprivileged = false;  // LDTR, STTR
    bool nontemporal = false;   // LDNP, STNP

    bool valid() const { return op != Op::Invalid; }
};

// Decodes one instruction word. Never throws; returns Op::Invalid for anything that is
// not an allocated, implemented instruction.
Insn decode(u32 word);

// Readable assembly-like text of the base instruction (no aliases: "orr x0, xzr, x1",
// "ubfm x0, x1, #61, #60"). Branch and literal offsets print as "#offset".
std::string to_string(const Insn& insn);

// The two halves of to_string: the mnemonic with its size, ordering and "2" suffixes
// ("ldurb", "ldaxr", "b.eq", "caspal", "saddl2"), and the comma-separated operands.
std::string mnemonic(const Insn& insn);
std::string operands(const Insn& insn);

// Text helpers shared with decode-check.
std::string_view op_name(Op op);
const char* feature_name(Feature feature);
std::string reg_name(const Reg& reg);  // "x3", "xzr", "sp", "w0", "s1", "v2.4s", "v2.s[1]"
std::string cond_name(Cond cond);      // "eq", "hs", ...
std::string_view prefetch_name(u32 prfop);        // "pldl1keep" ... or "" when unnamed
std::string_view barrier_option_name(u32 option);  // "sy", "ish", ... or "" when unnamed
std::string_view extend_name(Extend extend);
std::string_view shift_name(Shift shift);

// Arrangement properties.
u32 arr_lanes(Arr arr);       // number of elements (1 for the scalar element forms)
u32 arr_element_bits(Arr arr);  // element size in bits
u32 arr_bits(Arr arr);        // total vector size in bits (64 or 128), 0 for element forms
std::string_view arr_suffix(Arr arr);  // "4s", "16b", "s" (element form), "1q"

// DecodeBitMasks as specified in the Arm ARM (shared by the decoder and the selftest).
// Returns false when the encoding is reserved. `tmask` is only meaningful for bitfields.
bool decode_bit_masks(u32 n, u32 imms, u32 immr, bool immediate, u32 datasize, u64& wmask, u64& tmask);

// VFPExpandImm: the IEEE bit pattern for an 8-bit FP immediate, `bits` = 16, 32 or 64.
u64 vfp_expand_imm(u32 imm8, u32 bits);

// AdvSIMDExpandImm: the 64-bit pattern for a modified immediate (before MVNI/BIC inversion).
u64 simd_expand_imm(u32 op, u32 cmode, u32 imm8);

}  // namespace ttyd::a64
