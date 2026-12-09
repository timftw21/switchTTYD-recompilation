#include "recompiler/a64_selftest.h"

#include "recompiler/a64.h"

namespace ttyd {

namespace {

using namespace a64;

bool is_reg(const Reg& r, RegKind kind, u32 num, Arr arr = Arr::None, int idx = -1) {
    return r.kind == kind && r.num == num && r.arr == arr && r.idx == idx;
}

}  // namespace

// Expected values are worked out by hand from the Arm ARM (DDI 0487) encoding tables and
// pseudocode (DecodeBitMasks, VFPExpandImm, AdvSIMDExpandImm), not produced by running the decoder.
void a64_selftest(const std::function<void(std::string_view, bool)>& check) {
    // DecodeBitMasks(immN, imms, immr, immediate, M)
    struct Mask {
        const char* name;
        u32 n, imms, immr;
        bool immediate;
        u32 datasize;
        bool valid;
        u64 wmask, tmask;
    };
    const Mask masks[] = {
        {"DecodeBitMasks 64-bit one bit", 1, 0x00, 0, true, 64, true, 0x1, 0},
        {"DecodeBitMasks 64-bit 63 ones", 1, 0x3e, 0, true, 64, true, 0x7fffffffffffffffull, 0},
        {"DecodeBitMasks 64-bit all ones is reserved", 1, 0x3f, 0, true, 64, false, 0, 0},
        {"DecodeBitMasks 2-bit elements", 0, 0x3c, 0, true, 64, true, 0x5555555555555555ull, 0},
        {"DecodeBitMasks 2-bit elements rotated", 0, 0x3c, 1, true, 64, true, 0xaaaaaaaaaaaaaaaaull, 0},
        {"DecodeBitMasks 2-bit elements all ones is reserved", 0, 0x3d, 0, true, 64, false, 0, 0},
        {"DecodeBitMasks N=0 imms=111111 is reserved", 0, 0x3f, 0, true, 64, false, 0, 0},
        {"DecodeBitMasks 8-bit elements", 0, 0x30, 0, true, 64, true, 0x0101010101010101ull, 0},
        {"DecodeBitMasks rotate right by 4", 1, 0x07, 4, true, 64, true, 0xf00000000000000full, 0},
        {"DecodeBitMasks 32-bit eight ones", 0, 0x07, 0, true, 32, true, 0xff, 0},
        {"DecodeBitMasks 32-bit with N=1 is reserved", 1, 0x00, 0, true, 32, false, 0, 0},
        {"DecodeBitMasks UBFX x,#3,#5 wmask and tmask", 1, 0x07, 3, false, 64, true, 0xe00000000000001full, 0x1f},
        {"DecodeBitMasks bitfield all ones is allowed", 1, 0x3f, 0, false, 64, true, ~0ull, ~0ull},
        {"DecodeBitMasks 32-bit LSR #1 masks", 0, 0x1f, 1, false, 32, true, 0xffffffffull, 0x7fffffffull},
        {"DecodeBitMasks BFI x,#4,#4 masks", 1, 0x03, 60, false, 64, true, 0xf0, 0xff},
    };
    for (const Mask& m : masks) {
        u64 wmask = 0, tmask = 0;
        const bool valid = decode_bit_masks(m.n, m.imms, m.immr, m.immediate, m.datasize, wmask, tmask);
        const bool tmask_ok = m.immediate || tmask == m.tmask;
        check(m.name, valid == m.valid && (!m.valid || (wmask == m.wmask && tmask_ok)));
    }
    check("VFPExpandImm 1.0f", vfp_expand_imm(0x70, 32) == 0x3f800000);
    check("VFPExpandImm 31.0f", vfp_expand_imm(0x3f, 32) == 0x41f80000);
    check("VFPExpandImm -2.0", vfp_expand_imm(0x80, 64) == 0xc000000000000000ull);

    // ADR and ADRP offsets
    {
        const Insn i = decode(0x70ffffe1);  // adr x1, #-1 (immhi:immlo = 0x1fffff)
        check("ADR negative offset", i.op == Op::Adr && is_reg(i.rd, RegKind::X, 1) && i.imm == -1);
        const Insn j = decode(0xf0000002);  // adrp x2, +3 pages
        check("ADRP offset in bytes", j.op == Op::Adrp && is_reg(j.rd, RegKind::X, 2) && j.imm == 0x3000);
        const Insn k = decode(0x90800003);  // adrp x3, -2^20 pages
        check("ADRP minimum offset", k.op == Op::Adrp && k.imm == -(s64{1} << 32));
    }

    // MOVZ, MOVN, MOVK with shifts
    {
        const Insn z = decode(0xd2e24680);  // movz x0, #0x1234, lsl #48
        check("MOVZ x, lsl #48", z.op == Op::Movz && is_reg(z.rd, RegKind::X, 0) && z.imm == 0x1234 && z.shift_amount == 48);
        const Insn n = decode(0x12bfffe5);  // movn w5, #0xffff, lsl #16
        check("MOVN w, lsl #16", n.op == Op::Movn && is_reg(n.rd, RegKind::W, 5) && n.imm == 0xffff && n.shift_amount == 16);
        const Insn k = decode(0xf2d7dde7);  // movk x7, #0xbeef, lsl #32
        check("MOVK x, lsl #32", k.op == Op::Movk && is_reg(k.rd, RegKind::X, 7) && k.imm == 0xbeef && k.shift_amount == 32);
        check("MOVZ w with hw=2 is unallocated", !decode(0x52c00000).valid());
    }

    // FMOV (immediate)
    {
        const Insn a = decode(0x1e2e1000);  // fmov s0, #1.0
        check("FMOV s, #1.0", a.op == Op::Fmov && a.form == Form::Imm8 && is_reg(a.rd, RegKind::S, 0) && a.imm2 == 0x70 && a.bits == 0x3f800000);
        const Insn b = decode(0x1e701001);  // fmov d1, #-2.0
        check("FMOV d, #-2.0", b.op == Op::Fmov && is_reg(b.rd, RegKind::D, 1) && b.imm2 == 0x80 && b.bits == 0xc000000000000000ull);
        const Insn c = decode(0x1e281002);  // fmov s2, #0.125
        check("FMOV s, #0.125", c.op == Op::Fmov && c.bits == 0x3e000000);
        check("FMOV (immediate) with imm5 != 0 is unallocated", !decode(0x1e2e1020).valid());
    }

    // Advanced SIMD modified immediates
    {
        const Insn a = decode(0x4f052560);  // movi v0.4s, #0xab, lsl #8
        check("MOVI 32-bit lsl #8", a.op == Op::Movi && a.form == Form::VecImm && is_reg(a.rd, RegKind::V, 0, Arr::S4) && a.imm2 == 0xab &&
                                        a.shift == Shift::Lsl && a.shift_amount == 8 && a.bits == 0x0000ab000000ab00ull);
        const Insn b = decode(0x2f006641);  // mvni v1.2s, #0x12, lsl #24
        check("MVNI 32-bit lsl #24", b.op == Op::Mvni && is_reg(b.rd, RegKind::V, 1, Arr::S2) && b.shift_amount == 24 && b.bits == 0x1200000012000000ull);
        const Insn c = decode(0x4f04b402);  // orr v2.8h, #0x80, lsl #8
        check("ORR (vector immediate) 16-bit", c.op == Op::Orr && c.form == Form::VecImm && is_reg(c.rd, RegKind::V, 2, Arr::H8) && c.shift_amount == 8 &&
                                                   c.bits == 0x8000800080008000ull);
        const Insn d = decode(0x2f009423);  // bic v3.4h, #0x01
        check("BIC (vector immediate) 16-bit", d.op == Op::Bic && is_reg(d.rd, RegKind::V, 3, Arr::H4) && d.shift_amount == 0 && d.bits == 0x0001000100010001ull);
        const Insn e = decode(0x4f01c684);  // movi v4.4s, #0x34, msl #8
        check("MOVI 32-bit msl #8", e.op == Op::Movi && e.shift == Shift::Msl && e.shift_amount == 8 && e.bits == 0x000034ff000034ffull);
        const Insn f = decode(0x4f07e7e5);  // movi v5.16b, #0xff
        check("MOVI 8-bit", f.op == Op::Movi && is_reg(f.rd, RegKind::V, 5, Arr::B16) && f.bits == ~0ull);
        const Insn g = decode(0x2f05e546);  // movi d6, #0xff00ff00ff00ff00
        check("MOVI 64-bit scalar", g.op == Op::Movi && is_reg(g.rd, RegKind::D, 6) && g.bits == 0xff00ff00ff00ff00ull);
        const Insn h = decode(0x4f07f407);  // fmov v7.4s, #-0.5
        check("FMOV (vector immediate) single", h.op == Op::Fmov && h.form == Form::VecImm && is_reg(h.rd, RegKind::V, 7, Arr::S4) && h.bits == 0xbf000000bf000000ull);
        check("FMOV 2D immediate needs Q=1", !decode(0x2f00f400).valid());
    }

    // LDP and STP: signed scaled offsets, pre-index and post-index
    {
        const Insn a = decode(0xa9ff0be1);  // ldp x1, x2, [sp, #-16]!
        check("LDP pre-index", a.op == Op::Ldp && a.addr == AddrMode::PreIndex && a.imm == -16 && a.access == 8 && is_reg(a.rt, RegKind::X, 1) &&
                                   is_reg(a.rt2, RegKind::X, 2) && is_reg(a.rn, RegKind::Xsp, 31));
        const Insn b = decode(0x291f90a3);  // stp w3, w4, [x5, #252]
        check("STP maximum positive offset", b.op == Op::Stp && b.addr == AddrMode::Offset && b.imm == 252 && b.access == 4 && is_reg(b.rt, RegKind::W, 3) &&
                                                 is_reg(b.rt2, RegKind::W, 4) && is_reg(b.rn, RegKind::Xsp, 5));
        const Insn c = decode(0xad200440);  // stp q0, q1, [x2, #-1024]
        check("STP q minimum offset", c.op == Op::Stp && c.imm == -1024 && c.access == 16 && is_reg(c.rt, RegKind::Q, 0) && is_reg(c.rt2, RegKind::Q, 1));
        const Insn d = decode(0x68e00440);  // ldpsw x0, x1, [x2], #-256
        check("LDPSW post-index", d.op == Op::Ldp && d.sign_extend && d.addr == AddrMode::PostIndex && d.imm == -256 && d.access == 4 &&
                                      is_reg(d.rt, RegKind::X, 0));
        const Insn e = decode(0xa8c17bfd);  // ldp x29, x30, [sp], #16
        check("LDP post-index", e.op == Op::Ldp && e.addr == AddrMode::PostIndex && e.imm == 16 && is_reg(e.rt, RegKind::X, 29) && is_reg(e.rt2, RegKind::X, 30));
        check("LDP with Rt == Rt2 is not decoded", !decode(0xa9400441).valid());
    }

    const Insn ldtr = decode(0xf8400821);  // ldtr x1, [x1]
    check("LDTR permits the destination to hold the base", ldtr.op == Op::Ldr && ldtr.unprivileged && ldtr.rn.num == 1 && ldtr.rt.num == 1);

    // LDR (literal)
    {
        const Insn a = decode(0x58000083);  // ldr x3, #+16
        check("LDR literal", a.op == Op::Ldr && a.addr == AddrMode::Literal && a.imm == 16 && a.access == 8 && is_reg(a.rt, RegKind::X, 3));
        const Insn b = decode(0x98ffffc4);  // ldrsw x4, #-8
        check("LDRSW literal", b.op == Op::Ldr && b.sign_extend && b.imm == -8 && b.access == 4 && is_reg(b.rt, RegKind::X, 4));
        const Insn c = decode(0x9c000025);  // ldr q5, #+4
        check("LDR q literal", c.op == Op::Ldr && c.access == 16 && is_reg(c.rt, RegKind::Q, 5) && c.imm == 4);
        const Insn d = decode(0xd8000051);  // prfm pstl1strm, #+8
        check("PRFM literal", d.op == Op::Prfm && d.addr == AddrMode::Literal && d.imm2 == 17 && d.imm == 8);
    }

    // TBZ and TBNZ bit numbers
    {
        const Insn a = decode(0x36180041);  // tbz w1, #3, #+8
        check("TBZ w bit 3", a.op == Op::Tbz && a.imm2 == 3 && a.imm == 8 && is_reg(a.rt, RegKind::W, 1));
        const Insn b = decode(0xb71fffe2);  // tbnz x2, #35, #-4: b5 selects bit 35 and an X register
        check("TBNZ x bit 35", b.op == Op::Tbnz && b.imm2 == 35 && b.imm == -4 && is_reg(b.rt, RegKind::X, 2));
    }

    // CCMP and CCMN
    {
        const Insn a = decode(0xfa5f182a);  // ccmp x1, #31, #10, ne
        check("CCMP immediate", a.op == Op::Ccmp && a.form == Form::Imm && a.imm == 31 && a.imm2 == 10 && a.cond == Cond::Ne && is_reg(a.rn, RegKind::X, 1));
        const Insn b = decode(0x3a450840);  // ccmn w2, #5, #0, eq
        check("CCMN immediate", b.op == Op::Ccmn && b.form == Form::Imm && b.imm == 5 && b.imm2 == 0 && b.cond == Cond::Eq && is_reg(b.rn, RegKind::W, 2));
        const Insn c = decode(0xfa42b023);  // ccmp x1, x2, #3, lt
        check("CCMP register", c.op == Op::Ccmp && c.form == Form::Reg && is_reg(c.rm, RegKind::X, 2) && c.imm2 == 3 && c.cond == Cond::Lt);
    }

    // BFM, UBFM, SBFM
    {
        const Insn a = decode(0xd3431c20);  // ubfm x0, x1, #3, #7 (ubfx x0, x1, #3, #5)
        check("UBFM fields and masks", a.op == Op::Ubfm && a.imm == 3 && a.imm2 == 7 && a.bits == 0xe00000000000001full && a.bits2 == 0x1f &&
                                           is_reg(a.rd, RegKind::X, 0) && is_reg(a.rn, RegKind::X, 1));
        const Insn b = decode(0x13017ca4);  // sbfm w4, w5, #1, #31 (asr w4, w5, #1)
        check("SBFM w fields and masks", b.op == Op::Sbfm && b.imm == 1 && b.imm2 == 31 && b.bits == 0xffffffffull && b.bits2 == 0x7fffffffull &&
                                             is_reg(b.rd, RegKind::W, 4));
        const Insn c = decode(0xb37c0c20);  // bfm x0, x1, #60, #3 (bfi x0, x1, #4, #4)
        check("BFM fields and masks", c.op == Op::Bfm && c.imm == 60 && c.imm2 == 3 && c.bits == 0xf0 && c.bits2 == 0xff);
        check("UBFM w with N=1 is unallocated", !decode(0x53400000).valid());
        check("UBFM w with immr<5> set is unallocated", !decode(0x53200020).valid());
    }

    // Other groups: atomics, system registers, structure loads, SIMD element moves and shifts
    {
        const Insn a = decode(0xf8e10062);  // ldaddal x1, x2, [x3]
        check("LDADDAL (LSE)", a.op == Op::Ldadd && a.feature == Feature::Lse && a.acquire && a.release && a.access == 8 && is_reg(a.rs, RegKind::X, 1) &&
                                   is_reg(a.rt, RegKind::X, 2) && is_reg(a.rn, RegKind::Xsp, 3));
        const Insn b = decode(0xd53bd040);  // mrs x0, tpidr_el0: o0=1 (op0 3), op1=3, CRn=13, CRm=0, op2=2
        check("MRS TPIDR_EL0", b.op == Op::Mrs && b.sysreg == ((1u << 14) | (3u << 11) | (13u << 7) | 2u) && is_reg(b.rt, RegKind::X, 0));
        const Insn c = decode(0x4cdfa040);  // ld1 {v0.16b, v1.16b}, [x2], #32
        check("LD1 two registers post-index", c.op == Op::Ld1 && c.nregs == 2 && is_reg(c.rt, RegKind::V, 0, Arr::B16) && c.addr == AddrMode::PostIndex &&
                                                  c.imm == 32 && is_reg(c.rn, RegKind::Xsp, 2));
        const Insn d = decode(0x0e1c3c20);  // umov w0, v1.s[3]
        check("UMOV w, v.s[3]", d.op == Op::Umov && is_reg(d.rd, RegKind::W, 0) && is_reg(d.rn, RegKind::V, 1, Arr::S, 3));
        const Insn e = decode(0x4f255420);  // shl v0.4s, v1.4s, #5
        check("SHL v.4s, #5", e.op == Op::Shl && e.imm == 5 && is_reg(e.rd, RegKind::V, 0, Arr::S4) && is_reg(e.rn, RegKind::V, 1, Arr::S4));
    }

    // Unallocated encodings
    check("reserved group (bits 28:25 = 0011) is unallocated", !decode(0x06000000).valid());
    check("UDF #0", decode(0x00000000).op == Op::Udf);
    check("reserved space above UDF is unallocated", !decode(0x00010000).valid());
    check("logical immediate with sf=0, N=1 is unallocated", !decode(0x12400000).valid());
    check("ADD (shifted register) with ROR is unallocated", !decode(0x0bc00000).valid());
}

}  // namespace ttyd
