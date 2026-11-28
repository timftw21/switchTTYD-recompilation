// The Maxwell shader instruction decoder (maxwell_decode.h): the table of encodings, the lookup built from it, the decoding of a stage's code
// and the checks of its control flow, and the shader program header.

#include "graphics/maxwell_decode.h"

#include <algorithm>
#include <bit>
#include <cstring>
#include <format>
#include <map>
#include <mutex>

namespace ttyd {

namespace {

const char* const kMnemonics[] = {
    "UNKNOWN",
#define X(name) #name,
    TTYD_MX_MNEMONICS(X)
#undef X
};
static_assert(sizeof(kMnemonics) / sizeof(kMnemonics[0]) == static_cast<size_t>(MxOp::Count));

// The encodings. E(mnemonic, form, class, flow, pattern): the pattern is bits 63..48 of the word, '-' where a bit is not part of the opcode.
// Forms of one mnemonic come as a group (register, constant-buffer, immediate); a more specific pattern wins over a less specific one that
// overlaps it (the table check reports overlaps between equally specific ones).
#define E(op, form, cls, flow, pattern) {MxOp::op, MxForm::form, MxClass::cls, MxFlow::flow, pattern, 0, 0, 0},

MxEncoding g_encodings[] = {
    // ---- control flow and barriers
    E(JMX, None, ControlFlow, Indirect, "1110 0010 0000 ----")
    E(JMP, None, ControlFlow, Indirect, "1110 0010 0001 ----")
    E(JCAL, None, ControlFlow, Indirect, "1110 0010 0010 ----")
    E(PEXIT, None, ControlFlow, Push, "1110 0010 0011 ----")
    E(BRA, None, ControlFlow, Branch, "1110 0010 0100 ----")
    E(BRX, None, ControlFlow, Indirect, "1110 0010 0101 ----")
    E(CAL, None, ControlFlow, Call, "1110 0010 0110 ----")
    E(PRET, None, ControlFlow, Push, "1110 0010 0111 ----")
    E(PLONGJMP, None, ControlFlow, Push, "1110 0010 1000 ----")
    E(SSY, None, ControlFlow, Push, "1110 0010 1001 ----")
    E(PBK, None, ControlFlow, Push, "1110 0010 1010 ----")
    E(PCNT, None, ControlFlow, Push, "1110 0010 1011 ----")
    E(GETCRSPTR, None, ControlFlow, Next, "1110 0010 1100 ----")
    E(GETLMEMBASE, None, ControlFlow, Next, "1110 0010 1101 ----")
    E(SETCRSPTR, None, ControlFlow, Next, "1110 0010 1110 ----")
    E(SETLMEMBASE, None, ControlFlow, Next, "1110 0010 1111 ----")
    E(EXIT, None, ControlFlow, Exit, "1110 0011 0000 ----")
    E(LONGJMP, None, ControlFlow, Indirect, "1110 0011 0001 ----")
    E(RET, None, ControlFlow, Return, "1110 0011 0010 ----")
    E(KIL, None, ControlFlow, Next, "1110 0011 0011 ----")
    E(BRK, None, ControlFlow, Pop, "1110 0011 0100 ----")
    E(CONT, None, ControlFlow, Pop, "1110 0011 0101 ----")
    E(RTT, None, ControlFlow, Exit, "1110 0011 0110 ----")
    E(SAM, None, ControlFlow, Next, "1110 0011 0111 ----")
    E(RAM, None, ControlFlow, Next, "1110 0011 1000 ----")
    E(IDE, None, ControlFlow, Next, "1110 0011 1001 ----")
    E(BPT, None, ControlFlow, Exit, "1110 0011 1010 ----")
    E(SYNC, None, ControlFlow, Pop, "1111 0000 1111 1---")
    E(DEPBAR, None, Barrier, Next, "1111 0000 1111 0---")
    E(BAR, None, Barrier, Next, "1111 0000 1010 1---")
    E(B2R, None, Move, Next, "1111 0000 1011 1---")
    E(R2B, None, Move, Next, "1111 0000 1100 0---")
    E(S2R, None, Move, Next, "1111 0000 1100 1---")
    E(NOP, None, Misc, Next, "0101 0000 1011 0---")
    E(MEMBAR, None, Barrier, Next, "1110 1111 1001 1---")

    // ---- memory
    E(LD, None, Memory, Next, "100- ---- ---- ----")
    E(ST, None, Memory, Next, "101- ---- ---- ----")
    E(STP, None, Memory, Next, "1110 1110 1010 0---")
    E(LDG, None, Memory, Next, "1110 1110 1101 0---")
    E(STG, None, Memory, Next, "1110 1110 1101 1---")
    E(LDL, None, Memory, Next, "1110 1111 0100 0---")
    E(LDS, None, Memory, Next, "1110 1111 0100 1---")
    E(STL, None, Memory, Next, "1110 1111 0101 0---")
    E(STS, None, Memory, Next, "1110 1111 0101 1---")
    E(LDC, None, Memory, Next, "1110 1111 1001 0---")
    E(CCTL, None, Memory, Next, "1110 1111 011- ----")
    E(CCTLL, None, Memory, Next, "1110 1111 100- ----")
    E(ATOM, None, Atomic, Next, "1110 1101 ---- ----")
    E(ATOM_CAS, None, Atomic, Next, "1110 1111 0111 0---")
    E(ATOMS, None, Atomic, Next, "1110 1100 ---- ----")
    E(ATOMS_CAS, None, Atomic, Next, "1110 1110 0111 0---")
    E(RED, None, Atomic, Next, "1110 1011 1111 1---")
    E(SHFL, None, Warp, Next, "1110 1111 0001 0---")
    E(VOTE, None, Warp, Next, "0101 0000 1101 1---")
    E(VOTE_VTG, None, Warp, Next, "0101 0010 11-- ----")

    // ---- attributes and pixel inputs
    E(ALD, None, Attribute, Next, "1110 1111 1101 1---")
    E(AST, None, Attribute, Next, "1110 1111 1111 0---")
    E(AL2P, None, Attribute, Next, "1110 1111 1010 0---")
    E(ISBERD, None, Attribute, Next, "1110 1111 1101 0---")
    E(IPA, None, Attribute, Next, "1110 0000 ---- ----")
    E(PIXLD, None, Attribute, Next, "1110 1111 1110 1---")
    E(OUT, Reg, Attribute, Next, "1111 1011 1110 0---")
    E(OUT, Cbuf, Attribute, Next, "1110 1011 1110 0---")
    E(OUT, Imm, Attribute, Next, "1111 011- 1110 0---")

    // ---- surfaces (images)
    E(SULD, None, Surface, Next, "1110 1011 000- ----")
    E(SUST, None, Surface, Next, "1110 1011 001- ----")
    E(SURED, None, Surface, Next, "1110 1011 010- ----")
    E(SUATOM_CAS, None, Surface, Next, "1110 1010 1--- ----")

    // ---- textures
    E(TEX, None, Texture, Next, "1100 00-- ---- ----")
    E(TLD4, None, Texture, Next, "1100 10-- ---- ----")
    E(TEX, Bindless, Texture, Next, "1101 1110 1011 ----")
    E(TLD4, Bindless, Texture, Next, "1101 1110 1111 ----")
    E(TXD, None, Texture, Next, "1101 1110 0011 1---")
    E(TXD, Bindless, Texture, Next, "1101 1110 0111 1---")
    E(TLD, None, Texture, Next, "1101 1100 --11 ----")
    E(TLD, Bindless, Texture, Next, "1101 1101 --11 ----")
    E(TXA, None, Texture, Next, "1101 1111 0100 0---")
    E(TXQ, None, Texture, Next, "1101 1111 0100 1---")
    E(TXQ, Bindless, Texture, Next, "1101 1111 0101 0---")
    E(TMML, None, Texture, Next, "1101 1111 0101 1---")
    E(TMML, Bindless, Texture, Next, "1101 1111 0110 0---")
    E(TLD4S, None, Texture, Next, "1101 1111 -0-- ----")
    E(TEXS, None, Texture, Next, "1101 -00- ---- ----")
    E(TLDS, None, Texture, Next, "1101 -01- ---- ----")

    // ---- 32-bit floating point
    E(FADD, Reg, Float32, Next, "0101 1100 0101 1---")
    E(FADD, Cbuf, Float32, Next, "0100 1100 0101 1---")
    E(FADD, Imm, Float32, Next, "0011 100- 0101 1---")
    E(FADD32I, Imm32, Float32, Next, "0000 10-- ---- ----")
    E(FMUL, Reg, Float32, Next, "0101 1100 0110 1---")
    E(FMUL, Cbuf, Float32, Next, "0100 1100 0110 1---")
    E(FMUL, Imm, Float32, Next, "0011 100- 0110 1---")
    E(FMUL32I, Imm32, Float32, Next, "0001 1110 ---- ----")
    E(FFMA, Reg, Float32, Next, "0101 1001 1--- ----")
    E(FFMA, RegCbuf, Float32, Next, "0101 0001 1--- ----")
    E(FFMA, CbufReg, Float32, Next, "0100 1001 1--- ----")
    E(FFMA, Imm, Float32, Next, "0011 001- 1--- ----")
    E(FFMA32I, Imm32, Float32, Next, "0000 11-- ---- ----")
    E(FMNMX, Reg, Float32, Next, "0101 1100 0110 0---")
    E(FMNMX, Cbuf, Float32, Next, "0100 1100 0110 0---")
    E(FMNMX, Imm, Float32, Next, "0011 100- 0110 0---")
    E(FSET, Reg, Float32, Next, "0101 1000 ---- ----")
    E(FSET, Cbuf, Float32, Next, "0100 1000 ---- ----")
    E(FSET, Imm, Float32, Next, "0011 000- ---- ----")
    E(FSETP, Reg, Compare, Next, "0101 1011 1011 ----")
    E(FSETP, Cbuf, Compare, Next, "0100 1011 1011 ----")
    E(FSETP, Imm, Compare, Next, "0011 011- 1011 ----")
    E(FCMP, Reg, Compare, Next, "0101 1011 1010 ----")
    E(FCMP, RegCbuf, Compare, Next, "0101 0011 1010 ----")
    E(FCMP, CbufReg, Compare, Next, "0100 1011 1010 ----")
    E(FCMP, Imm, Compare, Next, "0011 011- 1010 ----")
    E(FCHK, Reg, Float32, Next, "0101 1100 1000 1---")
    E(FCHK, Cbuf, Float32, Next, "0100 1100 1000 1---")
    E(FCHK, Imm, Float32, Next, "0011 100- 1000 1---")
    E(MUFU, None, Special, Next, "0101 0000 1000 0---")
    E(FSWZADD, None, Float32, Next, "0101 0000 1111 1---")
    E(RRO, Reg, Special, Next, "0101 1100 1001 0---")
    E(RRO, Cbuf, Special, Next, "0100 1100 1001 0---")
    E(RRO, Imm, Special, Next, "0011 100- 1001 0---")

    // ---- conversions
    E(F2F, Reg, Convert, Next, "0101 1100 1010 1---")
    E(F2F, Cbuf, Convert, Next, "0100 1100 1010 1---")
    E(F2F, Imm, Convert, Next, "0011 100- 1010 1---")
    E(F2I, Reg, Convert, Next, "0101 1100 1011 0---")
    E(F2I, Cbuf, Convert, Next, "0100 1100 1011 0---")
    E(F2I, Imm, Convert, Next, "0011 100- 1011 0---")
    E(I2F, Reg, Convert, Next, "0101 1100 1011 1---")
    E(I2F, Cbuf, Convert, Next, "0100 1100 1011 1---")
    E(I2F, Imm, Convert, Next, "0011 100- 1011 1---")
    E(I2I, Reg, Convert, Next, "0101 1100 1110 0---")
    E(I2I, Cbuf, Convert, Next, "0100 1100 1110 0---")
    E(I2I, Imm, Convert, Next, "0011 100- 1110 0---")

    // ---- integer arithmetic
    E(IADD, Reg, Integer, Next, "0101 1100 0001 0---")
    E(IADD, Cbuf, Integer, Next, "0100 1100 0001 0---")
    E(IADD, Imm, Integer, Next, "0011 100- 0001 0---")
    E(IADD32I, Imm32, Integer, Next, "0001 110- ---- ----")
    E(IADD3, Reg, Integer, Next, "0101 1100 1100 ----")
    E(IADD3, Cbuf, Integer, Next, "0100 1100 1100 ----")
    E(IADD3, Imm, Integer, Next, "0011 100- 1100 ----")
    E(ISCADD, Reg, Integer, Next, "0101 1100 0001 1---")
    E(ISCADD, Cbuf, Integer, Next, "0100 1100 0001 1---")
    E(ISCADD, Imm, Integer, Next, "0011 100- 0001 1---")
    E(ISCADD32I, Imm32, Integer, Next, "0001 01-- ---- ----")
    E(IMUL, Reg, Integer, Next, "0101 1100 0011 1---")
    E(IMUL, Cbuf, Integer, Next, "0100 1100 0011 1---")
    E(IMUL, Imm, Integer, Next, "0011 100- 0011 1---")
    E(IMUL32I, Imm32, Integer, Next, "0001 1111 ---- ----")
    E(IMAD, Reg, Integer, Next, "0101 1010 0--- ----")
    E(IMAD, RegCbuf, Integer, Next, "0101 0010 0--- ----")
    E(IMAD, CbufReg, Integer, Next, "0100 1010 0--- ----")
    E(IMAD, Imm, Integer, Next, "0011 010- 0--- ----")
    E(IMADSP, Reg, Integer, Next, "0101 1010 1--- ----")
    E(IMADSP, RegCbuf, Integer, Next, "0101 0010 1--- ----")
    E(IMADSP, CbufReg, Integer, Next, "0100 1010 1--- ----")
    E(IMADSP, Imm, Integer, Next, "0011 010- 1--- ----")
    E(XMAD, Reg, Integer, Next, "0101 1011 00-- ----")
    E(XMAD, RegCbuf, Integer, Next, "0101 0001 0--- ----")
    E(XMAD, CbufReg, Integer, Next, "0100 111- ---- ----")
    E(XMAD, Imm, Integer, Next, "0011 011- 00-- ----")
    E(IMNMX, Reg, Integer, Next, "0101 1100 0010 0---")
    E(IMNMX, Cbuf, Integer, Next, "0100 1100 0010 0---")
    E(IMNMX, Imm, Integer, Next, "0011 100- 0010 0---")
    E(LEA_HI, Reg, Integer, Next, "0101 1011 1101 1---")
    E(LEA_HI, Cbuf, Integer, Next, "0001 10-- ---- ----")
    E(LEA_LO, Reg, Integer, Next, "0101 1011 1101 0---")
    E(LEA_LO, Cbuf, Integer, Next, "0100 1011 1101 ----")
    E(LEA_LO, Imm, Integer, Next, "0011 011- 1101 0---")
    E(ISET, Reg, Compare, Next, "0101 1011 0101 ----")
    E(ISET, Cbuf, Compare, Next, "0100 1011 0101 ----")
    E(ISET, Imm, Compare, Next, "0011 011- 0101 ----")
    E(ISETP, Reg, Compare, Next, "0101 1011 0110 ----")
    E(ISETP, Cbuf, Compare, Next, "0100 1011 0110 ----")
    E(ISETP, Imm, Compare, Next, "0011 011- 0110 ----")
    E(ICMP, Reg, Compare, Next, "0101 1011 0100 ----")
    E(ICMP, RegCbuf, Compare, Next, "0101 0011 0100 ----")
    E(ICMP, CbufReg, Compare, Next, "0100 1011 0100 ----")
    E(ICMP, Imm, Compare, Next, "0011 011- 0100 ----")
    E(SEL, Reg, Integer, Next, "0101 1100 1010 0---")
    E(SEL, Cbuf, Integer, Next, "0100 1100 1010 0---")
    E(SEL, Imm, Integer, Next, "0011 100- 1010 0---")
    E(IDP, Reg, Integer, Next, "0101 0011 1111 1---")
    E(IDP, Imm, Integer, Next, "0101 0011 1101 1---")

    // ---- logic, shifts and bit fields
    E(LOP, Reg, Logic, Next, "0101 1100 0100 0---")
    E(LOP, Cbuf, Logic, Next, "0100 1100 0100 0---")
    E(LOP, Imm, Logic, Next, "0011 100- 0100 0---")
    E(LOP3, Reg, Logic, Next, "0101 1011 1110 0---")
    E(LOP3, Cbuf, Logic, Next, "0000 001- ---- ----")
    E(LOP3, Imm, Logic, Next, "0011 11-- ---- ----")
    E(LOP32I, Imm32, Logic, Next, "0000 01-- ---- ----")
    E(SHL, Reg, Shift, Next, "0101 1100 0100 1---")
    E(SHL, Cbuf, Shift, Next, "0100 1100 0100 1---")
    E(SHL, Imm, Shift, Next, "0011 100- 0100 1---")
    E(SHR, Reg, Shift, Next, "0101 1100 0010 1---")
    E(SHR, Cbuf, Shift, Next, "0100 1100 0010 1---")
    E(SHR, Imm, Shift, Next, "0011 100- 0010 1---")
    E(SHF_L, Reg, Shift, Next, "0101 1011 1111 1---")
    E(SHF_L, Imm, Shift, Next, "0011 011- 1111 1---")
    E(SHF_R, Reg, Shift, Next, "0101 1100 1111 1---")
    E(SHF_R, Imm, Shift, Next, "0011 100- 1111 1---")
    E(BFE, Reg, Bitfield, Next, "0101 1100 0000 0---")
    E(BFE, Cbuf, Bitfield, Next, "0100 1100 0000 0---")
    E(BFE, Imm, Bitfield, Next, "0011 100- 0000 0---")
    E(BFI, Reg, Bitfield, Next, "0101 1011 1111 0---")
    E(BFI, RegCbuf, Bitfield, Next, "0101 0011 1111 0---")
    E(BFI, CbufReg, Bitfield, Next, "0100 1011 1111 0---")
    E(BFI, Imm, Bitfield, Next, "0011 011- 1111 0---")
    E(FLO, Reg, Bitfield, Next, "0101 1100 0011 0---")
    E(FLO, Cbuf, Bitfield, Next, "0100 1100 0011 0---")
    E(FLO, Imm, Bitfield, Next, "0011 100- 0011 0---")
    E(POPC, Reg, Bitfield, Next, "0101 1100 0000 1---")
    E(POPC, Cbuf, Bitfield, Next, "0100 1100 0000 1---")
    E(POPC, Imm, Bitfield, Next, "0011 100- 0000 1---")
    E(PRMT, Reg, Bitfield, Next, "0101 1011 1100 0---")
    E(PRMT, RegCbuf, Bitfield, Next, "0101 0011 1100 0---")
    E(PRMT, CbufReg, Bitfield, Next, "0100 1011 1100 0---")
    E(PRMT, Imm, Bitfield, Next, "0011 011- 1100 0---")

    // ---- moves, predicates and special registers
    E(MOV, Reg, Move, Next, "0101 1100 1001 1---")
    E(MOV, Cbuf, Move, Next, "0100 1100 1001 1---")
    E(MOV, Imm, Move, Next, "0011 100- 1001 1---")
    E(MOV32I, Imm32, Move, Next, "0000 0001 0000 ----")
    E(P2R, Reg, Predicate, Next, "0101 1100 1110 1---")
    E(P2R, Cbuf, Predicate, Next, "0100 1100 1110 1---")
    E(P2R, Imm, Predicate, Next, "0011 1000 1110 1---")
    E(R2P, Reg, Predicate, Next, "0101 1100 1111 0---")
    E(R2P, Cbuf, Predicate, Next, "0100 1100 1111 0---")
    E(R2P, Imm, Predicate, Next, "0011 100- 1111 0---")
    E(PSET, None, Predicate, Next, "0101 0000 1000 1---")
    E(PSETP, None, Predicate, Next, "0101 0000 1001 0---")
    E(CSET, None, Predicate, Next, "0101 0000 1001 1---")
    E(CSETP, None, Predicate, Next, "0101 0000 1010 0---")
    E(CS2R, None, Move, Next, "0101 0000 1100 1---")
    E(LEPC, None, Move, Next, "0101 0000 1101 0---")

    // ---- 64-bit floating point
    E(DADD, Reg, Float64, Next, "0101 1100 0111 0---")
    E(DADD, Cbuf, Float64, Next, "0100 1100 0111 0---")
    E(DADD, Imm, Float64, Next, "0011 100- 0111 0---")
    E(DMUL, Reg, Float64, Next, "0101 1100 1000 0---")
    E(DMUL, Cbuf, Float64, Next, "0100 1100 1000 0---")
    E(DMUL, Imm, Float64, Next, "0011 100- 1000 0---")
    E(DFMA, Reg, Float64, Next, "0101 1011 0111 ----")
    E(DFMA, RegCbuf, Float64, Next, "0101 0011 0111 ----")
    E(DFMA, CbufReg, Float64, Next, "0100 1011 0111 ----")
    E(DFMA, Imm, Float64, Next, "0011 011- 0111 ----")
    E(DMNMX, Reg, Float64, Next, "0101 1100 0101 0---")
    E(DMNMX, Cbuf, Float64, Next, "0100 1100 0101 0---")
    E(DMNMX, Imm, Float64, Next, "0011 100- 0101 0---")
    E(DSET, Reg, Float64, Next, "0101 1001 0--- ----")
    E(DSET, Cbuf, Float64, Next, "0100 1001 0--- ----")
    E(DSET, Imm, Float64, Next, "0011 001- 0--- ----")
    E(DSETP, Reg, Float64, Next, "0101 1011 1000 ----")
    E(DSETP, Cbuf, Float64, Next, "0100 1011 1000 ----")
    E(DSETP, Imm, Float64, Next, "0011 011- 1000 ----")

    // ---- 16-bit floating point (two halves per register)
    E(HADD2, Reg, Float16, Next, "0101 1101 0001 0---")
    E(HADD2, Cbuf, Float16, Next, "0111 101- 1--- ----")
    E(HADD2, Imm, Float16, Next, "0111 101- 0--- ----")
    E(HADD2_32I, Imm32, Float16, Next, "0010 110- ---- ----")
    E(HFMA2, Reg, Float16, Next, "0101 1101 0000 0---")
    E(HFMA2, RegCbuf, Float16, Next, "0110 0--- 1--- ----")
    E(HFMA2, CbufReg, Float16, Next, "0111 0--- 1--- ----")
    E(HFMA2, Imm, Float16, Next, "0111 0--- 0--- ----")
    E(HFMA2_32I, Imm32, Float16, Next, "0010 100- ---- ----")
    E(HMUL2, Reg, Float16, Next, "0101 1101 0000 1---")
    E(HMUL2, Cbuf, Float16, Next, "0111 100- 1--- ----")
    E(HMUL2, Imm, Float16, Next, "0111 100- 0--- ----")
    E(HMUL2_32I, Imm32, Float16, Next, "0010 101- ---- ----")
    E(HSET2, Reg, Float16, Next, "0101 1101 0001 1---")
    E(HSET2, Cbuf, Float16, Next, "0111 1100 1--- ----")
    E(HSET2, Imm, Float16, Next, "0111 1100 0--- ----")
    E(HSETP2, Reg, Float16, Next, "0101 1101 0010 0---")
    E(HSETP2, Cbuf, Float16, Next, "0111 111- 1--- ----")
    E(HSETP2, Imm, Float16, Next, "0111 111- 0--- ----")

    // ---- video instructions (sub-word integer operations)
    E(VADD, None, Video, Next, "0010 00-- ---- ----")
    E(VABSDIFF, None, Video, Next, "0101 0100 ---- ----")
    E(VABSDIFF4, None, Video, Next, "0101 0000 0--- ----")
    E(VMAD, None, Video, Next, "0101 1111 ---- ----")
    E(VMNMX, None, Video, Next, "0011 101- ---- ----")
    E(VSET, None, Video, Next, "0100 000- ---- ----")
    E(VSETP, None, Video, Next, "0101 0000 1111 0---")
    E(VSHL, None, Video, Next, "0101 0111 ---- ----")
    E(VSHR, None, Video, Next, "0101 0110 ---- ----")
};
#undef E

constexpr size_t kEncodingCount = sizeof(g_encodings) / sizeof(g_encodings[0]);

struct Lookup {
    std::array<u16, 65536> by_top{};
    std::string table_error;
    Lookup() {
        // Masks and values from the patterns.
        for (size_t i = 0; i < kEncodingCount; ++i) {
            MxEncoding& e = g_encodings[i];
            unsigned bit = 16;
            u16 mask = 0, value = 0;
            for (const char* p = e.pattern; *p; ++p) {
                if (*p == ' ') continue;
                if (*p != '0' && *p != '1' && *p != '-') {
                    table_error = std::format("encoding {} ({}): '{}' is not a pattern character", i, e.pattern, *p);
                    return;
                }
                if (bit == 0) {
                    table_error = std::format("encoding {} ({}): more than 16 pattern characters", i, e.pattern);
                    return;
                }
                --bit;
                if (*p != '-') mask |= static_cast<u16>(1u << bit);
                if (*p == '1') value |= static_cast<u16>(1u << bit);
            }
            if (bit != 0) {
                table_error = std::format("encoding {} ({}): fewer than 16 pattern characters", i, e.pattern);
                return;
            }
            e.mask = mask;
            e.value = value;
            e.fixed_bits = static_cast<u8>(std::popcount(mask));
        }
        // Two patterns of the same specificity that overlap would make the result depend on table order.
        size_t conflicts = 0;
        for (size_t a = 0; a < kEncodingCount; ++a)
            for (size_t b = a + 1; b < kEncodingCount; ++b) {
                const MxEncoding &x = g_encodings[a], &y = g_encodings[b];
                if (x.fixed_bits == y.fixed_bits && ((x.value ^ y.value) & x.mask & y.mask) == 0 && ++conflicts <= 12) {
                    if (!table_error.empty()) table_error += "; ";
                    table_error += std::format("{} ({}) and {} ({}) have the same specificity and overlap", mx_name(x.op), x.pattern, mx_name(y.op), y.pattern);
                }
            }
        // The lookup: more specific patterns are applied later, so they win where they overlap.
        by_top.fill(0xFFFF);
        std::vector<u16> order(kEncodingCount);
        for (size_t i = 0; i < kEncodingCount; ++i) order[i] = static_cast<u16>(i);
        std::stable_sort(order.begin(), order.end(), [](u16 a, u16 b) { return g_encodings[a].fixed_bits < g_encodings[b].fixed_bits; });
        for (const u16 index : order) {
            const MxEncoding& e = g_encodings[index];
            for (u32 v = 0; v < 65536; ++v)
                if ((v & e.mask) == e.value) by_top[v] = index;
        }
    }
};

const Lookup& lookup() {
    static const Lookup instance;
    return instance;
}

}  // namespace

const char* mx_name(MxOp op) { return static_cast<size_t>(op) < static_cast<size_t>(MxOp::Count) ? kMnemonics[static_cast<size_t>(op)] : "?"; }

const char* mx_form_name(MxForm form) {
    static const char* const names[] = {"none", "reg", "cbuf", "imm", "imm32", "rc", "cr", "bindless"};
    return static_cast<size_t>(form) < std::size(names) ? names[static_cast<size_t>(form)] : "?";
}

const char* mx_class_name(MxClass cls) {
    static const char* const names[] = {"float32", "float16", "float64", "integer", "convert", "special", "logic", "shift", "bitfield", "compare", "predicate",
                                        "move", "texture", "attribute", "memory", "atomic", "surface", "control_flow", "warp", "barrier", "misc", "video"};
    return static_cast<size_t>(cls) < std::size(names) ? names[static_cast<size_t>(cls)] : "?";
}

const char* mx_flow_name(MxFlow flow) {
    static const char* const names[] = {"next", "branch", "push", "pop", "call", "return", "exit", "indirect"};
    return static_cast<size_t>(flow) < std::size(names) ? names[static_cast<size_t>(flow)] : "?";
}

std::span<const MxEncoding> mx_encodings() {
    (void)lookup();  // fills in the masks and values
    return {g_encodings, kEncodingCount};
}

std::string mx_table_check() { return lookup().table_error; }

MxInst mx_decode(u64 word, u32 offset) {
    MxInst inst;
    inst.word = word;
    inst.offset = offset;
    const u16 index = lookup().by_top[static_cast<u32>(word >> 48)];
    if (index == 0xFFFF) return inst;
    const MxEncoding& e = g_encodings[index];
    inst.op = e.op;
    inst.form = e.form;
    inst.flow = e.flow;
    inst.encoding = index;
    return inst;
}

s64 mx_branch_target(const MxInst& inst) {
    const s64 target = static_cast<s64>(inst.offset) + 8 + mx_sbits(inst.word, 20, 24);
    // An address on a scheduling word is the group's first instruction (the census: every SSY and PBK target that lands on an instruction comes
    // right after a block's last instruction, and the targets that land on a scheduling word are the same when read this way).
    return target % 32 == 0 ? target + 8 : target;
}

namespace {

std::string reg_text(u32 r) { return r == kMxRZ ? "RZ" : std::format("R{}", r); }

}  // namespace

std::string mx_text(const MxInst& inst) {
    std::string text;
    if (inst.predicated()) text += std::format("@{}P{} ", inst.pred_neg() ? "!" : "", inst.pred() == kMxPT ? std::string("T") : std::to_string(inst.pred()));
    if (!inst.known()) return text + std::format("???  {:016x}", inst.word);
    text += mx_name(inst.op);
    if (inst.form != MxForm::None) text += std::format(".{}", mx_form_name(inst.form));
    const auto cbuf = [&] { return std::format("c[0x{:x}][0x{:x}]", inst.cbuf_bank(), inst.cbuf_offset()); };
    switch (inst.form) {
        case MxForm::Reg:
            text += std::format(" {}, {}, {}", reg_text(inst.rd()), reg_text(inst.ra()), reg_text(inst.rb()));
            if (inst.op == MxOp::FFMA) text += std::format(", {}", reg_text(inst.rc()));  // the addend (bits 39 to 46)
            break;
        case MxForm::Cbuf: text += std::format(" {}, {}, {}", reg_text(inst.rd()), reg_text(inst.ra()), cbuf()); break;
        case MxForm::Imm: text += std::format(" {}, {}, 0x{:x}", reg_text(inst.rd()), reg_text(inst.ra()), static_cast<u32>(inst.imm20())); break;
        case MxForm::Imm32: text += std::format(" {}, {}, 0x{:08x}", reg_text(inst.rd()), reg_text(inst.ra()), inst.imm32()); break;
        case MxForm::RegCbuf: text += std::format(" {}, {}, {}, {}", reg_text(inst.rd()), reg_text(inst.ra()), reg_text(inst.rc()), cbuf()); break;
        case MxForm::CbufReg: text += std::format(" {}, {}, {}, {}", reg_text(inst.rd()), reg_text(inst.ra()), cbuf(), reg_text(inst.rc())); break;
        default:
            if (inst.flow == MxFlow::Branch || inst.flow == MxFlow::Push || inst.flow == MxFlow::Call) text += std::format(" 0x{:x}", mx_branch_target(inst));
            else if (inst.flow == MxFlow::Next && inst.op != MxOp::NOP) text += std::format(" {}, {}, {}", reg_text(inst.rd()), reg_text(inst.ra()), reg_text(inst.rb()));
            break;
    }
    return text + std::format("  ; {:016x}", inst.word);
}

// ---- a stage's code --------------------------------------------------------------------------------------------------------------

MxCode mx_decode_code(std::span<const u8> code) {
    MxCode out;
    const size_t groups = code.size() / 32;
    size_t used = groups;  // trailing all-zero groups are padding
    while (used > 0) {
        const u8* g = code.data() + (used - 1) * 32;
        bool zero = true;
        for (int i = 0; i < 32; ++i) zero &= g[i] == 0;
        if (!zero) break;
        --used;
    }
    out.padding_groups = static_cast<u32>(groups - used);
    out.insts.reserve(used * 3);
    for (size_t g = 0; g < used; ++g) {
        const u8* p = code.data() + g * 32;
        ++out.sched_slots;
        if (load<u64>(p) >> 63) ++out.sched_bad;
        for (u32 k = 1; k < 4; ++k) {
            MxInst inst = mx_decode(load<u64>(p + 8 * k), static_cast<u32>(g * 32 + 8 * k));
            out.unknown += !inst.known();
            out.insts.push_back(inst);
        }
    }
    return out;
}

MxExtent mx_code_extent(const MxCode& code, u32 boundary_phase) {
    MxExtent out;
    const size_t n = code.insts.size();
    s64 last_exit = -1;
    for (size_t i = 0; i < n; ++i)
        if (code.insts[i].known() && code.insts[i].op == MxOp::EXIT) last_exit = static_cast<s64>(i);
    if (last_exit < 0) {
        out.instructions = out.real_end = n;
        return out;
    }
    const auto epilogue = [&](const MxInst& inst) {
        if (inst.word == 0) return true;
        return inst.known() && (inst.op == MxOp::NOP || (inst.op == MxOp::BRA && mx_branch_target(inst) == static_cast<s64>(inst.offset)));
    };
    // The code runs to the last EXIT, or to code a direct branch, push or call inside it targets beyond that.
    size_t real_end = static_cast<size_t>(last_exit) + 1;
    for (;;) {
        size_t reach = real_end;
        for (size_t i = 0; i < real_end; ++i) {
            const MxInst& inst = code.insts[i];
            if (!inst.known() || (inst.flow != MxFlow::Branch && inst.flow != MxFlow::Push && inst.flow != MxFlow::Call)) continue;
            const s64 target = mx_branch_target(inst);
            if (target < 8 || target % 8 != 0 || target % 32 == 0) continue;
            const size_t index = static_cast<size_t>((target / 32) * 3 + (target % 32) / 8 - 1);
            if (index < n) reach = std::max(reach, index + 1);
        }
        if (reach <= real_end) break;
        real_end = reach;
    }
    // The constant data starts at the first boundary at or after the end of the code's last group. The program's epilogue (a group of BRA to itself and NOPs) is code behind the
    // last EXIT: when the EXIT's group ends exactly at a boundary the epilogue group lies behind it, and the constants start at the boundary after the epilogue (M4f: before, such a
    // stage's constant bank 1 began with the epilogue group, 395 of the game's stages, and a read of c[1][0] got a scheduling word).
    size_t end_group = (real_end + 2) / 3;
    while ((end_group + 1) * 3 <= n) {
        bool branch_to_itself = false, all_epilogue = true;
        for (size_t k = 0; k < 3; ++k) {
            const MxInst& inst = code.insts[end_group * 3 + k];
            const bool self = inst.known() && inst.op == MxOp::BRA && mx_branch_target(inst) == static_cast<s64>(inst.offset);
            branch_to_itself |= self;
            all_epilogue &= inst.word == 0 || (inst.known() && (inst.op == MxOp::NOP || self));
        }
        if (!branch_to_itself || !all_epilogue) break;
        ++end_group;
    }
    const u64 end_bytes = end_group * 32;
    const u64 boundary = end_bytes <= boundary_phase ? boundary_phase : boundary_phase + (end_bytes - boundary_phase + 255) / 256 * 256;
    out.real_end = real_end;
    out.instructions = std::min<size_t>(n, boundary / 32 * 3);
    for (size_t i = real_end; i < out.instructions; ++i) out.padding_ok &= epilogue(code.insts[i]);
    return out;
}

MxFlowFacts mx_flow_facts(const MxCode& code) {
    MxFlowFacts facts;
    const size_t n = code.insts.size();
    if (n == 0) return facts;
    const u32 code_bytes = static_cast<u32>(((n + 2) / 3) * 32);  // the decoded groups
    // Instruction index of a byte offset: group * 3 + slot - 1, for the three instruction slots of a group.
    const auto index_of = [&](s64 target) -> s64 {
        if (target < 8 || target >= code_bytes || target % 8 != 0 || target % 32 == 0) return -1;
        const s64 index = (target / 32) * 3 + (target % 32) / 8 - 1;
        return index < static_cast<s64>(n) ? index : -1;
    };
    std::vector<s64> push_targets;
    for (const MxInst& inst : code.insts) {
        if (!inst.known()) continue;
        switch (inst.flow) {
            case MxFlow::Branch: ++facts.branches; break;
            case MxFlow::Push: ++facts.pushes; break;
            case MxFlow::Pop: ++facts.pops; break;
            case MxFlow::Call: ++facts.calls; break;
            case MxFlow::Return: ++facts.returns; break;
            case MxFlow::Exit: ++facts.exits; break;
            case MxFlow::Indirect: ++facts.indirect; break;
            case MxFlow::Next: break;
        }
        if (inst.flow == MxFlow::Branch || inst.flow == MxFlow::Push || inst.flow == MxFlow::Call) {
            const s64 target = mx_branch_target(inst);
            if (index_of(target) < 0) ++facts.bad_targets;
            else if (inst.flow == MxFlow::Push) push_targets.push_back(index_of(target));
        }
    }
    // Reachability from the first instruction, by the flow each instruction describes. A Pop (SYNC, BRK, CONT) goes to whatever a push left,
    // which is any push target here; an indirect branch ends the walk of its path (analysed = false).
    std::vector<bool> seen(n, false);
    std::vector<size_t> work{0};
    while (!work.empty()) {
        const size_t i = work.back();
        work.pop_back();
        if (seen[i]) continue;
        seen[i] = true;
        const MxInst& inst = code.insts[i];
        const auto go = [&](s64 index) {
            if (index >= 0 && static_cast<size_t>(index) < n && !seen[static_cast<size_t>(index)]) work.push_back(static_cast<size_t>(index));
        };
        const bool conditional = inst.predicated();
        const s64 next = static_cast<s64>(i) + 1;
        if (!inst.known()) {
            go(next);
            continue;
        }
        switch (inst.flow) {
            case MxFlow::Next: go(next); break;
            case MxFlow::Branch:
                go(index_of(mx_branch_target(inst)));
                if (conditional) go(next);
                break;
            case MxFlow::Push:
                go(index_of(mx_branch_target(inst)));
                go(next);
                break;
            case MxFlow::Call:
                go(index_of(mx_branch_target(inst)));
                go(next);
                break;
            case MxFlow::Pop:
                for (const s64 target : push_targets) go(target);
                if (conditional) go(next);
                break;
            case MxFlow::Return:
            case MxFlow::Exit:
                facts.exit_reachable |= inst.flow == MxFlow::Exit;
                if (conditional) go(next);
                break;
            case MxFlow::Indirect:
                facts.analysed = false;
                if (conditional) go(next);
                break;
        }
    }
    return facts;
}

// ---- the shader program header ---------------------------------------------------------------------------------------------------

MxSph mx_parse_sph(std::span<const u8> sph) {
    MxSph out;
    for (size_t i = 0; i < out.words.size(); ++i) out.words[i] = load<u32>(sph.data() + 4 * i);
    const u32 w0 = out.words[0], w1 = out.words[1], w2 = out.words[2], w3 = out.words[3], w4 = out.words[4];
    out.type = w0 & 0x1F;
    out.version = (w0 >> 5) & 0x1F;
    out.shader_type = (w0 >> 10) & 0xF;
    out.mrt_enable = (w0 >> 14) & 1;
    out.kills_pixels = (w0 >> 15) & 1;
    out.does_global_store = (w0 >> 16) & 1;
    out.sass_version = (w0 >> 17) & 0xF;
    out.does_load_or_store = (w0 >> 26) & 1;
    out.does_fp64 = (w0 >> 27) & 1;
    out.stream_out_mask = (w0 >> 28) & 0xF;
    out.local_memory_low = w1 & 0xFFFFFF;
    out.per_patch_attributes = w1 >> 24;
    out.local_memory_high = w2 & 0xFFFFFF;
    out.threads_per_input_primitive = w2 >> 24;
    out.local_memory_crs = w3 & 0xFFFFFF;
    out.output_topology = (w3 >> 24) & 0xF;
    out.max_output_vertices = w4 & 0xFFF;
    out.store_req_start = (w4 >> 12) & 0xFF;
    out.store_req_end = (w4 >> 24) & 0xFF;
    if (out.type == 2) {  // pixel: the output map's target mask and flags are the last two of the 20 words
        out.ps_omap_targets = out.words[18];
        out.ps_sample_mask = out.words[19] & 1;
        out.ps_depth = (out.words[19] >> 1) & 1;
    }
    return out;
}

}  // namespace ttyd
