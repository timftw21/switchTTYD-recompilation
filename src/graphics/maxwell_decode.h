#pragma once
// A table-driven decoder for Maxwell (SM 5.x, the Switch's GM20B) shader machine code: the start of the shader translator (DESIGN.txt
// section 4, step 4 milestone M3 builds on it). It identifies every instruction and its operand form, locates the fields the translator
// reads, and checks the structure around the code: the shader program header (SPH), the scheduling words and the control flow.
//
// Code layout (what the game's NVN shader stages hold, see shader_census.h for where they are found):
//   - the code is a stream of 64-bit words in groups of four: one scheduling word (stall counts, barriers, yield flags: no semantics a
//     translation needs; bit 63 is always 0) and then three instructions. Byte offsets in this file count the scheduling words, so a
//     group is 32 bytes, an instruction is at offset % 32 of 8, 16 or 24, and offset % 32 == 0 is never an instruction.
//   - a graphics stage's code starts with a 0x30-byte preamble (the word 0x12345678 and zeros) and the 0x50-byte SPH, so its first group is at
//     0x80 of the stage's blob; a compute stage has no SPH (its first group is where the census finds it).
//
// Encoding. An instruction's opcode is in its top bits: the table below gives, for each instruction form, a 16-character pattern for bits
// 63 down to 48 ('0', '1', or '-' for a bit that is not part of the opcode). The same mnemonic has several forms by the kind of its
// second source: a register, a constant-buffer word, a 20-bit immediate or (the "32I" ops) a 32-bit one; three-source ops also have the
// two mixed forms (register and constant, constant and register). A pattern with more fixed bits wins over a less specific one that
// overlaps it. The lookup is one table of 65,536 entries, built on first use, and building it checks that no two patterns of the same
// specificity overlap (mx_table_check).
//
// The encodings are those of the public descriptions of the Maxwell ISA (envytools, Mesa's nouveau code generator, Ryujinx); the table
// and code here are our own. The shader census (ttyd-tool shader --census) is what establishes that every instruction the game's shaders
// contain decodes: it reports any word that matches no pattern.
//
// Fields common to most instructions (bit positions of the 64-bit word, bit 0 the lowest):
//   guard predicate  16..18 index (7 = PT, always true), 19 negate       destination register  0..7 (255 = RZ)       first source  8..15
//   register B       20..27                                              register C            39..46
//   constant buffer  offset 20..33 (in words), bank 34..38               20-bit immediate      20..38 and the sign in bit 56
//   32-bit immediate 20..51
//   relative branch  24-bit signed byte offset in bits 20..43, from the address after the instruction (mx_branch_target)
// The modifiers (negation, absolute value, rounding, saturation, data size, comparison and so on) differ by op; the translator reads
// them from the word with mx_bits where it needs them, with the layouts of the public ISA descriptions.

#include <array>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "common/bytes.h"

namespace ttyd {

// ---- the instruction set ----------------------------------------------------------------------------------------------------------

// The mnemonics. The enumerator is the mnemonic; the form is separate (MxForm).
#define TTYD_MX_MNEMONICS(X)                                                                                                       \
    X(AL2P) X(ALD) X(AST) X(ATOM) X(ATOM_CAS) X(ATOMS) X(ATOMS_CAS) X(B2R) X(BAR) X(BFE) X(BFI) X(BPT) X(BRA) X(BRK) X(BRX) X(CAL)        \
    X(CCTL) X(CCTLL) X(CONT) X(CS2R) X(CSET) X(CSETP) X(DADD) X(DEPBAR) X(DFMA) X(DMNMX) X(DMUL) X(DSET) X(DSETP) X(EXIT) X(F2F) X(F2I)   \
    X(FADD) X(FADD32I) X(FCHK) X(FCMP) X(FFMA) X(FFMA32I) X(FLO) X(FMNMX) X(FMUL) X(FMUL32I) X(FSET) X(FSETP) X(FSWZADD) X(GETCRSPTR)    \
    X(GETLMEMBASE) X(HADD2) X(HADD2_32I) X(HFMA2) X(HFMA2_32I) X(HMUL2) X(HMUL2_32I) X(HSET2) X(HSETP2) X(I2F) X(I2I) X(IADD) X(IADD3)  \
    X(IADD32I) X(ICMP) X(IDE) X(IDP) X(IMAD) X(IMADSP) X(IMNMX) X(IMUL) X(IMUL32I) X(IPA) X(ISBERD) X(ISCADD) X(ISCADD32I) X(ISET)       \
    X(ISETP) X(JCAL) X(JMP) X(JMX) X(KIL) X(LD) X(LDC) X(LDG) X(LDL) X(LDS) X(LEA_HI) X(LEA_LO) X(LEPC) X(LONGJMP) X(LOP) X(LOP3)        \
    X(LOP32I) X(MEMBAR) X(MOV) X(MOV32I) X(MUFU) X(NOP) X(OUT) X(P2R) X(PBK) X(PCNT) X(PEXIT) X(PIXLD) X(PLONGJMP) X(POPC) X(PRET)       \
    X(PRMT) X(PSET) X(PSETP) X(R2B) X(R2P) X(RAM) X(RED) X(RET) X(RRO) X(RTT) X(S2R) X(SAM) X(SEL) X(SETCRSPTR) X(SETLMEMBASE) X(SHF_L)   \
    X(SHF_R) X(SHFL) X(SHL) X(SHR) X(SSY) X(ST) X(STG) X(STL) X(STP) X(STS) X(SUATOM_CAS) X(SULD) X(SURED) X(SUST) X(SYNC) X(TEX)         \
    X(TEXS) X(TLD) X(TLD4) X(TLD4S) X(TLDS) X(TMML) X(TXA) X(TXD) X(TXQ) X(VABSDIFF) X(VABSDIFF4) X(VADD) X(VMAD) X(VMNMX) X(VOTE)       \
    X(VOTE_VTG) X(VSET) X(VSETP) X(VSHL) X(VSHR) X(XMAD)
enum class MxOp : u16 {
    Unknown = 0,
#define X(name) name,
    TTYD_MX_MNEMONICS(X)
#undef X
    Count
};

// How the instruction takes its second source (the first for three-source ops is always a register).
enum class MxForm : u8 {
    None,    // no operand form (control flow, barriers, ops with one fixed layout)
    Reg,     // B is a register
    Cbuf,    // B is a constant-buffer word
    Imm,     // B is a 20-bit immediate
    Imm32,   // the "32I" ops: a 32-bit immediate in bits 20..51
    RegCbuf, // "rc": A register, B register at bits 39..46, C a constant-buffer word at 20..38
    CbufReg, // "cr": A register, B a constant-buffer word, C a register at 39..46
    Bindless, // texture ops whose handle is in a register instead of an immediate index
    Count
};

enum class MxClass : u8 {
    Float32, Float16, Float64, Integer, Convert, Special, Logic, Shift, Bitfield, Compare, Predicate, Move, Texture, Attribute, Memory, Atomic,
    Surface, ControlFlow, Warp, Barrier, Misc, Video, Count
};

// What the control flow of an instruction does (mx_flow).
enum class MxFlow : u8 {
    Next,       // falls through to the next instruction
    Branch,     // BRA: a relative branch (taken when the guard predicate holds)
    Push,       // SSY, PBK, PCNT, PEXIT: pushes a relative reconvergence address and falls through
    Pop,        // SYNC, BRK, CONT: jumps to the address a push left
    Call,       // CAL: a relative call (returns to the next instruction)
    Return,     // RET
    Exit,       // EXIT, KIL, (stops the thread)
    Indirect,   // BRX, JMX, JMP, JCAL, ...: the target is in a register or an absolute address (the census reports each one)
};

struct MxEncoding {
    MxOp op;
    MxForm form;
    MxClass cls;
    MxFlow flow;
    const char* pattern;  // bits 63..48, '-' = not part of the opcode
    u16 mask, value;      // the pattern as a mask and the bits' values (filled in at table build)
    u8 fixed_bits;        // popcount(mask): the specificity
};

const char* mx_name(MxOp op);
const char* mx_form_name(MxForm form);
const char* mx_class_name(MxClass cls);
const char* mx_flow_name(MxFlow flow);

// The table of encodings (mx_decode.cpp builds the mask and value of each entry and the lookup).
std::span<const MxEncoding> mx_encodings();
// Checks the table: no two patterns of equal specificity overlap, and every pattern is 16 characters. An empty string when it is sound,
// else a sentence naming the first conflict (run by `ttyd-tool selftest`).
std::string mx_table_check();

// ---- one instruction -------------------------------------------------------------------------------------------------------------

inline constexpr u32 kMxRZ = 255;  // the register whose reads are 0 and whose writes are discarded
inline constexpr u32 kMxPT = 7;    // the predicate that is always true

constexpr u64 mx_bits(u64 word, unsigned lo, unsigned count) { return count == 64 ? word : (word >> lo) & ((u64{1} << count) - 1); }
constexpr s64 mx_sbits(u64 word, unsigned lo, unsigned count) {
    if (count == 64) return static_cast<s64>(word);
    const u64 v = mx_bits(word, lo, count);
    return static_cast<s64>(v ^ (u64{1} << (count - 1))) - static_cast<s64>(u64{1} << (count - 1));
}

struct MxInst {
    u64 word = 0;
    u32 offset = 0;       // byte offset of the instruction in the code (scheduling words counted)
    MxOp op = MxOp::Unknown;
    MxForm form = MxForm::None;
    MxFlow flow = MxFlow::Next;
    u16 encoding = 0xFFFF;  // index into mx_encodings(), 0xFFFF when the word matches no pattern

    bool known() const { return encoding != 0xFFFF; }
    u32 pred() const { return static_cast<u32>(mx_bits(word, 16, 3)); }
    bool pred_neg() const { return mx_bits(word, 19, 1) != 0; }
    bool predicated() const { return pred() != kMxPT || pred_neg(); }  // a guard that can be false (PT negated never runs)
    u32 rd() const { return static_cast<u32>(mx_bits(word, 0, 8)); }
    u32 ra() const { return static_cast<u32>(mx_bits(word, 8, 8)); }
    u32 rb() const { return static_cast<u32>(mx_bits(word, 20, 8)); }
    u32 rc() const { return static_cast<u32>(mx_bits(word, 39, 8)); }
    u32 cbuf_bank() const { return static_cast<u32>(mx_bits(word, 34, 5)); }
    u32 cbuf_offset() const { return static_cast<u32>(mx_bits(word, 20, 14)) * 4; }  // bytes
    // The 20-bit immediate of the Imm forms as the integer the instruction means (sign-extended from bit 56), and the 32-bit one.
    s32 imm20() const { return static_cast<s32>(static_cast<u32>(mx_bits(word, 20, 19) | (mx_bits(word, 56, 1) << 19)) << 12) >> 12; }
    u32 imm20_float_bits() const { return static_cast<u32>((mx_bits(word, 20, 19) << 12) | (mx_bits(word, 56, 1) << 31)); }  // as a float's top 20 bits
    u32 imm32() const { return static_cast<u32>(mx_bits(word, 20, 32)); }
};

// Decodes one instruction word (offset is only carried into the result). A word that matches no pattern gives op == Unknown.
MxInst mx_decode(u64 word, u32 offset = 0);

// For the relative control-flow ops (BRA, SSY, PBK, PCNT, PEXIT, CAL): the target byte offset in the code. The field is a signed byte count from
// the address after the instruction (so BRA to itself holds -8); a target on a scheduling word means the first instruction of that group.
// The result is only meaningful for flow Branch, Push and Call.
s64 mx_branch_target(const MxInst& inst);
// A one-line text for a human: the guard, mnemonic and form, the generic operand fields of the form, and the word. The operand fields are
// the common positions (see the top), so for ops with their own layouts (stores, predicates, texture ops) the text is a guide, not a listing.
std::string mx_text(const MxInst& inst);

// ---- a stage's code ---------------------------------------------------------------------------------------------------------------

// The result of decoding one run of code (code_size a multiple of 32).
struct MxCode {
    std::vector<MxInst> insts;   // every instruction word, in order (unknown ones included)
    u32 sched_slots = 0;         // scheduling words
    u32 sched_bad = 0;           // scheduling words with bit 63 set (the code is not aligned to groups, or is not Maxwell code)
    u32 unknown = 0;             // instructions that match no pattern
    u32 padding_groups = 0;      // trailing groups of all zero words (not decoded)
};

// Decodes `code` (bytes of whole 32-byte groups) into instructions. Groups at the end that are all zeros are padding: they are counted and left out.
MxCode mx_decode_code(std::span<const u8> code);

// A stage's blob can carry constant data after its code (the shader's constant bank 1, which the translator reads), and that data decodes as
// nonsense. The data starts at the first 0x100 boundary of the blob after the code, and what lies between the code and the boundary is padding
// (NOPs, a branch to itself, zero words). `boundary_phase` is where the first such boundary is in `code`'s own offsets (0x80 for a graphics
// stage, whose code starts 0x80 into its blob; 0 for compute, whose code starts at 0x100).
struct MxExtent {
    size_t instructions = 0;  // how many of the leading instructions are code and padding (the rest is constant data)
    size_t real_end = 0;      // how many of them are code: up to the last EXIT, or later when a direct branch, push or call targets beyond it
    bool padding_ok = true;   // everything from real_end to instructions is padding
};
MxExtent mx_code_extent(const MxCode& code, u32 boundary_phase);

// Facts of the control flow of decoded code (the census checks them for every stage).
struct MxFlowFacts {
    u32 branches = 0, pushes = 0, pops = 0, calls = 0, returns = 0, exits = 0, indirect = 0;
    u32 bad_targets = 0;         // relative targets outside the code or on a scheduling slot
    bool exit_reachable = false; // an EXIT is reachable from the first instruction by the flow the instructions describe
    bool analysed = true;        // false when an indirect branch ended the walk before every path was seen
};
MxFlowFacts mx_flow_facts(const MxCode& code);

// ---- the shader program header --------------------------------------------------------------------------------------------------

inline constexpr u32 kMxSphBytes = 0x50;

// The fields of the 20-word header a graphics stage starts its code with (the common five words, then the input and output maps).
struct MxSph {
    u32 type = 0;        // 1 = vertex, tessellation and geometry stages, 2 = pixel
    u32 version = 0;
    u32 shader_type = 0; // 1 vertex, 2 tessellation control, 3 tessellation evaluation, 4 geometry, 5 pixel
    bool mrt_enable = false, kills_pixels = false, does_global_store = false, does_load_or_store = false, does_fp64 = false;
    u32 sass_version = 0, stream_out_mask = 0;
    u32 local_memory_low = 0, local_memory_high = 0, local_memory_crs = 0;  // bytes per thread
    u32 per_patch_attributes = 0, threads_per_input_primitive = 0, output_topology = 0, max_output_vertices = 0;
    u32 store_req_start = 0, store_req_end = 0;
    u32 ps_omap_targets = 0;    // pixel: 4 bits (R, G, B, A written) for each of the 8 render targets
    bool ps_sample_mask = false, ps_depth = false;
    std::array<u32, 20> words{};
};
MxSph mx_parse_sph(std::span<const u8> sph);  // sph.size() >= kMxSphBytes

}  // namespace ttyd
