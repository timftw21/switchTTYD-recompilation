#pragma once
// Internals of the C++ emitter (DESIGN.txt section 2): one native function per guest function, built from the
// analysis. emit_function.cpp holds the function frame, flag liveness, control flow and calls; emit_int.cpp the
// integer, load/store, atomic and system instructions; emit_fp.cpp scalar floating point and NEON.
//
// Shape of a generated function (see the milestone report for a real one):
//   void <module>_<offset8hex>(Context& c) {
//       u64 x0 = c.x[0], ...;           // registers the function uses, loaded once
//       ...
//   #define G_SAVE ...                  // writes back every register the function modifies
//   #define G_LOAD ...                  // reloads every register the function uses
//       L_00001234:;                    // one label per branch target
//       x0 = ...;  if (cond) goto L_..; // instructions, flags only where a later instruction reads them
//       G_SAVE; x30 = ...; callee(c); G_LOAD;
//       G_SAVE; [[clang::musttail]] return target(c);
//   }
// Compact functions reference the register bank in place. They emit the same
// operations and control flow, with no save/reload lists around calls.

#include <array>
#include <map>
#include <set>
#include <string>
#include <vector>

#include "recompiler/analysis.h"

namespace ttyd::emit {

using a64::Insn;
using a64::Op;
using a64::Reg;

u64 remove_stale_sources(const fs::path& dir, const std::set<std::string>& produced, std::string_view header);

// Counters over the whole generation run.
struct Stats {
    u64 functions = 0;
    u64 instructions = 0;  // instructions emitted (each decoded instruction of a block, trap words included)
    std::map<std::string, u64> ops;                  // emitted instructions by base instruction name
    std::map<std::string, u64> stops;                // static stop sites by reason
    std::map<std::string, std::vector<std::string>> stop_examples;
    std::map<std::string, u64> noops;                // instructions emitted as documented no-ops, by kind
    std::map<std::string, u64> unsupported;          // instructions the emitter has no semantics for, by key
    std::vector<std::string> unsupported_examples;   // "module 0xoffset word text"
    u64 trap_words = 0;
    u64 getpc_idioms = 0;
    u64 jump_table_switches = 0;
    u64 direct_calls = 0, binding_calls = 0, indirect_calls = 0, tail_calls = 0, indirect_tail_calls = 0;
    // RET and BR X30 sites that compare the target with the incoming link address.
    std::map<std::string, u64> checked_return_sites, checked_return_functions;
    std::vector<std::string> checked_return_examples;
    u64 flag_defs_total = 0, flag_defs_emitted = 0;  // flag-setting instructions, and how many computed any flag
    void add_stop(const std::string& reason, const std::string& where);
    void add_unsupported(const std::string& key, const std::string& where);
};

// Where a direct call or branch ends up.
struct Target {
    enum class Kind { Function, Binding, Null, NotAnEntry } kind = Kind::NotAnEntry;
    std::string name;  // function or binding stub to call
    std::string text;  // for Null: the import symbol; for NotAnEntry: a note
    u64 address = 0;   // the final guest address after following PLT stubs
    // A call or branch that went through a PLT stub skips it, but the stub's `adrp x16, got; ldr x17, [x16, ...];
    // add x16, ...; br x17` leaves its marks in x16 (the GOT slot) and x17 (the target), and a callee may spill them.
    bool via_stub = false;
    u64 stub_slot = 0;    // guest address of the GOT slot, the x16 the last stub left
    u64 stub_target = 0;  // the value in the slot, the x17 it left
    // Function and native targets: where the function is (the boot plan follows calls by it).
    int module = -1;
    u64 offset = 0;
};

// Lookups over the analysed program, shared by every function (read only).
class Program {
public:
    // `native` names the exported functions that native code replaces (src/system/bindings.h): they get no body, and every call,
    // PLT stub and dispatch entry that leads to one goes to the native function instead.
    Program(const ProgramAnalysis& analysis, std::set<u32> trap_words, const std::set<std::string>& native = {});
    const ProgramAnalysis& analysis;

    const std::string& module_name(size_t module) const { return analysis.modules[module].module->nso.name; }
    u64 base(size_t module) const { return analysis.modules[module].module->base; }
    std::string fn_name(size_t module, u64 offset) const;
    static std::string binding_name(u64 index);
    // Symbol of the function at `offset` ("" when it has none).
    const std::string& symbol(size_t module, u64 offset) const;
    // Every symbol name at the address (aliases included), in table order.
    const std::vector<std::string>& symbol_names(size_t module, u64 offset) const;
    // The function, binding or stop a call to guest address `address` leads to; PLT stubs are followed.
    Target resolve(u64 address) const;
    std::map<u64, Target> redirects;  // local library routines resolved to a linked function or native binding
    const IndirectSite* site(size_t module, u64 address) const;
    const PltStub* stub(size_t module, u64 offset) const;
    bool is_trap_word(u32 word) const { return trap_words_.contains(word); }
    bool annotate = false;  // add the address and disassembly of every instruction as a comment
    // Text word of a module image (module offset), for literal folding.
    u32 word(size_t module, u64 offset) const;
    // The native function that replaces the function at `offset` ("" when it is translated), and the registry symbol.
    const std::string& native_function(size_t module, u64 offset) const;
    static std::string native_name(std::string_view symbol) { return "bind_" + std::string(symbol); }
    // True when native code serves an import no translated module defines (main's movie:: imports from subsdk0): calls to its binding
    // go to the native function instead of the stop.
    bool native_import(std::string_view symbol) const { return native_imports_.contains(std::string(symbol)); }

private:
    std::vector<std::map<u64, std::vector<std::string>>> symbols_;
    std::vector<std::map<u64, std::string>> native_;  // per module: function offset -> registry symbol
    std::set<std::string> native_imports_;            // registry symbols that stand in for imports (bindings)
    std::set<u32> trap_words_;
    std::string empty_;
};

struct FunctionOut {
    std::string text;
    std::set<std::string> externs;  // function names the text calls
    std::vector<u32> patch_points;  // the cpu/patch_points.h points the text calls (their indexes)
    u64 instructions = 0;
};

FunctionOut emit_plt_stub(const Program& program, size_t module, const Function& function, const PltStub& stub, Stats& stats);
// The test form of the single instruction at module offset `offset` (ttyd-tool recompile --stage tests): a function
// `void <name>(Context& c)` that runs just that instruction on the context, with every flag computed, and leaves the
// address of the next instruction in c.jump_target (the branch target when taken). The body is what the real emitter
// produces for the instruction.
FunctionOut emit_insn_test(const Program& program, size_t module, u64 offset, const std::string& name, Stats& stats);

// ---------------------------------------------------------------------------------------------------------
// The per-function emitter.
// ---------------------------------------------------------------------------------------------------------

inline constexpr u32 kN = 8, kZ = 4, kC = 2, kV = 1, kAllFlags = 15;

// A system register as Insn::sysreg holds it: o0 (minus 2), op1, CRn, CRm and op2 packed from bit 14 down.
constexpr u16 sysreg(u32 op0, u32 op1, u32 crn, u32 crm, u32 op2) {
    return static_cast<u16>(((op0 - 2) << 14) | (op1 << 11) | (crn << 7) | (crm << 3) | op2);
}

class FunctionEmitter {
public:
    FunctionEmitter(const Program& program, size_t module, const Function& function, Stats& stats, bool compact = false);
    FunctionOut run(std::string_view suffix = {}, std::string_view entry = {});
    void inline_hook(u64 offset, const std::string& callback, bool floats) { inline_hooks_.emplace(offset, InlineHook{callback, floats}); }
    FunctionOut run_test(const std::string& name);  // see emit_insn_test

private:
    struct Inst {
        u64 off = 0;  // module offset
        Insn insn;
        bool trap_word = false;
        u8 need = 0;      // flags that a later instruction (or an exit) still reads when this one has run
        u8 flag_use = 0;  // flags this instruction reads
        u8 flag_def = 0;  // flags it defines (all four, or none)
        bool call = false;  // saves and reloads around a call
        int patch = -1;     // handler invoked just before this instruction
        bool exit = false;  // saves and leaves (return, tail call, stop, indirect jump)
    };
    struct Blk {
        size_t first = 0, count = 0;
        u64 start = 0, end = 0;
        Term term = Term::Fall;
        std::vector<size_t> succ;  // successor blocks, for the flag liveness
        u8 live_in = 0;
        bool exits = false;        // the block leaves the function (SAVE point) without a successor
    };

    // --- emit_function.cpp
    void decode_blocks();
    void classify_flow();
    void compute_liveness();
    void emit_blocks();
    void emit_patch_point(const Inst& in);
    void emit_block_end(size_t b);
    std::string assemble();
    u64 abs(u64 off) const { return base_ + off; }
    std::string lbl(u64 off) const { return std::format("L_{:08x}", off); }
    bool is_block_start(u64 off) const { return block_of_.contains(off); }
    void line(const std::string& text);
    void comment_insn(const Inst& in);

    void emit_insn(const Inst& in);
    void emit_branch(const Inst& in);
    void emit_call(const Inst& in, const Target& t);
    std::string stub_marks(const Target& t) const;
    void emit_goto(const Inst& in, u64 target_off, const std::string& cond);
    void emit_tail(const Inst& in, u64 target_abs, const std::string& cond);
    void emit_stop(const Inst& in, const char* reason, const std::string& address, const std::string& arg, const std::string& text, bool save = true);
    void emit_indirect(const Inst& in);
    void emit_jump_table(const Inst& in, const JumpTable& jt);
    void emit_test_branch(const Inst& in);

    // --- emit_int.cpp
    void emit_arith(const Inst& in);
    void emit_logic(const Inst& in);
    void emit_move_wide(const Inst& in);
    void emit_bitfield(const Inst& in);
    void emit_dp_misc(const Inst& in);
    void emit_cond_select(const Inst& in);
    void emit_ldst(const Inst& in);
    void emit_pair(const Inst& in);
    void emit_ldst_simd_struct(const Inst& in);
    void emit_exclusive(const Inst& in);
    bool emit_exclusive_add();
    void emit_lse(const Inst& in);
    void emit_system(const Inst& in);
    void emit_unsupported(const Inst& in, const std::string& why);

    // --- emit_fp.cpp
    void emit_fp(const Inst& in);
    void emit_fp_convert(const Inst& in);
    void emit_simd(const Inst& in);
    void emit_simd_misc(const Inst& in);
    void emit_simd_shift(const Inst& in);
    void emit_simd_float(const Inst& in);
    void emit_crypto(const Inst& in);

    // --- operands and registers (emit_int.cpp)
    std::string xreg(u32 n) const;
    std::string rd_gpr(const Reg& r);                           // read; u32 for W, u64 for X
    std::string rd_gpr64(const Reg& r);                         // read as u64 whatever the kind
    void wr_gpr(const Reg& r, const std::string& expr);         // write (u32 expr zero-extends for W)
    void wr_effect(const Reg& r, const std::string& expr);      // evaluate even when the result goes to ZR
    std::string addr_of(const Inst& in, std::string& post);     // effective address; `post` is a statement to run after the access
    std::string vreg(u32 n, bool read, bool write);             // vector register local
    std::string rd_vec(const Reg& r);                           // whole register (m64 when the arrangement is 64-bit)
    void wr_vec(const Reg& r, const std::string& expr);         // whole register write (m64 for 64-bit arrangements)
    std::string rd_fp(const Reg& r);                            // scalar register as raw bits (u8..u64) or V128 for Q
    void wr_fp(const Reg& r, const std::string& bits_expr);     // scalar register write: zero-extended into the 128 bits
    std::string cond_expr(a64::Cond cond);
    void use_flags(u32 mask);
    std::string imm_lit(u64 v, bool wide) const;
    std::string pc_lit(const Inst& in, s64 delta = 0) const;    // guest address of the instruction plus `delta`
    std::string flags_add_sub(bool sub, bool wide, u8 need, const std::string& a, const std::string& b, const std::string& r) const;
    std::string flags_logic(bool wide, u8 need, const std::string& r) const;
    std::string flags_const(u8 need, u32 nzcv) const;
    std::string shifted_operand(const Reg& rm, a64::Shift shift, u32 amount, bool wide);
    std::string extended_operand(const Reg& rm, a64::Extend ext, u32 amount, bool wide);
    bool is_getpc(const Inst& in) const;

    const Program& program_;
    size_t module_;
    const Function& function_;
    Stats& stats_;
    bool compact_;
    u64 base_ = 0;
    std::string name_;

    std::vector<Inst> insts_;
    std::vector<Blk> blocks_;
    std::map<u64, size_t> block_of_;  // block start offset -> index
    std::set<u64> labels_;
    std::string body_;
    std::set<std::string> externs_;
    struct InlineHook { std::string callback; bool floats; };
    std::map<u64, InlineHook> inline_hooks_;
    std::vector<u32> patch_points_;  // the patch points emitted (cpu/patch_points.h)

    // Registers: bit n for xn / vn.
    u32 x_read_ = 0, x_written_ = 0, v_read_ = 0, v_written_ = 0;
    bool sp_read_ = false, sp_written_ = false;
    u32 flags_read_ = 0;       // flag bits (kN...) read anywhere
    bool flags_defined_ = false;
    bool has_flag_defs_ = false;
    const Inst* cur_ = nullptr;
    size_t cur_index_ = 0;
    const Inst* folded_store_ = nullptr;
    bool ends_flow_ = false;   // the instruction just emitted does not fall through
    bool test_mode_ = false;   // emitting one instruction as a test function (branches only set the next pc)
    bool keeps_entry_x30_ = false;  // a `br x30` that returns when x30 is what it was at entry: the function keeps that value in x30_entry
    int temp_ = 0;
};

}  // namespace ttyd::emit
