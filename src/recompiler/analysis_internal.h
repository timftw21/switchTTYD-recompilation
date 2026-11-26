#pragma once
// Internals of the module analyzer, split over discover.cpp (seeds, descent, blocks), branch.cpp (jump
// tables, indirect jumps and calls), plt.cpp (PLT stubs) and accounting.cpp (what every .text word is).

#include <array>
#include <optional>
#include <set>
#include <unordered_map>

#include "recompiler/analysis.h"

namespace ttyd::analysis {

using a64::Insn;
using a64::Op;

// One instruction that transfers control, as the descent saw it.
struct Flow {
    Term term = Term::Fall;
    u64 target = 0;
    s32 table = -1;
};

// A PC-relative literal read from .text.
struct TextRef {
    u64 target = 0;
    u32 size = 0;  // bytes
};

// Known register values at the start of a block (constant propagation): per register Top (not yet seen),
// a constant, or Bottom (several values or unknown).
struct ConstState {
    std::array<u64, 31> value{};
    std::array<u8, 31> kind{};  // 0 top, 1 constant, 2 bottom
};

// The working state of one function while its code is being explored.
struct Work {
    u64 start = 0;
    bool has_fde = false;
    u64 fde_start = 0, fde_end = 0;
    bool explored = false;
    std::set<u64> roots;        // the start, landing pads, other inner entries
    std::set<u64> external;     // the roots something outside the function's own flow enters, with unknown registers
    std::set<u64> leaders;      // block starts
    std::map<u64, Flow> flows;  // control-transfer instructions
    std::vector<u64> visited;   // addresses of reached instructions
    std::vector<u64> br_sites, blr_sites;  // found, not yet classified
    std::set<u64> done_br, done_blr;
    std::vector<s32> tables;    // jump tables of this function (indices into ModuleAnalysis::jump_tables)
    u32 calls = 0, tail_calls = 0, indirect_calls = 0, indirect_jumps = 0;
    bool plt_stub = false;
    // Constant propagation over the blocks found so far, built on demand and dropped when the function changes.
    bool flow_valid = false;
    std::vector<Block> flow_blocks;
    std::vector<ConstState> flow_in;
    std::vector<u8> flow_seen;
};

// A symbolic value, enough to recognise jump tables, GOT loads and vtable calls.
struct Node {
    enum Kind : u8 { Unknown, Const, Arg, Zx32, Mask, Load, Add } kind = Unknown;
    u64 c = 0;        // Const: the value. Arg: the offset added to the register's initial value. Mask: the mask.
    u8 reg = 0;       // Arg: register number
    u8 size = 0;      // Load: access size in bytes
    bool sign = false;  // Load: sign-extending
    u8 shift = 0;     // Add: left shift of the second operand
    a64::Extend ext = a64::Extend::Uxtx;  // Add: extension of the second operand
    int a = -1, b = -1;  // operands: Zx32(a), Mask(a), Load(address a), Add(a, b)
    u64 site = 0;        // Const built by ADR, ADRP or ADD: the address of the instruction that built it
};

// A conditional branch on the way to an indirect branch, with the flags it tests.
struct Guard {
    u64 branch = 0;
    a64::Cond cond = a64::Cond::Eq;
    bool taken = false;  // the path to the indirect branch follows the taken edge
    bool valid = false;  // the flags came from a compare we understand
    int lhs = -1, rhs = -1;
    u64 compare = 0;
    std::string text;
};

struct TraceResult {
    std::vector<Node> pool;
    int value = -1;               // node of the branch target register
    std::vector<Guard> guards;    // oldest first
    bool reached_entry = false;   // the trace begins at the function start, so Arg values are arguments
    bool reached_merge = false;   // it ended at a block with several predecessors
    bool after_epilogue = false;  // the path restores x30 from memory: the frame is already gone
    bool infeasible = false;      // a bounds check on the path is false for the constant values the path computes
    bool dormant = false;         // the path starts in code that no known flow reaches (only an unresolved branch could)
};

// A jump table as the recogniser describes it, before its entries are read and checked.
struct TableShape {
    bool absolute = false;  // entries are 8-byte guest addresses
    u64 table = 0, base = 0, base_site = 0, guard = 0, count = 0;
    u8 entry_size = 0;
    bool sign = false;
    u8 shift = 0;
    a64::Extend ext = a64::Extend::Uxtx;
    const char* base_kind = "";
    std::string bound;
    bool fixed = false;      // the index is a constant on this path: `table` is the address of one entry
    bool from_mask = false;  // the count comes from a mask on the index, not from a bounds check: an upper limit only
    bool unbounded = false;  // no bounds check was found; `count` is only a lower bound
};

// A table whose entry count the code does not give: it is resolved from the table layout once every
// function has been explored (see ModuleAnalyzer::resolve_deferred_tables).
struct DeferredTable {
    size_t fi = 0;
    u64 site = 0;
    TableShape shape;
    std::vector<u64> fixed_entries;  // entry addresses reached with a constant index on other paths
    std::string guard_note;
};

// General registers an instruction writes, as a mask over x0..x30.
u32 gpr_writes(const Insn& insn);

// Fills in what each PLT stub reaches, once every module has been analysed.
void resolve_plt_targets(ProgramAnalysis& program);

class ModuleAnalyzer {
public:
    ModuleAnalyzer(ProgramAnalysis& program, u32 index, const Hints& hints);
    void run();

private:
    const LinkedModule& module() const { return *out_.module; }
    u32 word_at(u64 offset) const { return load<u32>(module().nso.image.data() + offset); }
    Insn decode_at(u64 offset) const { return a64::decode(word_at(offset)); }

    // discover.cpp
    void index_unwind();
    void collect_seeds();
    void seed_relocation_targets();
    void seed_hints();
    void descend();
    void process_function(u64 start);
    void explore(size_t fi, std::vector<u64> stack);
    void follow(size_t fi, u64 at, std::vector<u64>& stack);
    void settle(size_t fi);
    void add_seed(u64 target, u32 source);
    void note_target(u64 target, u64 site, u32 source);
    void add_inner(u64 function_start, u64 target, bool external);
    void finalize_functions();
    bool known_function_start(u64 offset) const;
    const Fde* fde_containing(u64 offset) const;
    size_t function_index(u64 start) const;  // index into work_, ~0 when there is no such function
    void report_issue(Queue& queue, const std::string& key, u64 offset, std::string note = {});
    void check_memory() const;

    // branch.cpp
    struct Path {
        std::vector<u64> addrs;  // from the instruction backwards
        bool entry = false;      // ends at the function's first instruction
        bool merge = false;      // ends where other paths join, or is cut short
    };
    void classify_br(size_t fi, u64 site);
    void classify_blr(size_t fi, u64 site);
    std::vector<Path> paths_into(size_t fi, u64 site, size_t max_steps, size_t max_paths);
    TraceResult evaluate(size_t fi, const Path& path, bool want_guards);
    std::vector<Block> build_blocks(Work& w) const;
    void compute_const_flow(Work& w);
    std::array<std::optional<u64>, 31> known_registers_at(size_t fi, u64 addr);
    bool flow_reaches(size_t fi, u64 addr);
    bool commit_table(size_t fi, u64 site, const TableShape& shape, const std::vector<u64>& entries, std::string& why);
    bool resolve_deferred_tables();
    void register_table(size_t fi, u64 site, JumpTable jt, bool contiguous);
    bool table_target(const Work& w, const TableShape& shape, u64 addr, u64& target, std::string& why) const;
    bool apply_hint_br(size_t fi, u64 site);
    void validate_tables();
    bool resolve_provisional();

    // plt.cpp
    void scan_plt_stubs();
    const Relocation* relocation_at(u64 offset) const;
    bool is_plt_stub(u64 function_start, u64 br_site) const;

    // accounting.cpp
    void finish_address_taken();
    void classify_words();
    void scan_lse();
    void totals();
    std::array<u64, 3> raw_references(u64 start, u64 end) const;

    ProgramAnalysis& program_;
    ModuleAnalysis& out_;
    const Hints& hints_;
    u32 index_ = 0;
    u64 text_size_ = 0;
    std::vector<Fde> fdes_;                  // sorted by start, bad and duplicate entries removed
    std::map<u64, u32> seeds_;               // address -> sources
    std::set<u64> pending_;                  // seeds that are not functions yet
    std::set<u64> dirty_;                    // functions that gained entries after they were explored
    std::vector<u64> fresh_;                 // roots found while settling a function, to be explored
    std::map<u64, std::set<u64>> inner_;     // function start -> inner entries
    std::set<u64> inner_external_;           // inner entries entered from outside (not just ADR labels)
    std::vector<Work> work_;
    std::map<u64, size_t> by_start_;         // function start -> index into work_
    std::vector<u32> owner_;                 // per text word: function index + 1, 0 = none
    std::vector<u8> table_word_;             // per text word: jump table entry embedded in .text
    std::vector<TextRef> text_refs_;
    std::set<u64> noreturn_;                 // function starts that never return (from hints)
    std::map<u64, std::string> hinted_data_; // text word offset -> reason
    std::vector<AddressTaken> candidates_;
    std::vector<u64> lse_sites_;
    std::vector<DeferredTable> deferred_;
    std::vector<std::pair<size_t, u64>> provisional_;  // sites with only constant-index paths so far (function index, address)
    bool final_pass_ = false;
    std::vector<u64> plt0_;                  // PLT0 trampolines (first word)
    std::map<u32, size_t> trap_words_;       // words the hints declare to be traps -> hint row
    std::vector<u64> trap_sites_;            // reached instructions that are such words
    std::set<u64> getpc_words_;              // data words after `bl .+8`
    std::unordered_map<u64, const Relocation*> reloc_by_place_;
    std::set<u64> plt_stub_starts_;
};

}  // namespace ttyd::analysis
