#pragma once
// Function discovery and analysis of the linked modules (DESIGN.txt section 2): seeds, recursive
// descent, control-flow graphs, jump tables, PLT stubs, indirect-call sites and an account of every
// word of .text. ttyd-tool recompile --stage analysis writes the results.
//
// All addresses in these structures are module offsets (guest address minus the module base).

#include <map>

#include "recompiler/a64.h"
#include "recompiler/hints.h"
#include "recompiler/link.h"

namespace ttyd {

// Where a function start came from. A function usually has several sources.
enum Seed : u32 {
    SeedFde = 1u << 0,        // frame description entry (unwind table)
    SeedExport = 1u << 1,     // exported symbol
    SeedDtInit = 1u << 2,     // DT_INIT
    SeedDtFini = 1u << 3,     // DT_FINI
    SeedInitArray = 1u << 4,  // DT_INIT_ARRAY entry
    SeedFiniArray = 1u << 5,  // DT_FINI_ARRAY entry
    SeedEntry = 1u << 6,      // the module entry (first instruction of .text)
    SeedAddrData = 1u << 7,   // relocated pointer in rodata or data
    SeedAddrAdr = 1u << 8,    // ADR, or ADRP + ADD, materialising the address
    SeedBl = 1u << 9,         // BL target
    SeedTailCall = 1u << 10,  // target of a direct branch out of a function
    SeedPltStub = 1u << 11,   // PLT stub found by pattern
    SeedHint = 1u << 12,      // knowledge/hints/recompiler_hints.tsv
    SeedLandingPad = 1u << 13,  // exception handler (not a function start; an extra entry of its function)
};
std::string seed_names(u32 mask);  // "fde,bl"

enum class Term : u8 {
    Fall,          // runs into the next block
    Jump,          // B within the function
    Branch,        // conditional branch within the function (falls through otherwise)
    Return,        // RET, ERET
    Trap,          // BRK, HLT, UDF and similar: control never continues
    TailCall,      // B (or a resolved BR) to another function
    CondTailCall,  // conditional branch to another function (falls through otherwise)
    Table,         // BR through a recovered jump table
    IndirectTail,  // BR to a runtime-loaded target
    Unresolved,    // BR nothing explains
    NoReturnCall,  // BL to a function that never returns, ending the block
    Boundary,      // control flow ends at the end of the function's range or runs into another function
};
const char* term_name(Term term);

struct Block {
    u64 start = 0, end = 0;  // end exclusive
    Term term = Term::Fall;
    u64 target = 0;          // Jump, Branch, TailCall, CondTailCall
    s32 table = -1;          // Table: index into ModuleAnalysis::jump_tables
};

struct Function {
    u64 start = 0, end = 0;  // end exclusive
    u32 sources = 0;
    bool has_fde = false;
    u64 fde_start = 0, fde_end = 0;
    bool plt_stub = false;
    std::vector<Block> blocks;
    u32 calls = 0;          // BL
    u32 tail_calls = 0;     // direct branches (and resolved BR) leaving the function
    u32 indirect_calls = 0; // BLR
    u32 indirect_jumps = 0; // BR that is not a jump table (indirect tail call, unresolved)
    u32 jump_tables = 0;
    u64 code_words = 0;
};

enum class BrClass : u8 { JumpTable, PltStub, TailCall, TailCallGot, IndirectTail, Unresolved };
const char* br_class_name(BrClass cls);
enum class BlrClass : u8 { Vtable, Got, Const, Memory, Argument, Other };
const char* blr_class_name(BlrClass cls);

struct JumpTable {
    u64 branch = 0;     // the BR
    u64 function = 0;   // start of the containing function
    u64 table = 0;      // module offset of the first entry
    u8 entry_size = 0;  // bytes per entry: 1, 2, 4 or 8
    bool entry_signed = false;
    u8 shift = 0;       // left shift applied to an entry
    u64 base = 0;       // module offset added to the scaled entry (0 for absolute tables)
    const char* base_kind = "";  // "table" (entries relative to the table), "label" (ADR) or "absolute"
    u32 count = 0;
    u64 base_site = 0;  // the ADR that built the base (0 when none)
    u64 guard = 0;      // the conditional branch that bounds the index (0 when taken from a hint)
    std::string bound;  // description of the bounds check, e.g. "cmp w8, #12; b.hi"
    std::string pattern;  // e.g. "ldrb+adr+add"
    bool hinted = false;
    bool inferred_extent = false;  // no bounds check in the code: the entry count comes from the table layout
    std::vector<u64> targets;  // per entry, module offsets
};

struct IndirectSite {
    u64 address = 0;
    u64 function = 0;
    bool is_blr = false;
    u8 cls = 0;        // BrClass or BlrClass
    u8 reg = 0;        // register holding the target
    u64 target = 0;    // known guest target (TailCall, TailCallGot, PltStub, Got, Const), else 0
    s32 table = -1;    // jump table index
    bool hinted = false;
    std::string detail;
};

struct PltStub {
    u64 address = 0;
    u64 got_slot = 0;       // module offset of the GOT entry the stub loads
    u32 reloc_type = 0;
    std::string symbol;     // the imported symbol the slot is relocated against
    enum class Target : u8 { Function, Binding, Null, Other } target_kind = Target::Other;
    u64 target = 0;         // guest address stored in the slot (0 = weak null)
    std::string target_module;  // translated module holding the function target
    bool target_is_function_start = false;
    std::string binding_symbol;
};

// What a word of .text is, when it is not an instruction of a function.
enum class Word : u8 {
    Unknown = 0,
    Code,            // reachable instruction of a function
    Header,          // NSO header words at the start of .text (MOD0 block)
    Literal,         // PC-relative literal loaded by an instruction
    EmbeddedTable,   // jump table entries inside .text
    Plt0,            // the PLT's first entry: calls the lazy-binding resolver, which nothing uses
    Padding,         // filler between functions (zero, nop or trap words)
    DataUndecodable, // not an A64 instruction, referenced by nothing we know
    DeadCode,        // decodable, inside a function's range, but unreachable from its entries
    Unreferenced,    // decodable, outside every function's range and reachable from no seed
    HintedData,      // data by a hint row
};
const char* word_name(Word w);

struct DataRange {
    u64 start = 0, end = 0;  // end exclusive
    Word kind = Word::Unknown;
    std::string reason;
};

struct AddressTaken {
    u64 target = 0;
    u64 site = 0;         // instruction or relocation place that takes the address
    u32 source = 0;       // Seed bit: SeedAddrData, SeedAddrAdr, SeedBl, SeedTailCall or SeedLandingPad
    u64 function = 0;     // function containing the target (start), 0 when none
    bool function_start = false;
    std::string note;
};

struct QueueExample {
    u32 module = 0;
    u64 offset = 0;
    std::string note;
};

struct QueueEntry {
    std::string key;
    u64 count = 0;
    std::vector<QueueExample> examples;  // at most 5, the lowest addresses first
};

// A ranked queue: groups of one problem family, largest first.
struct Queue {
    std::string name;
    std::map<std::string, QueueEntry> groups;
    u64 total = 0;
    void add(const std::string& key, u32 module, u64 offset, std::string note = {});
    std::vector<const QueueEntry*> ranked() const;
};

struct LseGuard {
    u32 module = 0;
    u64 function = 0;
    u64 sites = 0;           // LSE instructions in the function
    u64 first_site = 0;
    u64 check = 0;           // the branch that selects the LSE path (0 when none was found)
    u64 load = 0;            // the load of the capability flag
    u64 flag = 0;            // module offset of the flag variable
    std::string flag_symbol;
    std::string form;        // how the check reads, e.g. "ldrb w16, [flag]; cbz w16"
    std::vector<u64> writers;  // instructions that store to the flag
    u64 readers = 0;           // instructions that load it
};

struct ModuleAnalysis {
    const LinkedModule* module = nullptr;
    u32 index = 0;
    bool analyzed = false;  // false for a module a partial run left out
    std::vector<Function> functions;  // sorted by start
    std::vector<JumpTable> jump_tables;
    std::vector<IndirectSite> sites;
    std::vector<PltStub> plt_stubs;
    std::vector<DataRange> data;      // ranges of .text that are not function code, sorted
    std::vector<AddressTaken> address_taken;
    std::vector<u8> word_class;       // Word per text word

    // Totals
    u64 text_words = 0;
    std::map<Word, u64> words_by_class;
    u64 fde_functions = 0, non_fde_functions = 0;
    u64 fde_covered_bytes = 0;
    std::map<std::string, u64> br_by_class, blr_by_class;
    u64 hinted_sites = 0;
    std::vector<LseGuard> lse;
    u64 unaccounted_words = 0;
    u64 getpc_idioms = 0;      // `bl .+8` followed by a data word
    u64 trap_words = 0;        // reached words that hints declare to be traps
    u64 plt0_entries = 0;

    const Function* function_at(u64 offset) const;       // function whose [start, end) holds the offset
    const Function* function_starting(u64 offset) const;
};

struct ProgramAnalysis {
    const LinkedProgram* program = nullptr;
    std::vector<ModuleAnalysis> modules;
    Queue unresolved_br, reachable_undecodable, reachable_unpredictable, reachable_lse, fde_disagreements,
        non_function_targets, unaccounted, non_fde_functions, other;
    std::vector<HintUse> hints_used;
    u64 unresolved_total() const { return unresolved_br.total; }
    // Every .text word accounted for and no unresolved branch, undecodable or unpredictable instruction on a reachable path.
    bool ok() const;
};

// Memory the analysis may use (committed private bytes). The run stops with an error above the hard limit.
inline constexpr u64 kMemoryBudget = u64{2} << 30;
inline constexpr u64 kMemoryHardLimit = u64{3} << 30;

// Runs the analysis over every module of `program` (all in one run: they reference each other), or only over
// the module named by `only` ("main" or "sdk"; empty means both).
ProgramAnalysis analyze_program(const LinkedProgram& program, const Hints& hints, std::string_view only = {});

}  // namespace ttyd
