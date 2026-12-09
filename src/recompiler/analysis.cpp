#include "recompiler/analysis.h"

#include <algorithm>

#include "recompiler/analysis_internal.h"

namespace ttyd {

std::string seed_names(u32 mask) {
    static constexpr std::pair<u32, const char*> names[] = {
        {SeedFde, "fde"}, {SeedExport, "export"}, {SeedDtInit, "dt_init"}, {SeedDtFini, "dt_fini"}, {SeedInitArray, "init_array"},
        {SeedFiniArray, "fini_array"}, {SeedEntry, "entry"}, {SeedAddrData, "addr_data"}, {SeedAddrAdr, "addr_adr"}, {SeedBl, "bl"},
        {SeedTailCall, "tail_call"}, {SeedPltStub, "plt_stub"}, {SeedHint, "hint"}, {SeedLandingPad, "landing_pad"}};
    std::string out;
    for (const auto& [bit, name] : names)
        if (mask & bit) out += (out.empty() ? "" : ",") + std::string(name);
    return out.empty() ? "-" : out;
}

const char* term_name(Term term) {
    switch (term) {
        case Term::Fall: return "fall";
        case Term::Jump: return "jump";
        case Term::Branch: return "branch";
        case Term::Return: return "return";
        case Term::Trap: return "trap";
        case Term::TailCall: return "tail_call";
        case Term::CondTailCall: return "cond_tail_call";
        case Term::Table: return "table";
        case Term::IndirectTail: return "indirect_tail";
        case Term::Unresolved: return "unresolved";
        case Term::NoReturnCall: return "noreturn_call";
        case Term::Boundary: return "boundary";
    }
    return "?";
}

const char* br_class_name(BrClass cls) {
    switch (cls) {
        case BrClass::JumpTable: return "jump_table";
        case BrClass::PltStub: return "plt_stub";
        case BrClass::TailCall: return "tail_call";
        case BrClass::TailCallGot: return "tail_call_got";
        case BrClass::IndirectTail: return "indirect_tail";
        case BrClass::Unresolved: return "unresolved";
    }
    return "?";
}

const char* blr_class_name(BlrClass cls) {
    switch (cls) {
        case BlrClass::Vtable: return "vtable";
        case BlrClass::Got: return "got";
        case BlrClass::Const: return "const";
        case BlrClass::Memory: return "memory";
        case BlrClass::Argument: return "argument";
        case BlrClass::Other: return "other";
    }
    return "?";
}

const char* word_name(Word w) {
    switch (w) {
        case Word::Unknown: return "unknown";
        case Word::Code: return "code";
        case Word::Header: return "nso_header";
        case Word::Literal: return "literal";
        case Word::EmbeddedTable: return "embedded_table";
        case Word::Plt0: return "plt0";
        case Word::Padding: return "padding";
        case Word::DataUndecodable: return "data_undecodable";
        case Word::DeadCode: return "unreachable_in_function";
        case Word::Unreferenced: return "unreferenced_code";
        case Word::HintedData: return "hinted_data";
    }
    return "?";
}

void Queue::add(const std::string& key, u32 module, u64 offset, std::string note) {
    QueueEntry& e = groups[key];
    e.key = key;
    ++e.count;
    ++total;
    e.examples.push_back({module, offset, std::move(note)});
    // Keep the five lowest addresses, whatever order the entries arrive in.
    std::sort(e.examples.begin(), e.examples.end(), [](const QueueExample& a, const QueueExample& b) { return std::tie(a.module, a.offset) < std::tie(b.module, b.offset); });
    if (e.examples.size() > 5) e.examples.pop_back();
}

std::vector<const QueueEntry*> Queue::ranked() const {
    std::vector<const QueueEntry*> out;
    for (const auto& [key, entry] : groups) out.push_back(&entry);
    std::stable_sort(out.begin(), out.end(), [](const QueueEntry* a, const QueueEntry* b) { return a->count > b->count; });
    return out;
}

const Function* ModuleAnalysis::function_at(u64 offset) const {
    auto it = std::upper_bound(functions.begin(), functions.end(), offset, [](u64 v, const Function& f) { return v < f.start; });
    if (it == functions.begin()) return nullptr;
    --it;
    return offset < it->end ? &*it : nullptr;
}

const Function* ModuleAnalysis::function_starting(u64 offset) const {
    const auto it = std::lower_bound(functions.begin(), functions.end(), offset, [](const Function& f, u64 v) { return f.start < v; });
    return it != functions.end() && it->start == offset ? &*it : nullptr;
}

bool ProgramAnalysis::ok() const {
    if (unresolved_br.total != 0 || reachable_undecodable.total != 0 || reachable_unpredictable.total != 0) return false;
    for (const ModuleAnalysis& m : modules)
        if (m.unaccounted_words != 0) return false;
    return true;
}

namespace analysis {

ModuleAnalyzer::ModuleAnalyzer(ProgramAnalysis& program, u32 index, const Hints& hints)
    : program_(program), out_(program.modules[index]), hints_(hints), index_(index) {
    text_size_ = module().nso.text.size & ~u64{3};
    owner_.assign(text_size_ / 4, 0);
    table_word_.assign(text_size_ / 4, 0);
    for (const Relocation& r : module().info.relocation_table)
        if (r.type != R_AARCH64_NONE) reloc_by_place_[r.offset] = &r;
}

void ModuleAnalyzer::run() {
    index_unwind();
    collect_seeds();
    descend();
    while (!deferred_.empty() || !provisional_.empty()) {
        check_memory();
        if (!deferred_.empty()) resolve_deferred_tables();
        else resolve_provisional();
        descend();
    }
    validate_tables();
    finalize_functions();
    finish_address_taken();
    classify_words();
    scan_lse();
    totals();
}

}  // namespace analysis

ProgramAnalysis analyze_program(const LinkedProgram& program, const Hints& hints, std::string_view only) {
    ProgramAnalysis result;
    result.program = &program;
    result.modules.resize(program.modules.size());
    for (size_t i = 0; i < program.modules.size(); ++i) {
        result.modules[i].module = &program.modules[i];
        result.modules[i].index = static_cast<u32>(i);
    }
    // main and sdk are analysed in one run, one after the other on this thread.
    bool found = only.empty();
    for (size_t i = 0; i < program.modules.size(); ++i) {
        if (!only.empty() && program.modules[i].nso.name != only) continue;
        found = true;
        result.modules[i].analyzed = true;
        analysis::ModuleAnalyzer analyzer(result, static_cast<u32>(i), hints);
        analyzer.run();
    }
    if (!found) fail("no module named '{}': use main or sdk", only);
    analysis::resolve_plt_targets(result);
    return result;
}

}  // namespace ttyd
