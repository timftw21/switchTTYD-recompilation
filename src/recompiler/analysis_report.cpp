#include "recompiler/analysis_report.h"

#include <set>

#include "recompiler/disasm.h"

namespace ttyd {

namespace {

std::string hex8(u64 v) { return std::format("0x{:08x}", v); }
std::string hex16(u64 v) { return std::format("0x{:016x}", v); }
const char* yes(bool b) { return b ? "1" : "0"; }

std::string join_hex(const std::vector<u64>& values) {
    std::string out;
    for (const u64 v : values) out += (out.empty() ? "" : ",") + hex8(v);
    return out;
}

// Tabs and newlines would break the TSV.
std::string cell(std::string text) {
    for (char& c : text)
        if (c == '\t' || c == '\n' || c == '\r') c = ' ';
    return text;
}

}  // namespace

void write_analysis_files(const ProgramAnalysis& analysis, const fs::path& dir) {
    std::string functions = "module\tstart\tend\tsize\tguest\tseeds\tblocks\thas_fde\tcalls\ttail_calls\tindirect_calls\tindirect_jumps\tjump_tables\tplt_stub\n";
    std::string tables = "module\tbranch\tfunction\ttable\tentry_size\tsigned\tcount\tbase_kind\tbase\tshift\tguard\tbound\tpattern\thinted\tdistinct_targets\ttargets\n";
    std::string sites = "module\taddress\tfunction\tkind\tclass\treg\ttarget\ttable\thinted\tdetail\n";
    std::string plt = "module\tstub\tgot_slot\treloc\tsymbol\ttarget_kind\ttarget\ttarget_module\ttarget_function_start\tbinding\n";
    std::string data = "module\tstart\tend\tsize\tkind\treason\n";
    std::string taken = "module\ttarget\tsite\tsource\tfunction\tfunction_start\tnote\n";
    for (const ModuleAnalysis& m : analysis.modules) {
        if (!m.analyzed) continue;
        const std::string& name = m.module->nso.name;
        for (const Function& f : m.functions)
            functions += std::format("{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\n", name, hex8(f.start), hex8(f.end), f.end - f.start,
                                     hex16(m.module->base + f.start), seed_names(f.sources), f.blocks.size(), yes(f.has_fde), f.calls, f.tail_calls,
                                     f.indirect_calls, f.indirect_jumps, f.jump_tables, yes(f.plt_stub));
        for (const JumpTable& t : m.jump_tables) {
            std::set<u64> distinct(t.targets.begin(), t.targets.end());
            tables += std::format("{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\n", name, hex8(t.branch), hex8(t.function), hex8(t.table),
                                  t.entry_size, yes(t.entry_signed), t.count, t.base_kind, hex8(t.base), t.shift, t.guard ? hex8(t.guard) : "-",
                                  cell(t.bound), cell(t.pattern), yes(t.hinted), distinct.size(), join_hex(t.targets));
        }
        for (const IndirectSite& s : m.sites)
            sites += std::format("{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\n", name, hex8(s.address), hex8(s.function), s.is_blr ? "blr" : "br",
                                 s.is_blr ? blr_class_name(static_cast<BlrClass>(s.cls)) : br_class_name(static_cast<BrClass>(s.cls)), s.reg,
                                 s.target ? hex16(s.target) : "-", s.table >= 0 ? std::to_string(s.table) : "-", yes(s.hinted), cell(s.detail));
        for (const PltStub& s : m.plt_stubs) {
            static constexpr const char* kinds[] = {"function", "binding", "null", "other"};
            plt += std::format("{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\n", name, hex8(s.address), hex8(s.got_slot),
                               s.reloc_type == R_AARCH64_JUMP_SLOT ? "JUMP_SLOT" : s.reloc_type == R_AARCH64_GLOB_DAT ? "GLOB_DAT" : s.reloc_type == R_AARCH64_ABS64 ? "ABS64" : "other",
                               s.symbol.empty() ? "-" : s.symbol, kinds[static_cast<int>(s.target_kind)], hex16(s.target),
                               s.target_module.empty() ? "-" : s.target_module, s.target_kind == PltStub::Target::Function ? yes(s.target_is_function_start) : "-",
                               s.binding_symbol.empty() ? "-" : s.binding_symbol);
        }
        for (const DataRange& d : m.data)
            data += std::format("{}\t{}\t{}\t{}\t{}\t{}\n", name, hex8(d.start), hex8(d.end), d.end - d.start, word_name(d.kind), cell(d.reason));
        for (const AddressTaken& a : m.address_taken)
            taken += std::format("{}\t{}\t{}\t{}\t{}\t{}\t{}\n", name, hex8(a.target), hex8(a.site), seed_names(a.source), a.function ? hex8(a.function) : "-",
                                 yes(a.function_start), a.note.empty() ? "-" : cell(a.note));
    }
    write_text(dir / "functions.tsv", functions);
    write_text(dir / "jump_tables.tsv", tables);
    write_text(dir / "indirect_sites.tsv", sites);
    write_text(dir / "plt_stubs.tsv", plt);
    write_text(dir / "data_in_text.tsv", data);
    write_text(dir / "address_taken.tsv", taken);
}

namespace {

void write_queue(JsonWriter& json, const ProgramAnalysis& analysis, const Disassembler& llvm, const Queue& queue) {
    json.begin_object();
    json.field("total", queue.total).field("groups", queue.groups.size());
    json.key("entries").begin_array();
    for (const QueueEntry* e : queue.ranked()) {
        json.begin_object().field("key", e->key).field("count", e->count);
        json.key("examples").begin_array();
        for (const QueueExample& x : e->examples) {
            const LinkedModule& m = analysis.program->modules[x.module];
            json.begin_object().field("module", m.nso.name).field("offset", hex8(x.offset)).field("guest", hex16(m.base + x.offset));
            if (x.offset <= m.text_size() && m.text_size() - x.offset >= 4) {
                const u32 word = load<u32>(m.nso.image.data() + x.offset);
                std::string theirs;
                json.field("word", std::format("{:08x}", word));
                json.field("ours", a64::decode(word).valid() ? a64::to_string(a64::decode(word)) : std::string("(not an instruction)"));
                json.field("llvm", llvm.disassemble(word, x.offset, theirs) ? theirs : std::string("(not an instruction)"));
            }
            if (!x.note.empty()) json.field("note", x.note);
            json.end_object();
        }
        json.end_array();
        json.end_object();
    }
    json.end_array();
    json.end_object();
}

}  // namespace

void describe_analysis(const ProgramAnalysis& analysis, const Hints& hints, JsonWriter& json) {
    const Disassembler llvm;
    json.key("gate").begin_object();
    u64 unaccounted = 0;
    for (const ModuleAnalysis& m : analysis.modules) unaccounted += m.unaccounted_words;
    json.field("unresolved_br", analysis.unresolved_br.total).field("reachable_undecodable", analysis.reachable_undecodable.total);
    json.field("reachable_unpredictable", analysis.reachable_unpredictable.total).field("unaccounted_text_words", unaccounted);
    json.end_object();

    json.key("modules").begin_array();
    for (const ModuleAnalysis& m : analysis.modules) {
        if (!m.analyzed) continue;
        const LinkedModule& lm = *m.module;
        json.begin_object().field("name", lm.nso.name).field("text_bytes", lm.text_size()).field("text_words", m.text_words);
        json.key("functions").begin_object();
        json.field("total", m.functions.size()).field("with_fde", m.fde_functions).field("without_fde", m.non_fde_functions);
        u64 blocks = 0, calls = 0, tail = 0, blr = 0, br = 0;
        for (const Function& f : m.functions) {
            blocks += f.blocks.size();
            calls += f.calls;
            tail += f.tail_calls;
            blr += f.indirect_calls;
            br += f.indirect_jumps;
        }
        json.field("blocks", blocks).field("bl_calls", calls).field("direct_tail_calls", tail).field("blr_sites", blr).field("br_not_table", br);
        json.end_object();
        json.key("unwind").begin_object();
        json.field("fdes", lm.info.unwind.fde_count).field("covered_bytes", m.fde_covered_bytes);
        json.field("text_coverage", lm.text_size() ? static_cast<double>(m.fde_covered_bytes) / static_cast<double>(lm.text_size()) : 0.0);
        json.field("functions_with_exception_tables", lm.info.unwind.fdes_with_lsda).field("landing_pads", lm.info.unwind.landing_pads.size());
        json.end_object();
        json.key("text").begin_object();
        const u64 code = m.words_by_class.contains(Word::Code) ? m.words_by_class.at(Word::Code) : 0;
        json.field("bytes_in_code", code * 4).field("bytes_in_data", (m.text_words - code) * 4);
        json.key("by_class_bytes").begin_object();
        for (const auto& [kind, words] : m.words_by_class) json.field(word_name(kind), words * 4);
        json.end_object();
        json.field("unaccounted_words", m.unaccounted_words);
        json.end_object();
        json.key("jump_tables").begin_object();
        u64 entries = 0, hinted = 0;
        std::map<std::string, u64> shapes;
        for (const JumpTable& t : m.jump_tables) {
            entries += t.count;
            hinted += t.hinted;
            shapes[std::format("{}-byte {}entries, {} base", t.entry_size, t.entry_signed ? "signed " : "", t.base_kind)]++;
        }
        json.field("count", m.jump_tables.size()).field("entries", entries).field("from_hints", hinted);
        json.key("shapes").begin_object();
        for (const auto& [shape, n] : shapes) json.field(shape, n);
        json.end_object();
        json.end_object();
        json.key("br").begin_object();
        for (const auto& [cls, n] : m.br_by_class) json.field(cls, n);
        json.end_object();
        json.key("blr").begin_object();
        for (const auto& [cls, n] : m.blr_by_class) json.field(cls, n);
        json.end_object();
        json.key("plt_stubs").begin_object();
        std::map<std::string, u64> targets;
        u64 not_function_start = 0;
        for (const PltStub& s : m.plt_stubs) {
            static constexpr const char* kinds[] = {"function", "binding", "null", "other"};
            targets[kinds[static_cast<int>(s.target_kind)]]++;
            if (s.target_kind == PltStub::Target::Function && !s.target_is_function_start) ++not_function_start;
        }
        json.field("count", m.plt_stubs.size());
        for (const auto& [kind, n] : targets) json.field(std::string("to_") + kind, n);
        json.field("function_targets_that_are_not_function_starts", not_function_start);
        json.end_object();
        u64 non_start = 0;
        for (const AddressTaken& a : m.address_taken) non_start += !a.function_start;
        json.key("address_taken").begin_object().field("total", m.address_taken.size()).field("not_function_starts", non_start).end_object();
        json.field("get_pc_idioms", m.getpc_idioms).field("plt0_entries", m.plt0_entries).field("trap_word_sites", m.trap_words);
        json.end_object();
    }
    json.end_array();

    json.key("lse_atomics").begin_object();
    json.field("note", "ARMv8.1 LSE instructions and the selecting branches identified in their functions");
    json.key("functions").begin_array();
    for (const ModuleAnalysis& m : analysis.modules)
        for (const LseGuard& g : m.lse) {
            json.begin_object().field("module", m.module->nso.name).field("function", hex8(g.function)).field("lse_instructions", g.sites);
            json.field("first_lse_instruction", hex8(g.first_site));
            if (g.check) {
                json.field("selecting_branch", hex8(g.check)).field("flag_load", hex8(g.load)).field("flag_address", hex8(g.flag));
                json.field("flag_symbol", g.flag_symbol.empty() ? "-" : g.flag_symbol).field("check", g.form);
                json.field("flag_loads", g.readers);
                json.key("flag_stores").begin_array();
                for (const u64 w : g.writers) json.value(hex8(w));
                json.end_array();
            } else {
                json.field("selecting_branch", "not found");
            }
            json.end_object();
        }
    json.end_array();
    json.end_object();

    json.key("queues").begin_object();
    const std::pair<const char*, const Queue*> queues[] = {
        {"unresolved_br", &analysis.unresolved_br},
        {"reachable_undecodable", &analysis.reachable_undecodable},
        {"reachable_unpredictable", &analysis.reachable_unpredictable},
        {"reachable_lse", &analysis.reachable_lse},
        {"fde_disagreements", &analysis.fde_disagreements},
        {"non_function_address_taken_targets", &analysis.non_function_targets},
        {"unaccounted_text", &analysis.unaccounted},
        {"functions_without_fde", &analysis.non_fde_functions},
        {"other", &analysis.other},
    };
    for (const auto& [name, queue] : queues) {
        json.key(name);
        write_queue(json, analysis, llvm, *queue);
    }
    json.end_object();

    json.key("hints").begin_object();
    json.field("file", hints.file.empty() ? "-" : hints.file).field("rows", hints.rows.size());
    std::set<size_t> used;
    json.key("used").begin_array();
    for (const HintUse& u : analysis.hints_used) {
        used.insert(u.row);
        const Hint& h = hints.rows[u.row];
        json.begin_object().field("line", h.line).field("kind", h.kind).field("module", h.module);
        json.field("address", h.has_address ? hex8(h.address) : "-").field("effect", u.effect).field("evidence", h.evidence).end_object();
    }
    for (size_t k = 0; k < hints.rows.size(); ++k) {
        const Hint& h = hints.rows[k];
        if (h.kind != "native_export") continue;
        for (const Binding& b : analysis.program->bindings)
            if (b.symbol == h.get("symbol") && b.reason == "marked native") {
                used.insert(k);
                json.begin_object().field("line", h.line).field("kind", h.kind).field("module", h.module).field("address", "-");
                json.field("effect", "importers get a binding").field("evidence", h.evidence).end_object();
            }
    }
    json.end_array();
    json.key("unused").begin_array();
    for (size_t k = 0; k < hints.rows.size(); ++k)
        if (!used.contains(k)) json.begin_object().field("line", hints.rows[k].line).field("kind", hints.rows[k].kind).end_object();
    json.end_array();
    json.end_object();

    json.key("files").begin_array();
    for (const char* f : {"functions.tsv", "jump_tables.tsv", "indirect_sites.tsv", "plt_stubs.tsv", "data_in_text.tsv", "address_taken.tsv"}) json.value(f);
    json.end_array();
}

}  // namespace ttyd
