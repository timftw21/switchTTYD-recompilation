#include "recompiler/census.h"

#include <exception>
#include <map>
#include <thread>
#include <tuple>
#include <unordered_map>

#include "recompiler/disasm.h"

namespace ttyd {

namespace {

bool is_ident(char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_'; }

// x0-x30, w0-w30, b/h/s/d/q/v0-v31 -> register class letter.
bool is_numbered_register(std::string_view tok) {
    if (tok.size() < 2 || tok.size() > 3) return false;
    if (std::string_view("xwbhsdqv").find(tok[0]) == std::string_view::npos) return false;
    int n = 0;
    for (char c : tok.substr(1)) {
        if (c < '0' || c > '9') return false;
        n = n * 10 + (c - '0');
    }
    return (tok[0] == 'x' || tok[0] == 'w') ? n <= 30 : n <= 31;
}

void split(std::string_view text, std::string_view& mnemonic, std::string_view& operands) {
    text = text.substr(0, text.find("//"));
    const size_t end = text.find_last_not_of(" \t\r\n");
    if (end != std::string_view::npos) text = text.substr(0, end + 1);
    while (!text.empty() && (text.front() == '\t' || text.front() == ' ')) text.remove_prefix(1);
    const size_t gap = text.find_first_of("\t ");
    mnemonic = text.substr(0, gap);
    operands = gap == std::string_view::npos ? std::string_view{} : text.substr(gap + 1);
    while (!operands.empty() && (operands.front() == '\t' || operands.front() == ' ')) operands.remove_prefix(1);
}

struct Counts {
    std::unordered_map<std::string, u64> forms, mnemonics;
    std::vector<std::pair<u64, std::string>> svcs;
    std::vector<std::tuple<u64, u32, std::string>> undecodable_sites;  // offset, word, later-ISA decoding
    u64 words = 0, undecodable = 0, later_isa = 0;
};

Counts sweep(const NsoModule& m, const Disassembler& disasm, const Disassembler& later) {
    Counts c;
    std::string text;
    for (u64 at = 0; at + 4 <= m.text.size; at += 4) {
        const u32 word = load<u32>(m.image.data() + at);
        ++c.words;
        if (!disasm.disassemble(word, at, text)) {
            ++c.undecodable;
            std::string newer;
            if (later.disassemble(word, at, newer)) {
                ++c.later_isa;
                newer = std::string(instruction_form(newer));
            }
            c.undecodable_sites.emplace_back(at, word, std::move(newer));
            continue;
        }
        std::string_view mnemonic, operands;
        split(text, mnemonic, operands);
        c.mnemonics[std::string(mnemonic)]++;
        if (mnemonic == "svc") {
            c.svcs.emplace_back(at, std::string(operands));
            c.forms["svc " + std::string(operands)]++;
        } else {
            c.forms[instruction_form(text)]++;
        }
    }
    return c;
}

std::string tsv_table(const std::vector<NsoModule>& modules, const std::vector<Counts>& counts,
                      std::unordered_map<std::string, u64> Counts::*field, std::string_view first_column) {
    std::map<std::string, std::vector<u64>> rows;
    for (size_t i = 0; i < counts.size(); ++i)
        for (const auto& [key, n] : counts[i].*field) {
            auto& row = rows[key];
            row.resize(modules.size());
            row[i] = n;
        }
    std::vector<std::pair<std::string, std::vector<u64>>> sorted(rows.begin(), rows.end());
    std::stable_sort(sorted.begin(), sorted.end(), [](const auto& a, const auto& b) {
        u64 ta = 0, tb = 0;
        for (u64 n : a.second) ta += n;
        for (u64 n : b.second) tb += n;
        return ta > tb;
    });
    std::string out(first_column);
    for (const auto& m : modules) out += "\t" + m.name;
    out += "\ttotal\n";
    for (const auto& [key, row] : sorted) {
        u64 total = 0;
        out += key;
        for (u64 n : row) {
            out += std::format("\t{}", n);
            total += n;
        }
        out += std::format("\t{}\n", total);
    }
    return out;
}

}  // namespace

std::string instruction_form(std::string_view disassembly) {
    std::string_view mnemonic, ops;
    split(disassembly, mnemonic, ops);
    std::string out(mnemonic);
    if (ops.empty()) return out;
    out += ' ';
    for (size_t i = 0; i < ops.size();) {
        const char c = ops[i];
        if (c == '#') {
            out += '#';
            ++i;
            while (i < ops.size() && ops[i] != ',' && ops[i] != ']' && ops[i] != '}' && ops[i] != ' ') ++i;
        } else if (c >= '0' && c <= '9') {
            const size_t start = i;
            while (i < ops.size() && is_ident(ops[i])) ++i;
            // The digits in v0.2s and v0.4s specify different operations.
            if (start && ops[start - 1] == '.') out += ops.substr(start, i - start);
            else out += '#';
        } else if (is_ident(c)) {
            const size_t start = i;
            while (i < ops.size() && is_ident(ops[i])) ++i;
            const std::string_view tok = ops.substr(start, i - start);
            if (is_numbered_register(tok)) out += tok[0];
            else out += tok;
        } else {
            out += c;
            ++i;
        }
    }
    return out;
}

void write_instruction_census(const std::vector<NsoModule>& modules, const fs::path& knowledge, JsonWriter& summary) {
    // The Switch CPU decodes ARMv8.0-A. A second decoder with later extensions tells
    // instructions the A57 lacks apart from data embedded in .text.
    constexpr const char* later_features = "+v8.5a,+lse,+rcpc,+fullfp16,+dotprod,+crc,+aes,+sha2,+sha3,+sm4,+sve,+sve2";
    std::vector<std::unique_ptr<Disassembler>> contexts, later;
    for (size_t i = 0; i < modules.size(); ++i) {
        contexts.push_back(std::make_unique<Disassembler>());
        later.push_back(std::make_unique<Disassembler>("generic", later_features));
    }
    std::vector<Counts> counts(modules.size());
    std::vector<std::exception_ptr> errors(modules.size());
    {
        std::vector<std::jthread> workers;
        const size_t count = std::min<size_t>(3, modules.size());
        for (size_t worker = 0; worker < count; ++worker)
            workers.emplace_back([&, worker, count] {
                for (size_t i = worker; i < modules.size(); i += count) {
                    try { counts[i] = sweep(modules[i], *contexts[i], *later[i]); }
                    catch (...) { errors[i] = std::current_exception(); return; }
                }
            });
    }
    for (const auto& error : errors)
        if (error) std::rethrow_exception(error);

    write_text(knowledge / "instruction_mnemonics.tsv", tsv_table(modules, counts, &Counts::mnemonics, "mnemonic"));
    write_text(knowledge / "instruction_forms.tsv", tsv_table(modules, counts, &Counts::forms, "form"));
    std::string svc = "module\toffset\tinstruction\n";
    for (size_t i = 0; i < modules.size(); ++i)
        for (const auto& [at, imm] : counts[i].svcs) svc += std::format("{}\t0x{:08x}\tsvc {}\n", modules[i].name, at, imm);
    write_text(knowledge / "svc_sites.tsv", svc);
    std::string bad = "module\toffset\tword\tlater_isa_form\n";
    for (size_t i = 0; i < modules.size(); ++i)
        for (const auto& [at, word, newer] : counts[i].undecodable_sites)
            bad += std::format("{}\t0x{:08x}\t{:08x}\t{}\n", modules[i].name, at, word, newer.empty() ? "-" : newer);
    write_text(knowledge / "undecodable_words.tsv", bad);

    summary.begin_object();
    summary.field("method", "linear sweep of .text with the LLVM AArch64 disassembler for Cortex-A57 (ARMv8.0-A)");
    summary.key("modules").begin_array();
    for (size_t i = 0; i < modules.size(); ++i) {
        const Counts& c = counts[i];
        summary.begin_object().field("name", modules[i].name).field("words", c.words);
        summary.field("undecodable_words", c.undecodable).field("undecodable_but_later_isa", c.later_isa).field("mnemonics", c.mnemonics.size());
        summary.field("forms", c.forms.size()).field("svc_instructions", c.svcs.size()).end_object();
    }
    summary.end_array();
    std::map<std::string, u64> all;
    for (const auto& c : counts)
        for (const auto& [k, n] : c.mnemonics) all[k] += n;
    summary.field("distinct_mnemonics", all.size());
    summary.field("files", "instruction_mnemonics.tsv, instruction_forms.tsv, svc_sites.tsv, undecodable_words.tsv");
    summary.end_object();
}

}  // namespace ttyd
