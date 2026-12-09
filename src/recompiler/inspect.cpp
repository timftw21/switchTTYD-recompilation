#include <algorithm>
#include <charconv>
#include <map>
#include <set>

#include "cpu/layout.h"
#include "install/supported.h"
#include "recompiler/a64.h"
#include "recompiler/disasm.h"
#include "recompiler/nso.h"
#include "recompiler/recompile.h"

namespace ttyd {

namespace {

// The default window is 16 instructions (or 8-byte words) on each side; see --window.

struct Tsv {
    std::vector<std::string> columns;
    std::vector<std::vector<std::string>> rows;
    int column(std::string_view name) const {
        for (size_t i = 0; i < columns.size(); ++i)
            if (columns[i] == name) return static_cast<int>(i);
        return -1;
    }
};

std::vector<std::string> split_tabs(std::string_view line) {
    std::vector<std::string> out;
    size_t start = 0;
    for (;;) {
        const size_t at = line.find('\t', start);
        out.emplace_back(line.substr(start, at == std::string_view::npos ? at : at - start));
        if (at == std::string_view::npos) return out;
        start = at + 1;
    }
}

// The analysis files are optional: inspect works from the extracted modules alone.
std::optional<Tsv> read_tsv(const fs::path& path) {
    if (!fs::exists(path)) return std::nullopt;
    const std::vector<u8> bytes = read_file(path);
    const std::string_view text(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    Tsv tsv;
    size_t start = 0;
    while (start < text.size()) {
        size_t end = text.find('\n', start);
        if (end == std::string_view::npos) end = text.size();
        std::string_view line = text.substr(start, end - start);
        if (line.ends_with('\r')) line.remove_suffix(1);
        start = end + 1;
        if (line.empty()) continue;
        if (tsv.columns.empty()) tsv.columns = split_tabs(line);
        else {
            auto row = split_tabs(line);
            if (row.size() != tsv.columns.size()) fail("{}: incomplete analysis row", display(path));
            tsv.rows.push_back(std::move(row));
        }
    }
    return tsv;
}

std::optional<u64> parse_offset(std::string_view text) {
    if (text.starts_with("0x") || text.starts_with("0X")) text.remove_prefix(2);
    if (text.empty()) return std::nullopt;
    u64 value = 0;
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value, 16);
    if (error != std::errc{} || end != text.data() + text.size()) return std::nullopt;
    return value;
}

std::string hex8(u64 value) { return std::format("0x{:08x}", value); }

struct Analysis {
    std::string module;
    std::optional<Tsv> functions, jump_tables, sites, plt, data, taken;
};

// Row of `tsv` whose `key` column (a hex number) equals `value`.
const std::vector<std::string>* find_row(const std::optional<Tsv>& tsv, const std::string& module, std::string_view key, u64 value) {
    if (!tsv) return nullptr;
    const int module_column = tsv->column("module");
    const int key_column = tsv->column(key);
    if (key_column < 0 || module_column < 0) return nullptr;
    for (const auto& row : tsv->rows)
        if (row[static_cast<size_t>(module_column)] == module)
            if (const auto v = parse_offset(row[static_cast<size_t>(key_column)]); v && *v == value) return &row;
    return nullptr;
}

// Row of a range table (start, end) containing `value`.
const std::vector<std::string>* find_range(const std::optional<Tsv>& tsv, const std::string& module, u64 value) {
    if (!tsv) return nullptr;
    const int module_column = tsv->column("module"), start_column = tsv->column("start"), end_column = tsv->column("end");
    if (module_column < 0 || start_column < 0 || end_column < 0) return nullptr;
    for (const auto& row : tsv->rows) {
        if (row[static_cast<size_t>(module_column)] != module) continue;
        const auto start = parse_offset(row[static_cast<size_t>(start_column)]), end = parse_offset(row[static_cast<size_t>(end_column)]);
        if (start && end && value >= *start && value < *end) return &row;
    }
    return nullptr;
}

void write_row(JsonWriter& json, const Tsv& tsv, const std::vector<std::string>& row) {
    json.begin_object();
    for (size_t i = 0; i < tsv.columns.size() && i < row.size(); ++i) json.field(tsv.columns[i], row[i]);
    json.end_object();
}

// All rows of `tsv` for the module whose `key` column equals `value`.
void write_rows_matching(JsonWriter& json, const std::optional<Tsv>& tsv, const std::string& module, std::string_view key, u64 value) {
    if (!tsv) return;
    const int module_column = tsv->column("module");
    const int key_column = tsv->column(key);
    if (key_column < 0 || module_column < 0) return;
    for (const auto& row : tsv->rows)
        if (row[static_cast<size_t>(module_column)] == module)
            if (const auto v = parse_offset(row[static_cast<size_t>(key_column)]); v && *v == value) write_row(json, *tsv, row);
}

std::string branch_note(const a64::Insn& insn, u64 offset) {
    switch (insn.op) {
        case a64::Op::B: case a64::Op::Bl: case a64::Op::BCond: case a64::Op::Cbz: case a64::Op::Cbnz:
        case a64::Op::Tbz: case a64::Op::Tbnz:
            return std::format("target {}", hex8(offset + static_cast<u64>(insn.imm)));
        case a64::Op::Adr: case a64::Op::Adrp:
            return std::format("address {}", hex8(insn.op == a64::Op::Adrp ? (offset & ~u64{0xFFF}) + static_cast<u64>(insn.imm) : offset + static_cast<u64>(insn.imm)));
        case a64::Op::Ldr:
            if (insn.addr == a64::AddrMode::Literal) return std::format("literal at {}", hex8(offset + static_cast<u64>(insn.imm)));
            return {};
        default: return {};
    }
}

}  // namespace

int command_inspect(const InstallPaths& paths, std::string_view module_name, std::string_view where, int window, JsonWriter& result) {
    if (module_name != "rtld" && module_name != "main" && module_name != "subsdk0" && module_name != "sdk")
        fail("unknown module '{}': use rtld, main, subsdk0 or sdk", module_name);
    const fs::path nso_path = paths.local / "exefs" / std::string(module_name);
    if (!fs::exists(nso_path)) fail("{} not found; run ttyd-tool extract first", display(nso_path));
    const NsoModule nso = load_nso(read_file(nso_path), std::string(module_name));
    const ModuleInfo info = analyze_module(nso);

    // Placement of the translated modules, to accept guest addresses as well as module offsets.
    u64 guest_base = 0;
    bool translated = false;
    {
        u64 next = layout::kArenaBase;
        for (const char* name : {"main", "sdk"}) {
            if (module_name == name) {
                guest_base = next;
                translated = true;
                break;
            }
            const fs::path p = paths.local / "exefs" / name;
            if (!fs::exists(p)) break;
            next = layout::align_up(next + load_nso(read_file(p), name).image_end(), layout::kModuleAlignment);
        }
    }

    // "callers:<symbol | 0xoffset>": every direct call (bl) and tail call (b) in this module's text that reaches the function, directly
    // or through one of this module's PLT stubs for the symbol. For a symbol main imports, the callers are main's functions.
    if (where.starts_with("callers:")) {
        const std::string wanted(where.substr(8));
        std::set<u64> targets;
        if (wanted.starts_with("0x") || wanted.starts_with("0X")) {
            const auto number = parse_offset(wanted);
            if (!number) fail("'{}' is not a hex number", wanted);
            u64 target = *number;
            if (translated && target >= layout::kArenaBase) {
                if (target < guest_base) fail("guest address 0x{:x} is below {}", target, module_name);
                target -= guest_base;
            }
            if (target >= nso.text.size || target % 4) fail("caller target 0x{:x} is outside text or misaligned", target);
            targets.insert(target);
        } else {
            for (const ElfSymbol& s : info.symbols)
                if (s.has_image_offset() && s.name == wanted) targets.insert(s.value);
            if (const auto plt = read_tsv(paths.local / "recompiler" / "analysis" / "plt_stubs.tsv")) {
                const int module_column = plt->column("module"), stub_column = plt->column("stub"), symbol_column = plt->column("symbol");
                if (module_column < 0 || stub_column < 0 || symbol_column < 0) fail("invalid PLT analysis header");
                for (const auto& row : plt->rows)
                    if (row[static_cast<size_t>(module_column)] == module_name && row[static_cast<size_t>(symbol_column)] == wanted)
                        if (const auto stub = parse_offset(row[static_cast<size_t>(stub_column)])) targets.insert(*stub);
            }
        }
        const std::optional<Tsv> functions = read_tsv(paths.local / "recompiler" / "analysis" / "functions.tsv");
        result.field("module", std::string(module_name)).field("callers_of", wanted);
        result.key("targets").begin_array();
        for (const u64 t : targets) result.value(hex8(t));
        result.end_array().key("callers").begin_array();
        for (u64 at = 0; at + 4 <= (nso.text.size & ~u64{3}); at += 4) {
            const a64::Insn insn = a64::decode(load<u32>(nso.image.data() + at));
            if (!insn.valid() || (insn.op != a64::Op::Bl && insn.op != a64::Op::B)) continue;
            if (!targets.contains(at + static_cast<u64>(insn.imm))) continue;
            result.begin_object().field("offset", hex8(at)).field("kind", insn.op == a64::Op::Bl ? "bl" : "b");
            if (const auto* row = find_range(functions, std::string(module_name), at)) result.field("function", (*row)[static_cast<size_t>(functions->column("start"))]);
            result.end_object();
        }
        result.end_array();
        return 0;
    }

    // Resolve the address: "0x..." (offset or guest address), an exported symbol, or bare hex digits.
    u64 offset = 0;
    std::string symbol_requested;
    std::optional<u64> number;
    if (where.starts_with("0x") || where.starts_with("0X")) {
        number = parse_offset(where);
        if (!number) fail("'{}' is not a hex number", where);
    }
    if (!number) {
        for (const ElfSymbol& s : info.symbols)
            if (s.defined() && s.name == where) {
                if (!s.has_image_offset()) fail("'{}' has no address in {}'s module image", where, module_name);
                number = s.value;
                symbol_requested = s.name;
                break;
            }
    }
    if (!number) number = parse_offset(where);
    if (!number) {
        std::string near;
        int found = 0;
        for (const ElfSymbol& s : info.symbols)
            if (s.has_image_offset() && s.name.find(where) != std::string::npos && found++ < 5) near += (near.empty() ? "" : ", ") + s.name;
        fail("'{}' is not an address or an exported symbol of {}{}", where, module_name, near.empty() ? "" : "; similar: " + near);
    }
    offset = *number;
    if (translated && offset >= layout::kArenaBase) {
        if (offset < guest_base) fail("guest address 0x{:x} is below {}", offset, module_name);
        offset -= guest_base;
    }
    if (offset >= nso.image_end()) fail("offset 0x{:x} is outside {} (image size 0x{:x})", offset, module_name, nso.image_end());

    const char* section = "none";
    if (offset < nso.text.size) section = "text";
    else if (offset >= nso.rodata.memory_offset && offset - nso.rodata.memory_offset < nso.rodata.size) section = "rodata";
    else if (offset >= nso.data.memory_offset) section = offset - nso.data.memory_offset < nso.data.size ? "data" : "bss";

    result.field("module", std::string(module_name));
    result.field("offset", hex8(offset));
    if (translated) result.field("guest", std::format("0x{:016x}", guest_base + offset));
    result.field("section", section);
    if (!symbol_requested.empty()) result.field("symbol", symbol_requested);

    // Symbols: the one containing the address and the nearest on each side.
    std::vector<const ElfSymbol*> defined;
    for (const ElfSymbol& s : info.symbols)
        if (s.has_image_offset() && s.type != 3) defined.push_back(&s);
    std::stable_sort(defined.begin(), defined.end(), [](const ElfSymbol* a, const ElfSymbol* b) { return std::pair(a->value, a->name) < std::pair(b->value, b->name); });
    auto write_symbol = [&](const ElfSymbol& s) {
        result.begin_object().field("name", s.name).field("value", hex8(s.value)).field("size", s.size);
        result.field("type", symbol_type_name(s.type)).field("bind", symbol_bind_name(s.bind)).end_object();
    };
    result.key("symbols").begin_object();
    const auto upper = std::upper_bound(defined.begin(), defined.end(), offset, [](u64 v, const ElfSymbol* s) { return v < s->value; });
    result.key("containing");
    {
        bool written = false;
        for (auto it = upper; it != defined.begin();) {
            --it;
            if (offset - (*it)->value < (*it)->size) {
                write_symbol(**it);
                written = true;
                break;
            }
        }
        if (!written) result.null();
    }
    result.key("before").begin_array();
    {
        auto it = upper;
        for (int n = 0; n < 3 && it != defined.begin(); ++n) write_symbol(**--it);
    }
    result.end_array();
    result.key("after").begin_array();
    for (auto it = upper; it != defined.end() && it - upper < 3; ++it) write_symbol(**it);
    result.end_array();
    result.end_object();

    // Analysis results, when `recompile --stage analysis` has run.
    const fs::path dir = paths.local / "recompiler" / "analysis";
    Analysis a;
    a.module = std::string(module_name);
    a.functions = read_tsv(dir / "functions.tsv");
    a.jump_tables = read_tsv(dir / "jump_tables.tsv");
    a.sites = read_tsv(dir / "indirect_sites.tsv");
    a.plt = read_tsv(dir / "plt_stubs.tsv");
    a.data = read_tsv(dir / "data_in_text.tsv");
    a.taken = read_tsv(dir / "address_taken.tsv");
    result.field("analysis_available", a.functions.has_value());
    const std::vector<std::string>* function = find_range(a.functions, a.module, offset);
    result.key("function");
    if (function) write_row(result, *a.functions, *function);
    else result.null();
    result.key("data_range");
    if (const auto* row = find_range(a.data, a.module, offset)) write_row(result, *a.data, *row);
    else result.null();
    result.key("address_taken_here").begin_array();
    write_rows_matching(result, a.taken, a.module, "target", offset);
    result.end_array();

    // Contents.
    const u64 aligned = offset & ~u64{3};
    if (std::string_view(section) == "text") {
        const Disassembler llvm;
        const u64 text_end = nso.text.size & ~u64{3};
        const u64 first = aligned > u64{4} * static_cast<u64>(window) ? aligned - u64{4} * static_cast<u64>(window) : 0;
        const u64 last = std::min(text_end, aligned + u64{4} * static_cast<u64>(window) + 4);
        std::map<u64, std::string> function_starts;
        if (a.functions) {
            const int module_column = a.functions->column("module"), start_column = a.functions->column("start"), seeds_column = a.functions->column("seeds");
            if (module_column < 0 || start_column < 0 || seeds_column < 0) fail("invalid function analysis header");
            for (const auto& row : a.functions->rows) {
                if (row[static_cast<size_t>(module_column)] != a.module) continue;
                const auto start = parse_offset(row[static_cast<size_t>(start_column)]);
                if (start && *start >= first && *start < last) function_starts[*start] = row[static_cast<size_t>(seeds_column)];
            }
        }
        result.key("instructions").begin_array();
        for (u64 at = first; at < last; at += 4) {
            const u32 word = load<u32>(nso.image.data() + at);
            const a64::Insn insn = a64::decode(word);
            std::string theirs;
            const bool llvm_ok = llvm.disassemble(word, at, theirs);
            result.begin_object().field("offset", hex8(at));
            if (translated) result.field("guest", std::format("0x{:016x}", guest_base + at));
            result.field("word", std::format("{:08x}", word));
            result.field("ours", insn.valid() ? a64::to_string(insn) : std::string("(not an instruction)"));
            result.field("llvm", llvm_ok ? theirs : std::string("(not an instruction)"));
            if (at == aligned) result.field("here", true);
            if (const std::string note = insn.valid() ? branch_note(insn, at) : std::string(); !note.empty()) result.field("note", note);
            if (insn.valid() && insn.feature == a64::Feature::Lse) result.field("lse", true);
            if (insn.valid() && insn.unpredictable) result.field("unpredictable", true);
            if (const auto it = function_starts.find(at); it != function_starts.end()) result.field("function_start", it->second);
            if (a.sites || a.jump_tables || a.plt) {
                if (const auto* row = find_row(a.sites, a.module, "address", at)) {
                    result.key("indirect_site");
                    write_row(result, *a.sites, *row);
                }
                if (const auto* row = find_row(a.jump_tables, a.module, "branch", at)) {
                    result.key("jump_table");
                    write_row(result, *a.jump_tables, *row);
                }
                if (const auto* row = find_row(a.plt, a.module, "stub", at)) {
                    result.key("plt_stub");
                    write_row(result, *a.plt, *row);
                }
            }
            result.end_object();
        }
        result.end_array();
        result.field("bytes", hex(std::span(nso.image).subspan(first, last - first)));
    } else {
        // Data: 8-byte words around the address, with the raw bytes.
        const u64 first = aligned > u64{8} * static_cast<u64>(window) ? (aligned & ~u64{7}) - u64{8} * static_cast<u64>(window) : 0;
        const u64 last = std::min(nso.image_end(), (aligned & ~u64{7}) + u64{8} * static_cast<u64>(window) + 8);
        // The initial image has a zero-filled BSS, including any partial word at the data boundary.
        std::vector<u8> contents(last - first, 0);
        if (first < nso.image.size())
            std::copy_n(nso.image.data() + first, std::min<u64>(last, nso.image.size()) - first, contents.data());
        result.key("words").begin_array();
        for (u64 at = first; at + 8 <= last; at += 8) {
            result.begin_object().field("offset", hex8(at)).field("value", std::format("0x{:016x}", load<u64>(contents.data() + (at - first))));
            if (offset >= at && offset < at + 8) result.field("here", true);
            // The dynamic relocation that fills this place at load time, if any.
            for (const Relocation& r : info.relocation_table) {
                if (r.offset != at || r.type == R_AARCH64_NONE) continue;
                result.key("relocation").begin_object().field("type", r.type == R_AARCH64_RELATIVE ? "RELATIVE" : r.type == R_AARCH64_ABS64 ? "ABS64" : r.type == R_AARCH64_GLOB_DAT ? "GLOB_DAT" : r.type == R_AARCH64_JUMP_SLOT ? "JUMP_SLOT" : "other");
                if (r.symbol != 0 && r.symbol <= info.symbols.size()) result.field("symbol", info.symbols[r.symbol - 1].name);
                result.field("addend", std::format("0x{:x}", static_cast<u64>(r.addend))).end_object();
                break;
            }
            result.end_object();
        }
        result.end_array();
        result.field("bytes", hex(contents));
    }
    return 0;
}

}  // namespace ttyd
