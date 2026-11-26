#include "recompiler/hints.h"

#include <charconv>

namespace ttyd {

namespace {

std::vector<std::string_view> split(std::string_view text, char separator) {
    std::vector<std::string_view> parts;
    size_t start = 0;
    for (;;) {
        const size_t at = text.find(separator, start);
        parts.push_back(text.substr(start, at == std::string_view::npos ? at : at - start));
        if (at == std::string_view::npos) return parts;
        start = at + 1;
    }
}

std::optional<u64> parse_number(std::string_view text) {
    int base = 10;
    if (text.starts_with("0x") || text.starts_with("0X")) {
        text.remove_prefix(2);
        base = 16;
    }
    u64 value = 0;
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value, base);
    if (error != std::errc{} || end != text.data() + text.size() || text.empty()) return std::nullopt;
    return value;
}

}  // namespace

std::string Hint::get(const std::string& key) const {
    const auto it = values.find(key);
    return it == values.end() ? std::string() : it->second;
}

std::optional<u64> Hint::number(const std::string& key) const {
    const auto it = values.find(key);
    return it == values.end() ? std::nullopt : parse_number(it->second);
}

std::set<std::string> Hints::native_exports() const {
    std::set<std::string> out;
    for (const Hint& h : rows)
        if (h.kind == "native_export") out.insert(h.get("symbol"));
    return out;
}

Hints load_hints(const fs::path& file) {
    Hints hints;
    if (!fs::exists(file)) return hints;
    hints.file = display(file);
    const std::vector<u8> bytes = read_file(file);
    const std::string_view text(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    size_t line_no = 0;
    for (const std::string_view line_raw : split(text, '\n')) {
        ++line_no;
        std::string_view line = line_raw;
        if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
        if (line.empty() || line.front() == '#') continue;
        const auto columns = split(line, '\t');
        if (line_no == 1 && columns[0] == "kind") continue;  // header
        if (columns.size() != 5) fail("{}:{}: expected 5 tab-separated columns, found {}", hints.file, line_no, columns.size());
        Hint h;
        h.kind = std::string(columns[0]);
        h.module = std::string(columns[1]);
        h.line = line_no;
        if (columns[2] != "-") {
            const auto address = parse_number(columns[2]);
            if (!address) fail("{}:{}: address '{}' is not a number", hints.file, line_no, columns[2]);
            h.address = *address;
            h.has_address = true;
        }
        h.value_text = std::string(columns[3]);
        if (columns[3] != "-")
            for (const std::string_view pair : split(columns[3], ';')) {
                const size_t eq = pair.find('=');
                if (eq == std::string_view::npos) fail("{}:{}: '{}' is not key=value", hints.file, line_no, pair);
                h.values[std::string(pair.substr(0, eq))] = std::string(pair.substr(eq + 1));
            }
        h.evidence = std::string(columns[4]);
        if (h.evidence.empty() || h.evidence == "-") fail("{}:{}: a hint row needs evidence", hints.file, line_no);
        static const std::set<std::string> kinds = {"function", "jump_table", "br_targets", "indirect_tail", "data", "noreturn", "native_export", "trap_word"};
        if (!kinds.contains(h.kind)) fail("{}:{}: unknown hint kind '{}'", hints.file, line_no, h.kind);
        hints.rows.push_back(std::move(h));
    }
    return hints;
}

}  // namespace ttyd
