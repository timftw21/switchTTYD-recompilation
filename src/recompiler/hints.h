#pragma once
// Hand-written facts the analysis cannot derive: knowledge/hints/recompiler_hints.tsv.
//
// Columns (tab separated, first line is the header):
//   kind      what the row states (see below)
//   module    main or sdk ("-" when the row names no module)
//   address   module offset in hex ("-" when none)
//   value     key=value pairs separated by ';' (or "-")
//   evidence  why the row is true: addresses, bytes, reasoning. Required.
//
// Kinds:
//   function       the address starts a function nothing else points at
//   jump_table     the BR at `address` is a jump table: table=<offset>;entry=<1|2|4|8>;count=<n>;
//                  base=<offset|table|abs>;shift=<n>;signed=<0|1>
//   br_targets     the BR at `address` can only reach targets=<offset>,<offset>,...
//   indirect_tail  the BR at `address` is a tail call through a runtime-loaded target
//   data           `size` bytes at `address` are data (reason=<text>), not code
//   noreturn       the function at `address` never returns, so flow ends after a BL to it
//   native_export  `symbol` exported by `module` is implemented natively; importers get a binding
//   trap_word      the 32-bit word=<hex> is a trap, not data: executing it raises an undefined-instruction
//                  exception, so reaching it ends the flow (the row names no address)

#include <map>
#include <set>

#include "common/file.h"

namespace ttyd {

std::optional<u64> parse_hint_number(std::string_view text);

struct Hint {
    std::string kind, module;
    u64 address = 0;
    bool has_address = false;
    std::map<std::string, std::string> values;
    std::string value_text, evidence;
    size_t line = 0;  // 1-based line in the file

    std::string get(const std::string& key) const;                 // "" when absent
    std::optional<u64> number(const std::string& key) const;      // decimal or 0x hex
};

struct Hints {
    std::vector<Hint> rows;
    std::string file;  // path as given, empty when no file was read

    std::set<std::string> native_exports() const;
};

// What a hint row did to the result, for the report.
struct HintUse {
    size_t row = 0;  // index into Hints::rows
    std::string effect;
};

// Reads the file; a missing file means no hints. Fails on a malformed row or a row without evidence.
Hints load_hints(const fs::path& file);

}  // namespace ttyd
