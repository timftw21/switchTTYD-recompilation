#pragma once
// ttyd-tool recompile --stage generate: the C++ for main and sdk (DESIGN.txt sections 2 and 9).
//
// Writes data/local/generated/:
//   <module>_<window>.cpp   functions in one aligned address window, in address order
//   compact_<module>_<window>.cpp   same windows for functions outside the optimization profile
//   dispatch_<n>.cpp        the address -> function table, in address order, in parts
//   bindings.cpp            one stub per bound import, and the binding table
//   tables.cpp              module layout, symbol names and the GuestTables that tie it together
//   sources.cmake           the list of all sources, for the CMake build of the ttyd_guest library
// A file is written only when its content changed, so Ninja rebuilds only the shards that differ.

#include <set>
#include <string>

#include "common/json.h"
#include "recompiler/analysis.h"

namespace ttyd {

struct GenerateOptions {
    std::vector<fs::path> mods;
    std::set<std::string> hot;  // translated function names to optimize fully (empty: optimize everything)
    fs::path out_dir;
    u64 shard_window = 256 * 1024;  // bytes of module text per shard (by function start address)
    bool annotate = false;      // add the address and disassembly of every instruction as a comment (debugging)
    // Exported functions that native code replaces (the registry of src/system/bindings.h): no body is generated for them, and
    // every call, PLT stub and dispatch entry that reaches one goes to its native function (bind_<symbol>).
    std::set<std::string> native;
    // The natives that wrap their function: the translated body is generated too, and its dispatch entry sits at the function's
    // address with the alias bit set (system/bindings.h kOriginalAlias), where the native code finds it.
    std::set<std::string> native_wrapping;
};

// Generates every function of the analysed modules. Returns true when every reachable instruction was emitted with
// real semantics (no unsupported instruction) and the emitted instruction count matches the analysis.
bool generate_program(const ProgramAnalysis& analysis, const Hints& hints, const GenerateOptions& options, JsonWriter& result);

// ttyd-tool recompile --stage tests: the sources of the CPU checks against Unicorn, written to options.out_dir
// (data/local/generated_tests/):
//   insn_<n>.cpp   test functions, one per chosen instruction encoding (the emitter's output for that single instruction)
//   tables.cpp     the encodings with their guest addresses and operand forms, and the functions fit for function-level runs
//   sources.cmake  the list of sources, for the ttyd_guest_tests library
// Returns true when at least one test function was written.
bool generate_tests(const ProgramAnalysis& analysis, const Hints& hints, const GenerateOptions& options, JsonWriter& result);

}  // namespace ttyd
