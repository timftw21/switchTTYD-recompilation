#pragma once
// ttyd-tool recompile: linking and analysis of main and sdk (DESIGN.txt sections 2 and 8).
//
// Stages:
//   link      place main and sdk, resolve imports, apply relocations, write the linked images and
//             data/local/recompiler/layout.json
//   analysis  link, then discover functions and write data/local/recompiler/analysis/*.tsv and a JSON
//             result (stdout and data/local/reports/recompile.json)
//   generate  link, analyse, then write the C++ of main and sdk to data/local/generated (all = link, analysis, generate)
//   tests     link, analyse, then write the CPU test sources to data/local/generated_tests (for ttyd-tool cpu --unicorn). Once they exist,
//             stage all without mods writes them again, so that the checks never run an older emitter's code

#include "install/install.h"
#include "recompiler/hints.h"
#include "recompiler/link.h"

namespace ttyd {

struct GenerateSettings {
    std::vector<fs::path> mods;
    u64 shard_window = 256 * 1024;  // bytes of module text per generated shard
    bool annotate = false;      // comment every instruction with its address and disassembly
};

// Writes the structured result into `result` and returns the process exit code.
int command_recompile(const InstallPaths& paths, std::string_view stage, std::string_view only_module, JsonWriter& result, const GenerateSettings& settings = {});

// What command_recompile does first: loads main, subsdk0 and sdk, checks them and links them (src/recompiler/link.h).
LinkedProgram load_linked_program(const InstallPaths& paths, const Hints& hints);
fs::path hints_path(const InstallPaths& paths);

// ttyd-tool inspect <module> <offset | symbol>: the function around an address, its instructions
// (our decoder next to LLVM's), raw bytes and nearby symbols.
int command_inspect(const InstallPaths& paths, std::string_view module, std::string_view where, int window, JsonWriter& result);

}  // namespace ttyd
