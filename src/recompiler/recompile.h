#pragma once
// ttyd-tool recompile: linking and analysis of main and sdk (DESIGN.txt sections 2 and 8).
//
// Stages:
//   link      place main and sdk, resolve imports, apply relocations, write the linked images and
//             data/local/recompiler/layout.json
//   analysis  link, then discover functions and write data/local/recompiler/analysis/*.tsv and a JSON
//             result (stdout and data/local/reports/recompile.json)

#include "install/install.h"

namespace ttyd {

// Writes the structured result into `result` and returns the process exit code.
int command_recompile(const InstallPaths& paths, std::string_view stage, std::string_view only_module, JsonWriter& result);

// ttyd-tool inspect <module> <offset | symbol>: the function around an address, its instructions
// (our decoder next to LLVM's), raw bytes and nearby symbols.
int command_inspect(const InstallPaths& paths, std::string_view module, std::string_view where, int window, JsonWriter& result);

}  // namespace ttyd
