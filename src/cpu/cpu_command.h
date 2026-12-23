#pragma once
// ttyd-tool cpu: checks of the translated CPU code (DESIGN.txt section 8).
//
//   cpu --smoke              maps the linked images into the guest arena, calls translated sdk C-library exports with
//                            generated inputs and compares results and memory effects with the host's own C library; also
//                            what Unicorn cannot show of the runtime: the estimate tables and store-release ordering
//   cpu --unicorn            every instruction form of reachable code (a few real encodings each) on random states,
//                            translated test function against Unicorn executing the same instruction
//   cpu --unicorn-functions  a sample of whole functions with pure call closures, translated against Unicorn executing
//                            the original code
// The options combine. Exit 0 only with zero mismatches. Unicorn is loaded at run time from data/local/unicorn (built
// by third_party/unicorn/build.cmd); the generated tests come from ttyd-tool recompile --stage tests.

#include "install/install.h"

namespace ttyd {

struct CpuOptions {
    bool smoke = false;
    bool unicorn = false;
    bool unicorn_functions = false;
    std::string only;  // --only <text>: just the forms (or functions) whose text contains it
    u32 cases = 0;     // --cases <n>: inputs per encoding (or per function) instead of the default
};

int command_cpu(const InstallPaths& paths, const CpuOptions& options, JsonWriter& result);

}  // namespace ttyd
