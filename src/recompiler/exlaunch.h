#pragma once
#include <functional>
#include <string_view>

#include "recompiler/analysis.h"

namespace ttyd {
enum class HookKind { Inline, Replace, Trampoline };
struct ExlaunchHook {
    HookKind kind;
    u64 site, callback;
    bool capture_floats;
};

struct ExlaunchPlan {
    std::vector<ExlaunchHook> hooks;
    std::map<u64, u64> writes;  // checked module offset -> relocated guest value
    std::vector<u64> constructors;
    std::vector<Function> functions;
    std::map<u64, JumpTable> jump_tables;  // by the address of the BR
    std::map<u64, std::string> bindings;
};

// Recover the static registrations made by exl_main. Never run a mod's installer on the build host.
// A mod is translated completely or rejected with the module offset that stands in the way.
ExlaunchPlan discover_exlaunch(LinkedModule& module, const LinkedProgram& game);

// Discovery on a small hand-assembled module, for ttyd-tool selftest. Calls check(name, passed) for each case.
void exlaunch_selftest(const std::function<void(std::string_view, bool)>& check);
}  // namespace ttyd
