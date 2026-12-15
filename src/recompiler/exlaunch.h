#pragma once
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
    std::map<u64, std::string> bindings;
};

// Recover the static registrations made by exl_main. Never run a mod's installer on the build host.
ExlaunchPlan discover_exlaunch(LinkedModule& module, const LinkedProgram& game);
}  // namespace ttyd
