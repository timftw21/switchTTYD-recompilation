#pragma once
// ttyd-tool run (headless game runs, DESIGN.txt section 8) and ttyd-tool boot (the boot plan).
//
//   run --headless [--seconds N]   starts the process the way the console does, until the first stop, the guest's ExitProcess
//                                   or N seconds of wall time (default 30). Exit 0 when the run ends at an IPC call or an
//                                   unbound native binding (the expected end while the bindings are being written) or at a
//                                   clean ExitProcess; 1 for any other end; 2 usage; 3 internal error.
//   boot --plan                     static analysis only: what the boot path reaches and which nn:: functions lead to IPC.

#include "install/install.h"

namespace ttyd {

struct RunOptions {
    bool headless = false;
    u32 seconds = 30;
    bool trace_svc = false;  // every supervisor call into the guest log (opt in)
    std::string selftest;    // a kernel-layer check instead of the game (selftest.cpp)
};

struct BootOptions {
    bool plan = false;
};

int command_run(const InstallPaths& paths, const RunOptions& options, JsonWriter& result);
int command_boot(const InstallPaths& paths, const BootOptions& options, JsonWriter& result);

}  // namespace ttyd
