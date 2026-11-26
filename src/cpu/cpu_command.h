#pragma once
// ttyd-tool cpu: checks of the translated CPU code (DESIGN.txt section 8).
//
//   cpu --smoke   maps the linked images into the guest arena, calls translated sdk C-library exports with generated
//                 inputs and compares results and memory effects with the host's own C library. Exit 0 only with
//                 zero mismatches. (Instruction cases against Unicorn come in a later milestone.)

#include "install/install.h"

namespace ttyd {

int command_cpu(const InstallPaths& paths, bool smoke, JsonWriter& result);

}  // namespace ttyd
