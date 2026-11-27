// nn::aoc, add-on content. The SDK starts it with nn::aoc::Initialize (called by nninitInitializeSdkModule), which only connects to
// the console's aoc service (nn::aoc::detail::InitializeForHipc, sdk 0x1bff40). The game imports no nn::aoc function, and the only
// SDK caller of the rest is nn::account::OpenUser (CheckAddOnContentMountStatus, sdk 0x194060), which TryOpenPreselectedUser's
// native binding replaces. This build has no add-on content, so there is nothing to connect to: the row in
// knowledge/platform-bindings.tsv gives the evidence.

#include "system/bindings.h"

TTYD_NATIVE(_ZN2nn3aoc10InitializeEv) { (void)c; }
