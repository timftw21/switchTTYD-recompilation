// nn::pctl, parental controls. nn::pctl::Initialize (called by nninitInitializeSdkModule) only opens the pctl IPC session
// (nn::pctl::detail::ipc::InitializeIpcSessionIfNeeded, sdk 0x3a1b00). No nn::pctl function is imported by the game or reached
// from the boot path, so no restriction is ever asked for; on this machine there are none either way. The row in
// knowledge/platform-bindings.tsv gives the evidence.

#include "system/bindings.h"

TTYD_NATIVE(_ZN2nn4pctl10InitializeEv) { (void)c; }
