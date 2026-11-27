// nn::lm, the log manager: the console's service that carries the SDK's log output to a host tool.
//
// nn::lm::Initialize connects to the lm service (nn::sm::Initialize, then the "lm" port) and keeps the connection in a global
// for the SDK's log transmitter. There is no host tool here and IPC is never emulated; the SDK's own log text reaches
// guest-log.txt through svcOutputDebugString (kernel.cpp). The game itself imports nothing from nn::lm.
// The row in knowledge/platform-bindings.tsv gives the evidence for leaving the connection out.

#include <atomic>

#include "system/bindings.h"

std::atomic<ttyd::u64> g_calls_lm_initialize{0};

TTYD_NATIVE(_ZN2nn2lm10InitializeEv) {
    (void)c;
    ++g_calls_lm_initialize;
}
