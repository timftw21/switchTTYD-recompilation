// nn::err, the error context writer. The SDK calls InitializeContextWriterApi at start-up (sdk 0x2f8c10): under a mutex it counts
// the users, on the first one creates the writer's resources (an IPC session to the console's error-context service) and installs
// an IPC error handler. The context writer is how an application hands error context to the system's error report; the game
// imports no nn::err function. The native version keeps the use count. Showing an error (the error applet) is step 5: any
// nn::err function that reaches the console's error service stops the run with its name, as an unbound export does.

#include <atomic>

#include "system/bindings.h"

namespace {
std::atomic<ttyd::u32> g_context_writer_users{0};
}

TTYD_NATIVE(_ZN2nn3err26InitializeContextWriterApiEv) {
    (void)c;
    g_context_writer_users.fetch_add(1, std::memory_order_relaxed);
}
