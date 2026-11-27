#pragma once
// Checks of the kernel layer (run --headless --selftest <name>); see selftest.cpp.

#include <string>

#include "common/json.h"

namespace ttyd {

bool selftest_known(const std::string& name);
std::string selftest_expected_end(const std::string& name);  // the end reason that counts as passing: "process_exit", "hang", ...
u64 selftest_install(const std::string& name);                // registers the test's runtime entries; returns the main thread's entry
int selftest_failures();
void selftest_report(JsonWriter& json);

}  // namespace ttyd
