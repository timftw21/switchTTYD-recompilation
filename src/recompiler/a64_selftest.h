#pragma once
// Decoder edge cases for ttyd-tool selftest, with expected values worked out from the Arm ARM.

#include <functional>
#include <string_view>

namespace ttyd {

// Calls check(name, passed) for each case.
void a64_selftest(const std::function<void(std::string_view, bool)>& check);

}  // namespace ttyd
