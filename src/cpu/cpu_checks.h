#pragma once
// The two Unicorn checks of the translated CPU code (DESIGN.txt sections 6 and 8):
//
//   instruction level  every operand form of reachable code, a few real encodings each, run on random states by the
//                      translated test functions (ttyd_guest_tests) and by Unicorn at the same guest address
//   function level     whole functions of main and sdk whose call closure is pure computation, run on random
//                      arguments by the translated code and by Unicorn executing the original code
//
// Both write their findings into a JsonWriter object and return true when nothing differs.

#include <string>

#include "common/json.h"
#include "cpu/dispatch.h"
#include "cpu/insn_tests.h"
#include "cpu/unicorn_oracle.h"

namespace ttyd {

// Narrows a run (for looking at one form or function): only the instruction forms or the functions whose text contains
// `only` (a function's text is "module 0xoffset symbol"), and `cases` inputs per encoding or function instead of the
// default. A narrowed run never counts as the full check; the report says so.
struct CheckFilter {
    std::string only;
    u32 cases = 0;
    bool narrowed() const { return !only.empty() || cases != 0; }
};

bool run_instruction_checks(Oracle& oracle, const GuestTestTables& tests, const CheckFilter& filter, JsonWriter& result);
bool run_function_checks(Oracle& oracle, const GuestTables& tables, const GuestTestTables& tests, const CheckFilter& filter, JsonWriter& result);

// What the checks are doing now, for the report written when a host fault or a stop ends the run.
void check_progress_set(std::string text);
const std::string& check_progress();

}  // namespace ttyd
