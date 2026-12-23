#pragma once
// The generated CPU test tables (ttyd-tool recompile --stage tests writes them to data/local/generated_tests/, and
// the ttyd_guest_tests library defines guest_test_tables()). ttyd-tool cpu --unicorn runs them against Unicorn.

#include <cstddef>

#include "cpu/context.h"

namespace ttyd {

// One instruction of reachable code as a test function.
struct InsnTest {
    u64 address;  // where the instruction sits in the guest image (Unicorn executes it there)
    u32 word;
    u32 form;     // index into GuestTestTables::forms
    GuestFn run;  // the translated instruction: runs it on the context and leaves the next pc in Context::jump_target
};

struct GuestTestTables {
    const InsnTest* insns;           // grouped by form, forms in text order
    size_t insn_count;
    const char* const* forms;        // operand forms as knowledge/instruction_forms.tsv writes them ("ldr x, [x, #]")
    size_t form_count;
    const u64* functions;            // guest addresses of the functions fit for function-level runs, ascending
    size_t function_count;
    const u64* folded_functions;     // those whose translation folds an instruction sequence, which no instruction test can show; every run includes them
    size_t folded_function_count;
};

// Defined by the generated tables.cpp (the ttyd_guest_tests library).
const GuestTestTables& guest_test_tables();

}  // namespace ttyd
