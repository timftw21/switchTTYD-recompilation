#pragma once
// Instruction census: a linear sweep of every module's .text through the LLVM
// disassembler, counted by mnemonic and by operand form. Step 2 implements
// exactly the instructions this census finds.

#include "common/file.h"
#include "common/json.h"
#include "recompiler/nso.h"

namespace ttyd {

// Writes instruction_mnemonics.tsv, instruction_forms.tsv and svc_sites.tsv to
// `knowledge` and adds a summary object to `summary`.
void write_instruction_census(const std::vector<NsoModule>& modules, const fs::path& knowledge, JsonWriter& summary);

// "ldr x0, [x1, #0x10]" -> "ldr x, [x, #]"
std::string instruction_form(std::string_view disassembly);

}  // namespace ttyd
