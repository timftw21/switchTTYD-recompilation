#pragma once
// decode-check: verifies the A64 decoder (recompiler/a64.h) against LLVM's AArch64
// disassembler for every word of every module's .text.

#include "common/json.h"
#include "recompiler/disasm.h"
#include "recompiler/nso.h"

namespace ttyd {

enum class Verdict : u8 {
    BothReject,         // neither LLVM (Cortex-A57) nor the decoder accepts the word
    Matched,            // both decode it, and mnemonic family and operands agree
    Missing,            // LLVM decodes it, the decoder does not
    Extra,              // the decoder decodes it, LLVM (Cortex-A57) rejects it, and no later ISA explains it
    MnemonicMismatch,   // both decode it, but as different instructions
    OperandMismatch,    // same instruction, different registers or immediates
    LaterIsa,           // LLVM-A57 rejects, the decoder flags a later ISA (LSE) and later-ISA LLVM agrees
    LaterIsaMismatch,   // as LaterIsa, but the later-ISA LLVM text disagrees with the decoder
    LaterIsaUndecoded,  // LLVM-A57 rejects, the decoder rejects, but later-ISA LLVM accepts (informational)
};

// Compares the decoder with LLVM word by word. One instance per thread.
class WordComparer {
public:
    WordComparer();

    struct Outcome {
        Verdict verdict = Verdict::BothReject;
        std::string llvm;  // LLVM's text (A57, or the later-ISA decoder for LaterIsa verdicts)
        std::string ours;  // to_string() of the decoded instruction
    };
    // `pc` is the module offset of the word. `out` is overwritten; its strings are reused.
    void compare(u32 word, u64 pc, Outcome& out);

private:
    Disassembler a57_;
    Disassembler later_;
};

// Sweeps every module (rtld, main, subsdk0, sdk by name), one after another, and writes the report.
// Returns true when main and sdk have no missing, extra or mismatched words.
bool run_decode_check(const std::vector<NsoModule>& modules, JsonWriter& result);

}  // namespace ttyd
