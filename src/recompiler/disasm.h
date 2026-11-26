#pragma once
// AArch64 text disassembly through LLVM's C API (LLVM-C), loaded at run time from
// the Clang/LLVM installation the build already requires. Used by inspection and
// censuses as an independent reference, never by generated code.

#include <memory>

#include "common/bytes.h"

namespace ttyd {

class Disassembler {
public:
    // Fails with a clear message when LLVM-C cannot be loaded. The default models
    // the Switch CPU (Cortex-A57, ARMv8.0-A); `features` may enable later extensions.
    explicit Disassembler(const char* cpu = "cortex-a57", const char* features = "");
    ~Disassembler();
    Disassembler(const Disassembler&) = delete;
    Disassembler& operator=(const Disassembler&) = delete;

    // Disassembles the 4-byte instruction at `pc`. Returns false for undecodable words.
    bool disassemble(u32 word, u64 pc, std::string& text) const;

    static std::string library_path();

private:
    void* context_ = nullptr;
};

}  // namespace ttyd
