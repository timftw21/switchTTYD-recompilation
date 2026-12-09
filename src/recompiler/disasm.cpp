#include "recompiler/disasm.h"

#include <mutex>

#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace ttyd {

namespace {

using CreateDisasm = void* (*)(const char*, const char*, const char*, void*, int, void*, void*);
using SetOptions = int (*)(void*, u64);
using DisasmInstruction = size_t (*)(void*, u8*, u64, u64, char*, size_t);
using Dispose = void (*)(void*);
using Init = void (*)();

struct LlvmC {
    std::string path;
    CreateDisasm create = nullptr;
    SetOptions options = nullptr;
    DisasmInstruction instruction = nullptr;
    Dispose dispose = nullptr;
};

void* open_library(std::string& path) {
#ifdef _WIN32
    const char* candidates[] = {"LLVM-C.dll", "C:\\Program Files\\LLVM\\bin\\LLVM-C.dll"};
    for (const char* c : candidates)
        if (HMODULE h = LoadLibraryA(c)) {
            char buffer[MAX_PATH];
            const DWORD length = GetModuleFileNameA(h, buffer, MAX_PATH);
            path.assign(buffer, length);
            return h;
        }
#else
    const char* candidates[] = {"libLLVM.so", "libLLVM-C.so", "libLLVM.so.23.1", "libLLVM-23.so"};
    for (const char* c : candidates)
        if (void* h = dlopen(c, RTLD_NOW | RTLD_LOCAL)) {
            path = c;
            return h;
        }
#endif
    return nullptr;
}

void* symbol(void* library, const char* name) {
#ifdef _WIN32
    return reinterpret_cast<void*>(GetProcAddress(static_cast<HMODULE>(library), name));
#else
    return dlsym(library, name);
#endif
}

const LlvmC& llvm() {
    static LlvmC api;
    static std::once_flag once;
    std::call_once(once, [] {
        void* lib = open_library(api.path);
        if (!lib) return;
        for (const char* init : {"LLVMInitializeAArch64TargetInfo", "LLVMInitializeAArch64TargetMC",
                                 "LLVMInitializeAArch64Disassembler"}) {
            auto f = reinterpret_cast<Init>(symbol(lib, init));
            if (!f) return;
            f();
        }
        api.create = reinterpret_cast<CreateDisasm>(symbol(lib, "LLVMCreateDisasmCPUFeatures"));
        api.options = reinterpret_cast<SetOptions>(symbol(lib, "LLVMSetDisasmOptions"));
        api.instruction = reinterpret_cast<DisasmInstruction>(symbol(lib, "LLVMDisasmInstruction"));
        api.dispose = reinterpret_cast<Dispose>(symbol(lib, "LLVMDisasmDispose"));
    });
    return api;
}

}  // namespace

Disassembler::Disassembler(const char* cpu, const char* features) {
    const LlvmC& api = llvm();
    if (!api.create || !api.instruction || !api.dispose)
        fail("LLVM-C with the AArch64 disassembler was not found; install Clang/LLVM and put its bin directory on PATH");
    context_ = api.create("aarch64-unknown-unknown", cpu, features, nullptr, 0, nullptr, nullptr);
    if (!context_) fail("LLVM-C could not create an AArch64 disassembler");
    if (api.options) api.options(context_, 2 /* print immediates in hex */);
}

Disassembler::~Disassembler() {
    if (context_) llvm().dispose(context_);
}

bool Disassembler::disassemble(u32 word, u64 pc, std::string& text) const {
    u8 bytes[4];
    std::memcpy(bytes, &word, 4);
    char buffer[256];
    if (llvm().instruction(context_, bytes, 4, pc, buffer, sizeof buffer) != 4) {
        text.clear();
        return false;
    }
    text = buffer;
    return true;
}

std::string Disassembler::library_path() { return llvm().path; }

}  // namespace ttyd
