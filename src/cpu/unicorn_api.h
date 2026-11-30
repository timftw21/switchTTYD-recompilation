#pragma once
// The few Unicorn 2.1.4 declarations ttyd-tool uses (DESIGN.txt sections 6 and 8: the independent AArch64
// reference for the CPU checks).
//
// Unicorn is GPL-2.0 software. It is loaded at run time from data/local/unicorn/ (built by
// third_party/unicorn/build.cmd), never linked into ttyd-tool or ttyd, and its headers are not included here:
// the constants below are copied from its public headers (include/unicorn/unicorn.h and arm64.h, API 2.1.4) and
// the loaded library's version is checked.

#include <cstddef>
#include <cstdint>

#include "common/file.h"

namespace ttyd::uc {

// Architecture and mode.
inline constexpr int kArchArm64 = 2;
inline constexpr int kModeArm = 0;
inline constexpr int kCpuCortexA57 = 0;  // uc_cpu_arm64: UC_CPU_ARM64_A57

// Memory permissions.
inline constexpr uint32_t kProtRead = 1, kProtWrite = 2, kProtExec = 4, kProtAll = 7;

// uc_err values that matter to the harness (0 is success).
inline constexpr int kErrOk = 0;
inline constexpr int kErrReadUnmapped = 6, kErrWriteUnmapped = 7, kErrFetchUnmapped = 8, kErrInsnInvalid = 10;
inline constexpr int kErrWriteProt = 12, kErrReadProt = 13, kErrFetchProt = 14, kErrException = 21;

// uc_ctl: UC_CTL_WRITE(UC_CTL_CPU_MODEL, 1).
inline constexpr int kCtlWriteCpuModel = 7 | (1 << 26) | (1 << 30);

// Hook types.
inline constexpr int kMemWrite = 17;
inline constexpr int kHookMemRead = 1 << 10, kHookMemWrite = 1 << 11;

// Register ids (uc_arm64_reg). X0..X28, Q0..Q31 and V0..V31 are consecutive; X29, X30 are listed separately.
inline constexpr int kRegX29 = 1, kRegX30 = 2, kRegNzcv = 3, kRegSp = 4;
inline constexpr int kRegQ0 = 104;
inline constexpr int kRegX0 = 199;
inline constexpr int kRegPc = 260, kRegCpacrEl1 = 261, kRegTpidrEl0 = 262, kRegTpidrroEl0 = 263;
inline constexpr int kRegFpcr = 291, kRegFpsr = 292;

// uc_cb_hookmem_t: called for a store before it happens.
using MemHook = void (*)(void* engine, int type, uint64_t address, int size, int64_t value, void* user);

// The exported functions the harness calls, resolved by name from the library (see unicorn_oracle.cpp). All of them
// are plain C functions returning a uc_err (an int) except version.
struct Api {
    unsigned release{};
    unsigned (*version)(unsigned* major, unsigned* minor);
    int (*open)(int arch, int mode, void** engine);
    int (*close)(void* engine);
    int (*ctl)(void* engine, int control, ...);
    const char* (*strerror)(int error);
    int (*reg_write_batch)(void* engine, const int* regs, void* const* values, int count);
    int (*reg_read_batch)(void* engine, const int* regs, void** values, int count);
    int (*mem_map)(void* engine, uint64_t address, uint64_t size, uint32_t perms);
    int (*mem_map_ptr)(void* engine, uint64_t address, uint64_t size, uint32_t perms, void* host);
    int (*mem_read)(void* engine, uint64_t address, void* bytes, size_t size);
    int (*emu_stop)(void* engine);
    int (*mem_write)(void* engine, uint64_t address, const void* bytes, uint64_t size);
    int (*emu_start)(void* engine, uint64_t begin, uint64_t until, uint64_t timeout, size_t count);
    int (*hook_add)(void* engine, size_t* handle, int type, void* callback, void* user, uint64_t begin, uint64_t end, ...);
    int (*hook_del)(void* engine, size_t handle);
};

// Loads the library at `path` (LoadLibraryW on Windows, dlopen elsewhere) and resolves every function. Fails with a
// message that says to run third_party/unicorn/build.cmd when the file is missing or is not Unicorn 2.1.4 final.
const Api& load_api(const fs::path& path);

// Where the build script leaves the library.
fs::path library_path(const fs::path& local);

}  // namespace ttyd::uc
