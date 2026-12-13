// SPIR-V validation through SPIRV-Tools-shared (spirv_tools.h).

#include "graphics/spirv_tools.h"

#include <mutex>

#include "common/file.h"

#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace ttyd {

namespace {

// The C API of libspirv.h that we use (SPIRV-Tools 2024 and later; the layouts are the library's public ones).
struct SpvPosition {
    size_t line, column, index;
};
struct SpvDiagnostic {
    SpvPosition position;
    char* error;
    bool is_text_source;
};
struct SpvBinary {
    const uint32_t* code;
    size_t word_count;
};
using ContextCreate = void* (*)(int env);
using ContextDestroy = void (*)(void*);
using OptionsCreate = void* (*)();
using OptionsDestroy = void (*)(void*);
using OptionsSetBool = void (*)(void*, bool);
using ValidateWithOptions = int (*)(const void* context, const void* options, const SpvBinary* binary, SpvDiagnostic** diagnostic);
using DiagnosticDestroy = void (*)(SpvDiagnostic*);

constexpr int kVulkan13 = 25;  // SPV_ENV_VULKAN_1_3

struct Library {
    bool tried = false, ok = false;
    std::string why, version;
    void* context = nullptr;
    void* options = nullptr;
    ValidateWithOptions validate = nullptr;
    DiagnosticDestroy diagnostic_destroy = nullptr;
    std::mutex lock;
} g_library;

void* symbol(void* handle, const char* name) {
#ifdef _WIN32
    return reinterpret_cast<void*>(GetProcAddress(static_cast<HMODULE>(handle), name));
#else
    return dlsym(handle, name);
#endif
}

void load() {
    g_library.tried = true;
    const fs::path sdk = environment_path("VULKAN_SDK");
    if (sdk.empty()) {
        g_library.why = "VULKAN_SDK is not set: SPIRV-Tools-shared is loaded from the Vulkan SDK";
        return;
    }
#ifdef _WIN32
    const fs::path path = sdk / "Bin" / "SPIRV-Tools-shared.dll";
    void* handle = LoadLibraryExW(path.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
#else
    const fs::path path = sdk / "lib" / "libSPIRV-Tools-shared.so";
    void* handle = dlopen(path.c_str(), RTLD_NOW);
#endif
    if (!handle) {
        g_library.why = "cannot load " + display(path);
        return;
    }
    auto create = reinterpret_cast<ContextCreate>(symbol(handle, "spvContextCreate"));
    auto options_create = reinterpret_cast<OptionsCreate>(symbol(handle, "spvValidatorOptionsCreate"));
    auto set_scalar = reinterpret_cast<OptionsSetBool>(symbol(handle, "spvValidatorOptionsSetScalarBlockLayout"));
    g_library.validate = reinterpret_cast<ValidateWithOptions>(symbol(handle, "spvValidateWithOptions"));
    g_library.diagnostic_destroy = reinterpret_cast<DiagnosticDestroy>(symbol(handle, "spvDiagnosticDestroy"));
    if (auto version = reinterpret_cast<const char* (*)()>(symbol(handle, "spvSoftwareVersionDetailsString"))) g_library.version = version();
    else if (auto plain = reinterpret_cast<const char* (*)()>(symbol(handle, "spvSoftwareVersionString"))) g_library.version = plain();
    if (!create || !options_create || !set_scalar || !g_library.validate || !g_library.diagnostic_destroy) {
        g_library.why = display(path) + " does not export the validator functions";
        return;
    }
    g_library.context = create(kVulkan13);
    g_library.options = options_create();
    if (!g_library.context || !g_library.options) {
        g_library.why = !g_library.context ? "spvContextCreate failed" : "spvValidatorOptionsCreate failed";
        return;
    }
    set_scalar(g_library.options, true);
    g_library.ok = true;
}

}  // namespace

std::string spirv_tools_version() {
    std::lock_guard lock(g_library.lock);
    if (!g_library.tried) load();
    return g_library.ok ? (g_library.version.empty() ? "unknown" : g_library.version) : "unavailable";
}

bool spirv_validate(const std::vector<u32>& words, std::string& message, bool& available) {
    std::lock_guard lock(g_library.lock);
    if (!g_library.tried) load();
    available = g_library.ok;
    if (!g_library.ok) {
        message = g_library.why;
        return false;
    }
    const SpvBinary binary{words.data(), words.size()};
    SpvDiagnostic* diagnostic = nullptr;
    const int result = g_library.validate(g_library.context, g_library.options, &binary, &diagnostic);
    if (result == 0) return true;
    message = diagnostic && diagnostic->error ? diagnostic->error : "validation failed";
    if (diagnostic) g_library.diagnostic_destroy(diagnostic);
    return false;
}

}  // namespace ttyd
