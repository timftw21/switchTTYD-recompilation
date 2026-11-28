#pragma once
// SPIR-V validation through the Vulkan SDK's SPIRV-Tools, loaded at run time (the library is never linked or shipped): the few C functions we need are declared
// here by hand, as cpu/unicorn_api.h does for Unicorn. ttyd-tool only (shader --translate); needs %VULKAN_SDK%\Bin\SPIRV-Tools-shared.dll.

#include <string>
#include <vector>

#include "common/bytes.h"

namespace ttyd {

// Validates a module as Vulkan 1.3 SPIR-V with scalar block layout (the constant banks). True when it is valid; otherwise `message` is the validator's text. When the
// library cannot be loaded, `available` is false and `message` says why.
bool spirv_validate(const std::vector<u32>& words, std::string& message, bool& available);
// The library's own version text ("SPIRV-Tools v2026.1 ..."), "unavailable" when it cannot be loaded: part of the key of the record of validated modules.
std::string spirv_tools_version();

}  // namespace ttyd
