#pragma once
// The one supported build: Paper Mario: The Thousand-Year Door 1.0.1 (DESIGN.txt section 1).

#include <string_view>

#include "common/bytes.h"

namespace ttyd::supported {

inline constexpr u64 base_title_id = 0x0100ECD018EBE000;
inline constexpr u32 base_version = 0;
inline constexpr std::string_view base_program_sha256 = "458e66140ece7d956d826e1a5bd3dde389f893a7aef0f692d5368117e63ac521";

inline constexpr u64 update_title_id = 0x0100ECD018EBE800;
inline constexpr u32 update_version = 65536;
inline constexpr std::string_view update_program_sha256 = "0b48cb4ec8db87d3761d16cd35796aafa87f3a416d15c107a50c62486481fa7e";
inline constexpr std::string_view display_version = "1.0.1";

inline constexpr std::string_view main_module_id = "0effe4af1dec3a7966b934d4a7c3d2bf566a9c62";
inline constexpr std::string_view subsdk0_module_id = "368f01d5cb42f06cd125dc739d036719700cb459";
inline constexpr std::string_view sdk_module_id = "8618895246b420329b77746b960a66abcbede992";

}  // namespace ttyd::supported
