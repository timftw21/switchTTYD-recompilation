// nn::settings: the system's language list. Both functions the game imports end in the settings service (sdk 0x3b8af0 asks it for
// the available language codes, sdk 0x3b8c10 caches the list and indexes it), so both are native; the list is the console's
// fixed list of 18 codes in nn::settings::Language order (platform_config.cpp). A nn::settings::LanguageCode is 8 bytes of text
// ("en-US" and zeros), returned in x0 by value and stored in arrays of 8.

#include <algorithm>

#include "cpu/stop.h"
#include "system/bindings.h"
#include "system/native.h"
#include "system/platform_config.h"

using namespace ttyd;

namespace {

u64 pack_code(const char* code) {
    u64 packed = 0;
    std::memcpy(&packed, code, std::min<size_t>(std::strlen(code), 8));
    return packed;
}

}  // namespace

// int GetAvailableLanguageCodes(LanguageCode* out, int count): how many it wrote.
TTYD_NATIVE(_ZN2nn8settings25GetAvailableLanguageCodesEPNS0_12LanguageCodeEi) {
    u64* out = arg_ptr<u64>(c, 0);
    const s32 count = static_cast<s32>(arg32(c, 1));
    const s32 written = std::clamp(count, 0, kLanguageCount);
    for (s32 i = 0; i < written; ++i) out[i] = pack_code(language_code(i));
    set_result(c, static_cast<u32>(written));
}

// LanguageCode LanguageCode::Make(Language).
TTYD_NATIVE(_ZN2nn8settings12LanguageCode4MakeENS0_8LanguageE) {
    const char* code = language_code(static_cast<s32>(arg32(c, 0)));
    if (!code) guest_stop(c, StopReason::UnimplementedBinding, c.x[30], arg32(c, 0), "nn::settings::LanguageCode::Make: the language is not one of the console's 18");
    set_result(c, pack_code(code));
}
