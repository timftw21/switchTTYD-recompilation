#include "system/platform_config.h"

#include <cstring>

namespace ttyd {

namespace {

// The console's available language codes in nn::settings::Language order (Japanese, AmericanEnglish, French, German, Italian,
// Spanish, Chinese, Korean, Dutch, Portuguese, Russian, Taiwanese, BritishEnglish, CanadianFrench, LatinAmericanSpanish,
// SimplifiedChinese, TraditionalChinese, BrazilianPortuguese). Evidence: the SDK's LanguageCode::Make returns entry n of the
// list GetAvailableLanguageCodes gives (sdk 0x3b8c10), and the game finds its language index by comparing against that list
// (main 0x3277f0).
constexpr const char* kLanguageCodes[kLanguageCount] = {"ja",    "en-US", "fr",    "de",      "it",   "es",   "zh-CN", "ko",      "nl",
                                                         "pt",    "ru",    "zh-TW", "en-GB",   "fr-CA", "es-419", "zh-Hans", "zh-Hant", "pt-BR"};

// The region the console is sold in for each language (the default region of a console set to that language).
constexpr Region kLanguageRegion[kLanguageCount] = {Region::Japan, Region::Usa,    Region::Europe, Region::Europe, Region::Europe, Region::Europe,
                                                    Region::China, Region::Korea,  Region::Europe, Region::Europe, Region::Europe, Region::Taiwan,
                                                    Region::Europe, Region::Usa,   Region::Usa,    Region::China,  Region::Taiwan, Region::Usa};

// nn::settings::ApplicationLanguage (the bit numbers of the NACP's SupportedLanguageFlag) and its language code.
enum : int {
    AppAmericanEnglish, AppBritishEnglish, AppJapanese, AppFrench, AppGerman, AppLatinAmericanSpanish, AppSpanish, AppItalian, AppDutch,
    AppCanadianFrench, AppPortuguese, AppRussian, AppKorean, AppTraditionalChinese, AppSimplifiedChinese, AppBrazilianPortuguese, AppCount
};
constexpr const char* kApplicationLanguageCodes[AppCount] = {"en-US", "en-GB", "ja", "fr",    "de",    "es-419", "es",    "it",
                                                              "nl",    "fr-CA", "pt", "ru",    "ko",    "zh-Hant", "zh-Hans", "pt-BR"};

// For each system language, the application languages that serve it, best first (the console's own preference lists).
struct Fallback {
    int choices[2];
};
constexpr Fallback kFallback[kLanguageCount] = {
    {{AppJapanese, -1}},                 {{AppAmericanEnglish, AppBritishEnglish}},       {{AppFrench, AppCanadianFrench}},
    {{AppGerman, -1}},                   {{AppItalian, -1}},                              {{AppSpanish, AppLatinAmericanSpanish}},
    {{AppSimplifiedChinese, AppTraditionalChinese}}, {{AppKorean, -1}},                   {{AppDutch, -1}},
    {{AppPortuguese, AppBrazilianPortuguese}}, {{AppRussian, -1}},                        {{AppTraditionalChinese, AppSimplifiedChinese}},
    {{AppBritishEnglish, AppAmericanEnglish}}, {{AppCanadianFrench, AppFrench}},          {{AppLatinAmericanSpanish, AppSpanish}},
    {{AppSimplifiedChinese, AppTraditionalChinese}}, {{AppTraditionalChinese, AppSimplifiedChinese}}, {{AppBrazilianPortuguese, AppPortuguese}}};

}  // namespace

const char* language_code(int index) { return index >= 0 && index < kLanguageCount ? kLanguageCodes[index] : nullptr; }

int language_index(std::string_view code) {
    for (int i = 0; i < kLanguageCount; ++i)
        if (code == kLanguageCodes[i]) return i;
    return -1;
}

Region region_for_language(int index) { return index >= 0 && index < kLanguageCount ? kLanguageRegion[index] : Region::Usa; }

const char* region_name(Region region) {
    switch (region) {
        case Region::Japan: return "Japan";
        case Region::Usa: return "USA";
        case Region::Europe: return "Europe";
        case Region::Australia: return "Australia";
        case Region::China: return "China";
        case Region::Korea: return "Korea";
        case Region::Taiwan: return "Taiwan";
    }
    return "?";
}

PlatformConfig& platform_config() {
    static PlatformConfig config;
    return config;
}

ApplicationControl read_application_control(const fs::path& nacp) {
    const std::vector<u8> bytes = read_file(nacp);
    if (bytes.size() < 0x3090) fail("{} is too short for application control data", display(nacp));
    ApplicationControl out;
    out.startup_user_account = bytes[0x3025];
    std::memcpy(&out.supported_languages, bytes.data() + 0x302C, 4);
    std::memcpy(&out.user_save_size, bytes.data() + 0x3080, 8);
    std::memcpy(&out.user_save_journal_size, bytes.data() + 0x3088, 8);
    return out;
}

std::vector<std::string> application_language_codes(u32 supported_languages) {
    std::vector<std::string> out;
    for (int i = 0; i < AppCount; ++i)
        if (supported_languages >> i & 1) out.emplace_back(kApplicationLanguageCodes[i]);
    return out;
}

const char* desired_language_code(int system_language_index, u32 supported_languages) {
    if (system_language_index >= 0 && system_language_index < kLanguageCount)
        for (const int choice : kFallback[system_language_index].choices)
            if (choice >= 0 && (supported_languages >> choice & 1)) return kApplicationLanguageCodes[choice];
    for (int i = 0; i < AppCount; ++i)
        if (supported_languages >> i & 1) return kApplicationLanguageCodes[i];  // nothing fits: the application's first language
    return kApplicationLanguageCodes[AppAmericanEnglish];
}

}  // namespace ttyd
