#pragma once
// The platform the game believes it runs on (DESIGN.txt sections 3 and 11): what a console would report from its own settings.
// One header, read by the native bindings (src/system/bind_*.cpp) and set by `ttyd-tool run --headless`; step 5 makes it a real
// settings file and window. Defaults: language en-US, region from the language, docked mode, one local user.

#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "common/file.h"
#include "system/mods.h"

namespace ttyd {

// nn::settings::Language: the index is the position in the console's list of available language codes
// (nn::settings::GetAvailableLanguageCodes; LanguageCode::Make(Language) indexes the same list, sdk 0x3b8c10).
inline constexpr int kLanguageCount = 18;
const char* language_code(int index);       // "ja", "en-US", "fr", ... ; null outside 0..17
int language_index(std::string_view code);  // -1 when unknown

// nn::settings::RegionCode.
enum class Region : u8 { Japan, Usa, Europe, Australia, China, Korea, Taiwan };
Region region_for_language(int language_index);
const char* region_name(Region region);

// The parts of the application control data (NACP, knowledge/supported_target.json) the bindings answer from.
struct ApplicationControl {
    u32 supported_languages = 0;       // NACP SupportedLanguageFlag: bit n is nn::settings::ApplicationLanguage n
    u8 startup_user_account = 0;
    u64 user_save_size = 0;            // UserAccountSaveDataSize
    u64 user_save_journal_size = 0;    // UserAccountSaveDataJournalSize
};

struct PlatformConfig {
    // Settings.
    std::string language = "en-US";  // the system language code
    bool docked = true;               // false: handheld (Joy-Cons attached)
    u64 user_id[2] = {0x6c6f63616c207573ull, 0x0000000000000001ull};  // the one local user's account ID (never 0)

    // Time: the host clock and time zone, or a frozen instant (run --clock).
    bool clock_fixed = false;
    s64 clock_posix_seconds = 0;
    s32 clock_utc_offset_seconds = 0;  // the fixed instant's offset from UTC (it has no time zone rules)

    // Random numbers: host cryptographic random, or a fixed seed (a headless run's default, so runs repeat).
    bool random_from_host = false;
    u64 random_seed = 0x5454'5944'2d42'3200ull;

    // Files.
    fs::path romfs_root;       // data/local/romfs
    ModPackage mods;
    fs::path romfs_index;      // knowledge/romfs_index.tsv
    fs::path supported_target; // knowledge/supported_target.json (the RomFS summary)
    fs::path control_nacp;     // data/local/control/control.nacp
    fs::path save_dir;         // the run's save data (committed state); the working tree sits beside it
    fs::path save_import;      // a console save to copy into save_dir at the start (empty: keep or create)

    ApplicationControl control;
    int language_index() const { return ttyd::language_index(language); }
    Region region() const { return region_for_language(language_index()); }
};

PlatformConfig& platform_config();

// Reads the NACP (the file is verified by extract). Throws Failure on a short file.
ApplicationControl read_application_control(const fs::path& nacp);

// The language code nn::oe::GetDesiredLanguage reports: the system language when the application supports it, else the first
// supported language of its fallback list (sdk 0x39c2d0 asks the console's application manager, which does the same choice).
const char* desired_language_code(int system_language_index, u32 supported_languages);

// The language codes of the application languages the NACP's SupportedLanguageFlag has (13 for this game), in the NACP's bit order: what the settings offer as the game's languages.
std::vector<std::string> application_language_codes(u32 supported_languages);

}  // namespace ttyd
