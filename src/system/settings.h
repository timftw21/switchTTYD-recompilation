#pragma once
// The player's settings (DESIGN.txt sections 3 and 8, step 5): data/user/settings.json, one model for the settings window (src/ui/settings_ui.cpp), the command line of ttyd and the
// tests. Plain C++, no SDL and no Dear ImGui; the headless tool and the self-test use it as it is.
//
// What it holds: where the game files and keys are, the display (window size, fullscreen, vsync, scaling and filter), the console's mode (docked or handheld) and language, the audio
// (volume, mute, mute on focus loss, device), the remapped controls (a binding list for the keyboard and one for the gamepad, in the names of input.h), the enhancements behind one Original switch
// (all off by default: the frame rate is the first) and the advanced diagnostics.
//
// Rules the file follows (settings_load):
//   - a missing file is the defaults; a file that is not JSON is the defaults and a note, and is left alone until something is saved;
//   - an unknown member, a member of the wrong type or a value out of range falls back to that field's default, one note names the field and says why; nothing throws;
//   - a binding that does not name a known source and target is dropped with a note; a list with nothing left is the default list;
//   - the language must be one of the game's (the NACP's supported-language mask passes in); the default is en-US when the game has it, else the game's first.
// settings_save writes the file atomically (a temporary file beside it, flushed, then renamed over it), so a stop leaves the old file or the new one.

#include <functional>
#include <map>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "common/file.h"
#include "common/json.h"
#include "system/input.h"
#include "system/mods.h"
#include "graphics/anti_aliasing.h"
#include "system/aspect_ratio.h"
#include "system/text_speed.h"

namespace ttyd {

struct InstallPaths;  // install/install.h
struct RunOptions;    // system/boot.h

struct SettingsNote {
    std::string field;    // "display.window_width"
    std::string message;  // what was wrong and what was used instead
};

struct GameFilesSettings {
    std::string game_dir = "Paper Mario The Thousand Year Door";  // the folder with the NSPs
    std::string keys_dir;                                          // empty: <game_dir>/Keys
};

struct DisplaySettings {
    u32 window_width = 1280, window_height = 720;  // the window's client size when it is not fullscreen
    bool fullscreen = false;                       // borderless desktop fullscreen
    bool vsync = true;                             // FIFO presentation; off: the lowest-latency mode the surface has
    std::string scaling = "fit";                   // fit (largest size that keeps the picture's aspect: 16:9, or the wider 21:9 of the aspect-ratio enhancement), integer (whole multiples of the game's size) or stretch
    std::string filter = "linear";                 // linear or nearest
};

struct PlatformSettings {
    bool docked = true;             // false: handheld (the Handheld controller style)
    std::string language = "en-US"; // one of the game's languages (application_language_codes)
};

struct AudioSettings {
    float volume = 1.0f;  // 0 to 1
    bool mute = false;
    bool mute_on_focus_loss = false;  // silences the game while its window is not the focused one (another window is in front), and brings it back on return
    std::string device;   // a playback device's name; empty: the default
};

struct BindingEntry {
    std::string source;  // "key:W", "pad:south", "axis:leftx-"
    std::string target;  // "A", "stick_l.up"
    bool operator==(const BindingEntry&) const = default;
};

struct InputSettings {
    std::vector<BindingEntry> keyboard, gamepad;
    InputSettings();  // the defaults of input.h
    bool is_default() const;
};

// An enhancement is a native source change, off by default, switched on only when `original` is off. The on/off ones are named in enhancement_names(); the frame rate has a
// value of its own.
struct EnhancementSettings {
    bool original = true;                 // the one switch: on, every enhancement is off whatever its own setting
    std::map<std::string, bool> enabled;  // by name, only names in enhancement_names()
    u32 frame_rate = 30;                  // the frame-rate enhancement (graphics/frame_rate.h): 30 is the game as it shipped (off), 0 is "Match display" (the refresh rate of the display the window is on, resolved when the game starts), else one of enhancement_frame_rates()
    std::string text_speed = "default";   // the text-speed enhancement (system/text_speed.h): default (the game's own, off), fast (2x), faster (4x) or instant
    u32 resolution_scale = 1;             // internal resolution preset (system/render_resolution.h), read when the game starts
    u32 anisotropic_filtering = 0;        // the anisotropic-filtering enhancement (graphics/nvn_enums.h effective_anisotropy, vk_draw.h): 0 is the game's own anisotropy (off), else 2, 4, 8 or 16 (enhancement_anisotropic_filtering_levels()): the level the world's mipmapped textures are filtered at when the game asks for less. Applies at once
    std::string aspect_ratio = "16:9";    // the aspect-ratio enhancement (system/aspect_ratio.h): 16:9 (the game as shipped, off) or 21:9 (ultrawide, 64:27: 2560x1080 docked). Applies at once
    std::string anti_aliasing = "fxaa";   // the anti-aliasing enhancement (graphics/anti_aliasing.h): fxaa (the game's own, off), off (none), smaa_low, smaa_medium, smaa_high or smaa_ultra (SMAA 1x in place of the game's FXAA). Applies at once
};
const std::vector<std::string>& enhancement_names();
const std::vector<u32>& enhancement_frame_rates();  // the values the setting takes: 30 (off), 60, 120, 144, 165, 240, and 0 (Match display)
const std::vector<u32>& enhancement_anisotropic_filtering_levels();  // the values the anisotropic-filtering setting takes: 0 (the game's own, off), 2, 4, 8, 16
constexpr u32 kFrameRateMatchDisplay = 0;           // the setting's value for "Match display"
struct Settings;
// Whether the named enhancement is in effect: the Original switch is off and the enhancement is on. What a native source change asks.
bool enhancement_enabled(const Settings& settings, std::string_view name);
// The frame rate in effect: 30 (the game's own) while the Original switch is on, else the setting (0: match the display, which ttyd resolves when the window exists, frame_rate.h).
// Read at start (ttyd): a change applies after a restart.
u32 enhancement_frame_rate(const Settings& settings);
// The resolution preset applied at startup. Original selects the native multiplier.
u32 enhancement_resolution_scale(const Settings& settings);
// The anisotropic-filtering level in effect: 0 (the game's own anisotropy) while the Original switch is on, else the setting (0, 2, 4, 8 or 16). Applies at once (ttyd's play host sets it
// when the settings change); the device's own limit clamps it at run time (vk_draw.h), which the settings do not know.
u32 enhancement_anisotropic_filtering(const Settings& settings);
// The aspect ratio in effect: 16:9 (the game's own) while the Original switch is on, else the setting. Applies at once (ttyd's play host sets it when the settings change; the game takes it
// at its next apply task).
AspectRatio enhancement_aspect_ratio(const Settings& settings);
// The text speed in effect: Default while the Original switch is on, else the setting. Applies at once (ttyd's play host sets it when the settings change).
TextSpeed enhancement_text_speed(const Settings& settings);
// The anti-aliasing in effect: the game's own FXAA while the Original switch is on, else the setting. Applies at once (ttyd's play host sets it when the settings change).
AntiAliasing enhancement_anti_aliasing(const Settings& settings);

struct AdvancedSettings {
    bool show_overlay = false;     // frame times, queue and audio statistics over the picture
    bool vk_validation = false;    // the Khronos validation layer (needs the Vulkan SDK's layer installed)
    bool robust_images = true;     // robust image access, when the device has it
};

struct Settings {
    GameFilesSettings game;
    DisplaySettings display;
    PlatformSettings platform;
    AudioSettings audio;
    InputSettings input;
    EnhancementSettings enhancements;
    std::vector<ModEntry> mods;
    AdvancedSettings advanced;
    bool operator==(const Settings&) const;
};

// The default Settings for a game whose NACP supports `supported_languages` (0: not known yet, then the language list is the 16 application languages).
Settings settings_defaults(u32 supported_languages);
// The languages the settings offer: the application languages of the mask, or all 16 when the mask is 0.
std::vector<std::string> settings_languages(u32 supported_languages);

// The default for one section ("game", "display", "platform", "audio", "input", "enhancements", "advanced") or all of them ("all"): restore defaults. False for a name that is none.
bool settings_restore_defaults(Settings& settings, std::string_view section, u32 supported_languages);

// Validation of a whole value in place: every field that is out of range or unknown takes its default and a note says so. Used by the loader and by the window's edits.
void settings_validate(Settings& settings, u32 supported_languages, std::vector<SettingsNote>& notes);

// JSON text of the settings (deterministic order) and the reverse: `settings` starts from the defaults, then takes what the text says; false (with a note) when the text is not JSON.
std::string settings_to_json(const Settings& settings);
bool settings_from_json(std::string_view text, u32 supported_languages, Settings& settings, std::vector<SettingsNote>& notes);

// data/user/settings.json: a missing file is the defaults (ok), one that cannot be read or parsed is the defaults with a note. The path's folder is made on save.
bool settings_load(const fs::path& path, u32 supported_languages, Settings& settings, std::vector<SettingsNote>& notes);
bool settings_save(const fs::path& path, const Settings& settings);

// Where the settings reach the game: the folders the install code reads and the options the run starts with (docked or handheld, language, the diagnostics). `paths.local` and
// `paths.knowledge` are the project's own and stay as they are.
void settings_apply(const Settings& settings, InstallPaths& paths, RunOptions& options);
// A binding list as the input core takes it. The strings are the entries' own: the result is valid while `entries` is alive and unchanged.
std::vector<InputBinding> settings_input_bindings(const std::vector<BindingEntry>& entries);

// The self-test (ttyd-tool selftest): defaults, a round trip, every kind of bad input, restore defaults, the atomic save and a stop in the middle of one.
void settings_selftest(const std::function<void(std::string_view, bool)>& check);

}  // namespace ttyd
