#include "system/settings.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <format>
#include <set>

#include "common/json_read.h"
#include "graphics/frame_rate.h"
#include "install/install.h"
#include "system/boot.h"
#include "system/platform_config.h"
#include "system/render_resolution.h"
#include "system/save_tree.h"

namespace ttyd {

namespace {

constexpr u32 kMinWindow = 320, kMaxWindow = 16384;
constexpr std::string_view kScalings[] = {"fit", "integer", "stretch"};
constexpr std::string_view kFilters[] = {"linear", "nearest"};
constexpr size_t kMaxText = 1024, kMaxBindings = 256;

template <size_t N>
bool one_of(const std::string& value, const std::string_view (&list)[N]) {
    return std::find(std::begin(list), std::end(list), std::string_view(value)) != std::end(list);
}

bool plain_text(const std::string& text, size_t limit) {
    if (text.size() > limit) return false;
    return std::none_of(text.begin(), text.end(), [](char ch) { return static_cast<unsigned char>(ch) < 0x20 || ch == 0x7F; });
}

std::vector<BindingEntry> entries_of(std::span<const InputBinding> bindings) {
    std::vector<BindingEntry> out;
    for (const InputBinding& b : bindings) out.push_back({b.source, b.target});
    return out;
}

void note(std::vector<SettingsNote>& notes, std::string field, std::string message) { notes.push_back({std::move(field), std::move(message)}); }

std::string default_language(u32 supported_languages) {
    const std::vector<std::string> languages = settings_languages(supported_languages);
    return std::find(languages.begin(), languages.end(), "en-US") != languages.end() || languages.empty() ? "en-US" : languages.front();
}

}  // namespace

InputSettings::InputSettings() : keyboard(entries_of(default_keyboard_bindings())), gamepad(entries_of(default_gamepad_bindings())) {}

bool InputSettings::is_default() const { return keyboard == entries_of(default_keyboard_bindings()) && gamepad == entries_of(default_gamepad_bindings()); }

const std::vector<std::string>& enhancement_names() {
    static const std::vector<std::string> names{"faster_loading"};
    return names;
}

bool enhancement_enabled(const Settings& settings, std::string_view name) {
    if (settings.enhancements.original) return false;
    const auto it = settings.enhancements.enabled.find(std::string(name));
    return it != settings.enhancements.enabled.end() && it->second;
}

const std::vector<u32>& enhancement_frame_rates() {
    static const std::vector<u32> rates{kFrameRateBase, 60, 120, 144, 165, 240, kFrameRateMatchDisplay};
    return rates;
}

u32 enhancement_frame_rate(const Settings& settings) { return settings.enhancements.original ? kFrameRateBase : settings.enhancements.frame_rate; }

u32 enhancement_resolution_scale(const Settings& settings) { return settings.enhancements.original ? 1u : settings.enhancements.resolution_scale; }

const std::vector<u32>& enhancement_anisotropic_filtering_levels() {
    static const std::vector<u32> levels{0, 2, 4, 8, 16};
    return levels;
}

u32 enhancement_anisotropic_filtering(const Settings& settings) { return settings.enhancements.original ? 0u : settings.enhancements.anisotropic_filtering; }

AntiAliasing enhancement_anti_aliasing(const Settings& settings) {
    AntiAliasing mode = AntiAliasing::GameFxaa;
    if (!settings.enhancements.original) anti_aliasing_parse(settings.enhancements.anti_aliasing, mode);
    return mode;
}

AspectRatio enhancement_aspect_ratio(const Settings& settings) {
    AspectRatio ratio = AspectRatio::Ratio16x9;
    if (!settings.enhancements.original) aspect_ratio_parse(settings.enhancements.aspect_ratio, ratio);
    return ratio;
}

TextSpeed enhancement_text_speed(const Settings& settings) {
    TextSpeed speed = TextSpeed::Default;
    if (!settings.enhancements.original) text_speed_parse(settings.enhancements.text_speed, speed);
    return speed;
}

bool Settings::operator==(const Settings& o) const {
    return game.game_dir == o.game.game_dir && game.keys_dir == o.game.keys_dir && display.window_width == o.display.window_width && display.window_height == o.display.window_height &&
           display.fullscreen == o.display.fullscreen && display.vsync == o.display.vsync && display.scaling == o.display.scaling && display.filter == o.display.filter &&
           platform.docked == o.platform.docked && platform.language == o.platform.language && audio.volume == o.audio.volume && audio.mute == o.audio.mute && audio.mute_on_focus_loss == o.audio.mute_on_focus_loss && audio.device == o.audio.device &&
           input.keyboard == o.input.keyboard && input.gamepad == o.input.gamepad && enhancements.original == o.enhancements.original && enhancements.enabled == o.enhancements.enabled && enhancements.frame_rate == o.enhancements.frame_rate && enhancements.text_speed == o.enhancements.text_speed && enhancements.resolution_scale == o.enhancements.resolution_scale && enhancements.anisotropic_filtering == o.enhancements.anisotropic_filtering && enhancements.aspect_ratio == o.enhancements.aspect_ratio && enhancements.anti_aliasing == o.enhancements.anti_aliasing &&
           mods == o.mods && advanced.show_overlay == o.advanced.show_overlay && advanced.vk_validation == o.advanced.vk_validation && advanced.robust_images == o.advanced.robust_images;
}

std::vector<std::string> settings_languages(u32 supported_languages) {
    if (supported_languages == 0) return application_language_codes(0xFFFF);  // the control data is not known: every application language
    return application_language_codes(supported_languages);
}

Settings settings_defaults(u32 supported_languages) {
    Settings s;
    s.platform.language = default_language(supported_languages);
    return s;
}

bool settings_restore_defaults(Settings& settings, std::string_view section, u32 supported_languages) {
    const Settings d = settings_defaults(supported_languages);
    if (section == "all") settings = d;
    else if (section == "game") settings.game = d.game;
    else if (section == "display") settings.display = d.display;
    else if (section == "platform") settings.platform = d.platform;
    else if (section == "audio") settings.audio = d.audio;
    else if (section == "input") settings.input = d.input;
    else if (section == "enhancements") settings.enhancements = d.enhancements;
    else if (section == "mods") settings.mods.clear();
    else if (section == "advanced") settings.advanced = d.advanced;
    else return false;
    return true;
}

// ---- validation ---------------------------------------------------------------------------------------------------------------------------------------

namespace {

void validate_bindings(std::vector<BindingEntry>& list, const std::vector<BindingEntry>& defaults, const char* field, std::vector<SettingsNote>& notes) {
    std::vector<BindingEntry> kept;
    for (const BindingEntry& b : list) {
        if (!input_source_valid(b.source)) {
            note(notes, field, std::format("the binding source \"{}\" is not a key:<name>, pad:<name> or axis:<name><+|-> the controls know: the binding is dropped", b.source));
        } else if (!input_target_valid(b.target)) {
            note(notes, field, std::format("the binding target \"{}\" is not a button or a stick direction: the binding is dropped", b.target));
        } else if (std::find(kept.begin(), kept.end(), b) != kept.end()) {
            note(notes, field, std::format("the binding {} -> {} is there twice: the second is dropped", b.source, b.target));
        } else if (kept.size() >= kMaxBindings) {
            note(notes, field, std::format("more than {} bindings: the rest are dropped", kMaxBindings));
            break;
        } else {
            kept.push_back(b);
        }
    }
    if (kept.empty()) {
        if (!list.empty()) note(notes, field, "no valid binding is left: the default list is used");
        kept = defaults;
    }
    list = std::move(kept);
}

}  // namespace

void settings_validate(Settings& s, u32 supported_languages, std::vector<SettingsNote>& notes) {
    const Settings d = settings_defaults(supported_languages);
    auto text = [&](std::string& value, const std::string& fallback, const char* field) {
        if (!plain_text(value, kMaxText)) {
            note(notes, field, "is not plain text of at most 1024 characters: the default is used");
            value = fallback;
        }
    };
    text(s.game.game_dir, d.game.game_dir, "game.game_dir");
    text(s.game.keys_dir, d.game.keys_dir, "game.keys_dir");
    if (s.game.game_dir.empty()) {
        note(notes, "game.game_dir", "is empty: the default is used");
        s.game.game_dir = d.game.game_dir;
    }
    if (s.display.window_width < kMinWindow || s.display.window_width > kMaxWindow) {
        note(notes, "display.window_width", std::format("{} is outside {} to {}: the default {} is used", s.display.window_width, kMinWindow, kMaxWindow, d.display.window_width));
        s.display.window_width = d.display.window_width;
    }
    if (s.display.window_height < kMinWindow || s.display.window_height > kMaxWindow) {
        note(notes, "display.window_height", std::format("{} is outside {} to {}: the default {} is used", s.display.window_height, kMinWindow, kMaxWindow, d.display.window_height));
        s.display.window_height = d.display.window_height;
    }
    if (!one_of(s.display.scaling, kScalings)) {
        note(notes, "display.scaling", std::format("\"{}\" is not fit, integer or stretch: the default \"{}\" is used", s.display.scaling, d.display.scaling));
        s.display.scaling = d.display.scaling;
    }
    if (!one_of(s.display.filter, kFilters)) {
        note(notes, "display.filter", std::format("\"{}\" is not linear or nearest: the default \"{}\" is used", s.display.filter, d.display.filter));
        s.display.filter = d.display.filter;
    }
    const std::vector<std::string> languages = settings_languages(supported_languages);
    if (std::find(languages.begin(), languages.end(), s.platform.language) == languages.end()) {
        note(notes, "platform.language", std::format("\"{}\" is not one of the game's languages: \"{}\" is used", s.platform.language, d.platform.language));
        s.platform.language = d.platform.language;
    }
    if (!std::isfinite(s.audio.volume) || s.audio.volume < 0.0f || s.audio.volume > 1.0f) {
        note(notes, "audio.volume", std::format("{} is outside 0 to 1: the default {} is used", s.audio.volume, d.audio.volume));
        s.audio.volume = d.audio.volume;
    }
    s.audio.volume = static_cast<float>(std::round(static_cast<double>(s.audio.volume) * 100.0) / 100.0);  // hundredths: what the file writes and the window shows
    text(s.audio.device, d.audio.device, "audio.device");
    validate_bindings(s.input.keyboard, d.input.keyboard, "input.keyboard", notes);
    validate_bindings(s.input.gamepad, d.input.gamepad, "input.gamepad", notes);
    const std::vector<u32>& rates = enhancement_frame_rates();
    if (std::find(rates.begin(), rates.end(), s.enhancements.frame_rate) == rates.end()) {
        note(notes, "enhancements.frame_rate", std::format("{} is not 30, 60, 120, 144, 165, 240 or 0 (match the display): the default {} is used", s.enhancements.frame_rate, d.enhancements.frame_rate));
        s.enhancements.frame_rate = d.enhancements.frame_rate;
    }
    if (render_resolution(s.enhancements.resolution_scale).setting != s.enhancements.resolution_scale) {
        note(notes, "enhancements.resolution_scale", std::format("unknown resolution preset {}: using {}", s.enhancements.resolution_scale, d.enhancements.resolution_scale));
        s.enhancements.resolution_scale = d.enhancements.resolution_scale;
    }
    const std::vector<u32>& levels = enhancement_anisotropic_filtering_levels();
    if (std::find(levels.begin(), levels.end(), s.enhancements.anisotropic_filtering) == levels.end()) {
        note(notes, "enhancements.anisotropic_filtering", std::format("{} is not 0 (the game's own), 2, 4, 8 or 16: the default {} is used", s.enhancements.anisotropic_filtering, d.enhancements.anisotropic_filtering));
        s.enhancements.anisotropic_filtering = d.enhancements.anisotropic_filtering;
    }
    if (AspectRatio ratio; !aspect_ratio_parse(s.enhancements.aspect_ratio, ratio)) {
        note(notes, "enhancements.aspect_ratio", std::format("\"{}\" is not 16:9 or 21:9: the default \"{}\" is used", s.enhancements.aspect_ratio, d.enhancements.aspect_ratio));
        s.enhancements.aspect_ratio = d.enhancements.aspect_ratio;
    }
    if (AntiAliasing mode; !anti_aliasing_parse(s.enhancements.anti_aliasing, mode)) {
        note(notes, "enhancements.anti_aliasing", std::format("\"{}\" is not off, fxaa, smaa_low, smaa_medium, smaa_high or smaa_ultra: the default \"{}\" is used", s.enhancements.anti_aliasing, d.enhancements.anti_aliasing));
        s.enhancements.anti_aliasing = d.enhancements.anti_aliasing;
    }
    if (TextSpeed speed; !text_speed_parse(s.enhancements.text_speed, speed)) {
        note(notes, "enhancements.text_speed", std::format("\"{}\" is not default, fast, faster or instant: the default \"{}\" is used", s.enhancements.text_speed, d.enhancements.text_speed));
        s.enhancements.text_speed = d.enhancements.text_speed;
    }
    const std::vector<std::string>& known = enhancement_names();
    for (auto it = s.enhancements.enabled.begin(); it != s.enhancements.enabled.end();) {
        if (std::find(known.begin(), known.end(), it->first) == known.end()) {
            note(notes, "enhancements.enabled." + it->first, "is not an enhancement this version has: it is dropped");
            it = s.enhancements.enabled.erase(it);
        } else {
            ++it;
        }
    }
}

// ---- JSON ---------------------------------------------------------------------------------------------------------------------------------------------

std::string settings_to_json(const Settings& s) {
    JsonWriter json;
    json.begin_object().field("version", 1);
    json.key("game").begin_object().field("game_dir", s.game.game_dir).field("keys_dir", s.game.keys_dir).end_object();
    json.key("display").begin_object().field("window_width", s.display.window_width).field("window_height", s.display.window_height).field("fullscreen", s.display.fullscreen);
    json.field("vsync", s.display.vsync).field("scaling", s.display.scaling).field("filter", s.display.filter).end_object();
    json.key("platform").begin_object().field("docked", s.platform.docked).field("language", s.platform.language).end_object();
    json.key("audio").begin_object().field("volume", std::round(static_cast<double>(s.audio.volume) * 100.0) / 100.0).field("mute", s.audio.mute).field("mute_on_focus_loss", s.audio.mute_on_focus_loss).field("device", s.audio.device).end_object();
    auto write_list = [&](const char* name, const std::vector<BindingEntry>& list) {
        json.key(name).begin_array();
        for (const BindingEntry& b : list) json.begin_object().field("source", b.source).field("target", b.target).end_object();
        json.end_array();
    };
    json.key("input").begin_object();
    write_list("keyboard", s.input.keyboard);
    write_list("gamepad", s.input.gamepad);
    json.end_object();
    json.key("enhancements").begin_object().field("original", s.enhancements.original).key("enabled").begin_object();
    for (const auto& [name, on] : s.enhancements.enabled) json.field(name, on);
    json.end_object().field("frame_rate", s.enhancements.frame_rate).field("text_speed", s.enhancements.text_speed).field("resolution_scale", s.enhancements.resolution_scale).field("anisotropic_filtering", s.enhancements.anisotropic_filtering).field("aspect_ratio", s.enhancements.aspect_ratio).field("anti_aliasing", s.enhancements.anti_aliasing).end_object();
    json.key("mods").begin_array();
    for (const auto& mod : s.mods) json.begin_object().field("folder", mod.folder).field("enabled", mod.enabled).end_object();
    json.end_array();
    json.key("advanced").begin_object().field("show_overlay", s.advanced.show_overlay).field("vk_validation", s.advanced.vk_validation).field("robust_images", s.advanced.robust_images).end_object();
    json.end_object();
    return json.text() + "\n";
}

namespace {

// One member of a section by name; a member of the wrong type is a note and the field keeps its default.
struct Reader {
    Reader(std::vector<SettingsNote>& n, std::string s) : notes(n), section(std::move(s)) {}
    std::vector<SettingsNote>& notes;
    std::string section;
    std::set<std::string> seen;

    const JsonValue* member(const JsonValue& object, const char* name) {
        seen.insert(name);
        return object.find(name);
    }
    void boolean(const JsonValue& object, const char* name, bool& out) {
        const JsonValue* v = member(object, name);
        if (!v) return;
        if (v->kind != JsonValue::Kind::Bool) return note(notes, section + "." + name, "is not true or false: the default is used");
        out = v->boolean;
    }
    void text(const JsonValue& object, const char* name, std::string& out) {
        const JsonValue* v = member(object, name);
        if (!v) return;
        if (!v->is_string()) return note(notes, section + "." + name, "is not text: the default is used");
        out = v->string;
    }
    void whole(const JsonValue& object, const char* name, u32& out) {
        const JsonValue* v = member(object, name);
        if (!v) return;
        if (!v->is_number() || !std::isfinite(v->number) || v->number != std::floor(v->number) || v->number < 0 || v->number > 4294967295.0)
            return note(notes, section + "." + name, "is not a whole number of at most 4294967295: the default is used");
        out = static_cast<u32>(v->number);
    }
    void real(const JsonValue& object, const char* name, float& out) {
        const JsonValue* v = member(object, name);
        if (!v) return;
        if (!v->is_number() || !std::isfinite(v->number)) return note(notes, section + "." + name, "is not a number: the default is used");
        out = static_cast<float>(v->number);
    }
    void unknown(const JsonValue& object) {
        for (const auto& [name, value] : object.object)
            if (!seen.contains(name)) note(notes, section + "." + name, "is not a setting this version has: it is ignored");
    }
};

void read_bindings(const JsonValue& object, const char* name, std::vector<BindingEntry>& out, std::vector<SettingsNote>& notes) {
    const JsonValue* list = object.find(name);
    if (!list) return;
    const std::string field = std::string("input.") + name;
    if (!list->is_array()) return note(notes, field, "is not a list of {\"source\", \"target\"} bindings: the default list is used");
    std::vector<BindingEntry> read;
    for (const JsonValue& item : list->array) {
        if (!item.is_object() || !item.find("source") || !item.find("target") || !item.find("source")->is_string() || !item.find("target")->is_string()) {
            note(notes, field, "an entry is not {\"source\": text, \"target\": text}: it is dropped");
            continue;
        }
        read.push_back({item.find("source")->string, item.find("target")->string});
    }
    out = std::move(read);  // the entries that are not valid names are dropped (with their notes) by settings_validate
}

}  // namespace

bool settings_from_json(std::string_view text, u32 supported_languages, Settings& s, std::vector<SettingsNote>& notes) {
    s = settings_defaults(supported_languages);
    JsonValue root;
    std::string error;
    if (!json_parse(text, root, error)) {
        note(notes, "file", "is not valid JSON (" + error + "): the defaults are used");
        return false;
    }
    if (!root.is_object()) {
        note(notes, "file", "is not a JSON object: the defaults are used");
        return false;
    }
    std::set<std::string> sections;
    auto section = [&](const char* name) -> const JsonValue* {
        sections.insert(name);
        const JsonValue* v = root.find(name);
        if (!v) return nullptr;
        if (!v->is_object()) {
            note(notes, name, "is not an object: the section's defaults are used");
            return nullptr;
        }
        return v;
    };
    sections.insert("version");
    if (const JsonValue* v = root.find("version"); v && (!v->is_number() || v->number != 1)) note(notes, "version", "is not 1: the file is read as version 1 anyway");
    if (const JsonValue* o = section("game")) {
        Reader r{notes, "game"};
        r.text(*o, "game_dir", s.game.game_dir);
        r.text(*o, "keys_dir", s.game.keys_dir);
        r.unknown(*o);
    }
    if (const JsonValue* o = section("display")) {
        Reader r{notes, "display"};
        r.whole(*o, "window_width", s.display.window_width);
        r.whole(*o, "window_height", s.display.window_height);
        r.boolean(*o, "fullscreen", s.display.fullscreen);
        r.boolean(*o, "vsync", s.display.vsync);
        r.text(*o, "scaling", s.display.scaling);
        r.text(*o, "filter", s.display.filter);
        r.unknown(*o);
    }
    if (const JsonValue* o = section("platform")) {
        Reader r{notes, "platform"};
        r.boolean(*o, "docked", s.platform.docked);
        r.text(*o, "language", s.platform.language);
        r.unknown(*o);
    }
    if (const JsonValue* o = section("audio")) {
        Reader r{notes, "audio"};
        r.real(*o, "volume", s.audio.volume);
        r.boolean(*o, "mute", s.audio.mute);
        r.boolean(*o, "mute_on_focus_loss", s.audio.mute_on_focus_loss);
        r.text(*o, "device", s.audio.device);
        r.unknown(*o);
    }
    if (const JsonValue* o = section("input")) {
        Reader r{notes, "input"};
        read_bindings(*o, "keyboard", s.input.keyboard, notes);
        read_bindings(*o, "gamepad", s.input.gamepad, notes);
        r.seen = {"keyboard", "gamepad"};
        r.unknown(*o);
    }
    if (const JsonValue* o = section("enhancements")) {
        Reader r{notes, "enhancements"};
        r.boolean(*o, "original", s.enhancements.original);
        r.whole(*o, "frame_rate", s.enhancements.frame_rate);
        r.text(*o, "text_speed", s.enhancements.text_speed);
        r.whole(*o, "resolution_scale", s.enhancements.resolution_scale);
        r.whole(*o, "anisotropic_filtering", s.enhancements.anisotropic_filtering);
        r.text(*o, "aspect_ratio", s.enhancements.aspect_ratio);
        r.text(*o, "anti_aliasing", s.enhancements.anti_aliasing);
        if (const JsonValue* list = r.member(*o, "enabled")) {
            if (!list->is_object()) {
                note(notes, "enhancements.enabled", "is not an object of name: true|false: the default (none) is used");
            } else {
                for (const auto& [name, value] : list->object) {
                    if (value.kind != JsonValue::Kind::Bool) note(notes, "enhancements.enabled." + name, "is not true or false: it is dropped");
                    else s.enhancements.enabled[name] = value.boolean;
                }
            }
        }
        r.unknown(*o);
    }
    sections.insert("mods");
    if (const JsonValue* mods = root.find("mods")) {
        if (!mods->is_array()) note(notes, "mods", "Expected a list of mod folders");
        std::set<std::string> folders;
        for (const auto& item : mods->array) {
            ModEntry mod;
            Reader r{notes, "mods"};
            if (item.is_object()) {
                r.text(item, "folder", mod.folder);
                r.boolean(item, "enabled", mod.enabled);
                r.unknown(item);
            }
            if (mod.folder.empty() || mod.folder.contains('\0') || !folders.insert(mod.folder).second)
                note(notes, "mods", "Ignored a missing or duplicate mod folder");
            else s.mods.push_back(std::move(mod));
        }
    }
    if (const JsonValue* o = section("advanced")) {
        Reader r{notes, "advanced"};
        r.boolean(*o, "show_overlay", s.advanced.show_overlay);
        r.boolean(*o, "vk_validation", s.advanced.vk_validation);
        r.boolean(*o, "robust_images", s.advanced.robust_images);
        r.unknown(*o);
    }
    for (const auto& [name, value] : root.object)
        if (!sections.contains(name)) note(notes, name, "is not a section this version has: it is ignored");
    settings_validate(s, supported_languages, notes);
    return true;
}

bool settings_load(const fs::path& path, u32 supported_languages, Settings& settings, std::vector<SettingsNote>& notes) {
    settings = settings_defaults(supported_languages);
    std::error_code ec;
    if (!fs::is_regular_file(path, ec)) return true;  // no file: the defaults
    std::vector<u8> bytes;
    try {
        bytes = read_file(path);
    } catch (const std::exception& e) {
        note(notes, "file", std::string("cannot be read (") + e.what() + "): the defaults are used");
        return false;
    }
    return settings_from_json(std::string_view(reinterpret_cast<const char*>(bytes.data()), bytes.size()), supported_languages, settings, notes);
}

bool settings_save(const fs::path& path, const Settings& settings) { return atomic_write_file(path, settings_to_json(settings)); }

std::vector<InputBinding> settings_input_bindings(const std::vector<BindingEntry>& entries) {
    std::vector<InputBinding> out;
    out.reserve(entries.size());
    for (const BindingEntry& b : entries) out.push_back({b.source.c_str(), b.target.c_str()});
    return out;
}

void settings_apply(const Settings& settings, InstallPaths& paths, RunOptions& options) {
    paths.game = utf8_path(settings.game.game_dir);
    paths.keys = settings.game.keys_dir.empty() ? paths.game / "Keys" : utf8_path(settings.game.keys_dir);
    options.language = settings.platform.language;  // -> configure_platform (boot.cpp) -> PlatformConfig::language, which nn::oe::GetDesiredLanguage and nn::settings answer from
    options.handheld = !settings.platform.docked;   // -> PlatformConfig::docked: the operation mode nn::oe reports and the controller style the input core feeds
    options.vk_validation = settings.advanced.vk_validation;
    options.robust_images = settings.advanced.robust_images;
    options.frame_rate = enhancement_frame_rate(settings);  // -> frame_rate_install (graphics/frame_rate.h): read at start
    options.text_speed = enhancement_text_speed(settings);  // -> text_speed_set (system/text_speed.h): ttyd also applies a change at once (play_host.cpp)
    options.resolution_scale = enhancement_resolution_scale(settings);
    options.faster_loading = enhancement_enabled(settings, "faster_loading");
    options.aspect_ratio = enhancement_aspect_ratio(settings);  // -> aspect_ratio_install (system/aspect_ratio.h) at start: ttyd also applies a change at once (play_host.cpp)
    options.anti_aliasing = enhancement_anti_aliasing(settings);  // -> NvnOptions::anti_aliasing (graphics/vk_smaa.h) at start: ttyd also applies a change at once (play_host.cpp)
    options.anisotropic_filtering = enhancement_anisotropic_filtering(settings);  // -> NvnOptions::anisotropic_filtering (graphics/nvn.h) at start: ttyd also applies a change at once (play_host.cpp)
}

// ---- the self-test ------------------------------------------------------------------------------------------------------------------------------------

namespace {

bool has_note(const std::vector<SettingsNote>& notes, std::string_view field) {
    return std::any_of(notes.begin(), notes.end(), [&](const SettingsNote& n) { return n.field == field; });
}

bool put_text(const fs::path& path, std::string_view text) {
    std::error_code ec;
    fs::create_directories(path.parent_path(), ec);
    FILE* f = nullptr;
#ifdef _WIN32
    if (_wfopen_s(&f, path.c_str(), L"wb") != 0) return false;
#else
    f = std::fopen(path.c_str(), "wb");
#endif
    if (!f) return false;
    const bool ok = std::fwrite(text.data(), 1, text.size(), f) == text.size();
    std::fclose(f);
    return ok;
}

}  // namespace

void settings_selftest(const std::function<void(std::string_view, bool)>& check) {
    constexpr u32 kAll = 0xFFFF;                            // every application language
    constexpr u32 kJapaneseOnly = 1u << 2;                  // bit 2 is ApplicationLanguage::Japanese
    std::vector<SettingsNote> notes;
    const Settings defaults = settings_defaults(kAll);

    // defaults
    check("settings: the defaults are docked, en-US, windowed 1280x720 with vsync, full volume, the Original switch on and no enhancement on",
          defaults.platform.docked && defaults.platform.language == "en-US" && defaults.display.window_width == 1280 && defaults.display.window_height == 720 && !defaults.display.fullscreen &&
              defaults.display.vsync && defaults.audio.volume == 1.0f && !defaults.audio.mute && !defaults.audio.mute_on_focus_loss && defaults.enhancements.original && defaults.enhancements.enabled.empty() && !enhancement_enabled(defaults, "faster_loading") &&
              defaults.enhancements.frame_rate == 30 && enhancement_frame_rate(defaults) == 30 && !enhancement_enabled(defaults, "anything") && !defaults.advanced.show_overlay && !defaults.advanced.vk_validation && defaults.advanced.robust_images);
    check("settings: the default controls are input.h's keyboard and gamepad lists", defaults.input.is_default() && defaults.input.keyboard.size() == default_keyboard_bindings().size() && defaults.input.gamepad.size() == default_gamepad_bindings().size());
    check("settings: a game without en-US starts in its first language", settings_defaults(kJapaneseOnly).platform.language == "ja");
    {
        // the game's own list, from the extracted control data when it is there
        std::error_code ec;
        const fs::path nacp = "data/local/control/control.nacp";
        if (fs::is_regular_file(nacp, ec)) {
            const ApplicationControl control = read_application_control(nacp);
            const std::vector<std::string> languages = settings_languages(control.supported_languages);
            check("settings: the game's languages are the 13 its application control data lists, and the default is one of them",
                  languages.size() == 13 && std::find(languages.begin(), languages.end(), settings_defaults(control.supported_languages).platform.language) != languages.end());
        }
    }

    // a round trip, byte for byte
    {
        Settings s = defaults;
        s.game.game_dir = "D:/games/Paper Mario";
        s.game.keys_dir = "D:/keys";
        s.mods = {{"D:/Mods/Text", false, "Disabled", true}, {"D:/Mods/Art", true, "Ready", true}};
        s.display = {1920, 1080, true, false, "integer", "nearest"};
        s.platform = {false, "ja"};
        s.audio = {0.35f, true, true, "Speakers (Realtek)"};
        s.input.keyboard.push_back({"key:P", "A"});
        s.input.gamepad.erase(s.input.gamepad.begin());
        s.enhancements.original = false;
        s.enhancements.frame_rate = 120;
        s.enhancements.resolution_scale = 3;
        s.enhancements.enabled["faster_loading"] = true;
        s.enhancements.anisotropic_filtering = 8;
        s.advanced = {true, true, false};
        const std::string a = settings_to_json(s);
        Settings back;
        notes.clear();
        const bool parsed = settings_from_json(a, kAll, back, notes);
        check("settings: a changed value of every kind survives writing and reading, with no note", parsed && notes.empty() && back == s && settings_to_json(back) == a);
        Settings two;
        notes.clear();
        settings_from_json(settings_to_json(defaults), kAll, two, notes);
        check("settings: the defaults survive the round trip, and the text is the same every time", notes.empty() && two == defaults && settings_to_json(two) == settings_to_json(defaults));
    }

    // bad input never throws and always falls back to the field's default with a note that names it
    {
        const char* bad = R"({"display":{"window_width":-5,"window_height":"tall","fullscreen":3,"scaling":"zoom","filter":"cubic","vsync":false},
            "audio":{"volume":7,"mute":"yes","mute_on_focus_loss":2,"device":5},"platform":{"language":"xx","docked":false},
            "input":{"keyboard":[{"source":"key:W","target":"nonsense"},{"source":"pad:zzz","target":"A"},{"source":"key:P","target":"A"},{"source":"key:P","target":"A"},{"x":1}],"gamepad":"none"},
            "enhancements":{"original":false,"enabled":{"nothing_yet":true},"frame_rate":45},"advanced":{"show_overlay":1,"extra":true},"game":[],"bogus":1})";
        Settings s;
        notes.clear();
        const bool parsed = settings_from_json(bad, kAll, s, notes);
        check("settings: out-of-range and wrong-type values fall back to their defaults and say so, and the valid ones next to them are kept",
              parsed && s.display.window_width == 1280 && s.display.window_height == 720 && !s.display.fullscreen && s.display.scaling == "fit" && s.display.filter == "linear" && !s.display.vsync &&
                  s.audio.volume == 1.0f && !s.audio.mute && !s.audio.mute_on_focus_loss && s.audio.device.empty() && s.platform.language == "en-US" && !s.platform.docked && !s.enhancements.original && s.enhancements.enabled.empty() && s.enhancements.frame_rate == 30 &&
                  !s.advanced.show_overlay);
        check("settings: each of them has a note naming the field",
              has_note(notes, "display.window_width") && has_note(notes, "display.window_height") && has_note(notes, "display.fullscreen") && has_note(notes, "display.scaling") && has_note(notes, "display.filter") &&
                  has_note(notes, "audio.volume") && has_note(notes, "audio.mute") && has_note(notes, "audio.mute_on_focus_loss") && has_note(notes, "audio.device") && has_note(notes, "platform.language") && has_note(notes, "input.keyboard") &&
                  has_note(notes, "input.gamepad") && has_note(notes, "enhancements.enabled.nothing_yet") && has_note(notes, "enhancements.frame_rate") && has_note(notes, "advanced.show_overlay") && has_note(notes, "advanced.extra") && has_note(notes, "game") &&
                  has_note(notes, "bogus"));
        check("settings: of a remapped list the bad bindings are dropped and the good one stays (once)",
              std::count(s.input.keyboard.begin(), s.input.keyboard.end(), BindingEntry{"key:P", "A"}) == 1 && std::none_of(s.input.keyboard.begin(), s.input.keyboard.end(), [](const BindingEntry& b) { return b.target == "nonsense"; }) &&
                  s.input.keyboard.size() == 1 && s.input.gamepad == defaults.input.gamepad);
        Settings empty_list;
        notes.clear();
        settings_from_json(R"({"input":{"keyboard":[{"source":"nope","target":"A"}]}})", kAll, empty_list, notes);
        check("settings: a list with no valid binding left is the default list", empty_list.input.keyboard == defaults.input.keyboard && has_note(notes, "input.keyboard"));
    }
    {
        Settings s;
        notes.clear();
        check("settings: text that is not JSON is the defaults and one note", !settings_from_json("{ not json", kAll, s, notes) && s == defaults && notes.size() == 1);
        notes.clear();
        check("settings: JSON that is not an object is the defaults and a note", !settings_from_json("[1,2]", kAll, s, notes) && s == defaults && has_note(notes, "file"));
        notes.clear();
        check("settings: an empty object is the defaults without a note", settings_from_json("{}", kAll, s, notes) && s == defaults && notes.empty());
        notes.clear();
        settings_from_json(R"({"platform":{"language":"fr-CA"}})", kJapaneseOnly, s, notes);
        check("settings: a language the game does not have is refused", s.platform.language == "ja" && has_note(notes, "platform.language"));
        notes.clear();
        settings_from_json(R"({"display":{"window_width":99999999999,"window_height":100.5}})", kAll, s, notes);
        check("settings: a width past 32 bits and a fractional height are notes, not crashes", s.display.window_width == 1280 && s.display.window_height == 720 && has_note(notes, "display.window_width") && has_note(notes, "display.window_height"));
    }

    // restore defaults
    {
        Settings s = defaults;
        s.display.fullscreen = true;
        s.audio.mute = true;
        s.platform.docked = false;
        s.input.keyboard.clear();
        s.input.keyboard.push_back({"key:P", "A"});
        Settings one = s;
        const bool ok = settings_restore_defaults(one, "display", kAll);
        check("settings: restoring one section changes that section only", ok && !one.display.fullscreen && one.audio.mute && !one.platform.docked && one.input.keyboard.size() == 1);
        Settings controls = s;
        settings_restore_defaults(controls, "input", kAll);
        check("settings: restoring the controls brings back both default lists", controls.input.is_default() && controls.display.fullscreen);
        Settings all = s;
        check("settings: restoring everything is the defaults, and a name that is no section is refused", settings_restore_defaults(all, "all", kAll) && all == defaults && !settings_restore_defaults(all, "colours", kAll));
    }

    // the Original switch
    {
        Settings s = defaults;
        s.enhancements.enabled["x"] = true;
        s.enhancements.original = false;
        check("settings: with the Original switch off an enhancement that is on is in effect; with it on, none is", enhancement_enabled(s, "x") && !enhancement_enabled(s, "y") && (s.enhancements.original = true, !enhancement_enabled(s, "x")));
        Settings f = defaults;
        f.enhancements.frame_rate = 120;
        const u32 while_original = enhancement_frame_rate(f);
        f.enhancements.original = false;
        const u32 while_changed = enhancement_frame_rate(f);
        f.enhancements.frame_rate = 60;
        check("settings: the frame rate is 30 while the Original switch is on, whatever its value, and the value once it is off; the choices are 30, 60, 120, 144, 165, 240 and match display (0)",
              while_original == 30 && while_changed == 120 && enhancement_frame_rate(f) == 60 && enhancement_frame_rates() == std::vector<u32>{30, 60, 120, 144, 165, 240, 0});
        {  // a file of an older version (30, 60 or 120), a new rate and match display load as they are; a rate that is not in the list falls back to 30 with a note naming the field
            std::string loaded_rates;
            for (const char* text : {R"({"enhancements":{"original":false,"frame_rate":30}})", R"({"enhancements":{"original":false,"frame_rate":60}})", R"({"enhancements":{"original":false,"frame_rate":120}})", R"({"enhancements":{"original":false,"frame_rate":144}})",
                                     R"({"enhancements":{"original":false,"frame_rate":165}})", R"({"enhancements":{"original":false,"frame_rate":240}})", R"({"enhancements":{"original":false,"frame_rate":0}})"}) {
                Settings one;
                notes.clear();
                settings_from_json(text, kAll, one, notes);
                loaded_rates += std::format("{}{}", notes.empty() ? "" : "!", one.enhancements.frame_rate) + " ";
            }
            check("settings: old files with 30, 60 and 120 still load, and so do 144, 165, 240 and 0 (match display), each with no note", loaded_rates == "30 60 120 144 165 240 0 ");
            Settings odd;
            notes.clear();
            settings_from_json(R"({"enhancements":{"original":false,"frame_rate":100}})", kAll, odd, notes);
            const bool note_names_it = has_note(notes, "enhancements.frame_rate");
            Settings negative;
            std::vector<SettingsNote> negative_notes;
            settings_from_json(R"({"enhancements":{"original":false,"frame_rate":-60}})", kAll, negative, negative_notes);
            check("settings: a rate that is not in the list (100, -60) falls back to 30 with a note that names the field", odd.enhancements.frame_rate == 30 && note_names_it && negative.enhancements.frame_rate == 30 && has_note(negative_notes, "enhancements.frame_rate"));
            Settings match = defaults;
            match.enhancements.frame_rate = kFrameRateMatchDisplay;
            const u32 while_original_match = enhancement_frame_rate(match);
            match.enhancements.original = false;
            check("settings: match display is the value 0 while the Original switch is off (the window resolves it to the display's refresh rate), 30 while it is on, and it survives the round trip",
                  while_original_match == 30 && enhancement_frame_rate(match) == kFrameRateMatchDisplay && frame_rate_match_display(144.0) == 144.0 && frame_rate_match_display(0.0) == 60.0 && frame_rate_match_display(30.0) == 60.0 && frame_rate_match_display(400.0) == 360.0 &&
                      [&] {
                          Settings back;
                          std::vector<SettingsNote> n2;
                          settings_from_json(settings_to_json(match), kAll, back, n2);
                          return n2.empty() && back == match;
                      }());
        }
        Settings wrong_type;
        notes.clear();
        settings_from_json(R"({"enhancements":{"original":false,"frame_rate":"fast"}})", kAll, wrong_type, notes);
        check("settings: a frame rate that is not a number is the default, with a note", wrong_type.enhancements.frame_rate == 30 && has_note(notes, "enhancements.frame_rate"));
        {  // the text speed: Default while the Original switch is on; each name round-trips; an unknown name or a number is the default with a note
            Settings t = defaults;
            t.enhancements.text_speed = "instant";
            const TextSpeed while_original = enhancement_text_speed(t);
            t.enhancements.original = false;
            std::string loaded;
            for (const char* name : {"default", "fast", "faster", "instant"}) {
                Settings one = t;
                one.enhancements.text_speed = name;
                Settings back;
                std::vector<SettingsNote> n2;
                settings_from_json(settings_to_json(one), kAll, back, n2);
                loaded += std::format("{}{}:{} ", n2.empty() && back == one ? "" : "!", back.enhancements.text_speed, static_cast<u32>(enhancement_text_speed(back)));
            }
            Settings odd, number;
            std::vector<SettingsNote> odd_notes, number_notes;
            settings_from_json(R"({"enhancements":{"original":false,"text_speed":"ludicrous"}})", kAll, odd, odd_notes);
            settings_from_json(R"({"enhancements":{"original":false,"text_speed":2}})", kAll, number, number_notes);
            check(std::format("settings: the text speed is Default while the Original switch is on and the setting once it is off; default, fast, faster and instant round-trip ({}); an unknown "
                              "name or a number is the default with a note",
                              loaded),
                  defaults.enhancements.text_speed == "default" && while_original == TextSpeed::Default && enhancement_text_speed(t) == TextSpeed::Instant &&
                      loaded == "default:0 fast:1 faster:2 instant:3 " && odd.enhancements.text_speed == "default" && has_note(odd_notes, "enhancements.text_speed") &&
                      number.enhancements.text_speed == "default" && has_note(number_notes, "enhancements.text_speed"));
        }
        {  // the resolution scale: 1 while the Original switch is on, the setting once it is off; all presets round-trip; a number outside the list, a negative, a fraction and a wrong type are 1 with a note
            Settings r = defaults;
            r.enhancements.resolution_scale = 3;
            const u32 while_original = enhancement_resolution_scale(r);
            r.enhancements.original = false;
            std::string loaded;
            for (const auto& preset : kRenderResolutions) {
                Settings one = r;
                one.enhancements.resolution_scale = preset.setting;
                Settings back;
                std::vector<SettingsNote> n2;
                settings_from_json(settings_to_json(one), kAll, back, n2);
                loaded += std::format("{}{}:{} ", n2.empty() && back == one ? "" : "!", back.enhancements.resolution_scale, enhancement_resolution_scale(back));
            }
            std::string refused;
            for (const char* text : {R"({"enhancements":{"original":false,"resolution_scale":0}})", R"({"enhancements":{"original":false,"resolution_scale":5}})", R"({"enhancements":{"original":false,"resolution_scale":-2}})",
                                     R"({"enhancements":{"original":false,"resolution_scale":2.5}})", R"({"enhancements":{"original":false,"resolution_scale":"2x"}})"}) {
                Settings odd;
                std::vector<SettingsNote> odd_notes;
                settings_from_json(text, kAll, odd, odd_notes);
                refused += std::format("{}{} ", has_note(odd_notes, "enhancements.resolution_scale") ? "" : "!", odd.enhancements.resolution_scale);
            }
            Settings old_file;
            std::vector<SettingsNote> old_notes;
            settings_from_json(R"({"enhancements":{"original":false,"frame_rate":60}})", kAll, old_file, old_notes);
            check(std::format("settings: the resolution is 1 while Original is on. Multipliers and fixed heights round-trip ({}); 0, 5, -2, 2.5 and \"2x\" are 1 with a note naming the field ({}); a file "
                              "without the member is 1 with no note",
                              loaded, refused),
                  defaults.enhancements.resolution_scale == 1 && enhancement_resolution_scale(defaults) == 1 && while_original == 1 && enhancement_resolution_scale(r) == 3 &&
                      loaded == "1:1 1080:1080 1440:1440 2:2 3:3 4:4 " && refused == "1 1 1 1 1 " && old_file.enhancements.resolution_scale == 1 && old_notes.empty());
        }
        {  // the anisotropic-filtering level: 0 while the Original switch is on, the setting once it is off; 0, 2, 4, 8 and 16 round-trip; a number outside the list, a negative, a fraction and a
           // wrong type are 0 with a note; a file from before the setting has it as 0 with no note
            Settings a = defaults;
            a.enhancements.anisotropic_filtering = 16;
            const u32 while_original = enhancement_anisotropic_filtering(a);
            a.enhancements.original = false;
            std::string loaded;
            for (const u32 n : {0u, 2u, 4u, 8u, 16u}) {
                Settings one = a;
                one.enhancements.anisotropic_filtering = n;
                Settings back;
                std::vector<SettingsNote> n2;
                settings_from_json(settings_to_json(one), kAll, back, n2);
                loaded += std::format("{}{}:{} ", n2.empty() && back == one ? "" : "!", back.enhancements.anisotropic_filtering, enhancement_anisotropic_filtering(back));
            }
            std::string refused;
            for (const char* text : {R"({"enhancements":{"original":false,"anisotropic_filtering":1}})", R"({"enhancements":{"original":false,"anisotropic_filtering":3}})", R"({"enhancements":{"original":false,"anisotropic_filtering":32}})",
                                     R"({"enhancements":{"original":false,"anisotropic_filtering":-4}})", R"({"enhancements":{"original":false,"anisotropic_filtering":4.5}})", R"({"enhancements":{"original":false,"anisotropic_filtering":"4x"}})"}) {
                Settings odd;
                std::vector<SettingsNote> odd_notes;
                settings_from_json(text, kAll, odd, odd_notes);
                refused += std::format("{}{} ", has_note(odd_notes, "enhancements.anisotropic_filtering") ? "" : "!", odd.enhancements.anisotropic_filtering);
            }
            Settings old_file;
            std::vector<SettingsNote> old_notes;
            settings_from_json(R"({"enhancements":{"original":false,"frame_rate":60}})", kAll, old_file, old_notes);
            check(std::format("settings: the anisotropic-filtering level is 0 while the Original switch is on and the setting (0, 2, 4, 8 or 16) once it is off; each round-trips ({}); 1, 3, 32, -4, 4.5 and \"4x\" are 0 with a "
                              "note naming the field ({}); a file without the member is 0 with no note",
                              loaded, refused),
                  defaults.enhancements.anisotropic_filtering == 0 && enhancement_anisotropic_filtering(defaults) == 0 && while_original == 0 && enhancement_anisotropic_filtering(a) == 16 &&
                      enhancement_anisotropic_filtering_levels() == std::vector<u32>{0, 2, 4, 8, 16} && loaded == "0:0 2:2 4:4 8:8 16:16 " && refused == "0 0 0 0 0 0 " && old_file.enhancements.anisotropic_filtering == 0 && old_notes.empty());
        }
        {  // the aspect ratio: 16:9 while the Original switch is on, the setting once it is off; 16:9 and 21:9 round-trip; any other text and a number are 16:9 with a note; a file from before the
           // setting has it as 16:9 with no note
            Settings a = defaults;
            a.enhancements.aspect_ratio = "21:9";
            const AspectRatio while_original = enhancement_aspect_ratio(a);
            a.enhancements.original = false;
            std::string loaded;
            for (const char* name : {"16:9", "21:9"}) {
                Settings one = a;
                one.enhancements.aspect_ratio = name;
                Settings back;
                std::vector<SettingsNote> n2;
                settings_from_json(settings_to_json(one), kAll, back, n2);
                loaded += std::format("{}{}:{} ", n2.empty() && back == one ? "" : "!", back.enhancements.aspect_ratio, static_cast<u32>(enhancement_aspect_ratio(back)));
            }
            std::string refused;
            for (const char* text : {R"({"enhancements":{"original":false,"aspect_ratio":"4:3"}})", R"({"enhancements":{"original":false,"aspect_ratio":"21x9"}})", R"({"enhancements":{"original":false,"aspect_ratio":""}})",
                                     R"({"enhancements":{"original":false,"aspect_ratio":21}})"}) {
                Settings odd;
                std::vector<SettingsNote> odd_notes;
                settings_from_json(text, kAll, odd, odd_notes);
                refused += std::format("{}{} ", has_note(odd_notes, "enhancements.aspect_ratio") ? "" : "!", odd.enhancements.aspect_ratio);
            }
            Settings old_file;
            std::vector<SettingsNote> old_notes;
            settings_from_json(R"({"enhancements":{"original":false,"frame_rate":60}})", kAll, old_file, old_notes);
            AspectRatio parsed = AspectRatio::Ratio16x9;
            check(std::format("settings: the aspect ratio is 16:9 while the Original switch is on and the setting (16:9 or 21:9) once it is off; each round-trips ({}); \"4:3\", \"21x9\", an empty text and a number are 16:9 "
                              "with a note naming the field ({}); a file without the member is 16:9 with no note; the names parse and print the same",
                              loaded, refused),
                  defaults.enhancements.aspect_ratio == "16:9" && enhancement_aspect_ratio(defaults) == AspectRatio::Ratio16x9 && while_original == AspectRatio::Ratio16x9 && enhancement_aspect_ratio(a) == AspectRatio::Ratio21x9 &&
                      loaded == "16:9:0 21:9:1 " && refused == "16:9 16:9 16:9 16:9 " && old_file.enhancements.aspect_ratio == "16:9" && old_notes.empty() && aspect_ratio_parse("21:9", parsed) && parsed == AspectRatio::Ratio21x9 &&
                      aspect_ratio_name(parsed) == "21:9" && !aspect_ratio_parse("21:10", parsed));
        }
        {  // the width of a 21:9 picture (exactly 64:27) of each height the game draws at, rounded to the nearest even number
            std::string widths;
            for (const u32 height : {576u, 648u, 720u, 864u, 900u, 1080u, 2160u}) widths += std::format("{}:{} ", height, aspect_ratio_wide_width(height));
            check(std::format("aspect ratio: 21:9 widths by height are {}(the nearest even number to height * 64 / 27)", widths), widths == "576:1366 648:1536 720:1706 864:2048 900:2134 1080:2560 2160:5120 ");
        }
        {  // the anti-aliasing: the game's own FXAA while the Original switch is on, the setting once it is off; every mode round-trips; any other text and a number are fxaa with a note; a
           // file from before the setting has it as fxaa with no note
            Settings a = defaults;
            a.enhancements.anti_aliasing = "smaa_ultra";
            const AntiAliasing while_original = enhancement_anti_aliasing(a);
            a.enhancements.original = false;
            std::string loaded;
            for (const AntiAliasing mode : kAntiAliasingModes) {
                Settings one = a;
                one.enhancements.anti_aliasing = std::string(anti_aliasing_name(mode));
                Settings back;
                std::vector<SettingsNote> n2;
                settings_from_json(settings_to_json(one), kAll, back, n2);
                loaded += std::format("{}{}:{} ", n2.empty() && back == one && enhancement_anti_aliasing(back) == mode ? "" : "!", back.enhancements.anti_aliasing, static_cast<u32>(enhancement_anti_aliasing(back)));
            }
            std::string refused;
            for (const char* text : {R"({"enhancements":{"original":false,"anti_aliasing":"msaa"}})", R"({"enhancements":{"original":false,"anti_aliasing":"SMAA_HIGH"}})", R"({"enhancements":{"original":false,"anti_aliasing":""}})",
                                     R"({"enhancements":{"original":false,"anti_aliasing":4}})"}) {
                Settings odd;
                std::vector<SettingsNote> odd_notes;
                settings_from_json(text, kAll, odd, odd_notes);
                refused += std::format("{}{} ", has_note(odd_notes, "enhancements.anti_aliasing") ? "" : "!", odd.enhancements.anti_aliasing);
            }
            Settings old_file;
            std::vector<SettingsNote> old_notes;
            settings_from_json(R"({"enhancements":{"original":false,"frame_rate":60}})", kAll, old_file, old_notes);
            check(std::format("settings: the anti-aliasing is the game's own FXAA while the Original switch is on and the setting once it is off; every mode round-trips ({}); \"msaa\", \"SMAA_HIGH\", an empty "
                              "text and a number are fxaa with a note naming the field ({}); a file without the member is fxaa with no note",
                              loaded, refused),
                  defaults.enhancements.anti_aliasing == "fxaa" && enhancement_anti_aliasing(defaults) == AntiAliasing::GameFxaa && while_original == AntiAliasing::GameFxaa &&
                      enhancement_anti_aliasing(a) == AntiAliasing::SmaaUltra && loaded == "off:1 fxaa:0 smaa_low:2 smaa_medium:3 smaa_high:4 smaa_ultra:5 " && refused == "fxaa fxaa fxaa fxaa " &&
                      old_file.enhancements.anti_aliasing == "fxaa" && old_notes.empty());
        }
        f.enhancements.resolution_scale = 4;
        f.enhancements.anisotropic_filtering = 8;
        f.enhancements.aspect_ratio = "21:9";
        f.enhancements.anti_aliasing = "smaa_high";
        Settings restored = f;
        settings_restore_defaults(restored, "enhancements", kAll);
        check("settings: restoring the enhancements puts the Original switch on, the frame rate back to 30, the resolution scale back to 1, the anisotropic filtering back to the game's own, the aspect ratio back to 16:9 and "
              "the anti-aliasing back to the game's own FXAA",
              restored.enhancements.original && restored.enhancements.frame_rate == 30 && restored.enhancements.resolution_scale == 1 && restored.enhancements.anisotropic_filtering == 0 && restored.enhancements.aspect_ratio == "16:9" &&
                  restored.enhancements.anti_aliasing == "fxaa");
    }

    // where it reaches the game
    {
        Settings s = defaults;
        s.game.game_dir = "games/ttyd";
        s.platform = {false, "ja"};
        s.advanced.vk_validation = true;
        s.enhancements.enabled["faster_loading"] = true;
        s.enhancements.frame_rate = 120;
        s.enhancements.resolution_scale = 3;
        s.enhancements.anisotropic_filtering = 8;
        s.enhancements.aspect_ratio = "21:9";
        s.enhancements.anti_aliasing = "smaa_medium";
        s.advanced.robust_images = false;
        InstallPaths paths{"unset", "unset", "data/local", "knowledge"};
        RunOptions options;
        settings_apply(s, paths, options);
        check("settings: they reach the run: the game and keys folders, the language and handheld mode the platform config is made from, and the diagnostics",
              paths.game == fs::path("games/ttyd") && paths.keys == fs::path("games/ttyd") / "Keys" && paths.local == "data/local" && options.language == "ja" && options.handheld && options.vk_validation && !options.robust_images);
        s.game.keys_dir = "keys";
        s.platform.docked = true;
        settings_apply(s, paths, options);
        check("settings: a keys folder of its own is used, and docked is the platform's default", paths.keys == fs::path("keys") && !options.handheld);
        const u32 original_rate = options.frame_rate, original_scale = options.resolution_scale, original_aniso = options.anisotropic_filtering;
        const AspectRatio original_ratio = options.aspect_ratio;
        const AntiAliasing original_aa = options.anti_aliasing;
        const bool original_loading = options.faster_loading;
        s.enhancements.original = false;
        settings_apply(s, paths, options);
        check("settings: faster loading reaches the run only with the Original switch off", !original_loading && options.faster_loading);
        check("settings: the frame rate, the resolution scale, the anisotropic-filtering level, the aspect ratio and the anti-aliasing reach the run only with the Original switch off",
              original_rate == 30 && options.frame_rate == 120 && original_scale == 1 && options.resolution_scale == 3 && original_aniso == 0 && options.anisotropic_filtering == 8 && original_ratio == AspectRatio::Ratio16x9 &&
                  options.aspect_ratio == AspectRatio::Ratio21x9 && original_aa == AntiAliasing::GameFxaa && options.anti_aliasing == AntiAliasing::SmaaMedium);
    }

    // a remapped control reaches the input core
    {
        Settings s = defaults;
        s.input.keyboard = {{"key:P", "A"}, {"key:Space", "stick_l.up"}};
        const std::vector<InputBinding> bindings = settings_input_bindings(s.input.keyboard);
        const HostInput held = host_input_from_sources({"key:P", "key:Space"}, {}, bindings);
        const HostInput old_key = host_input_from_sources({"key:F"}, {}, bindings);
        check("settings: a remapped key drives its button and stick, and the key it replaced no longer does", (held.buttons & npad_button::A) != 0 && held.stick_l[1] == kStickMax && old_key.buttons == 0);
        check("settings: the names the controls accept: keys, pad buttons, axes with a direction, buttons and stick directions",
              input_source_valid("key:Left Shift") && input_source_valid("pad:south") && input_source_valid("axis:lefttrigger+") && !input_source_valid("axis:leftx") && !input_source_valid("pad:") && !input_source_valid("key:") &&
                  input_target_valid("StickL") && input_target_valid("stick_r.down") && !input_target_valid("stick_l.sideways") && !input_target_valid("stick_x.up") && !input_target_valid("a"));
    }

    // files: the atomic save
    {
        std::error_code ec;
        const fs::path root = fs::temp_directory_path() / "ttyd-settings-selftest";
        fs::remove_all(root, ec);
        const fs::path file = root / "user" / "settings.json";
        const fs::path temporary = fs::path(file) += ".tmp";
        Settings s = defaults;
        s.audio.volume = 0.5f;
        s.display.fullscreen = true;
        Settings loaded;
        notes.clear();
        check("settings: a missing file is the defaults, with no note", settings_load(file, kAll, loaded, notes) && loaded == defaults && notes.empty());
        check("settings: a save makes the folder, writes the file and leaves no temporary file", settings_save(file, s) && fs::is_regular_file(file) && !fs::exists(temporary));
        notes.clear();
        check("settings: the saved file loads back as it was", settings_load(file, kAll, loaded, notes) && loaded == s && notes.empty());
        // a stop in the middle of a save leaves a half-written temporary file: the settings are still the old ones, and the next save replaces the leftover
        put_text(temporary, "{\"audio\":{\"volume\":0.1");
        notes.clear();
        check("settings: a stale half-written temporary file does not touch the settings", settings_load(file, kAll, loaded, notes) && loaded == s && notes.empty());
        s.audio.volume = 0.75f;
        check("settings: the next save replaces the leftover and the new settings load", settings_save(file, s) && !fs::exists(temporary) && settings_load(file, kAll, loaded, notes) && loaded == s);
        // a file that is not JSON: the defaults and a note, and the file stays as it was until something is saved
        put_text(file, "garbage");
        notes.clear();
        const bool parsed = settings_load(file, kAll, loaded, notes);
        check("settings: a damaged file is the defaults with a note and is left alone until a save", !parsed && loaded == defaults && !notes.empty() && fs::file_size(file, ec) == 7);
        // a save that cannot be made reports it and leaves the old file: the destination's folder is a file
        put_text(root / "blocked", "x");
        check("settings: a save that cannot be made says so and changes nothing", !settings_save(root / "blocked" / "settings.json", s) && fs::file_size(root / "blocked", ec) == 1);
        fs::remove_all(root, ec);
    }
}

}  // namespace ttyd
