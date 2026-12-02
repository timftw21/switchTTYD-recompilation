#include "ui/settings_ui.h"

#include <imgui.h>

#include <algorithm>
#include <cstring>
#include <format>
#include <utility>

namespace ttyd {

namespace {

struct LanguageName {
    const char* code;
    const char* name;
};
// ASCII names only: the overlay's built-in font has no CJK glyphs.
constexpr LanguageName kLanguageNames[] = {{"en-US", "English (United States)"}, {"en-GB", "English (United Kingdom)"}, {"ja", "Japanese"}, {"fr", "French"}, {"de", "German"},
                                           {"es-419", "Spanish (Latin America)"}, {"es", "Spanish (Spain)"}, {"it", "Italian"}, {"nl", "Dutch"}, {"fr-CA", "French (Canada)"},
                                           {"pt", "Portuguese (Portugal)"}, {"ru", "Russian"}, {"ko", "Korean"}, {"zh-Hant", "Chinese (Traditional)"}, {"zh-Hans", "Chinese (Simplified)"},
                                           {"pt-BR", "Portuguese (Brazil)"}};

std::string language_label(const std::string& code) {
    for (const LanguageName& l : kLanguageNames)
        if (code == l.code) return std::format("{} [{}]", l.name, code);
    return code;
}

constexpr const char* kTargets[] = {"A", "B", "X", "Y", "L", "R", "ZL", "ZR", "Plus", "Minus", "Up", "Down", "Left", "Right", "StickL", "StickR",
                                    "stick_l.up", "stick_l.down", "stick_l.left", "stick_l.right", "stick_r.up", "stick_r.down", "stick_r.left", "stick_r.right"};
constexpr const char* kScalings[] = {"fit", "integer", "stretch"};
constexpr const char* kFilters[] = {"linear", "nearest"};

// A text field over a std::string (the model's fields are std::string; ImGui's stdlib helper is not part of the pinned files).
bool edit_text(const char* id, std::string& value, size_t limit = 1024) {
    char buffer[1025];
    std::strncpy(buffer, value.c_str(), sizeof buffer - 1);
    buffer[sizeof buffer - 1] = 0;
    if (!ImGui::InputText(id, buffer, std::min(limit + 1, sizeof buffer))) return false;
    value = buffer;
    return true;
}

bool combo_of(const char* id, std::string& value, const char* const* items, size_t count) {
    bool changed = false;
    if (ImGui::BeginCombo(id, value.c_str())) {
        for (size_t i = 0; i < count; ++i)
            if (ImGui::Selectable(items[i], value == items[i])) {
                value = items[i];
                changed = true;
            }
        ImGui::EndCombo();
    }
    return changed;
}

}  // namespace

SettingsUi::SettingsUi(const Settings& initial, u32 supported_languages, std::vector<std::string> audio_devices, std::vector<SettingsNote> load_notes)
    : working_(initial), started_frame_rate_(enhancement_frame_rate(initial)), supported_languages_(supported_languages), languages_(settings_languages(supported_languages)), devices_(std::move(audio_devices)), notes_(std::move(load_notes)) {
    pending_width_ = static_cast<int>(working_.display.window_width);
    pending_height_ = static_cast<int>(working_.display.window_height);
}

void SettingsUi::deliver_capture(const std::string& source) {
    std::lock_guard lock(lock_);
    capture_result_ = source;
    capture_has_result_ = true;
}

void SettingsUi::script_edit(const std::function<void(Settings&)>& edit) {
    std::lock_guard lock(lock_);
    edit(working_);
    changed_ = true;
}

bool SettingsUi::script_capture(const std::string& target, bool gamepad) {
    std::lock_guard lock(lock_);
    const std::vector<BindingEntry>& list = gamepad ? working_.input.gamepad : working_.input.keyboard;
    for (size_t i = 0; i < list.size(); ++i) {
        if (list[i].target != target) continue;
        capture_gamepad_ = gamepad;
        capture_row_ = static_cast<int>(i);
        capture_has_result_ = false;
        capture_active_ = true;
        return true;
    }
    return false;
}

bool SettingsUi::take_changes(Settings& out) {
    std::lock_guard lock(lock_);
    out = working_;
    return std::exchange(changed_, false);
}

Settings SettingsUi::current() const {
    std::lock_guard lock(lock_);
    return working_;
}

void SettingsUi::set_toasts(std::vector<std::string> lines) {
    std::lock_guard lock(lock_);
    toasts_ = std::move(lines);
}

void SettingsUi::set_diagnostics(std::vector<std::string> lines) {
    std::lock_guard lock(lock_);
    diagnostics_ = std::move(lines);
}

void SettingsUi::restore_button(const char* section) {
    if (ImGui::Button("Restore defaults for this page")) {
        settings_restore_defaults(working_, section, supported_languages_);
        pending_width_ = static_cast<int>(working_.display.window_width);
        pending_height_ = static_cast<int>(working_.display.window_height);
        mark_changed();
    }
}

void SettingsUi::page_game() {
    ImGui::TextWrapped("Where the game's NSP files and the console keys are. Read when ttyd starts: a change takes effect at the next start.");
    ImGui::Text("Game files folder");
    if (edit_text("##game_dir", working_.game.game_dir)) mark_changed();
    ImGui::Text("Keys folder (empty: the Keys folder inside the game files folder)");
    if (edit_text("##keys_dir", working_.game.keys_dir)) mark_changed();
    ImGui::Spacing();
    restore_button("game");
}

void SettingsUi::page_display() {
    DisplaySettings& d = working_.display;
    if (ImGui::Checkbox("Fullscreen (borderless, at the desktop's size)", &d.fullscreen)) mark_changed();
    if (ImGui::Checkbox("Vertical sync", &d.vsync)) mark_changed();
    ImGui::Text("Window size (when not fullscreen)");
    ImGui::SetNextItemWidth(120);
    ImGui::InputInt("##width", &pending_width_, 0);
    ImGui::SameLine();
    ImGui::TextUnformatted("x");
    ImGui::SameLine();
    ImGui::SetNextItemWidth(120);
    ImGui::InputInt("##height", &pending_height_, 0);
    ImGui::SameLine();
    if (ImGui::Button("Apply size")) {
        d.window_width = static_cast<u32>(std::clamp(pending_width_, 320, 16384));
        d.window_height = static_cast<u32>(std::clamp(pending_height_, 320, 16384));
        pending_width_ = static_cast<int>(d.window_width);
        pending_height_ = static_cast<int>(d.window_height);
        mark_changed();
    }
    ImGui::Text("Scaling of the picture in the window");
    if (combo_of("##scaling", d.scaling, kScalings, std::size(kScalings))) mark_changed();
    ImGui::Text("Filter");
    if (combo_of("##filter", d.filter, kFilters, std::size(kFilters))) mark_changed();
    ImGui::TextWrapped("fit keeps the picture's shape and fills as much as it can; integer uses whole multiples of the game's size; stretch fills the window.");
    ImGui::Spacing();
    restore_button("display");
}

void SettingsUi::page_console() {
    ImGui::TextWrapped("What the game believes it runs on. It reads these when it starts: a change takes effect at the next start.");
    if (ImGui::Checkbox("Docked (off: handheld)", &working_.platform.docked)) mark_changed();
    ImGui::Text("Language");
    if (ImGui::BeginCombo("##language", language_label(working_.platform.language).c_str())) {
        for (const std::string& code : languages_)
            if (ImGui::Selectable(language_label(code).c_str(), working_.platform.language == code)) {
                working_.platform.language = code;
                mark_changed();
            }
        ImGui::EndCombo();
    }
    ImGui::Spacing();
    restore_button("platform");
}

void SettingsUi::page_audio() {
    AudioSettings& a = working_.audio;
    float percent = a.volume * 100.0f;
    if (ImGui::SliderFloat("Volume", &percent, 0.0f, 100.0f, "%.0f%%")) {
        a.volume = static_cast<float>(static_cast<int>(percent + 0.5f)) / 100.0f;
        mark_changed();
    }
    if (ImGui::Checkbox("Mute", &a.mute)) mark_changed();
    ImGui::Text("Output device (read when ttyd starts)");
    if (ImGui::BeginCombo("##device", a.device.empty() ? "Default device" : a.device.c_str())) {
        if (ImGui::Selectable("Default device", a.device.empty())) {
            a.device.clear();
            mark_changed();
        }
        for (const std::string& name : devices_)
            if (ImGui::Selectable(name.c_str(), a.device == name)) {
                a.device = name;
                mark_changed();
            }
        ImGui::EndCombo();
    }
    ImGui::Spacing();
    restore_button("audio");
}

void SettingsUi::bindings_table(const char* title, std::vector<BindingEntry>& list, bool gamepad) {
    ImGui::SeparatorText(title);
    int remove = -1;
    for (int i = 0; i < static_cast<int>(list.size()); ++i) {
        ImGui::PushID(gamepad ? 1000 + i : i);
        BindingEntry& b = list[static_cast<size_t>(i)];
        const bool this_row = capture_active_.load() && capture_gamepad_ == gamepad && capture_row_ == i;
        ImGui::AlignTextToFramePadding();
        ImGui::Text("%-24s", this_row ? (gamepad ? "press a button or move a stick..." : "press a key...") : b.source.c_str());
        ImGui::SameLine(300);
        ImGui::SetNextItemWidth(130);
        if (ImGui::BeginCombo("##target", b.target.c_str())) {
            for (const char* t : kTargets)
                if (ImGui::Selectable(t, b.target == t)) {
                    b.target = t;
                    mark_changed();
                }
            ImGui::EndCombo();
        }
        ImGui::SameLine();
        if (ImGui::Button(this_row ? "Cancel" : "Rebind")) {
            if (this_row) {
                capture_active_ = false;
            } else {
                capture_gamepad_ = gamepad;
                capture_row_ = i;
                capture_has_result_ = false;
                capture_active_ = true;
            }
        }
        ImGui::SameLine();
        if (ImGui::Button("Delete")) remove = i;
        ImGui::PopID();
    }
    if (remove >= 0 && list.size() > 1) {
        list.erase(list.begin() + remove);
        if (capture_active_.load() && capture_gamepad_ == gamepad) capture_active_ = false;
        mark_changed();
    }
    ImGui::PushID(gamepad ? "add_pad" : "add_key");
    if (ImGui::Button("Add a binding")) {
        list.push_back({gamepad ? "pad:south" : "key:Space", "A"});
        mark_changed();
    }
    ImGui::PopID();
}

void SettingsUi::page_controls() {
    // an answer from the host's event loop to the rebinding in progress
    if (capture_active_.load() && capture_has_result_) {
        std::vector<BindingEntry>& list = capture_gamepad_ ? working_.input.gamepad : working_.input.keyboard;
        const bool fits = capture_gamepad_ ? (capture_result_.starts_with("pad:") || capture_result_.starts_with("axis:")) : capture_result_.starts_with("key:");
        if (fits && input_source_valid(capture_result_) && capture_row_ >= 0 && capture_row_ < static_cast<int>(list.size())) {
            list[static_cast<size_t>(capture_row_)].source = capture_result_;
            mark_changed();
        }
        capture_active_ = false;
        capture_has_result_ = false;
    }
    ImGui::TextWrapped("Rebind picks the next key, gamepad button or stick direction you press (Escape cancels). The game's own button layout is fixed; these say which of yours press it.");
    bindings_table("Keyboard", working_.input.keyboard, false);
    bindings_table("Gamepad", working_.input.gamepad, true);
    ImGui::Spacing();
    restore_button("input");
}

void SettingsUi::page_enhancements() {
    ImGui::TextWrapped("Enhancements are changes to the game's own code. They are off by default and every one of them stays off while Original is on.");
    if (ImGui::Checkbox("Original (the game as it shipped)", &working_.enhancements.original)) mark_changed();
    const std::vector<std::string>& names = enhancement_names();
    ImGui::BeginDisabled(working_.enhancements.original);
    ImGui::SeparatorText("Frame rate");
    ImGui::TextWrapped("The game still runs 30 steps per second; the frames between are interpolated (Match display follows the refresh rate of the window's display). Read when the game starts.");
    for (const u32 rate : enhancement_frame_rates()) {
        const std::string label = rate == 30 ? "30 (the game's own)" : rate == kFrameRateMatchDisplay ? "Match display" : std::to_string(rate);
        if (ImGui::RadioButton(label.c_str(), working_.enhancements.frame_rate == rate)) {
            working_.enhancements.frame_rate = rate;
            mark_changed();
        }
    }
    if (enhancement_frame_rate(working_) != started_frame_rate_) ImGui::TextColored(ImVec4(1.0f, 0.8f, 0.3f, 1.0f), "Close the game and start it again to apply this frame rate.");
    ImGui::SeparatorText("Text speed");
    ImGui::TextWrapped("How fast message text appears. Pauses written into the text (timed waits) keep their length. Applies at once.");
    {
        static constexpr std::pair<const char*, const char*> kSpeeds[] = {{"default", "Default (the game's own)"}, {"fast", "Fast (2x)"}, {"faster", "Faster (4x)"}, {"instant", "Instant"}};
        for (const auto& [value, label] : kSpeeds) {
            if (ImGui::RadioButton(label, working_.enhancements.text_speed == value)) {
                working_.enhancements.text_speed = value;
                mark_changed();
            }
        }
    }
    for (const std::string& name : names) {
        bool on = working_.enhancements.enabled.contains(name) && working_.enhancements.enabled[name];
        if (ImGui::Checkbox(name.c_str(), &on)) {
            working_.enhancements.enabled[name] = on;
            mark_changed();
        }
    }
    ImGui::EndDisabled();
    ImGui::Spacing();
    restore_button("enhancements");
}

void SettingsUi::page_advanced() {
    AdvancedSettings& a = working_.advanced;
    if (ImGui::Checkbox("Show the statistics over the picture", &a.show_overlay)) mark_changed();
    if (ImGui::Checkbox("Vulkan validation layer (read at start; needs the Vulkan SDK's layer installed)", &a.vk_validation)) mark_changed();
    if (ImGui::Checkbox("Robust image access (read at start)", &a.robust_images)) mark_changed();
    ImGui::SeparatorText("Live");
    if (diagnostics_.empty()) ImGui::TextDisabled("(nothing reported yet)");
    for (const std::string& line : diagnostics_) ImGui::TextUnformatted(line.c_str());
    ImGui::SeparatorText("The settings file");
    if (notes_.empty()) ImGui::TextDisabled("Read without a note.");
    for (const SettingsNote& n : notes_) ImGui::TextWrapped("%s: %s", n.field.c_str(), n.message.c_str());
    ImGui::Spacing();
    restore_button("advanced");
}

void SettingsUi::draw() {
    std::lock_guard lock(lock_);
    if (!toasts_.empty()) {  // the debug captures' progress, bottom left, never interactive
        const ImGuiViewport* vp = ImGui::GetMainViewport();
        ImGui::SetNextWindowPos(ImVec2(8, vp->Size.y - 8), ImGuiCond_Always, ImVec2(0.0f, 1.0f));
        ImGui::SetNextWindowBgAlpha(0.6f);
        if (ImGui::Begin("##toasts", nullptr,
                         ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoFocusOnAppearing | ImGuiWindowFlags_NoNav |
                             ImGuiWindowFlags_NoInputs)) {
            for (const std::string& line : toasts_) ImGui::TextUnformatted(line.c_str());
        }
        ImGui::End();
    }
    if (working_.advanced.show_overlay && !diagnostics_.empty()) {  // the statistics in the corner, never interactive
        ImGui::SetNextWindowPos(ImVec2(8, 8));
        ImGui::SetNextWindowBgAlpha(0.45f);
        if (ImGui::Begin("##statistics", nullptr,
                         ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoFocusOnAppearing | ImGuiWindowFlags_NoNav |
                             ImGuiWindowFlags_NoInputs)) {
            for (const std::string& line : diagnostics_) ImGui::TextUnformatted(line.c_str());
        }
        ImGui::End();
    }
    if (!is_open()) return;
    const ImGuiViewport* viewport = ImGui::GetMainViewport();
    ImGui::SetNextWindowPos(ImVec2(viewport->Size.x * 0.5f, viewport->Size.y * 0.5f), ImGuiCond_Appearing, ImVec2(0.5f, 0.5f));
    ImGui::SetNextWindowSize(ImVec2(std::min(760.0f, viewport->Size.x * 0.9f), std::min(560.0f, viewport->Size.y * 0.9f)), ImGuiCond_Appearing);
    bool open = true;
    if (ImGui::Begin("ttyd settings", &open, ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoCollapse)) {
        if (ImGui::IsWindowAppearing()) ImGui::SetWindowFocus();
        if (ImGui::BeginTabBar("pages")) {
            const int wanted = std::exchange(open_page_, -1);  // a page asked for by open_page: selected on this frame only
            auto tab = [&](const char* label, int index, void (SettingsUi::*page)()) {
                if (ImGui::BeginTabItem(label, nullptr, wanted == index ? ImGuiTabItemFlags_SetSelected : ImGuiTabItemFlags_None)) {
                    (this->*page)();
                    ImGui::EndTabItem();
                }
            };
            tab("Game files", 0, &SettingsUi::page_game);
            tab("Display", 1, &SettingsUi::page_display);
            tab("Console", 2, &SettingsUi::page_console);
            tab("Audio", 3, &SettingsUi::page_audio);
            tab("Controls", 4, &SettingsUi::page_controls);
            tab("Enhancements", 5, &SettingsUi::page_enhancements);
            tab("Advanced", 6, &SettingsUi::page_advanced);
            ImGui::EndTabBar();
        }
        ImGui::Separator();
        if (ImGui::Button("Restore all defaults")) ImGui::OpenPopup("Restore all defaults?");
        if (ImGui::BeginPopupModal("Restore all defaults?", nullptr, ImGuiWindowFlags_AlwaysAutoResize)) {
            ImGui::TextUnformatted("Every setting goes back to its default, the controls included.");
            if (ImGui::Button("Restore")) {
                settings_restore_defaults(working_, "all", supported_languages_);
                pending_width_ = static_cast<int>(working_.display.window_width);
                pending_height_ = static_cast<int>(working_.display.window_height);
                mark_changed();
                ImGui::CloseCurrentPopup();
            }
            ImGui::SameLine();
            if (ImGui::Button("Keep my settings")) ImGui::CloseCurrentPopup();
            ImGui::EndPopup();
        }
        ImGui::SameLine();
        if (ImGui::Button("Close (F1)")) open = false;
        ImGui::SameLine();
        ImGui::TextDisabled("Tab or the D-pad moves, Enter or the A button chooses");
    }
    ImGui::End();
    if (!open) set_open(false);
}

}  // namespace ttyd
