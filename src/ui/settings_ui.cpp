#include "ui/settings_ui.h"
#include "system/render_resolution.h"

#include <imgui.h>
#include <imgui_internal.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <initializer_list>
#include <cstdio>
#include <cstring>
#include <format>
#include <iterator>
#include <utility>

namespace ttyd {

namespace {


struct LanguageName {
    const char* code;
    const char* name;
};
// ASCII names only: neither font is sure to have CJK glyphs.
constexpr LanguageName kLanguageNames[] = {{"en-US", "English (United States)"}, {"en-GB", "English (United Kingdom)"}, {"ja", "Japanese"}, {"fr", "French"}, {"de", "German"},
                                           {"es-419", "Spanish (Latin America)"}, {"es", "Spanish (Spain)"}, {"it", "Italian"}, {"nl", "Dutch"}, {"fr-CA", "French (Canada)"},
                                           {"pt", "Portuguese (Portugal)"}, {"ru", "Russian"}, {"ko", "Korean"}, {"zh-Hant", "Chinese (Traditional)"}, {"zh-Hans", "Chinese (Simplified)"},
                                           {"pt-BR", "Portuguese (Brazil)"}};

std::string language_label(const std::string& code) {
    for (const LanguageName& l : kLanguageNames)
        if (code == l.code) return l.name;
    return code;
}

constexpr const char* kTargets[] = {"A", "B", "X", "Y", "L", "R", "ZL", "ZR", "Plus", "Minus", "Up", "Down", "Left", "Right", "StickL", "StickR",
                                    "stick_l.up", "stick_l.down", "stick_l.left", "stick_l.right", "stick_r.up", "stick_r.down", "stick_r.left", "stick_r.right"};
const std::string kTargetLabels[] = {"A", "B", "X", "Y", "L", "R", "ZL", "ZR", "+ (Plus)", "- (Minus)", "D-pad Up", "D-pad Down", "D-pad Left", "D-pad Right", "L Stick (press)",
                                     "R Stick (press)", "L Stick Up", "L Stick Down", "L Stick Left", "L Stick Right", "R Stick Up", "R Stick Down", "R Stick Left", "R Stick Right"};
static_assert(std::size(kTargets) == std::size(kTargetLabels));

int target_index(const std::string& target) {
    for (size_t i = 0; i < std::size(kTargets); ++i)
        if (target == kTargets[i]) return static_cast<int>(i);
    return -1;
}

// "key:Left Shift" -> "Left Shift", "pad:dpad_up" -> "Pad D-pad up", "axis:leftx-" -> "Left stick left"
std::string source_label(const std::string& source) {
    if (source.starts_with("key:")) return source.substr(4);
    if (source.starts_with("axis:")) {
        static constexpr std::pair<const char*, const char*> kAxes[] = {{"leftx-", "Left stick left"},   {"leftx+", "Left stick right"},  {"lefty-", "Left stick up"},
                                                                        {"lefty+", "Left stick down"},   {"rightx-", "Right stick left"}, {"rightx+", "Right stick right"},
                                                                        {"righty-", "Right stick up"},   {"righty+", "Right stick down"}, {"lefttrigger+", "Left trigger"},
                                                                        {"righttrigger+", "Right trigger"}};
        for (const auto& [name, label] : kAxes)
            if (source.substr(5) == name) return label;
        return "Axis " + source.substr(5);
    }
    if (source.starts_with("pad:")) {
        std::string name = source.substr(4);
        if (name.starts_with("dpad_")) name = "D-pad " + name.substr(5);
        std::replace(name.begin(), name.end(), '_', ' ');
        return "Pad " + name;
    }
    return source;
}

const std::string kOffOn[] = {"Off", "On"};
const std::string kConsoleModes[] = {"Handheld", "Docked"};
// The Resolution choices for a play mode: the multiples, each with the picture height it gives (the native height is 1080 docked, 720 handheld), and the fixed heights that are not
// one of them (docked, 1080p is 1x; handheld, 1440p is 2x).
struct ResolutionChoices {
    std::vector<u32> settings;
    std::vector<RenderScale> scales;
    std::vector<std::string> labels;

    explicit ResolutionChoices(bool docked) {
        const u32 native = docked ? 1080 : 720;
        for (const auto& preset : kRenderResolutions) {
            const RenderScale scale = preset.scale(docked);
            if (preset.fixed_height() &&
                std::any_of(std::begin(kRenderResolutions), std::end(kRenderResolutions), [&](const RenderResolution& p) { return !p.fixed_height() && p.scale(docked) == scale; }))
                continue;
            settings.push_back(preset.setting);
            scales.push_back(scale);
            if (preset.fixed_height()) labels.emplace_back(preset.label);
            else labels.push_back(std::format("{}x ({}p{})", preset.setting, preset.setting * native, preset.setting == 1 ? " native" : ""));
        }
    }
    // The choice a saved setting shows as: the one that renders at its scale (a saved fixed height equal to a multiple shows as the multiple); 1x for an unknown setting.
    int index_of(u32 setting, bool docked) const {
        const RenderScale scale = render_resolution(setting).scale(docked);
        for (size_t i = 0; i < scales.size(); ++i)
            if (scales[i] == scale) return static_cast<int>(i);
        return 0;
    }
};
const ResolutionChoices& resolution_choices(bool docked) {
    static const ResolutionChoices docked_choices(true), handheld_choices(false);
    return docked ? docked_choices : handheld_choices;
}
constexpr const char* kScalings[] = {"fit", "integer", "stretch"};
const std::string kScalingLabels[] = {"Fit", "Integer", "Stretch"};
constexpr const char* kFilters[] = {"linear", "nearest"};
const std::string kFilterLabels[] = {"Linear", "Nearest"};
constexpr const char* kAspectRatios[] = {"16:9", "21:9"};  // by aspect_ratio_name (system/aspect_ratio.h)
const std::string kAspectRatioLabels[] = {"16:9 (the game's own)", "21:9 (ultrawide)"};
constexpr const char* kTextSpeeds[] = {"default", "fast", "faster", "instant"};
const std::string kTextSpeedLabels[] = {"Default (the game's own)", "Fast (2x)", "Faster (4x)", "Instant"};
const std::string kAnisotropicLabels[] = {"The game's own", "2x", "4x", "8x", "16x"};  // by enhancement_anisotropic_filtering_levels(): 0, 2, 4, 8, 16 (the device's limit, which clamps at run time, is not known here)
const std::string kAntiAliasingLabels[] = {"Off", "FXAA (the game's own)", "SMAA Low", "SMAA Medium", "SMAA High", "SMAA Ultra"};  // by kAntiAliasingModes (graphics/anti_aliasing.h)
constexpr std::pair<u32, u32> kWindowSizes[] = {{1280, 720}, {1600, 900}, {1920, 1080}, {2560, 1440}, {3840, 2160}};

template <size_t N>
int index_of(const char* const (&values)[N], const std::string& value) {
    for (size_t i = 0; i < N; ++i)
        if (value == values[i]) return static_cast<int>(i);
    return 0;
}

// The pages: their tab, their title over the list, the colour of the tab (the game's pause-menu tabs: Mario's red, Party's pink, Gear's yellow, Badges' green, Journal's blue, and the
// settings gear's purple, with an orange for the seventh) and what the help box says when nothing is picked.
struct PageInfo {
    const char* tab;
    const char* title;
    ImU32 colour;
    const char* about;
};

// ---- the design: a 1280x720 layout, scaled to the window ---------------------------------------------------------------------------------------------------------------------
constexpr float kDesignW = 1280, kDesignH = 720;
constexpr float kPanelX0 = 70, kPanelY0 = 74, kPanelX1 = 1210, kPanelY1 = 636, kBarH = 46;
constexpr float kInnerX0 = 108, kInnerY0 = 116, kInnerX1 = 1172, kInnerY1 = 568;
constexpr float kRowsX0 = 116, kRowsY0 = 150, kRowsX1 = 1164, kRowsY1 = 566;
constexpr float kRestartW = 232, kRestartH = 46;
constexpr float kHelpX0 = 300, kHelpY0 = 578, kHelpX1 = 980, kHelpY1 = 710;
constexpr float kTabsX0 = 90, kTabsX1 = 1190, kTabY0 = 8, kTabGap = 12, kGearTabW = 68;
constexpr float kRowH = 52, kRowGap = 12, kPillW = 360, kBoxGap = 28, kBoxW = 440, kBoxH = 44;
constexpr float kTextTab = 27, kTextTitle = 34, kTextPill = 27, kTextValue = 24, kTextHelp = 23, kTextHint = 20;
constexpr ImU32 kInk = IM_COL32(58, 58, 64, 255);        // text on the grey boxes and the help box
constexpr ImU32 kWhite = IM_COL32(255, 255, 255, 255);
constexpr ImU32 kWarn = IM_COL32(196, 86, 0, 255);

// A palette's buttons in grey with a trace of their colour: a choice that is not selected (row_switch). Picked, it still brightens.
theme::Palette muted(theme::Palette p) {
    auto grey = [](ImU32& colour) {
        ImVec4 c = ImGui::ColorConvertU32ToFloat4(colour);
        const float y = 0.299f * c.x + 0.587f * c.y + 0.114f * c.z;
        c.x = y + (c.x - y) * 0.2f;
        c.y = y + (c.y - y) * 0.2f;
        c.z = y + (c.z - y) * 0.2f;
        colour = ImGui::ColorConvertFloat4ToU32(c);
    };
    for (ImU32* c : {&p.pill, &p.pill_top, &p.pill_diamond, &p.pill_edge, &p.pill_outline, &p.pick, &p.pick_top, &p.pick_diamond, &p.pick_edge, &p.pick_outline}) grey(*c);
    return p;
}

bool pressed_left() {
    return ImGui::IsKeyPressed(ImGuiKey_LeftArrow) || ImGui::IsKeyPressed(ImGuiKey_GamepadDpadLeft) || ImGui::IsKeyPressed(ImGuiKey_GamepadLStickLeft);
}
bool pressed_right() {
    return ImGui::IsKeyPressed(ImGuiKey_RightArrow) || ImGui::IsKeyPressed(ImGuiKey_GamepadDpadRight) || ImGui::IsKeyPressed(ImGuiKey_GamepadLStickRight);
}

// The largest size up to `size` (and no smaller than 70% of it) at which `text` fits in `width`; past that the text is cut, from the left when `keep_end` (a folder's path).
std::string fit_text(ImFont* font, float& size, std::string_view text, float width, bool keep_end) {
    const float w = theme::text_size(font, size, text).x;
    if (w <= width) return std::string(text);
    size = std::max(size * 0.7f, size * width / w);
    if (theme::text_size(font, size, text).x <= width) return std::string(text);
    std::string cut(text);
    while (cut.size() > 1 && theme::text_size(font, size, "..." + cut).x > width) cut = keep_end ? cut.substr(1) : cut.substr(0, cut.size() - 1);
    return keep_end ? "..." + cut : cut + "...";
}

constexpr PageInfo kPages[SettingsUi::kPageCount] = {
    {"Game files", "Game Files", IM_COL32(232, 96, 76, 255), "Choose the folders for the game's NSP files and console keys, or import a Switch save."},
    {"Display", "Display", IM_COL32(238, 147, 190, 255), "The window and how the game's picture fills it."},
    {"Console", "Console", IM_COL32(242, 196, 82, 255), "What the game believes it runs on. It reads these when it starts: a change takes effect at the next start."},
    {"Audio", "Audio", IM_COL32(107, 203, 119, 255), "The game's sound."},
    {"Controls", "Controls", IM_COL32(85, 146, 232, 255),
     "Which of your keys and buttons press the game's buttons. Keyboard and Gamepad at the top choose the list. Choose a binding's key to rebind it: the next key, button or stick "
     "direction you press takes its place (Escape cancels)."},
    {"Enhancements", "Enhancements", IM_COL32(243, 154, 61, 255),
     "Changes to the game's own code. They are off by default, and every one of them stays off while Original is on."},
    {"Mods", "Mods", IM_COL32(53, 168, 164, 255), "Manage extracted Switch mods. Changes take effect after a restart."},
    {"", "Advanced", IM_COL32(165, 139, 211, 255), "Diagnostics, the settings file's notes, and restoring every default."},
};

}  // namespace

std::string frame_rate_label(u32 rate) {
    if (rate == kFrameRateMatchDisplay) return "Match display";
    return std::format("{} FPS{}", rate, rate == 30 ? " (the game's own)" : "");
}

std::vector<std::string> resolution_choice_labels(bool docked) { return resolution_choices(docked).labels; }

int resolution_choice(u32 setting, bool docked) { return resolution_choices(docked).index_of(setting, docked); }

SettingsUi::SettingsUi(const Settings& initial, u32 supported_languages, std::vector<std::string> audio_devices, std::vector<SettingsNote> load_notes)
    : working_(initial), started_(initial), supported_languages_(supported_languages), languages_(settings_languages(supported_languages)), devices_(std::move(audio_devices)), notes_(std::move(load_notes)) {
    for (const std::string& code : languages_) language_labels_.push_back(language_label(code));
    const auto pending = std::ranges::find_if(initial.mods, [](const auto& mod) { return mod.enabled && mod.needs_build; });
    if (pending != initial.mods.end()) focus_mod_ = static_cast<int>(pending - initial.mods.begin());
    device_labels_.push_back("Default device");
    device_labels_.insert(device_labels_.end(), devices_.begin(), devices_.end());
    for (const u32 rate : enhancement_frame_rates())
        frame_rate_labels_.push_back(frame_rate_label(rate));
}

void SettingsUi::setup_fonts() {
    ImGuiIO& io = ImGui::GetIO();
    io.Fonts->AddFontDefault();  // the first font is the default: the statistics and the toasts keep ImGui's own
    if (font_data_.empty()) return;
    void* data = IM_ALLOC(font_data_.size());  // the atlas owns and frees it
    std::memcpy(data, font_data_.data(), font_data_.size());
    ImFontConfig config;
    config.FontDataOwnedByAtlas = true;
    std::snprintf(config.Name, sizeof config.Name, "YoshiFont_EN (the game's)");
    font_ = io.Fonts->AddFontFromMemoryTTF(data, static_cast<int>(font_data_.size()), 24.0f, &config);
    font_data_.clear();
    font_data_.shrink_to_fit();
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
        controls_gamepad_ = gamepad;  // the Controls page shows the list with the binding that waits
        capture_gamepad_ = gamepad;
        capture_row_ = static_cast<int>(i);
        capture_has_result_ = false;
        capture_active_ = true;
        return true;
    }
    return false;
}

void SettingsUi::set_install_root(const fs::path& root) {
    std::lock_guard lock(lock_);
    install_root_ = root.lexically_normal();
}

void SettingsUi::set_save_destination(const fs::path& path, u64 capacity) {
    save_destination_ = save_tree_paths(path);
    save_capacity_ = capacity;
}

std::optional<SwitchSave> SettingsUi::take_save_import() {
    std::lock_guard lock(lock_);
    return std::exchange(save_import_, std::nullopt);
}

void SettingsUi::save_import_failed(std::string message) {
    std::lock_guard lock(lock_);
    save_error_ = std::move(message);
}

bool SettingsUi::choose_folder(Folder kind, std::string start) {
    if (folder_row_ != Folder::None) return false;
    folder_row_ = kind;
    folder_start_ = std::move(start);
    folder_asked_ = true;
    return true;
}

bool SettingsUi::take_folder_request(std::string& start) {
    std::lock_guard lock(lock_);
    if (!std::exchange(folder_asked_, false)) return false;
    start = folder_start_;
    return true;
}

void SettingsUi::deliver_folder(const std::string& folder) {
    std::unique_lock lock(lock_);
    if (folder_row_ == Folder::Save && !folder.empty()) {
        lock.unlock();
        std::optional<SwitchSave> save;
        std::string error;
        try {
            save.emplace(utf8_path(folder), save_destination_, save_capacity_);
        } catch (const std::exception& e) {
            error = e.what();
        }
        lock.lock();
        picked_save_ = std::move(save);
        save_error_ = std::move(error);
    } else if (folder_row_ == Folder::Mod && !folder.empty()) {
        lock.unlock();  // no file I/O while the display thread needs this lock
        ModEntry mod{.folder = folder, .description = {}};
        try {
            mod.inspect();
        } catch (const std::exception& e) {
            mod.description = e.what();
        }
        lock.lock();
        picked_mod_ = std::move(mod);
    }
    folder_answer_ = folder;
    folder_answered_ = true;
}

bool SettingsUi::script_choose_folder(bool keys) {
    std::lock_guard lock(lock_);
    return choose_folder(keys ? Folder::Keys : Folder::Game, folder_path(keys));
}

bool SettingsUi::take_changes(Settings& out) {
    std::lock_guard lock(lock_);
    out = working_;
    return std::exchange(changed_, false);
}

void SettingsUi::ask_restart() {
    std::lock_guard lock(lock_);
    ask_restart_ = true;
    open_page_ = kPageCount - 1;
    set_open(true);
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

// ---- rows ---------------------------------------------------------------------------------------------------------------------------------------------------------------------

void SettingsUi::push_font(float pixels) {
    const ImGuiStyle& style = ImGui::GetStyle();
    ImGui::PushFont(f_, pixels / std::max(0.01f, style.FontScaleMain * style.FontScaleDpi));
}

SettingsUi::RowRects SettingsUi::row_rects() const {
    const float s = s_, y = ImGui::GetCursorScreenPos().y, group = (kPillW + kBoxGap + kBoxW) * s;
    const float x = row_left_ + std::max(56.0f * s, (row_width_ - group) * 0.5f);
    RowRects r;
    r.pill_a = ImVec2(x, y);
    r.pill_b = ImVec2(x + kPillW * s, y + kRowH * s);
    r.box_a = ImVec2(r.pill_b.x + kBoxGap * s, y + (kRowH - kBoxH) * 0.5f * s);
    r.box_b = ImVec2(r.box_a.x + kBoxW * s, r.box_a.y + kBoxH * s);
    return r;
}

void SettingsUi::end_row(const RowRects& r) {
    ImGui::SetCursorScreenPos(ImVec2(row_left_, r.pill_a.y));
    ImGui::Dummy(ImVec2(1.0f, kRowH * s_));
}

bool SettingsUi::focus_here() {
    if (!std::exchange(focus_first_, false)) return false;
    ImGui::SetKeyboardFocusHere();
    return true;
}

// The picked item is the one with ImGui's navigation focus, whatever moved it there. The mouse moves it too: an item the mouse moves onto (or that the wheel scrolls
// under it) takes the focus at its turn in the next frame, so no frame shows two picked items, and the focus stays on the last item the mouse touched, as the
// game's cursor stays where it was left. A mouse resting still never takes the focus back from the keyboard or the gamepad.
bool SettingsUi::pick(const char* help, ImVec2 cursor_tip, bool small_cursor) {
    const ImGuiID id = ImGui::GetItemID();
    if (hover_focus_ == id) ImGui::SetFocusID(id, ImGui::GetCurrentWindow());
    const ImGuiIO& io = ImGui::GetIO();
    const bool mouse_moved = io.MouseDelta.x != 0 || io.MouseDelta.y != 0 || io.MouseWheel != 0;
    if (mouse_moved && ImGui::IsItemHovered() && !ImGui::IsItemFocused()) hover_focus_next_ = id;
    const bool picked = hover_focus_ ? hover_focus_ == id : ImGui::IsItemFocused();
    if (picked) {
        ImGui::SetNavCursorVisible(true);  // our arrow stays visible after a mouse click, so Enter or A should still choose that item
        help_ = help;
        cursor_ = true;
        cursor_tip_ = cursor_tip;
        cursor_small_ = small_cursor;
    }
    return picked;
}

bool SettingsUi::list_popup(const char* id, ImVec2 at, float width, int& index, std::span<const std::string> options) {
    const float s = s_;
    bool changed = false;
    // as wide as the longest name (an audio device's can be long), and moved left rather than leave the screen
    if (ImGui::IsPopupOpen(id)) {
        for (const std::string& option : options) width = std::max(width, theme::text_size(f_, kTextValue * s, option).x + 2 * 16 * s + 10 * s + 8 * s);
        const ImGuiViewport* vp = ImGui::GetMainViewport();
        width = std::min(width, vp->Size.x - 16 * s);
        at.x = std::max(vp->Pos.x + 8 * s, std::min(at.x, vp->Pos.x + vp->Size.x - 8 * s - width));
    }
    ImGui::SetNextWindowPos(at);
    ImGui::SetNextWindowSizeConstraints(ImVec2(width, 0), ImVec2(width, 330.0f * s));
    // every name starts at the same place; the highlight reaches half the item spacing to the left of it
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(16 * s, 8 * s));
    ImGui::PushStyleVar(ImGuiStyleVar_PopupRounding, 12 * s);
    ImGui::PushStyleVar(ImGuiStyleVar_PopupBorderSize, 2.5f * s);
    ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(20 * s, 3 * s));
    ImGui::PushStyleVar(ImGuiStyleVar_SelectableTextAlign, ImVec2(0.0f, 0.5f));
    ImGui::PushStyleVar(ImGuiStyleVar_ScrollbarSize, 10 * s);
    ImGui::PushStyleVar(ImGuiStyleVar_ScrollbarRounding, 5 * s);
    ImGui::PushStyleColor(ImGuiCol_PopupBg, IM_COL32(246, 246, 248, 255));
    ImGui::PushStyleColor(ImGuiCol_Border, pal_.pill_edge);
    ImGui::PushStyleColor(ImGuiCol_Text, kInk);
    ImGui::PushStyleColor(ImGuiCol_Header, theme::fade(pal_.pill, 0.35f));
    ImGui::PushStyleColor(ImGuiCol_HeaderHovered, theme::fade(pal_.pick, 0.55f));
    ImGui::PushStyleColor(ImGuiCol_HeaderActive, pal_.pick);
    ImGui::PushStyleColor(ImGuiCol_ScrollbarBg, IM_COL32(0, 0, 0, 0));
    ImGui::PushStyleColor(ImGuiCol_ScrollbarGrab, pal_.pill);
    ImGui::PushStyleColor(ImGuiCol_ScrollbarGrabHovered, pal_.pick);
    ImGui::PushStyleColor(ImGuiCol_ScrollbarGrabActive, pal_.pick_edge);
    push_font(kTextValue * s);
    if (ImGui::BeginPopup(id, ImGuiWindowFlags_NoMove)) {
        for (int i = 0; i < static_cast<int>(options.size()); ++i) {
            const bool selected = i == index;
            if (ImGui::Selectable(options[static_cast<size_t>(i)].c_str(), selected, 0, ImVec2(0, 34 * s))) {
                changed = index != i;
                index = i;
            }
            if (selected && ImGui::IsWindowAppearing()) {
                ImGui::SetItemDefaultFocus();
                ImGui::SetScrollHereY(0.5f);
            }
        }
        ImGui::EndPopup();
    }
    ImGui::PopFont();
    ImGui::PopStyleColor(10);
    ImGui::PopStyleVar(7);
    return changed;
}

bool SettingsUi::row_choice(const char* id, const char* label, const char* help, int& index, std::span<const std::string> options) {
    const float s = s_;
    const int count = static_cast<int>(options.size());
    ImGui::PushID(id);
    const RowRects r = row_rects();
    ImGui::SetCursorScreenPos(r.pill_a);
    focus_here();
    const bool pressed = ImGui::InvisibleButton("row", ImVec2(r.box_b.x - r.pill_a.x, r.pill_b.y - r.pill_a.y), ImGuiButtonFlags_EnableNav);
    const bool focused = ImGui::IsItemFocused();
    const bool picked = pick(help, ImVec2(r.pill_a.x - 4 * s, (r.pill_a.y + r.pill_b.y) * 0.5f));
    const bool enabled = !(ImGui::GetItemFlags() & ImGuiItemFlags_Disabled);
    int step = 0;
    if (focused && enabled && interactive_) step = pressed_left() ? -1 : pressed_right() ? 1 : 0;
    const float arrows = 44 * s;
    if (pressed) {
        const float mx = ImGui::GetIO().MousePos.x;
        const bool by_mouse = ImGui::IsMouseReleased(ImGuiMouseButton_Left);
        if (by_mouse && mx >= r.box_a.x && mx < r.box_a.x + arrows) step = -1;
        else if (by_mouse && mx > r.box_b.x - arrows && mx <= r.box_b.x) step = 1;
        else if (count <= 2) step = 1;
        else ImGui::OpenPopup("list");
    }
    bool changed = false;
    if (step != 0 && count > 0) {
        index = ((index + step) % count + count) % count;
        changed = true;
    }
    if (list_popup("list", ImVec2(r.box_a.x, r.box_b.y + 4 * s), r.box_b.x - r.box_a.x, index, options)) changed = true;

    ImDrawList* dl = ImGui::GetWindowDrawList();
    theme::pill(dl, r.pill_a, r.pill_b, pal_, s, picked);
    theme::outlined_text_centred(dl, f_, kTextPill * s, ImVec2((r.pill_a.x + r.pill_b.x) * 0.5f, (r.pill_a.y + r.pill_b.y) * 0.5f), kWhite, picked ? pal_.pick_outline : pal_.pill_outline,
                                 2.2f * s, label);
    theme::value_box(dl, r.box_a, r.box_b, s, picked ? pal_.pick_edge : IM_COL32(170, 170, 178, 255));
    const float cy = (r.box_a.y + r.box_b.y) * 0.5f;
    const ImU32 arrow = picked ? pal_.pick_edge : IM_COL32(150, 150, 158, 255);
    theme::small_arrow(dl, ImVec2(r.box_a.x + 20 * s, cy), 15 * s, true, arrow);
    theme::small_arrow(dl, ImVec2(r.box_b.x - 20 * s, cy), 15 * s, false, arrow);
    if (count > 0) {
        float size = kTextValue * s;
        const std::string shown = fit_text(f_, size, options[static_cast<size_t>(std::clamp(index, 0, count - 1))], r.box_b.x - r.box_a.x - 2 * arrows, false);
        const ImVec2 sz = theme::text_size(f_, size, shown);
        theme::text(dl, f_, size, ImVec2(std::floor((r.box_a.x + r.box_b.x - sz.x) * 0.5f), std::floor(cy - sz.y * 0.5f)), kInk, shown);
    }
    end_row(r);
    ImGui::PopID();
    if (changed) mark_changed();
    return changed;
}

bool SettingsUi::row_toggle(const char* id, const char* label, const char* help, bool& value) {
    int index = value ? 1 : 0;
    if (!row_choice(id, label, help, index, kOffOn)) return false;
    value = index == 1;
    return true;
}

// A folder setting: the folder's full path in the box (cut from the left when it is long, so the folder's own name shows) and a folder sign at its end. Choosing it opens the
// system's folder dialog (the host's); until it answers, the box says so.
void SettingsUi::row_folder(const char* id, const char* label, const char* help, bool keys) {
    const float s = s_;
    ImGui::PushID(id);
    const RowRects r = row_rects();
    const Folder kind = keys ? Folder::Keys : Folder::Game;
    const bool waiting = folder_row_ == kind;
    ImGui::SetCursorScreenPos(r.pill_a);
    focus_here();
    const bool pressed = ImGui::InvisibleButton("row", ImVec2(r.box_b.x - r.pill_a.x, r.pill_b.y - r.pill_a.y), ImGuiButtonFlags_EnableNav);
    const float cy = (r.pill_a.y + r.pill_b.y) * 0.5f;
    const bool picked = pick(waiting ? "Pick the folder in the window that opened, or cancel it there." : help, ImVec2(r.pill_a.x - 4 * s, cy));
    if (pressed) choose_folder(kind, folder_path(keys));
    ImDrawList* dl = ImGui::GetWindowDrawList();
    theme::pill(dl, r.pill_a, r.pill_b, pal_, s, picked);
    theme::outlined_text_centred(dl, f_, kTextPill * s, ImVec2((r.pill_a.x + r.pill_b.x) * 0.5f, cy), kWhite, picked ? pal_.pick_outline : pal_.pill_outline, 2.2f * s, label);
    const bool hot = picked || waiting;
    theme::value_box(dl, r.box_a, r.box_b, s, hot ? pal_.pick_edge : IM_COL32(170, 170, 178, 255));
    // the folder sign: a body with a tab on its top left
    const float icon_w = 26 * s, icon_h = 18 * s;
    const ImVec2 ia(r.box_b.x - 18 * s - icon_w, cy - icon_h * 0.5f + 2 * s), ib(r.box_b.x - 18 * s, cy + icon_h * 0.5f + 2 * s);
    const ImU32 icon = theme::fade(hot ? pal_.pick_edge : IM_COL32(150, 150, 158, 255));
    dl->AddRectFilled(ImVec2(ia.x, ia.y - 4 * s), ImVec2(ia.x + icon_w * 0.45f, ia.y + 3 * s), icon, 2.5f * s);
    dl->AddRectFilled(ia, ib, icon, 3 * s);
    float size = kTextValue * s;
    const float left = r.box_a.x + 14 * s;
    const std::string shown = waiting ? std::string("Choosing a folder...") : fit_text(f_, size, folder_path(keys), ia.x - 12 * s - left, true);
    const ImVec2 sz = theme::text_size(f_, size, shown);
    theme::text(dl, f_, size, ImVec2(left, std::floor(cy - sz.y * 0.5f)), waiting ? kWarn : kInk, shown);
    end_row(r);
    ImGui::PopID();
}

std::string SettingsUi::folder_path(bool keys) const {
    try {
        const fs::path game = install_root_ / utf8_path(working_.game.game_dir);
        fs::path path = !keys ? game : working_.game.keys_dir.empty() ? game / "Keys" : install_root_ / utf8_path(working_.game.keys_dir);
        path = path.lexically_normal();
        return display(path.make_preferred());
    } catch (const std::exception&) {  // not UTF-8: as it is written
        return keys ? working_.game.keys_dir : working_.game.game_dir;
    }
}

std::string SettingsUi::folder_setting(const std::string& chosen, bool keys) const {
    auto generic = [](const fs::path& p) {
        const std::u8string text = p.generic_u8string();
        return std::string(text.begin(), text.end());
    };
    try {
        const fs::path path = utf8_path(chosen).lexically_normal();
        // the game files folder's own Keys folder is saved empty: the keys then follow the game files folder
        if (keys && path == (install_root_ / utf8_path(working_.game.game_dir) / "Keys").lexically_normal()) return {};
        // inside ttyd's folder: relative to it, so that the folders move with ttyd
        if (!install_root_.empty()) {
            const fs::path relative = path.lexically_relative(install_root_);
            if (!relative.empty() && *relative.begin() != "..") return generic(relative);
        }
        return generic(path);
    } catch (const std::exception&) {
        return chosen;
    }
}

void SettingsUi::take_folder_answer() {
    if (!std::exchange(folder_answered_, false)) return;
    if (folder_row_ == Folder::Save) {
        ask_import_ = picked_save_.has_value() && !folder_answer_.empty() && is_open();
        if (!ask_import_) picked_save_.reset();
    } else if (folder_row_ == Folder::Mod && !folder_answer_.empty()) {
        auto& mods = working_.mods;
        auto it = std::ranges::find(mods, folder_answer_, &ModEntry::folder);
        focus_mod_ = static_cast<int>(it - mods.begin());
        if (it == mods.end()) {
            mods.push_back(std::move(picked_mod_));
            mark_changed();
        } else {
            picked_mod_.enabled = it->enabled && picked_mod_.ready;
            if (it->enabled != picked_mod_.enabled) mark_changed();
            *it = std::move(picked_mod_);
        }
    } else if (folder_row_ != Folder::None && !folder_answer_.empty()) {
        const bool keys = folder_row_ == Folder::Keys;
        std::string& value = keys ? working_.game.keys_dir : working_.game.game_dir;
        const std::string saved = folder_setting(folder_answer_, keys);
        if (saved != value) {
            value = saved;
            mark_changed();
        }
    }
    folder_row_ = Folder::None;
    folder_asked_ = false;
}

bool SettingsUi::row_volume(const char* id, const char* label, const char* help, float& volume) {
    const float s = s_;
    ImGui::PushID(id);
    const RowRects r = row_rects();
    ImGui::SetCursorScreenPos(r.pill_a);
    focus_here();
    const bool pressed = ImGui::InvisibleButton("row", ImVec2(r.box_b.x - r.pill_a.x, r.pill_b.y - r.pill_a.y), ImGuiButtonFlags_EnableNav);
    const ImGuiID me = ImGui::GetItemID();
    const bool picked = pick(help, ImVec2(r.pill_a.x - 4 * s, (r.pill_a.y + r.pill_b.y) * 0.5f));
    // the bar, then room for the widest percentage beside it (the knob at 100% stops short of the text)
    const float arrows = 44 * s, percent_room = theme::text_size(f_, kTextValue * s, "100%").x + 6 * s + 11 * s + 10 * s;
    const ImVec2 bar_a(r.box_a.x + arrows, r.box_a.y + 13 * s), bar_b(r.box_b.x - arrows - percent_room, r.box_b.y - 13 * s);
    float value = volume;
    if (ImGui::IsItemFocused() && interactive_) value += pressed_left() ? -0.05f : pressed_right() ? 0.05f : 0.0f;
    const ImVec2 mouse = ImGui::GetIO().MousePos;
    if (ImGui::IsItemActivated() && mouse.x >= bar_a.x - 6 * s && mouse.x <= bar_b.x + 6 * s) dragging_ = me;
    if (dragging_ == me) {
        if (ImGui::IsItemActive()) value = (mouse.x - bar_a.x) / std::max(1.0f, bar_b.x - bar_a.x);
        else dragging_ = 0;
    } else if (pressed && ImGui::IsMouseReleased(ImGuiMouseButton_Left)) {
        if (mouse.x >= r.box_a.x && mouse.x < r.box_a.x + arrows) value -= 0.05f;
        else if (mouse.x > r.box_b.x - arrows && mouse.x <= r.box_b.x) value += 0.05f;
    }
    value = std::clamp(std::round(value * 100.0f) / 100.0f, 0.0f, 1.0f);
    const bool changed = value != volume;
    if (changed) {
        volume = value;
        mark_changed();
    }

    ImDrawList* dl = ImGui::GetWindowDrawList();
    theme::pill(dl, r.pill_a, r.pill_b, pal_, s, picked);
    theme::outlined_text_centred(dl, f_, kTextPill * s, ImVec2((r.pill_a.x + r.pill_b.x) * 0.5f, (r.pill_a.y + r.pill_b.y) * 0.5f), kWhite, picked ? pal_.pick_outline : pal_.pill_outline,
                                 2.2f * s, label);
    theme::value_box(dl, r.box_a, r.box_b, s, picked ? pal_.pick_edge : IM_COL32(170, 170, 178, 255));
    const float cy = (r.box_a.y + r.box_b.y) * 0.5f;
    const ImU32 arrow = picked ? pal_.pick_edge : IM_COL32(150, 150, 158, 255);
    theme::small_arrow(dl, ImVec2(r.box_a.x + 20 * s, cy), 15 * s, true, arrow);
    theme::small_arrow(dl, ImVec2(r.box_b.x - 20 * s, cy), 15 * s, false, arrow);
    const float round = (bar_b.y - bar_a.y) * 0.5f;
    dl->AddRectFilled(bar_a, bar_b, theme::fade(IM_COL32(170, 170, 178, 255)), round);
    if (volume > 0) theme::gradient_rect(dl, bar_a, ImVec2(bar_a.x + (bar_b.x - bar_a.x) * volume, bar_b.y), pal_.pick_top, picked ? pal_.pick : pal_.pill, round);
    dl->AddCircleFilled(ImVec2(bar_a.x + (bar_b.x - bar_a.x) * volume, cy), 11 * s, theme::fade(picked ? pal_.pick_edge : pal_.pill_edge));
    dl->AddCircleFilled(ImVec2(bar_a.x + (bar_b.x - bar_a.x) * volume, cy), 8 * s, theme::fade(kWhite));
    const std::string percent = std::format("{}%", static_cast<int>(std::lround(volume * 100.0f)));
    const ImVec2 sz = theme::text_size(f_, kTextValue * s, percent);
    theme::text(dl, f_, kTextValue * s, ImVec2(std::floor(r.box_b.x - arrows - 6 * s - sz.x), std::floor(cy - sz.y * 0.5f)), kInk, percent);
    end_row(r);
    ImGui::PopID();
    return changed;
}

bool SettingsUi::row_button(const char* id, const char* label, const char* help, float width) {
    const float s = s_, w = width * s, h = 56 * s;
    const float y = ImGui::GetCursorScreenPos().y + 4 * s;
    const ImVec2 a(row_left_ + (row_width_ - w) * 0.5f, y), b(a.x + w, y + h);
    ImGui::SetCursorScreenPos(a);
    focus_here();
    const bool pressed = ImGui::InvisibleButton(id, ImVec2(w, h), ImGuiButtonFlags_EnableNav);
    const bool picked = pick(help, ImVec2(a.x - 4 * s, (a.y + b.y) * 0.5f));
    ImDrawList* dl = ImGui::GetWindowDrawList();
    theme::pill(dl, a, b, pal_, s, picked);
    theme::outlined_text_centred(dl, f_, kTextPill * s, ImVec2((a.x + b.x) * 0.5f, (a.y + b.y) * 0.5f), kWhite, picked ? pal_.pick_outline : pal_.pill_outline, 2.2f * s, label);
    return pressed;
}

void SettingsUi::row_section(const char* label) {
    const float s = s_, y = ImGui::GetCursorScreenPos().y + 6 * s, size = 25 * s;
    ImDrawList* dl = ImGui::GetWindowDrawList();
    const ImVec2 sz = theme::text_size(f_, size, label);
    const float cx = row_left_ + row_width_ * 0.5f, cy = y + 16 * s, half = (kPillW + kBoxGap + kBoxW) * 0.5f * s;
    dl->AddLine(ImVec2(cx - half, cy), ImVec2(cx - sz.x * 0.5f - 16 * s, cy), theme::fade(pal_.plate_edge), 2.5f * s);
    dl->AddLine(ImVec2(cx + sz.x * 0.5f + 16 * s, cy), ImVec2(cx + half, cy), theme::fade(pal_.plate_edge), 2.5f * s);
    theme::outlined_text_centred(dl, f_, size, ImVec2(cx, cy), pal_.title_fill, pal_.title_outline, 2.0f * s, label);
    ImGui::SetCursorScreenPos(ImVec2(row_left_, y));
    ImGui::Dummy(ImVec2(1.0f, 26 * s));
}

void SettingsUi::row_lines(const std::vector<std::string>& lines, const char* empty) {
    const float s = s_, size = 19 * s, half = (kPillW + kBoxGap + kBoxW) * 0.5f * s;
    const float cx = row_left_ + row_width_ * 0.5f, y = ImGui::GetCursorScreenPos().y;
    const float pad = 16 * s, wrap = 2 * half - 2 * pad, indent = 24 * s;
    // A line too wide for the box breaks between its " | " parts; what follows the break is indented, and a part wider than the whole box wraps between words.
    struct Piece {
        std::string text;
        float x;
    };
    std::vector<Piece> pieces;
    for (const std::string& full : lines) {
        std::string current;
        bool first = true;
        for (size_t at = 0; at <= full.size();) {
            size_t bar = full.find(" | ", at);
            if (bar == std::string::npos) bar = full.size();
            const std::string part = full.substr(at, bar - at);
            at = bar + 3;
            const std::string joined = current.empty() ? part : current + " | " + part;
            if (current.empty() || theme::text_size(f_, size, joined).x <= wrap - (first ? 0 : indent)) {
                current = joined;
            } else {
                pieces.push_back({current, first ? 0 : indent});
                first = false;
                current = part;
            }
            if (bar == full.size()) break;
        }
        pieces.push_back({current, first ? 0 : indent});
    }
    if (pieces.empty()) pieces.push_back({empty, 0});
    float height = 0;
    for (const Piece& p : pieces) height += theme::text_size(f_, size, p.text, wrap - p.x).y;
    const ImVec2 a(cx - half, y), b(cx + half, y + height + 20 * s);
    ImDrawList* dl = ImGui::GetWindowDrawList();
    theme::value_box(dl, a, b, s, IM_COL32(170, 170, 178, 255));
    dl->PushClipRect(a, b, true);
    float line_y = a.y + 10 * s;
    for (const Piece& p : pieces) {
        theme::text(dl, f_, size, ImVec2(a.x + pad + p.x, line_y), lines.empty() ? IM_COL32(130, 130, 138, 255) : kInk, p.text, wrap - p.x);
        line_y += theme::text_size(f_, size, p.text, wrap - p.x).y;
    }
    dl->PopClipRect();
    ImGui::SetCursorScreenPos(ImVec2(row_left_, y));
    ImGui::Dummy(ImVec2(1.0f, b.y - a.y));
}

void SettingsUi::row_restore(const char* section) {
    if (row_button("restore", "Restore defaults", "Puts every setting on this page back to its default.")) {
        settings_restore_defaults(working_, section, supported_languages_);
        mark_changed();
    }
}

bool SettingsUi::draw_restart(bool& hot) {
    const bool required = !restart_pending().empty();
    const bool pressed = small_pill("restart", required ? "Restart to apply" : "Restart game", ImVec2(kRestartW * s_, kRestartH * s_),
                                    required ? theme::palette_for(IM_COL32(234, 111, 42, 255)) : pal_);
    hot = ImGui::IsItemHovered() || ImGui::IsItemFocused();
    return pressed;
}

void SettingsUi::restart_question(bool ask) {
    constexpr const char* kQuestion = "Restart the game?";
    if (std::exchange(ask_restart_, false) || ask) ImGui::OpenPopup(kQuestion);
    if (!ImGui::IsPopupOpen(kQuestion)) return;
    const std::string pending = restart_pending();
    const std::string message = mods_need_build(working_.mods) ? "The game will close, compile mods and reopen. This can take a few minutes. Unsaved progress will be lost."
                                : !pending.empty() ? std::format("Restart to apply changes to {}? Progress since your last save will be lost.", pending)
                                                  : "Restart the game? Progress since your last save will be lost.";
    if (confirm_popup(kQuestion, message.c_str(), "Restart", "Keep playing")) restart_requested_.store(true, std::memory_order_release);
}

std::string SettingsUi::restart_pending() const {
    std::vector<const char*> what;
    const Settings& w = working_;
    if (w.game.game_dir != started_.game.game_dir) what.push_back("the game files");
    if (w.game.keys_dir != started_.game.keys_dir) what.push_back("the keys");
    if (mods_need_build(w.mods)) what.push_back("mods");
    else if (w.mods != started_.mods) {
        auto active = [](const Settings& settings) {
            std::vector<std::string> folders;
            for (const auto& mod : settings.mods)
                if (mod.enabled) folders.push_back(mod.folder);
            return folders;
        };
        if (active(w) != active(started_)) what.push_back("mods");
    }
    if (w.platform.docked != started_.platform.docked) what.push_back("the play mode");
    if (w.platform.language != started_.platform.language) what.push_back("the language");
    if (w.audio.device != started_.audio.device) what.push_back("the audio output");
    if (enhancement_enabled(w, "faster_loading") != enhancement_enabled(started_, "faster_loading")) what.push_back("faster loading");
    if (w.advanced.vk_validation != started_.advanced.vk_validation) what.push_back("validation");
    if (w.advanced.robust_images != started_.advanced.robust_images) what.push_back("robust images");
    std::string text;
    for (size_t i = 0; i < what.size(); ++i) text += std::string(i == 0 ? "" : i + 1 == what.size() ? " and " : ", ") + what[i];
    return text;
}

bool SettingsUi::confirm_popup(const char* id, const char* text, const char* yes, const char* no) {
    const float s = s_;
    bool chosen = false;
    const ImVec2 centre = ImGui::GetMainViewport()->GetCenter();
    ImGui::SetNextWindowPos(ImVec2(centre.x, centre.y + slide_y_), ImGuiCond_Always, ImVec2(0.5f, 0.5f));  // slides with the window
    ImGui::SetNextWindowSize(ImVec2(560 * s, 0));
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(28 * s, 24 * s));
    ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 20 * s);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 2.5f * s);
    ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(20 * s, 18 * s));
    ImGui::PushStyleColor(ImGuiCol_PopupBg, IM_COL32(250, 250, 252, 255));
    ImGui::PushStyleColor(ImGuiCol_Border, pal_.pill_edge);
    ImGui::PushStyleColor(ImGuiCol_Text, kInk);
    ImGui::PushStyleColor(ImGuiCol_ModalWindowDimBg, IM_COL32(0, 0, 0, 90));
    push_font(kTextHelp * s);
    if (ImGui::BeginPopupModal(id, nullptr, ImGuiWindowFlags_NoDecoration)) {
        ImGui::TextWrapped("%s", text);
        const float w = 240 * s;
        ImGui::SetCursorPosX((ImGui::GetWindowWidth() - 2 * w - 20 * s) * 0.5f);
        if (ImGui::IsWindowAppearing()) {  // the safe answer starts picked, with ImGui's cursor shown, so Enter or A answers at once even when a click asked the question
            ImGui::SetKeyboardFocusHere(1);
            ImGui::SetNavCursorVisible(true);
        }
        if (small_pill("yes", yes, ImVec2(w, 50 * s), pal_)) {
            chosen = true;
            ImGui::CloseCurrentPopup();
        }
        ImGui::SameLine();
        if (small_pill("no", no, ImVec2(w, 50 * s), pal_)) ImGui::CloseCurrentPopup();
        ImGui::EndPopup();
    }
    ImGui::PopFont();
    ImGui::PopStyleColor(4);
    ImGui::PopStyleVar(4);
    return chosen;
}

bool SettingsUi::small_pill(const char* id, const char* label, ImVec2 size, const theme::Palette& palette) {
    const float s = s_;
    const ImVec2 a = ImGui::GetCursorScreenPos(), b(a.x + size.x, a.y + size.y);
    const bool pressed = ImGui::InvisibleButton(id, size, ImGuiButtonFlags_EnableNav);
    const bool picked = ImGui::IsItemHovered() || ImGui::IsItemFocused();
    ImDrawList* dl = ImGui::GetWindowDrawList();
    theme::pill(dl, a, b, palette, s, picked);
    theme::outlined_text_centred(dl, f_, 24 * s, ImVec2((a.x + b.x) * 0.5f, (a.y + b.y) * 0.5f), kWhite, picked ? palette.pick_outline : palette.pill_outline, 2.0f * s, label);
    return pressed;
}

// ---- the pages -------------------------------------------------------------------------------------------------------------------------------------------------------------------

void SettingsUi::page_game() {
    row_folder("game_dir", "Game files", "The folder with the game's NSP files. Choose it to pick another folder. Read when ttyd starts.", false);
    row_folder("keys_dir", "Keys",
               "The folder with your console's keys: prod.keys, and title.keys if you have it. Unless you pick another, it is the Keys folder inside the game files folder. Choose it to "
               "pick a folder. Read when ttyd starts.",
               true);

    row_section("Save data");
    if (row_button("import_save", folder_row_ == Folder::Save ? "Choosing a folder..." : "Import Switch save",
                   "Choose the extracted save folder containing cf.bin and the numbered data files. You can review the import before restarting.") &&
        choose_folder(Folder::Save, {})) save_error_.clear();
    if (save_error_.empty()) row_lines({}, "Select the extracted folder with cf.bin and the numbered save files.");
    else row_lines({save_error_}, "");

    constexpr const char* question = "Import Switch save?";
    if (std::exchange(ask_import_, false)) ImGui::OpenPopup(question);
    if (picked_save_ && ImGui::IsPopupOpen(question)) {
        const size_t count = picked_save_->data_files();
        float size = kTextHelp * s_;
        const std::string source = fit_text(f_, size, folder_answer_, 490 * s_, true);
        const std::string message = std::format("Import {} save file{} from\n{}\n\nThis replaces all local slots and restarts the game. Unsaved progress will be lost. "
                                                "Your current save will be backed up in data/user/save-backups.",
                                                count, count == 1 ? "" : "s", source);
        if (confirm_popup(question, message.c_str(), "Import & restart", "Cancel")) save_import_ = std::exchange(picked_save_, std::nullopt);
    }
    if (!ImGui::IsPopupOpen(question)) picked_save_.reset();
}

void SettingsUi::page_display() {
    DisplaySettings& d = working_.display;
    row_toggle("fullscreen", "Fullscreen", "Borderless fullscreen at the desktop's size.", d.fullscreen);
    row_toggle("vsync", "Vertical sync", "On: each picture waits for the display's refresh. Off: the lowest-latency mode the display has.", d.vsync);
    {
        std::vector<std::string> labels;
        int index = -1;
        for (size_t i = 0; i < std::size(kWindowSizes); ++i) {
            labels.push_back(std::format("{} x {}", kWindowSizes[i].first, kWindowSizes[i].second));
            if (kWindowSizes[i].first == d.window_width && kWindowSizes[i].second == d.window_height) index = static_cast<int>(i);
        }
        if (index < 0) {  // a size of the player's own (a resized window): kept as the first choice
            labels.insert(labels.begin(), std::format("{} x {}", d.window_width, d.window_height));
            index = 0;
        }
        const bool custom = labels.size() > std::size(kWindowSizes);
        if (row_choice("window", "Window size", "The window's size when it is not fullscreen.", index, labels) && !(custom && index == 0)) {
            const auto [w, h] = kWindowSizes[static_cast<size_t>(index - (custom ? 1 : 0))];
            d.window_width = w;
            d.window_height = h;
        }
    }
    int scaling = index_of(kScalings, d.scaling);
    if (row_choice("scaling", "Scaling",
                   "Fit keeps the picture's shape and fills as much of the window as it can; Integer uses whole multiples of the game's size; Stretch fills the window.", scaling,
                   kScalingLabels))
        d.scaling = kScalings[scaling];
    int filter = index_of(kFilters, d.filter);
    if (row_choice("filter", "Filter", "Linear smooths the scaled picture; Nearest keeps its pixels hard-edged.", filter, kFilterLabels)) d.filter = kFilters[filter];
    row_restore("display");
}

void SettingsUi::page_console() {
    int mode = working_.platform.docked ? 1 : 0;
    if (row_choice("mode", "Play mode", "Docked or handheld: the controller style and picture size the game expects. Read when the game starts.", mode, kConsoleModes))
        working_.platform.docked = mode == 1;
    int language = 0;
    for (size_t i = 0; i < languages_.size(); ++i)
        if (languages_[i] == working_.platform.language) language = static_cast<int>(i);
    if (row_choice("language", "Language", "The game's language. Read when the game starts: a change takes effect at the next start.", language, language_labels_) && !languages_.empty())
        working_.platform.language = languages_[static_cast<size_t>(language)];
    row_restore("platform");
}

void SettingsUi::page_audio() {
    AudioSettings& a = working_.audio;
    row_volume("volume", "Volume", "The game's volume. Left and Right change it in steps of 5%; the mouse can drag it.", a.volume);
    row_toggle("mute", "Mute", "Silences the game without changing the volume.", a.mute);
    row_toggle("mute_focus", "Mute on focus loss", "Silences the game while another window is in front of it, and brings the sound back when you return to the game.", a.mute_on_focus_loss);
    int device = 0;
    for (size_t i = 0; i < devices_.size(); ++i)
        if (devices_[i] == a.device) device = static_cast<int>(i) + 1;
    if (row_choice("device", "Output", "Where the sound plays. Read when ttyd starts.", device, device_labels_)) a.device = device == 0 ? std::string() : devices_[static_cast<size_t>(device - 1)];
    row_restore("audio");
}

bool SettingsUi::row_switch(const char* id, std::span<const char* const> labels, std::span<const char* const> helps, int& index) {
    const float s = s_;
    const int count = static_cast<int>(labels.size());
    ImGui::PushID(id);
    const RowRects r = row_rects();
    // the buttons share the width of a setting's row, as far apart as a setting's name and its value box (where the small cursor of the second goes)
    const float gap = kBoxGap * s, w = (r.box_b.x - r.pill_a.x - gap * static_cast<float>(count - 1)) / static_cast<float>(count), mid = (r.pill_a.y + r.pill_b.y) * 0.5f;
    auto left = [&](int i) { return r.pill_a.x + static_cast<float>(i) * (w + gap); };
    std::array<bool, 4> picked{};
    const int before = index;
    for (int i = 0; i < count && i < static_cast<int>(picked.size()); ++i) {
        ImGui::PushID(i);
        ImGui::SetCursorScreenPos(ImVec2(left(i), r.pill_a.y));
        if (i == before) focus_here();
        if (ImGui::InvisibleButton("choice", ImVec2(w, r.pill_b.y - r.pill_a.y), ImGuiButtonFlags_EnableNav)) index = i;
        picked[static_cast<size_t>(i)] = pick(helps[static_cast<size_t>(i)], ImVec2(left(i) - (i == 0 ? 4 : 2) * s, mid), i > 0);
        ImGui::PopID();
    }
    // drawn after every button has had its turn, so the frame of a click shows one selected
    ImDrawList* dl = ImGui::GetWindowDrawList();
    const theme::Palette other = muted(pal_);
    for (int i = 0; i < count && i < static_cast<int>(picked.size()); ++i) {
        const theme::Palette& p = i == index ? pal_ : other;
        const ImVec2 a(left(i), r.pill_a.y), b(left(i) + w, r.pill_b.y);
        const bool hot = picked[static_cast<size_t>(i)];
        theme::pill(dl, a, b, p, s, hot);
        theme::outlined_text_centred(dl, f_, kTextPill * s, ImVec2((a.x + b.x) * 0.5f, mid), kWhite, hot ? p.pick_outline : p.pill_outline, 2.2f * s, labels[static_cast<size_t>(i)]);
    }
    end_row(r);
    ImGui::PopID();
    return index != before;
}

void SettingsUi::bindings(std::vector<BindingEntry>& list, bool gamepad) {
    const float s = s_;
    int remove = -1;
    for (int i = 0; i < static_cast<int>(list.size()); ++i) {
        ImGui::PushID(gamepad ? 1000 + i : i);
        BindingEntry& b = list[static_cast<size_t>(i)];
        const bool this_row = capture_active_.load() && capture_gamepad_ == gamepad && capture_row_ == i;
        RowRects r = row_rects();
        r.box_b.x -= 72 * s;  // room for the remove button, and for a small cursor before it
        const ImVec2 x_centre(r.box_b.x + 48 * s, (r.box_a.y + r.box_b.y) * 0.5f);
        const float x_radius = 21 * s;
        const float mid = (r.pill_a.y + r.pill_b.y) * 0.5f;

        ImGui::SetCursorScreenPos(r.pill_a);
        focus_here();
        const bool target_pressed = ImGui::InvisibleButton("target", ImVec2(r.pill_b.x - r.pill_a.x, r.pill_b.y - r.pill_a.y), ImGuiButtonFlags_EnableNav);
        const bool target_picked = pick("The game's button this binding presses. Choose it to pick another.", ImVec2(r.pill_a.x - 4 * s, mid));
        ImGui::SetCursorScreenPos(r.box_a);
        const bool source_pressed = ImGui::InvisibleButton("source", ImVec2(r.box_b.x - r.box_a.x, r.box_b.y - r.box_a.y), ImGuiButtonFlags_EnableNav);
        const bool source_picked = pick(this_row ? "Press the key, button or stick direction to use. Escape cancels; choosing it again cancels too."
                                                 : "Your key or button for it. Choose it to rebind: the next one you press takes its place (Escape cancels).",
                                        ImVec2(r.box_a.x - 2 * s, mid), true);
        ImGui::SetCursorScreenPos(ImVec2(x_centre.x - x_radius, x_centre.y - x_radius));
        const bool remove_pressed = ImGui::InvisibleButton("remove", ImVec2(2 * x_radius, 2 * x_radius), ImGuiButtonFlags_EnableNav);
        const bool remove_picked = pick(list.size() > 1 ? "Removes this binding." : "The last binding stays: rebind it instead.", ImVec2(x_centre.x - x_radius - 2 * s, mid), true);

        if (target_pressed) ImGui::OpenPopup("targets");
        int target = std::max(0, target_index(b.target));
        if (list_popup("targets", ImVec2(r.pill_a.x, r.pill_b.y + 4 * s), r.pill_b.x - r.pill_a.x, target, kTargetLabels)) {
            b.target = kTargets[target];
            mark_changed();
        }
        if (source_pressed) {
            if (this_row) {
                capture_active_ = false;
            } else {
                capture_gamepad_ = gamepad;
                capture_row_ = i;
                capture_has_result_ = false;
                capture_active_ = true;
            }
        }
        if (remove_pressed) remove = i;

        ImDrawList* dl = ImGui::GetWindowDrawList();
        const bool row_picked = target_picked || source_picked || remove_picked;
        theme::pill(dl, r.pill_a, r.pill_b, pal_, s, row_picked);
        theme::outlined_text_centred(dl, f_, kTextPill * s, ImVec2((r.pill_a.x + r.pill_b.x) * 0.5f, mid), kWhite, row_picked ? pal_.pick_outline : pal_.pill_outline, 2.2f * s,
                                     b.target.empty() ? "?" : target_index(b.target) >= 0 ? kTargetLabels[static_cast<size_t>(target_index(b.target))] : b.target);
        theme::value_box(dl, r.box_a, r.box_b, s, source_picked || this_row ? pal_.pick_edge : IM_COL32(170, 170, 178, 255));
        float size = kTextValue * s;
        const bool blink = this_row && std::fmod(ImGui::GetTime(), 1.0) < 0.5;
        const std::string shown = this_row ? std::string(gamepad ? "Press a button..." : "Press a key...") : fit_text(f_, size, source_label(b.source), r.box_b.x - r.box_a.x - 24 * s, false);
        const ImVec2 sz = theme::text_size(f_, size, shown);
        theme::text(dl, f_, size, ImVec2(std::floor((r.box_a.x + r.box_b.x - sz.x) * 0.5f), std::floor(mid - sz.y * 0.5f)), this_row ? (blink ? pal_.pick_edge : kWarn) : kInk, shown);
        ImGui::BeginDisabled(list.size() <= 1);
        theme::round_button(dl, x_centre, x_radius, pal_, s, remove_picked);
        theme::cross(dl, x_centre, 7 * s, kWhite, 3.2f * s);
        ImGui::EndDisabled();
        end_row(r);
        ImGui::PopID();
    }
    if (remove >= 0 && list.size() > 1) {
        list.erase(list.begin() + remove);
        if (capture_active_.load() && capture_gamepad_ == gamepad) capture_active_ = false;
        mark_changed();
    }
    if (row_button(gamepad ? "add_pad" : "add_key", "Add a binding", "Adds a binding at the end of this list, to choose and rebind.", 330)) {
        list.push_back({gamepad ? "pad:south" : "key:Space", "A"});
        mark_changed();
    }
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
    // which list shows: the keyboard's or the gamepad's
    static constexpr const char* kDevices[] = {"Keyboard", "Gamepad"};
    static constexpr const char* kDeviceHelp[] = {"Shows the keyboard's bindings: the keys that press the game's buttons.",
                                                  "Shows the gamepad's bindings: the buttons and stick directions that press the game's buttons."};
    int shown = controls_gamepad_ ? 1 : 0;
    if (row_switch("devices", kDevices, kDeviceHelp, shown)) {
        controls_gamepad_ = shown == 1;
        capture_active_ = false;  // a rebinding waiting in the other list ends: its row is no longer on the page
    }
    ImGui::Dummy(ImVec2(1.0f, 4 * s_));
    if (controls_gamepad_) bindings(working_.input.gamepad, true);
    else bindings(working_.input.keyboard, false);
    row_restore("input");
}

void SettingsUi::page_enhancements() {
    EnhancementSettings& e = working_.enhancements;
    row_toggle("original", "Original", "On: the game as it shipped, and every enhancement below stays off. Off: the enhancements below take effect.", e.original);
    ImGui::BeginDisabled(e.original);
    const std::vector<u32>& rates = enhancement_frame_rates();
    int rate = 0;
    for (size_t i = 0; i < rates.size(); ++i)
        if (rates[i] == e.frame_rate) rate = static_cast<int>(i);
    if (row_choice("frame_rate", "Frame rate",
                   "The game runs 30 steps per second and interpolates the frames in between. Match display follows the refresh rate of the window's display. Applies at once.",
                   rate, frame_rate_labels_))
        e.frame_rate = rates[static_cast<size_t>(rate)];
    const ResolutionChoices& choices = resolution_choices(working_.platform.docked);
    int scale = choices.index_of(e.resolution_scale, working_.platform.docked);
    if (row_choice("resolution_scale", "Resolution",
                   "Choose an output height or a multiple of the native resolution for this play mode. Applies at once.",
                   scale, choices.labels))
        e.resolution_scale = choices.settings[scale];
    const std::vector<u32>& levels = enhancement_anisotropic_filtering_levels();
    int aniso = 0;
    for (size_t i = 0; i < levels.size() && i < std::size(kAnisotropicLabels); ++i)
        if (levels[i] == e.anisotropic_filtering) aniso = static_cast<int>(i);
    if (row_choice("anisotropic_filtering", "Anisotropic filtering",
                   "Sharper textures on surfaces seen at an angle, such as floors. The game uses 4x on some surfaces; this raises the others to the level you pick and never lowers the game's. Applies at once, and the GPU cost is small.",
                   aniso, kAnisotropicLabels))
        e.anisotropic_filtering = levels[static_cast<size_t>(aniso)];
    {
        AntiAliasing current = AntiAliasing::GameFxaa;
        anti_aliasing_parse(e.anti_aliasing, current);
        int aa = 0;
        for (size_t i = 0; i < std::size(kAntiAliasingModes); ++i)
            if (kAntiAliasingModes[i] == current) aa = static_cast<int>(i);
        if (row_choice("anti_aliasing", "Anti-aliasing",
                       "Smooths jagged edges in the world, before the menus and text are drawn. FXAA is the game's own; SMAA is sharper and smoother, and each level up finds more edges for a "
                       "little more GPU time. Off shows the edges as drawn. A higher Resolution smooths edges too. Applies at once.",
                       aa, kAntiAliasingLabels))
            e.anti_aliasing = std::string(anti_aliasing_name(kAntiAliasingModes[static_cast<size_t>(aa)]));
    }
    int ratio = index_of(kAspectRatios, e.aspect_ratio);
    if (row_choice("aspect_ratio", "Aspect ratio",
                   "21:9 shows more of the world to the left and right of the 16:9 picture on an ultrawide screen (docked 2560 by 1080, handheld 1706 by 720); the menus and text stay as designed in the middle. Applies at once.",
                   ratio, kAspectRatioLabels))
        e.aspect_ratio = kAspectRatios[ratio];
    int speed = index_of(kTextSpeeds, e.text_speed);
    if (row_choice("text_speed", "Text speed", "How fast message text appears. Pauses written into the text keep their length. Applies at once.", speed, kTextSpeedLabels))
        e.text_speed = kTextSpeeds[speed];
    bool faster_loading = e.enabled.contains("faster_loading") && e.enabled.at("faster_loading");
    if (row_toggle("faster_loading", "Faster loading", "Unpacks assets with a native decoder, overlaps graphics uploads with room setup, and shortens the wait after loading. Takes effect after a restart.", faster_loading))
        e.enabled["faster_loading"] = faster_loading;
    ImGui::EndDisabled();
    row_restore("enhancements");
}

void SettingsUi::page_mods() {
    auto& mods = working_.mods;
    const int focus = std::exchange(focus_mod_, -1);
    if (row_button("add", folder_row_ == Folder::Mod ? "Choosing a folder..." : "Add mod folder",
                   "Choose one extracted Switch mod package. Keep its files in place. Only enable mods you trust and back up your save first."))
        choose_folder(Folder::Mod, display(install_root_));
    if (mods.empty()) {
        row_section("No mods added");
        row_lines({"Choose a 1.0.1 mod folder containing romfs, exefs, exefs_patches or cheats.",
                   "Add one package at a time. Turn it on here and restart to play."}, "");
        return;
    }
    row_section("Load order (top to bottom)");
    const float s = s_, button = kBoxH * s, gap = kBoxGap * s;
    const theme::Palette off = muted(pal_);
    const theme::Palette error = theme::palette_for(IM_COL32(215, 88, 61, 255));
    ImDrawList* dl = ImGui::GetWindowDrawList();
    const int count = static_cast<int>(mods.size());
    int from = -1, to = -1;
    for (int i = 0; i < count; ++i) {
        ModEntry& mod = mods[static_cast<size_t>(i)];
        ImGui::PushID(mod.folder.c_str());  // the focused button follows the mod when it moves
        RowRects r = row_rects();
        r.pill_b.x = r.box_b.x - 3 * (button + gap);
        const float mid = (r.pill_a.y + r.pill_b.y) * 0.5f;
        ImGui::SetCursorScreenPos(r.pill_a);
        if (ImGui::InvisibleButton("toggle", ImVec2(r.pill_b.x - r.pill_a.x, kRowH * s), ImGuiButtonFlags_EnableNav) && (mod.ready || mod.enabled)) {
            mod.enabled = !mod.enabled;
            mark_changed();
        }
        if (i == focus) {
            const ImGuiID id = ImGui::GetFocusID();
            if ((i > 0 && id == ImGui::GetID("up")) || (i + 1 < count && id == ImGui::GetID("down"))) ImGui::ScrollToItem();
            else ImGui::SetKeyboardFocusHere(-1);
        }
        const char* help = mod.enabled ? "Choose to turn this mod off. Restart to apply."
                           : !mod.ready ? "Fix the problem and add this folder again."
                           : mod.needs_build ? "Choose to turn this mod on. Restart to compile it and play."
                                             : "Choose to turn this mod on. Restart to apply.";
        const bool picked = pick(help, ImVec2(r.pill_a.x - 4 * s, mid));
        if (picked) {
            help_ += '\n';
            help_ += mod.description;
            help_ += '\n';
            help_ += mod.folder;
        }
        if (ImGui::IsItemVisible()) {
            const theme::Palette& p = !mod.ready ? error : mod.enabled ? pal_ : off;
            const ImU32 outline = picked ? p.pick_outline : p.pill_outline;
            theme::pill(dl, r.pill_a, r.pill_b, p, s, picked);
            const float left = r.pill_a.x + 66 * s, right = r.pill_b.x - 90 * s;
            theme::outlined_text_centred(dl, f_, kTextValue * s, ImVec2(r.pill_a.x + 34 * s, mid), kWhite, outline, 2 * s, std::to_string(i + 1));
            const auto path = utf8_path(mod.folder);
            const auto name = display(path.has_filename() ? path.filename() : path.parent_path().filename());
            float size = kTextPill * s;
            const auto shown = fit_text(f_, size, name.empty() ? mod.folder : name, right - left - 12 * s, false);
            theme::outlined_text(dl, f_, size, ImVec2(left, mid - size * 0.5f), kWhite, outline, 2.2f * s, shown);
            dl->AddLine(ImVec2(right, mid - 14 * s), ImVec2(right, mid + 14 * s), theme::fade(kWhite, 0.5f), 2 * s);
            const char* state = mod.enabled ? "On" : mod.ready ? "Off" : "Error";
            theme::outlined_text_centred(dl, f_, kTextValue * s, ImVec2(right + 42 * s, mid), kWhite, outline, 2 * s, state);
        }

        float x = r.pill_b.x + gap;
        auto action = [&](const char* id, int step, const char* hint) {
            ImGui::SetCursorScreenPos(ImVec2(x, r.box_a.y));
            ImGui::BeginDisabled(i + step < 0 || i + step >= count);
            if (ImGui::InvisibleButton(id, ImVec2(button, button), ImGuiButtonFlags_EnableNav)) {
                from = i;
                to = step ? i + step : -1;
            }
            const bool hot = pick(hint, ImVec2(x - 2 * s, mid), true);
            if (ImGui::IsItemVisible()) {
                const ImVec2 centre(x + button * 0.5f, mid);
                theme::round_button(dl, centre, button * 0.5f, pal_, s, hot);
                if (step) {
                    const float d = static_cast<float>(step) * s;
                    dl->AddTriangleFilled(ImVec2(centre.x, mid + 8 * d), ImVec2(centre.x - 10 * d, mid - 7 * d), ImVec2(centre.x + 10 * d, mid - 7 * d), theme::fade(kWhite));
                } else theme::cross(dl, centre, 7 * s, kWhite, 3.2f * s);
            }
            ImGui::EndDisabled();
            x += button + gap;
        };
        action("up", -1, "Move up to load earlier. The lower mod wins if both replace the same file. Code patches must affect different functions.");
        action("down", 1, "Move down to load later. The lower mod wins if both replace the same file. Code patches must affect different functions.");
        action("remove", 0, "Remove this mod from the list. Its folder and files stay on disk.");
        end_row(r);
        ImGui::PopID();
    }
    // Change the list only after all of this frame's buttons have been drawn.
    if (from < 0) return;
    if (to >= 0) {
        std::swap(mods[from], mods[to]);
        focus_mod_ = to;
    } else {
        mods.erase(mods.begin() + from);
        focus_mod_ = std::min(from, count - 2);
        focus_first_ = mods.empty();
    }
    mark_changed();
}

void SettingsUi::page_advanced() {
    AdvancedSettings& a = working_.advanced;
    row_toggle("overlay", "Statistics", "Frame times, queue and audio statistics over the picture, in its top left corner.", a.show_overlay);
    row_toggle("validation", "Validation", "The Vulkan validation layer, for debugging (it needs the Vulkan SDK's layer installed). Read when ttyd starts.", a.vk_validation);
    row_toggle("robust", "Robust images", "Robust image access, when the device has it. Read when ttyd starts.", a.robust_images);
    row_section("Live");
    row_lines(diagnostics_, "(nothing reported yet)");
    row_section("The settings file");
    std::vector<std::string> notes;
    for (const SettingsNote& n : notes_) notes.push_back(n.field + ": " + n.message);
    row_lines(notes, "Read without a note.");
    row_restore("advanced");
    constexpr const char* kRestoreAll = "Restore all defaults?";
    if (row_button("restore_all", "Restore all defaults", "Puts every setting back to its default, the controls included. It asks first.")) ImGui::OpenPopup(kRestoreAll);
    if (confirm_popup(kRestoreAll, "Every setting goes back to its default, the controls included.", "Restore", "Keep my settings")) {
        settings_restore_defaults(working_, "all", supported_languages_);
        mark_changed();
    }
}

// ---- the window ------------------------------------------------------------------------------------------------------------------------------------------------------------------

void SettingsUi::set_page(int page) {
    page_ = ((page % kPageCount) + kPageCount) % kPageCount;
    focus_first_ = true;
    dragging_ = 0;
    hover_focus_ = hover_focus_next_ = 0;
    last_cursor_ = false;
}

ImVec2 SettingsUi::origin() const {
    const ImGuiViewport* vp = ImGui::GetMainViewport();
    return ImVec2(vp->Pos.x + (vp->Size.x - kDesignW * s_) * 0.5f, vp->Pos.y + (vp->Size.y - kDesignH * s_) * 0.5f + slide_y_);
}

void SettingsUi::draw_chrome(ImDrawList* dl) {
    const float s = s_, ox = origin().x, oy = origin().y;
    auto at = [&](float x, float y) { return ImVec2(ox + x * s, oy + y * s); };

    // Named tabs and the gear. Shoulder buttons change the page without moving focus to a tab.
    // A tab is as wide as its name and an equal share of what is left over, so a long name (Enhancements) keeps the size of the others.
    ImGui::PushItemFlag(ImGuiItemFlags_NoNav, true);
    constexpr int kNamed = kPageCount - 1;
    constexpr float kTabPad = 22;  // the least room on each side of a name
    const float room_all = kTabsX1 - kTabsX0 - kGearTabW - kTabGap - (kNamed - 1) * kTabGap;
    float natural[kNamed], natural_sum = 0;
    for (int i = 0; i < kNamed; ++i) natural_sum += natural[i] = theme::text_size(f_, kTextTab * s, kPages[i].tab).x / s + 2 * kTabPad;
    const float spare = (room_all - natural_sum) / kNamed, squeeze = spare < 0 ? room_all / natural_sum : 1.0f;
    float tab_x = kTabsX0;
    for (int i = 0; i < kPageCount; ++i) {
        const bool gear = i == kPageCount - 1, selected = i == page_;
        const float width = gear ? kGearTabW : spare < 0 ? natural[i] * squeeze : natural[i] + spare;
        const float x0 = gear ? kTabsX1 - kGearTabW : tab_x, x1 = x0 + width;
        tab_x = x1 + kTabGap;
        const ImVec2 a = at(x0, kTabY0 + (selected ? 0.0f : 7.0f)), b = at(x1, kPanelY0 + 20);
        ImGui::SetCursorScreenPos(a);
        ImGui::PushID(i);
        if (ImGui::InvisibleButton("tab", ImVec2(b.x - a.x, at(0, kPanelY0).y - a.y))) set_page(i);
        const bool hot = ImGui::IsItemHovered();
        ImGui::PopID();
        const theme::Palette p = theme::palette_for(kPages[i].colour);
        theme::tab(dl, a, b, p, s, selected, hot);
        const ImVec2 c((a.x + b.x) * 0.5f, a.y + (at(0, kPanelY0).y - a.y) * 0.5f + 1 * s);
        if (gear) {
            theme::gear(dl, c, 17 * s, kWhite, p.tab_outline, 1.6f * s);
        } else {
            float size = kTextTab * s;
            const float w = theme::text_size(f_, size, kPages[i].tab).x, room = b.x - a.x - 22 * s;
            if (w > room) size *= room / w;
            theme::outlined_text_centred(dl, f_, size, c, kWhite, p.tab_outline, 2.2f * s, kPages[i].tab);
        }
    }

    // the arrows beside them, labelled with the buttons that turn the page
    for (const bool left : {true, false}) {
        const ImVec2 c = at(left ? 38.0f : kDesignW - 38.0f, 44);
        ImGui::SetCursorScreenPos(ImVec2(c.x - 30 * s, c.y - 38 * s));
        ImGui::PushID(left ? "left" : "right");
        if (ImGui::InvisibleButton("arrow", ImVec2(60 * s, 76 * s))) set_page(page_ + (left ? -1 : 1));
        const bool hot = ImGui::IsItemHovered();
        ImGui::PopID();
        theme::side_arrow(dl, c, s, left, hot);
        const char* label = using_pad_ ? (left ? "ZL" : "ZR") : (left ? "Q" : "E");
        const float w = theme::text_size(f_, kTextHint * s * 0.8f, label).x + kTextHint * s * 0.8f;
        theme::key_cap(dl, f_, kTextHint * s, ImVec2(c.x - w * 0.5f + (left ? 6 : -6) * s, c.y - kTextHint * s * 0.58f), label);
    }
    ImGui::PopItemFlag();

    // the panel, the title on its plate, the box the settings sit in
    theme::panel(dl, at(kPanelX0, kPanelY0), at(kPanelX1, kPanelY1), pal_, s, kBarH * s);
    const char* title = kPages[page_].title;
    const float title_w = std::max(300.0f * s, theme::text_size(f_, kTextTitle * s, title).x + 90 * s);
    const float cx = at(kDesignW * 0.5f, 0).x;
    theme::inner_box(dl, at(kInnerX0, kInnerY0), at(kInnerX1, kInnerY1), pal_, s);
    const ImVec2 plate_a(cx - title_w * 0.5f, at(0, kInnerY0 - 26).y), plate_b(cx + title_w * 0.5f, at(0, kInnerY0 + 26).y);
    theme::plate(dl, plate_a, plate_b, pal_, s);
    theme::outlined_text_centred(dl, f_, kTextTitle * s, ImVec2(cx, (plate_a.y + plate_b.y) * 0.5f), pal_.title_fill, pal_.title_outline, 2.4f * s, title);

    // the hints in the bar: choosing on the left, closing on the right
    const float hy = at(0, kPanelY1 - kBarH * 0.5f - 3).y, ch = kTextHint * s * 1.15f;
    float x = at(kPanelX0 + 34, 0).x;
    x += theme::key_cap(dl, f_, kTextHint * s, ImVec2(x, hy - ch * 0.5f), using_pad_ ? "A" : "Enter") + 8 * s;
    theme::outlined_text(dl, f_, kTextHint * s, ImVec2(x, hy - kTextHint * s * 0.62f), kWhite, pal_.bar_outline, 1.6f * s, "Choose");
    const std::string close = "Close";
    const float close_w = theme::text_size(f_, kTextHint * s, close).x;
    float rx = at(kPanelX1 - 34, 0).x - close_w;
    theme::outlined_text(dl, f_, kTextHint * s, ImVec2(rx, hy - kTextHint * s * 0.62f), kWhite, pal_.bar_outline, 1.6f * s, close);
    const char* close_key = using_pad_ ? "B" : "Esc";
    const float key_w = theme::text_size(f_, kTextHint * s * 0.8f, close_key).x + kTextHint * s * 0.8f;
    rx -= 8 * s + (std::strlen(close_key) <= 1 ? ch : key_w);
    theme::key_cap(dl, f_, kTextHint * s, ImVec2(rx, hy - ch * 0.5f), close_key);
}

void SettingsUi::draw_help(ImDrawList* dl) {
    const float s = s_, ox = origin().x, oy = origin().y;
    const ImVec2 a(ox + kHelpX0 * s, oy + kHelpY0 * s), b(ox + kHelpX1 * s, oy + kHelpY1 * s);
    theme::help_box(dl, a, b, s);
    const float pad = 24 * s, wrap = b.x - a.x - 2 * pad;
    const char* about = help_.empty() ? kPages[page_].about : help_.c_str();
    float size = kTextHelp * s;
    // the text shrinks a little rather than leave the box
    for (int i = 0; i < 4; ++i) {
        const float h = theme::text_size(f_, size, about, wrap).y;
        if (h <= b.y - a.y - 2 * 18 * s) break;
        size *= 0.9f;
    }
    dl->PushClipRect(a, b, true);
    theme::text(dl, f_, size, ImVec2(a.x + pad, a.y + 18 * s), kInk, about, wrap);
    dl->PopClipRect();
}

void SettingsUi::draw_window(bool interactive) {
    ImGuiIO& io = ImGui::GetIO();
    ImGuiContext& g = *ImGui::GetCurrentContext();
    interactive_ = interactive;
    if (interactive && !was_open_) {
        was_open_ = true;
        focus_first_ = true;
        close_armed_ = false;
        dragging_ = 0;
        hover_focus_ = hover_focus_next_ = 0;
        last_cursor_ = false;
        using_pad_ = (io.BackendFlags & ImGuiBackendFlags_HasGamepad) != 0;
    }
    if (interactive) {
        if (const int wanted = std::exchange(open_page_, -1); wanted >= 0 && wanted < kPageCount) set_page(wanted);
    }

    const ImGuiViewport* vp = ImGui::GetMainViewport();
    s_ = std::clamp(std::min(vp->Size.x / kDesignW, vp->Size.y / kDesignH), 0.35f, 4.0f);
    f_ = font_ ? font_ : ImGui::GetFont();
    const float s = s_;
    // the slide: eased out as it comes up (brisk, then settling into place), so eased in as it goes down; at 0 the design's top edge is the screen's bottom edge. A sine rather
    // than a steeper curve: its fastest step is about 1.6 times the average, not 3 times, which a half-second slide shows as a lurch.
    const float eased = std::sin(slide_ * 1.5707964f);
    slide_y_ = std::round((vp->Size.y + kDesignH * s) * 0.5f * (1.0f - eased));

    // which glyphs the hints show: the last of the keyboard and the gamepad that moved the cursor
    if (static_cast<int>(g.NavInputSource) != last_nav_source_) {
        last_nav_source_ = static_cast<int>(g.NavInputSource);
        if (g.NavInputSource == ImGuiInputSource_Gamepad) using_pad_ = true;
        else if (g.NavInputSource == ImGuiInputSource_Keyboard) using_pad_ = false;
    }
    // the page buttons, and closing on the release of B or Escape (when nothing else took the press: a list, a folder being typed, a rebinding)
    bool open = true;
    auto key = [](ImGuiKey k) { return ImGui::IsKeyPressed(k, false); };
    if (interactive && idle_prev_ && !io.WantTextInput) {
        const bool pad_back = key(ImGuiKey_GamepadL1) || key(ImGuiKey_GamepadL2), pad_next = key(ImGuiKey_GamepadR1) || key(ImGuiKey_GamepadR2);
        const bool key_back = key(ImGuiKey_Q) || key(ImGuiKey_PageUp), key_next = key(ImGuiKey_E) || key(ImGuiKey_PageDown);
        if (pad_back || pad_next) using_pad_ = true;
        else if (key_back || key_next) using_pad_ = false;
        const int step = (pad_back || key_back) ? -1 : (pad_next || key_next) ? 1 : 0;
        if (step) set_page(page_ + step);
        if (key(ImGuiKey_GamepadFaceRight) || key(ImGuiKey_Escape)) close_armed_ = true;
    }
    if (interactive && close_armed_ && (ImGui::IsKeyReleased(ImGuiKey_GamepadFaceRight) || ImGui::IsKeyReleased(ImGuiKey_Escape))) {
        close_armed_ = false;
        open = false;
    }
    pal_ = theme::palette_for(kPages[page_].colour);

    const int dim = static_cast<int>(std::lround(150.0f * eased));  // the game, dimmed behind, fading with the slide
    ImGui::GetBackgroundDrawList()->AddRectFilled(vp->Pos, ImVec2(vp->Pos.x + vp->Size.x, vp->Pos.y + vp->Size.y), IM_COL32(16, 10, 28, dim));
    ImGui::SetNextWindowPos(vp->Pos);
    ImGui::SetNextWindowSize(vp->Size);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0, 0));
    ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 0.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(0, kRowGap * s));
    ImGui::PushStyleColor(ImGuiCol_NavCursor, IM_COL32(0, 0, 0, 0));  // the arrow and the bright button are the cursor
    const ImGuiWindowFlags no_inputs = interactive ? 0 : ImGuiWindowFlags_NoInputs;  // sliding away: drawn as it was, but neither the mouse nor the keys reach it
    if (ImGui::Begin("##settings", nullptr, ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoBackground | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoSavedSettings |
                                                ImGuiWindowFlags_NoScrollWithMouse | no_inputs)) {
        ImDrawList* dl = ImGui::GetWindowDrawList();
        draw_chrome(dl);

        // The restart button before the rows, its question after them. ImGui drops a pending focus request when the item that has the focus is submitted after it in another
        // window, or when another request follows: drawn after the rows, the button kept the focus through a page change once it had it (its question answered), and the
        // question's own request (its safe answer) has to come after a page's first row's.
        const float ox = origin().x, oy = origin().y;
        ImGui::SetCursorScreenPos(ImVec2(ox + (kInnerX1 - 20 - kRestartW) * s, oy + (kInnerY0 - kRestartH * 0.5f) * s));
        bool restart_hot = false;
        const bool restart_pressed = draw_restart(restart_hot);

        // the page's rows, in a child that scrolls
        ImGui::SetCursorScreenPos(ImVec2(ox + kRowsX0 * s, oy + kRowsY0 * s));
        ImGui::PushStyleVar(ImGuiStyleVar_ScrollbarSize, 12 * s);
        ImGui::PushStyleVar(ImGuiStyleVar_ScrollbarRounding, 6 * s);
        ImGui::PushStyleColor(ImGuiCol_ScrollbarBg, IM_COL32(0, 0, 0, 0));
        ImGui::PushStyleColor(ImGuiCol_ScrollbarGrab, pal_.pill);
        ImGui::PushStyleColor(ImGuiCol_ScrollbarGrabHovered, pal_.pick);
        ImGui::PushStyleColor(ImGuiCol_ScrollbarGrabActive, pal_.pick_edge);
        help_.clear();
        cursor_ = false;
        ImGui::PushID(page_);
        // flattened into the window's navigation: otherwise the list is itself one item of the window, the cursor lands on the whole list and Down only scrolls it
        if (ImGui::BeginChild("rows", ImVec2((kRowsX1 - kRowsX0) * s, (kRowsY1 - kRowsY0) * s), ImGuiChildFlags_NavFlattened, ImGuiWindowFlags_NoBackground | no_inputs)) {
            row_left_ = ImGui::GetCursorScreenPos().x;
            row_width_ = ImGui::GetContentRegionAvail().x;
            ImGui::SetCursorScreenPos(ImVec2(row_left_, ImGui::GetCursorScreenPos().y + 16 * s));
            switch (page_) {
            case 0: page_game(); break;
            case 1: page_display(); break;
            case 2: page_console(); break;
            case 3: page_audio(); break;
            case 4: page_controls(); break;
            case 5: page_enhancements(); break;
            case kModsPage: page_mods(); break;
            default: page_advanced(); break;
            }
            ImGui::Dummy(ImVec2(1.0f, 4 * s));  // room for the last button's shadow when the list scrolls to its end
            // a frame without a picked item (the focus between two items) keeps the last: the cursor does not blink
            if (!cursor_ && last_cursor_) {
                cursor_ = true;
                cursor_tip_ = last_cursor_tip_;
                cursor_small_ = last_cursor_small_;
                help_ = last_help_;
                last_cursor_ = false;
            } else {
                last_cursor_ = cursor_;
                last_cursor_tip_ = cursor_tip_;
                last_cursor_small_ = cursor_small_;
                last_help_ = help_;
            }
            if (cursor_) {  // the page arrow, smaller, pointing at the picked item from its left and bobbing towards it
                const float k = (cursor_small_ ? 0.42f : 0.6f) * s, bob = 4.0f * s * (0.5f + 0.5f * std::sin(static_cast<float>(ImGui::GetTime()) * 7.0f));
                theme::side_arrow(ImGui::GetWindowDrawList(), ImVec2(cursor_tip_.x - theme::kSideArrowReach * k - bob, cursor_tip_.y), k, false, true);
            }
        }
        ImGui::EndChild();
        ImGui::PopID();
        ImGui::PopStyleColor(4);
        ImGui::PopStyleVar(2);
        hover_focus_ = std::exchange(hover_focus_next_, 0);
        if (restart_hot) help_ = "Restart the game with your current settings. Save your progress first.";
        restart_question(restart_pressed);
        draw_help(dl);
    }
    ImGui::End();
    ImGui::PopStyleColor();
    ImGui::PopStyleVar(3);
    idle_prev_ = !ImGui::IsPopupOpen(nullptr, ImGuiPopupFlags_AnyPopupId) && !ImGui::IsAnyItemActive() && !capture_active_.load();
    if (!open) set_open(false);
}

bool SettingsUi::draw() {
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
    // the slide, by the time since the last pass. A slide from rest starts with a frame where it was: the pass before may be a game frame (33 ms) old, and counting that would
    // jump the window ahead of the steps after it, which the display paces at every refresh. (At most 50 ms a frame: a stalled pass slows the slide rather than skip it.)
    const bool open = is_open();
    const float seconds = slide_moving_ ? std::min(ImGui::GetIO().DeltaTime, 0.05f) : 0.0f;
    const float step = slide_seconds_ > 0 ? seconds / slide_seconds_ : 1.0f;
    slide_ = std::clamp(slide_ + (open ? step : -step), 0.0f, 1.0f);
    slide_moving_ = open ? slide_ < 1 : slide_ > 0;
    on_screen_.store(slide_ > 0, std::memory_order_relaxed);
    take_folder_answer();  // also while the window is closed: an open folder dialog still answers
    if (!open && was_open_) {  // closed: what was in progress ends here (a list or a question closes), and the window slides away as it was
        was_open_ = false;
        close_armed_ = false;
        dragging_ = 0;
        hover_focus_ = hover_focus_next_ = 0;
        ImGuiContext& g = *ImGui::GetCurrentContext();
        if (g.OpenPopupStack.Size > 0) ImGui::ClosePopupToLevel(0, true);
        ImGui::ClearActiveID();
    }
    if (slide_ > 0) draw_window(open);
    return slide_moving_;
}

}  // namespace ttyd
