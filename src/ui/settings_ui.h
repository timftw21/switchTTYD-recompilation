#pragma once
// The settings window (DESIGN.txt section 8, step 5; ttyd only): a Dear ImGui overlay over the settings model (src/system/settings.h). It runs on the display thread (display.h) between
// ImGui's NewFrame and Render, so it only edits the model's working copy and says what changed; the main thread takes the changes (take_changes), applies them (window size,
// fullscreen, volume, display options) and saves the file. The overlay is opened and closed with F1 or the gamepad's Guide button (the host's event loop), and while it is open the
// game's controller is released. The window slides up from below the screen as it opens and back down as it closes (half a second each way); while it slides away it is drawn
// but takes no input, and the game has its controller back.
//
// It looks like the game's pause menus (settings_theme.h, in the game's own font when the game files have it: game_font.h): a coloured tab per page over a patterned paper panel in
// that colour, the page's settings as capsule buttons with grey value boxes beside them, an arrow at the picked one, a white help box saying what it does, and button hints.
// Pages: Game files, Display, Console (docked or handheld, language), Audio, Controls (rebinding), Enhancements, Mods and Advanced (the
// gear tab: diagnostics, the file's notes, the live statistics and Restore all defaults). The restart button beside the page title shows when changes need a restart.
//
// Navigation: the mouse; the arrow keys or the D-pad move between settings, Left and Right change the picked one, Enter or A chooses (opens a list, opens the folder dialog, starts a rebinding);
// Q and E, Page Up and Page Down, or the shoulder buttons (L, R, ZL, ZR) change the page; Escape or B closes the window (on release, so the game never sees the press).
//
// Rebinding: choosing a binding's key asks the host for the next key, gamepad button or axis (the host's event loop, which sees SDL's names, answers with deliver_capture); Escape cancels.
//
// Folders (Game files, Keys): each box shows the folder ttyd reads, as a full path (a relative setting is relative to ttyd's folder; an empty Keys is the Keys folder inside the
// game files folder). Choosing one asks the host for the system's folder dialog (take_folder_request, on the main thread); its answer comes back through deliver_folder.

#include <atomic>
#include <functional>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "system/save_tree.h"
#include "system/settings.h"
#include "ui/settings_theme.h"

namespace ttyd {

// The Enhancements page's labels (the UI self-test checks them): a frame rate ("60 FPS"), the Resolution choices of a play mode ("2x (2160p)" docked), and which of them a saved
// resolution setting shows as.
std::string frame_rate_label(u32 rate);
std::vector<std::string> resolution_choice_labels(bool docked);
int resolution_choice(u32 setting, bool docked);

class SettingsUi {
public:
    SettingsUi(const Settings& initial, u32 supported_languages, std::vector<std::string> audio_devices, std::vector<SettingsNote> load_notes);

    // The main thread, before the overlay starts: the game's font (load_game_ui_font), handed to ImGui by setup_fonts. Without it the window uses ImGui's own font.
    void set_font_data(std::vector<u8> font) { font_data_ = std::move(font); }
    // Right after the overlay's ImGui context is made (Display::init_imgui): ImGui's own font first (the statistics and the toasts), then the game's.
    void setup_fonts();

    // The display thread. True while the window slides: the display then draws it at every refresh.
    bool draw();
    // Any thread.
    bool is_open() const { return open_.load(std::memory_order_relaxed); }
    void set_open(bool open) { open_.store(open, std::memory_order_relaxed); }
    void toggle() { set_open(!is_open()); }
    // Open, or still sliding away after closing: the display keeps drawing the overlay until it has left the screen.
    bool is_visible() const { return is_open() || on_screen_.load(std::memory_order_relaxed); }
    // How long the window takes to slide in or out; 0 shows and hides it at once (the self-test, which clicks at fixed places).
    void set_slide_seconds(float seconds) { slide_seconds_ = seconds; }
    // Selects a page on the next frame (0 Game files, 1 Display, 2 Console, 3 Audio, 4 Controls, 5 Enhancements, 6 Mods, 7 Advanced): the headless UI self-test visits each of them.
    void open_page(int page) { open_page_ = page; }
    static constexpr int kPageCount = 8;
    static constexpr int kModsPage = 6;
    // True while a rebinding waits for a key or pad input: the host's event loop then hands the next one to deliver_capture instead of to the game.
    bool capturing() const { return capture_active_.load(std::memory_order_relaxed); }
    void deliver_capture(const std::string& source);  // "key:W", "pad:south", "axis:leftx-"; an empty string cancels
    // The folders: what a relative folder setting is relative to (ttyd's folder; before the first draw). The main thread takes a choice's request (true once per choice, with the
    // folder the dialog starts in) and opens the dialog; its answer arrives from any thread: the folder, or empty when cancelled or failed.
    void set_install_root(const fs::path& root);
    bool take_folder_request(std::string& start);
    void deliver_folder(const std::string& folder);
    // The host sets the active save location before the first frame. An
    // import is a one-time action, never part of the saved settings.
    void set_save_destination(const fs::path& path, u64 capacity);
    std::optional<SwitchSave> take_save_import();
    void save_import_failed(std::string message);
    // The scripted session: chooses the Game files folder or the Keys folder's row, as the player does (the host then opens the dialog). False while a dialog is open.
    bool script_choose_folder(bool keys);
    // The scripted session (`ttyd --script`, a test aid): `edit` changes the working copy as a widget would and the change is taken like one; `script_capture` starts the rebinding
    // of the keyboard binding with `target` (the first one) as choosing its key does, so that the host's capture path and the UI's answer to it run for real. False when there is none.
    void script_edit(const std::function<void(Settings&)>& edit);
    bool script_capture(const std::string& target, bool gamepad);
    // The settings as they are now, and whether the player changed anything since the last call (the host applies and saves them).
    bool take_changes(Settings& out);
    // A confirmed restart is taken here by the host, which saves the settings and starts the game again (play_host.h). Any thread.
    bool take_restart() { return restart_requested_.exchange(false, std::memory_order_acq_rel); }
    // The scripted session and the self-test: opens the window on the Advanced page with the question asked, as choosing Restart game does.
    void ask_restart();
    Settings current() const;
    // Text lines for the Advanced page and the corner overlay (the host fills them from the display's and the audio's statistics).
    void set_diagnostics(std::vector<std::string> lines);
    // Short notices shown over the picture whether or not the window is open (the debug captures' progress: F9, F10).
    void set_toasts(std::vector<std::string> lines);

private:
    struct RowRects {
        ImVec2 pill_a, pill_b, box_a, box_b;
    };

    // the window
    void draw_window(bool interactive);  // not interactive: sliding away after closing
    void set_page(int page);
    void draw_chrome(ImDrawList* dl);  // tabs, arrows, panel, title, hint bar
    bool draw_restart(bool& hot);    // the button: true when chosen; `hot` while the mouse is on it or it has the focus (the help box shows its help)
    void restart_question(bool ask);  // Restart the game? (asked when `ask` or ask_restart), after the page's rows
    void draw_help(ImDrawList* dl);
    // the pages
    void page_game();
    void page_display();
    void page_console();
    void page_audio();
    void page_controls();
    void page_enhancements();
    void page_mods();
    void page_advanced();
    // the rows of a page, top to bottom
    RowRects row_rects() const;
    void end_row(const RowRects& r);
    bool focus_here();  // the first row after the window opens or the page changes takes the focus
    bool pick(const char* help, ImVec2 cursor_tip, bool small_cursor = false);  // small: an item beside another (a binding's key, its remove button)
    bool row_choice(const char* id, const char* label, const char* help, int& index, std::span<const std::string> options);
    bool row_toggle(const char* id, const char* label, const char* help, bool& value);
    void row_folder(const char* id, const char* label, const char* help, bool keys);
    std::string folder_path(bool keys) const;                               // the folder ttyd reads for the setting, as a full path for the screen
    std::string folder_setting(const std::string& chosen, bool keys) const;  // what a chosen folder is saved as
    void take_folder_answer();                                             // a dialog's answer into the working copy
    bool row_volume(const char* id, const char* label, const char* help, float& volume);
    bool row_button(const char* id, const char* label, const char* help, float width = 420.0f);
    void row_section(const char* label);
    void row_lines(const std::vector<std::string>& lines, const char* empty);
    void row_restore(const char* section);
    // A question in a small window over the page, with the safe answer (`no`) picked first: true in the frame the player chose `yes`. Called each frame after ImGui::OpenPopup(id).
    bool confirm_popup(const char* id, const char* text, const char* yes, const char* no);
    std::string restart_pending() const;  // changed settings that take effect at the next start, across all pages
    // Choices side by side as buttons, the selected one in the page's colour and the others grey; choosing one selects it. When the row is the page's first, the selected one
    // takes the focus as the page opens. True when the selection changed.
    bool row_switch(const char* id, std::span<const char* const> labels, std::span<const char* const> helps, int& index);
    void bindings(std::vector<BindingEntry>& list, bool gamepad);
    bool list_popup(const char* id, ImVec2 at, float width, int& index, std::span<const std::string> options);
    bool small_pill(const char* id, const char* label, ImVec2 size, const theme::Palette& palette);
    void push_font(float pixels);
    ImVec2 origin() const;  // the top left of the 1280x720 design on the screen, this frame (centred, lowered by the slide)
    void mark_changed() { changed_ = true; }

    mutable std::mutex lock_;
    Settings working_;
    const Settings started_;  // the settings the game started with (those read only at start need a restart when they differ: restart_pending)
    std::atomic<bool> restart_requested_{false};  // the player answered yes to Restart game
    bool ask_restart_ = false;                    // ask_restart: ask on the Advanced page's next frame
    u32 supported_languages_;
    std::vector<std::string> languages_, devices_;
    std::vector<std::string> language_labels_, device_labels_, frame_rate_labels_;
    std::vector<SettingsNote> notes_;
    std::vector<std::string> diagnostics_;
    std::vector<std::string> toasts_;
    bool changed_ = false;
    std::atomic<bool> open_{false};
    std::atomic<bool> on_screen_{false};  // any of the window on the screen (still true while it slides away after closing)
    int open_page_ = -1;
    // the slide: 0 off the screen, 1 in place (the display thread's)
    float slide_ = 0, slide_seconds_ = 0.5f, slide_y_ = 0;
    bool slide_moving_ = false;  // the last frame moved it: a slide that starts from rest does not count the time since the frame before
    bool controls_gamepad_ = false;  // the Controls page shows the gamepad's bindings (Keyboard and Gamepad at its top choose)
    enum class Folder { None, Game, Keys, Mod, Save };
    bool choose_folder(Folder kind, std::string start);
    fs::path install_root_;
    Folder folder_row_ = Folder::None;
    bool folder_asked_ = false, folder_answered_ = false;
    std::string folder_start_, folder_answer_;
    SaveTreePaths save_destination_;
    u64 save_capacity_ = 0;
    std::optional<SwitchSave> picked_save_, save_import_;
    std::string save_error_;
    bool ask_import_ = false;
    ModEntry picked_mod_;
    int focus_mod_ = -1;  // bring this mod into view the next time the list is drawn
    // the rebinding in progress
    std::atomic<bool> capture_active_{false};
    bool capture_gamepad_ = false;
    int capture_row_ = -1;
    std::string capture_result_;
    bool capture_has_result_ = false;

    // the font
    std::vector<u8> font_data_;
    ImFont* font_ = nullptr;  // the game's, once setup_fonts added it
    // the window's state between frames
    int page_ = 0;
    bool was_open_ = false, focus_first_ = true, using_pad_ = false;
    bool idle_prev_ = true, close_armed_ = false;
    ImGuiID hover_focus_ = 0, hover_focus_next_ = 0;  // the item the mouse moved onto, which takes the focus in the next frame (pick)
    ImGuiID dragging_ = 0;
    int last_nav_source_ = -1;
    // this frame's look and what the rows found
    ImFont* f_ = nullptr;
    float s_ = 1.0f;
    theme::Palette pal_{};
    bool interactive_ = true;  // false while sliding away: the rows ignore Left and Right
    float row_left_ = 0, row_width_ = 0;
    std::string help_, last_help_;
    bool cursor_ = false, last_cursor_ = false, cursor_small_ = false, last_cursor_small_ = false;
    ImVec2 cursor_tip_{}, last_cursor_tip_{};
};

}  // namespace ttyd
