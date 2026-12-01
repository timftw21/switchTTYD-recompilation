#pragma once
// The settings window (DESIGN.txt section 8, step 5; ttyd only): a Dear ImGui overlay over the settings model (src/system/settings.h). It runs on the display thread (display.h) between
// ImGui's NewFrame and Render, so it only edits the model's working copy and says what changed; the main thread takes the changes (take_changes), applies them (window size,
// fullscreen, volume, display options) and saves the file. Keyboard, mouse and gamepad navigation come from ImGui's own (arrow keys and Tab, the mouse, the D-pad and face buttons);
// the overlay is opened and closed with F1 or the gamepad's Guide button (the host's event loop), and while it is open the game's controller is released.
//
// Pages: Game files, Display, Console (docked or handheld, language), Audio, Controls (rebinding), Enhancements (the Original switch, the frame rate) and Advanced (diagnostics, the file's notes, the
// live statistics). Each page has Restore defaults, and the footer has Restore all defaults. A setting that the running game reads only at start (game files, console mode and
// language, the validation layer) says so beside it.
//
// Rebinding: "Rebind" asks the host for the next key, gamepad button or axis (the host's event loop, which sees SDL's names, answers with deliver_capture); Escape cancels.

#include <atomic>
#include <functional>
#include <mutex>
#include <string>
#include <vector>

#include "system/settings.h"

namespace ttyd {

class SettingsUi {
public:
    SettingsUi(const Settings& initial, u32 supported_languages, std::vector<std::string> audio_devices, std::vector<SettingsNote> load_notes);

    // The display thread.
    void draw();
    // Any thread.
    bool is_open() const { return open_.load(std::memory_order_relaxed); }
    void set_open(bool open) { open_.store(open, std::memory_order_relaxed); }
    void toggle() { set_open(!is_open()); }
    // Selects a page on the next frame (0 Game files, 1 Display, 2 Console, 3 Audio, 4 Controls, 5 Enhancements, 6 Advanced): the headless UI self-test visits each of them.
    void open_page(int page) { open_page_ = page; }
    static constexpr int kPageCount = 7;
    // True while a rebinding waits for a key or pad input: the host's event loop then hands the next one to deliver_capture instead of to the game.
    bool capturing() const { return capture_active_.load(std::memory_order_relaxed); }
    void deliver_capture(const std::string& source);  // "key:W", "pad:south", "axis:leftx-"; an empty string cancels
    // The scripted session (`ttyd --script`, a test aid): `edit` changes the working copy as a widget would and the change is taken like one; `script_capture` starts the rebinding
    // of the keyboard binding with `target` (the first one) as the Rebind button does, so that the host's capture path and the UI's answer to it run for real. False when there is none.
    void script_edit(const std::function<void(Settings&)>& edit);
    bool script_capture(const std::string& target, bool gamepad);
    // The settings as they are now, and whether the player changed anything since the last call (the host applies and saves them).
    bool take_changes(Settings& out);
    Settings current() const;
    // Text lines for the Advanced page and the corner overlay (the host fills them from the display's and the audio's statistics).
    void set_diagnostics(std::vector<std::string> lines);
    // Short notices shown over the picture whether or not the window is open (the debug captures' progress: F9, F10).
    void set_toasts(std::vector<std::string> lines);
    // The player pressed "Close" or the host asked to: whether a window-size or fullscreen change is waiting is the host's to see in take_changes.

private:
    void page_game();
    void page_display();
    void page_console();
    void page_audio();
    void page_controls();
    void page_enhancements();
    void page_advanced();
    void restore_button(const char* section);
    void bindings_table(const char* title, std::vector<BindingEntry>& list, bool gamepad);
    void mark_changed() { changed_ = true; }

    mutable std::mutex lock_;
    Settings working_;
    u32 started_frame_rate_;  // the frame rate in effect when the game started (the setting is read at start: a different one needs a restart)
    u32 supported_languages_;
    std::vector<std::string> languages_, devices_;
    std::vector<SettingsNote> notes_;
    std::vector<std::string> diagnostics_;
    std::vector<std::string> toasts_;
    bool changed_ = false;
    std::atomic<bool> open_{false};
    // the rebinding in progress
    std::atomic<bool> capture_active_{false};
    bool capture_gamepad_ = false;
    int capture_row_ = -1;
    std::string capture_result_;
    bool capture_has_result_ = false;
    // a window size being typed (applied with its button)
    int pending_width_ = 0, pending_height_ = 0;
    int open_page_ = -1;
};

}  // namespace ttyd
