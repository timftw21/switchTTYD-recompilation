#pragma once
// The window side of play (DESIGN.txt sections 3, 5 and 8, step 5; ttyd only): the SDL3 window, its events, the keyboard and gamepads as the game's controller, the audio device and the
// overlay, wired to the run that `run_game` (system/boot.h, PlayHost) starts. Written for the first GPU session and never run.
//
//   main thread (the coordinator's 5 ms loop calls pump): SDL events, the controller state, the settings the overlay changed (applied, then saved at most twice a second), the statistics
//   display thread (display.h): the swap chain, the game's picture, Dear ImGui and the settings window
//   audio thread (SDL's): audio_output.cpp's callback, fed by the ring the SDK renderer's thread fills
//
// Keys: F1 or the gamepad's Guide button opens and closes the settings window; while it is open the game's controller is released. Closing the window ends the run.
// The mouse cursor hides over the window after 3 still seconds and shows when the mouse moves; with Mute on focus loss the game is silent while another window is in front.
// Debugging (written to data/local/debug, the progress shown bottom left): F9 captures the next frame whole (graphics/vk_framecap.h; the pixel under the mouse is followed through
// it), Shift+F9 also keeps a preview of what each command changed; F10 starts a 5-second performance capture (diagnostics/perf.h) and ends it early when pressed again.

#include <SDL3/SDL.h>

#include <atomic>
#include <chrono>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <vector>

#include "system/boot.h"
#include "system/settings.h"
#include "ui/audio_output.h"
#include "ui/display.h"
#include "ui/settings_ui.h"

namespace ttyd {

class PlayHostImpl final : public PlayHost {
public:
    PlayHostImpl(Settings settings, fs::path settings_path, u32 supported_languages, std::vector<SettingsNote> notes);
    ~PlayHostImpl() override;

    // SDL's video, gamepad and event systems and the window (before the run starts, on the main thread). False with the reason.
    bool init_window(std::string& error);
    // The refresh rate of the display the window is on, in Hz (the mode's exact rational rate when it gives one: 143.981...), or 0 when SDL does not know it. After init_window.
    double display_refresh_hz() const;

    // A scripted session (`ttyd --script <file>`, a test aid, not in the usage text): lines "<seconds> <command> ..." from the first pump on, run on the main thread:
    //   set display.fullscreen|display.vsync|audio.mute true|false      set display.scaling fit|integer|stretch      set display.filter linear|nearest
    //   set enhancements.original true|false      set enhancements.anti_aliasing off|fxaa|smaa_low|smaa_medium|smaa_high|smaa_ultra
    //   set display.window <w>x<h>      set audio.volume <0 to 1>      ui open|close      ui page <0 to 7>      capture keyboard|gamepad <target>      mark <label>      note <text>      quit
    //   debug frame [deep] [<u>,<v>]   a frame capture (as F9; the probe at that fraction of the picture)      debug perf [<frames>]   a performance capture (as F10)
    //   ui restart   the settings window asks Restart the game? (as choosing Restart game)      restart   restarts at once (as answering yes); a restarted process skips it, so a session restarts once
    //   ui folder game|keys   chooses the Game files or Keys row (the system's folder dialog opens)      folder <path>|cancel   answers the open choice as the dialog would
    // `set` edits the settings window's working copy and is taken and applied as a widget's edit is; `capture` starts the rebinding the Rebind button starts (the next key goes to it).
    // `mark` writes the display's and the audio's numbers since the last mark. Every step is logged to stderr and listed in the run's report. False with the reason for a bad file.
    bool set_script(const fs::path& path, std::string& error);
    // Where the debug captures go (data/local/debug).
    void set_debug_root(fs::path root) { debug_root_ = std::move(root); }
    void set_romfs_root(fs::path root) { romfs_root_ = std::move(root); }  // where the settings window finds the game's font
    void set_install_root(fs::path root) { install_root_ = std::move(root); }  // ttyd's folder, absolute: what the settings' relative folders are relative to

    // PlayHost
    std::vector<std::string> instance_extensions() override;
    void graphics_ready() override;
    bool shader_progress(u32 done, u32 total) override;
    void game_starting() override;
    bool pump() override;
    bool pump_closing() override;
    void stopping(JsonWriter& report) override;
    bool restarting() const override { return restart_.load(std::memory_order_acquire); }
    // Restart game: the settings window's Restart game (or the script's `restart`) ends the run as closing the window does, the settings saved, and here, once the run report is written,
    // ttyd starts again with its command line (without --no-mods) and working folder. On Windows a pending code mod runs the build between the two processes.
    void exiting() override;

private:
    // A worker can end the run during a pump. Finish that pump and exclude later ones
    // before shutdown touches the window's state or closes the game's audio stream.
    std::mutex pump_lock_;
    bool stopped_ = false;
    std::atomic<bool> restart_{false};
    bool save_imported_ = false;  // a Switch save has replaced the committed one: nothing of this session's save may follow
    bool closing_ = false;        // pump_closing: a save is finishing before the run ends
    bool size_pending_ = false;   // a window size was chosen in fullscreen: applied on leaving it
    void poll_events(bool& keep_running);
    void open_gamepad(SDL_JoystickID id);
    void update_controller();
    void update_rumble();
    void send_rumble(NpadRumble rumble);
    void apply_settings(const Settings& settings);
    void rebuild_bindings();
    void update_diagnostics();
    void handle_capture(const SDL_Event& event);
    // The debug captures (F9, Shift+F9, F10, and the script's `debug` steps): the text of the request's context, and the toasts of their progress.
    std::string request_frame_capture(bool deep, const char* trigger);
    std::string request_perf_capture(u32 frames, const char* trigger);
    std::string capture_context() const;
    void update_toasts();
    // The commits of the game's save that have failed so far. A new one raises a toast: the game itself shows the save as done.
    void note_save_failures(u64 failures);
    u64 save_failures_ = 0;
    std::chrono::steady_clock::time_point save_failure_until_{};
    fs::path debug_root_ = "data/local/debug";
    fs::path romfs_root_ = "data/local/romfs";
    fs::path install_root_;
    // The settings window's folder dialog (SDL's, opened on this thread; it answers from any thread, maybe after the run has ended): its way back to the window, cleared before
    // the window goes, so that a late answer goes nowhere.
    struct FolderLink {
        std::mutex lock;
        SettingsUi* ui = nullptr;
    };
    std::shared_ptr<FolderLink> folder_link_ = std::make_shared<FolderLink>();
    void open_folder_dialog(const std::string& start);
    static void SDLCALL folder_chosen(void* userdata, const char* const* list, int filter);
    double script_probe_[2] = {-1, -1};  // a script's probe for its `debug frame` step
    std::string capture_note_;  // the last answer to a request (shown with the toasts for a few seconds)
    std::chrono::steady_clock::time_point capture_note_until_{}, last_toasts_{};

    Settings settings_;
    fs::path settings_path_;
    u32 supported_languages_;
    std::vector<SettingsNote> notes_;
    SDL_Window* window_ = nullptr;
    std::unique_ptr<Display> display_;
    std::unique_ptr<SettingsUi> ui_;
    std::unique_ptr<AudioOutput> audio_;
    std::string audio_note_;  // why there is no sound, when there is none
    bool audio_open_failed_ = false;  // the output could not be opened for the game's format: not tried again
    void open_audio_for_game();       // the main thread's loop: opens the output for the format the game's renderer mixes (the first quantum names it)

    std::map<SDL_JoystickID, SDL_Gamepad*> pads_;
    NpadRumble last_rumble_;
    std::chrono::steady_clock::time_point refresh_rumble_{};
    std::string rumble_error_;
    std::vector<std::string> key_names_;  // "key:<name>" by scancode, built once
    std::vector<BindingEntry> keyboard_entries_, gamepad_entries_;
    std::vector<InputBinding> keyboard_, gamepad_;
    HostInput last_input_;
    bool controller_sent_ = false;
    bool docked_ = true;
    bool focused_ = true;  // the window has the keyboard focus (SDL's focus events): Mute on focus loss silences the game while it does not
    std::chrono::steady_clock::time_point last_mouse_ = std::chrono::steady_clock::now();  // the mouse's last movement, button or wheel: the cursor hides after a few still seconds
    bool cursor_hidden_ = false;  // pump hid the cursor (SDL_HideCursor, on the main thread)

    struct ScriptStep {
        double at = 0;
        std::string text;
    };
    std::vector<ScriptStep> script_;
    size_t script_next_ = 0;
    bool script_started_ = false, script_quit_ = false;
    std::chrono::steady_clock::time_point script_t0_{};
    std::vector<std::string> script_log_;
    void run_script();
    std::string run_script_step(const std::string& text);

    bool dirty_ = false;
    bool save_failed_ = false;
    std::chrono::steady_clock::time_point last_save_{}, last_diagnostics_{};
    u64 pumps_ = 0, events_ = 0;
};

#ifdef _WIN32
// A command line without its --no-mods: what Restart game starts ttyd with (the player has seen the Mods page, so what is on there loads).
std::wstring without_no_mods(std::wstring line);
#endif

}  // namespace ttyd
