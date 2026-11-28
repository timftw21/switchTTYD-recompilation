#pragma once
// The window side of play (DESIGN.txt sections 3, 5 and 8, step 5; ttyd only): the SDL3 window, its events, the keyboard and gamepads as the game's controller, the audio device and the
// overlay, wired to the run that `run_game` (system/boot.h, PlayHost) starts. Written for the first GPU session and never run.
//
//   main thread (the coordinator's 5 ms loop calls pump): SDL events, the controller state, the settings the overlay changed (applied, then saved at most twice a second), the statistics
//   display thread (display.h): the swap chain, the game's picture, Dear ImGui and the settings window
//   audio thread (SDL's): audio_output.cpp's callback, fed by the ring the SDK renderer's thread fills
//
// Keys: F1 or the gamepad's Guide button opens and closes the settings window; while it is open the game's controller is released. Closing the window ends the run.

#include <SDL3/SDL.h>

#include <chrono>
#include <map>
#include <memory>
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

    // PlayHost
    std::vector<std::string> instance_extensions() override;
    void graphics_ready() override;
    void game_starting() override;
    bool pump() override;
    void stopping(JsonWriter& report) override;

private:
    void poll_events(bool& keep_running);
    void update_controller();
    void apply_settings(const Settings& settings);
    void rebuild_bindings();
    void update_diagnostics();
    void handle_capture(const SDL_Event& event);

    Settings settings_;
    fs::path settings_path_;
    u32 supported_languages_;
    std::vector<SettingsNote> notes_;
    SDL_Window* window_ = nullptr;
    std::unique_ptr<Display> display_;
    std::unique_ptr<SettingsUi> ui_;
    std::unique_ptr<AudioOutput> audio_;
    std::string audio_note_;  // why there is no sound, when there is none

    std::map<SDL_JoystickID, SDL_Gamepad*> pads_;
    std::vector<std::string> key_names_;  // "key:<name>" by scancode, built once
    std::vector<BindingEntry> keyboard_entries_, gamepad_entries_;
    std::vector<InputBinding> keyboard_, gamepad_;
    HostInput last_input_;
    bool controller_sent_ = false;
    bool docked_ = true;

    bool dirty_ = false;
    std::chrono::steady_clock::time_point last_save_{}, last_diagnostics_{};
    u64 pumps_ = 0, events_ = 0;
    bool stopped_ = false;
};

}  // namespace ttyd
