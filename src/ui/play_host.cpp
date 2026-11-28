#include "ui/play_host.h"

#include <SDL3/SDL_vulkan.h>

#include <algorithm>
#include <cmath>
#include <format>
#include <print>

#include "system/platform_state.h"

namespace ttyd {

namespace {

const char* pad_button_name(SDL_GamepadButton button) {
    switch (button) {
        case SDL_GAMEPAD_BUTTON_SOUTH: return "south";
        case SDL_GAMEPAD_BUTTON_EAST: return "east";
        case SDL_GAMEPAD_BUTTON_WEST: return "west";
        case SDL_GAMEPAD_BUTTON_NORTH: return "north";
        case SDL_GAMEPAD_BUTTON_BACK: return "back";
        case SDL_GAMEPAD_BUTTON_START: return "start";
        case SDL_GAMEPAD_BUTTON_LEFT_STICK: return "left_stick";
        case SDL_GAMEPAD_BUTTON_RIGHT_STICK: return "right_stick";
        case SDL_GAMEPAD_BUTTON_LEFT_SHOULDER: return "left_shoulder";
        case SDL_GAMEPAD_BUTTON_RIGHT_SHOULDER: return "right_shoulder";
        case SDL_GAMEPAD_BUTTON_DPAD_UP: return "dpad_up";
        case SDL_GAMEPAD_BUTTON_DPAD_DOWN: return "dpad_down";
        case SDL_GAMEPAD_BUTTON_DPAD_LEFT: return "dpad_left";
        case SDL_GAMEPAD_BUTTON_DPAD_RIGHT: return "dpad_right";
        default: return nullptr;  // the Guide button opens the settings; the rest the game has no use for
    }
}

const char* pad_axis_name(SDL_GamepadAxis axis) {
    switch (axis) {
        case SDL_GAMEPAD_AXIS_LEFTX: return "leftx";
        case SDL_GAMEPAD_AXIS_LEFTY: return "lefty";
        case SDL_GAMEPAD_AXIS_RIGHTX: return "rightx";
        case SDL_GAMEPAD_AXIS_RIGHTY: return "righty";
        case SDL_GAMEPAD_AXIS_LEFT_TRIGGER: return "lefttrigger";
        case SDL_GAMEPAD_AXIS_RIGHT_TRIGGER: return "righttrigger";
        default: return nullptr;
    }
}

constexpr SDL_GamepadButton kPadButtons[] = {SDL_GAMEPAD_BUTTON_SOUTH,        SDL_GAMEPAD_BUTTON_EAST,       SDL_GAMEPAD_BUTTON_WEST,       SDL_GAMEPAD_BUTTON_NORTH,
                                             SDL_GAMEPAD_BUTTON_BACK,         SDL_GAMEPAD_BUTTON_START,      SDL_GAMEPAD_BUTTON_LEFT_STICK, SDL_GAMEPAD_BUTTON_RIGHT_STICK,
                                             SDL_GAMEPAD_BUTTON_LEFT_SHOULDER, SDL_GAMEPAD_BUTTON_RIGHT_SHOULDER, SDL_GAMEPAD_BUTTON_DPAD_UP, SDL_GAMEPAD_BUTTON_DPAD_DOWN,
                                             SDL_GAMEPAD_BUTTON_DPAD_LEFT,    SDL_GAMEPAD_BUTTON_DPAD_RIGHT};
constexpr SDL_GamepadAxis kPadAxes[] = {SDL_GAMEPAD_AXIS_LEFTX, SDL_GAMEPAD_AXIS_LEFTY, SDL_GAMEPAD_AXIS_RIGHTX, SDL_GAMEPAD_AXIS_RIGHTY, SDL_GAMEPAD_AXIS_LEFT_TRIGGER, SDL_GAMEPAD_AXIS_RIGHT_TRIGGER};

}  // namespace

PlayHostImpl::PlayHostImpl(Settings settings, fs::path settings_path, u32 supported_languages, std::vector<SettingsNote> notes)
    : settings_(std::move(settings)), settings_path_(std::move(settings_path)), supported_languages_(supported_languages), notes_(std::move(notes)) {
    docked_ = settings_.platform.docked;
    rebuild_bindings();
}

PlayHostImpl::~PlayHostImpl() {
    audio_set_output(nullptr, nullptr);
    display_.reset();  // stops its thread first
    audio_.reset();
    for (auto& [id, pad] : pads_) SDL_CloseGamepad(pad);
    if (window_) SDL_DestroyWindow(window_);
    SDL_Quit();
}

void PlayHostImpl::rebuild_bindings() {
    keyboard_entries_ = settings_.input.keyboard;
    gamepad_entries_ = settings_.input.gamepad;
    keyboard_ = settings_input_bindings(keyboard_entries_);  // the strings are the entries': kept alive beside the lists
    gamepad_ = settings_input_bindings(gamepad_entries_);
}

bool PlayHostImpl::init_window(std::string& error) {
    if (!SDL_Init(SDL_INIT_VIDEO | SDL_INIT_GAMEPAD | SDL_INIT_EVENTS)) {
        error = std::format("SDL_Init: {}", SDL_GetError());
        return false;
    }
    if (!SDL_Vulkan_LoadLibrary(nullptr)) {
        error = std::format("SDL_Vulkan_LoadLibrary: {}", SDL_GetError());
        return false;
    }
    window_ = SDL_CreateWindow("Paper Mario: The Thousand-Year Door", static_cast<int>(settings_.display.window_width), static_cast<int>(settings_.display.window_height),
                               SDL_WINDOW_VULKAN | SDL_WINDOW_RESIZABLE | SDL_WINDOW_HIGH_PIXEL_DENSITY);
    if (!window_) {
        error = std::format("SDL_CreateWindow: {}", SDL_GetError());
        return false;
    }
    if (settings_.display.fullscreen) SDL_SetWindowFullscreen(window_, true);
    key_names_.assign(SDL_SCANCODE_COUNT, std::string());
    for (int sc = 0; sc < SDL_SCANCODE_COUNT; ++sc) {
        const char* name = SDL_GetScancodeName(static_cast<SDL_Scancode>(sc));
        if (name && *name) key_names_[static_cast<size_t>(sc)] = std::string("key:") + name;
    }
    int count = 0;
    if (SDL_JoystickID* ids = SDL_GetGamepads(&count)) {
        for (int i = 0; i < count; ++i)
            if (SDL_Gamepad* pad = SDL_OpenGamepad(ids[i])) pads_[ids[i]] = pad;
        SDL_free(ids);
    }
    return true;
}

std::vector<std::string> PlayHostImpl::instance_extensions() {
    std::vector<std::string> names;
    Uint32 count = 0;
    if (const char* const* list = SDL_Vulkan_GetInstanceExtensions(&count))
        for (Uint32 i = 0; i < count; ++i) names.emplace_back(list[i]);
    return names;
}

void PlayHostImpl::graphics_ready() {
    display_ = std::make_unique<Display>(window_);
    std::string error;
    if (!display_->create({settings_.display.scaling, settings_.display.filter, settings_.display.vsync}, error)) fail("the window's picture: {}", error);
    ui_ = std::make_unique<SettingsUi>(settings_, supported_languages_, AudioOutput::playback_devices(), notes_);
    display_->set_overlay([ui = ui_.get()] { ui->draw(); });
    display_->start();  // sets the hook: from here every flip of the game's window reaches the display thread
}

void PlayHostImpl::game_starting() {
    audio_ = std::make_unique<AudioOutput>();
    AudioOutputConfig config;
    config.volume = settings_.audio.volume;
    config.mute = settings_.audio.mute;
    config.device = settings_.audio.device;
    std::string error;
    if (audio_->open(config, error)) {
        audio_set_output(&AudioOutput::sink, audio_.get());  // before the guest starts: the renderer's thread reads the pointer without a lock
    } else {
        audio_note_ = error;
        std::println(stderr, "play: no sound ({})", error);
        audio_.reset();
    }
    last_save_ = last_diagnostics_ = std::chrono::steady_clock::now();
}

// ---- the main thread's loop ----------------------------------------------------------------------------------------------------------------------------

void PlayHostImpl::handle_capture(const SDL_Event& event) {
    if (event.type == SDL_EVENT_KEY_DOWN) {
        if (event.key.scancode == SDL_SCANCODE_ESCAPE) ui_->deliver_capture({});
        else if (event.key.scancode < SDL_SCANCODE_COUNT && !key_names_[event.key.scancode].empty()) ui_->deliver_capture(key_names_[event.key.scancode]);
    } else if (event.type == SDL_EVENT_GAMEPAD_BUTTON_DOWN) {
        if (const char* name = pad_button_name(static_cast<SDL_GamepadButton>(event.gbutton.button))) ui_->deliver_capture(std::string("pad:") + name);
    } else if (event.type == SDL_EVENT_GAMEPAD_AXIS_MOTION && std::abs(static_cast<int>(event.gaxis.value)) > 20000) {
        if (const char* name = pad_axis_name(static_cast<SDL_GamepadAxis>(event.gaxis.axis))) {
            const bool trigger = event.gaxis.axis == SDL_GAMEPAD_AXIS_LEFT_TRIGGER || event.gaxis.axis == SDL_GAMEPAD_AXIS_RIGHT_TRIGGER;
            ui_->deliver_capture(std::string("axis:") + name + (event.gaxis.value < 0 && !trigger ? '-' : '+'));
        }
    }
}

void PlayHostImpl::poll_events(bool& keep_running) {
    SDL_Event event;
    while (SDL_PollEvent(&event)) {
        ++events_;
        if (event.type == SDL_EVENT_QUIT || event.type == SDL_EVENT_WINDOW_CLOSE_REQUESTED) keep_running = false;
        if (event.type == SDL_EVENT_GAMEPAD_ADDED) {
            if (SDL_Gamepad* pad = SDL_OpenGamepad(event.gdevice.which)) pads_[event.gdevice.which] = pad;
        } else if (event.type == SDL_EVENT_GAMEPAD_REMOVED) {
            if (const auto it = pads_.find(event.gdevice.which); it != pads_.end()) {
                SDL_CloseGamepad(it->second);
                pads_.erase(it);
            }
        }
        if (ui_ && ui_->capturing() && (event.type == SDL_EVENT_KEY_DOWN || event.type == SDL_EVENT_GAMEPAD_BUTTON_DOWN || event.type == SDL_EVENT_GAMEPAD_AXIS_MOTION)) {
            handle_capture(event);  // the next key or pad input is the new binding's, not the overlay's or the game's
            continue;
        }
        if (ui_ && ((event.type == SDL_EVENT_KEY_DOWN && !event.key.repeat && event.key.scancode == SDL_SCANCODE_F1) ||
                    (event.type == SDL_EVENT_GAMEPAD_BUTTON_DOWN && event.gbutton.button == SDL_GAMEPAD_BUTTON_GUIDE))) {
            ui_->toggle();
            continue;
        }
        if (display_) display_->push_event(event);
    }
}

// What is held now, as the input core's sources, and from them the controller state the game reads (bind_hid.cpp through input.h).
void PlayHostImpl::update_controller() {
    HostInput input;  // all zero: a controller at rest, which is what the game gets while the settings are open
    if (!(ui_ && ui_->is_open())) {
        std::set<std::string> pressed;
        std::map<std::string, float> axes;
        int key_count = 0;
        if (const bool* keys = SDL_GetKeyboardState(&key_count))
            for (int i = 0; i < key_count && i < static_cast<int>(key_names_.size()); ++i)
                if (keys[i] && !key_names_[static_cast<size_t>(i)].empty()) pressed.insert(key_names_[static_cast<size_t>(i)]);
        for (const auto& [id, pad] : pads_) {
            for (const SDL_GamepadButton button : kPadButtons)
                if (SDL_GetGamepadButton(pad, button)) pressed.insert(std::string("pad:") + pad_button_name(button));
            for (const SDL_GamepadAxis axis : kPadAxes) {
                const float value = static_cast<float>(SDL_GetGamepadAxis(pad, axis)) / 32767.0f;
                float& slot = axes[pad_axis_name(axis)];
                if (std::abs(value) > std::abs(slot)) slot = value;  // several pads: the strongest push of each axis
            }
        }
        input = host_input_from_sources(pressed, axes, keyboard_, gamepad_);
    }
    if (controller_sent_ && input == last_input_) return;
    NpadValues values;
    if (npad_values_for_style(input, docked_ ? npad_style::FullKey : npad_style::Handheld, values)) hid_set_npad_values(values);
    last_input_ = input;
    controller_sent_ = true;
}

void PlayHostImpl::apply_settings(const Settings& s) {
    if (s.display.fullscreen != settings_.display.fullscreen) SDL_SetWindowFullscreen(window_, s.display.fullscreen);
    if (!s.display.fullscreen && (s.display.window_width != settings_.display.window_width || s.display.window_height != settings_.display.window_height))
        SDL_SetWindowSize(window_, static_cast<int>(s.display.window_width), static_cast<int>(s.display.window_height));
    if (display_) display_->set_config({s.display.scaling, s.display.filter, s.display.vsync});
    if (audio_) {
        audio_->set_volume(s.audio.volume);
        audio_->set_mute(s.audio.mute);
    }
    const bool rebind = s.input.keyboard != settings_.input.keyboard || s.input.gamepad != settings_.input.gamepad;
    settings_ = s;
    if (rebind) rebuild_bindings();
    dirty_ = true;
}

void PlayHostImpl::update_diagnostics() {
    if (!ui_ || !display_) return;
    const DisplayStats d = display_->stats();
    std::vector<std::string> lines;
    lines.push_back(std::format("game {:.1f} fps | display pass {:.2f} ms (max {:.2f}) | {}x{} {} | presented {}, dropped {}", d.game_fps, d.pass_ms_mean, d.pass_ms_max, d.width, d.height, d.present_mode,
                                d.images_presented, d.frames_dropped));
    if (audio_) {
        const AudioOutputStats a = audio_->stats();
        lines.push_back(std::format("audio {} Hz | ring {:.2f} periods | latency {:.1f} ms | underruns {} ({} frames) | discarded {} frames", a.device_rate, a.ring_mean_frames / 240.0,
                                    a.latency_mean_frames * 1000.0 / std::max<u32>(a.device_rate, 1), a.ring.underrun_events, a.ring.underrun_frames, a.ring.trimmed_frames));
    } else {
        lines.push_back("audio: " + (audio_note_.empty() ? std::string("off") : audio_note_));
    }
    lines.push_back(std::format("gamepads {} | controller: {}", pads_.size(), docked_ ? "docked" : "handheld"));
    ui_->set_diagnostics(std::move(lines));
}

bool PlayHostImpl::pump() {
    ++pumps_;
    bool keep_running = true;
    poll_events(keep_running);
    if (!keep_running) return false;
    update_controller();
    if (ui_ && display_) display_->set_overlay_active(ui_->is_open());
    Settings changed;
    if (ui_ && ui_->take_changes(changed)) apply_settings(changed);
    const auto now = std::chrono::steady_clock::now();
    if (dirty_ && now - last_save_ >= std::chrono::milliseconds(500)) {
        if (!settings_save(settings_path_, settings_)) std::println(stderr, "play: the settings could not be saved to {}", display(settings_path_));
        dirty_ = false;
        last_save_ = now;
    }
    if (now - last_diagnostics_ >= std::chrono::milliseconds(500)) {
        update_diagnostics();
        last_diagnostics_ = now;
    }
    return true;
}

void PlayHostImpl::stopping(JsonWriter& report) {
    if (std::exchange(stopped_, true)) return;
    audio_set_output(nullptr, nullptr);  // the renderer thread stops pushing before the ring goes
    if (display_) {
        const bool ended = display_->stop();  // never waits more than 3 s, and may be called with the display lock held (a stop inside a flip)
        display_->report(report);
        report.field("display_thread_ended_in_time", ended);
    }
    if (audio_) {
        audio_->report(report);
        audio_->close();
    } else {
        report.field("audio_note", audio_note_.empty() ? std::string("no output was opened") : audio_note_);
    }
    bool saved = true;
    if (dirty_) saved = settings_save(settings_path_, settings_);
    report.field("settings_file", display(settings_path_)).field("settings_saved_at_stop", dirty_ ? saved : true);
    report.field("pumps", pumps_).field("window_events", events_).field("gamepads", static_cast<u64>(pads_.size()));
}

}  // namespace ttyd
