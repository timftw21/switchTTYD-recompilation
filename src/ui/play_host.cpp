#include "ui/play_host.h"

#include <SDL3/SDL_vulkan.h>

#include <algorithm>
#include <cerrno>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <print>

#ifdef _WIN32
#include <windows.h>
#else
#include <unistd.h>
#endif

#include "diagnostics/perf.h"
#include "graphics/frame_rate.h"
#include "graphics/vk_draw.h"
#include "graphics/vk_smaa.h"
#include "graphics/vk_framecap.h"
#include "system/aspect_ratio.h"
#include "system/platform_state.h"
#include "system/render_resolution.h"
#include "system/save_tree.h"
#include "system/text_speed.h"
#include "ui/game_font.h"

namespace ttyd {

namespace {

// Whether the game is silent: Mute, or Mute on focus loss while another window is in front.
bool muted_for(const AudioSettings& audio, bool focused) { return audio.mute || (audio.mute_on_focus_loss && !focused); }

// The mouse cursor hides over the window once the mouse has been still this long (no movement, button or wheel), and shows again when it moves.
constexpr auto kCursorIdle = std::chrono::seconds(3);

// How many times Restart game started this run's ttyd again in a row (TTYD_RESTARTS, which each restart passes on one higher): 0 for a ttyd the player started.
u32 restarts_before() {
    const char* text = std::getenv("TTYD_RESTARTS");
    return text ? static_cast<u32>(std::strtoul(text, nullptr, 10)) : 0;
}

#ifdef _WIN32
// The linker needs both executables closed. Let Windows PowerShell wait out this process and run the same build as
// a manual install. All player paths and launch arguments travel as data, never as part of the shell program.
bool prepare_mod_build(const fs::path& root, const fs::path& settings, std::wstring& executable, std::wstring& command, std::string& error) {
    const fs::path self(executable);
    std::error_code ec;
    const fs::path file = fs::absolute(settings, ec);
    if (ec || !fs::equivalent(root, self.parent_path().parent_path().parent_path(), ec) || !fs::is_regular_file(root / "Build Mods.cmd", ec)) {
        error = "Cannot locate the settings file or Build Mods.cmd";
        return false;
    }
    // argv[0] has special quoting rules on Windows. Preserve the tail verbatim for ProcessStartInfo.
    const std::wstring line = command;
    const wchar_t* args = line.c_str();
    bool quoted = false;
    while (*args && (quoted || (*args != L' ' && *args != L'\t'))) {
        if (*args == L'"') quoted = !quoted;
        ++args;
    }
    const auto config = self.parent_path().filename();
    if (!SetEnvironmentVariableW(L"TTYD_MOD_PARENT", std::to_wstring(GetCurrentProcessId()).c_str()) ||
        !SetEnvironmentVariableW(L"TTYD_MOD_ROOT", root.c_str()) || !SetEnvironmentVariableW(L"TTYD_MOD_CONFIG", config.c_str()) ||
        !SetEnvironmentVariableW(L"TTYD_MOD_SETTINGS", file.c_str()) || !SetEnvironmentVariableW(L"TTYD_MOD_EXE", self.c_str()) ||
        !SetEnvironmentVariableW(L"TTYD_MOD_ARGS", args)) {
        error = std::format("Cannot prepare the mod build (error {})", GetLastError());
        return false;
    }
    // WPF runs on PowerShell's STA thread, with only the build progress window visible.
    constexpr auto script = L"powershell.exe -NoProfile -NonInteractive -STA -WindowStyle Hidden -Command \""
#include "mod_build.inc"
                            L"\"";
    wchar_t system[MAX_PATH];
    const UINT length = GetSystemDirectoryW(system, MAX_PATH);
    if (!length || length >= MAX_PATH) {
        error = "Cannot locate the Windows system folder";
        return false;
    }
    executable = (fs::path(system) / L"WindowsPowerShell\\v1.0\\powershell.exe").native();
    command = script;
    return true;
}
#endif

// Starts ttyd again for Restart game: the same executable, command line and working folder (relative paths such as data/user/settings.json mean the same), with TTYD_RESTARTS one
// higher and TTYD_ARENA_ATTEMPT cleared (the arena's own restarts, cpu/arena.h, count from 0 again). Windows: a new process that this one does not wait for; Linux: execv replaces this
// process, so it returns only when that failed. False with the reason.
bool start_again(std::string& error, const fs::path& root, const fs::path& settings, bool rebuild) {
    const std::string restarts = std::to_string(restarts_before() + 1);
#ifdef _WIN32
    SetEnvironmentVariableA("TTYD_RESTARTS", restarts.c_str());
    SetEnvironmentVariableA("TTYD_ARENA_ATTEMPT", nullptr);
    std::wstring self(32768, L'\0');
    self.resize(GetModuleFileNameW(nullptr, self.data(), static_cast<DWORD>(self.size())));
    if (self.empty()) {
        error = std::format("GetModuleFileName failed (error {})", GetLastError());
        return false;
    }
    std::wstring command = without_no_mods(GetCommandLineW());
    if (rebuild && !prepare_mod_build(root, settings, self, command, error)) return false;
    STARTUPINFOW startup{};
    startup.cb = sizeof startup;
    PROCESS_INFORMATION process{};
    if (!CreateProcessW(self.c_str(), command.data(), nullptr, nullptr, FALSE, rebuild ? CREATE_NO_WINDOW : 0, nullptr, nullptr, &startup, &process)) {
        error = std::format("CreateProcess failed (error {})", GetLastError());
        return false;
    }
    CloseHandle(process.hThread);
    CloseHandle(process.hProcess);
    return true;
#else
    setenv("TTYD_RESTARTS", restarts.c_str(), 1);
    unsetenv("TTYD_ARENA_ATTEMPT");
    std::vector<std::string> args;
    if (std::FILE* f = std::fopen("/proc/self/cmdline", "rb")) {
        std::string all;
        for (int ch; (ch = std::fgetc(f)) != EOF;) all += static_cast<char>(ch);
        std::fclose(f);
        for (size_t at = 0; at < all.size();) {
            args.emplace_back(all.c_str() + at);
            at += args.back().size() + 1;
        }
    }
    std::erase(args, "--no-mods");  // as on Windows (without_no_mods)
    if (args.empty()) {
        error = "/proc/self/cmdline could not be read";
        return false;
    }
    std::vector<char*> argv;
    for (std::string& a : args) argv.push_back(a.data());
    argv.push_back(nullptr);
    execv("/proc/self/exe", argv.data());
    error = std::format("execv failed: {}", std::strerror(errno));
    return false;
#endif
}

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

bool uses_hd_rumble(SDL_Gamepad* pad) {
    // SDL exposes rumble support but no HD capability flag. Ignore controller type overrides from button mappings.
    switch (SDL_GetRealGamepadType(pad)) {
        case SDL_GAMEPAD_TYPE_NINTENDO_SWITCH_PRO:
        case SDL_GAMEPAD_TYPE_NINTENDO_SWITCH_JOYCON_LEFT:
        case SDL_GAMEPAD_TYPE_NINTENDO_SWITCH_JOYCON_RIGHT:
        case SDL_GAMEPAD_TYPE_NINTENDO_SWITCH_JOYCON_PAIR: return true;
        default: return false;
    }
}

}  // namespace

#ifdef _WIN32
std::wstring without_no_mods(std::wstring line) {
    constexpr std::wstring_view option = L"--no-mods";
    const auto space = [&](size_t at) { return at >= line.size() || line[at] == L' ' || line[at] == L'\t'; };
    bool quoted = false;
    for (size_t at = 0; at < line.size();) {
        if (line[at] == L'"') quoted = !quoted;
        if (!quoted && space(at) && line.compare(at + 1, option.size(), option) == 0 && space(at + 1 + option.size())) line.erase(at, option.size() + 1);
        else ++at;
    }
    return line;
}
#endif

PlayHostImpl::PlayHostImpl(Settings settings, fs::path settings_path, u32 supported_languages, std::vector<SettingsNote> notes)
    : settings_(std::move(settings)), settings_path_(std::move(settings_path)), supported_languages_(supported_languages), notes_(std::move(notes)) {
    docked_ = settings_.platform.docked;
    rebuild_bindings();
}

PlayHostImpl::~PlayHostImpl() {
    {
        std::lock_guard lock(folder_link_->lock);  // a folder dialog still open answers nobody
        folder_link_->ui = nullptr;
    }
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
    SDL_WindowFlags flags = SDL_WINDOW_VULKAN | SDL_WINDOW_RESIZABLE | SDL_WINDOW_HIGH_PIXEL_DENSITY;
    if (settings_.display.fullscreen) flags |= SDL_WINDOW_FULLSCREEN;
    window_ = SDL_CreateWindow("Paper Mache", static_cast<int>(settings_.display.window_width), static_cast<int>(settings_.display.window_height), flags);
    if (!window_) {
        error = std::format("SDL_CreateWindow: {}", SDL_GetError());
        return false;
    }
    key_names_.assign(SDL_SCANCODE_COUNT, std::string());
    for (int sc = 0; sc < SDL_SCANCODE_COUNT; ++sc) {
        const char* name = SDL_GetScancodeName(static_cast<SDL_Scancode>(sc));
        if (name && *name) key_names_[static_cast<size_t>(sc)] = std::string("key:") + name;
    }
    int count = 0;
    if (SDL_JoystickID* ids = SDL_GetGamepads(&count)) {
        for (int i = 0; i < count; ++i) open_gamepad(ids[i]);
        SDL_free(ids);
    }
    focused_ = (SDL_GetWindowFlags(window_) & SDL_WINDOW_INPUT_FOCUS) != 0;  // a window that opens behind another (the system may refuse it the focus) starts unfocused; the focus events follow
    return true;
}

double PlayHostImpl::display_refresh_hz() const {
    if (!window_) return 0.0;
    const SDL_DisplayID display = SDL_GetDisplayForWindow(window_);
    if (!display) return 0.0;
    const SDL_DisplayMode* mode = SDL_GetCurrentDisplayMode(display);
    if (!mode) return 0.0;
    if (mode->refresh_rate_numerator > 0 && mode->refresh_rate_denominator > 0) return static_cast<double>(mode->refresh_rate_numerator) / static_cast<double>(mode->refresh_rate_denominator);
    return static_cast<double>(mode->refresh_rate);  // 0 when unspecified
}

std::vector<std::string> PlayHostImpl::instance_extensions() {
    std::vector<std::string> names;
    Uint32 count = 0;
    if (const char* const* list = SDL_Vulkan_GetInstanceExtensions(&count))
        for (Uint32 i = 0; i < count; ++i) names.emplace_back(list[i]);
    return names;
}

bool PlayHostImpl::shader_progress(u32 done, u32 total) {
    bool running = true;
    poll_events(running);
    SDL_SetWindowTitle(window_, std::format("Preparing shaders ({}/{})", done, total).c_str());
    return running;
}

void PlayHostImpl::graphics_ready() {
    SDL_SetWindowTitle(window_, "Paper Mache");
    display_ = std::make_unique<Display>(window_);
    std::string error;
    if (!display_->create({settings_.display.scaling, settings_.display.filter, settings_.display.vsync}, error)) fail("the window's picture: {}", error);
    ui_ = std::make_unique<SettingsUi>(settings_, supported_languages_, AudioOutput::playback_devices(), notes_);
    ui_->set_install_root(install_root_);
    ui_->set_save_destination(platform_config().save_dir, platform_config().control.user_save_size);
    if (mods_need_build(settings_.mods)) {
        ui_->open_page(SettingsUi::kModsPage);
        ui_->set_open(true);
    }
    {
        std::lock_guard lock(folder_link_->lock);
        folder_link_->ui = ui_.get();
    }
    std::string font_error;
    std::vector<u8> font = load_game_ui_font(romfs_root_, font_error);  // the pause menus' typeface, for the settings window
    if (font.empty()) std::println(stderr, "play: the settings window uses ImGui's own font ({})", font_error);
    ui_->set_font_data(std::move(font));
    display_->set_overlay_setup([ui = ui_.get()] { ui->setup_fonts(); });
    display_->set_overlay([ui = ui_.get()] { return ui->draw(); });
    display_->start();  // sets the hook: from here every flip of the game's window reaches the display thread
}

void PlayHostImpl::game_starting() {
    // The output is made here and opened later, for the game's own format: the first quantum says which, the stereo mix of a console's stereo output,
    // and the stream is opened in that format so that SDL converts it to the device's layout (nothing to do for a stereo device, the front pair of a 5.1 one). Until then a quantum is dropped, which is before the first sound.
    audio_ = std::make_unique<AudioOutput>();
    audio_set_output(&AudioOutput::sink, audio_.get());  // before the guest starts: the renderer's thread reads the pointer without a lock
    last_save_ = last_diagnostics_ = std::chrono::steady_clock::now();
}

void PlayHostImpl::open_audio_for_game() {
    if (!audio_ || audio_open_failed_) return;
    const u64 wanted = audio_->wanted_format();
    if (wanted == 0 || wanted == audio_->open_format()) return;
    if (audio_->open_format() != 0) {  // already open for another format: the game changed its renderer; not followed (a close here could pull the ring from under the renderer thread)
        audio_open_failed_ = true;
        audio_note_ = "the game's audio format changed after the output opened: not followed";
        return;
    }
    AudioOutputConfig config;
    config.channels = static_cast<u32>(wanted >> 32);
    config.rate = static_cast<u32>(wanted & 0xFFFFFFFFu);
    config.volume = settings_.audio.volume;
    config.mute = muted_for(settings_.audio, focused_);
    config.device = settings_.audio.device;
    std::string error;
    if (!audio_->open(config, error)) {
        audio_open_failed_ = true;
        audio_note_ = error;
        std::println(stderr, "play: no sound ({})", error);
    }
}

// ---- the main thread's loop ----------------------------------------------------------------------------------------------------------------------------

void PlayHostImpl::handle_capture(const SDL_Event& event) {
    if (event.type == SDL_EVENT_KEY_DOWN) {
        if (event.key.repeat) return;  // the Enter that started the rebinding can still be down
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

void PlayHostImpl::open_gamepad(SDL_JoystickID id) {
    std::lock_guard lock(pad_lock_);
    if (pads_.contains(id)) return;
    if (SDL_Gamepad* pad = SDL_OpenGamepad(id)) {
        pads_.emplace(id, pad);
        refresh_rumble_ = {};
    }
}

void PlayHostImpl::poll_events(bool& keep_running) {
    SDL_Event event;
    while (SDL_PollEvent(&event)) {
        ++events_;
        if (event.type == SDL_EVENT_QUIT || event.type == SDL_EVENT_WINDOW_CLOSE_REQUESTED) keep_running = false;
        if ((event.type == SDL_EVENT_WINDOW_DISPLAY_CHANGED || event.type == SDL_EVENT_DISPLAY_CURRENT_MODE_CHANGED) &&
            enhancement_frame_rate(settings_) == kFrameRateMatchDisplay)
            frame_rate_request(frame_rate_match_display(display_refresh_hz()));
        if (event.type == SDL_EVENT_WINDOW_FOCUS_GAINED || event.type == SDL_EVENT_WINDOW_FOCUS_LOST) {
            focused_ = event.type == SDL_EVENT_WINDOW_FOCUS_GAINED;
            if (audio_) audio_->set_mute(muted_for(settings_.audio, focused_));
        }
        if (event.type == SDL_EVENT_MOUSE_MOTION || event.type == SDL_EVENT_MOUSE_BUTTON_DOWN || event.type == SDL_EVENT_MOUSE_BUTTON_UP || event.type == SDL_EVENT_MOUSE_WHEEL)
            last_mouse_ = std::chrono::steady_clock::now();
        if (event.type == SDL_EVENT_GAMEPAD_ADDED) {
            open_gamepad(event.gdevice.which);
        } else if (event.type == SDL_EVENT_GAMEPAD_REMOVED) {
            std::lock_guard lock(pad_lock_);
            if (const auto it = pads_.find(event.gdevice.which); it != pads_.end()) {
                SDL_CloseGamepad(it->second);
                pads_.erase(it);
            }
        }
        // While a save finishes only the window itself still works: no hotkey, rebinding or click in the settings.
        if (closing_ && (event.type < SDL_EVENT_WINDOW_FIRST || event.type > SDL_EVENT_WINDOW_LAST)) continue;
        if (ui_ && ui_->capturing() && (event.type == SDL_EVENT_KEY_DOWN || event.type == SDL_EVENT_GAMEPAD_BUTTON_DOWN || event.type == SDL_EVENT_GAMEPAD_AXIS_MOTION)) {
            handle_capture(event);  // the next key or pad input is the new binding's, not the overlay's or the game's
            continue;
        }
        if (display_ && event.type == SDL_EVENT_KEY_DOWN && !event.key.repeat && (event.key.scancode == SDL_SCANCODE_F9 || event.key.scancode == SDL_SCANCODE_F10)) {  // the debug captures
            capture_note_ = event.key.scancode == SDL_SCANCODE_F9 ? request_frame_capture((event.key.mod & SDL_KMOD_SHIFT) != 0, (event.key.mod & SDL_KMOD_SHIFT) ? "Shift+F9" : "F9")
                                                                 : request_perf_capture(150, "F10");
            capture_note_until_ = std::chrono::steady_clock::now() + std::chrono::seconds(4);
            std::println(stderr, "play: {}", capture_note_);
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

// The settings window's folder choice: SDL's dialog, modal over the window, starting at the folder the setting names now or, when that does not exist, the nearest folder
// above it that does. The answer comes through a copy of the link, which the answer deletes.
void PlayHostImpl::open_folder_dialog(const std::string& start) {
    std::string location;
    try {
        std::error_code ec;
        for (fs::path p = utf8_path(start); !p.empty(); p = p.parent_path()) {
            if (fs::is_directory(p, ec)) {
                location = display(p);
                break;
            }
            if (p == p.parent_path()) break;
        }
    } catch (const std::exception&) {
    }
    auto* link = new std::shared_ptr<FolderLink>(folder_link_);
    SDL_ShowOpenFolderDialog(&PlayHostImpl::folder_chosen, link, window_, location.empty() ? nullptr : location.c_str(), false);
}

void SDLCALL PlayHostImpl::folder_chosen(void* userdata, const char* const* list, int) {
    const std::unique_ptr<std::shared_ptr<FolderLink>> link(static_cast<std::shared_ptr<FolderLink>*>(userdata));
    std::string folder;  // empty: cancelled, or the dialog failed
    if (!list) std::println(stderr, "play: the folder dialog failed: {}", SDL_GetError());
    else if (list[0]) folder = list[0];
    std::lock_guard lock((*link)->lock);
    if ((*link)->ui) (*link)->ui->deliver_folder(folder);
}

void PlayHostImpl::send_rumble(NpadRumble rumble) {
    for (const auto& [id, pad] : pads_) {
        if (!SDL_GetBooleanProperty(SDL_GetGamepadProperties(pad), SDL_PROP_GAMEPAD_CAP_RUMBLE_BOOLEAN, false)) continue;
        const auto motors = uses_hd_rumble(pad) ? rumble.hd : rumble.standard;
        if (!SDL_RumbleGamepad(pad, motors.low, motors.high, motors == NpadRumble::Motors{} ? 0 : 250)) {
            const std::string error = std::format("rumble on {}: {}", SDL_GetGamepadName(pad), SDL_GetError());
            if (error != rumble_error_) std::println(stderr, "play: {}", error);
            rumble_error_ = error;
        }
    }
    last_rumble_ = rumble;
}

void PlayHostImpl::update_rumble() {
    const NpadRumble rumble = hid_take_rumble();
    const auto now = std::chrono::steady_clock::now();
    std::lock_guard lock(pad_lock_);
    if (stopped_ || (rumble == last_rumble_ && (rumble == NpadRumble{} || now < refresh_rumble_))) return;
    send_rumble(rumble);
    refresh_rumble_ = now + std::chrono::milliseconds(125);  // renew held effects before the SDL request expires
}

// ---- the scripted session ----------------------------------------------------------------------------------------------------------------------------

bool PlayHostImpl::set_script(const fs::path& path, std::string& error) {
    std::vector<u8> bytes;
    try {
        bytes = read_file(path);
    } catch (const std::exception& e) {
        error = e.what();
        return false;
    }
    const std::string text(bytes.begin(), bytes.end());
    size_t at = 0;
    u32 line_number = 0;
    while (at < text.size()) {
        size_t end = text.find('\n', at);
        if (end == std::string::npos) end = text.size();
        std::string line = text.substr(at, end - at);
        at = end + 1;
        ++line_number;
        if (const size_t hash = line.find('#'); hash != std::string::npos) line.resize(hash);
        while (!line.empty() && (line.back() == '\r' || line.back() == ' ' || line.back() == '\t')) line.pop_back();
        const size_t first = line.find_first_not_of(" \t");
        if (first == std::string::npos) continue;
        line.erase(0, first);
        char* rest = nullptr;
        const double seconds = std::strtod(line.c_str(), &rest);
        if (rest == line.c_str() || !std::isfinite(seconds) || seconds < 0 || (*rest && *rest != ' ' && *rest != '\t')) {
            error = std::format("line {}: the line starts with the time in seconds", line_number);
            return false;
        }
        std::string command(rest);
        command.erase(0, command.find_first_not_of(" \t"));
        if (command.empty()) {
            error = std::format("line {}: no command after the time", line_number);
            return false;
        }
        script_.push_back({seconds, command});
    }
    std::stable_sort(script_.begin(), script_.end(), [](const ScriptStep& a, const ScriptStep& b) { return a.at < b.at; });
    return true;
}

std::string PlayHostImpl::run_script_step(const std::string& text) {
    std::vector<std::string> words;
    {
        size_t at = 0;
        while (at < text.size()) {
            const size_t start = text.find_first_not_of(' ', at);
            if (start == std::string::npos) break;
            const size_t end = text.find(' ', start);
            words.push_back(text.substr(start, end == std::string::npos ? std::string::npos : end - start));
            at = end == std::string::npos ? text.size() : end;
        }
    }
    if (words.empty()) return "empty";
    const std::string& verb = words[0];
    auto parse = [](std::string_view token, auto& value) {
        const auto end = token.data() + token.size();
        const auto r = std::from_chars(token.data(), end, value);
        return r.ec == std::errc{} && r.ptr == end && std::isfinite(value);
    };
    auto flag = [&](const std::string& word, bool& out) {
        if (word == "true" || word == "on") out = true;
        else if (word == "false" || word == "off") out = false;
        else return false;
        return true;
    };
    if (verb == "quit") {
        script_quit_ = true;
        return "the session ends";
    }
    if (verb == "note") return text.size() > 5 ? text.substr(5) : "";
    if (verb == "ui" && words.size() >= 2 && ui_) {
        if (words[1] == "open" || words[1] == "close") {
            ui_->set_open(words[1] == "open");
            return words[1] == "open" ? "the settings window is open" : "the settings window is closed";
        }
        if (words[1] == "page" && words.size() >= 3) {
            int page;
            if (!parse(words[2], page) || page < 0 || page >= SettingsUi::kPageCount) return "invalid settings page";
            ui_->open_page(page);
            return "page " + words[2];
        }
        if (words[1] == "restart") {
            ui_->ask_restart();
            return "the settings window asks to restart the game";
        }
        if (words[1] == "folder" && words.size() >= 3 && (words[2] == "game" || words[2] == "keys"))
            return ui_->script_choose_folder(words[2] == "keys") ? "the folder dialog for " + words[2] + " opens" : "a folder dialog is already open";
    }
    if (verb == "folder" && words.size() >= 2 && ui_) {
        const std::string folder = words[1] == "cancel" ? std::string() : text.substr(text.find(words[1], verb.size()));  // the rest of the line: a path may have spaces
        ui_->deliver_folder(folder);
        return folder.empty() ? "the folder choice is cancelled" : "the folder chosen is " + folder;
    }
    if (verb == "restart") {
        if (restarts_before() > 0) return "skipped: this ttyd was itself restarted (a scripted session restarts once)";
        restart_.store(true, std::memory_order_release);
        return "the game restarts";
    }
    if (verb == "debug" && words.size() >= 2) {
        if (words[1] == "perf") {
            u32 frames = 150;
            if (words.size() >= 3 && (!parse(words[2], frames) || !frames || frames > 3600)) return "invalid capture length";
            return request_perf_capture(frames, "script");
        }
        if (words[1] == "frame") {
            bool deep = false;
            double u = -1, v = -1;
            for (size_t i = 2; i < words.size(); ++i) {
                if (words[i] == "deep") deep = true;
                else if (const size_t comma = words[i].find(','); comma != std::string::npos) {
                    const std::string_view item = words[i];
                    if (!parse(item.substr(0, comma), u) || !parse(item.substr(comma + 1), v) || u < 0 || v < 0 || u > 1 || v > 1)
                        return "invalid frame probe";
                } else return "unknown frame capture option";
            }
            script_probe_[0] = u;
            script_probe_[1] = v;
            const std::string answer = request_frame_capture(deep, "script");
            script_probe_[0] = script_probe_[1] = -1;
            return answer;
        }
    }
    if (verb == "capture" && words.size() >= 3 && ui_) return ui_->script_capture(words[2], words[1] == "gamepad") ? "waiting for a key for " + words[2] : "no binding for " + words[2];
    if (verb == "mark") {
        std::string out = words.size() > 1 ? words[1] : "";
        out += std::format(" | focus {} | cursor {} | muted {}", focused_ ? "yes" : "no", SDL_CursorVisible() ? "shown" : "hidden", muted_for(settings_.audio, focused_) ? "yes" : "no");
#ifdef _WIN32
        {  // what the screen shows: the system's cursor (none while hidden) and whether the mouse is over this window (otherwise the cursor is another window's)
            CURSORINFO info{};
            info.cbSize = sizeof info;
            const HWND own = static_cast<HWND>(SDL_GetPointerProperty(SDL_GetWindowProperties(window_), SDL_PROP_WINDOW_WIN32_HWND_POINTER, nullptr));
            if (GetCursorInfo(&info))
                out += std::format(" | system cursor {} (mouse over the window: {})", (info.flags & CURSOR_SHOWING) && info.hCursor ? "showing" : "none", own && GetAncestor(WindowFromPoint(info.ptScreenPos), GA_ROOT) == own ? "yes" : "no");
        }
#endif
        if (display_) {
            const DisplayStats d = display_->stats();
            out += std::format(" | window {} {}x{} {} | swapchains {} (out of date {}) presented {} dropped {}", (SDL_GetWindowFlags(window_) & SDL_WINDOW_FULLSCREEN) ? "fullscreen" : "windowed", d.width, d.height, d.present_mode,
                               d.swapchains_created, d.out_of_date, d.images_presented, d.frames_dropped);
        }
        if (audio_ && audio_->is_open()) {
            const AudioOutput::Peaks p = audio_->take_peaks();
            out += std::format(" | audio gain {:.3f} peak before the volume {} after {}", p.gain, p.in, p.out);
        } else {
            out += " | audio not open";
        }
        return out;
    }
    if (verb == "set" && words.size() >= 3 && ui_) {
        const std::string& field = words[1];
        const std::string& value = words[2];
        bool ok = true;
        ui_->script_edit([&](Settings& s) {
            bool b = false;
            if (field == "display.fullscreen" && flag(value, b)) s.display.fullscreen = b;
            else if (field == "display.vsync" && flag(value, b)) s.display.vsync = b;
            else if (field == "audio.mute" && flag(value, b)) s.audio.mute = b;
            else if (field == "audio.mute_on_focus_loss" && flag(value, b)) s.audio.mute_on_focus_loss = b;
            else if (field == "display.scaling" && (value == "fit" || value == "integer" || value == "stretch")) s.display.scaling = value;
            else if (field == "display.filter" && (value == "linear" || value == "nearest")) s.display.filter = value;
            else if (field == "audio.volume") {
                float volume;
                if (!parse(value, volume) || volume < 0 || volume > 1) ok = false;
                else s.audio.volume = volume;
            } else if (field == "enhancements.original" && flag(value, b)) s.enhancements.original = b;
            else if (field == "enhancements.anti_aliasing" && [&] { AntiAliasing mode; return anti_aliasing_parse(value, mode); }()) s.enhancements.anti_aliasing = value;
            else if (field == "display.window") {
                const size_t x = value.find('x');
                u32 width, height;
                const std::string_view size = value;
                if (x == std::string::npos || !parse(size.substr(0, x), width) || !parse(size.substr(x + 1), height) || !width || !height ||
                    width > INT32_MAX || height > INT32_MAX) ok = false;
                else {
                    s.display.window_width = width;
                    s.display.window_height = height;
                }
            } else {
                ok = false;
            }
        });
        return ok ? "set " + field + " " + value : "not a setting or value: " + field + " " + value;
    }
    return "unknown command: " + text;
}

void PlayHostImpl::run_script() {
    if (script_next_ >= script_.size()) return;
    const auto now = std::chrono::steady_clock::now();
    if (!script_started_) {
        script_started_ = true;
        script_t0_ = now;
    }
    const double elapsed = std::chrono::duration<double>(now - script_t0_).count();
    while (script_next_ < script_.size() && script_[script_next_].at <= elapsed) {
        const ScriptStep& step = script_[script_next_++];
        const std::string result = run_script_step(step.text);
        script_log_.push_back(std::format("{:.1f}s {} -> {}", elapsed, step.text, result));
        std::println(stderr, "script: {}", script_log_.back());
    }
}

void PlayHostImpl::apply_settings(const Settings& s) {
    if (s.display.fullscreen != settings_.display.fullscreen) SDL_SetWindowFullscreen(window_, s.display.fullscreen);
    if (s.display.window_width != settings_.display.window_width || s.display.window_height != settings_.display.window_height) size_pending_ = true;
    if (size_pending_ && !s.display.fullscreen) {  // SDL gives a fullscreen or maximized window no new size: it leaves those states first
        SDL_SyncWindow(window_);
        if (SDL_GetWindowFlags(window_) & SDL_WINDOW_MAXIMIZED) {
            SDL_RestoreWindow(window_);
            SDL_SyncWindow(window_);
        }
        SDL_SetWindowSize(window_, static_cast<int>(s.display.window_width), static_cast<int>(s.display.window_height));
        size_pending_ = false;
    }
    if (display_) display_->set_config({s.display.scaling, s.display.filter, s.display.vsync});
    if (audio_) {
        audio_->set_volume(s.audio.volume);
        audio_->set_mute(muted_for(s.audio, focused_));
    }
    const u32 rate = enhancement_frame_rate(s);
    if (rate != enhancement_frame_rate(settings_))
        frame_rate_request(rate == kFrameRateMatchDisplay ? frame_rate_match_display(display_refresh_hz()) : rate);
    // A pending play mode change only takes effect after restarting.
    if (enhancement_resolution_scale(s) != enhancement_resolution_scale(settings_))
        resolution_scale_request(render_resolution(enhancement_resolution_scale(s)).scale(docked_));
    aspect_ratio_set(enhancement_aspect_ratio(s));
    text_speed_set(enhancement_text_speed(s));  // the text-speed enhancement applies at once (Default while the Original switch is on)
    vk_set_anti_aliasing(enhancement_anti_aliasing(s));  // and the anti-aliasing (the game's own FXAA while the Original switch is on): the next frame's anti-aliasing pass follows it
    vk_set_anisotropic_filtering(enhancement_anisotropic_filtering(s));  // so does the anisotropic-filtering level (0, the game's own, while the Original switch is on): the next draw that binds a sampler made at another level writes the new one
    const bool rebind = s.input.keyboard != settings_.input.keyboard || s.input.gamepad != settings_.input.gamepad;
    settings_ = s;
    if (rebind) rebuild_bindings();
    dirty_ = true;
}

void PlayHostImpl::update_diagnostics() {
    if (!ui_ || !display_) return;
    const DisplayStats d = display_->stats();
    std::vector<std::string> lines;
    lines.push_back(std::format("game {:.1f} fps (shown {:.1f}) | display pass {:.2f} ms (max {:.2f}) | {}x{} {} | presented {}, dropped {}", d.game_fps, d.shown_fps, d.pass_ms_mean, d.pass_ms_max, d.width, d.height, d.present_mode,
                                d.images_presented, d.frames_dropped));
    if (audio_ && audio_->is_open()) {
        const AudioOutputStats a = audio_->stats();
        lines.push_back(std::format("audio {} ch -> {} ch, {} Hz | ring {:.2f} periods | latency {:.1f} ms | underruns {} ({} frames) | discarded {} frames", audio_->open_format() >> 32, a.device_channels,
                                    a.device_rate, a.ring_mean_frames / 240.0, a.latency_mean_frames * 1000.0 / std::max<u32>(a.device_rate, 1), a.ring.underrun_events, a.ring.underrun_frames, a.ring.trimmed_frames));
    } else {
        lines.push_back("audio: " + (!audio_note_.empty() ? audio_note_ : audio_ ? std::string("waiting for the game's first sound") : std::string("off")));
    }
    lines.push_back(std::format("gamepads {} | controller: {}", pads_.size(), docked_ ? "docked" : "handheld"));
    ui_->set_diagnostics(std::move(lines));
}

bool PlayHostImpl::pump() {
    ++pumps_;
    bool keep_running = true;
    poll_events(keep_running);
    if (!keep_running) {
        Settings changed;
        if (ui_ && ui_->take_changes(changed)) {
            settings_ = changed;
            dirty_ = true;
        }
        return false;
    }
    update_controller();
    update_rumble();
    open_audio_for_game();
    run_script();
    if (script_quit_) return false;
    if (ui_ && display_) display_->set_overlay_active(ui_->is_visible());  // drawn until it has slid off the screen
    if (std::string start; ui_ && ui_->take_folder_request(start)) open_folder_dialog(start);  // a folder row was chosen: SDL's dialogs open on this thread
    Settings changed;
    if (ui_ && ui_->take_changes(changed)) apply_settings(changed);
    if (ui_) {
        if (auto incoming = ui_->take_save_import()) {
            try {
                // Finish any pending settings write before retiring the current save.
                if (dirty_ && !settings_save(settings_path_, settings_)) fail("Could not save your settings. The Switch save was not imported.");
                dirty_ = false;
                fs_import_switch_save(*incoming);
                save_imported_ = true;
                restart_.store(true, std::memory_order_release);
            } catch (const std::exception& e) {
                ui_->save_import_failed(e.what());
            }
        }
    }
    if (ui_ && ui_->take_restart()) restart_.store(true, std::memory_order_release);
    if (restart_.load(std::memory_order_acquire)) {
        // A patch can be replaced on disk while the game is open. Check the current files before handing off the restart.
        for (auto& mod : settings_.mods) {
            if (!mod.enabled) continue;
            try {
                mod.inspect();
            } catch (const std::exception& e) {
                std::println(stderr, "play: cannot reload {}: {}", mod.folder, e.what());
            }
        }
        return false;  // stopping saves the settings, then exiting starts the game again
    }
    const auto now = std::chrono::steady_clock::now();
    if (const bool hide = now - last_mouse_ >= kCursorIdle; hide != cursor_hidden_) {  // on this thread, which owns the window: on Windows a cursor change made on another thread does not show
        if (hide ? SDL_HideCursor() : SDL_ShowCursor()) cursor_hidden_ = hide;
    }
    if (dirty_ && now - last_save_ >= std::chrono::milliseconds(500)) {
        dirty_ = !settings_save(settings_path_, settings_);
        if (dirty_ && !save_failed_) std::println(stderr, "play: the settings could not be saved to {}", display(settings_path_));
        save_failed_ = dirty_;
        last_save_ = now;
    }
    if (now - last_toasts_ >= std::chrono::milliseconds(100)) {
        update_toasts();
        last_toasts_ = now;
    }
    if (now - last_diagnostics_ >= std::chrono::milliseconds(500)) {
        update_diagnostics();
        last_diagnostics_ = now;
    }
    return true;
}

// The player closed the window while the game was writing its save. An imported save has replaced the one the game would finish, so nothing waits for that; a second close ends the wait.
bool PlayHostImpl::pump_closing() {
    closing_ = true;
    bool keep_waiting = !save_imported_;
    poll_events(keep_waiting);
    return keep_waiting;
}

void PlayHostImpl::stopping(JsonWriter& report) {
    size_t pad_count;
    {
        std::lock_guard lock(pad_lock_);
        if (std::exchange(stopped_, true)) return;
        if (last_rumble_ != NpadRumble{}) send_rumble({});
        pad_count = pads_.size();
    }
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
    const bool saved = !dirty_ || settings_save(settings_path_, settings_);
    if (!saved) {
        restart_.store(false, std::memory_order_release);
        std::println(stderr, "play: failed to save settings to {} at shutdown", display(settings_path_));
    }
    report.field("settings_file", display(settings_path_)).field("settings_saved_at_stop", saved);
    report.field("pumps", pumps_).field("window_events", events_).field("gamepads", static_cast<u64>(pad_count));
    report.field("restarts_before_this_run", restarts_before()).field("restarting", restart_.load());
    if (!script_.empty()) {
        report.key("script").begin_array();
        for (const std::string& line : script_log_) report.value(line);
        report.end_array();
    }
}

void PlayHostImpl::exiting() {
    if (!restart_.load(std::memory_order_acquire)) return;
    std::println(stderr, "play: restarting: starting ttyd again (restart {})", restarts_before() + 1);
    std::fflush(stderr);
    std::string error;
    const bool rebuild = mods_need_build(settings_.mods);
    if (!start_again(error, install_root_, settings_path_, rebuild)) {
        std::println(stderr, "play: restart failed: {}", error);
#ifdef _WIN32
        if (rebuild) {
            SetEnvironmentVariableW(L"TTYD_MOD_BUILD_FAILED", L"1");
            if (!start_again(error, install_root_, settings_path_, false)) std::println(stderr, "play: relaunch failed: {}", error);
        }
#endif
    }
    std::fflush(stderr);
}


// ---- the debug captures (F9, Shift+F9, F10) --------------------------------------------------------------------------------------------

std::string PlayHostImpl::capture_context() const {
    std::string text;
    int w = 0, h = 0;
    if (window_) SDL_GetWindowSizeInPixels(window_, &w, &h);
    const bool fullscreen = window_ && (SDL_GetWindowFlags(window_) & SDL_WINDOW_FULLSCREEN);
    text += std::format("play: window {}x{} pixels {}, scaling {}, filter {}, vsync {}\n", w, h, fullscreen ? "fullscreen" : "windowed", settings_.display.scaling, settings_.display.filter, settings_.display.vsync ? "on" : "off");
    text += std::format("play: {} controller, language {}, settings window {}\n", docked_ ? "docked" : "handheld", settings_.platform.language, ui_ && ui_->is_open() ? "open" : "closed");
    if (display_) {
        const DisplayStats d = display_->stats();
        text += std::format("play: game {:.1f} fps (shown {:.1f}), display pass {:.2f} ms (max {:.2f}), swap chain {}x{} {}, {} presented, {} dropped\n", d.game_fps, d.shown_fps, d.pass_ms_mean, d.pass_ms_max, d.width, d.height, d.present_mode, d.images_presented,
                            d.frames_dropped);
    }
    if (audio_ && audio_->is_open()) {
        const AudioOutputStats a = audio_->stats();
        text += std::format("play: audio {} Hz to {} channels, {} underruns\n", a.device_rate, a.device_channels, a.ring.underrun_events);
    }
    return text;
}

std::string PlayHostImpl::request_frame_capture(bool deep, const char* trigger) {
    FrameCaptureRequest request;
    request.root = debug_root_;
    request.deep = deep;
    request.trigger = trigger;
    request.context = capture_context();
    if (script_probe_[0] >= 0) {
        request.probe_u = script_probe_[0];
        request.probe_v = script_probe_[1];
    } else if (window_ && display_ && SDL_GetMouseFocus() == window_) {  // the pixel under the mouse, as a fraction of the picture
        float mx = 0, my = 0;
        SDL_GetMouseState(&mx, &my);
        const float density = SDL_GetWindowPixelDensity(window_);
        s32 rect[4];
        if (display_->picture_rect(rect)) {
            const double u = (mx * density - rect[0]) / rect[2], v = (my * density - rect[1]) / rect[3];
            if (u >= 0 && u < 1 && v >= 0 && v < 1) {
                request.probe_u = u;
                request.probe_v = v;
            }
        }
    }
    std::string why;
    if (!vk_framecap_request(request, why)) return "frame capture: " + why;
    return request.probe_u >= 0 ? std::format("frame capture of the next frame{}, following the pixel at ({:.3f}, {:.3f})", deep ? " (deep)" : "", request.probe_u, request.probe_v)
                                : std::format("frame capture of the next frame{}", deep ? " (deep)" : "");
}

std::string PlayHostImpl::request_perf_capture(u32 frames, const char* trigger) {
    PerfRequest request;
    request.root = debug_root_;
    request.frames = frames ? frames : 150;
    request.trigger = trigger;
    request.context = capture_context();
    std::string why;
    if (!perf_request(request, why)) return "performance capture: " + why;
    return why.empty() ? std::format("performance capture of the next {} frames (F10 again ends it early)", request.frames) : "performance capture: " + why;
}

void PlayHostImpl::note_save_failures(u64 failures) {
    if (failures == save_failures_) return;
    save_failures_ = failures;
    save_failure_until_ = std::chrono::steady_clock::now() + std::chrono::seconds(20);
}

void PlayHostImpl::update_toasts() {
    if (!ui_) return;
    note_save_failures(save_commit_failures());
    std::vector<std::string> lines;
    if (std::chrono::steady_clock::now() < save_failure_until_) lines.push_back("Your save could not be written. Close any program using data/user/save, then save again.");
    if (!capture_note_.empty() && std::chrono::steady_clock::now() < capture_note_until_) lines.push_back(capture_note_);
    if (const std::string s = vk_framecap_status(); !s.empty()) lines.push_back("F9 frame capture: " + s);
    if (const std::string s = perf_status(); !s.empty()) lines.push_back("F10 performance capture: " + s);
    ui_->set_toasts(std::move(lines));
}

}  // namespace ttyd
