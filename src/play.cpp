// ttyd: the game with its settings (DESIGN.txt sections 8 and 9): the translated game in a window with sound, a controller and a settings window, over the same device code, input core,
// save protocol and platform configuration as `ttyd-tool run --headless`.
//
//   ttyd                                 play (settings from data/user/settings.json; changes made in the window are saved there)
//   ttyd --settings <file>               another settings file
//   ttyd --game <dir> --keys <dir>       the game files and keys of this start (not saved)
//   ttyd --selftest-audio [--wav <file>] the play path of the audio through SDL3's disk driver, headless and silent (src/ui/audio_selftest.h)
//   ttyd --selftest-audio-game           the game's own audio renderer through that path, in one process (src/ui/audio_game_test.h)
//   ttyd --selftest-ui                   the settings window through Dear ImGui's frame calls, with no renderer (src/ui/ui_selftest.h)
//
// Started from a terminal it prints there and the terminal waits for it; started from Explorer or a shortcut it has no console window, and its standard error goes to
// data/local/reports/ttyd-stderr.txt (leave_own_console, resources/ttyd.manifest).
//
// Written for the first GPU session: building it is checked, running a window is not (the GPU is off limits until the driver has been reset). The run's report is written to
// data/local/reports/run.json when the window closes or the game stops, as the headless run's is.

#include <SDL3/SDL_filesystem.h>
#include <imgui.h>

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <print>
#include <string>
#include <string_view>

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#include <windows.h>
#endif

#include "common/file.h"
#include "common/json.h"
#include "graphics/frame_rate.h"
#include "install/install.h"
#include "guest_config.h"
#include "system/boot.h"
#include "system/platform_config.h"
#include "system/settings.h"
#include "cpu/dispatch.h"
#include "ui/audio_game_test.h"
#include "ui/audio_selftest.h"
#include "ui/play_host.h"
#include "ui/settings_ui.h"
#include "ui/ui_selftest.h"

using namespace ttyd;

namespace {

constexpr const char* kUsage = R"(usage: ttyd [--settings <file>] [--game <dir>] [--keys <dir>] [--no-mods]
       ttyd --selftest-audio [--wav <file>]
       ttyd --selftest-audio-game
       ttyd --selftest-ui
       ttyd --benchmark-updates <fps> <first> <count> [--inputs <file>] [--profile]
The benchmark selects a frame rate from Enhancements for this run only. It runs headless with a copy of the save,
without frame pacing or extra renders, and times complete updates. Add --profile for F10 tracing with additional overhead.
Play the game (needs ttyd-tool extract and recompile first). F1 or the gamepad's Guide button opens the settings; closing the window ends the run.
Debugging: F9 captures the next frame whole (the pixel under the mouse is traced through it; Shift+F9 also keeps each command's changes), F10 records
5 seconds of performance (F10 again ends it early). Both write to data/local/debug; ttyd-tool frame and ttyd-tool perf read them.
)";

// Play.cmd starts in the installation. Explorer starts beside the executable, which can be nested under build/.
// Keep the caller's working directory for explicit command-line paths and for relaunches.
fs::path install_root() {
    const fs::path control = "data/local/control/control.nacp";
    std::error_code ec;
    if (fs::is_regular_file(control, ec)) return {};
    if (const char* base = SDL_GetBasePath()) {
        for (fs::path dir = utf8_path(base).parent_path(); !dir.empty(); dir = dir.parent_path()) {
            if (fs::is_regular_file(dir / control, ec)) return dir;
            if (dir == dir.root_path()) break;
        }
    }
    return {};
}

int run_audio_selftest(const fs::path& wav, const fs::path& reports) {
    JsonWriter result;
    result.begin_object().field("command", "ttyd --selftest-audio");
    int code = 3;
    try {
        code = audio_selftest(reports, wav, result);
        result.field("ok", code == 0);
    } catch (const std::exception& e) {
        result = JsonWriter();
        result.begin_object().field("command", "ttyd --selftest-audio").field("ok", false).field("error", e.what());
        code = 3;
    }
    result.end_object();
    std::print("{}", result.text());
    try {
        write_text(reports / "ttyd-selftest-audio.json", result.text());
    } catch (const std::exception&) {
    }
    return code;
}

#ifdef _WIN32
bool is_console(HANDLE handle) {
    DWORD mode = 0;
    return handle && handle != INVALID_HANDLE_VALUE && GetConsoleMode(handle, &mode);
}

// Points a standard stream at a file and the process's standard handle at the same file, so a direct write to the handle (GetStdHandle) lands there too.
void reopen_standard(FILE* stream, DWORD which, const fs::path& path, const wchar_t* mode) {
    if (!_wfreopen(path.c_str(), mode, stream)) return;
    if (stream != stdin) setvbuf(stream, nullptr, _IONBF, 0);
    SetStdHandle(which, reinterpret_cast<HANDLE>(_get_osfhandle(_fileno(stream))));
}

// No console window unless a terminal started ttyd. ttyd is a console program, so a terminal (cmd, PowerShell, Windows Terminal, a script) waits for it and shows its output, and
// a parent that redirects the output gets it, as before. Started from Explorer or a shortcut: on Windows 11 24H2 and later the manifest's consoleAllocationPolicy "detached"
// (resources/ttyd.manifest) starts it without a console; on earlier Windows the console made for this process alone (no other process is attached to it: it is not a terminal's)
// is let go at once, after a brief flash. Output that then has nowhere to go is kept: the standard error (the play: lines, errors) in data/local/reports/ttyd-stderr.txt, the
// standard output (the run report, which run.json also holds) in NUL, so that neither writes through a stale console handle that a file opened later could reuse.
void leave_own_console(const fs::path& reports) {
    const HANDLE out = GetStdHandle(STD_OUTPUT_HANDLE), err = GetStdHandle(STD_ERROR_HANDLE), in = GetStdHandle(STD_INPUT_HANDLE);
    const bool out_console = is_console(out), err_console = is_console(err), in_console = is_console(in);
    DWORD processes[2] = {};
    const bool own = GetConsoleWindow() != nullptr && GetConsoleProcessList(processes, 2) == 1;
    if (own) FreeConsole();
    auto nowhere = [&](HANDLE handle, bool was_console) { return !handle || handle == INVALID_HANDLE_VALUE || (own && was_console); };
    if (nowhere(err, err_console)) {
        std::error_code ignored;
        fs::create_directories(reports, ignored);
        reopen_standard(stderr, STD_ERROR_HANDLE, reports / "ttyd-stderr.txt", L"w");
    }
    if (nowhere(out, out_console)) reopen_standard(stdout, STD_OUTPUT_HANDLE, L"NUL", L"w");
    if (nowhere(in, in_console)) reopen_standard(stdin, STD_INPUT_HANDLE, L"NUL", L"r");
}
#else
void leave_own_console(const fs::path&) {}
#endif

}  // namespace

#ifdef _WIN32
int wmain(int argc, wchar_t** args) {
    std::vector<std::string> argv;
    for (int i = 0; i < argc; ++i) argv.push_back(display(args[i]));
#else
int main(int argc, char** argv) {
#endif
    const fs::path root = install_root();
    InstallPaths paths{root / "Paper Mario The Thousand Year Door", {}, root / "data/local", root / "knowledge"};
    const fs::path reports = paths.local / "reports";
    leave_own_console(reports);
    bool selftest_audio = false, selftest_audio_game = false, selftest_ui = false, no_mods = false;
    u32 benchmark_rate = 0, first = 0, count = 0;
    bool profile = false;
    std::string inputs;
    fs::path wav, settings_path = root / "data/user/settings.json", game_override, keys_override, script_path;  // --script: a test aid, not in the usage (play_host.h)
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg == "--selftest-audio") selftest_audio = true;
        else if (arg == "--selftest-audio-game") selftest_audio_game = true;
        else if (arg == "--selftest-ui") selftest_ui = true;
        else if (arg == "--no-mods") no_mods = true;
        else if (arg == "--inputs" && i + 1 < argc) inputs = argv[++i];
        else if (arg == "--profile") profile = true;
        else if (arg == "--benchmark-updates" && i + 3 < argc) {
            const auto read = [&](u32& value) {
                const std::string_view word = argv[++i];
                const auto [end, error] = std::from_chars(word.data(), word.data() + word.size(), value);
                return error == std::errc{} && end == word.data() + word.size() && value;
            };
            if (!read(benchmark_rate) || !read(first) || !read(count) || first < 2 || count < 2 || count > 3600 || first > UINT32_MAX - count - 30 ||
                !std::ranges::contains(enhancement_frame_rates(), benchmark_rate)) {
                std::print(stderr, "Choose a fixed frame rate from Enhancements, a start frame of at least 2 and 2 to 3600 frames.\n");
                return 2;
            }
        }
        else if (arg == "--help" || arg == "-h") {
            std::print("{}", kUsage);
            return 0;
        } else if (i + 1 < argc && (arg == "--wav" || arg == "--settings" || arg == "--game" || arg == "--keys" || arg == "--script")) {
            const fs::path value = utf8_path(argv[++i]);
            if (arg == "--wav") wav = value;
            else if (arg == "--script") script_path = value;
            else if (arg == "--settings") settings_path = value;
            else if (arg == "--game") game_override = value;
            else keys_override = value;
        } else {
            std::print(stderr, "unknown option {}\n{}", arg, kUsage);
            return 2;
        }
    }
    if (((!inputs.empty() || profile) && !benchmark_rate) || (benchmark_rate && !script_path.empty())) {
        std::print(stderr, "Use --inputs and --profile only with --benchmark-updates. Window scripts are separate.\n");
        return 2;
    }
    if (selftest_audio) return run_audio_selftest(wav, reports);
    if (selftest_ui) {
        JsonWriter result;
        result.begin_object().field("command", "ttyd --selftest-ui");
        const int code = ui_selftest(result);
        result.field("ok", code == 0).end_object();
        std::print("{}", result.text());
        try {
            write_text(reports / "ttyd-selftest-ui.json", result.text());
        } catch (const std::exception&) {
        }
        return code;
    }
    if (selftest_audio_game) {
        try {
            return audio_game_selftest(paths);  // a started run ends the process with its report
        } catch (const std::exception& e) {
            std::println(stderr, "error: {}", e.what());
            return 3;
        }
    }

    RunOptions options;
    JsonWriter result;
    result.begin_object().field("command", "ttyd");
    int code = 0;
    try {
        const fs::path nacp = paths.local / "control" / "control.nacp";
        if (!fs::is_regular_file(nacp)) fail("{} is missing: run Install.cmd (ttyd-tool extract) first", display(nacp));
        const ApplicationControl control = read_application_control(nacp);
        Settings settings;
        std::vector<SettingsNote> notes;
        settings_load(settings_path, control.supported_languages, settings, notes);
#ifdef TTYD_HAVE_GUEST
        tables_install(&guest_tables());  // the Mods page checks the build's module bounds before the game starts
#endif
        const bool build_failed = std::getenv("TTYD_MOD_BUILD_FAILED") != nullptr;
#ifdef _WIN32
        SetEnvironmentVariableW(L"TTYD_MOD_BUILD_FAILED", nullptr);
#endif
        for (auto& mod : settings.mods) {
            if (no_mods) mod.enabled = false;
            try {
                mod.inspect(mod.enabled ? &platform_config().mods : nullptr);
                if (mod.enabled && mod.needs_build && build_failed)
                    mod.description = "Build failed. This mod is inactive. Disable it or retry. See data/local/reports/mod-build.log.";
            } catch (const std::exception& e) {
                if (mod.enabled) notes.push_back({"mods", mod.folder + " disabled. " + e.what()});
                mod.description = e.what();
                mod.enabled = false;
            }
        }
        for (const SettingsNote& n : notes) std::println(stderr, "settings: {}: {}", n.field, n.message);
        if (benchmark_rate) {
            SettingsUi ui(settings, control.supported_languages, {}, notes);
            ui.script_edit([&](Settings& s) {
                s.enhancements.original = false;
                s.enhancements.frame_rate = benchmark_rate;
            });
            ui.take_changes(settings);
        }
        settings_apply(settings, paths, options);
        paths.game = root / paths.game;
        paths.keys = root / paths.keys;
        if (!game_override.empty()) paths.game = game_override;
        if (!keys_override.empty()) paths.keys = keys_override;
        else if (!game_override.empty()) paths.keys = game_override / "Keys";
        if (benchmark_rate) {
            options.headless = options.capture_off = options.unpaced = options.benchmark_updates = true;
            options.benchmark_profile = profile;
            options.breadcrumbs = true;
            options.save = display(root / "data/user/save");
            options.inputs = inputs;
            options.frames = first + count + 30;
            options.perf_capture = first;
            options.perf_capture_frames = count;
            options.seconds = 180;
            std::println(stderr, "Benchmarking complete updates with {}", frame_rate_label(options.frame_rate));
            return command_run(paths, options, result);
        }
        PlayHostImpl host(settings, settings_path, control.supported_languages, notes);
        host.set_debug_root(paths.local / "debug");
        host.set_romfs_root(paths.local / "romfs");
        {
            std::error_code ec;
            const fs::path absolute_root = root.empty() ? fs::current_path(ec) : fs::absolute(root, ec);  // the folders' relative settings resolve against it, as paths.game does above
            host.set_install_root(ec ? root : absolute_root);
        }
        std::string error;
        if (!host.init_window(error)) fail("the window: {}", error);
        if (options.frame_rate == kFrameRateMatchDisplay) {  // "Match display": the refresh rate of the display the window is on (the enhancement is off while the Original switch is on: that gives 30, not 0)
            const double refresh = host.display_refresh_hz(), hz = frame_rate_match_display(refresh);
            options.frame_rate_exact = hz;
            options.frame_rate = static_cast<u32>(std::lround(hz));
            std::println(stderr, "play: frame rate: match display: the display runs at {:.3f} Hz{}: using {:.3f} Hz", refresh, refresh > 0 ? "" : " (unknown)", hz);
        }
        if (!script_path.empty() && !host.set_script(script_path, error)) fail("the script {}: {}", display(script_path), error);
        options.headless = false;
        options.host = &host;
        options.seconds = 0;  // no time limit: the player ends the run
        code = command_run(paths, options, result);  // returns only when the run could not start; a started run ends the process with its report
    } catch (const Failure& f) {
        result = JsonWriter();
        result.begin_object().field("command", "ttyd").field("ok", false).field("error", f.what());
        std::println(stderr, "error: {}", f.what());
        code = 1;
    } catch (const std::exception& e) {
        result = JsonWriter();
        result.begin_object().field("command", "ttyd").field("ok", false).field("error", std::string("internal error: ") + e.what());
        std::println(stderr, "internal error: {}", e.what());
        code = 3;
    }
    result.end_object();
    std::print("{}", result.text());
    return code;
}
