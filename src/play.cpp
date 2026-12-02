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
// Written for the first GPU session: building it is checked, running a window is not (the GPU is off limits until the driver has been reset). The run's report is written to
// data/local/reports/run.json when the window closes or the game stops, as the headless run's is.

#include <SDL3/SDL_version.h>
#include <imgui.h>

#include <cmath>
#include <print>
#include <string>
#include <string_view>

#include "common/file.h"
#include "common/json.h"
#include "graphics/frame_rate.h"
#include "install/install.h"
#include "system/boot.h"
#include "system/platform_config.h"
#include "system/settings.h"
#include "ui/audio_game_test.h"
#include "ui/audio_selftest.h"
#include "ui/play_host.h"
#include "ui/ui_selftest.h"

using namespace ttyd;

namespace {

constexpr const char* kUsage = R"(usage: ttyd [--settings <file>] [--game <dir>] [--keys <dir>]
       ttyd --selftest-audio [--wav <file>]
       ttyd --selftest-audio-game
       ttyd --selftest-ui
Play the game (needs ttyd-tool extract and recompile first). F1 or the gamepad's Guide button opens the settings; closing the window ends the run.
Debugging: F9 captures the next frame whole (the pixel under the mouse is traced through it; Shift+F9 also keeps each command's changes), F10 records
5 seconds of performance (F10 again ends it early). Both write to data/local/debug; ttyd-tool frame and ttyd-tool perf read them.
)";

int run_audio_selftest(const fs::path& wav) {
    const fs::path reports = "data/local/reports";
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

}  // namespace

int main(int argc, char** argv) {
    bool selftest_audio = false, selftest_audio_game = false, selftest_ui = false;
    fs::path wav, settings_path = "data/user/settings.json", game_override, keys_override, script_path;  // --script: a test aid, not in the usage (play_host.h)
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg == "--selftest-audio") selftest_audio = true;
        else if (arg == "--selftest-audio-game") selftest_audio_game = true;
        else if (arg == "--selftest-ui") selftest_ui = true;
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
    if (selftest_audio) return run_audio_selftest(wav);
    if (selftest_ui) {
        JsonWriter result;
        result.begin_object().field("command", "ttyd --selftest-ui");
        const int code = ui_selftest(result);
        result.field("ok", code == 0).end_object();
        std::print("{}", result.text());
        try {
            write_text(fs::path("data/local/reports") / "ttyd-selftest-ui.json", result.text());
        } catch (const std::exception&) {
        }
        return code;
    }
    if (selftest_audio_game) {
        try {
            return audio_game_selftest(InstallPaths{"Paper Mario The Thousand Year Door", {}, "data/local", "knowledge"});  // a started run ends the process with its report
        } catch (const std::exception& e) {
            std::println(stderr, "error: {}", e.what());
            return 3;
        }
    }

    InstallPaths paths{"Paper Mario The Thousand Year Door", {}, "data/local", "knowledge"};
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
        for (const SettingsNote& n : notes) std::println(stderr, "settings: {}: {}", n.field, n.message);
        settings_apply(settings, paths, options);
        if (!game_override.empty()) paths.game = game_override;
        if (!keys_override.empty()) paths.keys = keys_override;
        else if (!game_override.empty()) paths.keys = game_override / "Keys";
        PlayHostImpl host(settings, settings_path, control.supported_languages, notes);
        host.set_debug_root(paths.local / "debug");
        host.set_romfs_root(paths.local / "romfs");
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
