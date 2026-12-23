#include "ui/ui_selftest.h"

#include <imgui.h>
#include <imgui_internal.h>

#include <algorithm>
#include <format>
#include <string>
#include <vector>

#include "system/render_resolution.h"
#include "ui/display.h"
#include "ui/game_font.h"
#include "ui/play_host.h"
#include "ui/settings_ui.h"

namespace ttyd {

int ui_selftest(JsonWriter& result) {
    int failures = 0;
    result.key("tests").begin_array();
    auto check = [&](std::string_view name, bool ok, const std::string& detail = {}) {
        result.begin_object().field("name", name).field("ok", ok);
        if (!detail.empty()) result.field("detail", detail);
        result.end_object();
        if (!ok) ++failures;
    };

    {  // the game's font file: an sfnt behind a header, XORed word by word (game_font.h)
        const std::vector<u8> sfnt = {'O', 'T', 'T', 'O', 0, 1, 2, 3, 0xF0, 0x0D, 0xBE, 0xEF, 9, 8, 7, 6};
        std::vector<u8> file = encode_nintendo_font(sfnt, 0x49621806u);
        const bool decoded = decode_nintendo_font(file) == sfnt;
        file[5] ^= 1;  // a size that does not match the file
        check("the game's font format decodes, and a damaged header is refused", decoded && decode_nintendo_font(file).empty() && decode_nintendo_font(sfnt).empty());
    }

    {  // where the picture goes in the window (display.h picture_rectangle): fit and stretch follow the frame's crop, integer the game's own size (crop / the frame's resolution scale)
        auto place = [](u32 crop_w, u32 crop_h, u32 scale, const char* scaling, u32 window_w, u32 window_h) {
            PresentedFrame frame;
            frame.set_crop(0, 0, crop_w / scale, crop_h / scale, RenderScale::whole(scale));
            DisplayConfig config;
            config.scaling = scaling;
            s32 position[2] = {}, size[2] = {};
            picture_rectangle(frame, config, window_w, window_h, position, size);
            return std::format("{}x{} at {},{}", size[0], size[1], position[0], position[1]);
        };
        const std::string a = place(1920, 1080, 1, "integer", 2560, 1440), b = place(3840, 2160, 2, "integer", 2560, 1440), c = place(3840, 2160, 2, "fit", 2560, 1440), d = place(3840, 2160, 2, "stretch", 2560, 1440);
        const std::string e = place(3840, 2160, 2, "integer", 3840, 2160), f = place(2560, 1440, 2, "integer", 1920, 1080), g = place(7680, 4320, 4, "integer", 1280, 720), h = place(1920, 1080, 1, "integer", 3840, 2160);
        check(std::format("the picture's rectangle: a 1x frame in 2560x1440 by whole multiples is {}; a 2x frame (3840x2160) in the same window is {} (the game's size, not 0.67 of the image), by fit {} and by stretch {}", a, b, c, d),
              a == "1920x1080 at 320,180" && b == "1920x1080 at 320,180" && c == "2560x1440 at 0,0" && d == "2560x1440 at 0,0");
        check(std::format("a 2x frame in a 3840x2160 window is {} by whole multiples (two of the game's), a handheld 2x frame (2560x1440, the game's 1280x720) in 1920x1080 is {}, a 4x frame in a 1280x720 window falls back to fit: {}, a 1x frame in 3840x2160 is {}", e, f, g, h),
              e == "3840x2160 at 0,0" && f == "1280x720 at 320,180" && g == "1280x720 at 0,0" && h == "3840x2160 at 0,0");
    }

    {  // the aspect-ratio enhancement's pictures (21:9 is 2560x1080 docked, 1706x720 handheld): the crop is the picture, so a wide frame fills a wide window, bars a 16:9 one by the sides or the top and bottom
        auto place = [](u32 crop_w, u32 crop_h, u32 scale, const char* scaling, u32 window_w, u32 window_h) {
            PresentedFrame frame;
            frame.set_crop(0, 0, crop_w / scale, crop_h / scale, RenderScale::whole(scale));
            DisplayConfig config;
            config.scaling = scaling;
            s32 position[2] = {}, size[2] = {};
            picture_rectangle(frame, config, window_w, window_h, position, size);
            return std::format("{}x{} at {},{}", size[0], size[1], position[0], position[1]);
        };
        const std::string a = place(2560, 1080, 1, "fit", 2560, 1080), b = place(2560, 1080, 1, "integer", 2560, 1440), c = place(1706, 720, 1, "integer", 2560, 1440);
        const std::string d = place(1920, 1080, 1, "fit", 2560, 1080), e = place(5120, 2160, 2, "integer", 2560, 1080), f = place(2560, 1080, 1, "fit", 1920, 1080);
        check(std::format("a 21:9 frame (2560x1080) fills a 2560x1080 window ({}), shows at {} by whole multiples in 2560x1440 and as {} for the handheld 1706x720; a 16:9 frame in the 21:9 window is {} (bars at the sides), a 2x 21:9 frame "
                          "is {} (the game's own size) and a 21:9 frame fits a 16:9 window as {}",
                          a, b, c, d, e, f),
              a == "2560x1080 at 0,0" && b == "2560x1080 at 0,180" && c == "1706x720 at 427,360" && d == "1920x1080 at 320,0" && e == "2560x1080 at 0,0" && f == "1920x810 at 0,135");
    }

    for (u32 height : {1080u, 1440u}) {
        for (bool docked : {false, true}) {
            const u32 w = docked ? 1920 : 1280, h = docked ? 1080 : 720;
            const RenderScale scale = render_resolution(height).scale(docked);
            PresentedFrame frame;
            frame.set_crop(0, 0, w, h, scale);
            DisplayConfig config;
            config.scaling = "integer";
            s32 pos[2], size[2];
            picture_rectangle(frame, config, w, h, pos, size);
            check(std::format("{}p preset in {} mode", height, docked ? "docked" : "handheld"),
                  frame.crop[2] == height * 16 / 9 && frame.crop[3] == height && size[0] == s32(w) && size[1] == s32(h));
        }
    }

#ifdef _WIN32
    check("Restart game starts ttyd without its --no-mods and leaves the rest of the command line as it was",
          without_no_mods(LR"("C:\a --no-mods b\ttyd.exe" --no-mods --settings "x --no-mods y" --no-mods)") == LR"("C:\a --no-mods b\ttyd.exe" --settings "x --no-mods y")" &&
              without_no_mods(L"ttyd.exe --no-modsx") == L"ttyd.exe --no-modsx" && without_no_mods(L"ttyd.exe") == L"ttyd.exe");
#endif

    IMGUI_CHECKVERSION();

    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.IniFilename = nullptr;
    io.DisplaySize = ImVec2(1280, 720);
    io.BackendFlags |= ImGuiBackendFlags_RendererHasTextures;  // no renderer here: the font atlas is asked for and never uploaded
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard | ImGuiConfigFlags_NavEnableGamepad;
    io.Fonts->AddFontDefault();

    constexpr u32 kAllLanguages = 0xFFFF;
    std::vector<SettingsNote> notes;
    notes.push_back({"display.scaling", "a note the Advanced page lists"});
    Settings settings = settings_defaults(kAllLanguages);
    settings.mods = {{"Mods/Art", true, "3 files", true}, {"Mods/Text", false, "2 files", true}};
    SettingsUi ui(settings, kAllLanguages, {"Speakers (selftest)", "Headphones (selftest)"}, notes);
    ui.set_slide_seconds(0);  // the checks below click at fixed places: the window is in place at once (the slide has its own check at the end)

    // one frame; returns the vertices the overlay drew
    auto frame = [&]() {
        io.DeltaTime = 1.0f / 60.0f;
        ImGui::NewFrame();
        ui.draw();
        ImGui::Render();
        return ImGui::GetDrawData() ? ImGui::GetDrawData()->TotalVtxCount : 0;
    };
    for (int i = 0; i < 3; ++i) frame();  // the first frames build the atlas request
    check("the settings window closed draws nothing (no statistics asked for)", frame() == 0);
    {
        Settings with_stats = settings;
        with_stats.advanced.show_overlay = true;
        SettingsUi stats_ui(with_stats, kAllLanguages, {}, {});
        stats_ui.set_diagnostics({"game 30.0 fps", "audio 48000 Hz"});
        int vertices = 0;
        for (int i = 0; i < 3; ++i) {  // an auto-sized window draws from its second frame
            io.DeltaTime = 1.0f / 60.0f;
            ImGui::NewFrame();
            stats_ui.draw();
            ImGui::Render();
            vertices = ImGui::GetDrawData()->TotalVtxCount;
        }
        check("the statistics overlay draws while the window is closed", vertices > 0, std::format("{} vertices", vertices));
    }
    ui.set_diagnostics({"game 30.0 fps | display pass 0.20 ms", "audio 48000 Hz | underruns 0"});
    ui.set_open(true);
    bool every_page = true;
    std::string drawn;
    for (int page = 0; page < SettingsUi::kPageCount; ++page) {
        ui.open_page(page);
        frame();
        const int vertices = frame();
        every_page &= vertices > 0;
        drawn += std::format("{}{}", page ? "," : "", vertices);
    }
    check("the open window draws on every page", every_page, "vertices per page: " + drawn);
    {  // the keyboard and the gamepad start on the page's first setting, and Down moves to the next one inside the list
        ImGuiContext& g = *ImGui::GetCurrentContext();
        ui.open_page(1);
        for (int i = 0; i < 3; ++i) frame();
        const ImGuiID first = g.NavId;
        const std::string first_window = g.NavWindow ? g.NavWindow->Name : "(none)";
        io.AddKeyEvent(ImGuiKey_DownArrow, true);
        frame();
        io.AddKeyEvent(ImGuiKey_DownArrow, false);
        frame();
        frame();
        const std::string second_window = g.NavWindow ? g.NavWindow->Name : "(none)";
        check("the first setting is picked when a page opens, and Down picks the next", first != 0 && g.NavId != 0 && g.NavId != first && first_window.find("rows") != std::string::npos &&
                                                                                          second_window == first_window,
              std::format("first {:08x} in {}, then {:08x} in {}", first, first_window, g.NavId, second_window));
    }
    {  // the mouse picks the row it moves onto (Display's second, at 1280x720), and the row stays picked when the mouse leaves the list
        ImGuiContext& g = *ImGui::GetCurrentContext();
        ui.open_page(1);
        io.AddMousePosEvent(20, 400);  // a first position: ImGui gives no movement for it
        for (int i = 0; i < 3; ++i) frame();
        const ImGuiID first = g.NavId;
        io.AddMousePosEvent(300, 256);
        frame();
        frame();
        const ImGuiID hovered = g.NavId;
        io.AddMousePosEvent(20, 400);
        frame();
        frame();
        check("the mouse picks the row it moves onto, and it stays picked after the mouse leaves", first != 0 && hovered != 0 && hovered != first && g.NavId == hovered,
              std::format("first {:08x}, under the mouse {:08x}, after it left {:08x}", first, hovered, g.NavId));
    }
    {  // Restart game asks first with the safe answer picked: Enter on it keeps playing; Left then Enter answers Restart, which the host takes once
        ImGuiContext& g = *ImGui::GetCurrentContext();
        auto press = [&](ImGuiKey key) {
            io.AddKeyEvent(key, true);
            frame();
            io.AddKeyEvent(key, false);
            frame();
            frame();
        };
        auto asking = [&] { return g.NavWindow && std::string_view(g.NavWindow->Name) == "Restart the game?"; };
        const bool before = ui.take_restart();
        io.AddMousePosEvent(1035, 116);  // the fixed restart button beside the Display title
        frame();
        io.AddMouseButtonEvent(0, true);
        frame();
        io.AddMouseButtonEvent(0, false);
        for (int i = 0; i < 4; ++i) frame();
        const bool asked = asking();
        ImGuiWindow* question = ImGui::FindWindowByName("Restart the game?");
        const bool safe_picked = question && g.NavId == question->GetID("no");  // the mouse moved last (above): as when a click asks the question
        press(ImGuiKey_Enter);
        const bool still_asking = asking(), taken_on_enter = ui.take_restart(), kept = !still_asking && !taken_on_enter;
        const std::string focus_after_enter = g.NavWindow ? g.NavWindow->Name : "(none)";
        ui.ask_restart();
        for (int i = 0; i < 4; ++i) frame();
        const bool asked_again = asking();
        press(ImGuiKey_LeftArrow);
        press(ImGuiKey_Enter);
        const bool restart = ui.take_restart(), once = !ui.take_restart();
        check("Restart game asks first with Keep playing picked, the first Enter keeps playing (even after the mouse), and Restart (Left, Enter) is taken once",
              !before && asked && safe_picked && kept && asked_again && restart && once && !asking(),
              std::format("asked {}, Keep playing picked {}; after Enter still asking {}, restart taken {}, focus {}; asked again {}, restart taken {}, taken once {}, window after: {}", asked, safe_picked, still_asking,
                          taken_on_enter, focus_after_enter, asked_again, restart, once, g.NavWindow ? g.NavWindow->Name : "(none)"));
    }
    {  // Controls: Keyboard and Gamepad at the top choose the list. The selected one is picked as the page opens, even when the restart button had the focus (Up from a page's
       // first setting; it also has it after Keep playing): drawn after the rows, the button kept it. Right then Enter shows the gamepad's bindings, a click on Keyboard the keyboard's again.
        ImGuiContext& g = *ImGui::GetCurrentContext();
        auto press = [&](ImGuiKey key) {
            io.AddKeyEvent(key, true);
            frame();
            io.AddKeyEvent(key, false);
            frame();
            frame();
        };
        press(ImGuiKey_UpArrow);  // from the Advanced page's first setting, where the restart question left the focus
        const ImGuiWindow* settings_window = ImGui::FindWindowByName("##settings");
        const bool from_restart = settings_window && g.NavId == ImGui::GetIDWithSeed("restart", nullptr, settings_window->ID);
        ui.open_page(4);
        for (int i = 0; i < 3; ++i) frame();
        // the items' IDs as the page makes them: the page's own rows window (made under the page's ID), then the switch's buttons ("devices", 0 and 1) or a binding row (n for the
        // keyboard's, 1000 + n for the gamepad's)
        const ImGuiWindow* rows = nullptr;  // the one rows window drawn this frame
        for (const ImGuiWindow* w : g.Windows)
            if (w->Active && std::string_view(w->Name).starts_with("##settings/rows_")) rows = w;
        const ImGuiID page_id = rows ? rows->ID : 0;
        auto choice = [&](int i) { return ImGui::GetIDWithSeed("choice", nullptr, ImGui::GetIDWithSeed(i, ImGui::GetIDWithSeed("devices", nullptr, page_id))); };
        auto target = [&](int row) { return ImGui::GetIDWithSeed("target", nullptr, ImGui::GetIDWithSeed(row, page_id)); };
        const bool keyboard_first = g.NavId == choice(0);
        press(ImGuiKey_DownArrow);
        const bool keyboard_list = g.NavId == target(0);
        press(ImGuiKey_UpArrow);
        press(ImGuiKey_RightArrow);
        const bool on_gamepad = g.NavId == choice(1);
        press(ImGuiKey_Enter);
        press(ImGuiKey_DownArrow);
        const bool gamepad_list = g.NavId == target(1000);
        io.AddMousePosEvent(400, 190);  // the Keyboard button, at 1280x720
        frame();
        io.AddMouseButtonEvent(0, true);
        frame();
        io.AddMouseButtonEvent(0, false);
        frame();
        frame();
        press(ImGuiKey_DownArrow);
        const bool keyboard_again = g.NavId == target(0);
        Settings unchanged;
        const bool nothing_changed = !ui.take_changes(unchanged) && unchanged == settings;
        check("Controls shows one list at a time: Keyboard is picked as the page opens (from the restart button too), Right then Enter shows the gamepad's bindings, a click on Keyboard the "
              "keyboard's again, and no setting changes",
              from_restart && keyboard_first && keyboard_list && on_gamepad && gamepad_list && keyboard_again && nothing_changed,
              std::format("came from the restart button {}; Keyboard picked first {}, then its list {}; Gamepad picked {}, its list {}; Keyboard's list after the click {}; settings unchanged {}",
                          from_restart, keyboard_first, keyboard_list, on_gamepad, gamepad_list, keyboard_again, nothing_changed));
        io.AddMousePosEvent(20, 400);
        frame();
    }
    {  // Game files: each folder row shows the folder ttyd reads as a full path (the dialog starts there) and choosing one asks the host for the folder dialog, once. The answer is
       // saved relative to ttyd's folder when inside it, the game files folder's own Keys folder as empty (the keys then follow the game files), a cancel changes nothing.
        auto press = [&](ImGuiKey key) {
            io.AddKeyEvent(key, true);
            frame();
            io.AddKeyEvent(key, false);
            frame();
            frame();
        };
#ifdef _WIN32
        const fs::path root = "C:/ttyd-selftest";
        const std::string elsewhere = "D:\\keys", elsewhere_saved = "D:/keys";
#else
        const fs::path root = "/ttyd-selftest";
        const std::string elsewhere = "/keys", elsewhere_saved = "/keys";
#endif
        auto full = [&](const fs::path& p) {
            fs::path normal = (root / p).lexically_normal();
            return display(normal.make_preferred());
        };
        ui.set_install_root(root);
        ui.open_page(0);
        for (int i = 0; i < 3; ++i) frame();
        std::string start;
        const bool none_before = !ui.take_folder_request(start);
        auto choose = [&](const std::string& answer) {  // Enter on the picked row, the request taken as the host takes it, then the dialog's answer
            press(ImGuiKey_Enter);
            std::string asked;
            const bool requested = ui.take_folder_request(asked) && !ui.take_folder_request(start);
            ui.deliver_folder(answer);
            frame();
            Settings now;
            ui.take_changes(now);
            return std::pair{requested ? asked : std::string("(no request)"), now.game};
        };
        const auto [game_start, game] = choose(full("Games/TTYD"));
        press(ImGuiKey_DownArrow);
        const auto [keys_start, keys] = choose(elsewhere);
        const auto [keys_start_2, keys_following] = choose(full("Games/TTYD/Keys"));
        const auto [keys_start_3, cancelled] = choose("");
        const bool ok = none_before && game_start == full("Paper Mario The Thousand Year Door") && game.game_dir == "Games/TTYD" && keys_start == full("Games/TTYD/Keys") &&
                        keys.keys_dir == elsewhere_saved && keys_start_2 == display(fs::path(elsewhere).make_preferred()) && keys_following.keys_dir.empty() &&
                        keys_start_3 == full("Games/TTYD/Keys") && cancelled.game_dir == "Games/TTYD" && cancelled.keys_dir.empty();
        check("Game files and Keys show full paths, open the folder dialog there once per choice, and save the answer relative to ttyd's folder (the game's own Keys folder as empty)", ok,
              std::format("game files from {} saved as {}; keys from {} saved as {}, from {} saved as '{}'; after a cancel (from {}) '{}' and '{}'", game_start, game.game_dir, keys_start,
                          keys.keys_dir, keys_start_2, keys_following.keys_dir, keys_start_3, cancelled.game_dir, cancelled.keys_dir));
        ui.script_edit([&](Settings& s) { s.game = settings.game; });  // as it was, for the checks below
        Settings unused;
        ui.take_changes(unused);
        ui.set_install_root({});
    }
    {  // Enhancements: frame rates in FPS; the Resolution multiples with the height they give, without the fixed heights that equal one of them (a saved one shows as the multiple)
        auto join = [](const std::vector<std::string>& labels) {
            std::string text;
            for (const std::string& l : labels) text += (text.empty() ? "" : ", ") + l;
            return text;
        };
        const std::string docked = join(resolution_choice_labels(true)), handheld = join(resolution_choice_labels(false));
        const std::string rates = frame_rate_label(30) + ", " + frame_rate_label(60) + ", " + frame_rate_label(kFrameRateMatchDisplay);
        const int saved_1440_handheld = resolution_choice(1440, false), saved_1080_docked = resolution_choice(1080, true), saved_1440_docked = resolution_choice(1440, true);
        check("Enhancements labels frame rates in FPS and each Resolution multiple with its height; a saved fixed height equal to a multiple shows as the multiple",
              rates == "30 FPS (the game's own), 60 FPS, Match display" && docked == "1x (1080p native), 1440p, 2x (2160p), 3x (3240p), 4x (4320p)" &&
                  handheld == "1x (720p native), 1080p, 2x (1440p), 3x (2160p), 4x (2880p)" && saved_1440_handheld == 2 && saved_1080_docked == 0 && saved_1440_docked == 1,
              std::format("frame rates: {}; docked: {}; handheld: {}; a saved 1440p handheld shows as choice {}, 1080p docked as {}, 1440p docked as {}", rates, docked, handheld,
                          saved_1440_handheld, saved_1080_docked, saved_1440_docked));
    }
    {  // Only settings that need a restart change the button on other pages.
        Settings started = settings;
        started.enhancements.original = false;
        SettingsUi pending_ui(started, kAllLanguages, {}, {});
        pending_ui.set_slide_seconds(0);
        pending_ui.set_open(true);
        pending_ui.open_page(1);
        auto draw_pending = [&] {
            io.DeltaTime = 1.0f / 60.0f;
            ImGui::NewFrame();
            pending_ui.draw();
            ImGui::Render();
            return ImGui::GetDrawData()->TotalVtxCount;
        };
        for (int i = 0; i < 3; ++i) draw_pending();
        const int plain = draw_pending();
        pending_ui.script_edit([](Settings& s) {
            s.enhancements.frame_rate = s.enhancements.frame_rate == 60 ? 120 : 60;
            s.enhancements.resolution_scale = s.enhancements.resolution_scale == 2 ? 1 : 2;
        });
        for (int i = 0; i < 2; ++i) draw_pending();
        const int live = draw_pending();
        pending_ui.script_edit([](Settings& s) { s.advanced.vk_validation = !s.advanced.vk_validation; });
        draw_pending();
        const int with_restart = draw_pending();
        pending_ui.script_edit([&](Settings& s) { s.advanced.vk_validation = started.advanced.vk_validation; });
        draw_pending();
        const int reverted = draw_pending();
        check("the restart button stays unchanged for frame rate and resolution, reflects validation and clears when reverted", live == plain && with_restart > plain && reverted == plain,
              std::format("{} vertices, then {}, {}, {}", plain, live, with_restart, reverted));
        Settings unused;
        pending_ui.take_changes(unused);
    }
    Settings taken;
    check("looking at the pages changes nothing", !ui.take_changes(taken) && taken == settings);
    ui.set_open(false);
    check("closing it again draws nothing", frame() == 0 && !ui.is_open());
    check("a rebinding is not waiting for a key unless the player asked for one", !ui.capturing());
    {  // The window slides up from below the screen in half a second, in steps no more than about 1.6 times the average, and back down as it closes: drawn, but deaf to the keys,
       // until it has left the screen. draw() asks the display for a frame at every refresh while it moves, and not at rest.
        SettingsUi slide_ui(settings, kAllLanguages, {}, {});
        bool moving = false;
        auto draw_slide = [&](int frames) {
            int vertices = 0;
            for (int i = 0; i < frames; ++i) {
                io.DeltaTime = 1.0f / 60.0f;
                ImGui::NewFrame();
                moving = slide_ui.draw();
                ImGui::Render();
                vertices = ImGui::GetDrawData() ? ImGui::GetDrawData()->TotalVtxCount : 0;
            }
            return vertices;
        };
        auto top = [] {  // the highest point the window drew this frame (the tabs), or -1 when it drew nothing
            ImGuiWindow* w = ImGui::FindWindowByName("##settings");
            if (!w || !w->Active || w->DrawList->VtxBuffer.Size == 0) return -1.0f;
            float y = w->DrawList->VtxBuffer[0].pos.y;
            for (const ImDrawVert& v : w->DrawList->VtxBuffer) y = std::min(y, v.pos.y);
            return y;
        };
        auto press_slide = [&](ImGuiKey key) {
            io.AddKeyEvent(key, true);
            draw_slide(1);
            io.AddKeyEvent(key, false);
            draw_slide(2);
        };
        slide_ui.open_page(1);
        slide_ui.set_open(true);
        draw_slide(1);
        const bool starts_where_it_was = top() < 0 && moving;  // a slide from rest: its first frame does not count the time since the pass before
        std::vector<float> tops;
        bool moving_midway = false;
        for (int i = 0; i < 40; ++i) {  // two thirds of a second
            draw_slide(1);
            tops.push_back(top());
            if (i == 15) moving_midway = moving;
        }
        const float placed = tops.back();
        const size_t rest = static_cast<size_t>(std::find(tops.begin(), tops.end(), placed) - tops.begin());  // the frame it came to rest on
        float largest = 0;
        bool upward = true;
        for (size_t i = 1; i < tops.size(); ++i) {
            largest = std::max(largest, tops[i - 1] - tops[i]);
            upward &= tops[i] <= tops[i - 1];
        }
        const float average = (tops.front() - placed) / static_cast<float>(std::max<size_t>(rest, 1));
        // the first row takes the focus while still below the screen: nothing may scroll to bring it into view (the window would come to rest too high)
        const ImGuiWindow* window = ImGui::FindWindowByName("##settings");
        const float scrolled = window ? window->Scroll.y : -1.0f;
        check("opening slides the window up from below the screen in half a second, in even steps, to where it rests when shown at once",
              starts_where_it_was && tops.front() > 600 && upward && rest >= 26 && rest <= 31 && largest <= 1.7f * average && placed >= 0 && placed < 40 && scrolled == 0 && moving_midway &&
                  !moving && slide_ui.is_visible(),
              std::format("top at the first frame {:.0f}, at rest {:.0f} after {} frames at 60 per second; steps of {:.1f} on average, {:.0f} at most; window scrolled by {:.0f}", tops.front(),
                          placed, rest + 1, average, largest, scrolled));
        Settings unused;
        slide_ui.take_changes(unused);
        press_slide(ImGuiKey_RightArrow);
        const bool open_takes_keys = slide_ui.take_changes(unused);
        slide_ui.set_open(false);
        const int closing = draw_slide(1);
        const float leaving = top();
        const bool closing_moves = moving;
        press_slide(ImGuiKey_RightArrow);
        const bool closing_takes_keys = slide_ui.take_changes(unused);
        draw_slide(12);  // a quarter of a second after closing
        const float half_gone = top();
        const bool still_shown = slide_ui.is_visible() && !slide_ui.is_open();
        const int gone = draw_slide(20);  // past the half second
        check("closing slides the window back down, ignoring the keys, until it has left the screen in half a second",
              open_takes_keys && !closing_takes_keys && closing > 0 && closing_moves && leaving == placed && half_gone > leaving && still_shown && gone == 0 && !moving && !slide_ui.is_visible(),
              std::format("Right changed a setting while open {}, while closing {}; top {:.0f} as it closes, {:.0f} a quarter of a second later; drawn then {}, after half a second {} vertices",
                          open_takes_keys, closing_takes_keys, leaving, half_gone, still_shown, gone));
    }
    ImGui::DestroyContext();
    result.end_array();
    return failures == 0 ? 0 : 1;
}

}  // namespace ttyd
