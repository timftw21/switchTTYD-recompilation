#pragma once
// The input core (DESIGN.txt sections 3 and 8, step 5): what the player or a script holds, how it becomes the controller states the game reads (nn::hid, bind_hid.cpp), the default
// keyboard and gamepad bindings, and the scripted timeline of `run --inputs <file>`. Nothing here knows SDL: the window code (step 5, src/ui) turns SDL events into source names
// ("key:W", "pad:south") and the resolver below does the rest, so the same path serves the keyboard, a gamepad, a script and the self-test.
//
// The game's use of the controller (main 0x3119ec, knowledge/README.md): it asks for the style set FullKey | Handheld | JoyDual on the ids No1 and Handheld, reads the buttons and both
// sticks of GetNpadState, and imports no touch screen function (touch is part of the host state for the settings UI and later, and nothing maps it).
//
// Script format (text, one line per change, '#' starts a comment):
//     present <n>[ for <k>]: <what>
//   <what> is `release`, or any of: a button name (A B X Y L R ZL ZR Plus Minus Left Up Right Down StickL StickR) joined with '+', `stick_l=<x>,<y>`, `stick_r=<x>,<y>`
//   (each from -1 to 1, or an integer from -32767 to 32767), `touch=<x>,<y>` (pixels of the 1280x720 touch screen). The state holds from present <n> on (the present the game is
//   building: 1 is the first), until another line changes it or, with `for <k>`, for k presents and then everything is released. Lines must be in order of present.
//   With the frame-rate enhancement on (`run --frame-rate` above 30, graphics/frame_rate.h) the numbers count game STEPS, the game's own 30 per second, instead of presents: the
//   script's state for step n is set when step n's update pass is chosen, so one script plays at every rate (at 30 Hz a step is a present and nothing changes). `--frames`
//   and `--screenshots` stay in presents.
//   Example:   present 120 for 3: A
//              present 200: stick_l=0,1 Right
//              present 260: release

#include <array>
#include <functional>
#include <map>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "common/bytes.h"
#include "system/platform_state.h"

namespace ttyd {

// nn::hid::NpadButton bits (the game's own mapping, main 0x311b8c, and the SDK's header names for the rest).
namespace npad_button {
inline constexpr u64 A = 1ull << 0, B = 1ull << 1, X = 1ull << 2, Y = 1ull << 3, StickL = 1ull << 4, StickR = 1ull << 5, L = 1ull << 6, R = 1ull << 7, ZL = 1ull << 8, ZR = 1ull << 9,
                     Plus = 1ull << 10, Minus = 1ull << 11, Left = 1ull << 12, Up = 1ull << 13, Right = 1ull << 14, Down = 1ull << 15;
// Set by the service when a stick is tilted far enough (see kStickButtonThreshold).
inline constexpr u64 StickLLeft = 1ull << 16, StickLUp = 1ull << 17, StickLRight = 1ull << 18, StickLDown = 1ull << 19, StickRLeft = 1ull << 20, StickRUp = 1ull << 21, StickRRight = 1ull << 22,
                     StickRDown = 1ull << 23;
inline constexpr u64 Face = A | B | X | Y, DPad = Left | Up | Right | Down, Physical = 0xFFFFull, Virtual = 0xFF0000ull;
}  // namespace npad_button

// nn::hid::NpadStyleSet bits.
namespace npad_style {
inline constexpr u32 FullKey = 1u << 0, Handheld = 1u << 1, JoyDual = 1u << 2, JoyLeft = 1u << 3, JoyRight = 1u << 4;
}

// ASSUMPTION: the service sets the virtual stick-direction buttons (StickLLeft ... StickRDown) when an axis passes half of its range. No threshold is in the binary (the SDK
// reads the states from the service's shared memory page). The game does read these bits (main 0x311c8c to 0x311cac copies them into its pad flags) and its menus test them together with the D-pad
// (main 0x9ae804, 0x9af128, 0x4b354c), so this value decides how far a stick must be tilted to move a menu cursor. The console's own threshold is unknown.
inline constexpr s32 kStickMax = 32767, kStickButtonThreshold = 16384;

struct HostTouch {
    u32 id = 0;
    s32 x = 0, y = 0;  // pixels of the 1280x720 touch screen
};

// What is held now: physical buttons (npad_button bits), the sticks in -32767..32767 (y up) and up to 10 touch points. All zero is a controller at rest.
struct HostInput {
    u64 buttons = 0;
    s32 stick_l[2] = {0, 0};
    s32 stick_r[2] = {0, 0};
    std::array<HostTouch, 10> touch{};
    u32 touch_count = 0;
    bool operator==(const HostInput&) const;
};

// The state the game reads for a controller of `style` (one npad_style bit). Buttons are limited to what the style has, the sticks are clamped to the circle of radius 32767 and the
// virtual stick-direction buttons are derived. False for a style that is not mapped (the single Joy-Con styles: the game does not ask for them).
bool npad_values_for_style(const HostInput& input, u32 style, NpadValues& out);

// ---- bindings ---------------------------------------------------------------------------------------------------------------------------------------
//
// A binding names a source and a target. Sources: "key:<name>" (SDL's scancode names: W, Space, Return, Left, Up, ...), "pad:<name>" for a gamepad button (south east west north back
// start left_stick right_stick left_shoulder right_shoulder dpad_up dpad_down dpad_left dpad_right) and "axis:<name>" for a gamepad axis with a direction (leftx- leftx+ lefty- lefty+
// rightx- rightx+ righty- righty+ lefttrigger+ righttrigger+; -y is up, as SDL has it). Targets: a button name of the script format, or "stick_l.left|right|up|down" and "stick_r.…".
struct InputBinding {
    const char* source;
    const char* target;
};
// The default keyboard (the layout common to Switch emulators: WASD and IJKL for the sticks, the arrow keys for the D-pad) and gamepad (by position: the east face button is A).
std::span<const InputBinding> default_keyboard_bindings();
std::span<const InputBinding> default_gamepad_bindings();

// Whether a binding's source and target are names the core knows (the settings check a remapped list with them). A key's name is any printable name of up to 32 characters (SDL's
// scancode names, which the core cannot list without SDL); a pad button and an axis with its direction are from the lists above; a target is a button name or stick_l/stick_r with a direction.
bool input_source_valid(std::string_view source);
bool input_target_valid(std::string_view target);

// What the sources held down add up to. `pressed` holds the names of the buttons and keys down ("key:W", "pad:south"); `axes` holds a gamepad axis' value in -1..1 by name without
// a direction ("leftx"). A source with a direction ("axis:leftx+") counts as pressed when the axis is that way past the dead zone (0.15), and drives a stick target with its value.
HostInput host_input_from_sources(const std::set<std::string>& pressed, const std::map<std::string, float>& axes, std::span<const InputBinding> bindings);
// The same for two binding lists at once (keyboard and gamepad together: the larger magnitude of each axis wins, buttons are ORed).
HostInput host_input_from_sources(const std::set<std::string>& pressed, const std::map<std::string, float>& axes, std::span<const InputBinding> first, std::span<const InputBinding> second);

// ---- scripts ------------------------------------------------------------------------------------------------------------------------------------------

struct InputScriptStep {
    u64 present = 0;       // from this present on
    u64 duration = 0;      // presents it holds for, then everything is released (0: until the next step)
    HostInput input;
    u32 line = 0;
};
struct InputScript {
    std::vector<InputScriptStep> steps;
};
bool input_script_parse(std::string_view text, InputScript& out, std::string& error);
// What is held while the game builds present `present` (1 is the first).
HostInput input_script_at(const InputScript& script, u64 present);

// ---- the run's use of it ------------------------------------------------------------------------------------------------------------------------------

// `run --inputs <file>`: the script the run feeds to the controller. Before the guest starts the state for present 1 is set; after each present n the state for present n + 1 is.
void input_script_start(InputScript script);
void input_script_after_present(u64 presents_done);
void input_report(JsonWriter& json);

// The self-test (ttyd-tool selftest): the mapping, the bindings and the script parser.
void input_selftest(const std::function<void(std::string_view, bool)>& check);

}  // namespace ttyd
