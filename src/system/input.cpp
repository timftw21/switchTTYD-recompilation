// The input core (input.h).

#include "system/input.h"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstring>
#include <format>
#include <mutex>

#include "system/platform_config.h"

namespace ttyd {

bool HostInput::operator==(const HostInput& other) const {
    if (buttons != other.buttons || stick_l[0] != other.stick_l[0] || stick_l[1] != other.stick_l[1] || stick_r[0] != other.stick_r[0] || stick_r[1] != other.stick_r[1] || touch_count != other.touch_count)
        return false;
    for (u32 i = 0; i < touch_count; ++i)
        if (touch[i].id != other.touch[i].id || touch[i].x != other.touch[i].x || touch[i].y != other.touch[i].y) return false;
    return true;
}

namespace {

struct ButtonName {
    const char* name;
    u64 bit;
};
constexpr ButtonName kButtons[] = {{"A", npad_button::A},       {"B", npad_button::B},         {"X", npad_button::X},       {"Y", npad_button::Y},       {"StickL", npad_button::StickL},
                                   {"StickR", npad_button::StickR}, {"L", npad_button::L},     {"R", npad_button::R},       {"ZL", npad_button::ZL},     {"ZR", npad_button::ZR},
                                   {"Plus", npad_button::Plus}, {"Minus", npad_button::Minus}, {"Left", npad_button::Left}, {"Up", npad_button::Up},     {"Right", npad_button::Right},
                                   {"Down", npad_button::Down}};

bool equal_nocase(std::string_view a, std::string_view b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i)
        if (std::tolower(static_cast<unsigned char>(a[i])) != std::tolower(static_cast<unsigned char>(b[i]))) return false;
    return true;
}

bool button_named(std::string_view name, u64& bit) {
    for (const ButtonName& b : kButtons)
        if (equal_nocase(b.name, name)) {
            bit = b.bit;
            return true;
        }
    return false;
}

s32 clamp_axis(s64 v) { return static_cast<s32>(std::clamp<s64>(v, -kStickMax, kStickMax)); }

// The stick inside the circle of radius kStickMax.
void clamp_circle(s32& x, s32& y) {
    x = clamp_axis(x);
    y = clamp_axis(y);
    const double magnitude = std::sqrt(static_cast<double>(x) * x + static_cast<double>(y) * y);
    if (magnitude > kStickMax) {
        x = static_cast<s32>(std::lround(x * (kStickMax / magnitude)));
        y = static_cast<s32>(std::lround(y * (kStickMax / magnitude)));
    }
}

}  // namespace

bool npad_values_for_style(const HostInput& input, u32 style, NpadValues& out) {
    if (style != npad_style::FullKey && style != npad_style::Handheld && style != npad_style::JoyDual) return false;
    out = NpadValues{};
    out.buttons = input.buttons & npad_button::Physical;
    s32 lx = input.stick_l[0], ly = input.stick_l[1], rx = input.stick_r[0], ry = input.stick_r[1];
    clamp_circle(lx, ly);
    clamp_circle(rx, ry);
    out.stick_l[0] = lx;
    out.stick_l[1] = ly;
    out.stick_r[0] = rx;
    out.stick_r[1] = ry;
    if (lx <= -kStickButtonThreshold) out.buttons |= npad_button::StickLLeft;
    if (lx >= kStickButtonThreshold) out.buttons |= npad_button::StickLRight;
    if (ly >= kStickButtonThreshold) out.buttons |= npad_button::StickLUp;
    if (ly <= -kStickButtonThreshold) out.buttons |= npad_button::StickLDown;
    if (rx <= -kStickButtonThreshold) out.buttons |= npad_button::StickRLeft;
    if (rx >= kStickButtonThreshold) out.buttons |= npad_button::StickRRight;
    if (ry >= kStickButtonThreshold) out.buttons |= npad_button::StickRUp;
    if (ry <= -kStickButtonThreshold) out.buttons |= npad_button::StickRDown;
    return true;
}

// ---- bindings -----------------------------------------------------------------------------------------------------------------------------------------

namespace {

constexpr InputBinding kKeyboard[] = {
    {"key:W", "stick_l.up"},  {"key:S", "stick_l.down"}, {"key:A", "stick_l.left"}, {"key:D", "stick_l.right"}, {"key:I", "stick_r.up"}, {"key:K", "stick_r.down"}, {"key:J", "stick_r.left"},
    {"key:L", "stick_r.right"}, {"key:Up", "Up"},         {"key:Down", "Down"},       {"key:Left", "Left"},       {"key:Right", "Right"},  {"key:F", "A"},         {"key:G", "B"},
    {"key:R", "X"},           {"key:T", "Y"},             {"key:Q", "L"},             {"key:E", "R"},             {"key:1", "ZL"},         {"key:3", "ZR"},        {"key:M", "Plus"},
    {"key:Return", "Plus"},   {"key:N", "Minus"},         {"key:Backspace", "Minus"}, {"key:Z", "StickL"},        {"key:X", "StickR"},
};

constexpr InputBinding kGamepad[] = {
    {"pad:east", "A"},          {"pad:south", "B"},          {"pad:north", "X"},          {"pad:west", "Y"},           {"pad:left_shoulder", "L"},  {"pad:right_shoulder", "R"},
    {"axis:lefttrigger+", "ZL"}, {"axis:righttrigger+", "ZR"}, {"pad:start", "Plus"},       {"pad:back", "Minus"},       {"pad:dpad_up", "Up"},       {"pad:dpad_down", "Down"},
    {"pad:dpad_left", "Left"},  {"pad:dpad_right", "Right"}, {"pad:left_stick", "StickL"}, {"pad:right_stick", "StickR"}, {"axis:leftx-", "stick_l.left"}, {"axis:leftx+", "stick_l.right"},
    {"axis:lefty-", "stick_l.up"}, {"axis:lefty+", "stick_l.down"}, {"axis:rightx-", "stick_r.left"}, {"axis:rightx+", "stick_r.right"}, {"axis:righty-", "stick_r.up"},
    {"axis:righty+", "stick_r.down"},
};

constexpr float kDeadZone = 0.15f;

struct Direction {
    float pos = 0, neg = 0;  // the strongest push each way, 0 to 1
};

}  // namespace

bool input_source_valid(std::string_view source) {
    constexpr std::string_view kPads[] = {"south", "east", "west", "north", "back", "start", "left_stick", "right_stick", "left_shoulder", "right_shoulder", "dpad_up", "dpad_down", "dpad_left", "dpad_right"};
    constexpr std::string_view kAxes[] = {"leftx", "lefty", "rightx", "righty", "lefttrigger", "righttrigger"};
    if (source.starts_with("key:")) {
        const std::string_view name = source.substr(4);
        if (name.empty() || name.size() > 32 || name.front() == ' ' || name.back() == ' ') return false;
        for (const char ch : name)
            if (ch < 0x20 || ch > 0x7E) return false;
        return true;
    }
    if (source.starts_with("pad:")) return std::find(std::begin(kPads), std::end(kPads), source.substr(4)) != std::end(kPads);
    if (source.starts_with("axis:") && source.size() > 6 && (source.back() == '+' || source.back() == '-'))
        return std::find(std::begin(kAxes), std::end(kAxes), source.substr(5, source.size() - 6)) != std::end(kAxes);
    return false;
}

bool input_target_valid(std::string_view target) {
    if (target.starts_with("stick_")) {
        if (target.size() < 9 || (target[6] != 'l' && target[6] != 'r') || target[7] != '.') return false;
        const std::string_view direction = target.substr(8);
        return direction == "left" || direction == "right" || direction == "up" || direction == "down";
    }
    u64 bit = 0;
    return button_named(target, bit) && std::any_of(std::begin(kButtons), std::end(kButtons), [&](const ButtonName& b) { return b.name == target; });  // the exact spelling the script format and the files use
}

std::span<const InputBinding> default_keyboard_bindings() { return kKeyboard; }
std::span<const InputBinding> default_gamepad_bindings() { return kGamepad; }

namespace {

// Applies one binding list to `held` (buttons, and the pushes of the four stick directions).
void apply_bindings(const std::set<std::string>& pressed, const std::map<std::string, float>& axes, std::span<const InputBinding> bindings, u64& buttons, Direction (&stick)[2][2]) {
    for (const InputBinding& b : bindings) {
        const std::string_view source = b.source;
        float strength = 0;  // 0 to 1: how far the source is pushed
        if (source.starts_with("axis:")) {
            const std::string_view name = source.substr(5, source.size() - 6);
            const char sign = source.back();
            const auto it = axes.find(std::string(name));
            if (it == axes.end()) continue;
            const float v = sign == '+' ? it->second : -it->second;
            if (v > kDeadZone) strength = std::min(1.0f, (v - kDeadZone) / (1.0f - kDeadZone));
        } else if (pressed.contains(std::string(source))) {
            strength = 1.0f;
        }
        if (strength <= 0) continue;
        const std::string_view target = b.target;
        if (target.starts_with("stick_")) {
            const u32 which = target[6] == 'l' ? 0 : 1;
            const std::string_view direction = target.substr(8);
            Direction& x = stick[which][0];
            Direction& y = stick[which][1];
            if (direction == "left") x.neg = std::max(x.neg, strength);
            else if (direction == "right") x.pos = std::max(x.pos, strength);
            else if (direction == "up") y.pos = std::max(y.pos, strength);
            else if (direction == "down") y.neg = std::max(y.neg, strength);
        } else {
            u64 bit = 0;
            if (button_named(target, bit)) buttons |= bit;
        }
    }
}

HostInput finish(u64 buttons, const Direction (&stick)[2][2]) {
    HostInput out;
    out.buttons = buttons;
    s32* sticks[2] = {out.stick_l, out.stick_r};
    for (u32 s = 0; s < 2; ++s)
        for (u32 axis = 0; axis < 2; ++axis) sticks[s][axis] = static_cast<s32>(std::lround((stick[s][axis].pos - stick[s][axis].neg) * kStickMax));
    return out;
}

}  // namespace

HostInput host_input_from_sources(const std::set<std::string>& pressed, const std::map<std::string, float>& axes, std::span<const InputBinding> bindings) {
    u64 buttons = 0;
    Direction stick[2][2] = {};
    apply_bindings(pressed, axes, bindings, buttons, stick);
    return finish(buttons, stick);
}

HostInput host_input_from_sources(const std::set<std::string>& pressed, const std::map<std::string, float>& axes, std::span<const InputBinding> first, std::span<const InputBinding> second) {
    u64 buttons = 0;
    Direction stick[2][2] = {};
    apply_bindings(pressed, axes, first, buttons, stick);
    apply_bindings(pressed, axes, second, buttons, stick);  // a direction's strongest push wins, whichever list it came from
    return finish(buttons, stick);
}

// ---- scripts ------------------------------------------------------------------------------------------------------------------------------------------

namespace {

std::string_view trim(std::string_view s) {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t' || s.front() == '\r')) s.remove_prefix(1);
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r')) s.remove_suffix(1);
    return s;
}

bool parse_u64(std::string_view text, u64& out) {
    const auto [end, ec] = std::from_chars(text.data(), text.data() + text.size(), out);
    return ec == std::errc() && end == text.data() + text.size();
}

bool parse_double(std::string_view text, double& out) {
    const auto [end, ec] = std::from_chars(text.data(), text.data() + text.size(), out);
    return ec == std::errc() && end == text.data() + text.size() && std::isfinite(out);
}

// One stick value: a fraction from -1 to 1 (a '.', or magnitude 1 or less), or an integer from -32767 to 32767.
bool parse_axis_value(std::string_view text, s32& out) {
    double v;
    if (!parse_double(text, v)) return false;
    const bool fraction = text.find('.') != std::string_view::npos || std::fabs(v) <= 1.0;
    const double scaled = fraction ? v * kStickMax : v;
    if (std::fabs(scaled) > kStickMax + 0.5) return false;
    out = static_cast<s32>(std::lround(scaled));
    return true;
}

bool parse_pair(std::string_view text, double& a, double& b) {
    const size_t comma = text.find(',');
    return comma != std::string_view::npos && parse_double(text.substr(0, comma), a) && parse_double(text.substr(comma + 1), b);
}

}  // namespace

bool input_script_parse(std::string_view text, InputScript& out, std::string& error) {
    out = InputScript{};
    u32 line_number = 0;
    size_t at = 0;
    auto fail = [&](const std::string& why) {
        error = std::format("line {}: {}", line_number, why);
        return false;
    };
    while (at <= text.size()) {
        size_t end = text.find('\n', at);
        if (end == std::string_view::npos) end = text.size();
        std::string_view line = text.substr(at, end - at);
        at = end + 1;
        ++line_number;
        if (const size_t hash = line.find('#'); hash != std::string_view::npos) line = line.substr(0, hash);
        line = trim(line);
        if (line.empty()) continue;
        if (!line.starts_with("present")) return fail("a line starts with \"present <n>:\"");
        const size_t colon = line.find(':');
        if (colon == std::string_view::npos) return fail("\"present <n>[ for <k>]:\" needs its colon");
        std::string_view head = trim(line.substr(7, colon - 7)), what = trim(line.substr(colon + 1));
        InputScriptStep step;
        step.line = line_number;
        std::string_view number = head;
        if (const size_t for_at = head.find("for"); for_at != std::string_view::npos) {
            number = trim(head.substr(0, for_at));
            if (!parse_u64(trim(head.substr(for_at + 3)), step.duration) || step.duration == 0) return fail("\"for\" takes a number of presents of at least 1");
        }
        if (!parse_u64(number, step.present) || step.present == 0) return fail("the present number is a whole number from 1");
        if (!out.steps.empty() && step.present <= out.steps.back().present) return fail(std::format("present {} does not come after present {} (the lines are in order of present)", step.present, out.steps.back().present));
        size_t pos = 0;
        bool released = false;
        while (pos < what.size()) {
            size_t stop = what.find_first_of(" \t", pos);
            if (stop == std::string_view::npos) stop = what.size();
            const std::string_view token = what.substr(pos, stop - pos);
            pos = stop;
            while (pos < what.size() && (what[pos] == ' ' || what[pos] == '\t')) ++pos;
            if (token.empty()) continue;
            if (equal_nocase(token, "release")) {
                released = true;
            } else if (token.starts_with("stick_l=") || token.starts_with("stick_r=")) {
                const std::string_view pair = token.substr(8);
                const size_t comma = pair.find(',');
                s32 x, y;
                if (comma == std::string_view::npos || !parse_axis_value(pair.substr(0, comma), x) || !parse_axis_value(pair.substr(comma + 1), y)) return fail(std::format("\"{}\" is {}=<x>,<y> with each from -1 to 1 or -32767 to 32767", token, token.substr(0, 7)));
                s32* dest = token[6] == 'l' ? step.input.stick_l : step.input.stick_r;
                dest[0] = x;
                dest[1] = y;
            } else if (token.starts_with("touch=")) {
                double x, y;
                if (!parse_pair(token.substr(6), x, y) || x < 0 || x >= 1280 || y < 0 || y >= 720) return fail(std::format("\"{}\" is touch=<x>,<y> in pixels of the 1280x720 touch screen", token));
                if (step.input.touch_count >= step.input.touch.size()) return fail("more than 10 touch points");
                step.input.touch[step.input.touch_count] = {step.input.touch_count, static_cast<s32>(x), static_cast<s32>(y)};
                ++step.input.touch_count;
            } else {
                size_t from = 0;
                while (from <= token.size()) {
                    size_t plus = token.find('+', from);
                    if (plus == std::string_view::npos) plus = token.size();
                    u64 bit = 0;
                    if (!button_named(token.substr(from, plus - from), bit)) return fail(std::format("\"{}\" is not a button (A B X Y L R ZL ZR Plus Minus Left Up Right Down StickL StickR), \"release\", stick_l=, stick_r= or touch=", std::string(token.substr(from, plus - from))));
                    step.input.buttons |= bit;
                    from = plus + 1;
                }
            }
        }
        if (released && (step.input.buttons || step.input.stick_l[0] || step.input.stick_l[1] || step.input.stick_r[0] || step.input.stick_r[1] || step.input.touch_count)) return fail("\"release\" stands alone");
        out.steps.push_back(step);
    }
    return true;
}

HostInput input_script_at(const InputScript& script, u64 present) {
    const InputScriptStep* current = nullptr;
    for (const InputScriptStep& step : script.steps) {
        if (step.present > present) break;
        current = &step;
    }
    if (!current) return {};
    if (current->duration && present >= current->present + current->duration) return {};
    return current->input;
}

// ---- the run ------------------------------------------------------------------------------------------------------------------------------------------

namespace {

struct ScriptRun {
    std::mutex lock;
    InputScript script;
    bool active = false;
    u64 applied_for = 0, changes = 0;
    HostInput last;
} g_script;

void apply_for(u64 present) {
    const HostInput state = input_script_at(g_script.script, present);
    NpadValues values;
    const u32 style = platform_config().docked ? npad_style::FullKey : npad_style::Handheld;
    if (!npad_values_for_style(state, style, values)) return;
    if (present == 1 || !(state == g_script.last)) ++g_script.changes;
    g_script.last = state;
    g_script.applied_for = present;
    hid_set_npad_values(values);
}

}  // namespace

void input_script_start(InputScript script) {
    std::lock_guard lock(g_script.lock);
    g_script.script = std::move(script);
    g_script.active = true;
    apply_for(1);
}

void input_script_after_present(u64 presents_done) {
    std::lock_guard lock(g_script.lock);
    if (g_script.active) apply_for(presents_done + 1);
}

void input_report(JsonWriter& json) {
    std::lock_guard lock(g_script.lock);
    json.key("input_script").begin_object().field("active", g_script.active).field("steps", static_cast<u64>(g_script.script.steps.size())).field("applied_for_present", g_script.applied_for);
    json.field("state_changes", g_script.changes).end_object();
}

// ---- the self-test --------------------------------------------------------------------------------------------------------------------------------------

void input_selftest(const std::function<void(std::string_view, bool)>& check) {
    check("input: the button bits are the game's (A 0, B 1, X 2, Y 3, L 6, R 7, ZL 8, ZR 9, Plus 10, Minus 11, Left 12, Up 13, Right 14, Down 15)",
          npad_button::A == 1 && npad_button::B == 2 && npad_button::X == 4 && npad_button::Y == 8 && npad_button::L == 0x40 && npad_button::R == 0x80 && npad_button::ZL == 0x100 && npad_button::ZR == 0x200 &&
              npad_button::Plus == 0x400 && npad_button::Minus == 0x800 && npad_button::Left == 0x1000 && npad_button::Up == 0x2000 && npad_button::Right == 0x4000 && npad_button::Down == 0x8000);
    {
        HostInput in;
        in.buttons = npad_button::A | npad_button::Plus | npad_button::StickLLeft;  // a virtual bit set by the caller is not trusted
        in.stick_l[0] = 20000;
        in.stick_l[1] = 100;
        in.stick_r[0] = -32767;
        in.stick_r[1] = 32767;
        NpadValues full, handheld, dual, joy;
        const bool ok = npad_values_for_style(in, npad_style::FullKey, full) && npad_values_for_style(in, npad_style::Handheld, handheld) && npad_values_for_style(in, npad_style::JoyDual, dual);
        const bool same = full.buttons == handheld.buttons && full.buttons == dual.buttons && full.stick_l[0] == 20000 && handheld.stick_r[0] == dual.stick_r[0];
        const double right_magnitude = std::sqrt(static_cast<double>(full.stick_r[0]) * full.stick_r[0] + static_cast<double>(full.stick_r[1]) * full.stick_r[1]);
        check("input: the three styles the game asks for read the same state; a stick is clamped to the circle; the single Joy-Con styles are not mapped",
              ok && same && right_magnitude <= kStickMax + 1 && right_magnitude > kStickMax - 2 && !npad_values_for_style(in, npad_style::JoyLeft, joy) && !npad_values_for_style(in, npad_style::JoyRight, joy));
        check("input: the virtual stick-direction buttons follow the sticks (left past half to the right, the right stick up and left), not what the caller put there",
              (full.buttons & npad_button::StickLRight) && !(full.buttons & npad_button::StickLLeft) && (full.buttons & npad_button::StickRLeft) && (full.buttons & npad_button::StickRUp) &&
                  (full.buttons & npad_button::Physical) == (npad_button::A | npad_button::Plus));
        HostInput edge;
        edge.stick_l[0] = kStickButtonThreshold - 1;
        NpadValues below, at;
        npad_values_for_style(edge, npad_style::FullKey, below);
        edge.stick_l[0] = kStickButtonThreshold;
        npad_values_for_style(edge, npad_style::FullKey, at);
        check("input: a stick direction becomes a button exactly at half range", !(below.buttons & npad_button::StickLRight) && (at.buttons & npad_button::StickLRight));
    }
    {
        const std::map<std::string, float> no_axes;
        const HostInput idle = host_input_from_sources({}, no_axes, default_keyboard_bindings());
        const HostInput up = host_input_from_sources({"key:W"}, no_axes, default_keyboard_bindings());
        const HostInput cancel = host_input_from_sources({"key:W", "key:S", "key:A"}, no_axes, default_keyboard_bindings());
        const HostInput buttons = host_input_from_sources({"key:F", "key:Up", "key:Q", "key:Return", "key:J"}, no_axes, default_keyboard_bindings());
        check("input: the default keyboard bindings: nothing held is a controller at rest, W pushes the left stick up, W and S cancel, F is A, Up is the D-pad, Q is L, Return is Plus, J is the right stick left",
              idle == HostInput{} && up.stick_l[1] == kStickMax && up.stick_l[0] == 0 && cancel.stick_l[1] == 0 && cancel.stick_l[0] == -kStickMax &&
                  buttons.buttons == (npad_button::A | npad_button::Up | npad_button::L | npad_button::Plus) && buttons.stick_r[0] == -kStickMax);
    }
    {
        const HostInput faces = host_input_from_sources({"pad:east", "pad:south", "pad:north", "pad:west", "pad:start", "pad:dpad_left"}, {}, default_gamepad_bindings());
        const HostInput stick = host_input_from_sources({}, {{"leftx", 0.5f}, {"lefty", -1.0f}, {"righty", 0.1f}, {"lefttrigger", 0.9f}}, default_gamepad_bindings());
        const s32 expect_x = static_cast<s32>(std::lround((0.5 - kDeadZone) / (1.0 - kDeadZone) * kStickMax));
        check("input: the default gamepad bindings are by position (east is A, south is B, north is X, west is Y), the D-pad and Start map, an axis is rescaled past the dead zone (inside it nothing) and SDL's -y is up",
              faces.buttons == (npad_button::A | npad_button::B | npad_button::X | npad_button::Y | npad_button::Plus | npad_button::Left) && std::abs(stick.stick_l[0] - expect_x) <= 1 && stick.stick_l[1] == kStickMax &&
                  stick.stick_r[1] == 0 && (stick.buttons & npad_button::ZL) && !(stick.buttons & npad_button::ZR));
        const HostInput both = host_input_from_sources({"key:D"}, {{"leftx", 0.5f}}, default_keyboard_bindings(), default_gamepad_bindings());
        check("input: keyboard and gamepad together: the stronger push of a direction wins", both.stick_l[0] == kStickMax);
    }
    {
        const char* text =
            "# a script\n"
            "present 10 for 3: A\n"
            "present 20: stick_l=0,1 Right   # a fraction\n"
            "present 30: X+Y stick_r=-16000,8000 touch=640,360\n"
            "present 40: release\n";
        InputScript script;
        std::string error;
        const bool ok = input_script_parse(text, script, error);
        const HostInput before = ok ? input_script_at(script, 9) : HostInput{}, a_down = input_script_at(script, 10), a_last = input_script_at(script, 12), after_for = input_script_at(script, 13),
                        held = input_script_at(script, 25), raw = input_script_at(script, 30), released = input_script_at(script, 99);
        check("input: a script parses (comments, 'for', fractions and raw stick values, button joins, touch, release)", ok && script.steps.size() == 4 && script.steps[0].duration == 3 && script.steps[2].line == 4);
        check("input: a script holds a state from its present on, for the presents it says and then releases, and keeps a state until the next line",
              before == HostInput{} && a_down.buttons == npad_button::A && a_last.buttons == npad_button::A && after_for == HostInput{} && held.buttons == npad_button::Right && held.stick_l[1] == kStickMax &&
                  held.stick_l[0] == 0 && raw.buttons == (npad_button::X | npad_button::Y) && raw.stick_r[0] == -16000 && raw.stick_r[1] == 8000 && raw.touch_count == 1 && raw.touch[0].x == 640 && raw.touch[0].y == 360 &&
                  released == HostInput{});
        InputScript bad;
        std::string e1, e2, e3, e4, e5, e6;
        const bool rejected = !input_script_parse("present 5: A\npresent 5: B\n", bad, e1) && !input_script_parse("present 1: Jump\n", bad, e2) && !input_script_parse("present 1: stick_l=2.5,0\n", bad, e3) &&
                              !input_script_parse("A\n", bad, e4) && !input_script_parse("present 0: A\n", bad, e5) && !input_script_parse("present 1: release A\n", bad, e6);
        check("input: a script with a present out of order, an unknown button, a stick out of range, no 'present', present 0 or a release with a button is refused and the message names the line",
              rejected && e1.starts_with("line 2:") && e2.starts_with("line 1:") && e3.find("stick_l=") != std::string::npos && e4.starts_with("line 1:") && e5.starts_with("line 1:") && e6.starts_with("line 1:"));
    }
}

}  // namespace ttyd
