#pragma once
// The anti-aliasing enhancement (off by default: the game's own FXAA while the Original switch is on, system/settings.h). The game ends each frame's 3D with one anti-aliasing pass of its
// own: a pixel stage of shaders/aa.bfsha, a simple FXAA (the console variant: five taps, an 8-texel span) drawn over the upscaled picture in place, before the HUD (knowledge/README.md,
// "Anti-aliasing"). The enhancement replaces that one draw: Off skips it, and the SMAA presets run SMAA 1x (Jimenez et al., third_party/smaa) on the same picture instead
// (graphics/vk_smaa.h), so the HUD drawn after it stays sharp. MSAA is not offered: the game shades in a deferred pass (a G-buffer of three targets and depth, then lighting passes that read it), so
// multisampled geometry would need every sample lit by the game's own shaders. The resolution enhancement (system/render_resolution.h) is the supersampling.

#include <string_view>

#include "common/bytes.h"

namespace ttyd {

enum class AntiAliasing : u32 { GameFxaa = 0, Off, SmaaLow, SmaaMedium, SmaaHigh, SmaaUltra };
inline constexpr AntiAliasing kAntiAliasingModes[] = {AntiAliasing::Off, AntiAliasing::GameFxaa, AntiAliasing::SmaaLow, AntiAliasing::SmaaMedium, AntiAliasing::SmaaHigh, AntiAliasing::SmaaUltra};

// The names the settings file and `run --anti-aliasing` use: off, fxaa (the game's own), smaa_low, smaa_medium, smaa_high, smaa_ultra.
constexpr std::string_view anti_aliasing_name(AntiAliasing mode) {
    switch (mode) {
        case AntiAliasing::GameFxaa: return "fxaa";
        case AntiAliasing::Off: return "off";
        case AntiAliasing::SmaaLow: return "smaa_low";
        case AntiAliasing::SmaaMedium: return "smaa_medium";
        case AntiAliasing::SmaaHigh: return "smaa_high";
        case AntiAliasing::SmaaUltra: return "smaa_ultra";
    }
    return "fxaa";
}
constexpr bool anti_aliasing_parse(std::string_view name, AntiAliasing& out) {
    for (const AntiAliasing mode : kAntiAliasingModes)
        if (anti_aliasing_name(mode) == name) {
            out = mode;
            return true;
        }
    return false;
}
constexpr bool anti_aliasing_is_smaa(AntiAliasing mode) { return mode >= AntiAliasing::SmaaLow; }

}  // namespace ttyd
