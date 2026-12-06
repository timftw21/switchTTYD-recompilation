#pragma once

#include "graphics/render_scale.h"

namespace ttyd {

// Existing settings store a multiplier. Fixed presets target the height of the presented picture.
struct RenderResolution {
    u32 setting;
    const char* label;
    constexpr bool fixed_height() const { return setting > 4; }
    constexpr RenderScale scale(bool docked) const {
        return fixed_height() ? RenderScale{setting * RenderScale::unit / (docked ? 1080u : 720u)} : RenderScale::whole(setting);
    }
};

inline constexpr RenderResolution kRenderResolutions[] = {
    {1, "1x (the game's own)"}, {1080, "1080p"}, {1440, "1440p"}, {2, "2x"}, {3, "3x"}, {4, "4x"},
};

constexpr const RenderResolution& render_resolution(u32 setting) {
    for (const auto& preset : kRenderResolutions)
        if (preset.setting == setting) return preset;
    return kRenderResolutions[0];
}

}  // namespace ttyd
