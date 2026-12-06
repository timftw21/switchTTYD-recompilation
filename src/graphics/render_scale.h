#pragma once

#include "common/bytes.h"

namespace ttyd {

// Sixths represent both 1080/720 and 1440/1080 exactly. A guest texel owns the
// physical pixel centres in [x, x+1). Scale both ends of a region so neighbours
// share the same edge, including when a pixel centre lies exactly on it.
struct RenderScale {
    static constexpr u32 unit = 6;
    u32 sixths = unit;
    static constexpr RenderScale whole(u32 n) { return {n * unit}; }
    constexpr bool operator==(const RenderScale&) const = default;
    constexpr bool scaled() const { return sixths != unit; }
    constexpr float factor() const { return static_cast<float>(sixths) / unit; }
    constexpr u32 ceiling() const { return (sixths + unit - 1) / unit; }
    constexpr s64 edge(s64 x) const { return (x * sixths + (x < 0 ? -3 : 2)) / unit; }
    constexpr u32 pixels(u32 x) const { return static_cast<u32>(edge(x)); }
    constexpr u32 span(u32 x, u32 width) const { return static_cast<u32>(edge(s64{x} + width) - edge(x)); }
};

}  // namespace ttyd
