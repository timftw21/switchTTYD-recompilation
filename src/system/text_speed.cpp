// The text-speed enhancement (system/text_speed.h).

#include "system/text_speed.h"

#include <atomic>
#include <cstring>

#include "cpu/patch_points.h"

namespace ttyd {

namespace {

std::atomic<u32> g_speed{static_cast<u32>(TextSpeed::Default)};

// At main 0x296cc4 (patch point text_speed_character_cost): s0 holds the cost the next character takes from the accumulator (negative: -2 / max(X, 1)). Scaling it by a power of two
// is exact; at Default nothing is touched (the guest's registers are bit for bit what the game computed).
void character_cost(Context& c) {
    const TextSpeed speed = static_cast<TextSpeed>(g_speed.load(std::memory_order_relaxed));
    float scale;
    switch (speed) {
        case TextSpeed::Fast: scale = 0.5f; break;
        case TextSpeed::Faster: scale = 0.25f; break;
        case TextSpeed::Instant: scale = 0.0f; break;
        default: return;
    }
    u64 lane = c.v[0][0];
    float cost;
    u32 bits = static_cast<u32>(lane);
    std::memcpy(&cost, &bits, 4);
    cost *= scale;
    if (cost == 0.0f) cost = 0.0f;  // (-0 * 0 is -0: the accumulator's max with 0 takes either, but keep it plain)
    std::memcpy(&bits, &cost, 4);
    c.v[0][0] = (lane & 0xFFFFFFFF00000000ull) | bits;  // the scalar register's other bits are as the game left them
}

}  // namespace

std::string_view text_speed_name(TextSpeed speed) {
    switch (speed) {
        case TextSpeed::Fast: return "fast";
        case TextSpeed::Faster: return "faster";
        case TextSpeed::Instant: return "instant";
        default: return "default";
    }
}

bool text_speed_parse(std::string_view name, TextSpeed& out) {
    for (const TextSpeed s : {TextSpeed::Default, TextSpeed::Fast, TextSpeed::Faster, TextSpeed::Instant})
        if (name == text_speed_name(s)) {
            out = s;
            return true;
        }
    return false;
}

void text_speed_install() {
    patch_point_set(patch_point_index("text_speed_character_cost"), &character_cost);
}

void text_speed_set(TextSpeed speed) { g_speed.store(static_cast<u32>(speed), std::memory_order_relaxed); }

TextSpeed text_speed_get() { return static_cast<TextSpeed>(g_speed.load(std::memory_order_relaxed)); }

}  // namespace ttyd
