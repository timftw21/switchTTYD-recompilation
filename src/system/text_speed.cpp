// The text-speed enhancement (system/text_speed.h).

#include "system/text_speed.h"

#include <atomic>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <mutex>
#include <vector>

#include "cpu/dispatch_hook.h"
#include "cpu/guest.h"
#include "cpu/patch_points.h"
#include "graphics/frame_rate.h"

namespace ttyd {

namespace {

std::atomic<u32> g_speed{static_cast<u32>(TextSpeed::Default)};
bool g_sample_text = false;
struct GlyphQuad {
    u64 texture, uv;
    std::array<float, 8> xy;
};
struct GlyphList {
    u64 buffer, message;
    u32 page;
    u32 previous_count = ~0u;
    u64 reset_step = 0, drawn_step = 0;
    std::vector<GlyphQuad> before{}, now{};
};
std::mutex g_list_lock;
u64 g_list_step = 0;
std::vector<GlyphList> g_lists;
thread_local u64 g_typing_step = 0, g_typing_message = 0;

void before_glyph_list_reset(Context& c) {
    const u64 step = frame_rate_step_number();
    const u64 buffer = ld<u64>(c.x[0] + 0x30);
    const bool typing = g_typing_step == step && g_typing_message == c.x[19] && !ld<u8>(c.x[19] + 0x28e0);
    const u32 page = ld<u32>(c.x[19] + 0x2414);
    const std::lock_guard lock(g_list_lock);
    if (g_list_step != step) {
        std::erase_if(g_lists, [&](const GlyphList& l) { return step - std::max(l.reset_step, l.drawn_step) > 1; });
        g_list_step = step;
    }
    auto found = std::ranges::find(g_lists, buffer, &GlyphList::buffer);
    if (found == g_lists.end()) found = g_lists.insert(found, GlyphList{buffer, c.x[19], page});
    if (found->page != page || found->message != c.x[19]) {
        *found = GlyphList{buffer, c.x[19], page};
        found->previous_count = typing ? 0u : ~0u;
    } else if (found->reset_step != step) {
        found->previous_count = typing ? ld<u32>(buffer + 0x9c) : ~0u;
    } else if (!typing) found->previous_count = ~0u;
    found->reset_step = step;
}

void text_effect_decay(Context& c) {
    if (frame_rate_pass_index()) c.v[1][0] = ld<u32>(c.x[9] + c.x[8]);
}

void text_effect_tick(Context& c) {
    if (frame_rate_pass_index()) c.x[8] = 0;
}

void text_vertices_ready(Context& c) {
    const u64 step = frame_rate_step_number(), text = c.x[20];
    const std::lock_guard lock(g_list_lock);
    auto list = std::ranges::find(g_lists, text + 0x48, &GlyphList::buffer);
    if (list == g_lists.end() || step - std::max(list->reset_step, list->drawn_step) > 1) return;
    const u32 count = ld<u32>(text + 0xe4);
    const u64 glyphs = ld<u64>(text + 0xe8);
    // The native quad index buffer accommodates 4096 glyphs.
    if (!count || count > 4096 || !glyphs || !c.x[23]) return;
    const bool update = list->drawn_step != step;
    if (update) {
        list->before.swap(list->now);
        if (list->drawn_step + 1 != step) list->before.clear();
        list->now.resize(count);
        list->drawn_step = step;
    }
    if (list->now.size() != count) return;
    const float t = static_cast<float>(frame_rate_step_fraction());
    const u32 first = list->reset_step == step ? std::min(count, list->previous_count) : count;
    const float visible = static_cast<float>(first) + static_cast<float>(count - first) * t;
    for (u32 i = 0; i < count; ++i) {
        const u64 quad = c.x[23] + 4 * 72 * i;
        GlyphQuad& now = list->now[i];
        const u64 texture = ld<u64>(glyphs + 56 * i + 0x28) & ~u64{1}, uv = ld<u64>(quad + 0x2c);
        if (update) {
            now.texture = texture;
            now.uv = uv;
            for (u32 v = 0; v < 4; ++v) std::memcpy(&now.xy[2 * v], reinterpret_cast<const void*>(quad + 72 * v), 8);
        }
        if (texture != now.texture || uv != now.uv) continue;
        const bool moving = i < list->before.size() && list->before[i].texture == texture && list->before[i].uv == uv &&
                            list->before[i].xy != now.xy;
        const float opacity = std::clamp(visible - static_cast<float>(i), 0.f, 1.f);
        for (u32 v = 0; v < 4; ++v) {
            const u64 vertex = quad + 72 * v;
            if (moving && t < 1) {
                for (u32 axis = 0; axis < 2; ++axis) {
                    const u32 j = 2 * v + axis;
                    if (list->before[i].xy[j] != now.xy[j])
                        st<float>(vertex + 4 * axis, std::lerp(list->before[i].xy[j], now.xy[j], t));
                }
            }
            // Fill and outline are separate RGBA vertex attributes.
            if (opacity < 1)
                for (u32 alpha : {0x18u, 0x28u}) st<float>(vertex + alpha, ld<float>(vertex + alpha) * opacity);
        }
    }
}

// At main 0x296cc4 (patch point text_speed_character_cost): s0 holds the cost the next character takes from the accumulator (negative: -2 / max(X, 1)). Scaling it by a power of two
// is exact; at Default nothing is touched (the guest's registers are bit for bit what the game computed).
void character_cost(Context& c) {
    const TextSpeed speed = static_cast<TextSpeed>(g_speed.load(std::memory_order_relaxed));
    if (g_sample_text && speed != TextSpeed::Instant) {
        g_typing_step = frame_rate_step_number();
        g_typing_message = c.x[19];
    }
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
    g_sample_text = frame_rate_interpolating();
    patch_point_set(patch_point_index("message_primary_glyphs"), g_sample_text ? before_glyph_list_reset : nullptr);
    patch_point_set(patch_point_index("message_secondary_glyphs"), g_sample_text ? before_glyph_list_reset : nullptr);
    patch_point_set(patch_point_index("text_vertices_ready"), g_sample_text ? text_vertices_ready : nullptr);
    patch_point_set(patch_point_index("text_effect_decay"), frame_rate_on() ? text_effect_decay : nullptr);
    patch_point_set(patch_point_index("text_effect_tick"), frame_rate_on() ? text_effect_tick : nullptr);
    patch_point_set(patch_point_index("text_speed_character_cost"), &character_cost);
}

void text_speed_set(TextSpeed speed) { g_speed.store(static_cast<u32>(speed), std::memory_order_relaxed); }

TextSpeed text_speed_get() { return static_cast<TextSpeed>(g_speed.load(std::memory_order_relaxed)); }

}  // namespace ttyd
