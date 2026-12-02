#pragma once
// The look of the settings window (settings_ui.cpp, ttyd only): the game's pause menus drawn with Dear ImGui's draw lists. Coloured tabs along the top, a patterned paper panel in the
// selected tab's colour, capsule buttons with a diamond pattern (brighter when picked), grey value boxes, an arrow at the picked one, a white help box and button hints. Everything is drawn from
// shapes (no game textures); the text is the game's own font when it was found (game_font.h). Sizes are pixels: the caller multiplies its design units (a 1280x720 layout) by its
// scale. Every colour is multiplied by ImGui's style alpha, so a BeginDisabled block fades what it draws.

#include <imgui.h>

#include <string_view>

namespace ttyd::theme {

// One page's colours, all from the hue of its tab.
struct Palette {
    ImU32 tab, tab_top, tab_outline;
    ImU32 panel, panel_top, panel_edge, pattern, pattern_detail;
    ImU32 inner, inner_edge;
    ImU32 plate, plate_top, plate_edge, title_fill, title_outline;
    ImU32 pill, pill_top, pill_diamond, pill_edge, pill_outline;  // a button at rest (pill_outline: its text's outline)
    ImU32 pick, pick_top, pick_diamond, pick_edge, pick_outline;  // the picked button
    ImU32 bar, bar_edge, bar_outline;                             // the hint bar along the panel's foot
};
Palette palette_for(ImU32 tab);
ImU32 fade(ImU32 colour, float alpha = 1.0f);  // the colour with its alpha times `alpha` and ImGui's style alpha

// Text. `wrap` > 0 wraps at that width.
ImVec2 text_size(ImFont* font, float size, std::string_view text, float wrap = 0.0f);
void text(ImDrawList* dl, ImFont* font, float size, ImVec2 pos, ImU32 colour, std::string_view text, float wrap = 0.0f);
// White-on-outline text as the game draws its labels: a drop shadow, an outline of `thickness` and the fill.
void outlined_text(ImDrawList* dl, ImFont* font, float size, ImVec2 pos, ImU32 fill, ImU32 outline, float thickness, std::string_view text);
void outlined_text_centred(ImDrawList* dl, ImFont* font, float size, ImVec2 centre, ImU32 fill, ImU32 outline, float thickness, std::string_view text);

// Shapes. `s` is the layout's scale (pixels per design unit).
void gradient_rect(ImDrawList* dl, ImVec2 a, ImVec2 b, ImU32 top, ImU32 bottom, float rounding, ImDrawFlags flags = 0);
void shadow(ImDrawList* dl, ImVec2 a, ImVec2 b, float rounding, float spread, ImU32 colour);
void tab(ImDrawList* dl, ImVec2 a, ImVec2 b, const Palette& p, float s, bool selected, bool hot);
void panel(ImDrawList* dl, ImVec2 a, ImVec2 b, const Palette& p, float s, float bar_height);
void inner_box(ImDrawList* dl, ImVec2 a, ImVec2 b, const Palette& p, float s);
void plate(ImDrawList* dl, ImVec2 a, ImVec2 b, const Palette& p, float s);
void pill(ImDrawList* dl, ImVec2 a, ImVec2 b, const Palette& p, float s, bool picked);
void value_box(ImDrawList* dl, ImVec2 a, ImVec2 b, float s, ImU32 edge);
void round_button(ImDrawList* dl, ImVec2 centre, float radius, const Palette& p, float s, bool picked);
void help_box(ImDrawList* dl, ImVec2 a, ImVec2 b, float s);
void gear(ImDrawList* dl, ImVec2 centre, float radius, ImU32 fill, ImU32 outline, float thickness);
void cross(ImDrawList* dl, ImVec2 centre, float radius, ImU32 colour, float thickness);
// The big ZL / ZR arrows beside the tabs; smaller, the cursor at the picked setting. Its point is kSideArrowReach * s from `centre`.
void side_arrow(ImDrawList* dl, ImVec2 centre, float s, bool left, bool hot);
constexpr float kSideArrowReach = 27.0f + 3.0f * 1.6f;
void small_arrow(ImDrawList* dl, ImVec2 centre, float size, bool left, ImU32 colour);
// A button or key glyph (a dark disc for one letter, a rounded key for a word) with its label; returns its width.
float key_cap(ImDrawList* dl, ImFont* font, float size, ImVec2 pos, std::string_view label);

}  // namespace ttyd::theme
