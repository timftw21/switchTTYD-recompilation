#include "ui/settings_theme.h"

#include <imgui_internal.h>

#include <algorithm>
#include <array>
#include <cmath>

namespace ttyd::theme {

namespace {

constexpr float kTau = 6.28318531f;

ImU32 hsv(float h, float s, float v, float a = 1.0f) {
    float r = 0, g = 0, b = 0;
    ImGui::ColorConvertHSVtoRGB(h - std::floor(h), std::clamp(s, 0.0f, 1.0f), std::clamp(v, 0.0f, 1.0f), r, g, b);
    return ImGui::ColorConvertFloat4ToU32(ImVec4(r, g, b, a));
}

ImVec2 operator+(ImVec2 a, ImVec2 b) { return {a.x + b.x, a.y + b.y}; }
ImVec2 operator-(ImVec2 a, ImVec2 b) { return {a.x - b.x, a.y - b.y}; }
ImVec2 operator*(ImVec2 a, float k) { return {a.x * k, a.y * k}; }

// A rotation and scale about a centre: icon shapes are written in units of their size, centred on 0.
struct Xf {
    ImVec2 c;
    float k, cs, sn;
    Xf(ImVec2 centre, float size, float angle) : c(centre), k(size), cs(std::cos(angle)), sn(std::sin(angle)) {}
    ImVec2 operator()(float x, float y) const { return {c.x + k * (x * cs - y * sn), c.y + k * (x * sn + y * cs)}; }
};

// The points of a capsule (two half circles joined), clockwise on screen.
int capsule_points(ImVec2 a, ImVec2 b, ImVec2* out, int per_end) {
    const float r = (b.y - a.y) * 0.5f;
    int n = 0;
    for (int i = 0; i <= per_end; ++i) {  // the left end, from the bottom round to the top
        const float t = IM_PI * 0.5f + IM_PI * static_cast<float>(i) / static_cast<float>(per_end);
        out[n++] = ImVec2(a.x + r + std::cos(t) * r, a.y + r + std::sin(t) * r);
    }
    for (int i = 0; i <= per_end; ++i) {  // the right end, from the top round to the bottom
        const float t = IM_PI * 1.5f + IM_PI * static_cast<float>(i) / static_cast<float>(per_end);
        out[n++] = ImVec2(b.x - r + std::cos(t) * r, a.y + r + std::sin(t) * r);
    }
    return n;
}

void fill_capsule(ImDrawList* dl, ImVec2 a, ImVec2 b, ImU32 top, ImU32 bottom) {
    std::array<ImVec2, 64> pts;
    const int n = capsule_points(a, b, pts.data(), 14);
    const int start = dl->VtxBuffer.Size;
    dl->AddConvexPolyFilled(pts.data(), n, fade(top));
    ImGui::ShadeVertsLinearColorGradientKeepAlpha(dl, start, dl->VtxBuffer.Size, a, ImVec2(a.x, b.y), fade(top), fade(bottom));
}

// Sutherland-Hodgman: the part of the convex polygon `poly` inside the clockwise convex polygon `clip`.
int clip_convex(const ImVec2* poly, int n, const ImVec2* clip, int m, ImVec2* out, int cap) {
    std::array<ImVec2, 96> a, b;
    int count = std::min(n, static_cast<int>(a.size()));
    std::copy_n(poly, count, a.begin());
    for (int e = 0; e < m && count > 0; ++e) {
        const ImVec2 p = clip[e], q = clip[(e + 1) % m];
        auto side = [&](ImVec2 v) { return (q.x - p.x) * (v.y - p.y) - (q.y - p.y) * (v.x - p.x); };
        int k = 0;
        for (int i = 0; i < count && k + 2 < static_cast<int>(b.size()); ++i) {
            const ImVec2 u = a[static_cast<size_t>(i)], v = a[static_cast<size_t>((i + 1) % count)];
            const float su = side(u), sv = side(v);
            if (su >= 0) b[static_cast<size_t>(k++)] = u;
            if ((su >= 0) != (sv >= 0)) {
                const float t = su / (su - sv);
                b[static_cast<size_t>(k++)] = u + (v - u) * t;
            }
        }
        count = k;
        std::copy_n(b.begin(), count, a.begin());
    }
    count = std::min(count, cap);
    std::copy_n(a.begin(), count, out);
    return count;
}

// ---- the panel's pattern: a star, a fire flower, a mushroom and a pair of notes, light on the paper, with their eyes and spots in the paper's colour --------------------------------

void icon_star(ImDrawList* dl, const Xf& x, ImU32 col, ImU32 detail) {
    std::array<ImVec2, 10> pts;
    for (int i = 0; i < 10; ++i) {
        const float t = -IM_PI * 0.5f + static_cast<float>(i) * kTau / 10.0f, r = (i % 2) ? 0.24f : 0.52f;
        pts[static_cast<size_t>(i)] = x(std::cos(t) * r, std::sin(t) * r + 0.04f);
    }
    dl->AddConcavePolyFilled(pts.data(), 10, col);
    dl->AddEllipseFilled(x(-0.08f, 0.02f), ImVec2(0.035f * x.k, 0.075f * x.k), detail, std::atan2(x.sn, x.cs));
    dl->AddEllipseFilled(x(0.08f, 0.02f), ImVec2(0.035f * x.k, 0.075f * x.k), detail, std::atan2(x.sn, x.cs));
}

void icon_flower(ImDrawList* dl, const Xf& x, ImU32 col, ImU32 detail) {
    const float rot = std::atan2(x.sn, x.cs);
    dl->AddQuadFilled(x(-0.045f, 0.0f), x(0.045f, 0.0f), x(0.045f, 0.48f), x(-0.045f, 0.48f), col);  // stem
    dl->AddEllipseFilled(x(-0.15f, 0.3f), ImVec2(0.15f * x.k, 0.065f * x.k), col, rot - 0.45f);       // leaves
    dl->AddEllipseFilled(x(0.15f, 0.3f), ImVec2(0.15f * x.k, 0.065f * x.k), col, rot + 0.45f);
    for (int i = 0; i < 8; ++i) {  // the head's petals
        const float t = static_cast<float>(i) * kTau / 8.0f;
        dl->AddCircleFilled(x(std::cos(t) * 0.2f, -0.14f + std::sin(t) * 0.15f), 0.12f * x.k, col);
    }
    dl->AddEllipseFilled(x(0.0f, -0.14f), ImVec2(0.19f * x.k, 0.13f * x.k), detail, rot);
    dl->AddEllipseFilled(x(-0.06f, -0.14f), ImVec2(0.03f * x.k, 0.065f * x.k), col, rot);
    dl->AddEllipseFilled(x(0.06f, -0.14f), ImVec2(0.03f * x.k, 0.065f * x.k), col, rot);
}

void icon_mushroom(ImDrawList* dl, const Xf& x, ImU32 col, ImU32 detail) {
    const float rot = std::atan2(x.sn, x.cs);
    dl->PathClear();
    for (int i = 0; i <= 16; ++i) {  // the cap: the top half of an ellipse
        const float t = IM_PI + IM_PI * static_cast<float>(i) / 16.0f;
        dl->PathLineTo(x(std::cos(t) * 0.5f, 0.06f + std::sin(t) * 0.44f));
    }
    dl->PathFillConvex(col);
    const ImVec2 q[4] = {x(-0.22f, 0.04f), x(0.22f, 0.04f), x(0.2f, 0.44f), x(-0.2f, 0.44f)};  // the stem
    dl->AddQuadFilled(q[0], q[1], q[2], q[3], col);
    dl->AddCircleFilled(x(0.0f, -0.2f), 0.1f * x.k, detail);
    dl->AddCircleFilled(x(-0.3f, -0.04f), 0.075f * x.k, detail);
    dl->AddCircleFilled(x(0.3f, -0.04f), 0.075f * x.k, detail);
    dl->AddEllipseFilled(x(-0.08f, 0.2f), ImVec2(0.035f * x.k, 0.075f * x.k), detail, rot);
    dl->AddEllipseFilled(x(0.08f, 0.2f), ImVec2(0.035f * x.k, 0.075f * x.k), detail, rot);
}

void icon_notes(ImDrawList* dl, const Xf& x, ImU32 col) {
    const float rot = std::atan2(x.sn, x.cs) - 0.35f;
    dl->AddEllipseFilled(x(-0.24f, 0.3f), ImVec2(0.15f * x.k, 0.105f * x.k), col, rot);
    dl->AddEllipseFilled(x(0.22f, 0.2f), ImVec2(0.15f * x.k, 0.105f * x.k), col, rot);
    dl->AddQuadFilled(x(-0.14f, -0.32f), x(-0.08f, -0.32f), x(-0.08f, 0.28f), x(-0.14f, 0.28f), col);
    dl->AddQuadFilled(x(0.32f, -0.42f), x(0.38f, -0.42f), x(0.38f, 0.18f), x(0.32f, 0.18f), col);
    dl->AddQuadFilled(x(-0.14f, -0.32f), x(0.38f, -0.44f), x(0.38f, -0.3f), x(-0.14f, -0.18f), col);
}

}  // namespace

ImU32 fade(ImU32 colour, float alpha) {
    const float a = static_cast<float>((colour >> IM_COL32_A_SHIFT) & 0xFF) * alpha * ImGui::GetStyle().Alpha;
    return (colour & ~IM_COL32_A_MASK) | (static_cast<ImU32>(std::clamp(a, 0.0f, 255.0f) + 0.5f) << IM_COL32_A_SHIFT);
}

Palette palette_for(ImU32 tab) {
    const ImVec4 c = ImGui::ColorConvertU32ToFloat4(tab);
    float h = 0, s = 0, v = 0;
    ImGui::ColorConvertRGBtoHSV(c.x, c.y, c.z, h, s, v);
    const float hp = h + 12.0f / 360.0f;  // the picked button leans a little warmer, as the game's does
    Palette p{};
    p.tab = tab;
    p.tab_top = hsv(h, s * 0.6f, std::min(1.0f, v * 1.08f));
    p.tab_outline = hsv(h, std::min(1.0f, s + 0.25f), v * 0.62f);
    p.panel = hsv(h, 0.25f, 0.87f);
    p.panel_top = hsv(h, 0.18f, 0.92f);
    p.panel_edge = hsv(h, 0.36f, 0.74f);
    p.pattern = hsv(h, 0.08f, 1.0f, 0.42f);
    p.pattern_detail = hsv(h, 0.23f, 0.88f);
    p.inner = hsv(h, 0.34f, 0.79f, 0.86f);
    p.inner_edge = hsv(h, 0.42f, 0.68f);
    p.plate = hsv(h, 0.30f, 0.84f);
    p.plate_top = hsv(h, 0.22f, 0.90f);
    p.plate_edge = hsv(h, 0.44f, 0.66f);
    p.title_fill = hsv(h, 0.58f, 0.50f);
    p.title_outline = hsv(h, 0.12f, 0.97f);
    p.pill = hsv(h, 0.56f, 0.70f);
    p.pill_top = hsv(h, 0.48f, 0.78f);
    p.pill_diamond = hsv(h, 0.44f, 0.80f, 0.55f);
    p.pill_edge = hsv(h, 0.64f, 0.48f);
    p.pill_outline = hsv(h, 0.72f, 0.40f);
    p.pick = hsv(hp, 0.50f, 0.90f);
    p.pick_top = hsv(hp, 0.36f, 0.99f);
    p.pick_diamond = hsv(hp, 0.24f, 1.0f, 0.55f);
    p.pick_edge = hsv(hp, 0.62f, 0.60f);
    p.pick_outline = hsv(hp, 0.70f, 0.50f);
    p.bar = hsv(h, 0.40f, 0.72f);
    p.bar_edge = hsv(h, 0.46f, 0.62f);
    p.bar_outline = hsv(h, 0.62f, 0.42f);
    return p;
}

ImVec2 text_size(ImFont* font, float size, std::string_view text, float wrap) {
    return font->CalcTextSizeA(size, FLT_MAX, wrap, text.data(), text.data() + text.size());
}

void text(ImDrawList* dl, ImFont* font, float size, ImVec2 pos, ImU32 colour, std::string_view text, float wrap) {
    dl->AddText(font, size, pos, fade(colour), text.data(), text.data() + text.size(), wrap);
}

void outlined_text(ImDrawList* dl, ImFont* font, float size, ImVec2 pos, ImU32 fill, ImU32 outline, float thickness, std::string_view text) {
    const char* b = text.data();
    const char* e = b + text.size();
    const ImU32 shade = fade(outline, 0.5f), line = fade(outline);
    for (int i = 0; i < 8; ++i) {  // the drop shadow: the outline again, lower
        const float t = static_cast<float>(i) * kTau / 8.0f;
        dl->AddText(font, size, ImVec2(pos.x + std::cos(t) * thickness, pos.y + std::sin(t) * thickness + thickness * 1.1f), shade, b, e);
    }
    for (int i = 0; i < 12; ++i) {
        const float t = static_cast<float>(i) * kTau / 12.0f;
        dl->AddText(font, size, ImVec2(pos.x + std::cos(t) * thickness, pos.y + std::sin(t) * thickness), line, b, e);
    }
    dl->AddText(font, size, pos, fade(fill), b, e);
}

void outlined_text_centred(ImDrawList* dl, ImFont* font, float size, ImVec2 centre, ImU32 fill, ImU32 outline, float thickness, std::string_view text) {
    const ImVec2 sz = text_size(font, size, text);
    outlined_text(dl, font, size, ImVec2(std::floor(centre.x - sz.x * 0.5f), std::floor(centre.y - sz.y * 0.5f)), fill, outline, thickness, text);
}

void gradient_rect(ImDrawList* dl, ImVec2 a, ImVec2 b, ImU32 top, ImU32 bottom, float rounding, ImDrawFlags flags) {
    const int start = dl->VtxBuffer.Size;
    dl->AddRectFilled(a, b, fade(top), rounding, flags);
    ImGui::ShadeVertsLinearColorGradientKeepAlpha(dl, start, dl->VtxBuffer.Size, a, ImVec2(a.x, b.y), fade(top), fade(bottom));
}

void shadow(ImDrawList* dl, ImVec2 a, ImVec2 b, float rounding, float spread, ImU32 colour) {
    for (int i = 3; i >= 1; --i) {
        const float g = spread * static_cast<float>(i) / 3.0f;
        dl->AddRectFilled(ImVec2(a.x - g, a.y - g), ImVec2(b.x + g, b.y + g), fade(colour, 0.34f), rounding + g);
    }
}

void tab(ImDrawList* dl, ImVec2 a, ImVec2 b, const Palette& p, float s, bool selected, bool hot) {
    const float r = 15.0f * s;
    shadow(dl, ImVec2(a.x, a.y + 3 * s), ImVec2(b.x, b.y), r, 3 * s, IM_COL32(0, 0, 0, 40));
    dl->AddRectFilled(a, b, fade(p.tab_outline, selected ? 1.0f : 0.8f), r, ImDrawFlags_RoundCornersTop);
    const ImVec2 ia(a.x + 2.5f * s, a.y + 2.5f * s), ib(b.x - 2.5f * s, b.y);
    gradient_rect(dl, ia, ib, hot ? p.tab_top : p.tab, hot ? p.tab_top : p.tab, r - 2.5f * s, ImDrawFlags_RoundCornersTop);
    gradient_rect(dl, ia, ImVec2(ib.x, ia.y + (ib.y - ia.y) * 0.45f), p.tab_top, p.tab, r - 2.5f * s, ImDrawFlags_RoundCornersTop);
    dl->AddLine(ImVec2(ia.x + r * 0.6f, ia.y + 2 * s), ImVec2(ib.x - r * 0.6f, ia.y + 2 * s), fade(IM_COL32(255, 255, 255, 110)), 2 * s);
}

void panel(ImDrawList* dl, ImVec2 a, ImVec2 b, const Palette& p, float s, float bar_height) {
    const float r = 30.0f * s, e = 3.0f * s;
    shadow(dl, ImVec2(a.x, a.y + 10 * s), ImVec2(b.x, b.y + 10 * s), r, 12 * s, IM_COL32(0, 0, 0, 60));
    dl->AddRectFilled(a, b, fade(p.panel_edge), r);
    const ImVec2 pa(a.x + e, a.y + e), pb(b.x - e, b.y - e);
    gradient_rect(dl, pa, pb, p.panel_top, p.panel, r - e);

    // the pattern, in rows offset by half a cell; icons whose box would leave the rounded paper are left out
    const float cell = 104.0f * s, size = 50.0f * s;
    dl->PushClipRect(pa, pb, true);
    int row = 0;
    for (float y = pa.y + cell * 0.45f; y < pb.y + size; y += cell * 0.86f, ++row) {
        int col = 0;
        for (float x = pa.x + cell * ((row % 2) ? 0.95f : 0.45f); x < pb.x + size; x += cell, ++col) {
            const float m = size * 0.35f;
            const bool corner = (x < pa.x + r || x > pb.x - r) && (y < pa.y + r || y > pb.y - r);
            if (corner || x < pa.x + m || x > pb.x - m || y < pa.y + m) continue;
            const int kind = (col + row * 2) % 4;
            const Xf xf(ImVec2(x, y), size, (static_cast<float>((col * 7 + row * 3) % 5) - 2.0f) * 0.13f);
            const ImU32 c = fade(p.pattern), d = fade(p.pattern_detail);
            if (kind == 0) icon_star(dl, xf, c, d);
            else if (kind == 1) icon_flower(dl, xf, c, d);
            else if (kind == 2) icon_mushroom(dl, xf, c, d);
            else icon_notes(dl, xf, c);
        }
    }
    dl->PopClipRect();

    // the paper's rolled sides: a shade along each edge and a fold line
    const float band = 26.0f * s, y0 = pa.y + r, y1 = pb.y - r;
    const ImU32 edge = fade(p.panel_edge, 0.75f), clear = fade(p.panel_edge, 0.0f);
    dl->AddRectFilledMultiColor(ImVec2(pa.x, y0), ImVec2(pa.x + band, y1), edge, clear, clear, edge);
    dl->AddRectFilledMultiColor(ImVec2(pb.x - band, y0), ImVec2(pb.x, y1), clear, edge, edge, clear);
    for (const float x : {pa.x + 17.0f * s, pb.x - 17.0f * s}) {
        dl->AddLine(ImVec2(x, y0 - 6 * s), ImVec2(x, y1 + 6 * s), fade(p.panel_edge), 2.0f * s);
        dl->AddLine(ImVec2(x + 2.0f * s, y0 - 6 * s), ImVec2(x + 2.0f * s, y1 + 6 * s), fade(IM_COL32(255, 255, 255, 90)), 1.2f * s);
    }
    dl->AddLine(ImVec2(pa.x + r, pa.y + 2 * s), ImVec2(pb.x - r, pa.y + 2 * s), fade(IM_COL32(255, 255, 255, 120)), 2.5f * s);

    // the hint bar along the foot
    if (bar_height > 0) {
        const ImVec2 ba(pa.x, pb.y - bar_height);
        dl->AddRectFilled(ba, pb, fade(p.bar), r - e, ImDrawFlags_RoundCornersBottom);
        dl->AddLine(ImVec2(ba.x + 4 * s, ba.y), ImVec2(pb.x - 4 * s, ba.y), fade(p.bar_edge), 2.5f * s);
    }
}

void inner_box(ImDrawList* dl, ImVec2 a, ImVec2 b, const Palette& p, float s) {
    const float r = 24.0f * s;
    dl->AddRectFilled(a, b, fade(p.inner), r);
    const ImU32 dark = fade(IM_COL32(0, 0, 0, 34)), clear = fade(IM_COL32(0, 0, 0, 0));
    dl->AddRectFilledMultiColor(ImVec2(a.x + r * 0.6f, a.y), ImVec2(b.x - r * 0.6f, a.y + 10 * s), dark, dark, clear, clear);  // a shade under the top edge
    dl->AddRect(a, b, fade(p.inner_edge, 0.7f), r, 0, 2.0f * s);
}

void plate(ImDrawList* dl, ImVec2 a, ImVec2 b, const Palette& p, float s) {
    const float r = 16.0f * s;
    shadow(dl, ImVec2(a.x, a.y + 3 * s), ImVec2(b.x, b.y + 3 * s), r, 3 * s, IM_COL32(0, 0, 0, 40));
    dl->AddRectFilled(a, b, fade(p.plate_edge), r);
    gradient_rect(dl, ImVec2(a.x + 2.5f * s, a.y + 2.5f * s), ImVec2(b.x - 2.5f * s, b.y - 2.5f * s), p.plate_top, p.plate, r - 2.5f * s);
}

void pill(ImDrawList* dl, ImVec2 a, ImVec2 b, const Palette& p, float s, bool picked) {
    // the shadow, the rim, the gradient body, the diamonds clipped to the body, a highlight along the top
    fill_capsule(dl, ImVec2(a.x + 1 * s, a.y + 4 * s), ImVec2(b.x + 1 * s, b.y + 4 * s), IM_COL32(0, 0, 0, 70), IM_COL32(0, 0, 0, 70));
    fill_capsule(dl, a, b, picked ? p.pick_edge : p.pill_edge, picked ? p.pick_edge : p.pill_edge);
    const float e = 2.5f * s;
    const ImVec2 ia(a.x + e, a.y + e), ib(b.x - e, b.y - e);
    fill_capsule(dl, ia, ib, picked ? p.pick_top : p.pill_top, picked ? p.pick : p.pill);

    std::array<ImVec2, 64> body;
    const int n = capsule_points(ia, ib, body.data(), 14);
    // diamonds on a square lattice, touching at their points: with the body showing between them, a checker turned 45 degrees
    const float h = ib.y - ia.y, d = h * 0.5f, cx = (ia.x + ib.x) * 0.5f, cy = (ia.y + ib.y) * 0.5f;
    const int span = static_cast<int>((ib.x - ia.x) * 0.5f / d) + 2;
    const ImU32 diamond = fade(picked ? p.pick_diamond : p.pill_diamond);
    for (int j = -1; j <= 1; ++j) {
        for (int i = -span; i <= span; ++i) {
            const float x = cx + static_cast<float>(i) * d, y = cy + static_cast<float>(j) * d;
            const ImVec2 q[4] = {ImVec2(x, y - d * 0.5f), ImVec2(x + d * 0.5f, y), ImVec2(x, y + d * 0.5f), ImVec2(x - d * 0.5f, y)};
            std::array<ImVec2, 80> clipped;
            const int k = clip_convex(q, 4, body.data(), n, clipped.data(), static_cast<int>(clipped.size()));
            if (k >= 3) dl->AddConvexPolyFilled(clipped.data(), k, diamond);
        }
    }
    const float r = h * 0.5f;
    dl->AddLine(ImVec2(ia.x + r, ia.y + 2.5f * s), ImVec2(ib.x - r, ia.y + 2.5f * s), fade(IM_COL32(255, 255, 255, picked ? 150 : 70)), 2.0f * s);
}

void value_box(ImDrawList* dl, ImVec2 a, ImVec2 b, float s, ImU32 edge) {
    const float r = 10.0f * s;
    dl->AddRectFilled(ImVec2(a.x + 1 * s, a.y + 3 * s), ImVec2(b.x + 1 * s, b.y + 3 * s), fade(IM_COL32(0, 0, 0, 55)), r);
    dl->AddRectFilled(a, b, fade(edge), r);
    gradient_rect(dl, ImVec2(a.x + 2.5f * s, a.y + 2.5f * s), ImVec2(b.x - 2.5f * s, b.y - 2.5f * s), IM_COL32(248, 248, 248, 255), IM_COL32(222, 222, 224, 255), r - 2.5f * s);
}

void round_button(ImDrawList* dl, ImVec2 centre, float radius, const Palette& p, float s, bool picked) {
    dl->AddCircleFilled(ImVec2(centre.x + 1 * s, centre.y + 3 * s), radius, fade(IM_COL32(0, 0, 0, 70)));
    dl->AddCircleFilled(centre, radius, fade(picked ? p.pick_edge : p.pill_edge));
    const int start = dl->VtxBuffer.Size;
    dl->AddCircleFilled(centre, radius - 2.5f * s, fade(picked ? p.pick_top : p.pill_top));
    ImGui::ShadeVertsLinearColorGradientKeepAlpha(dl, start, dl->VtxBuffer.Size, ImVec2(centre.x, centre.y - radius), ImVec2(centre.x, centre.y + radius),
                                                  fade(picked ? p.pick_top : p.pill_top), fade(picked ? p.pick : p.pill));
}

void help_box(ImDrawList* dl, ImVec2 a, ImVec2 b, float s) {
    const float r = 20.0f * s;
    shadow(dl, ImVec2(a.x, a.y + 6 * s), ImVec2(b.x, b.y + 6 * s), r, 8 * s, IM_COL32(0, 0, 0, 50));
    dl->AddRectFilled(a, b, fade(IM_COL32(196, 196, 200, 255)), r);
    gradient_rect(dl, ImVec2(a.x + 2.5f * s, a.y + 2.5f * s), ImVec2(b.x - 2.5f * s, b.y - 2.5f * s), IM_COL32(255, 255, 255, 255), IM_COL32(236, 236, 238, 255), r - 2.5f * s);
}

void glove(ImDrawList* dl, ImVec2 tip, float s) {
    const ImU32 ink = fade(IM_COL32(60, 60, 66, 255)), white = fade(IM_COL32(255, 255, 255, 255)), grey = fade(IM_COL32(222, 222, 228, 255));
    const float t = 1.8f * s;
    auto box = [&](float x0, float y0, float x1, float y1, float r, ImU32 fill) {
        const ImVec2 a(tip.x + x0 * s, tip.y + y0 * s), b(tip.x + x1 * s, tip.y + y1 * s);
        dl->AddRectFilled(a, b, fill, r * s);
        dl->AddRect(a, b, ink, r * s, 0, t);
    };
    dl->AddEllipseFilled(ImVec2(tip.x - 40 * s, tip.y + 3 * s), ImVec2(15 * s, 17 * s), fade(IM_COL32(0, 0, 0, 50)));  // its shadow
    dl->AddEllipseFilled(ImVec2(tip.x - 44 * s, tip.y), ImVec2(7 * s, 13 * s), grey);  // the cuff
    dl->AddEllipse(ImVec2(tip.x - 44 * s, tip.y), ImVec2(7 * s, 13 * s), ink, 0.0f, 0, t);
    box(-40, -12, -16, 14, 9, white);  // the back of the hand
    box(-24, 1, -10, 8, 3.5f, white);  // the folded fingers
    box(-25, 7, -12, 14, 3.5f, white);
    box(-31, -18, -17, -8, 4.5f, white);  // the thumb
    box(-28, -11, 0, -2, 4.5f, white);    // the pointing finger
    dl->AddLine(ImVec2(tip.x - 36 * s, tip.y - 4 * s), ImVec2(tip.x - 36 * s, tip.y + 8 * s), ink, t);  // a crease
}

void gear(ImDrawList* dl, ImVec2 centre, float radius, ImU32 fill, ImU32 outline, float thickness) {
    std::array<ImVec2, 48> pts;
    int n = 0;
    for (int i = 0; i < 8; ++i) {
        const float t = static_cast<float>(i) * kTau / 8.0f;
        const float root = radius * 0.74f;
        pts[static_cast<size_t>(n++)] = ImVec2(centre.x + std::cos(t - 0.27f) * root, centre.y + std::sin(t - 0.27f) * root);
        pts[static_cast<size_t>(n++)] = ImVec2(centre.x + std::cos(t - 0.16f) * radius, centre.y + std::sin(t - 0.16f) * radius);
        pts[static_cast<size_t>(n++)] = ImVec2(centre.x + std::cos(t + 0.16f) * radius, centre.y + std::sin(t + 0.16f) * radius);
        pts[static_cast<size_t>(n++)] = ImVec2(centre.x + std::cos(t + 0.27f) * root, centre.y + std::sin(t + 0.27f) * root);
    }
    for (int i = 0; i < n; ++i) pts[static_cast<size_t>(i)].y += thickness * 0.8f;
    dl->AddConcavePolyFilled(pts.data(), n, fade(outline, 0.5f));  // its shadow
    for (int i = 0; i < n; ++i) pts[static_cast<size_t>(i)].y -= thickness * 0.8f;
    dl->AddPolyline(pts.data(), n, fade(outline), ImDrawFlags_Closed, thickness * 2.0f);
    dl->AddConcavePolyFilled(pts.data(), n, fade(fill));
    dl->AddCircleFilled(centre, radius * 0.3f, fade(outline));
}

void cross(ImDrawList* dl, ImVec2 centre, float radius, ImU32 colour, float thickness) {
    dl->AddLine(ImVec2(centre.x - radius, centre.y - radius), ImVec2(centre.x + radius, centre.y + radius), fade(colour), thickness);
    dl->AddLine(ImVec2(centre.x - radius, centre.y + radius), ImVec2(centre.x + radius, centre.y - radius), fade(colour), thickness);
}

void side_arrow(ImDrawList* dl, ImVec2 c, float s, bool left, bool hot) {
    const float w = 27.0f * s, h = 34.0f * s, k = left ? 1.0f : -1.0f;
    auto tri = [&](ImVec2 o, float grow, ImU32 top, ImU32 bottom) {
        const ImVec2 pts[3] = {ImVec2(o.x - k * (w + grow * 1.6f), o.y), ImVec2(o.x + k * (w + grow * 0.6f), o.y - h - grow), ImVec2(o.x + k * (w + grow * 0.6f), o.y + h + grow)};
        const ImVec2 cw[3] = {pts[0], left ? pts[1] : pts[2], left ? pts[2] : pts[1]};
        const int start = dl->VtxBuffer.Size;
        dl->AddConvexPolyFilled(cw, 3, fade(top));
        ImGui::ShadeVertsLinearColorGradientKeepAlpha(dl, start, dl->VtxBuffer.Size, ImVec2(o.x, o.y - h), ImVec2(o.x, o.y + h), fade(top), fade(bottom));
    };
    tri(ImVec2(c.x + 1 * s, c.y + 4 * s), 3 * s, IM_COL32(0, 0, 0, 70), IM_COL32(0, 0, 0, 70));
    tri(c, 3 * s, IM_COL32(110, 110, 118, 255), IM_COL32(90, 90, 98, 255));
    tri(c, 0, hot ? IM_COL32(255, 255, 255, 255) : IM_COL32(246, 246, 248, 255), hot ? IM_COL32(220, 220, 228, 255) : IM_COL32(196, 196, 204, 255));
}

void small_arrow(ImDrawList* dl, ImVec2 c, float size, bool left, ImU32 colour) {
    const float k = left ? -1.0f : 1.0f;
    dl->AddTriangleFilled(ImVec2(c.x + k * size * 0.5f, c.y), ImVec2(c.x - k * size * 0.4f, c.y - size * 0.6f), ImVec2(c.x - k * size * 0.4f, c.y + size * 0.6f), fade(colour));
}

float key_cap(ImDrawList* dl, ImFont* font, float size, ImVec2 pos, std::string_view label) {
    const ImVec2 sz = text_size(font, size * 0.8f, label);
    const float h = size * 1.15f, w = label.size() <= 1 ? h : sz.x + size * 0.8f;
    const ImVec2 a(pos.x, pos.y), b(pos.x + w, pos.y + h);
    dl->AddRectFilled(ImVec2(a.x, a.y + size * 0.08f), ImVec2(b.x, b.y + size * 0.08f), fade(IM_COL32(0, 0, 0, 70)), h * 0.5f);
    dl->AddRectFilled(a, b, fade(IM_COL32(72, 72, 80, 255)), h * 0.5f);
    dl->AddRect(a, b, fade(IM_COL32(255, 255, 255, 150)), h * 0.5f, 0, std::max(1.0f, size * 0.06f));
    text(dl, font, size * 0.8f, ImVec2(std::floor(a.x + (w - sz.x) * 0.5f), std::floor(a.y + (h - sz.y) * 0.5f)), IM_COL32(255, 255, 255, 255), label);
    return w;
}

}  // namespace ttyd::theme
