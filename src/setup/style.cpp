// The Setup window's palette and shapes (style.h).
#include "setup/style.h"

#include <algorithm>
#include <objidl.h>
// GDI+'s headers use min and max, which NOMINMAX takes away.
namespace Gdiplus {
using std::max;
using std::min;
}  // namespace Gdiplus
#include <gdiplus.h>

#include <vector>

namespace setup::style {
namespace {

constexpr COLORREF hex(unsigned value) { return RGB((value >> 16) & 0xFF, (value >> 8) & 0xFF, value & 0xFF); }

// The settings tabs' colours (src/ui/settings_ui.cpp), which are the Crystal Stars' and the project icon's.
constexpr COLORREF kStars[] = {hex(0xE8604C), hex(0xEE93BE), hex(0xF2C452), hex(0x6BCB77), hex(0x5592E8), hex(0xF39A3D), hex(0xA58BD3)};

Palette make_palette() {
    HIGHCONTRASTW contrast{sizeof contrast};
    const bool high = SystemParametersInfoW(SPI_GETHIGHCONTRAST, sizeof contrast, &contrast, 0) && (contrast.dwFlags & HCF_HIGHCONTRASTON);
    Palette p{};
    p.high_contrast = high;
    if (high) {
        const COLORREF window = GetSysColor(COLOR_WINDOW), text = GetSysColor(COLOR_WINDOWTEXT), highlight = GetSysColor(COLOR_HIGHLIGHT),
                       on_highlight = GetSysColor(COLOR_HIGHLIGHTTEXT), gray = GetSysColor(COLOR_GRAYTEXT), face = GetSysColor(COLOR_BTNFACE),
                       face_text = GetSysColor(COLOR_BTNTEXT);
        p.header_top = p.header_bottom = window;
        p.header_text = p.header_subtext = text;
        p.body = p.card = p.field = p.field_disabled = p.log = window;
        p.card_edge = p.separator = p.field_edge = p.button_edge = text;
        p.text = p.muted = text;
        p.selection = highlight;
        p.hover = window;
        p.accent = p.accent_hot = p.accent_pressed = p.accent_end = highlight;
        p.accent_disabled = gray;
        p.on_accent = on_highlight;
        p.button = p.button_hot = p.button_pressed = face;
        p.button_text = face_text;
        p.disabled_text = gray;
        p.track = window;
        p.ready_fill = p.action_fill = p.warning_fill = p.problem_fill = window;
        p.ready_text = p.action_text = p.warning_text = p.problem_text = text;
        return p;
    }
    p.header_top = hex(0x221C46);
    p.header_bottom = hex(0x3B2B70);
    p.header_text = hex(0xFFFFFF);
    p.header_subtext = hex(0xCCC3EE);
    p.body = hex(0xF4F2F9);
    p.card = hex(0xFFFFFF);
    p.card_edge = hex(0xDDD7EB);
    p.text = hex(0x26223A);
    p.muted = hex(0x676180);
    p.separator = hex(0xEFECF6);
    p.selection = hex(0xEDE9FB);
    p.hover = hex(0xF7F5FD);
    p.accent = hex(0x5B45C2);
    p.accent_hot = hex(0x6A55D2);
    p.accent_pressed = hex(0x4A36A6);
    p.accent_disabled = hex(0xC6BFDC);
    p.accent_end = hex(0x5592E8);
    p.on_accent = hex(0xFFFFFF);
    p.button = hex(0xFFFFFF);
    p.button_hot = hex(0xF2EFFA);
    p.button_pressed = hex(0xE6E1F5);
    p.button_edge = hex(0xCFC8E3);
    p.button_text = hex(0x2E2945);
    p.disabled_text = hex(0xA7A1BA);
    p.track = hex(0xE4DFF1);
    p.field = hex(0xFFFFFF);
    p.field_edge = hex(0xCFC8E3);
    p.field_disabled = hex(0xF0EEF6);
    p.log = hex(0xFBFAFE);
    p.ready_fill = hex(0xE1F3E4);
    p.ready_text = hex(0x1D7436);
    p.action_fill = hex(0xECE8FA);
    p.action_text = hex(0x4834A6);
    p.warning_fill = hex(0xFFF0D4);
    p.warning_text = hex(0x8A5100);
    p.problem_fill = hex(0xFDE2DE);
    p.problem_text = hex(0xB0261C);
    return p;
}

Palette g_palette = make_palette();
ULONG_PTR g_token = 0;

Gdiplus::Color color(COLORREF c, BYTE alpha = 255) { return Gdiplus::Color(alpha, GetRValue(c), GetGValue(c), GetBValue(c)); }

void rounded_path(Gdiplus::GraphicsPath& path, Gdiplus::RectF r, float radius) {
    radius = std::min({radius, r.Width / 2, r.Height / 2});
    if (radius <= 0.5f) {
        path.AddRectangle(r);
        return;
    }
    const float d = radius * 2;
    path.AddArc(r.X, r.Y, d, d, 180, 90);
    path.AddArc(r.GetRight() - d, r.Y, d, d, 270, 90);
    path.AddArc(r.GetRight() - d, r.GetBottom() - d, d, d, 0, 90);
    path.AddArc(r.X, r.GetBottom() - d, d, d, 90, 90);
    path.CloseFigure();
}

Gdiplus::RectF rectf(const RECT& r) {
    return Gdiplus::RectF(static_cast<float>(r.left), static_cast<float>(r.top), static_cast<float>(r.right - r.left), static_cast<float>(r.bottom - r.top));
}

void smooth(Gdiplus::Graphics& g) {
    g.SetSmoothingMode(Gdiplus::SmoothingModeAntiAlias);
    g.SetPixelOffsetMode(Gdiplus::PixelOffsetModeHalf);
}

// Draws through a bitmap of the item's size, so a repaint never flickers.
struct Buffer {
    HDC target, dc;
    RECT rect;
    HBITMAP bitmap;
    HGDIOBJ old;
    Buffer(HDC t, const RECT& r) : target(t), rect(r) {
        dc = CreateCompatibleDC(t);
        bitmap = CreateCompatibleBitmap(t, std::max(1L, r.right - r.left), std::max(1L, r.bottom - r.top));
        old = SelectObject(dc, bitmap);
        SetViewportOrgEx(dc, -r.left, -r.top, nullptr);
    }
    ~Buffer() {
        SetViewportOrgEx(dc, 0, 0, nullptr);
        BitBlt(target, rect.left, rect.top, rect.right - rect.left, rect.bottom - rect.top, dc, 0, 0, SRCCOPY);
        SelectObject(dc, old);
        DeleteObject(bitmap);
        DeleteDC(dc);
    }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
};

void fill(HDC dc, const RECT& rect, COLORREF colour) {
    SetDCBrushColor(dc, colour);
    FillRect(dc, &rect, static_cast<HBRUSH>(GetStockObject(DC_BRUSH)));
}

}  // namespace

const Palette& palette() { return g_palette; }
void refresh_palette() { g_palette = make_palette(); }

void start() {
    Gdiplus::GdiplusStartupInput input;
    Gdiplus::GdiplusStartup(&g_token, &input, nullptr);
}

void stop() {
    if (g_token) Gdiplus::GdiplusShutdown(g_token);
    g_token = 0;
}

void fill_gradient(HDC dc, const RECT& rect, COLORREF top, COLORREF bottom) {
    Gdiplus::Graphics g(dc);
    const Gdiplus::RectF r = rectf(rect);
    Gdiplus::LinearGradientBrush brush(Gdiplus::PointF(0, r.Y - 1), Gdiplus::PointF(0, r.GetBottom() + 1), color(top), color(bottom));
    g.FillRectangle(&brush, r);
}

void star_strip(HDC dc, const RECT& rect) {
    if (g_palette.high_contrast) {
        fill(dc, rect, g_palette.card_edge);
        return;
    }
    Gdiplus::Graphics g(dc);
    const Gdiplus::RectF r = rectf(rect);
    Gdiplus::LinearGradientBrush brush(Gdiplus::PointF(r.X - 1, 0), Gdiplus::PointF(r.GetRight() + 1, 0), color(kStars[0]), color(kStars[6]));
    Gdiplus::Color colours[7];
    Gdiplus::REAL positions[7];
    for (int i = 0; i < 7; ++i) {
        colours[i] = color(kStars[i]);
        positions[i] = static_cast<Gdiplus::REAL>(i) / 6.0f;
    }
    brush.SetInterpolationColors(colours, positions, 7);
    g.FillRectangle(&brush, r);
}

void rounded(HDC dc, const RECT& rect, int radius, COLORREF fill_colour, COLORREF edge, float edge_width) {
    Gdiplus::Graphics g(dc);
    smooth(g);
    Gdiplus::RectF r = rectf(rect);
    Gdiplus::GraphicsPath path;
    rounded_path(path, r, static_cast<float>(radius));
    Gdiplus::SolidBrush brush(color(fill_colour));
    g.FillPath(&brush, &path);
    if (edge_width > 0) {
        r.Inflate(-edge_width / 2, -edge_width / 2);
        Gdiplus::GraphicsPath outline;
        rounded_path(outline, r, static_cast<float>(radius) - edge_width / 2);
        Gdiplus::Pen pen(color(edge), edge_width);
        g.DrawPath(&pen, &outline);
    }
}

void button(const DRAWITEMSTRUCT& item, ButtonKind kind, bool hot, HFONT font, int radius, COLORREF behind) {
    const Palette& p = g_palette;
    Buffer buffer(item.hDC, item.rcItem);
    HDC dc = buffer.dc;
    fill(dc, item.rcItem, behind);
    const bool disabled = item.itemState & ODS_DISABLED, pressed = item.itemState & ODS_SELECTED;
    const bool focused = (item.itemState & ODS_FOCUS) && !(item.itemState & ODS_NOFOCUSRECT);
    COLORREF face, edge, text;
    if (kind == ButtonKind::Primary) {
        face = disabled ? p.accent_disabled : pressed ? p.accent_pressed : hot ? p.accent_hot : p.accent;
        edge = face;
        text = p.on_accent;
    } else {
        face = disabled ? p.button : pressed ? p.button_pressed : hot ? p.button_hot : p.button;
        edge = p.button_edge;
        text = disabled ? p.disabled_text : p.button_text;
    }
    const float scale = static_cast<float>(radius) / 6.0f;
    rounded(dc, item.rcItem, radius, face, edge, kind == ButtonKind::Primary ? 0.0f : std::max(1.0f, scale));
    if (focused) {
        RECT ring = item.rcItem;
        const int inset = static_cast<int>(2.0f * scale + 0.5f);
        InflateRect(&ring, -inset, -inset);
        Gdiplus::Graphics g(dc);
        smooth(g);
        Gdiplus::GraphicsPath path;
        rounded_path(path, rectf(ring), static_cast<float>(radius) - static_cast<float>(inset));
        Gdiplus::Pen pen(color(kind == ButtonKind::Primary ? p.on_accent : p.accent, kind == ButtonKind::Primary ? 200 : 255), std::max(1.0f, 1.5f * scale));
        g.DrawPath(&pen, &path);
    }
    wchar_t label[128] = {};
    GetWindowTextW(item.hwndItem, label, 128);
    HGDIOBJ old = SelectObject(dc, font);
    SetBkMode(dc, TRANSPARENT);
    SetTextColor(dc, text);
    RECT text_rect = item.rcItem;
    if (pressed) OffsetRect(&text_rect, 0, 1);
    DrawTextW(dc, label, -1, &text_rect, DT_CENTER | DT_VCENTER | DT_SINGLELINE | DT_HIDEPREFIX);
    SelectObject(dc, old);
}

void progress(HDC target, const RECT& rect, int permille, int marquee_offset, COLORREF behind) {
    const Palette& p = g_palette;
    Buffer buffer(target, rect);
    HDC dc = buffer.dc;
    fill(dc, rect, behind);
    const int height = rect.bottom - rect.top, width = rect.right - rect.left;
    rounded(dc, rect, height / 2, p.track, 0, 0);
    if (permille == 0) return;
    RECT bar = rect;
    if (permille > 0) {
        bar.right = rect.left + std::max(height, static_cast<int>(static_cast<long long>(width) * std::min(permille, 1000) / 1000));
    } else {
        const int segment = std::max(height * 4, width / 4);
        const int travel = width + segment;
        bar.left = rect.left + (marquee_offset % travel) - segment;
        bar.right = bar.left + segment;
    }
    Gdiplus::Graphics g(dc);
    smooth(g);
    Gdiplus::GraphicsPath track;
    rounded_path(track, rectf(rect), static_cast<float>(height) / 2);
    g.SetClip(&track);
    Gdiplus::GraphicsPath path;
    rounded_path(path, rectf(bar), static_cast<float>(height) / 2);
    const Gdiplus::RectF whole = rectf(rect);
    Gdiplus::LinearGradientBrush brush(Gdiplus::PointF(whole.X - 1, 0), Gdiplus::PointF(whole.GetRight() + 1, 0), color(p.accent), color(p.accent_end));
    g.FillPath(&brush, &path);
}

void pill(HDC dc, const RECT& cell, const std::wstring& text, Tone tone, HFONT font, int height, int padding, int inset) {
    const Palette& p = g_palette;
    const COLORREF fill_colour = tone == Tone::Ready ? p.ready_fill : tone == Tone::Action ? p.action_fill : tone == Tone::Warning ? p.warning_fill : p.problem_fill;
    const COLORREF text_colour = tone == Tone::Ready ? p.ready_text : tone == Tone::Action ? p.action_text : tone == Tone::Warning ? p.warning_text : p.problem_text;
    HGDIOBJ old = SelectObject(dc, font);
    SIZE size{};
    GetTextExtentPoint32W(dc, text.c_str(), static_cast<int>(text.size()), &size);
    const int available = std::max(0, static_cast<int>(cell.right - cell.left) - 2 * inset);
    const int width = std::min(available, static_cast<int>(size.cx) + 2 * padding);
    RECT shape{cell.left + inset, cell.top + (cell.bottom - cell.top - height) / 2, 0, 0};
    shape.right = shape.left + width;
    shape.bottom = shape.top + height;
    rounded(dc, shape, height / 2, fill_colour, p.high_contrast ? p.card_edge : fill_colour, p.high_contrast ? 1.0f : 0.0f);
    RECT text_rect = shape;
    InflateRect(&text_rect, -padding, 0);
    SetBkMode(dc, TRANSPARENT);
    SetTextColor(dc, text_colour);
    DrawTextW(dc, text.c_str(), -1, &text_rect, DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS | DT_NOPREFIX);
    SelectObject(dc, old);
}

HIMAGELIST checkbox_images(int size) {
    const Palette& p = g_palette;
    HIMAGELIST list = ImageList_Create(size, size, ILC_COLOR32, 2, 0);
    for (int image = 0; image < 2; ++image) {
        // State image 1 (unchecked) is image 0, and state image 2 (checked) is image 1.
        BITMAPINFO info{};
        info.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
        info.bmiHeader.biWidth = size;
        info.bmiHeader.biHeight = -size;
        info.bmiHeader.biPlanes = 1;
        info.bmiHeader.biBitCount = 32;
        void* bits = nullptr;
        HBITMAP bitmap = CreateDIBSection(nullptr, &info, DIB_RGB_COLORS, &bits, nullptr, 0);
        if (!bitmap) continue;
        memset(bits, 0, static_cast<size_t>(size) * static_cast<size_t>(size) * 4);
        {
            Gdiplus::Bitmap canvas(size, size, size * 4, PixelFormat32bppPARGB, static_cast<BYTE*>(bits));
            Gdiplus::Graphics g(&canvas);
            smooth(g);
            const float s = static_cast<float>(size);
            const float edge = std::max(1.0f, s / 12.0f);
            Gdiplus::RectF box(edge / 2 + 0.5f, edge / 2 + 0.5f, s - edge - 1.0f, s - edge - 1.0f);
            Gdiplus::GraphicsPath path;
            rounded_path(path, box, s * 0.22f);
            if (image == 0) {
                Gdiplus::SolidBrush face(color(p.field));
                g.FillPath(&face, &path);
                Gdiplus::Pen pen(color(p.high_contrast ? p.text : hex(0xA096BC)), edge);
                g.DrawPath(&pen, &path);
            } else {
                Gdiplus::SolidBrush face(color(p.accent));
                g.FillPath(&face, &path);
                Gdiplus::Pen pen(color(p.on_accent), std::max(1.5f, s * 0.12f));
                pen.SetLineJoin(Gdiplus::LineJoinRound);
                pen.SetStartCap(Gdiplus::LineCapRound);
                pen.SetEndCap(Gdiplus::LineCapRound);
                const Gdiplus::PointF tick[] = {{s * 0.27f, s * 0.52f}, {s * 0.43f, s * 0.68f}, {s * 0.74f, s * 0.35f}};
                g.DrawLines(&pen, tick, 3);
            }
        }
        ImageList_Add(list, bitmap, nullptr);
        DeleteObject(bitmap);
    }
    return list;
}

}  // namespace setup::style
