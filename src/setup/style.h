// The Setup window's look (src/setup/window.cpp): its palette, which follows the game's settings (the Crystal Star colours of its tabs, under an indigo header), and
// anti-aliased shapes drawn with GDI+. Text stays GDI, for ClearType. In Windows' high-contrast mode the palette is the system's colours.
#pragma once

#include <windows.h>
#include <commctrl.h>

#include <string>

namespace setup::style {

struct Palette {
    bool high_contrast = false;
    COLORREF header_top, header_bottom, header_text, header_subtext;
    COLORREF body, card, card_edge, text, muted, separator, selection, hover;
    COLORREF accent, accent_hot, accent_pressed, accent_disabled, accent_end, on_accent;
    COLORREF button, button_hot, button_pressed, button_edge, button_text, disabled_text;
    COLORREF track, field, field_edge, field_disabled, log;
    COLORREF ready_fill, ready_text, action_fill, action_text, warning_fill, warning_text, problem_fill, problem_text;
};

const Palette& palette();
void refresh_palette();  // after a system colour or high-contrast change

void start();  // GDI+, for the life of the window
void stop();

enum class Tone { Ready, Action, Warning, Problem };
enum class ButtonKind { Primary, Secondary };

void fill_gradient(HDC dc, const RECT& rect, COLORREF top, COLORREF bottom);
void star_strip(HDC dc, const RECT& rect);  // the seven Crystal Star colours, blended left to right
void rounded(HDC dc, const RECT& rect, int radius, COLORREF fill, COLORREF edge, float edge_width);  // edge_width 0: no edge
void button(const DRAWITEMSTRUCT& item, ButtonKind kind, bool hot, HFONT font, int radius, COLORREF behind);
void progress(HDC dc, const RECT& rect, int permille, int marquee_offset, COLORREF behind);  // permille < 0: a moving segment
void pill(HDC dc, const RECT& cell, const std::wstring& text, Tone tone, HFONT font, int height, int padding, int inset);
HIMAGELIST checkbox_images(int size);  // state images 1 (unchecked) and 2 (checked)

}  // namespace setup::style
