// The Setup window (setup.h): what is installed, what Setup will do, the source folder, progress and a log. Detection and installing run on a worker thread that
// posts its results back here. Its look is src/setup/style.h: an indigo header with the project icon and the Crystal Star strip, the list as a card with a status pill
// per row, and buttons, fields and the progress bar drawn to the same palette.
#include "setup/setup.h"
#include "setup/style.h"

#include <commctrl.h>
#include <dwmapi.h>
#include <shellapi.h>
#include <shobjidl.h>
#include <wincodec.h>

#include <algorithm>
#include <memory>
#include <cstdio>
#include <thread>

namespace setup {
namespace {

enum : UINT {
    kDetected = WM_APP + 1,  // lParam: Report*
    kLog,                    // lParam: std::wstring*
    kProgress,               // wParam: permille, or -1 for unknown; lParam: std::wstring*
    kFinished,               // lParam: Outcome*
};

enum : UINT_PTR { kScreenshotTimer = 1, kMarqueeTimer };

enum : int {
    kList = 100,
    kSourceLabel,
    kSourceEdit,
    kBrowse,
    kProgressBar,
    kStatus,
    kLogBox,
    kRecheck,
    kOpenFolder,
    kInstall = IDOK,
    kClose = IDCANCEL,
};

enum class Tone { Neutral, Good, Bad };

struct App {
    WindowOptions options;
    HWND hwnd = nullptr, list = nullptr, source_label = nullptr, source_edit = nullptr, browse = nullptr, progress = nullptr, status = nullptr,
         log = nullptr, recheck = nullptr, open_folder = nullptr, install = nullptr, close = nullptr;
    UINT dpi = 96;
    HFONT font = nullptr, bold = nullptr, caption = nullptr, title = nullptr, subtitle = nullptr, mono = nullptr;
    HICON icon = nullptr;
    HBRUSH body = nullptr, field = nullptr, field_disabled = nullptr, log_brush = nullptr;
    RECT header{}, strip{}, list_card{}, source_frame{}, log_card{};
    int caption_h = 0;
    int progress_permille = 0, marquee = 0;
    HWND hot = nullptr;  // the button under the mouse
    HWND tip = nullptr;  // the rows' tooltips: what each tool is for
    int tip_count = 0;
    int hover_row = -1;  // the row under the mouse, tinted
    COLORREF row_back = 0;
    Tone status_tone = Tone::Neutral;
    Report report;
    bool have_report = false;
    enum class Busy { None, Detecting, Installing } busy = Busy::None;
    std::thread worker;
    std::atomic<bool> cancel{false};
    bool close_when_idle = false;
    bool populating = false;
    std::wstring outcome;  // the last install's summary, kept in the status line until the next action
    bool outcome_ok = false;
    int exit_code = 0;
};

App* g_app = nullptr;

const wchar_t* const kTitle = L"Paper Mache Setup";
const wchar_t* const kSubtitle =
    L"Installs the tools that build Paper Mache from your own copy of Paper Mario: The Thousand-Year Door. It downloads no game files: you supply the game, its "
    L"update and your keys.";

int scale(int value) { return MulDiv(value, static_cast<int>(g_app->dpi), 96); }

std::wstring window_text(HWND hwnd) {
    std::wstring text(static_cast<size_t>(GetWindowTextLengthW(hwnd)) + 1, L'\0');
    text.resize(static_cast<size_t>(GetWindowTextW(hwnd, text.data(), static_cast<int>(text.size()))));
    return text;
}

void set_text(HWND hwnd, const std::wstring& text) { SetWindowTextW(hwnd, text.c_str()); }

void refresh_tips();

void set_status(const std::wstring& text, Tone tone = Tone::Neutral) {
    g_app->status_tone = tone;
    set_text(g_app->status, text);
    InvalidateRect(g_app->status, nullptr, TRUE);
}

template <class T>
void post_owned(UINT message, WPARAM wparam, std::unique_ptr<T> payload) {
    if (PostMessageW(g_app->hwnd, message, wparam, reinterpret_cast<LPARAM>(payload.get()))) payload.release();
}

void post_text(UINT message, WPARAM wparam, const std::wstring& text) {
    post_owned(message, wparam, std::make_unique<std::wstring>(text));
}

void append_log(const std::wstring& line) {
    const int end = GetWindowTextLengthW(g_app->log);
    SendMessageW(g_app->log, EM_SETSEL, end, end);
    const std::wstring text = (end ? L"\r\n" : L"") + line;
    SendMessageW(g_app->log, EM_REPLACESEL, FALSE, reinterpret_cast<LPARAM>(text.c_str()));
}

void set_progress(int permille) {
    g_app->progress_permille = permille;
    if (permille < 0) SetTimer(g_app->hwnd, kMarqueeTimer, 30, nullptr);
    else KillTimer(g_app->hwnd, kMarqueeTimer);
    InvalidateRect(g_app->progress, nullptr, FALSE);
}

// ---- look: fonts, brushes, the list's images and the title bar

bool font_exists(const wchar_t* face) {
    LOGFONTW query{};
    query.lfCharSet = DEFAULT_CHARSET;
    wcsncpy_s(query.lfFaceName, face, _TRUNCATE);
    bool found = false;
    HDC dc = GetDC(nullptr);
    EnumFontFamiliesExW(
        dc, &query, [](const LOGFONTW*, const TEXTMETRICW*, DWORD, LPARAM found) -> int { return *reinterpret_cast<bool*>(found) = true, 0; },
        reinterpret_cast<LPARAM>(&found), 0);
    ReleaseDC(nullptr, dc);
    return found;
}

void make_fonts() {
    for (HFONT* font : {&g_app->font, &g_app->bold, &g_app->caption, &g_app->title, &g_app->subtitle, &g_app->mono})
        if (*font) DeleteObject(*font), *font = nullptr;
    const int dpi = static_cast<int>(g_app->dpi);
    NONCLIENTMETRICSW metrics{sizeof metrics};
    SystemParametersInfoForDpi(SPI_GETNONCLIENTMETRICS, sizeof metrics, &metrics, 0, g_app->dpi);
    LOGFONTW base = metrics.lfMessageFont;
    base.lfQuality = CLEARTYPE_QUALITY;
    g_app->font = CreateFontIndirectW(&base);
    LOGFONTW bold = base;
    bold.lfWeight = FW_SEMIBOLD;
    g_app->bold = CreateFontIndirectW(&bold);
    LOGFONTW caption = bold;
    caption.lfHeight = -MulDiv(8, dpi, 72);
    g_app->caption = CreateFontIndirectW(&caption);
    LOGFONTW title = bold;
    title.lfHeight = -MulDiv(19, dpi, 72);
    if (font_exists(L"Segoe UI Variable Display")) wcscpy_s(title.lfFaceName, L"Segoe UI Variable Display");
    g_app->title = CreateFontIndirectW(&title);
    LOGFONTW subtitle = base;
    subtitle.lfHeight = -MulDiv(10, dpi, 72);
    g_app->subtitle = CreateFontIndirectW(&subtitle);
    LOGFONTW mono = base;
    mono.lfHeight = -MulDiv(9, dpi, 72);
    mono.lfPitchAndFamily = FIXED_PITCH | FF_MODERN;
    wcscpy_s(mono.lfFaceName, font_exists(L"Cascadia Mono") ? L"Cascadia Mono" : L"Consolas");
    g_app->mono = CreateFontIndirectW(&mono);

    for (HWND child = GetWindow(g_app->hwnd, GW_CHILD); child; child = GetWindow(child, GW_HWNDNEXT)) {
        HFONT font = child == g_app->log ? g_app->mono : child == g_app->status ? g_app->bold : g_app->font;
        SendMessageW(child, WM_SETFONT, reinterpret_cast<WPARAM>(font), TRUE);
    }
    if (g_app->tip) {
        SendMessageW(g_app->tip, WM_SETFONT, reinterpret_cast<WPARAM>(g_app->font), FALSE);
        SendMessageW(g_app->tip, TTM_SETMAXTIPWIDTH, 0, scale(380));
    }
    if (g_app->icon) DestroyIcon(g_app->icon);
    g_app->icon = static_cast<HICON>(LoadImageW(GetModuleHandleW(nullptr), MAKEINTRESOURCEW(1), IMAGE_ICON, scale(56), scale(56), 0));
}

void make_brushes() {
    const style::Palette& p = style::palette();
    for (HBRUSH* brush : {&g_app->body, &g_app->field, &g_app->field_disabled, &g_app->log_brush})
        if (*brush) DeleteObject(*brush), *brush = nullptr;
    g_app->body = CreateSolidBrush(p.body);
    g_app->field = CreateSolidBrush(p.field);
    g_app->field_disabled = CreateSolidBrush(p.field_disabled);
    g_app->log_brush = CreateSolidBrush(p.log);
}

void style_list() {
    const style::Palette& p = style::palette();
    ListView_SetBkColor(g_app->list, p.card);
    ListView_SetTextBkColor(g_app->list, p.card);
    ListView_SetTextColor(g_app->list, p.text);
    if (HIMAGELIST old = ListView_SetImageList(g_app->list, style::checkbox_images(scale(18)), LVSIL_STATE)) ImageList_Destroy(old);
    // An empty image list one pixel wide sets the rows' height.
    if (HIMAGELIST old = ListView_SetImageList(g_app->list, ImageList_Create(1, scale(30), ILC_COLOR32, 0, 1), LVSIL_SMALL)) ImageList_Destroy(old);
}

// Windows 11 colours the title bar to run into the header; earlier Windows ignore these attributes.
void style_title_bar() {
    const style::Palette& p = style::palette();
    const DWORD kDarkMode = 20, kBorder = 34, kCaption = 35, kCaptionText = 36;
    const COLORREF kDefault = 0xFFFFFFFF;
    const BOOL dark = !p.high_contrast;
    const COLORREF caption = p.high_contrast ? kDefault : p.header_top, text = p.high_contrast ? kDefault : p.header_text;
    DwmSetWindowAttribute(g_app->hwnd, kDarkMode, &dark, sizeof dark);
    DwmSetWindowAttribute(g_app->hwnd, kCaption, &caption, sizeof caption);
    DwmSetWindowAttribute(g_app->hwnd, kBorder, &caption, sizeof caption);
    DwmSetWindowAttribute(g_app->hwnd, kCaptionText, &text, sizeof text);
}

void restyle() {
    style::refresh_palette();
    make_brushes();
    style_list();
    style_title_bar();
    RedrawWindow(g_app->hwnd, nullptr, nullptr, RDW_INVALIDATE | RDW_ERASE | RDW_ALLCHILDREN | RDW_FRAME);
}

// ---- layout and painting

// A window's rectangle, made to fit the work area of the monitor it is on: at 1920x1080 and 150% the whole window is taller than what the taskbar leaves.
RECT fit_to_work_area(RECT rect) {
    MONITORINFO monitor{};
    monitor.cbSize = sizeof monitor;
    if (!GetMonitorInfoW(MonitorFromRect(&rect, MONITOR_DEFAULTTONEAREST), &monitor)) return rect;
    const RECT& work = monitor.rcWork;
    const LONG w = std::min(rect.right - rect.left, work.right - work.left), h = std::min(rect.bottom - rect.top, work.bottom - work.top);
    rect.left = std::clamp(rect.left, work.left, work.right - w);
    rect.top = std::clamp(rect.top, work.top, work.bottom - h);
    rect.right = rect.left + w;
    rect.bottom = rect.top + h;
    return rect;
}

void layout() {
    RECT client;
    GetClientRect(g_app->hwnd, &client);
    const int width = client.right, height = client.bottom, margin = scale(24);
    const int strip_h = scale(4), header_h = scale(104);
    g_app->header = {0, 0, width, header_h};
    g_app->strip = {0, header_h - strip_h, width, header_h};

    const int button_h = scale(34), button_y = height - scale(20) - button_h;
    MoveWindow(g_app->recheck, margin, button_y, scale(120), button_h, TRUE);
    MoveWindow(g_app->open_folder, margin + scale(128), button_y, scale(120), button_h, TRUE);
    MoveWindow(g_app->close, width - margin - scale(104), button_y, scale(104), button_h, TRUE);
    MoveWindow(g_app->install, width - margin - scale(104) - scale(10) - scale(128), button_y, scale(128), button_h, TRUE);

    // On a short screen the log gives up its lines before the list does: 556 is the height of everything with the whole log and the list at its smallest.
    const int log_h = std::clamp(scale(88) + height - scale(556), scale(40), scale(88));
    g_app->log_card = {margin, button_y - scale(16) - log_h, width - margin, button_y - scale(16)};
    MoveWindow(g_app->log, g_app->log_card.left + scale(12), g_app->log_card.top + scale(8), g_app->log_card.right - g_app->log_card.left - scale(14),
               log_h - scale(14), TRUE);
    const int status_h = scale(22), status_y = g_app->log_card.top - scale(10) - status_h;
    MoveWindow(g_app->status, margin, status_y, width - 2 * margin, status_h, TRUE);
    const int progress_h = scale(8), progress_y = status_y - scale(8) - progress_h;
    MoveWindow(g_app->progress, margin, progress_y, width - 2 * margin, progress_h, TRUE);

    const int source_h = scale(32), source_y = progress_y - scale(18) - source_h;
    const int label_w = scale(140), browse_w = scale(104);
    MoveWindow(g_app->source_label, margin, source_y, label_w, source_h, TRUE);
    g_app->source_frame = {margin + label_w, source_y, width - margin - browse_w - scale(10), source_y + source_h};
    TEXTMETRICW metrics{};
    HDC dc = GetDC(g_app->hwnd);
    HGDIOBJ old = SelectObject(dc, g_app->font);
    GetTextMetricsW(dc, &metrics);
    SelectObject(dc, old);
    ReleaseDC(g_app->hwnd, dc);
    const int edit_h = metrics.tmHeight + scale(2);
    MoveWindow(g_app->source_edit, g_app->source_frame.left + scale(10), source_y + (source_h - edit_h) / 2,
               g_app->source_frame.right - g_app->source_frame.left - scale(20), edit_h, TRUE);
    MoveWindow(g_app->browse, width - margin - browse_w, source_y, browse_w, source_h, TRUE);

    g_app->caption_h = scale(30);
    g_app->list_card = {margin, header_h + scale(18), width - margin, std::max(header_h + scale(160), source_y - scale(18))};
    const RECT& card = g_app->list_card;
    MoveWindow(g_app->list, card.left + 1, card.top + g_app->caption_h, card.right - card.left - 2, card.bottom - card.top - g_app->caption_h - scale(6), TRUE);
    const int inner = card.right - card.left - 2;
    const int first = scale(230), last = scale(250);
    const int middle = std::max(scale(120), inner - first - last - GetSystemMetricsForDpi(SM_CXVSCROLL, g_app->dpi));
    ListView_SetColumnWidth(g_app->list, 0, first);
    ListView_SetColumnWidth(g_app->list, 1, middle);
    ListView_SetColumnWidth(g_app->list, 2, last);
    refresh_tips();
    InvalidateRect(g_app->hwnd, nullptr, FALSE);
}

void paint(HDC target) {
    const style::Palette& p = style::palette();
    RECT client;
    GetClientRect(g_app->hwnd, &client);
    HDC dc = CreateCompatibleDC(target);
    HBITMAP bitmap = CreateCompatibleBitmap(target, std::max(1L, client.right), std::max(1L, client.bottom));
    HGDIOBJ old_bitmap = SelectObject(dc, bitmap);
    FillRect(dc, &client, g_app->body);

    // The header: the icon, the title and what Setup does, over indigo, with the Crystal Star strip under it.
    RECT band = g_app->header;
    band.bottom = g_app->strip.top;
    style::fill_gradient(dc, band, p.header_top, p.header_bottom);
    style::star_strip(dc, g_app->strip);
    const int margin = scale(24), icon = scale(56);
    if (g_app->icon) DrawIconEx(dc, margin, (band.bottom - icon) / 2, g_app->icon, icon, icon, 0, nullptr, DI_NORMAL);
    SetBkMode(dc, TRANSPARENT);
    HGDIOBJ old_font = SelectObject(dc, g_app->title);
    TEXTMETRICW title_metrics{};
    GetTextMetricsW(dc, &title_metrics);
    const int text_x = margin + icon + scale(18);
    RECT title{text_x, scale(16), client.right - margin, scale(16) + title_metrics.tmHeight};
    SetTextColor(dc, p.header_text);
    DrawTextW(dc, kTitle, -1, &title, DT_LEFT | DT_TOP | DT_SINGLELINE | DT_NOPREFIX);
    SelectObject(dc, g_app->subtitle);
    RECT subtitle{text_x, title.bottom + scale(2), client.right - margin, band.bottom - scale(6)};
    SetTextColor(dc, p.header_subtext);
    DrawTextW(dc, kSubtitle, -1, &subtitle, DT_LEFT | DT_TOP | DT_WORDBREAK | DT_NOPREFIX | DT_END_ELLIPSIS);

    // The list's card, with the column captions above the rows.
    const RECT& card = g_app->list_card;
    style::rounded(dc, card, scale(8), p.card, p.card_edge, 1.0f);
    SelectObject(dc, g_app->caption);
    SetTextColor(dc, p.muted);
    SetTextCharacterExtra(dc, scale(1));
    // The status pills explain themselves, so their column has no caption.
    const wchar_t* captions[] = {L"NEEDED", L"FOUND ON THIS PC"};
    int x = card.left + 1;
    for (int column = 0; column < 2; ++column) {
        RECT caption{x + scale(column == 0 ? 10 : 6), card.top, x + ListView_GetColumnWidth(g_app->list, column), card.top + g_app->caption_h};
        DrawTextW(dc, captions[column], -1, &caption, DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_NOPREFIX);
        x += ListView_GetColumnWidth(g_app->list, column);
    }
    SetTextCharacterExtra(dc, 0);
    RECT rule{card.left + 1, card.top + g_app->caption_h - 1, card.right - 1, card.top + g_app->caption_h};
    SetDCBrushColor(dc, p.separator);
    FillRect(dc, &rule, static_cast<HBRUSH>(GetStockObject(DC_BRUSH)));

    // The source folder's field and the log's card.
    const bool editable = IsWindowEnabled(g_app->source_edit);
    style::rounded(dc, g_app->source_frame, scale(6), editable ? p.field : p.field_disabled, editable ? p.field_edge : p.separator, 1.0f);
    style::rounded(dc, g_app->log_card, scale(8), p.log, p.card_edge, 1.0f);

    SelectObject(dc, old_font);
    BitBlt(target, 0, 0, client.right, client.bottom, dc, 0, 0, SRCCOPY);
    SelectObject(dc, old_bitmap);
    DeleteObject(bitmap);
    DeleteDC(dc);
}

// Buttons light up under the mouse; their face is drawn whole in WM_DRAWITEM, so they never erase.
LRESULT CALLBACK button_proc(HWND hwnd, UINT message, WPARAM wparam, LPARAM lparam, UINT_PTR, DWORD_PTR) {
    switch (message) {
    case WM_MOUSEMOVE:
        if (g_app->hot != hwnd) {
            if (g_app->hot) InvalidateRect(g_app->hot, nullptr, FALSE);
            g_app->hot = hwnd;
            InvalidateRect(hwnd, nullptr, FALSE);
            TRACKMOUSEEVENT track{sizeof track, TME_LEAVE, hwnd, 0};
            TrackMouseEvent(&track);
        }
        break;
    case WM_MOUSELEAVE:
        if (g_app->hot == hwnd) {
            g_app->hot = nullptr;
            InvalidateRect(hwnd, nullptr, FALSE);
        }
        break;
    case WM_ERASEBKGND: return 1;
    case WM_NCDESTROY: RemoveWindowSubclass(hwnd, button_proc, 1); break;
    default: break;
    }
    return DefSubclassProc(hwnd, message, wparam, lparam);
}

// ---- the list

std::vector<std::wstring> selected_fixes() {
    std::vector<std::wstring> keys;
    if (!g_app->have_report) return keys;
    for (int i = 0; i < static_cast<int>(g_app->report.checks.size()); ++i) {
        const Check& check = g_app->report.checks[static_cast<size_t>(i)];
        if (check.fix != Fix::None && ListView_GetCheckState(g_app->list, i)) keys.push_back(check.key);
    }
    return keys;
}

std::wstring source_dir() { return trim(window_text(g_app->source_edit)); }

// Install always takes care of the source folder: it downloads the source into an empty or new folder, or updates the copy already there. Anything else in the
// box (a relative path, a folder of other files) is explained in the status line, and Install waits for a usable folder.
std::wstring source_problem() {
    const std::wstring dir = source_dir();
    const bool absolute = dir.size() >= 3 && dir[1] == L':' && (dir[2] == L'\\' || dir[2] == L'/');
    if (!absolute) return L"Enter a full folder path for the source code, such as C:\\switchTTYD-recompilation.";
    if (directory_exists(dir) && !directory_empty(dir) && !is_checkout(dir)) return L"That folder already holds other files: choose an empty or new folder for the source code.";
    return {};
}

// The tools Setup is about to install, whose license terms the installers accept for the player.
std::vector<const Pin*> pins_to_install() {
    std::vector<const Pin*> pins_used;
    for (const std::wstring& key : selected_fixes()) {
        const Check* check = g_app->report.find(key);
        if (check && check->fix == Fix::Install) pins_used.push_back(find_pin(key));
    }
    return pins_used;
}

std::wstring list_names(const std::vector<std::wstring>& names) {
    std::wstring text;
    for (size_t i = 0; i < names.size(); ++i) text += (i == 0 ? L"" : i + 1 == names.size() ? L" and " : L", ") + names[i];
    return text;
}

// Asked when Install would run installers: they accept their license terms for the player, so the player sees and can open them first. capture (a screenshot of
// the question) saves the dialog and cancels it.
bool confirm_install(const std::vector<const Pin*>& pins_used, const std::wstring& capture = {});

void update_buttons() {
    const bool idle = g_app->busy == App::Busy::None;
    const bool checkout = is_checkout(source_dir());
    EnableWindow(g_app->install, idle && g_app->have_report && source_problem().empty());
    // With every tool in place and the source already in the folder, all that is left to do is update it.
    set_text(g_app->install, selected_fixes().empty() && checkout ? L"Update" : L"Install");
    InvalidateRect(g_app->install, nullptr, FALSE);
    EnableWindow(g_app->recheck, idle);
    EnableWindow(g_app->list, idle);
    EnableWindow(g_app->source_edit, idle);
    EnableWindow(g_app->browse, idle);
    ShowWindow(g_app->open_folder, checkout ? SW_SHOW : SW_HIDE);
    // The field's frame is painted by the window, and follows whether the folder can be edited.
    InvalidateRect(g_app->hwnd, &g_app->source_frame, FALSE);
}

std::wstring idle_status(Tone& tone) {
    tone = Tone::Neutral;
    if (!g_app->outcome.empty()) {
        tone = g_app->outcome_ok ? Tone::Good : Tone::Bad;
        return g_app->outcome;
    }
    if (!g_app->have_report) return L"";
    size_t to_do = 0, problems = 0;
    for (const Check& check : g_app->report.checks) {
        if (check.fix != Fix::None) ++to_do;
        if (check.state == State::Problem) ++problems;
    }
    const std::wstring problem = source_problem();
    if (!problem.empty()) {
        tone = Tone::Bad;
        return problem;
    }
    // What Install will do with the source folder: download a copy, or bring the copy already there up to date.
    const bool checkout = is_checkout(source_dir());
    if (to_do == 0 && problems == 0) {
        tone = Tone::Good;
        return checkout ? L"Everything is installed. Run Install.cmd in the source folder, or choose Update for the latest source code."
                        : L"Every tool is installed. Choose Install to download the source code.";
    }
    std::wstring text;
    if (to_do)
        text = L"Install sets up " + std::to_wstring(to_do) + (to_do == 1 ? L" tool" : L" tools") +
               (checkout ? L" and updates the source code." : L" and downloads the source code.");
    if (problems) {
        text += (text.empty() ? L"" : L" ") + std::wstring(L"Rows in red need your attention: point at one for details.");
        tone = Tone::Bad;
    }
    return text;
}

void show_idle_status() {
    Tone tone;
    const std::wstring text = idle_status(tone);
    set_status(text, tone);
}

std::wstring action_text(const Check& check) { return check.action.empty() && check.state == State::Ready ? L"Ready" : check.action; }

style::Tone action_tone(const Check& check) {
    if (check.state == State::Problem) return style::Tone::Problem;
    if (check.state == State::Warning) return style::Tone::Warning;
    if (check.fix != Fix::None) return style::Tone::Action;
    return style::Tone::Ready;
}

// The disk row follows the selected tools and the source folder.
void refresh_disk_row() {
    update_disk_check(g_app->report, source_dir(), selected_fixes());
    for (int i = 0; i < static_cast<int>(g_app->report.checks.size()); ++i) {
        Check& disk = g_app->report.checks[static_cast<size_t>(i)];
        if (disk.key != L"disk") continue;
        ListView_SetItemText(g_app->list, i, 1, disk.found.data());
        std::wstring action = action_text(disk);
        ListView_SetItemText(g_app->list, i, 2, action.data());
    }
    refresh_tips();
}

// One tooltip per row, over the row, holding what that row is for, and the whole finding when the list cuts it short. Rebuilt when the rows' text or
// positions change.
void refresh_tips() {
    if (!g_app->tip) return;
    for (int i = 0; i < g_app->tip_count; ++i) {
        TTTOOLINFOW tool{};
        tool.cbSize = sizeof tool;
        tool.hwnd = g_app->list;
        tool.uId = static_cast<UINT_PTR>(i);
        SendMessageW(g_app->tip, TTM_DELTOOLW, 0, reinterpret_cast<LPARAM>(&tool));
    }
    g_app->tip_count = 0;
    if (!g_app->have_report) return;
    HDC dc = GetDC(g_app->list);
    HGDIOBJ old = SelectObject(dc, g_app->font);
    const int found_width = ListView_GetColumnWidth(g_app->list, 1) - scale(12);
    const int rows = std::min(ListView_GetItemCount(g_app->list), static_cast<int>(g_app->report.checks.size()));
    for (int i = 0; i < rows; ++i) {
        const Check& check = g_app->report.checks[static_cast<size_t>(i)];
        std::wstring text = check.detail;
        SIZE size{};
        GetTextExtentPoint32W(dc, check.found.c_str(), static_cast<int>(check.found.size()), &size);
        if (size.cx > found_width) text = L"Found: " + check.found + L"\n\n" + text;
        TTTOOLINFOW tool{};
        tool.cbSize = sizeof tool;
        tool.uFlags = TTF_SUBCLASS;
        tool.hwnd = g_app->list;
        tool.uId = static_cast<UINT_PTR>(i);
        ListView_GetItemRect(g_app->list, i, &tool.rect, LVIR_BOUNDS);
        tool.lpszText = text.data();
        if (SendMessageW(g_app->tip, TTM_ADDTOOLW, 0, reinterpret_cast<LPARAM>(&tool))) ++g_app->tip_count;
    }
    SelectObject(dc, old);
    ReleaseDC(g_app->list, dc);
}

void set_hover_row(int row) {
    if (row == g_app->hover_row) return;
    const int old = g_app->hover_row;
    g_app->hover_row = row;
    if (old >= 0) ListView_RedrawItems(g_app->list, old, old);
    if (row >= 0) ListView_RedrawItems(g_app->list, row, row);
}

// The row under the mouse is tinted, so it is clear which row a tooltip belongs to.
LRESULT CALLBACK list_proc(HWND hwnd, UINT message, WPARAM wparam, LPARAM lparam, UINT_PTR, DWORD_PTR) {
    switch (message) {
    case WM_MOUSEMOVE: {
        LVHITTESTINFO hit{};
        hit.pt = {static_cast<short>(LOWORD(lparam)), static_cast<short>(HIWORD(lparam))};
        set_hover_row(ListView_SubItemHitTest(hwnd, &hit));
        TRACKMOUSEEVENT track{sizeof track, TME_LEAVE, hwnd, 0};
        TrackMouseEvent(&track);
        break;
    }
    case WM_MOUSELEAVE: set_hover_row(-1); break;
    case WM_NCDESTROY: RemoveWindowSubclass(hwnd, list_proc, 1); break;
    default: break;
    }
    return DefSubclassProc(hwnd, message, wparam, lparam);
}

void populate() {
    g_app->populating = true;
    g_app->hover_row = -1;
    ListView_DeleteAllItems(g_app->list);
    for (int i = 0; i < static_cast<int>(g_app->report.checks.size()); ++i) {
        const Check& check = g_app->report.checks[static_cast<size_t>(i)];
        LVITEMW item{};
        item.mask = LVIF_TEXT;
        item.iItem = i;
        item.pszText = const_cast<wchar_t*>(check.name.c_str());
        ListView_InsertItem(g_app->list, &item);
        ListView_SetItemText(g_app->list, i, 1, const_cast<wchar_t*>(check.found.c_str()));
        std::wstring action = action_text(check);
        ListView_SetItemText(g_app->list, i, 2, action.data());
        ListView_SetItemState(g_app->list, i, INDEXTOSTATEIMAGEMASK(check.fix != Fix::None ? 2 : 0), LVIS_STATEIMAGEMASK);
    }
    g_app->populating = false;
    refresh_tips();
    update_buttons();
    show_idle_status();
}

LRESULT draw_list(NMLVCUSTOMDRAW* draw) {
    const style::Palette& p = style::palette();
    const int row = static_cast<int>(draw->nmcd.dwItemSpec);
    switch (draw->nmcd.dwDrawStage) {
    case CDDS_PREPAINT: return CDRF_NOTIFYITEMDRAW;
    case CDDS_ITEMPREPAINT: {
        // The selection is drawn here in the palette's colour, so the list's own (blue) highlight is turned off for the row.
        const bool selected = ListView_GetItemState(g_app->list, row, LVIS_SELECTED) & LVIS_SELECTED;
        g_app->row_back = selected ? p.selection : row == g_app->hover_row ? p.hover : p.card;
        draw->nmcd.uItemState &= ~(CDIS_SELECTED | CDIS_FOCUS);
        SetDCBrushColor(draw->nmcd.hdc, g_app->row_back);
        FillRect(draw->nmcd.hdc, &draw->nmcd.rc, static_cast<HBRUSH>(GetStockObject(DC_BRUSH)));
        draw->clrTextBk = g_app->row_back;
        draw->clrText = p.text;
        return CDRF_NOTIFYSUBITEMDRAW | CDRF_NOTIFYPOSTPAINT;
    }
    case CDDS_ITEMPREPAINT | CDDS_SUBITEM: {
        draw->nmcd.uItemState &= ~(CDIS_SELECTED | CDIS_FOCUS);
        draw->clrTextBk = g_app->row_back;
        draw->clrText = draw->iSubItem == 1 ? p.muted : p.text;
        // The list would wrap a long finding onto a second line in rows this tall: one line, cut short with an ellipsis (the status line has the rest).
        if (draw->iSubItem == 1 && row >= 0 && row < static_cast<int>(g_app->report.checks.size())) {
            RECT cell;
            ListView_GetSubItemRect(g_app->list, row, 1, LVIR_BOUNDS, &cell);
            SetDCBrushColor(draw->nmcd.hdc, g_app->row_back);
            FillRect(draw->nmcd.hdc, &cell, static_cast<HBRUSH>(GetStockObject(DC_BRUSH)));
            InflateRect(&cell, -scale(6), 0);
            HGDIOBJ old = SelectObject(draw->nmcd.hdc, g_app->font);
            SetBkMode(draw->nmcd.hdc, TRANSPARENT);
            SetTextColor(draw->nmcd.hdc, p.muted);
            DrawTextW(draw->nmcd.hdc, g_app->report.checks[static_cast<size_t>(row)].found.c_str(), -1, &cell,
                      DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS | DT_NOPREFIX);
            SelectObject(draw->nmcd.hdc, old);
            return CDRF_SKIPDEFAULT;
        }
        if (draw->iSubItem == 2 && row >= 0 && row < static_cast<int>(g_app->report.checks.size())) {
            const Check& check = g_app->report.checks[static_cast<size_t>(row)];
            RECT cell;
            ListView_GetSubItemRect(g_app->list, row, 2, LVIR_BOUNDS, &cell);
            SetDCBrushColor(draw->nmcd.hdc, g_app->row_back);
            FillRect(draw->nmcd.hdc, &cell, static_cast<HBRUSH>(GetStockObject(DC_BRUSH)));
            style::pill(draw->nmcd.hdc, cell, action_text(check), action_tone(check), g_app->bold, scale(24), scale(10), scale(6));
            return CDRF_SKIPDEFAULT;
        }
        SelectObject(draw->nmcd.hdc, draw->iSubItem == 0 ? g_app->bold : g_app->font);
        return CDRF_NEWFONT;
    }
    case CDDS_ITEMPOSTPAINT: {
        if (row + 1 < ListView_GetItemCount(g_app->list)) {
            RECT line = draw->nmcd.rc;
            line.left += scale(10);
            line.right -= scale(10);
            line.top = line.bottom - 1;
            SetDCBrushColor(draw->nmcd.hdc, p.separator);
            FillRect(draw->nmcd.hdc, &line, static_cast<HBRUSH>(GetStockObject(DC_BRUSH)));
        }
        return CDRF_DODEFAULT;
    }
    default: return CDRF_DODEFAULT;
    }
}

// ---- work

void start_detection() {
    g_app->busy = App::Busy::Detecting;
    g_app->have_report = false;
    update_buttons();
    set_progress(-1);
    set_status(L"Checking this PC...");
    const std::wstring dir = source_dir();
    std::vector<std::wstring> pretend = g_app->options.pretend;
    g_app->worker = std::thread([dir, pretend] {
        CoInitializeEx(nullptr, COINIT_MULTITHREADED);
        auto report = std::make_unique<Report>(detect(dir));
        bool changed = false;
        for (const std::wstring& key : pretend) {
            Check* check = report->find(key);
            const Pin* pin = find_pin(key);
            if (!check) continue;
            changed = true;
            if (pin) {
                check->state = State::Missing;
                check->found = L"Not installed";
                check->fix = Fix::Install;
                check->download = pin->download_size;
                check->disk = pin->disk_size;
                check->action = key == L"vs" ? L"Install Build Tools (about " + format_bytes(pin->download_size) + L")"
                                             : L"Install " + std::wstring(pin->version) + L" (" + format_bytes(pin->download_size) + L")";
            } else {
                check->state = key == L"disk" ? State::Warning : State::Problem;
                check->action = key == L"disk" ? L"Free up space" : L"Update the graphics driver";
            }
        }
        if (changed) {
            std::vector<std::wstring> keys;
            for (const Check& check : report->checks)
                if (check.fix != Fix::None) keys.push_back(check.key);
            if (std::find(pretend.begin(), pretend.end(), L"disk") == pretend.end()) update_disk_check(*report, dir, keys);
        }
        post_owned(kDetected, 0, std::move(report));
        CoUninitialize();
    });
}

void start_install() {
    if (!g_app->options.pretend.empty()) return;  // a screenshot's pretend rows are not real
    Plan plan;
    plan.fixes = selected_fixes();
    plan.get_source = true;
    plan.source_dir = source_dir();
    if (const std::wstring problem = source_problem(); !problem.empty()) {
        MessageBoxW(g_app->hwnd, problem.c_str(), kTitle, MB_ICONWARNING);
        return;
    }
    const std::vector<const Pin*> pins_used = pins_to_install();
    if (!pins_used.empty() && !confirm_install(pins_used)) return;
    g_app->busy = App::Busy::Installing;
    g_app->cancel = false;
    g_app->outcome.clear();
    update_buttons();
    const Report report = g_app->report;
    HWND owner = g_app->hwnd;
    g_app->worker = std::thread([report, plan, owner] {
        // Single-threaded COM, as ShellExecuteEx (the administrator prompt) asks of its callers.
        CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED | COINIT_DISABLE_OLE1DDE);
        Events events;
        events.log = [](const std::wstring& line) { post_text(kLog, 0, line); };
        events.progress = [](const std::wstring& text, double fraction) {
            post_text(kProgress, fraction < 0 ? static_cast<WPARAM>(-1) : static_cast<WPARAM>(fraction * 1000.0), text);
        };
        events.cancel = &g_app->cancel;
        events.owner = owner;
        auto outcome = std::make_unique<Outcome>(apply(report, plan, events));
        post_owned(kFinished, 0, std::move(outcome));
        CoUninitialize();
    });
}

void join_worker() {
    if (g_app->worker.joinable()) g_app->worker.join();
}

void browse_folder() {
    IFileOpenDialog* dialog = nullptr;
    if (FAILED(CoCreateInstance(CLSID_FileOpenDialog, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(&dialog)))) return;
    DWORD options = 0;
    dialog->GetOptions(&options);
    dialog->SetOptions(options | FOS_PICKFOLDERS | FOS_FORCEFILESYSTEM);
    dialog->SetTitle(L"Choose where to put Paper Mache's source code");
    std::wstring start = source_dir();
    while (!start.empty() && !directory_exists(start)) start = parent_path(start);
    IShellItem* folder = nullptr;
    if (!start.empty() && SUCCEEDED(SHCreateItemFromParsingName(start.c_str(), nullptr, IID_PPV_ARGS(&folder)))) {
        dialog->SetFolder(folder);
        folder->Release();
    }
    if (SUCCEEDED(dialog->Show(g_app->hwnd))) {
        IShellItem* result = nullptr;
        if (SUCCEEDED(dialog->GetResult(&result))) {
            wchar_t* path = nullptr;
            if (SUCCEEDED(result->GetDisplayName(SIGDN_FILESYSPATH, &path))) {
                std::wstring chosen = path;
                // An empty folder or a checkout is used as it is; any other folder gets a new folder inside it.
                if (!directory_empty(chosen) && !is_checkout(chosen)) chosen = join(chosen, L"switchTTYD-recompilation");
                set_text(g_app->source_edit, chosen);
                CoTaskMemFree(path);
            }
            result->Release();
        }
    }
    dialog->Release();
}

// ---- screenshots (--screenshot)

bool save_png(HWND hwnd, const std::wstring& path) {
    RECT rect;
    GetWindowRect(hwnd, &rect);
    const int width = rect.right - rect.left, height = rect.bottom - rect.top;
    BITMAPINFO info{};
    info.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
    info.bmiHeader.biWidth = width;
    info.bmiHeader.biHeight = -height;
    info.bmiHeader.biPlanes = 1;
    info.bmiHeader.biBitCount = 32;
    void* bits = nullptr;
    HDC screen = GetDC(nullptr);
    HBITMAP bitmap = CreateDIBSection(screen, &info, DIB_RGB_COLORS, &bits, nullptr, 0);
    HDC memory = CreateCompatibleDC(screen);
    HGDIOBJ old = SelectObject(memory, bitmap);
    PrintWindow(hwnd, memory, PW_RENDERFULLCONTENT);
    SelectObject(memory, old);
    DeleteDC(memory);
    ReleaseDC(nullptr, screen);
    for (int i = 0; i < width * height; ++i) static_cast<unsigned char*>(bits)[i * 4 + 3] = 255;

    bool ok = false;
    IWICImagingFactory* factory = nullptr;
    IWICStream* stream = nullptr;
    IWICBitmapEncoder* encoder = nullptr;
    IWICBitmapFrameEncode* frame = nullptr;
    if (SUCCEEDED(CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(&factory))) && SUCCEEDED(factory->CreateStream(&stream)) &&
        SUCCEEDED(stream->InitializeFromFilename(path.c_str(), GENERIC_WRITE)) && SUCCEEDED(factory->CreateEncoder(GUID_ContainerFormatPng, nullptr, &encoder)) &&
        SUCCEEDED(encoder->Initialize(stream, WICBitmapEncoderNoCache)) && SUCCEEDED(encoder->CreateNewFrame(&frame, nullptr)) && SUCCEEDED(frame->Initialize(nullptr)) &&
        SUCCEEDED(frame->SetSize(static_cast<UINT>(width), static_cast<UINT>(height)))) {
        WICPixelFormatGUID format = GUID_WICPixelFormat32bppBGRA;
        ok = SUCCEEDED(frame->SetPixelFormat(&format)) &&
             SUCCEEDED(frame->WritePixels(static_cast<UINT>(height), static_cast<UINT>(width * 4), static_cast<UINT>(width * height * 4), static_cast<BYTE*>(bits))) &&
             SUCCEEDED(frame->Commit()) && SUCCEEDED(encoder->Commit());
    }
    if (frame) frame->Release();
    if (encoder) encoder->Release();
    if (stream) stream->Release();
    if (factory) factory->Release();
    DeleteObject(bitmap);
    return ok;
}

struct ConfirmCapture {
    std::wstring path;
    int ticks = 0;
};

bool confirm_install(const std::vector<const Pin*>& pins_used, const std::wstring& capture) {
    std::vector<std::wstring> names, links;
    for (const Pin* pin : pins_used) {
        names.push_back(pin->name);
        links.push_back(L"<a href=\"" + std::wstring(pin->license_url) + L"\">" + pin->license_name + L"</a>");
    }
    const std::wstring instruction = L"Install " + list_names(names) + L"?";
    const std::wstring content = L"Installing accepts the license terms of " + list_names(links) +
                                 L".\n\nEach download comes from its publisher and is checked before it runs. Windows asks once for administrator permission.";
    const TASKDIALOG_BUTTON buttons[] = {{IDOK, L"Install"}};
    TASKDIALOGCONFIG config{};
    config.cbSize = sizeof config;
    config.hwndParent = g_app->hwnd;
    config.dwFlags = TDF_ENABLE_HYPERLINKS | TDF_ALLOW_DIALOG_CANCELLATION | TDF_POSITION_RELATIVE_TO_WINDOW | (capture.empty() ? 0 : TDF_CALLBACK_TIMER);
    config.cxWidth = 260;  // dialog units: the license links stay on one line
    config.pszWindowTitle = kTitle;
    config.pszMainInstruction = instruction.c_str();
    config.pszContent = content.c_str();
    config.cButtons = 1;
    config.pButtons = buttons;
    config.dwCommonButtons = TDCBF_CANCEL_BUTTON;
    config.nDefaultButton = IDOK;
    ConfirmCapture shot{capture};
    config.lpCallbackData = reinterpret_cast<LONG_PTR>(&shot);
    config.pfCallback = [](HWND dialog, UINT note, WPARAM, LPARAM lparam, LONG_PTR data) -> HRESULT {
        auto* shot = reinterpret_cast<ConfirmCapture*>(data);
        if (note == TDN_CREATED) SendMessageW(dialog, TDM_SET_BUTTON_ELEVATION_REQUIRED_STATE, IDOK, TRUE);  // the shield: Install asks for administrator rights
        if (note == TDN_HYPERLINK_CLICKED) ShellExecuteW(dialog, L"open", reinterpret_cast<const wchar_t*>(lparam), nullptr, nullptr, SW_SHOWNORMAL);
        if (note == TDN_TIMER && !shot->path.empty() && ++shot->ticks == 3) {
            if (!save_png(dialog, shot->path)) g_app->exit_code = 3;
            SendMessageW(dialog, TDM_CLICK_BUTTON, IDCANCEL, 0);
        }
        return S_OK;
    };
    int pressed = 0;
    return SUCCEEDED(TaskDialogIndirect(&config, &pressed, nullptr, nullptr)) && pressed == IDOK;
}

bool pretending(const wchar_t* key) { return std::find(g_app->options.pretend.begin(), g_app->options.pretend.end(), key) != g_app->options.pretend.end(); }

// --pretend select, busy, marquee, done and failed show those states for a screenshot; confirm captures the question Install asks instead of the window.
bool pretend_states() {
    if (pretending(L"confirm")) {
        confirm_install(pins_to_install(), g_app->options.screenshot);
        return false;
    }
    if (pretending(L"select")) ListView_SetItemState(g_app->list, 1, LVIS_SELECTED | LVIS_FOCUSED, LVIS_SELECTED | LVIS_FOCUSED);
    if (pretending(L"tip")) {
        // Every row's tooltip must be found at its row's centre. Then row 6's is shown where a hover would put it, for <screenshot>.tip.png.
        const int rows = ListView_GetItemCount(g_app->list);
        int found = 0;
        for (int i = 0; i < rows; ++i) {
            RECT row;
            ListView_GetItemRect(g_app->list, i, &row, LVIR_BOUNDS);
            TTHITTESTINFOW hit{};
            hit.hwnd = g_app->list;
            hit.pt = {(row.left + row.right) / 2, (row.top + row.bottom) / 2};
            hit.ti.cbSize = sizeof hit.ti;
            if (SendMessageW(g_app->tip, TTM_HITTESTW, 0, reinterpret_cast<LPARAM>(&hit)) && hit.ti.uId == static_cast<UINT_PTR>(i)) ++found;
        }
        printf("tooltips: %d of %d rows found by hit test\n", found, rows);
        if (found != rows) g_app->exit_code = 1;
        set_hover_row(6);
        wchar_t text[1024] = {};
        TTTOOLINFOW tool{};
        tool.cbSize = sizeof tool;
        tool.hwnd = g_app->list;
        tool.uId = 6;
        tool.lpszText = text;
        SendMessageW(g_app->tip, TTM_GETTEXTW, 1024, reinterpret_cast<LPARAM>(&tool));
        TTTOOLINFOW track{};
        track.cbSize = sizeof track;
        track.uFlags = TTF_TRACK | TTF_ABSOLUTE;
        track.hwnd = g_app->hwnd;
        track.uId = 1000;
        track.lpszText = text;
        SendMessageW(g_app->tip, TTM_ADDTOOLW, 0, reinterpret_cast<LPARAM>(&track));
        RECT row;
        ListView_GetItemRect(g_app->list, 6, &row, LVIR_BOUNDS);
        POINT at{row.left + scale(120), row.bottom + scale(4)};
        ClientToScreen(g_app->list, &at);
        SendMessageW(g_app->tip, TTM_TRACKPOSITION, 0, MAKELPARAM(at.x, at.y));
        SendMessageW(g_app->tip, TTM_TRACKACTIVATE, TRUE, reinterpret_cast<LPARAM>(&track));
    }
    if (pretending(L"busy") || pretending(L"marquee")) {
        g_app->busy = App::Busy::Installing;
        update_buttons();
        append_log(L"Downloading Git 2.56.1.2 from https://github.com/git-for-windows/git/releases/download/v2.56.1.windows.2/Git-2.56.1.2-64-bit.exe");
        append_log(L"  Checked: SHA-256 4666c08263a3d9e2b2631cc27a4b4b4fac67ce9815470b8fe10219dc09bd8b1f.");
        append_log(L"Downloading Clang/LLVM 23.1.7 from https://github.com/llvm/llvm-project/releases/download/llvmorg-23.1.7/LLVM-23.1.7-win64.msi");
        if (pretending(L"busy")) {
            set_progress(420);
            set_status(L"Downloading Clang/LLVM (256 MB of 610 MB)");
        } else {
            set_progress(-1);
            g_app->marquee = scale(260);
            set_status(L"Installing Visual Studio 2026 Build Tools: its own window shows progress, and this can take 10 to 30 minutes");
        }
    }
    if (pretending(L"done") || pretending(L"failed")) {
        g_app->outcome_ok = pretending(L"done");
        g_app->outcome = g_app->outcome_ok ? L"Done. Every tool Paper Mache needs to build is installed."
                                           : L"Something did not install. The log says what; run Setup again to retry.";
        set_progress(g_app->outcome_ok ? 1000 : 0);
        show_idle_status();
    }
    return true;
}

// ---- the window procedure

HWND child(const wchar_t* cls, const wchar_t* text, DWORD style, int id, DWORD ex = 0) {
    return CreateWindowExW(ex, cls, text, WS_CHILD | WS_VISIBLE | style, 0, 0, 10, 10, g_app->hwnd, reinterpret_cast<HMENU>(static_cast<INT_PTR>(id)),
                           GetModuleHandleW(nullptr), nullptr);
}

HWND push_button(const wchar_t* text, int id) {
    HWND button = child(L"BUTTON", text, WS_TABSTOP | BS_OWNERDRAW, id);
    SetWindowSubclass(button, button_proc, 1, 0);
    return button;
}

void create_controls() {
    g_app->list = child(WC_LISTVIEWW, L"", WS_TABSTOP | LVS_REPORT | LVS_SINGLESEL | LVS_SHOWSELALWAYS | LVS_NOCOLUMNHEADER, kList);
    ListView_SetExtendedListViewStyle(g_app->list, LVS_EX_CHECKBOXES | LVS_EX_FULLROWSELECT | LVS_EX_DOUBLEBUFFER);
    for (int i = 0; i < 3; ++i) {
        LVCOLUMNW column{};
        column.mask = LVCF_WIDTH;
        column.cx = 100;
        ListView_InsertColumn(g_app->list, i, &column);
    }
    SetWindowSubclass(g_app->list, list_proc, 1, 0);
    g_app->tip = CreateWindowExW(WS_EX_TOPMOST, TOOLTIPS_CLASSW, nullptr, WS_POPUP | TTS_ALWAYSTIP | TTS_NOPREFIX, CW_USEDEFAULT, CW_USEDEFAULT, CW_USEDEFAULT,
                                 CW_USEDEFAULT, g_app->hwnd, nullptr, GetModuleHandleW(nullptr), nullptr);
    SendMessageW(g_app->tip, TTM_SETDELAYTIME, TTDT_INITIAL, 350);
    SendMessageW(g_app->tip, TTM_SETDELAYTIME, TTDT_AUTOPOP, 30000);
    g_app->source_label = child(L"STATIC", L"Source code folder:", SS_LEFT | SS_NOPREFIX | SS_CENTERIMAGE, kSourceLabel);
    g_app->source_edit = child(L"EDIT", L"", WS_TABSTOP | ES_AUTOHSCROLL, kSourceEdit);
    g_app->browse = push_button(L"Browse...", kBrowse);
    g_app->progress = child(L"STATIC", L"", SS_OWNERDRAW, kProgressBar);
    g_app->status = child(L"STATIC", L"", SS_LEFT | SS_NOPREFIX | SS_ENDELLIPSIS | SS_CENTERIMAGE, kStatus);
    g_app->log = child(L"EDIT", L"", WS_TABSTOP | WS_VSCROLL | ES_MULTILINE | ES_READONLY | ES_AUTOVSCROLL, kLogBox);
    g_app->recheck = push_button(L"Check again", kRecheck);
    g_app->open_folder = push_button(L"Open folder", kOpenFolder);
    g_app->install = push_button(L"Install", kInstall);
    g_app->close = push_button(L"Close", kClose);

    const std::wstring dir = default_source_dir();
    set_text(g_app->source_edit, dir);
    append_log(L"Log file: " + log_path());
}

void request_close() {
    if (g_app->busy == App::Busy::Installing && g_app->options.pretend.empty()) {
        if (MessageBoxW(g_app->hwnd,
                        L"Stop Setup?\n\nA download or the source checkout stops now. An installer that has already started finishes first, in its own time.", kTitle,
                        MB_ICONQUESTION | MB_YESNO | MB_DEFBUTTON2) != IDYES)
            return;
        g_app->cancel = true;
        g_app->close_when_idle = true;
        set_status(L"Stopping...");
        return;
    }
    if (g_app->busy == App::Busy::Detecting) {
        g_app->close_when_idle = true;
        return;
    }
    DestroyWindow(g_app->hwnd);
}

LRESULT on_notify(NMHDR* header) {
    if (header->idFrom != kList) return 0;
    if (header->code == LVN_ITEMCHANGING) {
        // Only rows with something to do have a check box.
        const auto* change = reinterpret_cast<NMLISTVIEW*>(header);
        if (g_app->populating || !(change->uChanged & LVIF_STATE) || !((change->uNewState ^ change->uOldState) & LVIS_STATEIMAGEMASK)) return FALSE;
        if (change->iItem < 0 || change->iItem >= static_cast<int>(g_app->report.checks.size())) return FALSE;
        return g_app->report.checks[static_cast<size_t>(change->iItem)].fix == Fix::None ? TRUE : FALSE;
    }
    if (header->code == LVN_ITEMCHANGED) {
        const auto* change = reinterpret_cast<NMLISTVIEW*>(header);
        if (g_app->populating || change->iItem < 0 || change->iItem >= static_cast<int>(g_app->report.checks.size())) return 0;
        if ((change->uNewState ^ change->uOldState) & LVIS_STATEIMAGEMASK) {
            refresh_disk_row();
            update_buttons();
        }
        return 0;
    }
    if (header->code == LVN_ENDSCROLL) refresh_tips();  // the rows moved under their tooltips
    if (header->code == NM_CUSTOMDRAW) return draw_list(reinterpret_cast<NMLVCUSTOMDRAW*>(header));
    return 0;
}

LRESULT CALLBACK window_proc(HWND hwnd, UINT message, WPARAM wparam, LPARAM lparam) {
    const style::Palette& p = style::palette();
    switch (message) {
    case WM_CREATE: {
        g_app->hwnd = hwnd;
        g_app->dpi = GetDpiForWindow(hwnd);
        create_controls();
        make_fonts();
        make_brushes();
        style_list();
        style_title_bar();
        // 820 x 684 at 100%, centred on the monitor's work area, and no larger than it.
        RECT rect{0, 0, scale(820), scale(684)};
        AdjustWindowRectExForDpi(&rect, WS_OVERLAPPEDWINDOW, FALSE, 0, g_app->dpi);
        MONITORINFO monitor{};
        monitor.cbSize = sizeof monitor;
        GetMonitorInfoW(MonitorFromWindow(hwnd, MONITOR_DEFAULTTOPRIMARY), &monitor);
        const int w = rect.right - rect.left, h = rect.bottom - rect.top;
        const LONG x = (monitor.rcWork.left + monitor.rcWork.right - w) / 2, y = (monitor.rcWork.top + monitor.rcWork.bottom - h) / 2;
        const RECT place = fit_to_work_area({x, y, x + w, y + h});
        SetWindowPos(hwnd, nullptr, place.left, place.top, place.right - place.left, place.bottom - place.top, SWP_NOZORDER | SWP_NOACTIVATE);
        layout();
        start_detection();
        return 0;
    }
    case WM_SIZE: layout(); return 0;
    case WM_GETMINMAXINFO: {
        if (!g_app->hwnd) break;
        auto* info = reinterpret_cast<MINMAXINFO*>(lparam);
        RECT window;
        GetWindowRect(hwnd, &window);
        const RECT smallest = fit_to_work_area({window.left, window.top, window.left + scale(720), window.top + scale(640)});
        info->ptMinTrackSize = {smallest.right - smallest.left, smallest.bottom - smallest.top};
        return 0;
    }
    case WM_DPICHANGED: {
        g_app->dpi = HIWORD(wparam);
        make_fonts();
        style_list();
        // The place Windows suggests, unless the window at its new size does not fit there.
        const RECT suggested = *reinterpret_cast<const RECT*>(lparam), fitted = fit_to_work_area(suggested);
        const bool fits = fitted.right - fitted.left == suggested.right - suggested.left && fitted.bottom - fitted.top == suggested.bottom - suggested.top;
        const RECT place = fits ? suggested : fitted;
        SetWindowPos(hwnd, nullptr, place.left, place.top, place.right - place.left, place.bottom - place.top, SWP_NOZORDER | SWP_NOACTIVATE);
        layout();
        return 0;
    }
    case WM_SETTINGCHANGE:
    case WM_SYSCOLORCHANGE:
    case WM_THEMECHANGED: restyle(); break;
    case WM_ERASEBKGND: return 1;
    case WM_PAINT: {
        PAINTSTRUCT ps;
        HDC dc = BeginPaint(hwnd, &ps);
        paint(dc);
        EndPaint(hwnd, &ps);
        return 0;
    }
    case WM_DRAWITEM: {
        const auto* item = reinterpret_cast<DRAWITEMSTRUCT*>(lparam);
        if (item->CtlID == kProgressBar) {
            style::progress(item->hDC, item->rcItem, g_app->progress_permille, g_app->marquee, p.body);
        } else {
            style::button(*item, item->CtlID == kInstall ? style::ButtonKind::Primary : style::ButtonKind::Secondary, item->hwndItem == g_app->hot, g_app->bold,
                          scale(6), p.body);
        }
        return TRUE;
    }
    case WM_CTLCOLORSTATIC: {
        HDC dc = reinterpret_cast<HDC>(wparam);
        const HWND control = reinterpret_cast<HWND>(lparam);
        SetBkMode(dc, TRANSPARENT);
        if (control == g_app->log) {
            SetTextColor(dc, p.muted);
            SetBkColor(dc, p.log);
            return reinterpret_cast<LRESULT>(g_app->log_brush);
        }
        if (control == g_app->source_edit) {  // disabled
            SetTextColor(dc, p.disabled_text);
            SetBkColor(dc, p.field_disabled);
            return reinterpret_cast<LRESULT>(g_app->field_disabled);
        }
        COLORREF text = p.text;
        if (control == g_app->status) text = g_app->status_tone == Tone::Good ? p.ready_text : g_app->status_tone == Tone::Bad ? p.problem_text : p.text;
        SetTextColor(dc, text);
        SetBkColor(dc, p.body);
        return reinterpret_cast<LRESULT>(g_app->body);
    }
    case WM_CTLCOLOREDIT: {
        HDC dc = reinterpret_cast<HDC>(wparam);
        SetTextColor(dc, p.text);
        SetBkColor(dc, p.field);
        return reinterpret_cast<LRESULT>(g_app->field);
    }
    case WM_NOTIFY: return on_notify(reinterpret_cast<NMHDR*>(lparam));
    case WM_COMMAND:
        switch (LOWORD(wparam)) {
        case kInstall:
            if (IsWindowEnabled(g_app->install)) start_install();
            return 0;
        case kClose: request_close(); return 0;
        case kRecheck:
            g_app->outcome.clear();
            start_detection();
            return 0;
        case kBrowse: browse_folder(); return 0;
        case kOpenFolder: ShellExecuteW(hwnd, L"open", source_dir().c_str(), nullptr, nullptr, SW_SHOWNORMAL); return 0;
        case kSourceEdit:
            if (HIWORD(wparam) == EN_CHANGE && g_app->have_report && g_app->busy == App::Busy::None) {
                refresh_disk_row();
                update_buttons();
                show_idle_status();
            }
            return 0;
        default: break;
        }
        break;
    case kDetected: {
        join_worker();
        std::unique_ptr<Report> report(reinterpret_cast<Report*>(lparam));
        g_app->report = std::move(*report);
        g_app->have_report = true;
        g_app->busy = App::Busy::None;
        set_progress(!g_app->outcome.empty() && g_app->outcome_ok ? 1000 : 0);
        populate();
        if (g_app->close_when_idle) {
            DestroyWindow(hwnd);
        } else if (!g_app->options.screenshot.empty()) {
            if (pretend_states()) SetTimer(hwnd, kScreenshotTimer, 400, nullptr);
            else DestroyWindow(hwnd);
        }
        return 0;
    }
    case kLog: {
        std::unique_ptr<std::wstring> line(reinterpret_cast<std::wstring*>(lparam));
        append_log(*line);
        return 0;
    }
    case kProgress: {
        std::unique_ptr<std::wstring> text(reinterpret_cast<std::wstring*>(lparam));
        set_progress(static_cast<int>(static_cast<INT_PTR>(wparam)));
        if (!g_app->close_when_idle) set_status(*text);
        return 0;
    }
    case kFinished: {
        join_worker();
        std::unique_ptr<Outcome> outcome(reinterpret_cast<Outcome*>(lparam));
        g_app->busy = App::Busy::None;
        set_progress(outcome->ok ? 1000 : 0);
        if (g_app->close_when_idle) {
            DestroyWindow(hwnd);
            return 0;
        }
        if (outcome->ok && outcome->restart_needed)
            MessageBoxW(hwnd, L"An installer asked for Windows to restart. Restart before you run Install.cmd.", kTitle, MB_ICONINFORMATION);
        // Check again, so the rows show what is there now; the summary stays in the status line.
        start_detection();
        g_app->outcome = outcome->summary;
        g_app->outcome_ok = outcome->ok;
        return 0;
    }
    case WM_TIMER:
        if (wparam == kMarqueeTimer) {
            g_app->marquee += scale(5);
            InvalidateRect(g_app->progress, nullptr, FALSE);
        } else if (wparam == kScreenshotTimer) {
            KillTimer(hwnd, kScreenshotTimer);
            KillTimer(hwnd, kMarqueeTimer);
            if (!save_png(hwnd, g_app->options.screenshot)) g_app->exit_code = 3;
            if (pretending(L"tip") && !save_png(g_app->tip, g_app->options.screenshot + L".tip.png")) g_app->exit_code = 3;
            DestroyWindow(hwnd);
        }
        return 0;
    case WM_CLOSE: request_close(); return 0;
    case WM_DESTROY:
        join_worker();
        // A worker may have posted its final messages while the window was closing.
        for (MSG msg; PeekMessageW(&msg, hwnd, kDetected, kFinished, PM_REMOVE);) {
            if (msg.message == kDetected) delete reinterpret_cast<Report*>(msg.lParam);
            else if (msg.message == kFinished) delete reinterpret_cast<Outcome*>(msg.lParam);
            else delete reinterpret_cast<std::wstring*>(msg.lParam);
        }
        PostQuitMessage(g_app->exit_code);
        return 0;
    default: break;
    }
    return DefWindowProcW(hwnd, message, wparam, lparam);
}

}  // namespace

int run_window(const WindowOptions& options) {
    App app;
    app.options = options;
    g_app = &app;
    INITCOMMONCONTROLSEX controls{sizeof controls, ICC_LISTVIEW_CLASSES | ICC_BAR_CLASSES | ICC_STANDARD_CLASSES};
    InitCommonControlsEx(&controls);
    CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED | COINIT_DISABLE_OLE1DDE);
    style::start();

    const HINSTANCE instance = GetModuleHandleW(nullptr);
    WNDCLASSEXW cls{};
    cls.cbSize = sizeof cls;
    cls.lpfnWndProc = window_proc;
    cls.hInstance = instance;
    cls.hCursor = LoadCursorW(nullptr, IDC_ARROW);
    cls.lpszClassName = L"PaperMacheSetup";
    cls.hIcon = static_cast<HICON>(LoadImageW(instance, MAKEINTRESOURCEW(1), IMAGE_ICON, 0, 0, LR_DEFAULTSIZE));
    cls.hIconSm = static_cast<HICON>(LoadImageW(instance, MAKEINTRESOURCEW(1), IMAGE_ICON, GetSystemMetrics(SM_CXSMICON), GetSystemMetrics(SM_CYSMICON), 0));
    RegisterClassExW(&cls);
    HWND hwnd = CreateWindowExW(WS_EX_CONTROLPARENT, cls.lpszClassName, kTitle, WS_OVERLAPPEDWINDOW | WS_CLIPCHILDREN, CW_USEDEFAULT, CW_USEDEFAULT, 820, 680, nullptr,
                                nullptr, instance, nullptr);
    if (!hwnd) return 3;
    ShowWindow(hwnd, SW_SHOWNORMAL);
    UpdateWindow(hwnd);

    MSG message;
    int code = 0;
    while (GetMessageW(&message, nullptr, 0, 0) > 0) {
        if (IsDialogMessageW(hwnd, &message)) continue;
        TranslateMessage(&message);
        DispatchMessageW(&message);
    }
    if (message.message == WM_QUIT) code = static_cast<int>(message.wParam);
    for (HFONT font : {app.font, app.bold, app.caption, app.title, app.subtitle, app.mono})
        if (font) DeleteObject(font);
    for (HBRUSH brush : {app.body, app.field, app.field_disabled, app.log_brush})
        if (brush) DeleteObject(brush);
    if (app.icon) DestroyIcon(app.icon);
    g_app = nullptr;
    style::stop();
    CoUninitialize();
    return code;
}

}  // namespace setup
