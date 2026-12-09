// The Setup window (setup.h): what is installed, what Setup will do, the source folder, progress and a log. Detection and installing run on a worker thread that
// posts its results back here.
#include "setup/setup.h"

#include <commctrl.h>
#include <shellapi.h>
#include <shobjidl.h>
#include <uxtheme.h>
#include <wincodec.h>

#include <algorithm>
#include <memory>
#include <thread>

namespace setup {
namespace {

enum : UINT {
    kDetected = WM_APP + 1,  // lParam: Report*
    kLog,                    // lParam: std::wstring*
    kProgress,               // wParam: permille, or -1 for unknown; lParam: std::wstring*
    kFinished,               // lParam: Outcome*
    kScreenshot,
};

enum : int {
    kList = 100,
    kSourceCheck,
    kSourceEdit,
    kBrowse,
    kLicense,
    kProgressBar,
    kStatus,
    kLogBox,
    kRecheck,
    kOpenFolder,
    kInstall = IDOK,
    kClose = IDCANCEL,
};

struct App {
    WindowOptions options;
    HWND hwnd = nullptr, title = nullptr, subtitle = nullptr, list = nullptr, source_check = nullptr, source_edit = nullptr, browse = nullptr, license = nullptr,
         progress = nullptr, status = nullptr, log = nullptr, recheck = nullptr, open_folder = nullptr, install = nullptr, close = nullptr;
    UINT dpi = 96;
    HFONT font = nullptr, title_font = nullptr;
    Report report;
    bool have_report = false;
    enum class Busy { None, Detecting, Installing } busy = Busy::None;
    std::thread worker;
    std::atomic<bool> cancel{false};
    bool close_when_idle = false;
    bool populating = false;
    std::wstring outcome;  // the last install's summary, kept in the status line until the next action
    int exit_code = 0;
    bool outcome_ok = false;
};

App* g_app = nullptr;

int scale(int value) { return MulDiv(value, static_cast<int>(g_app->dpi), 96); }

std::wstring window_text(HWND hwnd) {
    std::wstring text(static_cast<size_t>(GetWindowTextLengthW(hwnd)) + 1, L'\0');
    text.resize(static_cast<size_t>(GetWindowTextW(hwnd, text.data(), static_cast<int>(text.size()))));
    return text;
}

void set_text(HWND hwnd, const std::wstring& text) { SetWindowTextW(hwnd, text.c_str()); }

void post_text(UINT message, WPARAM wparam, const std::wstring& text) {
    if (!PostMessageW(g_app->hwnd, message, wparam, reinterpret_cast<LPARAM>(new std::wstring(text)))) {
        // The window is gone; the text is dropped.
    }
}

void append_log(const std::wstring& line) {
    const int end = GetWindowTextLengthW(g_app->log);
    SendMessageW(g_app->log, EM_SETSEL, end, end);
    const std::wstring text = (end ? L"\r\n" : L"") + line;
    SendMessageW(g_app->log, EM_REPLACESEL, FALSE, reinterpret_cast<LPARAM>(text.c_str()));
}

void set_progress(int permille) {
    const LONG_PTR style = GetWindowLongPtrW(g_app->progress, GWL_STYLE);
    const bool marquee = permille < 0;
    if (marquee != ((style & PBS_MARQUEE) != 0)) {
        SetWindowLongPtrW(g_app->progress, GWL_STYLE, marquee ? style | PBS_MARQUEE : style & ~PBS_MARQUEE);
        SendMessageW(g_app->progress, PBM_SETMARQUEE, marquee, 30);
    }
    if (!marquee) SendMessageW(g_app->progress, PBM_SETPOS, static_cast<WPARAM>(permille), 0);
}

// ---- fonts and layout

void make_fonts() {
    if (g_app->font) DeleteObject(g_app->font);
    if (g_app->title_font) DeleteObject(g_app->title_font);
    NONCLIENTMETRICSW metrics{sizeof metrics};
    SystemParametersInfoForDpi(SPI_GETNONCLIENTMETRICS, sizeof metrics, &metrics, 0, g_app->dpi);
    g_app->font = CreateFontIndirectW(&metrics.lfMessageFont);
    LOGFONTW title = metrics.lfMessageFont;
    title.lfHeight = -MulDiv(16, static_cast<int>(g_app->dpi), 72);
    title.lfWeight = FW_SEMIBOLD;
    g_app->title_font = CreateFontIndirectW(&title);
    for (HWND child = GetWindow(g_app->hwnd, GW_CHILD); child; child = GetWindow(child, GW_HWNDNEXT))
        SendMessageW(child, WM_SETFONT, reinterpret_cast<WPARAM>(child == g_app->title ? g_app->title_font : g_app->font), TRUE);
}

void layout() {
    RECT client;
    GetClientRect(g_app->hwnd, &client);
    const int width = client.right, height = client.bottom, margin = scale(16), gap = scale(10);
    const int inner = width - 2 * margin;
    int y = scale(14);
    MoveWindow(g_app->title, margin, y, inner, scale(32), TRUE);
    y += scale(36);
    MoveWindow(g_app->subtitle, margin, y, inner, scale(36), TRUE);
    y += scale(36) + gap;

    const int button_h = scale(30), button_y = height - margin - button_h;
    MoveWindow(g_app->recheck, margin, button_y, scale(110), button_h, TRUE);
    MoveWindow(g_app->open_folder, margin + scale(118), button_y, scale(110), button_h, TRUE);
    MoveWindow(g_app->close, width - margin - scale(100), button_y, scale(100), button_h, TRUE);
    MoveWindow(g_app->install, width - margin - scale(100) - scale(8) - scale(110), button_y, scale(110), button_h, TRUE);
    const int log_h = scale(110), log_y = button_y - gap - log_h;
    MoveWindow(g_app->log, margin, log_y, inner, log_h, TRUE);
    const int status_h = scale(20), status_y = log_y - scale(6) - status_h;
    MoveWindow(g_app->status, margin, status_y, inner, status_h, TRUE);
    const int progress_h = scale(14), progress_y = status_y - scale(6) - progress_h;
    MoveWindow(g_app->progress, margin, progress_y, inner, progress_h, TRUE);
    const int license_h = scale(36), license_y = progress_y - gap - license_h;
    MoveWindow(g_app->license, margin, license_y, inner, license_h, TRUE);
    const int source_h = scale(26), source_y = license_y - gap - source_h;
    const int check_w = scale(200), browse_w = scale(96);
    MoveWindow(g_app->source_check, margin, source_y + scale(2), check_w, scale(22), TRUE);
    MoveWindow(g_app->source_edit, margin + check_w + scale(6), source_y, inner - check_w - scale(6) - browse_w - scale(8), source_h, TRUE);
    MoveWindow(g_app->browse, width - margin - browse_w, source_y - scale(1), browse_w, source_h + scale(2), TRUE);
    const int list_h = std::max(scale(120), source_y - gap - y);
    MoveWindow(g_app->list, margin, y, inner, list_h, TRUE);

    const int first = scale(215), last = scale(230);
    const int middle = std::max(scale(120), inner - first - last - GetSystemMetricsForDpi(SM_CXVSCROLL, g_app->dpi) - scale(4));
    ListView_SetColumnWidth(g_app->list, 0, first);
    ListView_SetColumnWidth(g_app->list, 1, middle);
    ListView_SetColumnWidth(g_app->list, 2, last);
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

bool source_wanted() { return SendMessageW(g_app->source_check, BM_GETCHECK, 0, 0) == BST_CHECKED; }

void update_license() {
    std::vector<const Pin*> pins_used;
    for (const std::wstring& key : selected_fixes()) {
        const Check* check = g_app->report.find(key);
        if (check && check->fix == Fix::Install) pins_used.push_back(find_pin(key));
    }
    std::wstring text;
    if (pins_used.empty()) {
        text = L"Setup downloads tools only from their publishers and checks each download before it runs. It downloads no game files.";
    } else {
        text = L"Installing accepts the license terms of ";
        for (size_t i = 0; i < pins_used.size(); ++i) {
            if (i) text += i + 1 == pins_used.size() ? L" and " : L", ";
            text += L"<a href=\"" + std::wstring(pins_used[i]->license_url) + L"\">" + pins_used[i]->license_name + L"</a>";
        }
        text += L". Each comes from its publisher and is checked before it runs.";
    }
    set_text(g_app->license, text);
}

void update_buttons() {
    const bool idle = g_app->busy == App::Busy::None;
    const bool anything = !selected_fixes().empty() || source_wanted();
    EnableWindow(g_app->install, idle && g_app->have_report && anything);
    EnableWindow(g_app->recheck, idle);
    EnableWindow(g_app->list, idle);
    EnableWindow(g_app->source_check, idle);
    EnableWindow(g_app->source_edit, idle && source_wanted());
    EnableWindow(g_app->browse, idle && source_wanted());
    ShowWindow(g_app->open_folder, is_checkout(source_dir()) ? SW_SHOW : SW_HIDE);
    set_text(g_app->source_check, is_checkout(source_dir()) ? L"Update the source code in:" : L"Get the source code into:");
}

std::wstring idle_status() {
    if (!g_app->outcome.empty()) return g_app->outcome;
    if (!g_app->have_report) return L"";
    size_t to_do = 0, problems = 0;
    for (const Check& check : g_app->report.checks) {
        if (check.fix != Fix::None) ++to_do;
        if (check.state == State::Problem) ++problems;
    }
    if (to_do == 0 && problems == 0) {
        if (is_checkout(source_dir())) return L"Everything Paper Mache needs to build is installed. Run Install.cmd in the source folder.";
        return source_wanted() ? L"Every tool Paper Mache needs to build is installed. Choose Install to get the source code."
                               : L"Every tool Paper Mache needs to build is installed.";
    }
    std::wstring text;
    if (to_do) text = std::to_wstring(to_do) + (to_do == 1 ? L" tool needs" : L" tools need") + L" installing or fixing: choose Install.";
    if (problems) text += (text.empty() ? L"" : L" ") + std::wstring(L"Rows in red need your attention. Select one for details.");
    return text;
}

// The disk row follows the selected tools and the source folder.
void refresh_disk_row() {
    update_disk_check(g_app->report, source_dir(), selected_fixes());
    for (int i = 0; i < static_cast<int>(g_app->report.checks.size()); ++i) {
        Check& disk = g_app->report.checks[static_cast<size_t>(i)];
        if (disk.key != L"disk") continue;
        ListView_SetItemText(g_app->list, i, 1, disk.found.data());
        std::wstring action = disk.action.empty() ? L"Ready" : disk.action;
        ListView_SetItemText(g_app->list, i, 2, action.data());
    }
}

void populate() {
    g_app->populating = true;
    ListView_DeleteAllItems(g_app->list);
    for (int i = 0; i < static_cast<int>(g_app->report.checks.size()); ++i) {
        const Check& check = g_app->report.checks[static_cast<size_t>(i)];
        LVITEMW item{};
        item.mask = LVIF_TEXT;
        item.iItem = i;
        item.pszText = const_cast<wchar_t*>(check.name.c_str());
        ListView_InsertItem(g_app->list, &item);
        ListView_SetItemText(g_app->list, i, 1, const_cast<wchar_t*>(check.found.c_str()));
        std::wstring action = check.action.empty() && check.state == State::Ready ? L"Ready" : check.action;
        ListView_SetItemText(g_app->list, i, 2, action.data());
        ListView_SetItemState(g_app->list, i, INDEXTOSTATEIMAGEMASK(check.fix != Fix::None ? 2 : 0), LVIS_STATEIMAGEMASK);
    }
    g_app->populating = false;
    update_license();
    update_buttons();
    set_text(g_app->status, idle_status());
}

// ---- work

void start_detection() {
    g_app->busy = App::Busy::Detecting;
    g_app->have_report = false;
    update_buttons();
    set_progress(-1);
    set_text(g_app->status, L"Checking this PC...");
    const std::wstring dir = source_dir();
    std::vector<std::wstring> pretend = g_app->options.pretend;
    g_app->worker = std::thread([dir, pretend] {
        CoInitializeEx(nullptr, COINIT_MULTITHREADED);
        auto report = std::make_unique<Report>(detect(dir));
        for (const std::wstring& key : pretend) {
            Check* check = report->find(key);
            const Pin* pin = find_pin(key);
            if (!check) continue;
            if (pin) {
                check->state = State::Missing;
                check->found = L"Not installed";
                check->fix = Fix::Install;
                check->download = pin->download_size;
                check->disk = pin->disk_size;
                check->action = key == L"vs" ? L"Install Build Tools 2026 (about " + format_bytes(pin->download_size) + L")"
                                             : L"Install " + std::wstring(pin->version) + L" (" + format_bytes(pin->download_size) + L")";
            } else {
                check->state = State::Problem;
                check->action = L"(shown as a problem for a screenshot)";
            }
        }
        if (!pretend.empty()) {
            std::vector<std::wstring> keys;
            for (const Check& check : report->checks)
                if (check.fix != Fix::None) keys.push_back(check.key);
            update_disk_check(*report, dir, keys);
        }
        PostMessageW(g_app->hwnd, kDetected, 0, reinterpret_cast<LPARAM>(report.release()));
        CoUninitialize();
    });
}

void start_install() {
    if (!g_app->options.pretend.empty()) return;  // a screenshot's pretend rows are not real
    Plan plan;
    plan.fixes = selected_fixes();
    plan.get_source = source_wanted();
    plan.source_dir = source_dir();
    if (plan.get_source) {
        const bool absolute = plan.source_dir.size() >= 3 && plan.source_dir[1] == L':' && (plan.source_dir[2] == L'\\' || plan.source_dir[2] == L'/');
        if (!absolute) {
            MessageBoxW(g_app->hwnd, L"Choose a full folder path for the source code, such as C:\\switchTTYD-recompilation.", L"Paper Mache Setup", MB_ICONWARNING);
            return;
        }
        if (directory_exists(plan.source_dir) && !directory_empty(plan.source_dir) && !is_checkout(plan.source_dir)) {
            MessageBoxW(g_app->hwnd, (L"\"" + plan.source_dir + L"\" already holds other files. Choose an empty or new folder for the source code.").c_str(),
                        L"Paper Mache Setup", MB_ICONWARNING);
            return;
        }
    }
    g_app->busy = App::Busy::Installing;
    g_app->cancel = false;
    g_app->outcome.clear();
    update_buttons();
    const Report report = g_app->report;
    HWND owner = g_app->hwnd;
    g_app->worker = std::thread([report, plan, owner] {
        CoInitializeEx(nullptr, COINIT_MULTITHREADED);
        Events events;
        events.log = [](const std::wstring& line) { post_text(kLog, 0, line); };
        events.progress = [](const std::wstring& text, double fraction) {
            post_text(kProgress, fraction < 0 ? static_cast<WPARAM>(-1) : static_cast<WPARAM>(fraction * 1000.0), text);
        };
        events.cancel = &g_app->cancel;
        events.owner = owner;
        auto outcome = std::make_unique<Outcome>(apply(report, plan, events));
        PostMessageW(g_app->hwnd, kFinished, 0, reinterpret_cast<LPARAM>(outcome.release()));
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
    info.bmiHeader = {sizeof(BITMAPINFOHEADER), width, -height, 1, 32, BI_RGB};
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

// ---- the window procedure

HWND child(const wchar_t* cls, const wchar_t* text, DWORD style, int id, DWORD ex = 0) {
    return CreateWindowExW(ex, cls, text, WS_CHILD | WS_VISIBLE | style, 0, 0, 10, 10, g_app->hwnd, reinterpret_cast<HMENU>(static_cast<INT_PTR>(id)),
                           GetModuleHandleW(nullptr), nullptr);
}

void create_controls() {
    g_app->title = child(L"STATIC", L"Paper Mache Setup", SS_LEFT | SS_NOPREFIX, 0);
    g_app->subtitle = child(L"STATIC",
                            L"Installs the tools that build Paper Mache, an unofficial recompilation of Paper Mario: The Thousand-Year Door, from your own copy of the "
                            L"game. It downloads no game files: you supply the game, its update and your keys.",
                            SS_LEFT | SS_NOPREFIX, 0);
    g_app->list = child(WC_LISTVIEWW, L"", WS_TABSTOP | WS_BORDER | LVS_REPORT | LVS_SINGLESEL | LVS_SHOWSELALWAYS | LVS_NOSORTHEADER, kList);
    ListView_SetExtendedListViewStyle(g_app->list, LVS_EX_CHECKBOXES | LVS_EX_FULLROWSELECT | LVS_EX_DOUBLEBUFFER | LVS_EX_LABELTIP);
    SetWindowTheme(g_app->list, L"Explorer", nullptr);
    const wchar_t* headings[] = {L"Needed", L"Found on this PC", L"What Setup does"};
    for (int i = 0; i < 3; ++i) {
        LVCOLUMNW column{};
        column.mask = LVCF_TEXT | LVCF_WIDTH;
        column.pszText = const_cast<wchar_t*>(headings[i]);
        column.cx = 100;
        ListView_InsertColumn(g_app->list, i, &column);
    }
    g_app->source_check = child(L"BUTTON", L"Get the source code into:", WS_TABSTOP | BS_AUTOCHECKBOX, kSourceCheck);
    g_app->source_edit = child(L"EDIT", L"", WS_TABSTOP | WS_BORDER | ES_AUTOHSCROLL, kSourceEdit);
    g_app->browse = child(L"BUTTON", L"Browse...", WS_TABSTOP | BS_PUSHBUTTON, kBrowse);
    g_app->license = child(WC_LINK, L"", WS_TABSTOP, kLicense);
    g_app->progress = child(PROGRESS_CLASSW, L"", 0, kProgressBar);
    SendMessageW(g_app->progress, PBM_SETRANGE32, 0, 1000);
    g_app->status = child(L"STATIC", L"", SS_LEFT | SS_NOPREFIX | SS_ENDELLIPSIS, kStatus);
    g_app->log = child(L"EDIT", L"", WS_TABSTOP | WS_BORDER | WS_VSCROLL | ES_MULTILINE | ES_READONLY | ES_AUTOVSCROLL, kLogBox);
    g_app->recheck = child(L"BUTTON", L"Check again", WS_TABSTOP | BS_PUSHBUTTON, kRecheck);
    g_app->open_folder = child(L"BUTTON", L"Open folder", WS_TABSTOP | BS_PUSHBUTTON, kOpenFolder);
    g_app->install = child(L"BUTTON", L"Install", WS_TABSTOP | BS_DEFPUSHBUTTON, kInstall);
    g_app->close = child(L"BUTTON", L"Close", WS_TABSTOP | BS_PUSHBUTTON, kClose);

    const std::wstring dir = default_source_dir();
    set_text(g_app->source_edit, dir);
    SendMessageW(g_app->source_check, BM_SETCHECK, is_checkout(dir) ? BST_UNCHECKED : BST_CHECKED, 0);
    append_log(L"Log file: " + log_path());
}

void request_close() {
    if (g_app->busy == App::Busy::Installing) {
        if (MessageBoxW(g_app->hwnd,
                        L"Stop Setup?\n\nA download or the source checkout stops now. An installer that has already started finishes first, in its own time.",
                        L"Paper Mache Setup", MB_ICONQUESTION | MB_YESNO | MB_DEFBUTTON2) != IDYES)
            return;
        g_app->cancel = true;
        g_app->close_when_idle = true;
        set_text(g_app->status, L"Stopping...");
        return;
    }
    if (g_app->busy == App::Busy::Detecting) {
        g_app->close_when_idle = true;
        return;
    }
    DestroyWindow(g_app->hwnd);
}

LRESULT on_notify(NMHDR* header) {
    if (header->idFrom == kLicense && (header->code == NM_CLICK || header->code == NM_RETURN)) {
        const auto* link = reinterpret_cast<NMLINK*>(header);
        ShellExecuteW(g_app->hwnd, L"open", link->item.szUrl, nullptr, nullptr, SW_SHOWNORMAL);
        return 0;
    }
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
            update_license();
            update_buttons();
        }
        if ((change->uNewState & LVIS_SELECTED) && !(change->uOldState & LVIS_SELECTED) && g_app->busy == App::Busy::None) {
            const Check& check = g_app->report.checks[static_cast<size_t>(change->iItem)];
            set_text(g_app->status, check.name + L": " + check.detail);
        }
        return 0;
    }
    if (header->code == NM_CUSTOMDRAW) {
        auto* draw = reinterpret_cast<NMLVCUSTOMDRAW*>(header);
        switch (draw->nmcd.dwDrawStage) {
        case CDDS_PREPAINT: return CDRF_NOTIFYITEMDRAW;
        case CDDS_ITEMPREPAINT: return CDRF_NOTIFYSUBITEMDRAW;
        case CDDS_ITEMPREPAINT | CDDS_SUBITEM: {
            const size_t row = draw->nmcd.dwItemSpec;
            draw->clrText = GetSysColor(COLOR_WINDOWTEXT);
            if (draw->iSubItem == 2 && row < g_app->report.checks.size()) {
                const Check& check = g_app->report.checks[row];
                if (check.state == State::Problem) draw->clrText = RGB(176, 0, 0);
                else if (check.state == State::Warning) draw->clrText = RGB(156, 88, 0);
                else if (check.state == State::Ready && check.fix == Fix::None) draw->clrText = RGB(0, 112, 40);
            }
            return CDRF_NEWFONT;
        }
        default: return CDRF_DODEFAULT;
        }
    }
    return 0;
}

LRESULT CALLBACK window_proc(HWND hwnd, UINT message, WPARAM wparam, LPARAM lparam) {
    switch (message) {
    case WM_CREATE: {
        g_app->hwnd = hwnd;
        g_app->dpi = GetDpiForWindow(hwnd);
        create_controls();
        make_fonts();
        // 800 x 640 at 100%, centred on the monitor's work area.
        RECT rect{0, 0, scale(800), scale(640)};
        AdjustWindowRectExForDpi(&rect, WS_OVERLAPPEDWINDOW, FALSE, 0, g_app->dpi);
        MONITORINFO monitor{sizeof monitor};
        GetMonitorInfoW(MonitorFromWindow(hwnd, MONITOR_DEFAULTTOPRIMARY), &monitor);
        const int w = rect.right - rect.left, h = rect.bottom - rect.top;
        SetWindowPos(hwnd, nullptr, (monitor.rcWork.left + monitor.rcWork.right - w) / 2, (monitor.rcWork.top + monitor.rcWork.bottom - h) / 2, w, h,
                     SWP_NOZORDER | SWP_NOACTIVATE);
        layout();
        start_detection();
        return 0;
    }
    case WM_SIZE: layout(); return 0;
    case WM_GETMINMAXINFO: {
        if (!g_app->hwnd) break;
        auto* info = reinterpret_cast<MINMAXINFO*>(lparam);
        info->ptMinTrackSize = {scale(660), scale(560)};
        return 0;
    }
    case WM_DPICHANGED: {
        g_app->dpi = HIWORD(wparam);
        make_fonts();
        const auto* suggested = reinterpret_cast<RECT*>(lparam);
        SetWindowPos(hwnd, nullptr, suggested->left, suggested->top, suggested->right - suggested->left, suggested->bottom - suggested->top, SWP_NOZORDER | SWP_NOACTIVATE);
        layout();
        return 0;
    }
    case WM_CTLCOLORSTATIC: {
        HDC dc = reinterpret_cast<HDC>(wparam);
        SetBkMode(dc, TRANSPARENT);
        SetTextColor(dc, GetSysColor(reinterpret_cast<HWND>(lparam) == g_app->subtitle ? COLOR_GRAYTEXT : COLOR_WINDOWTEXT));
        return reinterpret_cast<LRESULT>(GetSysColorBrush(COLOR_WINDOW));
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
        case kSourceCheck:
            update_buttons();
            if (g_app->busy == App::Busy::None) set_text(g_app->status, idle_status());
            return 0;
        case kSourceEdit:
            if (HIWORD(wparam) == EN_CHANGE && g_app->have_report && g_app->busy == App::Busy::None) {
                refresh_disk_row();
                update_buttons();
                set_text(g_app->status, idle_status());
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
        if (g_app->close_when_idle) DestroyWindow(hwnd);
        else if (!g_app->options.screenshot.empty()) SetTimer(hwnd, kScreenshot, 400, nullptr);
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
        if (!g_app->close_when_idle) set_text(g_app->status, *text);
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
            MessageBoxW(hwnd, L"An installer asked for Windows to restart. Restart before you run Install.cmd.", L"Paper Mache Setup", MB_ICONINFORMATION);
        // Check again, so the rows show what is there now; the summary stays in the status line.
        start_detection();
        g_app->outcome = outcome->summary;
        g_app->outcome_ok = outcome->ok;
        return 0;
    }
    case WM_TIMER:
        if (wparam == kScreenshot) {
            KillTimer(hwnd, kScreenshot);
            if (!save_png(hwnd, g_app->options.screenshot)) g_app->exit_code = 3;
            DestroyWindow(hwnd);
        }
        return 0;
    case WM_CLOSE: request_close(); return 0;
    case WM_DESTROY:
        join_worker();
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
    INITCOMMONCONTROLSEX controls{sizeof controls, ICC_LISTVIEW_CLASSES | ICC_PROGRESS_CLASS | ICC_LINK_CLASS | ICC_STANDARD_CLASSES};
    InitCommonControlsEx(&controls);
    CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED | COINIT_DISABLE_OLE1DDE);

    const HINSTANCE instance = GetModuleHandleW(nullptr);
    WNDCLASSEXW cls{sizeof cls};
    cls.lpfnWndProc = window_proc;
    cls.hInstance = instance;
    cls.hCursor = LoadCursorW(nullptr, IDC_ARROW);
    cls.hbrBackground = GetSysColorBrush(COLOR_WINDOW);
    cls.lpszClassName = L"PaperMacheSetup";
    cls.hIcon = static_cast<HICON>(LoadImageW(instance, MAKEINTRESOURCEW(1), IMAGE_ICON, 0, 0, LR_DEFAULTSIZE));
    cls.hIconSm = static_cast<HICON>(LoadImageW(instance, MAKEINTRESOURCEW(1), IMAGE_ICON, GetSystemMetrics(SM_CXSMICON), GetSystemMetrics(SM_CYSMICON), 0));
    RegisterClassExW(&cls);
    HWND hwnd = CreateWindowExW(WS_EX_CONTROLPARENT, cls.lpszClassName, L"Paper Mache Setup", WS_OVERLAPPEDWINDOW, CW_USEDEFAULT, CW_USEDEFAULT, 800, 640,
                                nullptr, nullptr, instance, nullptr);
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
    if (app.font) DeleteObject(app.font);
    if (app.title_font) DeleteObject(app.title_font);
    g_app = nullptr;
    CoUninitialize();
    return code;
}

}  // namespace setup
