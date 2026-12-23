// PaperMacheSetup.exe: the window by default, or a command for scripts and checks (setup.h).
//
//   PaperMacheSetup.exe                              the window
//   PaperMacheSetup.exe --check                      what is installed, as JSON; exit 0 when everything is ready, 1 when not
//   PaperMacheSetup.exe --install [--only k,...] [--source <folder>] [--yes]
//                                                    install what is missing (prints the plan and stops without --yes)
//   PaperMacheSetup.exe --download-only <folder> [--only k,...]
//                                                    download and check the pinned installers; install nothing
//   PaperMacheSetup.exe --selftest                   check the parsers and hashing; exit 0 or 1
//   PaperMacheSetup.exe --screenshot <file.png> [--pretend k,...]
//                                                    open the window, save it as a PNG once the checks show, and close
// Exit codes: 0 ok, 1 check failed, 2 usage, 3 internal error.
#include "setup/setup.h"

#include <objbase.h>

#include <algorithm>
#include <cstdio>
#include <cstring>

namespace {

using namespace setup;

void print(const std::string& text) {
    fwrite(text.data(), 1, text.size(), stdout);
    fflush(stdout);
}

void print_line(const std::wstring& text) { print(utf8(text) + "\n"); }

std::string json(std::wstring_view text) {
    std::string out = "\"";
    for (const char c : utf8(text)) {
        switch (c) {
        case '"': out += "\\\""; break;
        case '\\': out += "\\\\"; break;
        case '\n': out += "\\n"; break;
        case '\r': out += "\\r"; break;
        case '\t': out += "\\t"; break;
        default:
            if (static_cast<unsigned char>(c) < 0x20) {
                char escape[8];
                snprintf(escape, sizeof escape, "\\u%04x", c);
                out += escape;
            } else {
                out += c;
            }
        }
    }
    return out + "\"";
}

// Started from Explorer on Windows before 11 24H2, a console was made for this process alone: let it go (resources/setup.manifest asks for none on later Windows).
void release_own_console() {
    DWORD processes[2] = {};
    if (GetConsoleWindow() && GetConsoleProcessList(processes, 2) == 1) FreeConsole();
}

std::vector<std::wstring> split_keys(const std::wstring& list) {
    std::vector<std::wstring> keys;
    size_t start = 0;
    while (start <= list.size()) {
        size_t end = list.find(L',', start);
        if (end == std::wstring::npos) end = list.size();
        const std::wstring key = trim(std::wstring_view(list).substr(start, end - start));
        if (!key.empty()) keys.push_back(key);
        start = end + 1;
    }
    return keys;
}

int usage() {
    fputs("usage: PaperMacheSetup.exe [--check | --install [--only vs,llvm,vulkan,git] [--source <folder>] [--yes] |\n"
          "                              --download-only <folder> [--only ...] | --selftest | --screenshot <file.png> [--pretend ...]]\n",
          stderr);
    return 2;
}

std::string report_json(const Report& report) {
    std::string out = "{\"command\":\"check\",\"ready\":" + std::string(report.ready() ? "true" : "false") + ",\"checks\":[";
    for (size_t i = 0; i < report.checks.size(); ++i) {
        const Check& check = report.checks[i];
        out += std::string(i ? "," : "") + "\n  {\"key\":" + json(check.key) + ",\"name\":" + json(check.name) + ",\"state\":\"" + state_name(check.state) +
               "\",\"found\":" + json(check.found) + ",\"action\":" + json(check.action) + ",\"fix\":" + (check.fix != Fix::None ? "true" : "false") + "}";
    }
    return out + "\n]}\n";
}

int check_command() {
    const Report report = detect(default_source_dir());
    print(report_json(report));
    return report.ready() ? 0 : 1;
}

Events console_events() {
    Events events;
    events.log = [](const std::wstring& line) { print_line(line); };
    // Progress prints when its step changes or passes another tenth, not on every chunk. The step is the text before any "(" or ":", so a download's
    // byte counts and Git's phases (each from 0% again) do not count as new steps.
    events.progress = [last_label = std::wstring(), last_tenth = -1](const std::wstring& text, double fraction) mutable {
        const std::wstring label = trim(std::wstring_view(text).substr(0, text.find_first_of(L"(:")));
        const int tenth = fraction < 0 ? -1 : static_cast<int>(fraction * 10.0);
        if (label == last_label && tenth <= last_tenth) return;
        if (label != last_label) last_tenth = -1;
        last_label = label;
        if (tenth <= last_tenth) return;
        last_tenth = tenth;
        print_line(L"  " + label + L": " + std::to_wstring(tenth * 10) + L"%");
    };
    return events;
}

bool select_keys(const std::wstring& list, std::vector<std::wstring>& keys) {
    if (!keys.empty()) return false;
    keys = split_keys(list);
    if (keys.size() != 1 + static_cast<size_t>(std::count(list.begin(), list.end(), L','))) return false;
    for (const auto& key : keys)
        if (!find_pin(key) || std::count(keys.begin(), keys.end(), key) != 1) return false;
    return true;
}

int install_command(int argc, wchar_t** argv) {
    std::vector<std::wstring> only;
    std::wstring source;
    bool yes = false;
    for (int i = 2; i < argc; ++i) {
        const std::wstring_view arg = argv[i];
        if (arg == L"--yes") yes = true;
        else if (arg == L"--only" && i + 1 < argc) {
            if (!select_keys(argv[++i], only)) return usage();
        } else if (arg == L"--source" && i + 1 < argc) source = argv[++i];
        else return usage();
    }
    const Report report = detect(source.empty() ? default_source_dir() : source);
    Plan plan;
    for (const Check& check : report.checks)
        if (check.fix != Fix::None && (only.empty() || std::find(only.begin(), only.end(), check.key) != only.end())) plan.fixes.push_back(check.key);
    plan.get_source = !source.empty();
    plan.source_dir = source;

    print_line(L"Paper Mache Setup");
    for (const Check& check : report.checks) {
        const bool planned = std::find(plan.fixes.begin(), plan.fixes.end(), check.key) != plan.fixes.end();
        print_line(L"  " + check.name + L": " + check.found + (planned ? L" -> " + check.action : check.state == State::Ready ? L"" : L" (" + check.action + L")"));
    }
    if (plan.get_source) print_line(L"  Source code: " + std::wstring(is_checkout(source) ? L"update " : L"get into ") + source);
    if (plan.fixes.empty() && !plan.get_source) {
        print_line(L"Nothing to install.");
        return 0;
    }
    bool any_license = false;
    for (const std::wstring& key : plan.fixes) {
        const Check* check = report.find(key);
        if (!check || check->fix != Fix::Install) continue;
        const Pin* pin = find_pin(key);
        if (!any_license) print_line(L"Installing accepts these license terms:");
        any_license = true;
        print_line(L"  " + std::wstring(pin->license_name) + L": " + pin->license_url);
    }
    if (!yes) {
        print_line(L"Nothing was changed. Run again with --yes to install.");
        return 0;
    }
    CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED | COINIT_DISABLE_OLE1DDE);  // for ShellExecuteEx, the administrator prompt
    const Outcome outcome = apply(report, plan, console_events());
    CoUninitialize();
    return outcome.ok ? 0 : 1;
}

int download_only_command(int argc, wchar_t** argv) {
    if (argc < 3) return usage();
    const std::wstring dir = argv[2];
    std::vector<std::wstring> keys;
    for (int i = 3; i < argc; ++i) {
        if (std::wstring_view(argv[i]) != L"--only" || i + 1 == argc) return usage();
        if (!select_keys(argv[++i], keys)) return usage();
    }
    if (keys.empty())
        for (const Pin& pin : pins()) keys.push_back(pin.key);
    const Outcome outcome = download_only(keys, dir, console_events());
    print("{\"command\":\"download-only\",\"ok\":" + std::string(outcome.ok ? "true" : "false") + ",\"folder\":" + json(dir) + "}\n");
    return outcome.ok ? 0 : 1;
}

int selftest_command() {
    int passed = 0, failed = 0;
    std::string failures;
    auto expect = [&](bool ok, const char* what) {
        if (ok) {
            ++passed;
        } else {
            ++failed;
            failures += std::string(failures.empty() ? "" : ",") + "\"" + what + "\"";
        }
    };
    std::string hash;
    expect(sha256_bytes("abc", hash) && hash == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad", "sha256 abc");
    expect(sha256_bytes("", hash) && hash == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855", "sha256 empty");

    expect(parse_version(L"clang version 23.1.6 (https://github.com/llvm/llvm-project 5b10d2d7)") == Version{23, 1, 6}, "version clang");
    expect(parse_version(L"git version 2.56.1.windows.1") == Version{2, 56, 1}, "version git");
    expect(parse_version(L"cmake version 4.3.1-msvc1") == Version{4, 3, 1}, "version cmake");
    expect(parse_version(L"1.4.363.1") == Version{1, 4, 363, 1}, "version sdk");
    expect(parse_version(L"Windows").empty(), "version none");
    expect(parse_version(L"10.") == Version{10}, "version trailing dot");
    expect(compare_versions({23, 1, 6}, {23}) > 0 && compare_versions({1, 4}, {1, 4, 0, 0}) == 0 && compare_versions({1, 3, 296}, {1, 4}) < 0, "compare versions");

    expect(quote(L"plain") == L"plain", "quote plain");
    expect(quote(L"C:\\Program Files\\LLVM\\bin\\") == L"\"C:\\Program Files\\LLVM\\bin\\\\\"", "quote trailing backslash");
    expect(quote(L"a\"b") == L"\"a\\\"b\"", "quote quote");
    expect(quote(L"") == L"\"\"", "quote empty");

    const std::wstring path = L"C:\\Windows;\"C:\\Program Files\\LLVM\\bin\\\";%SystemRoot%\\System32;;";
    expect(path_list_contains(path, L"C:\\Program Files\\LLVM\\bin"), "path quoted entry");
    expect(path_list_contains(path, L"c:\\windows\\system32\\"), "path expanded entry");
    expect(!path_list_contains(path, L"C:\\Program Files\\LLVM"), "path parent is not the entry");
    expect(path_list_append(L"A;B", L"C") == L"A;B;C" && path_list_append(L"A;B;", L"C") == L"A;B;C" && path_list_append(L"", L"C") == L"C", "path append");
    expect(path_list_append(L"A;C:\\Tools\\", L"c:\\tools") == L"A;C:\\Tools\\", "path append present");

    const std::string vswhere =
        "instanceId: 190faa4b\r\ninstallationPath: C:\\Program Files\\Microsoft Visual Studio\\18\\Community\r\ninstallationVersion: 18.12.12412.261\r\n"
        "displayName: Visual Studio Community 2026\r\ncatalog_productDisplayVersion: 18.12.1\r\n\r\n"
        "instanceId: 0c2f\r\ninstallationPath: C:\\BuildTools\r\ninstallationVersion: 17.14.1\r\ndisplayName: Visual Studio Build Tools 2022\r\n";
    const std::vector<VsInstance> instances = parse_vswhere(vswhere);
    expect(instances.size() == 2 && instances[0].path == L"C:\\Program Files\\Microsoft Visual Studio\\18\\Community" && instances[0].display_version == L"18.12.1" &&
               instances[1].name == L"Visual Studio Build Tools 2022" && parse_version(instances[1].version) == Version{17, 14, 1},
           "vswhere text");

    {
        // A tool that was just installed counts only when the check after it finds it usable.
        Report report;
        report.checks = {Check{L"llvm", L"Clang", State::Problem}, Check{L"vulkan", L"Vulkan", State::Incomplete}, Check{L"git", L"Git"}, Check{L"cpu", L"Processor", State::Problem}};
        report.checks[1].fix = Fix::VulkanEnv;
        expect(unusable_tools(report, {L"git"}).empty() && unusable_tools(report, {L"llvm", L"vulkan", L"git", L"vs"}) == std::vector<std::wstring>{L"Clang", L"Vulkan", L"vs"}, "unusable tools");
    }
    {
        // A folder of this test's own, with a file, and a second folder with a read-only file and a junction to the first.
        wchar_t temp[MAX_PATH] = {};
        GetTempPathW(MAX_PATH, temp);
        const std::wstring root = join(temp, L"PaperMacheSetup-selftest-" + std::to_wstring(GetCurrentProcessId())), kept = join(root, L"kept"), cleared = join(root, L"cleared");
        const std::wstring link = join(cleared, L"link"), output = join(root, L"output.txt");
        const auto make_file = [](const std::wstring& path, DWORD attributes) {
            const HANDLE file = CreateFileW(path.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_NEW, attributes, nullptr);
            if (file != INVALID_HANDLE_VALUE) CloseHandle(file);
            return file != INVALID_HANDLE_VALUE;
        };
        const bool made = create_directories(kept) && create_directories(cleared) && make_file(join(kept, L"file.txt"), FILE_ATTRIBUTE_NORMAL) &&
                          make_file(join(cleared, L"file.txt"), FILE_ATTRIBUTE_READONLY) && run(L"cmd.exe /d /c mklink /J " + quote(link) + L" " + quote(kept), 10000).exit_code == 0;

        const auto open = [](const std::wstring& path) { return CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr); };
        const HANDLE linked = open(join(link, L"file.txt")), direct = open(join(kept, L"file.txt"));
        const std::wstring place = path_of(linked);
        expect(made && !place.empty() && place == path_of(direct) && place.find(L"\\cleared\\") == std::wstring::npos, "an open file's own place");
        CloseHandle(linked);
        CloseHandle(direct);
        expect(made && remove_contents(cleared) && directory_empty(cleared) && file_exists(join(kept, L"file.txt")), "clearing a folder");

        // Stopping a command stops what it started: here a ping of a minute, whose output file cannot be deleted while it runs.
        std::atomic<bool> cancel{false};
        const ProcessResult stopped = run(L"cmd.exe /d /s /c \"echo started& ping -n 60 127.0.0.1 > " + quote(output) + L"\"", 0, [&](std::string_view) {
            for (int i = 0; i < 100 && !file_exists(output); ++i) Sleep(50);
            cancel = true;
        }, {}, &cancel);
        bool gone = false;
        for (int i = 0; i < 20 && !gone; ++i) {
            gone = file_exists(output) && DeleteFileW(output.c_str());
            if (!gone) Sleep(100);
        }
        expect(stopped.started && !stopped.error.empty() && gone, "stopping a command and what it started");
        remove_contents(root);
        RemoveDirectoryW(root.c_str());
    }

    bool pins_ok = !pins().empty();
    for (const Pin& pin : pins()) {
        pins_ok = pins_ok && std::wstring_view(pin.url).starts_with(L"https://") && std::wstring_view(pin.license_url).starts_with(L"https://");
        if (pin.sha256) pins_ok = pins_ok && strlen(pin.sha256) == 64 && strspn(pin.sha256, "0123456789abcdef") == 64;
        else pins_ok = pins_ok && pin.publisher;
    }
    expect(pins_ok, "pins");
    expect(format_bytes(639592177) == L"610 MB" && format_bytes(3ull << 30) == L"3 GB" && format_bytes(2560ull << 20) == L"2.5 GB" && format_bytes(20ull << 30) == L"20 GB", "format bytes");

    print("{\"command\":\"selftest\",\"passed\":" + std::to_string(passed) + ",\"failed\":" + std::to_string(failed) + ",\"failures\":[" + failures + "]}\n");
    return failed ? 1 : 0;
}

}  // namespace

int wmain(int argc, wchar_t** argv) {
    if (GetConsoleWindow()) SetConsoleOutputCP(CP_UTF8);
    if (argc < 2) {
        release_own_console();
        return setup::run_window({});
    }
    const std::wstring_view command = argv[1];
    if (command == L"--worker" && argc == 3) {
        release_own_console();
        return setup::worker_main(argv[2]);
    }
    if (command == L"--check" && argc == 2) return check_command();
    if (command == L"--install") return install_command(argc, argv);
    if (command == L"--download-only") return download_only_command(argc, argv);
    if (command == L"--selftest" && argc == 2) return selftest_command();
    if (command == L"--screenshot" && argc >= 3) {
        setup::WindowOptions options;
        options.screenshot = argv[2];
        for (int i = 3; i < argc; ++i) {
            if (std::wstring_view(argv[i]) == L"--pretend" && i + 1 < argc) options.pretend = split_keys(argv[++i]);
            else return usage();
        }
        return setup::run_window(options);
    }
    return usage();
}
