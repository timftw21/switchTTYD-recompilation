// PaperMacheSetup.exe: installs the tools that build Paper Mache, and optionally gets its source code.
//
// It holds no game code and downloads no game files. It checks the PC (Windows, processor, graphics driver, disk space), finds what is already installed, and installs
// what is missing from each tool's official download: the Visual Studio 2026 C++ build tools (with the Windows SDK, CMake and Ninja), Clang/LLVM, the Vulkan SDK and
// Git. Every download is checked before it runs: against a pinned SHA-256 (src/setup/prerequisites.cpp), or for Microsoft's evergreen Visual Studio bootstrapper,
// against Microsoft's code signature. The installers run in one elevated helper (the same exe started with --worker, one UAC prompt), which checks each file again
// itself and runs only the pinned command lines; the job file tells it which steps to take, never what to run. Downloading, the window and the source checkout run
// without elevation.
//
// It is built without the project's x86-64-v3 flags and with the static C runtime, so it starts on a fresh Windows install and can say when a processor cannot run
// the game. It is not part of a normal build: cmake --build --preset windows-release --target ttyd-setup (README.md, "Setup").
#pragma once

#include <windows.h>

#include <atomic>
#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

namespace setup {

// ---- text, versions and the system (system.cpp)

std::string utf8(std::wstring_view text);
std::wstring wide(std::string_view text);
std::wstring lower(std::wstring_view text);
std::wstring trim(std::wstring_view text);
std::wstring quote(std::wstring_view argument);  // one command-line argument, quoted for CommandLineToArgvW rules
std::wstring windows_error(DWORD code);
std::wstring format_bytes(uint64_t bytes);

using Version = std::vector<unsigned>;
Version parse_version(std::wstring_view text);  // the first run of digits and dots, so "clang version 23.1.6 (...)" gives 23.1.6
int compare_versions(const Version& a, const Version& b);
std::wstring version_text(const Version& version);

bool file_exists(const std::wstring& path);
bool directory_exists(const std::wstring& path);
bool directory_empty(const std::wstring& path);
bool create_directories(const std::wstring& path);
bool remove_contents(const std::wstring& path);  // everything inside a folder, read-only files included; links inside it are removed, not followed
std::wstring parent_path(const std::wstring& path);
std::wstring join(const std::wstring& a, const std::wstring& b);
std::wstring program_files();
std::wstring program_files_x86();
std::wstring local_app_data();
std::wstring self_path();
uint64_t free_bytes(const std::wstring& path);  // of the drive holding the path or its nearest existing parent; 0 if unknown

// A REG_SZ or REG_EXPAND_SZ value as written (not expanded); wow64_32 reads the 32-bit view.
std::wstring registry_string(HKEY root, const wchar_t* key, const wchar_t* name, bool wow64_32 = false);

// The environment as a new process would get it: read from the registry, since installers change it after this process started.
std::wstring fresh_env(const wchar_t* name);
std::wstring fresh_path();
std::wstring find_on_path(const std::wstring& path_list, const wchar_t* exe);
bool path_list_contains(const std::wstring& path_list, const std::wstring& directory);
std::wstring path_list_append(const std::wstring& path_list, const std::wstring& directory);
// Adds a directory to the machine PATH (elevated only) or the user's if it is not there, keeping the value's type and every other entry as written.
bool add_to_path(const std::wstring& directory, bool machine, std::wstring& error);
bool set_env(const wchar_t* name, const std::wstring& value, bool machine, std::wstring& error);
void broadcast_environment_change();

bool is_elevated();

struct ProcessResult {
    bool started = false;
    DWORD exit_code = 0;
    std::string output;  // standard output and standard error together
    std::wstring error;  // why it did not start, or that it timed out
};
// Runs a command line with no window, collecting its output. on_output (optional) gets each chunk as it arrives. timeout_ms 0: no limit. A set cancel flag, or
// the time running out, ends the process and every process it started.
ProcessResult run(const std::wstring& command_line, DWORD timeout_ms, const std::function<void(std::string_view)>& on_output = {},
                  const std::wstring& directory = {}, const std::atomic<bool>* cancel = nullptr);

// ---- downloads and verification (system.cpp)

// Returns false to stop the download.
using Progress = std::function<bool(uint64_t done, uint64_t total)>;
bool download(const std::wstring& url, const std::wstring& file, const Progress& progress, std::wstring& error, std::string* sha256 = nullptr);
bool sha256_handle(HANDLE file, std::string& hex);
std::wstring path_of(HANDLE file);  // where an open file really is, with every link on the way resolved; empty if unknown
bool sha256_bytes(std::string_view bytes, std::string& hex);
// Authenticode: a valid signature whose signer's name is publisher and whose chain ends at a Microsoft root when microsoft_root.
bool signed_by(HANDLE file, const std::wstring& path, const wchar_t* publisher, bool microsoft_root, std::wstring& error);

// ---- prerequisites (prerequisites.cpp)

struct Pin {
    const wchar_t* key;          // vs, llvm, vulkan, git
    const wchar_t* name;         // shown to the player
    const wchar_t* version;      // what gets installed
    const wchar_t* url;
    const wchar_t* file;         // the download's file name
    const char* sha256;          // lowercase hex; nullptr: checked by signature instead
    const wchar_t* publisher;    // the signer, when sha256 is nullptr
    uint64_t download_size;      // for the window's estimate; the download's own length wins
    uint64_t disk_size;          // roughly what it takes once installed, for the disk check
    const wchar_t* license_name;
    const wchar_t* license_url;
};
const std::vector<Pin>& pins();
const Pin* find_pin(std::wstring_view key);

enum class State { Ready, Missing, Outdated, Incomplete, Problem, Warning };
const char* state_name(State state);

enum class Fix {
    None,
    Install,     // download and run the pinned installer
    LlvmPath,    // add an installed LLVM's bin folder to the machine PATH
    VulkanEnv,   // point VULKAN_SDK at an installed SDK
};

struct Check {
    std::wstring key;
    std::wstring name;
    State state = State::Ready;
    std::wstring found;   // what is there now
    std::wstring action;  // what Setup will do, or what the player should do
    std::wstring detail;  // a longer explanation
    Fix fix = Fix::None;
    uint64_t download = 0;  // bytes Setup downloads for the fix (Visual Studio downloads more itself)
    uint64_t disk = 0;      // bytes the fix takes on the system drive
};

struct Report {
    std::vector<Check> checks;
    const Check* find(std::wstring_view key) const;
    Check* find(std::wstring_view key);
    bool ready() const;  // every tool is ready and nothing stops the game from running
};

Report detect(const std::wstring& source_dir);
// The names of the tools among `keys` that the build cannot use as the report found them (not there, not found first, or not pointed at).
std::vector<std::wstring> unusable_tools(const Report& report, const std::vector<std::wstring>& keys);
void update_disk_check(Report& report, const std::wstring& source_dir, const std::vector<std::wstring>& selected);

// Where the source goes by default: the checkout this exe sits in, if any, else C:\switchTTYD-recompilation.
std::wstring default_source_dir();
bool is_checkout(const std::wstring& dir);
extern const wchar_t* const kRepositoryUrl;
extern const wchar_t* const kGameFolder;

struct Plan {
    std::vector<std::wstring> fixes;  // check keys whose fix to apply
    bool get_source = false;
    std::wstring source_dir;
};

struct Events {
    std::function<void(const std::wstring&)> log;                    // one line for the log
    std::function<void(const std::wstring&, double)> progress;       // the current step, and a fraction (negative: unknown)
    const std::atomic<bool>* cancel = nullptr;                        // stops downloads and the source checkout; installers always finish
    HWND owner = nullptr;                                             // the window the administrator prompt belongs to
};

struct Outcome {
    bool ok = false;
    bool restart_needed = false;
    std::wstring summary;  // one or two sentences for the player
};

Outcome apply(const Report& report, const Plan& plan, const Events& events);
Outcome download_only(const std::vector<std::wstring>& keys, const std::wstring& dir, const Events& events);
int worker_main(const std::wstring& job_file);  // the elevated helper
std::wstring setup_folder();                    // %LOCALAPPDATA%\PaperMacheSetup
std::wstring log_path();

// Parsers kept apart so --selftest can check them.
struct VsInstance {
    std::wstring path, name, version, display_version;
};
std::vector<VsInstance> parse_vswhere(std::string_view text);

// ---- the window (window.cpp)

struct WindowOptions {
    std::wstring screenshot;               // write the window to this .bmp once detection is shown, then close
    std::vector<std::wstring> pretend;     // check keys to show as missing (screenshots of that state)
};
int run_window(const WindowOptions& options);

}  // namespace setup
