// Text, processes, the registry environment, downloads, hashes and signatures for PaperMacheSetup.exe (setup.h).
#include "setup/setup.h"

#include <bcrypt.h>
#include <shlobj.h>
#include <wincrypt.h>
#include <winhttp.h>
#include <wintrust.h>
#include <softpub.h>

#include <algorithm>
#include <cwctype>
#include <filesystem>
#include <memory>

namespace setup {

// ---- text

std::string utf8(std::wstring_view text) {
    if (text.empty()) return {};
    const int size = WideCharToMultiByte(CP_UTF8, 0, text.data(), static_cast<int>(text.size()), nullptr, 0, nullptr, nullptr);
    std::string out(static_cast<size_t>(size), '\0');
    WideCharToMultiByte(CP_UTF8, 0, text.data(), static_cast<int>(text.size()), out.data(), size, nullptr, nullptr);
    return out;
}

std::wstring wide(std::string_view text) {
    if (text.empty()) return {};
    const int size = MultiByteToWideChar(CP_UTF8, 0, text.data(), static_cast<int>(text.size()), nullptr, 0);
    std::wstring out(static_cast<size_t>(size), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, text.data(), static_cast<int>(text.size()), out.data(), size);
    return out;
}

std::wstring lower(std::wstring_view text) {
    std::wstring out(text);
    for (wchar_t& c : out) c = static_cast<wchar_t>(std::towlower(c));
    return out;
}

std::wstring trim(std::wstring_view text) {
    size_t begin = 0, end = text.size();
    while (begin < end && std::iswspace(text[begin])) ++begin;
    while (end > begin && std::iswspace(text[end - 1])) --end;
    return std::wstring(text.substr(begin, end - begin));
}

std::wstring quote(std::wstring_view argument) {
    if (!argument.empty() && argument.find_first_of(L" \t\"") == std::wstring_view::npos) return std::wstring(argument);
    std::wstring out = L"\"";
    size_t backslashes = 0;
    for (const wchar_t c : argument) {
        if (c == L'\\') {
            ++backslashes;
            continue;
        }
        out.append(c == L'"' ? backslashes * 2 + 1 : backslashes, L'\\');
        backslashes = 0;
        out.push_back(c);
    }
    out.append(backslashes * 2, L'\\');
    out.push_back(L'"');
    return out;
}

std::wstring windows_error(DWORD code) {
    wchar_t* buffer = nullptr;
    const DWORD length = FormatMessageW(FORMAT_MESSAGE_ALLOCATE_BUFFER | FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS, nullptr, code, 0,
                                        reinterpret_cast<wchar_t*>(&buffer), 0, nullptr);
    std::wstring text = length ? trim(std::wstring_view(buffer, length)) : L"";
    if (buffer) LocalFree(buffer);
    if (text.empty()) text = L"error " + std::to_wstring(code);
    while (!text.empty() && text.back() == L'.') text.pop_back();
    return text;
}

std::wstring format_bytes(uint64_t bytes) {
    const double mb = static_cast<double>(bytes) / (1024.0 * 1024.0);
    wchar_t text[32];
    if (mb >= 1024.0) {
        const double gb = mb / 1024.0;
        swprintf(text, 32, gb >= 10.0 || gb - static_cast<int>(gb) < 0.05 ? L"%.0f GB" : L"%.1f GB", gb);
    } else {
        swprintf(text, 32, L"%.0f MB", std::max(mb, 1.0));
    }
    return text;
}

Version parse_version(std::wstring_view text) {
    Version version;
    size_t i = 0;
    while (i < text.size() && !std::iswdigit(text[i])) ++i;
    while (i < text.size() && std::iswdigit(text[i])) {
        unsigned part = 0;
        while (i < text.size() && std::iswdigit(text[i])) part = part * 10 + static_cast<unsigned>(text[i++] - L'0');
        version.push_back(part);
        if (i + 1 < text.size() && text[i] == L'.' && std::iswdigit(text[i + 1])) ++i;
        else break;
    }
    return version;
}

int compare_versions(const Version& a, const Version& b) {
    for (size_t i = 0; i < std::max(a.size(), b.size()); ++i) {
        const unsigned x = i < a.size() ? a[i] : 0, y = i < b.size() ? b[i] : 0;
        if (x != y) return x < y ? -1 : 1;
    }
    return 0;
}

std::wstring version_text(const Version& version) {
    std::wstring out;
    for (size_t i = 0; i < version.size(); ++i) out += (i ? L"." : L"") + std::to_wstring(version[i]);
    return out;
}

// ---- files and folders

bool file_exists(const std::wstring& path) {
    const DWORD attributes = GetFileAttributesW(path.c_str());
    return attributes != INVALID_FILE_ATTRIBUTES && !(attributes & FILE_ATTRIBUTE_DIRECTORY);
}

bool directory_exists(const std::wstring& path) {
    const DWORD attributes = GetFileAttributesW(path.c_str());
    return attributes != INVALID_FILE_ATTRIBUTES && (attributes & FILE_ATTRIBUTE_DIRECTORY);
}

bool directory_empty(const std::wstring& path) {
    WIN32_FIND_DATAW data;
    const HANDLE find = FindFirstFileW(join(path, L"*").c_str(), &data);
    if (find == INVALID_HANDLE_VALUE) return true;
    bool empty = true;
    do {
        const std::wstring_view name = data.cFileName;
        if (name != L"." && name != L"..") empty = false;
    } while (empty && FindNextFileW(find, &data));
    FindClose(find);
    return empty;
}

bool create_directories(const std::wstring& path) {
    // An existing folder needs nothing; SHCreateDirectoryEx refuses a drive's root (C:\) with "access denied".
    if (directory_exists(path)) return true;
    const int result = SHCreateDirectoryExW(nullptr, path.c_str(), nullptr);
    return result == ERROR_SUCCESS || result == ERROR_ALREADY_EXISTS || result == ERROR_FILE_EXISTS;
}

bool remove_contents(const std::wstring& path) {
    // A process that was just ended can hold a file for a moment longer.
    for (int attempt = 0; attempt < 30; ++attempt) {
        if (attempt) Sleep(100);
        std::error_code error;
        std::vector<std::filesystem::path> inside;
        for (std::filesystem::directory_iterator it(path, error), end; !error && it != end; it.increment(error)) inside.push_back(it->path());
        for (const std::filesystem::path& entry : inside) std::filesystem::remove_all(entry, error);
        if (directory_empty(path)) return true;
    }
    return false;
}

std::wstring parent_path(const std::wstring& path) {
    std::wstring trimmed = path;
    while (trimmed.size() > 3 && (trimmed.back() == L'\\' || trimmed.back() == L'/')) trimmed.pop_back();
    const size_t slash = trimmed.find_last_of(L"\\/");
    if (slash == std::wstring::npos) return {};
    if (slash == 2 && trimmed.size() > 1 && trimmed[1] == L':') return trimmed.substr(0, 3);
    return trimmed.substr(0, slash);
}

std::wstring join(const std::wstring& a, const std::wstring& b) {
    if (a.empty()) return b;
    if (a.back() == L'\\' || a.back() == L'/') return a + b;
    return a + L"\\" + b;
}

static std::wstring known_folder(REFKNOWNFOLDERID id) {
    wchar_t* path = nullptr;
    std::wstring out;
    if (SUCCEEDED(SHGetKnownFolderPath(id, 0, nullptr, &path))) out = path;
    CoTaskMemFree(path);
    return out;
}

std::wstring program_files() {
    std::wstring path = known_folder(FOLDERID_ProgramFiles);
    return path.empty() ? L"C:\\Program Files" : path;
}

std::wstring program_files_x86() {
    std::wstring path = known_folder(FOLDERID_ProgramFilesX86);
    return path.empty() ? L"C:\\Program Files (x86)" : path;
}

std::wstring local_app_data() { return known_folder(FOLDERID_LocalAppData); }

std::wstring self_path() {
    std::wstring path(MAX_PATH, L'\0');
    for (;;) {
        const DWORD length = GetModuleFileNameW(nullptr, path.data(), static_cast<DWORD>(path.size()));
        if (length < path.size()) {
            path.resize(length);
            return path;
        }
        path.resize(path.size() * 2);
    }
}

uint64_t free_bytes(const std::wstring& path) {
    std::wstring existing = path;
    while (!existing.empty() && !directory_exists(existing)) existing = parent_path(existing);
    ULARGE_INTEGER available{};
    if (existing.empty() || !GetDiskFreeSpaceExW(existing.c_str(), &available, nullptr, nullptr)) return 0;
    return available.QuadPart;
}

// ---- the environment, from the registry

static const wchar_t* const kMachineEnvironment = L"SYSTEM\\CurrentControlSet\\Control\\Session Manager\\Environment";

static LSTATUS read_registry_string(HKEY root, const wchar_t* key, const wchar_t* name, std::wstring& value, DWORD* type, REGSAM view = 0) {
    DWORD size = 0, found_type = 0;
    const DWORD flags = RRF_RT_REG_SZ | RRF_RT_REG_EXPAND_SZ | RRF_NOEXPAND | (view == KEY_WOW64_32KEY ? RRF_SUBKEY_WOW6432KEY : 0);
    LSTATUS status = RegGetValueW(root, key, name, flags, &found_type, nullptr, &size);
    if (status != ERROR_SUCCESS) return status;
    std::wstring buffer(size / sizeof(wchar_t) + 1, L'\0');
    size = static_cast<DWORD>(buffer.size() * sizeof(wchar_t));
    status = RegGetValueW(root, key, name, flags, &found_type, buffer.data(), &size);
    if (status != ERROR_SUCCESS) return status;
    buffer.resize(wcsnlen(buffer.c_str(), buffer.size()));
    value = buffer;
    if (type) *type = found_type;
    return ERROR_SUCCESS;
}

std::wstring registry_string(HKEY root, const wchar_t* key, const wchar_t* name, bool wow64_32) {
    std::wstring value;
    read_registry_string(root, key, name, value, nullptr, wow64_32 ? KEY_WOW64_32KEY : 0);
    return value;
}

static std::wstring expand(const std::wstring& text) {
    const DWORD size = ExpandEnvironmentStringsW(text.c_str(), nullptr, 0);
    if (!size) return text;
    std::wstring out(size, L'\0');
    ExpandEnvironmentStringsW(text.c_str(), out.data(), size);
    out.resize(wcsnlen(out.c_str(), out.size()));
    return out;
}

std::wstring fresh_env(const wchar_t* name) {
    std::wstring value;
    if (read_registry_string(HKEY_CURRENT_USER, L"Environment", name, value, nullptr) == ERROR_SUCCESS && !value.empty()) return expand(value);
    if (read_registry_string(HKEY_LOCAL_MACHINE, kMachineEnvironment, name, value, nullptr) == ERROR_SUCCESS && !value.empty()) return expand(value);
    return {};
}

std::wstring fresh_path() {
    std::wstring machine, user;
    read_registry_string(HKEY_LOCAL_MACHINE, kMachineEnvironment, L"Path", machine, nullptr);
    read_registry_string(HKEY_CURRENT_USER, L"Environment", L"Path", user, nullptr);
    std::wstring path = expand(machine);
    if (!user.empty()) path += L";" + expand(user);
    return path;
}

static std::vector<std::wstring> split_path_list(const std::wstring& list) {
    std::vector<std::wstring> entries;
    size_t start = 0;
    while (start <= list.size()) {
        size_t end = list.find(L';', start);
        if (end == std::wstring::npos) end = list.size();
        std::wstring entry = trim(std::wstring_view(list).substr(start, end - start));
        std::erase(entry, L'"');
        if (!entry.empty()) entries.push_back(entry);
        start = end + 1;
    }
    return entries;
}

static std::wstring normal_directory(const std::wstring& directory) {
    std::wstring out = expand(trim(directory));
    std::erase(out, L'"');
    for (wchar_t& c : out)
        if (c == L'/') c = L'\\';
    while (out.size() > 3 && out.back() == L'\\') out.pop_back();
    return out;
}

std::wstring find_on_path(const std::wstring& path_list, const wchar_t* exe) {
    for (const std::wstring& entry : split_path_list(path_list)) {
        const std::wstring candidate = join(normal_directory(entry), exe);
        if (file_exists(candidate)) return candidate;
    }
    return {};
}

bool path_list_contains(const std::wstring& path_list, const std::wstring& directory) {
    const std::wstring wanted = normal_directory(directory);
    for (const std::wstring& entry : split_path_list(path_list)) {
        const std::wstring have = normal_directory(entry);
        if (CompareStringOrdinal(have.c_str(), -1, wanted.c_str(), -1, TRUE) == CSTR_EQUAL) return true;
    }
    return false;
}

std::wstring path_list_append(const std::wstring& path_list, const std::wstring& directory) {
    if (path_list_contains(path_list, directory)) return path_list;
    if (trim(path_list).empty()) return directory;
    return path_list + (path_list.back() == L';' ? L"" : L";") + directory;
}

bool add_to_path(const std::wstring& directory, bool machine, std::wstring& error) {
    const HKEY root = machine ? HKEY_LOCAL_MACHINE : HKEY_CURRENT_USER;
    const wchar_t* key = machine ? kMachineEnvironment : L"Environment";
    std::wstring value;
    DWORD type = REG_EXPAND_SZ;
    const LSTATUS read = read_registry_string(root, key, L"Path", value, &type);
    if (read != ERROR_SUCCESS && read != ERROR_FILE_NOT_FOUND) {
        error = std::wstring(L"could not read ") + (machine ? L"the system PATH: " : L"your PATH: ") + windows_error(static_cast<DWORD>(read));
        return false;
    }
    if (path_list_contains(value, directory)) return true;
    const std::wstring updated = path_list_append(value, directory);
    if (updated.size() > 32000) {
        error = std::wstring(machine ? L"the system PATH" : L"your PATH") + L" is too long to add " + directory;
        return false;
    }
    const LSTATUS status = RegSetKeyValueW(root, key, L"Path", type, updated.c_str(), static_cast<DWORD>((updated.size() + 1) * sizeof(wchar_t)));
    if (status != ERROR_SUCCESS) {
        error = std::wstring(L"could not change ") + (machine ? L"the system PATH: " : L"your PATH: ") + windows_error(static_cast<DWORD>(status));
        return false;
    }
    return true;
}

bool set_env(const wchar_t* name, const std::wstring& value, bool machine, std::wstring& error) {
    const LSTATUS status = RegSetKeyValueW(machine ? HKEY_LOCAL_MACHINE : HKEY_CURRENT_USER, machine ? kMachineEnvironment : L"Environment", name, REG_SZ,
                                           value.c_str(), static_cast<DWORD>((value.size() + 1) * sizeof(wchar_t)));
    if (status != ERROR_SUCCESS) {
        error = std::wstring(L"could not set ") + name + L": " + windows_error(static_cast<DWORD>(status));
        return false;
    }
    return true;
}

void broadcast_environment_change() {
    DWORD_PTR result = 0;
    SendMessageTimeoutW(HWND_BROADCAST, WM_SETTINGCHANGE, 0, reinterpret_cast<LPARAM>(L"Environment"), SMTO_ABORTIFHUNG, 5000, &result);
}

bool is_elevated() {
    HANDLE token = nullptr;
    if (!OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &token)) return false;
    TOKEN_ELEVATION elevation{};
    DWORD size = 0;
    const bool elevated = GetTokenInformation(token, TokenElevation, &elevation, sizeof elevation, &size) && elevation.TokenIsElevated;
    CloseHandle(token);
    return elevated;
}

// ---- processes

ProcessResult run(const std::wstring& command_line, DWORD timeout_ms, const std::function<void(std::string_view)>& on_output, const std::wstring& directory,
                  const std::atomic<bool>* cancel) {
    ProcessResult result;
    SECURITY_ATTRIBUTES inherit{sizeof inherit, nullptr, TRUE};
    HANDLE read = nullptr, write = nullptr;
    if (!CreatePipe(&read, &write, &inherit, 0)) {
        result.error = windows_error(GetLastError());
        return result;
    }
    SetHandleInformation(read, HANDLE_FLAG_INHERIT, 0);
    HANDLE input = CreateFileW(L"NUL", GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, &inherit, OPEN_EXISTING, 0, nullptr);

    // A command that can be stopped starts in a job, so that stopping it ends its children too: the git.exe on PATH is a launcher, and the git it starts would go
    // on alone. An installer has no limit and no cancel flag, and what it leaves running is its own business: it gets no job.
    HANDLE job = cancel || timeout_ms ? CreateJobObjectW(nullptr, nullptr) : nullptr;

    // Only these two handles are inherited, whatever else this process has open.
    HANDLE inherited[2] = {write, input};
    SIZE_T attribute_size = 0;
    InitializeProcThreadAttributeList(nullptr, 2, 0, &attribute_size);
    std::vector<char> attribute_buffer(attribute_size);
    auto attributes = reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(attribute_buffer.data());
    InitializeProcThreadAttributeList(attributes, 2, 0, &attribute_size);
    UpdateProcThreadAttribute(attributes, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST, inherited, input == INVALID_HANDLE_VALUE ? sizeof(HANDLE) : sizeof inherited,
                              nullptr, nullptr);
    if (job) UpdateProcThreadAttribute(attributes, 0, PROC_THREAD_ATTRIBUTE_JOB_LIST, &job, sizeof job, nullptr, nullptr);
    const auto stop = [&](HANDLE child, DWORD code) {
        if (!job || !TerminateJobObject(job, code)) TerminateProcess(child, code);
        WaitForSingleObject(child, 5000);
    };

    STARTUPINFOEXW startup{};
    startup.StartupInfo.cb = sizeof startup;
    startup.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
    startup.StartupInfo.hStdInput = input == INVALID_HANDLE_VALUE ? nullptr : input;
    startup.StartupInfo.hStdOutput = write;
    startup.StartupInfo.hStdError = write;
    startup.lpAttributeList = attributes;
    PROCESS_INFORMATION process{};
    std::wstring line = command_line;
    const BOOL created = CreateProcessW(nullptr, line.data(), nullptr, nullptr, TRUE, CREATE_NO_WINDOW | EXTENDED_STARTUPINFO_PRESENT, nullptr,
                                        directory.empty() ? nullptr : directory.c_str(), &startup.StartupInfo, &process);
    const DWORD create_error = GetLastError();
    DeleteProcThreadAttributeList(attributes);
    CloseHandle(write);
    if (input != INVALID_HANDLE_VALUE) CloseHandle(input);
    if (!created) {
        CloseHandle(read);
        if (job) CloseHandle(job);
        result.error = windows_error(create_error);
        return result;
    }
    result.started = true;
    CloseHandle(process.hThread);

    char buffer[16384];
    auto drain = [&] {
        DWORD available = 0;
        while (PeekNamedPipe(read, nullptr, 0, nullptr, &available, nullptr) && available) {
            DWORD got = 0;
            if (!ReadFile(read, buffer, std::min<DWORD>(available, sizeof buffer), &got, nullptr) || !got) break;
            result.output.append(buffer, got);
            if (on_output) on_output(std::string_view(buffer, got));
        }
    };
    const ULONGLONG start = GetTickCount64();
    for (;;) {
        drain();
        if (WaitForSingleObject(process.hProcess, 50) == WAIT_OBJECT_0) break;
        if (cancel && cancel->load()) {
            stop(process.hProcess, ERROR_CANCELLED);
            result.error = L"stopped";
            break;
        }
        if (timeout_ms && GetTickCount64() - start > timeout_ms) {
            stop(process.hProcess, ERROR_TIMEOUT);
            result.error = L"timed out";
            break;
        }
    }
    // A child that outlives the process (an installer's service) may still hold the pipe open: take what is there and stop.
    drain();
    GetExitCodeProcess(process.hProcess, &result.exit_code);
    CloseHandle(process.hProcess);
    CloseHandle(read);
    if (job) CloseHandle(job);  // (this ends nothing: what a finished command left running, such as git's own housekeeping, goes on)
    return result;
}

// ---- hashes

namespace {

struct Sha256 {
    BCRYPT_HASH_HANDLE hash = nullptr;
    Sha256() { BCryptCreateHash(BCRYPT_SHA256_ALG_HANDLE, &hash, nullptr, 0, nullptr, 0, 0); }
    ~Sha256() {
        if (hash) BCryptDestroyHash(hash);
    }
    Sha256(const Sha256&) = delete;
    Sha256& operator=(const Sha256&) = delete;
    bool update(const void* data, size_t size) {
        return hash && BCRYPT_SUCCESS(BCryptHashData(hash, static_cast<PUCHAR>(const_cast<void*>(data)), static_cast<ULONG>(size), 0));
    }
    bool finish(std::string& hex) {
        unsigned char digest[32];
        if (!hash || !BCRYPT_SUCCESS(BCryptFinishHash(hash, digest, sizeof digest, 0))) return false;
        static const char digits[] = "0123456789abcdef";
        hex.clear();
        for (const unsigned char byte : digest) {
            hex.push_back(digits[byte >> 4]);
            hex.push_back(digits[byte & 15]);
        }
        return true;
    }
};

}  // namespace

bool sha256_bytes(std::string_view bytes, std::string& hex) {
    Sha256 sha;
    return sha.update(bytes.data(), bytes.size()) && sha.finish(hex);
}

bool sha256_handle(HANDLE file, std::string& hex) {
    LARGE_INTEGER zero{};
    if (!SetFilePointerEx(file, zero, nullptr, FILE_BEGIN)) return false;
    Sha256 sha;
    std::vector<char> buffer(1 << 20);
    for (;;) {
        DWORD got = 0;
        if (!ReadFile(file, buffer.data(), static_cast<DWORD>(buffer.size()), &got, nullptr)) return false;
        if (!got) break;
        if (!sha.update(buffer.data(), got)) return false;
    }
    return sha.finish(hex);
}

std::wstring path_of(HANDLE file) {
    std::wstring path(32768, L'\0');
    const DWORD length = GetFinalPathNameByHandleW(file, path.data(), static_cast<DWORD>(path.size()), FILE_NAME_NORMALIZED | VOLUME_NAME_DOS);
    if (!length || length >= path.size()) return {};
    path.resize(length);
    if (path.rfind(L"\\\\?\\UNC\\", 0) == 0) return L"\\\\" + path.substr(8);
    if (path.rfind(L"\\\\?\\", 0) == 0) path.erase(0, 4);
    return path;
}

// ---- downloads

namespace {

struct Internet {
    HINTERNET handle = nullptr;
    explicit Internet(HINTERNET h) : handle(h) {}
    ~Internet() {
        if (handle) WinHttpCloseHandle(handle);
    }
    Internet(const Internet&) = delete;
    Internet& operator=(const Internet&) = delete;
};

std::wstring http_error(const wchar_t* what, DWORD code = GetLastError()) {
    std::wstring text = std::wstring(what) + L": ";
    HMODULE winhttp = GetModuleHandleW(L"winhttp.dll");
    wchar_t* buffer = nullptr;
    if (winhttp && FormatMessageW(FORMAT_MESSAGE_ALLOCATE_BUFFER | FORMAT_MESSAGE_FROM_HMODULE | FORMAT_MESSAGE_IGNORE_INSERTS, winhttp, code, 0,
                                  reinterpret_cast<wchar_t*>(&buffer), 0, nullptr)) {
        std::wstring message = trim(buffer);
        LocalFree(buffer);
        while (!message.empty() && message.back() == L'.') message.pop_back();
        return text + message;
    }
    return text + windows_error(code);
}

}  // namespace

bool download(const std::wstring& url, const std::wstring& file, const Progress& progress, std::wstring& error, std::string* sha256) {
    URL_COMPONENTSW parts{sizeof parts};
    wchar_t host[256] = {}, path[2048] = {};
    parts.lpszHostName = host;
    parts.dwHostNameLength = 256;
    parts.lpszUrlPath = path;
    parts.dwUrlPathLength = 2048;
    wchar_t extra[1024] = {};
    parts.lpszExtraInfo = extra;
    parts.dwExtraInfoLength = 1024;
    if (!WinHttpCrackUrl(url.c_str(), 0, 0, &parts) || parts.nScheme != INTERNET_SCHEME_HTTPS) {
        error = L"not an https address: " + url;
        return false;
    }
    Internet session(WinHttpOpen(L"PaperMacheSetup/1.0", WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY, WINHTTP_NO_PROXY_NAME, WINHTTP_NO_PROXY_BYPASS, 0));
    if (!session.handle) session.handle = WinHttpOpen(L"PaperMacheSetup/1.0", WINHTTP_ACCESS_TYPE_DEFAULT_PROXY, WINHTTP_NO_PROXY_NAME, WINHTTP_NO_PROXY_BYPASS, 0);
    if (!session.handle) {
        error = http_error(L"could not start a download");
        return false;
    }
    WinHttpSetTimeouts(session.handle, 30000, 30000, 30000, 60000);
    Internet connection(WinHttpConnect(session.handle, host, parts.nPort, 0));
    if (!connection.handle) {
        error = http_error(L"could not reach the server");
        return false;
    }
    const std::wstring object = std::wstring(path) + extra;
    Internet request(WinHttpOpenRequest(connection.handle, L"GET", object.c_str(), nullptr, WINHTTP_NO_REFERER, WINHTTP_DEFAULT_ACCEPT_TYPES, WINHTTP_FLAG_SECURE));
    if (!request.handle) {
        error = http_error(L"could not open the download");
        return false;
    }
    if (!WinHttpSendRequest(request.handle, WINHTTP_NO_ADDITIONAL_HEADERS, 0, WINHTTP_NO_REQUEST_DATA, 0, 0, 0) || !WinHttpReceiveResponse(request.handle, nullptr)) {
        error = http_error(L"the download did not start");
        return false;
    }
    DWORD status = 0, size = sizeof status;
    WinHttpQueryHeaders(request.handle, WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER, WINHTTP_HEADER_NAME_BY_INDEX, &status, &size, WINHTTP_NO_HEADER_INDEX);
    if (status != 200) {
        error = L"the server answered HTTP " + std::to_wstring(status) + L" for " + url;
        return false;
    }
    uint64_t total = 0;
    size = sizeof total;
    if (!WinHttpQueryHeaders(request.handle, WINHTTP_QUERY_CONTENT_LENGTH | WINHTTP_QUERY_FLAG_NUMBER64, WINHTTP_HEADER_NAME_BY_INDEX, &total, &size,
                             WINHTTP_NO_HEADER_INDEX))
        total = 0;

    const HANDLE out = CreateFileW(file.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (out == INVALID_HANDLE_VALUE) {
        error = L"could not write " + file + L": " + windows_error(GetLastError());
        return false;
    }
    Sha256 sha;
    std::vector<char> buffer(256 * 1024);
    uint64_t done = 0;
    bool ok = true;
    if (progress && !progress(0, total)) ok = false, error = L"stopped";
    while (ok) {
        DWORD got = 0;
        if (!WinHttpReadData(request.handle, buffer.data(), static_cast<DWORD>(buffer.size()), &got)) {
            error = http_error(L"the download was interrupted");
            ok = false;
            break;
        }
        if (!got) break;
        DWORD written = 0;
        if (!WriteFile(out, buffer.data(), got, &written, nullptr) || written != got) {
            error = L"could not write " + file + L": " + windows_error(GetLastError());
            ok = false;
            break;
        }
        sha.update(buffer.data(), got);
        done += got;
        if (progress && !progress(done, total)) {
            error = L"stopped";
            ok = false;
        }
    }
    CloseHandle(out);
    if (ok && total && done != total) {
        error = L"the download ended early (" + std::to_wstring(done) + L" of " + std::to_wstring(total) + L" bytes)";
        ok = false;
    }
    if (ok && sha256 && !sha.finish(*sha256)) {
        error = L"could not hash the download";
        ok = false;
    }
    if (!ok) DeleteFileW(file.c_str());
    return ok;
}

// ---- signatures

static std::wstring certificate_name(PCCERT_CONTEXT certificate) {
    wchar_t name[512] = {};
    CertGetNameStringW(certificate, CERT_NAME_SIMPLE_DISPLAY_TYPE, 0, nullptr, name, 512);
    return name;
}

bool signed_by(HANDLE file, const std::wstring& path, const wchar_t* publisher, bool microsoft_root, std::wstring& error) {
    WINTRUST_FILE_INFO file_info{sizeof file_info};
    file_info.pcwszFilePath = path.c_str();
    file_info.hFile = file;
    WINTRUST_DATA data{sizeof data};
    data.dwUIChoice = WTD_UI_NONE;
    data.fdwRevocationChecks = WTD_REVOKE_NONE;
    data.dwUnionChoice = WTD_CHOICE_FILE;
    data.pFile = &file_info;
    data.dwStateAction = WTD_STATEACTION_VERIFY;
    GUID action = WINTRUST_ACTION_GENERIC_VERIFY_V2;
    const LONG trust = WinVerifyTrust(static_cast<HWND>(INVALID_HANDLE_VALUE), &action, &data);
    bool ok = trust == ERROR_SUCCESS;
    if (!ok) {
        error = L"its signature is not valid: " + windows_error(static_cast<DWORD>(trust));
    } else {
        CRYPT_PROVIDER_DATA* provider = WTHelperProvDataFromStateData(data.hWVTStateData);
        CRYPT_PROVIDER_SGNR* signer = provider ? WTHelperGetProvSignerFromChain(provider, 0, FALSE, 0) : nullptr;
        if (!signer || !signer->csCertChain) {
            error = L"its signer could not be read";
            ok = false;
        } else {
            const std::wstring leaf = certificate_name(signer->pasCertChain[0].pCert);
            const std::wstring root = certificate_name(signer->pasCertChain[signer->csCertChain - 1].pCert);
            if (leaf != publisher) {
                error = L"it is signed by " + leaf + L", not " + publisher;
                ok = false;
            } else if (microsoft_root && root.rfind(L"Microsoft ", 0) != 0) {
                error = L"its signature does not lead to a Microsoft root (" + root + L")";
                ok = false;
            }
        }
    }
    data.dwStateAction = WTD_STATEACTION_CLOSE;
    WinVerifyTrust(static_cast<HWND>(INVALID_HANDLE_VALUE), &action, &data);
    return ok;
}

}  // namespace setup
