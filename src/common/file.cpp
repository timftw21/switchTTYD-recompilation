#include "common/file.h"
#include <cstdlib>
#include <limits>

#ifdef _WIN32
#include <windows.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace ttyd {

std::string display(const fs::path& path) {
    const auto& native = path.native();
#ifdef _WIN32
    if (native.empty()) return {};
    if (native.size() > std::numeric_limits<int>::max()) fail("path is too long to display");
    const int length = static_cast<int>(native.size());
    // Flags 0 substitute U+FFFD for isolated UTF-16 surrogates in native names.
    const int bytes = WideCharToMultiByte(CP_UTF8, 0, native.data(), length, nullptr, 0, nullptr, nullptr);
    if (!bytes) fail("cannot display path (Windows error {})", GetLastError());
    std::string text(bytes, '\0');
    if (!WideCharToMultiByte(CP_UTF8, 0, native.data(), length, text.data(), bytes, nullptr, nullptr))
        fail("cannot display path (Windows error {})", GetLastError());
    return text;
#else
    // Linux filenames can contain arbitrary bytes. Keep the offending byte visible in diagnostics.
    std::string text;
    size_t start = 0;
    for (size_t at = 0; at < native.size();) {
        const size_t length = utf8_scalar_size(std::string_view(native).substr(at));
        if (length) at += length;
        else {
            text.append(native, start, at - start);
            text += std::format("\\x{:02x}", static_cast<u8>(native[at]));
            start = ++at;
        }
    }
    text.append(native, start);
    return text;
#endif
}

fs::path utf8_path(std::string_view text) {
    for (size_t at = 0; at < text.size();) {
        const size_t length = utf8_scalar_size(text.substr(at));
        if (!length || text[at] == '\0') fail("invalid UTF-8 path at byte {}", at);
        at += length;
    }
    return fs::path(std::u8string(text.begin(), text.end()));
}

fs::path environment_path(const char* name) {
#ifdef _WIN32
    const wchar_t* value = _wgetenv(utf8_path(name).c_str());
#else
    const char* value = std::getenv(name);
#endif
    return value ? fs::path(value) : fs::path{};
}

static void check_file_path(const fs::path& path) {
    if (path.native().find(fs::path::value_type{}) != fs::path::string_type::npos) fail("file path contains a null character");
}

InputFile::InputFile(const fs::path& path) : path_(path) {
    check_file_path(path);
#ifdef _WIN32
    HANDLE handle = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                                FILE_ATTRIBUTE_NORMAL, nullptr);
    if (handle == INVALID_HANDLE_VALUE) fail("cannot open {}", display(path));
    LARGE_INTEGER size{};
    if (!GetFileSizeEx(handle, &size)) {
        CloseHandle(handle);
        fail("cannot read the size of {}", display(path));
    }
    handle_ = handle;
    size_ = static_cast<u64>(size.QuadPart);
#else
    do {
        fd_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK);
    } while (fd_ < 0 && errno == EINTR);
    if (fd_ < 0) fail("cannot open {}", display(path));
    struct stat info {};
    if (::fstat(fd_, &info) != 0) {
        ::close(fd_);
        fail("cannot read the size of {}", display(path));
    }
    if (!S_ISREG(info.st_mode)) {
        ::close(fd_);
        fail("{} is not a regular file", display(path));
    }
    size_ = static_cast<u64>(info.st_size);
#endif
}

InputFile::~InputFile() {
#ifdef _WIN32
    if (handle_) CloseHandle(handle_);
#else
    if (fd_ >= 0) ::close(fd_);
#endif
}

void InputFile::read(u64 offset, std::span<u8> out) const {
    if (offset > size_ || size_ - offset < out.size())
        fail("read of 0x{:x} bytes at 0x{:x} is past the end of {}", out.size(), offset, display(path_));
    while (!out.empty()) {
        const size_t want = std::min<size_t>(out.size(), size_t{1} << 30);
#ifdef _WIN32
        OVERLAPPED position{};
        position.Offset = static_cast<DWORD>(offset);
        position.OffsetHigh = static_cast<DWORD>(offset >> 32);
        DWORD got = 0;
        if (!ReadFile(handle_, out.data(), static_cast<DWORD>(want), &got, &position) || got == 0)
            fail("read error at 0x{:x} in {}", offset, display(path_));
#else
        const ssize_t got = ::pread(fd_, out.data(), want, static_cast<off_t>(offset));
        if (got < 0 && errno == EINTR) continue;
        if (got <= 0) fail("read error at 0x{:x} in {}", offset, display(path_));
#endif
        offset += static_cast<u64>(got);
        out = out.subspan(static_cast<size_t>(got));
    }
}

OutputFile::OutputFile(const fs::path& path) : path_(path) {
    check_file_path(path);
    if (path.has_parent_path()) fs::create_directories(path.parent_path());
#ifdef _WIN32
    file_ = _wfopen(path.c_str(), L"wb");
#else
    file_ = std::fopen(path.c_str(), "wb");
#endif
    if (!file_) fail("cannot create {}", display(path));
    std::setvbuf(file_, nullptr, _IOFBF, 1 << 20);
}

OutputFile::~OutputFile() {
    if (file_) std::fclose(file_);
}

void OutputFile::write(std::span<const u8> bytes) {
    if (!file_) fail("cannot write to closed file {}", display(path_));
    if (!bytes.empty() && std::fwrite(bytes.data(), 1, bytes.size(), file_) != bytes.size())
        fail("write error in {}", display(path_));
}

void OutputFile::close() {
    if (!file_) return;
    const int result = std::fclose(file_);
    file_ = nullptr;
    if (result != 0) fail("write error in {}", display(path_));
}

std::vector<u8> read_file(const fs::path& path) {
    const InputFile file(path);
    std::vector<u8> bytes(file.size());
    file.read(0, bytes);
    return bytes;
}

void write_file(const fs::path& path, std::span<const u8> bytes) {
    OutputFile file(path);
    file.write(bytes);
    file.close();
}

void write_text(const fs::path& path, std::string_view text) {
    write_file(path, {reinterpret_cast<const u8*>(text.data()), text.size()});
}

}  // namespace ttyd
