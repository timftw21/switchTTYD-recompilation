#include "common/file.h"

#ifdef _WIN32
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace ttyd {

std::string display(const fs::path& path) {
    const std::u8string text = path.u8string();
    return {text.begin(), text.end()};
}

fs::path utf8_path(std::string_view text) {
    return fs::path(std::u8string(text.begin(), text.end()));
}

InputFile::InputFile(const fs::path& path) : path_(path) {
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
    fd_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd_ < 0) fail("cannot open {}", display(path));
    struct stat info {};
    if (::fstat(fd_, &info) != 0) fail("cannot read the size of {}", display(path));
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
        if (got <= 0) fail("read error at 0x{:x} in {}", offset, display(path_));
#endif
        offset += static_cast<u64>(got);
        out = out.subspan(static_cast<size_t>(got));
    }
}

OutputFile::OutputFile(const fs::path& path) : path_(path) {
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
