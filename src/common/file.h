#pragma once
// Positional file reads, buffered writes and whole-file helpers.

#include <cstdio>
#include <filesystem>
#include <memory>

#include "common/bytes.h"

namespace ttyd {

namespace fs = std::filesystem;

std::string display(const fs::path& path);  // UTF-8 text for messages and JSON
fs::path utf8_path(std::string_view text);  // path from UTF-8 text
fs::path environment_path(const char* name);  // native path, empty if unset

// Read-only file with thread-safe positional reads.
class InputFile {
public:
    explicit InputFile(const fs::path& path);
    ~InputFile();
    InputFile(const InputFile&) = delete;
    InputFile& operator=(const InputFile&) = delete;

    const fs::path& path() const { return path_; }
    u64 size() const { return size_; }
    void read(u64 offset, std::span<u8> out) const;

private:
    fs::path path_;
    u64 size_ = 0;
#ifdef _WIN32
    void* handle_ = nullptr;
#else
    int fd_ = -1;
#endif
};

// Buffered sequential writer. Creates parent directories.
class OutputFile {
public:
    explicit OutputFile(const fs::path& path);
    ~OutputFile();
    OutputFile(const OutputFile&) = delete;
    OutputFile& operator=(const OutputFile&) = delete;

    void write(std::span<const u8> bytes);
    void close();

private:
    fs::path path_;
    std::FILE* file_ = nullptr;
};

std::vector<u8> read_file(const fs::path& path);
void write_file(const fs::path& path, std::span<const u8> bytes);
void write_text(const fs::path& path, std::string_view text);

}  // namespace ttyd
