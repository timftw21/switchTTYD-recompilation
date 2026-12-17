#include "system/save_tree.h"

#include <array>
#include <chrono>
#include <cstdio>
#include <mutex>
#include <cstring>
#include <format>
#include <string>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <unistd.h>
#endif

namespace ttyd {

fs::path SaveTreePaths::marker() const { return fs::path(next) += ".complete"; }

SaveTreePaths save_tree_paths(const fs::path& committed) {
    return {committed, fs::path(committed) += ".work", fs::path(committed) += ".next", fs::path(committed) += ".previous"};
}

fs::path save_tree_user_dir(const fs::path& data_user) { return data_user / "save"; }

namespace {

// The file's data on the disk before the call returns.
bool flush_file(const fs::path& path) {
#ifdef _WIN32
    const HANDLE h = CreateFileW(path.c_str(), GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) return false;
    const bool ok = FlushFileBuffers(h) != 0;
    CloseHandle(h);
    return ok;
#else
    const int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) return false;
    const bool ok = fsync(fd) == 0;
    close(fd);
    return ok;
#endif
}

bool sync_directory(const fs::path& path) {
#ifdef _WIN32
    (void)path;
    return true;
#else
    const int fd = open(path.empty() ? "." : path.c_str(), O_RDONLY | O_DIRECTORY);
    if (fd < 0) return false;
    const bool ok = fsync(fd) == 0;
    close(fd);
    return ok;
#endif
}

bool linked(const fs::path& path, std::error_code& ec) {
#ifdef _WIN32
    const DWORD attr = GetFileAttributesW(path.c_str());
    if (attr != INVALID_FILE_ATTRIBUTES) return (attr & FILE_ATTRIBUTE_REPARSE_POINT) != 0;
    const DWORD error = GetLastError();
    if (error != ERROR_FILE_NOT_FOUND && error != ERROR_PATH_NOT_FOUND) ec = std::error_code(error, std::system_category());
    return false;
#else
    const auto status = fs::symlink_status(path, ec);
    if (ec == std::errc::no_such_file_or_directory) ec.clear();
    return fs::is_symlink(status);
#endif
}

bool ensure_directory(const fs::path& path) {
    if (path.empty()) return true;
    std::error_code ec;
    if (fs::is_directory(path, ec)) return true;
    if (path == path.root_path() || !ensure_directory(path.parent_path())) return false;
    fs::create_directory(path, ec);
    return !ec && sync_directory(path.parent_path());
}

bool copy_save_file(const fs::path& from, const fs::path& to, bool flush) {
#ifdef _WIN32
    HANDLE src = CreateFileW(from.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING, FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
    if (src == INVALID_HANDLE_VALUE) return false;
    std::shared_ptr<void> input(src, CloseHandle);
    BY_HANDLE_FILE_INFORMATION info{};
    if (!GetFileInformationByHandle(src, &info) || (info.dwFileAttributes & (FILE_ATTRIBUTE_DIRECTORY | FILE_ATTRIBUTE_REPARSE_POINT))) return false;
    HANDLE dst = CreateFileW(to.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_NEW, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (dst == INVALID_HANDLE_VALUE) return false;
    std::shared_ptr<void> output(dst, CloseHandle);
    std::array<u8, 16 * 1024> buffer;
    DWORD count = 0;
    while (ReadFile(src, buffer.data(), static_cast<DWORD>(buffer.size()), &count, nullptr)) {
        if (!count) return !flush || FlushFileBuffers(dst);
        DWORD written = 0;
        if (!WriteFile(dst, buffer.data(), count, &written, nullptr) || written != count) return false;
    }
    return false;
#else
    std::error_code ec;
    return fs::copy_file(from, to, ec) && (!flush || flush_file(to));
#endif
}

bool copy_contents(const fs::path& from, const fs::path& to, bool flush) {
    std::error_code ec;
    if (linked(from, ec) || ec || !fs::is_directory(from, ec)) return false;
    if (!ensure_directory(to)) return false;
#ifdef _WIN32
    const auto source_dir = hold_save_directory(from);
    const auto destination_dir = hold_save_directory(to);
    if (!source_dir || !destination_dir) return false;
#endif
    for (fs::directory_iterator it(from, ec), end; !ec && it != end; it.increment(ec)) {
        const auto& source = it->path();
        const fs::path dest = to / source.filename();
        if (linked(source, ec) || ec) return false;
        if (it->is_directory(ec)) {
            if (!copy_contents(source, dest, flush)) return false;
        } else if (ec || !it->is_regular_file(ec) || !copy_save_file(source, dest, flush)) return false;
    }
    return !ec && (!flush || sync_directory(to));
}

}  // namespace

bool save_tree_prepare(const fs::path& committed) { return ensure_directory(committed); }

bool atomic_write_file(const fs::path& path, std::string_view contents) {
    static std::mutex write_mutex;
    std::lock_guard lock(write_mutex);
    std::error_code ec;
    if (!ensure_directory(path.parent_path())) return false;
    const fs::path temporary = fs::path(path) += ".tmp";
    fs::remove(temporary, ec);
    if (ec) return false;
    {
        FILE* f = nullptr;
#ifdef _WIN32
        if (_wfopen_s(&f, temporary.c_str(), L"wbx") != 0) return false;
#else
        f = std::fopen(temporary.c_str(), "wbx");
#endif
        if (!f) return false;
        const bool wrote = std::fwrite(contents.data(), 1, contents.size(), f) == contents.size();
        const bool closed = std::fclose(f) == 0;
        if (!wrote || !closed) {
            fs::remove(temporary, ec);
            return false;
        }
    }
    if (!flush_file(temporary)) {
        fs::remove(temporary, ec);
        return false;
    }
    fs::rename(temporary, path, ec);  // replaces an existing file (MoveFileEx with MOVEFILE_REPLACE_EXISTING on Windows, rename(2) elsewhere)
    if (ec) {
        fs::remove(temporary, ec);
        return false;
    }
    return sync_directory(path.parent_path());
}

bool save_tree_copy(const fs::path& from, const fs::path& to, bool flush) {
    std::error_code ec;
    fs::remove_all(to, ec);
    return !ec && copy_contents(from, to, flush);
}

bool save_path_is_plain(const fs::path& path) {
    std::error_code ec;
    return !linked(path, ec) && !ec;
}

#ifdef _WIN32
std::shared_ptr<void> hold_save_directory(const fs::path& path) {
    HANDLE dir = CreateFileW(path.c_str(), FILE_READ_ATTRIBUTES, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                             FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
    if (dir == INVALID_HANDLE_VALUE) return {};
    std::shared_ptr<void> held(dir, CloseHandle);
    BY_HANDLE_FILE_INFORMATION info{};
    if (!GetFileInformationByHandle(dir, &info) || !(info.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) || (info.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT)) return {};
    return held;
}
#endif

bool save_import_disjoint(const fs::path& from, const SaveTreePaths& p) {
    std::error_code ec;
    const auto source = fs::canonical(from, ec);
    if (ec || !fs::is_directory(source, ec)) return false;
    for (const auto& path : {p.committed, p.previous, p.next, p.work, p.marker()}) {
        auto target = fs::weakly_canonical(fs::absolute(path), ec);
        if (ec) return false;
        // equivalent also handles case-insensitive host filesystems.
        for (auto a = source; ; a = a.parent_path()) {
            if (fs::equivalent(a, target, ec)) return false;
            if (a == a.root_path()) break;
        }
        for (auto a = target; ; a = a.parent_path()) {
            if (fs::equivalent(a, source, ec)) return false;
            if (a == a.root_path()) break;
        }
    }
    return true;
}

// Both normal commits and imports publish a flushed tree through the same
// marker and renames. The active game keeps its own working copy throughout.
static bool replace_save(const SaveTreePaths& p, const auto& prepare_next) {
    std::error_code ec;
    const auto parent = p.committed.parent_path();
    const bool committed = fs::is_directory(p.committed, ec);
    if (ec && ec != std::errc::no_such_file_or_directory) return false;
    // A previous failed promotion must be recovered before starting another transaction.
    if (!committed && fs::exists(p.previous, ec)) return false;
    fs::remove(p.marker(), ec);
    if (ec || !prepare_next() || !atomic_write_file(p.marker(), "complete\n")) return false;
    fs::remove_all(p.previous, ec);
    if (ec) return false;
    if (committed) {
        fs::rename(p.committed, p.previous, ec);
        if (ec || !sync_directory(parent)) return false;
    }
    fs::rename(p.next, p.committed, ec);
    if (ec) {
        if (committed) fs::rename(p.previous, p.committed, ec);
        return false;
    }
    if (!sync_directory(parent)) return false;
    fs::remove_all(p.previous, ec);
    if (!ec) fs::remove(p.marker(), ec);
    return !ec && sync_directory(parent);
}

bool save_tree_install(const SaveTreePaths& p, const fs::path& source) {
    return replace_save(p, [&] { return save_tree_copy(source, p.next, true); });
}

bool save_tree_commit(const SaveTreePaths& p) { return save_tree_install(p, p.work); }

bool save_tree_recover(const SaveTreePaths& p) {
    std::error_code ec;
    for (const auto& path : {p.committed, p.work, p.next, p.previous, p.marker()})
        if (!save_path_is_plain(path)) return false;
    const bool exists = fs::exists(p.committed, ec);
    if (ec || (exists && !fs::is_directory(p.committed, ec))) return false;
    if (exists && !sync_directory(p.committed.parent_path())) return false;
    if (!exists) {
        const bool next = fs::exists(p.next, ec);
        if (ec) return false;
        const bool complete = next && fs::exists(p.marker(), ec);
        if (ec) return false;
        const bool previous = fs::exists(p.previous, ec);
        if (ec) return false;
        if (complete || previous) {
            const auto& candidate = complete ? p.next : p.previous;
            if (!fs::is_directory(candidate, ec)) return false;
            fs::rename(candidate, p.committed, ec);
            if (ec || !sync_directory(p.committed.parent_path())) return false;
        }
    }
    for (const auto& obsolete : {p.marker(), p.next, p.previous, p.work}) {
        fs::remove_all(obsolete, ec);
        if (ec) return false;
    }
    return true;
}

SwitchSave::SwitchSave(const fs::path& source, const SaveTreePaths& destination, u64 capacity) {
    if (!save_path_is_plain(source) || !save_import_disjoint(source, destination))
        fail("Choose an extracted Switch save folder outside the game's active save folders.");
#ifdef _WIN32
    const auto held = hold_save_directory(source);
    if (!held) fail("Cannot open the selected save folder.");
#endif
    // A console export can also contain notes or metadata from the export tool.
    // Only the game's configuration and numbered save files belong in the save.
    u64 blocks = capacity / kSaveBlock;
    for (const auto& entry : fs::directory_iterator(source)) {
        const std::string name = display(entry.path().filename());
        std::string pattern = name;
        for (char& c : pattern)
            if (c >= '0' && c <= '9') c = '0';
        if (name != "cf.bin" && pattern != "data00_0.bin") continue;
        if (!save_path_is_plain(entry.path()) || !entry.is_regular_file()) fail("The save file {} must be a regular file.", name);
        const InputFile file(entry.path());
        if (!file.size()) fail("The save file {} is empty.", name);
        if (file.size() > blocks * kSaveBlock) fail("The selected files exceed the game's save space.");
        blocks -= (file.size() + kSaveBlock - 1) / kSaveBlock;
        auto& bytes = files_[name];
        bytes.resize(static_cast<size_t>(file.size()));
        file.read(0, bytes);
    }
    if (!files_.contains("cf.bin") || files_.size() < 2)
        fail("Choose the folder containing cf.bin and a save file such as data00_0.bin. Extract any ZIP archive first.");
}

void SwitchSave::install(const SaveTreePaths& p) const {
    for (const auto& path : {p.committed, p.next, p.previous, p.marker()})
        if (!save_path_is_plain(path)) fail("Cannot import into a linked or inaccessible save folder.");
    // This backup outlives ordinary commits and crash recovery. Reserve a fresh
    // directory so two imports in one second can never overwrite each other.
    std::error_code ec;
    if (!fs::is_empty(p.committed, ec)) {
        const fs::path backups = p.committed.parent_path() / "save-backups";
        if (ec || !save_path_is_plain(backups) || !ensure_directory(backups)) fail("Cannot open the save backup folder.");
        const auto stamp = std::format("{:%Y%m%d-%H%M%S}", std::chrono::floor<std::chrono::seconds>(std::chrono::system_clock::now()));
        fs::path backup = backups / stamp;
        for (unsigned n = 1; !fs::create_directory(backup, ec); ++n) {
            if (ec) fail("Cannot create a save backup. Check folder permissions.");
            backup = backups / std::format("{}-{}", stamp, n);
        }
        if (!copy_contents(p.committed, backup, true) || !sync_directory(backups)) {
            fs::remove_all(backup, ec);
            fail("Could not back up the current save. Check free space and folder permissions.");
        }
    }
    const bool installed = replace_save(p, [&] {
        fs::remove_all(p.next, ec);
        if (ec || !ensure_directory(p.next)) return false;
        for (const auto& [name, bytes] : files_)
            if (!atomic_write_file(p.next / name, {reinterpret_cast<const char*>(bytes.data()), bytes.size()})) return false;
        return true;
    });
    if (!installed) fail("Could not finish importing the save. Check free space and folder permissions.");
}

// ---- the self-test ----------------------------------------------------------------------------------------------------------------------------------------

namespace {

bool put(const fs::path& path, std::string_view text) {
    std::error_code ec;
    fs::create_directories(path.parent_path(), ec);
    FILE* f = nullptr;
#ifdef _WIN32
    if (_wfopen_s(&f, path.c_str(), L"wb") != 0) return false;
#else
    f = std::fopen(path.c_str(), "wb");
#endif
    if (!f) return false;
    const bool ok = std::fwrite(text.data(), 1, text.size(), f) == text.size();
    std::fclose(f);
    return ok;
}

std::string get(const fs::path& path) {
    std::error_code ec;
    if (!fs::is_regular_file(path, ec)) return "<missing>";
    const std::vector<u8> bytes = read_file(path);
    return std::string(bytes.begin(), bytes.end());
}

}  // namespace

void save_tree_selftest(const std::function<void(std::string_view, bool)>& check) {
    std::error_code ec;
    const fs::path root = fs::temp_directory_path() / "ttyd-save-selftest";
    fs::remove_all(root, ec);
    const SaveTreePaths p = save_tree_paths(root / "save");
    std::string big(1 << 20, 'x');
    for (size_t i = 0; i < big.size(); i += 4099) big[i] = static_cast<char>('a' + (i / 4099) % 26);
    {
        put(p.committed / "a.bin", "old");
        put(p.committed / "dir" / "b.bin", "bee");
        // the game mounts: its working tree is a copy of the committed one; it writes; it commits
        const bool mounted = save_tree_copy(p.committed, p.work, false);
        put(p.work / "a.bin", "new data");
        put(p.work / "dir" / "c.bin", big);
        put(p.work / "empty.bin", "");
        const std::string before = get(p.committed / "a.bin");
        const bool committed = save_tree_commit(p);
        check("save: a commit replaces the committed tree with the working one (files, folders, an empty file, a megabyte) and leaves no next, previous or marker",
              mounted && before == "old" && committed && get(p.committed / "a.bin") == "new data" && get(p.committed / "dir" / "c.bin") == big && get(p.committed / "dir" / "b.bin") == "bee" &&
                  fs::exists(p.committed / "empty.bin") && !fs::exists(p.next) && !fs::exists(p.previous) && !fs::exists(p.marker()));
        // the game starts again: what it loads is what was committed, and a write it did not commit is gone
        put(p.work / "a.bin", "never committed");
        save_tree_recover(p);
        check("save: a start loads the committed save and drops a write that was never committed", get(p.committed / "a.bin") == "new data" && !fs::exists(p.work) && get(p.committed / "dir" / "c.bin") == big);
    }
    {
        // a stop while `next` is being copied: the committed tree is untouched and the half copy goes
        put(p.next / "a.bin", "half");
        save_tree_recover(p);
        check("save: a stop during the copy leaves the old save and removes the half-made tree", get(p.committed / "a.bin") == "new data" && !fs::exists(p.next));
    }
    {
        // a stop after the copy and its marker, before the renames: the committed tree is still the old one
        put(p.next / "a.bin", "newer");
        put(fs::path(p.marker()), "complete\n");
        save_tree_recover(p);
        check("save: a stop after the marker and before the renames keeps the committed save (the commit had not happened)", get(p.committed / "a.bin") == "new data" && !fs::exists(p.next) && !fs::exists(p.marker()));
    }
    {
        // a stop between the two renames: committed is gone, previous is the old save, next is the new one and whole
        fs::rename(p.committed, p.previous, ec);
        put(p.next / "a.bin", "newest");
        put(p.marker(), "complete\n");
        save_tree_recover(p);
        check("save: a stop between the renames with a whole new tree rolls forward to it", get(p.committed / "a.bin") == "newest" && !fs::exists(p.previous) && !fs::exists(p.next) && !fs::exists(p.marker()));
    }
    {
        // a stop between the renames with a next that was not whole (no marker): the old save comes back
        fs::rename(p.committed, p.previous, ec);
        put(p.next / "a.bin", "torn");
        save_tree_recover(p);
        check("save: a stop between the renames without the marker puts the old save back", get(p.committed / "a.bin") == "newest" && !fs::exists(p.previous) && !fs::exists(p.next));
    }
    {
        // a commit that cannot be made (no working tree) fails and leaves the committed tree alone
        fs::remove_all(p.work, ec);
        const bool made = save_tree_commit(p);
        check("save: a commit that cannot copy its working tree fails and leaves the committed save as it was", !made && get(p.committed / "a.bin") == "newest" && !fs::exists(p.next) && !fs::exists(p.marker()));
        put(p.work / "a.bin", "again");
        const bool second = save_tree_commit(p);
        check("save: commits go on working after one that failed", second && get(p.committed / "a.bin") == "again");
    }
    check("save: the player's save is data/user/save", save_tree_user_dir("data/user") == fs::path("data/user") / "save");
    fs::remove_all(root, ec);
}

}  // namespace ttyd
