#include "system/save_tree.h"

#include <array>
#include <chrono>
#include <cstdio>
#include <mutex>
#include <cstring>
#include <format>
#include <set>
#include <string>
#include <thread>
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
fs::path SaveTreePaths::scratch() const { return fs::path(next) += ".file"; }

SaveTreePaths save_tree_paths(const fs::path& committed) {
    return {committed, fs::path(committed) += ".work", fs::path(committed) += ".next", fs::path(committed) += ".previous"};
}

fs::path save_tree_user_dir(const fs::path& data_user) { return data_user / "save"; }

namespace {

// What the marker beside `next` says of it: the folder is whole, and nothing of it is in `committed` yet; or its files are being put into `committed` one at a time.
constexpr std::string_view kComplete = "complete\n", kInPlace = "in place\n";

// Windows refuses to rename or delete a folder while another program has a file in it open, however that program shares it, or has the folder as its working folder. A virus scanner, an indexer or a
// backup looks at a new file for a moment only, so a step that failed is tried again, with a growing pause, until `budget` has passed. Linux has no such refusals: one attempt.
constexpr std::chrono::milliseconds kFolderWait{250}, kFileWait{2000};
bool try_for(std::chrono::milliseconds budget, const auto& step) {
#ifdef _WIN32
    const auto end = std::chrono::steady_clock::now() + budget;
    for (std::chrono::milliseconds pause{1};; pause = std::min(pause * 2, std::chrono::milliseconds{50})) {
        if (step()) return true;
        if (std::chrono::steady_clock::now() + pause >= end) return false;
        std::this_thread::sleep_for(pause);
    }
#else
    (void)budget;
    return step();
#endif
}

bool rename_within(std::chrono::milliseconds budget, const fs::path& from, const fs::path& to) {
    return try_for(budget, [&] {
        std::error_code ec;
        fs::rename(from, to, ec);  // replaces an existing file
        return !ec;
    });
}

bool remove_within(std::chrono::milliseconds budget, const fs::path& path) {
    return try_for(budget, [&] {
        std::error_code ec;
        fs::remove_all(path, ec);
        return !ec;
    });
}

// Leaves nothing at `path`, or an empty folder when another program keeps the folder itself (it is its working folder): a copy can be made into that. (remove_all on the folder would not empty it then.)
bool clear_folder(const fs::path& path) {
    std::error_code ec;
    if (save_path_is_plain(path) && fs::is_directory(path, ec)) {
        std::vector<fs::path> inside;
        for (fs::directory_iterator it(path, ec), end; !ec && it != end; it.increment(ec)) inside.push_back(it->path());
        for (const fs::path& entry : inside) {
            if (ec) break;
            fs::remove_all(entry, ec);
        }
        if (ec) return false;
        fs::remove(path, ec);
        return true;
    }
    fs::remove_all(path, ec);
    return !ec;
}

// Renames a file over another one. A program that reads the old file and shares it for deletion does not stop this (the POSIX rename of Windows 10 1709): it goes on reading the old contents.
bool replace_file(const fs::path& from, const fs::path& to) {
#ifdef _WIN32
    const HANDLE file = CreateFileW(from.c_str(), DELETE | SYNCHRONIZE, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING, FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
    if (file == INVALID_HANDLE_VALUE) return false;
    std::error_code failed;
    const std::wstring name = fs::absolute(to, failed).native();
    std::vector<u64> storage((sizeof(FILE_RENAME_INFO) + name.size() * sizeof(wchar_t)) / sizeof(u64) + 1);
    auto* info = reinterpret_cast<FILE_RENAME_INFO*>(storage.data());
    info->Flags = FILE_RENAME_FLAG_REPLACE_IF_EXISTS | FILE_RENAME_FLAG_POSIX_SEMANTICS;
    info->FileNameLength = static_cast<DWORD>(name.size() * sizeof(wchar_t));
    std::memcpy(info->FileName, name.data(), info->FileNameLength);
    const bool renamed = SetFileInformationByHandle(file, FileRenameInfoEx, info, static_cast<DWORD>(storage.size() * sizeof(u64))) != 0;
    CloseHandle(file);
    if (renamed) return true;  // (a file system without it, exFAT or FAT32, takes the ordinary rename)
#endif
    std::error_code ec;
    fs::rename(from, to, ec);
    return !ec;
}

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
    if (linked(from, ec) || ec || !fs::is_directory(from, ec)) return false;  // no wait helps
    return try_for(kFileWait, [&] { return clear_folder(to) && copy_contents(from, to, flush); });
}

bool save_path_is_plain(const fs::path& path) {
    std::error_code ec;
    return !linked(path, ec) && !ec;
}

#ifdef _WIN32
std::shared_ptr<void> hold_save_directory(const fs::path& path) {
    // Windows applies a handle's sharing only when the handle asks for the folder's data (its listing): with the attributes alone the folder could still be renamed or deleted. Another program that
    // has the folder open to rename or delete it makes this fail for as long as it does.
    HANDLE dir = INVALID_HANDLE_VALUE;
    try_for(kFileWait, [&] {
        dir = CreateFileW(path.c_str(), FILE_LIST_DIRECTORY | FILE_READ_ATTRIBUTES, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING,
                          FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
        return dir != INVALID_HANDLE_VALUE || GetLastError() != ERROR_SHARING_VIOLATION;
    });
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

namespace {

bool write_within(const fs::path& path, std::string_view contents) {
    return try_for(kFileWait, [&] { return atomic_write_file(path, contents); });
}

// The marker's text: empty when there is none. False when it is there and cannot be read.
bool read_marker(const SaveTreePaths& p, std::string& text) {
    text.clear();
    return try_for(kFileWait, [&] {
        std::error_code ec;
        const bool there = fs::exists(p.marker(), ec);
        if (ec || !there) return !ec;
        try {
            const std::vector<u8> bytes = read_file(p.marker());
            text.assign(bytes.begin(), bytes.end());
            return true;
        } catch (const std::exception&) {
            return false;
        }
    });
}

// Whether a commit that could not rename the folders is still putting the files of `next` into `committed`.
bool in_place_pending(const SaveTreePaths& p) {
    std::string text;
    std::error_code ec;
    return read_marker(p, text) && text == kInPlace && fs::is_directory(p.next, ec);
}

bool same_file(const fs::path& a, const fs::path& b) {
    std::error_code ec;
    if (!fs::is_regular_file(b, ec)) return false;
    try {
        return read_file(a) == read_file(b);
    } catch (const std::exception&) {
        return false;
    }
}

// Makes the contents of `to` those of `from`, a file at a time: each is copied to `scratch`, flushed and renamed over the old one, so that a stop leaves every file whole. A file that is the same
// already is left alone (another program may be reading it).
bool replace_contents(const fs::path& from, const fs::path& to, const fs::path& scratch) {
    std::error_code ec, ignored;
    if (linked(to, ec) || ec || !ensure_directory(to)) return false;
    std::set<fs::path> names;
    for (fs::directory_iterator it(from, ec), end; !ec && it != end; it.increment(ec)) {
        const fs::path& source = it->path();
        const fs::path dest = to / source.filename();
        names.insert(source.filename());
        const bool folder = fs::is_directory(source, ignored);
        if (fs::exists(dest, ignored) && fs::is_directory(dest, ignored) != folder && !remove_within(kFileWait, dest)) return false;
        if (folder) {
            if (!replace_contents(source, dest, scratch)) return false;
        } else if (!same_file(source, dest) && !(remove_within(kFileWait, scratch) && copy_save_file(source, scratch, true) && try_for(kFileWait, [&] { return replace_file(scratch, dest); }))) {
            return false;
        }
    }
    if (ec) return false;
    std::vector<fs::path> gone;  // what the game deleted
    for (fs::directory_iterator it(to, ec), end; !ec && it != end; it.increment(ec))
        if (!names.contains(it->path().filename())) gone.push_back(it->path());
    if (ec) return false;
    for (const fs::path& path : gone)
        if (!remove_within(kFileWait, path)) return false;
    return sync_directory(to);
}

// Puts the files of `next` into `committed`. Until all of them are there `next` and its marker stay, and a later try, also at the next start, goes on with them.
bool publish_in_place(const SaveTreePaths& p) {
    if (!replace_contents(p.next, p.committed, p.scratch())) return false;
    if (remove_within(kFileWait, p.marker())) clear_folder(p.next);  // (with the marker left, the same files would only be compared again)
    return true;
}

// Commits and imports publish a flushed tree through the same marker and renames. The active game keeps its own working copy throughout. A commit whose folder renames are refused goes on file by file
// (`in_place`); an import does not, because an import that fails must leave the save as it was.
bool replace_save(const SaveTreePaths& p, const auto& prepare_next, bool in_place) {
    std::error_code ec;
    const auto parent = p.committed.parent_path();
    // An earlier commit that is not all in `committed` yet goes first. When it still cannot, this commit has its files too (the game's copy was made from them, save_tree_latest).
    if (in_place_pending(p) && !publish_in_place(p) && !in_place) return false;
    const bool committed = fs::is_directory(p.committed, ec);
    if (ec && ec != std::errc::no_such_file_or_directory) return false;
    // A previous failed promotion must be recovered before starting another transaction.
    if (!committed && fs::exists(p.previous, ec)) return false;
    if (!remove_within(kFileWait, p.marker()) || !prepare_next() || !write_within(p.marker(), kComplete)) return false;
    bool published = false;
    if (!committed) {
        published = rename_within(kFileWait, p.next, p.committed);
    } else if (const auto wait = in_place ? kFolderWait : kFileWait; remove_within(wait, p.previous) && rename_within(wait, p.committed, p.previous)) {
        if (!sync_directory(parent)) return false;
        published = rename_within(wait, p.next, p.committed);
        if (!published && !rename_within(kFileWait, p.previous, p.committed)) return false;  // recovery finds `next` whole
    }
    if (!published && committed && in_place) published = write_within(p.marker(), kInPlace) && publish_in_place(p);
    if (!published || !sync_directory(parent)) return false;
    // The save is published. What is left over is removed here or, when something keeps it, by the next commit or start.
    fs::remove_all(p.previous, ec);
    fs::remove(p.marker(), ec);
    sync_directory(parent);
    return true;
}

}  // namespace

fs::path save_tree_latest(const SaveTreePaths& p) { return in_place_pending(p) ? p.next : p.committed; }

bool save_tree_install(const SaveTreePaths& p, const fs::path& source) {
    return replace_save(p, [&] { return save_tree_copy(source, p.next, true); }, false);
}

bool save_tree_commit(const SaveTreePaths& p) {
    return replace_save(p, [&] { return save_tree_copy(p.work, p.next, true); }, true);
}

bool save_tree_recover(const SaveTreePaths& p) {
    std::error_code ec;
    for (const auto& path : {p.committed, p.work, p.next, p.previous, p.marker(), p.scratch()})
        if (!save_path_is_plain(path)) return false;
    const bool exists = fs::exists(p.committed, ec);
    if (ec || (exists && !fs::is_directory(p.committed, ec))) return false;
    if (exists && !sync_directory(p.committed.parent_path())) return false;
    std::string marker;
    if (!read_marker(p, marker)) return false;
    if (exists) {
        if (marker == kInPlace && fs::is_directory(p.next, ec) && !publish_in_place(p)) return false;
    } else {
        const bool next = fs::exists(p.next, ec);
        if (ec) return false;
        const bool complete = next && !marker.empty();
        const bool previous = fs::exists(p.previous, ec);
        if (ec) return false;
        if (complete || previous) {
            const auto& candidate = complete ? p.next : p.previous;
            if (!fs::is_directory(candidate, ec)) return false;
            if (!rename_within(kFileWait, candidate, p.committed) || !sync_directory(p.committed.parent_path())) return false;
        }
    }
    for (const auto& obsolete : {p.marker(), p.scratch(), p.next, p.previous, p.work})
        if (!try_for(kFileWait, [&] { return clear_folder(obsolete); })) return false;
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
    const fs::path current = save_tree_latest(p);
    if (!fs::is_empty(current, ec)) {
        const fs::path backups = p.committed.parent_path() / "save-backups";
        if (ec || !save_path_is_plain(backups) || !ensure_directory(backups)) fail("Cannot open the save backup folder.");
        const auto stamp = std::format("{:%Y%m%d-%H%M%S}", std::chrono::floor<std::chrono::seconds>(std::chrono::system_clock::now()));
        fs::path backup = backups / stamp;
        for (unsigned n = 1; !fs::create_directory(backup, ec); ++n) {
            if (ec) fail("Cannot create a save backup. Check folder permissions.");
            backup = backups / std::format("{}-{}", stamp, n);
        }
        if (!copy_contents(current, backup, true) || !sync_directory(backups)) {
            fs::remove_all(backup, ec);
            fail("Could not back up the current save. Check free space and folder permissions.");
        }
    }
    const auto prepare = [&] {
        if (!try_for(kFileWait, [&] { return clear_folder(p.next); }) || !ensure_directory(p.next)) return false;
        for (const auto& [name, bytes] : files_)
            if (!write_within(p.next / name, {reinterpret_cast<const char*>(bytes.data()), bytes.size()})) return false;
        return true;
    };
    if (!replace_save(p, prepare, false)) fail("Could not finish importing the save. Close programs that use the save folder and check free space and folder permissions.");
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
#ifdef _WIN32
    {
        // Another program looks at the save while the game commits. Windows then refuses to rename the folder, and the save must still arrive.
        const auto opened = [](const fs::path& path, DWORD access, DWORD share) {
            const HANDLE h = CreateFileW(path.c_str(), access, share, nullptr, OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS, nullptr);
            return std::shared_ptr<void>(h == INVALID_HANDLE_VALUE ? nullptr : h, [](void* held) { if (held) CloseHandle(held); });
        };
        constexpr DWORD kShareAll = FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE;
        int number = 0;
        const auto game_saves = [&] {  // mount, write one file, delete another, commit
            put(p.committed / "gone.bin", "deleted by this save");
            const bool mounted = save_tree_copy(save_tree_latest(p), p.work, false);
            put(p.work / "a.bin", std::format("save {}", ++number));
            fs::remove(p.work / "gone.bin", ec);
            return mounted && save_tree_commit(p);
        };
        const auto arrived = [&] {
            return get(p.committed / "a.bin") == std::format("save {}", number) && get(p.committed / "b.bin") == "bee" && !fs::exists(p.committed / "gone.bin") && !fs::exists(p.marker()) && !fs::exists(p.scratch());
        };
        put(p.committed / "b.bin", "bee");
        {
            const auto reader = opened(p.committed / "b.bin", GENERIC_READ, kShareAll);
            check("save: a commit arrives while another program reads a file the game did not change", reader && game_saves() && arrived());
        }
        {
            const auto reader = opened(p.committed / "a.bin", GENERIC_READ, kShareAll);
            check("save: a commit arrives while another program reads the file it replaces", reader && game_saves() && arrived());
        }
        {
            const auto folder = opened(p.committed, FILE_LIST_DIRECTORY, FILE_SHARE_READ | FILE_SHARE_WRITE);  // what a program holds of its working folder
            check("save: a commit arrives while the save folder is another program's working folder", folder && game_saves() && arrived());
        }
        {
            const auto watcher = opened(p.committed, FILE_LIST_DIRECTORY, kShareAll);
            check("save: a commit arrives while a file window watches the save folder", watcher && game_saves() && arrived());
        }
        {
            const auto work = opened(p.work, FILE_LIST_DIRECTORY, FILE_SHARE_READ | FILE_SHARE_WRITE);
            check("save: a mount and a commit work while the working copy is another program's working folder", work && game_saves() && arrived());
        }
        {
            // a file that cannot be replaced at all: the commit fails, but the save is kept beside the old one, the next mount has it, and it is put in place at the next start
            auto locked = opened(p.committed / "a.bin", GENERIC_READ, FILE_SHARE_READ);
            const std::string old = get(p.committed / "a.bin");
            const bool failed = locked && !game_saves();
            const std::string wanted = std::format("save {}", number);
            const bool kept = get(p.committed / "a.bin") == old && old != wanted && get(save_tree_latest(p) / "a.bin") == wanted;
            locked.reset();
            const bool finished = save_tree_recover(p) && arrived() && !fs::exists(p.next) && !fs::exists(p.previous) && !fs::exists(p.work);
            check("save: a commit that a locked file refuses fails, loses nothing and is finished at the next start", failed && kept && finished);
        }
        {
            // a stop in the middle of putting the files in place: one is new, one old, and a half-written one is on its way
            game_saves();
            put(p.next / "a.bin", "new a");
            put(p.next / "b.bin", "new b");
            put(p.marker(), kInPlace);
            put(p.committed / "a.bin", "new a");
            put(p.scratch(), "new");
            const bool recovered = save_tree_recover(p);
            check("save: a stop while the files are put in place goes on with the rest at the next start",
                  recovered && get(p.committed / "a.bin") == "new a" && get(p.committed / "b.bin") == "new b" && !fs::exists(p.next) && !fs::exists(p.marker()) && !fs::exists(p.scratch()));
        }
        {
            const auto held = hold_save_directory(p.committed);
            fs::rename(p.committed, root / "moved", ec);
            check("save: a folder that is held cannot be renamed", held && ec && fs::exists(p.committed));
            fs::rename(root / "moved", p.committed, ec);
        }
    }
#endif
    check("save: the player's save is data/user/save", save_tree_user_dir("data/user") == fs::path("data/user") / "save");
    fs::remove_all(root, ec);
}

}  // namespace ttyd
