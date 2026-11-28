#include "system/save_tree.h"

#include <cstdio>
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

fs::path SaveTreePaths::marker() const { return fs::path(next.string() + ".complete"); }

SaveTreePaths save_tree_paths(const fs::path& committed) {
    SaveTreePaths p;
    const std::string name = display(committed.filename());
    p.committed = committed;
    p.work = committed.parent_path() / (name + ".work");
    p.next = committed.parent_path() / (name + ".next");
    p.previous = committed.parent_path() / (name + ".previous");
    return p;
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

bool write_marker(const fs::path& marker) {
    {
        FILE* f = nullptr;
#ifdef _WIN32
        if (_wfopen_s(&f, marker.c_str(), L"wb") != 0) return false;
#else
        f = std::fopen(marker.c_str(), "wb");
#endif
        if (!f) return false;
        std::fputs("complete\n", f);
        std::fclose(f);
    }
    return flush_file(marker);
}

}  // namespace

bool atomic_write_file(const fs::path& path, std::string_view contents) {
    std::error_code ec;
    if (!path.parent_path().empty()) fs::create_directories(path.parent_path(), ec);
    const fs::path temporary = fs::path(path.string() + ".tmp");
    {
        FILE* f = nullptr;
#ifdef _WIN32
        if (_wfopen_s(&f, temporary.c_str(), L"wb") != 0) return false;
#else
        f = std::fopen(temporary.c_str(), "wb");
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
    return true;
}

bool save_tree_copy(const fs::path& from, const fs::path& to, bool flush) {
    std::error_code ec;
    fs::remove_all(to, ec);
    fs::create_directories(to, ec);
    if (ec) return false;
    fs::copy(from, to, fs::copy_options::recursive | fs::copy_options::overwrite_existing, ec);
    if (ec) return false;
    if (flush)
        for (const auto& entry : fs::recursive_directory_iterator(to, ec))
            if (entry.is_regular_file(ec) && !flush_file(entry.path())) return false;
    return !ec;
}

bool save_tree_commit(const SaveTreePaths& p) {
    std::error_code ec;
    fs::remove_all(p.next, ec);
    fs::remove(p.marker(), ec);
    fs::remove_all(p.previous, ec);
    if (!fs::is_directory(p.work, ec) || !save_tree_copy(p.work, p.next, true) || !write_marker(p.marker())) {
        fs::remove_all(p.next, ec);
        fs::remove(p.marker(), ec);
        return false;
    }
    fs::rename(p.committed, p.previous, ec);  // the swap: the old tree steps aside, the new one takes its name
    if (ec) {
        fs::remove_all(p.next, ec);
        fs::remove(p.marker(), ec);
        return false;
    }
    fs::rename(p.next, p.committed, ec);
    if (ec) {
        std::error_code undo;
        fs::rename(p.previous, p.committed, undo);
        fs::remove_all(p.next, undo);
        fs::remove(p.marker(), undo);
        return false;
    }
    fs::remove_all(p.previous, ec);
    fs::remove(p.marker(), ec);
    return true;
}

void save_tree_recover(const SaveTreePaths& p) {
    std::error_code ec;
    if (!fs::exists(p.committed, ec)) {
        if (fs::exists(p.next, ec) && fs::exists(p.marker(), ec)) fs::rename(p.next, p.committed, ec);       // the new save was whole: it takes its name
        else if (fs::exists(p.previous, ec)) fs::rename(p.previous, p.committed, ec);                         // it was not: the old one comes back
    }
    fs::remove_all(p.next, ec);
    fs::remove(p.marker(), ec);
    fs::remove_all(p.previous, ec);
    fs::remove_all(p.work, ec);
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
