#pragma once
// The save data's commit (DESIGN.txt sections 3 and 8; bind_fs.cpp is the nn::fs side). The save is a directory tree that holds the files the game wrote as they were at its last
// Commit. While the game runs it works on a copy of that tree (`work`), and Commit makes the copy the committed tree so that a stop at any point leaves the old save or the new one,
// never half of one:
//
//   1. `work` is copied to `next` file by file and every file is flushed to the disk (FlushFileBuffers / fsync);
//   2. a marker file beside `next` (`<next>.complete`) says the copy is whole, and is flushed;
//   3. `committed` is renamed to `previous`, then `next` to `committed` (a directory rename is atomic on the file systems the game runs on);
//   4. `previous` and the marker are removed.
//
// Windows refuses step 3 while another program has a file of the save open or the save folder as its working folder. Each step is tried for a moment; when the renames still fail the marker is
// rewritten to say so and the files of `next` go into `committed` one at a time, each by an atomic rename. `next` and that marker stay until all of them are there, so a commit that is stopped or
// refused half-way goes on at the next commit or start, and until then `next` is the newest save (save_tree_latest). A commit fails only when a file it has to replace stays locked.
//
// At the next start save_tree_recover() looks at what a stop left: with `committed` there, whatever else is left over is stale and removed (the commit never reached its renames, or it
// finished), except a `next` whose files are being put in place, which is finished first; with `committed` missing, a `next` with its marker is the new save, whole, and takes the name (the stop came between the two renames), and without a marker `previous`
// is put back. Runs keep their tree in data/local/runs/save (the run's own copy of a console save: `run --save`), play keeps the player's in data/user/save.

#include <functional>
#include <map>
#include <memory>
#include <string_view>

#include "common/file.h"

namespace ttyd {

inline constexpr u64 kSaveBlock = 16 * 1024;  // the console counts save space and journal usage in blocks

struct SaveTreePaths {
    fs::path committed, work, next, previous;
    fs::path marker() const;   // <next>.complete
    fs::path scratch() const;  // <next>.file: one file on its way into `committed`
};
// The four paths beside each other for a committed tree at `committed`: <name>, <name>.work, <name>.next, <name>.previous.
SaveTreePaths save_tree_paths(const fs::path& committed);
// Where the player's save lives: data/user/save under the user data folder (data/user).
fs::path save_tree_user_dir(const fs::path& data_user);

// A file whose new contents replace the old ones atomically: written to `<path>.tmp`, flushed, then renamed over `path`. A stop leaves the old file whole (and maybe a stale
// `.tmp`, which the next write replaces). A directory sync failure after replacement reports failure even though the new file is visible.
bool atomic_write_file(const fs::path& path, std::string_view contents);

// Replaces `to` with a copy of `from`; with `flush` every copied file is flushed to the disk. Never throws (it runs on guest threads); false on any failure.
bool save_tree_copy(const fs::path& from, const fs::path& to, bool flush);
// The commit above. Returns true once the save is published and its directory synced; what could not be tidied up after that is left for the next commit or start. It can wait a few seconds for
// another program: never call it from the game's main, render or audio thread.
bool save_tree_commit(const SaveTreePaths& paths);
// The folder with the newest whole save: `committed`, or `next` while a commit is still being put in place. What a mount copies.
fs::path save_tree_latest(const SaveTreePaths& paths);
// How many of the game's commits have failed since the process started (bind_fs.cpp counts them; any thread may ask). The game shows no sign of a failed commit.
u64 save_commit_failures();
// What a start does about a stop in the middle of a commit (see above), and then removes the work tree and the leftovers. Never throws.
bool save_tree_recover(const SaveTreePaths& paths);
// Create a first save and persist newly created directory entries.
bool save_tree_prepare(const fs::path& committed);
bool save_tree_install(const SaveTreePaths& paths, const fs::path& source);
bool save_import_disjoint(const fs::path& source, const SaveTreePaths& paths);
bool save_path_is_plain(const fs::path& path);
#ifdef _WIN32
std::shared_ptr<void> hold_save_directory(const fs::path& path);
#endif

// Read the selected files once, before asking for confirmation. Even a removable
// drive can then be disconnected without changing what the player approved.
class SwitchSave {
public:
    SwitchSave(const fs::path& source, const SaveTreePaths& destination, u64 capacity);
    size_t data_files() const { return files_.size() - 1; }  // exclude cf.bin
    // The caller serializes this with game commits. Throws Failure on error.
    void install(const SaveTreePaths& destination) const;

private:
    std::map<std::string, std::vector<u8>> files_;
};

// The self-test (ttyd-tool selftest): a save and a load, a stop at each point of a commit, a commit that fails.
void save_tree_selftest(const std::function<void(std::string_view, bool)>& check);

}  // namespace ttyd
