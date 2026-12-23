// nn::fs: the game's files. Two file systems are native, and the SDK's own code serves every other mount.
//
//   contents  the game's RomFS, read-only, from the verified files in data/local/romfs (knowledge/romfs_index.tsv is the index).
//             Files are read positionally from the host file; nothing is loaded whole. The names, sizes and error codes are the
//             console's: paths are "contents:/dir/name", directories list their sub-directories and then their files, in the order of the
//             image's own sibling lists (extract recorded it in romfs_index.tsv).
//   save      the user's save data in a per-run directory, in the console's layout (the files the game writes, as files). Writes
//             go to a working tree; Commit builds a new tree and swaps it in with renames, so a crash leaves the old or the new save,
//             never half of one. The size and the journal size are the control data's (4 MiB each); a write that would not fit
//             fails with the console's "usable space not enough".
//
// Mount names are the game's (main 0x303154 mounts "contents", 0x93c154 mounts "save" with MountSaveData and the user's id, and the
// game mounts a RAM disk named "cache" with nn::fs::MountRamDisk). The RAM disk is an SDK-side file system on a buffer the game
// supplies (nn::fs::RamDiskFileSystem, sdk 0xcf0f0 builds it and registers it with nn::fs::fsa::Register), so it stays translated:
// MountRamDisk, GetRamDiskBufferSize, SetAllocator, SetPriorityOnCurrentThread and EnableGlobalFileDataCache are not bound at all,
// and the only IPC they reached was the access-log check (nn::fs::detail::IsEnabledAccessLog asks the file system proxy for the
// global access-log mode, sdk 0xe0fb0), which is bound below. The other 22 functions are wrappers: a path or handle that belongs to
// "contents" or "save" is served here, anything else runs the translated original (TTYD_CALL_ORIGINAL), which finds the SDK's own
// mounts. Native handles carry a tag in their upper 32 bits; the SDK's handles are guest heap pointers.
//
// Layouts (evidence: main 0x3066c0 reads DirectoryEntry with a 784-byte stride; the SDK's function bodies check the rest):
//   FileHandle, DirectoryHandle   one pointer, passed by value in x0
//   DirectoryEntry                char name[0x301]; pad[3]; s8 type (Directory 0, File 1) at 0x304; pad[3]; s64 fileSize at 0x308; 0x310 bytes
//   OpenMode flags                Read 1, Write 2, AllowAppend 4;  OpenDirectoryMode: Directory 1, File 2, All 3
//   WriteOption                   { s32 flags }, Flush = 1
// Results are nn::fs's (module 2): the numbers below are the ones the game compares (main 0x93c248: 514 = 0x202 PathNotFound,
// main 0x93c228: 1026 = 0x402 PathAlreadyExists), the ones the SDK's CheckMountName returns (sdk 0x9b3a0) and the console's list.
// No mount name is cached: the table is one small map under one lock. The data path of a read is lock-free past the handle lookup.

#include <algorithm>
#include <atomic>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <print>
#include <set>
#include <unordered_map>

#ifdef _WIN32
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include "cpu/arena.h"
#include "diagnostics/perf.h"
#include "system/bindings.h"
#include "system/kernel.h"
#include "system/native.h"
#include "system/platform_config.h"
#include "system/platform_state.h"
#include "system/save_tree.h"

namespace ttyd {

namespace {

// ---- results -----------------------------------------------------------------------------------------------------------------
constexpr u32 fs_result(u32 description) { return result::make(2, description); }
constexpr u32 kPathNotFound = fs_result(1), kPathAlreadyExists = fs_result(2);
constexpr u32 kUsableSpaceNotEnough = fs_result(34);  // not verified against the console (the range is 30 to 45; 34 to 38 are the console's own storage)
constexpr u32 kMountNameAlreadyExists = fs_result(60);
constexpr u32 kTargetNotFound = fs_result(1002);
constexpr u32 kOutOfRange = fs_result(3005);
constexpr u32 kInvalidPathFormat = fs_result(6005), kDirectoryUnobtainable = fs_result(6006);
constexpr u32 kInvalidOffset = fs_result(6061), kInvalidSize = fs_result(6062), kNullptrArgument = fs_result(6063), kInvalidMountName = fs_result(6065);
constexpr u32 kInvalidOpenMode = fs_result(6072);
constexpr u32 kFileExtensionWithoutOpenModeAllowAppend = fs_result(6201), kReadNotPermitted = fs_result(6202), kWriteNotPermitted = fs_result(6203);
constexpr u32 kUnsupportedWriteForRomFsFileSystem = fs_result(6364);  // RomFsFileSystem's DoCreateFile, DoDeleteFile and DoCreateDirectory, sdk 0xe48f4 to 0xe4910

constexpr s32 kOpenRead = 1, kOpenWrite = 2, kOpenAppend = 4;
constexpr s32 kEntryDirectory = 0, kEntryFile = 1;
constexpr u64 kEntrySize = 0x310, kNameMax = 0x300;
constexpr u64 kFileTag = 0xF11E0001ull << 32, kDirTag = 0xF11E0002ull << 32, kTagMask = 0xFFFFFFFFull << 32;

// ---- a read-write host file ----------------------------------------------------------------------------------------------
class HostFile {
public:
    ~HostFile() { close(); }
    bool open(const fs::path& path, bool write, bool create = false) {
        close();
#ifdef _WIN32
        handle_ = CreateFileW(path.c_str(), GENERIC_READ | (write ? GENERIC_WRITE : 0), FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
                              create ? CREATE_NEW : OPEN_EXISTING, FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
        if (handle_ == INVALID_HANDLE_VALUE) return false;
        BY_HANDLE_FILE_INFORMATION info{};
        if (!GetFileInformationByHandle(handle_, &info) || (info.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) || GetFileType(handle_) != FILE_TYPE_DISK) {
            close();
            return false;
        }
        return true;
#else
        fd_ = ::open(path.c_str(), (write ? O_RDWR : O_RDONLY) | O_NOFOLLOW | (create ? O_CREAT | O_EXCL : 0), 0600);
        return fd_ >= 0;
#endif
    }
    void close() {
#ifdef _WIN32
        if (handle_ != INVALID_HANDLE_VALUE) CloseHandle(handle_);
        handle_ = INVALID_HANDLE_VALUE;
#else
        if (fd_ >= 0) ::close(fd_);
        fd_ = -1;
#endif
    }
    u64 size() const {
#ifdef _WIN32
        LARGE_INTEGER n{};
        return GetFileSizeEx(handle_, &n) ? static_cast<u64>(n.QuadPart) : 0;
#else
        struct stat st {};
        return fstat(fd_, &st) == 0 ? static_cast<u64>(st.st_size) : 0;
#endif
    }
    bool read(u64 offset, u8* out, u64 count) const {
#ifdef _WIN32
        while (count) {
            OVERLAPPED ov{};
            ov.Offset = static_cast<DWORD>(offset);
            ov.OffsetHigh = static_cast<DWORD>(offset >> 32);
            DWORD got = 0;
            if (!ReadFile(handle_, out, static_cast<DWORD>(std::min<u64>(count, 1u << 30)), &got, &ov) || got == 0) return false;
            out += got, offset += got, count -= got;
        }
        return true;
#else
        while (count) {
            const ssize_t got = pread(fd_, out, count, static_cast<off_t>(offset));
            if (got <= 0) return false;
            out += got, offset += static_cast<u64>(got), count -= static_cast<u64>(got);
        }
        return true;
#endif
    }
    bool write(u64 offset, const u8* data, u64 count, u64& written) const {
#ifdef _WIN32
        while (count) {
            OVERLAPPED ov{};
            ov.Offset = static_cast<DWORD>(offset);
            ov.OffsetHigh = static_cast<DWORD>(offset >> 32);
            DWORD put = 0;
            if (!WriteFile(handle_, data, static_cast<DWORD>(std::min<u64>(count, 1u << 30)), &put, &ov) || put == 0) return false;
            written += put;
            data += put, offset += put, count -= put;
        }
        return true;
#else
        while (count) {
            const ssize_t put = pwrite(fd_, data, count, static_cast<off_t>(offset));
            if (put <= 0) return false;
            written += put;
            data += put, offset += static_cast<u64>(put), count -= static_cast<u64>(put);
        }
        return true;
#endif
    }
    bool resize(u64 size) const {
#ifdef _WIN32
        LARGE_INTEGER to{};
        to.QuadPart = static_cast<LONGLONG>(size);
        return SetFilePointerEx(handle_, to, nullptr, FILE_BEGIN) && SetEndOfFile(handle_);
#else
        return ftruncate(fd_, static_cast<off_t>(size)) == 0;
#endif
    }
    bool flush() const {
#ifdef _WIN32
        return FlushFileBuffers(handle_) != 0;
#else
        return fsync(fd_) == 0;
#endif
    }

private:
#ifdef _WIN32
    HANDLE handle_ = INVALID_HANDLE_VALUE;
#else
    int fd_ = -1;
#endif
};

// ---- the RomFS -----------------------------------------------------------------------------------------------------------------
struct RomDir {
    std::vector<std::string> dirs, files;  // names, sorted by byte
};

struct Rom {
    bool loaded = false;
    fs::path root;
    std::unordered_map<std::string, u64> files;  // path below the root -> size
    std::unordered_map<std::string, fs::path> overrides;
    size_t added = 0, mod_opens = 0;
    std::map<std::string, RomDir> dirs;          // "" is the root
    u64 cache_size = 0;                          // nn::fs::QueryMountRomCacheSize
} g_rom;

// The number after "key": in the JSON text (the files knowledge/ holds are written by our own JsonWriter, one key per line).
u64 json_number(std::string_view text, std::string_view key, const fs::path& file) {
    const std::string quoted = "\"" + std::string(key) + "\"";
    const size_t at = text.find(quoted);
    if (at == std::string_view::npos) fail("{} has no {}: run ttyd-tool extract again", display(file), key);
    size_t i = text.find(':', at) + 1;
    while (i < text.size() && text[i] == ' ') ++i;
    u64 value = 0;
    for (; i < text.size() && text[i] >= '0' && text[i] <= '9'; ++i) value = value * 10 + static_cast<u64>(text[i] - '0');
    return value;
}

// Reads the index (knowledge/romfs_index.tsv: path, size, sha256, source, kind, order). Each directory's listing is the order
// column's: the order of the image's own sibling lists, child directories first, then files (ttyd-tool extract recorded it).
// The size nn::fs::QueryMountRomCacheSize reports is the SDK's formula over the image header's four table sizes
// (RomFsFileSystem::GetRequiredWorkingMemorySize, sdk 0xe3f68: the sizes at header offsets 0x10, 0x20, 0x30 and 0x40 added up and
// rounded up to 8), which extract recorded in knowledge/supported_target.json (romfs summary).
void load_rom(const PlatformConfig& config) {
    const std::vector<u8> bytes = read_file(config.romfs_index);
    const std::string_view text(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    g_rom.root = config.romfs_root;
    g_rom.dirs[""];
    struct Child {
        u64 order;
        std::string name;
        bool directory;
    };
    std::map<std::string, std::vector<Child>> children;  // directory path -> its children, in file order
    size_t start = text.find('\n') + 1;                    // the header row
    while (start < text.size()) {
        size_t end = text.find('\n', start);
        if (end == std::string_view::npos) end = text.size();
        const std::string_view line = text.substr(start, end - start);
        start = end + 1;
        if (line.empty()) continue;
        std::string_view column[6];
        size_t from = 0;
        for (std::string_view& field : column) {
            const size_t tab = line.find('\t', from);
            field = line.substr(from, tab == std::string_view::npos ? std::string_view::npos : tab - from);
            from = tab == std::string_view::npos ? line.size() : tab + 1;
        }
        if (column[0].empty() || column[4].empty() || column[5].empty()) fail("{}: a row without its kind and order: run ttyd-tool extract again", display(config.romfs_index));
        const std::string path(column[0]);
        const bool directory = column[4] == "directory";
        u64 order = 0, size = 0;
        for (const char ch : column[5]) order = order * 10 + static_cast<u64>(ch - '0');
        if (!directory)
            for (const char ch : column[1]) size = size * 10 + static_cast<u64>(ch - '0');
        const size_t slash = path.rfind('/');
        const std::string parent = slash == std::string::npos ? "" : path.substr(0, slash);
        children[parent].push_back({order, slash == std::string::npos ? path : path.substr(slash + 1), directory});
        if (directory) g_rom.dirs[path];
        else g_rom.files[path] = size;
    }
    for (auto& [path, list] : children) {
        std::sort(list.begin(), list.end(), [](const Child& a, const Child& b) { return a.order < b.order; });
        RomDir& node = g_rom.dirs.at(path);
        for (const Child& child : list) (child.directory ? node.dirs : node.files).push_back(child.name);
    }
    // Keep the original sibling order for existing entries. New entries follow in package-relative path order.
    for (const auto& [path, source] : config.mods.files) {
        std::string parent;
        size_t start_name = 0;
        for (;;) {
            const auto slash = path.find('/', start_name);
            if (slash == std::string::npos) break;
            const auto dir = path.substr(0, slash);
            if (g_rom.files.contains(dir)) fail("Mod directory conflicts with RomFS file {}", dir);
            if (g_rom.dirs.try_emplace(dir).second) g_rom.dirs.at(parent).dirs.push_back(path.substr(start_name, slash - start_name));
            parent = dir;
            start_name = slash + 1;
        }
        if (g_rom.dirs.contains(path)) fail("Mod file conflicts with RomFS directory {}", path);
        if (g_rom.files.insert_or_assign(path, fs::file_size(source)).second) {
            g_rom.dirs.at(parent).files.push_back(path.substr(start_name));
            ++g_rom.added;
        }
        g_rom.overrides.emplace(path, source);
    }
    const std::vector<u8> target = read_file(config.supported_target);
    const std::string_view json(reinterpret_cast<const char*>(target.data()), target.size());
    const u64 total = json_number(json, "directory_hash_table_size", config.supported_target) + json_number(json, "directory_meta_table_size", config.supported_target) +
                      json_number(json, "file_hash_table_size", config.supported_target) + json_number(json, "file_meta_table_size", config.supported_target);
    g_rom.cache_size = (total + 7) & ~u64{7};
    g_rom.loaded = true;
}

// ---- mounts, paths and handles -------------------------------------------------------------------------------------------------
enum class Kind : u8 { Rom, Save };

struct Mount {
    std::string name;
    Kind kind;
    bool active = true;  // protected by g_fs.lock
};

struct Path {
    std::shared_ptr<Mount> mount;
    std::string rel;
#ifdef _WIN32
    std::vector<std::shared_ptr<void>> directories;  // keep checked directories in place through the operation
#endif

};

struct File {
    std::shared_ptr<Mount> mount;
    s32 mode = 0;
    std::string rel;
    std::unique_ptr<InputFile> rom;
    HostFile host;
    std::mutex lock;  // one writer or reader at a time on a save file's size and contents
};

struct DirEntry {
    std::string name;
    bool directory;
    u64 size;
};

struct Directory {
    std::shared_ptr<Mount> mount;
    std::vector<DirEntry> entries;
    u64 next = 0;
};

struct Save {
    fs::path committed, work, next, previous;
    u64 size = 0, journal = 0;
    bool mounted = false, replaced = false;
    bool changed = false;  // the working tree differs from the committed one
    std::set<std::pair<std::string, u64>> dirty;  // (file, block) pairs written since the last commit: the journal's contents
    u64 commits = 0;
    u64 bytes_written = 0;
};

struct Fs {
    std::mutex save_lock;  // held through every change of the save's trees, which can take seconds when another program is in the way; taken before `lock`, so that the game's other threads go on opening files
    std::mutex lock;
    std::map<std::string, std::shared_ptr<Mount>> mounts;
    std::vector<std::shared_ptr<File>> files;
    std::vector<std::shared_ptr<Directory>> dirs;
    Save save;
    std::atomic<u64> reads{0}, read_bytes{0}, opens{0}, forwarded{0};
} g_fs;

bool valid_mount_name(const char* name, size_t length) {
    if (length == 0 || length > 15 || name[0] == '@') return false;
    for (size_t i = 0; i < length; ++i)
        if (name[i] == ':' || name[i] == '/' || name[i] == '\\') return false;
    return true;
}

std::shared_ptr<Mount> find_mount(std::string_view name) {
    std::lock_guard lock(g_fs.lock);
    const auto it = g_fs.mounts.find(std::string(name));
    return it == g_fs.mounts.end() ? nullptr : it->second;
}

bool valid_save_component(std::string_view name) {
    if (name.find_first_of("\\:") != name.npos) return false;
#ifdef _WIN32
    if (name.ends_with('.') || name.ends_with(' ') || name.find_first_of("<>\"|?*") != name.npos) return false;
    const auto path = utf8_path(name);
    const auto& native = path.native();
    using DeviceName = ULONG (WINAPI*)(PCWSTR);
    static const auto device = reinterpret_cast<DeviceName>(GetProcAddress(GetModuleHandleW(L"ntdll.dll"), "RtlIsDosDeviceName_U"));
    return device && !device(native.c_str());
#else
    return true;
#endif
}

// Hold directory handles without write/delete sharing so checked ancestors cannot be redirected during use.
bool guard_save_path(Path& path) {
    fs::path host = g_fs.save.work;
    const fs::path relative = utf8_path(path.rel);
    auto part = relative.begin();
    for (;;) {
        if (!save_path_is_plain(host)) return false;
#ifdef _WIN32
        const DWORD attr = GetFileAttributesW(host.c_str());
        if (attr != INVALID_FILE_ATTRIBUTES && (attr & FILE_ATTRIBUTE_DIRECTORY)) {
            auto dir = hold_save_directory(host);
            if (!dir) return false;
            path.directories.push_back(std::move(dir));
        } else if (part != relative.end()) return false;
#endif
        if (part == relative.end()) return true;
        host /= *part++;
    }
}

// "name:/dir/file" -> the mount (null when the name is not a native mount: the SDK's own mounts serve it) and the normalised path.
// Returns a result: success, or what the SDK's FindFileSystem would say about a malformed path.
u32 parse_path(const char* text, Path& out) {
    if (!text) return kNullptrArgument;
    const char* colon = std::strchr(text, ':');
    if (!colon) return kInvalidMountName;  // (sdk 0x9b1fc)
    if (!valid_mount_name(text, static_cast<size_t>(colon - text))) return kInvalidMountName;
    if (colon[1] != '/') return kInvalidPathFormat;
    out.mount = find_mount(std::string_view(text, static_cast<size_t>(colon - text)));
    // Normalise: drop empty and "." components, resolve "..", refuse to climb above the root.
    std::vector<std::string> parts;
    for (const char* p = colon + 1; *p;) {
        while (*p == '/') ++p;
        const char* q = p;
        while (*q && *q != '/') ++q;
        const std::string_view part(p, static_cast<size_t>(q - p));
        if (part == "..") {
            if (parts.empty()) return kDirectoryUnobtainable;
            parts.pop_back();
        } else if (!part.empty() && part != ".") {
            if (out.mount && out.mount->kind == Kind::Save && !valid_save_component(part)) return kInvalidPathFormat;
            parts.emplace_back(part);
        }
        p = q;
    }
    out.rel.clear();
    for (const std::string& part : parts) out.rel += (out.rel.empty() ? "" : "/") + part;
    if (out.mount && out.mount->kind == Kind::Save && !guard_save_path(out)) return kPathNotFound;
    return result::kSuccess;
}

// The save tree's lock for an operation on `mount`; nothing for the RomFS.
std::unique_lock<std::mutex> hold_save(const Mount& mount) { return mount.kind == Kind::Save ? std::unique_lock(g_fs.save_lock) : std::unique_lock<std::mutex>(); }

std::shared_ptr<File> file_of(u64 handle) {
    if ((handle & kTagMask) != kFileTag) return nullptr;
    std::lock_guard lock(g_fs.lock);
    const u64 index = handle & 0xFFFFFFFF;
    return index < g_fs.files.size() ? g_fs.files[index] : nullptr;
}

std::shared_ptr<Directory> dir_of(u64 handle) {
    if ((handle & kTagMask) != kDirTag) return nullptr;
    std::lock_guard lock(g_fs.lock);
    const u64 index = handle & 0xFFFFFFFF;
    return index < g_fs.dirs.size() ? g_fs.dirs[index] : nullptr;
}

template <class T>
u64 add_handle(std::vector<std::shared_ptr<T>>& table, std::shared_ptr<T> object, u64 tag) {  // g_fs.lock held
    for (size_t i = 0; i < table.size(); ++i)
        if (!table[i]) {
            table[i] = std::move(object);
            return tag | i;
        }
    table.push_back(std::move(object));
    return tag | (table.size() - 1);
}

// ---- the save tree ----------------------------------------------------------------------------------------------------------------
fs::path save_path(const std::string& rel) { return rel.empty() ? g_fs.save.work : g_fs.save.work / utf8_path(rel); }

u64 save_used_blocks() {
    u64 blocks = 0;
    std::error_code ec;
    for (fs::recursive_directory_iterator it(g_fs.save.work, ec), end; !ec && it != end; it.increment(ec)) {
        if (!save_path_is_plain(it->path())) {
            it.disable_recursion_pending();
            continue;
        }
        if (it->is_regular_file(ec)) blocks += (fs::file_size(it->path(), ec) + kSaveBlock - 1) / kSaveBlock;  // not the entry's own size: a folder's listing has the old one while the file is open
    }
    return blocks;
}

// A write of `count` bytes at `offset` touches these blocks of the file; they must fit in the journal until the next commit.
using DirtyBlocks = decltype(Save::dirty);
bool journal_blocks(DirtyBlocks& next, const std::string& rel, u64 offset, u64 count) {
    next = g_fs.save.dirty;
    if (count == 0) return true;
    if ((count - 1) / kSaveBlock >= g_fs.save.journal / kSaveBlock) return false;
    for (u64 block = offset / kSaveBlock; block <= (offset + count - 1) / kSaveBlock; ++block) next.emplace(rel, block);
    if (next.size() * kSaveBlock > g_fs.save.journal) return false;
    return true;
}

std::atomic<u64> g_commit_failures{0};

// A commit that failed. The game does not look at the result (main 0x9f9c24) and tells the player that it saved, so this is counted for the window to show (save_commit_failures) and noted here.
u32 commit_failed(u32 result) {
    ++g_commit_failures;
    std::println(stderr, "fs: the game's save could not be written to {}: another program may have its files open", display(g_fs.save.committed));
    return result;
}

std::vector<DirEntry> list_directory(const Path& path, s32 mode) {
    std::vector<DirEntry> out;
    const bool want_dirs = mode & 1, want_files = mode & 2;
    if (path.mount->kind == Kind::Rom) {
        const RomDir& node = g_rom.dirs.at(path.rel);
        if (want_dirs)
            for (const std::string& name : node.dirs) out.push_back({name, true, 0});
        if (want_files)
            for (const std::string& name : node.files) out.push_back({name, false, g_rom.files.at(path.rel.empty() ? name : path.rel + "/" + name)});
        return out;
    }
    std::vector<DirEntry> dirs, files;
    std::error_code ec;
    for (fs::directory_iterator it(save_path(path.rel), ec), end; !ec && it != end; it.increment(ec)) {
        const auto& entry = *it;
        if (!save_path_is_plain(entry.path())) continue;
        const std::string name = display(entry.path().filename());
        if (entry.is_directory(ec)) dirs.push_back({name, true, 0});
        else files.push_back({name, false, fs::file_size(entry.path(), ec)});
    }
    const auto by_name = [](const DirEntry& a, const DirEntry& b) { return a.name < b.name; };
    std::sort(dirs.begin(), dirs.end(), by_name);
    std::sort(files.begin(), files.end(), by_name);
    if (want_dirs) out.insert(out.end(), dirs.begin(), dirs.end());
    if (want_files) out.insert(out.end(), files.begin(), files.end());
    return out;
}

// What the path is: 0 nothing, 1 directory, 2 file; and for a file its size.
int entry_kind(const Path& path, u64* size = nullptr) {
    if (!path.mount->active) return 0;
    if (path.mount->kind == Kind::Rom) {
        if (g_rom.dirs.contains(path.rel)) return 1;
        const auto it = g_rom.files.find(path.rel);
        if (it == g_rom.files.end()) return 0;
        if (size) *size = it->second;
        return 2;
    }
    std::error_code ec;
    const fs::path host = save_path(path.rel);
    if (fs::is_directory(host, ec)) return 1;
    if (!fs::is_regular_file(host, ec)) return 0;
    if (size) *size = fs::file_size(host, ec);
    return 2;
}

bool parent_is_directory(const Path& path) {
    const size_t slash = path.rel.rfind('/');
    Path parent;
    parent.mount = path.mount;
    parent.rel = slash == std::string::npos ? std::string() : path.rel.substr(0, slash);
    return entry_kind(parent) == 1;
}

}  // namespace

u64 save_commit_failures() { return g_commit_failures.load(); }

// ---- start and report -----------------------------------------------------------------------------------------------------------------
void fs_start(const PlatformConfig& config) {
    load_rom(config);
    Save& save = g_fs.save;
    const SaveTreePaths tree = save_tree_paths(config.save_dir);
    save.committed = tree.committed;
    save.work = tree.work;
    save.next = tree.next;
    save.previous = tree.previous;
    save.size = config.control.user_save_size;
    save.journal = config.control.user_save_journal_size;
    if (!config.save_import.empty() && !save_import_disjoint(config.save_import, tree))
        fail("save import is unavailable or overlaps the destination");
    if (!save_tree_recover(tree)) fail("cannot recover the committed save in {}", display(save.committed));
    if (!config.save_import.empty() && !save_tree_install(tree, config.save_import))
        fail("cannot import the save data from {}", display(config.save_import));
    if (!save_tree_prepare(save.committed)) fail("cannot prepare the committed save directory: {}", display(save.committed));
}

void fs_import_switch_save(const SwitchSave& incoming) {
    // Serialize the backup and publication with Commit. A late commit from
    // this session must never publish the old working copy over the import.
    std::lock_guard save_lock(g_fs.save_lock);
    Save& save = g_fs.save;
    if (save.replaced || save.committed.empty()) fail("The save folder is unavailable.");
    incoming.install(save_tree_paths(save.committed));
    std::lock_guard lock(g_fs.lock);
    save.replaced = true;
}

void fs_report(JsonWriter& json) {
    std::lock_guard lock(g_fs.lock);
    json.key("fs").begin_object();
    json.field("romfs_files", g_rom.files.size()).field("romfs_directories", g_rom.dirs.size()).field("mount_rom_cache_size", g_rom.cache_size);
    const auto& mods = platform_config().mods;
    json.field("mod_files", g_rom.overrides.size()).field("mod_added", g_rom.added).field("mod_opens", g_rom.mod_opens);
    json.field("mod_ips", mods.ips).field("mod_cheats", mods.cheats).field("mod_writes", mods.writes.size());
    json.field("mod_executable", mods.initialize != nullptr);
    json.key("mounts").begin_array();
    for (const auto& [name, mount] : g_fs.mounts) json.value(name + (mount->kind == Kind::Rom ? " (RomFS)" : " (save data)"));
    json.end_array();
    u64 open_files = 0;
    for (const auto& f : g_fs.files) open_files += f != nullptr;
    json.field("open_native_files", open_files).field("native_opens", g_fs.opens.load()).field("native_reads", g_fs.reads.load()).field("native_bytes_read", g_fs.read_bytes.load());
    json.field("calls_run_by_the_translated_original", g_fs.forwarded.load());
    json.key("save").begin_object().field("directory", display(g_fs.save.committed)).field("size", g_fs.save.size).field("journal_size", g_fs.save.journal);
    json.field("mounted", g_fs.save.mounted).field("commits", g_fs.save.commits).field("failed_commits", save_commit_failures()).field("bytes_written", g_fs.save.bytes_written).field("journal_blocks_in_use", g_fs.save.dirty.size());
    json.end_object().end_object();
}

}  // namespace ttyd

// ---------------------------------------------------------------------------------------------------------------------------------------

using namespace ttyd;

// Runs the translated original with the registers the call came with, and leaves the native function.
#define FORWARD(symbol)                    \
    do {                                   \
        TTYD_CALL_ORIGINAL(c, symbol);     \
        return;                            \
    } while (0)

// nn::fs::detail::IsEnabledAccessLog(unsigned target): the SDK's fs functions log their calls when the application and the console
// both ask for it; the console's global access-log mode is read from the file system proxy (sdk 0xe0fb0, command 1005). A retail
// console has no log destination and the mode is 0, so the answer is no.
TTYD_NATIVE(_ZN2nn2fs6detail18IsEnabledAccessLogEj) { set_result(c, 0); }

// nn::Result QueryMountRomCacheSize(size_t*)
TTYD_NATIVE(_ZN2nn2fs22QueryMountRomCacheSizeEPm) {
    if (!arg(c, 0)) return set_result(c, kNullptrArgument);
    *arg_ptr<u64>(c, 0) = g_rom.cache_size;
    set_result(c, 0);
}

// nn::Result MountRom(const char* name, void* cache, size_t cacheSize): the cache is the SDK's own working memory for parsing the
// image; the index is parsed already, so the buffer is not touched.
TTYD_NATIVE(_ZN2nn2fs8MountRomEPKcPvm) {
    const char* name = arg_ptr<const char>(c, 0);
    if (!name) return set_result(c, kNullptrArgument);
    if (!valid_mount_name(name, std::strlen(name))) return set_result(c, kInvalidMountName);
    std::lock_guard lock(g_fs.lock);
    if (g_fs.mounts.contains(name)) return set_result(c, kMountNameAlreadyExists);
    g_fs.mounts[name] = std::make_shared<Mount>(Mount{name, Kind::Rom});
    set_result(c, 0);
}

// nn::Result MountSaveData(const char* name, const account::Uid& user): the user's save data, created by the console at launch from the
// control data (UserAccountSaveDataSize and journal size); the game never creates it (it imports no CreateSaveData).
TTYD_NATIVE(_ZN2nn2fs13MountSaveDataEPKcRKNS_7account3UidE) {
    const char* name = arg_ptr<const char>(c, 0);
    const u64* uid = arg_ptr<const u64>(c, 1);
    if (!name || !uid) return set_result(c, kNullptrArgument);
    if (!valid_mount_name(name, std::strlen(name))) return set_result(c, kInvalidMountName);
    const PlatformConfig& config = platform_config();
    if (uid[0] != config.user_id[0] || uid[1] != config.user_id[1]) return set_result(c, kTargetNotFound);  // no save data for that user
    std::lock_guard save_lock(g_fs.save_lock);
    Save& save = g_fs.save;
    const auto taken = [&] {
        std::lock_guard lock(g_fs.lock);
        return g_fs.mounts.contains(name);
    };
    if (taken()) return set_result(c, kMountNameAlreadyExists);
    // The working tree starts as the committed one. The game ends itself on any error here (main 0x93c194), so a commit that lost both its folder names is recovered first. An imported save (`replaced`)
    // is mounted like any other: the jobs the game still had run to their end, and Commit drops what they write.
    if (!save.mounted) {
        std::error_code ec;
        const SaveTreePaths tree{save.committed, save.work, save.next, save.previous};
        if (!fs::is_directory(save.committed, ec) && !save_tree_recover(tree)) return set_result(c, kTargetNotFound);
        if (!save_tree_copy(save_tree_latest(tree), save.work, false)) return set_result(c, kTargetNotFound);
    }
    std::lock_guard lock(g_fs.lock);
    if (!g_fs.mounts.try_emplace(name, std::make_shared<Mount>(Mount{name, Kind::Save})).second) return set_result(c, kMountNameAlreadyExists);
    if (!save.mounted) {
        save.mounted = true;
        save.changed = false;
        save.dirty.clear();
    }
    set_result(c, 0);
}

// void Unmount(const char* name)
TTYD_NATIVE(_ZN2nn2fs7UnmountEPKc) {
    const char* name = arg_ptr<const char>(c, 0);
    if (name) {
        const std::shared_ptr<Mount> known = find_mount(name);
        const auto save_lock = known ? hold_save(*known) : std::unique_lock<std::mutex>();
        std::lock_guard lock(g_fs.lock);
        const auto it = g_fs.mounts.find(name);
        if (it != g_fs.mounts.end()) {
            const auto mount = it->second;
            g_fs.mounts.erase(it);
            mount->active = false;
            for (auto& file : g_fs.files)
                if (file && file->mount == mount) file.reset();
            for (auto& dir : g_fs.dirs)
                if (dir && dir->mount == mount) dir.reset();
            if (mount->kind == Kind::Save && std::none_of(g_fs.mounts.begin(), g_fs.mounts.end(), [](const auto& row) { return row.second->kind == Kind::Save; })) {

                g_fs.save.mounted = false;
                g_fs.save.dirty.clear();
            }
            return;
        }
    }
    ++g_fs.forwarded;
    TTYD_CALL_ORIGINAL(c, _ZN2nn2fs7UnmountEPKc);
}

// nn::Result Commit(const char* mountName): the working tree becomes the committed one, atomically.
TTYD_NATIVE(_ZN2nn2fs6CommitEPKc) {
    const char* name = arg_ptr<const char>(c, 0);
    const std::shared_ptr<Mount> mount = name ? find_mount(name) : nullptr;
    if (!mount) {
        ++g_fs.forwarded;
        FORWARD(_ZN2nn2fs6CommitEPKc);
    }
    if (mount->kind == Kind::Rom) return set_result(c, 0);  // nothing to commit
    std::lock_guard save_lock(g_fs.save_lock);
    Save& save = g_fs.save;
    bool changed;
    {
        std::lock_guard lock(g_fs.lock);
        if (!mount->active) return set_result(c, kTargetNotFound);
        if (save.replaced) return set_result(c, 0);  // an imported save took this one's place and the game is about to restart: what it still writes is dropped, as the player was told
        changed = save.changed;
        for (const auto& file : g_fs.files)
            if (file && file->mount->kind == Kind::Save && (file->mode & kOpenWrite) && !file->host.flush()) return set_result(c, commit_failed(kTargetNotFound));
    }
    // The working tree is copied and flushed, marked whole, and swapped in by two renames (save_tree.h): a stop at any point leaves the old save or the new one. The game commits after a load too: with
    // nothing written there is nothing to swap, unless an earlier commit is still being put in place. This runs on the game's SAVE_Task thread (main 0x93d0a0), without `lock`: it can wait seconds for
    // another program that has the save open.
    const SaveTreePaths tree{save.committed, save.work, save.next, save.previous};
    if ((changed || save_tree_latest(tree) != save.committed) && !save_tree_commit(tree)) return set_result(c, commit_failed(kUsableSpaceNotEnough));
    std::lock_guard lock(g_fs.lock);
    save.changed = false;
    save.dirty.clear();
    ++save.commits;
    set_result(c, 0);
}

// nn::Result GetFreeSpaceSize(s64* out, const char* mountName)
TTYD_NATIVE(_ZN2nn2fs16GetFreeSpaceSizeEPlPKc) {
    const char* name = arg_ptr<const char>(c, 1);
    const std::shared_ptr<Mount> mount = name ? find_mount(name) : nullptr;
    if (!mount) {
        ++g_fs.forwarded;
        FORWARD(_ZN2nn2fs16GetFreeSpaceSizeEPlPKc);
    }
    const auto save_lock = hold_save(*mount);
    std::lock_guard lock(g_fs.lock);
    if (!mount->active) return set_result(c, kTargetNotFound);
    s64 free_bytes = 0;
    if (mount->kind == Kind::Save) {
        const u64 used = save_used_blocks() * kSaveBlock;
        free_bytes = static_cast<s64>(g_fs.save.size > used ? g_fs.save.size - used : 0);
    }
    *arg_ptr<s64>(c, 0) = free_bytes;
    set_result(c, 0);
}

// nn::Result GetEntryType(DirectoryEntryType* out, const char* path)
TTYD_NATIVE(_ZN2nn2fs12GetEntryTypeEPNS0_18DirectoryEntryTypeEPKc) {
    Path path;
    const u32 r = parse_path(arg_ptr<const char>(c, 1), path);
    if (r != 0) return set_result(c, r);
    if (!path.mount) {
        ++g_fs.forwarded;
        FORWARD(_ZN2nn2fs12GetEntryTypeEPNS0_18DirectoryEntryTypeEPKc);
    }
    const auto save_lock = hold_save(*path.mount);
    std::lock_guard lock(g_fs.lock);
    const int kind = entry_kind(path);
    if (kind == 0) return set_result(c, kPathNotFound);
    *arg_ptr<s32>(c, 0) = kind == 1 ? kEntryDirectory : kEntryFile;
    set_result(c, 0);
}

// nn::Result CreateFile(const char* path, s64 size)
TTYD_NATIVE(_ZN2nn2fs10CreateFileEPKcl) {
    Path path;
    const u32 r = parse_path(arg_ptr<const char>(c, 0), path);
    if (r != 0) return set_result(c, r);
    if (!path.mount) {
        ++g_fs.forwarded;
        FORWARD(_ZN2nn2fs10CreateFileEPKcl);
    }
    const s64 size = static_cast<s64>(arg(c, 1));
    if (size < 0) return set_result(c, kInvalidSize);
    if (path.mount->kind == Kind::Rom) return set_result(c, kUnsupportedWriteForRomFsFileSystem);
    const auto save_lock = hold_save(*path.mount);
    std::lock_guard lock(g_fs.lock);
    if (path.rel.empty() || entry_kind(path) != 0) return set_result(c, kPathAlreadyExists);
    if (!parent_is_directory(path)) return set_result(c, kPathNotFound);
    DirtyBlocks next;
    const u64 blocks = (static_cast<u64>(size) + kSaveBlock - 1) / kSaveBlock;
    if ((save_used_blocks() + blocks) * kSaveBlock > g_fs.save.size || !journal_blocks(next, path.rel, 0, static_cast<u64>(size))) return set_result(c, kUsableSpaceNotEnough);
    HostFile file;
    if (!file.open(save_path(path.rel), true, true)) return set_result(c, kPathNotFound);
    if (!file.resize(static_cast<u64>(size))) {
        file.close();
        std::error_code ignored;
        fs::remove(save_path(path.rel), ignored);
        return set_result(c, kUsableSpaceNotEnough);
    }
    g_fs.save.dirty.swap(next);
    g_fs.save.changed = true;
    set_result(c, 0);
}

// nn::Result DeleteFile(const char* path)
TTYD_NATIVE(_ZN2nn2fs10DeleteFileEPKc) {
    Path path;
    const u32 r = parse_path(arg_ptr<const char>(c, 0), path);
    if (r != 0) return set_result(c, r);
    if (!path.mount) {
        ++g_fs.forwarded;
        FORWARD(_ZN2nn2fs10DeleteFileEPKc);
    }
    if (path.mount->kind == Kind::Rom) return set_result(c, kUnsupportedWriteForRomFsFileSystem);
    const auto save_lock = hold_save(*path.mount);
    std::lock_guard lock(g_fs.lock);
    if (entry_kind(path) != 2) return set_result(c, kPathNotFound);
    std::error_code ec;
    fs::remove(save_path(path.rel), ec);
    g_fs.save.changed = true;
    set_result(c, ec ? kTargetNotFound : 0);
}

// nn::Result CreateDirectory(const char* path)
TTYD_NATIVE(_ZN2nn2fs15CreateDirectoryEPKc) {
    Path path;
    const u32 r = parse_path(arg_ptr<const char>(c, 0), path);
    if (r != 0) return set_result(c, r);
    if (!path.mount) {
        ++g_fs.forwarded;
        FORWARD(_ZN2nn2fs15CreateDirectoryEPKc);
    }
    if (path.mount->kind == Kind::Rom) return set_result(c, kUnsupportedWriteForRomFsFileSystem);
    const auto save_lock = hold_save(*path.mount);
    std::lock_guard lock(g_fs.lock);
    if (path.rel.empty() || entry_kind(path) != 0) return set_result(c, kPathAlreadyExists);
    if (!parent_is_directory(path)) return set_result(c, kPathNotFound);
    std::error_code ec;
    fs::create_directory(save_path(path.rel), ec);
    g_fs.save.changed = true;
    set_result(c, ec ? kPathNotFound : 0);
}

// nn::Result OpenFile(FileHandle* out, const char* path, int mode)
TTYD_NATIVE(_ZN2nn2fs8OpenFileEPNS0_10FileHandleEPKci) {
    PerfScope zone(PerfZone::FsOpen);
    perf_count(PerfCounter::FsOpens);
    Path path;
    const u32 r = parse_path(arg_ptr<const char>(c, 1), path);
    if (r != 0) return set_result(c, r);
    if (!path.mount) {
        ++g_fs.forwarded;
        FORWARD(_ZN2nn2fs8OpenFileEPNS0_10FileHandleEPKci);
    }
    const s32 mode = static_cast<s32>(arg32(c, 2));
    if ((mode & ~7) != 0 || !(mode & (kOpenRead | kOpenWrite)) || ((mode & kOpenAppend) && !(mode & kOpenWrite))) return set_result(c, kInvalidOpenMode);
    auto file = std::make_shared<File>();
    file->mount = path.mount;
    file->mode = mode;
    file->rel = path.rel;
    {
        const auto save_lock = hold_save(*path.mount);
        std::lock_guard lock(g_fs.lock);
        u64 size = 0;
        if (entry_kind(path, &size) != 2) return set_result(c, kPathNotFound);
        if (path.mount->kind == Kind::Rom) {
            if (mode & kOpenWrite) return set_result(c, kInvalidOpenMode);  // RomFsFileSystem::DoOpenFile, sdk 0xe461c
            try {
                const auto mod = g_rom.overrides.find(path.rel);
                file->rom = std::make_unique<InputFile>(mod == g_rom.overrides.end() ? g_rom.root / utf8_path(path.rel) : mod->second);
                if (mod != g_rom.overrides.end()) ++g_rom.mod_opens;
            } catch (const std::exception&) {
                return set_result(c, kPathNotFound);
            }
        } else if (!file->host.open(save_path(path.rel), (mode & kOpenWrite) != 0)) {
            return set_result(c, kPathNotFound);
        }
        ++g_fs.opens;
        *arg_ptr<u64>(c, 0) = add_handle(g_fs.files, std::move(file), kFileTag);
    }
    set_result(c, 0);
}

namespace {

// Reads for both ReadFile overloads: `exact` is the overload that fails when the file is too short.
u32 read_native(const File& file, s64 offset, u8* out, u64 size, bool exact, u64* read) {
    PerfScope zone(PerfZone::FsRead);
    if (!(file.mode & kOpenRead)) return kReadNotPermitted;
    if (offset < 0) return kInvalidOffset;
    u64 length = 0;
    {
        if (file.rom) length = file.rom->size();
        else length = file.host.size();
    }
    const u64 start = static_cast<u64>(offset);
    if (start > length || (exact && size > length - start)) return kOutOfRange;  // past the end is an error for both, the end itself is not (sdk 0xe3af4)
    const u64 count = std::min(size, length - start);
    if (count) {
        // The operating system fills the guest's buffer, and a heap page the guest has not touched yet is still uncommitted (it commits
        // on the first access by guest code, which a kernel write is not): commit the pages first.
        arena_demand_touch(reinterpret_cast<u64>(out), count);
        if (file.rom) {
            try {
                file.rom->read(start, {out, count});
            } catch (const std::exception&) {
                return kOutOfRange;
            }
        } else if (!file.host.read(start, out, count)) {
            return kOutOfRange;
        }
    }
    ++g_fs.reads;
    g_fs.read_bytes += count;
    perf_count(PerfCounter::FsReads);
    perf_count(PerfCounter::FsReadBytes, count);
    if (read) *read = count;
    return 0;
}

}  // namespace

// nn::Result ReadFile(FileHandle, s64 offset, void* buffer, size_t size): exactly `size` bytes or an error.
TTYD_NATIVE(_ZN2nn2fs8ReadFileENS0_10FileHandleElPvm) {
    const std::shared_ptr<File> file = file_of(arg(c, 0));
    if (!file) {
        if ((arg(c, 0) & kTagMask) == kFileTag) return set_result(c, kTargetNotFound);
        ++g_fs.forwarded;
        FORWARD(_ZN2nn2fs8ReadFileENS0_10FileHandleElPvm);
    }
    if (!arg(c, 2) && arg(c, 3)) return set_result(c, kNullptrArgument);
    std::lock_guard lock(file->lock);
    set_result(c, read_native(*file, static_cast<s64>(arg(c, 1)), arg_ptr<u8>(c, 2), arg(c, 3), true, nullptr));
}

// nn::Result ReadFile(size_t* outRead, FileHandle, s64 offset, void* buffer, size_t size): as much as the file has.
TTYD_NATIVE(_ZN2nn2fs8ReadFileEPmNS0_10FileHandleElPvm) {
    const std::shared_ptr<File> file = file_of(arg(c, 1));
    if (!file) {
        if ((arg(c, 1) & kTagMask) == kFileTag) return set_result(c, kTargetNotFound);
        ++g_fs.forwarded;
        FORWARD(_ZN2nn2fs8ReadFileEPmNS0_10FileHandleElPvm);
    }
    if (!arg(c, 0) || (!arg(c, 3) && arg(c, 4))) return set_result(c, kNullptrArgument);
    u64 read = 0;
    std::lock_guard lock(file->lock);
    const u32 r = read_native(*file, static_cast<s64>(arg(c, 2)), arg_ptr<u8>(c, 3), arg(c, 4), false, &read);
    if (r == 0) *arg_ptr<u64>(c, 0) = read;
    set_result(c, r);
}

// nn::Result WriteFile(FileHandle, s64 offset, const void* buffer, size_t size, const WriteOption&)
TTYD_NATIVE(_ZN2nn2fs9WriteFileENS0_10FileHandleElPKvmRKNS0_11WriteOptionE) {
    const std::shared_ptr<File> file = file_of(arg(c, 0));
    if (!file) {
        if ((arg(c, 0) & kTagMask) == kFileTag) return set_result(c, kTargetNotFound);
        ++g_fs.forwarded;
        FORWARD(_ZN2nn2fs9WriteFileENS0_10FileHandleElPKvmRKNS0_11WriteOptionE);
    }
    const s64 offset = static_cast<s64>(arg(c, 1));
    const u8* data = arg_ptr<const u8>(c, 2);
    const u64 size = arg(c, 3);
    const s32 option = arg(c, 4) ? *arg_ptr<const s32>(c, 4) : 0;
    if (!(file->mode & kOpenWrite)) return set_result(c, kWriteNotPermitted);
    if (offset < 0) return set_result(c, kInvalidOffset);
    if (!data && size) return set_result(c, kNullptrArgument);
    std::lock_guard lock(file->lock);
    std::lock_guard save_lock(g_fs.save_lock);
    std::lock_guard fs_lock(g_fs.lock);
    if (!file->mount->active) return set_result(c, kTargetNotFound);
    const u64 length = file->host.size(), end = static_cast<u64>(offset) + size;
    if (end < static_cast<u64>(offset) || end > INT64_MAX) return set_result(c, kInvalidSize);
    if (end > length) {
        if (!(file->mode & kOpenAppend)) return set_result(c, kFileExtensionWithoutOpenModeAllowAppend);
        const u64 grown = (end + kSaveBlock - 1) / kSaveBlock - (length + kSaveBlock - 1) / kSaveBlock;
        if ((save_used_blocks() + grown) * kSaveBlock > g_fs.save.size) return set_result(c, kUsableSpaceNotEnough);
    }
    DirtyBlocks next;
    if (!journal_blocks(next, file->rel, static_cast<u64>(offset), size)) return set_result(c, kUsableSpaceNotEnough);
    g_fs.save.changed = true;
    if (end > length && !file->host.resize(end)) return set_result(c, kUsableSpaceNotEnough);
    u64 written = 0;
    if (size) arena_demand_touch(reinterpret_cast<u64>(data), size);  // as for a read: the operating system cannot commit a page of the guest's that was never touched
    if (size && !file->host.write(static_cast<u64>(offset), data, size, written)) {
        const bool restored = end <= length || file->host.resize(length);
        if (restored) journal_blocks(next, file->rel, static_cast<u64>(offset), std::min(written, length > static_cast<u64>(offset) ? length - offset : 0));
        g_fs.save.dirty.swap(next);
        return set_result(c, kUsableSpaceNotEnough);
    }
    g_fs.save.dirty.swap(next);
    g_fs.save.bytes_written += size;
    if ((option & 1) && !file->host.flush()) return set_result(c, kTargetNotFound);
    set_result(c, 0);
}

// nn::Result FlushFile(FileHandle)
TTYD_NATIVE(_ZN2nn2fs9FlushFileENS0_10FileHandleE) {
    const std::shared_ptr<File> file = file_of(arg(c, 0));
    if (!file) {
        if ((arg(c, 0) & kTagMask) == kFileTag) return set_result(c, kTargetNotFound);
        ++g_fs.forwarded;
        FORWARD(_ZN2nn2fs9FlushFileENS0_10FileHandleE);
    }
    std::lock_guard lock(file->lock);
    if (!file->rom && (file->mode & kOpenWrite) && !file->host.flush()) return set_result(c, kTargetNotFound);
    set_result(c, 0);
}

// nn::Result GetFileSize(s64* out, FileHandle)
TTYD_NATIVE(_ZN2nn2fs11GetFileSizeEPlNS0_10FileHandleE) {
    const std::shared_ptr<File> file = file_of(arg(c, 1));
    if (!file) {
        if ((arg(c, 1) & kTagMask) == kFileTag) return set_result(c, kTargetNotFound);
        ++g_fs.forwarded;
        FORWARD(_ZN2nn2fs11GetFileSizeEPlNS0_10FileHandleE);
    }
    std::lock_guard lock(file->lock);
    *arg_ptr<s64>(c, 0) = static_cast<s64>(file->rom ? file->rom->size() : file->host.size());
    set_result(c, 0);
}

// nn::Result SetFileSize(FileHandle, s64 size)
TTYD_NATIVE(_ZN2nn2fs11SetFileSizeENS0_10FileHandleEl) {
    const std::shared_ptr<File> file = file_of(arg(c, 0));
    if (!file) {
        if ((arg(c, 0) & kTagMask) == kFileTag) return set_result(c, kTargetNotFound);
        ++g_fs.forwarded;
        FORWARD(_ZN2nn2fs11SetFileSizeENS0_10FileHandleEl);
    }
    const s64 size = static_cast<s64>(arg(c, 1));
    if (!(file->mode & kOpenWrite)) return set_result(c, kWriteNotPermitted);
    if (size < 0) return set_result(c, kInvalidSize);
    std::lock_guard lock(file->lock);
    std::lock_guard save_lock(g_fs.save_lock);
    std::lock_guard fs_lock(g_fs.lock);
    if (!file->mount->active) return set_result(c, kTargetNotFound);
    const u64 length = file->host.size();
    DirtyBlocks next;
    if (static_cast<u64>(size) > length) {
        const u64 grown = (static_cast<u64>(size) + kSaveBlock - 1) / kSaveBlock - (length + kSaveBlock - 1) / kSaveBlock;
        if ((save_used_blocks() + grown) * kSaveBlock > g_fs.save.size || !journal_blocks(next, file->rel, length, static_cast<u64>(size) - length)) return set_result(c, kUsableSpaceNotEnough);
    }
    g_fs.save.changed = true;
    if (!file->host.resize(static_cast<u64>(size))) return set_result(c, kUsableSpaceNotEnough);
    if (static_cast<u64>(size) > length) g_fs.save.dirty.swap(next);
    set_result(c, 0);
}

// void CloseFile(FileHandle)
TTYD_NATIVE(_ZN2nn2fs9CloseFileENS0_10FileHandleE) {
    const u64 handle = arg(c, 0);
    if ((handle & kTagMask) != kFileTag) {
        ++g_fs.forwarded;
        FORWARD(_ZN2nn2fs9CloseFileENS0_10FileHandleE);
    }
    std::shared_ptr<File> file;
    {
        std::lock_guard lock(g_fs.lock);
        if ((handle & 0xFFFFFFFF) < g_fs.files.size()) file = std::move(g_fs.files[handle & 0xFFFFFFFF]);
    }
    if (file && !file->rom && (file->mode & kOpenWrite)) file->host.flush();
}

// nn::Result OpenDirectory(DirectoryHandle* out, const char* path, int mode)
TTYD_NATIVE(_ZN2nn2fs13OpenDirectoryEPNS0_15DirectoryHandleEPKci) {
    Path path;
    const u32 r = parse_path(arg_ptr<const char>(c, 1), path);
    if (r != 0) return set_result(c, r);
    if (!path.mount) {
        ++g_fs.forwarded;
        FORWARD(_ZN2nn2fs13OpenDirectoryEPNS0_15DirectoryHandleEPKci);
    }
    const s32 mode = static_cast<s32>(arg32(c, 2));
    if (mode < 1 || mode > 3) return set_result(c, kInvalidOpenMode);
    auto directory = std::make_shared<Directory>();
    {
        const auto save_lock = hold_save(*path.mount);
        std::lock_guard lock(g_fs.lock);
        if (entry_kind(path) != 1) return set_result(c, kPathNotFound);
        directory->mount = path.mount;
        directory->entries = list_directory(path, mode);
        *arg_ptr<u64>(c, 0) = add_handle(g_fs.dirs, std::move(directory), kDirTag);
    }
    set_result(c, 0);
}

// nn::Result ReadDirectory(s64* outCount, DirectoryEntry* entries, DirectoryHandle, s64 maxCount)
TTYD_NATIVE(_ZN2nn2fs13ReadDirectoryEPlPNS0_14DirectoryEntryENS0_15DirectoryHandleEl) {
    const std::shared_ptr<Directory> directory = dir_of(arg(c, 2));
    if (!directory) {
        if ((arg(c, 2) & kTagMask) == kDirTag) return set_result(c, kTargetNotFound);
        ++g_fs.forwarded;
        FORWARD(_ZN2nn2fs13ReadDirectoryEPlPNS0_14DirectoryEntryENS0_15DirectoryHandleEl);
    }
    u8* out = arg_ptr<u8>(c, 1);
    const s64 max = static_cast<s64>(arg(c, 3));
    if (!arg(c, 0) || (!out && max > 0)) return set_result(c, kNullptrArgument);
    if (max < 0) return set_result(c, kInvalidSize);
    s64 count = 0;
    for (; count < max && directory->next < directory->entries.size(); ++count, ++directory->next) {
        const DirEntry& entry = directory->entries[directory->next];
        u8* slot = out + static_cast<u64>(count) * kEntrySize;
        std::memset(slot, 0, kEntrySize);
        std::memcpy(slot, entry.name.data(), std::min<u64>(entry.name.size(), kNameMax));
        slot[0x304] = entry.directory ? kEntryDirectory : kEntryFile;
        const s64 size = static_cast<s64>(entry.size);
        std::memcpy(slot + 0x308, &size, 8);
    }
    *arg_ptr<s64>(c, 0) = count;
    set_result(c, 0);
}

// nn::Result GetDirectoryEntryCount(s64* out, DirectoryHandle)
TTYD_NATIVE(_ZN2nn2fs22GetDirectoryEntryCountEPlNS0_15DirectoryHandleE) {
    const std::shared_ptr<Directory> directory = dir_of(arg(c, 1));
    if (!directory) {
        if ((arg(c, 1) & kTagMask) == kDirTag) return set_result(c, kTargetNotFound);
        ++g_fs.forwarded;
        FORWARD(_ZN2nn2fs22GetDirectoryEntryCountEPlNS0_15DirectoryHandleE);
    }
    *arg_ptr<s64>(c, 0) = static_cast<s64>(directory->entries.size());
    set_result(c, 0);
}

// void CloseDirectory(DirectoryHandle)
TTYD_NATIVE(_ZN2nn2fs14CloseDirectoryENS0_15DirectoryHandleE) {
    const u64 handle = arg(c, 0);
    if ((handle & kTagMask) != kDirTag) {
        ++g_fs.forwarded;
        FORWARD(_ZN2nn2fs14CloseDirectoryENS0_15DirectoryHandleE);
    }
    std::lock_guard lock(g_fs.lock);
    if ((handle & 0xFFFFFFFF) < g_fs.dirs.size()) g_fs.dirs[handle & 0xFFFFFFFF].reset();
}
