#pragma once
// RomFS directory tree and verified, streaming extraction.

#include "common/sha256.h"
#include "install/nca.h"

namespace ttyd {

struct RomFsFile {
    std::string path;  // '/'-separated, UTF-8
    u64 offset;        // from the start of the RomFS
    u64 size;
};

// The four metadata table sizes of the image header (RomFS header offsets 0x10, 0x20, 0x30 and 0x40). The SDK sizes the memory
// nn::fs::MountRom caches them in from these (RomFsFileSystem::GetRequiredWorkingMemorySize, sdk 0xe3f68).
struct RomFsTables {
    u64 directory_hash = 0, directory_meta = 0, file_hash = 0, file_meta = 0;
};

// One directory's children in the order the image's sibling lists give: the child directory list first, then the file list.
struct RomFsChildren {
    std::vector<std::string> directories, files;  // names, not paths
};

struct RomFsTree {
    std::vector<RomFsFile> files;
    std::vector<std::string> directories;       // paths, sorted
    RomFsTables tables;
    std::map<std::string, RomFsChildren> children;  // by directory path ("" is the root), every directory has an entry
};

RomFsTree read_romfs_tree(const Storage& romfs);

struct ExtractedFile {
    std::string path;
    u64 offset;
    u64 size;
    Sha256::Digest sha256;
};

// Streams the IVFC data level once: every block is checked against `block_hashes`
// and every file is written below `out_dir`. Returns files sorted by path.
std::vector<ExtractedFile> extract_romfs(const Storage& section, const Ivfc& ivfc, std::span<const u8> block_hashes,
                                         const RomFsTree& tree, const fs::path& out_dir, std::string_view label);

}  // namespace ttyd
