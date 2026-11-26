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

struct RomFsTree {
    std::vector<RomFsFile> files;
    std::vector<std::string> directories;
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
