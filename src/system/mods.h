#pragma once
// Extracted Switch mod packages. File names are relative to RomFS. Writes are offsets in the uncompressed main module.
#include <map>
#include "common/file.h"

namespace ttyd {

struct Context;
struct ModPackage {
    std::map<std::string, fs::path> files;
    std::map<u32, std::vector<u8>> writes;
    size_t ips = 0, cheats = 0;
    void (*initialize)(Context&) = nullptr;
    std::vector<u8> executable;
    std::string code_id(u64 text_size) const;
    void validate(u64 text_size, u64 image_size) const;
};

ModPackage read_mod(const fs::path& folder);

struct ModEntry {
    std::string folder;
    bool enabled = false;
    // Recomputed when the folder is picked or the game starts. Only folder and enabled are saved.
    std::string description;
    bool ready = false;
    bool needs_build = false;  // valid package, but the game lacks native code for this version
    void inspect(ModPackage* mount = nullptr);
    bool operator==(const ModEntry& other) const { return folder == other.folder && enabled == other.enabled; }
};

bool mods_need_build(std::span<const ModEntry> mods);

// Each alternate function is compiled into the guest library. The generated tables register its package's switch before play.
void register_mod_code(const char* id, bool* enabled, const u64* functions, size_t count);
}  // namespace ttyd
