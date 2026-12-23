#pragma once
// Extracted Switch mod packages. File names are relative to RomFS. Writes are offsets in the uncompressed main module.
#include <functional>
#include <map>
#include <span>
#include <string>
#include <vector>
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
    // (`enabled` is what the player chose, whether or not the package could be loaded this time: a missing drive or --no-mods must not turn a mod off in the settings file.)
    bool operator==(const ModEntry& other) const { return folder == other.folder && enabled == other.enabled; }
};

bool mods_need_build(std::span<const ModEntry> mods);

// At the start: adds the enabled packages to `mount` in order, or with `none` (--no-mods) only describes them. One that is not loaded keeps `enabled` and says why in its description.
// Returns a sentence for each enabled package that failed.
std::vector<std::string> mount_mods(std::span<ModEntry> mods, ModPackage& mount, bool none);
void mods_selftest(const std::function<void(std::string_view, bool)>& check);

// Each alternate function is compiled into the guest library. The generated tables register its package's switch before play.
void register_mod_code(const char* id, bool* enabled, const u64* functions, size_t count);
}  // namespace ttyd
