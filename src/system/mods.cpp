#include "system/mods.h"

#include <charconv>
#include <format>
#include <set>
#include <sstream>
#include "common/sha256.h"
#include "cpu/dispatch.h"
#include "install/supported.h"

namespace ttyd {
namespace {

std::string lower(std::string s) {
    for (char& ch : s)
        if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch + ('a' - 'A'));
    return s;
}

void add_write(ModPackage& mod, u32 at, std::vector<u8> bytes) {
    auto next = mod.writes.lower_bound(at);
    if (bytes.empty() || (next != mod.writes.end() && at + bytes.size() > next->first) ||
        (next != mod.writes.begin() && std::prev(next)->first + std::prev(next)->second.size() > at))
        fail("Empty or overlapping mod write at main + 0x{:x}", at);
    mod.writes.emplace_hint(next, at, std::move(bytes));
}

// Atmosphère IPS records include the 0x100-byte NSO header. The linked image starts at the first segment.
void read_ips(ModPackage& mod, const fs::path& file) {
    InputFile input(file);
    u64 pos = 0;
    auto take = [&](u32 n) {
        if (n > input.size() - pos) fail("Truncated IPS patch in {}", display(file));
        std::vector<u8> bytes(n);
        input.read(pos, bytes);
        pos += n;
        return bytes;
    };
    auto number = [&](u32 n) {
        u32 v = 0;
        for (u8 b : take(n)) v = (v << 8) | b;
        return v;
    };
    const auto magic = take(5);
    const std::string_view header(reinterpret_cast<const char*>(magic.data()), magic.size());
    const bool wide = header == "IPS32";
    if (!wide && header != "PATCH") fail("Invalid IPS header in {}", display(file));
    u64 expanded = 0;
    for (;;) {
        const u32 offset = number(wide ? 4 : 3);
        if (offset == (wide ? 0x45454f46u : 0x454f46u)) break;  // EEOF / EOF
        if (offset < 0x100) fail("NSO header edits are unsupported in {}", display(file));
        const u32 length = number(2);
        const u32 size = length ? length : number(2);
        expanded += size;
        if (expanded > (32u << 20)) fail("IPS patch exceeds the module size in {}", display(file));
        add_write(mod, offset - 0x100, length ? take(size) : std::vector<u8>(size, static_cast<u8>(number(1))));
    }
    if (pos != input.size()) fail("Unsupported trailing IPS data in {}", display(file));
    ++mod.ips;
}

std::istringstream cheat_lines(const fs::path& file) {
    if (fs::file_size(file) > 1024 * 1024) fail("Cheat list is too large");
    const auto bytes = read_file(file);
    std::string text(bytes.begin(), bytes.end());
    if (text.starts_with("\xef\xbb\xbf")) text.erase(0, 3);
    return std::istringstream(std::move(text));
}

// Only unconditional, immediate writes relative to main (0T000000). Never execute a cheat VM in the game.
void read_cheats(ModPackage& mod, const fs::path& file) {
    const auto choices = file.parent_path() / "enabled.txt";
    const bool has_choices = fs::is_regular_file(choices);
    std::set<std::string> selected;
    std::string line;
    if (has_choices) {
        auto list = cheat_lines(choices);
        for (; std::getline(list, line); ) {
            if (line.ends_with('\r')) line.pop_back();
            if (line.size() > 19 && lower(line.substr(0, 16)) == supported::main_module_id.substr(0, 16) &&
                line.substr(16, 2) == "-<" && line.back() == '>') selected.insert(line.substr(18, line.size() - 19));
        }
    }
    auto lines = cheat_lines(file);
    bool active = !has_choices;
    for (size_t n = 1; std::getline(lines, line); ++n) {
        const auto first = line.find_first_not_of(" \t\r");
        if (first == std::string::npos || line[first] == '#' || line[first] == ';') continue;
        if (line[first] == '[' || line[first] == '{') {
            const auto end = line.find(line[first] == '[' ? ']' : '}', first + 1);
            if (end == std::string::npos) fail("Invalid cheat name at line {}", n);
            const auto label = line.substr(first + 1, end - first - 1);
            active = !has_choices || line[first] == '{' || selected.contains(label) || selected.contains(label + " Cheat");
            if (active) ++mod.cheats;
            continue;
        }
        if (!active) continue;
        std::istringstream row(line);
        auto word = [&]() {
            std::string s;
            row >> s;
            u32 v = 0;
            if (s.size() != 8 || std::from_chars(s.data(), s.data() + s.size(), v, 16).ptr != s.data() + s.size())
                fail("Invalid cheat word in {} at line {}", display(file), n);
            return v;
        };
        const u32 type = word(), size = type >> 24;
        if ((type & 0xffffff) || (size != 1 && size != 2 && size != 4 && size != 8))
            fail("Only static main writes are supported in {} at line {}", display(file), n);
        const u32 offset = word();
        u64 value = word();
        if (size == 8) value = (value << 32) | word();
        std::string extra;
        if (row >> extra) fail("Unexpected cheat data in {} at line {}", display(file), n);
        std::vector<u8> data(size);
        std::memcpy(data.data(), &value, size);
        add_write(mod, offset, std::move(data));
    }
}

struct Code {
    bool* enabled;
    std::span<const u64> functions;
    GuestFn initialize = nullptr;
};
auto& registry() {
    static std::map<std::string, Code> codes;
    return codes;
}

}  // namespace

ModPackage read_mod(const fs::path& folder) {
    if (!fs::is_directory(folder)) fail("Mod folder not found. Choose an extracted mod folder.");
    ModPackage mod;
    const auto title = std::format("{:016x}", supported::base_title_id);
    const auto root = fs::canonical(folder);
    if (root == root.root_path()) fail("Choose an extracted package, not the whole drive.");
    // Accept the package, a title-ID folder, a named mod, or romfs itself. Keep wrapper discovery shallow.
    auto scan = [&](auto&& self, const fs::path& dir, int depth, const fs::path& rom) -> void {
        for (const auto& item : fs::directory_iterator(dir)) {
            const auto& path = item.path();
            const auto name = lower(display(path.filename()));
            if (name.starts_with('.') || item.is_symlink()) continue;
            if (item.is_directory()) {
                if (rom.empty()) {
                    if (depth >= 7) continue;
                    if (name.size() == 16 && parse_hex(name) && name != title) continue;
                    if (name.starts_with("v1.") && name != "v" + std::string(supported::display_version)) continue;
                }
                if (depth >= 64) fail("Mod folders are nested too deeply");
                self(self, path, depth + 1, rom.empty() && name == "romfs" ? path : rom);
            } else if (item.is_regular_file()) {
                if (!rom.empty()) {
                    auto rel = display(path.lexically_relative(rom));
                    std::replace(rel.begin(), rel.end(), '\\', '/');
                    if (rel.contains(':') || rel.contains("../") || rel.starts_with('/') || rel.size() > 0x300)
                        fail("Invalid RomFS path {}", rel);
                    if (name.ends_with(".bfsha.zst") || name.ends_with(".bnsh.zst")) fail("Replacement shader programs require offline shader translation");
                    if (!mod.files.emplace(rel, path).second) fail("Multiple replacements for {}. Choose one mod variant.", rel);
                } else if (lower(display(dir.filename())) == "exefs" && name.size() == 7 && name.starts_with("subsdk") &&
                           name.back() >= '0' && name.back() <= '9') {
                    if (!mod.executable.empty()) fail("This package contains multiple executable modules. Choose one variant.");
                    if (item.file_size() > (32u << 20)) fail("Unsupported ExeFS module {} (over 32 MiB)", name);
                    mod.executable = read_file(path);
                    if (mod.executable.size() < 0x100 || std::memcmp(mod.executable.data(), "NSO0", 4))
                        fail("Invalid Switch executable in ExeFS/{}", name);
                } else if (name.ends_with(".ips")) {
                    const auto id = lower(display(path.stem()));
                    if ((id.size() == 40 || id.size() == 64 || id.size() == 16) && parse_hex(id) &&
                        supported::main_module_id.starts_with(id.substr(0, 40))) read_ips(mod, path);
                } else if (name == std::string(supported::main_module_id.substr(0, 16)) + ".txt") {
                    read_cheats(mod, path);
                } else if (name == "main" || name == "sdk" || name == "rtld" || name.ends_with(".pchtxt") || name.ends_with(".nso")) {
                    fail("Unsupported executable patch {}. Use build-ID IPS files.", display(path.filename()));
                }
            }
        }
    };
    scan(scan, root, 0, lower(display(root.filename())) == "romfs" ? root : fs::path{});
    if (mod.executable.empty() && mod.files.empty() && mod.writes.empty()) fail("No RomFS files or matching 1.0.1 patches in this folder.");
    return mod;
}

void ModPackage::validate(u64 text_size, u64 image_size) const {
    for (const auto& [off, bytes] : writes)
        if (off + bytes.size() > image_size || (off < text_size && off + bytes.size() > text_size))
            fail("Mod write outside a main segment at 0x{:x}", off);
}

std::string ModPackage::code_id(u64 text_size) const {
    if (executable.empty() && (writes.empty() || writes.begin()->first >= text_size)) return {};
    Sha256 hash;
    if (!executable.empty()) hash.update(executable);
    for (const auto& [off, bytes] : writes) {
        if (off >= text_size) break;
        const u32 header[] = {off, static_cast<u32>(bytes.size())};
        hash.update({reinterpret_cast<const u8*>(header), sizeof(header)});
        hash.update(bytes);
    }
    return hex(hash.finish());
}

void register_mod_code(const char* id, bool* enabled, const u64* functions, size_t count) {
    registry().emplace(id, Code{enabled, {functions, count}});
}

void register_exlaunch(const char* id, GuestFn initialize) {
    registry().at(id).initialize = initialize;
}

bool mods_need_build(std::span<const ModEntry> mods) {
    return std::ranges::any_of(mods, [](const ModEntry& mod) { return mod.enabled && mod.needs_build; });
}

static void enable_code(const std::string& id) {
    const Code& code = registry().at(id);
    for (const auto& [other, active] : registry()) {
        if (!*active.enabled || other == id) continue;
        for (u64 fn : code.functions)
            if (std::ranges::binary_search(active.functions, fn)) fail("Two mods change the same function at main + 0x{:x}", fn);
    }
    *code.enabled = true;
}

void ModEntry::inspect(ModPackage* mount) {
    ready = needs_build = false;
    auto mod = read_mod(utf8_path(folder));
    description = std::format("{} files  |  {} IPS patches  |  {} cheats", mod.files.size(), mod.ips, mod.cheats);
    const bool module = !mod.executable.empty();
    if (module) description = "ExeFS module";
    if (module || !mod.writes.empty()) {
        const auto* tables = tables_installed();
        if (!tables) fail("Cannot check patches without the compiled game");
        const auto modules = std::span(tables->modules, tables->module_count);
        const auto main = std::ranges::find(modules, std::string_view("main"), &GuestModuleInfo::name);
        if (main == modules.end()) fail("Missing main module");
        mod.validate(main->text_size, main->image_bytes);
        // Validate the entire package before publishing any changes, including its native function switches.
        ModPackage combined;
        const auto id = mod.code_id(main->text_size);
        if (mount) {
            if (mount->initialize && module) fail("Only one exlaunch module can be enabled at a time.");
            combined.writes = mount->writes;
            for (auto& [offset, bytes] : mod.writes) add_write(combined, offset, std::move(bytes));
        }
        if (!id.empty() && (!registry().contains(id) || (module && !registry().at(id).initialize))) {
            // Keep the package selectable. Never mount just its files or data writes.
            needs_build = true;
            ready = true;
            description += "  |  Compiles on restart";
            return;
        }
        if (module) mod.initialize = registry().at(id).initialize;
        if (mount && !id.empty()) enable_code(id);
        if (mount) mount->writes = std::move(combined.writes);
    }
    if (mount) {
        if (module) {
            mount->initialize = mod.initialize;
            mount->executable = std::move(mod.executable);
        }
        for (auto& [path, file] : mod.files) mount->files.insert_or_assign(path, std::move(file));
        mount->ips += mod.ips;
        mount->cheats += mod.cheats;
    }
    ready = true;
}

std::vector<std::string> mount_mods(std::span<ModEntry> mods, ModPackage& mount, bool none) {
    std::vector<std::string> failed;
    for (ModEntry& mod : mods) {
        const bool load = mod.enabled && !none;
        try {
            mod.inspect(load ? &mount : nullptr);
        } catch (const std::exception& e) {
            if (load) failed.push_back(std::format("{} was not loaded. {}", mod.folder, e.what()));
            mod.description = e.what();
        }
        if (mod.enabled && none) mod.description = "Not loaded this time (--no-mods)  |  " + mod.description;
    }
    return failed;
}

void mods_selftest(const std::function<void(std::string_view, bool)>& check) {
    std::error_code ec;
    const fs::path root = fs::temp_directory_path() / "ttyd-mods-selftest";
    fs::remove_all(root, ec);
    write_text(root / "art" / "romfs" / "a.bin", "a");
    const std::vector<ModEntry> saved = {{.folder = display(root / "art"), .enabled = true, .description = {}}, {.folder = display(root / "missing"), .enabled = true, .description = {}},
                                         {.folder = display(root / "art"), .enabled = false, .description = {}}};
    std::vector<ModEntry> loaded = saved, none = saved;
    ModPackage mount, untouched;
    const auto failed = mount_mods(loaded, mount, false), skipped = mount_mods(none, untouched, true);
    check("mods: an enabled package is mounted, one whose folder is missing is reported with its reason, and what the player chose stays in both",
          loaded == saved && mount.files.size() == 1 && failed.size() == 1 && failed[0].contains("missing was not loaded") && loaded[0].ready && !loaded[1].ready && !loaded[1].description.empty());
    check("mods: --no-mods mounts nothing, reports nothing, says so on the page and leaves every mod as the player set it",
          none == saved && untouched.files.empty() && skipped.empty() && none[0].description.contains("--no-mods") && !none[2].description.contains("--no-mods"));
    fs::remove_all(root, ec);
}
}  // namespace ttyd
