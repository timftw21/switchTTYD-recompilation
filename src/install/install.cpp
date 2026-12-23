#include "install/install.h"

#include <chrono>
#include <map>
#include <print>
#include <set>

#include "common/cpu.h"
#include "common/sha256.h"
#include "install/keys.h"
#include "install/metadata.h"
#include "install/nca.h"
#include "install/pfs0.h"
#include "install/romfs.h"
#include "install/supported.h"
#include "recompiler/nso.h"

namespace ttyd {

namespace {

using Clock = std::chrono::steady_clock;

double seconds_since(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

const char* encryption_name(u8 type) {
    switch (type) {
        case 1: return "none";
        case 2: return "aes-xts";
        case 3: return "aes-ctr";
        case 4: return "aes-ctr-ex (patch)";
        case 5: return "aes-ctr (skip layer hash)";
        case 6: return "aes-ctr-ex (skip layer hash)";
        default: return "unknown";
    }
}

const char* hash_name(u8 type) {
    switch (type) {
        case 1: return "none";
        case 2: return "hierarchical-sha256";
        case 3: return "ivfc";
        default: return "unknown";
    }
}

std::string title_hex(u64 id) { return std::format("{:016x}", id); }

// ---------------------------------------------------------------------------
// Packages (NSPs)

struct ContentCheck {
    ContentRecord record;
    std::string nca_name;
    bool verified = false;
    std::unique_ptr<Nca> nca;
};

struct Package {
    fs::path path;
    std::shared_ptr<const InputFile> file;
    std::vector<Pfs0Entry> entries;
    TicketKeys ticket_keys;
    std::vector<Ticket> tickets;
    std::string meta_nca_name;
    std::string cnmt_name;
    ContentMeta meta;
    bool meta_verified = false;
    std::vector<ContentCheck> contents;

    const ContentCheck& content(u8 record_type) const {
        for (const auto& c : contents)
            if (c.record.type == record_type) return c;
        fail("{} has no {} content", display(path.filename()), record_type_name(record_type));
    }
};

Package open_package(const fs::path& nsp, const KeySet& keys) {
    Package p;
    p.path = nsp;
    p.file = std::make_shared<InputFile>(nsp);
    const StoragePtr whole = file_storage(p.file, 0, p.file->size());
    p.entries = read_pfs0(*whole);

    for (const auto& e : p.entries) {
        if (!e.name.ends_with(".tik")) continue;
        Ticket t = parse_ticket(whole->read_vector(e.offset, e.size));
        if (t.title_key_type == 0) p.ticket_keys[t.rights_id] = t.title_key_block;
        p.tickets.push_back(std::move(t));
    }

    const Pfs0Entry* meta = nullptr;
    for (const auto& e : p.entries)
        if (e.name.ends_with(".cnmt.nca")) {
            if (meta) fail("{} holds more than one content meta", display(nsp.filename()));
            meta = &e;
        }
    if (!meta) fail("{} holds no content meta (.cnmt.nca)", display(nsp.filename()));
    p.meta_nca_name = meta->name;

    const Nca meta_nca(p.file, meta->offset, meta->size, meta->name, keys, p.ticket_keys);
    if (const std::string problem = meta_nca.has_key() ? meta_nca.key_problem() : ""; !problem.empty())
        fail("{}: {} of the content meta {} does not decrypt with its key ({}): the key is wrong, or the file is damaged", display(nsp.filename()), problem, meta->name,
             meta_nca.key_description());
    const NcaSection& section = meta_nca.section(0);
    const StoragePtr partition = verify_pfs0_region(meta_nca.section_storage(section), section);
    for (const auto& e : read_pfs0(*partition))
        if (e.name.ends_with(".cnmt")) {
            p.cnmt_name = e.name;
            p.meta = parse_cnmt(partition->read_vector(e.offset, e.size));
        }
    if (p.cnmt_name.empty()) fail("{}: content meta NCA holds no .cnmt file", display(nsp.filename()));
    return p;
}

Sha256::Digest hash_range(const InputFile& file, u64 offset, u64 size, std::string_view label) {
    Sha256 sha;
    std::vector<u8> buffer(16u << 20);
    auto last = Clock::now();
    for (u64 done = 0; done < size;) {
        const u64 n = std::min<u64>(buffer.size(), size - done);
        file.read(offset + done, std::span(buffer.data(), n));
        sha.update(std::span(buffer.data(), n));
        done += n;
        if (size > (256u << 20) && (Clock::now() - last > std::chrono::seconds(5) || done == size)) {
            std::println(stderr, "  hashing {}: {:3}% ({} of {})", label, done * 100 / size, format_size(done), format_size(size));
            last = Clock::now();
        }
    }
    return sha.finish();
}

// Checks every NCA in the package against its content meta record, then opens each.
void verify_contents(Package& p, const KeySet& keys) {
    const std::string nsp = display(p.path.filename());
    const Pfs0Entry* meta = find_entry(p.entries, p.meta_nca_name);
    const auto meta_digest = hash_range(*p.file, meta->offset, meta->size, p.meta_nca_name);
    p.meta_verified = hex(std::span(meta_digest).first(16)) == p.meta_nca_name.substr(0, 32);
    if (!p.meta_verified) fail("{}: {} does not match its content ID", nsp, p.meta_nca_name);

    for (const ContentRecord& r : p.meta.contents) {
        ContentCheck c;
        c.record = r;
        c.nca_name = hex(r.id) + ".nca";
        const Pfs0Entry* e = find_entry(p.entries, c.nca_name);
        if (!e) fail("{} is missing {} content {}", nsp, record_type_name(r.type), c.nca_name);
        if (e->size != r.size) fail("{}: {} is {} bytes, its content meta says {}", nsp, c.nca_name, e->size, r.size);
        const auto digest = hash_range(*p.file, e->offset, e->size, nsp + ": " + c.nca_name);
        if (digest != r.sha256) fail("{}: {} fails its SHA-256 check; the file is damaged or modified", nsp, c.nca_name);
        if (hex(std::span(digest).first(16)) != hex(r.id)) fail("{}: {} does not match its content ID", nsp, c.nca_name);
        c.verified = true;
        c.nca = std::make_unique<Nca>(p.file, e->offset, e->size, c.nca_name, keys, p.ticket_keys);
        p.contents.push_back(std::move(c));
    }
}

void write_package_json(JsonWriter& j, std::string_view role, const Package& p) {
    j.begin_object();
    j.field("role", role).field("file", display(p.path.filename()));
    j.field("title_id", title_hex(p.meta.title_id)).field("version", p.meta.version);
    j.field("type", meta_type_name(p.meta.type));
    j.field("required_system_version", system_version_text(p.meta.required_system_version));
    j.field(p.meta.type == 0x80 ? "patch_title_id" : "application_title_id", title_hex(p.meta.related_title_id));
    j.key("tickets").begin_array();
    for (const auto& t : p.tickets) {
        j.begin_object().field("rights_id", t.rights_id).field("issuer", t.issuer);
        j.field("title_key_type", t.title_key_type == 0 ? "common" : "personalized");
        j.field("key_revision", t.key_revision).end_object();
    }
    j.end_array();
    j.key("meta").begin_object().field("nca", p.meta_nca_name).field("cnmt", p.cnmt_name);
    j.field("verified", p.meta_verified).end_object();
    j.key("contents").begin_array();
    for (const auto& c : p.contents) {
        const Nca& n = *c.nca;
        j.begin_object();
        j.field("type", record_type_name(c.record.type)).field("nca", c.nca_name).field("size", c.record.size);
        j.field("sha256", hex(c.record.sha256)).field("sha256_verified", c.verified);
        j.field("key_generation", n.key_generation());
        j.field("master_key_revision", std::format("{:02x}", n.master_key_revision()));
        j.field("decryption", n.key_description()).field("decryptable", n.has_key());
        if (n.has_rights_id()) j.field("rights_id", n.rights_id());
        j.field("sdk_version", n.sdk_version_text());
        j.key("sections").begin_array();
        for (const auto& s : n.sections()) {
            j.begin_object().field("index", s.index).field("fs", s.fs_type_name());
            j.field("hash", hash_name(s.hash_type)).field("encryption", encryption_name(s.encryption_type));
            j.field("offset", s.offset).field("size", s.size).end_object();
        }
        j.end_array();
        j.end_object();
    }
    j.end_array();
    j.end_object();
}

struct Packages {
    std::unique_ptr<Package> base, update;
    std::vector<std::string> ignored;
};

Packages find_packages(const InstallPaths& paths, const KeySet& keys) {
    if (!fs::is_directory(paths.game)) fail("game folder {} does not exist", display(paths.game));
    std::vector<fs::path> nsps;
    for (const auto& e : fs::recursive_directory_iterator(paths.game))
        if (e.is_regular_file() && lower(display(e.path().extension())) == ".nsp") nsps.push_back(e.path());
    std::sort(nsps.begin(), nsps.end());
    if (nsps.empty()) fail("no .nsp files were found in {}", display(paths.game));

    Packages found;
    for (const auto& path : nsps) {
        std::println(stderr, "reading {}", display(path.filename()));
        auto p = std::make_unique<Package>(open_package(path, keys));
        const auto& m = p->meta;
        if (m.type == 0x80 && m.title_id == supported::base_title_id && m.version == supported::base_version) {
            if (found.base) fail("two copies of the base game were found: {} and {}", display(found.base->path), display(path));
            found.base = std::move(p);
        } else if (m.type == 0x81 && m.title_id == supported::update_title_id && m.version == supported::update_version) {
            if (found.update) fail("two copies of update 1.0.1 were found: {} and {}", display(found.update->path), display(path));
            found.update = std::move(p);
        } else {
            found.ignored.push_back(std::format("{} ({} {} version {})", display(path.filename()), meta_type_name(m.type),
                                                title_hex(m.title_id), m.version));
        }
    }
    if (!found.base) fail("the base game NSP (title {}, version 0) was not found in {}", title_hex(supported::base_title_id), display(paths.game));
    if (!found.update) fail("the 1.0.1 update NSP (title {}, version 65536) was not found in {}", title_hex(supported::update_title_id), display(paths.game));
    return found;
}

void check_supported(const Packages& p) {
    auto program_hash = [](const Package& pkg) {
        for (const auto& r : pkg.meta.contents)
            if (r.type == 1) return hex(r.sha256);
        return std::string();
    };
    if (program_hash(*p.base) != supported::base_program_sha256)
        fail("the base game's program differs from the supported build (SHA-256 {})", program_hash(*p.base));
    if (program_hash(*p.update) != supported::update_program_sha256)
        fail("update 1.0.1's program differs from the supported build (SHA-256 {})", program_hash(*p.update));
}

// Every content has its key, and the key is the right one: a wrong value would otherwise show only when the extraction reads the content, after the files of the
// extraction before are gone. (The contents' own bytes have passed their SHA-256 by now, so what does not decrypt is the key's fault.)
void check_keys(const Package& p) {
    for (const auto& c : p.contents) {
        if (!c.nca->has_key())
            fail("{}: {} content {} cannot be decrypted: {}. Dump the keys again from a console that has run update 1.0.1.",
                 display(p.path.filename()), record_type_name(c.record.type), c.nca_name, c.nca->key_description());
        if (const std::string problem = c.nca->key_problem(); !problem.empty())
            fail("{}: {} of {} content {} does not decrypt with its key ({}): the key is wrong. Dump the keys again from a console that has run update 1.0.1.",
                 display(p.path.filename()), problem, record_type_name(c.record.type), c.nca_name, c.nca->key_description());
    }
}

struct Session {
    KeySet keys;
    Packages packages;
    Clock::time_point start = Clock::now();
};

Session open_and_verify(const InstallPaths& paths) {
    if (!cpu_has_aes()) fail("this CPU lacks AES-NI, which ttyd-tool requires");
    Session s{KeySet::load(paths.keys), {}};
    s.packages = find_packages(paths, s.keys);
    check_supported(s.packages);
    verify_contents(*s.packages.base, s.keys);
    verify_contents(*s.packages.update, s.keys);
    check_keys(*s.packages.base);
    check_keys(*s.packages.update);
    return s;
}

void write_keys_json(JsonWriter& j, const KeySet& keys) {
    j.key("keys").begin_object();
    j.field("prod_keys", keys.prod_key_count()).field("title_keys", keys.title_key_count());
    j.field("highest_master_key", keys.highest_revision("master_key"));
    j.end_object();
}

// ---------------------------------------------------------------------------
// Extraction

fs::path incomplete_marker(const InstallPaths& paths) { return paths.local / "extract-incomplete.txt"; }

struct ExtractedEntry {
    std::string name;
    u64 size;
    Sha256::Digest sha256;
};

std::vector<ExtractedEntry> extract_pfs0(const StoragePtr& partition, const fs::path& out) {
    std::vector<ExtractedEntry> files;
    for (const auto& e : read_pfs0(*partition)) {
        const std::vector<u8> bytes = partition->read_vector(e.offset, e.size);
        write_file(out / utf8_path(e.name), bytes);
        files.push_back({e.name, e.size, Sha256::of(bytes)});
    }
    std::sort(files.begin(), files.end(), [](const auto& a, const auto& b) { return a.name < b.name; });
    return files;
}

void write_entries_json(JsonWriter& j, const std::vector<ExtractedEntry>& files) {
    j.begin_array();
    for (const auto& f : files) j.begin_object().field("name", f.name).field("size", f.size).field("sha256", hex(f.sha256)).end_object();
    j.end_array();
}

bool touches_update(const std::vector<IndirectEntry>& relocations, u64 offset, u64 size) {
    auto it = std::upper_bound(relocations.begin(), relocations.end(), offset,
                               [](u64 v, const IndirectEntry& e) { return v < e.virtual_offset; });
    if (it != relocations.begin()) --it;
    for (; it != relocations.end() && it->virtual_offset < offset + std::max<u64>(size, 1); ++it)
        if (it->storage_index == 1) {
            const u64 next = (it + 1 == relocations.end()) ? ~u64{0} : (it + 1)->virtual_offset;
            if (next > offset) return true;
        }
    return false;
}

int module_rank(const std::string& name) {
    if (name == "rtld") return 0;
    if (name == "main") return 1;
    if (name.starts_with("subsdk")) return 2;
    if (name == "sdk") return 3;
    return 4;
}

void write_module_json(JsonWriter& j, const NsoModule& m, const ModuleInfo& info, u64 imports, u64 unresolved) {
    j.begin_object();
    j.field("name", m.name).field("module_id", m.module_id_text());
    if (!info.module_path.empty()) j.field("module_path", info.module_path);
    const std::pair<const char*, const NsoSegment*> segments[] = {{"text", &m.text}, {"rodata", &m.rodata}, {"data", &m.data}};
    for (const auto& [name, s] : segments) {
        j.key(name).begin_object();
        j.field("memory_offset", std::format("0x{:08x}", s->memory_offset)).field("size", s->size);
        j.field("compressed", s->compressed).field("sha256", hex(s->sha256)).field("sha256_verified", s->hash_checked);
        j.end_object();
    }
    j.field("bss_size", m.bss_size).field("image_size", m.image_end());
    j.key("mod0").begin_object();
    j.field("offset", std::format("0x{:x}", info.mod0_offset)).field("dynamic", std::format("0x{:x}", info.dynamic));
    j.field("bss", std::format("0x{:x}-0x{:x}", info.bss_start, info.bss_end));
    j.field("eh_frame_hdr", std::format("0x{:x}-0x{:x}", info.eh_frame_hdr, info.eh_frame_hdr_end));
    j.field("module_object", std::format("0x{:x}", info.module_object));
    j.end_object();
    j.key("dynamic").begin_object();
    for (const auto& [tag, value] : info.dynamic_tags) j.field(tag, std::format("0x{:x}", value));
    j.end_object();
    u64 exports = 0;
    for (const auto& s : info.symbols) exports += s.defined() && !s.name.empty();
    j.key("symbols").begin_object().field("exports", exports).field("imports", imports);
    j.field("unresolved_imports", unresolved).end_object();
    j.key("relocations").begin_object();
    for (const auto& [type, n] : info.relocations) j.field(type, n);
    j.end_object();
    j.key("unwind").begin_object().field("present", info.unwind.present).field("fde_count", info.unwind.fde_count);
    j.field("covered_bytes", info.unwind.covered_bytes);
    j.field("text_coverage", m.text.size ? static_cast<double>(info.unwind.covered_bytes) / m.text.size : 0.0);
    j.field("fdes_with_lsda", info.unwind.fdes_with_lsda).end_object();
    j.key("sdk_api_info").begin_array();
    for (const auto& s : info.api_info) j.value(s);
    j.end_array();
    j.end_object();
}

}  // namespace

void require_whole_extraction(const InstallPaths& paths) {
    if (fs::exists(incomplete_marker(paths))) fail("the last extraction of the game files did not finish: run Install.cmd (ttyd-tool extract) again");
}

int command_verify(const InstallPaths& paths, JsonWriter& result) {
    Session s = open_and_verify(paths);
    result.field("ok", true);
    write_keys_json(result, s.keys);
    result.key("packages").begin_array();
    write_package_json(result, "base", *s.packages.base);
    write_package_json(result, "update", *s.packages.update);
    result.end_array();
    result.key("ignored_nsps").begin_array();
    for (const auto& i : s.packages.ignored) result.value(i);
    result.end_array();
    result.field("seconds", seconds_since(s.start));
    return 0;
}

int command_extract(const InstallPaths& paths, JsonWriter& result) {
    Session s = open_and_verify(paths);
    const Package& base = *s.packages.base;
    const Package& update = *s.packages.update;
    const Nca& base_program = *base.content(1).nca;
    const Nca& update_program = *update.content(1).nca;
    const Nca& update_control = *update.content(3).nca;

    write_text(incomplete_marker(paths), "ttyd-tool extract is unpacking the game, or stopped before it was done. It deletes this file as its last step.\n");
    for (const char* dir : {"exefs", "romfs", "control", "logo"}) fs::remove_all(paths.local / dir);
    fs::create_directories(paths.knowledge);

    // ExeFS from the update (it replaces the base ExeFS).
    std::println(stderr, "extracting ExeFS");
    const NcaSection& exefs_section = update_program.section(0);
    const auto exefs = extract_pfs0(verify_pfs0_region(update_program.section_storage(exefs_section), exefs_section),
                                    paths.local / "exefs");

    // Logo partition from the base program.
    std::vector<ExtractedEntry> logo;
    for (const auto& section : base_program.sections())
        if (section.index == 2 && section.fs_type == 1)
            logo = extract_pfs0(verify_pfs0_region(base_program.section_storage(section), section), paths.local / "logo");

    // Control data (NACP, icons) from the update.
    std::println(stderr, "extracting control data");
    const NcaSection& control_section = update_control.section(0);
    const StoragePtr control_storage = update_control.section_storage(control_section);
    const Ivfc control_ivfc = parse_ivfc(control_section);
    const auto control_hashes = verify_ivfc_hash_levels(*control_storage, control_ivfc);
    const RomFsTree control_tree = read_romfs_tree(*sub_storage(control_storage, control_ivfc.levels[5].offset, control_ivfc.levels[5].size));
    const auto control = extract_romfs(*control_storage, control_ivfc, control_hashes, control_tree, paths.local / "control", "control");

    // Patched RomFS: base RomFS with the update's BKTR patch applied.
    std::println(stderr, "extracting RomFS (base game + update 1.0.1)");
    const NcaSection& base_romfs_section = base_program.section(1);
    const NcaSection& patch_section = update_program.section(1);
    const PatchedSection patched = open_patched_section(base_program, base_romfs_section, update_program, patch_section);
    const Ivfc ivfc = parse_ivfc(patch_section);
    const auto hashes = verify_ivfc_hash_levels(*patched.storage, ivfc);
    const StoragePtr romfs = sub_storage(patched.storage, ivfc.levels[5].offset, ivfc.levels[5].size);
    const RomFsTree tree = read_romfs_tree(*romfs);
    const auto files = extract_romfs(*patched.storage, ivfc, hashes, tree, paths.local / "romfs", "RomFS");

    // Base RomFS listing, to see what the update adds and removes.
    const Ivfc base_ivfc = parse_ivfc(base_romfs_section);
    const StoragePtr base_section_storage = base_program.section_storage(base_romfs_section);
    const RomFsTree base_tree = read_romfs_tree(*sub_storage(base_section_storage, base_ivfc.levels[5].offset, base_ivfc.levels[5].size));
    std::set<std::string> base_paths;
    for (const auto& f : base_tree.files) base_paths.insert(f.path);
    std::set<std::string> patched_paths;
    for (const auto& f : files) patched_paths.insert(f.path);

    // Each entry's place among its directory's children, in the order the image's sibling lists give (child directories, then files).
    // The SDK's directory listing follows that order, so it is recorded; byte order is only checked against it.
    std::map<std::string, u32> child_order;
    u64 directories_in_byte_order = 0, file_lists_in_byte_order = 0;
    std::string first_difference;
    for (const auto& [directory, children] : tree.children) {
        u32 position = 0;
        for (const auto& name : children.directories) child_order[directory.empty() ? name : directory + "/" + name] = position++;
        for (const auto& name : children.files) child_order[directory.empty() ? name : directory + "/" + name] = position++;
        const bool directories_sorted = std::is_sorted(children.directories.begin(), children.directories.end());
        const bool files_sorted = std::is_sorted(children.files.begin(), children.files.end());
        directories_in_byte_order += directories_sorted;
        file_lists_in_byte_order += files_sorted;
        if (first_difference.empty() && !(directories_sorted && files_sorted)) first_difference = directory.empty() ? "(root)" : directory;
    }

    std::string index = "path\tsize\tsha256\tsource\tkind\torder\n";
    u64 total_bytes = 0, from_update = 0, added = 0;
    for (const auto& f : files) {
        const bool updated = touches_update(patched.relocations, ivfc.levels[5].offset + f.offset, f.size);
        const bool is_new = !base_paths.contains(f.path);
        from_update += updated;
        added += is_new;
        total_bytes += f.size;
        index += std::format("{}\t{}\t{}\t{}\tfile\t{}\n", f.path, f.size, hex(f.sha256), is_new ? "update (new)" : updated ? "update" : "base", child_order.at(f.path));
    }
    for (const auto& directory : tree.directories) index += std::format("{}\t-\t-\t-\tdirectory\t{}\n", directory, child_order.at(directory));
    std::vector<std::string> removed;
    for (const auto& p : base_paths)
        if (!patched_paths.contains(p)) removed.push_back(p);
    write_text(paths.knowledge / "romfs_index.tsv", index);

    // Modules.
    std::println(stderr, "analysing modules");
    std::vector<NsoModule> modules;
    std::vector<u8> npdm;
    for (const auto& e : exefs) {
        std::vector<u8> bytes = read_file(paths.local / "exefs" / utf8_path(e.name));
        if (e.name == "main.npdm") npdm = std::move(bytes);
        else if (bytes.size() >= 4 && c_string(std::span(bytes).first(4)) == "NSO0") modules.push_back(load_nso(bytes, e.name));
    }
    std::sort(modules.begin(), modules.end(), [](const NsoModule& a, const NsoModule& b) {
        return std::pair(module_rank(a.name), a.name) < std::pair(module_rank(b.name), b.name);
    });
    std::vector<ModuleInfo> infos;
    for (const auto& m : modules) infos.push_back(analyze_module(m));
    for (const auto& m : modules)
        if (m.name == "main" && m.module_id_text() != supported::main_module_id)
            fail("main has module ID {}, the supported build has {}", m.module_id_text(), supported::main_module_id);

    // Imports resolve against exports in load order, the way rtld links them.
    std::map<std::string, std::string> exporter;
    for (size_t i = 0; i < modules.size(); ++i)
        for (const auto& sym : infos[i].symbols)
            if (sym.defined() && !sym.name.empty() && sym.bind != 0) exporter.emplace(sym.name, modules[i].name);
    std::string symbols = "module\tkind\ttype\tbind\taddress\tsize\tresolved_by\tname\n";
    std::vector<u64> imports(modules.size()), unresolved(modules.size());
    for (size_t i = 0; i < modules.size(); ++i) {
        std::vector<const ElfSymbol*> sorted;
        for (const auto& sym : infos[i].symbols)
            if (!sym.name.empty()) sorted.push_back(&sym);
        std::sort(sorted.begin(), sorted.end(), [](const ElfSymbol* a, const ElfSymbol* b) {
            return std::pair(a->defined(), a->name) < std::pair(b->defined(), b->name);
        });
        for (const ElfSymbol* sym : sorted) {
            if (sym->defined()) {
                symbols += std::format("{}\texport\t{}\t{}\t0x{:08x}\t{}\t-\t{}\n", modules[i].name, symbol_type_name(sym->type),
                                       symbol_bind_name(sym->bind), sym->value, sym->size, sym->name);
            } else {
                ++imports[i];
                const auto it = exporter.find(sym->name);
                if (it == exporter.end()) ++unresolved[i];
                symbols += std::format("{}\timport\t{}\t{}\t-\t-\t{}\t{}\n", modules[i].name, symbol_type_name(sym->type),
                                       symbol_bind_name(sym->bind), it == exporter.end() ? "(unresolved)" : it->second, sym->name);
            }
        }
    }
    write_text(paths.knowledge / "symbols.tsv", symbols);

    // knowledge/supported_target.json
    JsonWriter k;
    k.begin_object();
    k.field("game", "Paper Mario: The Thousand-Year Door");
    k.field("supported_version", supported::display_version);
    k.field("note", "Generated by ttyd-tool extract from the verified NSPs. Do not edit by hand.");
    k.key("packages").begin_array();
    write_package_json(k, "base", base);
    write_package_json(k, "update", update);
    k.end_array();
    k.key("exefs");
    write_entries_json(k, exefs);
    k.key("modules").begin_array();
    for (size_t i = 0; i < modules.size(); ++i) write_module_json(k, modules[i], infos[i], imports[i], unresolved[i]);
    k.end_array();
    if (!npdm.empty()) {
        k.key("npdm");
        write_npdm_json(k, npdm);
    }
    for (const auto& f : control)
        if (f.path == "control.nacp") {
            k.key("nacp");
            write_nacp_json(k, read_file(paths.local / "control" / "control.nacp"));
        }
    k.key("control_files").begin_array();
    for (const auto& f : control) k.begin_object().field("path", f.path).field("size", f.size).field("sha256", hex(f.sha256)).end_object();
    k.end_array();
    k.key("logo_files");
    write_entries_json(k, logo);
    const std::string index_hash = hex(Sha256::of({reinterpret_cast<const u8*>(index.data()), index.size()}));
    k.key("romfs").begin_object();
    k.field("files", files.size()).field("directories", tree.directories.size()).field("bytes", total_bytes);
    k.field("ivfc_block_size", u64{1} << ivfc.levels[5].block_order);
    // The image header's metadata table sizes (what nn::fs::QueryMountRomCacheSize adds up) and the order of each directory's children.
    k.field("directory_hash_table_size", tree.tables.directory_hash).field("directory_meta_table_size", tree.tables.directory_meta);
    k.field("file_hash_table_size", tree.tables.file_hash).field("file_meta_table_size", tree.tables.file_meta);
    k.key("child_order").begin_object().field("directories_checked", tree.children.size());
    k.field("directory_lists_in_byte_order", directories_in_byte_order).field("file_lists_in_byte_order", file_lists_in_byte_order);
    k.field("equals_byte_order", directories_in_byte_order == tree.children.size() && file_lists_in_byte_order == tree.children.size());
    if (!first_difference.empty()) k.field("first_directory_out_of_byte_order", first_difference);
    k.end_object();
    k.field("files_served_by_update", from_update).field("files_added_by_update", added);
    k.field("update_patch_bytes", patched.patch_bytes).field("relocation_entries", patched.relocations.size());
    k.key("files_removed_by_update").begin_array();
    for (const auto& r : removed) k.value(r);
    k.end_array();
    k.field("index", "romfs_index.tsv").field("index_sha256", index_hash);
    k.end_object();
    k.end_object();
    write_text(paths.knowledge / "supported_target.json", k.text());
    fs::remove(incomplete_marker(paths));  // everything the game and the other commands read is in place

    result.field("ok", true);
    write_keys_json(result, s.keys);
    result.key("extracted").begin_object();
    result.field("exefs_files", exefs.size()).field("romfs_files", files.size()).field("romfs_bytes", total_bytes);
    result.field("control_files", control.size()).field("logo_files", logo.size()).field("modules", modules.size());
    result.field("output", display(paths.local));
    result.end_object();
    result.key("knowledge").begin_array();
    for (const char* f : {"supported_target.json", "romfs_index.tsv", "symbols.tsv"}) result.value(f);
    result.end_array();
    result.field("seconds", seconds_since(s.start));
    return 0;
}

}  // namespace ttyd
