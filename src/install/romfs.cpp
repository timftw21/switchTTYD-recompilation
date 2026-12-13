#include "install/romfs.h"

#include <chrono>
#include <print>
#include <unordered_set>

namespace ttyd {

namespace {

using namespace std::string_view_literals;

constexpr u32 kNone = 0xFFFFFFFF;

std::string join(const std::string& dir, std::string_view name) {
    return dir.empty() ? std::string(name) : dir + "/" + std::string(name);
}

void check_name(std::string_view name) {
    if (name.empty() || name == "." || name == ".." || name.find_first_of("/\\:\0"sv) != std::string_view::npos)
        fail("RomFS contains an unsafe name \"{}\"", name);
}

}  // namespace

RomFsTree read_romfs_tree(const Storage& romfs) {
    const std::vector<u8> header = romfs.read_vector(0, 0x50);
    if (load<u64>(header, 0) != 0x50) fail("RomFS header size is not 0x50");
    const std::vector<u8> dirs = romfs.read_vector(load<u64>(header, 0x18), load<u64>(header, 0x20));
    const std::vector<u8> files = romfs.read_vector(load<u64>(header, 0x38), load<u64>(header, 0x40));
    const u64 data_offset = load<u64>(header, 0x48);
    if (data_offset > romfs.size()) fail("RomFS data offset is out of range");

    RomFsTree tree;
    tree.tables = {load<u64>(header, 0x10), load<u64>(header, 0x20), load<u64>(header, 0x30), load<u64>(header, 0x40)};
    struct Pending {
        u32 dir;
        std::string path;
    };
    std::vector<Pending> stack{{0, ""}};
    std::unordered_set<u32> seen_dirs{0}, seen_files;
    while (!stack.empty()) {
        Pending p = std::move(stack.back());
        stack.pop_back();
        if (!p.path.empty()) tree.directories.push_back(p.path);
        RomFsChildren& children = tree.children[p.path];
        for (u32 f = load<u32>(dirs, u64{p.dir} + 0xC); f != kNone; f = load<u32>(files, u64{f} + 4)) {
            if (!seen_files.insert(f).second) fail("RomFS file table repeats an entry");
            const u32 name_size = load<u32>(files, u64{f} + 0x1C);
            const auto bytes = slice(files, u64{f} + 0x20, name_size);
            const std::string_view name(reinterpret_cast<const char*>(bytes.data()), bytes.size());
            check_name(name);
            children.files.emplace_back(name);
            const u64 offset = load<u64>(files, u64{f} + 8), size = load<u64>(files, u64{f} + 0x10);
            if (offset > romfs.size() - data_offset || size > romfs.size() - data_offset - offset)
                fail("RomFS file {} extends past the RomFS", join(p.path, name));
            tree.files.push_back({join(p.path, name), data_offset + offset, size});
        }
        for (u32 d = load<u32>(dirs, u64{p.dir} + 8); d != kNone; d = load<u32>(dirs, u64{d} + 4)) {
            if (!seen_dirs.insert(d).second) fail("RomFS directory table repeats an entry");
            const u32 name_size = load<u32>(dirs, u64{d} + 0x14);
            const auto bytes = slice(dirs, u64{d} + 0x18, name_size);
            const std::string_view name(reinterpret_cast<const char*>(bytes.data()), bytes.size());
            check_name(name);
            children.directories.emplace_back(name);
            stack.push_back({d, join(p.path, name)});
        }
    }
    std::sort(tree.directories.begin(), tree.directories.end());
    return tree;
}

std::vector<ExtractedFile> extract_romfs(const Storage& section, const Ivfc& ivfc, std::span<const u8> block_hashes,
                                         const RomFsTree& tree, const fs::path& out_dir, std::string_view label) {
    const IvfcLevel& level = ivfc.levels[5];
    const u64 block = u64{1} << level.block_order;
    const u64 total = level.size;
    if (total / block + (total % block != 0) > block_hashes.size() / 32) fail("{}: RomFS has more blocks than hashes", label);

    for (const auto& dir : tree.directories) fs::create_directories(out_dir / utf8_path(dir));

    std::vector<const RomFsFile*> order;
    for (const auto& f : tree.files) order.push_back(&f);
    std::sort(order.begin(), order.end(), [](const RomFsFile* a, const RomFsFile* b) { return a->offset < b->offset; });

    struct Active {
        const RomFsFile* file;
        std::unique_ptr<OutputFile> out;
        Sha256 sha;
    };
    std::vector<Active> active;
    std::vector<ExtractedFile> done;
    done.reserve(order.size());
    size_t next = 0;

    auto finish = [&](Active& a) {
        a.out->close();
        done.push_back({a.file->path, a.file->offset, a.file->size, a.sha.finish()});
    };

    const u64 chunk = std::max<u64>(block, 8u << 20) / block * block;
    std::vector<u8> buffer(chunk);
    std::vector<u8> padding;
    auto last_report = std::chrono::steady_clock::now();
    for (u64 pos = 0; pos < total; pos += chunk) {
        const u64 length = std::min(chunk, total - pos);
        const std::span<u8> data(buffer.data(), length);
        section.read(level.offset + pos, data);

        for (u64 b = 0; b < length; b += block) {
            const auto part = data.subspan(b, std::min<u64>(block, length - b));
            Sha256 sha;
            sha.update(part);
            if (part.size() < block) {
                padding.assign(block - part.size(), 0);
                sha.update(padding);
            }
            const auto digest = sha.finish();
            const u64 index = (pos + b) / block;
            if (!std::equal(digest.begin(), digest.end(), block_hashes.begin() + index * 32))
                fail("{}: RomFS block {} (offset 0x{:x}) fails its SHA-256 check", label, index, pos + b);
        }

        // Writes this chunk's part of a file; returns true once the file is complete.
        const u64 end = pos + length;
        auto feed = [&](Active& a) {
            const u64 from = std::max(a.file->offset, pos);
            const u64 to = std::min(a.file->offset + a.file->size, end);
            if (to > from) {
                const auto bytes = std::span<const u8>(data).subspan(from - pos, to - from);
                a.out->write(bytes);
                a.sha.update(bytes);
            }
            return a.file->offset + a.file->size <= end;
        };
        for (auto it = active.begin(); it != active.end();) {
            if (feed(*it)) {
                finish(*it);
                it = active.erase(it);
            } else {
                ++it;
            }
        }
        // Files starting in this chunk are opened one at a time, so only files
        // that span chunk boundaries stay open.
        for (; next < order.size() && order[next]->offset < end; ++next) {
            Active a{order[next], std::make_unique<OutputFile>(out_dir / utf8_path(order[next]->path)), {}};
            if (feed(a)) finish(a);
            else active.push_back(std::move(a));
        }

        const auto now = std::chrono::steady_clock::now();
        if (now - last_report > std::chrono::seconds(5) || end == total) {
            std::println(stderr, "  {}: {:3}% ({} of {})", label, end * 100 / total, format_size(end), format_size(total));
            last_report = now;
        }
    }
    // Empty files at the very end of the RomFS.
    for (; next < order.size(); ++next) {
        if (order[next]->size != 0) fail("{}: file {} lies outside the RomFS data", label, order[next]->path);
        Active a{order[next], std::make_unique<OutputFile>(out_dir / utf8_path(order[next]->path)), {}};
        finish(a);
    }
    if (!active.empty()) fail("{}: {} files were not completed", label, active.size());

    std::sort(done.begin(), done.end(), [](const ExtractedFile& a, const ExtractedFile& b) { return a.path < b.path; });
    return done;
}

}  // namespace ttyd
