#include "install/assets.h"

#include <atomic>
#include <map>
#include <mutex>
#include <print>
#include <thread>

#define ZSTD_STATIC_LINKING_ONLY  // zstd is linked statically; frame-header APIs are stable for that use
#include <zstd.h>

namespace ttyd {

namespace {

constexpr u32 kZstdMagic = 0xFD2FB528;

std::string magic_text(std::span<const u8> head) {
    if (head.size() < 4) return "(short)";
    const bool printable = std::all_of(head.begin(), head.begin() + 4, [](u8 c) { return c >= 0x20 && c < 0x7F; });
    if (printable) return std::string(reinterpret_cast<const char*>(head.data()), 4);
    return "0x" + hex(head.first(4));
}

std::string extension_of(std::string_view name) {
    const size_t dot = name.find('.');
    return dot == std::string_view::npos ? "(none)" : lower(name.substr(dot + 1));
}

// One nn::gfx shader file (BNSH) and its shader container (grsc).
struct ShaderFile {
    u64 offset;
    u32 version, size, compiler_version, variations;
    u16 api, api_version;
    u8 code_type;
};

struct FileFacts {
    std::string path, extension, directory;
    u64 stored = 0, unpacked = 0;
    std::string magic;  // of the unpacked content
    bool zstd = false, zstd_checksum = false;
    u32 embedded_bntx = 0;
    std::vector<ShaderFile> shaders;
    // ELF objects in the RomFS (data tables the game links itself).
    bool elf = false;
    u64 elf_code_bytes = 0, elf_undefined_symbols = 0;
    std::map<u32, u64> elf_relocations;  // by type
};

// Records whether an ELF object carries code or refers outside itself.
void scan_elf(std::span<const u8> d, FileFacts& f) {
    if (d.size() < 0x40 || d[4] != 2 || d[5] != 1) fail("{}: not a 64-bit little-endian ELF", f.path);
    f.elf = true;
    const u64 shoff = load<u64>(d, 0x28);
    const u16 entsize = load<u16>(d, 0x3A), count = load<u16>(d, 0x3C);
    if (entsize < 0x40) fail("{}: bad ELF section header size", f.path);
    for (u16 i = 0; i < count; ++i) {
        const u64 h = shoff + u64{i} * entsize;
        const u32 type = load<u32>(d, h + 4);
        const u64 flags = load<u64>(d, h + 8), offset = load<u64>(d, h + 0x18), size = load<u64>(d, h + 0x20);
        if ((flags & 4) && type != 8) f.elf_code_bytes += size;  // SHF_EXECINSTR, not NOBITS
        if (type == 2) {                                           // SHT_SYMTAB
            for (u64 s = 24; s + 24 <= size; s += 24)
                if (load<u32>(d, offset + s) != 0 && load<u16>(d, offset + s + 6) == 0) ++f.elf_undefined_symbols;
        } else if (type == 4) {  // SHT_RELA
            for (u64 r = 0; r + 24 <= size; r += 24) f.elf_relocations[load<u32>(d, offset + r + 8)]++;
        }
    }
}

std::vector<u8> unpack_zstd(std::span<const u8> in, const std::string& path, bool& checksum) {
    ZSTD_frameHeader header{};
    if (ZSTD_getFrameHeader(&header, in.data(), in.size()) != 0) fail("{}: unreadable zstd frame header", path);
    checksum = header.checksumFlag != 0;
    const unsigned long long size = ZSTD_findDecompressedSize(in.data(), in.size());
    if (size == ZSTD_CONTENTSIZE_ERROR) fail("{}: malformed zstd data", path);
    std::vector<u8> out;
    if (size != ZSTD_CONTENTSIZE_UNKNOWN) {
        out.resize(size);
        const size_t got = ZSTD_decompress(out.data(), out.size(), in.data(), in.size());
        if (ZSTD_isError(got)) fail("{}: zstd error: {}", path, ZSTD_getErrorName(got));
        if (got != size) fail("{}: zstd produced {} bytes, its header says {}", path, got, size);
        return out;
    }
    // Content size absent: stream.
    ZSTD_DStream* stream = ZSTD_createDStream();
    ZSTD_inBuffer input{in.data(), in.size(), 0};
    std::vector<u8> chunk(ZSTD_DStreamOutSize());
    while (input.pos < input.size) {
        ZSTD_outBuffer output{chunk.data(), chunk.size(), 0};
        const size_t r = ZSTD_decompressStream(stream, &output, &input);
        if (ZSTD_isError(r)) {
            ZSTD_freeDStream(stream);
            fail("{}: zstd error: {}", path, ZSTD_getErrorName(r));
        }
        out.insert(out.end(), chunk.begin(), chunk.begin() + static_cast<std::ptrdiff_t>(output.pos));
    }
    ZSTD_freeDStream(stream);
    return out;
}

// Finds nn::gfx shader files (BNSH) and texture files (BNTX) on 8-byte boundaries,
// where nn::util binary files are always aligned.
void scan_containers(std::span<const u8> data, FileFacts& facts) {
    for (u64 at = 0; at + 0x20 <= data.size(); at += 8) {
        const u32 word = load<u32>(data.data() + at);
        if (word == 0x58544E42 && load<u32>(data.data() + at + 4) == 0) {  // "BNTX\0\0\0\0"
            ++facts.embedded_bntx;
            continue;
        }
        if (word != 0x48534E42 || load<u32>(data.data() + at + 4) != 0) continue;  // "BNSH\0\0\0\0"
        ShaderFile s{};
        s.offset = at;
        s.version = load<u32>(data, at + 8);
        const u16 first_block = load<u16>(data, at + 0x16);
        s.size = load<u32>(data, at + 0x1C);
        const u64 grsc = at + first_block;
        if (grsc + 0x20 > data.size() || load<u32>(data, grsc) != 0x63737267) continue;  // "grsc"
        s.api = load<u16>(data, grsc + 0x10);
        s.api_version = load<u16>(data, grsc + 0x12);
        s.code_type = load<u8>(data, grsc + 0x14);
        s.compiler_version = load<u32>(data, grsc + 0x18);
        s.variations = load<u32>(data, grsc + 0x1C);
        facts.shaders.push_back(s);
        if (s.size >= 0x20) at += (s.size - 8) & ~u64{7};
    }
}

struct Stats {
    u64 files = 0, stored = 0, unpacked = 0, shaders = 0, variations = 0, bntx = 0;
    std::map<std::string, u64> kinds;
};

std::string top(const std::map<std::string, u64>& kinds) {
    std::vector<std::pair<std::string, u64>> v(kinds.begin(), kinds.end());
    std::stable_sort(v.begin(), v.end(), [](const auto& a, const auto& b) { return a.second > b.second; });
    std::string out;
    for (size_t i = 0; i < v.size() && i < 6; ++i) out += std::format("{}{} x{}", i ? ", " : "", v[i].first, v[i].second);
    if (v.size() > 6) out += std::format(", +{} more", v.size() - 6);
    return out;
}

std::string table(const std::map<std::string, Stats>& m, std::string_view key, std::string_view kinds) {
    std::vector<std::pair<std::string, Stats>> v(m.begin(), m.end());
    std::stable_sort(v.begin(), v.end(), [](const auto& a, const auto& b) { return a.second.unpacked > b.second.unpacked; });
    std::string out = std::format("{}\tfiles\tstored_bytes\tunpacked_bytes\tshader_files\tshader_variations\tembedded_bntx\t{}\n", key, kinds);
    for (const auto& [k, s] : v)
        out += std::format("{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\n", k, s.files, s.stored, s.unpacked, s.shaders, s.variations, s.bntx, top(s.kinds));
    return out;
}

}  // namespace

void write_asset_census(const fs::path& romfs, const fs::path& knowledge, JsonWriter& summary) {
    if (!fs::is_directory(romfs)) fail("{} does not exist; run ttyd-tool extract first", display(romfs));
    std::vector<FileFacts> files;
    for (const auto& e : fs::recursive_directory_iterator(romfs)) {
        if (!e.is_regular_file()) continue;
        FileFacts f;
        f.path = display(fs::relative(e.path(), romfs).generic_string());
        f.extension = extension_of(display(e.path().filename()));
        const size_t slash = f.path.find('/');
        f.directory = slash == std::string::npos ? "(root)" : f.path.substr(0, slash);
        files.push_back(std::move(f));
    }
    std::sort(files.begin(), files.end(), [](const FileFacts& a, const FileFacts& b) { return a.path < b.path; });

    // Unpack and scan in parallel; each worker holds at most two file buffers.
    std::atomic<size_t> next{0}, done{0};
    std::mutex error_lock;
    std::string error;
    const unsigned workers = std::clamp(std::thread::hardware_concurrency(), 1u, 6u);
    {
        std::vector<std::jthread> pool;
        for (unsigned w = 0; w < workers; ++w)
            pool.emplace_back([&] {
                for (size_t i; (i = next++) < files.size();) {
                    FileFacts& f = files[i];
                    try {
                        std::vector<u8> bytes = read_file(romfs / utf8_path(f.path));
                        f.stored = bytes.size();
                        if (bytes.size() >= 4 && load<u32>(bytes.data()) == kZstdMagic) {
                            f.zstd = true;
                            bytes = unpack_zstd(bytes, f.path, f.zstd_checksum);
                        }
                        f.unpacked = bytes.size();
                        f.magic = magic_text(std::span(bytes).first(std::min<size_t>(bytes.size(), 4)));
                        scan_containers(bytes, f);
                        if (bytes.size() >= 4 && load<u32>(bytes.data()) == 0x464C457F) scan_elf(bytes, f);
                    } catch (const std::exception& e) {
                        const std::lock_guard lock(error_lock);
                        if (error.empty()) error = e.what();
                    }
                    if (++done % 2000 == 0) std::println(stderr, "  assets: {} of {} files", done.load(), files.size());
                }
            });
    }
    if (!error.empty()) fail("{}", error);

    std::map<std::string, Stats> by_extension, by_directory, by_magic;
    Stats total;
    u64 zstd_files = 0, zstd_checksummed = 0;
    std::string shader_rows = "path\toffset\tsize\tbnsh_version\tapi\tapi_version\tcode_type\tcompiler_version\tvariations\n";
    std::map<std::string, u64> shader_kinds;
    for (const auto& f : files) {
        u64 variations = 0;
        for (const auto& s : f.shaders) {
            variations += s.variations;
            shader_rows += std::format("{}\t0x{:x}\t{}\t0x{:x}\t{}\t{}\t{}\t0x{:x}\t{}\n", f.path, s.offset, s.size, s.version, s.api,
                                       s.api_version, s.code_type, s.compiler_version, s.variations);
            shader_kinds[std::format("api {} code type {}", s.api, s.code_type)]++;
        }
        for (Stats* s : {&by_extension[f.extension], &by_directory[f.directory], &by_magic[f.magic], &total}) {
            s->files++;
            s->stored += f.stored;
            s->unpacked += f.unpacked;
            s->shaders += f.shaders.size();
            s->variations += variations;
            s->bntx += f.embedded_bntx;
        }
        by_extension[f.extension].kinds[f.magic]++;
        by_directory[f.directory].kinds[f.extension]++;
        by_magic[f.magic].kinds[f.extension]++;
        zstd_files += f.zstd;
        zstd_checksummed += f.zstd_checksum;
    }
    write_text(knowledge / "asset_extensions.tsv", table(by_extension, "extension", "unpacked_magic"));
    write_text(knowledge / "asset_directories.tsv", table(by_directory, "directory", "extensions"));
    write_text(knowledge / "asset_magics.tsv", table(by_magic, "unpacked_magic", "extensions"));
    write_text(knowledge / "shader_files.tsv", shader_rows);

    summary.begin_object();
    summary.field("files", total.files).field("stored_bytes", total.stored).field("unpacked_bytes", total.unpacked);
    summary.field("zstd_files", zstd_files).field("zstd_files_with_checksum", zstd_checksummed);
    summary.field("extensions", by_extension.size()).field("top_level_directories", by_directory.size());
    summary.key("shaders").begin_object();
    u64 shader_holders = 0;
    for (const auto& f : files) shader_holders += !f.shaders.empty();
    summary.field("bnsh_files", total.shaders).field("variations", total.variations).field("files_containing_bnsh", shader_holders);
    summary.key("kinds").begin_object();
    for (const auto& [k, n] : shader_kinds) summary.field(k, n);
    summary.end_object();
    summary.end_object();
    summary.field("embedded_bntx", total.bntx);
    u64 elf_files = 0, elf_with_code = 0, elf_undefined = 0;
    std::map<u32, u64> elf_relocations;
    for (const auto& f : files) {
        if (!f.elf) continue;
        ++elf_files;
        elf_with_code += f.elf_code_bytes != 0;
        elf_undefined += f.elf_undefined_symbols;
        for (const auto& [type, n] : f.elf_relocations) elf_relocations[type] += n;
    }
    summary.key("elf_objects").begin_object();
    summary.field("files", elf_files).field("files_with_code", elf_with_code).field("undefined_symbols", elf_undefined);
    summary.key("relocations_by_type").begin_object();
    for (const auto& [type, n] : elf_relocations) summary.field(std::to_string(type), n);
    summary.end_object();
    summary.end_object();
    summary.field("files_written", "asset_extensions.tsv, asset_directories.tsv, asset_magics.tsv, shader_files.tsv");
    summary.end_object();
}

}  // namespace ttyd
