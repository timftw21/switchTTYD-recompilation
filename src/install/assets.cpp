#include "install/assets.h"

#include <atomic>
#include <map>
#include <mutex>
#include <set>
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

// The textures of one image format in the BNTX containers found (BNTX format: the type in the high byte, the data type below it).
struct TextureFormatFacts {
    u64 textures = 0, containers = 0, standalone = 0, embedded = 0, arrays = 0, with_mips = 0;
    u64 by_dimension[4] = {};  // 0 (not set), 1 = 1D, 2 = 2D, 3 and more
    u32 max_width = 0, max_height = 0, max_depth = 0;
};

struct FileFacts {
    std::string path, extension, directory;
    u64 stored = 0, unpacked = 0;
    std::string magic;  // of the unpacked content
    bool zstd = false, zstd_checksum = false;
    u32 embedded_bntx = 0, bntx_bad = 0;
    std::map<u32, TextureFormatFacts> bntx_formats;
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
    const auto headers = slice(d, shoff, u64{count} * entsize);
    for (u16 i = 0; i < count; ++i) {
        const auto header = headers.subspan(u64{i} * entsize, entsize);
        const u32 type = load<u32>(header, 4);
        if (type == 0 || type == 8) continue;  // NULL and NOBITS have no file data
        const u64 flags = load<u64>(header, 8), offset = load<u64>(header, 0x18), size = load<u64>(header, 0x20);
        const auto section = slice(d, offset, size);
        if (flags & 4) f.elf_code_bytes += size;  // SHF_EXECINSTR
        if (type == 2) {                                           // SHT_SYMTAB
            for (u64 s = 24; s + 24 <= size; s += 24)
                if (load<u32>(section, s) != 0 && load<u16>(section, s + 6) == 0) ++f.elf_undefined_symbols;
        } else if (type == 4) {  // SHT_RELA
            for (u64 r = 0; r + 24 <= size; r += 24) f.elf_relocations[load<u32>(section, r + 8)]++;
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
    std::unique_ptr<ZSTD_DStream, decltype(&ZSTD_freeDStream)> stream(ZSTD_createDStream(), ZSTD_freeDStream);
    if (!stream) fail("{}: cannot allocate zstd stream", path);
    ZSTD_inBuffer input{in.data(), in.size(), 0};
    std::vector<u8> chunk(ZSTD_DStreamOutSize());
    for (;;) {
        ZSTD_outBuffer output{chunk.data(), chunk.size(), 0};
        const size_t r = ZSTD_decompressStream(stream.get(), &output, &input);
        if (ZSTD_isError(r)) fail("{}: zstd error: {}", path, ZSTD_getErrorName(r));
        out.insert(out.end(), chunk.begin(), chunk.begin() + static_cast<std::ptrdiff_t>(output.pos));
        if (input.pos != input.size) continue;
        if (r == 0) break;
        if (output.pos < output.size) fail("{}: truncated zstd frame", path);
    }
    return out;
}

// The textures of one BNTX container, read at `at` in `data`: "BNTX", then the "NX  " block at +0x20 (texture count at +4, the offset of the u64
// array of texture records at +8, relative to the BNTX), and each record is a "BRTI" block: +0x11 dimension, +0x16 mip count, +0x1C u32 format
// (the format type in the high byte, the data type below it), +0x24 width, +0x28 height, +0x2C depth, +0x30 array length. A record that does not
// check out is counted as bad and skipped.
void parse_bntx(std::span<const u8> data, u64 at, FileFacts& facts) {
    const bool standalone = facts.extension.starts_with("bntx");
    data = data.subspan(at);
    if (data.size() < 0x30 || load<u32>(data, 0x20) != 0x2020584E) {
        ++facts.bntx_bad;
        return;
    }
    const u32 count = load<u32>(data, 0x24);
    const u64 array = load<u64>(data, 0x28);
    if (count > 4096 || array > data.size() || u64{count} * 8 > data.size() - array) {
        ++facts.bntx_bad;
        return;
    }
    std::set<u32> formats_here;
    for (u32 i = 0; i < count; ++i) {
        const u64 brti = load<u64>(data, array + u64{i} * 8);
        if (brti > data.size() || data.size() - brti < 0x38 || load<u32>(data, brti) != 0x49545242) {  // "BRTI"
            ++facts.bntx_bad;
            continue;
        }
        const u32 format = load<u32>(data, brti + 0x1C), width = load<u32>(data, brti + 0x24), height = load<u32>(data, brti + 0x28);
        const u32 depth = load<u32>(data, brti + 0x2C), layers = load<u32>(data, brti + 0x30);
        const u8 dimension = load<u8>(data, brti + 0x11);
        const u16 mips = load<u16>(data, brti + 0x16);
        TextureFormatFacts& f = facts.bntx_formats[format];
        ++f.textures;
        (standalone ? f.standalone : f.embedded) += 1;
        ++f.by_dimension[std::min<u8>(dimension, 3)];
        f.arrays += layers > 1;
        f.with_mips += mips > 1;
        f.max_width = std::max(f.max_width, width);
        f.max_height = std::max(f.max_height, height);
        f.max_depth = std::max(f.max_depth, depth);
        formats_here.insert(format);
    }
    for (const u32 format : formats_here) ++facts.bntx_formats[format].containers;
}

// Finds nn::gfx shader files (BNSH) and texture files (BNTX) on 8-byte boundaries,
// where nn::util binary files are always aligned.
void scan_containers(std::span<const u8> data, FileFacts& facts) {
    for (u64 at = 0; at + 0x20 <= data.size(); at += 8) {
        const u32 word = load<u32>(data.data() + at);
        if (word == 0x58544E42 && load<u32>(data.data() + at + 4) == 0) {  // "BNTX\0\0\0\0"
            ++facts.embedded_bntx;
            parse_bntx(data, at, facts);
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

// A BNTX image format as the public descriptions of the container name it: the type in the high byte of the u32, the data type in the low byte.
// The block shape and bytes per block follow from the type (a block is one texel for the uncompressed types).
struct TextureFormatInfo {
    std::string name;
    u32 block_width = 1, block_height = 1, bytes_per_block = 0;  // 0: not known
    bool bc = false, astc = false;
};

TextureFormatInfo texture_format_info(u32 code) {
    struct Type {
        u32 id;
        const char* name;
        u32 bytes, block_width, block_height;
    };
    static const Type types[] = {
        {0x01, "R4_G4", 1, 1, 1}, {0x02, "R8", 1, 1, 1}, {0x03, "R4_G4_B4_A4", 2, 1, 1}, {0x04, "A4_B4_G4_R4", 2, 1, 1}, {0x05, "R5_G5_B5_A1", 2, 1, 1}, {0x06, "A1_B5_G5_R5", 2, 1, 1},
        {0x07, "R5_G6_B5", 2, 1, 1}, {0x08, "B5_G6_R5", 2, 1, 1}, {0x09, "R8_G8", 2, 1, 1}, {0x0a, "R16", 2, 1, 1}, {0x0b, "R8_G8_B8_A8", 4, 1, 1}, {0x0c, "B8_G8_R8_A8", 4, 1, 1},
        {0x0d, "R9_G9_B9_E5", 4, 1, 1}, {0x0e, "R10_G10_B10_A2", 4, 1, 1}, {0x0f, "R11_G11_B10", 4, 1, 1}, {0x10, "B10_G11_R11", 4, 1, 1}, {0x11, "R16_G16", 4, 1, 1}, {0x12, "R24_G8", 4, 1, 1},
        {0x13, "R32", 4, 1, 1}, {0x14, "R16_G16_B16_A16", 8, 1, 1}, {0x15, "R32_G8_X24", 8, 1, 1}, {0x16, "R32_G32", 8, 1, 1}, {0x17, "R32_G32_B32", 12, 1, 1}, {0x18, "R32_G32_B32_A32", 16, 1, 1},
        {0x1a, "BC1", 8, 4, 4}, {0x1b, "BC2", 16, 4, 4}, {0x1c, "BC3", 16, 4, 4}, {0x1d, "BC4", 8, 4, 4}, {0x1e, "BC5", 16, 4, 4}, {0x1f, "BC6H", 16, 4, 4}, {0x20, "BC7", 16, 4, 4},
        {0x21, "EAC_R11", 8, 4, 4}, {0x22, "EAC_R11_G11", 16, 4, 4}, {0x23, "ETC1", 8, 4, 4}, {0x24, "ETC2", 8, 4, 4}, {0x25, "ETC2_MASK", 8, 4, 4}, {0x26, "ETC2_ALPHA", 16, 4, 4},
        {0x2d, "ASTC_4x4", 16, 4, 4}, {0x2e, "ASTC_5x4", 16, 5, 4}, {0x2f, "ASTC_5x5", 16, 5, 5}, {0x30, "ASTC_6x5", 16, 6, 5}, {0x31, "ASTC_6x6", 16, 6, 6}, {0x32, "ASTC_8x5", 16, 8, 5},
        {0x33, "ASTC_8x6", 16, 8, 6}, {0x34, "ASTC_8x8", 16, 8, 8}, {0x35, "ASTC_10x5", 16, 10, 5}, {0x36, "ASTC_10x6", 16, 10, 6}, {0x37, "ASTC_10x8", 16, 10, 8}, {0x38, "ASTC_10x10", 16, 10, 10},
        {0x39, "ASTC_12x10", 16, 12, 10}, {0x3a, "ASTC_12x12", 16, 12, 12},
    };
    static const char* const data_names[] = {"", "UNORM", "SNORM", "UINT", "SINT", "FLOAT", "SRGB"};
    TextureFormatInfo info;
    const u32 type = code >> 8, data = code & 0xFF;
    const std::string data_name = data < std::size(data_names) && data != 0 ? data_names[data] : std::format("data_0x{:02x}", data);
    for (const Type& t : types) {
        if (t.id != type) continue;
        info.name = std::format("{}_{}", t.name, data_name);
        info.bytes_per_block = t.bytes;
        info.block_width = t.block_width;
        info.block_height = t.block_height;
        info.bc = type >= 0x1a && type <= 0x20;
        info.astc = type >= 0x2d && type <= 0x3a;
        return info;
    }
    info.name = std::format("type_0x{:02x}_{}", type, data_name);
    return info;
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
        f.path = display(fs::relative(e.path(), romfs));
        std::replace(f.path.begin(), f.path.end(), '\\', '/');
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
    const unsigned workers = std::clamp(std::thread::hardware_concurrency(), 1u, 3u);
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

    // The texture formats of every BNTX container: standalone files and the ones inside models.
    std::map<u32, TextureFormatFacts> formats;
    u64 bntx_bad = 0;
    for (const auto& f : files) {
        bntx_bad += f.bntx_bad;
        for (const auto& [code, t] : f.bntx_formats) {
            TextureFormatFacts& sum = formats[code];
            sum.textures += t.textures;
            sum.containers += t.containers;
            sum.standalone += t.standalone;
            sum.embedded += t.embedded;
            sum.arrays += t.arrays;
            sum.with_mips += t.with_mips;
            for (int d = 0; d < 4; ++d) sum.by_dimension[d] += t.by_dimension[d];
            sum.max_width = std::max(sum.max_width, t.max_width);
            sum.max_height = std::max(sum.max_height, t.max_height);
            sum.max_depth = std::max(sum.max_depth, t.max_depth);
        }
    }
    std::string texture_rows = "format\tname\tblock\tbytes_per_block\ttextures\tcontainers\tstandalone\tembedded\t1d\t2d\t3d_or_more\tarrays\twith_mips\tmax_width\tmax_height\tmax_depth\n";
    u64 texture_total = 0, texture_astc = 0, texture_bc = 0;
    for (const auto& [code, t] : formats) {
        const TextureFormatInfo info = texture_format_info(code);
        texture_rows += std::format("0x{:04x}\t{}\t{}x{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\n", code, info.name, info.block_width, info.block_height, info.bytes_per_block, t.textures, t.containers,
                                    t.standalone, t.embedded, t.by_dimension[1], t.by_dimension[2], t.by_dimension[3], t.arrays, t.with_mips, t.max_width, t.max_height, t.max_depth);
        texture_total += t.textures;
        texture_astc += info.astc ? t.textures : 0;
        texture_bc += info.bc ? t.textures : 0;
    }
    write_text(knowledge / "texture_formats.tsv", texture_rows);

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
    summary.key("textures").begin_object().field("textures", texture_total).field("formats", formats.size()).field("block_compressed_bc", texture_bc).field("astc", texture_astc).field("bad_records", bntx_bad).end_object();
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
    summary.field("files_written", "asset_extensions.tsv, asset_directories.tsv, asset_magics.tsv, shader_files.tsv, texture_formats.tsv");
    summary.end_object();
}

}  // namespace ttyd
