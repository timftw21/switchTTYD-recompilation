#include "ui/game_font.h"

#define ZSTD_STATIC_LINKING_ONLY  // zstd is linked statically, as in the census (src/install/assets.cpp)
#include <zstd.h>

#include <format>

namespace ttyd {

namespace {

u32 load_be(const u8* p) { return (u32{p[0]} << 24) | (u32{p[1]} << 16) | (u32{p[2]} << 8) | u32{p[3]}; }
void store_be(u8* p, u32 v) {
    p[0] = static_cast<u8>(v >> 24);
    p[1] = static_cast<u8>(v >> 16);
    p[2] = static_cast<u8>(v >> 8);
    p[3] = static_cast<u8>(v);
}

constexpr u32 kSfntTags[] = {0x00010000u, 0x4F54544Fu /* OTTO */, 0x74727565u /* true */};
constexpr u32 kMagic = 0x7F9A0218u;  // the header's first word before encoding (written by encode_nintendo_font; decode does not need it)

}  // namespace

std::vector<u8> decode_nintendo_font(std::span<const u8> file) {
    if (file.size() < 12 || file.size() % 4 != 0) return {};
    for (const u32 tag : kSfntTags) {
        const u32 key = load_be(file.data() + 8) ^ tag;
        if ((load_be(file.data() + 4) ^ key) != file.size() - 8) continue;
        std::vector<u8> out(file.size() - 8);
        for (size_t i = 0; i < out.size(); i += 4) store_be(out.data() + i, load_be(file.data() + 8 + i) ^ key);
        return out;
    }
    return {};
}

std::vector<u8> encode_nintendo_font(std::span<const u8> sfnt, u32 key) {
    std::vector<u8> out(sfnt.size() + 8);
    store_be(out.data(), kMagic ^ key);
    store_be(out.data() + 4, static_cast<u32>(sfnt.size()) ^ key);
    for (size_t i = 0; i + 4 <= sfnt.size(); i += 4) store_be(out.data() + 8 + i, load_be(sfnt.data() + i) ^ key);
    return out;
}

std::vector<u8> load_game_ui_font(const fs::path& romfs, std::string& error) {
    const fs::path path = romfs / "font" / "YoshiFont_EN.bfotf.zst";
    std::vector<u8> packed;
    try {
        packed = read_file(path);
    } catch (const std::exception& e) {
        error = e.what();
        return {};
    }
    const unsigned long long size = ZSTD_findDecompressedSize(packed.data(), packed.size());
    if (size == ZSTD_CONTENTSIZE_ERROR || size == ZSTD_CONTENTSIZE_UNKNOWN || size > (64u << 20)) {
        error = std::format("{}: not a zstd frame with a known size", display(path));
        return {};
    }
    std::vector<u8> file(size);
    const size_t got = ZSTD_decompress(file.data(), file.size(), packed.data(), packed.size());
    if (ZSTD_isError(got) || got != size) {
        error = std::format("{}: zstd error", display(path));
        return {};
    }
    std::vector<u8> font = decode_nintendo_font(file);
    if (font.empty()) error = std::format("{}: not a .bfotf font", display(path));
    return font;
}

}  // namespace ttyd
