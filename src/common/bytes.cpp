#include "common/bytes.h"

namespace ttyd {

std::string hex(std::span<const u8> bytes) {
    static constexpr char digits[] = "0123456789abcdef";
    if (bytes.size() > std::string{}.max_size() / 2) fail("too many bytes to encode as hex");
    std::string text(bytes.size() * 2, '0');
    for (size_t i = 0; i < bytes.size(); ++i) {
        text[2 * i] = digits[bytes[i] >> 4];
        text[2 * i + 1] = digits[bytes[i] & 15];
    }
    return text;
}

static int nibble(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

std::optional<std::vector<u8>> parse_hex(std::string_view text) {
    if (text.size() % 2 != 0) return std::nullopt;
    std::vector<u8> bytes(text.size() / 2);
    for (size_t i = 0; i < bytes.size(); ++i) {
        const int hi = nibble(text[2 * i]);
        const int lo = nibble(text[2 * i + 1]);
        if (hi < 0 || lo < 0) return std::nullopt;
        bytes[i] = static_cast<u8>(hi << 4 | lo);
    }
    return bytes;
}

std::string_view c_string(std::span<const u8> bytes) {
    if (bytes.empty()) return {};
    const auto end = std::find(bytes.begin(), bytes.end(), u8{0});
    return {reinterpret_cast<const char*>(bytes.data()), static_cast<size_t>(end - bytes.begin())};
}

size_t utf8_scalar_size(std::string_view text) {
    if (text.empty()) return 0;
    const auto lead = static_cast<u8>(text[0]);
    if (lead < 0x80) return 1;
    if (lead < 0xc2 || lead > 0xf4) return 0;
    const size_t length = lead < 0xe0 ? 2 : lead < 0xf0 ? 3 : 4;
    if (text.size() < length) return 0;
    for (size_t i = 1; i < length; ++i)
        if ((static_cast<u8>(text[i]) & 0xc0) != 0x80) return 0;
    const auto second = static_cast<u8>(text[1]);
    // Exclude overlong forms, UTF-16 surrogates and values above U+10FFFF.
    if ((lead == 0xe0 && second < 0xa0) || (lead == 0xed && second >= 0xa0) ||
        (lead == 0xf0 && second < 0x90) || (lead == 0xf4 && second >= 0x90)) return 0;
    return length;
}

std::string lower(std::string_view text) {
    std::string out(text);
    for (char& c : out)
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    return out;
}

std::string format_size(u64 bytes) {
    if (bytes >= (1ull << 30)) return std::format("{:.2f} GiB", static_cast<double>(bytes) / (1ull << 30));
    if (bytes >= (1ull << 20)) return std::format("{:.2f} MiB", static_cast<double>(bytes) / (1ull << 20));
    if (bytes >= (1ull << 10)) return std::format("{:.2f} KiB", static_cast<double>(bytes) / (1ull << 10));
    return std::format("{} {}", bytes, bytes == 1 ? "byte" : "bytes");
}

}  // namespace ttyd
