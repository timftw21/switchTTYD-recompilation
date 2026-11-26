#include "common/bytes.h"

namespace ttyd {

std::string hex(std::span<const u8> bytes) {
    static constexpr char digits[] = "0123456789abcdef";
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
    const auto end = std::find(bytes.begin(), bytes.end(), u8{0});
    return {reinterpret_cast<const char*>(bytes.data()), static_cast<size_t>(end - bytes.begin())};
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
    return std::format("{} bytes", bytes);
}

}  // namespace ttyd
