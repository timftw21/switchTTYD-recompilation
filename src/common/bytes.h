#pragma once
// Integer types, bounds-checked little-endian reads and the Failure exception
// that every ttyd-tool command reports to the user.

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <format>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace ttyd {

using u8 = std::uint8_t;
using u16 = std::uint16_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;
using s8 = std::int8_t;
using s16 = std::int16_t;
using s32 = std::int32_t;
using s64 = std::int64_t;

static_assert(std::endian::native == std::endian::little, "the host and the Switch are both little-endian");

// A failure the user should read: bad or unsupported files, missing keys, failed checks.
struct Failure : std::runtime_error {
    using std::runtime_error::runtime_error;
};

template <class... Args>
[[noreturn]] void fail(std::format_string<Args...> format, Args&&... args) {
    throw Failure(std::format(format, std::forward<Args>(args)...));
}

template <class T>
T load(const u8* p) {
    static_assert(std::is_trivially_copyable_v<T>);
    T value;
    std::memcpy(&value, p, sizeof(T));
    return value;
}

// Bounds-checked little-endian read.
template <class T>
T load(std::span<const u8> bytes, u64 offset) {
    if (offset > bytes.size() || bytes.size() - offset < sizeof(T))
        fail("read of {} bytes at 0x{:x} is outside a {}-byte buffer", sizeof(T), offset, bytes.size());
    return load<T>(bytes.data() + offset);
}

// Bounds-checked sub-range.
inline std::span<const u8> slice(std::span<const u8> bytes, u64 offset, u64 size) {
    if (offset > bytes.size() || bytes.size() - offset < size)
        fail("range 0x{:x}+0x{:x} is outside a {}-byte buffer", offset, size, bytes.size());
    return bytes.subspan(offset, size);
}

inline void store_be64(u8* p, u64 value) {
    value = std::byteswap(value);
    std::memcpy(p, &value, 8);
}

std::string hex(std::span<const u8> bytes);
std::optional<std::vector<u8>> parse_hex(std::string_view text);
std::string_view c_string(std::span<const u8> bytes);  // text up to the first NUL
std::string lower(std::string_view text);
size_t utf8_scalar_size(std::string_view text);  // length of the first Unicode scalar in bytes, or 0 if invalid or empty
std::string format_size(u64 bytes);                      // e.g. "5.08 GiB"

}  // namespace ttyd
