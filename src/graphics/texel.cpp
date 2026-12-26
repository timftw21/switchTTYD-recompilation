// Texel decoding for the read-back diagnostics (texel.h).

#include "graphics/texel.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <format>
#include <limits>
#include <string>

namespace ttyd::texel {

namespace {

float half_to_float(u16 h) {
    const u32 sign = (h >> 15) & 1, exponent = (h >> 10) & 0x1F, mantissa = h & 0x3FF;
    float v;
    if (exponent == 0) v = std::ldexp(static_cast<float>(mantissa), -24);
    else if (exponent == 31) v = mantissa ? std::numeric_limits<float>::quiet_NaN() : std::numeric_limits<float>::infinity();
    else v = std::ldexp(static_cast<float>(mantissa | 0x400), static_cast<int>(exponent) - 25);
    return sign ? -v : v;
}

// An unsigned small float: `exponent_bits` of exponent (bias 15) and `mantissa_bits`.
float small_float(u32 bits, u32 exponent_bits, u32 mantissa_bits) {
    const u32 mantissa = bits & ((1u << mantissa_bits) - 1), exponent = (bits >> mantissa_bits) & ((1u << exponent_bits) - 1);
    if (exponent == 0) return std::ldexp(static_cast<float>(mantissa), -14 - static_cast<int>(mantissa_bits));
    if (exponent == (1u << exponent_bits) - 1) return mantissa ? std::numeric_limits<float>::quiet_NaN() : std::numeric_limits<float>::infinity();
    return std::ldexp(1.0f + static_cast<float>(mantissa) / static_cast<float>(1u << mantissa_bits), static_cast<int>(exponent) - 15);
}

void bc4_block(const u8* b, float out[16], bool snorm = false) {
    const auto endpoint = [&](u8 value) { return snorm ? std::max(-1.0f, static_cast<s8>(value) / 127.0f) : value / 255.0f; };
    const float r0 = endpoint(b[0]), r1 = endpoint(b[1]);
    float palette[8] = {r0, r1};
    if (r0 > r1) {
        for (int i = 1; i < 7; ++i) palette[1 + i] = ((7 - i) * r0 + i * r1) / 7.0f;
    } else {
        for (int i = 1; i < 5; ++i) palette[1 + i] = ((5 - i) * r0 + i * r1) / 5.0f;
        palette[6] = snorm ? -1.0f : 0.0f;
        palette[7] = 1.0f;
    }
    u64 bits = 0;
    for (int i = 0; i < 6; ++i) bits |= u64{b[2 + i]} << (8 * i);
    for (int i = 0; i < 16; ++i) out[i] = palette[(bits >> (3 * i)) & 7];
}

void bc1_block(const u8* b, float out[16][3], bool* transparent, bool four_colors) {
    const u16 c0 = static_cast<u16>(b[0] | (b[1] << 8)), c1 = static_cast<u16>(b[2] | (b[3] << 8));
    auto unpack = [](u16 c, float rgb[3]) {
        rgb[0] = ((c >> 11) & 31) / 31.0f;
        rgb[1] = ((c >> 5) & 63) / 63.0f;
        rgb[2] = (c & 31) / 31.0f;
    };
    float palette[4][3];
    unpack(c0, palette[0]);
    unpack(c1, palette[1]);
    for (int k = 0; k < 3; ++k) {
        if (four_colors || c0 > c1) {
            palette[2][k] = (2 * palette[0][k] + palette[1][k]) / 3.0f;
            palette[3][k] = (palette[0][k] + 2 * palette[1][k]) / 3.0f;
        } else {
            palette[2][k] = (palette[0][k] + palette[1][k]) / 2.0f;
            palette[3][k] = 0.0f;
        }
    }
    u32 indices = b[4] | (b[5] << 8) | (b[6] << 16) | (u32{b[7]} << 24);
    for (int i = 0; i < 16; ++i) {
        const u32 index = (indices >> (2 * i)) & 3;
        for (int k = 0; k < 3; ++k) out[i][k] = palette[index][k];
        transparent[i] = c0 <= c1 && index == 3;
    }
}

}  // namespace

bool describe(VkFormat f, Desc& d) {
    auto set = [&](u32 channels, u32 bits, Kind kind) {
        d.channels = channels;
        d.bits = bits;
        d.bytes = channels * bits / 8;
        d.kind = kind;
        d.packed = false;
        return true;
    };
    switch (f) {
        case VK_FORMAT_R8_UNORM: return set(1, 8, Kind::Unorm);
        case VK_FORMAT_R8G8_UNORM: return set(2, 8, Kind::Unorm);
        case VK_FORMAT_R8G8B8_UNORM: return set(3, 8, Kind::Unorm);
        case VK_FORMAT_R8G8B8A8_UNORM:
        case VK_FORMAT_R8G8B8A8_SRGB:
        case VK_FORMAT_B8G8R8A8_UNORM:
        case VK_FORMAT_B8G8R8A8_SRGB: return set(4, 8, Kind::Unorm);
        case VK_FORMAT_R8_SNORM: return set(1, 8, Kind::Snorm);
        case VK_FORMAT_R8G8_SNORM: return set(2, 8, Kind::Snorm);
        case VK_FORMAT_R8G8B8_SNORM: return set(3, 8, Kind::Snorm);
        case VK_FORMAT_R8G8B8A8_SNORM: return set(4, 8, Kind::Snorm);
        case VK_FORMAT_R8_UINT: return set(1, 8, Kind::Uint);
        case VK_FORMAT_S8_UINT: return set(1, 8, Kind::Uint);
        case VK_FORMAT_R8G8_UINT: return set(2, 8, Kind::Uint);
        case VK_FORMAT_R8G8B8_UINT: return set(3, 8, Kind::Uint);
        case VK_FORMAT_R8G8B8A8_UINT: return set(4, 8, Kind::Uint);
        case VK_FORMAT_R8_SINT: return set(1, 8, Kind::Sint);
        case VK_FORMAT_R8G8_SINT: return set(2, 8, Kind::Sint);
        case VK_FORMAT_R8G8B8_SINT: return set(3, 8, Kind::Sint);
        case VK_FORMAT_R8G8B8A8_SINT: return set(4, 8, Kind::Sint);
        case VK_FORMAT_R16_UNORM:
        case VK_FORMAT_D16_UNORM: return set(1, 16, Kind::Unorm);
        case VK_FORMAT_R16G16_UNORM: return set(2, 16, Kind::Unorm);
        case VK_FORMAT_R16G16B16_UNORM: return set(3, 16, Kind::Unorm);
        case VK_FORMAT_R16G16B16A16_UNORM: return set(4, 16, Kind::Unorm);
        case VK_FORMAT_R16_SNORM: return set(1, 16, Kind::Snorm);
        case VK_FORMAT_R16G16_SNORM: return set(2, 16, Kind::Snorm);
        case VK_FORMAT_R16G16B16_SNORM: return set(3, 16, Kind::Snorm);
        case VK_FORMAT_R16G16B16A16_SNORM: return set(4, 16, Kind::Snorm);
        case VK_FORMAT_R16_UINT: return set(1, 16, Kind::Uint);
        case VK_FORMAT_R16G16_UINT: return set(2, 16, Kind::Uint);
        case VK_FORMAT_R16G16B16_UINT: return set(3, 16, Kind::Uint);
        case VK_FORMAT_R16G16B16A16_UINT: return set(4, 16, Kind::Uint);
        case VK_FORMAT_R16_SINT: return set(1, 16, Kind::Sint);
        case VK_FORMAT_R16G16_SINT: return set(2, 16, Kind::Sint);
        case VK_FORMAT_R16G16B16_SINT: return set(3, 16, Kind::Sint);
        case VK_FORMAT_R16G16B16A16_SINT: return set(4, 16, Kind::Sint);
        case VK_FORMAT_R16_SFLOAT: return set(1, 16, Kind::Float);
        case VK_FORMAT_R16G16_SFLOAT: return set(2, 16, Kind::Float);
        case VK_FORMAT_R16G16B16_SFLOAT: return set(3, 16, Kind::Float);
        case VK_FORMAT_R16G16B16A16_SFLOAT: return set(4, 16, Kind::Float);
        case VK_FORMAT_R32_SFLOAT:
        case VK_FORMAT_D32_SFLOAT:
        case VK_FORMAT_D32_SFLOAT_S8_UINT: return set(1, 32, Kind::Float);
        case VK_FORMAT_R32G32_SFLOAT: return set(2, 32, Kind::Float);
        case VK_FORMAT_R32G32B32_SFLOAT: return set(3, 32, Kind::Float);
        case VK_FORMAT_R32G32B32A32_SFLOAT: return set(4, 32, Kind::Float);
        case VK_FORMAT_R32_UINT: return set(1, 32, Kind::Uint);
        case VK_FORMAT_R32G32_UINT: return set(2, 32, Kind::Uint);
        case VK_FORMAT_R32G32B32_UINT: return set(3, 32, Kind::Uint);
        case VK_FORMAT_R32G32B32A32_UINT: return set(4, 32, Kind::Uint);
        case VK_FORMAT_R32_SINT: return set(1, 32, Kind::Sint);
        case VK_FORMAT_R32G32_SINT: return set(2, 32, Kind::Sint);
        case VK_FORMAT_R32G32B32_SINT: return set(3, 32, Kind::Sint);
        case VK_FORMAT_R32G32B32A32_SINT: return set(4, 32, Kind::Sint);
        case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
        case VK_FORMAT_A2B10G10R10_UINT_PACK32:
            set(4, 32, f == VK_FORMAT_A2B10G10R10_UINT_PACK32 ? Kind::Uint : Kind::Unorm);
            d.bytes = 4;
            d.packed = true;
            return true;
        case VK_FORMAT_B10G11R11_UFLOAT_PACK32:
            set(3, 32, Kind::Float);
            d.bytes = 4;
            d.packed = true;
            return true;
        case VK_FORMAT_X8_D24_UNORM_PACK32:
        case VK_FORMAT_D24_UNORM_S8_UINT:
            set(1, 32, Kind::Unorm);
            d.bytes = 4;
            d.packed = true;
            return true;
        default: return false;
    }
}

void decode_one(VkFormat f, const Desc& d, const u8* in, float v[4]) {
    v[0] = v[1] = v[2] = v[3] = 0.0f;
    if (d.packed) {
        u32 w;
        std::memcpy(&w, in, 4);
        if (f == VK_FORMAT_B10G11R11_UFLOAT_PACK32) {
            v[0] = small_float(w & 0x7FF, 5, 6);
            v[1] = small_float((w >> 11) & 0x7FF, 5, 6);
            v[2] = small_float((w >> 22) & 0x3FF, 5, 5);
        } else if (f == VK_FORMAT_X8_D24_UNORM_PACK32 || f == VK_FORMAT_D24_UNORM_S8_UINT) {
            v[0] = static_cast<float>(w & 0xFFFFFF) / 16777215.0f;
        } else {
            const bool norm = d.kind == Kind::Unorm;
            v[0] = static_cast<float>(w & 0x3FF) / (norm ? 1023.0f : 1.0f);
            v[1] = static_cast<float>((w >> 10) & 0x3FF) / (norm ? 1023.0f : 1.0f);
            v[2] = static_cast<float>((w >> 20) & 0x3FF) / (norm ? 1023.0f : 1.0f);
            v[3] = static_cast<float>(w >> 30) / (norm ? 3.0f : 1.0f);
        }
        return;
    }
    for (u32 c = 0; c < d.channels && c < 4; ++c) {
        const u8* q = in + c * (d.bits / 8);
        switch (d.bits) {
            case 8: {
                const u8 raw = q[0];
                v[c] = d.kind == Kind::Unorm ? raw / 255.0f : d.kind == Kind::Snorm ? std::max(static_cast<s8>(raw) / 127.0f, -1.0f) : d.kind == Kind::Sint ? static_cast<float>(static_cast<s8>(raw)) : static_cast<float>(raw);
                break;
            }
            case 16: {
                u16 raw;
                std::memcpy(&raw, q, 2);
                v[c] = d.kind == Kind::Unorm ? raw / 65535.0f : d.kind == Kind::Snorm ? std::max(static_cast<s16>(raw) / 32767.0f, -1.0f) : d.kind == Kind::Sint ? static_cast<float>(static_cast<s16>(raw))
                       : d.kind == Kind::Float ? half_to_float(raw) : static_cast<float>(raw);
                break;
            }
            default: {
                u32 raw;
                std::memcpy(&raw, q, 4);
                v[c] = d.kind == Kind::Float ? std::bit_cast<float>(raw) : d.kind == Kind::Sint ? static_cast<float>(static_cast<s32>(raw)) : static_cast<float>(raw);
            }
        }
    }
    if (f == VK_FORMAT_B8G8R8A8_UNORM || f == VK_FORMAT_B8G8R8A8_SRGB) std::swap(v[0], v[2]);
}

void decode(VkFormat f, const Desc& d, const u8* data, u64 pixels, std::vector<float>& out) {
    out.assign(pixels * 4, 0.0f);
    for (u64 p = 0; p < pixels; ++p) decode_one(f, d, data + p * d.bytes, &out[p * 4]);
}

bool bc_format(VkFormat f) {
    switch (f) {
        case VK_FORMAT_BC1_RGB_UNORM_BLOCK: case VK_FORMAT_BC1_RGB_SRGB_BLOCK: case VK_FORMAT_BC1_RGBA_UNORM_BLOCK: case VK_FORMAT_BC1_RGBA_SRGB_BLOCK:
        case VK_FORMAT_BC3_UNORM_BLOCK: case VK_FORMAT_BC3_SRGB_BLOCK: case VK_FORMAT_BC4_SNORM_BLOCK: case VK_FORMAT_BC5_SNORM_BLOCK: case VK_FORMAT_BC4_UNORM_BLOCK: case VK_FORMAT_BC5_UNORM_BLOCK: return true;
        default: return false;
    }
}

bool bc_signed(VkFormat f) { return f == VK_FORMAT_BC4_SNORM_BLOCK || f == VK_FORMAT_BC5_SNORM_BLOCK; }

void decode_bc(VkFormat f, u32 block_bytes, const u8* data, u32 width, u32 height, std::vector<float>& out, u32& channels) {
    out.assign(u64{width} * height * 4, 0.0f);
    const u32 bw = (width + 3) / 4, bh = (height + 3) / 4;
    const bool bc4 = f == VK_FORMAT_BC4_UNORM_BLOCK || f == VK_FORMAT_BC4_SNORM_BLOCK;
    const bool bc5 = f == VK_FORMAT_BC5_UNORM_BLOCK || f == VK_FORMAT_BC5_SNORM_BLOCK;
    const bool bc3 = block_bytes == 16 && !bc5;
    channels = bc4 ? 1 : bc5 ? 2 : 4;
    for (u32 by = 0; by < bh; ++by)
        for (u32 bx = 0; bx < bw; ++bx) {
            const u8* block = data + (u64{by} * bw + bx) * block_bytes;
            float rgb[16][3] = {}, a[16], g[16];
            bool clear[16] = {};
            std::fill(a, a + 16, 1.0f);
            if (bc4) bc4_block(block, a, bc_signed(f));
            else if (bc5) {
                bc4_block(block, a, bc_signed(f));
                bc4_block(block + 8, g, bc_signed(f));
            } else {
                if (bc3) bc4_block(block, a);
                bc1_block(block + (bc3 ? 8 : 0), rgb, clear, bc3);
            }
            for (u32 i = 0; i < 16; ++i) {
                const u32 x = bx * 4 + (i & 3), y = by * 4 + (i >> 2);
                if (x >= width || y >= height) continue;
                float* px = &out[(u64{y} * width + x) * 4];
                if (bc4) px[0] = a[i];
                else if (bc5) {
                    px[0] = a[i];
                    px[1] = g[i];
                } else {
                    px[0] = rgb[i][0];
                    px[1] = rgb[i][1];
                    px[2] = rgb[i][2];
                    px[3] = bc3 ? a[i] : (clear[i] && (f == VK_FORMAT_BC1_RGBA_UNORM_BLOCK || f == VK_FORMAT_BC1_RGBA_SRGB_BLOCK) ? 0.0f : 1.0f);
                }
            }
        }
}

bool preview_as_float(VkFormat format, const Desc& desc) { return desc.kind == Kind::Float && format != VK_FORMAT_D32_SFLOAT && format != VK_FORMAT_D32_SFLOAT_S8_UINT; }

u8 preview_byte(float v, Kind kind, bool float_format) {
    if (std::isnan(v)) return 255;
    if (float_format) {
        if (std::isinf(v)) return v > 0 ? 255 : 0;
        const float t = v <= 0 ? 0.0f : v / (1.0f + v);
        return static_cast<u8>(std::lround(std::clamp(t, 0.0f, 1.0f) * 255.0f));
    }
    if (kind == Kind::Uint || kind == Kind::Sint) return static_cast<u8>(std::clamp(v, 0.0f, 255.0f));
    if (kind == Kind::Snorm) v = 0.5f * (v + 1.0f);
    return static_cast<u8>(std::lround(std::clamp(v, 0.0f, 1.0f) * 255.0f));
}

bool can_hold_nan(VkFormat f) {
    switch (f) {
        case VK_FORMAT_R16_SFLOAT: case VK_FORMAT_R16G16_SFLOAT: case VK_FORMAT_R16G16B16_SFLOAT: case VK_FORMAT_R16G16B16A16_SFLOAT:
        case VK_FORMAT_R32_SFLOAT: case VK_FORMAT_R32G32_SFLOAT: case VK_FORMAT_R32G32B32_SFLOAT: case VK_FORMAT_R32G32B32A32_SFLOAT:
        case VK_FORMAT_B10G11R11_UFLOAT_PACK32: case VK_FORMAT_D32_SFLOAT: case VK_FORMAT_D32_SFLOAT_S8_UINT: return true;
        default: return false;
    }
}

const char* format_name(VkFormat f) {
    switch (f) {
#define TTYD_FORMAT(name) \
    case VK_FORMAT_##name: return #name;
        TTYD_FORMAT(R8_UNORM) TTYD_FORMAT(R8G8_UNORM) TTYD_FORMAT(R8G8B8A8_UNORM) TTYD_FORMAT(R8G8B8A8_SRGB) TTYD_FORMAT(B8G8R8A8_UNORM) TTYD_FORMAT(B8G8R8A8_SRGB)
        TTYD_FORMAT(R8_SNORM) TTYD_FORMAT(R8G8_SNORM) TTYD_FORMAT(R8G8B8A8_SNORM) TTYD_FORMAT(R8_UINT) TTYD_FORMAT(R8G8_UINT) TTYD_FORMAT(R8G8B8A8_UINT) TTYD_FORMAT(R8_SINT)
        TTYD_FORMAT(R16_UNORM) TTYD_FORMAT(R16G16_UNORM) TTYD_FORMAT(R16G16B16A16_UNORM) TTYD_FORMAT(R16_SFLOAT) TTYD_FORMAT(R16G16_SFLOAT) TTYD_FORMAT(R16G16B16A16_SFLOAT)
        TTYD_FORMAT(R16_UINT) TTYD_FORMAT(R16G16_UINT) TTYD_FORMAT(R16G16B16A16_UINT) TTYD_FORMAT(R32_SFLOAT) TTYD_FORMAT(R32G32_SFLOAT) TTYD_FORMAT(R32G32B32A32_SFLOAT)
        TTYD_FORMAT(R32_UINT) TTYD_FORMAT(R32G32_UINT) TTYD_FORMAT(R32G32B32A32_UINT) TTYD_FORMAT(R32_SINT) TTYD_FORMAT(A2B10G10R10_UNORM_PACK32) TTYD_FORMAT(A2B10G10R10_UINT_PACK32)
        TTYD_FORMAT(B10G11R11_UFLOAT_PACK32) TTYD_FORMAT(D16_UNORM) TTYD_FORMAT(X8_D24_UNORM_PACK32) TTYD_FORMAT(D24_UNORM_S8_UINT) TTYD_FORMAT(D32_SFLOAT) TTYD_FORMAT(D32_SFLOAT_S8_UINT)
        TTYD_FORMAT(S8_UINT) TTYD_FORMAT(BC1_RGB_UNORM_BLOCK) TTYD_FORMAT(BC1_RGB_SRGB_BLOCK) TTYD_FORMAT(BC1_RGBA_UNORM_BLOCK) TTYD_FORMAT(BC1_RGBA_SRGB_BLOCK) TTYD_FORMAT(BC2_UNORM_BLOCK)
        TTYD_FORMAT(BC2_SRGB_BLOCK) TTYD_FORMAT(BC3_UNORM_BLOCK) TTYD_FORMAT(BC3_SRGB_BLOCK) TTYD_FORMAT(BC4_UNORM_BLOCK) TTYD_FORMAT(BC4_SNORM_BLOCK) TTYD_FORMAT(BC5_UNORM_BLOCK)
        TTYD_FORMAT(BC5_SNORM_BLOCK) TTYD_FORMAT(BC6H_UFLOAT_BLOCK) TTYD_FORMAT(BC6H_SFLOAT_BLOCK) TTYD_FORMAT(BC7_UNORM_BLOCK) TTYD_FORMAT(BC7_SRGB_BLOCK)
#undef TTYD_FORMAT
        default: {
            thread_local std::string text;
            text = std::format("VkFormat {}", static_cast<int>(f));
            return text.c_str();
        }
    }
}

}  // namespace ttyd::texel
