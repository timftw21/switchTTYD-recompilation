// run --dump-targets (vk_dump.h).

#include "graphics/vk_dump.h"

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#include <format>
#include <mutex>
#include <thread>

#include "graphics/nvn.h"
#include "graphics/nvn_internal.h"
#include "graphics/vk_draw.h"
#include "graphics/vk_png.h"
#include "graphics/vk_resources.h"

namespace ttyd {

namespace {

struct Entry {
    u32 seq = 0;
    std::string what;
    u32 texture_id = 0, nvn_format = 0;
    std::string vk_format;
    u32 width = 0, height = 0, level = 0, layer = 0, layer_count = 1, levels = 1, depth = 1;
    u64 draws_before = 0;
    std::vector<std::string> notes;  // the draws and dispatches since the previous dump (JSON text each)
    std::string png;
    std::string problem;             // why nothing was decoded
    u32 channels = 0;
    double min[4] = {}, max[4] = {}, mean[4] = {};
    bool has_pixel = false;
    float pixel[4] = {};  // the values at --dump-pixel
    u64 pixels = 0, nan = 0, inf = 0, above_one = 0, below_zero = 0;
    bool is_float = false;
};

std::mutex g_lock;
u32 g_present = 0;
fs::path g_dir;
std::atomic<u64> g_last_frame{0};
u32 g_seq = 0;
u64 g_draw_base = ~u64{0};
std::vector<Entry> g_entries;
std::vector<std::string> g_pending;
std::vector<NvnTexture*> g_sampled;
struct BufferDump {
    std::string label;
    std::vector<std::string> words;
};
std::vector<BufferDump> g_buffers;
std::atomic<u64> g_in_flight{0};
std::atomic<u64> g_bytes_total{0};
constexpr u64 kInFlightLimit = 512ull << 20;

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

enum class Kind { Unorm, Snorm, Uint, Sint, Float };
struct Desc {
    u32 channels = 0, bytes = 0, bits = 0;
    Kind kind = Kind::Unorm;
    bool packed = false;
};

// What a copy of the image gives, per texel (the aspect that is copied: colour, or the depth of a depth format).
bool describe(VkFormat f, Desc& d) {
    auto set = [&](u32 channels, u32 bits, Kind kind) {
        d.channels = channels;
        d.bits = bits;
        d.bytes = channels * bits / 8;
        d.kind = kind;
        return true;
    };
    switch (f) {
        case VK_FORMAT_R8_UNORM: return set(1, 8, Kind::Unorm);
        case VK_FORMAT_R8G8_UNORM: return set(2, 8, Kind::Unorm);
        case VK_FORMAT_R8G8B8_UNORM: return set(3, 8, Kind::Unorm);
        case VK_FORMAT_R8G8B8A8_UNORM:
        case VK_FORMAT_R8G8B8A8_SRGB: return set(4, 8, Kind::Unorm);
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

void decode(VkFormat f, const Desc& d, const u8* data, u64 pixels, std::vector<float>& out) {
    out.assign(pixels * 4, 0.0f);
    for (u64 p = 0; p < pixels; ++p) {
        const u8* in = data + p * d.bytes;
        float v[4] = {0, 0, 0, 0};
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
        } else {
            for (u32 c = 0; c < d.channels; ++c) {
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
        }
        for (u32 c = 0; c < 4; ++c) out[p * 4 + c] = v[c];
    }
}

// BC1, BC3, BC4 and BC5 blocks to four floats per texel (the stored values, 0 to 1; an sRGB format is not decoded). `block_bytes` 8 or 16.
bool bc_format(VkFormat f) {
    switch (f) {
        case VK_FORMAT_BC1_RGB_UNORM_BLOCK: case VK_FORMAT_BC1_RGB_SRGB_BLOCK: case VK_FORMAT_BC1_RGBA_UNORM_BLOCK: case VK_FORMAT_BC1_RGBA_SRGB_BLOCK:
        case VK_FORMAT_BC3_UNORM_BLOCK: case VK_FORMAT_BC3_SRGB_BLOCK: case VK_FORMAT_BC4_UNORM_BLOCK: case VK_FORMAT_BC5_UNORM_BLOCK: return true;
        default: return false;
    }
}

void bc4_block(const u8* b, float out[16]) {
    const float r0 = b[0] / 255.0f, r1 = b[1] / 255.0f;
    float palette[8] = {r0, r1};
    if (b[0] > b[1]) {
        for (int i = 1; i < 7; ++i) palette[1 + i] = ((7 - i) * r0 + i * r1) / 7.0f;
    } else {
        for (int i = 1; i < 5; ++i) palette[1 + i] = ((5 - i) * r0 + i * r1) / 5.0f;
        palette[6] = 0.0f;
        palette[7] = 1.0f;
    }
    u64 bits = 0;
    for (int i = 0; i < 6; ++i) bits |= u64{b[2 + i]} << (8 * i);
    for (int i = 0; i < 16; ++i) out[i] = palette[(bits >> (3 * i)) & 7];
}

void bc1_block(const u8* b, float out[16][3], bool* transparent) {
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
        if (c0 > c1) {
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

void decode_bc(VkFormat f, u32 block_bytes, const u8* data, u32 width, u32 height, std::vector<float>& out, u32& channels) {
    out.assign(u64{width} * height * 4, 0.0f);
    const u32 bw = (width + 3) / 4, bh = (height + 3) / 4;
    const bool bc4 = f == VK_FORMAT_BC4_UNORM_BLOCK, bc5 = f == VK_FORMAT_BC5_UNORM_BLOCK, bc3 = block_bytes == 16 && !bc5;
    channels = bc4 ? 1 : bc5 ? 2 : 4;
    for (u32 by = 0; by < bh; ++by)
        for (u32 bx = 0; bx < bw; ++bx) {
            const u8* block = data + (u64{by} * bw + bx) * block_bytes;
            float rgb[16][3] = {}, a[16], g[16];
            bool clear[16] = {};
            std::fill(a, a + 16, 1.0f);
            if (bc4) bc4_block(block, a);
            else if (bc5) {
                bc4_block(block, a);
                bc4_block(block + 8, g);
            } else {
                if (bc3) bc4_block(block, a);
                bc1_block(block + (bc3 ? 8 : 0), rgb, clear);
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
                    px[3] = bc3 ? a[i] : (clear[i] ? 0.0f : 1.0f);
                }
            }
        }
}

u8 preview_byte(float v, Kind kind, bool float_format) {
    if (std::isnan(v)) return 255;
    if (float_format) {
        if (std::isinf(v)) return v > 0 ? 255 : 0;
        const float t = v <= 0 ? 0.0f : v / (1.0f + v);
        return static_cast<u8>(std::lround(std::clamp(t, 0.0f, 1.0f) * 255.0f));
    }
    if (kind == Kind::Uint || kind == Kind::Sint) return static_cast<u8>(std::clamp(v, 0.0f, 255.0f));
    return static_cast<u8>(std::lround(std::clamp(v, 0.0f, 1.0f) * 255.0f));
}

std::string safe_name(const std::string& text) {
    std::string out;
    for (const char c : text) out += (std::isalnum(static_cast<unsigned char>(c)) ? c : '-');
    return out;
}

void write_entry(Entry& e, Desc d, VkFormat f, const u8* data, bool flip, u32 block_bytes) {
    const u64 pixels = u64{e.width} * e.height;
    std::vector<float> values;
    if (block_bytes) {
        decode_bc(f, block_bytes, data, e.width, e.height, values, d.channels);
        d.kind = Kind::Unorm;
    } else {
        decode(f, d, data, pixels, values);
    }
    const u32 ch = e.channels = std::max(d.channels, 1u);
    if (const NvnOptions& o = nvn_options(); o.dump_pixel_x != ~0u && o.dump_pixel_x < e.width && o.dump_pixel_y < e.height) {
        e.has_pixel = true;
        for (u32 c = 0; c < 4; ++c) e.pixel[c] = values[(u64{o.dump_pixel_y} * e.width + o.dump_pixel_x) * 4 + c];
    }
    e.pixels = pixels;
    e.is_float = d.kind == Kind::Float;
    double sum[4] = {};
    double lo[4], hi[4];
    for (u32 c = 0; c < 4; ++c) {
        lo[c] = std::numeric_limits<double>::infinity();
        hi[c] = -std::numeric_limits<double>::infinity();
    }
    u64 counted[4] = {};
    for (u64 p = 0; p < pixels; ++p) {
        bool above = false, below = false;
        for (u32 c = 0; c < ch; ++c) {
            const float v = values[p * 4 + c];
            if (std::isnan(v)) {
                ++e.nan;
                continue;
            }
            if (std::isinf(v)) {
                ++e.inf;
                continue;
            }
            lo[c] = std::min<double>(lo[c], v);
            hi[c] = std::max<double>(hi[c], v);
            sum[c] += v;
            ++counted[c];
            above |= v > 1.0f;
            below |= v < 0.0f;
        }
        e.above_one += above;
        e.below_zero += below;
    }
    for (u32 c = 0; c < ch; ++c) {
        e.min[c] = counted[c] ? lo[c] : 0;
        e.max[c] = counted[c] ? hi[c] : 0;
        e.mean[c] = counted[c] ? sum[c] / static_cast<double>(counted[c]) : 0;
    }
    std::vector<u8> rgb(pixels * 3);
    for (u32 y = 0; y < e.height; ++y)
        for (u32 x = 0; x < e.width; ++x) {
            const u64 from = u64{flip ? e.height - 1 - y : y} * e.width + x, to = u64{y} * e.width + x;
            for (u32 c = 0; c < 3; ++c) {
                const u32 source = ch == 1 ? 0 : (c < ch ? c : ch);  // one channel is grey; a missing channel is black
                const float v = source < ch ? values[from * 4 + source] : 0.0f;
                rgb[3 * to + c] = preview_byte(v, d.kind, d.kind == Kind::Float);
            }
            if (ch >= 1) {
                const float nanv = values[from * 4];
                if (std::isnan(nanv) || (ch > 1 && std::isnan(values[from * 4 + 1])) || (ch > 2 && std::isnan(values[from * 4 + 2]))) {
                    rgb[3 * to] = 255;
                    rgb[3 * to + 1] = 0;
                    rgb[3 * to + 2] = 255;
                }
            }
        }
    const fs::path path = g_dir / std::format("p{:04}-{:03}-{}-t{}-f{}.png", g_present, e.seq, safe_name(e.what), e.texture_id, e.nvn_format);
    if (vk_png_write(path, e.width, e.height, rgb)) e.png = display(path);
    else e.problem = "the PNG could not be written";
}

}  // namespace

// The draws executed since the first dump of the run (the caller holds g_lock).
static u64 vk_dump_draw_ordinal_locked() {
    const u64 draws = vk_counter(kVcDraws);
    if (g_draw_base == ~u64{0}) g_draw_base = draws;
    return draws - g_draw_base;
}

u64 vk_dump_draw_ordinal() {
    std::lock_guard lock(g_lock);
    return vk_dump_draw_ordinal_locked();
}

void vk_dump_start(u32 present, const fs::path& directory) {
    std::error_code ignored;
    fs::remove_all(directory, ignored);
    fs::create_directories(directory, ignored);
    std::lock_guard lock(g_lock);
    g_present = present;
    g_dir = directory;
}

bool vk_dump_recording() { return g_present != 0 && g_last_frame.load(std::memory_order_relaxed) + 1 == g_present; }

void vk_dump_note_present(u64 frame) { g_last_frame.store(frame, std::memory_order_relaxed); }

void vk_dump_note_draw(const std::string& json_text) {
    std::lock_guard lock(g_lock);
    if (g_pending.size() < 4096) g_pending.push_back(json_text);
}

void vk_dump_note_sampled(NvnTexture& texture) {
    std::lock_guard lock(g_lock);
    if (std::find(g_sampled.begin(), g_sampled.end(), &texture) == g_sampled.end()) g_sampled.push_back(&texture);
}

void vk_dump_sampled_flush(VkQueueData& q) {
    if (!vk_dump_recording()) return;
    std::vector<NvnTexture*> list;
    {
        std::lock_guard lock(g_lock);
        list.swap(g_sampled);
    }
    vk_end_rendering(q);
    for (NvnTexture* texture : list) {
        VkImageRec& img = vk_texture_image(*texture);
        const u32 layers = img.type == VK_IMAGE_TYPE_3D ? 1 : std::min(img.layers, 6u);
        for (u32 layer = 0; layer < layers; ++layer) vk_dump_image(q, *texture, VkViewInfo{}, "sampled", 0, layer);
        // the levels in between (the first two below the base and the last): a wrong layout of the smaller levels shows only there (M4g: the file select's card shadows)
        static const char* const kLevelNames[] = {"sampled", "sampled-level-1", "sampled-level-2"};
        for (u32 level = 1; level < std::min(img.levels, 3u) && img.levels > 3; ++level)
            for (u32 layer = 0; layer < layers; ++layer) vk_dump_image(q, *texture, VkViewInfo{}, kLevelNames[level], level, layer);
        if (img.levels > 1)
            for (u32 layer = 0; layer < layers; ++layer) vk_dump_image(q, *texture, VkViewInfo{}, "sampled-last-level", img.levels - 1, layer);
        vk_dump_throttle(q);
    }
    vk_queue_flush(q);  // the copies leave now: nothing else will submit this command buffer before the run ends
}

void vk_dump_image(VkQueueData& q, NvnTexture& texture, const VkViewInfo& view, const char* what, u32 level, u32 layer) {
    if (!vk_dump_recording()) return;
    VkImageRec& img = vk_texture_image(texture);
    Desc desc;
    Entry entry;
    {
        std::lock_guard lock(g_lock);
        entry.seq = ++g_seq;
        entry.notes = std::move(g_pending);
        g_pending.clear();
        entry.draws_before = vk_dump_draw_ordinal_locked();
    }
    entry.what = what;
    entry.texture_id = texture.id;
    entry.nvn_format = view.format ? view.format : texture.format;
    entry.levels = img.levels;
    entry.layer_count = img.layers;
    entry.depth = img.depth;
    entry.level = std::min(level != ~0u ? level : view.base_level, img.levels - 1);
    entry.layer = img.type == VK_IMAGE_TYPE_3D ? 0 : std::min(layer != ~0u ? layer : view.base_layer, img.layers - 1);
    entry.width = std::max(img.width >> entry.level, 1u);
    entry.height = std::max(img.height >> entry.level, 1u);
    entry.vk_format = std::format("{}", static_cast<u32>(img.format));
    const u32 block_bytes = img.info.compressed && bc_format(img.format) ? img.info.bytes : 0;
    if ((img.info.compressed && !block_bytes) || (!img.info.compressed && !describe(img.format, desc))) {
        entry.problem = std::format("the Vulkan format {} is not decoded by the dump", static_cast<u32>(img.format));
        std::lock_guard lock(g_lock);
        g_entries.push_back(std::move(entry));
        return;
    }
    const VkImageAspectFlags aspect = img.info.depth ? VK_IMAGE_ASPECT_DEPTH_BIT : (img.info.stencil ? VK_IMAGE_ASPECT_STENCIL_BIT : VK_IMAGE_ASPECT_COLOR_BIT);
    if (aspect == VK_IMAGE_ASPECT_STENCIL_BIT) desc.bytes = 1;
    const u64 bytes = block_bytes ? u64{(entry.width + 3) / 4} * ((entry.height + 3) / 4) * block_bytes : u64{entry.width} * entry.height * desc.bytes;
    VkCommandBuffer cb = vk_queue_cb(q);
    gpu_use_note(img.use, q, q.open_value);
    VkOwnedBuffer readback = vk_create_buffer(bytes, VkBufferKind::Readback);
    VkBufferImageCopy2 copy{VK_STRUCTURE_TYPE_BUFFER_IMAGE_COPY_2};
    copy.imageSubresource = {aspect, entry.level, entry.layer, 1};
    copy.imageExtent = {entry.width, entry.height, 1};
    VkCopyImageToBufferInfo2 info{VK_STRUCTURE_TYPE_COPY_IMAGE_TO_BUFFER_INFO_2};
    info.srcImage = img.image;
    info.srcImageLayout = VK_IMAGE_LAYOUT_GENERAL;
    info.dstBuffer = readback.buffer;
    info.regionCount = 1;
    info.pRegions = &copy;
    vk_barrier_all(cb);
    vkCmdCopyImageToBuffer2(cb, &info);
    VkMemoryBarrier2 host{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    host.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    host.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
    host.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
    host.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT;
    VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dep.memoryBarrierCount = 1;
    dep.pMemoryBarriers = &host;
    vkCmdPipelineBarrier2(cb, &dep);
    g_in_flight.fetch_add(bytes);
    g_bytes_total.fetch_add(bytes);
    const bool flip = vk_origin_lower_left();
    const VkFormat format = img.format;
    vk_queue_after(q, q.open_value, [readback, entry, desc, format, flip, bytes, block_bytes]() mutable {
        vmaInvalidateAllocation(vk().vma, readback.allocation, 0, VK_WHOLE_SIZE);
        write_entry(entry, desc, format, static_cast<const u8*>(readback.mapped), flip, block_bytes);
        vk_destroy_buffer(readback);
        {
            std::lock_guard lock(g_lock);
            g_entries.push_back(std::move(entry));
        }
        g_in_flight.fetch_sub(bytes);
    });
}

void vk_dump_buffer(VkQueueData& q, VkBuffer buffer, u64 offset, u64 bytes, const std::string& label) {
    if (!vk_dump_recording()) return;
    bytes = std::min<u64>(bytes, 1024) & ~u64{3};
    if (bytes == 0) return;
    VkCommandBuffer cb = vk_queue_cb(q);
    VkOwnedBuffer readback = vk_create_buffer(bytes, VkBufferKind::Readback);
    vk_barrier_all(cb);
    const VkBufferCopy region{offset, 0, bytes};
    vkCmdCopyBuffer(cb, buffer, readback.buffer, 1, &region);
    VkMemoryBarrier2 host{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    host.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    host.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
    host.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
    host.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT;
    VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dep.memoryBarrierCount = 1;
    dep.pMemoryBarriers = &host;
    vkCmdPipelineBarrier2(cb, &dep);
    g_in_flight.fetch_add(bytes);
    vk_queue_after(q, q.open_value, [readback, label, bytes]() mutable {
        vmaInvalidateAllocation(vk().vma, readback.allocation, 0, VK_WHOLE_SIZE);
        BufferDump dump;
        dump.label = label;
        const u32* words = static_cast<const u32*>(readback.mapped);
        for (u64 i = 0; i < bytes / 4; ++i) {
            const float f = std::bit_cast<float>(words[i]);
            dump.words.push_back(std::isfinite(f) && std::fabs(f) > 1e-30f && std::fabs(f) < 1e30f ? std::format("{:08x}={:.6g}", words[i], f) : std::format("{:08x}", words[i]));
        }
        vk_destroy_buffer(readback);
        {
            std::lock_guard lock(g_lock);
            g_buffers.push_back(std::move(dump));
        }
        g_in_flight.fetch_sub(bytes);
    });
}

void vk_dump_throttle(VkQueueData& q) {
    if (g_in_flight.load() < kInFlightLimit) return;
    vk_end_rendering(q);
    vk_queue_flush(q);
    const auto start = std::chrono::steady_clock::now();
    while (g_in_flight.load() > kInFlightLimit / 4 && std::chrono::steady_clock::now() - start < std::chrono::seconds(120)) std::this_thread::sleep_for(std::chrono::milliseconds(2));
}

void vk_dump_finish() {
    if (g_present == 0) return;
    const auto start = std::chrono::steady_clock::now();  // the writer may be behind the drain's own limit: every copy that was recorded gets its entry
    while (g_in_flight.load() > 0 && std::chrono::steady_clock::now() - start < std::chrono::seconds(180)) std::this_thread::sleep_for(std::chrono::milliseconds(5));
    std::vector<Entry> entries;
    {
        std::lock_guard lock(g_lock);
        entries = g_entries;
    }
    std::sort(entries.begin(), entries.end(), [](const Entry& a, const Entry& b) { return a.seq < b.seq; });
    JsonWriter json;
    json.begin_object().field("present", g_present).field("images", static_cast<u64>(entries.size()));
    json.field("preview", "float formats: v / (1 + v), negative 0, NaN magenta; 8 and 10 bit normalized and sRGB: the stored values; depth: the stored value; integers: value / 255. Flipped vertically for the lower-left window origin.");
    json.key("targets").begin_array();
    for (const Entry& e : entries) {
        json.begin_object().field("seq", e.seq).field("what", e.what).field("texture", e.texture_id).field("nvn_format", e.nvn_format).field("vk_format", e.vk_format);
        json.field("width", e.width).field("height", e.height).field("level", e.level).field("layer", e.layer).field("texture_levels", e.levels).field("texture_layers", e.layer_count).field("texture_depth", e.depth);
        json.field("draws_before_this_in_the_present", e.draws_before);
        if (!e.png.empty()) json.field("png", e.png);
        if (!e.problem.empty()) json.field("problem", e.problem);
        if (e.channels) {
            json.key("channels").begin_array();
            for (u32 c = 0; c < e.channels; ++c) json.begin_object().field("min", e.min[c]).field("max", e.max[c]).field("mean", e.mean[c]).end_object();
            json.end_array();
            if (e.has_pixel) {
                json.key("pixel_at_dump_pixel").begin_array();
                for (u32 c = 0; c < e.channels; ++c) json.value(static_cast<double>(e.pixel[c]));
                json.end_array();
            }
            json.field("pixels", e.pixels).field("nan", e.nan).field("inf", e.inf).field("pixels_with_a_channel_above_1", e.above_one).field("pixels_with_a_channel_below_0", e.below_zero);
        }
        json.key("draws_and_dispatches_since_the_previous_dump").begin_array();
        for (const std::string& note : e.notes) json.value(note);
        json.end_array();
        json.end_object();
    }
    json.end_array();
    json.key("buffers").begin_array();
    {
        std::lock_guard lock(g_lock);
        for (const BufferDump& b : g_buffers) {
            json.begin_object().field("label", b.label).key("words").begin_array();
            for (const std::string& w : b.words) json.value(w);
            json.end_array().end_object();
        }
    }
    json.end_array().end_object();
    try {
        write_text(g_dir / "targets.json", json.text());
    } catch (const std::exception&) {
    }
}

void vk_dump_report(JsonWriter& json) {
    if (g_present == 0) return;
    std::lock_guard lock(g_lock);
    json.key("dump_targets").begin_object().field("present", g_present).field("images", static_cast<u64>(g_entries.size())).field("readback_bytes", g_bytes_total.load()).field("directory", display(g_dir)).end_object();
}

}  // namespace ttyd
