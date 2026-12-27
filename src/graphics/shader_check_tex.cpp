// ttyd-tool shader --check-tex: the differential test of the translator's texture and surface instructions (shader_census.h, DESIGN.txt step 4 M3b).
//
// The tool makes its own textures (a 1D, a 2D with four levels, a 2D array of three layers and a 3D, all RGBA32F, every texel a distinct small integer valued float of its
// coordinates, so a result names the texel it came from), two samplers (nearest and linear, clamp to edge, nearest mip filter) and a storage image, binds them through set 0 as
// the interface says (shader_translate.h) and writes the handles into constant bank 2 where the instructions read them. Compute modules (the translator's test mode: 32
// invocations a workgroup, four workgroups) run one texture instruction each over random coordinates, and a C++ evaluator, written apart from the emitter, says which texel
// each invocation must have read and into which registers it goes. What is compared exactly: TLD and TLDS (every texel by coordinate, level, array layer and offset), TEXS
// and TEX at texel centres with the nearest sampler and with the linear one (the linear filter at a texel centre is the texel), TLD4S gather, TXQ sizes, and SUST (the image is
// read back and every texel compared). What the tool does not state: the filtered values between texel centres (the device's own), depth-compare sampling, cube maps, TMML,
// and implicit-level samples (a compute stage has no derivatives: the translator samples level 0, which is what these check).
//
// Game shader words are never used here.

#pragma clang fp contract(off)

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#include <format>
#include <functional>
#include <map>
#include <print>
#include <random>
#include <string>

#include "graphics/nvn_enums.h"
#include "graphics/render_scale.h"
#include "graphics/shader_census.h"
#include "graphics/shader_check_gpu.h"
#include "graphics/shader_translate.h"

namespace ttyd {

namespace {

constexpr u32 kRegs = 16;
constexpr u32 kStride = kRegs + 14;
constexpr u32 kGroups = 4;
constexpr u32 kLanes = 32;
constexpr u32 kModules = 24;  // modules per family

struct Rng {
    std::mt19937_64 gen;
    explicit Rng(u64 seed) : gen(seed) {}
    u64 next() { return gen(); }
    u32 below(u32 n) { return static_cast<u32>(next() % n); }
    bool chance(u32 percent) { return below(100) < percent; }
};

// ---- the synthetic textures -------------------------------------------------------------------------------------------------------------------------------

enum Dim : u32 { T1D, T2D, T2A, T3D };
struct Tex {
    u32 id;      // the texture id in set 0
    u32 dim;     // the descriptor array (set 0 binding): 0 1D, 1 2D, 2 2D array, 3 3D
    u32 w, h, d, layers, levels;
};
const Tex kTex[4] = {{1, 0, 8, 1, 1, 1, 3}, {2, 1, 16, 16, 1, 1, 4}, {3, 2, 8, 8, 1, 3, 3}, {4, 3, 8, 8, 4, 1, 2}};
u32 level_size(u32 base, u32 level) { return std::max(1u, base >> level); }

// The value of a texel: distinct for every (x, y, z, layer, level, channel) and an integer below 2^24, so that it is exact as a float and through any filter at a centre.
float texel(u32 x, u32 y, u32 z, u32 layer, u32 level, u32 channel) { return static_cast<float>((channel + 1) + 8 * (x + 16 * y + 256 * z + 2048 * layer + 8192 * level)); }
u32 bits(float f) { return std::bit_cast<u32>(f); }
float as_f(u32 v) { return std::bit_cast<float>(v); }

struct Image {
    VkImage image = VK_NULL_HANDLE;
    VmaAllocation allocation = nullptr;
    VkImageView view = VK_NULL_HANDLE;
};

void transition(VkCommandBuffer cb, VkImage image, VkImageLayout from, VkImageLayout to, u32 layers, u32 levels) {
    VkImageMemoryBarrier2 b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
    b.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    b.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
    b.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    b.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
    b.oldLayout = from;
    b.newLayout = to;
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = image;
    b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, levels, 0, layers};
    VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dep.imageMemoryBarrierCount = 1;
    dep.pImageMemoryBarriers = &b;
    vkCmdPipelineBarrier2(cb, &dep);
}

Image make_image(VkImageType type, VkImageViewType view_type, VkExtent3D extent, u32 layers, u32 levels, VkImageUsageFlags usage, VkFormat format = VK_FORMAT_R32G32B32A32_SFLOAT) {
    Image out;
    VkImageCreateInfo info{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    info.imageType = type;
    info.format = format;
    info.extent = extent;
    info.mipLevels = levels;
    info.arrayLayers = layers;
    info.samples = VK_SAMPLE_COUNT_1_BIT;
    info.tiling = VK_IMAGE_TILING_OPTIMAL;
    info.usage = usage;
    info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    VmaAllocationCreateInfo alloc{};
    alloc.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
    vk_check(vmaCreateImage(vk().vma, &info, &alloc, &out.image, &out.allocation, nullptr), "check image");
    VkImageViewCreateInfo view{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    view.image = out.image;
    view.viewType = view_type;
    view.format = info.format;
    view.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, levels, 0, layers};
    vk_check(vkCreateImageView(vk().device, &view, nullptr, &out.view), "check image view");
    return out;
}

void destroy_image(Image& i) {
    vkDestroyImageView(vk().device, i.view, nullptr);
    vmaDestroyImage(vk().vma, i.image, i.allocation);
    i = Image{};
}

Image make_texture(CheckGpu& gpu, const Tex& t, VkFormat format = VK_FORMAT_R32G32B32A32_SFLOAT) {
    const bool integer = format != VK_FORMAT_R32G32B32A32_SFLOAT;
    const u32 texel_bytes = integer ? 4 : 16;
    static const VkImageType types[4] = {VK_IMAGE_TYPE_1D, VK_IMAGE_TYPE_2D, VK_IMAGE_TYPE_2D, VK_IMAGE_TYPE_3D};
    static const VkImageViewType views[4] = {VK_IMAGE_VIEW_TYPE_1D, VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_VIEW_TYPE_2D_ARRAY, VK_IMAGE_VIEW_TYPE_3D};
    Image image = make_image(types[t.dim], views[t.dim], {t.w, t.h, t.d}, t.layers, t.levels, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, format);
    // the texels of every level and layer, level by level
    u64 total = 0;
    for (u32 l = 0; l < t.levels; ++l) total += u64{level_size(t.w, l)} * level_size(t.h, l) * level_size(t.d, l) * t.layers * texel_bytes;
    CheckGpu::Buffer staging = gpu.make_buffer(total);
    std::vector<VkBufferImageCopy> copies;
    u8* at = static_cast<u8*>(staging.mapped);
    u64 offset = 0;
    for (u32 l = 0; l < t.levels; ++l) {
        const u32 lw = level_size(t.w, l), lh = level_size(t.h, l), ld = level_size(t.d, l);
        VkBufferImageCopy c{};
        c.bufferOffset = offset;
        c.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, l, 0, t.layers};
        c.imageExtent = {lw, lh, ld};
        copies.push_back(c);
        for (u32 layer = 0; layer < t.layers; ++layer)
            for (u32 z = 0; z < ld; ++z)
                for (u32 y = 0; y < lh; ++y)
                    for (u32 x = 0; x < lw; ++x)
                        for (u32 ch = 0; ch < 4; ++ch) {
                            const float value = texel(x, y, z, layer, l, ch);
                            if (integer) *at++ = static_cast<u8>(static_cast<u32>(value) + 133);
                            else { std::memcpy(at, &value, 4); at += 4; }
                        }
        offset += u64{lw} * lh * ld * t.layers * texel_bytes;
    }
    vmaFlushAllocation(vk().vma, staging.allocation, 0, VK_WHOLE_SIZE);
    gpu.immediate([&](VkCommandBuffer cb) {
        transition(cb, image.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, t.layers, t.levels);
        vkCmdCopyBufferToImage(cb, staging.buffer, image.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, static_cast<u32>(copies.size()), copies.data());
        transition(cb, image.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, t.layers, t.levels);
    });
    gpu.destroy(staging);
    return image;
}

VkSampler make_sampler(bool linear, bool border = false, bool snap = false) {
    VkSamplerCreateInfo info{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    info.magFilter = info.minFilter = linear ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
    info.mipmapMode = snap ? VK_SAMPLER_MIPMAP_MODE_LINEAR : VK_SAMPLER_MIPMAP_MODE_NEAREST;
    if (snap) info.mipLodBias = nvn::lod_snap(0.25f).bias;
    info.addressModeU = info.addressModeV = info.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    if (border) info.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
    info.minLod = 0;
    info.maxLod = 16;
    VkSampler s;
    vk_check(vkCreateSampler(vk().device, &info, nullptr, &s), "check sampler");
    return s;
}

// ---- the words ------------------------------------------------------------------------------------------------------------------------------------------------

u64 enc(MxOp op, MxForm form = MxForm::None) {
    for (const MxEncoding& e : mx_encodings())
        if (e.op == op && e.form == form) return u64{e.value} << 48;
    return 0;
}

struct Lane {
    u32 r[kRegs] = {};
};
struct Program {
    std::string family;
    std::vector<u64> words;
    std::function<void(Rng&, u32 index, Lane&)> init;     // the registers of one invocation (index = its global number)
    std::function<void(const Lane& in, Lane& out)> expect;  // the registers after the instruction
    std::vector<std::pair<u32, u32>> sets;                  // registers the program's own MOV32I words leave constants in
    std::vector<std::pair<u32, u32>> push;                  // push constant words the module needs (the internal-resolution scale words 6 and 10); every other word is 0
};

// Lay out each synthetic handle at an NVN texture slot (0x20 + slot * 8).
u32 handle_index(u32 slot, u32 sampler) { return 8 + 4 * slot + 2 * sampler; }
u32 handle_value(u32 slot, u32 sampler) { return kTex[slot].id | (sampler << 20); }
constexpr u32 kSustHandle = 0x120 / 4 + 8;  // a storage-image slot

u64 mov32i(u32 rd, u32 value) { return enc(MxOp::MOV32I, MxForm::Imm32) | rd | (u64{0xF} << 12) | (u64{value} << 20) | (u64{7} << 16); }

// The destination registers of TEXS and TLDS: one table for Rd2 = RZ, one for the three and four channel forms.
std::vector<std::pair<u32, u32>> compact_results(u32 select, u32 rd, u32 rd2) {  // (register, channel)
    static const std::vector<u32> one[8] = {{0}, {1}, {2}, {3}, {0, 1}, {0, 3}, {1, 3}, {2, 3}};
    static const std::vector<u32> many[5] = {{0, 1, 2}, {0, 1, 3}, {0, 2, 3}, {1, 2, 3}, {0, 1, 2, 3}};
    std::vector<std::pair<u32, u32>> out;
    const std::vector<u32>& channels = rd2 == 255 ? one[select] : many[select];
    for (u32 k = 0; k < channels.size(); ++k) out.push_back({k < 2 ? rd + k : rd2 + (k - 2), channels[k]});
    return out;
}
void pick_channels(Rng& r, u32& select, u32& rd2) {
    if (r.chance(50)) {
        select = r.below(8);
        rd2 = 255;
    } else {
        select = r.below(5);
        rd2 = 14;
    }
}

// M4e: an instruction reads all its sources (the coordinate and operand registers, R4, R5, R8, R9 here) before it writes any destination, so the destination registers may be
// those sources. Most modules keep the destination apart (R12 on, as before); the rest put it over or beside the sources. Returns true when the destination was moved (the family's
// name then says so, and `--only moved` runs just those).
constexpr const char* kMoved = " (moved destination)";
bool pick_compact_destination(Rng& r, u32& rd, u32& rd2) {  // two register pairs: (rd, rd + 1) and, unless rd2 is RZ, (rd2, rd2 + 1)
    if (r.chance(40)) return false;
    static const u32 first[] = {4, 5, 8, 9, 12};
    static const u32 second[] = {4, 6, 8, 10, 12, 14};
    rd = first[r.below(5)];
    if (rd2 != 255)
        do rd2 = second[r.below(6)];
        while (rd2 <= rd + 1 && rd <= rd2 + 1);  // never the same registers as the first pair
    return true;
}
bool pick_run_destination(Rng& r, u32& rd) {  // a run of up to four registers from rd on
    if (r.chance(40)) return false;
    static const u32 first[] = {4, 5, 6, 8, 10};
    rd = first[r.below(5)];
    return true;
}

// A texture, a level and a coordinate for one invocation, in range with room for an offset of one texel either way.
struct Pick {
    u32 x, y, z, layer, level;
};
Pick pick_texel(Rng& r, const Tex& t, bool room, u32 level_limit) {
    Pick p{};
    p.level = r.below(std::min(t.levels, level_limit));
    auto coordinate = [&](u32 size) { return room && size >= 3 ? 1 + r.below(size - 2) : r.below(size); };
    p.x = coordinate(level_size(t.w, p.level));
    p.y = coordinate(level_size(t.h, p.level));
    p.z = coordinate(level_size(t.d, p.level));
    p.layer = r.below(t.layers);
    return p;
}
float centre(u32 i, u32 size) { return (static_cast<float>(i) + 0.5f) / static_cast<float>(size); }

// ---- the families ------------------------------------------------------------------------------------------------------------------------------------------

// TLDS Rd, Rd2, Ra, Rb: the compact fetch.
Program make_tlds(Rng& r, u32 kind) {
    Program p;
    static const u32 modes[] = {0, 1, 2, 4, 5, 7, 8, 12};
    const u32 mode = kind ? 5 : modes[r.below(8)];
    const u32 slot = mode <= 1 ? 0 : (mode == 7 ? 3 : (mode == 8 ? 2 : 1));
    const Tex t = kTex[slot];
    const bool offsets = mode == 4 || mode == 12;
    const s32 ox = offsets ? static_cast<s32>(r.below(3)) - 1 : 0, oy = offsets ? static_cast<s32>(r.below(3)) - 1 : 0;
    const u32 packed = static_cast<u32>(ox & 15) | (static_cast<u32>(oy & 15) << 4);
    u32 select, rd2, rd = 12;
    pick_channels(r, select, rd2);
    p.family = std::string("TLDS") + (pick_compact_destination(r, rd, rd2) ? kMoved : "");
    if (kind) p.family += kind == 1 ? ".uint8" : ".sint8";
    const u32 handle_word = kind ? 8 + 2 * (7 + kind) : handle_index(slot, 0);
    if (offsets) {
        p.words.push_back(mov32i(mode == 4 ? 8 : 9, packed));
        p.sets.push_back({mode == 4 ? 8 : 9, packed});
    }
    p.words.push_back(enc(MxOp::TLDS) | rd | (u64{4} << 8) | (u64{8} << 20) | (u64{rd2} << 28) | (u64{handle_word} << 36) | (u64{select} << 50) | (u64{mode} << 53) | (u64{1} << 59) | (u64{7} << 16));
    p.init = [=](Rng& rr, u32, Lane& l) {
        const Pick k = pick_texel(rr, t, offsets, offsets ? 3 : 4);
        switch (mode) {
            case 0: l.r[4] = k.x; break;
            case 1: l.r[4] = k.x; l.r[8] = k.level; break;
            case 2: l.r[4] = k.x; l.r[8] = k.y; break;
            case 4: l.r[4] = k.x; l.r[5] = k.y; break;
            case 5: l.r[4] = k.x; l.r[5] = k.y; l.r[8] = k.level; break;
            case 7: l.r[4] = k.x; l.r[5] = k.y; l.r[8] = k.z; break;
            case 8: l.r[4] = k.layer; l.r[8] = k.x; l.r[9] = k.y; break;
            default: l.r[4] = k.x; l.r[5] = k.y; l.r[8] = k.level; break;  // 12
        }
    };
    p.expect = [=](const Lane& in, Lane& out) {
        u32 x = 0, y = 0, z = 0, layer = 0, level = 0;
        switch (mode) {
            case 0: x = in.r[4]; break;
            case 1: x = in.r[4]; level = in.r[8]; break;
            case 2: x = in.r[4]; y = in.r[8]; break;
            case 4: x = in.r[4]; y = in.r[5]; break;
            case 5: x = in.r[4]; y = in.r[5]; level = in.r[8]; break;
            case 7: x = in.r[4]; y = in.r[5]; z = in.r[8]; break;
            case 8: layer = in.r[4]; x = in.r[8]; y = in.r[9]; break;
            default: x = in.r[4]; y = in.r[5]; level = in.r[8]; break;
        }
        x = static_cast<u32>(static_cast<s32>(x) + ox);
        y = static_cast<u32>(static_cast<s32>(y) + oy);
        for (const auto& [reg, channel] : compact_results(select, rd, rd2)) {
            const float value = texel(x, y, z, layer, level, channel);
            const u8 byte = static_cast<u8>(static_cast<u32>(value) + 133);
            out.r[reg] = kind == 1 ? byte : kind == 2 ? static_cast<u32>(static_cast<s8>(byte)) : bits(value);
        }
    };
    return p;
}

// TEXS Rd, Rd2, Ra, Rb: the compact sample, at texel centres, with the nearest and with the linear sampler.
Program make_texs(Rng& r) {
    Program p;
    static const u32 modes[] = {0, 1, 2, 3, 7, 8, 10, 11};
    const u32 mode = modes[r.below(8)];
    const u32 slot = mode == 0 ? 0 : (mode >= 10 ? 3 : (mode >= 7 ? 2 : 1));
    const Tex t = kTex[slot];
    const u32 sampler = r.below(2);
    u32 select, rd2, rd = 12;
    pick_channels(r, select, rd2);
    p.family = std::string("TEXS") + (pick_compact_destination(r, rd, rd2) ? kMoved : "");
    p.words.push_back(enc(MxOp::TEXS) | rd | (u64{4} << 8) | (u64{8} << 20) | (u64{rd2} << 28) | (u64{handle_index(slot, sampler)} << 36) | (u64{select} << 50) | (u64{mode} << 53) | (u64{1} << 59) |
                      (u64{7} << 16));
    // the explicit level of mode 3; the other modes sample level 0 here (lz, or implicit in a compute stage)
    p.init = [=](Rng& rr, u32, Lane& l) {
        const Pick k = pick_texel(rr, t, false, mode == 3 ? 4 : 1);
        const u32 w = level_size(t.w, k.level), h = level_size(t.h, k.level), d = level_size(t.d, k.level);
        switch (mode) {
            case 0: l.r[4] = bits(centre(k.x, w)); break;
            case 1:
            case 2: l.r[4] = bits(centre(k.x, w)); l.r[8] = bits(centre(k.y, h)); break;
            case 3: l.r[4] = bits(centre(k.x, w)); l.r[5] = bits(centre(k.y, h)); l.r[8] = bits(static_cast<float>(k.level)); break;
            case 7:
            case 8: l.r[4] = k.layer; l.r[5] = bits(centre(k.x, w)); l.r[8] = bits(centre(k.y, h)); break;
            default: l.r[4] = bits(centre(k.x, w)); l.r[5] = bits(centre(k.y, h)); l.r[8] = bits(centre(k.z, d)); break;  // 10, 11
        }
    };
    p.expect = [=](const Lane& in, Lane& out) {
        u32 x = 0, y = 0, z = 0, layer = 0, level = 0;
        auto index = [&](u32 reg, u32 size) { return static_cast<u32>(as_f(in.r[reg]) * static_cast<float>(size)); };
        switch (mode) {
            case 0: x = index(4, t.w); break;
            case 1:
            case 2: x = index(4, t.w); y = index(8, t.h); break;
            case 3: level = static_cast<u32>(as_f(in.r[8])); x = index(4, level_size(t.w, level)); y = index(5, level_size(t.h, level)); break;
            case 7:
            case 8: layer = in.r[4]; x = index(5, t.w); y = index(8, t.h); break;
            default: x = index(4, t.w); y = index(5, t.h); z = index(8, t.d); break;
        }
        for (const auto& [reg, channel] : compact_results(select, rd, rd2)) out.r[reg] = bits(texel(x, y, z, layer, level, channel));
    };
    return p;
}

// TEX and TLD, the full forms (immediate handle: the index at 36; bindless: the handle in the first Rb register).
Program make_tex_full(Rng& r, bool fetch) {
    Program p;
    const bool bindless = r.chance(40);
    static const u32 slots[] = {0, 1, 1, 2, 3};
    const u32 slot = slots[r.below(5)];
    const Tex t = kTex[slot];
    const u32 sampler = r.below(2);
    const u32 mask = 1 + r.below(15);
    const bool has_lod = fetch ? r.chance(60) : r.chance(50);  // TEX: level 0 (lz) or an explicit level; TLD: level 0 or a level in Rb
    const bool offsets = t.dim == T2D && r.chance(40);
    const s32 ox = offsets ? static_cast<s32>(r.below(3)) - 1 : 0, oy = offsets ? static_cast<s32>(r.below(3)) - 1 : 0;
    const u32 packed = static_cast<u32>(ox & 15) | (static_cast<u32>(oy & 15) << 4);
    u32 rd = 12;
    p.family = std::string(fetch ? "TLD" : "TEX") + (bindless ? "B" : "") + (pick_run_destination(r, rd) ? kMoved : "");
    // Rb: [handle (bindless)], [level], [offsets]
    u32 rb_next = 8;
    const u32 handle_reg = bindless ? rb_next++ : 0;
    const u32 lod_reg = has_lod ? rb_next++ : 0;
    const u32 offset_reg = offsets ? rb_next++ : 0;
    if (offsets) {
        p.words.push_back(mov32i(offset_reg, packed));
        p.sets.push_back({offset_reg, packed});
    }
    const u32 dim_code = t.dim == T1D ? 0 : (t.dim == T2D ? 2 : (t.dim == T2A ? 3 : 4));
    u64 w = enc(fetch ? MxOp::TLD : MxOp::TEX, bindless ? MxForm::Bindless : MxForm::None) | rd | (u64{4} << 8) | (u64{8} << 20) | (u64{dim_code} << 28) | (u64{mask} << 31) | (u64{7} << 51) | (u64{7} << 16);
    if (fetch) {
        if (offsets) w |= u64{1} << 35;
        if (has_lod) w |= u64{1} << 55;
        if (!bindless) w |= u64{handle_index(slot, sampler)} << 36;
    } else {
        // level mode: 1 level 0, 3 explicit level
        const u64 mode = has_lod ? 3 : 1;
        if (bindless) {
            w |= (mode << 37) | (offsets ? u64{1} << 36 : 0);
        } else {
            w |= (mode << 55) | (offsets ? u64{1} << 54 : 0) | (u64{handle_index(slot, sampler)} << 36);
        }
    }
    p.words.push_back(w);
    const u32 handle = handle_value(slot, sampler);
    p.init = [=](Rng& rr, u32, Lane& l) {
        const Pick k = pick_texel(rr, t, offsets, has_lod ? (offsets ? 3 : t.levels) : 1);
        u32 a = 4;
        if (t.dim == T2A) l.r[a++] = k.layer;
        const u32 count = t.dim == T1D ? 1 : (t.dim == T3D ? 3 : 2);
        const u32 coordinates[3] = {k.x, k.y, k.z};
        const u32 w_ = level_size(t.w, k.level), h_ = level_size(t.h, k.level), d_ = level_size(t.d, k.level);
        const u32 sizes[3] = {w_, h_, d_};
        for (u32 c = 0; c < count; ++c) l.r[a++] = fetch ? coordinates[c] : bits(centre(coordinates[c], sizes[c]));
        if (bindless) l.r[handle_reg] = handle;
        if (has_lod) l.r[lod_reg] = fetch ? k.level : bits(static_cast<float>(k.level));
    };
    p.expect = [=](const Lane& in, Lane& out) {
        u32 a = 4, layer = 0;
        if (t.dim == T2A) layer = in.r[a++];
        const u32 count = t.dim == T1D ? 1 : (t.dim == T3D ? 3 : 2);
        const u32 level = has_lod ? (fetch ? in.r[lod_reg] : static_cast<u32>(as_f(in.r[lod_reg]))) : 0;
        const u32 sizes[3] = {level_size(t.w, level), level_size(t.h, level), level_size(t.d, level)};
        u32 c3[3] = {0, 0, 0};
        for (u32 c = 0; c < count; ++c) c3[c] = fetch ? in.r[a++] : static_cast<u32>(as_f(in.r[a++]) * static_cast<float>(sizes[c]));
        c3[0] = static_cast<u32>(static_cast<s32>(c3[0]) + ox);
        c3[1] = static_cast<u32>(static_cast<s32>(c3[1]) + oy);
        u32 at = rd;
        for (u32 ch = 0; ch < 4; ++ch)
            if (mask & (1u << ch)) out.r[at++] = bits(texel(c3[0], c3[1], c3[2], layer, level, ch));
    };
    return p;
}

// Check the extra address modes at a border, across the mirror seam and in
// pixel units. The final case requests a quarter blend between two known mips.
Program make_extended(Rng& rng) {
    Program p;
    const u32 kind = rng.below(5);
    p.family = "TEX.extended";
    p.words.push_back(enc(MxOp::TEX) | 12 | (u64{4} << 8) | (u64{7} << 16) | (u64{8} << 20) | (u64{2} << 28) |
                      (u64{15} << 31) | (u64{28 + 2 * kind} << 36) | (u64{7} << 51) | (u64{3} << 55));
    p.init = [kind](Rng&, u32 index, Lane& l) {
        const float xs[] = {-0.5f, -3.5f / 16, -1.25f, 3.5f, 0.5f / 16};
        l.r[4] = bits(kind == 1 && (index & 1) ? 0.0f : xs[kind]);
        l.r[5] = bits(kind == 3 ? 0.5f : 0.5f / 16);
        l.r[8] = bits(kind == 4 ? 0.375f : 0.0f);
    };
    p.expect = [kind](const Lane& in, Lane& out) {
        for (u32 c = 0; c < 4; ++c) {
            const float first = texel(0, 0, 0, 0, 0, c), fourth = texel(3, 0, 0, 0, 0, c);
            const float values[] = {first * 0.5f, in.r[4] ? fourth : first, 0.0f, fourth, first + 0.25f * (texel(0, 0, 0, 0, 1, c) - first)};
            out.r[12 + c] = bits(values[kind]);
        }
    };
    return p;
}

// TXQ: the size of a level and the number of levels.
Program make_txq(Rng& r) {
    Program p;
    const bool bindless = r.chance(40);
    const u32 slot = r.below(4);
    const Tex t = kTex[slot];
    const u32 mask = 1 + r.below(15);
    u32 rd = 12;
    p.family = std::string(bindless ? "TXQB" : "TXQ") + (pick_run_destination(r, rd) ? kMoved : "");
    u64 w = enc(MxOp::TXQ, bindless ? MxForm::Bindless : MxForm::None) | rd | (u64{4} << 8) | (u64{1} << 22) | (u64{mask} << 31) | (u64{7} << 16);
    if (!bindless) w |= u64{handle_index(slot, 0)} << 36;
    p.words.push_back(w);
    const u32 handle = handle_value(slot, 0);
    p.init = [=](Rng& rr, u32, Lane& l) {
        const u32 level = rr.below(t.levels);
        if (bindless) {
            l.r[4] = handle;
            l.r[5] = level;
        } else {
            l.r[4] = level;
        }
    };
    p.expect = [=](const Lane& in, Lane& out) {
        const u32 level = in.r[bindless ? 5 : 4];
        // x the width, y the height, z the depth or the layers (1 for a 2D image), w the number of levels; a 1D image has no height or depth
        u32 values[4] = {level_size(t.w, level), t.dim == T1D ? 0 : level_size(t.h, level), t.dim == T1D ? 0 : (t.dim == T2A ? t.layers : (t.dim == T3D ? level_size(t.d, level) : 1)), t.levels};
        u32 at = rd;
        for (u32 k = 0; k < 4; ++k)
            if (mask & (1u << k)) out.r[at++] = values[k];
    };
    return p;
}

// TXQ of an image handle (bank 2 at 0x120, where the runtime writes image handles): the storage image's size at the level in Ra, relative to the image's own level, and one level
// (M4l; the 16 by 16 storage image of SUST, id 5, whose class the image half of the type table holds).
constexpr u32 kImageTxqWord = 0x120 / 4;
Program make_txq_image(Rng& r) {
    Program p;
    const u32 mask = 1 + r.below(15);
    const bool unbound = r.chance(30);  // the next image handle word (0x128) names id 6, under which nothing is bound: all zero
    u32 rd = 12;
    p.family = std::string(unbound ? "TXQI unbound" : "TXQI") + (pick_run_destination(r, rd) ? kMoved : "");
    p.words.push_back(enc(MxOp::TXQ, MxForm::None) | rd | (u64{4} << 8) | (u64{1} << 22) | (u64{mask} << 31) | (u64{kImageTxqWord + (unbound ? 2 : 0)} << 36) | (u64{7} << 16));
    p.init = [=](Rng& rr, u32, Lane& l) { l.r[4] = rr.below(6); };
    p.expect = [=](const Lane& in, Lane& out) {
        const u32 side = unbound ? 0 : level_size(16, in.r[4]);
        const u32 values[4] = {side, side, unbound ? 0u : 1u, unbound ? 0u : 1u};
        u32 at = rd;
        for (u32 k = 0; k < 4; ++k)
            if (mask & (1u << k)) out.r[at++] = values[k];
    };
    return p;
}

// TLD4S: the four texels of the footprint at a corner, one channel.
Program make_tld4s(Rng& r) {
    Program p;
    const u32 component = r.below(4), sampler = r.below(2);
    u32 rd2 = r.chance(70) ? 14 : 255, rd = 12;
    p.family = std::string("TLD4S") + (pick_compact_destination(r, rd, rd2) ? kMoved : "");
    p.words.push_back(enc(MxOp::TLD4S) | rd | (u64{4} << 8) | (u64{5} << 20) | (u64{rd2} << 28) | (u64{handle_index(1, sampler)} << 36) | (u64{component} << 52) | (u64{7} << 16));  // bit 55 clear: f32
    p.init = [](Rng& rr, u32, Lane& l) {
        const u32 i = rr.below(15), j = rr.below(15);  // the footprint covers texels i, i + 1 and j, j + 1: the coordinate is the corner between them
        l.r[4] = bits(static_cast<float>(i + 1) / 16.0f);
        l.r[5] = bits(static_cast<float>(j + 1) / 16.0f);
    };
    p.expect = [=](const Lane& in, Lane& out) {
        const u32 i = static_cast<u32>(as_f(in.r[4]) * 16.0f) - 1, j = static_cast<u32>(as_f(in.r[5]) * 16.0f) - 1;
        // the gather order of the API: (i, j + 1), (i + 1, j + 1), (i + 1, j), (i, j)
        const float v[4] = {texel(i, j + 1, 0, 0, 0, component), texel(i + 1, j + 1, 0, 0, 0, component), texel(i + 1, j, 0, 0, 0, component), texel(i, j, 0, 0, 0, component)};
        out.r[rd] = bits(v[0]);
        out.r[rd + 1] = bits(v[1]);
        if (rd2 != 255) {
            out.r[rd2] = bits(v[2]);
            out.r[rd2 + 1] = bits(v[3]);
        }
    };
    return p;
}

// TLD4 without offsets gathers the four texels around a corner. With per-texel offsets (PTP: four pairs of signed bytes x0 y0 x1 y1 | x2 y2 x3 y3) result j is always the footprint's
// first texel (i, j) moved by offset j, never corner j: "the single texel T_i0_j0 is selected" for each offset (ARB_gpu_shader5; Vulkan says the same of ConstOffsets).
Program make_tld4(Rng& r) {
    Program p;
    const u32 component = r.below(4), sampler = r.below(2), mask = 1 + r.below(15);
    const bool ptp = r.chance(70);
    s32 ox[4] = {}, oy[4] = {};
    u32 packed[2] = {};
    if (ptp)
        for (u32 j = 0; j < 4; ++j) {
            ox[j] = static_cast<s32>(r.below(9)) - 4;
            oy[j] = static_cast<s32>(r.below(9)) - 4;
            packed[j >> 1] |= (static_cast<u32>(ox[j]) & 0xFF) << ((j & 1) * 16) | (static_cast<u32>(oy[j]) & 0xFF) << ((j & 1) * 16 + 8);
        }
    u32 rd = 12;
    p.family = std::string(ptp ? "TLD4.PTP" : "TLD4") + (pick_run_destination(r, rd) ? kMoved : "");
    if (ptp) {
        p.words.push_back(mov32i(8, packed[0]));
        p.words.push_back(mov32i(9, packed[1]));
        p.sets.push_back({8, packed[0]});
        p.sets.push_back({9, packed[1]});
    }
    // TLD4 Rd, Ra, Rb: Ra the coordinates, Rb the offsets; dim 2D at 28, the channels at 31, the handle at 36, nodep 49, the always-true predicate result at 51, the offset mode
    // (0 none, 2 PTP) at 54 and the component at 56
    p.words.push_back(enc(MxOp::TLD4) | rd | (u64{4} << 8) | (u64{8} << 20) | (u64{2} << 28) | (u64{mask} << 31) | (u64{handle_index(1, sampler)} << 36) | (u64{1} << 49) | (u64{7} << 51) |
                      (u64{ptp ? 2u : 0u} << 54) | (u64{component} << 56) | (u64{7} << 16));
    p.init = [](Rng& rr, u32, Lane& l) {
        const u32 i = rr.below(15), j = rr.below(15);
        l.r[4] = bits(static_cast<float>(i + 1) / 16.0f);
        l.r[5] = bits(static_cast<float>(j + 1) / 16.0f);
    };
    p.expect = [=](const Lane& in, Lane& out) {
        const s32 i = static_cast<s32>(as_f(in.r[4]) * 16.0f) - 1, j = static_cast<s32>(as_f(in.r[5]) * 16.0f) - 1;
        // plain: texel k of the footprint, (i, j + 1), (i + 1, j + 1), (i + 1, j), (i, j); PTP: texel (i, j) plus offset k. Clamped to the edge of the 16 by 16 image
        const s32 right = ptp ? 0 : 1, below = right;
        const s32 fx[4] = {i, i + right, i + right, i}, fy[4] = {j + below, j + below, j, j};
        float v[4];
        for (u32 k = 0; k < 4; ++k) {
            const s32 x = std::min(std::max(fx[k] + ox[k], 0), 15), y = std::min(std::max(fy[k] + oy[k], 0), 15);
            v[k] = texel(static_cast<u32>(x), static_cast<u32>(y), 0, 0, 0, component);
        }
        u32 at = rd;
        for (u32 ch = 0; ch < 4; ++ch)
            if (mask & (1u << ch)) out.r[at++] = bits(v[ch]);
    };
    return p;
}

// ---- internal resolution scaling: the same instructions on a scaled texture (shader_translate.h, RESOLUTION SCALING) ------------------------------------------------------------
//
// The texture and image fixtures exercise the same guest texture at every supported factor.
constexpr RenderScale kCheckedScales[] = {RenderScale::whole(2), RenderScale::whole(3), RenderScale::whole(4), {8}, {9}};
constexpr u32 kScaledSampledId = 9, kScaledImageId = 20;
constexpr u32 kScaledHandleWord = 42, kScaledImageWord = 94;

// One texel of a scaled texture or image, by its own coordinates: distinct within 64 by 64 and four levels, an integer below 2^24.
float scaled_texel(u32 x, u32 y, u32 level, u32 channel) { return static_cast<float>((channel + 1) + 8 * (x + 64 * y + 4096 * level)); }

struct ScaledRun {
    RenderScale scale;
    u32 tex, side, game;
    u32 sx, sy;
    // Independently find pixel-centre ownership, including the truncated last block of a mip.
    s32 edge(s32 x) const { return static_cast<s32>(std::ceil(x * (scale.sixths / 6.0) - 0.5)); }
    u32 fetch(u32 guest, u32 level, u32 offset) const {
        const u32 start = edge(guest);
        const u32 end = guest + 1 == (game >> level) ? side >> level : edge(guest + 1);
        return start + (scale.scaled() ? std::min(offset, end - start - 1) : 0);
    }
};
ScaledRun pick_scaled_run(Rng& r) {
    const u32 choice = r.below(std::size(kCheckedScales) + 1);
    const u32 tex = choice ? choice - 1 : 0;
    const RenderScale scale = choice ? kCheckedScales[tex] : RenderScale{};
    const u32 side = kCheckedScales[tex].pixels(16), lanes = choice ? scale.ceiling() : 4;
    return {scale, tex, side, choice ? 16u : side, r.below(lanes), r.below(lanes)};
}
void apply_run(Program& p, const ScaledRun& s) {
    p.push.push_back({6, s.scale.sixths});
    p.push.push_back({10, s.sx | (s.sy << 16)});
}
std::string run_name(const ScaledRun& s) { return s.scale.scaled() ? std::format(" scaled {:.4g}x", s.scale.factor()) : " scaled, run at 1x"; }
u32 scaled_level_size(const ScaledRun& s, u32 level) { return std::max(1u, s.game >> level); }  // the game's size of the level

// TLDS: the compact fetch of a scaled 2D texture (modes 2, 4, 5 and 12, as make_tlds).
Program make_scaled_tlds(Rng& r) {
    Program p;
    const ScaledRun s = pick_scaled_run(r);
    static const u32 modes[] = {2, 4, 5, 12};
    const u32 mode = modes[r.below(4)];
    const bool offsets = mode == 4 || mode == 12, levels = mode >= 5;
    const s32 ox = offsets ? static_cast<s32>(r.below(3)) - 1 : 0, oy = offsets ? static_cast<s32>(r.below(3)) - 1 : 0;
    const u32 packed = static_cast<u32>(ox & 15) | (static_cast<u32>(oy & 15) << 4);
    u32 select, rd2, rd = 12;
    pick_channels(r, select, rd2);
    p.family = std::string("TLDS") + run_name(s) + (pick_compact_destination(r, rd, rd2) ? kMoved : "");
    if (offsets) {
        p.words.push_back(mov32i(mode == 4 ? 8 : 9, packed));
        p.sets.push_back({mode == 4 ? 8 : 9, packed});
    }
    const u32 handle_word = kScaledHandleWord + s.tex;
    p.words.push_back(enc(MxOp::TLDS) | rd | (u64{4} << 8) | (u64{8} << 20) | (u64{rd2} << 28) | (u64{handle_word} << 36) | (u64{select} << 50) | (u64{mode} << 53) | (u64{1} << 59) | (u64{7} << 16));
    apply_run(p, s);
    p.init = [=](Rng& rr, u32, Lane& l) {
        const u32 level = levels ? rr.below(offsets ? 3 : 4) : 0;
        const u32 size = scaled_level_size(s, level);
        auto coordinate = [&] { return offsets && size >= 3 ? 1 + rr.below(size - 2) : rr.below(size); };
        l.r[4] = coordinate();
        if (mode == 2) l.r[8] = coordinate();  // mode 2: Ra x, Rb y; the others: Ra x, Ra + 1 y
        else l.r[5] = coordinate();
        if (levels) l.r[8] = level;
    };
    p.expect = [=](const Lane& in, Lane& out) {
        const u32 level = levels ? in.r[8] : 0;
        const u32 gx = in.r[4], gy = mode == 2 ? in.r[8] : in.r[5];
        const u32 x = s.fetch(gx + ox, level, s.sx), y = s.fetch(gy + oy, level, s.sy);
        for (const auto& [reg, channel] : compact_results(select, rd, rd2)) out.r[reg] = bits(scaled_texel(x, y, level, channel));
    };
    return p;
}

// TLD and TLDB: the full fetch of a scaled 2D texture, the bindless form with the handle in a register (its id is the low 20 bits, the same word of the table).
Program make_scaled_tld(Rng& r) {
    Program p;
    const ScaledRun s = pick_scaled_run(r);
    const bool bindless = r.chance(50), has_lod = r.chance(60), offsets = r.chance(40);
    const u32 mask = 1 + r.below(15);
    const s32 ox = offsets ? static_cast<s32>(r.below(3)) - 1 : 0, oy = offsets ? static_cast<s32>(r.below(3)) - 1 : 0;
    const u32 packed = static_cast<u32>(ox & 15) | (static_cast<u32>(oy & 15) << 4);
    u32 rd = 12;
    p.family = std::string(bindless ? "TLDB" : "TLD") + run_name(s) + (pick_run_destination(r, rd) ? kMoved : "");
    u32 rb_next = 8;
    const u32 handle_reg = bindless ? rb_next++ : 0;
    const u32 lod_reg = has_lod ? rb_next++ : 0;
    const u32 offset_reg = offsets ? rb_next++ : 0;
    if (offsets) {
        p.words.push_back(mov32i(offset_reg, packed));
        p.sets.push_back({offset_reg, packed});
    }
    u64 w = enc(MxOp::TLD, bindless ? MxForm::Bindless : MxForm::None) | rd | (u64{4} << 8) | (u64{8} << 20) | (u64{2} << 28) | (u64{mask} << 31) | (u64{7} << 51) | (u64{7} << 16);
    if (offsets) w |= u64{1} << 35;
    if (has_lod) w |= u64{1} << 55;
    if (!bindless) w |= u64{kScaledHandleWord + s.tex} << 36;
    p.words.push_back(w);
    apply_run(p, s);
    const u32 handle = kScaledSampledId + s.tex;
    p.init = [=](Rng& rr, u32, Lane& l) {
        const u32 level = has_lod ? rr.below(offsets ? 3 : 4) : 0;
        const u32 size = scaled_level_size(s, level);
        auto coordinate = [&] { return offsets && size >= 3 ? 1 + rr.below(size - 2) : rr.below(size); };
        l.r[4] = coordinate();
        l.r[5] = coordinate();
        if (bindless) l.r[handle_reg] = handle;
        if (has_lod) l.r[lod_reg] = level;
    };
    p.expect = [=](const Lane& in, Lane& out) {
        const u32 level = has_lod ? in.r[lod_reg] : 0;
        const u32 x = s.fetch(in.r[4] + ox, level, s.sx), y = s.fetch(in.r[5] + oy, level, s.sy);
        u32 at = rd;
        for (u32 ch = 0; ch < 4; ++ch)
            if (mask & (1u << ch)) out.r[at++] = bits(scaled_texel(x, y, level, ch));
    };
    return p;
}

// TXQ of a scaled texture: the game's size of the level, the layers (1) and the level count (the image's four).
Program make_scaled_txq(Rng& r) {
    Program p;
    const ScaledRun s = pick_scaled_run(r);
    const bool bindless = r.chance(40);
    const u32 mask = 1 + r.below(15);
    u32 rd = 12;
    p.family = std::string(bindless ? "TXQB" : "TXQ") + run_name(s) + (pick_run_destination(r, rd) ? kMoved : "");
    u64 w = enc(MxOp::TXQ, bindless ? MxForm::Bindless : MxForm::None) | rd | (u64{4} << 8) | (u64{1} << 22) | (u64{mask} << 31) | (u64{7} << 16);
    if (!bindless) w |= u64{kScaledHandleWord + s.tex} << 36;
    p.words.push_back(w);
    apply_run(p, s);
    const u32 handle = kScaledSampledId + s.tex;
    p.init = [=](Rng& rr, u32, Lane& l) {
        const u32 level = rr.below(4);
        if (bindless) {
            l.r[4] = handle;
            l.r[5] = level;
        } else {
            l.r[4] = level;
        }
    };
    p.expect = [=](const Lane& in, Lane& out) {
        const u32 level = in.r[bindless ? 5 : 4];
        const u32 side = scaled_level_size(s, level);
        const u32 values[4] = {side, side, 1, 4};
        u32 at = rd;
        for (u32 k = 0; k < 4; ++k)
            if (mask & (1u << k)) out.r[at++] = values[k];
    };
    return p;
}

// TXQ of an image handle (bank 2 at 0x120): the game's size of a storage image (its type-table word at kSampledArrayCount + id carries the bit), one level.
Program make_scaled_txq_image(Rng& r) {
    Program p;
    const ScaledRun s = pick_scaled_run(r);
    const u32 mask = 1 + r.below(15);
    u32 rd = 12;
    p.family = std::string("TXQI") + run_name(s) + (pick_run_destination(r, rd) ? kMoved : "");
    p.words.push_back(enc(MxOp::TXQ, MxForm::None) | rd | (u64{4} << 8) | (u64{1} << 22) | (u64{mask} << 31) | (u64{kScaledImageWord + 2 * s.tex} << 36) | (u64{7} << 16));
    apply_run(p, s);
    p.init = [](Rng& rr, u32, Lane& l) { l.r[4] = rr.below(1); };  // the image is one level: level 0 (a level past it is the game's own business)
    p.expect = [=](const Lane&, Lane& out) {
        const u32 side = s.game;
        const u32 values[4] = {side, side, 1, 1};
        u32 at = rd;
        for (u32 k = 0; k < 4; ++k)
            if (mask & (1u << k)) out.r[at++] = values[k];
    };
    return p;
}

// TLD4 with per-texel offsets (the PTP form) on a scaled texture: result j is the footprint's first texel shifted by the game's offset j times N.
Program make_scaled_tld4(Rng& r) {
    Program p;
    const ScaledRun s = pick_scaled_run(r);
    const u32 component = r.below(4), mask = 1 + r.below(15);
    s32 ox[4] = {}, oy[4] = {};
    u32 packed[2] = {};
    for (u32 j = 0; j < 4; ++j) {
        ox[j] = static_cast<s32>(r.below(9)) - 4;
        oy[j] = static_cast<s32>(r.below(9)) - 4;
        packed[j >> 1] |= (static_cast<u32>(ox[j]) & 0xFF) << ((j & 1) * 16) | (static_cast<u32>(oy[j]) & 0xFF) << ((j & 1) * 16 + 8);
    }
    u32 rd = 12;
    p.family = std::string("TLD4.PTP") + run_name(s) + (pick_run_destination(r, rd) ? kMoved : "");
    p.words.push_back(mov32i(8, packed[0]));
    p.words.push_back(mov32i(9, packed[1]));
    p.sets.push_back({8, packed[0]});
    p.sets.push_back({9, packed[1]});
    p.words.push_back(enc(MxOp::TLD4) | rd | (u64{4} << 8) | (u64{8} << 20) | (u64{2} << 28) | (u64{mask} << 31) | (u64{kScaledHandleWord + s.tex} << 36) | (u64{1} << 49) | (u64{7} << 51) | (u64{2} << 54) |
                      (u64{component} << 56) | (u64{7} << 16));
    apply_run(p, s);
    p.init = [](Rng& rr, u32, Lane& l) {
        const u32 i = rr.below(15), j = rr.below(15);
        l.r[4] = bits(static_cast<float>(i + 1) / 16.0f);
        l.r[5] = bits(static_cast<float>(j + 1) / 16.0f);
    };
    p.expect = [=](const Lane& in, Lane& out) {
        const s32 x0 = static_cast<s32>(std::floor(as_f(in.r[4]) * s.side - 0.5f));
        const s32 y0 = static_cast<s32>(std::floor(as_f(in.r[5]) * s.side - 0.5f));
        const s32 last = static_cast<s32>(s.side) - 1;
        float v[4];
        for (u32 k = 0; k < 4; ++k) {
            const s32 x = std::min(std::max(x0 + s.edge(ox[k]), 0), last), y = std::min(std::max(y0 + s.edge(oy[k]), 0), last);
            v[k] = scaled_texel(static_cast<u32>(x), static_cast<u32>(y), 0, component);
        }
        u32 at = rd;
        for (u32 ch = 0; ch < 4; ++ch)
            if (mask & (1u << ch)) out.r[at++] = bits(v[ch]);
    };
    return p;
}

// A 2D RGBA32F texture of `side` by `side` with four levels (level l is side >> l across), texel values of scaled_texel (above).
Image make_scaled_texture(CheckGpu& gpu, u32 side) {
    Image image = make_image(VK_IMAGE_TYPE_2D, VK_IMAGE_VIEW_TYPE_2D, {side, side, 1}, 1, 4, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
    u64 total = 0;
    for (u32 l = 0; l < 4; ++l) total += u64{std::max(1u, side >> l)} * std::max(1u, side >> l) * 16;
    CheckGpu::Buffer staging = gpu.make_buffer(total);
    std::vector<VkBufferImageCopy> copies;
    float* at = static_cast<float*>(staging.mapped);
    u64 offset = 0;
    for (u32 l = 0; l < 4; ++l) {
        const u32 size = std::max(1u, side >> l);
        VkBufferImageCopy c{};
        c.bufferOffset = offset;
        c.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, l, 0, 1};
        c.imageExtent = {size, size, 1};
        copies.push_back(c);
        for (u32 y = 0; y < size; ++y)
            for (u32 x = 0; x < size; ++x)
                for (u32 ch = 0; ch < 4; ++ch) *at++ = scaled_texel(x, y, l, ch);
        offset += u64{size} * size * 16;
    }
    vmaFlushAllocation(vk().vma, staging.allocation, 0, VK_WHOLE_SIZE);
    gpu.immediate([&](VkCommandBuffer cb) {
        transition(cb, image.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, 4);
        vkCmdCopyBufferToImage(cb, staging.buffer, image.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, static_cast<u32>(copies.size()), copies.data());
        transition(cb, image.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, 1, 4);
    });
    gpu.destroy(staging);
    return image;
}

}  // namespace

int command_shader_check_tex(const InstallPaths&, const ShaderOptions& options, JsonWriter& result) {
    using Clock = std::chrono::steady_clock;
    const auto started = Clock::now();
    CheckGpu gpu;
    Rng rng(0x7E57F00D);
    // textures, samplers, the type table, the handles of bank 2
    Image images[4];
    for (u32 s = 0; s < 4; ++s) {
        images[s] = make_texture(gpu, kTex[s]);
        gpu.write_sampled(kTex[s].dim, kTex[s].id, images[s].view);
    }
    VkSampler samplers[] = {make_sampler(false), make_sampler(true), make_sampler(true, true), make_sampler(true, true),
                            make_sampler(true, true), make_sampler(false), make_sampler(false, false, true)};
    for (u32 s = 0; s < std::size(samplers); ++s) gpu.write_sampler(s, samplers[s]);
    gpu.write_sampled(T2D, 24, images[1].view);
    CheckGpu::Buffer table = gpu.make_buffer(u64{kTypeTableWords} * sizeof(u32));
    {
        u32* t = static_cast<u32*>(table.mapped);
        std::memset(t, 0, u64{kTypeTableWords} * sizeof(u32));
        for (const auto& tex : kTex) {
            t[tex.id] = tex.dim;
            t[kSampledViewExtents + 2 * tex.id] = tex.w | (tex.h << 16);
            t[kSampledViewExtents + 2 * tex.id + 1] = tex.d;
        }
        t[kSampledArrayCount + 5] = 1;                           // the storage image of SUST (id 5) is in the 2D storage array
        t[24] = T2D | kTypeTableRectangle;
        t[kTypeTableViewSizes + 24] = 16 | (16 << 16);
        t[kSampledViewExtents + 2 * 24] = 16 | (16 << 16);
        const auto snap = nvn::lod_snap(0.25f);
        const u32 modes[] = {0x110770, 0x110772, 0x110774, 0x777, 0x40777};
        for (u32 i = 0; i < 5; ++i) {
            gpu.bank_words(2)[28 + 2 * i] = (i == 3 ? 24 : kTex[1].id) | ((i + 2) << 20);
            u32* params = t + kSamplerParams + 4 * (i + 2);
            params[0] = modes[i];
            params[1] = bits(i == 4 ? snap.bias : 0.0f);
            params[2] = bits(i == 4 ? snap.slope : 1.0f);
            params[3] = (15u * 256) << 16;
        }
        vmaFlushAllocation(vk().vma, table.allocation, 0, VK_WHOLE_SIZE);
        gpu.write_type_table(table);
    }
    u32* bank2 = gpu.bank_words(2);
    for (u32 s = 0; s < 4; ++s)
        for (u32 k = 0; k < 2; ++k) bank2[handle_index(s, k)] = handle_value(s, k);
    Image integer_images[2];
    for (u32 i = 0; i < 2; ++i) {
        integer_images[i] = make_texture(gpu, kTex[1], i ? VK_FORMAT_R8G8B8A8_SINT : VK_FORMAT_R8G8B8A8_UINT);
        gpu.write_sampled(T2D, 7 + i, integer_images[i].view);
        bank2[8 + 2 * (8 + i)] = 7 + i;
        bank2[(i ? kSignedTextureMask : kUnsignedTextureMask) / 4] = 1u << (8 + i);
    }
    // the storage image of SUST: 2D, 16 by 16, id 5 in the 2D storage array
    Image storage = make_image(VK_IMAGE_TYPE_2D, VK_IMAGE_VIEW_TYPE_2D, {16, 16, 1}, 1, 1, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
    CheckGpu::Buffer readback = gpu.make_buffer(16 * 16 * 16);
    gpu.immediate([&](VkCommandBuffer cb) {
        transition(cb, storage.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 1, 1);
        VkClearColorValue zero{};
        VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        vkCmdClearColorImage(cb, storage.image, VK_IMAGE_LAYOUT_GENERAL, &zero, 1, &range);
    });
    gpu.write_storage_image(1, 5, storage.view);
    bank2[kSustHandle] = 5;
    bank2[kImageTxqWord] = 5;
    bank2[kImageTxqWord + 2] = 6;  // an image id nothing is bound under (TXQI unbound): its type-table word is 0 (the 1D array), where id 6 is a null descriptor
    gpu.write_storage_image(0, 6, VK_NULL_HANDLE);

    Image scaled_textures[std::size(kCheckedScales)], scaled_images[std::size(kCheckedScales)];
    for (u32 k = 0; k < std::size(kCheckedScales); ++k) {
        const u32 side = kCheckedScales[k].pixels(16);
        scaled_textures[k] = make_scaled_texture(gpu, side);
        gpu.write_sampled(T2D, kScaledSampledId + k, scaled_textures[k].view);
        scaled_images[k] = make_image(VK_IMAGE_TYPE_2D, VK_IMAGE_VIEW_TYPE_2D, {side, side, 1}, 1, 1, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
        Image& scaled_image = scaled_images[k];
        gpu.immediate([&](VkCommandBuffer cb) { transition(cb, scaled_image.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 1, 1); });
        gpu.write_storage_image(1, kScaledImageId + k, scaled_images[k].view);
        static_cast<u32*>(table.mapped)[kScaledSampledId + k] = 1 | kTypeTableScaled;                         // the scaled flag of the sampled id, view type 2D
        static_cast<u32*>(table.mapped)[kSampledArrayCount + kScaledImageId + k] = 1 | kTypeTableScaled;      // and of the image id, storage array 2D
        static_cast<u32*>(table.mapped)[kTypeTableViewSizes + kScaledSampledId + k] = 16 | (16 << 16);
        static_cast<u32*>(table.mapped)[kTypeTableViewSizes + kSampledArrayCount + kScaledImageId + k] = 16 | (16 << 16);
        bank2[kScaledHandleWord + k] = kScaledSampledId + k;
        bank2[kScaledImageWord + 2 * k] = kScaledImageId + k;
    }
    vmaFlushAllocation(vk().vma, table.allocation, 0, VK_WHOLE_SIZE);

    struct Tally {
        u64 modules = 0, cases = 0, mismatches = 0, declined = 0, refused = 0;
        std::string example;
    };
    std::map<std::string, Tally> by_family;
    const auto wanted = [&](std::string_view family) { return options.only.empty() || family.contains(options.only); };
    u64 total_cases = 0, total_mismatches = 0, total_declined = 0, total_refused = 0;
    auto run_module = [&](const std::vector<u64>& words, Tally& tally, std::vector<u32>& spirv_out, std::string& note, bool extended = false) -> bool {
        ShaderStage stage;
        stage.kind = ShaderKind::Compute;
        u32 offset = 8;
        for (u64 w : words) {
            stage.code.insts.push_back(mx_decode(w, offset));
            offset += 8;
        }
        stage.code.insts.push_back(mx_decode(0xE30000000007000Full, offset));
        TranslateOptions topt;
        topt.alu_test = true;
        topt.draw_formats = true;
        topt.extended_sampling = extended;
        topt.test_register_count = kRegs;
        const TranslateResult tr = translate_shader(stage, topt);
        if (!tr.ok) {
            ++tally.declined;
            ++total_declined;
            note = "the translator declined: " + (tr.iface.unsupported.empty() ? tr.error : tr.iface.unsupported[0].what);
            return false;
        }
        spirv_out = tr.spirv;
        return true;
    };

    const std::function<Program(Rng&)> makers[] = {[](Rng& r) { return make_tlds(r, 0); }, [](Rng& r) { return make_tlds(r, 1); }, [](Rng& r) { return make_tlds(r, 2); }, make_texs, [](Rng& r) { return make_tex_full(r, false); }, [](Rng& r) { return make_tex_full(r, true); }, make_txq, make_txq_image, make_tld4s, make_tld4, make_scaled_tlds, make_scaled_tld, make_scaled_txq, make_scaled_txq_image, make_scaled_tld4, make_extended};
    for (const auto& make : makers) {
        for (u32 module = 0; module < kModules; ++module) {
            Program program = make(rng);
        if (!wanted(program.family)) continue;
            Tally& tally = by_family[program.family];
            ++tally.modules;
            std::vector<u32> spirv;
            std::string note;
            if (!run_module(program.words, tally, spirv, note, program.family == "TEX.extended")) {
                if (tally.example.empty()) tally.example = note;
                continue;
            }
            for (const u32 w : {6u, 7u, 10u}) gpu.set_push_word(w, 0);
            for (const auto& [w, v] : program.push) gpu.set_push_word(w, v);
            std::vector<Lane> lanes(kGroups * kLanes);
            u32* mapped = gpu.test_words();
            for (u32 index = 0; index < lanes.size(); ++index) {
                Lane& l = lanes[index];
                for (u32 i = 0; i < kRegs; ++i) l.r[i] = static_cast<u32>(rng.next());
                program.init(rng, index, l);
                u32* at = mapped + u64{index} * kStride;
                for (u32 i = 0; i < kRegs; ++i) at[i] = l.r[i];
                for (u32 i = 0; i < 11; ++i) at[kRegs + i] = 0;
            }
            std::string error;
            if (!gpu.run(spirv, kGroups, error)) {
                ++tally.refused;
                ++total_refused;
                if (tally.example.empty()) tally.example = error;
                continue;
            }
            for (u32 index = 0; index < lanes.size(); ++index) {
                // the registers the instruction sees: the lane's, then the constants the program's own MOV32I words leave (a destination may be one of those registers)
                Lane seen = lanes[index];
                for (const auto& [reg, value] : program.sets) seen.r[reg] = value;
                Lane want = seen;
                program.expect(seen, want);
                const u32* at = mapped + u64{index} * kStride;
                ++tally.cases;
                ++total_cases;
                for (u32 i = 0; i < kRegs; ++i) {
                    if (at[i] == want.r[i]) continue;
                    ++tally.mismatches;
                    ++total_mismatches;
                    if (tally.example.empty())
                        tally.example = std::format("{}: lane {} R{}: gpu 0x{:08x}, expected 0x{:08x}; word {:016x}; inputs R4 {:08x} R5 {:08x} R8 {:08x} R9 {:08x}", program.family, index, i, at[i], want.r[i], program.words.back(),
                                                    lanes[index].r[4], lanes[index].r[5], lanes[index].r[8], lanes[index].r[9]);
                    break;
                }
            }
        }
    }

    // SUST: every invocation writes four floats of its own to the texel (index mod 16, index / 16) of the storage image; the image is read back and compared.
    if (wanted("SUST")) {
        Tally& tally = by_family["SUST"];
        for (const u32 w : {6u, 7u, 10u}) gpu.set_push_word(w, 0);
        for (u32 module = 0; module < kModules / 4; ++module) {
            ++tally.modules;
            // The handle (envytools gm107.c): variant 0 the bank-2 form (bit 51 set, the word index at 36); 1 and 2 the register form (bit 51 clear, the handle in R12 named at
            // 39..46), which is the form of all the game's SUSTs; variant 2's handle has high bits set above the 20-bit image id.
            const u32 variant = module % 3;
            const u64 handle_field = variant == 0 ? (u64{1} << 51) | (u64{kSustHandle} << 36) : (u64{12} << 39);
            const u64 word = enc(MxOp::SUST) | 8 | (u64{4} << 8) | (u64{0xF} << 20) | (u64{3} << 33) | handle_field | (u64{7} << 16);
            // SUST [Ra], Rd: the coordinates at Ra (x) and Ra+1 (y), the four values at Rd
            std::vector<u32> spirv;
            std::string note;
            if (!run_module({word}, tally, spirv, note)) {
                if (tally.example.empty()) tally.example = note;
                continue;
            }
            std::vector<Lane> lanes(kGroups * kLanes);
            u32* mapped = gpu.test_words();
            for (u32 index = 0; index < lanes.size(); ++index) {
                Lane& l = lanes[index];
                for (u32 i = 0; i < kRegs; ++i) l.r[i] = static_cast<u32>(rng.next()) & 0xBFFFFFFFu;  // values that are not NaN
                l.r[4] = index % 16;
                l.r[5] = index / 16;
                l.r[12] = variant == 2 ? 5u | 0xABC00000u : 5u;  // the register form's handle: image id 5
                u32* at = mapped + u64{index} * kStride;
                for (u32 i = 0; i < kRegs; ++i) at[i] = l.r[i];
                for (u32 i = 0; i < 11; ++i) at[kRegs + i] = 0;
            }
            // the previous module's texels must not leak into this one
            gpu.immediate([&](VkCommandBuffer cb) {
                VkClearColorValue zero{};
                VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                vkCmdClearColorImage(cb, storage.image, VK_IMAGE_LAYOUT_GENERAL, &zero, 1, &range);
            });
            std::string error;
            if (!gpu.run(spirv, kGroups, error)) {
                ++tally.refused;
                ++total_refused;
                if (tally.example.empty()) tally.example = error;
                continue;
            }
            gpu.immediate([&](VkCommandBuffer cb) {
                VkBufferImageCopy c{};
                c.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                c.imageExtent = {16, 16, 1};
                VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
                mb.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
                mb.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
                mb.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
                mb.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT;
                VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
                dep.memoryBarrierCount = 1;
                dep.pMemoryBarriers = &mb;
                vkCmdPipelineBarrier2(cb, &dep);
                vkCmdCopyImageToBuffer(cb, storage.image, VK_IMAGE_LAYOUT_GENERAL, readback.buffer, 1, &c);
            });
            vmaInvalidateAllocation(vk().vma, readback.allocation, 0, VK_WHOLE_SIZE);
            const u32* texels = static_cast<const u32*>(readback.mapped);
            for (u32 y = 0; y < 16; ++y) {
                for (u32 x = 0; x < 16; ++x) {
                    const u32 index = y * 16 + x;
                    ++tally.cases;
                    ++total_cases;
                    const bool written = index < lanes.size();
                    bool same = true;
                    for (u32 c = 0; c < 4; ++c) same &= texels[index * 4 + c] == (written ? lanes[index].r[8 + c] : 0u);
                    if (same) continue;
                    ++tally.mismatches;
                    ++total_mismatches;
                    if (tally.example.empty()) tally.example = std::format("SUST: texel ({}, {}): gpu {:08x} {:08x} {:08x} {:08x}", x, y, texels[index * 4], texels[index * 4 + 1], texels[index * 4 + 2], texels[index * 4 + 3]);
                }
            }
        }
    }

    // Read back each physical pixel. A sub-dispatch writes only the matching offset in its guest texel.
    {
        CheckGpu::Buffer scaled_readback = gpu.make_buffer(64 * 64 * 16);
        for (u32 module = 0; module < 12; ++module) {
            const ScaledRun s = pick_scaled_run(rng);
            const std::string family = "SUST" + run_name(s);
            if (!wanted(family)) continue;
            Tally& tally = by_family[family];
            ++tally.modules;
            const u64 word = enc(MxOp::SUST) | 8 | (u64{4} << 8) | (u64{0xF} << 20) | (u64{3} << 33) | (u64{12} << 39) | (u64{7} << 16);
            std::vector<u32> spirv;
            std::string note;
            if (!run_module({word}, tally, spirv, note)) {
                if (tally.example.empty()) tally.example = note;
                continue;
            }
            const u32 image_index = s.tex, side = s.side;
            std::vector<Lane> lanes(kGroups * kLanes);
            u32* mapped = gpu.test_words();
            for (u32 index = 0; index < lanes.size(); ++index) {
                Lane& l = lanes[index];
                for (u32 i = 0; i < kRegs; ++i) l.r[i] = static_cast<u32>(rng.next()) & 0xBFFFFFFFu;  // values that are not NaN
                l.r[4] = index % 16;
                l.r[5] = index / 16;
                l.r[12] = kScaledImageId + image_index;
                u32* at = mapped + u64{index} * kStride;
                for (u32 i = 0; i < kRegs; ++i) at[i] = l.r[i];
                for (u32 i = 0; i < 11; ++i) at[kRegs + i] = 0;
            }
            gpu.immediate([&](VkCommandBuffer cb) {
                VkClearColorValue zero{};
                VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                vkCmdClearColorImage(cb, scaled_images[image_index].image, VK_IMAGE_LAYOUT_GENERAL, &zero, 1, &range);
            });
            for (u32 w : {6u, 7u, 10u}) gpu.set_push_word(w, 0);
            gpu.set_push_word(6, s.scale.sixths);
            gpu.set_push_word(10, s.sx | (s.sy << 16));
            std::string error;
            if (!gpu.run(spirv, kGroups, error)) {
                ++tally.refused;
                ++total_refused;
                if (tally.example.empty()) tally.example = error;
                continue;
            }
            gpu.immediate([&](VkCommandBuffer cb) {
                VkBufferImageCopy c{};
                c.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                c.imageExtent = {side, side, 1};
                VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
                mb.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
                mb.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
                mb.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
                mb.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT;
                VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
                dep.memoryBarrierCount = 1;
                dep.pMemoryBarriers = &mb;
                vkCmdPipelineBarrier2(cb, &dep);
                vkCmdCopyImageToBuffer(cb, scaled_images[image_index].image, VK_IMAGE_LAYOUT_GENERAL, scaled_readback.buffer, 1, &c);
            });
            vmaInvalidateAllocation(vk().vma, scaled_readback.allocation, 0, VK_WHOLE_SIZE);
            const u32* texels = static_cast<const u32*>(scaled_readback.mapped);
            const double factor = s.scale.sixths / 6.0;
            for (u32 y = 0; y < side; ++y) {
                for (u32 x = 0; x < side; ++x) {
                    const u32 gx = static_cast<u32>((x + 0.5) / factor), gy = static_cast<u32>((y + 0.5) / factor);
                    const u32 index = gy * 16 + gx;
                    const bool written = gx < 16 && gy < 16 && index < lanes.size() &&
                        (!s.scale.scaled() || (x - s.edge(gx) == s.sx && y - s.edge(gy) == s.sy));
                    ++tally.cases;
                    ++total_cases;
                    bool same = true;
                    for (u32 c = 0; c < 4; ++c) same &= texels[(u64{y} * side + x) * 4 + c] == (written ? lanes[index].r[8 + c] : 0u);
                    if (same) continue;
                    ++tally.mismatches;
                    ++total_mismatches;
                    if (tally.example.empty()) tally.example = std::format("SUST{}: texel ({}, {}): gpu {:08x} {:08x} {:08x} {:08x}, expected {}", run_name(s), x, y, texels[(u64{y} * side + x) * 4], texels[(u64{y} * side + x) * 4 + 1], texels[(u64{y} * side + x) * 4 + 2], texels[(u64{y} * side + x) * 4 + 3], written ? std::format("lane {}'s", index) : std::string("zero"));
                }
            }
        }
        gpu.destroy(scaled_readback);
    }

    gpu.destroy(readback);
    gpu.destroy(table);
    for (Image& i : scaled_textures) destroy_image(i);
    for (Image& i : scaled_images) destroy_image(i);
    destroy_image(storage);
    for (Image& i : images) destroy_image(i);
    for (Image& i : integer_images) destroy_image(i);
    for (VkSampler s : samplers) vkDestroySampler(vk().device, s, nullptr);
    const bool ok = total_cases != 0 && total_mismatches == 0 && total_declined == 0 && total_refused == 0;
    result.field("mode", "check_tex").field("ok", ok);
    result.field("families", by_family.size()).field("cases_compared", total_cases).field("mismatching_cases", total_mismatches).field("modules_the_translator_declined", total_declined).field("modules_the_driver_refused", total_refused);
    result.field("seconds", std::chrono::duration<double>(Clock::now() - started).count());
    result.key("not_stated").begin_array();
    result.value("filtered values between texel centres (the device's own)");
    result.value("depth-compare sampling");
    result.value("cube maps and cube arrays");
    result.value("implicit-level and bias samples (a compute stage has no derivatives)");
    result.value("TMML, the level-of-detail query (it needs derivatives too)");
    result.end_array();
    result.key("families_detail").begin_array();
    for (const auto& [name, t] : by_family) {
        result.begin_object().field("family", name).field("modules", t.modules).field("cases", t.cases).field("mismatches", t.mismatches).field("declined", t.declined).field("refused", t.refused);
        if (!t.example.empty()) result.field("first_problem", t.example);
        result.end_object();
    }
    result.end_array();
    std::println(stderr, "shader check-tex: {} families, {} cases, {} mismatches, {} modules declined, {} refused by the driver", by_family.size(), total_cases, total_mismatches, total_declined, total_refused);
    return ok ? 0 : 1;
}

}  // namespace ttyd
