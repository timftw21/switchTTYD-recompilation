// NVN textures as Vulkan images (vk_texture.h).

#include "graphics/vk_texture.h"

#include <algorithm>
#include <bit>
#include <cstring>
#include <format>
#include <map>
#include <mutex>
#include <tuple>

#include "graphics/nvn_internal.h"

namespace ttyd {

namespace {

// The deswizzle compute shader (src/graphics/shaders/deswizzle.comp), compiled by glslc at build time.
const u32 kDeswizzleSpirv[] =
#include "deswizzle.comp.spv.inc"
    ;

struct DeswizzlePush {
    u64 source, destination;
    u32 pitch_words, row_words, height, depth, gob_columns, blocks_down, gobs_tall, gobs_deep, source_layer_words, destination_layer_words;
};
static_assert(sizeof(DeswizzlePush) == 56);

VkPipelineLayout g_pipeline_layout = VK_NULL_HANDLE;
VkPipeline g_pipeline = VK_NULL_HANDLE;

constexpr u32 kTargetBuffer = 10;
constexpr u32 kFlagCompressible = 0x8, kFlagLinear = 0x10, kFlagLayoutBits = 0x2 | 0x10 | 0x20 | 0x40 | 0x200;
constexpr u32 kLastBcId = 80;  // ids above this with a block larger than one texel are ASTC

// ---- the NVN format enum -------------------------------------------------------------------------------------------------------------

// kNorm is the driver's flag at +19 of the format entry: set for the unsigned normalized formats and clear for the signed ones (the self-test found the ten
// SNORM rows clear), so the SNORM rows carry no flag.
constexpr u8 kSrgb = 1, kNorm = 2, kDepth = 4, kStencil = 8, kUnchecked = 16;
struct FormatRow {
    u32 id;
    VkFormat vk;
    u8 bytes;
    u8 bits[6];  // R, G, B, A, depth, stencil (the driver's entry at +10 to +15)
    u8 flags;
};
#define COLOR(id, vk, bytes, r, g, b, a, flags) {id, vk, bytes, {r, g, b, a, 0, 0}, flags}
#define BLOCK(id, vk, bytes, flags) {id, vk, bytes, {0, 0, 0, 0, 0, 0}, flags}
// The NVN enum order (the driver's format table is indexed by it): the single-channel formats, then two, three and four channels (8, 16 then 32 bits
// each: the table's bit widths and block bytes pin the order), the depth and stencil formats, the packed ones and the block-compressed ones.
constexpr FormatRow kFormats[] = {
    COLOR(1, VK_FORMAT_R8_UNORM, 1, 8, 0, 0, 0, kNorm), COLOR(2, VK_FORMAT_R8_SNORM, 1, 8, 0, 0, 0, 0), COLOR(3, VK_FORMAT_R8_UINT, 1, 8, 0, 0, 0, 0),
    COLOR(4, VK_FORMAT_R8_SINT, 1, 8, 0, 0, 0, 0), COLOR(5, VK_FORMAT_R16_SFLOAT, 2, 16, 0, 0, 0, 0), COLOR(6, VK_FORMAT_R16_UNORM, 2, 16, 0, 0, 0, kNorm),
    COLOR(7, VK_FORMAT_R16_SNORM, 2, 16, 0, 0, 0, 0), COLOR(8, VK_FORMAT_R16_UINT, 2, 16, 0, 0, 0, 0), COLOR(9, VK_FORMAT_R16_SINT, 2, 16, 0, 0, 0, 0),
    COLOR(10, VK_FORMAT_R32_SFLOAT, 4, 32, 0, 0, 0, 0), COLOR(11, VK_FORMAT_R32_UINT, 4, 32, 0, 0, 0, 0), COLOR(12, VK_FORMAT_R32_SINT, 4, 32, 0, 0, 0, 0),
    COLOR(13, VK_FORMAT_R8G8_UNORM, 2, 8, 8, 0, 0, kNorm), COLOR(14, VK_FORMAT_R8G8_SNORM, 2, 8, 8, 0, 0, 0), COLOR(15, VK_FORMAT_R8G8_UINT, 2, 8, 8, 0, 0, 0),
    COLOR(16, VK_FORMAT_R8G8_SINT, 2, 8, 8, 0, 0, 0), COLOR(17, VK_FORMAT_R16G16_SFLOAT, 4, 16, 16, 0, 0, 0), COLOR(18, VK_FORMAT_R16G16_UNORM, 4, 16, 16, 0, 0, kNorm),
    COLOR(19, VK_FORMAT_R16G16_SNORM, 4, 16, 16, 0, 0, 0), COLOR(20, VK_FORMAT_R16G16_UINT, 4, 16, 16, 0, 0, 0), COLOR(21, VK_FORMAT_R16G16_SINT, 4, 16, 16, 0, 0, 0),
    COLOR(22, VK_FORMAT_R32G32_SFLOAT, 8, 32, 32, 0, 0, 0), COLOR(23, VK_FORMAT_R32G32_UINT, 8, 32, 32, 0, 0, 0), COLOR(24, VK_FORMAT_R32G32_SINT, 8, 32, 32, 0, 0, 0),
    COLOR(25, VK_FORMAT_R8G8B8_UNORM, 3, 8, 8, 8, 0, kNorm), COLOR(26, VK_FORMAT_R8G8B8_SNORM, 3, 8, 8, 8, 0, 0), COLOR(27, VK_FORMAT_R8G8B8_UINT, 3, 8, 8, 8, 0, 0),
    COLOR(28, VK_FORMAT_R8G8B8_SINT, 3, 8, 8, 8, 0, 0), COLOR(29, VK_FORMAT_R16G16B16_SFLOAT, 6, 16, 16, 16, 0, 0), COLOR(30, VK_FORMAT_R16G16B16_UNORM, 6, 16, 16, 16, 0, kNorm),
    COLOR(31, VK_FORMAT_R16G16B16_SNORM, 6, 16, 16, 16, 0, 0), COLOR(32, VK_FORMAT_R16G16B16_UINT, 6, 16, 16, 16, 0, 0), COLOR(33, VK_FORMAT_R16G16B16_SINT, 6, 16, 16, 16, 0, 0),
    COLOR(34, VK_FORMAT_R32G32B32_SFLOAT, 12, 32, 32, 32, 0, 0), COLOR(35, VK_FORMAT_R32G32B32_UINT, 12, 32, 32, 32, 0, 0), COLOR(36, VK_FORMAT_R32G32B32_SINT, 12, 32, 32, 32, 0, 0),
    COLOR(37, VK_FORMAT_R8G8B8A8_UNORM, 4, 8, 8, 8, 8, kNorm), COLOR(38, VK_FORMAT_R8G8B8A8_SNORM, 4, 8, 8, 8, 8, 0), COLOR(39, VK_FORMAT_R8G8B8A8_UINT, 4, 8, 8, 8, 8, 0),
    COLOR(40, VK_FORMAT_R8G8B8A8_SINT, 4, 8, 8, 8, 8, 0), COLOR(41, VK_FORMAT_R16G16B16A16_SFLOAT, 8, 16, 16, 16, 16, 0), COLOR(42, VK_FORMAT_R16G16B16A16_UNORM, 8, 16, 16, 16, 16, kNorm),
    COLOR(43, VK_FORMAT_R16G16B16A16_SNORM, 8, 16, 16, 16, 16, 0), COLOR(44, VK_FORMAT_R16G16B16A16_UINT, 8, 16, 16, 16, 16, 0), COLOR(45, VK_FORMAT_R16G16B16A16_SINT, 8, 16, 16, 16, 16, 0),
    COLOR(46, VK_FORMAT_R32G32B32A32_SFLOAT, 16, 32, 32, 32, 32, 0), COLOR(47, VK_FORMAT_R32G32B32A32_UINT, 16, 32, 32, 32, 32, 0), COLOR(48, VK_FORMAT_R32G32B32A32_SINT, 16, 32, 32, 32, 32, 0),
    {49, VK_FORMAT_S8_UINT, 1, {0, 0, 0, 0, 0, 8}, kStencil}, {50, VK_FORMAT_D16_UNORM, 2, {0, 0, 0, 0, 16, 0}, kDepth},
    {51, VK_FORMAT_X8_D24_UNORM_PACK32, 4, {0, 0, 0, 0, 24, 0}, kDepth | kUnchecked}, {52, VK_FORMAT_D32_SFLOAT, 4, {0, 0, 0, 0, 32, 0}, kDepth},
    {53, VK_FORMAT_D24_UNORM_S8_UINT, 4, {0, 0, 0, 0, 24, 8}, kDepth | kStencil}, {54, VK_FORMAT_D32_SFLOAT_S8_UINT, 8, {0, 0, 0, 0, 32, 8}, kDepth | kStencil | kUnchecked},
    COLOR(55, VK_FORMAT_R8G8B8A8_SRGB, 4, 8, 8, 8, 0, kSrgb | kNorm | kUnchecked), COLOR(56, VK_FORMAT_R8G8B8A8_SRGB, 4, 8, 8, 8, 8, kSrgb | kNorm),
    COLOR(61, VK_FORMAT_A2B10G10R10_UNORM_PACK32, 4, 10, 10, 10, 2, kNorm), COLOR(62, VK_FORMAT_A2B10G10R10_UINT_PACK32, 4, 10, 10, 10, 2, 0),
    COLOR(63, VK_FORMAT_B10G11R11_UFLOAT_PACK32, 4, 11, 11, 10, 0, 0),
    BLOCK(65, VK_FORMAT_BC1_RGB_UNORM_BLOCK, 8, kNorm), BLOCK(66, VK_FORMAT_BC1_RGBA_UNORM_BLOCK, 8, kNorm), BLOCK(67, VK_FORMAT_BC2_UNORM_BLOCK, 16, kNorm),
    BLOCK(68, VK_FORMAT_BC3_UNORM_BLOCK, 16, kNorm), BLOCK(69, VK_FORMAT_BC1_RGB_SRGB_BLOCK, 8, kSrgb | kNorm), BLOCK(70, VK_FORMAT_BC1_RGBA_SRGB_BLOCK, 8, kSrgb | kNorm),
    BLOCK(71, VK_FORMAT_BC2_SRGB_BLOCK, 16, kSrgb | kNorm), BLOCK(72, VK_FORMAT_BC3_SRGB_BLOCK, 16, kSrgb | kNorm), BLOCK(73, VK_FORMAT_BC4_UNORM_BLOCK, 8, kNorm),
    BLOCK(74, VK_FORMAT_BC4_SNORM_BLOCK, 8, 0), BLOCK(75, VK_FORMAT_BC5_UNORM_BLOCK, 16, kNorm), BLOCK(76, VK_FORMAT_BC5_SNORM_BLOCK, 16, 0),
    BLOCK(77, VK_FORMAT_BC7_UNORM_BLOCK, 16, kNorm), BLOCK(78, VK_FORMAT_BC7_SRGB_BLOCK, 16, kSrgb | kNorm), BLOCK(79, VK_FORMAT_BC6H_SFLOAT_BLOCK, 16, 0),
    BLOCK(80, VK_FORMAT_BC6H_UFLOAT_BLOCK, 16, 0),
};

const FormatRow* find_row(u32 id) {
    for (const FormatRow& r : kFormats)
        if (r.id == id) return &r;
    return nullptr;
}

bool format_supported(VkFormat format, VkFormatFeatureFlags needed) {
    VkFormatProperties properties;
    vkGetPhysicalDeviceFormatProperties(vk().physical, format, &properties);
    return (properties.optimalTilingFeatures & needed) == needed;
}

// Checks a table row against the driver's own entry for the id. An empty string when they agree.
std::string verify_row(const FormatRow& row) {
    const u8* entry = nvn_format_entry(row.id);
    if (!entry) return "the driver's format table has no such entry";
    const bool block = row.vk >= VK_FORMAT_BC1_RGB_UNORM_BLOCK && row.vk <= VK_FORMAT_BC7_SRGB_BLOCK;
    const u32 want_w = block ? 4 : 1;
    if (entry[8] != want_w || entry[9] != want_w) return std::format("the block is {}x{} texels in the driver's table, {}x{} here", entry[8], entry[9], want_w, want_w);
    if (entry[16] != row.bytes) return std::format("the driver's table has {} bytes per block, this table {}", entry[16], row.bytes);
    if (!(row.flags & kUnchecked))
        for (int i = 0; i < 6; ++i)
            if (entry[10 + i] != row.bits[i]) return std::format("channel {} has {} bits in the driver's table, {} here", "RGBADS"[i], entry[10 + i], row.bits[i]);
    if (!(row.flags & (kDepth | kStencil | kUnchecked)) && ((entry[18] != 0) != ((row.flags & kSrgb) != 0))) return "the driver's table and this one disagree about sRGB";
    if (!(row.flags & (kDepth | kStencil)) && ((entry[19] != 0) != ((row.flags & kNorm) != 0))) return "the driver's table and this one disagree about normalized types";
    return {};
}

std::mutex g_format_lock;
std::map<u32, std::string> g_format_problems;  // id -> why (cached; empty: fine)

std::mutex g_notes_lock;
std::vector<std::string> g_notes;
std::vector<std::string> g_measurements;  // under g_notes_lock
void note(const std::string& text) {
    std::lock_guard lock(g_notes_lock);
    if (g_notes.size() < 24) g_notes.push_back(text);
}

}  // namespace

bool vk_format_info(u32 nvn_format, VkFormatInfo& out, std::string& why) {
    out = VkFormatInfo{};
    const u8* entry = nvn_format_entry(nvn_format);
    if (!entry || entry[16] == 0) {
        why = std::format("NVN format {} has no entry in the driver's format table", nvn_format);
        return false;
    }
    out.block_width = entry[8];
    out.block_height = entry[9];
    out.bytes = entry[16];
    const FormatRow* row = find_row(nvn_format);
    if (!row) {
        if (nvn_format > kLastBcId && (entry[8] > 1 || entry[9] > 1)) {  // ASTC: a block of 4x4 to 12x12 texels, 16 bytes
            out.astc = out.compressed = true;
            out.srgb = entry[18] != 0;
            out.format = VK_FORMAT_R8G8B8A8_UNORM;  // the placeholder image (astc_pending): the decode is M4's
            return true;
        }
        why = std::format("NVN format {} has no Vulkan mapping in the table (the driver's entry: {}x{} texels, {} bytes)", nvn_format, entry[8], entry[9], entry[16]);
        return false;
    }
    {
        std::lock_guard lock(g_format_lock);
        auto it = g_format_problems.find(nvn_format);
        if (it == g_format_problems.end()) it = g_format_problems.emplace(nvn_format, verify_row(*row)).first;
        if (!it->second.empty()) {
            why = std::format("NVN format {}: {}", nvn_format, it->second);
            return false;
        }
    }
    out.format = row->vk;
    out.srgb = (row->flags & kSrgb) != 0;
    out.depth = (row->flags & kDepth) != 0;
    out.stencil = (row->flags & kStencil) != 0;
    out.compressed = out.block_width > 1;
    out.aspect = (out.depth ? VK_IMAGE_ASPECT_DEPTH_BIT : 0) | (out.stencil ? VK_IMAGE_ASPECT_STENCIL_BIT : 0);
    if (!out.depth && !out.stencil) out.aspect = VK_IMAGE_ASPECT_COLOR_BIT;
    // Depth formats the device lacks get the nearest it has.
    if (out.format == VK_FORMAT_X8_D24_UNORM_PACK32 && !format_supported(out.format, VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT)) out.format = VK_FORMAT_D32_SFLOAT;
    if (out.format == VK_FORMAT_D24_UNORM_S8_UINT && !format_supported(out.format, VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT)) out.format = VK_FORMAT_D32_SFLOAT_S8_UINT;
    return true;
}

// Every row of the table against the driver's, for the self-test: the ids that disagree with a reason each.
std::vector<std::pair<u32, std::string>> vk_format_table_problems() {
    std::vector<std::pair<u32, std::string>> out;
    for (const FormatRow& r : kFormats)
        if (std::string why = verify_row(r); !why.empty()) out.emplace_back(r.id, why);
    return out;
}

u32 vk_target_layers(u32 target, u32 depth) {
    switch (target) {
        case 3: case 4: case 6: return std::max(depth, 1u);  // arrays: the builder's depth is the layer count
        case 8: return 6;                                    // a cube map
        case 9: return std::max(depth, 6u);                  // a cube map array
        default: return 1;
    }
}

bool vk_texture_layout(u32 target, u32 format, u32 width, u32 height, u32 depth, u32 levels, VkTextureLayout& out, std::string& why) {
    out = VkTextureLayout{};
    u32 block_width = 1, block_height = 1, bytes = 0;
    nvn_format_block(format, &block_width, &block_height, &bytes);
    if (bytes == 0) {
        why = std::format("NVN format {} has no size in the driver's table", format);
        return false;
    }
    out.layers = vk_target_layers(target, depth);
    u64 source = 0, staging = 0;
    for (u32 level = 0; level < levels; ++level) {
        VkLevelGeometry g;
        g.width = std::max(width >> level, 1u);
        g.height = std::max(height >> level, 1u);
        g.depth = target == 2 ? std::max(depth >> level, 1u) : 1;
        NvnBlockLinearLevel b;
        if (!nvn_block_linear_level(target, format, g.width, g.height, g.depth, &b)) {
            why = "the block-linear rule has no size for the format";
            return false;
        }
        g.width_blocks = b.width_blocks;
        g.height_blocks = b.height_blocks;
        g.gob_columns = b.gob_columns;
        g.blocks_down = b.blocks_down;
        g.gobs_tall = b.gobs_tall;
        g.gobs_deep = b.gobs_deep;
        g.source_offset = source;
        g.source_bytes = b.storage_bytes;
        g.row_words = static_cast<u32>((u64{b.width_blocks} * bytes + 3) / 4);
        g.pitch_words = g.row_words;
        staging = (staging + 15) & ~u64{15};
        g.staging_offset = staging;
        g.staging_bytes = u64{g.pitch_words} * 4 * b.height_blocks * g.depth * out.layers;
        staging += g.staging_bytes;
        source += b.storage_bytes;
        out.levels.push_back(g);
    }
    // Layers follow each other, each starting on a boundary of level 0's block (the largest the layer has).
    const u64 block0 = out.levels.empty() ? 512 : 512ull * out.levels[0].gobs_tall * out.levels[0].gobs_deep;
    out.layer_stride = out.layers > 1 ? (source + block0 - 1) / block0 * block0 : source;
    out.source_bytes = out.layer_stride * out.layers;
    out.staging_bytes = staging;
    return true;
}

namespace {

// ---- the image registry ---------------------------------------------------------------------------------------------------------------

using ImageKey = std::tuple<const NvnPool*, u64, u32, u32, u32, u32, u32, u32, u32>;  // pool, offset, target, width, height, depth, levels, samples, layout flags
std::mutex g_registry_lock;
std::map<ImageKey, VkImageRec*> g_registry;

ImageKey key_of(const NvnTexture& t) { return {t.pool, t.offset, t.target, t.width, t.height, t.depth, t.levels, t.samples, t.flags & kFlagLayoutBits}; }

std::array<u32, 6> view_key(const VkViewInfo& v, VkFormat format, VkImageViewType type) {
    return {v.base_level, v.level_count, v.base_layer, v.layer_count, static_cast<u32>(type), static_cast<u32>(format)};
}

VkSampleCountFlagBits sample_count(u32 samples) {
    switch (samples) {
        case 2: return VK_SAMPLE_COUNT_2_BIT;
        case 4: return VK_SAMPLE_COUNT_4_BIT;
        case 8: return VK_SAMPLE_COUNT_8_BIT;
        default: return VK_SAMPLE_COUNT_1_BIT;
    }
}

VkImageUsageFlags usage_for(VkFormat format, const VkFormatInfo& info, bool* storage) {
    VkFormatProperties p;
    vkGetPhysicalDeviceFormatProperties(vk().physical, format, &p);
    const VkFormatFeatureFlags f = p.optimalTilingFeatures;
    VkImageUsageFlags usage = 0;
    if (f & VK_FORMAT_FEATURE_TRANSFER_SRC_BIT) usage |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    if (f & VK_FORMAT_FEATURE_TRANSFER_DST_BIT) usage |= VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    if (f & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT) usage |= VK_IMAGE_USAGE_SAMPLED_BIT;
    if ((f & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT) && !info.depth && !info.stencil) usage |= VK_IMAGE_USAGE_STORAGE_BIT;
    if (f & VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT) usage |= VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    if (f & VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT) usage |= VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
    *storage = (usage & VK_IMAGE_USAGE_STORAGE_BIT) != 0;
    return usage;
}

[[noreturn]] void texture_stop(const NvnTexture& t, const std::string& why) {
    vk_stop("texture", std::format("texture {} (target {}, format {}, {}x{}x{}, {} levels): {}", t.id, t.target, t.format, t.width, t.height, t.depth, t.levels, why));
}

VkImageRec* create_image(NvnTexture& t, const VkFormatInfo& info) {
    VkContext& v = vk();
    if (t.target == kTargetBuffer) texture_stop(t, "a buffer texture (target 10) is not an image");
    if (t.target == 7) texture_stop(t, "a rectangle texture (target 7) is not implemented");
    auto* img = new VkImageRec();
    img->nvn_format = t.format;
    img->info = info;
    img->format = info.format;
    img->width = std::max(t.width, 1u);
    img->height = (t.target == 0 || t.target == 3) ? 1 : std::max(t.height, 1u);
    img->depth = t.target == 2 ? std::max(t.depth, 1u) : 1;
    img->type = (t.target == 0 || t.target == 3) ? VK_IMAGE_TYPE_1D : t.target == 2 ? VK_IMAGE_TYPE_3D : VK_IMAGE_TYPE_2D;
    img->layers = vk_target_layers(t.target, t.depth);
    img->cube = t.target == 8 || t.target == 9;
    img->samples = sample_count(t.samples);
    const u32 max_dim = std::max({img->width, img->height, img->depth});
    img->levels = std::clamp(t.levels, 1u, static_cast<u32>(std::bit_width(max_dim)));
    img->astc_pending = info.astc;
    bool storage = false;
    VkImageUsageFlags usage = usage_for(img->format, info, &storage);
    if (!(usage & VK_IMAGE_USAGE_TRANSFER_DST_BIT)) texture_stop(t, std::format("the Vulkan format {} cannot be a transfer destination", static_cast<int>(img->format)));
    VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ci.flags = VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT | (img->cube ? VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT : 0);
    ci.imageType = img->type;
    ci.format = img->format;
    ci.extent = {img->width, img->height, img->depth};
    ci.mipLevels = img->levels;
    ci.arrayLayers = img->layers;
    ci.samples = img->samples;
    ci.tiling = VK_IMAGE_TILING_OPTIMAL;
    ci.usage = usage;
    ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    VkImageFormatProperties limits;
    if (vkGetPhysicalDeviceImageFormatProperties(v.physical, ci.format, ci.imageType, ci.tiling, ci.usage, ci.flags, &limits) != VK_SUCCESS) {
        ci.usage &= ~VK_IMAGE_USAGE_STORAGE_BIT;
        if (vkGetPhysicalDeviceImageFormatProperties(v.physical, ci.format, ci.imageType, ci.tiling, ci.usage, ci.flags, &limits) != VK_SUCCESS) {
            delete img;
            texture_stop(t, "the device cannot create an image of this shape and format");
        }
    }
    if (ci.mipLevels > limits.maxMipLevels || ci.arrayLayers > limits.maxArrayLayers || !(limits.sampleCounts & ci.samples)) {
        delete img;
        texture_stop(t, "the shape exceeds the device's limits for this format");
    }
    VmaAllocationCreateInfo allocation{};
    allocation.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
    const u64 rough = u64{img->width} * img->height * img->depth * img->layers * info.bytes / std::max(info.block_width * info.block_height, 1u);
    if ((t.flags & kFlagCompressible) || rough >= (4u << 20)) allocation.flags = VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT;
    vk_check(vmaCreateImage(v.vma, &ci, &allocation, &img->image, &img->allocation, nullptr), "vmaCreateImage");
    img->users.push_back(&t);
    vk_count(kVcImagesCreated);
    if (img->astc_pending) vk_count(kVcAstcPending);
    std::string layout_why;
    if (!info.astc && t.target != kTargetBuffer && !(t.flags & kFlagLinear)) {
        if (vk_texture_layout(t.target, t.format, t.width, t.height, t.depth, img->levels, img->layout, layout_why)) {
            // The rule's size against the driver's: it can only be larger when the driver rounds up (compressible textures); never smaller.
            if (img->layout.source_bytes > t.size) texture_stop(t, std::format("the block-linear rule needs {} bytes, the driver sized the storage at {}", img->layout.source_bytes, t.size));
            if (img->layout.source_bytes != t.size && !(t.flags & kFlagCompressible)) note(std::format("texture {} (target {}, format {}, {}x{}x{}, {} levels): the layout rule gives {} bytes, the driver {}", t.id, t.target, t.format, t.width, t.height, t.depth, t.levels, img->layout.source_bytes, t.size));
        } else {
            note(std::format("texture {}: no layout ({})", t.id, layout_why));
        }
    }
    return img;
}

VkImageRec* ensure(NvnTexture& t) {
    VkTexData& d = *t.vk;
    if (d.image) return d.image;
    VkFormatInfo info;
    std::string why;
    if (!vk_format_info(t.format, info, why)) texture_stop(t, why);
    std::lock_guard lock(g_registry_lock);
    const ImageKey key = key_of(t);
    if (const auto it = g_registry.find(key); it != g_registry.end()) {
        VkImageRec* shared = it->second;
        if (shared->nvn_format == t.format || (shared->info.bytes == info.bytes && shared->info.block_width == info.block_width && shared->info.block_height == info.block_height &&
                                                   shared->info.depth == info.depth && shared->info.stencil == info.stencil && !info.astc && !shared->info.astc)) {
            shared->users.push_back(&t);
            d.image = shared;
            vk_count(kVcImagesShared);
            return shared;
        }
        vk_count(kVcAliasUnserved);
        note(std::format("texture {} (format {}) is at the address of texture {} (format {}): another class of format, so it gets an image of its own", t.id, t.format, shared->users.empty() ? 0 : shared->users[0]->id, shared->nvn_format));
        d.image = create_image(t, info);
        return d.image;
    }
    d.image = create_image(t, info);
    g_registry[key] = d.image;
    return d.image;
}

void destroy_image(VkImageRec* img) {
    VkContext& v = vk();
    for (auto& [k, view] : img->views) vkDestroyImageView(v.device, view, nullptr);
    vmaDestroyImage(v.vma, img->image, img->allocation);
    delete img;
}

// A global memory barrier between commands (see vk_queue.h).
void barrier_all(VkCommandBuffer cb) {
    VkMemoryBarrier2 b{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    b.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    b.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
    b.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    b.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
    VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dep.memoryBarrierCount = 1;
    dep.pMemoryBarriers = &b;
    vkCmdPipelineBarrier2(cb, &dep);
    vk_count(kVcBarriers);
}

VkImageSubresourceRange whole(const VkImageRec& img) { return {img.info.aspect, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS}; }

void init_layout(VkCommandBuffer cb, VkImageRec& img) {
    VkImageMemoryBarrier2 b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
    b.srcStageMask = VK_PIPELINE_STAGE_2_NONE;
    b.srcAccessMask = 0;
    b.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    b.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
    b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = img.image;
    b.subresourceRange = whole(img);
    VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dep.imageMemoryBarrierCount = 1;
    dep.pImageMemoryBarriers = &b;
    vkCmdPipelineBarrier2(cb, &dep);
}

void clear_zero(VkCommandBuffer cb, VkImageRec& img) {
    const VkImageSubresourceRange range = whole(img);
    if (img.info.depth || img.info.stencil) {
        VkClearDepthStencilValue zero{0.0f, 0};
        vkCmdClearDepthStencilImage(cb, img.image, VK_IMAGE_LAYOUT_GENERAL, &zero, 1, &range);
    } else {
        VkClearColorValue zero{};
        vkCmdClearColorImage(cb, img.image, VK_IMAGE_LAYOUT_GENERAL, &zero, 1, &range);
    }
    barrier_all(cb);
}

void record_upload(VkQueueData& q, VkCommandBuffer cb, u64 value, VkImageRec& img, NvnTexture& t, VkPoolData& pool) {
    VkContext& v = vk();
    const u32 bytes = img.info.bytes, block_width = img.info.block_width, block_height = img.info.block_height;
    if (t.flags & kFlagLinear) {
        // pitch-linear: straight from the pool's buffer, rows `stride` bytes apart
        const u64 stride = t.stride ? t.stride : u64{(t.width + block_width - 1) / block_width} * bytes;
        if (img.levels != 1 || img.layers != 1 || img.type == VK_IMAGE_TYPE_3D) texture_stop(t, "a linear texture with levels, layers or slices");
        if (t.offset % 4 != 0 || t.offset % bytes != 0 || stride % bytes != 0) texture_stop(t, "a linear texture whose offset or stride is not a multiple of its texel size");
        VkBufferImageCopy2 region{VK_STRUCTURE_TYPE_BUFFER_IMAGE_COPY_2};
        region.bufferOffset = t.offset;
        region.bufferRowLength = static_cast<u32>(stride / bytes * block_width);
        region.imageSubresource = {img.info.aspect, 0, 0, 1};
        region.imageExtent = {img.width, img.height, 1};
        VkCopyBufferToImageInfo2 copy{VK_STRUCTURE_TYPE_COPY_BUFFER_TO_IMAGE_INFO_2};
        copy.srcBuffer = pool.buffer;
        copy.dstImage = img.image;
        copy.dstImageLayout = VK_IMAGE_LAYOUT_GENERAL;
        copy.regionCount = 1;
        copy.pRegions = &region;
        barrier_all(cb);
        vkCmdCopyBufferToImage2(cb, &copy);
        barrier_all(cb);
        vk_count(kVcUploadBytes, stride * img.height / block_height);
        return;
    }
    if (img.layout.levels.empty()) texture_stop(t, "no block-linear layout for the texture");
    if (bytes == 3 || bytes == 6 || bytes == 12) texture_stop(t, "a three-channel format with a texel that is not a power of two bytes is not uploaded (no texture of the game has one)");
    VkOwnedBuffer staging = vk_create_buffer(img.layout.staging_bytes, VkBufferKind::DeviceScratch);
    const VkBuffer staging_buffer = staging.buffer;
    // The staging buffer goes with the command buffer's completion.
    vk_queue_after(q, value, [staging]() mutable { vk_destroy_buffer(staging); });
    barrier_all(cb);
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_pipeline);
    std::vector<VkBufferImageCopy2> regions;
    for (u32 level = 0; level < img.layout.levels.size(); ++level) {
        const VkLevelGeometry& g = img.layout.levels[level];
        DeswizzlePush push{};
        push.source = pool.address + t.offset + g.source_offset;
        push.destination = staging.address + g.staging_offset;
        push.pitch_words = g.pitch_words;
        push.row_words = g.row_words;
        push.height = g.height_blocks;
        push.depth = g.depth;
        push.gob_columns = static_cast<u32>(g.gob_columns);
        push.blocks_down = static_cast<u32>(g.blocks_down);
        push.gobs_tall = g.gobs_tall;
        push.gobs_deep = g.gobs_deep;
        push.source_layer_words = static_cast<u32>(img.layout.layer_stride / 4);
        push.destination_layer_words = g.pitch_words * g.height_blocks * g.depth;
        vkCmdPushConstants(cb, g_pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof push, &push);
        const u32 per_layer = push.destination_layer_words;
        vkCmdDispatch(cb, (per_layer + 63) / 64, img.layout.layers, 1);
        VkBufferImageCopy2 region{VK_STRUCTURE_TYPE_BUFFER_IMAGE_COPY_2};
        region.bufferOffset = g.staging_offset;
        region.bufferRowLength = g.pitch_words * 4 / bytes * block_width;
        region.bufferImageHeight = g.height_blocks * block_height;
        region.imageSubresource = {img.info.aspect, level, 0, img.layers};
        region.imageExtent = {g.width, g.height, g.depth};
        regions.push_back(region);
    }
    barrier_all(cb);  // the shader's writes before the copy reads them
    VkCopyBufferToImageInfo2 copy{VK_STRUCTURE_TYPE_COPY_BUFFER_TO_IMAGE_INFO_2};
    copy.srcBuffer = staging_buffer;
    copy.dstImage = img.image;
    copy.dstImageLayout = VK_IMAGE_LAYOUT_GENERAL;
    copy.regionCount = static_cast<u32>(regions.size());
    copy.pRegions = regions.data();
    vkCmdCopyBufferToImage2(cb, &copy);
    barrier_all(cb);
    vk_count(kVcUploadBytes, img.layout.staging_bytes);
    (void)v;
}

bool needs_upload(VkImageRec& img, const NvnTexture& t, VkTexUse use, bool overwrites_all, VkPoolData& pool, u64* version) {
    if (img.astc_pending || img.info.depth || img.info.stencil) return false;
    if (use == VkTexUse::RenderTarget || (t.flags & kFlagCompressible)) return false;  // a render target's contents come from rendering
    if (overwrites_all) return false;
    *version = pool.host_visible ? vk_pool_sync_writes(pool) : vk_write_version();
    if (!img.uploaded) {
        if (img.rendered && !pool.host_visible) return false;  // rendered into before it was ever read: memory is stale
        return true;
    }
    if (pool.host_visible && vk_pool_written_since(pool, t.offset, t.size, img.uploaded_version)) return true;
    if (pool.gpu_writes.load(std::memory_order_relaxed) != img.seen_gpu_writes) return true;
    vk_count(kVcUploadsSkippedClean);
    return false;
}

}  // namespace

void vk_texture_init() {
    VkContext& v = vk();
    VkShaderModuleCreateInfo module_info{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    module_info.codeSize = sizeof kDeswizzleSpirv;
    module_info.pCode = kDeswizzleSpirv;
    VkShaderModule module;
    vk_check(vkCreateShaderModule(v.device, &module_info, nullptr, &module), "vkCreateShaderModule (deswizzle)");
    VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(DeswizzlePush)};
    VkPipelineLayoutCreateInfo layout_info{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    layout_info.pushConstantRangeCount = 1;
    layout_info.pPushConstantRanges = &range;
    vk_check(vkCreatePipelineLayout(v.device, &layout_info, nullptr, &g_pipeline_layout), "vkCreatePipelineLayout (deswizzle)");
    VkComputePipelineCreateInfo info{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    info.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, module, "main", nullptr};
    info.layout = g_pipeline_layout;
    vk_check(vkCreateComputePipelines(v.device, VK_NULL_HANDLE, 1, &info, nullptr, &g_pipeline), "vkCreateComputePipelines (deswizzle)");
    vkDestroyShaderModule(v.device, module, nullptr);
}

VkTexData* vk_texture_attach(NvnTexture& texture) {
    auto* d = new VkTexData();
    d->texture = &texture;
    texture.vk = d;
    return d;
}

void vk_texture_detach(NvnTexture& texture) {
    VkTexData* d = texture.vk;
    texture.vk = nullptr;
    if (!d) return;
    if (VkImageRec* img = d->image) {
        bool last = false;
        {
            std::lock_guard lock(g_registry_lock);
            img->users.erase(std::remove(img->users.begin(), img->users.end(), &texture), img->users.end());
            if (img->users.empty()) {
                last = true;
                for (auto it = g_registry.begin(); it != g_registry.end(); ++it)
                    if (it->second == img) {
                        g_registry.erase(it);
                        break;
                    }
            }
        }
        if (last) vk_defer_destroy(img->use, [img] { destroy_image(img); });
    }
    delete d;
}

VkImageRec& vk_texture_image(NvnTexture& texture) { return *ensure(texture); }

void vk_texture_prepare(Context& c, VkQueueData& q, NvnTexture& t, VkTexUse use, bool overwrites_all) {
    (void)c;
    VkImageRec& img = *ensure(t);
    VkPoolData& pool = vk_pool_data(*t.pool);
    VkCommandBuffer cb = vk_queue_cb(q);
    const u64 value = vk_queue_open_value(q);
    gpu_use_note(img.use, q, value);
    gpu_use_note(pool.use, q, value);
    bool fresh = false;
    if (!img.initialized) {
        init_layout(cb, img);
        img.initialized = true;
        fresh = true;
    }
    u64 version = 0;
    const bool upload = needs_upload(img, t, use, overwrites_all, pool, &version);
    if (upload) {
        record_upload(q, cb, value, img, t, pool);
        img.uploaded = true;
        img.uploaded_version = version;
        img.seen_gpu_writes = pool.gpu_writes.load(std::memory_order_relaxed);
        vk_count(kVcUploads);
    } else if (fresh) {
        // a defined start: nothing uploaded, nothing rendered yet (a compressed image cannot be cleared; it is uploaded before anything reads it)
        if (!overwrites_all && !img.info.compressed) clear_zero(cb, img);
    }
    if (use != VkTexUse::Source) img.rendered = true;
}

VkImageSubresourceRange vk_texture_range(NvnTexture& t, const VkViewInfo& view) {
    const VkImageRec& img = *ensure(t);
    VkImageSubresourceRange range{img.info.aspect, view.base_level, view.level_count ? view.level_count : img.levels - view.base_level, view.base_layer,
                                  view.layer_count ? view.layer_count : img.layers - view.base_layer};
    return range;
}

VkImageView vk_texture_view(NvnTexture& t, const VkViewInfo& view) {
    VkImageRec& img = *ensure(t);
    VkFormat format = img.format;
    if (view.format && view.format != t.format) {
        VkFormatInfo other;
        std::string why;
        if (!vk_format_info(view.format, other, why)) texture_stop(t, why);
        if (!other.astc) format = other.format;
    }
    const VkImageSubresourceRange range = vk_texture_range(t, view);
    VkImageViewType type;
    if (img.type == VK_IMAGE_TYPE_3D) type = VK_IMAGE_VIEW_TYPE_3D;
    else if (img.type == VK_IMAGE_TYPE_1D) type = range.layerCount > 1 ? VK_IMAGE_VIEW_TYPE_1D_ARRAY : VK_IMAGE_VIEW_TYPE_1D;
    else if (img.cube && !view.attachment && range.layerCount % 6 == 0 && range.baseArrayLayer % 6 == 0) type = range.layerCount == 6 ? VK_IMAGE_VIEW_TYPE_CUBE : VK_IMAGE_VIEW_TYPE_CUBE_ARRAY;
    else type = range.layerCount > 1 || (!view.attachment && img.layers > 1 && view.layer_count == 0) ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D;
    VkViewInfo resolved = view;
    resolved.level_count = range.levelCount;
    resolved.layer_count = range.layerCount;
    const auto key = view_key(resolved, format, type);
    std::lock_guard lock(img.view_lock);
    if (const auto it = img.views.find(key); it != img.views.end()) return it->second;
    VkImageViewCreateInfo info{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    info.image = img.image;
    info.viewType = type;
    info.format = format;
    info.subresourceRange = range;
    VkImageView created;
    vk_check(vkCreateImageView(vk().device, &info, nullptr, &created), "vkCreateImageView");
    img.views[key] = created;
    return created;
}

void vk_measurement(const std::string& text) {
    std::lock_guard lock(g_notes_lock);
    g_measurements.push_back(text);
}

void vk_texture_report(JsonWriter& json) {
    json.key("textures").begin_object();
    json.field("images_created", vk_counter(kVcImagesCreated)).field("images_shared_by_address", vk_counter(kVcImagesShared)).field("aliasing_not_served", vk_counter(kVcAliasUnserved));
    json.field("astc_pending", vk_counter(kVcAstcPending)).field("uploads", vk_counter(kVcUploads)).field("upload_bytes", vk_counter(kVcUploadBytes)).field("uploads_skipped_clean", vk_counter(kVcUploadsSkippedClean));
    json.field("write_watch_checks", vk_counter(kVcWriteWatchChecks)).field("write_watch_dirty_pages", vk_counter(kVcWriteWatchDirtyPages)).field("write_watch_ms", static_cast<double>(vk_write_watch_ns()) / 1e6);
    {
        std::lock_guard lock(g_notes_lock);
        json.key("notes").begin_array();
        for (const std::string& n : g_notes) json.value(n);
        json.end_array();
        json.key("measurements").begin_array();
        for (const std::string& m : g_measurements) json.value(m);
        json.end_array();
    }
    {
        std::lock_guard lock(g_format_lock);
        json.key("format_problems").begin_array();
        for (const auto& [id, why] : g_format_problems)
            if (!why.empty()) json.value(std::format("NVN format {}: {}", id, why));
        json.end_array();
    }
    json.end_object();
}

}  // namespace ttyd
