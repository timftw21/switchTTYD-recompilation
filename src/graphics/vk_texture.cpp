// NVN textures as Vulkan images (vk_texture.h).

#include "graphics/vk_texture.h"

#include <algorithm>
#include <bit>
#include <cstring>
#include <format>
#include <map>
#include <mutex>
#include <numeric>
#include <set>
#include <span>
#include <tuple>

#include "diagnostics/perf.h"
#include "graphics/astc.h"
#include "graphics/capture.h"
#include "graphics/nvn_enums.h"
#include "graphics/nvn_internal.h"
#include "graphics/vk_diag.h"
#include "graphics/vk_draw.h"
#include "graphics/vk_lifetime.h"
#include "graphics/vk_survey.h"
#include "system/aspect_ratio.h"

namespace ttyd {

static std::atomic<RenderScale> g_scale{};
RenderScale vk_resolution_scale() { return g_scale.load(std::memory_order_relaxed); }

namespace {

// The deswizzle compute shader (src/graphics/shaders/deswizzle.comp), compiled by glslc at build time.
const u32 kDeswizzleSpirv[] =
#include "deswizzle.comp.spv.inc"
    ;

struct DeswizzlePush {
    u64 source, destination;
    u32 pitch_words, row_words, height, depth, gob_columns, blocks_down, gobs_tall, gobs_deep, source_layer_words, destination_layer_words;
    u32 write_back, tail_mask;
};
static_assert(sizeof(DeswizzlePush) == 64);

// The ASTC decode compute shader (src/graphics/shaders/astc.comp; the CPU reference is astc_reference.cpp).
const u32 kAstcSpirv[] =
#include "astc.comp.spv.inc"
    ;

struct AstcPush {
    u64 blocks, pixels;
    u32 blocks_across, blocks_down, block_width, block_height, width, height, srgb, layer_blocks, layer_texels, pad;
};
static_assert(sizeof(AstcPush) == 56);

const u32 kDepthStencilSpirv[] =
#include "depth_stencil_copy.comp.spv.inc"
    ;
struct DepthStencilPush {
    u64 guest, depth, stencil;
    u32 width, height, count, row_length, image_height, guest24, host24, to_image;
};
static_assert(sizeof(DepthStencilPush) == 56);
VkPipelineLayout g_depth_stencil_layout = VK_NULL_HANDLE;
VkPipeline g_depth_stencil_pipeline = VK_NULL_HANDLE;
const u32 kGridSpirv[] =
#include "sample_grid.comp.spv.inc"
    ;
VkDescriptorSetLayout g_grid_set_layout = VK_NULL_HANDLE;
VkPipelineLayout g_grid_layout = VK_NULL_HANDLE;
VkPipeline g_grid_pipeline = VK_NULL_HANDLE;
struct DepthGridPass {
    VkDescriptorSetLayout descriptors = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkShaderEXT vertex = VK_NULL_HANDLE, depth[2]{}, stencil[2]{};
} g_depth_grid;
const u32 kCopyBlocksSpirv[] =
#include "copy_blocks.comp.spv.inc"
    ;
static_assert(sizeof(VkBlockSurface) == 48 && sizeof(VkBlockCopy) == 120);
VkPipelineLayout g_blocks_layout = VK_NULL_HANDLE;
VkPipeline g_blocks_pipeline = VK_NULL_HANDLE;

VkPipelineLayout g_pipeline_layout = VK_NULL_HANDLE;
VkPipeline g_pipeline = VK_NULL_HANDLE;
VkPipelineLayout g_astc_layout = VK_NULL_HANDLE;
VkPipeline g_astc_pipeline = VK_NULL_HANDLE;

constexpr u32 kTargetBuffer = 10;
constexpr u32 kFlagDisplay = 0x1, kFlagCompressible = 0x8, kFlagLinear = 0x10 | 0x40, kFlagLayoutBits = 0x2 | 0x10 | 0x20 | 0x40 | 0x200;
constexpr u32 kFirstAstcId = 121, kLastAstcId = 148;  // 14 footprints, UNORM then sRGB (the 4x4 blocks past them, ids 157 to 160, are not ASTC)

// ---- the NVN format enum -------------------------------------------------------------------------------------------------------------

// kNorm is the driver's flag at +19 of the format entry: set for the unsigned normalized formats and clear for the signed ones (the self-test found the ten
// SNORM rows clear), so the SNORM rows carry no flag.
constexpr u8 kSrgb = 1, kNorm = 2, kDepth = 4, kStencil = 8;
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
    {51, VK_FORMAT_X8_D24_UNORM_PACK32, 4, {0, 0, 0, 0, 24, 0}, kDepth}, {52, VK_FORMAT_D32_SFLOAT, 4, {0, 0, 0, 0, 32, 0}, kDepth},
    {53, VK_FORMAT_D24_UNORM_S8_UINT, 4, {0, 0, 0, 0, 24, 8}, kDepth | kStencil}, {54, VK_FORMAT_D32_SFLOAT_S8_UINT, 8, {0, 0, 0, 0, 32, 8}, kDepth | kStencil},
    COLOR(56, VK_FORMAT_R8G8B8A8_SRGB, 4, 8, 8, 8, 8, kSrgb | kNorm),
    COLOR(61, VK_FORMAT_A2B10G10R10_UNORM_PACK32, 4, 10, 10, 10, 2, kNorm), COLOR(62, VK_FORMAT_A2B10G10R10_UINT_PACK32, 4, 10, 10, 10, 2, 0),
    COLOR(63, VK_FORMAT_B10G11R11_UFLOAT_PACK32, 4, 11, 11, 10, 0, 0),
    BLOCK(65, VK_FORMAT_BC1_RGB_UNORM_BLOCK, 8, kNorm), BLOCK(66, VK_FORMAT_BC1_RGBA_UNORM_BLOCK, 8, kNorm), BLOCK(67, VK_FORMAT_BC2_UNORM_BLOCK, 16, kNorm),
    BLOCK(68, VK_FORMAT_BC3_UNORM_BLOCK, 16, kNorm), BLOCK(69, VK_FORMAT_BC1_RGB_SRGB_BLOCK, 8, kSrgb | kNorm), BLOCK(70, VK_FORMAT_BC1_RGBA_SRGB_BLOCK, 8, kSrgb | kNorm),
    BLOCK(71, VK_FORMAT_BC2_SRGB_BLOCK, 16, kSrgb | kNorm), BLOCK(72, VK_FORMAT_BC3_SRGB_BLOCK, 16, kSrgb | kNorm), BLOCK(73, VK_FORMAT_BC4_UNORM_BLOCK, 8, kNorm),
    BLOCK(74, VK_FORMAT_BC4_SNORM_BLOCK, 8, 0), BLOCK(75, VK_FORMAT_BC5_UNORM_BLOCK, 16, kNorm), BLOCK(76, VK_FORMAT_BC5_SNORM_BLOCK, 16, 0),
    BLOCK(77, VK_FORMAT_BC7_UNORM_BLOCK, 16, kNorm), BLOCK(78, VK_FORMAT_BC7_SRGB_BLOCK, 16, kSrgb | kNorm), BLOCK(79, VK_FORMAT_BC6H_SFLOAT_BLOCK, 16, 0),
    BLOCK(80, VK_FORMAT_BC6H_UFLOAT_BLOCK, 16, 0),
};

constexpr u32 kFormatIds = 128;  // the ids the table indexes: its rows end at 80
static_assert([] {
    for (const FormatRow& r : kFormats)
        if (r.id >= kFormatIds) return false;
    return true;
}());

// The row of an NVN format id. The table is indexed by id once: the scan of its rows ran several times for every texture of every draw.
const FormatRow* find_row(u32 id) {
    static const std::array<const FormatRow*, kFormatIds> index = [] {
        std::array<const FormatRow*, kFormatIds> t{};
        for (const FormatRow& r : kFormats) t[r.id] = &r;
        return t;
    }();
    return id < kFormatIds ? index[id] : nullptr;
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
    for (int i = 0; i < 6; ++i)
        if (entry[10 + i] != row.bits[i]) return std::format("channel {} has {} bits in the driver's table, {} here", "RGBADS"[i], entry[10 + i], row.bits[i]);
    if (!(row.flags & (kDepth | kStencil)) && ((entry[18] != 0) != ((row.flags & kSrgb) != 0))) return "the driver's table and this one disagree about sRGB";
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
        if (nvn_format >= kFirstAstcId && nvn_format <= kLastAstcId) {  // ASTC: a block of 4x4 to 12x12 texels, 16 bytes
            if (entry[16] != 16 || !astc_footprint_valid(entry[8], entry[9])) {
                why = std::format("NVN format {} is a {}x{} block of {} bytes: not an ASTC footprint", nvn_format, entry[8], entry[9], entry[16]);
                return false;
            }
            out.astc = out.compressed = true;
            out.srgb = entry[18] != 0;
            // The image holds the decoded texels (8 bits per channel; the compute shader decodes at upload), so it is an ordinary RGBA8 image whose block size is the
            // footprint: the storage in memory is still blocks.
            out.format = out.srgb ? VK_FORMAT_R8G8B8A8_SRGB : VK_FORMAT_R8G8B8A8_UNORM;
            return true;
        }
        why = std::format("NVN format {} has no Vulkan mapping in the table (the driver's entry: {}x{} texels, {} bytes, bits R{} G{} B{} A{} D{} S{}, sRGB {}, normalized {})", nvn_format, entry[8], entry[9], entry[16], entry[10], entry[11], entry[12],
                          entry[13], entry[14], entry[15], entry[18], entry[19]);
        return false;
    }
    // A row is checked against the driver's entry the first time its id is asked for, and the verdict never changes: once it is "agrees" it is read without the lock (this ran under
    // a mutex for every texture of every draw, several times). A row that disagrees keeps taking the locked path, which reports why.
    static std::atomic<u8> agreed[kFormatIds];
    if (!agreed[nvn_format].load(std::memory_order_acquire)) {  // nvn_format < kFormatIds: find_row found a row
        std::lock_guard lock(g_format_lock);
        auto it = g_format_problems.find(nvn_format);
        if (it == g_format_problems.end()) it = g_format_problems.emplace(nvn_format, verify_row(*row)).first;
        if (!it->second.empty()) {
            why = std::format("NVN format {}: {}", nvn_format, it->second);
            return false;
        }
        agreed[nvn_format].store(1, std::memory_order_release);
    }
    out.format = row->vk;
    // run --debug-float-targets (a diagnostic): the 10-bit colour target is a half-float one, so that a shader's values past 1 can be read (vk_dump.h); never in an accuracy run
    if (nvn_options().debug_float_targets && nvn_format == 61) out.format = VK_FORMAT_R16G16B16A16_SFLOAT;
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

// The vertex attribute formats come from the driver's own table too: the word at +20 of a format's 48-byte entry is the hardware's vertex attribute format (BindVertexAttribState,
// sdk 0x47a1d0, ORs it into the attribute's method word: the size code in bits 21 to 26 and the type in bits 27 to 29, as the public Maxwell documentation names them).
bool vk_vertex_format(u32 nvn_format, VkFormat& out, u32& widths, std::string& why) {
    const u8* entry = nvn_format_entry(nvn_format);
    if (!entry || entry[16] == 0) {
        why = std::format("NVN format {} has no entry in the driver's format table", nvn_format);
        return false;
    }
    u32 word;
    std::memcpy(&word, entry + 20, 4);
    const u32 size = (word >> 21) & 0x3F, type = (word >> 27) & 7;
    struct Row {
        u32 size, component_bits;
        VkFormat formats[7];  // by type 1 SNORM, 2 UNORM, 3 SINT, 4 UINT, 5 USCALED, 6 SSCALED, 7 FLOAT (undefined: none)
    };
    constexpr VkFormat U = VK_FORMAT_UNDEFINED;
    static const Row rows[] = {
        {0x01, 32, {U, U, VK_FORMAT_R32G32B32A32_SINT, VK_FORMAT_R32G32B32A32_UINT, U, U, VK_FORMAT_R32G32B32A32_SFLOAT}},
        {0x02, 32, {U, U, VK_FORMAT_R32G32B32_SINT, VK_FORMAT_R32G32B32_UINT, U, U, VK_FORMAT_R32G32B32_SFLOAT}},
        {0x03, 16, {VK_FORMAT_R16G16B16A16_SNORM, VK_FORMAT_R16G16B16A16_UNORM, VK_FORMAT_R16G16B16A16_SINT, VK_FORMAT_R16G16B16A16_UINT, VK_FORMAT_R16G16B16A16_USCALED, VK_FORMAT_R16G16B16A16_SSCALED, VK_FORMAT_R16G16B16A16_SFLOAT}},
        {0x04, 32, {U, U, VK_FORMAT_R32G32_SINT, VK_FORMAT_R32G32_UINT, U, U, VK_FORMAT_R32G32_SFLOAT}},
        {0x05, 16, {VK_FORMAT_R16G16B16_SNORM, VK_FORMAT_R16G16B16_UNORM, VK_FORMAT_R16G16B16_SINT, VK_FORMAT_R16G16B16_UINT, VK_FORMAT_R16G16B16_USCALED, VK_FORMAT_R16G16B16_SSCALED, VK_FORMAT_R16G16B16_SFLOAT}},
        {0x0a, 8, {VK_FORMAT_R8G8B8A8_SNORM, VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R8G8B8A8_SINT, VK_FORMAT_R8G8B8A8_UINT, VK_FORMAT_R8G8B8A8_USCALED, VK_FORMAT_R8G8B8A8_SSCALED, U}},
        {0x0f, 16, {VK_FORMAT_R16G16_SNORM, VK_FORMAT_R16G16_UNORM, VK_FORMAT_R16G16_SINT, VK_FORMAT_R16G16_UINT, VK_FORMAT_R16G16_USCALED, VK_FORMAT_R16G16_SSCALED, VK_FORMAT_R16G16_SFLOAT}},
        {0x12, 32, {U, U, VK_FORMAT_R32_SINT, VK_FORMAT_R32_UINT, U, U, VK_FORMAT_R32_SFLOAT}},
        {0x13, 8, {VK_FORMAT_R8G8B8_SNORM, VK_FORMAT_R8G8B8_UNORM, VK_FORMAT_R8G8B8_SINT, VK_FORMAT_R8G8B8_UINT, VK_FORMAT_R8G8B8_USCALED, VK_FORMAT_R8G8B8_SSCALED, U}},
        {0x18, 8, {VK_FORMAT_R8G8_SNORM, VK_FORMAT_R8G8_UNORM, VK_FORMAT_R8G8_SINT, VK_FORMAT_R8G8_UINT, VK_FORMAT_R8G8_USCALED, VK_FORMAT_R8G8_SSCALED, U}},
        {0x1b, 16, {VK_FORMAT_R16_SNORM, VK_FORMAT_R16_UNORM, VK_FORMAT_R16_SINT, VK_FORMAT_R16_UINT, VK_FORMAT_R16_USCALED, VK_FORMAT_R16_SSCALED, VK_FORMAT_R16_SFLOAT}},
        {0x1d, 8, {VK_FORMAT_R8_SNORM, VK_FORMAT_R8_UNORM, VK_FORMAT_R8_SINT, VK_FORMAT_R8_UINT, VK_FORMAT_R8_USCALED, VK_FORMAT_R8_SSCALED, U}},
        {0x30, 10, {VK_FORMAT_A2B10G10R10_SNORM_PACK32, VK_FORMAT_A2B10G10R10_UNORM_PACK32, VK_FORMAT_A2B10G10R10_SINT_PACK32, VK_FORMAT_A2B10G10R10_UINT_PACK32, VK_FORMAT_A2B10G10R10_USCALED_PACK32,
                VK_FORMAT_A2B10G10R10_SSCALED_PACK32, U}},
        {0x31, 0, {U, U, U, U, U, U, VK_FORMAT_B10G11R11_UFLOAT_PACK32}},
    };
    for (const Row& r : rows) {
        if (r.size != size) continue;
        if (type < 1 || type > 7 || r.formats[type - 1] == VK_FORMAT_UNDEFINED) break;
        widths = 0;
        out = r.formats[type - 1];
        if (type == 3 || type == 4) {
            out = r.formats[3];  // fetch unsigned raw bits; the shader sign-extends SINT components
            if (type == 4) widths = 0x20202020;
            else if (size == 0x30) widths = 0x020a0a0a;
            else widths = 0x01010101 * r.component_bits;
        }
        return true;
    }
    why = std::format("NVN format {}: the driver's hardware attribute format 0x{:08x} (size code 0x{:x}, type {}) has no Vulkan vertex format here", nvn_format, word, size, type);
    return false;
}

bool vk_format_is_integer(VkFormat f) {
    switch (f) {
        case VK_FORMAT_R8_UINT: case VK_FORMAT_R8_SINT: case VK_FORMAT_R16_UINT: case VK_FORMAT_R16_SINT: case VK_FORMAT_R32_UINT: case VK_FORMAT_R32_SINT:
        case VK_FORMAT_R8G8_UINT: case VK_FORMAT_R8G8_SINT: case VK_FORMAT_R16G16_UINT: case VK_FORMAT_R16G16_SINT: case VK_FORMAT_R32G32_UINT: case VK_FORMAT_R32G32_SINT:
        case VK_FORMAT_R8G8B8_UINT: case VK_FORMAT_R8G8B8_SINT: case VK_FORMAT_R16G16B16_UINT: case VK_FORMAT_R16G16B16_SINT: case VK_FORMAT_R32G32B32_UINT: case VK_FORMAT_R32G32B32_SINT:
        case VK_FORMAT_R8G8B8A8_UINT: case VK_FORMAT_R8G8B8A8_SINT: case VK_FORMAT_R16G16B16A16_UINT: case VK_FORMAT_R16G16B16A16_SINT: case VK_FORMAT_R32G32B32A32_UINT:
        case VK_FORMAT_R32G32B32A32_SINT: case VK_FORMAT_A2B10G10R10_UINT_PACK32: case VK_FORMAT_S8_UINT:
            return true;
        default: return false;
    }
}

bool vk_format_is_signed_integer(VkFormat f) {
    switch (f) {
        case VK_FORMAT_R8_SINT: case VK_FORMAT_R16_SINT: case VK_FORMAT_R32_SINT: case VK_FORMAT_R8G8_SINT: case VK_FORMAT_R16G16_SINT: case VK_FORMAT_R32G32_SINT:
        case VK_FORMAT_R8G8B8_SINT: case VK_FORMAT_R16G16B16_SINT: case VK_FORMAT_R32G32B32_SINT: case VK_FORMAT_R8G8B8A8_SINT: case VK_FORMAT_R16G16B16A16_SINT:
        case VK_FORMAT_R32G32B32A32_SINT:
            return true;
        default: return false;
    }
}

const char* vk_integer_format_name(VkFormat f) {
    switch (f) {
#define NAME(x) \
    case VK_FORMAT_##x: return #x;
        NAME(R8_UINT) NAME(R8_SINT) NAME(R16_UINT) NAME(R16_SINT) NAME(R32_UINT) NAME(R32_SINT) NAME(R8G8_UINT) NAME(R8G8_SINT) NAME(R16G16_UINT) NAME(R16G16_SINT) NAME(R32G32_UINT)
        NAME(R32G32_SINT) NAME(R8G8B8_UINT) NAME(R8G8B8_SINT) NAME(R16G16B16_UINT) NAME(R16G16B16_SINT) NAME(R32G32B32_UINT) NAME(R32G32B32_SINT) NAME(R8G8B8A8_UINT) NAME(R8G8B8A8_SINT)
        NAME(R16G16B16A16_UINT) NAME(R16G16B16A16_SINT) NAME(R32G32B32A32_UINT) NAME(R32G32B32A32_SINT) NAME(A2B10G10R10_UINT_PACK32) NAME(S8_UINT)
#undef NAME
        default: return "(not an integer format)";
    }
}

// Every row of the table against the driver's, for the self-test: the ids that disagree with a reason each.
std::vector<std::pair<u32, std::string>> vk_format_table_problems() {
    std::vector<std::pair<u32, std::string>> out;
    for (const FormatRow& r : kFormats)
        if (std::string why = verify_row(r); !why.empty()) out.emplace_back(r.id, why);
    return out;
}

u32 vk_target_layers(u32 target, u32 height, u32 depth) {
    switch (target) {
        case 3: return std::max(height, 1u);         // a 1D array: the builder's height is the layer count
        case 4: case 6: return std::max(depth, 1u);  // the other arrays: the builder's depth is
        case 8: return 6;                            // a cube map
        case 9: return std::max(depth, 6u);          // a cube map array
        default: return 1;
    }
}

bool vk_texture_layout(u32 target, u32 format, u32 width, u32 height, u32 depth, u32 levels, VkTextureLayout& out, std::string& why, u32 shape) {
    out = VkTextureLayout{};
    u32 block_width = 1, block_height = 1, bytes = 0;
    nvn_format_block(format, &block_width, &block_height, &bytes);
    if (bytes == 0) {
        why = std::format("NVN format {} has no size in the driver's table", format);
        return false;
    }
    out.layers = vk_target_layers(target, height, depth);
    if (target == 3) height = 1;  // the layers of a 1D array are one row each
    u64 source = 0, staging = 0;
    for (u32 level = 0; level < levels; ++level) {
        VkLevelGeometry g;
        g.width = std::max(width >> level, 1u);
        g.height = std::max(height >> level, 1u);
        g.depth = target == 2 ? std::max(depth >> level, 1u) : 1;
        NvnBlockLinearLevel b;
        if (!nvn_block_linear_level(target, format, width, height, depth, level, &b, shape)) {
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
        // The shader addresses words, Vulkan addresses whole texels. Both the pitch and the level start must satisfy both.
        const u32 words_per_group = std::lcm(bytes, 4u) / 4;
        g.pitch_words = (g.row_words + words_per_group - 1) / words_per_group * words_per_group;
        const u64 alignment = std::lcm(bytes, 16u);
        staging = (staging + alignment - 1) / alignment * alignment;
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

using ImageKey = std::tuple<const NvnPool*, u64, u32, u32, u32, u32, u32, u32, u32, u32>;  // pool, offset, target, width, height, depth, levels, samples, layout flags, row stride or block shape
std::mutex g_registry_lock;
std::multimap<ImageKey, VkImageRec*> g_registry;
std::set<VkImageRec*> g_screen_targets;  // includes independent format aliases, once per image

ImageKey key_of(const NvnTexture& t) { return {t.pool.get(), t.offset, t.target, t.width, t.height, t.depth, t.levels, t.samples, t.flags & kFlagLayoutBits, (t.flags & kFlagLinear) ? t.stride : t.block_shape}; }

std::array<u32, 10> view_key(const VkViewInfo& v, VkFormat format, VkImageViewType type, VkImageAspectFlags aspect) {
    return {v.base_level, v.level_count, v.base_layer, v.layer_count, static_cast<u32>(type), static_cast<u32>(format), static_cast<u32>(aspect),
            v.sampled ? (v.swizzle[0] | (v.swizzle[1] << 4) | (v.swizzle[2] << 8) | (v.swizzle[3] << 12) | 0x10000u) : 0u, 0, 0};
}

VkSampleCountFlagBits sample_count(u32 samples) {
    switch (samples) {
        case 2: return VK_SAMPLE_COUNT_2_BIT;
        case 4: return VK_SAMPLE_COUNT_4_BIT;
        case 8: return VK_SAMPLE_COUNT_8_BIT;
        case 16: return VK_SAMPLE_COUNT_16_BIT;
        default: return VK_SAMPLE_COUNT_1_BIT;
    }
}

VkImageUsageFlags usage_for(VkFormat format, const VkFormatInfo& info) {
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
    return usage;
}

// The UNORM form of an sRGB format the GPU can render into and compute (VK_FORMAT_UNDEFINED: none).
VkFormat unorm_form(VkFormat format) { return format == VK_FORMAT_R8G8B8A8_SRGB ? VK_FORMAT_R8G8B8A8_UNORM : VK_FORMAT_UNDEFINED; }

[[noreturn]] void texture_stop(const NvnTexture& t, const std::string& why) {
    vk_stop("texture", std::format("texture {} (target {}, format {}, {}x{}x{}, {} levels): {}", t.id, t.target, t.format, t.width, t.height, t.depth, t.levels, why));
}

void allocate_image(VkImageRec* img, const NvnTexture& t, RenderScale scale);

VkImageRec* create_image(NvnTexture& t, const VkFormatInfo& info) {
    if (t.target == kTargetBuffer) texture_stop(t, "a buffer texture (target 10) is not an image");
    if (t.samples > 1 && (t.samples > 16 || !std::has_single_bit(t.samples))) texture_stop(t, "invalid sample count");
    auto* img = new VkImageRec();
    img->nvn_format = t.format;
    img->info = info;
    img->format = info.format;
    // The internal-resolution enhancement: a scaled image is `scale` times the NVN size, but has the game's number of levels (the level count is the 1x one: it is
    // clamped by the NVN size below) and the game's own layout in memory (img->layout, measured in NVN texels).
    img->nvn_width = std::max(t.width, 1u);
    img->nvn_height = (t.target == 0 || t.target == 3) ? 1 : std::max(t.height, 1u);
    // The window's textures (DISPLAY) the game makes at the start, 1920x1080 in both modes, and never again; at 21:9 (system/aspect_ratio.h) it draws a picture of 2560x1080 into them and sets
    // that as the crop. So their images are as wide as that picture, which every size and region of theirs is measured against (the game's viewports, scissors and clears, the render area),
    // and only the crop of them is ever shown, copied or written out: the 16:9 picture is the same picture in a wider image.
    if ((t.flags & kFlagDisplay) && t.target == 1) img->nvn_width = std::max(img->nvn_width, aspect_ratio_wide_width(img->nvn_height));
    img->depth = t.target == 2 ? std::max(t.depth, 1u) : 1;
    img->type = (t.target == 0 || t.target == 3) ? VK_IMAGE_TYPE_1D : t.target == 2 ? VK_IMAGE_TYPE_3D : VK_IMAGE_TYPE_2D;
    img->layers = vk_target_layers(t.target, t.height, t.depth);
    img->cube = t.target == 8 || t.target == 9;
    img->samples = sample_count(t.samples);
    const auto grid = nvn_sample_grid(t.samples);
    img->samples_x = grid.x;
    img->samples_y = grid.y;
    const u32 max_dim = std::max({img->nvn_width, img->nvn_height, img->depth});
    img->levels = std::clamp(t.levels, 1u, static_cast<u32>(std::bit_width(max_dim)));
    const bool screen = vk_screen_target(t, info);
    allocate_image(img, t, screen ? vk_resolution_scale() : RenderScale{});
    if (screen) g_screen_targets.insert(img);
    img->users.push_back(&t);
    vk_lifetime_image_created(img, t);  // run --lifetime-check
    if (info.astc) vk_count(kVcAstcImages);
    std::string layout_why;
    if (t.flags & kFlagLinear) {
        if (img->levels != 1 || img->layers != 1 || img->type == VK_IMAGE_TYPE_3D || t.samples > 1) texture_stop(t, "invalid pitch-linear texture shape");
        VkLevelGeometry g;
        g.width = t.width;
        g.height = img->nvn_height;
        g.width_blocks = (g.width + info.block_width - 1) / info.block_width;
        g.height_blocks = (g.height + info.block_height - 1) / info.block_height;
        const u32 row = g.width_blocks * info.bytes;
        const u32 stride = t.stride ? t.stride : row;
        if (stride < row || u64{stride} * (g.height_blocks - 1) + row > t.size) texture_stop(t, "linear rows exceed the texture's storage");
        g.row_words = g.pitch_words = (row + 3) / 4;
        g.staging_bytes = img->layout.staging_bytes = 4ull * g.pitch_words * g.height_blocks;
        g.source_bytes = img->layout.source_bytes = t.size;
        img->layout.levels.push_back(g);
    }
    if (t.target != kTargetBuffer && !(t.flags & kFlagLinear)) {
        if (vk_texture_layout(t.target, t.format, t.width * img->samples_x, t.height * img->samples_y, t.depth, img->levels, img->layout, layout_why, t.block_shape)) {
            // The rule's size against the driver's: it can only be larger when the driver rounds up (compressible textures); never smaller.
            if (img->layout.source_bytes > t.size) texture_stop(t, std::format("the block-linear rule needs {} bytes, the driver sized the storage at {}", img->layout.source_bytes, t.size));
            if (img->layout.source_bytes != t.size && !(t.flags & kFlagCompressible)) note(std::format("texture {} (target {}, format {}, {}x{}x{}, {} levels): the layout rule gives {} bytes, the driver {}", t.id, t.target, t.format, t.width, t.height, t.depth, t.levels, img->layout.source_bytes, t.size));
        } else {
            note(std::format("texture {}: no layout ({})", t.id, layout_why));
        }
    }
    return img;
}

void allocate_image(VkImageRec* img, const NvnTexture& t, RenderScale scale) {
    VkContext& v = vk();
    const VkFormatInfo& info = img->info;
    img->scale = scale;
    img->width = scale.pixels(img->nvn_width);
    img->height = scale.pixels(img->nvn_height);
    VkImageUsageFlags usage = usage_for(img->format, info);
    // A device may have no storage images of sRGB formats. A texture the GPU writes (the compressible flag: no asset has it) can still be bound as one through a UNORM view, or a UNORM
    // texture at its address, so its image gets that use, which the views of its own format then leave out (vk_texture_view).
    img->extended_usage = !info.compressed && !info.depth && !info.stencil && !(usage & VK_IMAGE_USAGE_STORAGE_BIT) &&
                          ((img->samples != VK_SAMPLE_COUNT_1_BIT && v.multisample_storage) ||
                           ((t.flags & kFlagCompressible) && unorm_form(img->format) != VK_FORMAT_UNDEFINED && (usage_for(unorm_form(img->format), info) & VK_IMAGE_USAGE_STORAGE_BIT)));
    if (img->samples != VK_SAMPLE_COUNT_1_BIT && !v.multisample_storage) usage &= ~VK_IMAGE_USAGE_STORAGE_BIT;
    if (img->extended_usage) usage |= VK_IMAGE_USAGE_STORAGE_BIT;
    if (!(usage & VK_IMAGE_USAGE_TRANSFER_DST_BIT)) texture_stop(t, std::format("the Vulkan format {} cannot be a transfer destination", static_cast<int>(img->format)));
    VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    // A square 2D array of six layers or more can be looked at as a cube (the game's texture descriptors choose the view's target, not the texture: a view of type cube over an image
    // that was not made cube-compatible is VUID-VkImageViewCreateInfo-image-01003), so every such image is made cube-compatible.
    const bool could_be_cube = img->type == VK_IMAGE_TYPE_2D && img->layers >= 6 && img->width == img->height && img->samples == VK_SAMPLE_COUNT_1_BIT;
    ci.flags = VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT | (img->cube || could_be_cube ? VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT : 0) | (img->extended_usage ? VK_IMAGE_CREATE_EXTENDED_USAGE_BIT : 0);
    if (img->type == VK_IMAGE_TYPE_3D && (usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT)) ci.flags |= VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT;
    if (info.depth && v.sample_locations.sampleLocationSampleCounts) ci.flags |= VK_IMAGE_CREATE_SAMPLE_LOCATIONS_COMPATIBLE_DEPTH_BIT_EXT;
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
        ci.flags &= ~VK_IMAGE_CREATE_EXTENDED_USAGE_BIT;
        img->extended_usage = false;
        if (vkGetPhysicalDeviceImageFormatProperties(v.physical, ci.format, ci.imageType, ci.tiling, ci.usage, ci.flags, &limits) != VK_SUCCESS) {
            texture_stop(t, "the device cannot create an image of this shape and format");
        }
    }
    if (ci.mipLevels > limits.maxMipLevels || ci.arrayLayers > limits.maxArrayLayers || !(limits.sampleCounts & ci.samples)) {
        texture_stop(t, "the shape exceeds the device's limits for this format");
    }
    if (ci.extent.width > limits.maxExtent.width || ci.extent.height > limits.maxExtent.height || ci.extent.depth > limits.maxExtent.depth) {
        texture_stop(t, std::format("the image would be {}x{}x{} (the NVN size times the internal resolution scale {}) and the device's limit for this format is {}x{}x{}", ci.extent.width, ci.extent.height, ci.extent.depth, scale.factor(), limits.maxExtent.width, limits.maxExtent.height, limits.maxExtent.depth));
    }
    VmaAllocationCreateInfo allocation{};
    allocation.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
    const u64 rough = info.astc ? u64{img->width} * img->height * img->depth * img->layers * 4 : u64{img->width} * img->height * img->depth * img->layers * info.bytes / std::max(info.block_width * info.block_height, 1u);  // (the scaled size: a scaled image is made dedicated, which the compressible flag does already)
    if ((t.flags & kFlagCompressible) || rough >= (4u << 20)) allocation.flags = VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT;
    VmaAllocationInfo allocated{};
    vk_check(vmaCreateImage(v.vma, &ci, &allocation, &img->image, &img->allocation, &allocated), "vmaCreateImage");
    img->usage = ci.usage;
    img->bytes = allocated.size;
    if (img->scale.scaled()) {  // the report's resolution_scale: how many images are scaled and the video memory they hold
        VkScaleStats& stats = vk_scale_stats();
        stats.images_created.fetch_add(1, std::memory_order_relaxed);
        stats.images_live.fetch_add(1, std::memory_order_relaxed);
        const u64 now = stats.bytes_live.fetch_add(img->bytes, std::memory_order_relaxed) + img->bytes;
        u64 peak = stats.bytes_peak.load(std::memory_order_relaxed);
        while (now > peak && !stats.bytes_peak.compare_exchange_weak(peak, now, std::memory_order_relaxed)) {}
    }
    vk_count(kVcImagesCreated);
}

// Search only this pool's records whose starting addresses can reach the requested range. The registry lock protects the records and their users.
u64 g_largest_texture = 0;
template <class F>
void overlapping_images(const NvnPool* pool, u64 offset, u64 size, F visit) {
    const u64 start = offset > g_largest_texture ? offset - g_largest_texture : 0;
    for (auto it = g_registry.lower_bound(ImageKey{pool, start, 0, 0, 0, 0, 0, 0, 0, 0});
         it != g_registry.end() && std::get<0>(it->first) == pool && std::get<1>(it->first) < offset + size; ++it) {
        NvnTexture& texture = *it->second->users.front();
        if (texture.offset + texture.size > offset) visit(*it->second, texture);
    }
}

VkImageRec* ensure(NvnTexture& t) {
    VkTexData& d = *t.vk;
    if (d.image) return d.image;
    VkFormatInfo info;
    std::string why;
    if (!vk_format_info(t.format, info, why)) texture_stop(t, why);
    std::lock_guard lock(g_registry_lock);
    const ImageKey key = key_of(t);
    const auto [first, last] = g_registry.equal_range(key);
    for (auto it = first; it != last; ++it) {
        VkImageRec* shared = it->second;
        if (shared->nvn_format == t.format || (shared->info.bytes == info.bytes && shared->info.block_width == info.block_width && shared->info.block_height == info.block_height &&
                                                   shared->info.depth == info.depth && shared->info.stencil == info.stencil && !info.astc && !shared->info.astc)) {
            shared->users.push_back(&t);
            d.image = shared;
            vk_count(kVcImagesShared);
            return shared;
        }
    }
    d.image = create_image(t, info);
    overlapping_images(t.pool.get(), t.offset, t.size, [&](VkImageRec& other, NvnTexture&) {
        other.overlapping = d.image->overlapping = true;
        vk_count(kVcOverlappingImages);
    });
    g_largest_texture = std::max(g_largest_texture, t.size);
    g_registry.emplace(key, d.image);
    return d.image;
}

void free_image(VkImage image, VmaAllocation allocation, u64 scaled_bytes) {
    if (scaled_bytes) {
        vk_scale_stats().images_live.fetch_sub(1, std::memory_order_relaxed);
        vk_scale_stats().bytes_live.fetch_sub(scaled_bytes, std::memory_order_relaxed);
    }
    vmaDestroyImage(vk().vma, image, allocation);
}

void destroy_image(VkImageRec* img) {
    for (auto& [k, view] : img->views) vkDestroyImageView(vk().device, view, nullptr);
    auto& grid = img->grid;
    if (grid.pool) vkDestroyDescriptorPool(vk().device, grid.pool, nullptr);
    if (grid.ms_view) vkDestroyImageView(vk().device, grid.ms_view, nullptr);
    if (grid.grid_view) vkDestroyImageView(vk().device, grid.grid_view, nullptr);
    for (const auto& plane : grid.planes) {
        if (plane.depth) vkDestroyImageView(vk().device, plane.depth, nullptr);
        if (plane.stencil) vkDestroyImageView(vk().device, plane.stencil, nullptr);
        for (auto view : plane.layers) vkDestroyImageView(vk().device, view, nullptr);
    }
    if (grid.image) vmaDestroyImage(vk().vma, grid.image, grid.allocation);
    auto& resolved = img->resolved;
    if (resolved.source) vkDestroyImageView(vk().device, resolved.source, nullptr);
    if (resolved.target) vkDestroyImageView(vk().device, resolved.target, nullptr);
    if (resolved.image) vmaDestroyImage(vk().vma, resolved.image, resolved.allocation);
    if (img->feedback) vmaDestroyImage(vk().vma, img->feedback, img->feedback_allocation);
    free_image(img->image, img->allocation, img->scale.scaled() ? img->bytes : 0);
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

void init_layout(VkCommandBuffer cb, VkImageRec& img, VkImage image = VK_NULL_HANDLE) {
    VkImageMemoryBarrier2 b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
    b.srcStageMask = VK_PIPELINE_STAGE_2_NONE;
    b.srcAccessMask = 0;
    b.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    b.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
    b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = image ? image : img.image;
    b.subresourceRange = whole(img);
    VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dep.imageMemoryBarrierCount = 1;
    dep.pImageMemoryBarriers = &b;
    vkCmdPipelineBarrier2(cb, &dep);
}

// Transfer between the tiled pool and an image, using the same level geometry in both directions.
// A scaled image uses a native-sized intermediate, so the game's memory layout is independent of display resolution.
void record_transfer(VkQueueData& q, VkImageRec& img, NvnTexture& t, VkPoolData& pool, bool upload) {
    VkCommandBuffer cb = vk_queue_cb(q);
    const u64 value = vk_queue_open_value(q);
    gpu_use_note(img.use, q, value);
    gpu_use_note(pool.use, q, value);
    if (!upload && img.info.astc) texture_stop(t, "writing a decoded image back to ASTC blocks requires encoding");
    barrier_all(cb);
    const u32 bytes = img.info.bytes, block_width = img.info.block_width, block_height = img.info.block_height;
    const bool linear = (t.flags & kFlagLinear) != 0;
    const u32 stride = t.stride ? t.stride : (t.width + block_width - 1) / block_width * bytes;
    if (linear && !img.info.astc && t.offset % 4 == 0 && t.offset % bytes == 0 && stride % bytes == 0) {
        // pitch-linear: straight from the pool's buffer, rows `stride` bytes apart
        VkBufferImageCopy2 region{VK_STRUCTURE_TYPE_BUFFER_IMAGE_COPY_2};
        region.bufferOffset = t.offset;
        region.bufferRowLength = static_cast<u32>(stride / bytes * block_width);
        region.imageSubresource = {img.info.aspect, 0, 0, 1};
        region.imageExtent = {t.width, img.nvn_height, 1};
        vk_texture_buffer_copy(q, img, pool.buffer, pool.address, {&region, 1}, upload);
        if (upload) vk_count(kVcUploadBytes, u64{stride} * img.layout.levels[0].height_blocks);
        return;
    }
    if (img.layout.levels.empty()) texture_stop(t, "no block-linear layout for the texture");
    VkOwnedBuffer staging = vk_create_buffer(img.layout.staging_bytes, VkBufferKind::DeviceScratch);
    const VkBuffer staging_buffer = staging.buffer;
    // The staging buffer goes with the command buffer's completion.
    vk_queue_after(q, value, [staging]() mutable { vk_destroy_buffer(staging); });
    std::vector<VkBufferImageCopy2> regions;
    regions.reserve(img.layout.levels.size());
    for (u32 level = 0; level < img.layout.levels.size(); ++level) {
        const VkLevelGeometry& g = img.layout.levels[level];
        VkBufferImageCopy2 region{VK_STRUCTURE_TYPE_BUFFER_IMAGE_COPY_2};
        region.bufferOffset = g.staging_offset;
        region.bufferRowLength = g.pitch_words * 4 / bytes * block_width;
        region.bufferImageHeight = g.height_blocks * block_height;
        region.imageSubresource = {img.info.aspect, level, 0, img.layers};
        region.imageExtent = {g.width, g.height, g.depth};
        regions.push_back(region);
    }
    if (!upload) vk_texture_buffer_copy(q, img, staging_buffer, staging.address, regions, false);
    if (!linear) vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_pipeline);
    for (u32 level = 0; level < img.layout.levels.size(); ++level) {
        const VkLevelGeometry& g = img.layout.levels[level];
        if (linear) {
            VkBlockCopy copy{{pool.address + t.offset, 0, stride}, {staging.address, 0, g.pitch_words * 4}, g.width_blocks, g.height_blocks, 1, bytes};
            if (!upload) std::swap(copy.src, copy.dst);
            vk_copy_blocks(cb, copy);
            continue;
        }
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
        const u64 layer_words = u64{g.pitch_words} * g.height_blocks * g.depth;
        if (!layer_words || layer_words > UINT32_MAX / img.layout.layers) texture_stop(t, "texture exceeds the deswizzle shader's address range");
        push.destination_layer_words = static_cast<u32>(layer_words);
        push.write_back = !upload;
        const u32 tail = (g.width_blocks * bytes) & 3u;
        push.tail_mask = tail ? (1u << (8 * tail)) - 1 : ~0u;
        vkCmdPushConstants(cb, g_pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof push, &push);
        vk_draw_foreign_push();  // the draws push theirs again (vk_draw.h)
        const u32 per_layer = push.destination_layer_words;
        // A power-of-two row below Vulkan's guaranteed 65535 keeps the last padded index within 32 bits.
        const u32 groups = 1 + (per_layer - 1) / 64;
        const u32 columns = std::min(groups, 32768u);
        vkCmdDispatch(cb, columns, img.layout.layers, (groups + columns - 1) / columns);
    }
    barrier_all(cb);
    if (!upload) return;
    VkBuffer copy_source = staging_buffer;
    if (img.info.astc) {
        // One more pass: the blocks in the staging buffer become 8-bit texels in a second buffer, which the copy then moves into the image. Each level's texels are
        // layer after layer, slice after slice, rows of `width` texels.
        u64 texel_bytes = 0;
        std::vector<u64> texel_offsets;
        for (const VkLevelGeometry& g : img.layout.levels) {
            texel_offsets.push_back(texel_bytes);
            texel_bytes += (u64{g.width} * g.height * g.depth * img.layout.layers * 4 + 15) & ~u64{15};
        }
        VkOwnedBuffer texels = vk_create_buffer(texel_bytes, VkBufferKind::DeviceScratch);
        vk_queue_after(q, value, [texels]() mutable { vk_destroy_buffer(texels); });
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_astc_pipeline);
        regions.clear();
        u64 blocks_decoded = 0;
        for (u32 level = 0; level < img.layout.levels.size(); ++level) {
            const VkLevelGeometry& g = img.layout.levels[level];
            AstcPush push{};
            push.blocks = staging.address + g.staging_offset;
            push.pixels = texels.address + texel_offsets[level];
            push.blocks_across = g.width_blocks;
            push.blocks_down = g.height_blocks;
            push.block_width = block_width;
            push.block_height = block_height;
            push.width = g.width;
            push.height = g.height;
            push.srgb = img.info.srgb ? 1 : 0;
            push.layer_blocks = g.width_blocks * g.height_blocks;
            push.layer_texels = g.width * g.height;
            vkCmdPushConstants(cb, g_astc_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof push, &push);
            vk_draw_foreign_push();  // the draws push theirs again (vk_draw.h)
            const u32 slices = img.layout.layers * g.depth;
            vkCmdDispatch(cb, push.blocks_across, slices, push.blocks_down);
            blocks_decoded += u64{push.layer_blocks} * slices;
            VkBufferImageCopy2 region{VK_STRUCTURE_TYPE_BUFFER_IMAGE_COPY_2};
            region.bufferOffset = texel_offsets[level];
            region.bufferRowLength = g.width;
            region.bufferImageHeight = g.height;
            region.imageSubresource = {img.info.aspect, level, 0, img.layers};
            region.imageExtent = {g.width, g.height, g.depth};
            regions.push_back(region);
        }
        vk_count(kVcAstcBlocks, blocks_decoded);
        barrier_all(cb);
        copy_source = texels.buffer;
    }
    vk_texture_buffer_copy(q, img, copy_source, staging.address, regions, true);
    vk_count(kVcUploadBytes, img.layout.staging_bytes);
}

void store_image(VkQueueData& q, VkImageRec& img, NvnTexture& t, VkPoolData& pool) {
    record_transfer(q, img, t, pool, false);
    vk_count(kVcImageStores);
    vk_pool_gpu_write(q, {pool.buffer, t.offset, &pool}, t.size);
    img.uploaded_version = vk_write_version();
    img.pending_store = nullptr;
}

bool needs_upload(VkImageRec& img, const NvnTexture& t, bool overwrites_all, VkPoolData& pool, u64* version, bool count = true) {
    if (img.pending_store) return false;
    *version = pool.host_visible ? vk_pool_sync_writes(pool, t.offset, t.size) : vk_write_version();
    if (overwrites_all) return false;
    if (!img.uploaded) return true;
    if (vk_pool_written_since(pool, t.offset, t.size, img.uploaded_version)) return true;
    if (count) vk_count(kVcUploadsSkippedClean);
    return false;
}

}  // namespace

bool vk_screen_target(const NvnTexture& t, const VkFormatInfo& info) {
    constexpr u32 kTarget2D = 1;
    if (!(t.flags & (kFlagCompressible | kFlagDisplay)) || t.target != kTarget2D || t.samples > 1 || (t.flags & kFlagLinear)) return false;
    if (info.compressed || info.astc || vk_format_is_integer(info.format)) return false;
    if (t.width < 64) return false;
    const s64 skew = 16 * s64{t.height} - 9 * s64{t.width};  // 16:9 within a texel
    if (skew >= -16 && skew <= 16) return true;
    const s64 wide_skew = 64 * s64{t.height} - 27 * s64{t.width};  // the targets the game makes at 21:9 (system/aspect_ratio.h), 64:27 within a texel of height
    return wide_skew >= -64 && wide_skew <= 64;
}

void vk_resize_targets(RenderScale scale) {
    std::lock_guard lock(g_registry_lock);
    // Keep the records (aliases, upload state and GPU-use stamps) intact. Some targets, including transition masks,
    // retain data between frames that no longer exists in guest memory.
    std::unordered_set<VkImageView> views;
    for (auto* img : g_screen_targets) {
        for (const auto& [key, view] : img->views) views.insert(view);
        img->views.clear();
    }
    vk_draw_discard_views(views);
    for (VkImageView view : views) vkDestroyImageView(vk().device, view, nullptr);

    struct OldImage {
        VkImage image;
        VmaAllocation allocation;
        u64 scaled_bytes;
    };
    std::vector<OldImage> old;
    auto next = g_screen_targets.begin();
    while (next != g_screen_targets.end()) {
        // Bound the extra video memory needed when switching between two large scales.
        old.clear();
        vk_immediate([&](VkCommandBuffer cb) {
            barrier_all(cb);
            u64 retiring = 0;
            while (next != g_screen_targets.end() && retiring < (128u << 20)) {
                VkImageRec* img = *next++;
                if (img->feedback) {
                    vmaDestroyImage(vk().vma, img->feedback, img->feedback_allocation);
                    img->feedback = VK_NULL_HANDLE;
                    img->feedback_allocation = nullptr;
                    img->feedback_contents = {};
                }
                const VkImage source = img->image;
                const u32 width = img->width, height = img->height;
                retiring += img->bytes;
                old.push_back({source, img->allocation, img->scale.scaled() ? img->bytes : 0});
                allocate_image(img, *img->users.front(), scale);
                if (!img->initialized) continue;
                init_layout(cb, *img);
                if (!format_supported(img->format, VK_FORMAT_FEATURE_BLIT_SRC_BIT | VK_FORMAT_FEATURE_BLIT_DST_BIT))
                    texture_stop(*img->users.front(), "the device cannot blit this format during a resolution change");
                const bool linear = !img->info.depth && !img->info.stencil && format_supported(img->format, VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT);
                for (u32 level = 0; level < img->levels; ++level) {
                    const auto extent = [level](u32 w, u32 h) -> VkOffset3D {
                        return {static_cast<s32>(std::max(w >> level, 1u)), static_cast<s32>(std::max(h >> level, 1u)), 1};
                    };
                    VkImageBlit region{};
                    region.srcSubresource = region.dstSubresource = {img->info.aspect, level, 0, img->layers};
                    region.srcOffsets[1] = extent(width, height);
                    region.dstOffsets[1] = extent(img->width, img->height);
                    vkCmdBlitImage(cb, source, VK_IMAGE_LAYOUT_GENERAL, img->image, VK_IMAGE_LAYOUT_GENERAL, 1, &region, linear ? VK_FILTER_LINEAR : VK_FILTER_NEAREST);
                }
            }
            barrier_all(cb);
        });
        for (const auto& entry : old) free_image(entry.image, entry.allocation, entry.scaled_bytes);
    }
    g_scale.store(scale);
}

VkScaleStats& vk_scale_stats() {
    static VkScaleStats stats;
    return stats;
}

namespace {

// ---- reusable single-sample transfer images (vk_texture.h) ----------------------------------------------------------------------------------------------
struct Scratch {
    VkImage image = VK_NULL_HANDLE;
    VmaAllocation allocation = nullptr;
    bool laid_out = false;
};
// Two different textures with the same dimensions and view format may be
// the source and destination of the very same blit.
using ScratchKey = std::tuple<const VkQueueData*, VkImageType, VkFormat, u32, u32, u32, u32, u32, bool>;
std::mutex g_scratch_lock;
std::map<ScratchKey, Scratch> g_scratch;

[[noreturn]] void scaled_transfer_stop(const VkImageRec& img, const std::string& why) {
    vk_stop("scaled transfer", std::format("a transfer between memory and a scaled image of Vulkan format {} ({}x{}, scale {}): {}", static_cast<int>(img.format), img.width, img.height, img.scale.factor(), why));
}

}  // namespace

static VkImage transfer_image(VkQueueData& q, const VkImageRec& img, VkFormat format, VkExtent3D size, bool destination) {
    std::lock_guard lock(g_scratch_lock);
    const ScratchKey key{&q, img.type, format, size.width, size.height, size.depth, img.levels, img.layers, destination};
    auto it = g_scratch.find(key);
    if (it == g_scratch.end()) {
        Scratch made;
        VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        ci.imageType = img.type;
        ci.format = format;
        ci.extent = size;
        ci.mipLevels = img.levels;
        ci.arrayLayers = img.layers;
        ci.samples = VK_SAMPLE_COUNT_1_BIT;
        ci.tiling = VK_IMAGE_TILING_OPTIMAL;
        ci.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        VmaAllocationCreateInfo allocation{};
        allocation.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
        VmaAllocationInfo info{};
        vk_check(vmaCreateImage(vk().vma, &ci, &allocation, &made.image, &made.allocation, &info), "vmaCreateImage (transfer scratch)");
        VkScaleStats& stats = vk_scale_stats();
        stats.scratch_images.fetch_add(1, std::memory_order_relaxed);
        stats.scratch_bytes.fetch_add(info.size, std::memory_order_relaxed);
        it = g_scratch.emplace(key, made).first;
    } else {
        vk_scale_stats().scratch_reused.fetch_add(1, std::memory_order_relaxed);
    }
    Scratch& scratch = it->second;
    if (!scratch.laid_out) {  // the first use in this queue's stream gives the image its layout (its contents are never wanted: every use writes before it reads)
        VkImageMemoryBarrier2 b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
        b.srcStageMask = VK_PIPELINE_STAGE_2_NONE;
        b.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        b.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
        b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = scratch.image;
        b.subresourceRange = {img.info.aspect, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS};
        VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        dep.imageMemoryBarrierCount = 1;
        dep.pImageMemoryBarriers = &b;
        vkCmdPipelineBarrier2(q.cb, &dep);
        scratch.laid_out = true;
    }
    return scratch.image;
}

void vk_texture_destroy_scratch(VkQueueData& q) {
    std::lock_guard lock(g_scratch_lock);
    std::erase_if(g_scratch, [&](const auto& entry) {
        if (std::get<0>(entry.first) != &q) return false;
        vmaDestroyImage(vk().vma, entry.second.image, entry.second.allocation);
        return true;
    });
}

static void vk_scaled_transfer_blit(VkCommandBuffer cb, const VkImageRec& img, VkImage scratch, const VkImageSubresourceLayers& layers, VkOffset3D offset, VkExtent3D extent, bool up, VkFormat format) {
    const bool linear = img.scale.scaled() && !img.info.depth && !img.info.stencil && format_supported(up ? format : img.format, VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT);
    VkImageBlit2 region{VK_STRUCTURE_TYPE_IMAGE_BLIT_2};
    region.srcSubresource = layers;
    region.dstSubresource = layers;
    const VkOffset3D small[2] = {offset, {offset.x + static_cast<s32>(extent.width), offset.y + static_cast<s32>(extent.height), 1}};
    VkOffset3D big[2];
    for (u32 i = 0; i < 2; ++i) big[i] = img.scaled_offset(small[i], layers.mipLevel);
    region.srcOffsets[0] = up ? small[0] : big[0];
    region.srcOffsets[1] = up ? small[1] : big[1];
    region.dstOffsets[0] = up ? big[0] : small[0];
    region.dstOffsets[1] = up ? big[1] : small[1];
    VkBlitImageInfo2 info{VK_STRUCTURE_TYPE_BLIT_IMAGE_INFO_2};
    info.srcImage = up ? scratch : img.image;
    info.srcImageLayout = VK_IMAGE_LAYOUT_GENERAL;
    info.dstImage = up ? img.image : scratch;
    info.dstImageLayout = VK_IMAGE_LAYOUT_GENERAL;
    info.regionCount = 1;
    info.pRegions = &region;
    info.filter = linear ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
    vkCmdBlitImage2(cb, &info);
}

void vk_resolution_scale_report(JsonWriter& json) {
    VkScaleStats& s = vk_scale_stats();
    const auto n = [](const std::atomic<u64>& a) { return a.load(std::memory_order_relaxed); };
    const VkPhysicalDeviceLimits& limits = vk().properties.limits;
    json.key("resolution_scale").begin_object();
    json.field("scale", vk_resolution_scale().factor()).field("enabled", vk_resolution_scale().scaled());
    json.field("images_scaled_created", n(s.images_created)).field("images_scaled_live", n(s.images_live)).field("scaled_image_bytes_live", n(s.bytes_live)).field("scaled_image_bytes_peak", n(s.bytes_peak));
    json.field("scaled_image_mib_peak", static_cast<double>(n(s.bytes_peak)) / 1048576.0);
    json.field("rendering_scopes_into_scaled_attachments", n(s.scaled_passes));
    json.field("dispatches_that_wrote_scaled_images", n(s.scaled_dispatches)).field("sub_dispatches", n(s.sub_dispatches));
    json.field("transfers_through_1x_images_up", n(s.transfers_up)).field("transfers_through_1x_images_down", n(s.transfers_down));
    json.field("scratch_images", n(s.scratch_images)).field("scratch_image_bytes", n(s.scratch_bytes)).field("scratch_image_reuses", n(s.scratch_reused));
    json.field("mixed_passes", 0).field("mixed_dispatches", 0).field("note", "a rendering scope or a dispatch that mixes scaled and unscaled attachments or images stops the run by name, so these are 0 in a run that ended");
    // The device's range for a gather's texel offsets: the translated TLD4 with per-texel offsets multiplies the game's offsets (the game's stages use -4 to 4) by the scale, and an offset outside the range is undefined.
    json.key("gather_offset_limits").begin_object().field("min", limits.minTexelGatherOffset).field("max", limits.maxTexelGatherOffset).field("scale", vk_resolution_scale().factor()).field("game_largest_offset_scaled", vk_resolution_scale().pixels(4)).end_object();
    json.end_object();
}

static void init_depth_grid() {
    static constexpr u32 vertex[] =
#include "clear.vert.spv.inc"
        ;
    static constexpr u32 expand_depth[] =
#include "depth_grid_1_0.frag.spv.inc"
        ;
    static constexpr u32 expand_stencil[] =
#include "depth_grid_2_0.frag.spv.inc"
        ;
    static constexpr u32 pack_depth[] =
#include "depth_grid_1_1.frag.spv.inc"
        ;
    static constexpr u32 pack_stencil[] =
#include "depth_grid_2_1.frag.spv.inc"
        ;
    auto& pass = g_depth_grid;
    VkDevice device = vk().device;
    const VkDescriptorSetLayoutBinding bindings[] = {{0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
                                                      {1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr}};
    VkDescriptorSetLayoutCreateInfo descriptors{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    descriptors.bindingCount = 2;
    descriptors.pBindings = bindings;
    vk_check(vkCreateDescriptorSetLayout(device, &descriptors, nullptr, &pass.descriptors), "depth grid descriptors");
    const VkPushConstantRange range{VK_SHADER_STAGE_FRAGMENT_BIT, 0, 12};
    VkPipelineLayoutCreateInfo layout{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    layout.setLayoutCount = 1;
    layout.pSetLayouts = &pass.descriptors;
    layout.pushConstantRangeCount = 1;
    layout.pPushConstantRanges = &range;
    vk_check(vkCreatePipelineLayout(device, &layout, nullptr, &pass.layout), "depth grid layout");
    const auto make = [&](std::span<const u32> code, VkShaderEXT& out, VkShaderStageFlagBits stage = VK_SHADER_STAGE_FRAGMENT_BIT) {
        VkShaderCreateInfoEXT info{VK_STRUCTURE_TYPE_SHADER_CREATE_INFO_EXT};
        info.stage = stage;
        info.nextStage = stage == VK_SHADER_STAGE_VERTEX_BIT ? VK_SHADER_STAGE_FRAGMENT_BIT : 0;
        info.codeType = VK_SHADER_CODE_TYPE_SPIRV_EXT;
        info.codeSize = code.size_bytes();
        info.pCode = code.data();
        info.pName = "main";
        info.setLayoutCount = 1;
        info.pSetLayouts = &pass.descriptors;
        info.pushConstantRangeCount = 1;
        info.pPushConstantRanges = &range;
        vk_check(vkCreateShadersEXT(device, 1, &info, nullptr, &out), "depth grid shader");
    };
    make(vertex, pass.vertex, VK_SHADER_STAGE_VERTEX_BIT);
    make(expand_depth, pass.depth[0]);
    make(pack_depth, pass.depth[1]);
    make(expand_stencil, pass.stencil[0]);
    make(pack_stencil, pass.stencil[1]);
}

void vk_texture_init() {
    g_scale.store(nvn_options().resolution_scale);
    init_depth_grid();
    vk_make_compute_pipeline(kDeswizzleSpirv, sizeof(DeswizzlePush), g_pipeline_layout, g_pipeline);
    vk_make_compute_pipeline(kAstcSpirv, sizeof(AstcPush), g_astc_layout, g_astc_pipeline);
    vk_make_compute_pipeline(kDepthStencilSpirv, sizeof(DepthStencilPush), g_depth_stencil_layout, g_depth_stencil_pipeline);
    vk_make_compute_pipeline(kCopyBlocksSpirv, sizeof(VkBlockCopy), g_blocks_layout, g_blocks_pipeline);
    if (vk().multisample_storage) {
        const VkDescriptorSetLayoutBinding bindings[] = {{0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                                                         {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr}};
        VkDescriptorSetLayoutCreateInfo layout{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        layout.bindingCount = 2;
        layout.pBindings = bindings;
        vk_check(vkCreateDescriptorSetLayout(vk().device, &layout, nullptr, &g_grid_set_layout), "vkCreateDescriptorSetLayout (sample grid)");
        vk_make_compute_pipeline(kGridSpirv, 16, g_grid_layout, g_grid_pipeline, g_grid_set_layout);
    }
}

static void vk_copy_depth_stencil(VkQueueData& q, VkImageRec& img, VkDeviceAddress guest, const VkBufferImageCopy2& region, bool to_image, VkImage target) {
    // NVN 51 and 53 both use Maxwell Z24S8 (depth above the low byte). Only 53 exposes stencil. NVN 54 uses ZF32_X24S8.
    // Vulkan buffer transfers address one aspect at a time. Both depth planes use four bytes per texel.
    const auto extent = region.imageExtent;
    const u64 n = u64{extent.width} * extent.height * extent.depth * region.imageSubresource.layerCount;
    if (!n || n > UINT32_MAX) vk_stop("copy", "depth/stencil region exceeds the packed buffer address range");
    VkOwnedBuffer planes = vk_create_buffer(n * 4 + (img.info.stencil ? ((n + 3) & ~u64{3}) : 0), VkBufferKind::DeviceScratch);
    vk_queue_after(q, vk_queue_open_value(q), [planes]() mutable { vk_destroy_buffer(planes); });
    VkCommandBuffer cb = vk_queue_cb(q);
    auto convert = [&] {
        const DepthStencilPush push{guest, planes.address, img.info.stencil ? planes.address + n * 4 : 0, extent.width, extent.height, static_cast<u32>(n),
                                    region.bufferRowLength ? region.bufferRowLength : extent.width, region.bufferImageHeight ? region.bufferImageHeight : extent.height,
                                    img.nvn_format == 51 || img.nvn_format == 53, img.format == VK_FORMAT_D24_UNORM_S8_UINT || img.format == VK_FORMAT_X8_D24_UNORM_PACK32, to_image};
        const u32 groups = static_cast<u32>((n + 255) / 256);
        const u32 nx = std::min(groups, 65535u);
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_depth_stencil_pipeline);
        vkCmdPushConstants(cb, g_depth_stencil_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof push, &push);
        vk_draw_foreign_push();  // the draws push theirs again (vk_draw.h)
        vkCmdDispatch(cb, nx, (groups + nx - 1) / nx, 1);
    };
    VkBufferImageCopy2 copies[2]{region, region};
    for (auto& copy : copies) copy.bufferRowLength = copy.bufferImageHeight = 0;
    copies[0].bufferOffset = 0;
    copies[0].imageSubresource.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
    copies[1].bufferOffset = n * 4;
    copies[1].imageSubresource.aspectMask = VK_IMAGE_ASPECT_STENCIL_BIT;
    if (to_image) {
        convert();
        barrier_all(cb);
        VkCopyBufferToImageInfo2 ci{VK_STRUCTURE_TYPE_COPY_BUFFER_TO_IMAGE_INFO_2};
        ci.srcBuffer = planes.buffer;
        ci.dstImage = target;
        ci.dstImageLayout = VK_IMAGE_LAYOUT_GENERAL;
        ci.regionCount = img.info.stencil ? 2 : 1;
        ci.pRegions = copies;
        vkCmdCopyBufferToImage2(cb, &ci);
    } else {
        VkCopyImageToBufferInfo2 ci{VK_STRUCTURE_TYPE_COPY_IMAGE_TO_BUFFER_INFO_2};
        ci.srcImage = target;
        ci.srcImageLayout = VK_IMAGE_LAYOUT_GENERAL;
        ci.dstBuffer = planes.buffer;
        ci.regionCount = img.info.stencil ? 2 : 1;
        ci.pRegions = copies;
        vkCmdCopyImageToBuffer2(cb, &ci);
        barrier_all(cb);
        convert();
    }
}

// A descriptor set in each direction, with a sampled view per aspect and
// one attachment view per layer. The texture owns all of these resources.
static void make_depth_views(VkImageRec& img) {
    auto& grid = img.grid;
    const VkDevice device = vk().device;
    const VkDescriptorPoolSize size{VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 4};
    VkDescriptorPoolCreateInfo pool{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pool.maxSets = 2;
    pool.poolSizeCount = 1;
    pool.pPoolSizes = &size;
    vk_check(vkCreateDescriptorPool(device, &pool, nullptr, &grid.pool), "depth grid pool");
    for (u32 ms = 0; ms < 2; ++ms) {
        auto& plane = grid.planes[ms];
        VkDescriptorSetAllocateInfo allocate{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        allocate.descriptorPool = grid.pool;
        allocate.descriptorSetCount = 1;
        allocate.pSetLayouts = &g_depth_grid.descriptors;
        vk_check(vkAllocateDescriptorSets(device, &allocate, &plane.sampled), "depth grid descriptor set");
        VkImageViewCreateInfo info{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        info.image = ms ? img.image : grid.image;
        info.viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
        info.format = img.format;
        info.subresourceRange = whole(img);
        auto sample = [&](u32 binding, VkImageAspectFlags aspect, VkImageView& view) {
            if (img.info.aspect & aspect) {
                info.subresourceRange.aspectMask = aspect;
                vk_check(vkCreateImageView(device, &info, nullptr, &view), "depth grid sampled view");
            }
            const VkDescriptorImageInfo image{VK_NULL_HANDLE, view, VK_IMAGE_LAYOUT_GENERAL};
            VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
            write.dstSet = plane.sampled;
            write.dstBinding = binding;
            write.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
            write.descriptorCount = 1;
            write.pImageInfo = &image;
            vkUpdateDescriptorSets(device, 1, &write, 0, nullptr);
        };
        sample(0, VK_IMAGE_ASPECT_DEPTH_BIT, plane.depth);
        sample(1, VK_IMAGE_ASPECT_STENCIL_BIT, plane.stencil);
        info.viewType = VK_IMAGE_VIEW_TYPE_2D;
        info.subresourceRange = {img.info.aspect, 0, 1, 0, 1};
        plane.layers.resize(img.layers);
        for (VkImageView& view : plane.layers) {
            vk_check(vkCreateImageView(device, &info, nullptr, &view), "depth grid layer");
            ++info.subresourceRange.baseArrayLayer;
        }
    }
}

// The copy engine does filtering and mirroring in sample coordinates. Keep a single
// immutable descriptor pair with the image, so a later command can't redirect an earlier transfer.
static void make_sample_grid(VkCommandBuffer cb, VkImageRec& img) {
    const NvnTexture& t = *img.users.front();
    const bool ds = img.info.depth || img.info.stencil;
    if (!ds && (!g_grid_pipeline || !(img.usage & VK_IMAGE_USAGE_STORAGE_BIT))) texture_stop(t, "the device lacks multisample storage images");
    if (img.samples > VK_SAMPLE_COUNT_8_BIT || img.levels != 1 || img.scale.scaled()) texture_stop(t, "unexpected multisample storage geometry");
    VkFormat raw = VK_FORMAT_UNDEFINED;
    if (!ds) switch (img.info.bytes) {
        case 1: raw = VK_FORMAT_R8_UINT; break;
        case 2: raw = VK_FORMAT_R16_UINT; break;
        case 4: raw = VK_FORMAT_R32_UINT; break;
        case 8: raw = VK_FORMAT_R32G32_UINT; break;
        case 16: raw = VK_FORMAT_R32G32B32A32_UINT; break;
        default: texture_stop(t, "no unsigned integer view of this sample size");
    }
    VkContext& v = vk();
    auto& grid = img.grid;
    VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ci.flags = ds ? 0 : VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT | VK_IMAGE_CREATE_EXTENDED_USAGE_BIT;
    ci.imageType = VK_IMAGE_TYPE_2D;
    ci.format = img.format;
    ci.extent = {img.width * img.samples_x, img.height * img.samples_y, 1};
    ci.mipLevels = 1;
    ci.arrayLayers = img.layers;
    ci.samples = VK_SAMPLE_COUNT_1_BIT;
    ci.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    ci.usage |= ds ? VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT : VK_IMAGE_USAGE_STORAGE_BIT;
    if (ci.extent.width > v.properties.limits.maxImageDimension2D || ci.extent.height > v.properties.limits.maxImageDimension2D)
        texture_stop(t, "the expanded sample grid exceeds the device's maximum image size");
    VmaAllocationCreateInfo memory{};
    memory.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
    vk_check(vmaCreateImage(v.vma, &ci, &memory, &grid.image, &grid.allocation, nullptr), "vmaCreateImage (sample grid)");
    init_layout(cb, img, grid.image);
    if (ds) return make_depth_views(img);
    VkDescriptorPoolSize size{VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 2};
    VkDescriptorPoolCreateInfo pool{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pool.maxSets = pool.poolSizeCount = 1;
    pool.pPoolSizes = &size;
    vk_check(vkCreateDescriptorPool(v.device, &pool, nullptr, &grid.pool), "vkCreateDescriptorPool (sample grid)");
    VkDescriptorSetAllocateInfo allocate{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    allocate.descriptorPool = grid.pool;
    allocate.descriptorSetCount = 1;
    allocate.pSetLayouts = &g_grid_set_layout;
    vk_check(vkAllocateDescriptorSets(v.device, &allocate, &grid.set), "vkAllocateDescriptorSets (sample grid)");
    auto bind = [&](u32 index, VkImage image, VkImageView& view) {
        VkImageViewUsageCreateInfo usage{VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO};
        usage.usage = VK_IMAGE_USAGE_STORAGE_BIT;
        VkImageViewCreateInfo info{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, &usage};
        info.image = image;
        info.viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
        info.format = raw;
        info.subresourceRange = whole(img);
        vk_check(vkCreateImageView(v.device, &info, nullptr, &view), "vkCreateImageView (sample grid)");
        VkDescriptorImageInfo descriptor{VK_NULL_HANDLE, view, VK_IMAGE_LAYOUT_GENERAL};
        VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        write.dstSet = grid.set;
        write.dstBinding = index;
        write.descriptorCount = 1;
        write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        write.pImageInfo = &descriptor;
        vkUpdateDescriptorSets(v.device, 1, &write, 0, nullptr);
    };
    bind(0, img.image, grid.ms_view);
    bind(1, grid.image, grid.grid_view);
}

static void transfer_depth_samples(VkQueueData& q, const VkImageRec& img, bool to_ms) {
    const auto& pass = g_depth_grid;
    const auto& src = img.grid.planes[!to_ms];
    const auto& dst = img.grid.planes[to_ms];
    VkCommandBuffer cb = q.cb;
    barrier_all(cb);
    const VkShaderStageFlagBits stages[] = {VK_SHADER_STAGE_VERTEX_BIT, VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT, VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT, VK_SHADER_STAGE_GEOMETRY_BIT};
    const VkShaderEXT shaders[] = {pass.vertex, VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE};
    vkCmdBindShadersEXT(cb, 4, stages, shaders);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pass.layout, 0, 1, &src.sampled, 0, nullptr);
    const VkRect2D rect{{0, 0}, {img.width * (to_ms ? 1 : img.samples_x), img.height * (to_ms ? 1 : img.samples_y)}};
    vk_draw_attachment_state(q, rect, to_ms ? img.samples : VK_SAMPLE_COUNT_1_BIT, img.info.aspect, 0xff, 0xff);
    VkRenderingAttachmentInfo attachment{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    attachment.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
    attachment.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    attachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    VkRenderingInfo rendering{VK_STRUCTURE_TYPE_RENDERING_INFO};
    rendering.renderArea = rect;
    rendering.layerCount = 1;
    if (img.info.depth) rendering.pDepthAttachment = &attachment;
    if (img.info.stencil) rendering.pStencilAttachment = &attachment;
    constexpr VkShaderStageFlagBits fragment = VK_SHADER_STAGE_FRAGMENT_BIT;
    for (u32 layer = 0; layer < img.layers; ++layer) {
        attachment.imageView = dst.layers[layer];
        vkCmdBeginRendering(cb, &rendering);
        const auto draw = [&](u32 mask) {
            const u32 args[] = {static_cast<u32>(img.samples), layer, mask};
            vkCmdPushConstants(cb, pass.layout, fragment, 0, sizeof args, args);
            vkCmdDraw(cb, 3, 1, 0, 0);
        };
        if (img.info.depth) {
            vkCmdBindShadersEXT(cb, 1, &fragment, &pass.depth[to_ms]);
            vkCmdSetDepthTestEnable(cb, VK_TRUE);
            vkCmdSetDepthWriteEnable(cb, VK_TRUE);
            vkCmdSetStencilTestEnable(cb, VK_FALSE);
            draw(0);
        }
        if (img.info.stencil) {
            // Stencil references are fixed draw state on Maxwell and on
            // GPUs without shader stencil export. Write each bit under
            // per-sample coverage, preserving the bits already written.
            vkCmdBindShadersEXT(cb, 1, &fragment, &pass.stencil[to_ms]);
            vkCmdSetDepthTestEnable(cb, VK_FALSE);
            vkCmdSetDepthWriteEnable(cb, VK_FALSE);
            vkCmdSetStencilTestEnable(cb, VK_TRUE);
            for (u32 bit = 1; bit <= 128; bit <<= 1) {
                vkCmdSetStencilWriteMask(cb, VK_STENCIL_FACE_FRONT_AND_BACK, bit);
                draw(bit);
            }
        }
        vkCmdEndRendering(cb);
    }
    vk_draw_foreign_push();
    barrier_all(cb);
}

static void transfer_samples(VkQueueData& q, const VkImageRec& img, bool to_ms) {
    if (img.info.depth || img.info.stencil) return transfer_depth_samples(q, img, to_ms);
    VkCommandBuffer cb = q.cb;
    const u32 args[] = {img.width, img.height, static_cast<u32>(img.samples), to_ms};
    barrier_all(cb);
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_grid_pipeline);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_grid_layout, 0, 1, &img.grid.set, 0, nullptr);
    vkCmdPushConstants(cb, g_grid_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof args, args);
    vk_draw_foreign_push();
    vkCmdDispatch(cb, (img.width + 7) / 8, (img.height + 7) / 8, img.layers);
    barrier_all(cb);
}

void vk_copy_blocks(VkCommandBuffer cb, const VkBlockCopy& copy) {
    barrier_all(cb);
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_blocks_pipeline);
    vkCmdPushConstants(cb, g_blocks_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof copy, &copy);
    vk_draw_foreign_push();
    vkCmdDispatch(cb, (copy.width + 7) / 8, (copy.height + 7) / 8, copy.slices);
    barrier_all(cb);
}

// Resolve only for presentation and diagnostics. Color uses the hardware
// resolve. For depth and stencil show the same sample (zero) for both aspects.
VkImage vk_texture_resolve_picture(VkCommandBuffer cb, VkImageRec& img) {
    if (img.samples == VK_SAMPLE_COUNT_1_BIT) return img.image;
    auto& pic = img.resolved;
    const bool ds = img.info.depth || img.info.stencil;
    if (!pic.image) {
        VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        ci.imageType = VK_IMAGE_TYPE_2D;
        ci.format = img.format;
        ci.extent = {img.width, img.height, 1};
        ci.mipLevels = 1;
        ci.arrayLayers = img.layers;
        ci.samples = VK_SAMPLE_COUNT_1_BIT;
        ci.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        if (ds) ci.usage |= VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
        VmaAllocationCreateInfo alloc{};
        alloc.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
        vk_check(vmaCreateImage(vk().vma, &ci, &alloc, &pic.image, &pic.allocation, nullptr), "vmaCreateImage (resolved picture)");
        init_layout(cb, img, pic.image);
        if (ds) {
            VkImageViewCreateInfo view{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
            view.viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
            view.format = img.format;
            view.subresourceRange = whole(img);
            view.image = img.image;
            vk_check(vkCreateImageView(vk().device, &view, nullptr, &pic.source), "resolve source");
            view.image = pic.image;
            vk_check(vkCreateImageView(vk().device, &view, nullptr, &pic.target), "resolve target");
        }
    }
    barrier_all(cb);
    if (ds) {
        VkRenderingAttachmentInfo attachment{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        attachment.imageView = pic.source;
        attachment.imageLayout = attachment.resolveImageLayout = VK_IMAGE_LAYOUT_GENERAL;
        attachment.resolveMode = VK_RESOLVE_MODE_SAMPLE_ZERO_BIT;
        attachment.resolveImageView = pic.target;
        attachment.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
        attachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        VkRenderingInfo rendering{VK_STRUCTURE_TYPE_RENDERING_INFO};
        rendering.renderArea.extent = {img.width, img.height};
        rendering.layerCount = img.layers;
        if (img.info.depth) rendering.pDepthAttachment = &attachment;
        if (img.info.stencil) rendering.pStencilAttachment = &attachment;
        vkCmdBeginRendering(cb, &rendering);
        vkCmdEndRendering(cb);
    } else {
        VkImageResolve region{};
        region.srcSubresource = region.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, img.layers};
        region.extent = {img.width, img.height, 1};
        vkCmdResolveImage(cb, img.image, VK_IMAGE_LAYOUT_GENERAL, pic.image, VK_IMAGE_LAYOUT_GENERAL, 1, &region);
    }
    barrier_all(cb);
    return pic.image;
}

VkImage vk_texture_expand_samples(VkQueueData& q, VkImageRec& img, bool preserve) {
    if (img.samples == VK_SAMPLE_COUNT_1_BIT) return img.image;
    if (!img.grid.image) make_sample_grid(q.cb, img);
    if (preserve) transfer_samples(q, img, false);
    return img.grid.image;
}

void vk_texture_commit_samples(VkQueueData& q, VkImageRec& img) {
    if (img.samples != VK_SAMPLE_COUNT_1_BIT) transfer_samples(q, img, true);
}

VkImage vk_texture_blit_scratch(VkQueueData& q, const VkImageRec& img, VkFormat format, bool destination) {
    return transfer_image(q, img, format, {img.width * img.samples_x, img.height * img.samples_y, img.depth}, destination);
}

void vk_texture_buffer_copy(VkQueueData& q, VkImageRec& img, VkBuffer buffer, VkDeviceAddress address, std::span<const VkBufferImageCopy2> regions, bool upload) {
    VkCommandBuffer cb = vk_queue_cb(q);
    // Even with --debug-float-targets the pool still holds RGB10A2, four bytes per texel.
    const VkFormat format = img.nvn_format == 61 ? VK_FORMAT_A2B10G10R10_UNORM_PACK32 : img.format;
    const bool convert = img.scale.scaled() || format != img.format;
    const bool ms = img.samples != VK_SAMPLE_COUNT_1_BIT;
    if (ms && convert) scaled_transfer_stop(img, "multisample transfers require the original texel format");
    const bool replace_all = ms && upload && regions.size() == 1 && regions[0].imageExtent.width == img.width * img.samples_x &&
                             regions[0].imageExtent.height == img.height * img.samples_y && regions[0].imageSubresource.layerCount == img.layers;
    if (convert) {
        if (img.type != VK_IMAGE_TYPE_2D) scaled_transfer_stop(img, "conversion through a 2D scratch image requires a 2D texture");
        const auto features = VK_FORMAT_FEATURE_BLIT_SRC_BIT | VK_FORMAT_FEATURE_BLIT_DST_BIT;
        if (!format_supported(img.format, features) || !format_supported(format, features)) scaled_transfer_stop(img, "the device cannot blit this format");
    }
    const VkImage target = convert ? transfer_image(q, img, format, {img.nvn_width, img.nvn_height, 1}, false) : vk_texture_expand_samples(q, img, !replace_all);
    auto blit = [&] {
        for (const auto& region : regions)
            vk_scaled_transfer_blit(cb, img, target, region.imageSubresource, region.imageOffset, region.imageExtent, upload, format);
        barrier_all(cb);
        if (img.scale.scaled()) (upload ? vk_scale_stats().transfers_up : vk_scale_stats().transfers_down).fetch_add(1, std::memory_order_relaxed);
    };
    if (!upload && convert) blit();
    if (img.packed_depth()) {
        for (const auto& region : regions) vk_copy_depth_stencil(q, img, address + region.bufferOffset, region, upload, target);
    } else if (upload) {
        VkCopyBufferToImageInfo2 copy{VK_STRUCTURE_TYPE_COPY_BUFFER_TO_IMAGE_INFO_2};
        copy.srcBuffer = buffer;
        copy.dstImage = target;
        copy.dstImageLayout = VK_IMAGE_LAYOUT_GENERAL;
        copy.regionCount = static_cast<u32>(regions.size());
        copy.pRegions = regions.data();
        vkCmdCopyBufferToImage2(cb, &copy);
    } else {
        VkCopyImageToBufferInfo2 copy{VK_STRUCTURE_TYPE_COPY_IMAGE_TO_BUFFER_INFO_2};
        copy.srcImage = target;
        copy.srcImageLayout = VK_IMAGE_LAYOUT_GENERAL;
        copy.dstBuffer = buffer;
        copy.regionCount = static_cast<u32>(regions.size());
        copy.pRegions = regions.data();
        vkCmdCopyImageToBuffer2(cb, &copy);
    }
    barrier_all(cb);
    if (upload && convert) blit();
    if (upload && ms) vk_texture_commit_samples(q, img);
}

VkTexData* vk_texture_attach(NvnTexture& texture) {
    auto* d = new VkTexData();
    d->texture = &texture;
    texture.vk = d;
    return d;
}

// A texture can be finalized and then recreated from the same memory. The pool outlives either handle.
void vk_texture_release_queue(VkQueueData& q) {
    std::lock_guard lock(g_registry_lock);
    for (const auto& [key, img] : g_registry) {
        if (img->pending_store != &q) continue;
        NvnTexture& t = *img->users.front();
        store_image(q, *img, t, vk_pool_data(*t.pool));
    }
}

void vk_texture_detach(NvnTexture& texture) {
    std::lock_guard submit(nvn_submit_lock());
    VkTexData* d = texture.vk;
    texture.vk = nullptr;
    if (!d) return;
    if (VkImageRec* img = d->image) {
        VkQueueData* store = nullptr;
        bool last = false;
        {
            std::lock_guard lock(g_registry_lock);
            img->users.erase(std::remove(img->users.begin(), img->users.end(), &texture), img->users.end());
            if (img->users.empty()) {
                last = true;
                store = img->pending_store;
                g_screen_targets.erase(img);
                for (auto it = g_registry.begin(); it != g_registry.end(); ++it)
                    if (it->second == img) {
                        g_registry.erase(it);
                        break;
                    }
            }
        }
        if (store) {
            store_image(*store, *img, texture, vk_pool_data(*texture.pool));
            vk_queue_flush(*store);
        }
        if (last) vk_defer_destroy(img->use, [img] { destroy_image(img); }, "image of texture", texture.id, img);
    }
    delete d;
}

VkImageRec& vk_texture_image(NvnTexture& texture) { return *ensure(texture); }

// A texture upload or clear is a transfer the driver may run as a kernel of its own, in the same command buffer as the draw that needs it: it is noted (and checkpointed) as a command, so
// that a fault in it is told from one in the draw after it (D1: the faulting code of the scene-change resets is the same at every run, in every mode of the layer).
static void note_transfer(VkQueueData& q, VkCommandBuffer cb, const char* kind, const NvnTexture& t, const VkImageRec& img, u64 source_address, u64 bytes) {
    VkDiagCommand note;
    note.kind = kind;
    note.queue = q.index;
    note.a = t.id;
    note.b = img.levels;
    note.c = t.format;
    note.d = img.layers;
    const u64 seq = vk_diag_mark(cb, note);
    if (vk_diag_gpu_sync_on())
        vk_diag_detail(seq, std::format("texture {} (NVN target {}, format {}, {}x{}x{}, {} levels, {} layers{}{}) from pool {} at offset 0x{:x} (source address 0x{:x}, {} bytes moved)", t.id, t.target, t.format, t.width, t.height, t.depth,
                                        img.levels, img.layers, img.info.astc ? ", ASTC decoded" : "", (t.flags & kFlagLinear) ? ", pitch-linear" : "", t.pool ? t.pool->id : 0, t.offset, source_address, bytes));
}

// Device-local render targets can stay in optimal image storage until a different view of their bytes is actually requested.
bool vk_texture_overlaps(const VkBufferRange& range, u64 size) {
    std::lock_guard lock(g_registry_lock);
    bool found = false;
    overlapping_images(range.pool->pool, range.offset, size, [&](VkImageRec&, NvnTexture&) { found = true; });
    return found;
}

void vk_texture_sync_buffer(VkQueueData& q, const VkBufferRange& range, u64 size, const VkImageRec* exclude) {
    if (range.pool->host_visible || !size) return;
    std::lock_guard lock(g_registry_lock);
    overlapping_images(range.pool->pool, range.offset, size, [&](VkImageRec& img, NvnTexture& t) {
        if (&img != exclude && img.pending_store) store_image(q, img, t, *range.pool);
    });
}

void vk_texture_written(VkQueueData& q, NvnTexture& t, bool from_feedback) {
    VkImageRec& img = *ensure(t);
    if (!from_feedback) img.feedback_contents = {};
    VkPoolData& pool = vk_pool_data(*t.pool);
    pool.note_image(t.offset, t.size);
    img.rendered = true;
    if (pool.host_visible || img.overlapping) store_image(q, img, t, pool);
    else img.pending_store = &q;
}

void vk_texture_prepare(Context& c, VkQueueData& q, NvnTexture& t, VkTexUse use, bool overwrites_all) {
    (void)c;
    PerfScope zone(PerfZone::VkTexturePrepare);
    VkImageRec& img = *ensure(t);
    if (capture_full() && !overwrites_all) capture_reference(t.gpu_address, t.size);
    VkPoolData& pool = vk_pool_data(*t.pool);
    if (use == VkTexUse::RenderTarget) pool.note_image(t.offset, t.size);
    if (img.overlapping) vk_texture_sync_buffer(q, {pool.buffer, t.offset, &pool}, t.size, &img);
    VkCommandBuffer cb = vk_queue_cb(q);
    const u64 value = vk_queue_open_value(q);
    gpu_use_note(img.use, q, value);
    gpu_use_note(pool.use, q, value);
    bool state_changed = false;
    if (!img.initialized) {
        init_layout(cb, img);
        img.initialized = true;
        state_changed = true;
    }
    u64 version = 0;
    const bool upload = needs_upload(img, t, overwrites_all, pool, &version);
    if (upload) {
        record_transfer(q, img, t, pool, true);
        if (vk_survey_on()) vk_survey_use(t, SurveyUse::MemoryUpload, std::format("level 0..{} layers {} pool {} cpu_visible {} rendered_before {}", img.levels, img.layers, t.pool ? t.pool->id : 0, pool.host_visible, img.rendered));
        note_transfer(q, cb, "texture upload", t, img, pool.address + t.offset, img.layout.staging_bytes);  // a marker after the upload: after a device loss the checkpoints say whether it was reached
        vk_count(kVcUploads);
    }
    if (upload || overwrites_all) {
        img.feedback_contents = {};
        if (!img.uploaded || img.uploaded_version != version) state_changed = true;  // a whole-image overwrite each frame (a clear, a copy) leaves a device-local image's state as it was
        img.uploaded = true;  // subsequent reads preserve GPU writes until the backing store changes
        img.uploaded_version = version;
    }
    if (use != VkTexUse::Source && !img.rendered) {
        img.rendered = true;
        state_changed = true;
    }
    // A texture in a CPU-visible pool never has a remembered verdict (vk_texture_needs_prepare), so a change to its image's state cannot make one stale.
    if (state_changed && !pool.host_visible) g_vk_texture_state_epoch.fetch_add(1, std::memory_order_release);  // after the writes: whoever reads the new epoch sees the new state
}

static std::atomic<u64> g_needs_prepare_asked{0}, g_needs_prepare_remembered{0}, g_needs_prepare_cpu_visible{0};  // the report's: the asks, the ones the remembered verdict answered, and the ones that looked at a CPU-visible pool

// Whether a use of the texture needs vk_texture_prepare to record something, and the early-out for the draws that ask again about a texture that needed nothing.
//
// The answer is a function of: the image's state (initialized, uploaded, rendered, uploaded_version: written only by vk_texture_prepare, which counts each change to the image of a device-local pool's texture in the epoch), the
// texture's own constants (offset, size, flags, format, pool), and the page versions of the texture's range in its pool and, for a pool the CPU can write, the OS's write watch.
// For a texture in a device-local pool (CPU_NO_ACCESS: the game cannot write it from the CPU, and vk_pool_sync_writes does not look at such a pool) the page versions change only in
// vk_pool_gpu_write, which counts each write in the same epoch. So a "no" taken at the current epoch stays a "no" for as long as the epoch is the same, in any command buffer, and is
// answered with one load and one compare: no image lookup, no pool lookup, no page scan (these ran for every texture of every draw). The epoch is read before the check that
// stores a verdict, so a change that races the check leaves the verdict stored for the older epoch, which no longer matches: it is checked again.
//
// A texture in a CPU-visible pool gets no early-out: whether the CPU wrote it since the last look is known only by asking the OS (vk_pool_sync_writes), and that is what decides the
// upload, so it is asked every time. A device-local texture remembers only a clean verdict for non-attachment uses.
bool vk_texture_needs_prepare(NvnTexture& t, VkTexUse use) {
    VkTexData& cache = *t.vk;
    const u64 epoch = vk_texture_state_epoch();
    // (the statistics are the recording thread's: a load and a store each, not a locked add (the bindless walk asks about every texture, 6,000 of them, every command buffer))
    g_needs_prepare_asked.store(g_needs_prepare_asked.load(std::memory_order_relaxed) + 1, std::memory_order_relaxed);
    if (cache.clean_epoch.load(std::memory_order_relaxed) == epoch) {
        g_needs_prepare_remembered.store(g_needs_prepare_remembered.load(std::memory_order_relaxed) + 1, std::memory_order_relaxed);
        return false;
    }
    VkImageRec& img = *ensure(t);
    if (!img.initialized) return true;
    VkPoolData& pool = vk_pool_data(*t.pool);
    u64 version = 0;
    if (pool.host_visible && use != VkTexUse::Source && !img.rendered) return true;  // vk_texture_prepare notes that the image is about to be newer than the memory the CPU can read
    if (pool.host_visible) g_needs_prepare_cpu_visible.store(g_needs_prepare_cpu_visible.load(std::memory_order_relaxed) + 1, std::memory_order_relaxed);
    const bool needs = needs_upload(img, t, false, pool, &version, false);
    if (!needs && use != VkTexUse::RenderTarget && !pool.host_visible) cache.clean_epoch.store(epoch, std::memory_order_relaxed);
    return needs;
}

void vk_texture_needs_prepare_answered(u64 n) {
    g_needs_prepare_asked.store(g_needs_prepare_asked.load(std::memory_order_relaxed) + n, std::memory_order_relaxed);
    g_needs_prepare_remembered.store(g_needs_prepare_remembered.load(std::memory_order_relaxed) + n, std::memory_order_relaxed);
}

namespace {
VkImageAspectFlags aspect_of(const VkImageRec& img, const VkViewInfo& view) {
    if (view.sampled && img.info.depth && img.info.stencil) return view.ds_mode == 1 ? VK_IMAGE_ASPECT_STENCIL_BIT : VK_IMAGE_ASPECT_DEPTH_BIT;
    return img.info.aspect;
}
}  // namespace

VkImageSubresourceRange vk_texture_range(NvnTexture& t, const VkViewInfo& view) {
    const VkImageRec& img = *ensure(t);
    const u32 layers = view.attachment && img.type == VK_IMAGE_TYPE_3D ? std::max(1u, img.depth >> std::min(view.base_level, 31u)) : img.layers;
    if (view.base_level >= img.levels || view.level_count > img.levels - view.base_level ||
        view.base_layer >= layers || view.layer_count > layers - view.base_layer)
        texture_stop(t, "a texture view extends past the allocated levels or layers");
    VkImageSubresourceRange range{aspect_of(img, view), view.base_level, view.level_count ? view.level_count : img.levels - view.base_level, view.base_layer,
                                  view.layer_count ? view.layer_count : layers - view.base_layer};
    return range;
}

namespace {

// The Vulkan view type of a view of the texture. A view a shader reads has the dimension its NVN target says (the view's own, else the texture's): a 2D array of one layer is
// still an array, as the shader's instruction names the array binding; a view to render into is 2D or 2D array.
VkImageViewType view_type_of(const VkImageRec& img, const NvnTexture& t, const VkViewInfo& view, const VkImageSubresourceRange& range) {
    if (view.sampled) {
        switch (view.target != ~0u ? view.target : t.target) {
            case 0: return VK_IMAGE_VIEW_TYPE_1D;
            case 1: case 7: return VK_IMAGE_VIEW_TYPE_2D;
            case 2: return VK_IMAGE_VIEW_TYPE_3D;
            case 3: return VK_IMAGE_VIEW_TYPE_1D_ARRAY;
            case 4: return VK_IMAGE_VIEW_TYPE_2D_ARRAY;
            case 8: return VK_IMAGE_VIEW_TYPE_CUBE;
            case 9: return VK_IMAGE_VIEW_TYPE_CUBE_ARRAY;
            default: texture_stop(t, std::format("no shader image type for NVN target {}", view.target != ~0u ? view.target : t.target));
        }
    }
    if (img.type == VK_IMAGE_TYPE_3D && !view.attachment) return VK_IMAGE_VIEW_TYPE_3D;
    if (img.type == VK_IMAGE_TYPE_1D) return range.layerCount > 1 ? VK_IMAGE_VIEW_TYPE_1D_ARRAY : VK_IMAGE_VIEW_TYPE_1D;
    if (img.cube && !view.attachment && range.layerCount % 6 == 0 && range.baseArrayLayer % 6 == 0) return range.layerCount == 6 ? VK_IMAGE_VIEW_TYPE_CUBE : VK_IMAGE_VIEW_TYPE_CUBE_ARRAY;
    return range.layerCount > 1 || (!view.attachment && img.layers > 1 && view.layer_count == 0) ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D;
}

}  // namespace

u32 vk_texture_view_class(NvnTexture& t, const VkViewInfo& view) {
    VkImageRec& img = *ensure(t);
    VkViewInfo probe = view;
    probe.sampled = true;
    const VkImageSubresourceRange range = vk_texture_range(t, probe);
    switch (view_type_of(img, t, probe, range)) {
        case VK_IMAGE_VIEW_TYPE_1D: return 0;
        case VK_IMAGE_VIEW_TYPE_2D: return 1;
        case VK_IMAGE_VIEW_TYPE_2D_ARRAY: return 2;
        case VK_IMAGE_VIEW_TYPE_3D: return 3;
        case VK_IMAGE_VIEW_TYPE_CUBE: return 4;
        case VK_IMAGE_VIEW_TYPE_CUBE_ARRAY: return 5;
        default: texture_stop(t, "a 1D array view is not bound to shaders (the descriptor set has no array of them)");
    }
}

static std::atomic<u64> g_feedback_copies{0};

// Keep descriptors pointing at the pre-draw image even when earlier draws in the same submission used them. Copy in both directions:
// blending, partial channel masks, depth tests, scissoring and discarded fragments all depend on the old contents.
bool vk_feedback_copy(VkCommandBuffer cb, NvnTexture& t, const VkViewInfo& view, bool commit) {
    VkImageRec& img = *ensure(t);
    // A commit also synchronizes the two images. Reuse that copy until the next write
    // through any view of this image, including a backing-pool upload.
    const VkImageSubresourceLayers layers{img.info.aspect, view.base_level, view.base_layer, std::max(1u, view.layer_count)};
    const auto& old = img.feedback_contents;
    if (!commit && old.layerCount == layers.layerCount && old.mipLevel == layers.mipLevel && old.baseArrayLayer == layers.baseArrayLayer) return false;
    if (!img.feedback) {
        if (commit) texture_stop(t, "missing attachment for a feedback draw");
        VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        ci.flags = VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
        if (img.type == VK_IMAGE_TYPE_3D && (img.usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT)) ci.flags |= VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT;
        ci.imageType = img.type;
        ci.format = img.format;
        ci.extent = {img.width, img.height, img.depth};
        ci.mipLevels = img.levels;
        ci.arrayLayers = img.layers;
        ci.samples = img.samples;
        ci.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                   (img.usage & (VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT));
        VmaAllocationCreateInfo allocation{};
        allocation.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
        vk_check(vmaCreateImage(vk().vma, &ci, &allocation, &img.feedback, &img.feedback_allocation, nullptr), "vmaCreateImage (feedback attachment)");
        init_layout(cb, img, img.feedback);
    }
    const u32 level = view.base_level;
    VkImageCopy region{};
    region.srcSubresource = region.dstSubresource = layers;
    region.extent = {std::max(1u, img.width >> level), std::max(1u, img.height >> level), std::max(1u, img.depth >> level)};
    if (img.type == VK_IMAGE_TYPE_3D) {
        if (layers.baseArrayLayer >= region.extent.depth || layers.layerCount > region.extent.depth - layers.baseArrayLayer)
            texture_stop(t, "snapshot extends past the volume's depth");
        region.srcSubresource = region.dstSubresource = {img.info.aspect, level, 0, 1};
        region.srcOffset.z = region.dstOffset.z = static_cast<s32>(layers.baseArrayLayer);
        region.extent.depth = layers.layerCount;
    }
    vkCmdCopyImage(cb, commit ? img.feedback : img.image, VK_IMAGE_LAYOUT_GENERAL, commit ? img.image : img.feedback, VK_IMAGE_LAYOUT_GENERAL, 1, &region);
    if (commit) g_feedback_copies.fetch_add(1, std::memory_order_relaxed);
    img.feedback_contents = layers;
    return true;
}

VkImageView vk_texture_view(NvnTexture& t, const VkViewInfo& view, bool separate) {
    VkImageRec& img = *ensure(t);
    VkFormat format = img.format;
    const u32 effective_format = view.format ? view.format : t.format;
    if (effective_format != img.nvn_format) {
        VkFormatInfo other;
        std::string why;
        if (!vk_format_info(effective_format, other, why)) texture_stop(t, why);
        // The view's format decides the sRGB conversion, as in the texture header the driver writes (sdk 0x47de4c to 0x47de9c), for the decoded texels of an ASTC texture too (they were
        // rounded for the texture's own format, which can differ in the last bit). Blocks seen as texels, or as blocks of another size, are not decoded for it.
        if (other.astc != img.info.astc || (other.astc && (other.block_width != img.info.block_width || other.block_height != img.info.block_height)))
            texture_stop(t, std::format("a view of format {} of an image of format {}: only one of them is ASTC, or their blocks differ", effective_format, img.nvn_format));
        format = other.format;
    }
    VkImageSubresourceRange range = vk_texture_range(t, view);
    const VkImageViewType type = view_type_of(img, t, view, range);
    VkViewInfo resolved = view;
    resolved.level_count = range.levelCount;
    resolved.layer_count = range.layerCount;
    auto key = view_key(resolved, format, type, range.aspectMask);
    key[8] = separate;
    std::lock_guard lock(img.view_lock);
    if (const auto it = img.views.find(key); it != img.views.end()) return it->second;
    VkImageViewUsageCreateInfo usage{VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO};
    VkImageViewCreateInfo info{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    if (format != img.format || img.extended_usage) {
        usage.usage = img.usage & usage_for(format, img.info);
        if (separate) usage.usage &= VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
        info.pNext = &usage;
    }
    info.image = separate ? img.feedback : img.image;
    info.viewType = type;
    info.format = format;
    info.subresourceRange = range;
    if (view.sampled) {
        VkComponentSwizzle components[4];
        for (u32 i = 0; i < 4; ++i)
            if (!nvn::swizzle(view.swizzle[i], components[i])) texture_stop(t, std::format("a texture swizzle of {}", view.swizzle[i]));
        info.components = {components[0], components[1], components[2], components[3]};
    }
    VkImageView created;
    vk_check(vkCreateImageView(vk().device, &info, nullptr, &created), "vkCreateImageView");
    img.views[key] = created;
    vk_lifetime_view_created(created, &img, t);  // run --lifetime-check
    return created;
}

// Some compressed formats (notably BC7) need the device's decoder for diagnostic readback.
bool vk_preview_blit(VkCommandBuffer cb, const VkImageRec& img, u32 level, u32 layer, VkPreviewImage& out) {
    if (img.samples != VK_SAMPLE_COUNT_1_BIT || img.info.depth || img.info.stencil || vk_format_is_integer(img.format)) return false;
    const u32 width = std::max(1u, img.width >> level), height = std::max(1u, img.height >> level);
    const bool hdr = img.format == VK_FORMAT_BC6H_UFLOAT_BLOCK || img.format == VK_FORMAT_BC6H_SFLOAT_BLOCK;
    const VkFormat to = hdr ? VK_FORMAT_R16G16B16A16_SFLOAT : img.info.srgb ? VK_FORMAT_R8G8B8A8_SRGB : VK_FORMAT_R8G8B8A8_UNORM;
    if (!format_supported(img.format, VK_FORMAT_FEATURE_BLIT_SRC_BIT) || !format_supported(to, VK_FORMAT_FEATURE_BLIT_DST_BIT)) return false;
    VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ci.imageType = VK_IMAGE_TYPE_2D;
    ci.format = to;
    ci.extent = {width, height, 1};
    ci.mipLevels = 1;
    ci.arrayLayers = 1;
    ci.samples = VK_SAMPLE_COUNT_1_BIT;
    ci.tiling = VK_IMAGE_TILING_OPTIMAL;
    ci.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    VmaAllocationCreateInfo ai{};
    ai.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
    if (vmaCreateImage(vk().vma, &ci, &ai, &out.image, &out.allocation, nullptr) != VK_SUCCESS) {
        return false;
    }
    VkImageMemoryBarrier2 to_general{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
    to_general.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    to_general.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    to_general.dstAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT | VK_ACCESS_2_MEMORY_READ_BIT;
    to_general.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    to_general.newLayout = VK_IMAGE_LAYOUT_GENERAL;
    to_general.srcQueueFamilyIndex = to_general.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    to_general.image = out.image;
    to_general.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dep.imageMemoryBarrierCount = 1;
    dep.pImageMemoryBarriers = &to_general;
    vkCmdPipelineBarrier2(cb, &dep);
    vk_barrier_all(cb);
    VkImageBlit2 blit{VK_STRUCTURE_TYPE_IMAGE_BLIT_2};
    const bool volume = img.type == VK_IMAGE_TYPE_3D;
    blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, level, volume ? 0u : layer, 1};
    blit.srcOffsets[0].z = volume ? static_cast<s32>(layer) : 0;
    blit.srcOffsets[1] = {static_cast<s32>(width), static_cast<s32>(height), blit.srcOffsets[0].z + 1};
    blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    blit.dstOffsets[1] = {static_cast<s32>(width), static_cast<s32>(height), 1};
    VkBlitImageInfo2 bi{VK_STRUCTURE_TYPE_BLIT_IMAGE_INFO_2};
    bi.srcImage = img.image;
    bi.srcImageLayout = VK_IMAGE_LAYOUT_GENERAL;
    bi.dstImage = out.image;
    bi.dstImageLayout = VK_IMAGE_LAYOUT_GENERAL;
    bi.regionCount = 1;
    bi.pRegions = &blit;
    bi.filter = VK_FILTER_NEAREST;
    vkCmdBlitImage2(cb, &bi);
    out.format = to;
    return true;
}

void vk_preview_release(VkQueueData& q, VkPreviewImage preview) {
    if (preview.image) vk_queue_after(q, q.open_value, [preview] { vmaDestroyImage(vk().vma, preview.image, preview.allocation); });
}

void vk_measurement(const std::string& text) {
    std::lock_guard lock(g_notes_lock);
    g_measurements.push_back(text);
}

void vk_texture_report(JsonWriter& json) {
    json.key("textures").begin_object();
    json.field("images_created", vk_counter(kVcImagesCreated)).field("images_shared_by_address", vk_counter(kVcImagesShared)).field("overlapping_image_pairs", vk_counter(kVcOverlappingImages));
    json.field("attachments_isolated_for_sampling", g_feedback_copies.load(std::memory_order_relaxed));
    json.field("astc_images", vk_counter(kVcAstcImages)).field("astc_blocks_decoded", vk_counter(kVcAstcBlocks)).field("uploads", vk_counter(kVcUploads)).field("upload_bytes", vk_counter(kVcUploadBytes)).field("uploads_skipped_clean", vk_counter(kVcUploadsSkippedClean));
    json.field("needs_prepare_asked", g_needs_prepare_asked.load(std::memory_order_relaxed)).field("needs_prepare_answered_by_remembered_verdict", g_needs_prepare_remembered.load(std::memory_order_relaxed))
        .field("needs_prepare_looked_at_cpu_visible_pool", g_needs_prepare_cpu_visible.load(std::memory_order_relaxed));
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
