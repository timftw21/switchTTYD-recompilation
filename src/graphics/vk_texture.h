#pragma once
// NVN textures as Vulkan images (DESIGN.txt section 4, step 4 M2).
//
// An NVN texture is storage in a memory pool, laid out for the Switch's GPU (block-linear, nvn_texture.cpp). Here it is a VkImage made when the
// texture is first used (a game makes thousands of textures and the first scenes use a few of them) in VK_IMAGE_LAYOUT_GENERAL for good.
//
//  - Textures at the same GPU address with the same shape share one VkImage, so a render target that is later sampled through another texture
//    object sees what was rendered (the registry is keyed by pool, offset, target, size, levels, samples and block shape). Views with another format of the
//    same size class work through the image's mutable format. Other overlapping images exchange their contents through their shared pool bytes.
//  - The contents come from the pool's memory on first use and whenever the memory changed since: a deswizzle compute shader reads the block-linear
//    storage through the pool's buffer address into a device-local linear buffer, and vkCmdCopyBufferToImage moves that into the image, every
//    level, layer and 3D slice. Linear textures copy straight from the pool's buffer. CPU writes to a CPU-visible pool are found with the OS's write
//    watch (vk_resources.h). GPU writes to CPU-visible images are tiled back into their pools, so a later CPU edit preserves all other texels.
//    Device-local images stay on the GPU and store their bytes when another image or buffer needs the same storage.
//  - ASTC (ids 121 to 148 of the driver's format table) is decoded: the GPU has no ASTC, so the image is RGBA8 (sRGB or
//    UNORM) and the upload runs a second compute pass (src/graphics/shaders/astc.comp) from the deswizzled blocks to texels (the CPU
//    reference is astc.h). Transfers of ASTC blocks use the encoded bytes in the pool.
//  - A partial first use must load the pool, even for render targets and depth images. Only a known complete overwrite can skip it.
//
// The NVN format to VkFormat table is built from the NVN enum as the driver's format table orders it, and every entry is checked against the driver's
// own table (bytes per block, bits per channel, sRGB and normalized flags): a mismatch stops the run naming the format.

#include <algorithm>
#include <array>
#include <map>
#include <span>
#include <vector>

#include "graphics/nvn_objects.h"
#include "graphics/render_scale.h"
#include "graphics/vk_device.h"
#include "graphics/vk_queue.h"
#include "graphics/vk_resources.h"

namespace ttyd {

struct VkFormatInfo {
    VkFormat format = VK_FORMAT_UNDEFINED;
    VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT;
    u32 block_width = 1, block_height = 1, bytes = 0;
    bool depth = false, stencil = false, compressed = false, astc = false, srgb = false;
};
// The Vulkan format of an NVN format. False with the reason when the format has no mapping (ASTC answers true with astc set and the RGBA8 format its decoded texels have).
bool vk_format_info(u32 nvn_format, VkFormatInfo& out, std::string& why);
// The Vulkan format of a vertex attribute's NVN format, from the driver's table (its hardware attribute format word); the width of each component for sign extension, in four bytes (UINT uses 32, floating-point formats use zero).
bool vk_vertex_format(u32 nvn_format, VkFormat& out, u32& widths, std::string& why);
bool vk_format_is_integer(VkFormat format);  // an unsigned or signed integer colour format (UINT and SINT): a shader's float inputs and the float texture arrays cannot take it
bool vk_format_is_signed_integer(VkFormat format);  // of those, the SINT ones
const char* vk_integer_format_name(VkFormat format);  // its Vulkan name without the prefix (R8G8B8A8_UINT), for the message that stops a run that samples one

// Every row of the NVN-format table against the driver's own entry: the ids that disagree, each with a reason (the vulkan self-test asserts none do).
std::vector<std::pair<u32, std::string>> vk_format_table_problems();

// The geometry of one level in the guest's block-linear storage and in the linear staging buffer.
struct VkLevelGeometry {
    u32 width = 0, height = 0, depth = 1;  // texels (depth: slices of a 3D texture)
    u32 width_blocks = 0, height_blocks = 0;
    u64 gob_columns = 0, blocks_down = 0;
    u32 gobs_tall = 1, gobs_deep = 1;
    u64 source_offset = 0, source_bytes = 0;  // in the texture's storage, layer 0
    u64 staging_offset = 0;                   // in the staging buffer
    u32 pitch_words = 0, row_words = 0;       // linear row, in 32-bit words
    u64 staging_bytes = 0;                    // every layer of the level
};
struct VkTextureLayout {
    std::vector<VkLevelGeometry> levels;
    u32 layers = 1;
    u64 layer_stride = 0;  // bytes between layers in the guest's storage
    u64 source_bytes = 0;  // layers * layer_stride
    u64 staging_bytes = 0;
};
// Address of one linear or tiled transfer region, in blocks. A volume's slices
// are tiled together (zero layer stride), array layers have independent bases.
struct VkBlockSurface {
    u64 address = 0, layer_stride = 0;
    u32 pitch = 0, x = 0, y = 0, z = 0;
    u32 columns = 0, rows = 0, tall = 0, deep = 0;
};
struct VkBlockCopy {
    VkBlockSurface src, dst;
    u32 width, height, slices, bytes;
    u32 flips = 0;
};
void vk_copy_blocks(VkCommandBuffer cb, const VkBlockCopy& copy);
// Computes the layout of a texture's storage; false (with a reason) for a format without a size in the driver's table. `shape`: NvnTexture::block_shape.
bool vk_texture_layout(u32 target, u32 format, u32 width, u32 height, u32 depth, u32 levels, VkTextureLayout& out, std::string& why, u32 shape = 0);
// How many array layers a target has (cube maps have 6; arrays use the builder's depth, except a 1D array, whose layers are the builder's height: sdk 0x45edd4 to 0x45edf8).
u32 vk_target_layers(u32 target, u32 height, u32 depth);
// Storage coordinates count samples along each axis (sdk 0x45fba4..0x45fc38).
struct SampleGrid { u32 x, y; };
constexpr SampleGrid nvn_sample_grid(u32 samples) {
    return {samples >= 8 ? 4u : samples >= 2 ? 2u : 1u, samples >= 16 ? 4u : samples >= 4 ? 2u : 1u};
}

// A view of part of a texture. Zero counts mean "all".
struct VkViewInfo {
    u32 base_level = 0, level_count = 0;
    u32 base_layer = 0, layer_count = 0;
    u32 format = 0;  // an NVN format that overrides the texture's (0: its own)
    bool attachment = false;  // a view to render into: 2D or 2D array whatever the texture's target
    // A view a shader reads (sampled = true): the dimension is the NVN target `target` (~0: the texture's own: 1D 0, 2D 1, 3D 2, 1D array 3, 2D array 4, cube 8, cube array 9), the
    // aspect of a depth-stencil format is `ds_mode` (0 depth, 1 stencil), and the four components are read through `swizzle` (NVN's 0 zero, 1 one, 2 to 5 R, G, B, A).
    bool sampled = false;
    u32 target = ~0u;
    u32 ds_mode = 0;
    u32 swizzle[4] = {2, 3, 4, 5};
};

struct VkImageRec {
    VkImage image = VK_NULL_HANDLE;
    VmaAllocation allocation = nullptr;
    // A draw that also samples an attachment renders to this independent image. Both live until the last use of the texture retires.
    VkImage feedback = VK_NULL_HANDLE;
    VmaAllocation feedback_allocation = nullptr;
    VkImageSubresourceLayers feedback_contents{};  // last range copied in either direction, invalidated by any other write
    // Copy engines address the individual samples in a 2D grid (sdk 0x45fba4).
    u32 samples_x = 1, samples_y = 1;
    struct SampleGrid {
        VkImage image = VK_NULL_HANDLE;
        VmaAllocation allocation = nullptr;
        VkImageView grid_view = VK_NULL_HANDLE, ms_view = VK_NULL_HANDLE;
        VkDescriptorPool pool = VK_NULL_HANDLE;
        VkDescriptorSet set = VK_NULL_HANDLE;
        struct Plane {
            VkImageView depth = VK_NULL_HANDLE, stencil = VK_NULL_HANDLE;
            VkDescriptorSet sampled = VK_NULL_HANDLE;
            std::vector<VkImageView> layers;
        } planes[2];  // expanded, multisample
    } grid;
    // A display or diagnostic picture has one value per pixel. Never use
    // this image as the source of an NVN transfer of individual samples.
    struct ResolvedImage {
        VkImage image = VK_NULL_HANDLE;
        VmaAllocation allocation = nullptr;
        VkImageView source = VK_NULL_HANDLE, target = VK_NULL_HANDLE;
    } resolved;
    VkFormat format = VK_FORMAT_UNDEFINED;
    VkFormatInfo info;
    VkImageUsageFlags usage = 0;
    bool extended_usage = false;  // `usage` has the storage use of the UNORM form of an sRGB format that has none itself
    u32 nvn_format = 0;
    VkImageType type = VK_IMAGE_TYPE_2D;
    // The size of the VkImage: with the internal-resolution enhancement (vk_resolution_scale) a texture the game uses as a screen-sized render target is `scale` times its NVN size in each
    // direction (vk_screen_target decides: 1 to 4; always 1 with the enhancement off). Everything of the game's, the NVN texture's size, its regions, its block-linear `layout` and its
    // level sizes, stays in the game's units.
    u32 width = 1, height = 1, depth = 1, levels = 1, layers = 1;
    RenderScale scale;
    VkOffset3D scaled_offset(VkOffset3D p, u32 level) const {
        // Vulkan halves the allocated image at each mip. Map the far edge of the
        // guest level to the far edge of that mip even when the roundings differ.
        auto edge = [&](s32 x, u32 logical, u32 physical) -> s32 {
            if (x == static_cast<s32>(std::max(1u, logical >> level))) return static_cast<s32>(std::max(1u, physical >> level));
            return static_cast<s32>(scale.edge(x));
        };
        return {edge(p.x, nvn_width, width), edge(p.y, nvn_height, height), p.z};
    }
    u32 nvn_width = 1, nvn_height = 1;  // the NVN texture's size (width = nvn_width * scale): what the game's regions, viewports, scissors and clears are measured in; level l is max(nvn_width >> l, 1)
    u64 bytes = 0;                  // the allocation's size (a scaled image's share of the video memory)
    VkSampleCountFlagBits samples = VK_SAMPLE_COUNT_1_BIT;
    bool packed_depth() const { return nvn_format == 51 || (info.depth && info.stencil); }
    bool cube = false;
    bool initialized = false;       // layout set and contents defined (cleared or uploaded)
    bool uploaded = false, rendered = false;
    VkQueueData* pending_store = nullptr;  // last writer of a device-local image whose backing storage has not been refreshed
    bool overlapping = false;
    u64 uploaded_version = 0;       // the write version the last upload was taken at
    VkTextureLayout layout;
    GpuUse use;
    std::mutex view_lock;
    std::map<std::array<u32, 10>, VkImageView> views;  // by base level, level count, base layer, layer count, view type, format, aspect and the swizzle
    std::vector<NvnTexture*> users;
    std::string key_text;
};

struct VkTexData {
    NvnTexture* texture = nullptr;
    VkImageRec* image = nullptr;  // made on first use
    // The epoch (vk_texture_state_epoch) at which vk_texture_needs_prepare last found nothing to record for a texture in a device-local pool; 0: no such verdict (epochs start at 1).
    std::atomic<u64> clean_epoch{0};
};

void vk_texture_init();
// Current internal resolution. The render task replaces the backing images after all queues and the display have released them.
RenderScale vk_resolution_scale();
void vk_resize_targets(RenderScale scale);

// Which textures the internal-resolution enhancement scales, decided once when an image is made, from the texture's own fields only (a pure function of them). It is the rule (d) of the
// texture survey (scratchpad r1/survey.md section 3.3) without its first-use condition: a texture the GPU draws into or computes (flags COMPRESSIBLE 0x8, which no asset has, or DISPLAY
// 0x1, the window's), 2D (target 1), one sample, not pitch-linear, a float, normalized or depth format (no integer, block-compressed or ASTC), at least 64 wide and 16:9 within a texel
// (|16 h - 9 w| <= 16): the screen-sized render targets, the G-buffer, the lighting images, the half-resolution bloom chain and the window textures, and none of the square shadow maps,
// probes, blur chains and dummies (all 256, 128, 64, 32 or 8 texels square), nor the 100 by 57 integer tile grid. The four transition masks (1600 by 900 R8 and 800 by 450 RG8, flags
// 0xc) are in the set: the CPU fills them through CopyBufferToTexture, which goes through a 1x image (vk_texture_buffer_copy).
bool vk_screen_target(const NvnTexture& texture, const VkFormatInfo& info);
// The buffer always uses the NVN size and packing, including for scaled targets and the floating-point diagnostic.
void vk_texture_buffer_copy(VkQueueData& q, VkImageRec& img, VkBuffer buffer, VkDeviceAddress address, std::span<const VkBufferImageCopy2> regions, bool upload);
void vk_texture_written(VkQueueData& q, NvnTexture& texture, bool from_feedback = false);
bool vk_texture_overlaps(const VkBufferRange& range, u64 size);
void vk_texture_sync_buffer(VkQueueData& q, const VkBufferRange& range, u64 size, const VkImageRec* exclude = nullptr);
// What the report's resolution_scale object counts.
struct VkScaleStats {
    std::atomic<u64> images_created{0}, images_live{0}, bytes_live{0}, bytes_peak{0};  // scaled images (and their allocations)
    std::atomic<u64> transfers_up{0}, transfers_down{0};                               // memory -> 1x image -> scaled image, and the way back
    std::atomic<u64> scratch_images{0}, scratch_bytes{0}, scratch_reused{0};
    std::atomic<u64> scaled_dispatches{0}, sub_dispatches{0};                          // dispatches that wrote scaled images, and the N * N repetitions they ran as
    std::atomic<u64> scaled_passes{0};                                                 // rendering scopes into scaled attachments
};
VkScaleStats& vk_scale_stats();
// The resolution_scale object of the run report (vulkan_backend).
void vk_resolution_scale_report(JsonWriter& json);

VkTexData* vk_texture_attach(NvnTexture& texture);
void vk_texture_detach(NvnTexture& texture);

enum class VkTexUse { Source, Dest, RenderTarget };
// The texture's image, made now when it does not exist yet (stops the run for a texture it cannot represent).
VkImageRec& vk_texture_image(NvnTexture& texture);
// Single-sample images pass through. Multisample images are expanded before a transfer
// and reassembled after a write. Both operations preserve all channels bit for bit.
VkImage vk_texture_expand_samples(VkQueueData& q, VkImageRec& image, bool preserve);
VkImage vk_texture_resolve_picture(VkCommandBuffer cb, VkImageRec& image);
void vk_texture_commit_samples(VkQueueData& q, VkImageRec& image);
// vkCmdBlitImage2 operates on image formats directly. A view with a different
// format needs single-sample storage in that format for the blit's duration.
VkImage vk_texture_blit_scratch(VkQueueData& queue, const VkImageRec& image, VkFormat format, bool destination);
void vk_texture_destroy_scratch(VkQueueData& queue);
void vk_texture_release_queue(VkQueueData& queue);
// Records into the queue's open command buffer (rendering must not be active): the layout and the upload the use needs. `overwrites_all`
// says the use replaces the whole image, so nothing needs to be uploaded first.
void vk_texture_prepare(Context& c, VkQueueData& queue, NvnTexture& texture, VkTexUse use, bool overwrites_all);
struct VkPreviewImage {
    VkImage image = VK_NULL_HANDLE;
    VmaAllocation allocation = nullptr;
    VkFormat format = VK_FORMAT_UNDEFINED;
};
bool vk_preview_blit(VkCommandBuffer cb, const VkImageRec& img, u32 level, u32 layer, VkPreviewImage& out);
void vk_preview_release(VkQueueData& q, VkPreviewImage preview);

VkImageView vk_texture_view(NvnTexture& texture, const VkViewInfo& view, bool separate = false);
bool vk_feedback_copy(VkCommandBuffer cb, NvnTexture& texture, const VkViewInfo& view, bool commit);
VkImageSubresourceRange vk_texture_range(NvnTexture& texture, const VkViewInfo& view);
// The index of the view type a sampled view of the texture has in the global descriptor set (shader_translate.h: 0 1D, 1 2D, 2 2D array, 3 3D, 4 cube, 5 cube array).
u32 vk_texture_view_class(NvnTexture& texture, const VkViewInfo& view);
// Whether a use of the texture records anything (its layout or an upload): the draw ends its render pass only when one does. For a texture in a device-local pool a
// "no" is remembered and answered again without looking at the image, the pool or its page versions until a prepare changes an image's state or a GPU write lands in a pool (see the
// comment at the definition); a texture in a CPU-visible pool is looked at every time, because the CPU can write it at any moment and only the OS's write watch says so.
bool vk_texture_needs_prepare(NvnTexture& texture, VkTexUse use);
// For a caller that answered `n` asks of vk_texture_needs_prepare itself, from the remembered verdict (a texture's VkTexData::clean_epoch is the epoch now): the report's counts.
void vk_texture_needs_prepare_answered(u64 n);

void vk_texture_report(JsonWriter& json);
// A measurement the self-test took (the cost of a write-watch check, VRAM in use), kept for the run report: a passed check prints no detail.
void vk_measurement(const std::string& text);

}  // namespace ttyd
