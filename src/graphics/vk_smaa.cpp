#include "graphics/vk_smaa.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstring>
#include <format>
#include <mutex>
#include <print>
#include <string>
#include <unordered_set>

#include "graphics/nvn.h"
#include "graphics/nvn_internal.h"
#include "graphics/shader_census.h"
#include "graphics/vk_device.h"
#include "graphics/vk_draw.h"
#include "graphics/vk_queue.h"
#include "graphics/vk_resources.h"
#include "graphics/vk_shaders.h"
#include "graphics/vk_state.h"
#include "graphics/vk_texture.h"

// SMAA's lookup textures as the reference ships them (third_party/smaa: AreaTex RG8 160x560, SearchTex R8 64x16, row 0 first).
#include "AreaTex.h"
#include "SearchTex.h"

namespace ttyd {

namespace {

const u32 kEdgesSpirv[] =
#include "smaa_edges.comp.spv.inc"
    ;
const u32 kWeightsSpirv[] =
#include "smaa_weights.comp.spv.inc"
    ;
const u32 kWeightsDiagSpirv[] =
#include "smaa_weights_diag.comp.spv.inc"
    ;
const u32 kBlendSpirv[] =
#include "smaa_blend.comp.spv.inc"
    ;

struct SmaaPush {  // src/graphics/shaders/smaa_common.glsl
    float metrics[4];
    float threshold;
    s32 max_search_steps, max_search_steps_diag, color_edges;
};
static_assert(sizeof(SmaaPush) == 32);

struct Preset {
    float threshold;
    s32 steps, diag_steps;
    bool diagonals, color_edges;
};
Preset preset_of(AntiAliasing mode) {  // SMAA.hlsl's SMAA_PRESET_* (vk_smaa.h)
    switch (mode) {
        case AntiAliasing::SmaaLow: return {0.15f, 4, 8, false, false};
        case AntiAliasing::SmaaMedium: return {0.1f, 8, 8, false, false};
        case AntiAliasing::SmaaHigh: return {0.1f, 16, 8, true, true};
        default: return {0.05f, 32, 16, true, true};
    }
}

struct Pass {
    VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
};

struct OwnedImage {
    VkImage image = VK_NULL_HANDLE;
    VmaAllocation allocation = nullptr;
    VkImageView view = VK_NULL_HANDLE;
};

// The descriptor sets of one replaced draw. Each is written again at its next use, after the GPU is past the command buffer that used it last.
constexpr u32 kFrames = 4;
struct Frame {
    VkDescriptorSet edges = VK_NULL_HANDLE, weights = VK_NULL_HANDLE, blend = VK_NULL_HANDLE;
    VkQueueData* queue = nullptr;
    u64 value = 0;  // the queue's timeline value of the command buffer that used them last (0: none)
};

struct Smaa {
    std::mutex lock;  // one replaced draw at a time, whichever queue records it
    bool ready = false;
    std::string unavailable;                 // why SMAA cannot run on this device (the game's FXAA stays)
    std::unordered_set<std::string> stages;  // the game's FXAA pixel stages, by hash
    std::string stages_note;                 // why none were found, when none were
    Pass edges, weights, weights_diag, blend;
    VkSampler linear = VK_NULL_HANDLE, nearest = VK_NULL_HANDLE;
    OwnedImage area, search;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    std::array<Frame, kFrames> frames;
    u32 next_frame = 0;
    VkFormat edges_format = VK_FORMAT_R8G8_UNORM;
    // the images of the picture's size and format: the edges, the weights, and the result the copy takes over the picture
    u32 width = 0, height = 0;
    VkFormat format = VK_FORMAT_UNDEFINED;
    OwnedImage edges_image, weights_image, out_image;
} g;

std::atomic<AntiAliasing> g_mode{AntiAliasing::GameFxaa};

struct Counters {
    std::atomic<u64> seen{0}, kept{0}, skipped{0}, replaced{0};
    std::atomic<u64> partial_viewport{0}, incompatible{0}, unsupported_format{0}, unavailable{0};
    std::atomic<u64> resized{0}, waits{0};
    std::atomic<u32> last_width{0}, last_height{0};
    std::atomic<u32> last_format{0};
} g_count;

void bump(std::atomic<u64>& counter) { counter.fetch_add(1, std::memory_order_relaxed); }

OwnedImage make_image(VkFormat format, u32 width, u32 height, VkImageUsageFlags usage, const char* what) {
    VkContext& v = vk();
    OwnedImage o;
    VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ci.imageType = VK_IMAGE_TYPE_2D;
    ci.format = format;
    ci.extent = {width, height, 1};
    ci.mipLevels = 1;
    ci.arrayLayers = 1;
    ci.samples = VK_SAMPLE_COUNT_1_BIT;
    ci.tiling = VK_IMAGE_TILING_OPTIMAL;
    ci.usage = usage;
    ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    VmaAllocationCreateInfo alloc{};
    alloc.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
    vk_check(vmaCreateImage(v.vma, &ci, &alloc, &o.image, &o.allocation, nullptr), what);
    VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vi.image = o.image;
    vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vi.format = format;
    vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vk_check(vkCreateImageView(v.device, &vi, nullptr, &o.view), what);
    return o;
}

void destroy_image(OwnedImage& o) {
    VkContext& v = vk();
    if (o.view) vkDestroyImageView(v.device, o.view, nullptr);
    if (o.image) vmaDestroyImage(v.vma, o.image, o.allocation);
    o = {};
}

// The image's whole level 0 from UNDEFINED to GENERAL, where the back end keeps every image.
void to_general(VkCommandBuffer cb, VkImage image) {
    VkImageMemoryBarrier2 b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
    b.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    b.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    b.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
    b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = image;
    b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    VkDependencyInfo d{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    d.imageMemoryBarrierCount = 1;
    d.pImageMemoryBarriers = &b;
    vkCmdPipelineBarrier2(cb, &d);
}

Pass make_pass(const u32* spirv, size_t bytes, std::initializer_list<VkDescriptorType> bindings, const Pass* share_layout) {
    VkContext& v = vk();
    Pass p;
    if (share_layout) {
        p.set_layout = share_layout->set_layout;
        p.layout = share_layout->layout;
    } else {
        std::vector<VkDescriptorSetLayoutBinding> list;
        for (const VkDescriptorType type : bindings) list.push_back({static_cast<u32>(list.size()), type, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr});
        VkDescriptorSetLayoutCreateInfo sl{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        sl.bindingCount = static_cast<u32>(list.size());
        sl.pBindings = list.data();
        vk_check(vkCreateDescriptorSetLayout(v.device, &sl, nullptr, &p.set_layout), "vkCreateDescriptorSetLayout (SMAA)");
        const VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(SmaaPush)};
        VkPipelineLayoutCreateInfo pl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        pl.setLayoutCount = 1;
        pl.pSetLayouts = &p.set_layout;
        pl.pushConstantRangeCount = 1;
        pl.pPushConstantRanges = &range;
        vk_check(vkCreatePipelineLayout(v.device, &pl, nullptr, &p.layout), "vkCreatePipelineLayout (SMAA)");
    }
    VkShaderModuleCreateInfo mi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    mi.codeSize = bytes;
    mi.pCode = spirv;
    VkShaderModule module;
    vk_check(vkCreateShaderModule(v.device, &mi, nullptr, &module), "vkCreateShaderModule (SMAA)");
    VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    ci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, module, "main", nullptr};
    ci.layout = p.layout;
    vk_check(vkCreateComputePipelines(v.device, VK_NULL_HANDLE, 1, &ci, nullptr, &p.pipeline), "vkCreateComputePipelines (SMAA)");
    vkDestroyShaderModule(v.device, module, nullptr);
    return p;
}

VkSampler make_sampler(VkFilter filter) {
    VkSamplerCreateInfo si{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    si.magFilter = si.minFilter = filter;
    si.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    si.addressModeU = si.addressModeV = si.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    si.maxLod = 0.0f;
    VkSampler s;
    vk_check(vkCreateSampler(vk().device, &si, nullptr, &s), "vkCreateSampler (SMAA)");
    return s;
}

// A lookup texture from the reference's bytes (tightly packed rows, row 0 first), uploaded once and left in GENERAL.
OwnedImage upload_lookup(VkFormat format, u32 width, u32 height, const unsigned char* bytes, size_t size, const char* what) {
    OwnedImage o = make_image(format, width, height, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, what);
    VkOwnedBuffer staging = vk_create_buffer(size, VkBufferKind::Staging);
    std::memcpy(staging.mapped, bytes, size);
    vk_immediate([&](VkCommandBuffer cb) {
        to_general(cb, o.image);
        VkBufferImageCopy region{};
        region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        region.imageExtent = {width, height, 1};
        vkCmdCopyBufferToImage(cb, staging.buffer, o.image, VK_IMAGE_LAYOUT_GENERAL, 1, &region);
        vk_barrier_all(cb);
    });
    vk_destroy_buffer(staging);
    return o;
}

bool storage_ok(VkFormat format) {
    VkFormatProperties props;
    vkGetPhysicalDeviceFormatProperties(vk().physical, format, &props);
    return (props.optimalTilingFeatures & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT) != 0;
}

bool is_srgb(VkFormat format) {
    switch (format) {
        case VK_FORMAT_R8G8B8A8_SRGB: case VK_FORMAT_B8G8R8A8_SRGB: case VK_FORMAT_A8B8G8R8_SRGB_PACK32: case VK_FORMAT_R8G8B8_SRGB: case VK_FORMAT_B8G8R8_SRGB: return true;
        default: return false;
    }
}

// The edges, weights and result images for a picture of this size and format, made again when either changes (the old ones go once the GPU is past the open command buffer).
void ensure_images(VkQueueData& q, u32 width, u32 height, VkFormat format) {
    if (g.width == width && g.height == height && g.format == format) return;
    if (g.edges_image.image) {
        // (a use recorded on another queue is waited for here: the destruction below follows this queue only)
        for (const Frame& f : g.frames)
            if (f.queue && f.queue != &q && f.value) vk_queue_wait(*f.queue, f.value);
        OwnedImage edges = g.edges_image, weights = g.weights_image, out = g.out_image;
        vk_queue_after(q, vk_queue_open_value(q), [edges, weights, out]() mutable {
            destroy_image(edges);
            destroy_image(weights);
            destroy_image(out);
        });
    }
    g.edges_image = make_image(g.edges_format, width, height, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, "vmaCreateImage (SMAA edges)");
    g.weights_image = make_image(VK_FORMAT_R8G8B8A8_UNORM, width, height, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, "vmaCreateImage (SMAA weights)");
    g.out_image = make_image(format, width, height, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, "vmaCreateImage (SMAA result)");
    VkCommandBuffer cb = vk_queue_cb(q);
    for (const VkImage image : {g.edges_image.image, g.weights_image.image, g.out_image.image}) to_general(cb, image);
    g.width = width;
    g.height = height;
    g.format = format;
    bump(g_count.resized);
}

void write_sets(const Frame& f, VkImageView picture, VkImageView edges, VkImageView weights, VkImageView out) {
    const VkDescriptorImageInfo picture_info{g.linear, picture, VK_IMAGE_LAYOUT_GENERAL};
    const VkDescriptorImageInfo edges_store{VK_NULL_HANDLE, edges, VK_IMAGE_LAYOUT_GENERAL};
    const VkDescriptorImageInfo edges_read{g.linear, edges, VK_IMAGE_LAYOUT_GENERAL};
    const VkDescriptorImageInfo area_read{g.linear, g.area.view, VK_IMAGE_LAYOUT_GENERAL};
    const VkDescriptorImageInfo search_read{g.nearest, g.search.view, VK_IMAGE_LAYOUT_GENERAL};
    const VkDescriptorImageInfo weights_store{VK_NULL_HANDLE, weights, VK_IMAGE_LAYOUT_GENERAL};
    const VkDescriptorImageInfo weights_read{g.linear, weights, VK_IMAGE_LAYOUT_GENERAL};
    const VkDescriptorImageInfo out_store{VK_NULL_HANDLE, out, VK_IMAGE_LAYOUT_GENERAL};
    const auto write = [](VkDescriptorSet set, u32 binding, VkDescriptorType type, const VkDescriptorImageInfo* info) {
        VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        w.dstSet = set;
        w.dstBinding = binding;
        w.descriptorCount = 1;
        w.descriptorType = type;
        w.pImageInfo = info;
        return w;
    };
    constexpr VkDescriptorType kSampled = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, kStorage = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    const VkWriteDescriptorSet writes[] = {
        write(f.edges, 0, kSampled, &picture_info),   write(f.edges, 1, kStorage, &edges_store),
        write(f.weights, 0, kSampled, &edges_read),   write(f.weights, 1, kSampled, &area_read),   write(f.weights, 2, kSampled, &search_read), write(f.weights, 3, kStorage, &weights_store),
        write(f.blend, 0, kSampled, &picture_info),   write(f.blend, 1, kSampled, &weights_read),  write(f.blend, 2, kStorage, &out_store),
    };
    vkUpdateDescriptorSets(vk().device, static_cast<u32>(std::size(writes)), writes, 0, nullptr);
}

void dispatch(VkCommandBuffer cb, const Pass& pass, VkDescriptorSet set, const SmaaPush& push, u32 width, u32 height) {
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pass.pipeline);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pass.layout, 0, 1, &set, 0, nullptr);
    vkCmdPushConstants(cb, pass.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof push, &push);
    vkCmdDispatch(cb, (width + 7) / 8, (height + 7) / 8, 1);
    vk_barrier_all(cb);
}

}  // namespace

void vk_smaa_start(const NvnOptions& options) {
    std::lock_guard lock(g.lock);
    g_mode.store(options.anti_aliasing, std::memory_order_relaxed);
    if (!options.selftest && !options.shader_files.empty()) {
        try {
            for (std::string& hash : shader_file_sampling_pixel_stages(options.shader_files, options.romfs_root, "shaders/aa.bfsha.zst")) g.stages.insert(std::move(hash));
            if (g.stages.empty()) g.stages_note = "shaders/aa.bfsha has no pixel stage that samples a texture: the game's FXAA is not known, and every draw is the game's";
        } catch (const std::exception& e) {
            g.stages_note = std::format("the game's FXAA stages could not be read ({}): every draw is the game's", e.what());
        }
    }
    // the device's part: what the passes need, then the passes and the lookup textures
    if (!storage_ok(VK_FORMAT_R8G8B8A8_UNORM)) {
        g.unavailable = "the device cannot store to an RGBA8 image";
        return;
    }
    g.edges_format = storage_ok(VK_FORMAT_R8G8_UNORM) ? VK_FORMAT_R8G8_UNORM : VK_FORMAT_R8G8B8A8_UNORM;
    constexpr VkDescriptorType kSampled = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, kStorage = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    g.edges = make_pass(kEdgesSpirv, sizeof kEdgesSpirv, {kSampled, kStorage}, nullptr);
    g.weights = make_pass(kWeightsSpirv, sizeof kWeightsSpirv, {kSampled, kSampled, kSampled, kStorage}, nullptr);
    g.weights_diag = make_pass(kWeightsDiagSpirv, sizeof kWeightsDiagSpirv, {}, &g.weights);
    g.blend = make_pass(kBlendSpirv, sizeof kBlendSpirv, {kSampled, kSampled, kStorage}, nullptr);
    g.linear = make_sampler(VK_FILTER_LINEAR);
    g.nearest = make_sampler(VK_FILTER_NEAREST);
    g.area = upload_lookup(VK_FORMAT_R8G8_UNORM, AREATEX_WIDTH, AREATEX_HEIGHT, areaTexBytes, sizeof areaTexBytes, "SMAA area texture");
    g.search = upload_lookup(VK_FORMAT_R8_UNORM, SEARCHTEX_WIDTH, SEARCHTEX_HEIGHT, searchTexBytes, sizeof searchTexBytes, "SMAA search texture");
    const VkDescriptorPoolSize sizes[] = {{kSampled, kFrames * 6}, {kStorage, kFrames * 3}};
    VkDescriptorPoolCreateInfo pi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pi.maxSets = kFrames * 3;
    pi.poolSizeCount = 2;
    pi.pPoolSizes = sizes;
    vk_check(vkCreateDescriptorPool(vk().device, &pi, nullptr, &g.pool), "vkCreateDescriptorPool (SMAA)");
    for (Frame& f : g.frames) {
        const VkDescriptorSetLayout layouts[3] = {g.edges.set_layout, g.weights.set_layout, g.blend.set_layout};
        VkDescriptorSet sets[3];
        VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        ai.descriptorPool = g.pool;
        ai.descriptorSetCount = 3;
        ai.pSetLayouts = layouts;
        vk_check(vkAllocateDescriptorSets(vk().device, &ai, sets), "vkAllocateDescriptorSets (SMAA)");
        f.edges = sets[0];
        f.weights = sets[1];
        f.blend = sets[2];
    }
    g.ready = true;
}

void vk_set_anti_aliasing(AntiAliasing mode) { g_mode.store(mode, std::memory_order_relaxed); }
AntiAliasing vk_anti_aliasing() { return g_mode.load(std::memory_order_relaxed); }

bool vk_smaa_take_draw(Context& c, VkQueueData& q, const ShaderRow& pixel, u32 vertices, u32 instances) {
    u8 known = pixel.game_anti_aliasing.load(std::memory_order_relaxed);
    if (known == 0) {
        known = g.stages.contains(pixel.hash) ? 1 : 2;  // g.stages is written once, at the start
        pixel.game_anti_aliasing.store(known, std::memory_order_relaxed);
    }
    if (known != 1 || vertices != 3 || instances != 1) return false;  // the game's pass is one full-screen triangle
    bump(g_count.seen);
    const AntiAliasing mode = g_mode.load(std::memory_order_relaxed);
    if (mode == AntiAliasing::GameFxaa) {
        bump(g_count.kept);
        return false;
    }
    RecordState& r = *q.record;
    if (r.colors.empty() || !r.colors[0].texture) return false;
    const Target target = r.colors[0];
    VkImageRec& img = vk_texture_image(*target.texture);
    const u32 level = target.view.base_level;
    const u32 width = std::max(img.width >> level, 1u), height = std::max(img.height >> level, 1u);
    g_count.last_width.store(width, std::memory_order_relaxed);
    g_count.last_height.store(height, std::memory_order_relaxed);
    g_count.last_format.store(static_cast<u32>(img.format), std::memory_order_relaxed);
    // SMAA works on the whole picture: a pass that covers less of its target (a viewport inside it) stays the game's
    const DrawState& d = r.draw;
    const float nw = static_cast<float>(std::max(img.nvn_width >> level, 1u)), nh = static_cast<float>(std::max(img.nvn_height >> level, 1u));
    const s32* sc = d.scissor[0];
    const u32 alpha = (d.color_state >> 24) & 15;
    if (d.viewport_count != 1 || (d.channel_mask & 15) != 15 || (d.color_state & 0x100) || ((d.color_state >> 16) & 255) != 3 ||
        (alpha != 0 && alpha != 8) || (d.depth_stencil[0] & 5) || d.rasterizer_discard || !(d.sample_mask & 1) ||
        sc[0] > 0 || sc[1] > 0 || s64{sc[0]} + sc[2] < nw || s64{sc[1]} + sc[3] < nh || !vk_draw_samples_target(q, pixel)) {
        bump(g_count.incompatible);
        return false;
    }
    if (d.viewport_set) {
        const float* vp = d.viewport[0];
        const float x0 = std::min(vp[0], vp[0] + vp[2]), x1 = std::max(vp[0], vp[0] + vp[2]), y0 = std::min(vp[1], vp[1] + vp[3]), y1 = std::max(vp[1], vp[1] + vp[3]);
        if (x0 > 0.5f || y0 > 0.5f || x1 < nw - 0.5f || y1 < nh - 0.5f) {
            bump(g_count.partial_viewport);
            return false;
        }
    }
    if (mode == AntiAliasing::Off) {
        bump(g_count.skipped);
        return true;
    }
    std::lock_guard lock(g.lock);
    if (!g.ready) {
        bump(g_count.unavailable);
        return false;
    }
    if (is_srgb(img.format) || !storage_ok(img.format) || vk_format_is_integer(img.format) || img.samples != VK_SAMPLE_COUNT_1_BIT) {
        bump(g_count.unsupported_format);
        return false;
    }
    // the descriptor sets of the oldest use, once the GPU is past it (the open command buffer is submitted first when it is the one)
    Frame& f = g.frames[g.next_frame];
    g.next_frame = (g.next_frame + 1) % kFrames;
    if (f.queue && f.value) {
        if (f.queue == &q && f.value == vk_queue_open_value(q)) vk_queue_flush(q);
        vk_queue_wait(*f.queue, f.value);
        bump(g_count.waits);
    }
    vk_end_rendering(q);
    vk_texture_prepare(c, q, *target.texture, VkTexUse::RenderTarget, false);  // the image exists and has contents; its use is noted against the open command buffer
    VkViewInfo view = target.view;  // the picture's level and layer, read as a 2D texture
    view.attachment = false;
    view.sampled = true;
    view.target = 1;
    view.level_count = 1;
    view.layer_count = 1;
    for (u32 i = 0; i < 4; ++i) view.swizzle[i] = 2 + i;
    const VkImageView picture = vk_texture_view(*target.texture, view);
    ensure_images(q, width, height, img.format);
    write_sets(f, picture, g.edges_image.view, g.weights_image.view, g.out_image.view);

    const Preset preset = preset_of(mode);
    SmaaPush push{};
    push.metrics[0] = 1.0f / static_cast<float>(width);
    push.metrics[1] = 1.0f / static_cast<float>(height);
    push.metrics[2] = static_cast<float>(width);
    push.metrics[3] = static_cast<float>(height);
    push.threshold = preset.threshold;
    push.max_search_steps = preset.steps;
    push.max_search_steps_diag = preset.diag_steps;
    push.color_edges = preset.color_edges ? 1 : 0;
    VkCommandBuffer cb = vk_queue_cb(q);
    vk_barrier_all(cb);  // the game's drawing of the picture, before the passes read it
    dispatch(cb, g.edges, f.edges, push, width, height);
    dispatch(cb, preset.diagonals ? g.weights_diag : g.weights, f.weights, push, width, height);
    dispatch(cb, g.blend, f.blend, push, width, height);
    VkImageCopy copy{};
    copy.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    copy.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, level, target.view.base_layer, 1};
    copy.extent = {width, height, 1};
    vkCmdCopyImage(cb, g.out_image.image, VK_IMAGE_LAYOUT_GENERAL, img.image, VK_IMAGE_LAYOUT_GENERAL, 1, &copy);
    vk_barrier_all(cb);
    vk_texture_written(q, *target.texture);
    vk_draw_foreign_push();  // the draws push theirs again (vk_draw.h)
    f.queue = &q;
    f.value = vk_queue_open_value(q);
    bump(g_count.replaced);
    return true;
}

bool vk_smaa_selftest(std::string& detail) {
    std::lock_guard lock(g.lock);
    if (!g.ready) {
        detail = g.unavailable.empty() ? "SMAA did not start" : g.unavailable;
        return false;
    }
    // A 64x64 picture, black before a line of slope 1/8 and white past it (a staircase of 8-texel steps), along x and then along y, through the High preset. SMAA's result is held
    // to each texel's exact coverage: no texel more than four from the line changes, most columns get a blended texel, and the error against the coverage falls by more than half.
    constexpr u32 kSize = 64;
    constexpr VkDeviceSize kBytes = kSize * kSize * 4;
    VkContext& v = vk();
    bool ok = true;
    for (const bool along_y : {false, true}) {
        // texel (x, y): `along` runs with the line, `across` crosses it; the line is across = 20 + along / 8
        const auto line = [](double along) { return 20.0 + along / 8.0; };
        const auto coverage = [&](u32 along, u32 across) {
            double sum = 0;
            for (int i = 0; i < 64; ++i) sum += std::clamp(across + 1.0 - line(along + (i + 0.5) / 64.0), 0.0, 1.0);
            return sum / 64.0;
        };
        std::vector<u8> picture(kBytes);
        for (u32 y = 0; y < kSize; ++y)
            for (u32 x = 0; x < kSize; ++x) {
                const u32 along = along_y ? y : x, across = along_y ? x : y;
                const u8 value = across + 0.5 > line(along + 0.5) ? 255 : 0;
                u8* texel = &picture[(y * kSize + x) * 4];
                texel[0] = texel[1] = texel[2] = value;
                texel[3] = 255;
            }
        OwnedImage source = make_image(VK_FORMAT_R8G8B8A8_UNORM, kSize, kSize, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, "vmaCreateImage (SMAA self-test)");
        OwnedImage edges = make_image(g.edges_format, kSize, kSize, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, "vmaCreateImage (SMAA self-test)");
        OwnedImage weights = make_image(VK_FORMAT_R8G8B8A8_UNORM, kSize, kSize, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, "vmaCreateImage (SMAA self-test)");
        OwnedImage out = make_image(VK_FORMAT_R8G8B8A8_UNORM, kSize, kSize, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, "vmaCreateImage (SMAA self-test)");
        VkOwnedBuffer upload = vk_create_buffer(kBytes, VkBufferKind::Staging), readback = vk_create_buffer(kBytes, VkBufferKind::Readback);
        std::memcpy(upload.mapped, picture.data(), kBytes);
        const Frame& f = g.frames[0];  // a self-test has no game draws: the first frame's sets are free
        write_sets(f, source.view, edges.view, weights.view, out.view);
        const Preset preset = preset_of(AntiAliasing::SmaaHigh);
        SmaaPush push{};
        push.metrics[0] = push.metrics[1] = 1.0f / kSize;
        push.metrics[2] = push.metrics[3] = static_cast<float>(kSize);
        push.threshold = preset.threshold;
        push.max_search_steps = preset.steps;
        push.max_search_steps_diag = preset.diag_steps;
        push.color_edges = 1;
        vk_immediate([&](VkCommandBuffer cb) {
            for (const VkImage image : {source.image, edges.image, weights.image, out.image}) to_general(cb, image);
            VkBufferImageCopy region{};
            region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            region.imageExtent = {kSize, kSize, 1};
            vkCmdCopyBufferToImage(cb, upload.buffer, source.image, VK_IMAGE_LAYOUT_GENERAL, 1, &region);
            vk_barrier_all(cb);
            dispatch(cb, g.edges, f.edges, push, kSize, kSize);
            dispatch(cb, g.weights_diag, f.weights, push, kSize, kSize);
            dispatch(cb, g.blend, f.blend, push, kSize, kSize);
            vkCmdCopyImageToBuffer(cb, out.image, VK_IMAGE_LAYOUT_GENERAL, readback.buffer, 1, &region);
            vk_barrier_all(cb);
        });
        vmaInvalidateAllocation(v.vma, readback.allocation, 0, VK_WHOLE_SIZE);
        const u8* result = static_cast<const u8*>(readback.mapped);
        double aliased = 0, smoothed = 0;
        u32 far_changed = 0;
        std::vector<bool> blended_along(kSize, false);
        for (u32 y = 0; y < kSize; ++y)
            for (u32 x = 0; x < kSize; ++x) {
                const u32 along = along_y ? y : x, across = along_y ? x : y;
                const size_t at = (y * kSize + x) * 4;
                const double before = picture[at] / 255.0, after = result[at] / 255.0, exact = coverage(along, across);
                if (std::abs(across + 0.5 - line(along + 0.5)) > 4.0) {
                    if (result[at] != picture[at]) ++far_changed;
                    continue;
                }
                aliased += std::abs(before - exact);
                smoothed += std::abs(after - exact);
                if (result[at] > 8 && result[at] < 247) blended_along[along] = true;
            }
        const u32 blended = static_cast<u32>(std::count(blended_along.begin(), blended_along.end(), true));
        const bool pass = far_changed == 0 && blended >= kSize * 3 / 4 && smoothed < 0.5 * aliased;
        ok &= pass;
        detail += std::format("{}{} edge: error against the coverage {:.2f} -> {:.2f}, {} of {} {} with a blended texel, {} texels away from the edge changed", detail.empty() ? "" : "; ",
                              along_y ? "vertical" : "horizontal", aliased, smoothed, blended, kSize, along_y ? "rows" : "columns", far_changed);
        vk_destroy_buffer(upload);
        vk_destroy_buffer(readback);
        for (OwnedImage* image : {&source, &edges, &weights, &out}) destroy_image(*image);
    }
    return ok;
}

void vk_smaa_report(JsonWriter& json) {
    const auto n = [](const std::atomic<u64>& counter) { return counter.load(std::memory_order_relaxed); };
    json.key("anti_aliasing").begin_object().field("mode", anti_aliasing_name(g_mode.load(std::memory_order_relaxed))).field("game_stages_known", static_cast<u64>(g.stages.size()));
    if (!g.stages_note.empty()) json.field("stages_note", g.stages_note);
    if (!g.unavailable.empty()) json.field("smaa_unavailable", g.unavailable);
    json.field("game_passes_seen", n(g_count.seen)).field("kept_as_the_games", n(g_count.kept)).field("skipped", n(g_count.skipped)).field("replaced_by_smaa", n(g_count.replaced));
    json.key("not_replaced").begin_object().field("viewport_not_the_whole_picture", n(g_count.partial_viewport)).field("incompatible_source_or_state", n(g_count.incompatible)).field("format_smaa_cannot_store", n(g_count.unsupported_format)).field("smaa_unavailable", n(g_count.unavailable)).end_object();
    json.field("images_made_for_a_size", n(g_count.resized)).field("descriptor_waits", n(g_count.waits));
    json.field("last_picture_width", g_count.last_width.load(std::memory_order_relaxed)).field("last_picture_height", g_count.last_height.load(std::memory_order_relaxed)).field("last_picture_vk_format", g_count.last_format.load(std::memory_order_relaxed));
    json.end_object();
}

}  // namespace ttyd
