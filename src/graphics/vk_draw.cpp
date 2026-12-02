// Draws, dispatches and the state they are made from (vk_draw.h).

#include "graphics/vk_draw.h"
#include "graphics/vk_dump.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstring>
#include <format>
#include <map>
#include <memory>
#include <span>
#include <type_traits>
#include <unordered_map>

#include "common/json.h"
#include "common/sha256.h"
#include "diagnostics/perf.h"
#include "graphics/nvn_commands.h"
#include "graphics/nvn_enums.h"
#include "graphics/nvn_internal.h"
#include "graphics/texel.h"
#include "graphics/vk_diag.h"
#include "graphics/vk_framecap.h"
#include "graphics/vk_interpolate.h"
#include "graphics/vk_lifetime.h"
#include "graphics/vk_resources.h"
#include "graphics/vk_shaders.h"
#include "graphics/vk_state.h"
#include "graphics/vk_texture.h"

namespace ttyd {

namespace {

constexpr u32 kSampledCount = kSampledArrayCount, kSamplerCount = kSamplerArrayCount, kStorageCount = kStorageArrayCount;  // the sizes of the global arrays (shader_translate.h)
constexpr u32 kBankBytes = 3072;      // per stage and draw in the ring: 2 KiB of c0 (the storage descriptors) and 1 KiB of c2 (the texture and image handles)
constexpr u32 kC0Bytes = 2048, kC2Bytes = 1024;
constexpr u64 kRingBytes = 8u << 20;  // per command buffer of the queue's ring
constexpr u64 kBlendReserve = 128u << 10;  // free ring bytes a command buffer keeps for the blended copies of the draw that follows while the frame-rate enhancement interpolates (one that does not fit is bound as the game wrote it; a frame writes about 20 KB in all)
constexpr u32 kSetsPerSlot = 2048;

// ---- what the report counts -----------------------------------------------------------------------------------------------------------

// The fields whose values the report counts (state_values): one enumerator per call site's string literal. The count of a value is a relaxed atomic in a fixed table, so noting a value
// takes no lock and allocates nothing (it ran for every state word of every draw, under a mutex, into a map of maps of strings).
#define TTYD_STATE_FIELDS(X)                                                                                                                                                                  \
    X(SamplerWrapMode, "sampler wrap mode") X(SamplerMinFilter, "sampler min filter") X(SamplerMagFilter, "sampler mag filter") X(SamplerCompareFunc, "sampler compare func")                 \
    X(SamplerWithoutRegistration, "sampler id with no registered sampler") X(PolygonCullFace, "polygon cull face") X(PolygonFrontFace, "polygon front face") X(PolygonMode, "polygon mode")     \
    X(DrawPrimitive, "draw primitive") X(PolygonOffsetEnables, "polygon offset enables") X(DepthTestEnable, "depth test enable") X(DepthWriteEnable, "depth write enable")                    \
    X(DepthFunc, "depth func") X(StencilTestEnable, "stencil test enable") X(BlendSrcRgb, "blend src rgb") X(BlendDstRgb, "blend dst rgb") X(BlendSrcAlpha, "blend src alpha")               \
    X(BlendDstAlpha, "blend dst alpha") X(BlendEquationRgb, "blend equation rgb") X(BlendEquationAlpha, "blend equation alpha") X(LogicOp, "logic op")                                      \
    X(DeviceWindowOriginMode, "device window origin mode") X(DeviceDepthMode, "device depth mode") X(VertexInputWithoutAttribute, "vertex input without an attribute state")                 \
    X(VertexAttributeFormatInteger, "vertex attribute format (integer)") X(VertexAttributeFormat, "vertex attribute format") X(VertexStreamDivisor, "vertex stream divisor")                  \
    X(BlendStateTarget, "blend state target") X(DrawBaseInstance, "draw base instance")

enum class StateField : u32 {
#define TTYD_STATE_FIELD_ENUM(name, text) name,
    TTYD_STATE_FIELDS(TTYD_STATE_FIELD_ENUM)
#undef TTYD_STATE_FIELD_ENUM
    Count
};
constexpr u32 kStateFieldCount = static_cast<u32>(StateField::Count);
constexpr const char* kStateFieldNames[kStateFieldCount] = {
#define TTYD_STATE_FIELD_NAME(name, text) text,
    TTYD_STATE_FIELDS(TTYD_STATE_FIELD_NAME)
#undef TTYD_STATE_FIELD_NAME
};

constexpr u32 kSmallValues = 128;        // the values below this are counted in a table by field and value
constexpr u32 kOverflowSlots = 1024;     // the larger ones (a sampler id, say) in an open-addressing table; a power of two

struct Stats {
    std::atomic<u64> draws{0}, indexed{0}, instanced{0}, dispatches{0}, skipped_empty{0}, state_commands{0};
    std::atomic<u64> dynamic_calls_made{0}, dynamic_calls_skipped{0};  // dynamic state, shader object and vertex buffer calls a draw made, and the ones it skipped as the command buffer held them already
    std::atomic<u64> nonzero_base_vertex{0}, nonzero_base_instance{0}, texture_descriptor_writes{0}, slots_of_recreated_textures{0}, descriptor_class_changes{0}, sampler_creates{0}, set_allocations{0}, render_passes_split_for_textures{0}, descriptor_waits{0};
    // the values the game's state commands carry, by field
    std::atomic<u64> small_values[kStateFieldCount][kSmallValues] = {};
    struct Slot {
        std::atomic<u64> key{0};  // 1 << 63 | field << 32 | value; 0 is a free slot
        std::atomic<u64> count{0};
    } large_values[kOverflowSlots];
    std::atomic<u64> values_dropped{0};  // a large value that found the table full (not seen in a run so far)
};
Stats& stats() {
    static Stats* s = new Stats();
    return *s;
}
void bump(std::atomic<u64>& counter, u64 amount = 1) { counter.fetch_add(amount, std::memory_order_relaxed); }
void note_value(StateField field, u32 value) {
    Stats& s = stats();
    const u32 f = static_cast<u32>(field);
    if (value < kSmallValues) {
        bump(s.small_values[f][value]);
        return;
    }
    const u64 key = (u64{1} << 63) | (u64{f} << 32) | value;
    u32 at = static_cast<u32>((key * 0x9E3779B97F4A7C15ull) >> 54);  // the top 10 bits: kOverflowSlots is 1 << 10
    for (u32 probes = 0; probes < kOverflowSlots; ++probes, at = (at + 1) & (kOverflowSlots - 1)) {
        Stats::Slot& slot = s.large_values[at];
        u64 seen = slot.key.load(std::memory_order_relaxed);
        if (seen == 0 && slot.key.compare_exchange_strong(seen, key, std::memory_order_relaxed)) seen = key;  // a failed exchange leaves what another thread just put there in `seen`
        if (seen == key) {
            bump(slot.count);
            return;
        }
    }
    bump(s.values_dropped);
}

// ---- the global descriptor set, the sampler cache and the per-slot resources ---------------------------------------------------------

struct SlotData {
    VkDescriptorPool pool = VK_NULL_HANDLE;
    VkBuffer ring = VK_NULL_HANDLE;
    VmaAllocation ring_allocation = nullptr;
    u8* ring_mapped = nullptr;
    VkDeviceAddress ring_address = 0;
    u64 ring_used = 0;
    u64 generation = 0;   // counts the times the slot was opened again (vk_draw_slot_reset): the interpolation's per-pass cache names a range of the ring by it
    u64 sets_used = 0;
    VkCommandBuffer bound_in = VK_NULL_HANDLE;  // the command buffer the global set is bound in (it is bound once per command buffer)
    u64 bound_value = 0;
};

// ---- the dynamic state the open command buffer holds ----------------------------------------------------------------------------------------
//
// A draw used to record every dynamic state (about forty vkCmdSet* calls), the five shader objects and the vertex buffers whether or not the game had changed any of them since
// the draw before: 2.6 ms of a frame of 1,077 draws. The arguments of the last call of each kind that was recorded into the open command buffer are kept here, and a call whose
// arguments equal them is not made.
//
// Why a skipped call changes nothing: Vulkan keeps a dynamic state value, a bound shader object and a bound vertex buffer in the command buffer until a command replaces it, through
// draws, rendering scopes (vkCmdBeginRendering and vkCmdEndRendering, vkCmdClearAttachments), barriers, copies, queries, and the compute work this back end records between draws
// (a compute pipeline or compute shader object replaces the compute stage's binding only, which is not touched here). So at any draw the command buffer holds the last value recorded
// into it, and a call with that value is a no-op. Only emit_state and vk_draw_command record these (every other vkCmd* in src/graphics and src/ui is a compute bind, a push constant,
// a descriptor set bind or work that reads no dynamic state; push constants, descriptor sets and the index buffer are bound at every draw as before). The shadow is therefore
// empty whenever a command buffer begins (vk_draw_state_invalidate, from vk_queue_cb) and it also remembers the timeline value of the command buffer it describes: a draw that finds
// another value starts it empty, so that a path that opens command buffers some other way cannot leave a stale one.
//
// The comparison is bytewise (a float -0.0 differs from 0.0, as the two are different arguments); an argument made of several values is compared as the whole it was passed as.
template <class T>
struct Last {
    static_assert(std::is_trivially_copyable_v<T>);
    T value{};
    bool known = false;
    // True when `now` is not what the command buffer holds (the call is to be made); the shadow takes it.
    bool changed(const T& now) {
        if (known && std::memcmp(&value, &now, sizeof(T)) == 0) return false;
        value = now;
        known = true;
        return true;
    }
};
// The same for a call that takes a count and an array of that many elements: the first `n` are compared.
template <class T, u32 N>
struct LastArray {
    static_assert(std::is_trivially_copyable_v<T>);
    std::array<T, N> value{};
    u32 count = 0;
    bool known = false;
    bool changed(const T* now, u32 n) {
        if (known && n == count && std::memcmp(value.data(), now, n * sizeof(T)) == 0) return false;
        std::memcpy(value.data(), now, n * sizeof(T));
        count = n;
        known = true;
        return true;
    }
};

// A vertex input binding or attribute as emit_state builds it, without the structure type and chain pointer that never vary (those structures have padding, so they cannot be compared bytewise).
struct VertexBindingKey {
    u32 binding, stride, rate, divisor;
};
struct VertexAttributeKey {
    u32 location, binding, format, offset;
};
struct VertexBufferKey {
    VkBuffer buffer;
    VkDeviceSize offset, size;
};
static_assert(sizeof(VertexBindingKey) == 16 && sizeof(VertexAttributeKey) == 16 && sizeof(VertexBufferKey) == 24);

struct DynamicShadow {
    u64 value = 0;  // the timeline value of the command buffer this describes (0: none)
    // rasterization
    Last<VkBool32> rasterizer_discard, depth_clamp, depth_bias_enable, alpha_to_coverage, primitive_restart;
    Last<VkCullModeFlags> cull;
    Last<VkFrontFace> front_face;
    Last<VkPrimitiveTopology> topology;
    Last<VkPolygonMode> polygon_mode;
    Last<u32> constants;  // the states that never vary (depth clip range, alpha to one, provoking vertex): recorded once per command buffer
    Last<std::array<float, 3>> depth_bias;
    Last<float> line_width;
    Last<VkSampleCountFlagBits> samples;
    Last<std::array<u32, 2>> sample_mask;  // the samples and the mask, the arguments of vkCmdSetSampleMaskEXT
    // depth and stencil
    Last<VkBool32> depth_test, depth_write, depth_bounds_test, stencil_test;
    Last<VkCompareOp> depth_compare;
    Last<std::array<float, 2>> depth_bounds;
    Last<std::array<u32, 4>> stencil_op[2];  // by face: fail, pass, depth fail, compare
    Last<u32> stencil_compare_mask[2], stencil_write_mask[2], stencil_reference[2];
    // colour blending, the first `count` attachments
    LastArray<VkBool32, 8> blend_enable;
    LastArray<VkColorBlendEquationEXT, 8> blend_equation;
    LastArray<VkColorComponentFlags, 8> color_write_mask;
    Last<VkBool32> logic_op_enable;
    Last<VkLogicOp> logic_op;
    Last<std::array<float, 4>> blend_constants;
    // viewports, scissors, vertex input and buffers
    LastArray<VkViewport, 16> viewports;
    LastArray<VkRect2D, 16> scissors;
    LastArray<VertexBindingKey, 32> vertex_bindings;
    LastArray<VertexAttributeKey, 64> vertex_attributes;
    Last<VertexBufferKey> vertex_buffer[32];
    // tessellation and the shader objects
    Last<u32> patch_control_points, tessellation_domain_origin;
    Last<std::array<VkShaderEXT, 5>> shaders;  // vertex, tessellation control, tessellation evaluation, geometry, fragment
};

struct QueueDraw {
    SlotData slot[kCommandRing];
    DynamicShadow shadow;
};

// An entry of the global arrays remembers the last command buffer that used it (its queue and timeline value): the entry is rewritten only after that one has finished (settle_entry).
struct TexSlot {
    const NvnTexture* texture = nullptr;
    u64 key = 0;  // a hash of the view's state: what the descriptor holds
    VkImageView view = VK_NULL_HANDLE;
    u32 cls = 0;
    u64 used_value = 0;
    u32 used_queue = 0;
    u32 serial = 0;  // the texture's creation id (NvnHeader::id)
};
struct SamplerSlot {
    u64 key = 0;
    VkSampler sampler = VK_NULL_HANDLE;
    u64 used_value = 0;
    u32 used_queue = 0;
};

struct Globals {
    ShaderObjectCreator* creator = nullptr;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    VkDescriptorSet set = VK_NULL_HANDLE;
    VkBuffer type_table = VK_NULL_HANDLE;
    VmaAllocation type_table_allocation = nullptr;
    u32* type_table_mapped = nullptr;
    std::vector<TexSlot> sampled, storage;
    std::vector<SamplerSlot> samplers;
    std::unordered_map<u64, VkSampler> sampler_cache;
    u64 min_uniform_alignment = 256;
    u64 max_uniform_range = 65536;
    u64 slot_writes = 0;  // descriptors written into texture and sampler slots (bind_pools: an array changed since it last looked)
    // bind_pools: the pools the arrays were last made to hold for a bindless draw, as they were then, the command buffer that was open, and what it stamped
    struct {
        const NvnDescriptorPool* textures = nullptr;
        const NvnDescriptorPool* samplers = nullptr;
        u64 texture_generation = 0, sampler_generation = 0, value = 0, slot_writes = 0, finalizes = 0;
        u32 queue = ~0u;
        std::vector<u32> texture_ids, sampler_ids;
        std::vector<NvnTexture*> textures_used;
        u64 syncs = 0, entries = 0, ns = 0, refreshes = 0, refresh_ns = 0;  // the report
        u64 stale_skipped = 0;  // registrations the walks skipped: made for a texture whose storage another texture has now (nvn_objects.h)
    } bindless;
};

std::atomic<Globals*> g_globals_made{nullptr};  // set once globals() has made them (vk_draw_slots_text reads them from another thread, at a hang)

Globals& globals() {
    static Globals* g = new Globals();
    if (!g->creator) {
        g->creator = &vk_shader_creator();
        VkContext& v = vk();
        g->layout = g->creator->pipeline_layout();
        g->sampled.resize(kSampledCount);
        g->storage.resize(kStorageCount);
        g->samplers.resize(kSamplerCount);
        g->min_uniform_alignment = v.properties.limits.minUniformBufferOffsetAlignment;
        g->max_uniform_range = v.properties.limits.maxUniformBufferRange;
        const VkDescriptorPoolSize sizes[] = {{VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 6 * kSampledCount}, {VK_DESCRIPTOR_TYPE_SAMPLER, kSamplerCount}, {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 5 * kStorageCount}, {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1}};
        VkDescriptorPoolCreateInfo pool_info{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        pool_info.flags = VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT;
        pool_info.maxSets = 1;
        pool_info.poolSizeCount = 4;
        pool_info.pPoolSizes = sizes;
        vk_check(vkCreateDescriptorPool(v.device, &pool_info, nullptr, &g->pool), "vkCreateDescriptorPool (global)");
        VkDescriptorSetLayout layout = g->creator->global_layout();
        VkDescriptorSetAllocateInfo allocate{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        allocate.descriptorPool = g->pool;
        allocate.descriptorSetCount = 1;
        allocate.pSetLayouts = &layout;
        vk_check(vkAllocateDescriptorSets(v.device, &allocate, &g->set), "vkAllocateDescriptorSets (global)");
        // the table of view types: one word per texture id, then one per image id (shader_translate.h, binding 12)
        VkBufferCreateInfo buffer_info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        buffer_info.size = (u64{kSampledCount} + kStorageCount) * 4;
        buffer_info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        VmaAllocationCreateInfo allocation{};
        allocation.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST;
        allocation.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
        VmaAllocationInfo result{};
        vk_check(vmaCreateBuffer(v.vma, &buffer_info, &allocation, &g->type_table, &g->type_table_allocation, &result), "vmaCreateBuffer (type table)");
        g->type_table_mapped = static_cast<u32*>(result.pMappedData);
        std::memset(g->type_table_mapped, 0, buffer_info.size);
        VkDescriptorBufferInfo info{g->type_table, 0, VK_WHOLE_SIZE};
        VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        write.dstSet = g->set;
        write.dstBinding = 12;
        write.descriptorCount = 1;
        write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        write.pBufferInfo = &info;
        vkUpdateDescriptorSets(v.device, 1, &write, 0, nullptr);
        // Every entry of every array starts as a null descriptor (robustness2: a read gives zeros, a write goes nowhere) and the samplers as one plain sampler, so that a shader that
        // names an id nothing was bound under reads defined values: an unwritten entry of a partially bound array is undefined, and a read of it can fault the GPU.
        {
            VkSamplerCreateInfo sampler_info{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
            sampler_info.magFilter = sampler_info.minFilter = VK_FILTER_NEAREST;
            sampler_info.addressModeU = sampler_info.addressModeV = sampler_info.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
            VkSampler plain;
            vk_check(vkCreateSampler(v.device, &sampler_info, nullptr, &plain), "vkCreateSampler (plain)");
            std::vector<VkDescriptorImageInfo> nulls(std::max(kSampledCount, kStorageCount), VkDescriptorImageInfo{VK_NULL_HANDLE, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_GENERAL});  // one list serves the sampled and the storage arrays
            std::vector<VkDescriptorImageInfo> plains(kSamplerCount, VkDescriptorImageInfo{plain, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED});
            std::vector<VkWriteDescriptorSet> writes;
            for (u32 binding = 0; binding < 12; ++binding) {
                VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
                w.dstSet = g->set;
                w.dstBinding = binding;
                w.dstArrayElement = 0;
                if (binding < 6) {
                    w.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
                    w.descriptorCount = kSampledCount;
                    w.pImageInfo = nulls.data();
                } else if (binding == 6) {
                    w.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER;
                    w.descriptorCount = kSamplerCount;
                    w.pImageInfo = plains.data();
                } else {
                    w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
                    w.descriptorCount = kStorageCount;
                    w.pImageInfo = nulls.data();
                }
                writes.push_back(w);
            }
            vkUpdateDescriptorSets(v.device, static_cast<u32>(writes.size()), writes.data(), 0, nullptr);
        }
        g_globals_made.store(g, std::memory_order_release);
    }
    return *g;
}

QueueDraw& queue_draw(VkQueueData& q) {
    if (!q.draw_data) q.draw_data = new QueueDraw();
    return *static_cast<QueueDraw*>(q.draw_data);
}

// The shadow of the command buffer a draw records into (`value` is its timeline value): empty unless it was last used for this very command buffer.
DynamicShadow& dynamic_shadow(VkQueueData& q, u64 value) {
    DynamicShadow& shadow = queue_draw(q).shadow;
    if (shadow.value != value) {
        shadow = DynamicShadow{};
        shadow.value = value;
    }
    return shadow;
}

SlotData& slot_data(VkQueueData& q) {
    SlotData& s = queue_draw(q).slot[q.open_slot];
    if (!s.pool) {
        VkContext& v = vk();
        const VkDescriptorPoolSize size{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 17 * kSetsPerSlot};
        VkDescriptorPoolCreateInfo info{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        info.maxSets = kSetsPerSlot;
        info.poolSizeCount = 1;
        info.pPoolSizes = &size;
        vk_check(vkCreateDescriptorPool(v.device, &info, nullptr, &s.pool), "vkCreateDescriptorPool (banks)");
        VkBufferCreateInfo buffer_info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        buffer_info.size = kRingBytes;
        buffer_info.usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
        VmaAllocationCreateInfo allocation{};
        allocation.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST;
        allocation.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
        VmaAllocationInfo result{};
        vk_check(vmaCreateBuffer(v.vma, &buffer_info, &allocation, &s.ring, &s.ring_allocation, &result), "vmaCreateBuffer (bank ring)");
        s.ring_mapped = static_cast<u8*>(result.pMappedData);
    }
    return s;
}

// ---- NVN's view and sampler state ---------------------------------------------------------------------------------------------------

struct ViewState {
    bool has_levels = false, has_layers = false, has_format = false, has_swizzle = false, has_ds = false, has_target = false;
    u32 base_level = 0, level_count = 0, format = 0, ds_mode = 0, target = 0;
    s32 base_layer = 0, layer_count = 0;
    u32 swizzle[4] = {2, 3, 4, 5};
};

// The 16 bytes of an NVNtextureView (sdk 0x45ebc0 to 0x45ec84): a 64-bit word of flags and fields, a format word and four swizzle bytes.
ViewState decode_view_state(const u8* state) {
    ViewState v;
    u64 word = 0;
    std::memcpy(&word, state, 8);
    v.has_levels = (word >> 56) & 1;
    v.has_layers = (word >> 57) & 1;
    v.has_format = (word >> 58) & 1;
    v.has_swizzle = (word >> 59) & 1;
    v.has_ds = (word >> 60) & 1;
    v.has_target = (word >> 61) & 1;
    v.base_level = state[4];
    v.level_count = static_cast<u32>((word >> 40) & 0xFF);
    v.base_layer = static_cast<s16>(word & 0xFFFF);
    v.layer_count = static_cast<s16>((word >> 16) & 0xFFFF);
    std::memcpy(&v.format, state + 8, 4);
    for (u32 i = 0; i < 4; ++i) v.swizzle[i] = state[12 + i];
    v.ds_mode = static_cast<u32>((word >> 62) & 3);
    v.target = state[6];
    return v;
}

u64 hash_bytes(const void* data, u64 size, u64 seed = 0xcbf29ce484222325ull) {
    const u8* b = static_cast<const u8*>(data);
    u64 h = seed;
    for (u64 i = 0; i < size; ++i) h = (h ^ b[i]) * 0x100000001b3ull;
    return h;
}

NvnDescriptorPool* texture_pool_of(DrawState& d) { return d.texture_pool ? nvn_object_at<NvnDescriptorPool>(d.texture_pool) : nullptr; }
NvnDescriptorPool* sampler_pool_of(DrawState& d) { return d.sampler_pool ? nvn_object_at<NvnDescriptorPool>(d.sampler_pool) : nullptr; }

// The texture and view a texture id of the bound pool names; stops the run when the id is out of the pool or was never registered.
struct Registered {
    NvnTexture* texture = nullptr;
    VkViewInfo view;
    u64 key = 0;
};
// The view and key of a registered entry whose texture is alive (the texture is set).
Registered registered_entry(const NvnDescriptorPool::Entry& entry, NvnTexture* texture) {
    Registered r;
    r.texture = texture;
    const ViewState v = decode_view_state(entry.state);
    r.view.sampled = true;
    if (v.has_levels) {
        r.view.base_level = v.base_level;
        r.view.level_count = v.level_count;
    }
    if (v.has_layers) {
        r.view.base_layer = static_cast<u32>(std::max(v.base_layer, 0));
        r.view.layer_count = static_cast<u32>(std::max(v.layer_count, 0));
    }
    if (v.has_format) r.view.format = v.format;
    if (v.has_target) r.view.target = v.target;
    r.view.ds_mode = v.has_ds ? v.ds_mode : texture->depth_stencil_mode;
    for (u32 i = 0; i < 4; ++i) r.view.swizzle[i] = v.has_swizzle ? v.swizzle[i] : r.texture->swizzle[i];
    // The key names the texture by its creation id, never by the address of our structure: a texture the game finalizes and initializes again (a scene change does it by the
    // hundred) can get a structure at the same heap address, and a key made from the address then matched the old slot, which kept a descriptor of the old texture's image after
    // that image was destroyed (the GPU then sampled freed memory: the resets after file select, M5b/M4h).
    r.key = hash_bytes(entry.state, 16, (u64{r.texture->id} << 1) | 1);
    for (u32 i = 0; i < 4; ++i) r.key = hash_bytes(&r.texture->swizzle[i], 4, r.key);
    return r;
}

Registered registered_texture(DrawState& d, u32 id, const char* what) {
    NvnDescriptorPool* pool = texture_pool_of(d);
    if (!pool) vk_stop("texture", std::format("{} names texture id {} and no texture pool is set (SetTexturePool)", what, id));
    if (id >= pool->entries.size()) vk_stop("texture", std::format("{} names texture id {}, past the pool's {} descriptors", what, id, pool->entries.size()));
    const NvnDescriptorPool::Entry entry = nvn_descriptor_read(*pool, id);  // one registration whole (a guest thread may be registering this id now)
    if (!entry.object) vk_stop("texture", std::format("{} names texture id {}, which was never registered in the texture pool", what, id));
    NvnTexture* texture = nvn_object_at<NvnTexture>(entry.object);
    if (!texture) vk_stop("texture", std::format("{} names texture id {}, whose texture was finalized", what, id));
    // The storage holds another texture than the one the id was registered for (nvn_objects.h): its view state describes the old texture, and no view of it fits the new one's image.
    if (entry.serial && texture->id != entry.serial)
        vk_stop("texture", std::format("{} names texture id {}, registered for texture #{}; that texture was finalized and texture #{} (NVN format {}, {}x{}, {} levels) now has its storage, and the id was "
                                       "not registered again",
                                       what, id, entry.serial, texture->id, texture->format, texture->width, texture->height, texture->levels));
    if (vk_lifetime_on()) vk_lifetime_texture_resolved(*pool, id, *texture, what);  // run --lifetime-check: the entry still names the texture it was registered for
    return registered_entry(entry, texture);
}

// Stencil samples have unsigned integer type even when the image also contains depth.
VkFormat sampled_format(const Registered& r) {
    VkFormatInfo info;
    std::string why;
    if (!vk_format_info(r.view.format ? r.view.format : r.texture->format, info, why)) return VK_FORMAT_UNDEFINED;
    if (info.stencil && (!info.depth || r.view.ds_mode == 1)) return VK_FORMAT_S8_UINT;
    return info.format;
}

// Numeric types for statically bound texture handles, supplied to the precompiled stage.
void integer_textures(DrawState& d, const StageBinding& binding, const ShaderRow& row, u32& unsigned_mask, u32& signed_mask) {
    unsigned_mask = signed_mask = 0;
    for (const u32 offset : row.c2) {
        if (offset < 0x20 || offset >= 0x120 || (offset - 0x20) % 8 != 0) continue;
        const u32 slot = (offset - 0x20) / 8;
        if (!(binding.texture_bound & (u64{1} << slot))) continue;
        const Registered r = registered_texture(d, binding.texture[slot] & 0xFFFFF, "a texture handle");
        const VkFormat format = sampled_format(r);
        if (!vk_format_is_integer(format)) continue;
        if (row.depth_compare_slots & (1u << slot)) vk_stop("texture", std::format("stage {} compares depth on integer texture slot {}", row.hash, slot));
        (vk_format_is_signed_integer(format) ? signed_mask : unsigned_mask) |= 1u << slot;
    }
}

VkSampler sampler_for(Globals& g, const u8* state) {
    const u64 key = hash_bytes(state, 48);
    if (const auto it = g.sampler_cache.find(key); it != g.sampler_cache.end()) return it->second;
    auto word = [&](u32 offset) {
        u32 v;
        std::memcpy(&v, state + offset, 4);
        return v;
    };
    auto real = [&](u32 offset) {
        float v;
        std::memcpy(&v, state + offset, 4);
        return v;
    };
    const u32 modes = word(44);
    VkSamplerCreateInfo info{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    VkSamplerAddressMode wrap[3];
    for (u32 i = 0; i < 3; ++i) {
        const u32 v = (modes >> (4 * i)) & 0xF;
        if (!nvn::wrap_mode(v, wrap[i])) vk_stop("sampler", std::format("an NVN wrap mode of {} (nvn_enums.h has no row for it)", v));
        note_value(StateField::SamplerWrapMode, v);
    }
    info.addressModeU = wrap[0];
    info.addressModeV = wrap[1];
    info.addressModeW = wrap[2];
    const u32 min = (modes >> 16) & 0xF, mag = (modes >> 20) & 0xF;
    note_value(StateField::SamplerMinFilter, min);
    note_value(StateField::SamplerMagFilter, mag);
    bool uses_mips = true;
    if (!nvn::min_filter(min, info.minFilter, info.mipmapMode, uses_mips) || mag > 1) vk_stop("sampler", std::format("an NVN min filter of {} and mag filter of {}", min, mag));
    info.magFilter = mag ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
    info.minLod = real(8);
    info.maxLod = uses_mips ? real(12) : std::min(real(12), 0.25f);  // a filter without mipmaps reads the base level only
    if (!uses_mips) info.minLod = std::min(info.minLod, 0.0f);
    info.mipLodBias = real(16);
    const float aniso = real(20);
    info.anisotropyEnable = aniso > 1.0f ? VK_TRUE : VK_FALSE;
    info.maxAnisotropy = std::max(aniso, 1.0f);
    const u32 compare_mode = (modes >> 24) & 3, compare_func = modes >> 26;
    if (compare_mode == 1) {
        info.compareEnable = VK_TRUE;
        if (!nvn::compare_op(compare_func, info.compareOp)) vk_stop("sampler", std::format("an NVN sampler compare function of {}", compare_func));
        note_value(StateField::SamplerCompareFunc, compare_func);
    }
    const u32 reduction = (modes >> 12) & 0xF;
    VkSamplerReductionModeCreateInfo reduction_info{VK_STRUCTURE_TYPE_SAMPLER_REDUCTION_MODE_CREATE_INFO};
    if (reduction != 0) {
        if (reduction > 2) vk_stop("sampler", std::format("an NVN reduction filter of {}", reduction));
        reduction_info.reductionMode = reduction == 1 ? VK_SAMPLER_REDUCTION_MODE_MIN : VK_SAMPLER_REDUCTION_MODE_MAX;
        info.pNext = &reduction_info;
    }
    // the border colour: four words, floats (an integer border belongs to an integer texture, which is not bound)
    VkSamplerCustomBorderColorCreateInfoEXT border{VK_STRUCTURE_TYPE_SAMPLER_CUSTOM_BORDER_COLOR_CREATE_INFO_EXT};
    std::memcpy(border.customBorderColor.float32, state + 28, 16);
    border.format = VK_FORMAT_UNDEFINED;
    const bool border_used = wrap[0] == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER || wrap[1] == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER || wrap[2] == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
    if (border_used) {
        info.borderColor = VK_BORDER_COLOR_FLOAT_CUSTOM_EXT;
        border.pNext = info.pNext;
        info.pNext = &border;
    }
    VkSampler sampler;
    vk_check(vkCreateSampler(vk().device, &info, nullptr, &sampler), "vkCreateSampler");
    g.sampler_cache[key] = sampler;
    bump(stats().sampler_creates);
    return sampler;
}

// ---- global descriptors ------------------------------------------------------------------------------------------------------------------

void write_image_descriptor(Globals& g, u32 binding, u32 index, VkDescriptorType type, VkImageView view) {
    VkDescriptorImageInfo info{VK_NULL_HANDLE, view, VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    write.dstSet = g.set;
    write.dstBinding = binding;
    write.dstArrayElement = index;
    write.descriptorCount = 1;
    write.descriptorType = type;
    write.pImageInfo = &info;
    vkUpdateDescriptorSets(vk().device, 1, &write, 0, nullptr);
    bump(stats().texture_descriptor_writes);
}

// The shaders read the global arrays when they run, not when they are recorded. An entry rewritten under a draw already recorded would change that draw (to another texture), and
// one rewritten under a draw that is running can tear its 16-byte descriptor, which faults the GPU. So an entry last used by the open command buffer ends and submits it, and an
// entry last used by a submitted one waits for it to finish, before it is written again. A rewrite is a texture id that has another texture under it (a scene change); a draw that
// finds the entry as it is pays nothing. (The bindings carry VK_DESCRIPTOR_BINDING_UPDATE_UNUSED_WHILE_PENDING_BIT, which is what makes a write while other work is pending legal.)
void settle_entry(VkQueueData& q, u64 used_value, u32 used_queue) {
    if (!used_value) return;
    VkQueueData* user = vk_queue_registry(used_queue);
    if (!user) return;
    if (user == &q && used_value == vk_queue_open_value(q)) {
        vk_end_rendering(q);
        vk_queue_flush(q);
    } else if (user != &q && user->open_value == used_value) {
        vk_stop("descriptor", std::format("a descriptor entry that the command buffer being recorded on queue {} uses is rewritten from queue {}", used_queue, q.index));
    }
    if (vk_queue_completed(*user) < used_value) {
        vk_queue_wait(*user, used_value);
        bump(stats().descriptor_waits);
    }
}

// Makes a slot of the global arrays hold the view a registered texture resolves to (nothing is written when it holds it already), and stamps it with the open command buffer.
void write_texture_slot(Globals& g, VkQueueData& q, TexSlot& slot, u32 id, const Registered& r, bool image) {
    if (slot.texture == r.texture && slot.key == r.key && slot.view) {
        slot.used_value = vk_queue_open_value(q);
        slot.used_queue = q.index;
        return;
    }
    const u32 cls = vk_texture_view_class(*r.texture, r.view);
    const VkImageView view = vk_texture_view(*r.texture, r.view);
    if (slot.view && slot.texture == r.texture && slot.serial != r.texture->id) bump(stats().slots_of_recreated_textures);  // a texture made again at the address of the one this slot held (the M4h key bug)
    if (slot.view) settle_entry(q, slot.used_value, slot.used_queue);  // another texture goes under an id (see settle_entry)
    // An id's descriptor is in the array of its view's class only. When the class changes, the old class's entry would keep the old view, whose image can be destroyed after
    // its last use: a shader that names the id with the other dimension would reach freed memory instead of a null descriptor. So the old entry becomes null.
    const bool class_changed = slot.view && slot.cls != cls;
    const u32 old_cls = slot.cls;
    slot = {r.texture, r.key, view, cls, 0, 0, r.texture->id};
    ++g.slot_writes;
    if (image) {
        if (cls >= 4) vk_stop("texture", "a cube map bound as an image is not implemented");
        if (class_changed) write_image_descriptor(g, 7 + old_cls, id, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_NULL_HANDLE);
        write_image_descriptor(g, 7 + cls, id, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, view);
        g.type_table_mapped[kSampledCount + id] = cls;  // the image half of the type table: the TXQ of an image handle (shader_translate.h, M4l)
    } else {
        if (class_changed) write_image_descriptor(g, old_cls, id, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, VK_NULL_HANDLE);
        write_image_descriptor(g, cls, id, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, view);
        g.type_table_mapped[id] = cls;
    }
    if (class_changed) bump(stats().descriptor_class_changes);
    slot.used_value = vk_queue_open_value(q);
    slot.used_queue = q.index;
}

// Makes a sampler slot hold the sampler a sampler-pool entry describes, and stamps it with the open command buffer.
void write_sampler_slot(Globals& g, VkQueueData& q, u32 sampler_id, const NvnDescriptorPool::Entry& entry) {
    const u64 key = hash_bytes(entry.state, 48, entry.object ? 1 : 2);
    SamplerSlot& slot = g.samplers[sampler_id];
    if (slot.key == key && slot.sampler) {
        slot.used_value = vk_queue_open_value(q);
        slot.used_queue = q.index;
        return;
    }
    if (slot.sampler) settle_entry(q, slot.used_value, slot.used_queue);  // another sampler goes under an id: nothing that runs may still use the old one
    slot.key = key;
    ++g.slot_writes;
    if (!entry.object && std::all_of(entry.state, entry.state + 48, [](u8 b) { return b == 0; })) {
        // A handle with no sampler (DeviceGetTexelFetchHandle: sampler id 0, used by the fetch instructions, which read no sampler) names an id nothing was registered
        // under: a plain nearest sampler stands there so that the descriptor is defined, and the report counts it.
        static const u8 plain[48] = {};
        note_value(StateField::SamplerWithoutRegistration, sampler_id);
        slot.sampler = sampler_for(g, plain);
    } else {
        slot.sampler = sampler_for(g, entry.state);
    }
    VkDescriptorImageInfo info{slot.sampler, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED};
    VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    write.dstSet = g.set;
    write.dstBinding = 6;
    write.dstArrayElement = sampler_id;
    write.descriptorCount = 1;
    write.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER;
    write.pImageInfo = &info;
    vkUpdateDescriptorSets(vk().device, 1, &write, 0, nullptr);
    slot.used_value = vk_queue_open_value(q);
    slot.used_queue = q.index;
}

// What a stage reads through the driver's banks: the bound texture handles it uses, by texture id.
// The handle words a stage uses, sorted, without repeats. A stage binds 64 textures and 64 images at the most, so a list is a fixed array: no allocation per draw and stage.
struct HandleList {
    std::array<u32, 64> words;
    u32 count = 0;
    const u32* begin() const { return words.data(); }
    const u32* end() const { return words.data() + count; }
    bool empty() const { return count == 0; }
    size_t size() const { return count; }
};
struct StageUse {
    HandleList textures, images;
};

StageUse handles_used(const StageBinding& binding, const ShaderRow& row) {
    StageUse use;
    u64 seen_textures = 0, seen_images = 0;  // each bound index once: a repeated offset names the same handle
    auto add = [&](u32 offset, u32 base, const u32* handles, u64 bound, u64& seen, HandleList& out) {
        if (offset < base || (offset - base) % 8 != 0) return;
        const u32 index = (offset - base) / 8;
        if (index < 64 && (bound & (u64{1} << index)) && !(seen & (u64{1} << index))) {
            seen |= u64{1} << index;
            out.words[out.count++] = handles[index];
        }
    };
    for (const u32 offset : row.c2) {
        add(offset, 0x20, binding.texture, binding.texture_bound, seen_textures, use.textures);
        add(offset, 0x120, binding.image, binding.image_bound, seen_images, use.images);
    }
    if (row.c2_indirect) {  // a register offset: any handle bound
        for (u32 i = 0; i < 64; ++i) {
            if ((binding.texture_bound & (u64{1} << i)) && !(seen_textures & (u64{1} << i))) use.textures.words[use.textures.count++] = binding.texture[i];
            if ((binding.image_bound & (u64{1} << i)) && !(seen_images & (u64{1} << i))) use.images.words[use.images.count++] = binding.image[i];
        }
    }
    for (HandleList* list : {&use.textures, &use.images}) {
        std::sort(list->words.begin(), list->words.begin() + list->count);
        list->count = static_cast<u32>(std::unique(list->words.begin(), list->words.begin() + list->count) - list->words.begin());
    }
    return use;
}

// ---- bindless handles: the whole pools ------------------------------------------------------------------------------------------------
//
// A stage with a texture instruction in a bindless form (ShaderRow::bindless) takes the handle from a register, which the game fills from its own data: the water's light loop
// reads up to 32 projector-texture handles from c14[8 i], the floor reflections read the G-buffer's and the depth-stencil's from c14[8], [0x10] and [0x18]. The runtime cannot
// tell from the bound handles (bank 2) which ids such a stage names. On the console the texture and sampler pools are the very descriptor tables the GPU reads; here the global
// arrays stand for them, so before a bindless draw they are made to hold every registered texture and sampler of the bound pools, each texture prepared as a bound one is. Before
// this, a bindless read found whatever an earlier draw had left under its id: the text-like garbage on the sea of the boat scene and the streaks in the floor reflections of
// Mario's house (2026-11-28), which came and went with what had been drawn before.
//
// Cost: the arrays change only where the pool changed (the slot keys); the walk over the pools is made once per command buffer and again only when a pool or a slot changed.

// A registered texture the sampled arrays can hold: a target a shader samples (not multisample, rectangle, buffer or 1D array) and a float or depth format (the arrays are float
// arrays). The game registers others for other uses; they are left out, never stopped on (a bound handle that names one still stops the run in bind_handles).
bool samplable(const Registered& r) {
    const u32 target = r.view.target != ~0u ? r.view.target : r.texture->target;
    if (target != 0 && target != 1 && target != 2 && target != 4 && target != 8 && target != 9) return false;
    const VkFormat format = sampled_format(r);
    return format != VK_FORMAT_UNDEFINED && !vk_format_is_integer(format);
}

// Stamps the pools' slots, and the images of their textures, with the open command buffer. The caller holds nvn_texture_hold(); the textures are touched only while
// none was finalized since the walk that listed them.
void stamp_pools(Globals& g, VkQueueData& q) {
    const u64 value = vk_queue_open_value(q);
    for (const u32 id : g.bindless.texture_ids) {
        g.sampled[id].used_value = value;
        g.sampled[id].used_queue = q.index;
    }
    for (const u32 id : g.bindless.sampler_ids) {
        g.samplers[id].used_value = value;
        g.samplers[id].used_queue = q.index;
    }
    if (nvn_texture_finalize_count() == g.bindless.finalizes)
        for (NvnTexture* t : g.bindless.textures_used) gpu_use_note(vk_texture_image(*t).use, q, value);
    g.bindless.value = value;
    g.bindless.queue = q.index;
}

void bind_pools(Context& c, VkQueueData& q, DrawState& d) {
    Globals& g = globals();
    auto& b = g.bindless;
    // The textures stay alive while this holds the lock: another guest thread can finalize textures (and the runtime delete them) while this thread records, and the
    // walk touches every registered texture, not only the ones a draw binds (a race with a finalize corrupted the heap, 2026-11-29).
    const auto hold = nvn_texture_hold();
    const NvnDescriptorPool* textures = texture_pool_of(d);
    const NvnDescriptorPool* samplers = sampler_pool_of(d);
    // (read before the walk: a registration during it raises the generation again, and the next draw walks the pools once more)
    const u64 texture_generation = textures ? textures->generation.load(std::memory_order_acquire) : 0, sampler_generation = samplers ? samplers->generation.load(std::memory_order_acquire) : 0;
    // A texture the game finalized is deleted at once, without a registration that changes the pool's generation: the kept pointers (textures_used) are good only while no
    // texture was finalized since the walk (the fast path below once touched deleted textures at a scene change, and ensure() wrote into freed memory: heap corruption).
    const u64 finalizes = nvn_texture_finalize_count();
    const bool unchanged = b.textures == textures && b.samplers == samplers && b.texture_generation == texture_generation && b.sampler_generation == sampler_generation && b.slot_writes == g.slot_writes &&
                           b.finalizes == finalizes;
    if (unchanged && b.queue == q.index && b.value == vk_queue_open_value(q)) return;  // this command buffer already has the pools as they are
    const auto started = std::chrono::steady_clock::now();
    if (unchanged) {  // the arrays hold the pools already: this command buffer's uploads and stamps only
        for (NvnTexture* t : b.textures_used)
            if (vk_texture_needs_prepare(*t, VkTexUse::Source)) {
                if (q.record->rendering) {
                    vk_end_rendering(q);
                    bump(stats().render_passes_split_for_textures);
                }
                vk_texture_prepare(c, q, *t, VkTexUse::Source, false);
            }
        stamp_pools(g, q);
        ++b.refreshes;
        b.refresh_ns += static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - started).count());
        return;
    }
    b.texture_ids.clear();
    b.sampler_ids.clear();
    b.textures_used.clear();
    std::vector<Registered> live;
    if (textures) {
        std::vector<const NvnPool*> pools;  // the memory pools alive: a texture whose pool the game finalized is not touched (its registration is stale)
        nvn_pools_for_each([&](const NvnPool& p) { pools.push_back(&p); });
        std::sort(pools.begin(), pools.end());
        const u32 count = static_cast<u32>(std::min<size_t>(textures->entries.size(), kSampledCount - 1));
        for (u32 id = 0; id < count; ++id) {
            const NvnDescriptorPool::Entry entry = nvn_descriptor_read(*textures, id);  // one registration whole: the texture and the view of the same one
            if (!entry.object) continue;
            NvnTexture* t = nvn_texture_live_at_held(entry.object);  // never nvn_object_at: a stale registration's storage can be memory the game freed (a host fault reading it)
            if (!t || !t->pool || !std::binary_search(pools.begin(), pools.end(), static_cast<const NvnPool*>(t->pool))) continue;
            // A registration made for a texture that is gone, whose storage another texture has now (nvn_objects.h): its view is the old texture's, not this one's. The slot stays as
            // it was; a draw that binds the id stops (registered_texture).
            if (entry.serial && t->id != entry.serial) {
                ++b.stale_skipped;
                continue;
            }
            Registered r = registered_entry(entry, t);
            if (!samplable(r)) continue;
            live.push_back(r);
            b.texture_ids.push_back(id);
        }
    }
    for (size_t i = 0; i < live.size(); ++i) {
        NvnTexture& t = *live[i].texture;
        if (vk_texture_needs_prepare(t, VkTexUse::Source)) {
            if (q.record->rendering) {
                vk_end_rendering(q);
                bump(stats().render_passes_split_for_textures);
            }
            vk_texture_prepare(c, q, t, VkTexUse::Source, false);
        }
        write_texture_slot(g, q, g.sampled[b.texture_ids[i]], b.texture_ids[i], live[i], false);
        b.textures_used.push_back(&t);
    }
    if (samplers) {
        const u32 count = static_cast<u32>(std::min<size_t>(samplers->entries.size(), kSamplerCount));
        for (u32 id = 0; id < count; ++id) {
            const NvnDescriptorPool::Entry entry = nvn_descriptor_read(*samplers, id);
            if (!entry.object && std::all_of(entry.state, entry.state + 48, [](u8 v) { return v == 0; })) continue;  // never registered
            write_sampler_slot(g, q, id, entry);
            b.sampler_ids.push_back(id);
        }
    }
    b.textures = textures;
    b.samplers = samplers;
    b.texture_generation = texture_generation;
    b.sampler_generation = sampler_generation;
    b.finalizes = finalizes;
    stamp_pools(g, q);  // with the buffer open now (a settle above may have submitted the one that was)
    b.slot_writes = g.slot_writes;
    ++b.syncs;
    b.entries += b.texture_ids.size() + b.sampler_ids.size();
    b.ns += static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - started).count());
}

// What bind_handles keeps for one draw: the handles of its stages and the textures they name. The vectors live as long as the thread and are emptied, not freed, so a draw in the steady
// state allocates nothing. A second use on the same thread while one is open (nothing does this today) gets a scratch of its own.
struct BindItem {
    u32 id;
    bool image;
    const ShaderRow* row;  // the stage that names it (for the messages of a stop)
    size_t stage;          // its index in `stages` and `rows`
};
struct BindScratch {
    std::vector<BindItem> items;
    std::vector<std::pair<Registered, bool>> textures;
    bool in_use = false;
};
class BindScratchLease {
public:
    BindScratchLease() {
        static thread_local BindScratch own;
        if (own.in_use) {
            spare_ = std::make_unique<BindScratch>();
            scratch_ = spare_.get();
        } else {
            scratch_ = &own;
        }
        scratch_->in_use = true;
        scratch_->items.clear();
        scratch_->textures.clear();
    }
    ~BindScratchLease() { scratch_->in_use = false; }
    BindScratchLease(const BindScratchLease&) = delete;
    BindScratchLease& operator=(const BindScratchLease&) = delete;
    BindScratch& operator*() const { return *scratch_; }

private:
    BindScratch* scratch_ = nullptr;
    std::unique_ptr<BindScratch> spare_;
};

constexpr size_t kMostStages = 3;  // vertex, tessellation evaluation and pixel (a dispatch has one)

// Makes the global arrays hold what the handles name (their images and samplers) and prepares the textures (their layout and contents) first.
// `key`: the frame-rate enhancement's key of the draw (vk_interpolate.h), when it is on: the handles each stage uses are added to it.
void bind_handles(Context& c, VkQueueData& q, DrawState& d, std::span<const StageBinding* const> stages, std::span<const ShaderRow* const> rows, InterpHash* key = nullptr) {
    Globals& g = globals();
    bool bindless = false;
    for (const ShaderRow* row : rows) bindless |= row->bindless;
    if (bindless) bind_pools(c, q, d);
    if (stages.size() > kMostStages) vk_stop("draw", std::format("{} stages in one draw: the back end builds {} at the most", stages.size(), kMostStages));
    BindScratchLease lease;
    std::vector<BindItem>& items = (*lease).items;
    StageUse uses[kMostStages];  // each stage's handles, listed once (they are read again for the stamps at the end: nothing changes them in between)
    for (size_t s = 0; s < stages.size(); ++s) {
        uses[s] = handles_used(*stages[s], *rows[s]);
        if (key) {
            for (const u32 h : uses[s].textures) key->add(h & 0xFFFFF);  // the texture, not its sampler
            for (const u32 h : uses[s].images) key->add((u64{1} << 32) | (h & 0xFFFFF));
            key->add(~u64{0});
        }
        for (const u32 h : uses[s].textures) items.push_back({h & 0xFFFFF, false, rows[s], s});
        for (const u32 h : uses[s].images) items.push_back({h & 0xFFFFF, true, rows[s], s});
    }
    // the samplers first (nothing to prepare)
    for (size_t s = 0; s < stages.size(); ++s) {
        const StageUse& use = uses[s];
        for (const u32 h : use.textures) {
            const u32 sampler_id = h >> 20;
            if (sampler_id >= kSamplerCount) vk_stop("sampler", std::format("the sampler id {} is past the {} the global set holds", sampler_id, kSamplerCount));
            NvnDescriptorPool* pool = sampler_pool_of(d);
            if (!pool) vk_stop("sampler", std::format("a texture handle names sampler id {} and no sampler pool is set (SetSamplerPool)", sampler_id));
            if (sampler_id >= pool->entries.size()) vk_stop("sampler", std::format("the sampler id {} is past the pool's {} descriptors", sampler_id, pool->entries.size()));
            write_sampler_slot(g, q, sampler_id, nvn_descriptor_read(*pool, sampler_id));
        }
    }
    // the textures: prepared (the render pass ends when one has work to record), then their views written
    std::vector<std::pair<Registered, bool>>& textures = (*lease).textures;
    for (const BindItem& item : items) {
        // the last element of each array is reserved: never written, a null descriptor, where the modules send an untrusted index past the array (shader_translate.h)
        if (item.id >= (item.image ? kStorageCount : kSampledCount) - 1)
            vk_stop("texture", std::format("the {} id {} is past the {} the global set holds (the last element is reserved as a null descriptor); stage {} {}, {} register-offset read of the driver's bank 2", item.image ? "image" : "texture", item.id,
                                           (item.image ? kStorageCount : kSampledCount) - 1, item.row->kind == ShaderKind::Vertex ? "vs" : item.row->kind == ShaderKind::Pixel ? "ps" : item.row->kind == ShaderKind::Compute ? "cs" : "ts",
                                           item.row->hash.substr(0, 12), item.row->c2_indirect ? "with a" : "without a"));
        textures.emplace_back(registered_texture(d, item.id, item.image ? "an image handle" : "a texture handle"), item.image);
    }
    // Indirect handle reads still require floating-point views.
    for (size_t i = 0; i < textures.size(); ++i) {
        const auto& [r, image] = textures[i];
        if (image || !vk_format_is_integer(sampled_format(r))) continue;
        const auto& row = *items[i].row;
        const auto& stage = *stages[items[i].stage];
        const bool covered = std::any_of(row.c2.begin(), row.c2.end(), [&](u32 offset) {
            if (offset < 0x20 || offset >= 0x120 || (offset - 0x20) % 8) return false;
            const u32 slot = (offset - 0x20) / 8;
            return (stage.texture_bound & (u64{1} << slot)) && (stage.texture[slot] & 0xfffff) == items[i].id;
        });
        if (!covered) vk_stop("texture", std::format("stage {} samples integer texture {} through an indirect handle", row.hash.substr(0, 12), r.texture->id));
    }
    bool needs = false;
    for (auto& [r, image] : textures) needs |= vk_texture_needs_prepare(*r.texture, image ? VkTexUse::Dest : VkTexUse::Source);
    if (needs) {
        if (q.record->rendering) {
            vk_end_rendering(q);
            bump(stats().render_passes_split_for_textures);
        }
        for (auto& [r, image] : textures) vk_texture_prepare(c, q, *r.texture, image ? VkTexUse::Dest : VkTexUse::Source, false);
    }
    for (size_t i = 0; i < textures.size(); ++i) {
        Registered r = textures[i].first;
        const u32 id = items[i].id;
        const bool image = textures[i].second;
        // An image reads and writes one level, the view's first (SPIR-V's storage image access names no level): its view is made of that level alone. The NVN view can span
        // more (the curtain scene's mip-chain stage binds the views of levels 1-3, 2-3 and 3 as images); a storage descriptor of several levels is legal but unusual.
        if (image) r.view.level_count = 1;
        TexSlot& slot = (image ? g.storage : g.sampled)[id];
        if (vk_lifetime_on()) {  // run --lifetime-check: the slot must hold the view this command's texture resolves to now (a stale hit is a descriptor of another or a dead image)
            VkLifetimeBind bind;
            bind.image = image;
            bind.id = id;
            bind.texture = r.texture;
            bind.slot_texture = slot.texture;
            bind.slot_texture_id = slot.serial;
            bind.slot_view = slot.view;
            bind.view = vk_texture_view(*r.texture, r.view);
            bind.image_rec = &vk_texture_image(*r.texture);
            bind.cache_hit = slot.texture == r.texture && slot.key == r.key && slot.view;
            bind.value = vk_queue_open_value(q);
            bind.queue = q.index;
            vk_lifetime_bind(bind);
        }
        write_texture_slot(g, q, slot, id, r, image);
    }
    // The command is recorded into the command buffer that is open NOW. A settle_entry above submits the open one when it rewrites a slot that buffer used, so stamps taken
    // earlier in this function can name a buffer this command is not in. Every sampler, texture and image slot this command uses, and every image's use, is therefore stamped
    // here with the final value: an earlier stamp let a later rewrite of the slot, or the destruction of a texture the game finalized right after this command, go ahead while
    // this command still ran (M4j's resets at scene changes, in a narrower window; found by Sonnet reading bind_handles). Before M4j only vk_texture_prepare noted image uses.
    {
        const u64 value = vk_queue_open_value(q);
        for (size_t i = 0; i < textures.size(); ++i) {
            TexSlot& slot = (textures[i].second ? g.storage : g.sampled)[items[i].id];
            slot.used_value = value;
            slot.used_queue = q.index;
            gpu_use_note(vk_texture_image(*textures[i].first.texture).use, q, value);
        }
        for (size_t s = 0; s < stages.size(); ++s)
            for (const u32 h : uses[s].textures) {
                SamplerSlot& slot = g.samplers[h >> 20];
                if (!slot.sampler) continue;
                slot.used_value = value;
                slot.used_queue = q.index;
            }
        if (bindless && (g.bindless.value != value || g.bindless.queue != q.index)) {  // the pools' slots too, when a settle above moved the command to another buffer
            const auto hold = nvn_texture_hold();
            stamp_pools(g, q);
        }
    }
}

// run --dump-targets: one line naming a draw or dispatch by its stages (the first 12 digits of each stage's hash) and the textures and images its stages read (id:NVN format:NVN
// target:size:levels, and the sampler id of a texture), for the dump that follows it.
std::string describe_work(DrawState& d, std::span<const StageBinding* const> stages, std::span<const ShaderRow* const> rows, const char* kind, u32 count) {
    std::string text = std::format("{} {}:", kind, count);
    {  // the state that decides what the draw does to its target: blend (target 0), depth, culling
        auto field = [](u32 word, u32 low, u32 count) { return (word >> low) & ((1u << count) - 1); };
        text += std::format(" blend[on={:x}", field(d.color_state, 8, 8));
        if (d.blend_set[0])
            text += std::format(" rgb {} {} {} a {} {} {}", field(d.blend[0][1], 0, 7), field(d.blend[0][1], 8, 7), field(d.blend[0][0], 24, 3), field(d.blend[0][1], 16, 7), field(d.blend[0][1], 24, 7), field(d.blend[0][0], 28, 3));
        text += std::format("] depth[test={} write={} func={}] cull={} mask={:x}", field(d.depth_stencil[0], 0, 1), field(d.depth_stencil[0], 1, 1), field(d.depth_stencil[0], 4, 4), field(d.polygon, 0, 2), d.channel_mask);
    }
    for (const ShaderRow* row : rows) text += std::format(" {}={}", row->kind == ShaderKind::Vertex ? "vs" : row->kind == ShaderKind::Pixel ? "ps" : row->kind == ShaderKind::Compute ? "cs" : "ts", row->hash.substr(0, 12));
    if (kind[0] == 'd' && kind[1] == 'r') {  // a draw: the vertex attributes the vertex stage reads (location=NVN format:stream:offset) and each stream's stride
        text += " attributes[";
        for (u32 i = 0; i < d.attrib_count && i < 32; ++i)
            if ((rows[0]->input_locations >> i) & 1) text += std::format(" {}=f{}:s{}:o{}", i, d.attrib[i].format, d.attrib[i].stream, d.attrib[i].offset);
        text += " ] strides[";
        for (u32 i = 0; i < d.stream_count && i < 32; ++i) text += std::format(" {}", d.stream[i].stride);
        text += " ]";
    }
    for (size_t s = 0; s < stages.size(); ++s) {
        const StageUse use = handles_used(*stages[s], *rows[s]);
        for (const bool image : {false, true}) {
            const HandleList& list = image ? use.images : use.textures;
            if (list.empty()) continue;
            text += image ? " images[" : " textures[";
            for (const u32 h : list) {
                const Registered r = registered_texture(d, h & 0xFFFFF, "a handle");
                const NvnTexture& t = *r.texture;
                if (!image) vk_dump_note_sampled(*r.texture);
                text += std::format(" {}:f{}:t{}:{}x{}x{}:l{}{}", t.id, r.view.format ? r.view.format : t.format, t.target, t.width, t.height, t.depth, t.levels, image ? "" : std::format(":s{}", h >> 20));
            }
            text += " ]";
        }
    }
    return text;
}

// run --gpu-sync: what a command binds besides the buffers of its note, as text for the report of a command that did not finish: the render targets and the textures and images of
// each stage (creation id : NVN format : NVN target : size : levels, and the sampler id of a texture).
std::string sync_detail(VkQueueData& q, DrawState& d, std::span<const StageBinding* const> stages, std::span<const ShaderRow* const> rows) {
    std::string text;
    const RecordState& r = *q.record;
    for (size_t i = 0; i < r.colors.size(); ++i)
        if (r.colors[i].texture) {
            const NvnTexture& t = *r.colors[i].texture;
            text += std::format("{}render target {}: texture {} f{} {}x{}x{} l{}", text.empty() ? "" : "; ", i, t.id, t.format, t.width, t.height, t.depth, t.levels);
        }
    if (r.depth.texture) text += std::format("{}depth target: texture {} f{} {}x{}", text.empty() ? "" : "; ", r.depth.texture->id, r.depth.texture->format, r.depth.texture->width, r.depth.texture->height);
    for (size_t s = 0; s < stages.size(); ++s) {
        const StageUse use = handles_used(*stages[s], *rows[s]);
        for (const bool image : {false, true}) {
            const HandleList& list = image ? use.images : use.textures;
            if (list.empty()) continue;
            text += std::format("{}{} {}:", text.empty() ? "" : "; ", rows[s]->kind == ShaderKind::Vertex ? "vertex stage" : rows[s]->kind == ShaderKind::Pixel ? "pixel stage" : rows[s]->kind == ShaderKind::Compute ? "compute stage" : "stage", image ? "images" : "textures");
            for (const u32 h : list) {
                const Registered reg = registered_texture(d, h & 0xFFFFF, "a handle");
                const NvnTexture& t = *reg.texture;
                text += std::format(" id{}=texture {} f{} t{} {}x{}x{} l{} (view: level {}+{}, layer {}+{}){}", h & 0xFFFFF, t.id, reg.view.format ? reg.view.format : t.format, t.target, t.width, t.height, t.depth, t.levels, reg.view.base_level, reg.view.level_count ? reg.view.level_count : t.levels - reg.view.base_level,
                                reg.view.base_layer, reg.view.layer_count, image ? "" : std::format(" sampler {}", h >> 20));
                if (image && vk_diag_trace_on()) {
                    // A size query (TXQ) on an image handle goes through the SAMPLED arrays and the type table, which the runtime writes only for texture handles: what is there under this id
                    // (the texture an earlier draw left, or nothing).
                    const u32 id = h & 0xFFFFF;
                    Globals& g = globals();
                    std::string held = "nothing (no sampled descriptor was ever written under this id)";
                    if (id < g.sampled.size() && g.sampled[id].view) {
                        const TexSlot& slot = g.sampled[id];
                        bool live = false;
                        nvn_textures_for_each([&](const NvnTexture& other) { live |= &other == slot.texture && other.id == slot.serial; });
                        held = std::format("texture {} (class {}, written for a texture handle by a draw at some time), that texture is {}", slot.serial, slot.cls, live ? "alive, its image exists" : "FINALIZED: the descriptor holds a view of a destroyed or dead image");
                    }
                    text += std::format(" [TXQ path of image id {}: type table says {}; sampled array holds {}]", id, id < kSampledCount ? g.type_table_mapped[id] : 0u, held);
                }
            }
        }
    }
    return text.empty() ? "no render target, texture or image" : text;
}

// ---- the driver's banks, the uniform buffers and the per-stage descriptor sets ------------------------------------------------------

constexpr u32 kStorageBase[kNvnStages] = {0x11, 0x51, 0x41, 0x21, 0x31, 0x31};  // c0's first storage descriptor (in 16-byte units) per NVN stage (knowledge/README.md)
// A compute stage's uniform buffer i is also a 16-byte {address, address >> 32, size} descriptor, at c0[(0x21 + i) * 16] (sdk 0x472780 writes the driver's compute bank shadow at word
// 0x84 + 4 i; its sibling at 0x4728a0 writes the storage descriptors at word 0xc4 + 4 i), whatever the bank c[3 + i] does: the hardware's compute launch has room for the banks c3 to c7
// only, so the shader reads a block of a higher binding through that address (a load of the address pair, then global loads at the block's offsets).
constexpr u32 kComputeUniformBase = 0x21;
// c0[0x644] of a vertex stage is the draw's base instance (gl_BaseInstance). The driver writes it there (and the base vertex at 0x640) for an instanced draw with a base:
// nvnCommandBufferDrawElementsInstanced (sdk 0x46db50) and DrawArraysInstanced (0x46dab0) first call MME macro 16 with the word offset 0x190 (= 0x640 / 4), then the draw
// macro with the base vertex and base instance as its last parameters. Maxwell's instance id (ALD 0x2f8) does not include the base; all 15 of the game's stages that read
// c0[0x644] (all vertex stages) add it to the instance id just loaded and use it for nothing else (an index into instance transforms). Here the draw passes the base instance
// as Vulkan's firstInstance, so the InstanceIndex the translator reads for ALD 0x2f8 already includes it: the word stays 0 and their sum is Maxwell's. (No stage reads 0x640.)
constexpr u32 kBaseInstanceOffset = 0x644;

struct VertexFormats {
    VkFormat format[32]{};
    u32 widths[32]{};
};

VertexFormats vertex_formats(const DrawState& d, const ShaderRow& vertex) {
    VertexFormats result;
    for (u32 i = 0; i < d.attrib_count && i < 32; ++i) {
        if (!(vertex.input_locations & (1u << i)) || !d.attrib[i].format) continue;
        std::string why;
        if (!vk_vertex_format(d.attrib[i].format, result.format[i], result.widths[i], why)) vk_stop("vertex attribute", why);
    }
    return result;
}

// `groups`: a dispatch's group counts (x, y, z), which a compute stage reads from c0[0x200], [0x204] and [0x208]: the grid size (the pattern in the game's code is `group y * c0[0x200] +
// group x`, the linear index of a workgroup; it is the only meaning of the word that fits every read, and the runtime does not give any other word of c0 a value).
VkDescriptorSet build_stage_set(Context& c, VkQueueData& q, DrawState& d, u32 nvn_stage, const ShaderRow& row, const u32* groups = nullptr, const VertexFormats* vertex = nullptr) {
    (void)c;
    Globals& g = globals();
    SlotData& slot = slot_data(q);
    const StageBinding& binding = d.stage[nvn_stage];
    const u64 value = vk_queue_open_value(q);
    if (slot.ring_used + kBankBytes > kRingBytes) vk_stop("draw", "the ring of the driver's constant banks of one command buffer is full");
    if (slot.sets_used >= kSetsPerSlot) vk_stop("draw", "the descriptor sets of one command buffer are used up");
    // The words of the driver's bank c0 the stage reads that the runtime does not know the meaning of stop the run (never a made-up value): the runtime fills the storage buffer
    // descriptors, 8 bytes of address at (base + i) * 16.
    for (const u32 offset : row.c0) {
        const u32 index = offset / 16;
        if (groups && offset >= 0x200 && offset < 0x20C && offset % 4 == 0) continue;
        if (groups && index >= kComputeUniformBase && index < kComputeUniformBase + 16 && offset % 16 < 8) continue;  // a uniform buffer's address (the size word is not read by any stage)
        if (!groups && nvn_stage == 0 && offset == kBaseInstanceOffset) continue;  // the base instance: 0 (see kBaseInstanceOffset)
        if (index < kStorageBase[nvn_stage] || index >= kStorageBase[nvn_stage] + 16 || offset % 16 >= 8) {
            std::string bound;  // what the game has bound for this stage, for the evidence of what the word is
            for (u32 i = 0; i < 16; ++i)
                if (binding.uniform[i].bound) bound += std::format(" uniform {}: 0x{:x}+0x{:x};", i, binding.uniform[i].address, binding.uniform[i].size);
            for (u32 i = 0; i < 16; ++i)
                if (binding.storage[i].bound) bound += std::format(" storage {}: 0x{:x}+0x{:x};", i, binding.storage[i].address, binding.storage[i].size);
            vk_stop("draw", std::format("stage {} ({}) reads c0 offset 0x{:x}, which is not a storage buffer descriptor of its stage: the runtime has no meaning for it. Bound for the stage:{}", row.hash.substr(0, 12),
                                        shader_kind_name(row.kind), offset, bound));
        }
    }
    if (row.c0_indirect) vk_stop("draw", std::format("stage {} reads c0 with a register offset", row.hash.substr(0, 12)));
    for (const u32 offset : row.c2) {  // c2 holds the texture handles at 0x20 + 8 i and the image handles at 0x120 + 8 i
        const bool texture = offset >= 0x20 && offset < 0x120 && (offset - 0x20) % 8 == 0, image = offset >= 0x120 && offset < 0x320 && (offset - 0x120) % 8 == 0;
        if (!texture && !image) vk_stop("draw", std::format("stage {} ({}) reads c2 offset 0x{:x}, which is not a texture or image handle: the runtime has no meaning for it", row.hash.substr(0, 12), shader_kind_name(row.kind), offset));
    }
    if (row.c2_indirect) vk_stop("draw", std::format("stage {} reads c2 with a register offset", row.hash.substr(0, 12)));
    // c0 and c2 for this stage and draw
    const u64 c0_offset = slot.ring_used, c2_offset = slot.ring_used + kC0Bytes;
    slot.ring_used += kBankBytes;
    u8* c0 = slot.ring_mapped + c0_offset;
    u8* c2 = slot.ring_mapped + c2_offset;
    std::memset(c0, 0, kBankBytes);
    if (groups) std::memcpy(c0 + 0x200, groups, 12);
    // A stage that reads a storage buffer's descriptor takes its address from it: an unbound slot reads as address 0, and a load or store through it faults the GPU (a device loss,
    // not a wrong picture), so a slot the game never bound stops the run here, by name.
    for (const u32 offset : row.c0) {
        const u32 index = offset / 16;
        if (groups && offset >= 0x200 && offset < 0x20C) continue;
        if (!groups && nvn_stage == 0 && offset == kBaseInstanceOffset) continue;  // not a storage descriptor: the base instance, left 0
        if (groups && index >= kComputeUniformBase && index < kComputeUniformBase + 16) {
            if (!binding.uniform[index - kComputeUniformBase].bound)
                vk_stop("draw", std::format("stage {} ({}) reads uniform buffer slot {} through c0 offset 0x{:x}, which the game has not bound for this stage: its address would be 0", row.hash.substr(0, 12), shader_kind_name(row.kind),
                                            index - kComputeUniformBase, offset));
            continue;
        }
        const u32 slot_index = index - kStorageBase[nvn_stage];
        if (!binding.storage[slot_index].bound)
            vk_stop("draw", std::format("stage {} ({}) reads storage buffer slot {} (c0 offset 0x{:x}), which the game has not bound for this stage: its address would be 0", row.hash.substr(0, 12), shader_kind_name(row.kind), slot_index, offset));
    }
    for (u32 i = 0; i < 16; ++i) {
        const BufferRange& s = binding.storage[i];
        if (!s.bound) continue;
        // only the descriptors the stage reads (a buffer bound earlier that this stage never reads may be in a pool the game has finalized since)
        if (std::none_of(row.c0.begin(), row.c0.end(), [&](u32 offset) { return offset / 16 == kStorageBase[nvn_stage] + i; })) continue;
        const u32 at = (kStorageBase[nvn_stage] + i) * 16;
        if (at + 16 > kC0Bytes) vk_stop("draw", std::format("storage buffer {} of stage {} falls at c0 offset 0x{:x}, past the {} bytes of the bank the runtime fills", i, nvn_stage, at, kC0Bytes));
        const u32 size32 = static_cast<u32>(std::min<u64>(s.size, 0xFFFFFFFFull));
        std::memcpy(c0 + at, &s.address, 8);
        std::memcpy(c0 + at + 8, &size32, 4);
        const VkBufferRange range = vk_resolve(s.address, std::max<u64>(s.size, 1), "BindStorageBuffer");
        gpu_use_note(range.pool->use, q, value);
    }
    if (groups) {  // the compute stage's uniform buffer descriptors, the same layout, the ones the stage reads
        for (u32 i = 0; i < 16; ++i) {
            const BufferRange& u = binding.uniform[i];
            if (!u.bound) continue;
            if (std::none_of(row.c0.begin(), row.c0.end(), [&](u32 offset) { return offset / 16 == kComputeUniformBase + i; })) continue;
            const u32 at = (kComputeUniformBase + i) * 16;
            const u32 size32 = static_cast<u32>(std::min<u64>(u.size, 0xFFFFFFFFull));
            std::memcpy(c0 + at, &u.address, 8);
            std::memcpy(c0 + at + 8, &size32, 4);
            const VkBufferRange range = vk_resolve(u.address, std::max<u64>(u.size, 1), "BindUniformBuffer");
            gpu_use_note(range.pool->use, q, value);
        }
    }
    for (u32 i = 0; i < 64; ++i) {
        if (binding.texture_bound & (u64{1} << i)) {
            const u32 at = 0x20 + 8 * i;
            if (at + 8 > kC2Bytes) vk_stop("draw", "a texture handle past the bytes of c2 the runtime fills");
            std::memcpy(c2 + at, &binding.texture[i], 4);
        }
        if (binding.image_bound & (u64{1} << i)) {
            const u32 at = 0x120 + 8 * i;
            if (at + 8 > kC2Bytes) vk_stop("draw", "an image handle past the bytes of c2 the runtime fills");
            std::memcpy(c2 + at, &binding.image[i], 4);
        }
    }
    u32 uint_textures, sint_textures;
    integer_textures(d, binding, row, uint_textures, sint_textures);
    std::memcpy(c2 + kUnsignedTextureMask, &uint_textures, 4);
    std::memcpy(c2 + kSignedTextureMask, &sint_textures, 4);
    if (vertex) std::memcpy(c2 + kVertexFormatWords, vertex->widths, sizeof vertex->widths);
    vmaFlushAllocation(vk().vma, slot.ring_allocation, c0_offset, kBankBytes);
    // the set
    VkDescriptorSetLayout layout = g.creator->bank_layout(static_cast<u32>(row.kind));
    VkDescriptorSetAllocateInfo allocate{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    allocate.descriptorPool = slot.pool;
    allocate.descriptorSetCount = 1;
    allocate.pSetLayouts = &layout;
    VkDescriptorSet set;
    vk_check(vkAllocateDescriptorSets(vk().device, &allocate, &set), "vkAllocateDescriptorSets (banks)");
    ++slot.sets_used;
    bump(stats().set_allocations);
    std::array<VkDescriptorBufferInfo, 18> infos{};
    std::array<VkWriteDescriptorSet, 17> writes{};
    u32 n = 0;
    const VkBuffer ring = slot.ring;
    const bool interpolating = !groups && vk_interp_on();  // graphics stages only, while the frame-rate enhancement interpolates
    for (u32 bank = 0; bank < 18; ++bank) {
        if (bank == 1) continue;
        VkDescriptorBufferInfo& info = infos[bank];
        info = {VK_NULL_HANDLE, 0, VK_WHOLE_SIZE};
        if (bank == 0) info = {ring, c0_offset, kC0Bytes};
        else if (bank == 2) info = {ring, c2_offset, kC2Bytes};
        else {
            const BufferRange& u = binding.uniform[bank - 3];
            if (u.bound && u.size && (row.banks & (1u << bank))) {  // only the banks the stage reads
                const u64 range_size = std::min<u64>(u.size, g.max_uniform_range);
                VkBufferRange range;  // one pool lookup for the stop and the range
                if (!vk_resolve_if_mapped(u.address, range_size, "BindUniformBuffer", range))
                    vk_stop("BindUniformBuffer", std::format("stage {} ({}) reads bank c{} (uniform buffer {}), bound at 0x{:x}+0x{:x} at present {}, and that address is in no memory pool ({})", row.hash.substr(0, 12),
                                                             shader_kind_name(row.kind), bank, bank - 3, u.address, u.size, vk_diag_present_now(), nvn_describe_address(u.address)));
                if (range.offset % g.min_uniform_alignment != 0) vk_stop("draw", std::format("uniform buffer {} of stage {} is at pool offset 0x{:x}, not a multiple of the device's {}-byte uniform buffer alignment", bank - 3, nvn_stage, range.offset, g.min_uniform_alignment));
                gpu_use_note(range.pool->use, q, value);
                info = {range.buffer, range.offset, range_size};
                if (interpolating && range.pool->host_visible && range.pool->pool) {
                    // The frame-rate enhancement: the draw binds the words of this buffer between the game's last two states (vk_interpolate.h), in the ring, when they are not the game's own.
                    InterpRing interp_ring{slot.ring_mapped, &slot.ring_used, kRingBytes - 5 * kBankBytes, g.min_uniform_alignment, slot.ring_allocation, &slot, slot.generation};
                    const InterpBank blend = vk_interp_bank(nvn_stage, bank, u.address, reinterpret_cast<const u32*>(range.pool->pool->memory + range.offset), range_size, interp_ring);
                    if (blend.blended) info = {ring, blend.offset, range_size};
                }
            }
        }
        VkWriteDescriptorSet& w = writes[n++];
        w = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        w.dstSet = set;
        w.dstBinding = bank;
        w.descriptorCount = 1;
        w.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        w.pBufferInfo = &infos[bank];
    }
    vkUpdateDescriptorSets(vk().device, n, writes.data(), 0, nullptr);
    return set;
}

// ---- the render state ---------------------------------------------------------------------------------------------------------------------

constexpr u32 bits(u32 word, u32 lo, u32 count) { return (word >> lo) & ((1u << count) - 1u); }

// What an attribute with no format (or no state) reads: (0, 0, 0, 1), as a fetch of a disabled attribute does.
VkBuffer default_attribute_buffer() {
    static VkBuffer buffer = VK_NULL_HANDLE;
    if (!buffer) {
        VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        info.size = 16;
        info.usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT;
        VmaAllocationCreateInfo allocation{};
        allocation.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST;
        allocation.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
        VmaAllocation memory;
        VmaAllocationInfo result{};
        vk_check(vmaCreateBuffer(vk().vma, &info, &allocation, &buffer, &memory, &result), "vmaCreateBuffer (default attribute)");
        const float value[4] = {0.0f, 0.0f, 0.0f, 1.0f};
        std::memcpy(result.pMappedData, value, 16);
        vmaFlushAllocation(vk().vma, memory, 0, 16);
    }
    return buffer;
}

struct DrawInfo {
    u32 mode = 0;
    bool indexed = false;
    u32 index_type = 0;
    u32 count = 0, first = 0;
    u64 index_address = 0;
    s32 base_vertex = 0;
    u32 base_instance = 0, instance_count = 1;
};

u32 device_word(u32 offset) {
    NvnDevice* device = nvn_device();
    return device ? *reinterpret_cast<const u32*>(device->storage + offset) : 0;
}

}  // namespace

// The window origin mode word at the start of the device's storage (sdk 0x44f4c0 to 0x44f614): 0 is NVN's default, the lower left (1: the upper left).
bool vk_origin_lower_left() { return device_word(0) == 0; }

namespace {

// What a draw's recording of dynamic state did: the calls made and the ones skipped because the command buffer held their arguments already (DynamicShadow).
struct CallTally {
    u32 made = 0, skipped = 0;
};
// Calls `call` when `now` is not what the command buffer holds for this state, and tallies which.
template <class T, class Call>
void set_if_changed(CallTally& tally, Last<T>& last, const T& now, Call&& call) {
    if (last.changed(now)) {
        call();
        ++tally.made;
    } else {
        ++tally.skipped;
    }
}
template <class T, u32 N, class Call>
void set_array_if_changed(CallTally& tally, LastArray<T, N>& last, const T* now, u32 n, Call&& call) {
    if (last.changed(now, n)) {
        call();
        ++tally.made;
    } else {
        ++tally.skipped;
    }
}

void emit_state(Context& c, VkQueueData& q, VkCommandBuffer cb, DynamicShadow& shadow, CallTally& tally, DrawState& d, const DrawInfo& draw, const ShaderRow& vertex, const VertexFormats& formats) {
    (void)c;
    RecordState& r = *q.record;
    const u32 colors = static_cast<u32>(r.colors.size());
    // ---- rasterization
    const u32 polygon = d.polygon;
    VkCullModeFlags cull;
    if (!nvn::cull_mode(bits(polygon, 0, 2), cull)) vk_stop("draw", std::format("an NVN cull face of {}", bits(polygon, 0, 2)));
    VkPolygonMode fill;
    if (!nvn::polygon_mode(bits(polygon, 3, 2), fill)) vk_stop("draw", std::format("an NVN polygon mode of {}", bits(polygon, 3, 2)));
    note_value(StateField::PolygonCullFace, bits(polygon, 0, 2));
    note_value(StateField::PolygonFrontFace, bits(polygon, 2, 1));
    note_value(StateField::PolygonMode, bits(polygon, 3, 2));
    VkPrimitiveTopology topology;
    if (!nvn::topology(draw.mode, topology)) vk_stop("draw", std::format("a draw with the NVN primitive {} (Vulkan has no line loop, quads or polygon)", draw.mode));
    note_value(StateField::DrawPrimitive, draw.mode);
    set_if_changed(tally, shadow.rasterizer_discard, d.rasterizer_discard ? VK_TRUE : VK_FALSE, [&] { vkCmdSetRasterizerDiscardEnable(cb, d.rasterizer_discard ? VK_TRUE : VK_FALSE); });
    set_if_changed(tally, shadow.cull, cull, [&] { vkCmdSetCullMode(cb, cull); });
    // NVN's winding is the window's: with the lower-left origin (the default) it is GL's, which is Vulkan's other sense (see the viewport below)
    const VkFrontFace front_face = ((bits(polygon, 2, 1) != 0) != vk_origin_lower_left()) != nvn_options().debug_flip_front_face ? VK_FRONT_FACE_COUNTER_CLOCKWISE : VK_FRONT_FACE_CLOCKWISE;
    set_if_changed(tally, shadow.front_face, front_face, [&] { vkCmdSetFrontFace(cb, front_face); });
    set_if_changed(tally, shadow.topology, topology, [&] { vkCmdSetPrimitiveTopology(cb, topology); });
    set_if_changed(tally, shadow.polygon_mode, fill, [&] { vkCmdSetPolygonModeEXT(cb, fill); });
    // the clamp and the clip are one state of the game's (depth clamp on means clip off), so one shadow holds both
    const VkBool32 depth_clamp = d.depth_clamp ? VK_TRUE : VK_FALSE;
    set_if_changed(tally, shadow.depth_clamp, depth_clamp, [&] {
        vkCmdSetDepthClampEnableEXT(cb, depth_clamp);
        vkCmdSetDepthClipEnableEXT(cb, d.depth_clamp ? VK_FALSE : VK_TRUE);
    });
    // never varies: the depth mode is NEAR_IS_ZERO (checked below): clip depth is 0 to w, Vulkan's own; NVN has no alpha-to-one; the provoking vertex is the last
    set_if_changed(tally, shadow.constants, 1u, [&] {
        vkCmdSetDepthClipNegativeOneToOneEXT(cb, VK_FALSE);
        vkCmdSetAlphaToOneEnableEXT(cb, VK_FALSE);
        vkCmdSetProvokingVertexModeEXT(cb, VK_PROVOKING_VERTEX_MODE_LAST_VERTEX_EXT);
    });
    {
        const u32 enables = bits(polygon, 15, 4);
        const u32 want = fill == VK_POLYGON_MODE_POINT ? 1u : (fill == VK_POLYGON_MODE_LINE ? 2u : 4u);
        note_value(StateField::PolygonOffsetEnables, enables);
        const VkBool32 bias_enable = (enables & want) ? VK_TRUE : VK_FALSE;
        set_if_changed(tally, shadow.depth_bias_enable, bias_enable, [&] { vkCmdSetDepthBiasEnable(cb, bias_enable); });
        const std::array<float, 3> bias = {d.polygon_offset_units, d.polygon_offset_clamp, d.polygon_offset_factor};
        set_if_changed(tally, shadow.depth_bias, bias, [&] { vkCmdSetDepthBias(cb, bias[0], bias[1], bias[2]); });
    }
    set_if_changed(tally, shadow.line_width, d.line_width, [&] { vkCmdSetLineWidth(cb, d.line_width); });
    // the samples are the targets' (the multisample state's own counts say the same when the game is right)
    VkSampleCountFlagBits samples = VK_SAMPLE_COUNT_1_BIT;
    for (const Target& t : r.colors)
        if (t.texture) samples = vk_texture_image(*t.texture).samples;
    if (r.depth.texture) samples = vk_texture_image(*r.depth.texture).samples;
    set_if_changed(tally, shadow.samples, samples, [&] { vkCmdSetRasterizationSamplesEXT(cb, samples); });
    const VkSampleMask mask = d.sample_mask;
    set_if_changed(tally, shadow.sample_mask, std::array<u32, 2>{static_cast<u32>(samples), mask}, [&] { vkCmdSetSampleMaskEXT(cb, samples, &mask); });
    const VkBool32 alpha_to_coverage = d.multisample_set && bits(d.multisample[0], 1, 1) ? VK_TRUE : VK_FALSE;
    set_if_changed(tally, shadow.alpha_to_coverage, alpha_to_coverage, [&] { vkCmdSetAlphaToCoverageEnableEXT(cb, alpha_to_coverage); });
    // ---- depth and stencil
    VkCompareOp depth_func;
    if (!nvn::compare_op(bits(d.depth_stencil[0], 4, 4), depth_func)) vk_stop("draw", std::format("an NVN depth func of {}", bits(d.depth_stencil[0], 4, 4)));
    note_value(StateField::DepthTestEnable, bits(d.depth_stencil[0], 0, 1));
    note_value(StateField::DepthWriteEnable, bits(d.depth_stencil[0], 1, 1));
    note_value(StateField::DepthFunc, bits(d.depth_stencil[0], 4, 4));
    note_value(StateField::StencilTestEnable, bits(d.depth_stencil[0], 2, 1));
    const VkBool32 depth_test = bits(d.depth_stencil[0], 0, 1) ? VK_TRUE : VK_FALSE, depth_write = bits(d.depth_stencil[0], 1, 1) ? VK_TRUE : VK_FALSE;
    set_if_changed(tally, shadow.depth_test, depth_test, [&] { vkCmdSetDepthTestEnable(cb, depth_test); });
    set_if_changed(tally, shadow.depth_write, depth_write, [&] { vkCmdSetDepthWriteEnable(cb, depth_write); });
    set_if_changed(tally, shadow.depth_compare, depth_func, [&] { vkCmdSetDepthCompareOp(cb, depth_func); });
    const VkBool32 bounds_test = d.depth_bounds_enable ? VK_TRUE : VK_FALSE;
    set_if_changed(tally, shadow.depth_bounds_test, bounds_test, [&] { vkCmdSetDepthBoundsTestEnable(cb, bounds_test); });
    set_if_changed(tally, shadow.depth_bounds, std::array<float, 2>{d.depth_bounds[0], d.depth_bounds[1]}, [&] { vkCmdSetDepthBounds(cb, d.depth_bounds[0], d.depth_bounds[1]); });
    const VkBool32 stencil_test = bits(d.depth_stencil[0], 2, 1) ? VK_TRUE : VK_FALSE;
    set_if_changed(tally, shadow.stencil_test, stencil_test, [&] { vkCmdSetStencilTestEnable(cb, stencil_test); });
    for (u32 face = 0; face < 2; ++face) {
        const u32 w1 = d.depth_stencil[1];
        const u32 shift = face == 0 ? 0 : 16;
        VkCompareOp func;
        VkStencilOp fail, pass, depth_fail;
        if (!nvn::compare_op(bits(w1, shift, 4), func) || !nvn::stencil_op(bits(w1, shift + 4, 4), fail) || !nvn::stencil_op(bits(w1, shift + 8, 4), pass) || !nvn::stencil_op(bits(w1, shift + 12, 4), depth_fail))
            vk_stop("draw", std::format("an NVN stencil func or op in 0x{:08x}", w1));
        const VkStencilFaceFlags faces = face == 0 ? VK_STENCIL_FACE_FRONT_BIT : VK_STENCIL_FACE_BACK_BIT;
        set_if_changed(tally, shadow.stencil_op[face], std::array<u32, 4>{static_cast<u32>(fail), static_cast<u32>(pass), static_cast<u32>(depth_fail), static_cast<u32>(func)},
                       [&] { vkCmdSetStencilOp(cb, faces, fail, pass, depth_fail, func); });
        set_if_changed(tally, shadow.stencil_compare_mask[face], d.stencil_value_mask[face], [&] { vkCmdSetStencilCompareMask(cb, faces, d.stencil_value_mask[face]); });
        set_if_changed(tally, shadow.stencil_write_mask[face], d.stencil_write_mask[face], [&] { vkCmdSetStencilWriteMask(cb, faces, d.stencil_write_mask[face]); });
        set_if_changed(tally, shadow.stencil_reference[face], d.stencil_ref[face], [&] { vkCmdSetStencilReference(cb, faces, d.stencil_ref[face]); });
    }
    // ---- colour blending, per attachment
    if (colors) {
        std::array<VkBool32, 8> enable{};
        std::array<VkColorBlendEquationEXT, 8> equation{};
        std::array<VkColorComponentFlags, 8> write{};
        const u32 enables = bits(d.color_state, 8, 8);
        for (u32 i = 0; i < colors && i < 8; ++i) {
            enable[i] = (enables >> i) & 1 ? VK_TRUE : VK_FALSE;
            u32 src_rgb = 2, dst_rgb = 1, src_a = 2, dst_a = 1, mode_rgb = 1, mode_a = 1;  // the driver's defaults: ONE, ZERO, ADD
            if (d.blend_set[i]) {
                src_rgb = bits(d.blend[i][1], 0, 7);
                dst_rgb = bits(d.blend[i][1], 8, 7);
                src_a = bits(d.blend[i][1], 16, 7);
                dst_a = bits(d.blend[i][1], 24, 7);
                mode_rgb = bits(d.blend[i][0], 24, 3);
                mode_a = bits(d.blend[i][0], 28, 3);
            }
            if (enable[i]) {
                note_value(StateField::BlendSrcRgb, src_rgb);
                note_value(StateField::BlendDstRgb, dst_rgb);
                note_value(StateField::BlendSrcAlpha, src_a);
                note_value(StateField::BlendDstAlpha, dst_a);
                note_value(StateField::BlendEquationRgb, mode_rgb);
                note_value(StateField::BlendEquationAlpha, mode_a);
            }
            VkColorBlendEquationEXT& e = equation[i];
            if (!nvn::blend_factor(src_rgb, e.srcColorBlendFactor) || !nvn::blend_factor(dst_rgb, e.dstColorBlendFactor) || !nvn::blend_factor(src_a, e.srcAlphaBlendFactor) ||
                !nvn::blend_factor(dst_a, e.dstAlphaBlendFactor) || !nvn::blend_op(mode_rgb, e.colorBlendOp) || !nvn::blend_op(mode_a, e.alphaBlendOp))
                vk_stop("draw", std::format("an NVN blend function or equation out of nvn_enums.h's tables (src {}/{}, dst {}/{}, equation {}/{})", src_rgb, src_a, dst_rgb, dst_a, mode_rgb, mode_a));
            const u32 nibble = bits(d.channel_mask, 4 * i, 4);
            write[i] = ((nibble & 1) ? VK_COLOR_COMPONENT_R_BIT : 0) | ((nibble & 2) ? VK_COLOR_COMPONENT_G_BIT : 0) | ((nibble & 4) ? VK_COLOR_COMPONENT_B_BIT : 0) | ((nibble & 8) ? VK_COLOR_COMPONENT_A_BIT : 0);
        }
        const u32 n = std::min(colors, 8u);
        set_array_if_changed(tally, shadow.blend_enable, enable.data(), n, [&] { vkCmdSetColorBlendEnableEXT(cb, 0, n, enable.data()); });
        set_array_if_changed(tally, shadow.blend_equation, equation.data(), n, [&] { vkCmdSetColorBlendEquationEXT(cb, 0, n, equation.data()); });
        set_array_if_changed(tally, shadow.color_write_mask, write.data(), n, [&] { vkCmdSetColorWriteMaskEXT(cb, 0, n, write.data()); });
    }
    const u32 logic = bits(d.color_state, 16, 8);
    VkLogicOp logic_op;
    if (!nvn::logic_op(logic, logic_op)) vk_stop("draw", std::format("an NVN logic op of {}", logic));
    note_value(StateField::LogicOp, logic);
    const VkBool32 logic_enable = logic != 3 ? VK_TRUE : VK_FALSE;
    set_if_changed(tally, shadow.logic_op_enable, logic_enable, [&] { vkCmdSetLogicOpEnableEXT(cb, logic_enable); });
    set_if_changed(tally, shadow.logic_op, logic_op, [&] { vkCmdSetLogicOpEXT(cb, logic_op); });
    set_if_changed(tally, shadow.blend_constants, std::array<float, 4>{d.blend_color[0], d.blend_color[1], d.blend_color[2], d.blend_color[3]}, [&] { vkCmdSetBlendConstants(cb, d.blend_color); });
    // ---- viewports and scissors. The window origin is the device's: NVN's default (the game leaves it) is the lower left, where window y runs up from row 0 of the render target's
    // memory, which is Vulkan's own mapping of NDC y = -1 to row 0, so the viewport and the scissors need no change. What does change is the winding (GL's counter-clockwise, in
    // coordinates that run up, is Vulkan's clockwise, which computes its area with the other sign) and the display: a window with a lower-left origin is shown flipped
    // vertically (vk_present's screenshot does it). Evidence: the first logo frame came out upside down in memory with the viewport flipped, upright after the flip at present.
    note_value(StateField::DeviceWindowOriginMode, device_word(0));
    note_value(StateField::DeviceDepthMode, device_word(4));
    if (device_word(4) != 1) vk_stop("draw", std::format("the depth mode is {}: only NEAR_IS_ZERO (1) is built (the game sets it at start)", device_word(4)));
    const u32 count = std::max(d.viewport_count, 1u);
    std::array<VkViewport, 16> viewports;  // the first `count` are set below; the rest are never read
    std::array<VkRect2D, 16> scissors;
    for (u32 i = 0; i < count && i < 16; ++i) {
        const float near_depth = d.depth_range[i][0], far_depth = d.depth_range[i][1];
        viewports[i] = {d.viewport[i][0], d.viewport[i][1], d.viewport[i][2], d.viewport[i][3], near_depth, far_depth};
        const s32 x = std::max(d.scissor[i][0], 0), y = std::max(d.scissor[i][1], 0);
        scissors[i] = {{x, y}, {static_cast<u32>(std::max(d.scissor[i][2] - (x - d.scissor[i][0]), 0)), static_cast<u32>(std::max(d.scissor[i][3] - (y - d.scissor[i][1]), 0))}};
    }
    set_array_if_changed(tally, shadow.viewports, viewports.data(), std::min(count, 16u), [&] { vkCmdSetViewportWithCount(cb, count, viewports.data()); });
    set_array_if_changed(tally, shadow.scissors, scissors.data(), std::min(count, 16u), [&] { vkCmdSetScissorWithCount(cb, count, scissors.data()); });
    // ---- vertex input
    std::array<VkVertexInputBindingDescription2EXT, 32> bindings;  // the first binding_count and attribute_count are set below; the rest are never read
    std::array<VkVertexInputAttributeDescription2EXT, 64> attributes;
    u32 binding_count = 0, attribute_count = 0;
    std::array<bool, 32> binding_seen{};
    for (u32 i = 0; i < 32; ++i)
        if (formats.format[i] != VK_FORMAT_UNDEFINED) binding_seen[d.attrib[i].stream] = true;
    const u32 fallback = static_cast<u32>(std::find(binding_seen.begin(), binding_seen.end(), false) - binding_seen.begin());
    for (u32 i = 0; i < 32; ++i) {
        if (!(vertex.input_locations & (1u << i))) continue;
        if (formats.format[i] == VK_FORMAT_UNDEFINED) note_value(StateField::VertexInputWithoutAttribute, i);
        else note_value(formats.widths[i] ? StateField::VertexAttributeFormatInteger : StateField::VertexAttributeFormat, d.attrib[i].format);
        for (u32 integer = 0; integer <= 1; ++integer) {
            const bool enabled = formats.format[i] != VK_FORMAT_UNDEFINED;
            const bool active = enabled && integer == (formats.widths[i] != 0);
            auto& out = attributes[attribute_count];
            out = {VK_STRUCTURE_TYPE_VERTEX_INPUT_ATTRIBUTE_DESCRIPTION_2_EXT};
            out.location = attribute_count++;
            out.binding = enabled ? d.attrib[i].stream : fallback;
            out.offset = enabled ? d.attrib[i].offset : 0;
            // The unselected input only needs a legal, in-bounds fetch. One byte fits every enabled attribute.
            out.format = active ? formats.format[i] : integer ? VK_FORMAT_R8_UINT : enabled ? VK_FORMAT_R8_UNORM : VK_FORMAT_R32G32B32A32_SFLOAT;
            binding_seen[out.binding] = true;
        }
    }
    for (u32 s = 0; s < 32; ++s) {
        if (!binding_seen[s]) continue;
        const VertexStreamState& st = d.stream[s];
        VkVertexInputBindingDescription2EXT& out = bindings[binding_count++];
        out = {VK_STRUCTURE_TYPE_VERTEX_INPUT_BINDING_DESCRIPTION_2_EXT};
        out.binding = s;
        out.stride = s == fallback ? 0 : st.stride;
        out.inputRate = s != fallback && st.divisor ? VK_VERTEX_INPUT_RATE_INSTANCE : VK_VERTEX_INPUT_RATE_VERTEX;
        out.divisor = 1;
        note_value(StateField::VertexStreamDivisor, st.divisor);
        if (s != fallback && st.divisor > 1) vk_stop("draw", std::format("vertex stream {} has the instance divisor {}: only 0 and 1 are built", s, st.divisor));
    }
    {
        // the arguments of the call, compared without the structure types and chain pointers (which never vary, and whose structures have padding)
        std::array<VertexBindingKey, 32> binding_keys;
        std::array<VertexAttributeKey, 64> attribute_keys;
        for (u32 i = 0; i < binding_count; ++i) binding_keys[i] = {bindings[i].binding, bindings[i].stride, static_cast<u32>(bindings[i].inputRate), bindings[i].divisor};
        for (u32 i = 0; i < attribute_count; ++i) attribute_keys[i] = {attributes[i].location, attributes[i].binding, static_cast<u32>(attributes[i].format), attributes[i].offset};
        const bool bindings_changed = shadow.vertex_bindings.changed(binding_keys.data(), binding_count);  // both are taken: neither comparison may skip the other's update
        const bool attributes_changed = shadow.vertex_attributes.changed(attribute_keys.data(), attribute_count);
        if (bindings_changed || attributes_changed) {
            vkCmdSetVertexInputEXT(cb, binding_count, bindings.data(), attribute_count, attributes.data());
            ++tally.made;
        } else {
            ++tally.skipped;
        }
    }
    for (u32 b = 0; b < binding_count; ++b) {
        const u32 s = bindings[b].binding;
        VkBuffer buffer = VK_NULL_HANDLE;
        VkDeviceSize offset = 0, size = VK_WHOLE_SIZE;
        if (s == fallback) {  // the default attribute: one vec4 (0, 0, 0, 1) that every vertex reads (stride 0)
            buffer = default_attribute_buffer();
            size = 16;
        } else if (d.vertex_buffer[s].bound && d.vertex_buffer[s].size) {
            const VkBufferRange range = vk_resolve(d.vertex_buffer[s].address, d.vertex_buffer[s].size, "BindVertexBuffer");
            gpu_use_note(range.pool->use, q, vk_queue_open_value(q));
            buffer = range.buffer;
            offset = range.offset;
            size = d.vertex_buffer[s].size;
        }
        set_if_changed(tally, shadow.vertex_buffer[s], VertexBufferKey{buffer, offset, size}, [&] { vkCmdBindVertexBuffers2(cb, s, 1, &buffer, &offset, &size, nullptr); });
    }
    const bool restart = d.primitive_restart && draw.indexed;
    if (restart && d.primitive_restart_index != UINT32_MAX && !(draw.index_type == 1 && d.primitive_restart_index == UINT16_MAX))
        vk_stop("draw", std::format("primitive restart marker 0x{:x} is unsupported for NVN index type {}", d.primitive_restart_index, draw.index_type));
    set_if_changed(tally, shadow.primitive_restart, restart ? VK_TRUE : VK_FALSE, [&] { vkCmdSetPrimitiveRestartEnable(cb, restart); });
}

}  // namespace

// ---- the state commands --------------------------------------------------------------------------------------------------------------

namespace {

enum class S : u8 {
    None, BindProgram, BindUniformBuffer, BindUniformBuffers, BindStorageBuffer, BindStorageBuffers, BindTexture, BindTextures, BindImage, BindImages, BindVertexBuffer, BindVertexBuffers,
    BindVertexAttribState, BindVertexStreamState, BindBlendState, BindChannelMaskState, BindColorState, BindDepthStencilState, BindMultisampleState, BindPolygonState, SetTexturePool, SetSamplerPool,
    SetViewport, SetViewports, SetScissor, SetScissors, SetDepthRange, SetDepthRanges, SetBlendColor, SetAlphaRef, SetStencilMask, SetStencilRef, SetStencilValueMask, SetLineWidth, SetPointSize,
    SetPolygonOffsetClamp, SetPrimitiveRestart, SetRasterizerDiscard, SetSampleMask, SetDepthClamp, SetDepthBounds, SetPatchSize, SetInnerTessellationLevels, SetOuterTessellationLevels, Ignored
};

S classify_state(std::string_view name) {
    static const std::map<std::string_view, S, std::less<>> table = {
        {"BindProgram", S::BindProgram}, {"BindUniformBuffer", S::BindUniformBuffer}, {"BindUniformBuffers", S::BindUniformBuffers}, {"BindStorageBuffer", S::BindStorageBuffer},
        {"BindStorageBuffers", S::BindStorageBuffers}, {"BindTexture", S::BindTexture}, {"BindTextures", S::BindTextures}, {"BindImage", S::BindImage}, {"BindImages", S::BindImages},
        {"BindVertexBuffer", S::BindVertexBuffer}, {"BindVertexBuffers", S::BindVertexBuffers}, {"BindVertexAttribState", S::BindVertexAttribState}, {"BindVertexStreamState", S::BindVertexStreamState},
        {"BindBlendState", S::BindBlendState}, {"BindChannelMaskState", S::BindChannelMaskState}, {"BindColorState", S::BindColorState}, {"BindDepthStencilState", S::BindDepthStencilState},
        {"BindMultisampleState", S::BindMultisampleState}, {"BindPolygonState", S::BindPolygonState}, {"SetTexturePool", S::SetTexturePool}, {"SetSamplerPool", S::SetSamplerPool},
        {"SetViewport", S::SetViewport}, {"SetViewports", S::SetViewports}, {"SetScissor", S::SetScissor}, {"SetScissors", S::SetScissors}, {"SetDepthRange", S::SetDepthRange},
        {"SetDepthRanges", S::SetDepthRanges}, {"SetBlendColor", S::SetBlendColor}, {"SetAlphaRef", S::SetAlphaRef}, {"SetStencilMask", S::SetStencilMask}, {"SetStencilRef", S::SetStencilRef},
        {"SetStencilValueMask", S::SetStencilValueMask}, {"SetLineWidth", S::SetLineWidth}, {"SetPointSize", S::SetPointSize}, {"SetPolygonOffsetClamp", S::SetPolygonOffsetClamp},
        {"SetPrimitiveRestart", S::SetPrimitiveRestart}, {"SetRasterizerDiscard", S::SetRasterizerDiscard}, {"SetSampleMask", S::SetSampleMask}, {"SetDepthClamp", S::SetDepthClamp},
        {"SetDepthBounds", S::SetDepthBounds}, {"SetPatchSize", S::SetPatchSize}, {"SetInnerTessellationLevels", S::SetInnerTessellationLevels},
        {"SetOuterTessellationLevels", S::SetOuterTessellationLevels}, {"SetShaderScratchMemory", S::Ignored}, {"SetConservativeRasterEnable", S::Ignored}, {"SetConservativeRasterDilate", S::Ignored},
        {"SetSubpixelPrecisionBias", S::Ignored}, {"ResetCounter", S::Ignored}};
    const auto it = table.find(name);
    return it == table.end() ? S::None : it->second;
}

// The kind of each opcode, from the table made once from the command names (static initialisation is thread safe): a state command costs one load, and no name is compared. An opcode
// past the table is no command (name "?": None, which stops the run by name in vk_state_command).
S state_kind(u32 opcode) {
    static const std::vector<S> table = nvn_opcode_table<S>(classify_state);
    return opcode < table.size() ? table[opcode] : S::None;
}

u64 u64_of(const u32* words) { return u64{words[0]} | (u64{words[1]} << 32); }
float float_of(u32 word) {
    float f;
    std::memcpy(&f, &word, 4);
    return f;
}

void bind_range(BufferRange* ranges, u32 index, u64 address, u64 size, const char* what) {
    if (index >= 16) vk_stop("state", std::format("{} index {}: only 16 are built", what, index));
    ranges[index] = {address, size, address != 0};
}

}  // namespace

void vk_state_command(Context& c, VkQueueData& q, u32 opcode, std::string_view name, const u32* at, u32 words) {
    (void)c;
    (void)words;
    DrawState& d = q.record->draw;
    const S kind = state_kind(opcode);
    bump(stats().state_commands);
    switch (kind) {
        case S::None: vk_stop("command", std::format("nvnCommandBuffer{} is state this back end does not record yet", name));
        case S::Ignored: break;
        case S::BindProgram: {
            NvnProgram* program = nvn_object_at<NvnProgram>(u64_of(at + 1));
            const u32 mask = at[3];
            if (!program) vk_stop("BindProgram", "no program");
            for (u32 stage = 0; stage < kNvnStages; ++stage) {
                if (!(mask & (1u << stage))) continue;
                d.program[stage] = nullptr;
                for (const NvnShaderStage& s : program->stages) {
                    if (!s.row) vk_stop("BindProgram", std::format("a stage the game set (code at 0x{:x}) is not a stage of the shader files: nvn_program.cpp could not identify it (run `ttyd-tool shader --translate`?)", s.code_address));
                    if (nvn_stage_of_kind(s.row->kind) == stage) d.program[stage] = s.row;
                }
                d.stage[stage].shader = d.program[stage];
            }
            break;
        }
        case S::BindUniformBuffer: if (at[1] < kNvnStages) bind_range(d.stage[at[1]].uniform, at[2], u64_of(at + 3), u64_of(at + 5), "uniform buffer"); break;
        case S::BindStorageBuffer: if (at[1] < kNvnStages) bind_range(d.stage[at[1]].storage, at[2], u64_of(at + 3), u64_of(at + 5), "storage buffer"); break;
        case S::BindUniformBuffers:
        case S::BindStorageBuffers: {
            if (at[1] >= kNvnStages) break;
            const bool uniform = kind == S::BindUniformBuffers;
            for (u32 i = 0; i < at[3]; ++i) bind_range(uniform ? d.stage[at[1]].uniform : d.stage[at[1]].storage, at[2] + i, u64_of(at + 4 + 4 * i), u64_of(at + 6 + 4 * i), uniform ? "uniform buffer" : "storage buffer");
            break;
        }
        case S::BindTexture:
        case S::BindImage: {
            if (at[1] >= kNvnStages || at[2] >= 64) vk_stop("state", "a texture or image index past 64");
            StageBinding& b = d.stage[at[1]];
            (kind == S::BindTexture ? b.texture : b.image)[at[2]] = at[3];
            (kind == S::BindTexture ? b.texture_bound : b.image_bound) |= u64{1} << at[2];
            break;
        }
        case S::BindTextures:
        case S::BindImages: {
            if (at[1] >= kNvnStages || at[2] + at[3] > 64) vk_stop("state", "texture or image indices past 64");
            StageBinding& b = d.stage[at[1]];
            for (u32 i = 0; i < at[3]; ++i) {
                (kind == S::BindTextures ? b.texture : b.image)[at[2] + i] = at[4 + 2 * i];
                (kind == S::BindTextures ? b.texture_bound : b.image_bound) |= u64{1} << (at[2] + i);
            }
            break;
        }
        case S::BindVertexBuffer: if (at[1] < 32) d.vertex_buffer[at[1]] = {u64_of(at + 2), u64_of(at + 4), u64_of(at + 2) != 0}; break;
        case S::BindVertexBuffers:
            for (u32 i = 0; i < at[2] && at[1] + i < 32; ++i) d.vertex_buffer[at[1] + i] = {u64_of(at + 3 + 4 * i), u64_of(at + 5 + 4 * i), u64_of(at + 3 + 4 * i) != 0};
            break;
        case S::BindVertexAttribState:
            d.attrib_count = std::min(at[1], 32u);
            for (u32 i = 0; i < d.attrib_count; ++i) d.attrib[i] = {bits(at[2 + i], 0, 5), bits(at[2 + i], 21, 10), bits(at[2 + i], 7, 14)};
            break;
        case S::BindVertexStreamState:
            d.stream_count = std::min(at[1], 32u);
            for (u32 i = 0; i < d.stream_count; ++i) d.stream[i] = {at[2 + 2 * i], at[3 + 2 * i]};
            break;
        case S::BindBlendState: {
            const u32 target = bits(at[1], 0, 3);
            d.blend[target][0] = at[1];
            d.blend[target][1] = at[2];
            d.blend_set[target] = true;
            note_value(StateField::BlendStateTarget, target);
            break;
        }
        case S::BindChannelMaskState: d.channel_mask = at[1]; break;
        case S::BindColorState: d.color_state = at[1]; break;
        case S::BindDepthStencilState: d.depth_stencil[0] = at[1], d.depth_stencil[1] = at[2]; break;
        case S::BindMultisampleState:
            std::memcpy(d.multisample, at + 1, 24);
            d.multisample_set = true;
            break;
        case S::BindPolygonState: d.polygon = at[1]; break;
        case S::SetTexturePool: d.texture_pool = u64_of(at + 1); break;
        case S::SetSamplerPool: d.sampler_pool = u64_of(at + 1); break;
        case S::SetViewport:
            d.viewport[0][0] = static_cast<float>(static_cast<s32>(at[1]));
            d.viewport[0][1] = static_cast<float>(static_cast<s32>(at[2]));
            d.viewport[0][2] = static_cast<float>(static_cast<s32>(at[3]));
            d.viewport[0][3] = static_cast<float>(static_cast<s32>(at[4]));
            d.viewport_count = std::max(d.viewport_count, 1u);
            d.viewport_set = true;
            std::memcpy(q.record->viewport, at + 1, 16);
            break;
        case S::SetViewports:
            for (u32 i = 0; i < at[2] && at[1] + i < 16; ++i) {
                for (u32 k = 0; k < 4; ++k) d.viewport[at[1] + i][k] = float_of(at[3 + 4 * i + k]);
                d.viewport_count = std::max(d.viewport_count, at[1] + i + 1);
            }
            d.viewport_set = true;
            break;
        case S::SetScissor:
            for (u32 k = 0; k < 4; ++k) d.scissor[0][k] = static_cast<s32>(at[1 + k]);
            d.scissor_set = true;
            std::memcpy(q.record->scissor, at + 1, 16);
            q.record->scissor_set = true;
            break;
        case S::SetScissors:
            for (u32 i = 0; i < at[2] && at[1] + i < 16; ++i)
                for (u32 k = 0; k < 4; ++k) d.scissor[at[1] + i][k] = static_cast<s32>(at[3 + 4 * i + k]);
            if (at[1] == 0 && at[2] >= 1) {
                std::memcpy(q.record->scissor, at + 3, 16);
                q.record->scissor_set = true;
            }
            d.scissor_set = true;
            break;
        case S::SetDepthRange:
            d.depth_range[0][0] = float_of(at[1]);
            d.depth_range[0][1] = float_of(at[2]);
            break;
        case S::SetDepthRanges:
            for (u32 i = 0; i < at[2] && at[1] + i < 16; ++i) {
                d.depth_range[at[1] + i][0] = float_of(at[3 + 2 * i]);
                d.depth_range[at[1] + i][1] = float_of(at[4 + 2 * i]);
            }
            break;
        case S::SetBlendColor: for (u32 k = 0; k < 4; ++k) d.blend_color[k] = float_of(at[1 + k]); break;
        case S::SetAlphaRef: d.alpha_ref = float_of(at[1]); break;
        case S::SetStencilMask:
        case S::SetStencilRef:
        case S::SetStencilValueMask: {
            u32* target = kind == S::SetStencilMask ? d.stencil_write_mask : (kind == S::SetStencilRef ? d.stencil_ref : d.stencil_value_mask);
            if (at[1] & 1) target[0] = at[2];
            if (at[1] & 2) target[1] = at[2];
            break;
        }
        case S::SetLineWidth: d.line_width = float_of(at[1]); break;
        case S::SetPointSize: d.point_size = float_of(at[1]); break;
        case S::SetPatchSize:
            if (at[1] < 1 || at[1] > 32) vk_stop("SetPatchSize", std::format("a patch size of {} (1 to 32)", at[1]));
            d.patch_size = at[1];
            break;
        case S::SetInnerTessellationLevels: for (u32 k = 0; k < 2; ++k) d.tess_inner[k] = float_of(at[1 + k]); break;
        case S::SetOuterTessellationLevels: for (u32 k = 0; k < 4; ++k) d.tess_outer[k] = float_of(at[1 + k]); break;
        case S::SetPolygonOffsetClamp:
            d.polygon_offset_factor = float_of(at[1]);
            d.polygon_offset_units = float_of(at[2]);
            d.polygon_offset_clamp = float_of(at[3]);
            break;
        case S::SetPrimitiveRestart:
            d.primitive_restart = (at[1] & 0xFF) != 0;
            d.primitive_restart_index = at[2];
            break;
        case S::SetRasterizerDiscard: d.rasterizer_discard = (at[1] & 0xFF) != 0; break;
        case S::SetSampleMask: d.sample_mask = at[1]; break;
        case S::SetDepthClamp: d.depth_clamp = (at[1] & 0xFF) != 0; break;
        case S::SetDepthBounds:
            d.depth_bounds_enable = (at[1] & 0xFF) != 0;
            d.depth_bounds[0] = float_of(at[2]);
            d.depth_bounds[1] = float_of(at[3]);
            break;
    }
}

void vk_draw_render_targets_set(VkQueueData& q) {
    // The viewport and the scissor start as the targets' size (a command buffer that sets neither draws into the whole target).
    RecordState& r = *q.record;
    DrawState& d = r.draw;
    u32 width = ~0u, height = ~0u;
    auto fit = [&](const Target& t) {
        if (!t.texture) return;
        const VkImageRec& img = vk_texture_image(*t.texture);
        width = std::min(width, std::max(img.width >> t.view.base_level, 1u));
        height = std::min(height, std::max(img.height >> t.view.base_level, 1u));
    };
    for (const Target& t : r.colors) fit(t);
    fit(r.depth);
    if (width == ~0u) return;
    d.viewport[0][0] = 0.0f;
    d.viewport[0][1] = 0.0f;
    d.viewport[0][2] = static_cast<float>(width);
    d.viewport[0][3] = static_cast<float>(height);
    d.viewport_count = 1;
    d.scissor[0][0] = 0;
    d.scissor[0][1] = 0;
    d.scissor[0][2] = static_cast<s32>(width);
    d.scissor[0][3] = static_cast<s32>(height);
    d.viewport_set = d.scissor_set = false;
}

// ---- draws and dispatches ----------------------------------------------------------------------------------------------------------------

namespace {

// The buffers a stage reads through the driver's banks, for the command's note in the ring (and so in the crash forensics file): its storage slots (c0) and the uniform buffers of the banks it reads.
void note_bindings(VkDiagCommand& note, const DrawState& d, u32 nvn_stage, const ShaderRow& row) {
    const StageBinding& b = d.stage[nvn_stage];
    for (const u32 offset : row.c0) {
        const u32 slot = offset / 16 - kStorageBase[nvn_stage];
        if (slot >= 16 || !b.storage[slot].bound || note.storage_count >= 4) continue;
        bool seen = false;
        for (u32 i = 0; i < note.storage_count; ++i) seen |= note.storage[i].index == slot;
        if (!seen) note.storage[note.storage_count++] = {slot, b.storage[slot].address, b.storage[slot].size};
    }
    for (u32 bank = 3; bank < 18 && note.uniform_count < 3; ++bank)
        if (((row.banks >> bank) & 1) && b.uniform[bank - 3].bound) note.uniform[note.uniform_count++] = {bank, b.uniform[bank - 3].address, b.uniform[bank - 3].size, reinterpret_cast<u64>(vk_interp_shown(nvn_stage, bank))};
}

// The textures a stage binds at the slots it reads, and for a pixel stage its uniform buffers, into the note (VkDiagCommand::textures): what the report of a command the GPU did
// not finish names. Called after bind_handles, which resolved the same handles; only where the breadcrumbs can name a command (play), and with no hashing (a draw's cost).
void note_textures(VkDiagCommand& note, DrawState& d, u32 nvn_stage, const ShaderRow& row) {
    if (!vk().buffer_marker) return;
    const StageBinding& b = d.stage[nvn_stage];
    const NvnDescriptorPool* pool = texture_pool_of(d);
    for (const u32 offset : row.c2) {
        if (!pool || offset < 0x20 || offset >= 0x120 || (offset - 0x20) % 8 != 0 || note.texture_count >= std::size(note.textures)) continue;
        const u32 slot = (offset - 0x20) / 8;
        const u32 id = b.texture[slot] & 0xFFFFF;
        if (!(b.texture_bound & (u64{1} << slot)) || id >= pool->entries.size()) continue;
        const NvnDescriptorPool::Entry entry = nvn_descriptor_read(*pool, id);
        const NvnTexture* texture = entry.object ? nvn_object_at<NvnTexture>(entry.object) : nullptr;
        if (!texture) continue;
        const ViewState v = decode_view_state(entry.state);
        VkDiagCommand::Texture& t = note.textures[note.texture_count++];
        t.stage = static_cast<u8>(nvn_stage);
        t.slot = static_cast<u8>(slot);
        t.id = texture->id;
        t.format = v.has_format ? v.format : texture->format;
        t.width = texture->width;
        t.height = texture->height;
        t.depth = texture->depth;
        t.levels = static_cast<u8>(std::min<u32>(texture->levels, 255));
        t.base_level = static_cast<u8>(v.has_levels ? std::min<u32>(v.base_level, 255) : 0);
    }
    const u32 which = nvn_stage == 1 ? 1 : 0;
    for (u32 bank = 3; bank < 18 && note.stage_uniform_count[which] < 8; ++bank)
        if (((row.banks >> bank) & 1) && b.uniform[bank - 3].bound) note.stage_uniform[which][note.stage_uniform_count[which]++] = {bank, b.uniform[bank - 3].address, b.uniform[bank - 3].size};
    for (const u32 offset : row.c0) {
        const u32 slot = offset / 16 - kStorageBase[nvn_stage];
        if (slot >= 16 || !b.storage[slot].bound || note.stage_storage_count[which] >= 4) continue;
        bool seen = false;
        for (u32 i = 0; i < note.stage_storage_count[which]; ++i) seen |= note.stage_storage[which][i].index == slot;
        if (!seen) note.stage_storage[which][note.stage_storage_count[which]++] = {slot, b.storage[slot].address, b.storage[slot].size};
    }
}

// Which Draw* command an opcode is, from the table made once from the command names. Any other command that vk_command sends here (one named Draw... that is not built) is NotBuilt, which
// stops the run by name.
enum class DrawKind : u8 { NotBuilt, Arrays, ArraysInstanced, Elements, ElementsBaseVertex, ElementsInstanced };

DrawKind draw_kind_of_name(std::string_view name) {
    if (name == "DrawArrays") return DrawKind::Arrays;
    if (name == "DrawArraysInstanced") return DrawKind::ArraysInstanced;
    if (name == "DrawElements") return DrawKind::Elements;
    if (name == "DrawElementsBaseVertex") return DrawKind::ElementsBaseVertex;
    if (name == "DrawElementsInstanced") return DrawKind::ElementsInstanced;
    return DrawKind::NotBuilt;
}

DrawKind draw_kind(u32 opcode) {
    static const std::vector<DrawKind> table = nvn_opcode_table<DrawKind>(draw_kind_of_name);
    return opcode < table.size() ? table[opcode] : DrawKind::NotBuilt;
}

const ShaderRow& require_stage(DrawState& d, u32 stage, const char* what) {
    const ShaderRow* row = d.program[stage];
    if (!row) vk_stop("draw", std::format("a draw with no {} stage bound", what));
    return *row;
}

void push_parameters(VkCommandBuffer cb, VkQueueData& q, DrawState& d, s32 base_vertex, u32 base_instance) {
    u32 push[32] = {};
    std::memcpy(&push[16], d.tess_outer, 16);  // the tessellation levels the pass-through control stage sets (shader_passthrough_tess_control: bytes 64 to 83)
    std::memcpy(&push[20], d.tess_inner, 8);
    const u32 alpha = bits(d.color_state, 24, 4);
    push[0] = alpha == 0 ? 7 : alpha - 1;  // NVN's compare enum minus one (shader_translate.h)
    std::memcpy(&push[1], &d.alpha_ref, 4);
    const float height = static_cast<float>(q.record->area.extent.height);
    std::memcpy(&push[2], &height, 4);
    const float flip = 1.0f;  // FragCoord's y is the row of the target's memory in the lower-left mode too (see emit_state), as in Vulkan
    std::memcpy(&push[3], &flip, 4);
    push[4] = static_cast<u32>(base_vertex);
    push[5] = base_instance;
    const u64 guard = vk_diag_guard_address();  // the shader guard's flag buffer (a diagnostic: 0 when off)
    push[8] = static_cast<u32>(guard);
    push[9] = static_cast<u32>(guard >> 32);
    vkCmdPushConstants(cb, globals().layout, VK_SHADER_STAGE_ALL, 0, sizeof push, push);
}

// ---- the frame capture's record of a draw or dispatch (vk_framecap.h) ------------------------------------------------------------------

const char* blend_factor_name(VkBlendFactor f) {
    static const char* const names[] = {"ZERO", "ONE", "SRC_COLOR", "ONE_MINUS_SRC_COLOR", "DST_COLOR", "ONE_MINUS_DST_COLOR", "SRC_ALPHA", "ONE_MINUS_SRC_ALPHA", "DST_ALPHA", "ONE_MINUS_DST_ALPHA",
                                        "CONSTANT_COLOR", "ONE_MINUS_CONSTANT_COLOR", "CONSTANT_ALPHA", "ONE_MINUS_CONSTANT_ALPHA", "SRC_ALPHA_SATURATE", "SRC1_COLOR", "ONE_MINUS_SRC1_COLOR", "SRC1_ALPHA", "ONE_MINUS_SRC1_ALPHA"};
    return static_cast<u32>(f) < std::size(names) ? names[f] : "?";
}
const char* blend_op_name(VkBlendOp o) {
    static const char* const names[] = {"ADD", "SUBTRACT", "REVERSE_SUBTRACT", "MIN", "MAX"};
    return static_cast<u32>(o) < std::size(names) ? names[o] : "?";
}
const char* compare_name(VkCompareOp o) {
    static const char* const names[] = {"NEVER", "LESS", "EQUAL", "LESS_OR_EQUAL", "GREATER", "NOT_EQUAL", "GREATER_OR_EQUAL", "ALWAYS"};
    return static_cast<u32>(o) < std::size(names) ? names[o] : "?";
}
const char* stencil_op_name(VkStencilOp o) {
    static const char* const names[] = {"KEEP", "ZERO", "REPLACE", "INCREMENT_AND_CLAMP", "DECREMENT_AND_CLAMP", "INVERT", "INCREMENT_AND_WRAP", "DECREMENT_AND_WRAP"};
    return static_cast<u32>(o) < std::size(names) ? names[o] : "?";
}
const char* topology_name(VkPrimitiveTopology t) {
    static const char* const names[] = {"POINT_LIST", "LINE_LIST", "LINE_STRIP", "TRIANGLE_LIST", "TRIANGLE_STRIP", "TRIANGLE_FAN", "LINE_LIST_WITH_ADJACENCY", "LINE_STRIP_WITH_ADJACENCY", "TRIANGLE_LIST_WITH_ADJACENCY",
                                        "TRIANGLE_STRIP_WITH_ADJACENCY", "PATCH_LIST"};
    return static_cast<u32>(t) < std::size(names) ? names[t] : "?";
}
const char* wrap_name(VkSamplerAddressMode m) {
    static const char* const names[] = {"REPEAT", "MIRRORED_REPEAT", "CLAMP_TO_EDGE", "CLAMP_TO_BORDER", "MIRROR_CLAMP_TO_EDGE"};
    return static_cast<u32>(m) < std::size(names) ? names[m] : "?";
}
const char* stage_name(const ShaderRow& row) {
    switch (row.kind) {
        case ShaderKind::Vertex: return "vertex";
        case ShaderKind::Pixel: return "pixel";
        case ShaderKind::Compute: return "compute";
        case ShaderKind::TessEval: return "tessellation evaluation";
        case ShaderKind::TessControl: return "tessellation control";
        default: return "geometry";
    }
}

void sampler_json(JsonWriter& j, const u8* state) {
    u32 modes;
    std::memcpy(&modes, state + 44, 4);
    float lod_min, lod_max, bias, aniso, border[4];
    std::memcpy(&lod_min, state + 8, 4);
    std::memcpy(&lod_max, state + 12, 4);
    std::memcpy(&bias, state + 16, 4);
    std::memcpy(&aniso, state + 20, 4);
    std::memcpy(border, state + 28, 16);
    j.begin_object();
    const char* axes[3] = {"wrap_u", "wrap_v", "wrap_w"};
    for (u32 i = 0; i < 3; ++i) {
        VkSamplerAddressMode m;
        j.field(axes[i], nvn::wrap_mode((modes >> (4 * i)) & 0xF, m) ? wrap_name(m) : "?");
    }
    const u32 min = (modes >> 16) & 0xF, mag = (modes >> 20) & 0xF;
    VkFilter filter = VK_FILTER_NEAREST;
    VkSamplerMipmapMode mip = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    bool uses_mips = false;
    const bool known = nvn::min_filter(min, filter, mip, uses_mips);
    j.field("min_filter", known ? (filter == VK_FILTER_LINEAR ? "LINEAR" : "NEAREST") : "?").field("mip_filter", !known ? "?" : !uses_mips ? "NONE" : mip == VK_SAMPLER_MIPMAP_MODE_LINEAR ? "LINEAR" : "NEAREST");
    j.field("mag_filter", mag ? "LINEAR" : "NEAREST").field("lod_min", static_cast<double>(lod_min)).field("lod_max", static_cast<double>(lod_max)).field("lod_bias", static_cast<double>(bias)).field("max_anisotropy", static_cast<double>(aniso));
    if (((modes >> 24) & 3) == 1) {
        VkCompareOp op;
        j.field("compare", nvn::compare_op(modes >> 26, op) ? compare_name(op) : "?");
    }
    if (const u32 reduction = (modes >> 12) & 0xF) j.field("reduction", reduction == 1 ? "MIN" : reduction == 2 ? "MAX" : "?");
    j.key("border").begin_array();
    for (const float b : border) j.value(static_cast<double>(b));
    j.end_array().end_object();
}

void target_json(JsonWriter& j, const Target& t) {
    const VkImageRec& img = vk_texture_image(*t.texture);
    j.begin_object().field("texture", t.texture->id).field("nvn_format", t.view.format ? t.view.format : t.texture->format).field("size", std::format("{}x{}", std::max(img.width >> t.view.base_level, 1u), std::max(img.height >> t.view.base_level, 1u)));
    j.field("level", t.view.base_level).field("layer", t.view.base_layer).field("samples", static_cast<u32>(img.samples)).end_object();
}

// What a draw (or a dispatch, `draw` null) runs with, as one JSON object; the uniform buffers to read back, and every sampled texture noted (vk_framecap_sampled).
std::string capture_detail(VkQueueData& q, DrawState& d, const DrawInfo* draw, const u32* groups, std::span<const StageBinding* const> stages, std::span<const ShaderRow* const> rows, std::vector<FcUniform>& uniforms) {
    auto bits_of = [](u32 word, u32 lo, u32 count) { return (word >> lo) & ((1u << count) - 1u); };
    JsonWriter j;
    j.begin_object();
    if (draw) {
        VkPrimitiveTopology topology = VK_PRIMITIVE_TOPOLOGY_POINT_LIST;
        j.field("primitive", nvn::topology(draw->mode, topology) ? topology_name(topology) : "?").field("nvn_primitive", draw->mode).field("count", draw->count).field("first", draw->first);
        j.field("instances", draw->instance_count).field("base_vertex", static_cast<s64>(draw->base_vertex)).field("base_instance", draw->base_instance);
        if (draw->indexed) j.field("index_type", draw->index_type == 1 ? "u16" : draw->index_type == 2 ? "u32" : "u8").field("index_address", std::format("0x{:x}", draw->index_address));
        if (d.primitive_restart) j.field("primitive_restart_index", std::format("0x{:x}", d.primitive_restart_index));
    } else if (groups) {
        j.key("groups").begin_array().value(groups[0]).value(groups[1]).value(groups[2]).end_array();
        if (!rows.empty()) j.key("workgroup").begin_array().value(rows[0]->group[0]).value(rows[0]->group[1]).value(rows[0]->group[2]).end_array();
    }
    j.key("stages").begin_array();
    for (const ShaderRow* row : rows) {
        j.begin_object().field("stage", stage_name(*row)).field("hash", row->hash).field("inspect", std::format("ttyd-tool inspect --shader {}", row->hash.substr(0, 12)));

        j.field("draws_so_far", row->draws.load()).end_object();
    }
    j.end_array();
    if (draw) {
        const RecordState& r = *q.record;
        j.key("color_targets").begin_array();
        for (const Target& t : r.colors) {
            if (t.texture) target_json(j, t);
            else j.null();
        }
        j.end_array();
        if (r.depth.texture) {
            j.key("depth_target");
            target_json(j, r.depth);
        }
        j.key("blend").begin_array();
        const u32 enables = bits_of(d.color_state, 8, 8);
        for (u32 i = 0; i < r.colors.size() && i < 8; ++i) {
            const u32 mask = bits_of(d.channel_mask, 4 * i, 4);
            std::string write;
            for (u32 c = 0; c < 4; ++c)
                if (mask & (1u << c)) write += "RGBA"[c];
            j.begin_object().field("target", i).field("enabled", ((enables >> i) & 1) != 0).field("write_mask", write.empty() ? std::string("none") : write);
            if ((enables >> i) & 1) {
                u32 src_rgb = 2, dst_rgb = 1, src_a = 2, dst_a = 1, mode_rgb = 1, mode_a = 1;
                if (d.blend_set[i]) {
                    src_rgb = bits_of(d.blend[i][1], 0, 7);
                    dst_rgb = bits_of(d.blend[i][1], 8, 7);
                    src_a = bits_of(d.blend[i][1], 16, 7);
                    dst_a = bits_of(d.blend[i][1], 24, 7);
                    mode_rgb = bits_of(d.blend[i][0], 24, 3);
                    mode_a = bits_of(d.blend[i][0], 28, 3);
                }
                VkBlendFactor f;
                VkBlendOp o;
                j.field("color", std::format("{} * {} {} {} * {}", nvn::blend_factor(src_rgb, f) ? blend_factor_name(f) : "?", "src", nvn::blend_op(mode_rgb, o) ? blend_op_name(o) : "?", nvn::blend_factor(dst_rgb, f) ? blend_factor_name(f) : "?", "dst"));
                j.field("alpha", std::format("{} * {} {} {} * {}", nvn::blend_factor(src_a, f) ? blend_factor_name(f) : "?", "src", nvn::blend_op(mode_a, o) ? blend_op_name(o) : "?", nvn::blend_factor(dst_a, f) ? blend_factor_name(f) : "?", "dst"));
            }
            j.end_object();
        }
        j.end_array();
        j.key("blend_constant").begin_array();
        for (const float c : d.blend_color) j.value(static_cast<double>(c));
        j.end_array();
        if (const u32 logic = bits_of(d.color_state, 16, 8); logic != 3) j.field("logic_op", logic);
        {
            VkCompareOp func = VK_COMPARE_OP_ALWAYS;
            nvn::compare_op(bits_of(d.depth_stencil[0], 4, 4), func);
            j.key("depth").begin_object().field("test", bits_of(d.depth_stencil[0], 0, 1) != 0).field("write", bits_of(d.depth_stencil[0], 1, 1) != 0).field("func", compare_name(func));
            if (d.depth_bounds_enable) j.key("bounds").begin_array().value(static_cast<double>(d.depth_bounds[0])).value(static_cast<double>(d.depth_bounds[1])).end_array();
            j.field("clamp", d.depth_clamp).end_object();
        }
        if (bits_of(d.depth_stencil[0], 2, 1)) {
            j.key("stencil").begin_array();
            for (u32 face = 0; face < 2; ++face) {
                const u32 shift = face ? 16 : 0, w1 = d.depth_stencil[1];
                VkCompareOp func = VK_COMPARE_OP_ALWAYS;
                VkStencilOp fail = VK_STENCIL_OP_KEEP, pass = VK_STENCIL_OP_KEEP, depth_fail = VK_STENCIL_OP_KEEP;
                nvn::compare_op(bits_of(w1, shift, 4), func);
                nvn::stencil_op(bits_of(w1, shift + 4, 4), fail);
                nvn::stencil_op(bits_of(w1, shift + 8, 4), pass);
                nvn::stencil_op(bits_of(w1, shift + 12, 4), depth_fail);
                j.begin_object().field("face", face ? "back" : "front").field("func", compare_name(func)).field("fail", stencil_op_name(fail)).field("pass", stencil_op_name(pass)).field("depth_fail", stencil_op_name(depth_fail));
                j.field("ref", d.stencil_ref[face]).field("read_mask", d.stencil_value_mask[face]).field("write_mask", d.stencil_write_mask[face]).end_object();
            }
            j.end_array();
        }
        {
            const u32 polygon = d.polygon;
            const u32 cull = bits_of(polygon, 0, 2);
            j.key("raster").begin_object().field("cull", cull == 0 ? "none" : cull == 1 ? "front" : cull == 2 ? "back" : "front and back").field("front_face_nvn", bits_of(polygon, 2, 1) ? "clockwise" : "counter-clockwise");
            j.field("polygon_mode", bits_of(polygon, 3, 2) == 0 ? "point" : bits_of(polygon, 3, 2) == 1 ? "line" : "fill").field("depth_bias_enables", bits_of(polygon, 15, 4));
            if (d.polygon_offset_factor != 0 || d.polygon_offset_units != 0) j.field("depth_bias", std::format("factor {} units {} clamp {}", d.polygon_offset_factor, d.polygon_offset_units, d.polygon_offset_clamp));
            j.field("rasterizer_discard", d.rasterizer_discard).field("line_width", static_cast<double>(d.line_width)).field("alpha_to_coverage", d.multisample_set && bits_of(d.multisample[0], 1, 1));
            j.field("sample_mask", std::format("0x{:x}", d.sample_mask)).field("window_origin_lower_left", vk_origin_lower_left()).end_object();
        }
        j.key("viewport").begin_array();
        for (u32 i = 0; i < 4; ++i) j.value(static_cast<double>(d.viewport[0][i]));
        j.value(static_cast<double>(d.depth_range[0][0])).value(static_cast<double>(d.depth_range[0][1])).end_array();
        if (d.viewport_count > 1) j.field("viewport_count", d.viewport_count);
        j.key("scissor").begin_array().value(d.scissor[0][0]).value(d.scissor[0][1]).value(d.scissor[0][2]).value(d.scissor[0][3]).end_array();
        j.field("viewport_and_scissor_space", "render target memory: row 0 is the bottom of the picture when the origin is the lower left");
        j.key("vertex_attributes").begin_array();
        for (u32 i = 0; i < d.attrib_count && i < 32; ++i)
            if ((rows[0]->input_locations >> i) & 1) j.begin_object().field("location", i).field("nvn_format", d.attrib[i].format).field("stream", d.attrib[i].stream).field("offset", d.attrib[i].offset).end_object();
        j.end_array();
        j.key("vertex_streams").begin_array();
        for (u32 s = 0; s < d.stream_count && s < 32; ++s)
            if (d.vertex_buffer[s].bound) j.begin_object().field("stream", s).field("stride", d.stream[s].stride).field("divisor", d.stream[s].divisor).field("address", std::format("0x{:x}", d.vertex_buffer[s].address)).field("size", d.vertex_buffer[s].size).end_object();
        j.end_array();
    }
    j.key("textures").begin_array();
    for (size_t s = 0; s < stages.size(); ++s) {
        const StageUse use = handles_used(*stages[s], *rows[s]);
        for (const bool image : {false, true})
            for (const u32 h : image ? use.images : use.textures) {
                const Registered reg = registered_texture(d, h & 0xFFFFF, "a handle");
                const NvnTexture& t = *reg.texture;
                if (!image) vk_framecap_sampled(*reg.texture, reg.view.base_level, reg.view.level_count ? reg.view.level_count : t.levels - reg.view.base_level);
                j.begin_object().field("stage", stage_name(*rows[s])).field("kind", image ? "image" : "texture").field("id", h & 0xFFFFF).field("texture", t.id).field("nvn_format", reg.view.format ? reg.view.format : t.format);
                j.field("format", texel::format_name(vk_texture_image(*reg.texture).format)).field("nvn_target", reg.view.target != ~0u ? reg.view.target : t.target);
                j.field("size", std::format("{}x{}x{}", t.width, t.height, t.depth)).field("levels", t.levels);
                j.field("view", std::format("levels {}+{} layers {}+{} swizzle {}{}{}{}", reg.view.base_level, reg.view.level_count, reg.view.base_layer, reg.view.layer_count, reg.view.swizzle[0], reg.view.swizzle[1], reg.view.swizzle[2], reg.view.swizzle[3]));
                if (!image) {
                    const u32 sampler_id = h >> 20;
                    j.field("sampler", sampler_id);
                    if (NvnDescriptorPool* pool = sampler_pool_of(d); pool && sampler_id < pool->entries.size()) {
                        j.key("sampler_state");
                        sampler_json(j, nvn_descriptor_read(*pool, sampler_id).state);
                    }
                }
                j.end_object();
            }
    }
    j.end_array();
    j.key("uniform_buffers").begin_array();
    for (size_t s = 0; s < stages.size(); ++s)
        for (u32 i = 0; i < 16; ++i) {
            const BufferRange& u = stages[s]->uniform[i];
            if (!u.bound || u.size == 0) continue;
            const std::string label = std::format("{} c{}", stage_name(*rows[s]), 3 + i);
            j.begin_object().field("binding", label).field("address", std::format("0x{:x}", u.address)).field("size", u.size);
            // a binding the shader may never read can name memory the game has freed: noted, never resolved (vk_resolve stops the run)
            const NvnPool* pool = nvn_pool_at_gpu(u.address);
            if (pool && u.address - pool->gpu_base + std::min<u64>(u.size, 256) <= pool->size) {
                const VkBufferRange range = vk_resolve(u.address, std::min<u64>(u.size, 256), "the frame capture's read of a uniform buffer");
                // Capture copies even bindings the shader never uses. Keep their pools alive through that transfer.
                gpu_use_note(range.pool->use, q, vk_queue_open_value(q));
                uniforms.push_back({label, range.buffer, range.offset, u.size, u.address});
            } else {
                j.field("not_read", pool ? "the range runs past the end of its memory pool" : "the address is in no live memory pool (a stale binding)");
            }
            j.end_object();
        }
    j.end_array();
    j.key("storage_buffers").begin_array();
    for (size_t s = 0; s < stages.size(); ++s)
        for (u32 i = 0; i < 16; ++i) {
            const BufferRange& b = stages[s]->storage[i];
            if (b.bound && b.size) j.begin_object().field("stage", stage_name(*rows[s])).field("index", i).field("address", std::format("0x{:x}", b.address)).field("size", b.size).end_object();
        }
    j.end_array();
    j.end_object();
    return j.text();
}

}  // namespace

void vk_draw_command(Context& c, VkQueueData& q, u32 opcode, std::string_view name, const u32* at, u32 words) {
    (void)words;
    if (nvn_options().selftest) {  // a self-test's draws have no program: counted, not executed
        vk_count(kVcDrawsNotRendered);
        return;
    }
    DrawState& d = q.record->draw;
    DrawInfo draw;
    const DrawKind kind = draw_kind(opcode);
    switch (kind) {
        case DrawKind::Arrays:
            draw.mode = at[1];
            draw.first = at[2];
            draw.count = at[3];
            break;
        case DrawKind::ArraysInstanced:
            draw.mode = at[1];
            draw.first = at[2];
            draw.count = at[3];
            draw.base_instance = at[4];
            draw.instance_count = at[5];
            break;
        case DrawKind::Elements:
        case DrawKind::ElementsBaseVertex:
        case DrawKind::ElementsInstanced:
            draw.indexed = true;
            draw.mode = at[1];
            draw.index_type = at[2];
            draw.count = at[3];
            draw.index_address = u64_of(at + 4);
            if (kind != DrawKind::Elements) draw.base_vertex = static_cast<s32>(at[6]);
            if (kind == DrawKind::ElementsInstanced) {
                draw.base_instance = at[7];
                draw.instance_count = at[8];
            }
            break;
        case DrawKind::NotBuilt: vk_stop("draw", std::format("nvnCommandBuffer{} is not built", name));
    }
    {
        Stats& s = stats();
        bump(s.draws);
        if (draw.indexed) bump(s.indexed);
        if (draw.instance_count != 1) bump(s.instanced);
        if (draw.base_vertex != 0) bump(s.nonzero_base_vertex);
        if (draw.base_instance != 0) bump(s.nonzero_base_instance);
    }
    note_value(StateField::DrawBaseInstance, draw.base_instance);
    if (draw.count == 0 || draw.instance_count == 0) {
        bump(stats().skipped_empty);
        return;
    }
    RecordState& r = *q.record;
    const ShaderRow& vertex = require_stage(d, 0, "vertex");
    const ShaderRow* pixel = d.program[1];
    // The game's programs have no geometry stage and no tessellation control stage (the census found none); a tessellation evaluation stage gets the runtime's own pass-through
    // control stage (tess_control_object) and the NVN state's patch size and levels.
    const ShaderRow* tess_eval = d.program[4];
    if (d.program[2] || d.program[3]) vk_stop("draw", "a draw with a geometry or a tessellation control stage bound is not built (the game's programs have none)");
    if ((draw.mode == 14) != (tess_eval != nullptr)) vk_stop("draw", std::format("a draw of the NVN primitive {} with {} tessellation evaluation stage bound (patches need one, and nothing else takes one)", draw.mode, tess_eval ? "a" : "no"));
    const auto formats = vertex_formats(d, vertex);
    const VkShaderEXT vertex_object = vk_shader_object(vertex);
    const VkShaderEXT pixel_object = pixel ? vk_shader_object(*pixel) : VK_NULL_HANDLE;
    const VkShaderEXT tess_eval_object = tess_eval ? vk_shader_object(*tess_eval) : VK_NULL_HANDLE;
    const VkShaderEXT tess_control_object = tess_eval ? vk_tess_control_object(d.patch_size, tess_eval->input_locations) : VK_NULL_HANDLE;
    ++vertex.draws;
    if (pixel) ++pixel->draws;
    if (tess_eval) ++tess_eval->draws;
    Globals& g = globals();
    const StageBinding* binding_list[kMostStages] = {&d.stage[0]};  // the stages of this draw, in a fixed array: a draw allocates nothing for them
    const ShaderRow* row_list[kMostStages] = {&vertex};
    size_t stage_count = 1;
    if (tess_eval) {
        binding_list[stage_count] = &d.stage[4];
        row_list[stage_count++] = tess_eval;
    }
    if (pixel) {
        binding_list[stage_count] = &d.stage[1];
        row_list[stage_count++] = pixel;
    }
    const std::span<const StageBinding* const> bindings(binding_list, stage_count);
    const std::span<const ShaderRow* const> rows(row_list, stage_count);
    const bool interpolating = vk_interp_on();
    // The frame-rate enhancement (vk_interpolate.h) names the draw again in the next pass by its key: its programs, index buffer, counts and the textures it binds (bind_handles adds
    // those). The buffers of its vertex streams are not in it: a game that allocates them per frame moves them, and the draws that kept the key from one pass to the next were 99.3%
    // without them and 92.8% with them (knowledge/README.md).
    InterpHash key;
    u64 key_ticks = 0;
    if (interpolating) {
        const u64 started = vk_interp_ticks();
        for (const ShaderRow* row : rows) key.add(reinterpret_cast<u64>(row));
        key.add(draw.indexed ? draw.index_address : 0);
        key.add((u64{draw.index_type} << 32) | draw.mode);
        key.add((u64{draw.count} << 32) | draw.first);
        key.add((u64{static_cast<u32>(draw.base_vertex)} << 32) | draw.instance_count);
        key.add(draw.base_instance);
        key_ticks = vk_interp_ticks() - started;
    }
    {
        PerfScope zone(PerfZone::VkDescriptors);
        bind_handles(c, q, d, bindings, rows, interpolating ? &key : nullptr);
    }
    if (interpolating) {
        vk_interp_draw_begin(key.value, key_ticks);
    }
    if (vk_framecap_recording()) {
        std::vector<FcUniform> uniforms;
        std::string detail = capture_detail(q, d, &draw, nullptr, bindings, rows, uniforms);  // before the move: argument order is unspecified (right to left here)
        vk_framecap_detail(std::move(detail), std::move(uniforms));
    }
    if (vk_dump_recording()) vk_dump_note_draw(describe_work(d, bindings, rows, draw.indexed ? "draw-indexed" : "draw", draw.count));
    vk_begin_rendering(c, q);
    VkCommandBuffer cb = vk_queue_cb(q);
    SlotData& slot = slot_data(q);
    const u64 value = vk_queue_open_value(q);
    if (slot.bound_in != cb || slot.bound_value != value) {
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, g.layout, 0, 1, &g.set, 0, nullptr);
        slot.bound_in = cb;
        slot.bound_value = value;
    }
    DynamicShadow& shadow = dynamic_shadow(q, value);
    CallTally tally;
    {
        const VkShaderStageFlagBits stages[5] = {VK_SHADER_STAGE_VERTEX_BIT, VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT, VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT, VK_SHADER_STAGE_GEOMETRY_BIT, VK_SHADER_STAGE_FRAGMENT_BIT};
        const std::array<VkShaderEXT, 5> objects = {vertex_object, tess_control_object, tess_eval_object, VK_NULL_HANDLE, pixel_object};
        set_if_changed(tally, shadow.shaders, objects, [&] { vkCmdBindShadersEXT(cb, 5, stages, objects.data()); });
    }
    for (size_t s = 0; s < rows.size(); ++s) {
        PerfScope zone(PerfZone::VkDescriptors);
        const u32 stage = nvn_stage_of_kind(rows[s]->kind);
        const VkDescriptorSet set = build_stage_set(c, q, d, stage, *rows[s], nullptr, rows[s] == &vertex ? &formats : nullptr);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, g.layout, 1 + static_cast<u32>(rows[s]->kind), 1, &set, 0, nullptr);
    }
    push_parameters(cb, q, d, draw.base_vertex, draw.base_instance);
    emit_state(c, q, cb, shadow, tally, d, draw, vertex, formats);
    if (tess_eval) {
        set_if_changed(tally, shadow.patch_control_points, d.patch_size, [&] { vkCmdSetPatchControlPointsEXT(cb, d.patch_size); });
        if (vk().tess_domain_origin)
            set_if_changed(tally, shadow.tessellation_domain_origin, 1u, [&] { vkCmdSetTessellationDomainOriginEXT(cb, VK_TESSELLATION_DOMAIN_ORIGIN_LOWER_LEFT); });  // the window origin is the lower left (emit_state)
    }
    bump(stats().dynamic_calls_made, tally.made);
    bump(stats().dynamic_calls_skipped, tally.skipped);
    {
        VkDiagCommand note;
        note.kind = draw.indexed ? "draw indexed" : "draw";
        note.stages[0] = &vertex;
        note.stages[1] = pixel;
        note.a = draw.count;
        note.b = draw.instance_count;
        note.c = static_cast<u32>(draw.base_vertex);
        note.d = draw.mode;
        note.queue = q.index;
        note_bindings(note, d, 0, vertex);
        note_textures(note, d, 0, vertex);
        if (pixel) note_textures(note, d, 1, *pixel);
        const u64 seq = vk_diag_mark(cb, note);
        if (vk_diag_gpu_sync_on() || vk_diag_trace_on()) vk_diag_detail(seq, sync_detail(q, d, bindings, rows));
        vk_diag_trace(seq);
    }
    vk_framecap_query_begin(cb);
    if (draw.indexed) {
        VkIndexType type;
        u32 bytes;
        if (!nvn::index_type(draw.index_type, type, bytes)) vk_stop("draw", std::format("an index type of {} (NVN's 0 is bytes, which need VK_EXT_index_type_uint8)", draw.index_type));
        const u64 size = u64{draw.count} * bytes;
        const VkBufferRange range = vk_resolve(draw.index_address, size, "DrawElements");
        gpu_use_note(range.pool->use, q, value);
        vkCmdBindIndexBuffer2KHR(cb, range.buffer, range.offset, size, type);
        vkCmdDrawIndexed(cb, draw.count, draw.instance_count, 0, draw.base_vertex, draw.base_instance);
    } else {
        vkCmdDraw(cb, draw.count, draw.instance_count, draw.first, draw.base_instance);
    }
    vk_framecap_query_end(cb);
    vk_count(kVcDraws);
    (void)r;
}

void vk_dispatch_command(Context& c, VkQueueData& q, const u32* at) {
    if (nvn_options().selftest) {
        vk_count(kVcDispatchesNotRendered);
        return;
    }
    DrawState& d = q.record->draw;
    const ShaderRow& compute = require_stage(d, 5, "compute");
    const StageBinding* const binding = &d.stage[5];
    const ShaderRow* const row = &compute;
    const std::span<const StageBinding* const> bindings(&binding, 1);
    const std::span<const ShaderRow* const> rows(&row, 1);
    bump(stats().dispatches);
    const VkShaderEXT object = vk_shader_object(compute);
    ++compute.draws;
    Globals& g = globals();
    vk_end_rendering(q);
    {
        PerfScope zone(PerfZone::VkDescriptors);
        bind_handles(c, q, d, bindings, rows);
    }
    if (vk_framecap_recording()) {  // the frame capture: the state, and the images the stage can write (read back after it)
        std::vector<FcUniform> uniforms;
        std::string detail = capture_detail(q, d, nullptr, at + 1, bindings, rows, uniforms);
        vk_framecap_detail(std::move(detail), std::move(uniforms));
        for (const u32 h : handles_used(d.stage[5], compute).images) {
            const Registered r = registered_texture(d, h & 0xFFFFF, "an image handle");
            vk_framecap_writes(q, *r.texture, r.view);
        }
    }
    VkCommandBuffer cb = vk_queue_cb(q);
    SlotData& slot = slot_data(q);
    const u64 value = vk_queue_open_value(q);
    vk_barrier_all(cb);
    const VkPipelineBindPoint point = VK_PIPELINE_BIND_POINT_COMPUTE;
    vkCmdBindDescriptorSets(cb, point, g.layout, 0, 1, &g.set, 0, nullptr);
    slot.bound_in = VK_NULL_HANDLE;  // the graphics bind point's copy is separate: bound again at the next draw
    const VkShaderStageFlagBits stage = VK_SHADER_STAGE_COMPUTE_BIT;
    vkCmdBindShadersEXT(cb, 1, &stage, &object);  // the compute stage only: the graphics stages stay bound, so DynamicShadow's record of them stays true (no invalidation)
    const VkDescriptorSet set = build_stage_set(c, q, d, 5, compute, at + 1);
    vkCmdBindDescriptorSets(cb, point, g.layout, 1 + static_cast<u32>(ShaderKind::Compute), 1, &set, 0, nullptr);
    push_parameters(cb, q, d, 0, 0);
    {
        VkDiagCommand note;
        note.kind = "dispatch";
        note.stages[0] = &compute;
        note.a = at[1];
        note.b = at[2];
        note.c = at[3];
        note.queue = q.index;
        note_bindings(note, d, 5, compute);
        note_textures(note, d, 5, compute);
        const u64 seq = vk_diag_mark(cb, note);
        if (vk_diag_gpu_sync_on() || vk_diag_trace_on()) vk_diag_detail(seq, sync_detail(q, d, bindings, rows));
        vk_diag_trace(seq);
    }
    vk_framecap_query_begin(cb);
    vkCmdDispatch(cb, at[1], at[2], at[3]);
    vk_framecap_query_end(cb);
    vk_barrier_all(cb);
    if (vk_dump_recording()) {  // the images the stage can write, after it ran
        vk_dump_note_draw(describe_work(d, bindings, rows, "dispatch", at[1] * at[2] * at[3]));
        const StageUse use = handles_used(d.stage[5], compute);
        for (const u32 h : use.images) {
            const Registered r = registered_texture(d, h & 0xFFFFF, "an image handle");
            vk_dump_image(q, *r.texture, r.view, "dispatch-image");
        }
    }
    (void)value;
    vk_count(kVcDispatches);
}

std::string vk_draw_slots_text() {
    const Globals* g = g_globals_made.load(std::memory_order_acquire);
    if (!g) return "(the global arrays were never made)\n";
    const auto hold = nvn_texture_try_hold(500);  // the slots name textures; a live one stays alive while this is held
    if (!hold.owns_lock()) return "(the texture lock stayed busy for 500 ms: the entries are not listed)\n";
    std::string text;
    u32 dead[2] = {}, entries[2] = {};
    for (u32 array = 0; array < 2; ++array) {
        const std::vector<TexSlot>& slots = array == 0 ? g->sampled : g->storage;
        for (u32 id = 0; id < slots.size(); ++id) {
            const TexSlot& s = slots[id];
            if (!s.view) continue;
            ++entries[array];
            // a pointer that a newer texture reuses is told apart by the creation id the entry kept
            const bool alive = nvn_texture_is_live_held(s.texture) && s.texture->id == s.serial;
            if (!alive) {
                ++dead[array];
                text += std::format("  {} {}: texture #{} (view class {}), NO LONGER ALIVE; last used by queue {} at timeline value {}\n", array == 0 ? "texture" : "image", id, s.serial, s.cls, s.used_queue, s.used_value);
            } else {
                const NvnTexture& t = *s.texture;
                text += std::format("  {} {}: texture #{} (NVN format {}, {}x{}x{}, {} levels, view class {}); last used by queue {} at timeline value {}\n", array == 0 ? "texture" : "image", id, t.id, t.format, t.width,
                                    t.height, t.depth, t.levels, s.cls, s.used_queue, s.used_value);
            }
        }
    }
    return std::format("{} texture entries hold a view ({} of a texture no longer alive), {} image entries ({} no longer alive):\n", entries[0], dead[0], entries[1], dead[1]) + text;
}

bool vk_draw_slot_full(VkQueueData& q) {
    if (!q.cb || !q.draw_data) return false;
    const SlotData& s = queue_draw(q).slot[q.open_slot];
    constexpr u32 kMostSetsPerCommand = 5;  // a draw builds one per stage it runs (vertex, tessellation, pixel: 3 at most), a dispatch one
    return s.sets_used + kMostSetsPerCommand > kSetsPerSlot || s.ring_used + kMostSetsPerCommand * kBankBytes + (vk_interp_on() ? kBlendReserve : 0) > kRingBytes;
}

void vk_draw_state_invalidate(VkQueueData& q) {
    if (q.draw_data) static_cast<QueueDraw*>(q.draw_data)->shadow.value = 0;  // dynamic_shadow starts the next draw's shadow empty
}

void vk_draw_slot_reset(VkQueueData& q, u32 slot) {
    if (!q.draw_data) return;
    SlotData& s = queue_draw(q).slot[slot];
    if (s.pool) vkResetDescriptorPool(vk().device, s.pool, 0);
    s.ring_used = 0;
    ++s.generation;
    s.sets_used = 0;
    s.bound_in = VK_NULL_HANDLE;
}

void vk_draw_queue_destroy(VkQueueData& q) {
    if (!q.draw_data) return;
    QueueDraw* qd = static_cast<QueueDraw*>(q.draw_data);
    VkContext& v = vk();
    for (SlotData& s : qd->slot) {
        if (s.pool) vkDestroyDescriptorPool(v.device, s.pool, nullptr);
        if (s.ring) vmaDestroyBuffer(v.vma, s.ring, s.ring_allocation);
    }
    delete qd;
    q.draw_data = nullptr;
}

void vk_draw_report(JsonWriter& json) {
    Stats& s = stats();
    const auto n = [](const std::atomic<u64>& counter) { return counter.load(std::memory_order_relaxed); };
    json.key("draws").begin_object().field("rendered", n(s.draws)).field("indexed", n(s.indexed)).field("instanced", n(s.instanced)).field("empty_skipped", n(s.skipped_empty)).field("dispatches", n(s.dispatches));
    json.field("state_commands_recorded", n(s.state_commands)).field("draws_with_a_base_vertex", n(s.nonzero_base_vertex)).field("draws_with_a_base_instance", n(s.nonzero_base_instance));
    json.field("dynamic_state_calls_made", n(s.dynamic_calls_made)).field("dynamic_state_calls_skipped_as_held", n(s.dynamic_calls_skipped));
    json.field("texture_descriptor_writes", n(s.texture_descriptor_writes)).field("descriptor_slots_of_textures_made_again_at_the_same_address", n(s.slots_of_recreated_textures)).field("descriptor_ids_whose_view_class_changed", n(s.descriptor_class_changes)).field("samplers_created", n(s.sampler_creates)).field("bank_sets_allocated", n(s.set_allocations)).field("render_passes_split_for_textures", n(s.render_passes_split_for_textures)).field("descriptor_rewrites_that_waited", n(s.descriptor_waits));
    {
        const Globals& g = globals();
        json.field("descriptor_reads_retried", nvn_descriptor_read_retries());  // a read of a pool entry that met a registration under way (nvn_objects.h): the race the sequence numbers close
        json.field("bindless_stale_registrations_skipped", g.bindless.stale_skipped);
        json.field("bindless_pool_walks", g.bindless.syncs).field("bindless_pool_entries_walked", g.bindless.entries).field("bindless_textures_last_walk", static_cast<u64>(g.bindless.texture_ids.size()))
            .field("bindless_walk_ms", static_cast<double>(g.bindless.ns) / 1e6).field("bindless_refreshes", g.bindless.refreshes).field("bindless_refresh_ms", static_cast<double>(g.bindless.refresh_ns) / 1e6);
    }
    json.end_object();
    vk_interp_report(json);  // the frame-rate enhancement's interpolation (only while it is on)
    // the fields by name, each one's values from the lowest, as the map of maps this was made of listed them; a field the game never noted is not listed
    std::array<u32, kStateFieldCount> order;
    for (u32 i = 0; i < kStateFieldCount; ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [](u32 a, u32 b) { return std::string_view(kStateFieldNames[a]) < std::string_view(kStateFieldNames[b]); });
    json.key("state_values").begin_object();
    for (const u32 field : order) {
        std::map<u32, u64> values;
        for (u32 value = 0; value < kSmallValues; ++value)
            if (const u64 count = n(s.small_values[field][value])) values[value] = count;
        for (const Stats::Slot& slot : s.large_values)
            if (const u64 key = slot.key.load(std::memory_order_relaxed); key != 0 && ((key >> 32) & 0x7FFFFFFFu) == field)
                if (const u64 count = n(slot.count)) values[static_cast<u32>(key)] = count;
        if (values.empty()) continue;
        json.key(kStateFieldNames[field]).begin_object();
        for (const auto& [value, count] : values) json.field(std::to_string(value), count);
        json.end_object();
    }
    if (const u64 dropped = n(s.values_dropped)) json.field("values_dropped_table_full", dropped);
    json.end_object();
}

}  // namespace ttyd
