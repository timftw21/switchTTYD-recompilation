// Draws, dispatches and the state they are made from (vk_draw.h).

#include "graphics/vk_draw.h"
#include "graphics/vk_dump.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <bitset>
#include <chrono>
#include <cstring>
#include <format>
#include <map>
#include <memory>
#include <mutex>
#include <span>
#include <type_traits>
#include <unordered_map>

#ifdef _WIN32
#include <intrin.h>
#else
#include <x86intrin.h>
#endif

#include "common/json.h"
#include "common/sha256.h"
#include "diagnostics/perf.h"
#include "graphics/capture.h"
#include "graphics/frame_rate.h"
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
#include "graphics/vk_smaa.h"
#include "graphics/vk_state.h"
#include "graphics/vk_survey.h"
#include "graphics/vk_texture.h"

namespace ttyd {

namespace {

// run --check-recording (vk_draw.h): the comparisons made, by kind (a mismatch stops the run, so the report only says how many agreed)
struct RecordingChecks {
    u64 stage_bytes = 0, render_state = 0, vertex_input = 0, resolutions = 0, sampler_slots = 0, bindless_pointers = 0;
};
RecordingChecks g_checks;

constexpr u32 kSampledCount = kSampledArrayCount, kSamplerCount = kSamplerArrayCount, kStorageCount = kStorageArrayCount;  // the sizes of the global arrays (shader_translate.h)
constexpr u32 kBankBytes = 3072;      // per stage and draw in the ring: 2 KiB of c0 (the storage descriptors) and 1 KiB of c2 (the texture and image handles)
constexpr u32 kC0Bytes = 2048, kC2Bytes = 1024;
constexpr u64 kRingBytes = 8u << 20;  // per command buffer of the queue's ring
constexpr u64 kBlendReserve = 128u << 10;  // free ring bytes a command buffer keeps for the blended copies of the draw that follows while the frame-rate enhancement interpolates (one that does not fit is bound as the game wrote it; a frame writes about 20 KB in all)
constexpr u32 kSetsPerSlot = 2048;  // the sets one command buffer may use, of all the stage kinds together
// The sets of a slot are allocated once, in chunks, and never freed: a slot's sets are written again when its command buffer is recorded again (the GPU has finished with them by then), so
// a draw does not allocate a set (vkAllocateDescriptorSets, and the vkResetDescriptorPool of every command buffer, took about a tenth of the descriptor time). A command buffer takes one
// set per stage of a draw, so a kind's capacity bounds the stages of that kind in one command buffer (a draw that would use more makes the command buffer end first: vk_draw_slot_full).
constexpr u32 kSetChunk = 64;
constexpr u32 kSetCapacity[kShaderKindCount] = {2048, 0, 256, 0, 2048, 256};  // by kind: vertex, tessellation control, tessellation evaluation, geometry, pixel, compute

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
    X(BlendStateTarget, "blend state target") X(DrawBaseInstance, "draw base instance") X(ConservativeRasterEnable, "conservative raster enable")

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
    std::atomic<u64> palette_ring_full{0};
    std::atomic<u64> stage_sets_reused{0}, index_binds_skipped{0}, expired_uniform_slots{0};  // a draw's stage set that equals the set its kind has bound in the command buffer (no write, no bind), and the index buffer binds a draw did not make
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
// The counters are written by the recording thread only (a submit takes the one lock, nvn_queue.cpp) and read by the report: a load and a store, not the locked add of fetch_add (about 25 of
// them a draw, 6 ns each).
void bump(std::atomic<u64>& counter, u64 amount = 1) { counter.store(counter.load(std::memory_order_relaxed) + amount, std::memory_order_relaxed); }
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

// The draws whose viewport 0 or scissor 0 was set before their render targets and does not cover exactly them (DrawState::targets_set): the console draws them with what was set, so a
// picture that is wrong with such a draw in it is the first place to look. By target size, viewport and scissor, with the stages of the first draw of each.
struct KeptRects {
    struct Case {
        u32 width = 0, height = 0;
        float viewport[4] = {};
        s32 scissor[4] = {};
        const ShaderRow* vertex = nullptr;
        const ShaderRow* pixel = nullptr;
        u64 first_present = 0, draws = 0;
    };
    std::mutex lock;  // taken by such a draw only, and by the report
    std::array<Case, 32> cases{};
    u32 count = 0;
    u64 draws = 0, viewports = 0, scissors = 0, not_listed = 0;
};
KeptRects g_kept_rects;

void note_kept_rects(const DrawState& d, const ShaderRow& vertex, const ShaderRow* pixel) {
    KeptRects& k = g_kept_rects;
    std::lock_guard lock(k.lock);
    ++k.draws;
    k.viewports += d.kept_viewport;
    k.scissors += d.kept_scissor;
    for (u32 i = 0; i < k.count; ++i) {
        KeptRects::Case& e = k.cases[i];
        if (e.width != d.target_width || e.height != d.target_height || !std::equal(e.viewport, e.viewport + 4, d.viewport[0]) || !std::equal(e.scissor, e.scissor + 4, d.scissor[0])) continue;
        ++e.draws;
        return;
    }
    if (k.count == k.cases.size()) {
        ++k.not_listed;
        return;
    }
    KeptRects::Case& e = k.cases[k.count++];
    e = {d.target_width, d.target_height, {}, {}, &vertex, pixel, vk_diag_present_now(), 1};
    std::copy_n(d.viewport[0], 4, e.viewport);
    std::copy_n(d.scissor[0], 4, e.scissor);
}

// ---- the anisotropic-filtering enhancement (the rule is nvn::effective_anisotropy, nvn_enums.h) ----------------------------------------------------------------------------

// The level in effect: 0 (the game's own anisotropy everywhere), or 2 to 16. One value for the whole process: the run's start sets it (NvnOptions::anisotropic_filtering), and
// ttyd's play host sets it again when the settings change (vk_set_anisotropic_filtering), from its own thread while the game records. The recording reads it once a draw and once a
// walk of the pools, and what it was made for is kept with each sampler slot (SamplerSlot::level), so a change is seen by the next draw that binds a sampler and costs nothing before.
std::atomic<u32> g_anisotropic_level{0};

// What the report's anisotropic_filtering object counts.
struct AnisotropyStats {
    struct State {
        float asked = 0.0f;
        bool qualifies = false, raised = false;
    };
    std::mutex lock;                        // the map below: written when a sampler is created (a few dozen times a run), read by the report
    std::unordered_map<u64, State> states;  // the game's sampler states made into samplers, by a hash of their 48 bytes: the same state made at two levels is one entry (raised: at any level)
    std::atomic<u64> level_changes{0};      // calls of vk_set_anisotropic_filtering that changed the level
    // the sampler slots a draw or a walk met written at another level than the one in effect: those whose sampler had to change (the descriptor was rewritten, after waiting for the GPU
    // to be past the old one's last use) and those that held the right sampler anyway (a state that does not qualify, or one the game's own value or the old level already gave)
    u64 slots_rewritten_for_a_level_change = 0, slots_kept_through_a_level_change = 0;
    u64 rewrite_ns_for_a_level_change = 0;  // the time those rewrites took in all (the wait for the GPU to be past the old sampler included): what a change of the level costs the recording thread
    u32 level_at_start = 0;
};
AnisotropyStats& aniso_stats() {
    static AnisotropyStats* s = new AnisotropyStats();
    return *s;
}

// ---- the global descriptor set, the sampler cache and the per-slot resources ---------------------------------------------------------

// The ring contents of the driver's banks c0 and c2 of the draws already made in this command buffer, by what they were made from: a stage's words depend on its row, the storage
// buffers and texture handles it reads, the numeric type masks and (a vertex stage) the attribute formats, and a draw that has the same ones reads the same bytes. The vertex stage of
// consecutive draws repeats nearly always, the pixel stage of a pass one time in three.
constexpr u32 kC02KeyWords = 96, kC02Entries = 128;
struct C02Entry {
    u64 generation = 0;  // the slot's generation + 1 when made (0: never)
    u32 n = 0;
    u32 words[kC02KeyWords];
    u64 c0_offset = 0, c2_offset = 0;
};

struct SlotData {
    VkDescriptorPool pool = VK_NULL_HANDLE;
    VkBuffer ring = VK_NULL_HANDLE;
    VmaAllocation ring_allocation = nullptr;
    u8* ring_mapped = nullptr;
    VkDeviceAddress ring_address = 0;
    u64 ring_used = 0;
    VkOwnedBuffer vertices;
    VkOwnedBuffer expanded_indices;
    u64 vertices_used = 0;
    u64 generation = 0;   // counts the times the slot was opened again (vk_draw_slot_reset): the interpolation's per-pass cache names a range of the ring by it
    u64 sets_used = 0;  // the sets taken in this command buffer, of all kinds
    std::vector<VkDescriptorSet> sets[kShaderKindCount];  // the sets made so far, by kind: the first `set_next` are taken by this command buffer
    u32 set_next[kShaderKindCount] = {};
    bool ring_coherent = true;  // the ring's memory needs no flush after a write
    std::unique_ptr<C02Entry[]> c02[kShaderKindCount];  // the driver banks' bytes made in this command buffer, by stage kind (build_stage_set)
    VkCommandBuffer bound_in = VK_NULL_HANDLE;  // the command buffer the global set is bound in (it is bound once per command buffer)
    u64 bound_value = 0;
    // The last set a draw built and bound for each stage kind in the open command buffer (`value`: its timeline value), and what it was written from: a draw whose stage set would be written from
    // the same buffers (the driver banks' ranges in the ring, the uniform buffers it reads) finds that set bound already at its set index (graphics draws only: the set index is the kind's and
    // nothing binds another at it in a command buffer) and writes and binds nothing.
    struct SetMemo {
        u64 value = 0;
        VkDescriptorSet set = VK_NULL_HANDLE;
        u32 banks = 0;
        VkDescriptorBufferInfo infos[17] = {};
    } set_memo[kShaderKindCount];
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
    Last<u32> constants, depth_mode;
    u32 restart_index = UINT32_MAX;  // the effective value after the last index buffer bind
    Last<std::array<float, 3>> depth_bias;
    Last<float> line_width;
    Last<VkConservativeRasterizationModeEXT> conservative_mode;
    Last<float> conservative_extra;
    Last<VkSampleCountFlagBits> samples;
    Last<VkBool32> sample_locations_enable, coverage_to_color, coverage_table_enable;
    Last<std::array<u32, 6>> sample_locations;
    Last<u32> coverage_output;
    Last<VkCoverageModulationModeNV> coverage_mode;
    LastArray<float, 16> coverage_table;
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
    LastArray<VkColorBlendAdvancedEXT, 8> advanced_blend;
    LastArray<VkColorComponentFlags, 8> color_write_mask;
    Last<VkBool32> logic_op_enable;
    Last<VkLogicOp> logic_op;
    Last<std::array<float, 4>> blend_constants;
    // viewports, scissors, vertex input and buffers
    LastArray<VkViewport, 16> viewports;
    LastArray<u16, 16> viewport_swizzles;
    u32 swizzled_viewports = 0;  // high-water mark within the current rendering scope
    LastArray<VkRect2D, 16> scissors;
    LastArray<VertexBindingKey, 32> vertex_bindings;
    LastArray<VertexAttributeKey, 64> vertex_attributes;
    Last<VertexBufferKey> vertex_buffer[32];
    Last<std::array<u64, 2>> index_buffer;  // the buffer and index type the command buffer's index buffer is bound as (the whole buffer: a draw's indices start at a first index), for the indexed draws
    // tessellation and the shader objects
    Last<u32> patch_control_points, tessellation_domain_origin;
    Last<std::array<VkShaderEXT, 5>> shaders;  // vertex, tessellation control, tessellation evaluation, geometry, fragment
    Last<std::array<u32, 32>> push_constants;  // the 128 bytes of the draws' and dispatches' push constants (they change with the alpha test, the render target's height, a base vertex or instance: rarely)
    u64 foreign_pushes = 0;  // g_vk_foreign_pushes when the draws' push constants were last pushed (vk_draw.h)
    // The fast paths of emit_state: the inputs of its last full passes in this command buffer and what they counted. A draw whose inputs are the same records none of the dynamic state
    // that follows from them (its vertex buffers aside) and counts what that pass did. Two parts: the render block (rasterization, depth, stencil, blend, viewports, restart), and the
    // vertex input (the attribute and stream state, with the vertex program).
    static constexpr size_t kBlockMax = 2048;
    static constexpr u32 kNotesMax = 96;
    struct NoteEntry {
        StateField field;
        u32 value;
    };
    struct NoteLog {
        std::array<NoteEntry, kNotesMax> list{};  // the values it counted (state_values in the report), replayed by a draw that skips the part
        u32 count = 0;
        bool overflow = false;
    };
    bool render_valid = false;
    std::array<u8, kBlockMax> render_block{};  // a copy of the draw state's render block (vk_state.h)
    u32 sig_mode = 0, sig_index_type = 0, sig_device0 = 0, sig_device4 = 0;
    bool sig_indexed = false;
    u64 sig_targets = 0;
    NoteLog render_notes;
    u32 render_calls = 0;  // the dynamic state calls the part made or skipped
    bool input_valid = false;
    u64 sig_input = 0;  // the serial of the vertex input entry (VertexInputEntry) the last vertex input call was made for
    u32 vb_list[32] = {}, vb_count = 0, vb_fallback = 0;  // the vertex streams it bound, and the one that holds the default attribute
};

struct VertexFormats {
    VkFormat format[32]{};
    u32 widths[32]{};
};

// What a vertex program and the draw state's vertex input block (the attributes and streams the game set) come to: the formats of the attributes the program reads, the arguments of the
// vertex input call, the streams it reads, and what the draw counts (state_values). A draw with the same program and block finds the entry made for it (the queue keeps 64, by a hash of
// the program and the first words of the block; a block that differs in any byte is another entry).
struct VertexInputEntry {
    u64 serial = 0;  // new at every making of the entry (0: never made)
    const ShaderRow* row = nullptr;
    u32 block_bytes = 0;
    alignas(8) u8 block[800];
    VertexFormats formats;
    u32 binding_count = 0, attribute_count = 0, fallback = 0;
    VertexBindingKey binding_keys[32];
    VertexAttributeKey attribute_keys[64];
    u64 layout_key = 0;
    DynamicShadow::NoteLog notes;
};

struct PaletteAnchor {
    u64 owner, address;
    size_t first_word, word_count;
    bool has_previous = false;
    bool ambiguous = false;
    const SlotData* copied_slot = nullptr;
    u64 copied_generation = 0, copied_offset = 0;
};

// The particle compute pass overwrites the streams in place. Keep the last
// two steps on the GPU so every presentation of a step sees the same pair.
struct ParticleHistory {
    struct Stream {
        u64 key, offset, bytes;
        VkBufferRange velocities, motion;  // displacement or absolute position
    };
    static constexpr u64 kStepBytes = 1u << 20;
    VkOwnedBuffer storage;
    u64 step = 0, used = 0;
    std::vector<Stream> previous, current;
    size_t copied = 0;
};

struct QueueDraw {
    SlotData slot[kCommandRing];
    DynamicShadow shadow;
    std::array<VertexInputEntry, 64> vertex_input;
    u64 vertex_input_serial = 0;
    const VertexInputEntry* vertex_input_last = nullptr;
    u64 palette_step = ~u64{0};
    std::vector<PaletteAnchor> palette_anchors;
    std::vector<u32> palette_words;
    ParticleHistory particles;
};

// An entry of the global arrays remembers the last command buffer that used it (its queue and timeline value): the entry is rewritten only after that one has finished (settle_entry).
struct TexSlot {
    NvnTexture* texture = nullptr;
    u64 key = 0;  // a hash of the view's state: what the descriptor holds
    VkImageView view = VK_NULL_HANDLE;
    u32 cls = 0;
    u64 used_value = 0;
    u32 used_queue = 0;
    u32 serial = 0;  // the texture's creation id (NvnHeader::id)
    u32 pool_id = 0, sequence = 0;  // registration last resolved by bind_pools (cleared on replacement)
    u64 finalizes = 0;
    VkImageSubresourceRange sampled_range{};
    bool rectangle = false;
};
struct SamplerSlot {
    bool extended = false;
    u64 key = 0;
    VkSampler sampler = VK_NULL_HANDLE;
    u64 used_value = 0;
    u32 used_queue = 0;
    u32 pool_id = 0, sequence = 0;  // the sampler pool and the sequence number of the entry the slot was last written from (0: not from one): the same pair names the same state
    u32 level = 0;                  // the anisotropic-filtering level (vk_anisotropic_filtering) the slot was last written or checked at: the pair above names the same state, but the sampler under it is for this level only
};

struct SamplerData {
    VkSampler sampler = VK_NULL_HANDLE;
    std::array<u32, 4> params{};
    bool extended = false;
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
    std::unordered_map<u64, SamplerData> sampler_cache;
    VkSampler plain = VK_NULL_HANDLE;  // initial contents only, fetches use the image directly
    u64 min_uniform_alignment = 256;
    u64 max_uniform_range = 65536;
    u64 slot_writes = 0;  // descriptors written into texture and sampler slots (bind_pools: an array changed since it last looked)
    // bind_pools: the pools the arrays were last made to hold for a bindless draw, as they were then, the command buffer that was open, and what it stamped
    struct {
        const NvnDescriptorPool* textures = nullptr;
        const NvnDescriptorPool* samplers = nullptr;
        u64 texture_generation = 0, sampler_generation = 0, value = 0, slot_writes = 0, finalizes = 0;
        u64 prepared_epoch = 0;
        u64 pool_generation = 0;  // nvn_pool_generation when every kept texture's memory pool was last seen alive
        u32 queue = ~0u;
        u32 level = 0;  // the anisotropic-filtering level the sampler slots were made for (a change of it is a change of the pools: the walk makes them again)
        std::vector<u32> texture_ids, sampler_ids;
        bool extended_sampling = false;
        std::vector<NvnTexture*> textures_used;
        std::vector<const std::atomic<u64>*> clean_epochs;  // by texture used: its VkTexData::clean_epoch (a texture whose is the epoch now has nothing to prepare)
        std::vector<GpuUse*> uses;                          // by texture used: its image's use
        std::vector<std::pair<const VkImageRec*, VkImageSubresourceRange>> sampled_ranges;
        u64 narrowed = 0;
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
        // Descriptor metadata and original texture sizes (shader_translate.h, binding 12).
        VkBufferCreateInfo buffer_info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        buffer_info.size = u64{kTypeTableWords} * sizeof(u32);
        buffer_info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        VmaAllocationCreateInfo allocation{};
        allocation.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST;
        allocation.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
        VmaAllocationInfo result{};
        allocation.requiredFlags = VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;  // individual descriptor words are updated before submission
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
            vk_check(vkCreateSampler(v.device, &sampler_info, nullptr, &g->plain), "vkCreateSampler (plain)");
            std::vector<VkDescriptorImageInfo> nulls(std::max(kSampledCount, kStorageCount), VkDescriptorImageInfo{VK_NULL_HANDLE, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_GENERAL});  // one list serves the sampled and the storage arrays
            std::vector<VkDescriptorImageInfo> plains(kSamplerCount, VkDescriptorImageInfo{g->plain, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED});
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
        u32 max_sets = 0;
        for (const u32 capacity : kSetCapacity) max_sets += capacity;
        const VkDescriptorPoolSize size{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 17 * max_sets};
        VkDescriptorPoolCreateInfo info{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        info.maxSets = max_sets;
        info.poolSizeCount = 1;
        info.pPoolSizes = &size;
        vk_check(vkCreateDescriptorPool(v.device, &info, nullptr, &s.pool), "vkCreateDescriptorPool (banks)");
        VkBufferCreateInfo buffer_info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        buffer_info.size = kRingBytes;
        buffer_info.usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT;  // (vertex: the blended vertex streams of the frame-rate enhancement, vk_interp_stream)
        VmaAllocationCreateInfo allocation{};
        allocation.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST;
        allocation.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
        VmaAllocationInfo result{};
        vk_check(vmaCreateBuffer(v.vma, &buffer_info, &allocation, &s.ring, &s.ring_allocation, &result), "vmaCreateBuffer (bank ring)");
        s.ring_mapped = static_cast<u8*>(result.pMappedData);
        VkMemoryPropertyFlags memory_flags = 0;
        vmaGetAllocationMemoryProperties(v.vma, s.ring_allocation, &memory_flags);
        s.ring_coherent = (memory_flags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0;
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

// A hash of bytes, eight at a time (the byte-wise FNV-1a it replaced took 100 ns for the 48 bytes of a sampler's state). Its values are compared with each other (slot keys, the sampler cache)
// and never stored.
u64 hash_bytes(const void* data, u64 size, u64 seed = 0xcbf29ce484222325ull) {
    const u8* b = static_cast<const u8*>(data);
    u64 h = seed;
    for (; size >= 8; size -= 8, b += 8) {
        u64 word;
        std::memcpy(&word, b, 8);
        h = (h ^ word) * 0x9E3779B97F4A7C15ull;
        h ^= h >> 32;
    }
    if (size) {
        u64 word = 0;
        std::memcpy(&word, b, size);
        h = (h ^ word ^ (size << 56)) * 0x9E3779B97F4A7C15ull;
        h ^= h >> 32;
    }
    return h;
}

// The seed of a hash that names a sampler (the cache's key, a slot's key) for the sampler `a` describes: the plain seed for the sampler the game's state makes, so that nothing changes
// at level 0, and one that names the raised value otherwise (the same state raised to 4 and to 8 are two samplers, and neither is the game's).
u64 anisotropy_seed(u64 seed, const nvn::SamplerAnisotropy& a) { return a.raised ? seed ^ ((u64{std::bit_cast<u32>(a.effective)} + 1) << 8) : seed; }

// The device's limit the enhancement clamps its level to (read, not assumed: 16 on the NVIDIA device this was made on).
float device_max_anisotropy() { return vk().properties.limits.maxSamplerAnisotropy; }

// The key of a sampler slot: the entry's 48 bytes of state, whether it names an object, and the sampler it makes at `level` (a raised sampler is another sampler).
u64 sampler_slot_key(const NvnDescriptorPool::Entry& entry, u32 level) {
    return hash_bytes(entry.state, 48, anisotropy_seed(entry.sequence ? 1 : 2, nvn::effective_anisotropy(entry.state, level, device_max_anisotropy())));
}

// What the report says about one sampler state made into a sampler (the plain sampler of a handle with no state is not one of the game's).
void note_anisotropy(const u8* state, const nvn::SamplerAnisotropy& a) {
    if (std::all_of(state, state + 48, [](u8 v) { return v == 0; })) return;
    AnisotropyStats& s = aniso_stats();
    std::lock_guard lock(s.lock);
    AnisotropyStats::State& rec = s.states[hash_bytes(state, 48)];
    rec.asked = a.asked;
    rec.qualifies = a.qualifies;
    rec.raised |= a.raised;
}

NvnDescriptorPool* texture_pool_of(DrawState& d) { return d.texture_pool ? nvn_object_at<NvnDescriptorPool>(d.texture_pool) : nullptr; }
NvnDescriptorPool* sampler_pool_of(DrawState& d) { return d.sampler_pool ? nvn_object_at<NvnDescriptorPool>(d.sampler_pool) : nullptr; }

// The texture and view a texture id of the bound pool names; stops the run when the id is out of the pool or was never registered.
struct Registered {
    NvnTexture* texture = nullptr;
    VkViewInfo view;
    u64 key = 0;
    VkFormat sampled = VK_FORMAT_UNDEFINED;  // the format a shader samples the view in (sampled_format), worked out when the entry was resolved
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
    r.key = hash_bytes(r.texture->swizzle, sizeof r.texture->swizzle, r.key);
    VkFormatInfo info;
    std::string why;
    if (!vk_format_info(r.view.format ? r.view.format : r.texture->format, info, why)) r.sampled = VK_FORMAT_UNDEFINED;
    else if (info.stencil && (!info.depth || r.view.ds_mode == 1)) r.sampled = VK_FORMAT_S8_UINT;  // stencil samples have unsigned integer type even when the image also contains depth
    else r.sampled = info.format;
    return r;
}

// What a texture id resolved to, kept while the entry and the texture are as they were: the entry's sequence number says whether a registration wrote it since, the finalize count
// whether any texture was finalized (a kept pointer may be to a deleted one), and the storage's own pointer whether another texture took the place. The same inputs give the same Registered.
struct ResolvedTexture {
    u64 object = 0;       // the entry's storage address when resolved
    u64 finalizes = 0;    // nvn_texture_finalize_count() then
    u32 sequence = 0;     // the entry's sequence number then (always even: not while a registration was writing)
    Registered registered;  // its texture is null: not resolved yet
};
struct ResolvedCache {
    u32 pool_id = 0;  // the texture pool the slots are of (NvnHeader::id)
    std::vector<ResolvedTexture> slots;
};
ResolvedCache g_resolved;  // the recording thread's

Registered registered_texture(DrawState& d, u32 id, const char* what) {
    NvnDescriptorPool* pool = texture_pool_of(d);
    if (!pool) vk_stop("texture", std::format("{} names texture id {} and no texture pool is set (SetTexturePool)", what, id));
    if (id >= pool->entries.size()) vk_stop("texture", std::format("{} names texture id {}, past the pool's {} descriptors", what, id, pool->entries.size()));
    const bool cached = !vk_lifetime_on();  // run --lifetime-check looks at every resolution
    ResolvedTexture* slot = nullptr;
    bool verifying = false;
    if (cached) {
        if (g_resolved.pool_id != pool->id || g_resolved.slots.size() != pool->entries.size()) {
            g_resolved.pool_id = pool->id;
            g_resolved.slots.assign(pool->entries.size(), ResolvedTexture{});
        }
        slot = &g_resolved.slots[id];
        const u32 sequence = std::atomic_ref<u32>(const_cast<u32&>(pool->entries[id].sequence)).load(std::memory_order_acquire);
        if (slot->registered.texture && slot->sequence == sequence && slot->finalizes == nvn_texture_finalize_count() && nvn_object_at<NvnTexture>(slot->object) == slot->registered.texture) {
            if (!vk_recording_check()) return slot->registered;
            verifying = true;  // run --check-recording resolves it again below and stops when the kept one differs
        }
    }
    const NvnDescriptorPool::Entry entry = nvn_descriptor_read(*pool, id);  // one registration whole (a guest thread may be registering this id now)
    const u64 finalizes = nvn_texture_finalize_count();  // (before the texture is looked at: a finalize after it makes the slot stale)
    if (!entry.object) vk_stop("texture", std::format("{} names texture id {}, which was never registered in the texture pool", what, id));
    NvnTexture* texture = nvn_object_at<NvnTexture>(entry.object);
    if (!texture) vk_stop("texture", std::format("{} names texture id {}, whose texture was finalized", what, id));
    // The storage holds another texture than the one the id was registered for (nvn_objects.h): its view state describes the old texture, and no view of it fits the new one's image.
    if (entry.serial && texture->id != entry.serial)
        vk_stop("texture", std::format("{} names texture id {}, registered for texture #{}; that texture was finalized and texture #{} (NVN format {}, {}x{}, {} levels) now has its storage, and the id was "
                                       "not registered again",
                                       what, id, entry.serial, texture->id, texture->format, texture->width, texture->height, texture->levels));
    if (vk_lifetime_on()) vk_lifetime_texture_resolved(*pool, id, *texture, what);  // run --lifetime-check: the entry still names the texture it was registered for
    const Registered r = registered_entry(entry, texture);
    if (verifying) {
        const Registered& k = slot->registered;
        const bool same = r.texture == k.texture && r.key == k.key && r.sampled == k.sampled && r.view.base_level == k.view.base_level && r.view.level_count == k.view.level_count && r.view.base_layer == k.view.base_layer &&
                          r.view.layer_count == k.view.layer_count && r.view.format == k.view.format && r.view.attachment == k.view.attachment && r.view.sampled == k.view.sampled && r.view.target == k.view.target &&
                          r.view.ds_mode == k.view.ds_mode && std::memcmp(r.view.swizzle, k.view.swizzle, sizeof r.view.swizzle) == 0;
        ++g_checks.resolutions;
        if (!same) vk_stop("recording check", std::format("texture id {} resolves to another view than the one kept for it", id));
    }
    if (slot) {
        slot->object = entry.object;
        slot->finalizes = finalizes;
        slot->sequence = entry.sequence;
        slot->registered = r;
    }
    return r;
}

VkFormat sampled_format(const Registered& r) { return r.sampled; }

// The sampler for an NVN sampler state at an anisotropic-filtering level. The cache is keyed by the state and by the anisotropy the sampler is made with (anisotropy_seed): at level 0 and
// for every state the enhancement does not raise that is the state alone, and a raised state has one sampler per value it is raised to. Samplers are kept for the run: there are a few
// dozen states and at most five values (the game's own, 2, 4, 8, 16), far under the device's maxSamplerAllocationCount, and a sampler that stays in the cache is never one the GPU
// may still be using when a descriptor goes back to it.
SamplerData sampler_for(Globals& g, const u8* state, u32 level) {
    const nvn::SamplerAnisotropy anisotropy = nvn::effective_anisotropy(state, level, device_max_anisotropy());
    const u64 key = hash_bytes(state, 48, anisotropy_seed(0xcbf29ce484222325ull, anisotropy));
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
    SamplerData data;
    VkSamplerAddressMode wrap[3];
    for (u32 i = 0; i < 3; ++i) {
        const u32 v = (modes >> (4 * i)) & 0xF;
        if (!nvn::wrap_mode(v, wrap[i])) vk_stop("sampler", std::format("NVN wrap mode {} has no equivalent Vulkan address mode", v));
        data.extended |= v == 0 || v == 2 || v == 4;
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
    // The SDK encodes the LOD range and compensated bias with eight fractional
    // bits, truncating towards zero (0x47d400..0x47d51c).
    const auto fixed = [](float f) { return std::trunc(f * 256.0f) / 256.0f; };
    info.minLod = uses_mips ? fixed(std::clamp(real(8), 0.0f, 15.0f)) : 0.0f;
    info.maxLod = uses_mips ? fixed(std::clamp(real(12), info.minLod, 15.0f)) : 0.25f;
    const auto snap = nvn::lod_snap(real(24));
    info.mipLodBias = fixed(std::clamp(real(16) + snap.bias, -15.0f, 15.0f));
    const float slope = info.mipmapMode == VK_SAMPLER_MIPMAP_MODE_LINEAR ? snap.slope : 1.0f;
    data.extended |= slope != 1.0f;
    data.params = {modes, std::bit_cast<u32>(info.mipLodBias), std::bit_cast<u32>(slope),
                   static_cast<u32>(info.minLod * 256) | (static_cast<u32>(info.maxLod * 256) << 16)};
    const float aniso = real(20);
    info.anisotropyEnable = aniso > 1.0f ? VK_TRUE : VK_FALSE;
    info.maxAnisotropy = std::max(aniso, 1.0f);
    if (anisotropy.raised) {  // the enhancement (nvn_enums.h effective_anisotropy): only ever above the game's own value, and never at level 0
        info.anisotropyEnable = VK_TRUE;
        info.maxAnisotropy = anisotropy.effective;
    }
    note_anisotropy(state, anisotropy);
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
    vk_check(vkCreateSampler(vk().device, &info, nullptr, &data.sampler), "vkCreateSampler");
    g.sampler_cache[key] = data;
    bump(stats().sampler_creates);
    return data;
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
    // Keep the view's scaling metadata current wherever its descriptor is rebound.
    const VkImageRec& img = vk_texture_image(*r.texture);
    const u32 scaled = img.scale.scaled() ? kTypeTableScaled : 0u;
    if (slot.view && slot.texture == r.texture && slot.serial != r.texture->id) bump(stats().slots_of_recreated_textures);  // a texture made again at the address of the one this slot held (the M4h key bug)
    if (slot.view) settle_entry(q, slot.used_value, slot.used_queue);  // another texture goes under an id (see settle_entry)
    // An id's descriptor is in the array of its view's class only. When the class changes, the old class's entry would keep the old view, whose image can be destroyed after
    // its last use: a shader that names the id with the other dimension would reach freed memory instead of a null descriptor. So the old entry becomes null.
    const bool class_changed = slot.view && slot.cls != cls;
    const u32 old_cls = slot.cls;
    slot = {r.texture, r.key, view, cls, 0, 0, r.texture->id};
    ++g.slot_writes;
    if (image) {
        if (cls >= 4) vk_stop("texture", "invalid storage image view class");
        if (class_changed) write_image_descriptor(g, 7 + old_cls, id, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_NULL_HANDLE);
        write_image_descriptor(g, 7 + cls, id, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, view);
    } else {
        if (class_changed) write_image_descriptor(g, old_cls, id, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, VK_NULL_HANDLE);
        write_image_descriptor(g, cls, id, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, view);
    }
    const u32 index = image ? kSampledCount + id : id;
    const bool rectangle = (r.view.target == ~0u ? r.texture->target : r.view.target) == 7;
    slot.rectangle = rectangle;
    g.type_table_mapped[index] = cls | scaled | (rectangle ? kTypeTableRectangle : 0) | (scaled ? r.view.base_level << kTypeTableLevelShift : 0);
    if (scaled || rectangle) {
        g.type_table_mapped[kTypeTableViewSizes + index] = img.nvn_width | (img.nvn_height << 16);
    }
    if (!image) {
        u32* extent = g.type_table_mapped + kSampledViewExtents + id * 2;
        const auto size = [&](u32 n) { return std::max(n >> r.view.base_level, 1u); };
        extent[0] = size(img.width) | (size(img.height) << 16);
        extent[1] = size(img.depth);
    }
    if (class_changed) bump(stats().descriptor_class_changes);
    slot.used_value = vk_queue_open_value(q);
    slot.used_queue = q.index;
}

// Makes a sampler slot hold the sampler a sampler-pool entry describes, and stamps it with the open command buffer.
// `level` is the anisotropic-filtering level (vk_anisotropic_filtering) the caller read: the key and the sampler are for that level, and the slot remembers it. A slot whose state the
// level does not change (a state that does not qualify, or one the old level and the new give the same sampler) keeps its descriptor and only learns the level; one whose sampler
// differs is rewritten as any other change under an id is: after the GPU is past the old sampler's last use (settle_entry), the old sampler staying in the cache.
void write_sampler_slot(Globals& g, VkQueueData& q, u32 sampler_id, const NvnDescriptorPool::Entry& entry, u32 pool_id, u32 level) {
    if (!entry.sequence) {
        note_value(StateField::SamplerWithoutRegistration, sampler_id);
        vk_stop("sampler", std::format("sampler id {} has no registration in pool {}", sampler_id, pool_id));
    }
    const u64 key = sampler_slot_key(entry, level);
    SamplerSlot& slot = g.samplers[sampler_id];
    const bool met_at_another_level = slot.sampler && slot.level != level;
    if (slot.key == key && slot.sampler) {
        slot.pool_id = pool_id;
        slot.sequence = entry.sequence;
        slot.level = level;
        slot.used_value = vk_queue_open_value(q);
        slot.used_queue = q.index;
        if (met_at_another_level) ++aniso_stats().slots_kept_through_a_level_change;
        return;
    }
    const auto started = met_at_another_level ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point();
    if (met_at_another_level) ++aniso_stats().slots_rewritten_for_a_level_change;
    if (slot.sampler) settle_entry(q, slot.used_value, slot.used_queue);  // another sampler goes under an id: nothing that runs may still use the old one
    slot.key = key;
    slot.pool_id = pool_id;
    slot.sequence = entry.sequence;
    slot.level = level;
    ++g.slot_writes;
    const SamplerData data = sampler_for(g, entry.state, level);
    slot.sampler = data.sampler;
    slot.extended = data.extended;
    std::copy(data.params.begin(), data.params.end(), g.type_table_mapped + kSamplerParams + 4 * sampler_id);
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
    if (met_at_another_level) aniso_stats().rewrite_ns_for_a_level_change += static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - started).count());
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
    HandleList textures, images, sampled;
};

void collect_handles(const StageBinding& binding, const ShaderRow& row, StageUse& use) {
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
    // SDK 0x44f540 supplies no sampler for a texel fetch. A sampler id of zero alone cannot distinguish a fetch
    // from a filtered sample. The translated stage identifies every direct handle that builds a sampled image.
    u32 sampled = row.sampler_slots & static_cast<u32>(binding.texture_bound);
    while (sampled) {
        use.sampled.words[use.sampled.count++] = binding.texture[std::countr_zero(sampled)];
        sampled &= sampled - 1;
    }
    for (HandleList* list : {&use.textures, &use.images, &use.sampled}) {
        if (list->count < 2) continue;
        std::sort(list->words.begin(), list->words.begin() + list->count);
        list->count = static_cast<u32>(std::unique(list->words.begin(), list->words.begin() + list->count) - list->words.begin());
    }
}

StageUse handles_used(const StageBinding& binding, const ShaderRow& row) {
    StageUse use;
    collect_handles(binding, row, use);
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
// The whole walk is needed when the pools change. Between changes a draw with
// known handle sources only refreshes and stamps the entries it could read.

// A registered texture the sampled arrays can hold: a target a shader samples (not multisample, buffer or 1D array) and a float or depth format (the arrays are float
// arrays). The game registers others for other uses; they are left out, never stopped on (a bound handle that names one still stops the run in bind_handles).
bool samplable(const Registered& r) {
    const u32 target = r.view.target != ~0u ? r.view.target : r.texture->target;
    if (target != 0 && target != 1 && target != 2 && target != 4 && target != 7 && target != 8 && target != 9) return false;
    const VkFormat format = sampled_format(r);
    return format != VK_FORMAT_UNDEFINED && !vk_format_is_integer(format);
}

struct BindlessSelection {
    std::bitset<kSampledCount> seen;
    std::vector<u32> indices;

    void add(u32 id) {
        if (id >= kSampledCount || seen[id]) return;
        seen.set(id);
        indices.push_back(id);
    }
    // On entry these are descriptor IDs. Translate them once into indices
    // in the current pool walk, skipping unregistered and stale entries.
    void resolve(const std::vector<u32>& ids) {
        size_t n = 0;
        for (u32 id : indices) {
            const auto it = std::lower_bound(ids.begin(), ids.end(), id);
            if (it != ids.end() && *it == id) indices[n++] = static_cast<u32>(it - ids.begin());
        }
        indices.resize(n);
    }
};

// Stamps the pools' slots, and the images of their textures, with the open command buffer. The caller holds nvn_texture_hold(); the textures are touched only while
// none was finalized since the walk that listed them.
void stamp_pools(Globals& g, VkQueueData& q, const BindlessSelection* selection = nullptr) {
    const u64 value = vk_queue_open_value(q);
    for (const u32 id : g.bindless.sampler_ids) {
        g.samplers[id].used_value = value;
        g.samplers[id].used_queue = q.index;
    }
    const bool live = nvn_texture_finalize_count() == g.bindless.finalizes;
    if (selection) {
        for (u32 i : selection->indices) {
            auto& slot = g.sampled[g.bindless.texture_ids[i]];
            slot.used_value = value;
            slot.used_queue = q.index;
            if (live) gpu_use_note(*g.bindless.uses[i], q, value);
        }
        return;  // value/queue certify that the entire pool was stamped
    }
    for (const u32 id : g.bindless.texture_ids) {
        g.sampled[id].used_value = value;
        g.sampled[id].used_queue = q.index;
    }
    if (live) {
        for (GpuUse* use : g.bindless.uses) gpu_use_note(*use, q, value);
        if (vk_recording_check())  // run --check-recording: the pointers the walk kept are the ones the textures have now
            for (size_t i = 0; i < g.bindless.textures_used.size(); ++i) {
                NvnTexture* t = g.bindless.textures_used[i];
                ++g_checks.bindless_pointers;
                if (g.bindless.uses[i] != &vk_texture_image(*t).use || g.bindless.clean_epochs[i] != &t->vk->clean_epoch) vk_stop("recording check", "a pointer the bindless walk kept to a texture's use or verdict is not the texture's now");
            }
    }
    g.bindless.value = value;
    g.bindless.queue = q.index;
}

void bind_pools(Context& c, VkQueueData& q, DrawState& d, BindlessSelection* selection) {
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
    // (the anisotropic-filtering level is read before the walk, like the generations: a change during it is the next walk's)
    const u32 level = vk_anisotropic_filtering();
    bool unchanged = b.textures == textures && b.samplers == samplers && b.texture_generation == texture_generation && b.sampler_generation == sampler_generation && b.slot_writes == g.slot_writes &&
                     b.finalizes == finalizes && b.level == level;
    const u64 pool_generation = nvn_pool_generation();
    // Each texture holds a shared reference to its pool. MemoryPoolFinalize
    // marks the mapping closed under the same submit lock as this walk.
    if (unchanged && b.pool_generation != pool_generation) {  // a memory pool was made or finalized since: exclude registrations from closed mappings
        unchanged = std::none_of(b.textures_used.begin(), b.textures_used.end(), [](const NvnTexture* t) { return t->pool->finalized_by; });
        if (unchanged) b.pool_generation = pool_generation;
    }
    if (unchanged && selection) selection->resolve(b.texture_ids);
    if (unchanged && b.queue == q.index && b.value == vk_queue_open_value(q) && b.prepared_epoch == vk_texture_state_epoch()) return;  // this command buffer already has the pools as they are
    const auto started = std::chrono::steady_clock::now();
    if (unchanged) {  // the arrays hold the pools already: this command buffer's uploads and stamps only
        {
            // Almost every texture in a stable walk is device-local. Check
            // the remaining textures' pages without querying their entire pools.
            // (a texture's remembered verdict is answered here from the pointer to its epoch: the asks and the answers are counted all the same)
            u64 answered = 0;
            const size_t used = selection ? selection->indices.size() : b.textures_used.size();
            for (size_t n = 0; n < used; ++n) {
                const size_t i = selection ? selection->indices[n] : n;
                if (!selection && i + 12 < used) _mm_prefetch(reinterpret_cast<const char*>(b.clean_epochs[i + 12]), _MM_HINT_T0);  // the texture records are 6,000 separate heap blocks: read ahead
                if (selection && vk_recording_check()) {
                    NvnTexture* t = b.textures_used[i];
                    ++g_checks.bindless_pointers;
                    if (b.uses[i] != &vk_texture_image(*t).use || b.clean_epochs[i] != &t->vk->clean_epoch) vk_stop("recording check", "a selected bindless texture changed since the walk");
                }
                if (b.clean_epochs[i]->load(std::memory_order_relaxed) == vk_texture_state_epoch()) {
                    ++answered;
                    continue;
                }
                NvnTexture* t = b.textures_used[i];
                if (vk_texture_needs_prepare(*t, VkTexUse::Source)) {
                    if (q.record->rendering) {
                        vk_end_rendering(q);
                        bump(stats().render_passes_split_for_textures);
                    }
                    vk_texture_prepare(c, q, *t, VkTexUse::Source, false);
                }
            }
            vk_texture_needs_prepare_answered(answered);
        }
        if (!selection) b.prepared_epoch = vk_texture_state_epoch();
        stamp_pools(g, q, selection);
        ++b.refreshes;
        b.refresh_ns += static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - started).count());
        return;
    }
    b.texture_ids.clear();
    b.sampler_ids.clear();
    b.extended_sampling = false;
    b.textures_used.clear();
    b.clean_epochs.clear();
    b.uses.clear();
    b.sampled_ranges.clear();
    if (textures) {
        const VkPoolSyncCoalesce coalesce;
        const u32 count = std::min(textures->registered_end.load(std::memory_order_acquire), kSampledCount - 1);
        for (u32 id = 0; id < count; ++id) {
            TexSlot& slot = g.sampled[id];
            // A direct binding that replaced the slot cleared its pool and
            // sequence. A finalize anywhere requires checking the live registry
            // again before dereferencing a pointer cached in an older walk.
            u32 sequence = std::atomic_ref<u32>(const_cast<u32&>(textures->entries[id].sequence)).load(std::memory_order_acquire);
            if (!sequence) continue;
            bool same = slot.pool_id == textures->id && slot.sequence == sequence;
            NvnTexture* t = slot.texture;
            Registered r;
            if (!same || slot.finalizes != finalizes || vk_recording_check()) {
                const auto entry = nvn_descriptor_read(*textures, id);
                if (!entry.object) continue;
                t = nvn_texture_live_at_held(entry.object);  // stale guest storage may already be unmapped
                if (!t || !t->pool) continue;
                if (entry.serial && t->id != entry.serial) {
                    ++b.stale_skipped;
                    continue;
                }
                sequence = entry.sequence;
                same = slot.pool_id == textures->id && slot.sequence == sequence && t == slot.texture && t->id == slot.serial;
                if (!same) {
                    r = registered_entry(entry, t);
                    if (!samplable(r)) continue;
                }
            }
            if (t->pool->finalized_by) continue;
            if (vk_texture_needs_prepare(*t, VkTexUse::Source)) {
                if (q.record->rendering) {
                    vk_end_rendering(q);
                    bump(stats().render_passes_split_for_textures);
                }
                vk_texture_prepare(c, q, *t, VkTexUse::Source, false);
            }
            if (!same) {
                write_texture_slot(g, q, slot, id, r, false);
                slot.pool_id = textures->id;
                slot.sequence = sequence;
                slot.sampled_range = vk_texture_range(*t, r.view);
            }
            slot.finalizes = finalizes;
            VkImageRec& image = vk_texture_image(*t);
            b.texture_ids.push_back(id);
            b.extended_sampling |= slot.rectangle;
            b.textures_used.push_back(t);
            b.clean_epochs.push_back(&t->vk->clean_epoch);
            b.uses.push_back(&image.use);
            b.sampled_ranges.emplace_back(&image, slot.sampled_range);
        }
    }
    if (samplers) {
        const u32 count = std::min(samplers->registered_end.load(std::memory_order_acquire), kSamplerCount);
        for (u32 id = 0; id < count; ++id) {
            const NvnDescriptorPool::Entry entry = nvn_descriptor_read(*samplers, id);
            if (!entry.sequence) continue;  // never registered
            write_sampler_slot(g, q, id, entry, samplers->id, level);
            b.sampler_ids.push_back(id);
            b.extended_sampling |= g.samplers[id].extended;
        }
    }
    b.textures = textures;
    b.samplers = samplers;
    b.texture_generation = texture_generation;
    b.sampler_generation = sampler_generation;
    b.level = level;
    b.finalizes = finalizes;
    b.prepared_epoch = vk_texture_state_epoch();
    b.pool_generation = pool_generation;
    stamp_pools(g, q);  // with the buffer open now (a settle above may have submitted the one that was)
    if (selection) selection->resolve(b.texture_ids);
    b.slot_writes = g.slot_writes;
    ++b.syncs;
    b.entries += b.texture_ids.size() + b.sampler_ids.size();
    b.ns += static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - started).count());
}

// Consider every word of each possible handle source, including padding and
// elements selected by a dynamic index. Only imported, GPU-read-only memory
// which the draw binds unchanged is authoritative at recording time.
bool bindless_ids(std::span<const StageBinding* const> stages, std::span<const ShaderRow* const> rows, BindlessSelection& ids) {
    ids.seen.reset();
    ids.indices.clear();
    ids.add(0);  // robust out-of-range reads
    for (size_t s = 0; s < rows.size(); ++s) {
        const ShaderRow& row = *rows[s];
        if (!row.bindless) continue;
        if (!row.bindless_banks) return false;
        // Fixed c2 texture slots already go through the direct bindings below.
        const u32 sources = row.bindless_banks & ~(1u << 2);
        const u32 guard_bank = row.bindless_zero_word >> 14;
        const u32 guard = guard_bank ? 1u << guard_bank : 0;
        for (u32 banks = sources | guard; banks; banks &= banks - 1) {
            const u32 bank = std::countr_zero(banks);
            const BufferRange& u = stages[s]->uniform[bank - 3];
            if (!u.bound || u.expired || !u.size || ((u.address | u.size) & 3)) return false;
            if (bank == 8 && row.kind == ShaderKind::Vertex) return false;  // palette substitution
            if (vk_interp_on()) {
                if (bank == kInterpCameraBank || bank == kInterpCameraRingBank || bank == 10 || bank == 12 || bank == 13) return false;
                for (u32 lanes : row.uniform_indexed_lanes)
                    if (lanes & (1u << bank)) return false;
                const auto first = std::lower_bound(row.uniform_words.begin(), row.uniform_words.end(), bank << 14);
                if (first != row.uniform_words.end() && (*first >> 14) == bank) return false;
            }
            VkBufferRange range;
            if (!vk_resolve_if_mapped(u.address, u.size, "BindUniformBuffer", range)) return false;
            const VkPoolData& data = *range.pool;
            if (!data.host_visible || !data.pool ||
                (range.offset < data.image_end && range.offset + u.size > data.image_begin) ||
                (range.offset < data.gpu_write_end && range.offset + u.size > data.gpu_write_begin)) return false;
            const auto* words = reinterpret_cast<const u32*>(data.pool->memory + range.offset);
            if (bank == guard_bank) {
                // Only prune a shader branch when the draw sees the very
                // same word. An unavailable or nonzero word keeps the pool.
                const u32 index = row.bindless_zero_word & 0x3fff;
                if (index >= std::min<u64>(u.size, globals().max_uniform_range) / 4 || words[index] != 0) return false;
            }
            if (sources & (1u << bank))
                for (u64 i = 0; i < u.size / 4; ++i) ids.add(words[i] & 0xFFFFF);
        }
    }
    return true;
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
    BindlessSelection ids;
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

// The numeric type masks of a stage's texture handles (c2[kUnsignedTextureMask] and [kSignedTextureMask]): bit i names texture slot i, whose view has an unsigned or a signed integer format.
struct StageMasks {
    u32 unsigned_mask = 0, signed_mask = 0;
    bool extended_sampling = false;
};

constexpr size_t kMostStages = 3;  // vertex, tessellation evaluation and pixel (a dispatch has one)

// Makes the global arrays hold what the handles name (their images and samplers) and prepares the textures (their layout and contents) first.
// `key`: the frame-rate enhancement's draw key, including the actual views each stage's handles resolve to.
u32 bind_handles(Context& c, VkQueueData& q, DrawState& d, std::span<const StageBinding* const> stages, std::span<const ShaderRow* const> rows, StageMasks* masks, InterpHash* key = nullptr) {
    Globals& g = globals();
    bool bindless = false;
    for (const ShaderRow* row : rows) bindless |= row->bindless;
    BindScratchLease lease;
    BindlessSelection* selection = bindless && bindless_ids(stages, rows, (*lease).ids) ? &(*lease).ids : nullptr;
    if (selection) ++g.bindless.narrowed;
    if (bindless) bind_pools(c, q, d, selection);
    const u64 pools_value = bindless ? vk_queue_open_value(q) : 0;
    if (capture_full() && bindless) {
        const auto& b = g.bindless;
        if (b.textures && capture_pool_needed(*b.textures, b.texture_generation)) {
            for (u32 id : b.texture_ids) capture_descriptor(*b.textures, id, false);
            for (const NvnTexture* t : b.textures_used) capture_reference(t->gpu_address, t->size);
        }
        if (b.samplers && capture_pool_needed(*b.samplers, b.sampler_generation))
            for (u32 id : b.sampler_ids) capture_descriptor(*b.samplers, id, true);
    }
    if (stages.size() > kMostStages) vk_stop("draw", std::format("{} stages in one draw: the back end builds {} at the most", stages.size(), kMostStages));
    std::vector<BindItem>& items = (*lease).items;
    StageUse uses[kMostStages];  // each stage's handles, listed once (they are read again for the stamps at the end: nothing changes them in between)
    for (size_t s = 0; s < stages.size(); ++s) {
        collect_handles(*stages[s], *rows[s], uses[s]);
        masks[s].extended_sampling = rows[s]->bindless && g.bindless.extended_sampling;
        for (const u32 h : uses[s].textures) items.push_back({h & 0xFFFFF, false, rows[s], s});
        for (const u32 h : uses[s].images) items.push_back({h & 0xFFFFF, true, rows[s], s});
    }
    // the samplers first (nothing to prepare)
    const u32 level = vk_anisotropic_filtering();  // (once a draw: a slot written at another level is written again, below)
    for (size_t s = 0; s < stages.size(); ++s) {
        const StageUse& use = uses[s];
        for (const u32 h : use.sampled) {
            const u32 sampler_id = h >> 20;
            if (sampler_id >= kSamplerCount) vk_stop("sampler", std::format("the sampler id {} is past the {} the global set holds", sampler_id, kSamplerCount));
            NvnDescriptorPool* pool = sampler_pool_of(d);
            if (!pool) vk_stop("sampler", std::format("a texture handle names sampler id {} and no sampler pool is set (SetSamplerPool)", sampler_id));
            if (sampler_id >= pool->entries.size()) vk_stop("sampler", std::format("the sampler id {} is past the pool's {} descriptors", sampler_id, pool->entries.size()));
            if (capture_full()) capture_descriptor(*pool, sampler_id, true);
            SamplerSlot& sampler_slot = g.samplers[sampler_id];
            const u32 sequence = std::atomic_ref<u32>(const_cast<u32&>(pool->entries[sampler_id].sequence)).load(std::memory_order_acquire);
            // the slot was written from this very entry, for this level: nothing to read or compare (one more compare of a word for the anisotropic-filtering level: a change of it sends the
            // slot through write_sampler_slot, which keeps the descriptor when the sampler is the same)
            if (sampler_slot.sampler && sampler_slot.pool_id == pool->id && sampler_slot.sequence == sequence && !(sequence & 1) && sampler_slot.level == level) {
                if (vk_recording_check()) {  // run --check-recording: the entry's state must hash to the key the slot has
                    const NvnDescriptorPool::Entry now = nvn_descriptor_read(*pool, sampler_id);
                    const bool same = sampler_slot_key(now, level) == sampler_slot.key;
                    ++g_checks.sampler_slots;
                    if (!same) vk_stop("recording check", std::format("sampler id {}: the entry is not what the slot was written from", sampler_id));
                }
                sampler_slot.used_value = vk_queue_open_value(q);
                sampler_slot.used_queue = q.index;
            } else {
                write_sampler_slot(g, q, sampler_id, nvn_descriptor_read(*pool, sampler_id), pool->id, level);
            }
            masks[s].extended_sampling |= sampler_slot.extended;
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
        if (capture_full()) {
            capture_descriptor(*texture_pool_of(d), item.id, false);
            const NvnTexture& texture = *textures.back().first.texture;
            capture_reference(texture.gpu_address, texture.size);
        }
        if (key) {
            key->add((u64{item.stage} << 1) | item.image);
            key->add(textures.back().first.key);
        }
    }
    // Only integer views need a numeric type mask. Resolve their direct
    // sampler slots once, including aliases at different slots in a stage.
    for (size_t i = 0; i < textures.size(); ++i) {
        const auto& [r, image] = textures[i];
        if (image) continue;
        const VkFormat format = sampled_format(r);
        if (!vk_format_is_integer(format)) continue;
        const BindItem& item = items[i];
        const ShaderRow& row = *item.row;
        const StageBinding& binding = *stages[item.stage];
        u32 slots = 0;
        for (u32 offset : row.c2) {
            if (offset < 0x20 || offset >= 0x120 || (offset - 0x20) % 8) continue;
            const u32 slot = (offset - 0x20) / 8;
            if ((binding.texture_bound & (u64{1} << slot)) && (binding.texture[slot] & 0xfffff) == item.id) slots |= 1u << slot;
        }
        if (!slots) vk_stop("texture", std::format("stage {} samples integer texture {} through an indirect handle", row.hash.substr(0, 12), r.texture->id));
        if (row.depth_compare_slots & slots)
            vk_stop("texture", std::format("stage {} compares depth on integer texture slot {}", row.hash, std::countr_zero(row.depth_compare_slots & slots)));
        auto& mask = masks[item.stage];
        (vk_format_is_signed_integer(format) ? mask.signed_mask : mask.unsigned_mask) |= slots;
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
    q.record->storage_writes.clear();
    for (size_t i = 0; i < textures.size(); ++i) {
        Registered r = textures[i].first;
        const u32 id = items[i].id;
        const bool image = textures[i].second;
        // An image reads and writes one level, the view's first (SPIR-V's storage image access names no level): its view is made of that level alone. The NVN view can span
        // more (the curtain scene's mip-chain stage binds the views of levels 1-3, 2-3 and 3 as images); a storage descriptor of several levels is legal but unusual.
        if (image) {
            r.view.level_count = 1;
            // Maxwell surfaces address cube faces as array layers. SUST
            // uses an integer layer, with no cube direction conversion.
            const u32 target = r.view.target == ~0u ? r.texture->target : r.view.target;
            if (target == 8 || target == 9) r.view.target = 4;
            for (u32 k = 0; k < 4; ++k) r.view.swizzle[k] = k + 2;
        }
        if (image) q.record->storage_writes.push_back(r.texture);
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
        if (!image) masks[items[i].stage].extended_sampling |= slot.rectangle;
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
            for (const u32 h : uses[s].sampled) {
                SamplerSlot& slot = g.samplers[h >> 20];
                if (!slot.sampler) continue;
                slot.used_value = value;
                slot.used_queue = q.index;
            }
        if (bindless && pools_value != value) {  // the pools' slots too, when a settle above moved the command to another buffer
            const auto hold = nvn_texture_hold();
            stamp_pools(g, q, selection);
        }
    }

    if (rows.front()->kind == ShaderKind::Compute || (textures.empty() && !bindless)) return 0;
    // A sampled descriptor may be another NVN object or format view of the attachment. Compare their actual image and subresources.
    const auto overlaps = [&](const Target& target) -> VkImageAspectFlags {
        if (!target.texture) return 0;
        VkImageAspectFlags sampled = 0;
        const VkImageRec* image = &vk_texture_image(*target.texture);
        const VkViewInfo& v = target.view;
        const auto intersects = [&](VkImageSubresourceRange range) {
            return v.base_level >= range.baseMipLevel && v.base_level - range.baseMipLevel < range.levelCount &&
                   v.base_layer < range.baseArrayLayer + range.layerCount && range.baseArrayLayer < v.base_layer + std::max(v.layer_count, 1u);
        };
        for (const auto& [reg, storage] : textures) {
            if (image != reg.texture->vk->image) continue;
            VkImageSubresourceRange range = vk_texture_range(*reg.texture, reg.view);
            if (storage) range.levelCount = 1;
            if (!intersects(range)) continue;
            if (storage) vk_stop("draw", "a storage image overlaps a render attachment");
            sampled |= range.aspectMask;
        }
        // For an unknown register source every live slot remains a possible alias.
        if (bindless) {
            const auto& b = g.bindless;
            const size_t count = selection ? selection->indices.size() : b.sampled_ranges.size();
            for (size_t i = 0; i < count; ++i) {
                const auto& [source, range] = b.sampled_ranges[selection ? selection->indices[i] : i];
                if (source == image && intersects(range)) sampled |= range.aspectMask;
            }
        }
        return sampled;
    };
    const RecordState& r = *q.record;
    const VkImageAspectFlags depth = overlaps(r.depth);
    u32 feedback = depth ? (1u << 8) : 0;
    if (depth == VK_IMAGE_ASPECT_DEPTH_BIT && !d.writes_depth() && vk().separate_depth_stencil_access) feedback = kSampledDepth;
    for (u32 i = 0; i < r.colors.size(); ++i)
        if (overlaps(r.colors[i])) feedback |= 1u << i;
    return feedback;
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
            const VkViewInfo& view = r.colors[i].view;
            text += std::format("{}render target {}: texture {} f{} {}x{}x{} l{}", text.empty() ? "" : "; ", i, t.id, t.format, t.width, t.height, t.depth, t.levels);
            text += std::format(" (level {}+{}, layer {}+{})", view.base_level, view.level_count, view.base_layer, view.layer_count);
        }
    if (r.depth.texture) {
        const VkViewInfo& view = r.depth.view;
        text += std::format("{}depth target: texture {} f{} {}x{} (level {}+{}, layer {}+{})", text.empty() ? "" : "; ", r.depth.texture->id, r.depth.texture->format, r.depth.texture->width, r.depth.texture->height,
                            view.base_level, view.level_count, view.base_layer, view.layer_count);
    }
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
VertexFormats vertex_formats(const DrawState& d, const ShaderRow& vertex) {
    VertexFormats result;
    for (u32 i = 0; i < d.attrib_count && i < 32; ++i) {
        if (!(vertex.input_locations & (1u << i)) || !d.attrib[i].format) continue;
        std::string why;
        if (!vk_vertex_format(d.attrib[i].format, result.format[i], result.widths[i], why)) vk_stop("vertex attribute", why);
    }
    return result;
}
inline void record_note(DynamicShadow::NoteLog& log, StateField field, u32 value) {
    if (log.count < DynamicShadow::kNotesMax) log.list[log.count++] = {field, value};
    else log.overflow = true;
}

// Makes the entry of a vertex program and the draw state's vertex input block: the formats of the attributes the program reads, then the attributes (each one twice, an integer and a float
// input, of which the program's declared type selects one) and the streams, as the arguments of the vertex input call.
void fill_vertex_input(VertexInputEntry& e, const DrawState& d, const ShaderRow& vertex, const u8* input, size_t input_bytes) {
    e.row = &vertex;
    e.block_bytes = static_cast<u32>(input_bytes);
    std::memcpy(e.block, input, input_bytes);
    e.formats = vertex_formats(d, vertex);
    const VertexFormats& formats = e.formats;
    e.notes.count = 0;
    e.notes.overflow = false;
    u32 binding_count = 0, attribute_count = 0;
    std::array<bool, 32> binding_seen{};
    for (u32 i = 0; i < 32; ++i)
        if (formats.format[i] != VK_FORMAT_UNDEFINED) binding_seen[d.attrib[i].stream] = true;
    const u32 fallback = static_cast<u32>(std::find(binding_seen.begin(), binding_seen.end(), false) - binding_seen.begin());
    for (u32 i = 0; i < 32; ++i) {
        if (!(vertex.input_locations & (1u << i))) continue;
        if (formats.format[i] == VK_FORMAT_UNDEFINED) record_note(e.notes, StateField::VertexInputWithoutAttribute, i);
        else record_note(e.notes, formats.widths[i] ? StateField::VertexAttributeFormatInteger : StateField::VertexAttributeFormat, d.attrib[i].format);
        for (u32 integer = 0; integer <= 1; ++integer) {
            const bool enabled = formats.format[i] != VK_FORMAT_UNDEFINED;
            const bool active = enabled && integer == (formats.widths[i] != 0);
            VertexAttributeKey& out = e.attribute_keys[attribute_count];
            out.location = attribute_count++;
            out.binding = enabled ? d.attrib[i].stream : fallback;
            out.offset = enabled ? d.attrib[i].offset : 0;
            // The unselected input only needs a legal, in-bounds fetch. One byte fits every enabled attribute.
            out.format = static_cast<u32>(active ? formats.format[i] : integer ? VK_FORMAT_R8_UINT : enabled ? VK_FORMAT_R8_UNORM : VK_FORMAT_R32G32B32A32_SFLOAT);
            binding_seen[out.binding] = true;
        }
    }
    for (u32 s = 0; s < 32; ++s) {
        if (!binding_seen[s]) continue;
        const VertexStreamState& st = d.stream[s];
        // sdk 0x47a340 selects per-instance fetching for a nonzero divisor and programs its full value.
        const u32 divisor = s == fallback ? 0 : st.divisor;
        if (divisor > vk().max_vertex_divisor) vk_stop("draw", std::format("vertex stream {} has divisor {}, device maximum {}", s, divisor, vk().max_vertex_divisor));
        e.binding_keys[binding_count++] = {s, s == fallback ? 0 : st.stride, static_cast<u32>(divisor ? VK_VERTEX_INPUT_RATE_INSTANCE : VK_VERTEX_INPUT_RATE_VERTEX), divisor ? divisor : 1};
        record_note(e.notes, StateField::VertexStreamDivisor, st.divisor);
    }
    e.binding_count = binding_count;
    e.attribute_count = attribute_count;
    e.fallback = fallback;
    e.layout_key = hash_bytes(e.binding_keys, sizeof(VertexBindingKey) * binding_count);
    e.layout_key = hash_bytes(e.attribute_keys, sizeof(VertexAttributeKey) * attribute_count, e.layout_key);
}

// The entry for this draw: the one the last draw used when it fits, else the queue's entry for the hash, made when it does not fit.
const VertexInputEntry& vertex_input(QueueDraw& qd, const DrawState& d, const ShaderRow& vertex) {
    const u8* const input = reinterpret_cast<const u8*>(&d.attrib);
    const size_t input_bytes = static_cast<size_t>(reinterpret_cast<const u8*>(&d.stream_count) + sizeof d.stream_count - input);
    if (input_bytes > sizeof VertexInputEntry::block) vk_stop("draw", "the vertex input block of the draw state is larger than the copy an entry keeps");
    const auto fits = [&](const VertexInputEntry& e) { return e.serial && e.row == &vertex && e.block_bytes == input_bytes && std::memcmp(e.block, input, input_bytes) == 0; };
    if (qd.vertex_input_last && fits(*qd.vertex_input_last)) return *qd.vertex_input_last;
    u64 h = reinterpret_cast<u64>(&vertex) * 0x9E3779B97F4A7C15ull;
    const u32* words = reinterpret_cast<const u32*>(input);
    for (u32 i = 0; i < 24; ++i) h = (h ^ words[i]) * 0xBF58476D1CE4E5B9ull;  // the first attributes: an index, the compare is of every byte
    h ^= (u64{d.attrib_count} << 32) | d.stream_count;
    VertexInputEntry& e = qd.vertex_input[(h ^ (h >> 31)) % qd.vertex_input.size()];
    if (!fits(e)) {
        fill_vertex_input(e, d, vertex, input, input_bytes);
        e.serial = ++qd.vertex_input_serial;
    }
    qd.vertex_input_last = &e;
    return e;
}


// What a stage reads through the driver's banks, worked out from its row once: a row is one kind of stage, so it has one NVN stage and one list of words. The checks that stop the run for a
// word the runtime has no meaning for are made when the plan is (every later draw of the row passes them), the checks of what the game has bound are made at every draw.
//
// A draw writes into the ring only the words of c0 and c2 the stage can read: the stage reads the offsets its row lists (a texture or image handle word, a storage buffer's address, the group
// counts) and the two ABI words of c2 the module reads on its own (the texture type masks, and for a vertex stage the formats of its attributes). The rest of the 3 KiB
// was zeroed at every draw (and for the stages that read nothing of c0, 2 KiB of it never read) and is left as it was.
struct StagePlan {
    VkDescriptorUpdateTemplate update = VK_NULL_HANDLE;
    u32 storage_slots[16], storage_offsets[16];  // graphics: the storage buffer slots whose descriptor the stage reads, and the first c0 offset that names each
    u32 storage_count = 0;
    u32 uniform_slots[16], uniform_offsets[16];  // compute: the uniform buffers it reads through c0
    u32 uniform_count = 0;
    u32 texture_slots[64], texture_count = 0;    // the texture handle words it reads (c2[0x20 + 8 i])
    u32 image_slots[64], image_count = 0;        // the image handle words (c2[0x120 + 8 i])
    u32 banks[16], bank_count = 0;               // the constant banks 3 to 17 it reads
    InterpBankLayout interp[16];
};

const StagePlan& stage_plan(const ShaderRow& row, u32 nvn_stage, bool compute, const StageBinding& binding) {
    if (row.draw_plan) return *static_cast<const StagePlan*>(row.draw_plan);
    StagePlan* plan = new StagePlan();
    auto add_unique = [](u32* list, u32* offsets, u32& count, u32 slot, u32 offset) {
        for (u32 i = 0; i < count; ++i)
            if (list[i] == slot) return;
        list[count] = slot;
        if (offsets) offsets[count] = offset;
        ++count;
    };
    // The words of the driver's bank c0 the stage reads that the runtime does not know the meaning of stop the run (never a made-up value): the runtime fills the storage buffer
    // descriptors, 8 bytes of address at (base + i) * 16.
    for (const u32 offset : row.c0) {
        const u32 index = offset / 16;
        if (compute && index >= kComputeUniformBase && index < kComputeUniformBase + 16 && offset % 16 < 8) {  // a uniform buffer's address (the size word is not read by any stage)
            add_unique(plan->uniform_slots, plan->uniform_offsets, plan->uniform_count, index - kComputeUniformBase, offset);
            continue;
        }
        if (index < kStorageBase[nvn_stage] || index >= kStorageBase[nvn_stage] + 16 || offset % 16 >= 8) {
            std::string bound;  // what the game has bound for this stage, for the evidence of what the word is
            for (u32 i = 0; i < 16; ++i)
                if (binding.uniform[i].bound) bound += std::format(" uniform {}: 0x{:x}+0x{:x};", i, binding.uniform[i].address, binding.uniform[i].size);
            for (u32 i = 0; i < 16; ++i)
                if (binding.storage[i].bound) bound += std::format(" storage {}: 0x{:x}+0x{:x};", i, binding.storage[i].address, binding.storage[i].size);
            vk_stop("draw", std::format("stage {} ({}) reads c0 offset 0x{:x}, which is not a storage buffer descriptor of its stage: the runtime has no meaning for it. Bound for the stage:{}", row.hash.substr(0, 12),
                                        shader_kind_name(row.kind), offset, bound));
        }
        const u32 at = index * 16;
        if (at + 16 > kC0Bytes) vk_stop("draw", std::format("storage buffer {} of stage {} falls at c0 offset 0x{:x}, past the {} bytes of the bank the runtime fills", index - kStorageBase[nvn_stage], nvn_stage, at, kC0Bytes));
        add_unique(plan->storage_slots, plan->storage_offsets, plan->storage_count, index - kStorageBase[nvn_stage], offset);
    }
    if (row.c0_indirect) vk_stop("draw", std::format("stage {} reads c0 with a register offset", row.hash.substr(0, 12)));
    for (const u32 offset : row.c2) {  // c2 holds the texture handles at 0x20 + 8 i and the image handles at 0x120 + 8 i
        const bool texture = offset >= 0x20 && offset < 0x120 && (offset - 0x20) % 8 == 0, image = offset >= 0x120 && offset < 0x320 && (offset - 0x120) % 8 == 0;
        if (!texture && !image) vk_stop("draw", std::format("stage {} ({}) reads c2 offset 0x{:x}, which is not a texture or image handle: the runtime has no meaning for it", row.hash.substr(0, 12), shader_kind_name(row.kind), offset));
        if (texture) add_unique(plan->texture_slots, nullptr, plan->texture_count, (offset - 0x20) / 8, offset);
        else add_unique(plan->image_slots, nullptr, plan->image_count, (offset - 0x120) / 8, offset);
    }
    if (row.c2_indirect) vk_stop("draw", std::format("stage {} reads c2 with a register offset", row.hash.substr(0, 12)));
    for (u32 bank = 3; bank < 18; ++bank) {
        if (!(row.banks & (1u << bank))) continue;
        plan->banks[plan->bank_count] = bank;
        if (!compute || bank == kInterpCameraBank) {
            InterpBankLayout& layout = plan->interp[plan->bank_count];
            const auto begin = std::lower_bound(row.uniform_words.begin(), row.uniform_words.end(), bank << 14);
            const u32 limit = (bank << 14) + (compute ? kInterpCameraBytes / 4 : (1u << 14));
            const auto end = std::lower_bound(begin, row.uniform_words.end(), limit);
            layout.words = {begin, end};
            if (!compute) {
                for (u32 lane = 0; lane < 4; ++lane)
                    layout.indexed_lanes |= static_cast<u8>(((row.uniform_indexed_lanes[lane] >> bank) & 1u) << lane);
                const auto first = std::lower_bound(row.uniform_excluded_words.begin(), row.uniform_excluded_words.end(), bank << 14);
                const auto last = std::lower_bound(first, row.uniform_excluded_words.end(), (bank + 1) << 14);
                layout.excluded = {first, last};
                layout.indirect = layout.indexed_lanes == 15 && layout.excluded.empty();
            }
            layout.key = hash_bytes(layout.words.data(), layout.words.size_bytes(), layout.indexed_lanes + 1);
            layout.key = hash_bytes(layout.excluded.data(), layout.excluded.size_bytes(), layout.key);
        }
        ++plan->bank_count;
    }
    // The list of uniform banks is fixed by the shader. Let Vulkan
    // prepare the scatter from our packed buffer infos just once.
    std::array<VkDescriptorUpdateTemplateEntry, 17> entries;
    for (u32 i = 0; i < plan->bank_count + 2; ++i) {
        const u32 bank = i < 2 ? 2 * i : plan->banks[i - 2];
        entries[i] = {bank, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, i * sizeof(VkDescriptorBufferInfo), sizeof(VkDescriptorBufferInfo)};
    }
    VkDescriptorUpdateTemplateCreateInfo info{VK_STRUCTURE_TYPE_DESCRIPTOR_UPDATE_TEMPLATE_CREATE_INFO};
    info.descriptorUpdateEntryCount = plan->bank_count + 2;
    info.pDescriptorUpdateEntries = entries.data();
    info.templateType = VK_DESCRIPTOR_UPDATE_TEMPLATE_TYPE_DESCRIPTOR_SET;
    info.descriptorSetLayout = globals().creator->bank_layout(static_cast<u32>(row.kind));
    vk_check(vkCreateDescriptorUpdateTemplate(vk().device, &info, nullptr, &plan->update), "vkCreateDescriptorUpdateTemplate");
    row.draw_plan = plan;
    return *plan;
}

// A buffer can read storage previously used as a texture. Flush before starting a draw or dispatch so that the copy
// never lands inside dynamic rendering. The pool bounds keep ordinary uniform and vertex reads out of the registry.
void prepare_buffer(VkQueueData& q, const BufferRange& buffer, bool storage = false) {
    if (!buffer.bound || !buffer.size) return;
    if (capture_full()) capture_reference(buffer.address, buffer.size);
    auto* pool = nvn_pool_at_gpu(buffer.address);
    if (!pool) return;  // the binding's normal range check reports the missing buffer with the shader and slot
    auto* data = pool->vk_ready.load(std::memory_order_acquire);
    if (!data && storage) data = &vk_pool_data(*pool);
    if (!data) return;  // no image in this pool has been prepared
    const u64 offset = buffer.address - pool->gpu_base;
    if (offset > data->size || buffer.size > data->size - offset) vk_stop("buffer", "a shader or vertex buffer extends past the end of its memory pool");
    if (storage) data->note_buffer_write(offset, buffer.size);
    if (!storage && (offset >= data->image_end || offset + buffer.size <= data->image_begin)) return;
    const VkBufferRange range{data->buffer, offset, data};
    if (!vk_texture_overlaps(range, buffer.size)) return;
    vk_end_rendering(q);
    vk_texture_sync_buffer(q, range, buffer.size);
    if (storage) q.record->storage_aliases.emplace_back(range, buffer.size);
}

void prepare_stage_buffers(VkQueueData& q, std::span<const StageBinding* const> bindings, std::span<const ShaderRow* const> rows) {
    q.record->storage_aliases.clear();
    for (size_t s = 0; s < rows.size(); ++s) {
        const auto& row = *rows[s];
        const auto& binding = *bindings[s];
        const StagePlan& plan = stage_plan(row, nvn_stage_of_kind(row.kind), row.kind == ShaderKind::Compute, binding);
        for (u32 i = 0; i < plan.storage_count; ++i) prepare_buffer(q, binding.storage[plan.storage_slots[i]], row.writes_global);
        for (u32 i = 0; i < plan.uniform_count; ++i) prepare_buffer(q, binding.uniform[plan.uniform_slots[i]]);
        for (u32 i = 0; i < plan.bank_count; ++i) prepare_buffer(q, binding.uniform[plan.banks[i] - 3]);
    }
}

void finish_storage_writes(VkQueueData& q) {
    const RecordState& r = *q.record;
    if (r.storage_writes.empty() && r.storage_aliases.empty()) return;
    vk_end_rendering(q);
    for (NvnTexture* texture : r.storage_writes) vk_texture_written(q, *texture);
    for (const auto& [range, size] : r.storage_aliases) vk_pool_gpu_write(q, range, size);
}

// Rigid shapes and weighted meshes share vertex shaders. A rigid draw can
// inherit another model's c8 but selects its own c10 transform exclusively.
// Read the same influence count as the shader, from a native shape upload.
bool uses_rigid_shape(const StageBinding& binding) {
    const BufferRange& shape = binding.uniform[7];  // vertex c10
    if (!shape.bound || shape.size != 0x100 || !binding.shader || !(binding.shader->banks & (1u << 10))) return false;
    NvnPool* pool = nvn_pool_at_gpu(shape.address);
    if (!pool || !pool->cpu_visible || pool->virtual_pool) return false;
    const u64 offset = shape.address - pool->gpu_base;
    const std::lock_guard lock(pool->pose_lock);
    const auto it = pool->pose_buffers.find(offset);
    if (it == pool->pose_buffers.end() || !it->second->shape_uniform) return false;
    u32 influences;
    std::memcpy(&influences, reinterpret_cast<const void*>(pool->memory + offset + 48), sizeof influences);
    return influences == 0;
}

// The native renderer submits a previously recorded skeleton slot on update
// passes. An extra pass can already pick up the next slot. Keep the same raw
// endpoint through this step while that slot and its contents remain valid.
PaletteAnchor* select_palette_anchor(VkQueueData& q, const StageBinding& binding, u64 view_key, u64 address, const VkBufferRange& range, size_t bytes) {
    NvnPool* pool = range.pool->pool;
    if (!range.pool->host_visible || !pool || uses_rigid_shape(binding)) return nullptr;
    const std::lock_guard lock(pool->pose_lock);
    const auto upload = pool->pose_buffers.find(range.offset);
    if (upload == pool->pose_buffers.end()) return nullptr;
    const NvnBuffer& buffer = *upload->second;
    const u64 step = frame_rate_step_number();
    const bool saved = step < buffer.palette_step;
    if ((saved ? buffer.saved_palette.size() * sizeof(u32) : buffer.palette_bytes) != bytes) return nullptr;
    const auto& previous = saved ? buffer.saved_previous : buffer.previous_palette;
    InterpHash consumer{view_key};
    consumer.add(saved ? buffer.saved_owner : buffer.palette_owner);
    QueueDraw& queue = queue_draw(q);
    if (queue.palette_step != step) {
        queue.palette_step = step;
        queue.palette_anchors.clear();
        queue.palette_words.clear();
    }
    auto first = std::find_if(queue.palette_anchors.begin(), queue.palette_anchors.end(), [&](const PaletteAnchor& a) { return a.owner == consumer.value; });
    const size_t words = bytes / sizeof(u32);
    const auto* source = saved ? buffer.saved_palette.data() : reinterpret_cast<const u32*>(pool->memory + range.offset);
    if (first != queue.palette_anchors.end()) {
        if (frame_rate_pass_index() && !first->ambiguous && first->word_count == words) return &*first;
        const auto match = std::find_if(first, queue.palette_anchors.end(), [&](const PaletteAnchor& a) {
            return a.owner == consumer.value && a.address == address && a.word_count == words &&
                   !std::memcmp(queue.palette_words.data() + a.first_word, source, bytes);
        });
        if (match != queue.palette_anchors.end()) return &*match;
        first->ambiguous = true;
    }
    const bool has_previous = step - (saved ? buffer.saved_step : buffer.palette_step) <= 1 && previous.size() == words;
    queue.palette_anchors.push_back({consumer.value, address, queue.palette_words.size(), words, has_previous});
    queue.palette_words.insert(queue.palette_words.end(), source, source + words);
    if (has_previous) queue.palette_words.insert(queue.palette_words.end(), previous.begin(), previous.end());
    return &queue.palette_anchors.back();
}

// Even an exact endpoint in the same native slot can be overwritten while the
// GPU is still reading it. Keep one copy per submission until its fence signals.
bool copy_palette_anchor(PaletteAnchor& anchor, const u32* words, SlotData& slot, u64 alignment, VkDescriptorBufferInfo& info) {
    const u64 bytes = anchor.word_count * sizeof(u32);
    if (anchor.copied_slot != &slot || anchor.copied_generation != slot.generation) {
        const u64 offset = (slot.ring_used + alignment - 1) & ~(alignment - 1);
        if (offset + bytes > kRingBytes - 5 * kBankBytes) {
            bump(stats().palette_ring_full);
            return false;
        }
        std::memcpy(slot.ring_mapped + offset, words, bytes);
        slot.ring_used = (offset + bytes + alignment - 1) & ~(alignment - 1);
        if (!slot.ring_coherent) vmaFlushAllocation(vk().vma, slot.ring_allocation, offset, bytes);
        anchor.copied_slot = &slot;
        anchor.copied_generation = slot.generation;
        anchor.copied_offset = offset;
    }
    info = {slot.ring, anchor.copied_offset, bytes};
    return true;
}

// Leave space for the vertex palette before any optional blends use the
// rest of this submission. Its descriptor can need an exact copy on any pass.
u64 palette_reserve(const StageBinding& stage, const Globals& g) {
    const auto& binding = stage.uniform[5];
    if (!binding.bound || !stage.shader || !(stage.shader->banks & (1u << 8)) || !frame_rate_on()) return 0;
    const u64 bytes = std::min(binding.size, g.max_uniform_range);
    // The skeleton resource has two 16-bit counts of 48-byte matrices.
    if (bytes > 2ull * UINT16_MAX * 48 || bytes % 48) return 0;
    return (bytes + g.min_uniform_alignment - 1) & ~(g.min_uniform_alignment - 1);
}

void particle_history(VkQueueData& q, const DrawState& d, const VertexFormats& formats, const ParticleShaderInputs& inputs,
                      u64 key, ParticleRewind& sample) {
    const auto packed = [&](u32 location) {
        const auto& attr = d.attrib[location];
        const auto& stream = d.stream[attr.stream];
        return formats.format[location] == VK_FORMAT_R32G32B32A32_SFLOAT && !attr.offset && stream.stride == 16 &&
               stream.divisor == 1 && d.vertex_buffer[attr.stream].bound;
    };
    const u32 motion_location = inputs.snapshots() ? inputs.position : inputs.delta;
    if (inputs.velocity >= 32 || motion_location >= 32 || !packed(inputs.velocity) || !packed(motion_location)) return;
    const auto& velocity = d.vertex_buffer[d.attrib[inputs.velocity].stream];
    const auto& motion = d.vertex_buffer[d.attrib[motion_location].stream];
    const u64 bytes = std::min(velocity.size, motion.size) & ~u64{15};
    if (!bytes || bytes > ParticleHistory::kStepBytes / 2) return;
    ParticleHistory& h = queue_draw(q).particles;
    const u64 step = frame_rate_step_number();
    if (h.step != step) {
        h.previous.swap(h.current);
        h.current.clear();
        if (step != h.step + 1) h.previous.clear();
        h.step = step;
        h.used = h.copied = 0;
    }
    if (sample.previous_weight > 0) {
        const auto it = std::ranges::find(h.previous, key, &ParticleHistory::Stream::key);
        if (it != h.previous.end()) {
            sample.previous_address = h.storage.address + it->offset;
            sample.previous_count = static_cast<u32>(it->bytes / 16);
        }
    }
    if (frame_rate_pass_index() || h.used + 2 * bytes > ParticleHistory::kStepBytes ||
        std::ranges::find(h.current, key, &ParticleHistory::Stream::key) != h.current.end()) return;
    // Copy at the end of this rendering scope. The draw's vertex bindings
    // already retain both pools through this submission.
    const u64 offset = (step & 1) * ParticleHistory::kStepBytes + h.used;
    h.current.push_back({key, offset, bytes, vk_resolve(velocity.address, bytes, "particle velocities"),
                         vk_resolve(motion.address, bytes, "particle motion")});
    h.used += 2 * bytes;
}

// `bound`: a graphics draw's (null for a dispatch's): set true when the set returned is the one the stage's kind has bound in the open command buffer already (written from the same buffers: the
// caller binds nothing); false when it is a new set to bind.
VkDescriptorSet build_stage_set(Context& c, VkQueueData& q, DrawState& d, u32 nvn_stage, const ShaderRow& row, const StageMasks& masks, const VertexFormats* vertex = nullptr, u64* palette_address = nullptr, u64 view_key = 0, VertexAnimationBlend* animation = nullptr, bool* bound = nullptr) {
    (void)c;
    Globals& g = globals();
    SlotData& slot = slot_data(q);
    const StageBinding& binding = d.stage[nvn_stage];
    const u64 value = vk_queue_open_value(q);
    const bool compute = row.kind == ShaderKind::Compute;
    const StagePlan& plan = stage_plan(row, nvn_stage, compute, binding);
    if (bound) *bound = false;
    if (slot.ring_used + kBankBytes > kRingBytes) vk_stop("draw", "the ring of the driver's constant banks of one command buffer is full");
    if (slot.sets_used >= kSetsPerSlot) vk_stop("draw", "the descriptor sets of one command buffer are used up");
    // A stage that reads a storage buffer's descriptor takes its address from it: an unbound slot reads as address 0, and a load or store through it faults the GPU (a device loss,
    // not a wrong picture), so a slot the game never bound stops the run here, by name.
    for (u32 k = 0; k < plan.storage_count; ++k)
        if (!binding.storage[plan.storage_slots[k]].bound)
            vk_stop("draw", std::format("stage {} ({}) reads storage buffer slot {} (c0 offset 0x{:x}), which the game has not bound for this stage: its address would be 0", row.hash.substr(0, 12), shader_kind_name(row.kind),
                                        plan.storage_slots[k], plan.storage_offsets[k]));
    for (u32 k = 0; k < plan.uniform_count; ++k)
        if (!binding.uniform[plan.uniform_slots[k]].bound)
            vk_stop("draw", std::format("stage {} ({}) reads uniform buffer slot {} through c0 offset 0x{:x}, which the game has not bound for this stage: its address would be 0", row.hash.substr(0, 12), shader_kind_name(row.kind),
                                        plan.uniform_slots[k], plan.uniform_offsets[k]));
    // c0 and c2 for this stage and draw: the ring bytes of an earlier draw of this command buffer with the same inputs, or new ones
    u32 key[kC02KeyWords];
    u32 key_words = 0;
    bool cacheable = !compute;
    const bool guarded = vk_diag_guard_address() != 0;
    u32 expired = 0;
    if (guarded) {
        for (u32 i = 0; i < plan.bank_count; ++i) {
            const u32 bank = plan.banks[i];
            if (binding.uniform[bank - 3].expired) expired |= 1u << bank;
        }
    }
    const auto push = [&](u32 word) {
        if (key_words < kC02KeyWords) key[key_words++] = word;
        else cacheable = false;
    };
    if (cacheable) {
        push(static_cast<u32>(reinterpret_cast<u64>(&row)));
        push(static_cast<u32>(reinterpret_cast<u64>(&row) >> 32));
        for (u32 k = 0; k < plan.storage_count; ++k) {
            const BufferRange& s = binding.storage[plan.storage_slots[k]];
            push(static_cast<u32>(s.address));
            push(static_cast<u32>(s.address >> 32));
            push(static_cast<u32>(std::min<u64>(s.size, 0xFFFFFFFFull)));
        }
        for (u32 k = 0; k < plan.texture_count; ++k) push((binding.texture_bound >> plan.texture_slots[k]) & 1 ? binding.texture[plan.texture_slots[k]] : 0);
        for (u32 k = 0; k < plan.image_count; ++k) push((binding.image_bound >> plan.image_slots[k]) & 1 ? binding.image[plan.image_slots[k]] : 0);
        push(masks.unsigned_mask);
        push(masks.signed_mask);
        if (guarded) push(expired);
        if (vertex)
            for (const u32 w : vertex->widths) push(w);
    }
    C02Entry* entry = nullptr;
    bool reuse = false;
    if (cacheable) {
        auto& table = slot.c02[static_cast<u32>(row.kind)];
        if (!table) table.reset(new C02Entry[kC02Entries]);
        u64 h = 0x9E3779B97F4A7C15ull;
        for (u32 i = 0; i < key_words; ++i) h = (h ^ key[i]) * 0xBF58476D1CE4E5B9ull;
        entry = &table[(h ^ (h >> 29)) % kC02Entries];
        reuse = entry->generation == slot.generation + 1 && entry->n == key_words && std::memcmp(entry->words, key, key_words * 4) == 0;
    }
    u64 c0_offset, c2_offset;
    if (reuse) {
        c0_offset = entry->c0_offset;
        c2_offset = entry->c2_offset;
    } else {
        c0_offset = slot.ring_used;
        c2_offset = slot.ring_used + kC0Bytes;
        slot.ring_used += kBankBytes;
        u8* c0 = slot.ring_mapped + c0_offset;
        u8* c2 = slot.ring_mapped + c2_offset;
        // the storage buffer descriptors the stage reads (an address and a size, 16 bytes)
        auto descriptor = [&](u32 index, const BufferRange& s, const char* what) {
            u8 bytes[16] = {};
            const u32 size32 = static_cast<u32>(std::min<u64>(s.size, 0xFFFFFFFFull));
            std::memcpy(bytes, &s.address, 8);
            std::memcpy(bytes + 8, &size32, 4);
            std::memcpy(c0 + index * 16, bytes, 16);
            const VkBufferRange range = vk_resolve(s.address, std::max<u64>(s.size, 1), what);
            gpu_use_note(range.pool->use, q, value);
        };
        for (u32 k = 0; k < plan.storage_count; ++k) descriptor(kStorageBase[nvn_stage] + plan.storage_slots[k], binding.storage[plan.storage_slots[k]], "BindStorageBuffer");
        for (u32 k = 0; k < plan.uniform_count; ++k) descriptor(kComputeUniformBase + plan.uniform_slots[k], binding.uniform[plan.uniform_slots[k]], "BindUniformBuffer");
        // the texture and image handles it reads (a word, then the zero word beside it)
        for (u32 k = 0; k < plan.texture_count; ++k) {
            const u32 i = plan.texture_slots[k];
            const u64 handle = (binding.texture_bound >> i) & 1 ? binding.texture[i] : 0;
            std::memcpy(c2 + 0x20 + 8 * i, &handle, 8);
        }
        for (u32 k = 0; k < plan.image_count; ++k) {
            const u32 i = plan.image_slots[k];
            const u64 handle = (binding.image_bound >> i) & 1 ? binding.image[i] : 0;
            std::memcpy(c2 + 0x120 + 8 * i, &handle, 8);
        }
        std::memcpy(c2 + kUnsignedTextureMask, &masks.unsigned_mask, 4);
        std::memcpy(c2 + kSignedTextureMask, &masks.signed_mask, 4);
        if (guarded) std::memcpy(c2 + kExpiredUniformMask, &expired, 4);
        if (vertex) std::memcpy(c2 + kVertexFormatWords, vertex->widths, sizeof vertex->widths);
        if (!slot.ring_coherent) vmaFlushAllocation(vk().vma, slot.ring_allocation, c0_offset, kBankBytes);
        if (entry) {
            entry->generation = slot.generation + 1;
            entry->n = key_words;
            std::memcpy(entry->words, key, key_words * 4);
            entry->c0_offset = c0_offset;
            entry->c2_offset = c2_offset;
        }
    }
    if (vk_recording_check()) {  // run --check-recording: the words the stage can read, against the bytes the old algorithm made (zeroed banks, every bound handle and storage descriptor written)
        static thread_local u8 ref0[kC0Bytes], ref2[kC2Bytes];
        std::memset(ref0, 0, sizeof ref0);
        std::memset(ref2, 0, sizeof ref2);
        for (u32 i = 0; i < 16; ++i) {
            const BufferRange& s = binding.storage[i];
            if (s.bound && std::any_of(row.c0.begin(), row.c0.end(), [&](u32 offset) { return offset / 16 == kStorageBase[nvn_stage] + i; })) {
                const u32 at = (kStorageBase[nvn_stage] + i) * 16, size32 = static_cast<u32>(std::min<u64>(s.size, 0xFFFFFFFFull));
                std::memcpy(ref0 + at, &s.address, 8);
                std::memcpy(ref0 + at + 8, &size32, 4);
            }
        }
        if (compute)
            for (u32 i = 0; i < 16; ++i) {
                const BufferRange& u = binding.uniform[i];
                if (u.bound && std::any_of(row.c0.begin(), row.c0.end(), [&](u32 offset) { return offset / 16 == kComputeUniformBase + i; })) {
                    const u32 at = (kComputeUniformBase + i) * 16, size32 = static_cast<u32>(std::min<u64>(u.size, 0xFFFFFFFFull));
                    std::memcpy(ref0 + at, &u.address, 8);
                    std::memcpy(ref0 + at + 8, &size32, 4);
                }
            }
        for (u32 i = 0; i < 64; ++i) {
            if (binding.texture_bound & (u64{1} << i)) std::memcpy(ref2 + 0x20 + 8 * i, &binding.texture[i], 4);
            if (binding.image_bound & (u64{1} << i)) std::memcpy(ref2 + 0x120 + 8 * i, &binding.image[i], 4);
        }
        std::memcpy(ref2 + kUnsignedTextureMask, &masks.unsigned_mask, 4);
        std::memcpy(ref2 + kSignedTextureMask, &masks.signed_mask, 4);
        if (guarded) std::memcpy(ref2 + kExpiredUniformMask, &expired, 4);
        if (vertex) std::memcpy(ref2 + kVertexFormatWords, vertex->widths, sizeof vertex->widths);
        auto same = [&](const u8* ring, const u8* ref, u32 offset, u32 bytes) { return std::memcmp(ring + offset, ref + offset, bytes) == 0; };
        const u8* ring0 = slot.ring_mapped + c0_offset;
        const u8* ring2 = slot.ring_mapped + c2_offset;
        bool ok = true;
        for (const u32 offset : row.c0) ok &= same(ring0, ref0, offset & ~3u, 4);
        for (const u32 offset : row.c2) ok &= same(ring2, ref2, offset & ~3u, 4);
        ok &= same(ring2, ref2, kUnsignedTextureMask, guarded ? 12 : 8);
        if (vertex) ok &= same(ring2, ref2, kVertexFormatWords, 128);
        ++g_checks.stage_bytes;
        if (!ok) vk_stop("recording check", std::format("the stage {} ({}) reads other bytes of c0/c2 than the old algorithm wrote (reuse {})", row.hash.substr(0, 12), shader_kind_name(row.kind), reuse));
    }
    // Only the banks the stage reads are written (the set layout's bindings are partially bound: one the module does not use is never read), 0 and 2 first. They are worked out before the set is
    // taken: a draw whose banks are the ones the last set of its kind was written from needs no new set.
    const u32 kind = static_cast<u32>(row.kind);
    std::array<VkDescriptorBufferInfo, 17> infos;
    const u32 n = plan.bank_count + 2;
    const VkBuffer ring = slot.ring;
    infos[0] = {ring, c0_offset, kC0Bytes};
    infos[1] = {ring, c2_offset, kC2Bytes};
    const bool interpolating = vk_interp_on();
    const u64 palette_space = interpolating && nvn_stage == 0 ? palette_reserve(binding, g) : 0;
    for (u32 k = 0; k < plan.bank_count; ++k) {
        const u32 bank = plan.banks[k];
        VkDescriptorBufferInfo info{VK_NULL_HANDLE, 0, VK_WHOLE_SIZE};
        const BufferRange& u = binding.uniform[bank - 3];
        if (u.expired) bump(stats().expired_uniform_slots);
        if (u.bound && u.size) {  // only the banks the stage reads
            const u64 range_size = std::min<u64>(u.size, g.max_uniform_range);
            u64 address = u.address;
            VkBufferRange range;  // one pool lookup for the stop and the range
            if (!vk_resolve_if_mapped(u.address, range_size, "BindUniformBuffer", range))
                vk_stop("BindUniformBuffer", std::format("stage {} ({}) reads bank c{} (uniform buffer {}), bound at 0x{:x}+0x{:x} at present {}, and that address is in no memory pool ({})", row.hash.substr(0, 12),
                                                         shader_kind_name(row.kind), bank, bank - 3, u.address, u.size, vk_diag_present_now(), nvn_describe_address(u.address)));
            const VkBufferRange native = range;
            PaletteAnchor* anchor = nvn_stage == 0 && bank == 8 && frame_rate_on() ? select_palette_anchor(q, binding, view_key, address, range, range_size) : nullptr;
            const u64 palette_owner = anchor ? anchor->owner : 0;
            if (anchor) address = anchor->address;
            const u32* anchor_words = anchor ? &queue_draw(q).palette_words[anchor->first_word] : nullptr;
            if (range.offset % g.min_uniform_alignment != 0) vk_stop("draw", std::format("uniform buffer {} of stage {} is at pool offset 0x{:x}, not a multiple of the device's {}-byte uniform buffer alignment", bank - 3, nvn_stage, range.offset, g.min_uniform_alignment));
            gpu_use_note(native.pool->use, q, value);
            info = {native.buffer, native.offset, range_size};
            const bool compute_camera = compute && bank == kInterpCameraBank && range_size == kInterpCameraBytes && !plan.interp[k].indirect;
            if (interpolating && (!compute || compute_camera) && range.pool->host_visible && range.pool->pool) {
                // The frame-rate enhancement: the draw binds the words of this buffer between the game's last two states (vk_interpolate.h), in the ring, when they are not the game's own.
                const u64 capacity = kRingBytes - 5 * kBankBytes - (bank < 8 ? palette_space : 0);
                InterpRing interp_ring{slot.ring_mapped, &slot.ring_used, capacity, g.min_uniform_alignment, slot.ring_allocation, &slot, slot.generation};
                InterpProducer producer;
                producer.owner = bank == 10 ? binding.shape.owner : palette_owner;
                if (anchor && anchor->has_previous) producer.previous_palette = anchor_words + anchor->word_count;
                if (anchor) {
                    const auto& camera = binding.uniform[kInterpCameraBank - 3];
                    if (camera.bound && camera.size == kInterpCameraBytes)
                        producer.palette_camera = static_cast<const u32*>(nvn_gpu_to_host(camera.address, camera.size));
                }
                if (bank == 10 && binding.shape.has_pose) {
                    InterpHash shape{view_key};
                    shape.add(binding.shape.owner);
                    producer.owner = shape.value;
                    producer.view = view_key;
                    producer.mesh = d.vertex_buffer[0].address;
                    producer.shape = &binding.shape.pose;
                }
                if (bank == 12 || bank == 13) {
                    const auto& batch = binding.batch[bank - 12];
                    producer.owner = batch.owner;
                    if (batch.owner) producer.instances = batch.instances;
                }
                if (bank == 8 && !palette_owner && range_size == 12288 && binding.batch[0].owner &&
                    binding.batch[0].owner == binding.batch[1].owner && (row.banks & (1u << 12)) && (row.banks & (1u << 13))) {
                    producer.owner = binding.batch[0].owner;
                    producer.batch_palette = true;
                }
                producer.stencil_volume = bank == 10 && range_size == 96 && (d.depth_stencil[0] & 4) && q.record->colors.empty();
                producer.depth_view = !compute && bank == kInterpCameraBank && q.record->colors.empty();
                if (nvn_stage == 0 && bank == kInterpCameraBank && d.scissor[0][3] > 0 && d.scissor[0][3] < d.viewport[0][3]) {
                    producer.clip_height = 2.f * d.scissor[0][3] / d.viewport[0][3];
                    producer.clip_center_y = (2.f * (d.scissor[0][1] - d.viewport[0][1]) + d.scissor[0][3]) / d.viewport[0][3] - 1.f;
                }
                const u32* source = anchor ? anchor_words : reinterpret_cast<const u32*>(range.pool->pool->memory + range.offset);
                const bool particle_block = animation && bank == row.particle.bank;
                if (particle_block && range_size >= (kParticleStepWord + 1) * sizeof(u32)) {
                    const BufferRange& resource = binding.uniform[kParticleStaticBank - 3];
                    const bool strip = row.particle.position == 32;
                    const auto& attr = d.attrib[strip ? 0 : row.particle.position];
                    if (attr.format && d.stream[attr.stream].divisor == (strip ? 0u : 1u) && d.vertex_buffer[attr.stream].bound && resource.bound) {
                        // The emitter is named by its program and its static block, which the effect's resource holds while it is loaded (the particle streams and the dynamic
                        // block are carved from a scratch buffer sized by the live particle counts, so their addresses move whenever an earlier emitter's count changes).
                        InterpHash emitter;
                        emitter.add(reinterpret_cast<u64>(&row));
                        emitter.add(resource.address);
                        animation->particle = vk_interp_particle_rewind(emitter.value, address, source[kParticleTimeWord], source[kParticleStepWord]);
                        producer.emitter = animation->particle.key;
                        if (vertex) particle_history(q, d, *vertex, row.particle, animation->particle.key, animation->particle);
                    }
                }
                constexpr u32 vat_slots = (1u << kVatPositionSlot) | (1u << kVatRotationSlot);
                if (animation && row.vertex_animation && bank == kVatBank && range_size >= (kVatFrameWord + 1) * sizeof(u32) &&
                    !((masks.unsigned_mask | masks.signed_mask) & vat_slots)) {
                    *animation = vk_interp_vertex_animation(source[kVatCountWord], source[kVatFrameWord]);
                }
                // The shader's read mask excludes clock and tick duration.
                // Its other dynamic fields follow the same emitter across draws.
                if (!particle_block || producer.emitter) {
                    const InterpBank blend = vk_interp_bank(nvn_stage, bank, plan.interp[k], address, source, range_size, interp_ring, producer);
                    if (blend.blended) info = {ring, blend.offset, range_size};
                }
            }
            if (anchor && info.buffer != ring && !copy_palette_anchor(*anchor, anchor_words, slot, g.min_uniform_alignment, info)) address = u.address;
            if (palette_owner && palette_address) *palette_address = address;
        }
        infos[k + 2] = info;
    }
    SlotData::SetMemo& memo = slot.set_memo[kind];
    if (bound && memo.value == value && memo.banks == row.banks && !std::memcmp(memo.infos, infos.data(), n * sizeof(VkDescriptorBufferInfo))) {
        bump(stats().stage_sets_reused);
        *bound = true;
        return memo.set;
    }
    if (slot.set_next[kind] >= kSetCapacity[kind]) vk_stop("draw", std::format("the {} descriptor sets of one command buffer for {} stages are used up", kSetCapacity[kind], shader_kind_name(row.kind)));
    if (slot.set_next[kind] == slot.sets[kind].size()) {  // none left that were made: a chunk more
        VkDescriptorSetLayout layouts[kSetChunk];
        std::fill(std::begin(layouts), std::end(layouts), g.creator->bank_layout(kind));
        VkDescriptorSetAllocateInfo allocate{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        allocate.descriptorPool = slot.pool;
        allocate.descriptorSetCount = kSetChunk;
        allocate.pSetLayouts = layouts;
        VkDescriptorSet made[kSetChunk];
        vk_check(vkAllocateDescriptorSets(vk().device, &allocate, made), "vkAllocateDescriptorSets (banks)");
        slot.sets[kind].insert(slot.sets[kind].end(), made, made + kSetChunk);
    }
    const VkDescriptorSet set = slot.sets[kind][slot.set_next[kind]++];
    ++slot.sets_used;
    bump(stats().set_allocations);
    vkUpdateDescriptorSetWithTemplate(vk().device, set, plan.update, infos.data());
    if (bound) {  // the caller binds it now: the memo is what the kind has bound in this command buffer
        memo.value = value;
        memo.set = set;
        memo.banks = row.banks;
        std::memcpy(memo.infos, infos.data(), n * sizeof(VkDescriptorBufferInfo));
    }
    return set;
}

// ---- the render state ---------------------------------------------------------------------------------------------------------------------

constexpr u32 bits(u32 word, u32 lo, u32 count) { return (word >> lo) & ((1u << count) - 1u); }

// QueueInitialize calls sdk 0x476830. Its setup at 0x476a10 selects generic vector 0001 (Maxwell 0x1610, bit 2).
// BindVertexAttribState (0x47a1d0) sets SOURCE_INACTIVE on unused slots.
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

// NVN indirect records have the same four or five words as Vulkan's. The
// draw count and dispatch grid may also be GPU results. Never inspect them
// on the recording thread. Track the range until its final submission.
VkBufferRange indirect_buffer(VkQueueData& q, u64 address, u64 bytes) {
    const VkBufferRange range = vk_resolve(address, bytes, "indirect commands");
    if (range.offset & 3) vk_stop("indirect commands", "argument or count address is not word aligned");
    prepare_buffer(q, {address, bytes, true});
    return range;
}

struct DrawInfo {
    u32 mode = 0;
    bool indexed = false;
    u32 index_type = 0;
    u32 count = 0, first = 0;
    u64 index_address = 0;
    s32 base_vertex = 0;
    u32 base_instance = 0, instance_count = 1;
    u64 arguments = 0, count_address = 0;
    u32 max_draws = 1, stride = 0;
    u32 staged = 0;
    u32 vertex_offset[32];
};

struct PrimitivePush {
    VkDeviceAddress src, dst;
    u32 mode, count, first, bytes;
    u32 restart, marker, instances, base_vertex, base_instance;
};
static_assert(sizeof(PrimitivePush) == 56);
VkPipelineLayout primitive_layout = VK_NULL_HANDLE;
VkPipeline primitive_pipeline = VK_NULL_HANDLE;

void record_expansion(VkCommandBuffer cb, const PrimitivePush& push) {
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, primitive_pipeline);
    vkCmdPushConstants(cb, primitive_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof push, &push);
    vk_draw_foreign_push();
    vkCmdDispatch(cb, 1, 1, 1);
}

// Preserve the order and the flat-shaded vertex of NVN's legacy primitives.
// The GPU reads the source indices after prior writes and counts the complete
// primitives left by restart markers. Its output is a draw record followed by
// 32-bit indices. Reuse the allocation within one command-buffer slot.
VkBuffer expand_primitives(VkQueueData& q, const DrawInfo& draw, const DrawState& d, u32 bytes) {
    if (draw.arguments) vk_stop("draw", "cannot size the expanded index list of an indirect legacy primitive");
    if (draw.base_instance && !vk().indirect_first_instance) vk_stop("draw", "device lacks firstInstance in generated draws");
    if (draw.mode != 2 && bits(d.polygon, 3, 2) != 2) vk_stop("draw", "non-filled polygon boundaries require edge flags");
    const u64 capacity = u64{draw.count} * (draw.mode == 2 ? 2 : 3);
    if (capacity > UINT32_MAX - 64 || u64{draw.count} * bytes > UINT32_MAX) vk_stop("draw", "expanded indices exceed the 32-bit draw range");
    vk_end_rendering(q);
    const VkCommandBuffer cb = vk_queue_cb(q);
    VkOwnedBuffer& scratch = slot_data(q).expanded_indices;
    const u64 size = sizeof(VkDrawIndexedIndirectCommand) + capacity * sizeof(u32);
    if (scratch.size < size) {
        if (scratch.buffer) vk_queue_after(q, q.open_value, [old = scratch]() mutable { vk_destroy_buffer(old); });
        scratch = vk_create_buffer(std::bit_ceil(size), VkBufferKind::DeviceScratch);
    }
    PrimitivePush push{0, scratch.address, draw.mode, draw.count, draw.first, bytes, 0, 0, draw.instance_count, static_cast<u32>(draw.base_vertex), draw.base_instance};
    if (draw.indexed) {
        const auto range = vk_resolve(draw.index_address, u64{draw.count} * bytes, "legacy indices");
        gpu_use_note(range.pool->use, q, q.open_value);
        push.src = range.pool->address + range.offset;
        push.restart = d.primitive_restart;
        push.marker = d.primitive_restart_index & (UINT32_MAX >> (32 - bytes * 8));
    }
    vk_barrier_all(cb);
    record_expansion(cb, push);
    vk_barrier_all(cb);
    return scratch.buffer;
}

// A per-vertex stream is fetched again for every instance. On discrete GPUs this
// can turn a small mesh into thousands of reads across PCIe. Stage it once on
// the GPU, after the game's writes and before the vertex fetches. The command
// buffer slot owns the bytes until its GPU work retires.
void stage_vertices(VkQueueData& q, DrawInfo& draw, const DrawState& d, const VertexInputEntry& vin) {
    if (draw.instance_count < 2 || vk().properties.deviceType != VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) return;
    constexpr u64 capacity = 1u << 20;
    for (u32 i = 0; i < vin.binding_count; ++i) {
        const u32 s = vin.binding_keys[i].binding;
        if (s == vin.fallback || d.stream[s].divisor || !d.stream[s].stride) continue;
        const auto& b = d.vertex_buffer[s];
        if (!b.bound || b.expired || !b.size || b.size > capacity) continue;
        const VkBufferRange range = vk_resolve(b.address, b.size, "BindVertexBuffer");
        if (!range.pool->host_visible) continue;
        vk_queue_cb(q);
        SlotData& slot = slot_data(q);
        const u64 offset = ((slot.vertices_used + 15) & ~u64{15}) + (range.offset & 15);
        if (offset + b.size > capacity) continue;
        if (!draw.staged) vk_end_rendering(q);
        if (!slot.vertices.buffer) slot.vertices = vk_create_buffer(capacity, VkBufferKind::DeviceScratch);
        const VkBufferCopy copy{range.offset, offset, b.size};
        vkCmdCopyBuffer(q.cb, range.buffer, slot.vertices.buffer, 1, &copy);
        draw.staged |= 1u << s;
        draw.vertex_offset[s] = static_cast<u32>(offset);
        slot.vertices_used = offset + b.size;
    }
    if (draw.staged) {
        VkMemoryBarrier2 ready{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
        ready.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
        ready.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        ready.dstStageMask = VK_PIPELINE_STAGE_2_VERTEX_ATTRIBUTE_INPUT_BIT;
        ready.dstAccessMask = VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT;
        VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        dep.memoryBarrierCount = 1;
        dep.pMemoryBarriers = &ready;
        vkCmdPipelineBarrier2(q.cb, &dep);
        vk_count(kVcBarriers);
    }
}

u32 device_word(u32 offset) {
    NvnDevice* device = nvn_device();
    return device ? *reinterpret_cast<const u32*>(device->storage + offset) : 0;
}

}  // namespace

// The window origin mode word at the start of the device's storage (sdk 0x44f4c0 to 0x44f614): 0 is NVN's default, the lower left (1: the upper left).
bool vk_origin_lower_left() { return device_word(0) == 0; }

bool vk_draw_samples_target(VkQueueData& q, const ShaderRow& pixel) {
    RecordState& r = *q.record;
    if (r.colors.size() != 1 || !r.colors[0].texture || pixel.bindless || pixel.c2_indirect) return false;
    const Target& target = r.colors[0];
    const StageUse use = handles_used(r.draw.stage[1], pixel);
    if (use.textures.size() != 1 || use.sampled.size() != 1 || !use.images.empty()) return false;
    const Registered source = registered_texture(r.draw, use.textures.words[0] & 0xFFFFF, "anti-aliasing source");
    const VkImageRec& img = vk_texture_image(*target.texture);
    if (&vk_texture_image(*source.texture) != &img || source.sampled != img.format || (target.view.format && target.view.format != img.nvn_format)) return false;
    const auto range = vk_texture_range(*source.texture, source.view);
    if (range.baseMipLevel != target.view.base_level || range.levelCount != 1 || range.baseArrayLayer != target.view.base_layer ||
        range.layerCount != 1 || target.view.layer_count != 1) return false;
    for (u32 i = 0; i < 4; ++i)
        if (source.view.swizzle[i] != 2 + i) return false;
    return true;
}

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

// Counts a value of the report's state_values and keeps it for the draws that skip the state that makes it (see DynamicShadow).
inline void log_note(DynamicShadow::NoteLog& log, StateField field, u32 value) {
    note_value(field, value);
    if (log.count < DynamicShadow::kNotesMax) log.list[log.count++] = {field, value};
    else log.overflow = true;
}
inline void replay_notes(const DynamicShadow::NoteLog& log) {
    for (u32 i = 0; i < log.count; ++i) note_value(log.list[i].field, log.list[i].value);
}

// Particle instances can be submitted one at a time in depth order. A
// ribbon occupies only firstVertex..firstVertex+count in a shared buffer.
InterpBank sample_stream(VkQueueData& q, const DrawState& d, const DrawInfo& draw, const VertexInputEntry& vin,
                         const ParticleRewind& emitter, u32 binding, const u32* host, VkDeviceSize& size) {
    const auto& inputs = vin.row->particle;
    const auto& layout = d.stream[binding];
    const bool instances = layout.divisor == 1;
    if (draw.arguments || layout.divisor > 1 || instances != (inputs.position < 32) || (!instances && draw.indexed)) return {};
    const u32 first = instances ? draw.base_instance : draw.first;
    const u32 count = instances ? draw.instance_count : draw.count;
    const u32 stride = layout.stride;
    const u64 end = u64{first} + count;
    if (!count || !stride || stride % 4 || stride > 64 * sizeof(u32) || end * stride > size) return {};
    InterpStream stream{binding, first, count, stride, 0};
    if (instances) {
        if (inputs.velocity >= 32) return {};
        const auto& velocity = d.attrib[inputs.velocity];
        // Compute updates these two streams in place before vertex fetch.
        // Leave them bound so the shader sees the completed GPU writes.
        if (emitter.previous_count && (binding == velocity.stream || binding == d.attrib[inputs.position].stream)) return {};
        const auto& source = d.vertex_buffer[velocity.stream];
        if (!source.bound || source.address % 4 || velocity.offset || d.stream[velocity.stream].stride != 16 || d.stream[velocity.stream].divisor != 1 ||
            vin.formats.format[inputs.velocity] != VK_FORMAT_R32G32B32A32_SFLOAT || end * 16 > source.size) return {};
        stream.velocities = static_cast<const u32*>(nvn_gpu_to_host(source.address + u64{first} * 16, u64{count} * 16));
        if (!stream.velocities) return {};
    }
    for (u32 locations = vin.row->input_locations; locations; locations &= locations - 1) {
        const u32 i = std::countr_zero(locations);
        const auto& attr = d.attrib[i];
        if (attr.stream != binding || vin.formats.format[i] != VK_FORMAT_R32G32B32A32_SFLOAT ||
            attr.offset % 4 || u64{attr.offset} + 16 > stride) continue;
        // Position.w is the lifetime and velocity.w the birth tick.
        const u64 mask = (i == inputs.position || i == inputs.velocity) ? 7 : 15;
        stream.float_words |= mask << (attr.offset / 4);
    }
    if (!stream.float_words) return {};
    SlotData& slot = slot_data(q);
    InterpRing ring{slot.ring_mapped, &slot.ring_used, kRingBytes - 5 * kBankBytes, globals().min_uniform_alignment, slot.ring_allocation, &slot, slot.generation};
    const InterpBank blend = vk_interp_stream(emitter, stream, host + u64{first} * (stride / 4), ring);
    if (blend.blended) size = end * stride;
    return blend;
}

void emit_vertex_buffers(VkQueueData& q, VkCommandBuffer cb, DynamicShadow& shadow, CallTally& tally, DrawState& d,
                         const DrawInfo& draw, const VertexInputEntry& vin, const ParticleRewind& emitter) {
    for (u32 b = 0; b < shadow.vb_count; ++b) {
        const u32 s = shadow.vb_list[b];
        VkBuffer buffer = VK_NULL_HANDLE;
        VkDeviceSize offset = 0, size = VK_WHOLE_SIZE;
        if (s == shadow.vb_fallback) {  // the default attribute: one vec4 (0, 0, 0, 1) that every vertex reads (stride 0)
            buffer = default_attribute_buffer();
            size = 16;
        } else if (d.vertex_buffer[s].expired) {
            vk_stop("BindVertexBuffer", std::format("vertex stream {} references a finalized pool", s));
        } else if (d.vertex_buffer[s].bound && d.vertex_buffer[s].size) {
            const VkBufferRange range = vk_resolve(d.vertex_buffer[s].address, d.vertex_buffer[s].size, "BindVertexBuffer");
            gpu_use_note(range.pool->use, q, vk_queue_open_value(q));
            buffer = range.buffer;
            offset = range.offset;
            size = d.vertex_buffer[s].size;
            if (draw.staged & (1u << s)) {
                buffer = slot_data(q).vertices.buffer;
                offset = draw.vertex_offset[s];
            }
            if (emitter.key && vin.row->particle.snapshots() && range.pool->host_visible && range.pool->pool &&
                !range.pool->pool->virtual_pool && offset % 4 == 0) {
                const u32* host = reinterpret_cast<const u32*>(range.pool->pool->memory + range.offset);
                const InterpBank blend = sample_stream(q, d, draw, vin, emitter, s, host, size);
                if (blend.blended) {
                    buffer = slot_data(q).ring;
                    offset = blend.offset;
                }
            }
        }
        set_if_changed(tally, shadow.vertex_buffer[s], VertexBufferKey{buffer, offset, size}, [&] { vkCmdBindVertexBuffers2(cb, s, 1, &buffer, &offset, &size, nullptr); });
    }
}

// VK_EXT_conservative_rasterization supplies the mode and additional coverage amount.
struct ConservativeRasterDevice {
    bool enabled = false, points_and_lines = false;
    float max_extra = 0.0f;
};
const ConservativeRasterDevice& conservative_raster_device() {
    static const ConservativeRasterDevice device = [] {
        ConservativeRasterDevice d;
        const auto& names = vk().extensions;
        d.enabled = std::find(names.begin(), names.end(), VK_EXT_CONSERVATIVE_RASTERIZATION_EXTENSION_NAME) != names.end();
        if (d.enabled) {
            VkPhysicalDeviceConservativeRasterizationPropertiesEXT limits{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CONSERVATIVE_RASTERIZATION_PROPERTIES_EXT};
            VkPhysicalDeviceProperties2 ask{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
            ask.pNext = &limits;
            vkGetPhysicalDeviceProperties2(vk().physical, &ask);
            d.points_and_lines = limits.conservativePointAndLineRasterization != VK_FALSE;
            d.max_extra = limits.maxExtraPrimitiveOverestimationSize;
        }
        return d;
    }();
    return device;
}

// The SDK stores 16 pairs as XY nibbles, each relative to the pixel corner
// in sixteenths (0x45d600..0x45d87c). A disabled grid repeats the first
// pixel's locations, even when the rest of the table differs (0x47dc74).
void set_sample_locations(VkCommandBuffer cb, VkSampleCountFlagBits samples, bool grid, const u32* packed) {
    const auto& caps = vk().sample_locations;
    if (!(caps.sampleLocationSampleCounts & samples) || samples > 16 || caps.sampleLocationSubPixelBits < 4)
        vk_stop("draw", "device lacks the requested programmable sample positions");
    const auto max = vk().sample_grids[std::countr_zero(static_cast<u32>(samples))];
    // sdk 0x45d550 returns 4x4, 2x4, 2x2, 1x2 or 1x1.
    const VkExtent2D full{grid ? (samples == 1 ? 4u : samples <= 4 ? 2u : 1u) : 1u, grid ? (samples <= 2 ? 4u : samples <= 8 ? 2u : 1u) : 1u};
    const VkExtent2D size{std::min(full.width, max.width), std::min(full.height, max.height)};
    if (!size.width || !size.height) vk_stop("draw", "device lacks the requested sample grid");
    const auto* xy = reinterpret_cast<const u8*>(packed);
    VkSampleLocationEXT locations[16];
    for (u32 y = 0; y < full.height; ++y) {
        for (u32 x = 0; x < full.width; ++x) {
            for (u32 i = 0; i < samples; ++i) {
                const u8 pos = xy[(y * full.width + x) * samples + i];
                // A smaller grid works only if it repeats the same positions.
                if (pos != xy[((y % size.height) * full.width + (x % size.width)) * samples + i])
                    vk_stop("draw", "the sample pattern varies over a larger grid than the device supports");
                const float sx = (pos & 15) / 16.0f, sy = (pos >> 4) / 16.0f;
                if (std::min(sx, sy) < caps.sampleLocationCoordinateRange[0] || std::max(sx, sy) > caps.sampleLocationCoordinateRange[1])
                    vk_stop("draw", "sample position exceeds the device coordinate range");
                locations[((y % size.height) * size.width + (x % size.width)) * samples + i] = {sx, sy};
            }
        }
    }
    const VkSampleLocationsInfoEXT info{VK_STRUCTURE_TYPE_SAMPLE_LOCATIONS_INFO_EXT, nullptr, samples, size, size.width * size.height * samples, locations};
    vkCmdSetSampleLocationsEXT(cb, &info);
}

void emit_coverage(VkCommandBuffer cb, DynamicShadow& shadow, CallTally& tally, const DrawState& d, VkSampleCountFlagBits samples, VkSampleCountFlagBits color_samples) {
    // sdk 0x45d380..0x45d5f0, 0x47db90..0x47de08
    const u32 state = d.multisample_set ? d.multisample[0] : 0;
    // sdk 0x47dbb0..0x47dbf0. With multisampling disabled a pixel is
    // covered at its center or not at all, even in multisample storage.
    // A larger raster sample count independently enables multisampling.
    const u32 stored = bits(state, 8, 5);
    const bool enabled = (stored > 1 && (state & 1)) || bits(state, 15, 5) > stored;
    const bool center = d.multisample_set && samples > 1 && !enabled;
    const VkBool32 custom = center || bits(state, 3, 1);
    if (vk().sample_locations.sampleLocationSampleCounts) {
        set_if_changed(tally, shadow.sample_locations_enable, custom, [&] { vkCmdSetSampleLocationsEnableEXT(cb, custom); });
        if (custom) {
            std::array<u32, 6> pattern{static_cast<u32>(samples), bits(state, 4, 1), d.multisample[1], d.multisample[2], d.multisample[3], d.multisample[4]};
            if (center) {
                pattern[1] = 0;
                std::fill(pattern.begin() + 2, pattern.end(), 0x88888888u);
            }
            set_if_changed(tally, shadow.sample_locations, pattern, [&] { set_sample_locations(cb, samples, pattern[1] != 0, pattern.data() + 2); });
        }
    } else if (custom) vk_stop("draw", "device lacks programmable sample positions");

    const VkBool32 to_color = bits(state, 20, 1);
    if (vk().coverage_to_color) {
        set_if_changed(tally, shadow.coverage_to_color, to_color, [&] { vkCmdSetCoverageToColorEnableNV(cb, to_color); });
        const u32 output = bits(state, 21, 3);
        if (to_color) set_if_changed(tally, shadow.coverage_output, output, [&] { vkCmdSetCoverageToColorLocationNV(cb, output); });
    } else if (to_color) vk_stop("draw", "device lacks coverage-to-color output");

    if (!vk().mixed_samples) {
        if (samples != color_samples) vk_stop("draw", "device lacks mixed framebuffer sample counts");
        return;
    }
    const auto mode = samples > color_samples ? static_cast<VkCoverageModulationModeNV>(bits(state, 13, 2)) : VK_COVERAGE_MODULATION_MODE_NONE_NV;
    set_if_changed(tally, shadow.coverage_mode, mode, [&] { vkCmdSetCoverageModulationModeNV(cb, mode); });
    const VkBool32 table = mode != VK_COVERAGE_MODULATION_MODE_NONE_NV && d.coverage_table_set;
    set_if_changed(tally, shadow.coverage_table_enable, table, [&] { vkCmdSetCoverageModulationTableEnableNV(cb, table); });
    if (table) {
        const u32 count = samples / color_samples;
        float values[16];
        for (u32 i = 0; i < count; ++i) values[i] = d.coverage_table[i] / 16.0f;
        set_array_if_changed(tally, shadow.coverage_table, values, count, [&] { vkCmdSetCoverageModulationTableNV(cb, count, values); });
    }
}

// Rasterization, depth and stencil, blending, viewports and scissors, and the primitive restart: everything but the vertex input and the vertex buffers.
void emit_render_state(VkCommandBuffer cb, DynamicShadow& shadow, CallTally& tally, DrawState& d, const DrawInfo& draw, u32 colors, VkSampleCountFlagBits samples, VkSampleCountFlagBits color_samples, RenderScale pass) {
    DynamicShadow::NoteLog& log = shadow.render_notes;
    // ---- rasterization
    const u32 polygon = d.polygon;
    VkCullModeFlags cull;
    if (!nvn::cull_mode(bits(polygon, 0, 2), cull)) vk_stop("draw", std::format("an NVN cull face of {}", bits(polygon, 0, 2)));
    VkPolygonMode fill;
    if (!nvn::polygon_mode(bits(polygon, 3, 2), fill)) vk_stop("draw", std::format("an NVN polygon mode of {}", bits(polygon, 3, 2)));
    if (fill != VK_POLYGON_MODE_FILL && !vk().non_solid_fill) vk_stop("draw", "device lacks point and line polygon modes");
    if ((draw.mode == 0 || fill == VK_POLYGON_MODE_POINT) && d.point_size != 1 && !vk().large_points)
        vk_stop("draw", "device only supports one-pixel points");
    log_note(log, StateField::PolygonCullFace, bits(polygon, 0, 2));
    log_note(log, StateField::PolygonFrontFace, bits(polygon, 2, 1));
    log_note(log, StateField::PolygonMode, bits(polygon, 3, 2));
    VkPrimitiveTopology topology;
    if (!nvn::topology(draw.mode, topology)) vk_stop("draw", std::format("unknown NVN primitive {}", draw.mode));
    log_note(log, StateField::DrawPrimitive, draw.mode);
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
    // DeviceSetDepthMode (sdk 0x44f5f0) selects both clipping and the viewport's depth transform.
    const u32 depth_mode = device_word(4);
    if (depth_mode > 1) vk_stop("draw", std::format("unknown NVN depth mode {}", depth_mode));
    set_if_changed(tally, shadow.depth_mode, depth_mode, [&] { vkCmdSetDepthClipNegativeOneToOneEXT(cb, depth_mode == 0); });
    set_if_changed(tally, shadow.constants, 1u, [&] {
        vkCmdSetAlphaToOneEnableEXT(cb, VK_FALSE);
        vkCmdSetProvokingVertexModeEXT(cb, VK_PROVOKING_VERTEX_MODE_LAST_VERTEX_EXT);
    });
    {
        const u32 enables = bits(polygon, 15, 4);
        const u32 want = fill == VK_POLYGON_MODE_POINT ? 1u : (fill == VK_POLYGON_MODE_LINE ? 2u : 4u);
        log_note(log, StateField::PolygonOffsetEnables, enables);
        const VkBool32 bias_enable = (enables & want) ? VK_TRUE : VK_FALSE;
        set_if_changed(tally, shadow.depth_bias_enable, bias_enable, [&] { vkCmdSetDepthBiasEnable(cb, bias_enable); });
        // (internal resolution: the slope factor multiplies the depth slope per pixel, which is 1 / N of the game's in a pass N times as large: times N keeps the offset the same)
        const std::array<float, 3> bias = {d.polygon_offset_units, d.polygon_offset_clamp, d.polygon_offset_factor * pass.factor()};
        set_if_changed(tally, shadow.depth_bias, bias, [&] { vkCmdSetDepthBias(cb, bias[0], bias[1], bias[2]); });
    }
    // (The line width is not scaled by the internal resolution: the game draws no lines (every draw is a triangle list or strip), and a width other than 1 needs the wideLines feature.)
    set_if_changed(tally, shadow.line_width, d.line_width, [&] { vkCmdSetLineWidth(cb, d.line_width); });
    if (const ConservativeRasterDevice& device = conservative_raster_device(); device.enabled) {
        const bool triangles = draw.mode >= 4 && draw.mode != 10 && draw.mode != 11;
        if (d.conservative_raster && !triangles && !device.points_and_lines) vk_stop("draw", "conservative rasterization of points or lines is unavailable");
        const VkConservativeRasterizationModeEXT mode = d.conservative_raster && (triangles || device.points_and_lines) ? VK_CONSERVATIVE_RASTERIZATION_MODE_OVERESTIMATE_EXT : VK_CONSERVATIVE_RASTERIZATION_MODE_DISABLED_EXT;
        set_if_changed(tally, shadow.conservative_mode, mode, [&] { vkCmdSetConservativeRasterizationModeEXT(cb, mode); });
        // the dilation in whole quarters of a pixel, rounded up, 0.75 at the most (the driver's own encoding, sdk 0x470b70)
        const float extra = std::clamp(std::ceil(d.conservative_dilate * 4.0f), 0.0f, 3.0f) / 4.0f;
        if (d.conservative_raster && extra > device.max_extra) vk_stop("draw", "the requested conservative raster dilation exceeds the device limit");
        set_if_changed(tally, shadow.conservative_extra, d.conservative_raster ? extra : 0.0f, [&] { vkCmdSetExtraPrimitiveOverestimationSizeEXT(cb, d.conservative_raster ? extra : 0.0f); });
    }
    set_if_changed(tally, shadow.samples, samples, [&] { vkCmdSetRasterizationSamplesEXT(cb, samples); });
    emit_coverage(cb, shadow, tally, d, samples, color_samples);
    const VkSampleMask mask = d.sample_mask;
    set_if_changed(tally, shadow.sample_mask, std::array<u32, 2>{static_cast<u32>(samples), mask}, [&] { vkCmdSetSampleMaskEXT(cb, samples, &mask); });
    const VkBool32 alpha_to_coverage = d.multisample_set && bits(d.multisample[0], 1, 1) ? VK_TRUE : VK_FALSE;
    set_if_changed(tally, shadow.alpha_to_coverage, alpha_to_coverage, [&] { vkCmdSetAlphaToCoverageEnableEXT(cb, alpha_to_coverage); });
    // ---- depth and stencil
    VkCompareOp depth_func;
    if (!nvn::compare_op(bits(d.depth_stencil[0], 4, 4), depth_func)) vk_stop("draw", std::format("an NVN depth func of {}", bits(d.depth_stencil[0], 4, 4)));
    log_note(log, StateField::DepthTestEnable, bits(d.depth_stencil[0], 0, 1));
    log_note(log, StateField::DepthWriteEnable, bits(d.depth_stencil[0], 1, 1));
    log_note(log, StateField::DepthFunc, bits(d.depth_stencil[0], 4, 4));
    log_note(log, StateField::StencilTestEnable, bits(d.depth_stencil[0], 2, 1));
    const VkBool32 depth_test = bits(d.depth_stencil[0], 0, 1) ? VK_TRUE : VK_FALSE, depth_write = bits(d.depth_stencil[0], 1, 1) ? VK_TRUE : VK_FALSE;
    set_if_changed(tally, shadow.depth_test, depth_test, [&] { vkCmdSetDepthTestEnable(cb, depth_test); });
    set_if_changed(tally, shadow.depth_write, depth_write, [&] { vkCmdSetDepthWriteEnable(cb, depth_write); });
    set_if_changed(tally, shadow.depth_compare, depth_func, [&] { vkCmdSetDepthCompareOp(cb, depth_func); });
    const VkBool32 bounds_test = d.depth_bounds_enable ? VK_TRUE : VK_FALSE;
    if (!vk().unrestricted_depth && (d.depth_bounds[0] < 0 || d.depth_bounds[0] > 1 || d.depth_bounds[1] < 0 || d.depth_bounds[1] > 1))
        vk_stop("draw", "device lacks unrestricted depth bounds");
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
        std::array<VkColorBlendAdvancedEXT, 8> advanced{};
        u32 advanced_mask = 0;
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
                log_note(log, StateField::BlendSrcRgb, src_rgb);
                log_note(log, StateField::BlendDstRgb, dst_rgb);
                log_note(log, StateField::BlendSrcAlpha, src_a);
                log_note(log, StateField::BlendDstAlpha, dst_a);
                log_note(log, StateField::BlendEquationRgb, mode_rgb);
                log_note(log, StateField::BlendEquationAlpha, mode_a);
            }
            VkColorBlendEquationEXT& e = equation[i];
            if (enable[i] && d.blend_set[i] && bits(d.blend[i][0], 8, 6)) {
                const auto& caps = vk().advanced_blend;
                auto& a = advanced[i];
                if (!nvn::advanced_blend(d.blend[i][0], a)) vk_stop("draw", "invalid advanced blend mode or overlap");
                const auto op = a.advancedBlendOp;
                const bool common = (op >= VK_BLEND_OP_MULTIPLY_EXT && op <= VK_BLEND_OP_EXCLUSION_EXT) ||
                                    (op >= VK_BLEND_OP_HSL_HUE_EXT && op <= VK_BLEND_OP_HSL_LUMINOSITY_EXT);
                if (colors > caps.advancedBlendMaxColorAttachments || (!common && !caps.advancedBlendAllOperations) ||
                    (!a.srcPremultiplied && !caps.advancedBlendNonPremultipliedSrcColor) ||
                    (a.blendOverlap != VK_BLEND_OVERLAP_UNCORRELATED_EXT && !caps.advancedBlendCorrelatedOverlap))
                    vk_stop("draw", std::format("device cannot coherently blend target {} with NVN mode {} and overlap {}", i, bits(d.blend[i][0], 8, 6), bits(d.blend[i][0], 16, 2)));
                advanced_mask |= 1u << i;
            } else if (!nvn::blend_factor(src_rgb, e.srcColorBlendFactor) || !nvn::blend_factor(dst_rgb, e.dstColorBlendFactor) || !nvn::blend_factor(src_a, e.srcAlphaBlendFactor) ||
                !nvn::blend_factor(dst_a, e.dstAlphaBlendFactor) || !nvn::blend_op(mode_rgb, e.colorBlendOp) || !nvn::blend_op(mode_a, e.alphaBlendOp)) {
                if (enable[i])
                    vk_stop("draw", std::format("an NVN blend function or equation out of nvn_enums.h's tables (src 0x{:x}/0x{:x}, dst 0x{:x}/0x{:x}, equation {}/{}; 0x10 to 0x13 blend with a second "
                                                "colour output, which no translated stage has)", src_rgb, src_a, dst_rgb, dst_a, mode_rgb, mode_a));
                e = {VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ZERO, VK_BLEND_OP_ADD, VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ZERO, VK_BLEND_OP_ADD};  // blending is off: nothing reads it
            }
            const u32 nibble = bits(d.channel_mask, 4 * i, 4);
            write[i] = ((nibble & 1) ? VK_COLOR_COMPONENT_R_BIT : 0) | ((nibble & 2) ? VK_COLOR_COMPONENT_G_BIT : 0) | ((nibble & 4) ? VK_COLOR_COMPONENT_B_BIT : 0) | ((nibble & 8) ? VK_COLOR_COMPONENT_A_BIT : 0);
        }
        const u32 n = std::min(colors, 8u);
        set_array_if_changed(tally, shadow.blend_enable, enable.data(), n, [&] { vkCmdSetColorBlendEnableEXT(cb, 0, n, enable.data()); });
        if (!advanced_mask) {
            if (shadow.advanced_blend.known) shadow.blend_equation.known = false;
            shadow.advanced_blend.known = false;
            set_array_if_changed(tally, shadow.blend_equation, equation.data(), n, [&] { vkCmdSetColorBlendEquationEXT(cb, 0, n, equation.data()); });
        } else {
            // Both commands set the equation. Zero in the advanced array
            // denotes an ordinary equation on this attachment.
            const bool changed = shadow.advanced_blend.changed(advanced.data(), n);
            const bool ordinary_changed = shadow.blend_equation.changed(equation.data(), n);
            if (!vk().advanced_blend.advancedBlendIndependentBlend) {
                const auto first = advanced[std::countr_zero(advanced_mask)];
                for (u32 i = 0; i < n; ++i) {
                    if (enable[i] && (!(advanced_mask & (1u << i)) || std::memcmp(&first, &advanced[i], sizeof first)))
                        vk_stop("draw", "device requires matching advanced blend state across attachments");
                    advanced[i] = first;
                }
                if (changed) {
                    vkCmdSetColorBlendAdvancedEXT(cb, 0, n, advanced.data());
                    ++tally.made;
                } else ++tally.skipped;
            } else if (changed || ordinary_changed) {
                for (u32 i = 0; i < n; ++i) {
                    if (advanced_mask & (1u << i)) vkCmdSetColorBlendAdvancedEXT(cb, i, 1, &advanced[i]);
                    else vkCmdSetColorBlendEquationEXT(cb, i, 1, &equation[i]);
                }
                tally.made += n;
            } else {
                tally.skipped += n;
            }
        }
        set_array_if_changed(tally, shadow.color_write_mask, write.data(), n, [&] { vkCmdSetColorWriteMaskEXT(cb, 0, n, write.data()); });
    }
    const u32 logic = bits(d.color_state, 16, 8);
    VkLogicOp logic_op;
    if (!nvn::logic_op(logic, logic_op)) vk_stop("draw", std::format("an NVN logic op of {}", logic));
    log_note(log, StateField::LogicOp, logic);
    const VkBool32 logic_enable = logic != 3 ? VK_TRUE : VK_FALSE;
    set_if_changed(tally, shadow.logic_op_enable, logic_enable, [&] { vkCmdSetLogicOpEnableEXT(cb, logic_enable); });
    set_if_changed(tally, shadow.logic_op, logic_op, [&] { vkCmdSetLogicOpEXT(cb, logic_op); });
    set_if_changed(tally, shadow.blend_constants, std::array<float, 4>{d.blend_color[0], d.blend_color[1], d.blend_color[2], d.blend_color[3]}, [&] { vkCmdSetBlendConstants(cb, d.blend_color); });
    // ---- viewports and scissors. The window origin is the device's: NVN's default (the game leaves it) is the lower left, where window y runs up from row 0 of the render target's
    // memory, which is Vulkan's own mapping of NDC y = -1 to row 0, so the viewport and the scissors need no change. What does change is the winding (GL's counter-clockwise, in
    // coordinates that run up, is Vulkan's clockwise, which computes its area with the other sign) and the display: a window with a lower-left origin is shown flipped
    // vertically (vk_present's screenshot does it). Evidence: the first logo frame came out upside down in memory with the viewport flipped, upright after the flip at present.
    log_note(log, StateField::DeviceWindowOriginMode, device_word(0));
    log_note(log, StateField::DeviceDepthMode, depth_mode);
    const u32 count = std::max(d.viewport_count, 1u);
    std::array<VkViewport, 16> viewports;  // the first `count` are set below; the rest are never read
    std::array<VkRect2D, 16> scissors;
    // Internal resolution: the game's viewports and scissors are in its own texels, and the pass's attachments are `pass` times larger, so both are multiplied by it (a pass at 1x: by 1).
    const float pass_f = pass.factor();
    for (u32 i = 0; i < count && i < 16; ++i) {
        const float near_depth = d.depth_range[i][0], far_depth = d.depth_range[i][1];
        if (!vk().unrestricted_depth && (near_depth < 0 || near_depth > 1 || far_depth < 0 || far_depth > 1))
            vk_stop("draw", "device lacks unrestricted viewport depth ranges");
        auto& vp = viewports[i];
        vp = {d.viewport[i][0] * pass_f, d.viewport[i][1] * pass_f, d.viewport[i][2] * pass_f, d.viewport[i][3] * pass_f, near_depth, far_depth};
        if ((d.viewport_fit == AspectFit::Cover || d.viewport_fit == AspectFit::Capture) && vp.height > 0 && vp.width * 9 > vp.height * 16) {
            // Fit the projected sheet and its backing after the fold. The captured picture is already wide.
            // Keep the original scissor and leave square shadow passes alone.
            const float scale = vp.width * 9.0f / (vp.height * 16.0f);
            vp.x -= vp.width * (scale - 1.0f) * 0.5f;
            vp.width *= scale;
            if (d.viewport_fit == AspectFit::Cover) {
                // Zoom the title scenery uniformly about the crest of the hill, one third up from the bottom.
                vp.y -= vp.height * (scale - 1.0f) / 3.0f;
                vp.height *= scale;
            }
        }
        const s32 x = std::max(d.scissor[i][0], 0), y = std::max(d.scissor[i][1], 0);
        const u32 w = static_cast<u32>(std::max(d.scissor[i][2] - (x - d.scissor[i][0]), 0)), h = static_cast<u32>(std::max(d.scissor[i][3] - (y - d.scissor[i][1]), 0));
        if (!pass.scaled()) {
            scissors[i] = {{x, y}, {w, h}};
        } else {
            // The game's "no scissor" is 0, 0, 2147483647, 2147483647: times the scale it overflows, and Vulkan wants offset + extent to fit a signed 32-bit integer. So the extent is computed in 64 bits and
            // kept at what fits (a scissor that wide is wider than any image).
            const s64 ox = std::min<s64>(pass.edge(x), INT32_MAX), oy = std::min<s64>(pass.edge(y), INT32_MAX);
            const s64 right = std::min<s64>(pass.edge(s64{x} + w), INT32_MAX), bottom = std::min<s64>(pass.edge(s64{y} + h), INT32_MAX);
            scissors[i] = {{static_cast<s32>(ox), static_cast<s32>(oy)}, {static_cast<u32>(right - ox), static_cast<u32>(bottom - oy)}};
        }
    }
    set_array_if_changed(tally, shadow.viewports, viewports.data(), std::min(count, 16u), [&] { vkCmdSetViewportWithCount(cb, count, viewports.data()); });
    if (vk().viewport_swizzle) {
        set_array_if_changed(tally, shadow.viewport_swizzles, d.viewport_swizzle, count, [&] {
            VkViewportSwizzleNV swizzles[16];
            for (u32 i = 0; i < count; ++i) {
                if (d.viewport_swizzle[i] != 0x6420) shadow.swizzled_viewports = std::max(shadow.swizzled_viewports, i + 1);
                const auto axis = [&](u32 k) { return static_cast<VkViewportCoordinateSwizzleNV>(bits(d.viewport_swizzle[i], 4 * k, 3)); };
                swizzles[i] = {axis(0), axis(1), axis(2), axis(3)};
            }
            vkCmdSetViewportSwizzleNV(cb, 0, count, swizzles);
        });
    }
    set_array_if_changed(tally, shadow.scissors, scissors.data(), std::min(count, 16u), [&] { vkCmdSetScissorWithCount(cb, count, scissors.data()); });
    const bool restart = d.primitive_restart && draw.indexed && !nvn::expand_primitive(draw.mode);
    if (restart) {
        const bool list = topology == VK_PRIMITIVE_TOPOLOGY_POINT_LIST || topology == VK_PRIMITIVE_TOPOLOGY_LINE_LIST || topology == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST ||
                          topology == VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY || topology == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST_WITH_ADJACENCY;
        if ((list && !vk().list_restart) || (topology == VK_PRIMITIVE_TOPOLOGY_PATCH_LIST && !vk().patch_restart))
            vk_stop("draw", std::format("device lacks primitive restart for NVN primitive {}", draw.mode));
    }
    set_if_changed(tally, shadow.primitive_restart, restart ? VK_TRUE : VK_FALSE, [&] { vkCmdSetPrimitiveRestartEnable(cb, restart); });
}

// The vertex input call of the entry (one call, made when the command buffer does not hold its arguments already), and the streams the entry reads.
void emit_vertex_input(VkCommandBuffer cb, DynamicShadow& shadow, CallTally& tally, const VertexInputEntry& e) {
    const bool bindings_changed = shadow.vertex_bindings.changed(e.binding_keys, e.binding_count);  // both are taken: neither comparison may skip the other's update
    const bool attributes_changed = shadow.vertex_attributes.changed(e.attribute_keys, e.attribute_count);
    if (bindings_changed || attributes_changed) {
        std::array<VkVertexInputBindingDescription2EXT, 32> bindings;
        std::array<VkVertexInputAttributeDescription2EXT, 64> attributes;
        for (u32 i = 0; i < e.binding_count; ++i) {
            bindings[i] = {VK_STRUCTURE_TYPE_VERTEX_INPUT_BINDING_DESCRIPTION_2_EXT};
            bindings[i].binding = e.binding_keys[i].binding;
            bindings[i].stride = e.binding_keys[i].stride;
            bindings[i].inputRate = static_cast<VkVertexInputRate>(e.binding_keys[i].rate);
            bindings[i].divisor = e.binding_keys[i].divisor;
        }
        for (u32 i = 0; i < e.attribute_count; ++i) {
            attributes[i] = {VK_STRUCTURE_TYPE_VERTEX_INPUT_ATTRIBUTE_DESCRIPTION_2_EXT};
            attributes[i].location = e.attribute_keys[i].location;
            attributes[i].binding = e.attribute_keys[i].binding;
            attributes[i].format = static_cast<VkFormat>(e.attribute_keys[i].format);
            attributes[i].offset = e.attribute_keys[i].offset;
        }
        vkCmdSetVertexInputEXT(cb, e.binding_count, bindings.data(), e.attribute_count, attributes.data());
        ++tally.made;
    } else {
        ++tally.skipped;
    }
    shadow.vb_count = e.binding_count;
    shadow.vb_fallback = e.fallback;
    for (u32 b = 0; b < e.binding_count; ++b) shadow.vb_list[b] = e.binding_keys[b].binding;
}

void emit_state(Context& c, VkQueueData& q, VkCommandBuffer cb, DynamicShadow& shadow, CallTally& tally, DrawState& d, const DrawInfo& draw, const VertexInputEntry& vin, const ParticleRewind& emitter) {
    (void)c;
    RecordState& r = *q.record;
    // The fast paths: the inputs of each part are what the last full pass of the part saw (the render block, vk_state.h, with the primitive, the targets and the device's two mode words; the
    // vertex input entry), so every call it would make is a call the command buffer holds already. (run --check-recording makes the full pass anyway, and stops if it would have made a call.)
    const u8* const block = reinterpret_cast<const u8*>(&d.blend);
    const size_t block_bytes = static_cast<size_t>(reinterpret_cast<const u8*>(&d.patch_size) + sizeof d.patch_size - block);
    if (block_bytes > shadow.render_block.size()) vk_stop("draw", "the render block of the draw state is larger than the copy the shadow keeps");
    const u32 index_type = draw.indexed ? draw.index_type : 0;
    const bool render_same = shadow.render_valid && shadow.sig_mode == draw.mode && shadow.sig_indexed == draw.indexed && shadow.sig_index_type == index_type && shadow.sig_targets == r.target_epoch &&
                             shadow.sig_device0 == device_word(0) && shadow.sig_device4 == device_word(4) && std::memcmp(block, shadow.render_block.data(), block_bytes) == 0;
    if (render_same && !vk_recording_check()) {
        replay_notes(shadow.render_notes);
        tally.skipped += shadow.render_calls;
    } else {
        const u32 calls_at_start = tally.made + tally.skipped, made_at_start = tally.made;
        shadow.render_valid = false;
        shadow.render_notes.count = 0;
        shadow.render_notes.overflow = false;
        const u32 ms = d.multisample_set ? d.multisample[0] : 0;
        const u32 raster = bits(ms, 15, 5);
        const VkSampleCountFlagBits depth = r.depth.texture ? vk_texture_image(*r.depth.texture).samples : VkSampleCountFlagBits{};
        VkSampleCountFlagBits color{};
        for (u32 i = 0; i < r.colors.size(); ++i) {
            if (!r.colors[i].texture) continue;
            const auto& img = vk_texture_image(*r.colors[i].texture);
            if (color && color != img.samples) vk_stop("draw", "color attachments have inconsistent sample counts");
            color = img.samples;
        }
        if (bits(ms, 20, 1)) {
            const u32 i = bits(ms, 21, 3);
            if (i >= r.colors.size() || !r.colors[i].texture) vk_stop("draw", "coverage-to-color has no output attachment");
            const auto format = vk_texture_image(*r.colors[i].texture).format;
            if (format != VK_FORMAT_R8_UINT && format != VK_FORMAT_R16_UINT && format != VK_FORMAT_R32_UINT &&
                format != VK_FORMAT_R8_SINT && format != VK_FORMAT_R16_SINT && format != VK_FORMAT_R32_SINT)
                vk_stop("draw", "coverage-to-color requires a single integer channel");
        }
        const auto samples = static_cast<VkSampleCountFlagBits>(std::max({1u, static_cast<u32>(color), static_cast<u32>(depth), raster}));
        if (!std::has_single_bit(static_cast<u32>(samples)) || samples > 16 || (depth && depth != samples && ((d.depth_stencil[0] & 5) || d.depth_bounds_enable)))
            vk_stop("draw", "invalid raster sample count for the active depth and stencil tests");
        emit_render_state(cb, shadow, tally, d, draw, static_cast<u32>(r.colors.size()), samples, color ? color : samples, r.pass_scale);
        if (render_same) ++g_checks.render_state;
        if (render_same && tally.made != made_at_start) vk_stop("recording check", "emit_state would have made dynamic state calls for a draw its render state fast path takes as unchanged");
        shadow.render_calls = tally.made + tally.skipped - calls_at_start;
        if (!shadow.render_notes.overflow) {
            std::memcpy(shadow.render_block.data(), block, block_bytes);
            shadow.sig_mode = draw.mode;
            shadow.sig_indexed = draw.indexed;
            shadow.sig_index_type = index_type;
            shadow.sig_targets = r.target_epoch;
            shadow.sig_device0 = device_word(0);
            shadow.sig_device4 = device_word(4);
            shadow.render_valid = true;
        }
    }
    // the vertex input: the entry of the program and the attribute and stream state (vertex_input), and its call, which the command buffer holds when the last draw had the same entry
    const bool input_same = shadow.input_valid && shadow.sig_input == vin.serial;
    replay_notes(vin.notes);
    if (input_same && !vk_recording_check()) {
        ++tally.skipped;
    } else {
        const u32 made_at_start = tally.made;
        emit_vertex_input(cb, shadow, tally, vin);
        if (input_same) ++g_checks.vertex_input;
        if (input_same && tally.made != made_at_start) vk_stop("recording check", "emit_state would have made a vertex input call for a draw its fast path takes as unchanged");
        shadow.sig_input = vin.serial;
        shadow.input_valid = !vin.notes.overflow;
    }
    emit_vertex_buffers(q, cb, shadow, tally, d, draw, vin, emitter);
}
}  // namespace

void vk_draw_init() {
    static constexpr u32 code[] =
#include "expand_primitives.comp.spv.inc"
        ;
    vk_make_compute_pipeline(code, sizeof(PrimitivePush), primitive_layout, primitive_pipeline);
}

bool vk_draw_check_primitives() {
    // Read back the actual GPU draw records, including the index order
    // that determines which vertex supplies the flat attributes.
    const u8 indices[] = {9, 8, 7, 6, 255, 5, 4, 3, 2, 1};
    auto buf = vk_create_buffer(5 * 128, VkBufferKind::Shared);
    std::memcpy(buf.mapped, indices, sizeof indices);
    vmaFlushAllocation(vk().vma, buf.allocation, 0, VK_WHOLE_SIZE);
    constexpr u32 modes[] = {2, 7, 8, 9};
    vk_immediate([&](VkCommandBuffer cb) {
        for (u32 i = 0; i < 4; ++i) {
            PrimitivePush push{buf.address, buf.address + 128 * (i + 1), modes[i], 10, 0, 1, 1, 255, 2, ~0u, 7};
            if (i == 2) {
                push.bytes = push.restart = 0;
                push.first = 3;
                push.count = 7;
            }
            record_expansion(cb, push);
        }
        vk_barrier_readback(cb);
    });
    vmaInvalidateAllocation(vk().vma, buf.allocation, 0, VK_WHOLE_SIZE);
    const auto matches = [&](u32 i, std::initializer_list<u32> expected) {
        const u32* record = static_cast<const u32*>(buf.mapped) + 32 * (i + 1);
        return record[0] == expected.size() && record[1] == 2 && record[2] == 0 && record[3] == ~0u &&
               record[4] == 7 && std::equal(expected.begin(), expected.end(), record + 5);
    };
    const bool ok = matches(0, {9,8, 8,7, 7,6, 6,9, 5,4, 4,3, 3,2, 2,1, 1,5}) &&
                    matches(1, {9,8,6, 8,7,6, 5,4,2, 4,3,2}) &&
                    matches(2, {5,3,6, 3,4,6, 7,5,8, 5,6,8}) &&
                    matches(3, {8,7,9, 7,6,9, 4,3,5, 3,2,5, 2,1,5});
    vk_destroy_buffer(buf);
    return ok;
}

void vk_draw_end_rendering(VkQueueData& q) {
    vkCmdEndRendering(q.cb);
    if (!q.draw_data) return;
    DynamicShadow& shadow = static_cast<QueueDraw*>(q.draw_data)->shadow;
    if (!shadow.swizzled_viewports) return;
    // Axis selection belongs to guest draws. On the reference GPU leaving
    // X = W active also collapses the following resolve and filtered blits.
    // Return all touched viewports to identity before any transfer. Keep
    // the NVN state intact so the next draw reapplies its own selections.
    constexpr VkViewportSwizzleNV identity{VK_VIEWPORT_COORDINATE_SWIZZLE_POSITIVE_X_NV, VK_VIEWPORT_COORDINATE_SWIZZLE_POSITIVE_Y_NV,
                                          VK_VIEWPORT_COORDINATE_SWIZZLE_POSITIVE_Z_NV, VK_VIEWPORT_COORDINATE_SWIZZLE_POSITIVE_W_NV};
    VkViewportSwizzleNV axes[16];
    std::fill_n(axes, shadow.swizzled_viewports, identity);
    vkCmdSetViewportSwizzleNV(q.cb, 0, shadow.swizzled_viewports, axes);
    shadow.swizzled_viewports = 0;
    shadow.viewport_swizzles.known = false;
    shadow.render_valid = false;
}

// Vulkan self-check. Use the same dynamic state and its cache across draws.
// The game scenes in the audit did not combine these settings.
void vk_draw_check_raster(VkQueueData& q) {
    vk_draw_state_invalidate(q);
    const float green[] = {0, 1, 0, 1};
    vk_bind_solid_shaders(q.cb, VK_FORMAT_R8G8B8A8_UNORM, green);
    vkCmdSetVertexInputEXT(q.cb, 0, nullptr, 0, nullptr);
    constexpr auto samples = VK_SAMPLE_COUNT_4_BIT;
    DrawState d;
    d.depth_stencil[0] = 0x20;
    d.color_state |= 1u << 8;
    d.scissor[0][2] = d.scissor[0][3] = 8;
    d.viewport[0][2] = d.viewport[0][3] = 8;
    const bool custom = (vk().sample_locations.sampleLocationSampleCounts & samples) != 0;
    if (custom) {
        d.multisample_set = true;
        d.multisample[0] = (4u << 8) | 9;  // programmable locations, single-pixel grid
        d.multisample[1] = 0xecac6c2c;  // all four samples at x = 3/4
    }
    DynamicShadow& shadow = dynamic_shadow(q, q.open_value);
    CallTally tally;
    DrawInfo triangle;
    triangle.mode = 4;
    const auto draw = [&] {
        emit_render_state(q.cb, shadow, tally, d, triangle, 1, samples, samples, RenderScale{});
        vkCmdDraw(q.cb, 3, 1, 0, 0);
    };
    if (vk().advanced_blend.advancedBlendMaxColorAttachments) {
        d.blend_set[0] = true;
        d.blend[0][0] = (21u << 8) | (3u << 18);  // premultiplied MULTIPLY, normalized destination
        draw();
    }
    d.blend_set[0] = false;  // ordinary ONE, ZERO, ADD replaces the right half
    d.viewport[0][0] = custom ? 4.5f : 4.0f;
    draw();
    if (custom) {
        d.multisample[0] &= ~1u;
        d.viewport[0][0] = 3.625f;  // excludes pixel 3 at its center, includes it at 3/4
        draw();
    }
    if (vk().viewport_swizzle) {
        d.viewport[0][0] = 0;
        d.viewport_swizzle[0] = 0x6426;  // X = W collapses the triangle to a line
        draw();
    }
}

void vk_draw_attachment_state(VkQueueData& q, VkRect2D rect, VkSampleCountFlagBits samples, VkImageAspectFlags aspects, u32 mask, u32 reference) {
    DrawState state;
    state.scissor[0][0] = rect.offset.x;
    state.scissor[0][1] = rect.offset.y;
    state.scissor[0][2] = static_cast<s32>(rect.extent.width);
    state.scissor[0][3] = static_cast<s32>(rect.extent.height);
    for (u32 i = 0; i < 4; ++i) state.viewport[0][i] = static_cast<float>(state.scissor[0][i]);
    const bool color = (aspects & VK_IMAGE_ASPECT_COLOR_BIT) != 0;
    state.channel_mask = color ? mask : 0;
    state.depth_stencil[0] = aspects & VK_IMAGE_ASPECT_DEPTH_BIT ? 0x83 : 0x20;  // ALWAYS with writes, or depth off
    if (aspects & VK_IMAGE_ASPECT_STENCIL_BIT) {
        state.depth_stencil[0] |= 4;
        state.depth_stencil[1] = 0x13181318;  // ALWAYS, KEEP, REPLACE, KEEP for both faces
        for (u32 face = 0; face < 2; ++face) {
            state.stencil_ref[face] = reference;
            state.stencil_write_mask[face] = mask;
        }
    }
    vk_draw_state_invalidate(q);
    DynamicShadow temporary{};
    CallTally tally;
    DrawInfo triangle;
    triangle.mode = 4;
    emit_render_state(q.cb, temporary, tally, state, triangle, color ? 1 : 0, samples, samples, RenderScale{});
    vkCmdSetVertexInputEXT(q.cb, 0, nullptr, 0, nullptr);
}

// ---- the state commands --------------------------------------------------------------------------------------------------------------

namespace {

enum class S : u8 {
    None, BindProgram, BindUniformBuffer, BindUniformBuffers, BindStorageBuffer, BindStorageBuffers, BindTexture, BindTextures, BindImage, BindImages, BindVertexBuffer, BindVertexBuffers,
    BindVertexAttribState, BindVertexStreamState, BindBlendState, BindChannelMaskState, BindColorState, BindDepthStencilState, BindMultisampleState, BindCoverageModulationTable, BindPolygonState, SetTexturePool, SetSamplerPool,
    SetViewport, SetViewports, SetViewportSwizzles, SetScissor, SetScissors, SetDepthRange, SetDepthRanges, SetBlendColor, SetAlphaRef, SetStencilMask, SetStencilRef, SetStencilValueMask, SetLineWidth, SetPointSize,
    SetPolygonOffsetClamp, SetPrimitiveRestart, SetRasterizerDiscard, SetSampleMask, SetDepthClamp, SetDepthBounds, SetPatchSize, SetInnerTessellationLevels, SetOuterTessellationLevels,
    SetConservativeRasterEnable, SetConservativeRasterDilate, SetSubpixelPrecisionBias, Ignored
};

S classify_state(std::string_view name) {
    static const std::map<std::string_view, S, std::less<>> table = {
        {"BindProgram", S::BindProgram}, {"BindUniformBuffer", S::BindUniformBuffer}, {"BindUniformBuffers", S::BindUniformBuffers}, {"BindStorageBuffer", S::BindStorageBuffer},
        {"BindStorageBuffers", S::BindStorageBuffers}, {"BindTexture", S::BindTexture}, {"BindTextures", S::BindTextures}, {"BindImage", S::BindImage}, {"BindImages", S::BindImages},
        {"BindVertexBuffer", S::BindVertexBuffer}, {"BindVertexBuffers", S::BindVertexBuffers}, {"BindVertexAttribState", S::BindVertexAttribState}, {"BindVertexStreamState", S::BindVertexStreamState},
        {"BindBlendState", S::BindBlendState}, {"BindChannelMaskState", S::BindChannelMaskState}, {"BindColorState", S::BindColorState}, {"BindDepthStencilState", S::BindDepthStencilState},
        {"BindMultisampleState", S::BindMultisampleState}, {"BindPolygonState", S::BindPolygonState}, {"SetTexturePool", S::SetTexturePool}, {"SetSamplerPool", S::SetSamplerPool},
        {"BindCoverageModulationTable", S::BindCoverageModulationTable},
        {"SetViewport", S::SetViewport}, {"SetViewports", S::SetViewports}, {"SetViewportSwizzles", S::SetViewportSwizzles}, {"SetScissor", S::SetScissor}, {"SetScissors", S::SetScissors}, {"SetDepthRange", S::SetDepthRange},
        {"SetDepthRanges", S::SetDepthRanges}, {"SetBlendColor", S::SetBlendColor}, {"SetAlphaRef", S::SetAlphaRef}, {"SetStencilMask", S::SetStencilMask}, {"SetStencilRef", S::SetStencilRef},
        {"SetStencilValueMask", S::SetStencilValueMask}, {"SetLineWidth", S::SetLineWidth}, {"SetPointSize", S::SetPointSize}, {"SetPolygonOffsetClamp", S::SetPolygonOffsetClamp},
        {"SetPrimitiveRestart", S::SetPrimitiveRestart}, {"SetRasterizerDiscard", S::SetRasterizerDiscard}, {"SetSampleMask", S::SetSampleMask}, {"SetDepthClamp", S::SetDepthClamp},
        {"SetDepthBounds", S::SetDepthBounds}, {"SetPatchSize", S::SetPatchSize}, {"SetInnerTessellationLevels", S::SetInnerTessellationLevels},
        {"SetOuterTessellationLevels", S::SetOuterTessellationLevels}, {"SetShaderScratchMemory", S::Ignored}, {"SetConservativeRasterEnable", S::SetConservativeRasterEnable},
        {"SetConservativeRasterDilate", S::SetConservativeRasterDilate},
        {"SetSubpixelPrecisionBias", S::SetSubpixelPrecisionBias}, {"ResetCounter", S::Ignored}};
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
                if (capture_full()) capture_program(program->storage, stage, d.program[stage] ? std::string_view(d.program[stage]->hash) : std::string_view{});
            }
            break;
        }
        case S::BindUniformBuffer:
            if (at[1] < kNvnStages) bind_range(d.stage[at[1]].uniform, at[2], u64_of(at + 3), u64_of(at + 5), "uniform buffer");
            if (at[1] <= 1 && at[2] == 7) {
                auto& shape = d.stage[at[1]].shape;
                if (words == 7 + sizeof(ShapeBinding) / sizeof(u32)) std::memcpy(&shape, at + 7, sizeof shape);
                else shape = ShapeBinding{words == 9 ? u64_of(at + 7) : 0};
            }
            if (at[1] <= 1 && (at[2] == 9 || at[2] == 10)) {
                auto& batch = d.stage[at[1]].batch[at[2] - 9];
                batch.owner = words >= 9 ? u64_of(at + 7) : 0;
                if (batch.owner) batch.instances.assign(at + 9, at + words);
                else batch.instances.clear();
            }
            break;
        case S::BindStorageBuffer: if (at[1] < kNvnStages) bind_range(d.stage[at[1]].storage, at[2], u64_of(at + 3), u64_of(at + 5), "storage buffer"); break;
        case S::BindUniformBuffers:
        case S::BindStorageBuffers: {
            if (at[1] >= kNvnStages) break;
            const bool uniform = kind == S::BindUniformBuffers;
            for (u32 i = 0; i < at[3]; ++i) bind_range(uniform ? d.stage[at[1]].uniform : d.stage[at[1]].storage, at[2] + i, u64_of(at + 4 + 4 * i), u64_of(at + 6 + 4 * i), uniform ? "uniform buffer" : "storage buffer");
            if (uniform && at[1] <= 1) {
                for (u32 index : {9u, 10u})
                    if (at[2] <= index && at[3] > index - at[2]) d.stage[at[1]].batch[index - 9].owner = 0;
            }
            if (uniform && at[1] <= 1 && at[2] <= 7 && at[3] > 7 - at[2]) {
                const u32 end = 4 + 4 * at[3];
                d.stage[at[1]].shape = ShapeBinding{words == end + 2 ? u64_of(at + end) : 0};
            }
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
        case S::BindCoverageModulationTable:
            d.coverage_table_set = at[1] != 0;
            if (d.coverage_table_set) {
                // sdk 0x47149c..0x47152c clamps and rounds each factor to the nearest sixteenth.
                for (u32 i = 0; i < 16; ++i) {
                    const float f = std::bit_cast<float>(at[i + 2]);
                    d.coverage_table[i] = f > 0 ? static_cast<u8>(std::min(f, 1.0f) * 16.0f + 0.5f) : 0;
                }
            }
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
            d.kept_viewport = false;
            std::memcpy(q.record->viewport, at + 1, 16);
            break;
        case S::SetViewportSwizzles:
            if (at[1] > 16 || at[2] > 16 - at[1]) vk_stop("SetViewportSwizzles", "viewport range exceeds 16");
            for (u32 i = 0; i < at[2]; ++i) {
                u32 packed = 0;  // sdk 0x46f45c..0x46f474
                for (u32 k = 0; k < 4; ++k) packed |= (at[3 + i * 4 + k] & 7) << (4 * k);
                if (packed != 0x6420 && !vk().viewport_swizzle) vk_stop("SetViewportSwizzles", "device lacks viewport swizzles");
                d.viewport_swizzle[at[1] + i] = static_cast<u16>(packed);
            }
            break;
        case S::SetViewports:
            for (u32 i = 0; i < at[2] && at[1] + i < 16; ++i) {
                for (u32 k = 0; k < 4; ++k) d.viewport[at[1] + i][k] = float_of(at[3 + 4 * i + k]);
                d.viewport_count = std::max(d.viewport_count, at[1] + i + 1);
            }
            if (at[1] == 0 && at[2] >= 1) {
                d.viewport_set = true;
                d.kept_viewport = false;
            }
            break;
        case S::SetScissor:
            for (u32 k = 0; k < 4; ++k) d.scissor[0][k] = static_cast<s32>(at[1 + k]);
            d.scissor_set = true;
            d.kept_scissor = false;
            std::memcpy(q.record->scissor, at + 1, 16);
            q.record->scissor_set = true;
            break;
        case S::SetScissors:
            for (u32 i = 0; i < at[2] && at[1] + i < 16; ++i)
                for (u32 k = 0; k < 4; ++k) d.scissor[at[1] + i][k] = static_cast<s32>(at[3 + 4 * i + k]);
            if (at[1] == 0 && at[2] >= 1) {
                std::memcpy(q.record->scissor, at + 3, 16);
                q.record->scissor_set = true;
                d.scissor_set = true;
                d.kept_scissor = false;
            }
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
        case S::SetConservativeRasterEnable:
            d.conservative_raster = (at[1] & 0xFF) != 0;
            note_value(StateField::ConservativeRasterEnable, at[1] & 0xFF);
            break;
        case S::SetConservativeRasterDilate: d.conservative_dilate = float_of(at[1]); break;
        case S::SetSubpixelPrecisionBias:
            d.subpixel_bias = (at[1] & 31) | ((at[2] & 31) << 8);  // sdk 0x470c54, 0x470c60
            break;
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
    const RecordState& r = *q.record;
    u32 width = ~0u, height = ~0u;
    auto fit = [&](const Target& t) {
        if (!t.texture) return;
        const VkImageRec& img = vk_texture_image(*t.texture);
        width = std::min(width, std::max(img.nvn_width >> t.view.base_level, 1u));  // the game's texels: the viewport and the scissor are the game's state, scaled where they meet the image (emit_render_state)
        height = std::min(height, std::max(img.nvn_height >> t.view.base_level, 1u));
    };
    for (const Target& t : r.colors) fit(t);
    fit(r.depth);
    if (width == ~0u) return;
    q.record->draw.targets_set(width, height);
}

// ---- draws and dispatches ----------------------------------------------------------------------------------------------------------------

namespace {

// The buffers a stage reads through the driver's banks, for the command's note in the ring (and so in the crash forensics file): its storage slots (c0) and the uniform buffers of the banks it reads.
void note_bindings(VkDiagCommand& note, const DrawState& d, u32 nvn_stage, const ShaderRow& row, bool interpolated = true, u64 palette_address = 0) {
    const StageBinding& b = d.stage[nvn_stage];
    for (const u32 offset : row.c0) {
        const u32 slot = offset / 16 - kStorageBase[nvn_stage];
        if (slot >= 16 || !b.storage[slot].bound || note.storage_count >= 4) continue;
        bool seen = false;
        for (u32 i = 0; i < note.storage_count; ++i) seen |= note.storage[i].index == slot;
        if (!seen) note.storage[note.storage_count++] = {slot, b.storage[slot].address, b.storage[slot].size};
    }
    for (u32 bank = 3; bank < 18 && note.uniform_count < 3; ++bank) {
        if (!((row.banks >> bank) & 1) || !b.uniform[bank - 3].bound) continue;
        const u64 address = bank == 8 && palette_address ? palette_address : b.uniform[bank - 3].address;
        note.uniform[note.uniform_count++] = {bank, address, b.uniform[bank - 3].size, interpolated ? reinterpret_cast<u64>(vk_interp_shown(nvn_stage, bank)) : 0};
    }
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
        // (the handle was resolved by bind_handles a moment ago: the kept resolution answers)
        const Registered r = registered_texture(d, id, "a texture handle");
        const NvnTexture* texture = r.texture;
        VkDiagCommand::Texture& t = note.textures[note.texture_count++];
        t.stage = static_cast<u8>(nvn_stage);
        t.slot = static_cast<u8>(slot);
        t.id = texture->id;
        t.format = r.view.format ? r.view.format : texture->format;
        t.width = texture->width;
        t.height = texture->height;
        t.depth = texture->depth;
        t.levels = static_cast<u8>(std::min<u32>(texture->levels, 255));
        t.base_level = static_cast<u8>(std::min<u32>(r.view.base_level, 255));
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
enum class DrawKind : u8 { NotBuilt, Arrays, ArraysInstanced, Elements, ElementsBaseVertex, ElementsInstanced,
                           ArraysIndirect, ElementsIndirect, ArraysCount, ElementsCount };

DrawKind draw_kind_of_name(std::string_view name) {
    if (name == "DrawArrays") return DrawKind::Arrays;
    if (name == "DrawArraysInstanced") return DrawKind::ArraysInstanced;
    if (name == "DrawElements") return DrawKind::Elements;
    if (name == "DrawElementsBaseVertex") return DrawKind::ElementsBaseVertex;
    if (name == "DrawElementsInstanced") return DrawKind::ElementsInstanced;
    if (name == "DrawArraysIndirect") return DrawKind::ArraysIndirect;
    if (name == "DrawElementsIndirect") return DrawKind::ElementsIndirect;
    if (name == "MultiDrawArraysIndirectCount") return DrawKind::ArraysCount;
    if (name == "MultiDrawElementsIndirectCount") return DrawKind::ElementsCount;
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

// `repeat_skipped`: a draw does not push what the command buffer holds already; a dispatch always does (the back end's own compute passes between commands push with layouts of their own).
// Words 6 and 7 carry the run and pass scales in sixths. Word 10 carries the compute sub-dispatch offset.
void push_parameters(VkCommandBuffer cb, VkQueueData& q, DynamicShadow& shadow, DrawState& d, s32 base_vertex, u32 base_instance, bool repeat_skipped, RenderScale pass_scale, u32 sub_offset, VertexAnimationBlend animation = {}) {
    std::array<u32, 32> push = {};
    std::memcpy(&push[16], d.tess_outer, 16);  // the tessellation levels the pass-through control stage sets (shader_passthrough_tess_control: bytes 64 to 87)
    std::memcpy(&push[20], d.tess_inner, 8);
    const u32 alpha = bits(d.color_state, 24, 4);
    push[0] = alpha == 0 ? 7 : alpha - 1;  // NVN's compare enum minus one (shader_translate.h)
    std::memcpy(&push[1], &d.alpha_ref, 4);
    // The render target's height in the game's units (the render area is the image's: N times that in a scaled pass): the shader's FragCoord y flip, if a flip of -1 is ever pushed, works on
    // FragCoord already divided by the pass scale.
    const float height = static_cast<float>(q.record->area.extent.height) / pass_scale.factor();
    std::memcpy(&push[2], &height, 4);
    const float flip = 1.0f;  // FragCoord's y is the row of the target's memory in the lower-left mode too (see emit_state), as in Vulkan
    std::memcpy(&push[3], &flip, 4);
    push[4] = static_cast<u32>(base_vertex);
    push[5] = base_instance;
    push[6] = vk_resolution_scale().sixths;
    push[7] = pass_scale.sixths;
    push[10] = sub_offset;
    push[kVatPhasePush] = std::bit_cast<u32>(animation.previous_phase);
    push[kVatWeightPush] = std::bit_cast<u32>(animation.previous_weight);
    if (animation.previous_weight > 0) push[kVatFramePush] = std::bit_cast<u32>(animation.frame);
    else push[kParticlePositionRewindPush] = std::bit_cast<u32>(animation.particle.position);
    push[kParticleClockRewindPush] = std::bit_cast<u32>(animation.particle.clock);
    push[kParticleWeightPush] = std::bit_cast<u32>(animation.particle.previous_weight);
    push[kParticleHistoryPush] = static_cast<u32>(animation.particle.previous_address);
    push[kParticleHistoryPush + 1] = static_cast<u32>(animation.particle.previous_address >> 32);
    push[kParticleCountPush] = animation.particle.previous_count;
    push[kPointSizePush] = std::bit_cast<u32>(d.point_size);
    const u64 guard = vk_diag_guard_address();  // the shader guard's flag buffer (a diagnostic: 0 when off)
    push[8] = static_cast<u32>(guard);
    push[9] = static_cast<u32>(guard >> 32);
    const u64 foreign = g_vk_foreign_pushes.load(std::memory_order_relaxed);
    const bool disturbed = shadow.foreign_pushes != foreign;  // a push of the back end's own came between (vk_draw.h)
    shadow.foreign_pushes = foreign;
    const bool changed = shadow.push_constants.changed(push);
    if (changed || disturbed || !repeat_skipped) vkCmdPushConstants(cb, globals().layout, VK_SHADER_STAGE_ALL, 0, sizeof push, push.data());  // (the command buffer keeps them until the next push)
}

// ---- run --texture-survey (vk_survey.h) ---------------------------------------------------------------------------------------------------

// What a draw or a dispatch names, by stage and slot: the textures a stage's code reads through the bound handles (bank 2 byte 0x20 + 8 slot below 0x120) and the images it writes
// (0x120 + 8 slot), taken from the same offsets handles_used reads. A stage that reads bank 2 with a register offset may use any bound handle (c2_indirect: every one is listed), and a
// bindless stage takes its handles from registers (nothing can be said here: SurveyStage::bindless). `draw` is null for a dispatch, whose group counts are `groups`.
void survey_command(VkQueueData& q, DrawState& d, const DrawInfo* draw, const u32* groups, std::span<const StageBinding* const> stages, std::span<const ShaderRow* const> rows) {
    SurveyCommand cmd;
    cmd.dispatch = draw == nullptr;
    if (groups) std::copy(groups, groups + 3, cmd.groups);
    for (size_t s = 0; s < rows.size(); ++s) {
        const ShaderRow& row = *rows[s];
        const StageBinding& binding = *stages[s];
        cmd.stages.push_back({row.kind, row.hash, row.bindless, row.c2_indirect});
        for (const bool image : {false, true}) {
            const u32* handles = image ? binding.image : binding.texture;
            const u64 bound = image ? binding.image_bound : binding.texture_bound;
            const u32 base = image ? 0x120 : 0x20, end = image ? 0x320 : 0x120;
            u64 seen = 0;
            auto take = [&](u32 slot) {
                if (slot >= 64 || !(bound & (u64{1} << slot)) || (seen & (u64{1} << slot))) return;
                seen |= u64{1} << slot;
                const u32 id = handles[slot] & 0xFFFFF;
                const Registered r = registered_texture(d, id, "a texture the survey lists");
                SurveyBinding b;
                b.stage = row.kind;
                b.slot = slot;
                b.image = image;
                b.descriptor = id;
                b.texture = r.texture;
                b.view = r.view;
                cmd.bindings.push_back(b);
            };
            if (row.c2_indirect) {
                for (u32 slot = 0; slot < (image ? 64u : 32u); ++slot) take(slot);
            } else {
                for (const u32 offset : row.c2)
                    if (offset >= base && offset < end && (offset - base) % 8 == 0) take((offset - base) / 8);
            }
        }
    }
    if (draw) {
        cmd.mode = draw->mode;
        cmd.count = draw->count;
        cmd.instances = draw->instance_count;
        cmd.base_vertex = draw->base_vertex;
        cmd.base_instance = draw->base_instance;
        cmd.channel_mask = d.rasterizer_discard ? 0 : d.channel_mask;
        cmd.writes_depth = d.writes_depth();
        cmd.writes_stencil = d.writes_stencil();
        cmd.indexed = draw->indexed;
        std::copy(d.viewport[0], d.viewport[0] + 4, cmd.viewport);
        std::copy(d.depth_range[0], d.depth_range[0] + 2, cmd.depth_range);
        std::copy(d.scissor[0], d.scissor[0] + 4, cmd.scissor);
        cmd.viewport_set = d.viewport_set;
        cmd.scissor_set = d.scissor_set;
        cmd.viewport_count = d.viewport_count;
        cmd.line_width = d.line_width;
        cmd.point_size = d.point_size;
        cmd.polygon_offset_factor = d.polygon_offset_factor;
        cmd.polygon_offset_units = d.polygon_offset_units;
        cmd.polygon_offset_clamp = d.polygon_offset_clamp;
        cmd.polygon_word = d.polygon;
        cmd.depth_stencil0 = d.depth_stencil[0];
        cmd.multisample_set = d.multisample_set;
        cmd.blend_enables = bits(d.color_state, 8, 8);
        cmd.primitive_restart = d.primitive_restart;
    }
    vk_survey_command(q, cmd);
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
    {  // what the sampler is made with at the level in effect (the anisotropic-filtering enhancement: max_anisotropy above is the game's own)
        const nvn::SamplerAnisotropy a = nvn::effective_anisotropy(state, vk_anisotropic_filtering(), device_max_anisotropy());
        j.field("effective_anisotropy", static_cast<double>(a.effective)).field("anisotropy_qualifies", a.qualifies).field("anisotropy_raised", a.raised);
    }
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
std::string capture_detail(VkQueueData& q, DrawState& d, const DrawInfo* draw, const u32* groups, std::span<const StageBinding* const> stages, std::span<const ShaderRow* const> rows, std::vector<FcUniform>& uniforms, u64 indirect_grid = 0) {
    auto bits_of = [](u32 word, u32 lo, u32 count) { return (word >> lo) & ((1u << count) - 1u); };
    JsonWriter j;
    j.begin_object();
    if (draw) {
        VkPrimitiveTopology topology = VK_PRIMITIVE_TOPOLOGY_POINT_LIST;
        j.field("primitive", nvn::topology(draw->mode, topology) ? topology_name(topology) : "?").field("nvn_primitive", draw->mode);
        if (draw->arguments) {
            j.field("indirect", std::format("0x{:x}", draw->arguments)).field("maximum", draw->max_draws).field("stride", draw->stride);
            if (draw->count_address) j.field("count_address", std::format("0x{:x}", draw->count_address));
        } else {
            j.field("count", draw->count).field("first", draw->first);
            j.field("instances", draw->instance_count).field("base_vertex", static_cast<s64>(draw->base_vertex)).field("base_instance", draw->base_instance);
        }
        if (draw->indexed) j.field("index_type", draw->index_type == 1 ? "u16" : draw->index_type == 2 ? "u32" : "u8").field("index_address", std::format("0x{:x}", draw->index_address));
        if (d.primitive_restart) j.field("primitive_restart_index", std::format("0x{:x}", d.primitive_restart_index));
    } else {
        if (indirect_grid) j.field("indirect", std::format("0x{:x}", indirect_grid));
        else if (groups) j.key("groups").begin_array().value(groups[0]).value(groups[1]).value(groups[2]).end_array();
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
            j.key("raster").begin_object().field("cull", cull == 0 ? "none" : cull == 1 ? "front" : cull == 2 ? "back" : "front and back").field("front_face_nvn", bits_of(polygon, 2, 1) ? "counter-clockwise" : "clockwise");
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
        for (u32 i = 0; i < 32; ++i) {
            if (!((rows[0]->input_locations >> i) & 1)) continue;
            j.begin_object().field("location", i);
            if (i < d.attrib_count && d.attrib[i].format)
                j.field("nvn_format", d.attrib[i].format).field("stream", d.attrib[i].stream).field("offset", d.attrib[i].offset);
            else j.field("nvn_format", 0).key("default_value").begin_array().value(0).value(0).value(0).value(1).end_array();
            j.end_object();
        }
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
                if (!image) vk_framecap_sampled(*reg.texture, reg.view);
                j.begin_object().field("stage", stage_name(*rows[s])).field("kind", image ? "image" : "texture").field("id", h & 0xFFFFF).field("texture", t.id).field("nvn_format", reg.view.format ? reg.view.format : t.format);
                j.field("format", texel::format_name(vk_texture_image(*reg.texture).format)).field("nvn_target", reg.view.target != ~0u ? reg.view.target : t.target);
                j.field("size", std::format("{}x{}x{}", t.width, t.height, t.depth)).field("levels", t.levels);
                j.field("view", std::format("levels {}+{} layers {}+{} swizzle {}{}{}{}", reg.view.base_level, reg.view.level_count, reg.view.base_layer, reg.view.layer_count, reg.view.swizzle[0], reg.view.swizzle[1], reg.view.swizzle[2], reg.view.swizzle[3]));
                if (!image) {
                    const u32 sampler_id = h >> 20;
                    const bool sampled = std::binary_search(use.sampled.begin(), use.sampled.end(), h);
                    j.field("sampler", sampler_id).field("sampler_read", sampled);
                    if (NvnDescriptorPool* pool = sampler_pool_of(d); pool && sampler_id < pool->entries.size()) {
                        const auto entry = nvn_descriptor_read(*pool, sampler_id);
                        j.field("sampler_registered", entry.sequence != 0);
                        if (sampled && entry.sequence) {
                            j.key("sampler_state");
                            sampler_json(j, entry.state);
                        }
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
                uniforms.push_back({label, range.buffer, range.offset, u.size, u.address, &range.pool->use});
            } else {
                j.field("not_read", pool ? "the range runs past the end of its memory pool" : "the address is in no live memory pool (a stale binding)");
            }
            j.end_object();
        }
    j.end_array();
    // run --frame-capture-vertices: the heads of the vertex streams and the index buffer, read back like a uniform buffer (the capture lists them under "uniform_buffers" as "vertex stream N" and "index buffer")
    if (draw && vk_framecap_vertex_heads()) {
        auto head = [&](std::string label, u64 address, u64 size) {
            const NvnPool* pool = size ? nvn_pool_at_gpu(address) : nullptr;
            if (!pool || address - pool->gpu_base + std::min<u64>(size, 256) > pool->size) return;
            const VkBufferRange range = vk_resolve(address, std::min<u64>(size, 256), "the frame capture's read of a vertex or index buffer");
            gpu_use_note(range.pool->use, q, vk_queue_open_value(q));
            uniforms.push_back({std::move(label), range.buffer, range.offset, size, address, &range.pool->use});
        };
        for (u32 s = 0; s < d.stream_count && s < 32; ++s)
            if (d.vertex_buffer[s].bound) head(std::format("vertex stream {}", s), d.vertex_buffer[s].address, d.vertex_buffer[s].size);
        if (draw->indexed) {
            const u64 index_bytes = draw->index_type == 1 ? 2 : draw->index_type == 2 ? 4 : 1;
            head("index buffer", draw->index_address + u64{draw->first} * index_bytes, u64{draw->count} * index_bytes);
        }
    }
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
    VkBufferRange args, count;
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
        case DrawKind::ArraysIndirect:
        case DrawKind::ElementsIndirect:
        case DrawKind::ArraysCount:
        case DrawKind::ElementsCount: {
            draw.mode = at[1];
            draw.indexed = kind == DrawKind::ElementsIndirect || kind == DrawKind::ElementsCount;
            if (draw.indexed) {
                draw.index_type = at[2];
                draw.index_address = u64_of(at + 3);
            }
            const u32* record = at + (draw.indexed ? 5 : 2);
            draw.arguments = u64_of(record);
            const u32 bytes = draw.indexed ? sizeof(VkDrawIndexedIndirectCommand) : sizeof(VkDrawIndirectCommand);
            draw.stride = bytes;
            if (kind == DrawKind::ArraysCount || kind == DrawKind::ElementsCount) {
                if (static_cast<s32>(record[4]) <= 0) {
                    bump(stats().skipped_empty);
                    return;
                }
                if (!vk().indirect_count) vk_stop("draw", "device lacks indirect drawing with a GPU count");
                draw.count_address = u64_of(record + 2);
                draw.max_draws = record[4];
                if (draw.max_draws > vk().properties.limits.maxDrawIndirectCount) vk_stop("draw", "indirect draw count exceeds the device limit");
                // sdk 0x46e184: nonpositive strides select tightly packed records.
                if (static_cast<s32>(record[5]) > 0) draw.stride = record[5];
                if (draw.stride < bytes || (draw.stride & 3)) vk_stop("draw", "invalid indirect argument stride");
                count = indirect_buffer(q, draw.count_address, sizeof(u32));
            }
            if (!vk().indirect_first_instance) vk_stop("draw", "device lacks firstInstance in indirect draws");
            args = indirect_buffer(q, draw.arguments, u64{draw.max_draws - 1} * draw.stride + bytes);
            break;
        }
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
    if (!draw.arguments) note_value(StateField::DrawBaseInstance, draw.base_instance);
    if (!draw.arguments && (draw.count == 0 || draw.instance_count == 0)) {
        bump(stats().skipped_empty);
        return;
    }
    RecordState& r = *q.record;
    const ShaderRow& vertex = require_stage(d, 0, "vertex");
    const ShaderRow* pixel = d.program[1];
    if (d.kept_viewport || d.kept_scissor) note_kept_rects(d, vertex, pixel);
    if (d.subpixel_bias && d.conservative_raster)
        vk_stop("draw", std::format("conservative rasterization needs {} extra X and {} extra Y fractional bits", d.subpixel_bias & 31, d.subpixel_bias >> 8));
    if (d.conservative_raster && !conservative_raster_device().enabled) vk_stop("draw", "the device lacks conservative rasterization");
    // The anti-aliasing enhancement (vk_smaa.h): the game's own FXAA pass is skipped, or SMAA is recorded in its place.
    if (!draw.arguments && pixel && vk_smaa_take_draw(c, q, *pixel, draw.count, draw.instance_count)) return;
    // The game's programs have no geometry stage and no tessellation control stage (the census found none); a tessellation evaluation stage gets the runtime's own pass-through
    // control stage (tess_control_object) and the NVN state's patch size and levels.
    const ShaderRow* tess_eval = d.program[4];
    if (d.program[2] || d.program[3]) vk_stop("draw", "a draw with a geometry or a tessellation control stage bound is not built (the game's programs have none)");
    if ((draw.mode == 14) != (tess_eval != nullptr)) vk_stop("draw", std::format("a draw of the NVN primitive {} with {} tessellation evaluation stage bound (patches need one, and nothing else takes one)", draw.mode, tess_eval ? "a" : "no"));
    const VertexInputEntry& vin = vertex_input(queue_draw(q), d, vertex);
    const VertexFormats& formats = vin.formats;
    if (r.rendering && r.overlapping_targets && r.attachment_writes) vk_end_rendering(q);
    for (u32 i = 0; i < vin.binding_count; ++i) {
        const u32 stream = vin.binding_keys[i].binding;
        if (vin.binding_keys[i].divisor > 1 && (draw.base_instance || draw.arguments) && !vk().divisor_first_instance)
            vk_stop("draw", "device cannot combine a vertex divisor greater than one with a nonzero first instance");
        if (stream != vin.fallback) prepare_buffer(q, d.vertex_buffer[stream]);
    }
    VkIndexType index_format{};
    u32 index_bytes = 0;
    if (draw.indexed) {
        if (!nvn::index_type(draw.index_type, index_format, index_bytes)) vk_stop("draw", std::format("unknown NVN index type {}", draw.index_type));
        if (index_bytes == 1 && !vk().index_uint8 && !nvn::expand_primitive(draw.mode)) vk_stop("draw", "device lacks unsigned byte index support");
        u64 bytes = u64{draw.count} * index_bytes;
        if (draw.arguments) {
            // firstIndex and indexCount are in the records. The accessible
            // range starts at the index base and ends at the pool boundary.
            const VkBufferRange indices = vk_resolve(draw.index_address, index_bytes, "indirect indices");
            bytes = indices.pool->size - indices.offset;
        }
        prepare_buffer(q, {draw.index_address, bytes, true});
    }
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
    StageMasks masks[kMostStages];
    // A draw to a shadow, reflection or other view has its own history. Descriptor IDs can be reused with different contents, so bind_handles adds the resolved views.
    // Static geometry streams distinguish meshes that share an index pattern and material. The
    // game's CPU-visible and virtual streams can rotate while rendering, so only their layout is included.
    InterpHash key;
    u64 geometry_key = 0, key_ticks = 0, view_key = 0;
    const u64 key_started = interpolating ? vk_interp_ticks() : 0;
    if (interpolating || ((vertex.banks & (1u << 8)) && frame_rate_on())) {
        key.add(q.index);
        const auto add_target = [&](const Target& target) {
            if (!target.texture) {
                key.add(0);
                return;
            }
            const u32 window_id = target.texture->window_id.load(std::memory_order_relaxed);
            key.add(window_id ? (u64{1} << 32) | window_id : target.texture->id);
            key.add((u64{target.view.base_level} << 32) | target.view.level_count);
            key.add((u64{target.view.base_layer} << 32) | target.view.layer_count);
            key.add(target.view.format ? target.view.format : target.texture->format);
        };
        key.add(r.colors.size());
        for (const Target& target : r.colors) add_target(target);
        add_target(r.depth);
        view_key = key.value;
    }
    if (interpolating) {
        for (const ShaderRow* row : rows) key.add(reinterpret_cast<u64>(row));
        key.add(vin.layout_key);
        for (u32 i = 0; i < vin.binding_count; ++i) {
            const u32 stream = vin.binding_keys[i].binding;
            if (stream == vin.fallback || !d.vertex_buffer[stream].bound) continue;
            const u64 address = d.vertex_buffer[stream].address;
            const NvnPool* pool = nvn_pool_at_gpu(address);
            if (pool && !pool->cpu_visible && !pool->virtual_pool) {
                key.add((u64{pool->id} << 32) | stream);
                key.add(address);
            }
        }
        key.add(draw.indexed ? draw.index_address : 0);
        if (draw.arguments) {
            key.add(draw.arguments);
            key.add(draw.count_address);
            key.add((u64{draw.max_draws} << 32) | draw.stride);
        }
        key.add((u64{draw.index_type} << 32) | draw.mode);
        key.add((u64{draw.count} << 32) | draw.first);
        key.add((u64{static_cast<u32>(draw.base_vertex)} << 32) | draw.instance_count);
        key.add(draw.base_instance);
        geometry_key = key.value;
        key_ticks = vk_interp_ticks() - key_started;
    }
    u32 feedback;
    {
        PerfScope zone(PerfZone::VkDescriptors);
        prepare_stage_buffers(q, bindings, rows);
        feedback = bind_handles(c, q, d, bindings, rows, masks, interpolating ? &key : nullptr);
    }
    const VkShaderEXT vertex_object = vk_shader_object(vertex, false, masks[0].extended_sampling);
    const u32 alpha = bits(d.color_state, 24, 4);
    const VkShaderEXT pixel_object = pixel ? vk_shader_object(*pixel, alpha == 0 || alpha == 8, masks[stage_count - 1].extended_sampling) : VK_NULL_HANDLE;
    const VkShaderEXT tess_eval_object = tess_eval ? vk_shader_object(*tess_eval, false, masks[1].extended_sampling) : VK_NULL_HANDLE;
    if (interpolating) {
        const u64 started = vk_interp_ticks();
        InterpHash sources;
        for (size_t s = 0; s < rows.size(); ++s) {
            u32 banks = (rows[s]->banks >> 3) & 0x7fffu;
            while (banks) {
                const u32 i = std::countr_zero(banks);
                banks &= banks - 1;
                const BufferRange& range = bindings[s]->uniform[i];
                sources.add(range.address);
                sources.add(range.size);
            }
        }
        vk_interp_draw_begin(key.value, geometry_key, sources.value, key_ticks + vk_interp_ticks() - started);
    }
    if (vk_survey_on()) survey_command(q, d, &draw, nullptr, bindings, rows);  // run --texture-survey: the targets, stages and bindings of this draw
    if (vk_framecap_recording()) {
        std::vector<FcUniform> uniforms;
        std::string detail = capture_detail(q, d, &draw, nullptr, bindings, rows, uniforms);  // before the move: argument order is unspecified (right to left here)
        vk_framecap_detail(std::move(detail), std::move(uniforms));
    }
    if (vk_dump_recording()) vk_dump_note_draw(describe_work(d, bindings, rows, draw.indexed ? "draw-indexed" : "draw", draw.count));
    stage_vertices(q, draw, d, vin);
    const VkBuffer expanded = nvn::expand_primitive(draw.mode) ? expand_primitives(q, draw, d, index_bytes) : VK_NULL_HANDLE;
    vk_begin_rendering(c, q, feedback);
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
    u64 palette_address = 0;
    VertexAnimationBlend animation;
    for (size_t s = 0; s < rows.size(); ++s) {
        PerfScope zone(PerfZone::VkDescriptors);
        const u32 stage = nvn_stage_of_kind(rows[s]->kind);
        bool bound = false;
        const VkDescriptorSet set = build_stage_set(c, q, d, stage, *rows[s], masks[s], rows[s] == &vertex ? &formats : nullptr, &palette_address, view_key, &animation, &bound);
        if (!bound) vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, g.layout, 1 + static_cast<u32>(rows[s]->kind), 1, &set, 0, nullptr);
    }
    push_parameters(cb, q, shadow, d, draw.base_vertex, draw.base_instance, true, q.record->pass_scale, 0, animation);
    const AspectFit fit = (vertex.banks & (1u << 10)) ? d.stage[0].shape.fit : AspectFit::Original;
    d.viewport_fit = fit;
    emit_state(c, q, cb, shadow, tally, d, draw, vin, animation.particle);
    if (tess_eval) {
        set_if_changed(tally, shadow.patch_control_points, d.patch_size, [&] { vkCmdSetPatchControlPointsEXT(cb, d.patch_size); });
        // Shader objects enable this command independently of the extended-dynamic-state feature bit.
        set_if_changed(tally, shadow.tessellation_domain_origin, 1u, [&] { vkCmdSetTessellationDomainOriginEXT(cb, VK_TESSELLATION_DOMAIN_ORIGIN_LOWER_LEFT); });
    }
    bump(stats().dynamic_calls_made, tally.made);
    bump(stats().dynamic_calls_skipped, tally.skipped);
    {
        VkDiagCommand& note = vk_diag_note_begin(q.index);  // the note is made in its place in the ring
        note.kind = draw.arguments ? "draw indirect" : draw.indexed ? "draw indexed" : "draw";
        note.stages[0] = &vertex;
        note.stages[1] = pixel;
        note.a = draw.count;
        note.b = draw.instance_count;
        note.c = static_cast<u32>(draw.base_vertex);
        note.d = draw.mode;
        note_bindings(note, d, 0, vertex, true, palette_address);
        note_textures(note, d, 0, vertex);
        if (pixel) note_textures(note, d, 1, *pixel);
        const u64 seq = vk_diag_note_end(cb, note);
        if (vk_diag_gpu_sync_on() || vk_diag_trace_on()) vk_diag_detail(seq, sync_detail(q, d, bindings, rows));
        vk_diag_trace(seq);
    }
    vk_framecap_query_begin(cb);
    if (expanded) {
        shadow.index_buffer.known = false;
        shadow.restart_index = UINT32_MAX;
        vkCmdBindIndexBuffer2KHR(cb, expanded, sizeof(VkDrawIndexedIndirectCommand), VK_WHOLE_SIZE, VK_INDEX_TYPE_UINT32);
        vkCmdDrawIndexedIndirect(cb, expanded, 0, 1, sizeof(VkDrawIndexedIndirectCommand));
    } else if (draw.indexed) {
        const VkIndexType type = index_format;
        const u32 bytes = index_bytes;
        const u64 size = draw.arguments ? bytes : u64{draw.count} * bytes;
        const VkBufferRange range = vk_resolve(draw.index_address, size, "DrawElements");
        gpu_use_note(range.pool->use, q, value);
        // Binding resets the restart marker. A cached binding retains the previous draw's custom value.
        if (range.offset % bytes) vk_stop("draw", "index address is not aligned to its index size");
        const u32 default_marker = UINT32_MAX >> (32 - bytes * 8);
        u32 first_index = 0;
        if (!draw.arguments && range.offset / bytes <= 0x7fffffffull) {
            first_index = static_cast<u32>(range.offset / bytes);
            if (shadow.index_buffer.changed({reinterpret_cast<u64>(range.buffer), static_cast<u64>(type)})) {
                vkCmdBindIndexBuffer2KHR(cb, range.buffer, 0, VK_WHOLE_SIZE, type);
                shadow.restart_index = default_marker;
            } else bump(stats().index_binds_skipped);
        } else {
            shadow.index_buffer.known = false;
            vkCmdBindIndexBuffer2KHR(cb, range.buffer, range.offset, draw.arguments ? VK_WHOLE_SIZE : size, type);
            shadow.restart_index = default_marker;
        }
        if (d.primitive_restart) {
            const u32 marker = d.primitive_restart_index & default_marker;
            if (marker != shadow.restart_index) {
                if (!vk().restart_index) vk_stop("draw", std::format("device lacks custom primitive restart index 0x{:x}", marker));
                vkCmdSetPrimitiveRestartIndexEXT(cb, marker);
                shadow.restart_index = marker;
            }
        }
        if (!draw.arguments) vkCmdDrawIndexed(cb, draw.count, draw.instance_count, first_index, draw.base_vertex, draw.base_instance);
    } else if (!draw.arguments) {
        vkCmdDraw(cb, draw.count, draw.instance_count, draw.first, draw.base_instance);
    }
    if (draw.arguments) {
        gpu_use_note(args.pool->use, q, value);
        if (count.buffer) {
            gpu_use_note(count.pool->use, q, value);
            if (draw.indexed) vkCmdDrawIndexedIndirectCount(cb, args.buffer, args.offset, count.buffer, count.offset, draw.max_draws, draw.stride);
            else vkCmdDrawIndirectCount(cb, args.buffer, args.offset, count.buffer, count.offset, draw.max_draws, draw.stride);
        } else if (draw.indexed) vkCmdDrawIndexedIndirect(cb, args.buffer, args.offset, 1, draw.stride);
        else vkCmdDrawIndirect(cb, args.buffer, args.offset, 1, draw.stride);
    }
    vk_framecap_query_end(cb);
    for (u32 i = 0; i < r.colors.size(); ++i)
        if (r.colors[i].texture && d.writes_color(i)) r.attachment_writes |= 1u << i;
    if (r.depth.texture && (d.writes_depth() || d.writes_stencil())) r.attachment_writes |= 1u << 8;
    if (feedback & r.attachment_writes) vk_end_rendering(q);
    finish_storage_writes(q);
    if (fit == AspectFit::ExtendSides) vk_extend_sides(q);
    vk_count(kVcDraws);
    (void)r;
}

void vk_dispatch_command(Context& c, VkQueueData& q, const u32* at, bool indirect) {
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
    StageMasks masks[kMostStages];
    ++compute.draws;
    Globals& g = globals();
    vk_end_rendering(q);
    const u64 address = indirect ? u64_of(at + 1) : 0;
    const VkBufferRange args = indirect ? indirect_buffer(q, address, sizeof(VkDispatchIndirectCommand)) : VkBufferRange{};
    const u32* groups = indirect ? nullptr : at + 1;
    const bool camera = vk_interp_on() && (compute.banks & (1u << kInterpCameraBank)) &&
                        binding->uniform[kInterpCameraBank - 3].size == kInterpCameraBytes;
    InterpHash key;
    if (camera) {
        key.add(q.index);
        key.add(reinterpret_cast<u64>(&compute));
        key.add(indirect ? address : (u64{groups[0]} << 32) | groups[1]);
        key.add(indirect ? ~0u : groups[2]);
    }
    {
        PerfScope zone(PerfZone::VkDescriptors);
        prepare_stage_buffers(q, bindings, rows);
        bind_handles(c, q, d, bindings, rows, masks, camera ? &key : nullptr);
    }
    const VkShaderEXT object = vk_shader_object(compute, false, masks[0].extended_sampling);
    if (camera) vk_interp_draw_begin(key.value, key.value, binding->uniform[kInterpCameraBank - 3].address, 0);
    if (vk_survey_on()) survey_command(q, d, nullptr, groups, bindings, rows);  // run --texture-survey
    if (vk_framecap_recording()) {  // the frame capture: the state, and the images the stage can write (read back after it)
        std::vector<FcUniform> uniforms;
        std::string detail = capture_detail(q, d, nullptr, groups, bindings, rows, uniforms, address);
        vk_framecap_detail(std::move(detail), std::move(uniforms));
        for (const u32 h : handles_used(d.stage[5], compute).images) {
            const Registered r = registered_texture(d, h & 0xFFFFF, "an image handle");
            vk_framecap_writes(q, *r.texture, r.view);
        }
    }
    VkCommandBuffer cb = vk_queue_cb(q);
    SlotData& slot = slot_data(q);
    const u64 value = vk_queue_open_value(q);
    if (indirect) gpu_use_note(args.pool->use, q, value);
    vk_barrier_all(cb);
    const VkPipelineBindPoint point = VK_PIPELINE_BIND_POINT_COMPUTE;
    vkCmdBindDescriptorSets(cb, point, g.layout, 0, 1, &g.set, 0, nullptr);
    slot.bound_in = VK_NULL_HANDLE;  // the graphics bind point's copy is separate: bound again at the next draw
    const VkShaderStageFlagBits stage = VK_SHADER_STAGE_COMPUTE_BIT;
    vkCmdBindShadersEXT(cb, 1, &stage, &object);  // the compute stage only: the graphics stages stay bound, so DynamicShadow's record of them stays true (no invalidation)
    const VkDescriptorSet set = build_stage_set(c, q, d, 5, compute, masks[0]);
    vkCmdBindDescriptorSets(cb, point, g.layout, 1 + static_cast<u32>(ShaderKind::Compute), 1, &set, 0, nullptr);
    // Repeat the guest grid once for each sub-texel. The shader skips lanes past the
    // edge of narrow blocks. A truncated mip can have a wider block at its far edge.
    u32 sub_dispatches = 1, dispatch_scale = 1;
    if (vk_resolution_scale().scaled()) {
        const NvnTexture* first = nullptr;
        RenderScale seen;
        for (const u32 h : handles_used(d.stage[5], compute).images) {
            const Registered r = registered_texture(d, h & 0xFFFFF, "an image handle");
            const VkImageRec& img = vk_texture_image(*r.texture);
            const RenderScale s = img.scale;
            if (s.scaled() && r.view.base_level) {
                const u32 level = r.view.base_level;
                auto last_block = [&](u32 logical, u32 physical) {
                    return std::max(physical >> level, 1u) - s.pixels(std::max(logical >> level, 1u) - 1);
                };
                dispatch_scale = std::max({dispatch_scale, last_block(img.nvn_width, img.width), last_block(img.nvn_height, img.height)});
            }
            if (!first) {
                seen = s;
                first = r.texture;
            } else if (s != seen) {
                vk_stop("dispatch", std::format("compute stage {} writes images of two scales: texture {} ({}x{}) is {}x the game's size and texture {} ({}x{}) is {}x", compute.hash.substr(0, 12), first->id, first->width, first->height, seen.factor(), r.texture->id, r.texture->width, r.texture->height, s.factor()));
            }
        }
        if (seen.scaled()) {
            dispatch_scale = std::max(dispatch_scale, seen.ceiling());
            sub_dispatches = dispatch_scale * dispatch_scale;
            vk_scale_stats().scaled_dispatches.fetch_add(1, std::memory_order_relaxed);
            vk_scale_stats().sub_dispatches.fetch_add(sub_dispatches, std::memory_order_relaxed);
        }
    }
    push_parameters(cb, q, dynamic_shadow(q, value), d, 0, 0, false, {}, 0);
    {
        VkDiagCommand& note = vk_diag_note_begin(q.index);  // one note for the whole group of sub-dispatches: the cost of the diagnostics does not grow with N * N
        note.kind = indirect ? "dispatch indirect" : "dispatch";
        note.stages[0] = &compute;
        note.a = at[1];
        note.b = at[2];
        note.c = indirect ? 0 : groups[2];
        note.d = sub_dispatches;
        note_bindings(note, d, 5, compute, camera);
        note_textures(note, d, 5, compute);
        const u64 seq = vk_diag_note_end(cb, note);
        if (vk_diag_gpu_sync_on() || vk_diag_trace_on()) vk_diag_detail(seq, sync_detail(q, d, bindings, rows));
        vk_diag_trace(seq);
    }
    vk_framecap_query_begin(cb);
    for (u32 sub = 0; sub < sub_dispatches; ++sub) {
        if (sub) {  // the next repetition reads and writes what the last one did (a per-tile flag and list that the last repetition leaves as its own): after a barrier, with its own offset
            vk_barrier_all(cb);
            push_parameters(cb, q, dynamic_shadow(q, value), d, 0, 0, false, {}, (sub % dispatch_scale) | ((sub / dispatch_scale) << 16));
        }
        if (indirect) vkCmdDispatchIndirect(cb, args.buffer, args.offset);
        else vkCmdDispatch(cb, groups[0], groups[1], groups[2]);
    }
    vk_framecap_query_end(cb);
    vk_barrier_all(cb);
    finish_storage_writes(q);
    if (vk_dump_recording()) {  // the images the stage can write, after it ran
        vk_dump_note_draw(describe_work(d, bindings, rows, indirect ? "dispatch-indirect" : "dispatch", indirect ? 0 : groups[0] * groups[1] * groups[2]));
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

bool g_vk_recording_check = false;
std::atomic<u64> g_vk_foreign_pushes{0};

void vk_draw_start(const NvnOptions& options) {
    g_vk_recording_check = options.check_recording;
    // the run's own level, set before the game records anything (not a change: the report's level_changes counts what came after)
    const u32 level = options.anisotropic_filtering < 2 ? 0 : std::min(options.anisotropic_filtering, 16u);
    g_anisotropic_level.store(level, std::memory_order_relaxed);
    aniso_stats().level_at_start = level;
}

// All queues have finished. Unbind each retired view, including bindless entries whose guest registration hasn't changed.
void vk_draw_discard_views(const std::unordered_set<VkImageView>& views) {
    Globals* g = g_globals_made.load();
    if (!g || views.empty()) return;
    for (bool storage : {false, true}) {
        auto& slots = storage ? g->storage : g->sampled;
        for (u32 i = 0; i < slots.size(); ++i) {
            TexSlot& slot = slots[i];
            if (!slot.view || !views.contains(slot.view)) continue;
            write_image_descriptor(*g, (storage ? 7 : 0) + slot.cls, i, storage ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE : VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, VK_NULL_HANDLE);
            g->type_table_mapped[(storage ? kSampledCount : 0) + i] = 0;
            slot = {};
            ++g->slot_writes;
        }
    }
}

void vk_set_anisotropic_filtering(u32 level) {
    level = level < 2 ? 0 : std::min(level, 16u);  // the settings take 0 and 2, 4, 8, 16; any whole number from 2 to 16 is a sampler Vulkan can make (1 is off, as it is the game's own default)
    if (g_anisotropic_level.exchange(level, std::memory_order_relaxed) != level) aniso_stats().level_changes.fetch_add(1, std::memory_order_relaxed);
}

u32 vk_anisotropic_filtering() { return g_anisotropic_level.load(std::memory_order_relaxed); }

void vk_anisotropic_filtering_report(JsonWriter& json) {
    AnisotropyStats& s = aniso_stats();
    const float device_max = vk_ready() ? device_max_anisotropy() : 0.0f;
    const u32 level = vk_anisotropic_filtering();
    json.key("anisotropic_filtering").begin_object();
    json.field("level", level).field("enabled", level > 0).field("level_at_start", s.level_at_start).field("level_changes", s.level_changes.load(std::memory_order_relaxed));
    json.field("device_max_sampler_anisotropy", static_cast<double>(device_max)).field("level_clamped_to_device", static_cast<double>(level) > static_cast<double>(device_max));
    json.field("samplers_created", stats().sampler_creates.load(std::memory_order_relaxed));
    json.field("slots_rewritten_for_a_level_change", s.slots_rewritten_for_a_level_change).field("slots_kept_through_a_level_change", s.slots_kept_through_a_level_change);
    json.field("level_change_rewrite_ms", static_cast<double>(s.rewrite_ns_for_a_level_change) / 1e6);
    {
        std::lock_guard lock(s.lock);
        u64 qualified = 0, raised = 0;
        std::map<float, u64> by_value, qualifying_by_value;
        for (const auto& [hash, state] : s.states) {
            qualified += state.qualifies;
            raised += state.raised;
            ++by_value[state.asked];
            if (state.qualifies) ++qualifying_by_value[state.asked];
        }
        json.field("sampler_states", static_cast<u64>(s.states.size())).field("sampler_states_qualified", qualified).field("sampler_states_raised", raised);
        // the game's own max anisotropy (the state's word, 0 when it sets none) of the distinct sampler states the run made into samplers, and of those that qualify
        json.key("game_values_by_state").begin_object();
        for (const auto& [value, count] : by_value) json.field(std::format("{}", value), count);
        json.end_object();
        json.key("game_values_by_qualifying_state").begin_object();
        for (const auto& [value, count] : qualifying_by_value) json.field(std::format("{}", value), count);
        json.end_object();
    }
    json.field("note", "a state qualifies when its mag filter is LINEAR and its min filter LINEAR with mipmaps, with no depth compare and no min/max reduction (nvn_enums.h effective_anisotropy); a level above the device's maxSamplerAnisotropy is clamped to it without a message, and the game's own value is never lowered");
    json.end_object();
}

bool vk_draw_slot_full(VkQueueData& q) {
    if (!q.cb || !q.draw_data) return false;
    const SlotData& s = queue_draw(q).slot[q.open_slot];
    constexpr u32 kMostSetsPerCommand = 5;  // a draw builds one per stage it runs (vertex, tessellation, pixel: 3 at most), a dispatch one
    for (u32 kind = 0; kind < kShaderKindCount; ++kind)
        if (kSetCapacity[kind] && s.set_next[kind] + 1 > kSetCapacity[kind]) return true;  // a draw takes one set of a kind at most
    const u64 palette = palette_reserve(q.record->draw.stage[0], globals());
    const u64 reserve = (vk_interp_on() ? kBlendReserve : 0) + (palette ? palette + kBankBytes : 0);
    return s.sets_used + kMostSetsPerCommand > kSetsPerSlot || s.ring_used + kMostSetsPerCommand * kBankBytes + reserve > kRingBytes;
}

void vk_draw_state_invalidate(VkQueueData& q) {
    if (!q.draw_data) return;
    QueueDraw& data = *static_cast<QueueDraw*>(q.draw_data);
    data.shadow.value = 0;
    // An attachment pass can bind an incompatible graphics layout, which
    // also disturbs the stage sets above the global set.
    SlotData& slot = data.slot[q.open_slot];
    slot.bound_in = VK_NULL_HANDLE;
    for (auto& memo : slot.set_memo) memo.value = 0;
}

void vk_draw_slot_reset(VkQueueData& q, u32 slot) {
    if (!q.draw_data) return;
    SlotData& s = queue_draw(q).slot[slot];
    for (u32& next : s.set_next) next = 0;  // the sets made stay, to be written again (the pool is not reset)
    s.ring_used = 0;
    s.vertices_used = 0;
    ++s.generation;
    s.sets_used = 0;
    s.bound_in = VK_NULL_HANDLE;
}

void vk_draw_queue_create(VkQueueData& q) {
    if (!frame_rate_supports_interpolation()) return;
    ParticleHistory& h = queue_draw(q).particles;
    h.storage = vk_create_buffer(2 * ParticleHistory::kStepBytes, VkBufferKind::DeviceScratch);
    h.previous.reserve(64);
    h.current.reserve(64);
}

void vk_draw_save_particles(VkQueueData& q) {
    if (!q.draw_data) return;
    ParticleHistory& h = queue_draw(q).particles;
    if (h.copied == h.current.size()) return;
    for (; h.copied < h.current.size(); ++h.copied) {
        const auto& s = h.current[h.copied];
        const VkBufferCopy velocities{s.velocities.offset, s.offset, s.bytes};
        const VkBufferCopy motion{s.motion.offset, s.offset + s.bytes, s.bytes};
        vkCmdCopyBuffer(q.cb, s.velocities.buffer, h.storage.buffer, 1, &velocities);
        vkCmdCopyBuffer(q.cb, s.motion.buffer, h.storage.buffer, 1, &motion);
    }
    vk_barrier_all(q.cb);
}

void vk_draw_queue_destroy(VkQueueData& q) {
    if (!q.draw_data) return;
    QueueDraw* qd = static_cast<QueueDraw*>(q.draw_data);
    VkContext& v = vk();
    for (SlotData& s : qd->slot) {
        if (s.pool) vkDestroyDescriptorPool(v.device, s.pool, nullptr);
        if (s.ring) vmaDestroyBuffer(v.vma, s.ring, s.ring_allocation);
        vk_destroy_buffer(s.vertices);
        vk_destroy_buffer(s.expanded_indices);
    }
    vk_destroy_buffer(qd->particles.storage);
    delete qd;
    q.draw_data = nullptr;
}

void vk_draw_report(JsonWriter& json) {
    Stats& s = stats();
    const auto n = [](const std::atomic<u64>& counter) { return counter.load(std::memory_order_relaxed); };
    json.key("draws").begin_object().field("rendered", n(s.draws)).field("indexed", n(s.indexed)).field("instanced", n(s.instanced)).field("empty_skipped", n(s.skipped_empty)).field("dispatches", n(s.dispatches));
    json.field("state_commands_recorded", n(s.state_commands)).field("draws_with_a_base_vertex", n(s.nonzero_base_vertex)).field("draws_with_a_base_instance", n(s.nonzero_base_instance));
    json.field("dynamic_state_calls_made", n(s.dynamic_calls_made)).field("dynamic_state_calls_skipped_as_held", n(s.dynamic_calls_skipped));
    if (frame_rate_on()) json.field("palette_buffers_skipped_ring_full", n(s.palette_ring_full));
    {
        KeptRects& k = g_kept_rects;
        std::lock_guard lock(k.lock);
        json.key("draws_with_a_kept_viewport_or_scissor").begin_object().field("draws", k.draws).field("viewport", k.viewports).field("scissor", k.scissors).field("draws_not_listed", k.not_listed);
        json.field("note", "set before the render targets and not exactly their size: the console draws with what was set");
        json.key("cases").begin_array();
        for (u32 i = 0; i < k.count; ++i) {
            const KeptRects::Case& e = k.cases[i];
            json.begin_object().field("target", std::format("{}x{}", e.width, e.height)).field("viewport", std::format("{},{} {}x{}", e.viewport[0], e.viewport[1], e.viewport[2], e.viewport[3]));
            json.field("scissor", std::format("{},{} {}x{}", e.scissor[0], e.scissor[1], e.scissor[2], e.scissor[3])).field("draws", e.draws).field("first_present", e.first_present);
            json.field("vertex", e.vertex->hash.substr(0, 12)).field("pixel", e.pixel ? e.pixel->hash.substr(0, 12) : std::string("none")).end_object();
        }
        json.end_array().end_object();
    }
    json.field("declared_uniform_slots_invalidated_by_finalize", n(s.expired_uniform_slots));
    json.field("texture_descriptor_writes", n(s.texture_descriptor_writes)).field("descriptor_slots_of_textures_made_again_at_the_same_address", n(s.slots_of_recreated_textures)).field("descriptor_ids_whose_view_class_changed", n(s.descriptor_class_changes)).field("samplers_created", n(s.sampler_creates)).field("bank_sets_allocated", n(s.set_allocations)).field("stage_sets_reused_without_a_write", n(s.stage_sets_reused)).field("index_buffer_binds_skipped", n(s.index_binds_skipped)).field("render_passes_split_for_textures", n(s.render_passes_split_for_textures)).field("descriptor_rewrites_that_waited", n(s.descriptor_waits));
    {
        const Globals& g = globals();
        json.field("descriptor_reads_retried", nvn_descriptor_read_retries());  // a read of a pool entry that met a registration under way (nvn_objects.h): the race the sequence numbers close
        json.field("bindless_stale_registrations_skipped", g.bindless.stale_skipped);
        json.field("bindless_draws_narrowed", g.bindless.narrowed);
        json.field("bindless_pool_walks", g.bindless.syncs).field("bindless_pool_entries_walked", g.bindless.entries).field("bindless_textures_last_walk", static_cast<u64>(g.bindless.texture_ids.size()))
            .field("bindless_walk_ms", static_cast<double>(g.bindless.ns) / 1e6).field("bindless_refreshes", g.bindless.refreshes).field("bindless_refresh_ms", static_cast<double>(g.bindless.refresh_ns) / 1e6);
    }
    if (vk_recording_check())
        json.key("recording_check").begin_object().field("stage_bytes_compared", g_checks.stage_bytes).field("render_state_skips_checked", g_checks.render_state).field("vertex_input_skips_checked", g_checks.vertex_input)
            .field("texture_resolutions_compared", g_checks.resolutions).field("sampler_slots_compared", g_checks.sampler_slots).field("bindless_pointers_compared", g_checks.bindless_pointers)
            .field("texture_views_compared", g_vk_view_checks).end_object();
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

void vk_draw_selftest(const std::function<void(std::string_view, bool)>& check) {
    {
        const std::pair<u32, VkBlendFactor> known[] = {
            {1, VK_BLEND_FACTOR_ZERO}, {2, VK_BLEND_FACTOR_ONE}, {3, VK_BLEND_FACTOR_SRC_COLOR}, {4, VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR}, {5, VK_BLEND_FACTOR_SRC_ALPHA},
            {6, VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA}, {7, VK_BLEND_FACTOR_DST_ALPHA}, {8, VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA}, {9, VK_BLEND_FACTOR_DST_COLOR},
            {10, VK_BLEND_FACTOR_ONE_MINUS_DST_COLOR}, {11, VK_BLEND_FACTOR_SRC_ALPHA_SATURATE}, {0x61, VK_BLEND_FACTOR_CONSTANT_COLOR}, {0x62, VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_COLOR},
            {0x63, VK_BLEND_FACTOR_CONSTANT_ALPHA}, {0x64, VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_ALPHA}};
        u32 accepted = 0;
        for (u32 v = 0; v < 256; ++v) {
            VkBlendFactor f;
            accepted += nvn::blend_factor(v, f);
        }
        const bool right = std::all_of(std::begin(known), std::end(known), [](const auto& k) {
            VkBlendFactor f = VK_BLEND_FACTOR_MAX_ENUM;
            return nvn::blend_factor(k.first, f) && f == k.second;
        });
        check("draw state: the 15 blend factors of nn::gfx's table that need one colour output are Vulkan's (0x61 to 0x64 are the constant ones), and every other value is refused, 0x10 to 0x13 too",
              right && accepted == std::size(known));
        std::array<bool, 46> seen{};
        bool complete = true;
        for (u32 mode = 5; mode <= 50; ++mode) {
            VkColorBlendAdvancedEXT a{};
            complete &= nvn::advanced_blend((mode << 8) | (2 << 16) | (1 << 18), a);
            const u32 index = a.advancedBlendOp - VK_BLEND_OP_ZERO_EXT;
            if (index >= seen.size() || seen[index]) complete = false;
            else seen[index] = true;
            complete &= a.srcPremultiplied && a.dstPremultiplied && a.blendOverlap == VK_BLEND_OVERLAP_CONJOINT_EXT && !a.clampResults;
        }
        check("draw state: the 46 advanced blend operations have distinct Vulkan equivalents", complete);
    }
    {
        const auto record = std::make_unique<RecordState>();
        const auto queue = std::make_unique<VkQueueData>();
        const auto context = std::make_unique<Context>();
        queue->record = record.get();
        DrawState& d = record->draw;
        const auto set = [&](S what, std::array<u32, 4> v) {
            u32 opcode = 0;
            while (opcode < 4096 && state_kind(opcode) != what) ++opcode;
            const u32 words[5] = {0, v[0], v[1], v[2], v[3]};
            vk_state_command(*context, *queue, opcode, "a self-test's command", words, 5);
        };
        const auto viewport_is = [&](float w, float h) { return d.viewport[0][0] == 0 && d.viewport[0][1] == 0 && d.viewport[0][2] == w && d.viewport[0][3] == h; };
        const auto scissor_is = [&](s32 w, s32 h) { return d.scissor[0][0] == 0 && d.scissor[0][1] == 0 && d.scissor[0][2] == w && d.scissor[0][3] == h; };
        d.targets_set(1600, 900);
        d.targets_set(128, 64);
        const bool follows = viewport_is(128, 64) && scissor_is(128, 64) && !d.kept_viewport && !d.kept_scissor;
        set(S::SetViewport, {0, 0, 1280, 720});
        d.targets_set(1920, 1080);
        const bool viewport_stays = viewport_is(1280, 720) && scissor_is(1920, 1080) && d.kept_viewport && !d.kept_scissor;
        set(S::SetScissor, {0, 0, 0x7FFFFFFF, 0x7FFFFFFF});
        d.targets_set(1280, 720);
        const bool same_size = viewport_is(1280, 720) && !d.kept_viewport && !d.kept_scissor;
        set(S::SetScissor, {0, 0, 640, 360});
        d.targets_set(1280, 720);
        const bool scissor_stays = scissor_is(640, 360) && d.kept_scissor;
        set(S::SetScissor, {0, 0, 640, 360});
        const bool set_after = !d.kept_scissor;
        check("draw state: the viewport and the scissor follow the render targets until the game sets them, and then stay through SetRenderTargets, noted when they do not cover the new targets",
              follows && viewport_stays && same_size && scissor_stays && set_after);
    }
}

}  // namespace ttyd
