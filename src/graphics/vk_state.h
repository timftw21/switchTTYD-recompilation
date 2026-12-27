#pragma once
// The state a queue's commands set for the ones after them (step 4 M4): the render targets, the bound program and resources, and the render state a draw is made from. It lives
// in the queue's VkQueueData and persists across submits (the hardware's registers do: the game sets the texture pool once, in a submit of its own).
//
// NVN's stage numbers (BindUniformBuffer and the others, the mask of BindProgram): vertex 0, fragment 1, geometry 2, tessellation control 3, tessellation evaluation 4,
// compute 5. The translator numbers them vertex 0, tessellation control 1, tessellation evaluation 2, geometry 3, pixel 4, compute 5 (ShaderKind).

#include <vector>

#include "graphics/nvn_objects.h"
#include "graphics/shader_translate.h"
#include "graphics/vk_texture.h"
#include "system/aspect_ratio.h"

namespace ttyd {

inline constexpr u32 kNvnStages = 6;
constexpr ShaderKind kind_of_nvn_stage(u32 stage) {
    constexpr ShaderKind table[kNvnStages] = {ShaderKind::Vertex, ShaderKind::Pixel, ShaderKind::Geometry, ShaderKind::TessControl, ShaderKind::TessEval, ShaderKind::Compute};
    return table[stage];
}
constexpr u32 nvn_stage_of_kind(ShaderKind kind) {
    constexpr u32 table[kShaderKindCount] = {0, 3, 4, 2, 1, 5};
    return table[static_cast<u32>(kind)];
}

struct Target {
    NvnTexture* texture = nullptr;
    VkViewInfo view;
};

struct BufferRange {
    u64 address = 0, size = 0;
    bool bound = false;
    bool expired = false;  // distinguish a removed mapping from a slot the game never set
};

// Optional metadata recorded with a vertex c10 bind. The recorder can run
// after the game has released the model, so it only consumes copied values.
struct ShapeBinding {
    u64 owner = 0;
    u32 has_pose = 0;
    AspectFit fit = AspectFit::Original;
    ShapePose pose{};
};

// One shader stage's bindings: what BindUniformBuffer(s), BindStorageBuffer(s), BindTexture(s) and BindImage(s) set, and the stage the program put there.
struct StageBinding {
    BufferRange uniform[16];  // uniform buffer index i is constant bank c[3 + i]
    ShapeBinding shape;
    struct BatchBinding {
        u64 owner = 0;
        std::vector<u32> instances;
    } batch[2];  // c12 matrices and c13 parameters, indexed by visible instance
    BufferRange storage[16];  // storage buffer i is the 16-byte descriptor at c0[(base + i) * 16]
    u32 texture[64] = {};     // texture handle word i is at c2[0x20 + 8 i]
    u32 image[64] = {};       // image handle word i is at c2[0x120 + 8 i]
    u64 texture_bound = 0, image_bound = 0;  // bit i: index i has been bound
    const struct ShaderRow* shader = nullptr;  // the stage the bound program has for this slot (vk_shaders.h)
};

struct VertexAttribState {
    u32 stream = 0, format = 0, offset = 0;
};
struct VertexStreamState {
    u32 stride = 0, divisor = 0;
};

// What the commands since the start of the queue's life have set. Words are the state objects' own packed words (nvn_enums.h and the getters at sdk 0x45c430..0x45d5f0
// say what is in them); they are decoded when a draw needs them.
struct DrawState {
    StageBinding stage[kNvnStages];
    BufferRange vertex_buffer[32];
    // what the draw's push constants and the shader objects take, and the bindings that are not part of the render block below
    float alpha_ref = 0.0f;
    float point_size = 1.0f;
    float tess_inner[2] = {1.0f, 1.0f}, tess_outer[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    u64 texture_pool = 0, sampler_pool = 0;  // the NVNtexturePool and NVNsamplerPool objects (guest storage addresses)
    const struct ShaderRow* program[kNvnStages] = {};  // the stages bound by BindProgram, by NVN stage
    // Viewport 0 and scissor 0 have been set. They are the queue's state: a change of targets and a new submit leave them (sdk 0x47ace0 to 0x47b48c, nvnCommandBufferSetRenderTargets,
    // writes neither); a queue that has set none draws into the whole target (targets_set).
    bool viewport_set = false, scissor_set = false;
    // For the report (draws_with_a_kept_viewport_or_scissor, vk_draw.cpp): viewport 0 or scissor 0 was set before the targets now bound and does not cover exactly them, and their size.
    bool kept_viewport = false, kept_scissor = false;
    u32 target_width = 0, target_height = 0;
    // ---- the render block: every field emit_state (vk_draw.cpp) reads that is not a binding, in one run of memory, from `blend` to `patch_size`. emit_state keeps a copy of the block
    // it last recorded the dynamic state for, and a draw whose block is the same, with the same programs, primitive and targets, records none of it again. Nothing else may be put
    // between the two (the run is compared as bytes).
    // state objects
    u32 blend[8][2] = {};      // by blend target: the two words of the BlendState bound for it
    bool blend_set[8] = {};
    u32 channel_mask = 0xFFFFFFFFu;
    u32 color_state = 0x08030000u;  // the driver's default: logic op COPY, alpha test ALWAYS
    u32 depth_stencil[2] = {0x22, 0x11181118u};
    u32 polygon = 0x14;
    u32 multisample[6] = {};
    bool multisample_set = false;
    bool coverage_table_set = false;
    u8 coverage_table[16] = {};  // factors in sixteenths
    // viewports, scissors, depth range
    float viewport[16][4] = {};    // x, y, width, height
    DrawState() {
        for (auto& range : depth_range) range[1] = 1.0f;
        for (auto& swizzle : viewport_swizzle) swizzle = 0x6420;  // +X, +Y, +Z, +W
    }
    u16 viewport_swizzle[16];
    float depth_range[16][2] = {};  // near, far
    s32 scissor[16][4] = {};
    u32 viewport_count = 1;
    AspectFit viewport_fit = AspectFit::Original;  // included in the render block so a change of shape restores the normal viewport
    // the rest of the dynamic state
    float blend_color[4] = {};
    float line_width = 1.0f;
    float polygon_offset_factor = 0.0f, polygon_offset_units = 0.0f, polygon_offset_clamp = 0.0f;
    u32 stencil_ref[2] = {}, stencil_value_mask[2] = {0xFF, 0xFF}, stencil_write_mask[2] = {0xFF, 0xFF};  // front, back
    bool depth_bounds_enable = false;
    float depth_bounds[2] = {0.0f, 1.0f};
    bool depth_clamp = false, rasterizer_discard = false;
    bool conservative_raster = false;
    u32 subpixel_bias = 0;
    float conservative_dilate = 0.0f;  // pixels, as SetConservativeRasterDilate takes them
    bool primitive_restart = false;
    u32 primitive_restart_index = 0;
    u32 sample_mask = 0xFFFFFFFFu;
    u32 patch_size = 3;  // the last member of the render block
    // ---- the vertex input block, from `attrib` to `stream_count` (emit_state compares it on its own, with the vertex program)
    VertexAttribState attrib[32];
    u32 attrib_count = 0;
    VertexStreamState stream[32];
    u32 stream_count = 0;

    bool writes_color(u32 slot) const { return !rasterizer_discard && slot < 8 && ((channel_mask >> (4 * slot)) & 15) != 0; }
    bool writes_depth() const { return !rasterizer_discard && (depth_stencil[0] & 3) == 3; }
    bool writes_stencil() const {
        const auto changes = [&](u32 face) { return stencil_write_mask[face] && ((depth_stencil[1] >> (face ? 20 : 4)) & 0xfff) != 0x111; };
        return !rasterizer_discard && (depth_stencil[0] & 4) && (changes(0) || changes(1));
    }

    // SetRenderTargets, with targets of width by height of the game's texels.
    void targets_set(u32 width, u32 height) {
        target_width = width;
        target_height = height;
        const float w = static_cast<float>(width), h = static_cast<float>(height);
        const s32 right = static_cast<s32>(width), top = static_cast<s32>(height);
        if (!viewport_set) {
            viewport[0][0] = viewport[0][1] = 0.0f;
            viewport[0][2] = w;
            viewport[0][3] = h;
        }
        if (!scissor_set) {
            scissor[0][0] = scissor[0][1] = 0;
            scissor[0][2] = right;
            scissor[0][3] = top;
        }
        const float* v = viewport[0];
        const s32* s = scissor[0];
        kept_viewport = v[0] != 0.0f || v[1] != 0.0f || v[2] != w || v[3] != h;
        // (64-bit: "no scissor" is 2147483647 wide)
        kept_scissor = s[0] > 0 || s[1] > 0 || s64{s[0]} + s[2] < right || s64{s[1]} + s[3] < top;
    }
};
// Above the isolated colour and depth/stencil bits. A sampled, read-only depth
// plane can share the attachment with a writable stencil plane on maintenance7.
inline constexpr u32 kSampledDepth = 1u << 9;

struct RecordState {
    std::vector<Target> colors;
    Target depth;
    std::vector<NvnTexture*> storage_writes;
    std::vector<std::pair<VkBufferRange, u64>> storage_aliases;
    bool rendering = false;
    bool overlapping_targets = false;
    u32 attachment_writes = 0;  // possible writes in the open rendering scope
    u32 feedback = 0;  // isolated colour bits 0..7, isolated depth/stencil bit 8, or kSampledDepth
    RenderScale pass_scale;       // the internal resolution factor of the rendering scope's attachments (all attachments of a scope have one): N when they are scaled images, else 1; push constant word 7
    bool query_open = false;  // an occlusion query is active in the rendering scope (the samples-passed counter, vk_queue.cpp)
    u32 query_slot = 0;
    VkRect2D area{};
    u32 layers = 1;
    s32 scissor[4] = {0, 0, 0, 0};  // the first scissor, for the clears
    bool scissor_set = false;
    s32 viewport[4] = {0, 0, 0, 0};
    u64 deepest_seen = 0;
    u64 target_epoch = 0;  // counts the changes of the render targets (set_render_targets, the start of a submit): emit_state's samples and attachment count follow them
    DrawState draw;
};

}  // namespace ttyd
