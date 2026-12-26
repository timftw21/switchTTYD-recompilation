#pragma once
// run --texture-survey <presents>: a diagnostic (off by default) that records which textures the GPU writes and how every texture is used, so that a change of how the back end
// stores some of them (a render target made larger than the NVN texture says, for an internal resolution) can be designed from facts. It only observes: no command, image or
// descriptor changes, and a run without the option pays one load of a flag per hook.
//
// What is recorded
//  - Over the whole run, per texture (NVN texture id, the debug id the game can ask for): its builder's fields (target, format, size, levels, samples, the raw flags), whether its
//    pool is CPU-visible, the textures that share its VkImage, the use that touched it first (and at which present), and the number of uses of each kind (SurveyUse).
//  - In each window of presents (the argument: `1180-1183,1500` is two windows), the same counts again, and the distinct commands of the window: every draw and dispatch by its
//    signature (stages, render targets, viewport and scissor, the state that matters for a larger target, the textures and images each stage binds by slot, the draw count) with
//    how many times it ran, and every clear, copy, readback and upload by its textures and regions.
//  - A present's work is what is recorded after the previous present, as for --dump-targets: "present 1180" is the frame --screenshots 1180 shows.
// Which instruction of a stage reads a bound texture (TEX or TLD, a size query, a store) is a static fact of the stage: `ttyd-tool shader --usage` reads the survey file and joins
// it with the stages' code (shader_usage.h).
//
// The file is data/local/runs/latest/texture-survey.json, written when the run ends; the run report has a `texture_survey` section with its path and totals.

#include <string>
#include <vector>

#include "common/file.h"
#include "common/json.h"
#include "graphics/nvn_objects.h"
#include "graphics/shader_translate.h"
#include "graphics/vk_texture.h"

namespace ttyd {

struct VkQueueData;
struct ShaderRow;

// What a use of a texture is. The counts of each are in the file by name (survey_use_name).
enum class SurveyUse : u8 {
    ColorTarget,    // a colour attachment of a draw
    DepthTarget,    // the depth-stencil attachment of a draw
    ClearColor,     // nvnCommandBufferClearColor into an attachment
    ClearDepth,     // nvnCommandBufferClearDepthStencil into the depth attachment
    ClearTexture,   // nvnCommandBufferClearTexture
    DispatchImage,  // an image (storage) handle bound to a dispatch's stage and used by it
    DrawImage,      // an image handle bound to a draw's stage and used by it
    SampledDraw,    // a texture handle bound to a draw's stage and used by it (bindless handles are not seen)
    SampledDispatch,
    CopySource,     // CopyTextureToTexture source
    CopyDest,       // CopyTextureToTexture destination
    BufferToTexture,  // CopyBufferToTexture destination (a GPU upload from a buffer)
    TextureToBuffer,  // CopyTextureToBuffer source (a GPU readback into a buffer)
    CpuReadTexels,    // nvnTextureReadTexels and the other CPU reads of the texels
    CpuWriteTexels,   // nvnTextureWriteTexels
    MemoryUpload,     // the back end uploaded the texture's pool memory into its image (the CPU, or an earlier GPU buffer write, changed it)
    PresentSource,    // the window texture presented
    Count
};
const char* survey_use_name(SurveyUse use);

// One texture a stage of a draw or dispatch names: by slot (bank 2 byte 0x20 + 8 slot for a texture, 0x120 + 8 slot for an image) and by the id of its descriptor.
struct SurveyBinding {
    ShaderKind stage = ShaderKind::Pixel;
    u32 slot = 0;
    bool image = false;
    u32 descriptor = 0;
    NvnTexture* texture = nullptr;
    VkViewInfo view;  // the view the descriptor was registered with
};
// A stage of the command, as a hash of its code and the facts of the static interface a join needs.
struct SurveyStage {
    ShaderKind kind = ShaderKind::Vertex;
    std::string hash;
    bool bindless = false;      // a texture instruction takes a handle from a register: the whole pools are made available (vk_draw.cpp bind_pools)
    bool c2_indirect = false;   // the stage reads bank 2 with a register offset: every bound handle may be used
};
struct SurveyCommand {
    bool dispatch = false;
    u32 groups[3] = {};
    std::vector<SurveyStage> stages;
    std::vector<SurveyBinding> bindings;
    // draw state (the state that depends on the size of a target)
    u32 mode = 0;
    u32 count = 0, instances = 1, base_instance = 0;
    s32 base_vertex = 0;
    u32 channel_mask = 0;
    bool writes_depth = false, writes_stencil = false;
    bool indexed = false;
    float viewport[4] = {}, depth_range[2] = {};
    s32 scissor[4] = {};
    bool viewport_set = false, scissor_set = false;
    u32 viewport_count = 1;
    float line_width = 1, point_size = 1;
    float polygon_offset_factor = 0, polygon_offset_units = 0, polygon_offset_clamp = 0;
    u32 polygon_word = 0;      // the polygon state word (cull, front face, mode, offset enables in bits 15 to 18)
    u32 depth_stencil0 = 0;    // depth test, write, stencil test, compare
    bool multisample_set = false;
    u32 blend_enables = 0;
    bool primitive_restart = false;
};

extern bool g_vk_survey_on;
inline bool vk_survey_on() { return g_vk_survey_on; }  // a plain flag: one load a hook
// Called once before the run: the windows (inclusive present ranges) and the file to write.
void vk_survey_start(const std::vector<std::pair<u32, u32>>& windows, const fs::path& file);
// vk_present: `frame` has been presented: the window texture it flipped and the crop (x, y, width, height of the picture inside it) the window had.
void vk_survey_note_present(u64 frame, NvnTexture* window_texture, const u32 crop[4]);
// A command's render targets and its bindings (vk_draw.cpp builds the SurveyCommand). The queue's recorded targets are read from it.
void vk_survey_command(VkQueueData& queue, const SurveyCommand& command);
// A use of a texture that carries no more than the texture and a region ("level x y w h" in `region`, may be empty) (vk_queue.cpp, vk_texture.cpp, nvn_texture.cpp).
void vk_survey_use(const NvnTexture& texture, SurveyUse use, const std::string& detail = {});
// A CopyTextureToTexture: both textures, with the views and regions in `detail`.
void vk_survey_copy(const NvnTexture& source, const NvnTexture& dest, const std::string& detail);
// A clear into an attachment of the open render targets: the rectangle is the scissor's clamped to the area.
void vk_survey_clear(const NvnTexture& texture, SurveyUse use, const VkViewInfo& view, s32 x, s32 y, u32 width, u32 height, u32 mask);
// After the queues drained: writes the file. The report section says where.
void vk_survey_finish();
void vk_survey_report(JsonWriter& json);

}  // namespace ttyd
