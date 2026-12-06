// The commands a command buffer records (nvn_commands.cpp has the buffer, the memory and the recording itself).
//
// Each NVN_COMMAND line gives the function and how its arguments are read from the registers and copied into the stream (the grammar
// is in record_command): i a 32-bit integer, q a 64-bit integer or pointer kept as a value, f a float, pN a pointer to N words copied in,
// nN the same when the pointer may be null (a presence word, then N words), aN an array of (the last i) elements of N words. Pointer
// arguments the game owns only for the call (state objects, colours, rectangles) are copied: the game may reuse its memory before
// the stream is submitted. Pointers to objects that outlive the call (a texture, a program, a pool, a sync) are kept as values.
//
// A signature here is the one the driver's own function reads its registers by (each was checked in the translated function, sdk 0x44-0x47 region).
// Commands the game has not used yet are not here: calling one stops the run with its name (nvn_proc_table.cpp), so a missing line is found
// the first time it matters.

#include "cpu/guest.h"
#include "graphics/capture.h"
#include "graphics/frame_rate.h"
#include "graphics/nvn_commands.h"
#include "graphics/nvn_internal.h"
#include "graphics/nvn_objects.h"
#include "graphics/vk_shaders.h"
#include "graphics/vk_state.h"

namespace ttyd {

namespace {

u64 phase_palette_owner(const Context& c, u64 gpu_address, u64 bytes) {
    const u64 skeleton = frame_rate_palette_skeleton(c);
    // The native palette constructor builds one 0x48-byte record per entry
    // in the skeleton's byte-sized buffer count at offset 10.
    if (!skeleton || ld<u8>(skeleton + 10) != 2 || !bytes || ld<u64>(skeleton + 0x48) != bytes) return 0;
    const u64 resource = ld<u64>(skeleton);
    if (!resource || 48u * (ld<u16>(resource + 0x3a) + ld<u16>(resource + 0x3c)) != bytes) return 0;
    const u64 records = ld<u64>(skeleton + 64);
    if (!records) return 0;
    const u64 first_storage = ld<u64>(records + 8), second_storage = ld<u64>(records + 0x48 + 8);
    if (!first_storage || !second_storage) return 0;
    const auto* first = nvn_object_at<NvnBuffer>(first_storage);
    const auto* second = nvn_object_at<NvnBuffer>(second_storage);
    if (!first || !second || first->size < bytes || second->size < bytes) return 0;
    const u64 a = first->pool->gpu_base + first->offset, b = second->pool->gpu_base + second->offset;
    if (a == b || (gpu_address != a && gpu_address != b)) return 0;
    // Both records outlive a step. Use creation IDs so a recycled skeleton or
    // buffer address has to establish a fresh anchor.
    return (u64{first->id} << 32) | second->id;
}

}  // namespace

// The opcode is given out when the program starts (static initialisation is single-threaded), so recording never touches the table.
#define NVN_COMMAND(name, spec)                                              \
    static const u32 nvn_opcode_##name = nvn_command_register(#name, spec);  \
    NVN_FN(CommandBuffer##name) { record_command(c, nvn_opcode_##name, spec); }

}  // namespace ttyd

using namespace ttyd;

NVN_COMMAND(Barrier, "i")
NVN_COMMAND(BindBlendState, "p2")
NVN_COMMAND(BindChannelMaskState, "p1")
NVN_COMMAND(BindColorState, "p1")
NVN_COMMAND(BindDepthStencilState, "p2")
NVN_COMMAND(BindImage, "iiq")        // stage, index, image handle (sdk 0x46d020)
NVN_COMMAND(BindImages, "iiia2")     // stage, first, count, handles (sdk 0x46d270)
NVN_COMMAND(BindMultisampleState, "p6")
NVN_COMMAND(BindPolygonState, "p1")
static const u32 nvn_opcode_BindProgram = nvn_command_register("BindProgram", "qi");
NVN_FN(CommandBufferBindProgram) {
    record_command(c, nvn_opcode_BindProgram, "qi");
    if (const u64 address = arg(c, 1); address && vk_shaders_loaded()) {
        const auto* program = nvn_object_at<NvnProgram>(address);
        if (!program) return;
        for (const auto& stage : program->stages)
            if (stage.row && (arg32(c, 2) & (1u << nvn_stage_of_kind(stage.row->kind)))) vk_shader_prefetch(*stage.row);
    }
}
NVN_COMMAND(BindStorageBuffer, "iiqq")
NVN_COMMAND(BindStorageBuffers, "iiia4")
NVN_COMMAND(BindTexture, "iiq")
NVN_COMMAND(BindTextures, "iiia2")
static const u32 nvn_opcode_BindUniformBuffer = nvn_command_register("BindUniformBuffer", "iiqq");
NVN_FN(CommandBufferBindUniformBuffer) {
    u64 owner = 0;
    if (arg32(c, 1) <= 1 && arg32(c, 2) == 7) owner = frame_rate_model_owner(c);
    if (arg32(c, 1) == 0 && arg32(c, 2) == 5) owner = phase_palette_owner(c, arg(c, 3), arg(c, 4));
    std::span<const std::byte> extra;
    ShapePose pose;
    if (owner && arg32(c, 1) == 0 && arg32(c, 2) == 7 && frame_rate_shape_binding(c, owner, pose))
        extra = std::as_bytes(std::span(&pose, 1));
    if (arg32(c, 2) == 9 || arg32(c, 2) == 10) extra = std::as_bytes(frame_rate_instance_binding(c, owner));
    record_command(c, nvn_opcode_BindUniformBuffer, "iiqq", owner, extra);
}
static const u32 nvn_opcode_BindUniformBuffers = nvn_command_register("BindUniformBuffers", "iiia4");
NVN_FN(CommandBufferBindUniformBuffers) {
    const u32 first = arg32(c, 2);
    const bool binds_model = arg32(c, 1) <= 1 && first <= 7 && arg32(c, 3) > 7 - first;
    record_command(c, nvn_opcode_BindUniformBuffers, "iiia4", binds_model ? frame_rate_model_owner(c) : 0);
}
NVN_COMMAND(BindVertexAttribState, "ia1")
NVN_COMMAND(BindVertexBuffer, "iqq")
NVN_COMMAND(BindVertexBuffers, "iia4")
NVN_COMMAND(BindVertexStreamState, "ia2")
NVN_COMMAND(CallCommands, "ia2")  // count, then the nested handles (walked at submit: nvn_commands.cpp)
NVN_COMMAND(ClearBuffer, "qqi")
NVN_COMMAND(ClearColor, "ip4i")
NVN_COMMAND(ClearColori, "ip4i")
NVN_COMMAND(ClearColorui, "ip4i")
NVN_COMMAND(ClearDepthStencil, "fiii")
NVN_COMMAND(ClearTexture, "qn4p6p4i")
NVN_COMMAND(ClearTexturei, "qn4p6p4i")
NVN_COMMAND(ClearTextureui, "qn4p6p4i")
NVN_COMMAND(CopyBufferToBuffer, "qqq")
NVN_COMMAND(CopyBufferToTexture, "qqn4p6iS")  // source address, texture, view, region, flags, then the row and image strides (record-time state)
NVN_COMMAND(CopyTextureToBuffer, "qn4p6qiS")  // texture, view, region, destination address, flags, then the strides
NVN_COMMAND(CopyTextureToTexture, "qn4p6qn4p6i")
NVN_COMMAND(DiscardColor, "i")
NVN_COMMAND(DiscardDepthStencil, "")
NVN_COMMAND(DispatchCompute, "iii")  // group counts x, y, z (sdk 0x472380)
NVN_COMMAND(DrawArrays, "iii")
NVN_COMMAND(DrawArraysInstanced, "iiiii")
NVN_COMMAND(DrawElements, "iiiq")
NVN_COMMAND(DrawElementsBaseVertex, "iiiqi")
NVN_COMMAND(DrawElementsInstanced, "iiiqiii")
NVN_COMMAND(FenceSync, "qii")
NVN_COMMAND(ReportCounter, "iq")
NVN_COMMAND(ReportValue, "iq")
NVN_COMMAND(ResetCounter, "i")
NVN_COMMAND(SetAlphaRef, "f")
NVN_COMMAND(SetBlendColor, "p4")
NVN_COMMAND(SetConservativeRasterDilate, "f")
NVN_COMMAND(SetConservativeRasterEnable, "i")
NVN_COMMAND(SetDepthBounds, "iff")
NVN_COMMAND(SetDepthClamp, "i")
NVN_COMMAND(SetDepthRange, "ff")
NVN_COMMAND(SetDepthRanges, "iia2")
NVN_COMMAND(SetInnerTessellationLevels, "p2")  // the two floats (sdk 0x46f8c0: a pointer, 8 bytes after the header)
NVN_COMMAND(SetOuterTessellationLevels, "p4")  // the four floats (sdk 0x46f930)
NVN_COMMAND(SetPatchSize, "i")                  // sdk 0x46f860
NVN_COMMAND(SetLineWidth, "f")
NVN_COMMAND(SetPointSize, "f")
NVN_COMMAND(SetPolygonOffsetClamp, "fff")
NVN_COMMAND(SetPrimitiveRestart, "ii")
NVN_COMMAND(SetRasterizerDiscard, "i")
NVN_COMMAND(SetRenderTargets, "T")
NVN_COMMAND(SetSampleMask, "i")
NVN_COMMAND(SetSamplerPool, "q")
NVN_COMMAND(SetShaderScratchMemory, "qqq")
NVN_COMMAND(SetScissor, "iiii")
NVN_COMMAND(SetScissors, "iia4")
NVN_COMMAND(SetStencilMask, "ii")
NVN_COMMAND(SetSubpixelPrecisionBias, "ii")
NVN_COMMAND(SetStencilRef, "ii")
NVN_COMMAND(SetStencilValueMask, "ii")
NVN_COMMAND(SetTexturePool, "q")
NVN_COMMAND(SetViewport, "iiii")
NVN_COMMAND(SetViewports, "iia4")
NVN_COMMAND(UpdateUniformBuffer, "qqqqd")
NVN_COMMAND(WaitSync, "q")

namespace ttyd {

void nvn_link_command_defs() {}

}  // namespace ttyd
