// The commands a command buffer records (nvn_commands.cpp owns the buffer and its memory).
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

#include <cstring>
#include <utility>

#include "cpu/guest.h"
#include "graphics/capture.h"
#include "graphics/frame_rate.h"
#include "graphics/nvn_commands.h"
#include "graphics/nvn_internal.h"
#include "graphics/nvn_objects.h"
#include "graphics/vk_shaders.h"
#include "graphics/vk_state.h"
#include "system/aspect_ratio.h"

namespace ttyd {

// Decode the argument list once at compile time. Each command has a short,
// fixed sequence of operations, even when the lengths of arrays vary at run time.
template <size_t N>
struct CommandFormat {
    struct Argument { char kind; u32 words; };
    Argument args[N]{};
    u32 count = 0;

    consteval CommandFormat(const char (&spec)[N]) {
        for (u32 i = 0; spec[i];) {
            auto& arg = args[count++];
            arg.kind = spec[i++];
            while (spec[i] >= '0' && spec[i] <= '9') arg.words = arg.words * 10 + static_cast<u32>(spec[i++] - '0');
        }
    }
};

template <CommandFormat format, class F>
void each_argument(F&& visit) {
    [&]<size_t... I>(std::index_sequence<I...>) {
        (visit.template operator()<format.args[I].kind, format.args[I].words>(), ...);
    }(std::make_index_sequence<format.count>{});
}

// Writes one command. `spec` says how the registers become the command's words:
//   i  a 32-bit integer (from x1, x2, ... in order)    q  a 64-bit integer or pointer, kept as a value    f  a float (from v0, v1, ...)
//   pN a pointer whose N words are copied in           nN the same when it may be null: a presence word, then N words (zeros when null)
//   aN an array of N-word elements, as many as the last i said
//   d  a block of bytes the pointer points at, as many as the last q said, rounded up to whole words with zeros (UpdateUniformBuffer's data)
//   T  the SetRenderTargets block (colour textures, their views, the depth texture and its view; see below)
//   S  the command buffer's copy row stride and image stride (nvnCommandBufferSetCopyRowStride and SetCopyImageStride), two words, no register
// Two passes over the spec: the first counts the words (so one check makes room), the second writes.
template <CommandFormat format>
void record_command(Context& c, u32 opcode, u64 metadata = 0, std::span<const std::byte> extra = {}) {
    NvnCommandBuffer& cmd = *nvn_object_at<NvnCommandBuffer>(arg(c, 0));
    unsigned next_int = 1, next_fp = 0;
    const u32 extra_words = static_cast<u32>((extra.size() + sizeof(u32) - 1) / sizeof(u32));
    u32 total_words = 1 + (metadata ? 2 : 0) + extra_words, last_int = 0;
    u64 last_quad = 0;
    each_argument<format>([&]<char kind, u32 n> {
        switch (kind) {
            case 'i': last_int = arg32(c, next_int++); total_words += 1; break;
            case 'q': last_quad = arg(c, next_int++); total_words += 2; break;
            case 'd': ++next_int; total_words += static_cast<u32>((last_quad + 3) / 4); break;
            case 'f': ++next_fp; total_words += 1; break;
            case 'p': ++next_int; total_words += n; break;
            case 'n': ++next_int; total_words += n + 1; break;
            case 'a': ++next_int; total_words += n * last_int; break;
            case 'T': last_int = arg32(c, next_int); total_words += 1 + last_int * (2 + 5) + 2 + 5; next_int += 5; break;  // count, then per target: texture, view; depth: texture, view
            case 'S': total_words += 2; break;  // takes no register: the copy strides the command buffer holds now
            default: break;
        }
    });
    if (cmd.cursor + total_words > cmd.soft_end) nvn_grow_command_memory(c, cmd, total_words);
    u32* out = cmd.cursor;
    *out++ = command_header(total_words, opcode);
    next_int = 1;
    next_fp = 0;
    last_int = 0;
    last_quad = 0;
    auto copy_words = [&](u64 address, u32 words) {
        std::memcpy(out, reinterpret_cast<const void*>(address), u64{words} * 4);
        out += words;
    };
    auto copy_nullable = [&](u64 address, u32 words) {
        *out++ = address ? 1 : 0;
        if (address) copy_words(address, words);
        else {
            std::memset(out, 0, u64{words} * 4);
            out += words;
        }
    };
    each_argument<format>([&]<char kind, u32 n> {
        switch (kind) {
            case 'i': last_int = arg32(c, next_int++); *out++ = last_int; break;
            case 'q': { const u64 v = arg(c, next_int++); last_quad = v; *out++ = static_cast<u32>(v); *out++ = static_cast<u32>(v >> 32); break; }
            case 'd': {
                const u32 words = static_cast<u32>((last_quad + 3) / 4);
                const u64 address = arg(c, next_int++);
                if (words) {
                    out[words - 1] = 0;  // the bytes past the data's end in the last word
                    std::memcpy(out, reinterpret_cast<const void*>(address), last_quad);
                }
                out += words;
                break;
            }
            case 'f': *out++ = static_cast<u32>(c.v[next_fp++][0]); break;
            case 'p': copy_words(arg(c, next_int++), n); break;
            case 'n': copy_nullable(arg(c, next_int++), n); break;
            case 'a': copy_words(arg(c, next_int++), n * last_int); break;
            case 'T': {
                // SetRenderTargets(count, textures**, views**, depth, depthView): the texture pointers are kept as values, a view is 4 words
                // (its 16 bytes of state); views may be null as a whole or one by one.
                const u32 count = arg32(c, next_int++);
                const u64* textures = arg_ptr<const u64>(c, next_int++);
                const u64* views = arg_ptr<const u64>(c, next_int++);
                const u64 depth = arg(c, next_int++), depth_view = arg(c, next_int++);
                *out++ = count;
                for (u32 i = 0; i < count; ++i) {
                    *out++ = static_cast<u32>(textures[i]);
                    *out++ = static_cast<u32>(textures[i] >> 32);
                    copy_nullable(views ? views[i] : 0, 4);
                }
                *out++ = static_cast<u32>(depth);
                *out++ = static_cast<u32>(depth >> 32);
                copy_nullable(depth_view, 4);
                break;
            }
            case 'S': *out++ = cmd.copy_row_stride; *out++ = cmd.copy_image_stride; break;  // the strides are the command buffer's state when the copy is recorded
            default: break;
        }
    });
    // Keep the optional producer identity with the recorded bind through queue submission,
    // nested command buffers and command copies. The header includes these two words.
    if (metadata) {
        *out++ = static_cast<u32>(metadata);
        *out++ = static_cast<u32>(metadata >> 32);
    }
    if (!extra.empty()) {
        if (extra.size() % sizeof(u32)) out[extra_words - 1] = 0;
        std::memcpy(out, extra.data(), extra.size_bytes());
        out += extra_words;
    }
    cmd.cursor = out;
    ++cmd.commands_recorded;
}

// The opcode is given out when the program starts (static initialisation is single-threaded), so recording never touches the table.
#define NVN_COMMAND(name, spec)                                              \
    static const u32 nvn_opcode_##name = nvn_command_register(#name, spec);  \
    NVN_BITS(CommandBuffer##name) { record_command<spec>(c, nvn_opcode_##name); }

}  // namespace ttyd

using namespace ttyd;

NVN_COMMAND(Barrier, "i")
NVN_COMMAND(BindBlendState, "p2")
NVN_COMMAND(BindChannelMaskState, "p1")
NVN_COMMAND(BindCoverageModulationTable, "n16")  // sdk 0x471430, null disables the table
NVN_COMMAND(BindColorState, "p1")
NVN_COMMAND(BindDepthStencilState, "p2")
NVN_COMMAND(BindImage, "iiq")        // stage, index, image handle (sdk 0x46d020)
NVN_COMMAND(BindImages, "iiia2")     // stage, first, count, handles (sdk 0x46d270)
NVN_COMMAND(BindMultisampleState, "p6")
NVN_COMMAND(BindPolygonState, "p1")
static const u32 nvn_opcode_BindProgram = nvn_command_register("BindProgram", "qi");
NVN_FN(CommandBufferBindProgram) {
    record_command<"qi">(c, nvn_opcode_BindProgram);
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
NVN_BITS(CommandBufferBindUniformBuffer) {
    u64 owner = 0;
    if (arg32(c, 1) <= 1 && arg32(c, 2) == 7) owner = frame_rate_model_owner(c);
    std::span<const std::byte> extra;
    if (arg32(c, 1) == 0 && arg32(c, 2) == 7) {
        ShapeBinding shape{owner};
        shape.fit = aspect_ratio_shape_fit(c);
        shape.has_pose = owner && frame_rate_shape_binding(c, shape.owner, shape.pose);
        if (shape.has_pose || shape.fit != AspectFit::Original)
            return record_command<"iiqq">(c, nvn_opcode_BindUniformBuffer, 0, std::as_bytes(std::span(&shape, 1)));
    }
    if (arg32(c, 2) == 9 || arg32(c, 2) == 10) extra = std::as_bytes(frame_rate_instance_binding(c, owner));
    record_command<"iiqq">(c, nvn_opcode_BindUniformBuffer, owner, extra);
}
static const u32 nvn_opcode_BindUniformBuffers = nvn_command_register("BindUniformBuffers", "iiia4");
NVN_BITS(CommandBufferBindUniformBuffers) {
    const u32 first = arg32(c, 2);
    const bool binds_model = arg32(c, 1) <= 1 && first <= 7 && arg32(c, 3) > 7 - first;
    record_command<"iiia4">(c, nvn_opcode_BindUniformBuffers, binds_model ? frame_rate_model_owner(c) : 0);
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
NVN_COMMAND(Downsample, "qq")
NVN_COMMAND(DownsampleTextureView, "qn4qn4")  // sdk 0x44ef50..0x44ef60
NVN_COMMAND(DispatchCompute, "iii")  // group counts x, y, z (sdk 0x472380)
NVN_COMMAND(DispatchComputeIndirect, "q")  // sdk 0x472540
NVN_COMMAND(DrawArrays, "iii")
NVN_COMMAND(DrawArraysIndirect, "iq")  // sdk 0x46dc20
NVN_COMMAND(DrawArraysInstanced, "iiiii")
NVN_COMMAND(DrawElements, "iiiq")
NVN_COMMAND(DrawElementsBaseVertex, "iiiqi")
NVN_COMMAND(DrawElementsIndirect, "iiqq")  // sdk 0x46de10, index base then argument address
NVN_COMMAND(DrawElementsInstanced, "iiiqiii")
// sdk 0x46e030 and 0x46e440 share the record reader at 0x46e110.
// The final four arguments are the records, count address, maximum and byte stride.
NVN_COMMAND(MultiDrawArraysIndirectCount, "iqqii")
NVN_COMMAND(MultiDrawElementsIndirectCount, "iiqqqii")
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
NVN_COMMAND(ResolveDepthBuffer, "")  // sdk 0x471580, no source or destination arguments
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
NVN_COMMAND(SetViewportSwizzles, "iia4")
NVN_COMMAND(UpdateUniformBuffer, "qqqqd")
NVN_COMMAND(WaitSync, "q")

namespace ttyd {

void nvn_link_command_defs() {}

}  // namespace ttyd
