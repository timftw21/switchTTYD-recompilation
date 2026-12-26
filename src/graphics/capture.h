#pragma once
// The capture back end's frame summary (DESIGN.txt section 8): what the game did between two presents, written when it presents.
//
// data/local/captures/latest/frame-NNNNNN.json (NNNNNN counts presents from 1): the objects created, the memory pools, textures and
// programs (those created since the last frame; the object counts say how many are alive), the commands submitted (counts by kind, draws, the
// render targets of each pass), the syncs and the present itself.
// --capture full adds the flat command streams, descriptor registrations and submission-time snapshots of their CPU-visible inputs.
// A replay needs the omitted ranges (including GPU-only data) from earlier work. The frame summary lists omissions.
//
//   frame-NNNNNN.cap
//     header   char magic[8] = "TTYDCAP1"; u32 version = 1; u32 flags = 0; u64 frame; u64 chunk_count (patched when the file closes)
//     chunk    u32 kind; u32 size; u64 arg0; u64 arg1; u8 data[size] padded to 8 bytes
//     kinds    1 POOL     arg0 = gpu base, arg1 = size; data = {u64 guest address; u32 flags; u32 id}: a memory pool
//              2 STREAM   arg0 = submit index in the frame, arg1 = queue id; data = the command words (our encoding, nvn_commands.h). The
//                         streams of a submit are flat: a CallCommands is left out and the recordings it names follow in its place, in order
//              3 MEMORY   arg0 = gpu address, arg1 = guest address; data = the bytes a command stream references (buffers)
//              4 TEXTURE  arg0 = gpu address, arg1 = id; data = {u32 target, format, width, height, depth, levels, samples, flags; u64 size}
//              5 SKIPPED  arg0 = gpu address, arg1 = size: a referenced range left out (over budget, GPU-only or pending a GPU write)
//              6 SUBMIT   arg0 = submit index, arg1 = queue id. All following input chunks apply to that submit up to the next SUBMIT.
//              7 VIEW     arg0 = texture pool storage, arg1 = descriptor index. Data is u64 object, u64 texture id and 48 bytes of registration state.
//              8 SAMPLER  as VIEW, using the sampler pool and sampler state.
//              9 LAYOUT   arg0 = texture storage, arg1 = id. Data is u32 stride, block shape, depth/stencil mode and four swizzles.
//             10 PROGRAM  arg0 = program storage, arg1 = NVN stage. Shader index hash as text, in binding order. Empty for an unbound stage.
// Bounded: a frame's MEMORY chunks stop at 16 MiB (the rest become SKIPPED chunks) and a run's captures at 200 MiB.

#include <map>
#include <string>
#include <string_view>
#include <vector>

#include "common/bytes.h"
#include "graphics/nvn.h"

namespace ttyd {

// One render pass: the commands between two nvnCommandBufferSetRenderTargets, with what they drew into.
struct CapturePass {
    std::vector<u32> color_textures;  // texture ids (0: none) of the bound colour targets
    u32 depth_texture = 0;
    u32 draws = 0, clears = 0, dispatches = 0, copies = 0;
};

// What the walk over a frame's submitted command streams counts. Reset after each present.
struct FrameStats {
    u64 submits = 0, command_buffers = 0, command_words = 0;
    std::vector<u64> by_opcode;           // commands by opcode (nvn_commands.cpp names them)
    u64 draws = 0, clears = 0, dispatches = 0, copies = 0, fences = 0, waits = 0, reports = 0;
    std::vector<CapturePass> passes;
    u64 referenced_bytes = 0, skipped_bytes = 0;
};

void capture_start(const NvnOptions& options);
FrameStats& capture_stats();  // the current frame's counters, for the command walk (one thread at a time: a submit holds the queue lock)
// Writes the summary (and the .cap file) of the frame that just presented, then starts the next; with CaptureMode::Off it only counts the present. Returns the frame number.
u64 capture_present(u64 window_storage, u32 texture_index, u32 interval, u64 texture_id);
// A run that ends before its first present writes frame-000000.json: the same summary of what the game did until then.
void capture_snapshot();
// The full-capture side of a submit: the stream and the memory ranges it referenced.
struct NvnDescriptorPool;
struct VkQueueData;
bool capture_pool_needed(const NvnDescriptorPool& pool, u64 generation);
void capture_gpu_write(VkQueueData& queue, u64 address, u64 size);
void capture_submit(u64 queue_id);
void capture_signal();
void capture_program(u64 storage, u32 stage, std::string_view hash);
void capture_descriptor(const NvnDescriptorPool& pool, u32 index, bool sampler);
std::string capture_error();
void capture_stream(u64 queue_id, const u32* words, u64 count);
void capture_reference(u64 gpu_address, u64 size);
bool capture_full();
// False in CaptureMode::Off (play, run --capture off): no frame summaries are built and the walk over the command streams counts nothing; the presents are still numbered (capture_present).
bool capture_counting();
u64 capture_frames();
void capture_report(JsonWriter& json);

}  // namespace ttyd
