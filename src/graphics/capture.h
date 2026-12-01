#pragma once
// The capture back end's frame summary (DESIGN.txt section 8): what the game did between two presents, written when it presents.
//
// data/local/captures/latest/frame-NNNNNN.json (NNNNNN counts presents from 1): the objects created, the memory pools, textures and
// programs (those created since the last frame; the object counts say how many are alive), the commands submitted (counts by kind, draws, the
// render targets of each pass), the syncs and the present itself. With
// --capture full each frame also gets frame-NNNNNN.cap beside it: the submitted command streams and the memory they reference, in the
// format described below (a header and chunks) so that step 4 can replay a frame offline.
//
//   frame-NNNNNN.cap
//     header   char magic[8] = "TTYDCAP1"; u32 version = 1; u32 flags = 0; u64 frame; u64 chunk_count (patched when the file closes)
//     chunk    u32 kind; u32 size; u64 arg0; u64 arg1; u8 data[size] padded to 8 bytes
//     kinds    1 POOL     arg0 = gpu base, arg1 = size; data = {u64 guest address; u32 flags; u32 id}: a memory pool
//              2 STREAM   arg0 = submit index in the frame, arg1 = queue id; data = the command words (our encoding, nvn_commands.h). The
//                         streams of a submit are flat: a CallCommands is left out and the recordings it names follow in its place, in order
//              3 MEMORY   arg0 = gpu address, arg1 = guest address; data = the bytes a command stream references (buffers)
//              4 TEXTURE  arg0 = gpu address, arg1 = id; data = {u32 target, format, width, height, depth, levels, samples, flags; u64 size}
//              5 SKIPPED  arg0 = gpu address, arg1 = size: a referenced range left out (over the per-frame budget or not CPU-visible)
// Bounded: a frame's MEMORY chunks stop at 16 MiB (the rest become SKIPPED chunks) and a run's captures at 200 MiB.

#include <map>
#include <string>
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
    u64 syncs_signalled = 0;
    u64 referenced_bytes = 0, skipped_bytes = 0;
};

void capture_start(const NvnOptions& options);
FrameStats& capture_stats();  // the current frame's counters, for the command walk (one thread at a time: a submit holds the queue lock)
// Writes the summary (and the .cap file) of the frame that just presented, then starts the next; with CaptureMode::Off it only counts the present. Returns the frame number.
u64 capture_present(u64 window_storage, u32 texture_index, u32 interval, u64 texture_id);
// A run that ends before its first present writes frame-000000.json: the same summary of what the game did until then.
void capture_snapshot();
// The full-capture side of a submit: the stream and the memory ranges it referenced.
void capture_stream(u64 queue_id, const u32* words, u64 count);
void capture_reference(u64 gpu_address, u64 size);
bool capture_full();
// False in CaptureMode::Off (play, run --capture off): no frame summaries are built and the walk over the command streams counts nothing; the presents are still numbered (capture_present).
bool capture_counting();
u64 capture_frames();
void capture_report(JsonWriter& json);

}  // namespace ttyd
