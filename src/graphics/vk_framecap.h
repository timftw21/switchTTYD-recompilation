#pragma once
// The frame capture (DESIGN.txt sections 4 and 8): F9 in ttyd, `ttyd-tool run --frame-capture <present>` in a headless run. One frame of the game, taken apart so that a wrong
// pixel can be traced to the command, the shaders and the state that made it.
//
// While the frame is recorded, every command that writes an image (draw, clear, clear of a texture, copy into a texture, dispatch with storage images) is followed, on the GPU, by
// a diff of what it can have written (the colour targets of a draw within its scissor and viewport; depth targets, copies and dispatch images whole) against a copy of the image as it
// was (src/graphics/shaders/capture_diff.comp): the texels that changed are owned by that command, and the command's slot counts them, their box, the NaNs it brought in and the probed
// texel's new value. Only the results come back to the CPU: each written image once at the start of its first write (the initial preview) and once at the end of the frame, with its
// owners, and a few words per command. Draws and dispatches are bracketed by a pipeline-statistics query (vertices, primitives in and after clipping, fragment and compute invocations) and two timestamps,
// and each draw's uniform buffers are read back. A ring of transfer buffers feeds a temporary file. Once those transfers complete, a worker encodes the images a row at a time.
//
// The bundle, data/local/debug/frame-<date>-<time>-p<present>/:
//   summary.txt          the frame command by command, the images, the problems found (ranked) and the history of the probed pixel
//   capture.json         everything summary.txt says and more: each command's full state (shaders, targets, blend, depth, stencil, raster, viewport, scissor, vertex input, every
//                        texture with its view and sampler, images, uniform buffers with their first 256 bytes, storage buffers), its statistics, GPU time and the texels it
//                        changed in each image
//   frame.png            the presented picture
//   images/<name>.png             each written image at the end of the frame (preview: texel.h's rule), and <name>-initial.png before the frame's first write to it
//   images/<name>-owner.png       which command last changed each texel (a colour per command; black: unchanged in the frame)
//   images/<name>.raw.png, <name>-owner.raw.png   lossless: the stored bytes of each texel and the owner (16 bits, little endian) for `ttyd-tool frame --pixel`
//   sampled/<name>.png            end-of-frame previews of exposed levels, layers and volume slices within the readback budget
// Images are stored top row first, as the picture shows them (memory row 0 is the bottom of the picture with NVN's default lower-left origin).
//
// The probe: the pixel under the mouse when F9 was pressed (the centre otherwise), followed through every image that is the size of the picture or a scale of it (in the window's own
// textures, which are wider than a 16:9 picture, the part the window shows: `picture` in capture.json): its value after each command that changed it, and the chain of commands that made it (the owner of the pixel in the picture, the images that command sampled which the frame wrote, their owners, ...).

#include <string>
#include <vector>

#include "common/file.h"
#include "common/json.h"
#include "graphics/vk_queue.h"
#include "graphics/vk_texture.h"

namespace ttyd {

struct FrameCaptureRequest {
    fs::path root;                    // data/local/debug: the bundle goes into a new folder there
    u64 present = 0;                  // 0: the next frame; else the present whose work is captured (the frame `--screenshots <present>` shows)
    double probe_u = -1, probe_v = -1;  // the probed pixel as a fraction of the picture (top-left origin); negative: the centre
    bool deep = false;                // also a preview of the region each command changed (draws/ folder)
    bool vertices = false;            // also the first 256 bytes of each draw's vertex streams and index buffer, in the command's uniform_buffers list as "vertex stream N" and "index buffer" (run --frame-capture-vertices)
    std::string trigger;              // "F9", "run --frame-capture", "script"
    std::string context;              // what the player's side knows (window, display, settings), as text lines
};
// Asks for a capture (any thread). False with the reason when one is already under way or the GPU cannot be read back.
void vk_framecap_init();
bool vk_framecap_request(const FrameCaptureRequest& request, std::string& why);
// "" when idle, else "waiting for the frame", "recording", "writing 12 of 40", "saved <dir>" (8 s), "failed: <why>".
std::string vk_framecap_status();
void vk_framecap_first_submit(VkQueueData& queue);
void vk_framecap_submitting(VkQueueData& queue);
u64 vk_framecap_completed_present();
bool vk_framecap_busy();       // recording or writing (the run slows down for it: no hang, boot.cpp). Not armed: a run that waits for its capture's present can hang like any other
bool vk_framecap_recording();  // the commands being recorded belong to the captured frame (the recording thread)
bool vk_framecap_vertex_heads();  // the capture being recorded asked for the vertex and index buffer heads (FrameCaptureRequest::vertices)

// ---- the hooks (the recording thread, under the submit lock) ------------------------------------------------------------------------------

// vk_present, first thing: starts the capture at the present before the captured frame and ends it at the frame's own present.
void vk_framecap_present(Context& c, VkQueueData& queue, NvnWindow& window, u32 index, u64 frame, const u32* crop);  // the crop of this present (the game's texels)
enum class FcCommand : u8 { Draw, ClearColor, ClearDepthStencil, ClearTexture, CopyToTexture, CopyOther, Dispatch, Update };
// Around each command that does GPU work (vk_command): `color_index` is the target a colour clear clears.
void vk_framecap_command_begin(VkQueueData& queue, FcCommand kind, const char* name, u32 color_index, u32 clear_mask);
void vk_framecap_command_end(VkQueueData& queue);
// The command being recorded writes this image (a dispatch's storage image, the destination of a clear or a copy): called before the work is recorded, outside a rendering scope.
void vk_framecap_writes(VkQueueData& queue, NvnTexture& texture, const VkViewInfo& view);
// The draw's or dispatch's state (a JSON object, vk_draw.cpp), the uniform buffer ranges to read back and the textures it samples.
struct FcUniform {
    std::string label;  // "vertex c3", ...
    VkBuffer buffer = VK_NULL_HANDLE;
    u64 offset = 0, size = 0, address = 0;
    GpuUse* use = nullptr;
};
void vk_framecap_detail(std::string json, std::vector<FcUniform> uniforms);
void vk_framecap_separate_attachment(NvnTexture& texture, const VkViewInfo& view);
void vk_framecap_sampled(NvnTexture& texture, const VkViewInfo& view);
// Around vkCmdDraw* and vkCmdDispatch: a pipeline-statistics query and the timestamps (inside or outside a rendering scope).
void vk_framecap_query_begin(VkCommandBuffer cb);
void vk_framecap_query_end(VkCommandBuffer cb);
// SetRenderTargets: a new pass.
void vk_framecap_targets_set(VkQueueData& queue);

// The run is ending: waits up to `seconds` for a capture being written.
void vk_framecap_finish(double seconds);
void vk_framecap_report(JsonWriter& json);

}  // namespace ttyd
