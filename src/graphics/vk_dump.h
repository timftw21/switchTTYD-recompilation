#pragma once
// run --dump-targets <present>: a diagnostic (off by default) that writes, for the work of one present, every image a pass wrote (DESIGN.txt section 4, step 4 M4f).
//
// After each rendering scope (the render targets it drew into, colour and depth), each clear and copy of a texture, and each dispatch (the storage images bound), the image is copied
// to a host buffer in the same command buffer and handed, once the GPU has passed it, to the completion thread, which writes
//   data/local/runs/latest/targets/p<present>-<seq>-<what>-t<texture>-f<format>.png   a preview, and
//   data/local/runs/latest/targets/targets.json                                         per-channel min, max and mean of the stored values and the draws that came before it.
// The preview: 8-bit and 10-bit normalized and sRGB formats show the stored values as they are (an sRGB image is not decoded); float formats are shown as v / (1 + v) with negative
// values 0 (so 0 is black, 1 is mid grey, 10 is 91 %, anything past 1000 is white and a NaN is magenta); depth is shown as the stored depth; integers as value / 255. The preview is flipped
// vertically when the window origin is the lower left, as the screenshots are.
//
// A present's work is what is recorded after the previous present: "present 300" is the frame the game shows with `--screenshots 300`.

#include <string>
#include <vector>

#include "common/file.h"
#include "common/json.h"
#include "graphics/vk_queue.h"
#include "graphics/vk_texture.h"

namespace ttyd {

void vk_dump_start(u32 present, const fs::path& directory);
// The commands being recorded belong to the dumped present.
bool vk_dump_recording();
// vk_present: `frame` has been presented (it ends the dumped frame, and starts it for the one before).
void vk_dump_note_present(u64 frame);
// The draws and dispatches since the last dump, named by their stages and the textures they read (JSON text), kept for the next dump.
void vk_dump_note_draw(const std::string& json_text);
// Records the copy of one subresource of `texture` into the queue's open command buffer (no rendering scope may be active) and the action that writes it out.
// `level` and `layer` (when not ~0) name the subresource instead of the view's first.
void vk_dump_image(VkQueueData& queue, NvnTexture& texture, const VkViewInfo& view, const char* what, u32 level = ~0u, u32 layer = ~0u);
// The number of draws executed since the first dump (the "draws_before" of an entry).
u64 vk_dump_draw_ordinal();
// The first `bytes` of a buffer range (a uniform buffer a draw binds), read back as 32-bit words and listed under `label` in targets.json as hex and as the float the word would be.
void vk_dump_buffer(VkQueueData& queue, VkBuffer buffer, u64 offset, u64 bytes, const std::string& label);
// A texture a draw of the dumped present samples: written out once at the end of the present (level 0 and the last level, up to six layers) by vk_dump_sampled_flush.
void vk_dump_note_sampled(NvnTexture& texture);
void vk_dump_sampled_flush(VkQueueData& queue);
// Called between commands: when many copies are waiting for the GPU, ends the command buffer and waits for the writer to catch up.
void vk_dump_throttle(VkQueueData& queue);
// After the queues have drained: writes targets.json.
void vk_dump_finish();
void vk_dump_report(JsonWriter& json);

}  // namespace ttyd
