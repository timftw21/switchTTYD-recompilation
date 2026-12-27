#pragma once
// Draws, dispatches and the state they are made from (DESIGN.txt section 4, step 4 M4): the state commands a queue's submit walks (Bind*, Set*) are recorded into the queue's
// DrawState (vk_state.h), and a draw or a dispatch turns it into shader objects, descriptors, dynamic state and one Vulkan draw.

#include <atomic>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

#include "graphics/vk_queue.h"

namespace ttyd {

struct NvnOptions;
struct ShaderRow;
bool vk_draw_samples_target(VkQueueData& q, const ShaderRow& pixel);

// Records what a state command sets (BindProgram, BindUniformBuffer, BindTexture, SetViewport, BindBlendState and the rest).
void vk_state_command(Context& c, VkQueueData& q, u32 opcode, std::string_view name, const u32* at, u32 words);
// A Draw* command (DrawArrays, DrawElementsInstanced, ...).
void vk_draw_command(Context& c, VkQueueData& q, u32 opcode, std::string_view name, const u32* at, u32 words);
void vk_dispatch_command(Context& c, VkQueueData& q, const u32* at, bool indirect);
// SetRenderTargets: a queue that has set no viewport or scissor yet draws into the whole target; one that has keeps them.
void vk_draw_render_targets_set(VkQueueData& q);
void vk_draw_init();
bool vk_draw_check_primitives();
void vk_draw_check_raster(VkQueueData& q);
void vk_draw_end_rendering(VkQueueData& q);
// Configure a standalone triangle writing one color or depth/stencil
// attachment. The next game draw rebinds its state.
void vk_draw_attachment_state(VkQueueData& q, VkRect2D rect, VkSampleCountFlagBits samples, VkImageAspectFlags aspects, u32 mask, u32 reference);
// A command buffer of the queue's ring is opened again: what it held (descriptor sets, the driver banks' memory) is free.
void vk_draw_slot_reset(VkQueueData& q, u32 slot);
// Forgets the dynamic state, shader objects and vertex buffers a draw last recorded into the queue's command buffer (vk_draw.cpp keeps them to skip a call that would record what the
// command buffer holds). Called whenever a command buffer begins (vk_queue_cb), and by any code that records one of those into a game queue's command buffer other than emit_state and
// vk_draw_command, including the masked attachment clear.
void vk_draw_state_invalidate(VkQueueData& q);
// True when the open command buffer has no room for the per-stage descriptor sets and driver banks of one more draw or dispatch (2,048 sets, 8 MiB of banks per command
// buffer): the caller submits it first, and the command goes into a new one.
bool vk_draw_slot_full(VkQueueData& q);
void vk_draw_queue_create(VkQueueData& q);
// Snapshot the particle streams read by this rendering scope before a later update overwrites them.
void vk_draw_save_particles(VkQueueData& q);
void vk_draw_queue_destroy(VkQueueData& q);
// run --check-recording (a diagnostic): the shortcuts of the recording (the driver banks' bytes kept by what they were made from, the dynamic state a draw skips because the command buffer holds it,
// the texture and sampler resolutions kept by the entry's sequence number, the bindless walk's kept pointers, the texture views decoded without the driver's getters) are each checked against the
// work they replace, at every draw, and a difference stops the run naming it. The report's vulkan_backend.draws.recording_check counts the agreements.
extern bool g_vk_recording_check;
inline bool vk_recording_check() { return g_vk_recording_check; }
void vk_draw_start(const NvnOptions& options);
void vk_draw_discard_views(const std::unordered_set<VkImageView>& views);
// The anisotropic-filtering enhancement (settings enhancements.anisotropic_filtering, `run --anisotropic-filtering`; the rule is nvn::effective_anisotropy in nvn_enums.h): the level in
// effect, 0 for the game's own anisotropy everywhere, else 2 to 16 (the setting offers 2, 4, 8 and 16; 1 means 0). It is one atomic for the whole process, set at the start from
// NvnOptions::anisotropic_filtering and by ttyd's play host (from its own thread) whenever the settings change, and it applies at once: the next draw that binds a sampler made at
// another level writes the sampler it should have into its slot, after the GPU is past the old one's last use. Safe from any thread.
void vk_set_anisotropic_filtering(u32 level);
u32 vk_anisotropic_filtering();
// The run report's anisotropic_filtering object (vulkan_backend): the level, the device's limit, the sampler states and how many qualified and were raised, the game's own values.
void vk_anisotropic_filtering_report(JsonWriter& json);
// The back end's own compute passes (texture uploads, the masked clear, the frame capture's diff) push constants with layouts of their own into the game's command buffer, and Vulkan
// does not keep the draws' push constants across a push with a layout that is not compatible: the next draw pushes its own again even when they are what it pushed last.
extern std::atomic<u64> g_vk_foreign_pushes;
inline void vk_draw_foreign_push() { g_vk_foreign_pushes.fetch_add(1, std::memory_order_relaxed); }
void vk_draw_report(JsonWriter& json);
void vk_draw_selftest(const std::function<void(std::string_view, bool)>& check);  // the blend factors, and the viewport and scissor through a change of targets (no device)
// For gpu-hang.txt (any thread, at a hang): every entry of the global texture and image arrays that is not null, one line each: the texture whose view it holds, and whether
// that texture is still alive (when not, its image may be destroyed, and a bindless read of the id reaches freed memory).
std::string vk_draw_slots_text();

// True when the device's window origin mode is the lower left (NVN's default): y of a viewport or scissor counts from the bottom edge of the render target.
bool vk_origin_lower_left();

// From vk_queue.cpp: recording helpers the draws share.
void vk_end_rendering(VkQueueData& q);
void vk_begin_rendering(Context& c, VkQueueData& q, u32 feedback = 0);

}  // namespace ttyd
