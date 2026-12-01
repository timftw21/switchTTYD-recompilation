#pragma once
// Draws, dispatches and the state they are made from (DESIGN.txt section 4, step 4 M4): the state commands a queue's submit walks (Bind*, Set*) are recorded into the queue's
// DrawState (vk_state.h), and a draw or a dispatch turns it into shader objects, descriptors, dynamic state and one Vulkan draw.

#include <string>
#include <string_view>
#include <vector>

#include "graphics/vk_queue.h"

namespace ttyd {

// Records what a state command sets (BindProgram, BindUniformBuffer, BindTexture, SetViewport, BindBlendState and the rest).
void vk_state_command(Context& c, VkQueueData& q, u32 opcode, std::string_view name, const u32* at, u32 words);
// A Draw* command (DrawArrays, DrawElementsInstanced, ...).
void vk_draw_command(Context& c, VkQueueData& q, u32 opcode, std::string_view name, const u32* at, u32 words);
void vk_dispatch_command(Context& c, VkQueueData& q, const u32* at);
// SetRenderTargets: the viewport and the scissor start as the size of the targets.
void vk_draw_render_targets_set(VkQueueData& q);
// A command buffer of the queue's ring is opened again: what it held (descriptor sets, the driver banks' memory) is free.
void vk_draw_slot_reset(VkQueueData& q, u32 slot);
// Forgets the dynamic state, shader objects and vertex buffers a draw last recorded into the queue's command buffer (vk_draw.cpp keeps them to skip a call that would record what the
// command buffer holds). Called whenever a command buffer begins (vk_queue_cb), and by any code that records one of those into a game queue's command buffer other than emit_state and
// vk_draw_command (none does today: every other vkCmd* in the back end is a compute bind, a push constant, a descriptor set, a barrier, a copy, a query or a clear).
void vk_draw_state_invalidate(VkQueueData& q);
// True when the open command buffer has no room for the per-stage descriptor sets and driver banks of one more draw or dispatch (2,048 sets, 8 MiB of banks per command
// buffer): the caller submits it first, and the command goes into a new one.
bool vk_draw_slot_full(VkQueueData& q);
void vk_draw_queue_destroy(VkQueueData& q);
void vk_draw_report(JsonWriter& json);
// For gpu-hang.txt (any thread, at a hang): every entry of the global texture and image arrays that is not null, one line each: the texture whose view it holds, and whether
// that texture is still alive (when not, its image may be destroyed, and a bindless read of the id reaches freed memory).
std::string vk_draw_slots_text();

// True when the device's window origin mode is the lower left (NVN's default): y of a viewport or scissor counts from the bottom edge of the render target.
bool vk_origin_lower_left();

// From vk_queue.cpp: recording helpers the draws share.
void vk_end_rendering(VkQueueData& q);
void vk_begin_rendering(Context& c, VkQueueData& q);
void vk_barrier_all(VkCommandBuffer cb);

}  // namespace ttyd
