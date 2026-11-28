#pragma once
// run --lifetime-check [stop|count]: use after finalize, found by name instead of by a GPU reset (DESIGN.txt section 8; the tool of step 4's M4h to M4j).
//
// Three resets of the GPU at scene changes each took many six-minute runs to find, and each was an object used after the game (or the back end) had finished with it: a texture
// descriptor kept for an image that was destroyed (the descriptor cache was keyed by the address of our texture structure, which a new texture reuses), images destroyed while the
// frames in flight still sampled them (their use was noted only when they were uploaded), and a memory pool read after its finalize. This module catches that whole class at the
// moment of the use, in a run of its own that costs a little more than a plain run:
//
//  - Every finalized memory pool, texture and texture or sampler pool is recorded dead: the present, the guest return address of its Finalize call (x30) and its creation id.
//  - The real destruction of the GPU side (the VkBuffer of a pool, the VkImage and views of an image) is delayed by kGraveyardPresents presents after the point at which the plain
//    run would have destroyed it. Handles are therefore not reused for a while (a stale handle is told from a new object with a plain comparison), and a use of a dead object reads
//    memory that is still there, so the check, not the driver, finds it.
//  - A later use is one of:
//      pool resolve   a GPU address of a command resolves into a pool the game finalized (any command: draw uniform buffers, copies, clears, index buffers)
//      dead use       a command notes a use (gpu_use_note) of a GPU object whose destruction was already scheduled
//      entry          a texture handle names a descriptor entry that was registered for one texture and now finds another (the game's storage of the NVNtexture was initialized
//                     again); or names a texture finalized since
//      slot           a command binds texture T under id N and the global descriptor array holds another image's view there (the stale slot of M4h: the same address, a different
//                     texture); the report says whether the image of the old view is dead and what the slot's texture was
//      early destroy  when the plain run would destroy an image, a global descriptor slot that still refers to it was last bound by a command buffer that has not completed (the M4j
//                     class: the image's own use notes missed a draw that samples it)
//      pending use    a destroy that finds the GpuUse of its object ahead of the completed timeline value
//  - `stop` (the default) ends the run at the first violation with a message that names the object, where and when it died and who used it; `count` keeps going and the report lists
//    every distinct violation with its count and first occurrence.
//
// Everything is behind vk_lifetime_on(): a plain run takes one load of a flag per hook. Not covered (the layer's job: --vk-validation core and gpu-av): a use that is not noted
// anywhere in the back end, and an access by a shader through an address read from memory.

#include <functional>
#include <string_view>

#include "graphics/nvn.h"
#include "graphics/nvn_objects.h"
#include "graphics/vk_device.h"

namespace ttyd {

struct GpuUse;
struct VkImageRec;

inline constexpr u64 kLifetimeGraveyardPresents = 240;  // how long after the plain run's destroy the real one happens

extern bool g_lifetime_on;
inline bool vk_lifetime_on() { return g_lifetime_on; }

void vk_lifetime_start(const NvnOptions& options);
void vk_lifetime_report(JsonWriter& json);

// Finalize events (guest threads; `caller` is the guest return address, x30).
void vk_lifetime_pool_finalized(const NvnPool& pool, u64 present, u64 caller);
void vk_lifetime_texture_finalized(const NvnTexture& texture, u64 present, u64 caller);
void vk_lifetime_descriptor_pool_finalized(const NvnDescriptorPool& pool, u64 present, u64 caller);

// The descriptor entries: registered by nvnTexturePoolRegisterTexture and Image, resolved by a draw or dispatch that reads the handle.
void vk_lifetime_texture_registered(const NvnDescriptorPool& pool, u32 id, const NvnTexture* texture, u64 caller);
void vk_lifetime_texture_resolved(const NvnDescriptorPool& pool, u32 id, const NvnTexture& texture, const char* what);

// A GPU address resolved by vk_resolve into `pool` (a finalized one when pool.finalized_by is set).
void vk_lifetime_pool_resolved(const NvnPool& pool, u64 gpu_address, u64 size, const char* what);

// Images and their views: made by vk_texture_view, dead when the last texture of the image is finalized.
void vk_lifetime_view_created(VkImageView view, const VkImageRec* image, const NvnTexture& texture);
void vk_lifetime_image_created(const VkImageRec* image, const NvnTexture& texture);

// A command (recording on a queue at timeline value `value`) binds texture `texture` under id `id` of the sampled (image false) or storage (image true) array. `slot_*` is what the
// runtime's own cache holds for the slot; `view` is the view the command's texture resolves to now, `image` its image.
struct VkLifetimeBind {
    bool image = false;
    u32 id = 0;
    const NvnTexture* texture = nullptr;
    const NvnTexture* slot_texture = nullptr;
    u32 slot_texture_id = 0;
    VkImageView slot_view = VK_NULL_HANDLE, view = VK_NULL_HANDLE;
    const VkImageRec* image_rec = nullptr;
    bool cache_hit = false;  // the runtime keeps the descriptor as it is (it will not rewrite it)
    u64 value = 0;
    u32 queue = 0;
};
void vk_lifetime_bind(const VkLifetimeBind& bind);

// Delayed destruction. vk_defer_destroy hands every object it is asked to destroy here when the check is on: the object is recorded dead at once, its pre-destroy checks run when the
// plain run would destroy it, and the real destroy runs kLifetimeGraveyardPresents presents later. `image` is the VkImageRec of an image (for the slot check), else null.
std::function<void()> vk_lifetime_wrap_destroy(GpuUse& use, const char* what, u64 id, const VkImageRec* image, std::function<void()> destroy);
// A command buffer's use of a GPU object is noted (gpu_use_note): a violation when the object is already dead.
void vk_lifetime_use_noted(const GpuUse& use, u32 queue, u64 value);
// At each present: the graveyard runs what is due.
void vk_lifetime_present(u64 present);
// The checks on made-up objects, in count mode and without a device (ttyd-tool selftest).
void vk_lifetime_selftest(const std::function<void(std::string_view, bool)>& check);

}  // namespace ttyd
