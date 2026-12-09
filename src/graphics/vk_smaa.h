#pragma once
// The anti-aliasing enhancement's back end (graphics/anti_aliasing.h). The game's own anti-aliasing is one draw: a full-screen triangle whose pixel stage is one of the stages of
// shaders/aa.bfsha that sample a texture (its FXAA; shader_file_sampling_pixel_stages finds them at the start), drawn into the picture it reads. That draw is the enhancement's: kept
// (fxaa, the default and what the Original switch gives), skipped (off), or replaced by SMAA 1x (smaa_low to smaa_ultra): three compute passes (src/graphics/shaders/smaa_*.comp
// around the reference implementation in third_party/smaa) that read the picture and write an image of their own, copied over the picture, recorded into the game's command buffer
// where the draw was. The HUD the game draws after it is not touched. A change applies at the next frame (vk_set_anti_aliasing).
//
// The presets are the reference's: Low (threshold 0.15, 4 search steps) and Medium (0.1, 8) without diagonal or corner detection, High (0.1, 16, 8 diagonal) and Ultra (0.05, 32,
// 16 diagonal) with both. Low and Medium find edges by luma, High and Ultra by colour (a hue edge between two colours of one brightness is still an edge).

#include "common/json.h"
#include "graphics/anti_aliasing.h"

namespace ttyd {

struct Context;
struct NvnOptions;
struct ShaderRow;
struct VkQueueData;

// After vk_init (nvn_core.cpp): the game's FXAA stages (shaders/aa.bfsha in the romfs; none when the file cannot be read, which leaves every draw the game's), the pipelines, the
// lookup textures, and the mode the run starts in (NvnOptions::anti_aliasing).
void vk_smaa_start(const NvnOptions& options);
// Any thread (ttyd's play host when the settings change): the next game anti-aliasing draw follows it.
void vk_set_anti_aliasing(AntiAliasing mode);
AntiAliasing vk_anti_aliasing();
// vk_draw_command, before anything of the draw is recorded: true when the draw is the game's anti-aliasing pass and the enhancement took it (skipped it, or recorded SMAA in its place);
// false when it is drawn as the game asks (any other draw, the fxaa mode, or a picture SMAA cannot work on, which the report counts).
bool vk_smaa_take_draw(Context& c, VkQueueData& q, const ShaderRow& pixel, u32 vertices, u32 instances);
// The Vulkan self-test (vk_checks.cpp): SMAA High on a synthetic staircase edge of slope 1/8, along x and along y, against each texel's exact coverage. False with what differed.
bool vk_smaa_selftest(std::string& detail);
// The run report's anti_aliasing object (vulkan_backend): the mode, the game's passes seen, kept, skipped and replaced, and why any could not be replaced.
void vk_smaa_report(JsonWriter& json);

}  // namespace ttyd
