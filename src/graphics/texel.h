#pragma once
// Texel decoding for the diagnostics that read images back (run --dump-targets, the frame capture of vk_framecap.h, ttyd-tool frame): what one texel of a Vulkan format holds, as
// four floats, and the preview byte a value is shown as. The preview rule is the same everywhere: 8- and 10-bit normalized and sRGB formats show the stored values as they are (an
// sRGB value is not decoded), float formats show v / (1 + v) with negative values 0 (so 0 is black, 1 is mid grey, 10 is 91 %, anything past 1000 is white and a NaN is magenta),
// depth shows the stored depth and integers value / 255.

#include <vector>

#include <volk.h>

#include "common/bytes.h"

namespace ttyd::texel {

enum class Kind { Unorm, Snorm, Uint, Sint, Float };

struct Desc {
    u32 channels = 0, bytes = 0, bits = 0;
    Kind kind = Kind::Unorm;
    bool packed = false;
};

// What a copy of an image gives per texel (the aspect that is copied: colour, or the depth of a depth format). False for formats it does not decode (compressed ones among them).
bool describe(VkFormat format, Desc& out);
// `pixels` texels of `data` to four floats each (missing channels 0).
void decode(VkFormat format, const Desc& desc, const u8* data, u64 pixels, std::vector<float>& out);
void decode_one(VkFormat format, const Desc& desc, const u8* texel, float out[4]);
// BC1, BC3, BC4 and BC5 (the ones decoded on the CPU; the others are read through a blit, vk_framecap.cpp).
bool bc_format(VkFormat format);
bool bc_signed(VkFormat format);
void decode_bc(VkFormat format, u32 block_bytes, const u8* data, u32 width, u32 height, std::vector<float>& out, u32& channels);
u8 preview_byte(float value, Kind kind, bool float_format);
// Whether the preview of a format shows v / (1 + v) (preview_byte's `float_format`): the float formats except the float depth ones, whose stored depth is shown.
bool preview_as_float(VkFormat format, const Desc& desc);
// A float format whose texels can hold NaN or infinity (the half and single float formats and B10G11R11).
bool can_hold_nan(VkFormat format);
const char* format_name(VkFormat format);  // the Vulkan name without VK_FORMAT_ for the formats the game's images use; "VkFormat <n>" otherwise (static or thread-local storage)

}  // namespace ttyd::texel
