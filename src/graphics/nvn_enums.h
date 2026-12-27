#pragma once
// The values of NVN's enumerations that render state carries, and what each is in Vulkan (step 4 M4).
//
// How the values are known. The driver stores an enumeration's value as the game passes it (the state objects are packed words: the setters and getters at sdk 0x45c430 to
// 0x45d5f0 are masks and shifts), so the numbers are NVN's own. Some are fixed by the driver's own defaults, which are the API's defaults: depth func LESS is 2, the alpha
// test func ALWAYS is 8, the logic op COPY is 3, the blend factors ZERO and ONE are 1 and 2 with the equation ADD 1, the stencil op KEEP 1, front face CCW 1 and polygon mode
// FILL 2 (sdk 0x45cf40, 0x45ccc0, 0x45d0d0, 0x45d2b0), the wrap mode REPEAT 1 and the filters LINEAR 1 (0x45c430). The blend factors are the ones nn::gfx's own table converts to
// (main 0xd12f24). The others follow the order GL numbers the same values in, which is how NVN lists them (the comparison functions run 1 to 8 from NEVER to ALWAYS, which the
// defaults agree with); the values a run uses are listed in the report (`nvn.vulkan_backend.state_values`) so that one that does not mean what a table here says shows up as a
// picture that is wrong in a way a table row explains.
// A value outside a table stops the run naming it.

#include <volk.h>

#include "common/bytes.h"

namespace ttyd::nvn {

// NVNcompareFunc and the alpha test's func: 1 NEVER, 2 LESS, 3 EQUAL, 4 LEQUAL, 5 GREATER, 6 NOTEQUAL, 7 GEQUAL, 8 ALWAYS
inline bool compare_op(u32 v, VkCompareOp& out) {
    static constexpr VkCompareOp table[] = {VK_COMPARE_OP_NEVER, VK_COMPARE_OP_LESS, VK_COMPARE_OP_EQUAL, VK_COMPARE_OP_LESS_OR_EQUAL,
                                            VK_COMPARE_OP_GREATER, VK_COMPARE_OP_NOT_EQUAL, VK_COMPARE_OP_GREATER_OR_EQUAL, VK_COMPARE_OP_ALWAYS};
    if (v < 1 || v > 8) return false;
    out = table[v - 1];
    return true;
}

// NVNblendFunc: 1 ZERO, 2 ONE, 3 SRC_COLOR, 4 ONE_MINUS_SRC_COLOR, 5 SRC_ALPHA, 6 ONE_MINUS_SRC_ALPHA, 7 DST_ALPHA, 8 ONE_MINUS_DST_ALPHA, 9 DST_COLOR, 10 ONE_MINUS_DST_COLOR,
// 11 SRC_ALPHA_SATURATE, 0x61 CONSTANT_COLOR, 0x62 ONE_MINUS_CONSTANT_COLOR, 0x63 CONSTANT_ALPHA, 0x64 ONE_MINUS_CONSTANT_ALPHA (nn::gfx's table, main 0xd12f24; the driver makes
// the hardware's 0xC001 to 0xC004 of the last four, sdk 0x47d960). 0x10 to 0x13 are SRC1_COLOR, ONE_MINUS_SRC1_COLOR, SRC1_ALPHA and ONE_MINUS_SRC1_ALPHA: no translated stage has a
// second-source output, so they are refused (the draw stops the run naming them) instead of blending with an undefined colour.
inline bool blend_factor(u32 v, VkBlendFactor& out) {
    static constexpr VkBlendFactor table[] = {
        VK_BLEND_FACTOR_ZERO,          VK_BLEND_FACTOR_ONE,           VK_BLEND_FACTOR_SRC_COLOR,       VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR,   VK_BLEND_FACTOR_SRC_ALPHA,
        VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA, VK_BLEND_FACTOR_DST_ALPHA, VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA, VK_BLEND_FACTOR_DST_COLOR,        VK_BLEND_FACTOR_ONE_MINUS_DST_COLOR,
        VK_BLEND_FACTOR_SRC_ALPHA_SATURATE};
    static constexpr VkBlendFactor constant[] = {VK_BLEND_FACTOR_CONSTANT_COLOR, VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_COLOR, VK_BLEND_FACTOR_CONSTANT_ALPHA, VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_ALPHA};
    if (v >= 1 && v <= 11) out = table[v - 1];
    else if (v >= 0x61 && v <= 0x64) out = constant[v - 0x61];
    else return false;
    return true;
}

// NVNblendEquation: 1 ADD, 2 SUB (source minus destination), 3 REVERSE_SUB, 4 MIN, 5 MAX
inline bool blend_op(u32 v, VkBlendOp& out) {
    static constexpr VkBlendOp table[] = {VK_BLEND_OP_ADD, VK_BLEND_OP_SUBTRACT, VK_BLEND_OP_REVERSE_SUBTRACT, VK_BLEND_OP_MIN, VK_BLEND_OP_MAX};
    if (v < 1 || v > 5) return false;
    out = table[v - 1];
    return true;
}

// sdk 0x463d84 indexes 46 operations starting at ZERO (5). NVN and
// VK_EXT_blend_operation_advanced order several groups differently.
inline bool advanced_blend(u32 word, VkColorBlendAdvancedEXT& out) {
    static constexpr VkBlendOp ops[] = {
        VK_BLEND_OP_ZERO_EXT, VK_BLEND_OP_SRC_EXT, VK_BLEND_OP_DST_EXT, VK_BLEND_OP_SRC_OVER_EXT, VK_BLEND_OP_DST_OVER_EXT,
        VK_BLEND_OP_SRC_IN_EXT, VK_BLEND_OP_DST_IN_EXT, VK_BLEND_OP_SRC_OUT_EXT, VK_BLEND_OP_DST_OUT_EXT, VK_BLEND_OP_SRC_ATOP_EXT,
        VK_BLEND_OP_DST_ATOP_EXT, VK_BLEND_OP_XOR_EXT, VK_BLEND_OP_PLUS_EXT, VK_BLEND_OP_PLUS_CLAMPED_EXT, VK_BLEND_OP_PLUS_CLAMPED_ALPHA_EXT,
        VK_BLEND_OP_PLUS_DARKER_EXT, VK_BLEND_OP_MULTIPLY_EXT, VK_BLEND_OP_SCREEN_EXT, VK_BLEND_OP_OVERLAY_EXT, VK_BLEND_OP_DARKEN_EXT,
        VK_BLEND_OP_LIGHTEN_EXT, VK_BLEND_OP_COLORDODGE_EXT, VK_BLEND_OP_COLORBURN_EXT, VK_BLEND_OP_HARDLIGHT_EXT, VK_BLEND_OP_SOFTLIGHT_EXT,
        VK_BLEND_OP_DIFFERENCE_EXT, VK_BLEND_OP_MINUS_EXT, VK_BLEND_OP_MINUS_CLAMPED_EXT, VK_BLEND_OP_EXCLUSION_EXT, VK_BLEND_OP_CONTRAST_EXT,
        VK_BLEND_OP_INVERT_EXT, VK_BLEND_OP_INVERT_RGB_EXT, VK_BLEND_OP_INVERT_OVG_EXT, VK_BLEND_OP_LINEARDODGE_EXT, VK_BLEND_OP_LINEARBURN_EXT,
        VK_BLEND_OP_VIVIDLIGHT_EXT, VK_BLEND_OP_LINEARLIGHT_EXT, VK_BLEND_OP_PINLIGHT_EXT, VK_BLEND_OP_HARDMIX_EXT, VK_BLEND_OP_RED_EXT,
        VK_BLEND_OP_GREEN_EXT, VK_BLEND_OP_BLUE_EXT, VK_BLEND_OP_HSL_HUE_EXT, VK_BLEND_OP_HSL_SATURATION_EXT, VK_BLEND_OP_HSL_COLOR_EXT,
        VK_BLEND_OP_HSL_LUMINOSITY_EXT};
    const u32 mode = (word >> 8) & 63, overlap = (word >> 16) & 3;
    if (mode < 5 || mode - 5 >= std::size(ops) || overlap > 2) return false;
    // The SDK's source premultiplication and normalized destination are
    // independent switches. Destination colors remain premultiplied.
    out = {ops[mode - 5], (word >> 18) & 1, VK_TRUE, static_cast<VkBlendOverlapEXT>(overlap), (word >> 19) & 1};
    return true;
}

// NVNstencilOp: 1 KEEP, 2 ZERO, 3 REPLACE, 4 INCR, 5 DECR, 6 INVERT, 7 INCR_WRAP, 8 DECR_WRAP
inline bool stencil_op(u32 v, VkStencilOp& out) {
    static constexpr VkStencilOp table[] = {VK_STENCIL_OP_KEEP,           VK_STENCIL_OP_ZERO,   VK_STENCIL_OP_REPLACE,        VK_STENCIL_OP_INCREMENT_AND_CLAMP,
                                            VK_STENCIL_OP_DECREMENT_AND_CLAMP, VK_STENCIL_OP_INVERT, VK_STENCIL_OP_INCREMENT_AND_WRAP, VK_STENCIL_OP_DECREMENT_AND_WRAP};
    if (v < 1 || v > 8) return false;
    out = table[v - 1];
    return true;
}

// NVNlogicOp (GL's order): 0 CLEAR, 1 AND, 2 AND_REVERSE, 3 COPY, 4 AND_INVERTED, 5 NOOP, 6 XOR, 7 OR, 8 NOR, 9 EQUIV, 10 INVERT, 11 OR_REVERSE, 12 COPY_INVERTED, 13 OR_INVERTED,
// 14 NAND, 15 SET
inline bool logic_op(u32 v, VkLogicOp& out) {
    static constexpr VkLogicOp table[] = {VK_LOGIC_OP_CLEAR,         VK_LOGIC_OP_AND,        VK_LOGIC_OP_AND_REVERSE, VK_LOGIC_OP_COPY,     VK_LOGIC_OP_AND_INVERTED, VK_LOGIC_OP_NO_OP,
                                          VK_LOGIC_OP_XOR,           VK_LOGIC_OP_OR,         VK_LOGIC_OP_NOR,         VK_LOGIC_OP_EQUIVALENT, VK_LOGIC_OP_INVERT,      VK_LOGIC_OP_OR_REVERSE,
                                          VK_LOGIC_OP_COPY_INVERTED, VK_LOGIC_OP_OR_INVERTED, VK_LOGIC_OP_NAND,       VK_LOGIC_OP_SET};
    if (v > 15) return false;
    out = table[v];
    return true;
}

// NVNface (cull face and the stencil face): 0 NONE, 1 FRONT, 2 BACK, 3 FRONT_AND_BACK
inline bool cull_mode(u32 v, VkCullModeFlags& out) {
    static constexpr VkCullModeFlags table[] = {VK_CULL_MODE_NONE, VK_CULL_MODE_FRONT_BIT, VK_CULL_MODE_BACK_BIT, VK_CULL_MODE_FRONT_AND_BACK};
    if (v > 3) return false;
    out = table[v];
    return true;
}

// NVNpolygonMode: 0 POINT, 1 LINE, 2 FILL
inline bool polygon_mode(u32 v, VkPolygonMode& out) {
    static constexpr VkPolygonMode table[] = {VK_POLYGON_MODE_POINT, VK_POLYGON_MODE_LINE, VK_POLYGON_MODE_FILL};
    if (v > 2) return false;
    out = table[v];
    return true;
}

// NVNdrawPrimitive: 0 POINTS, 1 LINES, 2 LINE_LOOP, 3 LINE_STRIP, 4 TRIANGLES, 5 TRIANGLE_STRIP, 6 TRIANGLE_FAN, 7 QUADS, 8 QUAD_STRIP, 9 POLYGON, 10 LINES_ADJACENCY,
// 11 LINE_STRIP_ADJACENCY, 12 TRIANGLES_ADJACENCY, 13 TRIANGLE_STRIP_ADJACENCY, 14 PATCHES.
// The compute conversion emits an ordinary indexed list for these four modes.
inline bool expand_primitive(u32 mode) { return mode == 2 || (mode >= 7 && mode <= 9); }
inline bool topology(u32 v, VkPrimitiveTopology& out) {
    switch (v) {
        case 0: out = VK_PRIMITIVE_TOPOLOGY_POINT_LIST; return true;
        case 1: case 2: out = VK_PRIMITIVE_TOPOLOGY_LINE_LIST; return true;
        case 3: out = VK_PRIMITIVE_TOPOLOGY_LINE_STRIP; return true;
        case 4: case 7: case 8: case 9: out = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST; return true;
        case 5: out = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP; return true;
        case 6: out = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN; return true;
        case 10: out = VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY; return true;
        case 11: out = VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY; return true;
        case 12: out = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST_WITH_ADJACENCY; return true;
        case 13: out = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP_WITH_ADJACENCY; return true;
        case 14: out = VK_PRIMITIVE_TOPOLOGY_PATCH_LIST; return true;
        default: return false;
    }
}

// NVNindexType: 0 UNSIGNED_BYTE, 1 UNSIGNED_SHORT, 2 UNSIGNED_INT
inline bool index_type(u32 v, VkIndexType& out, u32& bytes) {
    switch (v) {
        case 0: out = VK_INDEX_TYPE_UINT8_KHR; bytes = 1; return true;
        case 1: out = VK_INDEX_TYPE_UINT16; bytes = 2; return true;
        case 2: out = VK_INDEX_TYPE_UINT32; bytes = 4; return true;
        default: return false;
    }
}

// NVNsamplerWrapMode: 0 CLAMP, 1 REPEAT, 2 MIRROR_CLAMP, 3 MIRROR_CLAMP_TO_EDGE, 4 MIRROR_CLAMP_TO_BORDER, 5 CLAMP_TO_BORDER, 6 MIRRORED_REPEAT, 7 CLAMP_TO_EDGE
// Legacy clamp and mirror-clamp modes can blend border texels. The shader folds
// and limits the coordinate before the hardware filters the border (sdk 0x47d3b8).
inline bool wrap_mode(u32 v, VkSamplerAddressMode& out) {
    switch (v) {
        case 0: case 2: case 4: out = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER; return true;
        case 1: out = VK_SAMPLER_ADDRESS_MODE_REPEAT; return true;
        case 3: out = VK_SAMPLER_ADDRESS_MODE_MIRROR_CLAMP_TO_EDGE; return true;
        case 5: out = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER; return true;
        case 6: out = VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT; return true;
        case 7: out = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE; return true;
        default: return false;
    }
}

// sdk 0x47d470 selects the first of 32 thresholds at or above the request.
// The stored 5-bit trilinear slope has a 2-bit exponent and 3 fraction bits.
struct LodSnap {
    float slope, bias;
};
inline LodSnap lod_snap(float request) {
    for (u32 i = 0; ; ++i) {
        const float slope = static_cast<float>((8 + (i & 7)) << (i >> 3)) / 8.0f;
        const float bias = static_cast<float>(0.5 / slope - 0.5);
        if (!(request > -bias) || i == 31) return {slope, bias};
    }
}

// NVNminFilter: 0 NEAREST, 1 LINEAR, 2 NEAREST_MIPMAP_NEAREST, 3 LINEAR_MIPMAP_NEAREST, 4 NEAREST_MIPMAP_LINEAR, 5 LINEAR_MIPMAP_LINEAR. NVNmagFilter: 0 NEAREST, 1 LINEAR.
inline bool min_filter(u32 v, VkFilter& filter, VkSamplerMipmapMode& mip, bool& uses_mips) {
    if (v > 5) return false;
    filter = (v == 1 || v == 3 || v == 5) ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
    mip = (v == 4 || v == 5) ? VK_SAMPLER_MIPMAP_MODE_LINEAR : VK_SAMPLER_MIPMAP_MODE_NEAREST;
    uses_mips = v >= 2;
    return true;
}

// ---- the anisotropic-filtering enhancement's rule -------------------------------------------------------------------------------------------------------------------------
//
// What the enhancement (vk_draw.h, vk_set_anisotropic_filtering; settings enhancements.anisotropic_filtering; `run --anisotropic-filtering`) makes of one NVN sampler state (the 48 bytes
// of an NVNsampler: the modes in the word at 44, the maximum anisotropy as a float at 20). A pure function of the state, the level and the device's limit, so that the rule is
// one place that a self-test (vk_checks.cpp) and the frame capture's JSON read, and the one sampler_for (vk_draw.cpp) builds the sampler from.
//
//  - asked: the game's own value in the state (0 when it sets none: NVN's default is 1 and some states carry 0).
//  - game: what the game as it shipped makes the sampler with, max(asked, 1): anisotropy is on when it is above 1 (the state of the sampler at level 0 is exactly this, so
//    level 0 changes nothing).
//  - qualifies: the state is one the enhancement may raise, whatever the level. All of these hold:
//      * the magnification filter is LINEAR and the minification filter is LINEAR with mipmaps (LINEAR_MIPMAP_NEAREST or LINEAR_MIPMAP_LINEAR). These are the world's textures
//        (floors, walls, the paper's stage). A sampler with a NEAREST filter is a pixel-exact choice of the game's (the interface, palette and G-buffer lookups, fetches), where
//        smearing a texel over its neighbours would change what is read. A LINEAR minification without mipmaps is the game's choice for a post-process or screen-aligned read, where
//        one texel of the source is about one pixel and there is no footprint to elongate: the enhancement leaves it alone rather than pay taps for nothing (a surface seen at an
//        angle is drawn with mipmaps, which is also what the game's own 4x is on).
//      * no depth comparison: a comparison sampler reads a shadow map, and its taps are a depth test (percentage-closer filtering), not a colour to be sharpened. Elongating its
//        footprint would blur the shadow's edge differently from the game's.
//      * no reduction mode (MIN or MAX): those samplers answer with the smallest or largest texel of the footprint, a query of data, which more taps along an axis would change.
//  - effective: for a state that qualifies, max(game, min(level, device_max)); else game. The enhancement only raises, so the 4x the game asks for on some surfaces stays 4x at level
//    2, and the level is clamped to the device's limit alone (never the game's own value: a device with a limit below the game's 4 gets the game's value, as it did before).
//    At level 0 every state keeps `game`.
//  - raised: effective is above game (the state's sampler differs from the game's own).
struct SamplerAnisotropy {
    float asked = 0.0f, game = 1.0f, effective = 1.0f;
    bool qualifies = false, raised = false;
};
inline SamplerAnisotropy effective_anisotropy(const u8* state, u32 level, float device_max) {
    u32 modes;
    float asked;
    std::memcpy(&modes, state + 44, 4);
    std::memcpy(&asked, state + 20, 4);
    SamplerAnisotropy r;
    r.asked = asked;
    r.game = std::max(asked, 1.0f);
    r.effective = r.game;
    const u32 min = (modes >> 16) & 0xF, mag = (modes >> 20) & 0xF;
    VkFilter min_filter_kind = VK_FILTER_NEAREST;
    VkSamplerMipmapMode mip = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    bool uses_mips = false;
    const bool known = min_filter(min, min_filter_kind, mip, uses_mips);
    const bool compares = ((modes >> 24) & 3) == 1;  // (what sampler_for makes compareEnable of)
    const bool reduces = ((modes >> 12) & 0xF) != 0;
    r.qualifies = known && uses_mips && min_filter_kind == VK_FILTER_LINEAR && mag == 1 && !compares && !reduces;
    if (r.qualifies && level > 0) {
        const float wanted = std::min(static_cast<float>(level), device_max);
        if (wanted > r.game) {
            r.effective = wanted;
            r.raised = true;
        }
    }
    return r;
}

// NVNtextureSwizzle: 0 ZERO, 1 ONE, 2 R, 3 G, 4 B, 5 A
inline bool swizzle(u32 v, VkComponentSwizzle& out) {
    static constexpr VkComponentSwizzle table[] = {VK_COMPONENT_SWIZZLE_ZERO, VK_COMPONENT_SWIZZLE_ONE, VK_COMPONENT_SWIZZLE_R, VK_COMPONENT_SWIZZLE_G, VK_COMPONENT_SWIZZLE_B, VK_COMPONENT_SWIZZLE_A};
    if (v > 5) return false;
    out = table[v];
    return true;
}

}  // namespace ttyd::nvn
