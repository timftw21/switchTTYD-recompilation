// SMAA's second pass (src/graphics/vk_smaa.cpp): the blending weights of each texel with an edge, from the edges' patterns and the area texture. smaa_weights.comp (the Low and
// Medium presets: no diagonal or corner detection) and smaa_weights_diag.comp (High and Ultra) include it.
#include "smaa_common.glsl"

layout(binding = 0) uniform sampler2D edges_tex;   // linear, clamp: the searches read two edges at once through bilinear filtering
layout(binding = 1) uniform sampler2D area_tex;    // linear, clamp: AreaTex (RG8, 160x560)
layout(binding = 2) uniform sampler2D search_tex;  // nearest, clamp: SearchTex (R8, 64x16)
layout(binding = 3) writeonly uniform image2D weights_out;

void main() {
    ivec2 p;
    vec2 texcoord;
    if (!smaa_texel(p, texcoord)) return;
    const vec2 pixcoord = texcoord * SMAA_RT_METRICS.zw;
    vec4 offset[3];
    offset[0] = mad(SMAA_RT_METRICS.xyxy, vec4(-0.25, -0.125, 1.25, -0.125), texcoord.xyxy);
    offset[1] = mad(SMAA_RT_METRICS.xyxy, vec4(-0.125, -0.25, -0.125, 1.25), texcoord.xyxy);
    offset[2] = mad(SMAA_RT_METRICS.xxyy, vec4(-2.0, 2.0, -2.0, 2.0) * float(SMAA_MAX_SEARCH_STEPS), vec4(offset[0].xz, offset[1].yw));
    imageStore(weights_out, p, SMAABlendingWeightCalculationPS(texcoord, pixcoord, offset, edges_tex, area_tex, search_tex, vec4(0.0)));
}
