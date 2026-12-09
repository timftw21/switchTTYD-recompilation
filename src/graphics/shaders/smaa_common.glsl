// SMAA 1x as three compute passes (src/graphics/vk_smaa.cpp): the reference implementation (third_party/smaa/SMAA.hlsl, its GLSL 4 port) compiled as it is, with the picture's
// metrics and the preset's numbers from push constants. Each pass computes one texel per invocation at its centre, as the reference's pixel shaders do; its vertex shaders' offsets are
// worked out in the pass itself. Vulkan's texture space has row 0 at the top as Direct3D's does, so the lookup textures are uploaded as the reference's headers store them.

layout(local_size_x = 8, local_size_y = 8) in;

layout(push_constant) uniform SmaaPush {
    vec4 metrics;           // 1 / width, 1 / height, width, height: SMAA_RT_METRICS
    float threshold;        // the edge detection's threshold (the preset's)
    int max_search_steps;   // the horizontal and vertical searches' longest walk (the preset's)
    int max_search_steps_diag;
    int color_edges;        // 1: the colour edge detection (every channel's contrast), 0: the luma one
} pc;

#define SMAA_GLSL_4 1
#define SMAA_INCLUDE_VS 0
#define SMAA_RT_METRICS pc.metrics
#define SMAA_THRESHOLD pc.threshold
#define SMAA_MAX_SEARCH_STEPS pc.max_search_steps
#define SMAA_MAX_SEARCH_STEPS_DIAG pc.max_search_steps_diag
// Only the edge detection functions discard, and a compute pass cannot: a texel without an edge returns none, which the pass stores (the reference clears the edges target first).
#define discard return float2(0.0, 0.0)
#include "SMAA.hlsl"
#undef discard

// The invocation's texel, or false past the picture's edge.
bool smaa_texel(out ivec2 p, out vec2 texcoord) {
    p = ivec2(gl_GlobalInvocationID.xy);
    texcoord = (vec2(p) + 0.5) * pc.metrics.xy;
    return p.x < int(pc.metrics.z) && p.y < int(pc.metrics.w);
}
