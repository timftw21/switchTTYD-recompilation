#version 460
#extension GL_GOOGLE_include_directive : require
#extension GL_EXT_samplerless_texture_functions : require
#include "sample_order.glsl"

// Depth/stencil images cannot be storage images. Read their two aspects
// independently and write through the corresponding framebuffer operations.
#if TO_MS
#define DEPTH_SOURCE texture2DArray
#define STENCIL_SOURCE utexture2DArray
#else
#define DEPTH_SOURCE texture2DMSArray
#define STENCIL_SOURCE utexture2DMSArray
#endif
#if ASPECTS & 1
layout(binding = 0) uniform DEPTH_SOURCE depthSource;
#endif
#if ASPECTS & 2
layout(binding = 1) uniform STENCIL_SOURCE stencilSource;
#endif
layout(push_constant) uniform Push { int samples, layer; uint mask; } p;

void main() {
    ivec2 xy = ivec2(gl_FragCoord.xy);
    ivec2 size = sampleGridSize(p.samples);
#if TO_MS
    ivec3 pos = ivec3(xy * size + sampleOffset(p.samples, gl_SampleID), p.layer);
    int index = 0; // mip level
#else
    ivec3 pos = ivec3(xy / size, p.layer);
    int index = 0;
    for (int s = 1; s < p.samples; ++s)
        if (sampleOffset(p.samples, s) == xy % size) index = s;
#endif
#if ASPECTS & 1
    gl_FragDepth = texelFetch(depthSource, pos, index).r;
#endif
#if ASPECTS & 2
    // The stencil attachment has been cleared. REPLACE writes only the
    // selected bit and only where the source sample has that bit set.
    if ((texelFetch(stencilSource, pos, index).r & p.mask) == 0) discard;
#endif
}
