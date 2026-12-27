#version 460

// A single triangle covers the scissor. The attachment write masks preserve
// the channels or stencil bits excluded from the clear, including every sample.
void main() {
    vec2 p = vec2((gl_VertexIndex << 1) & 2, gl_VertexIndex & 2);
    gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}
