#version 460

layout(push_constant) uniform Clear { CLEAR_TYPE value; } p;
layout(location = 0) out CLEAR_TYPE colour;

void main() {
    colour = p.value;
}
