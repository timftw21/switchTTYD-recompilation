// TIC modes 5 (2x1_D3D), 2 (2x2) and 4 (4x2_D3D), sdk 0x47e078.
// The offsets follow NVIDIA's sample layout, also used by Mesa NIL sa_offset.
ivec2 sampleGridSize(int samples) {
    return ivec2(samples == 8 ? 4 : 2, samples == 2 ? 1 : 2);
}

ivec2 sampleOffset(int samples, int s) {
    const int offsets8[8] = int[8](2, 5, 7, 1, 4, 0, 6, 3);
    int index = samples == 2 ? 1 - s : samples == 4 ? s : offsets8[s];
    int width = sampleGridSize(samples).x;
    return ivec2(index % width, index / width);
}
