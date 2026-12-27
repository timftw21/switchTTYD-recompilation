// GM20B block-linear byte address within one mip of one layer, in 64 x 8 byte GOBs.
uint tiledOffset(uint x, uint y, uint z, uint columns, uint rows, uint tall, uint deep) {
    uint blockIndex = ((z / deep) * rows + (y / 8u) / tall) * columns + x / 64u;
    uint gob = (z % deep) * tall + (y / 8u) % tall;
    uint within = (x & 32u) * 8u + (y & 6u) * 32u + (x & 16u) * 2u + (y & 1u) * 16u + (x & 15u);
    return (blockIndex * tall * deep + gob) * 512u + within;
}
