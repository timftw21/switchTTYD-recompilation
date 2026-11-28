#pragma once
// ASTC (LDR profile) block decoding: the CPU reference (DESIGN.txt section 4, step 4 M4).
//
// The GPU decode (src/graphics/shaders/astc.comp) is the one the game runs on; this file is the same decoder written again on the CPU, from the Khronos Data Format
// Specification's chapter on ASTC (block mode, partition, colour endpoint mode, integer sequence encoding, endpoint and weight unquantization, weight infill and
// interpolation), with no third-party decoder in it. `shader`-style checks decode synthetic blocks with both and compare every byte (vk_checks.cpp), and the
// self-test (ttyd-tool selftest) checks the tables of this file against the properties the specification gives them.
//
// The output of a texel is 8 bits per channel, rounded from the specification's 16-bit result: UNORM is (c16 + 128) / 257, and sRGB takes the top byte of
// the red, green and blue interpolation (the endpoints expand as (c << 8) | 0x80, as the specification says for the sRGB decode mode) and the UNORM rounding for
// alpha. A block the specification calls invalid (a reserved block mode, too few bits for the endpoints, a dual plane with four partitions, a weight grid
// that does not fit) and a block that uses a high dynamic range endpoint mode decode to the error colour, opaque magenta: this is an LDR-only decoder.

#include <functional>
#include <string>
#include <string_view>
#include <vector>

#include "common/bytes.h"

namespace ttyd {

struct AstcBlockInfo {
    bool valid = false;
    bool void_extent = false;
    bool hdr = false;           // a high dynamic range void extent or endpoint mode (decoded as the error colour)
    bool dual_plane = false;
    u32 partitions = 0;
    u32 block_mode = 0;         // the 11 bits (a void extent: 0x1FC)
    u32 grid_x = 0, grid_y = 0; // the weight grid
    u32 weight_levels = 0;      // 2 to 32
    u32 color_levels = 0;       // 6 to 256
    u32 cem[4] = {0, 0, 0, 0};  // the endpoint mode of each partition
    const char* why = "";       // for an invalid block: the rule it broke
};

// The footprints the format defines: 4x4, 5x4, 5x5, 6x5, 6x6, 8x5, 8x6, 8x8, 10x5, 10x6, 10x8, 10x10, 12x10 and 12x12.
bool astc_footprint_valid(u32 block_width, u32 block_height);

// Decodes one 16-byte block of a block_width x block_height footprint into 8-bit RGBA (row by row, block_width * block_height texels). Returns whether the
// block is valid; an invalid block fills the error colour. `info` may be null.
bool astc_decode_block(const u8* block, u32 block_width, u32 block_height, bool srgb, u8* rgba, AstcBlockInfo* info = nullptr);

// The weight-grid and colour-range facts of one block mode (the 11 bits), for generating blocks: false when the mode is reserved or breaks a limit of its own
// (more than 64 weights, or a weight stream shorter than 24 or longer than 96 bits).
bool astc_block_mode(u32 mode, u32* grid_x, u32* grid_y, bool* dual_plane, u32* weight_levels, u32* weight_bits);

// Synthetic blocks for the checks: a deterministic stream that cycles through every valid block mode of the footprint (the weight grid must fit in the
// block) with random contents under it, and also makes void extents, wholly random blocks (mostly invalid) and, for blocks that came out invalid, up to 16 more
// tries with the same mode (a single partition with a low dynamic range endpoint mode is the last resort, which always decodes).
class AstcSynthetic {
public:
    AstcSynthetic(u32 block_width, u32 block_height, u64 seed);
    // The next block into out[16]; the reference decoder's account of it.
    AstcBlockInfo next(u8* out);
    const std::vector<u32>& modes() const { return modes_; }

private:
    u64 random();
    u32 block_width_, block_height_;
    u64 state_;
    u64 index_ = 0;
    std::vector<u32> modes_;
};

// What a set of blocks covered, from the reference decoder's accounts of them.
struct AstcCoverage {
    u64 blocks = 0, valid = 0, invalid = 0, hdr = 0, void_extents = 0, dual = 0;
    u64 partitions[5] = {}, weight_levels[33] = {}, color_levels[257] = {}, cem[16] = {};
    std::vector<u32> mode_valid = std::vector<u32>(2048, 0);  // valid blocks per block mode
    void add(const AstcBlockInfo& info);
    // What the set lacks (empty when it covers every block mode in `modes` at least 8 times, partitions 1 to 4, a dual plane, every weight range, every colour range, every low
    // dynamic range endpoint mode, high dynamic range blocks, void extents and invalid blocks).
    std::string problems(const std::vector<u32>& modes) const;
    std::string summary() const;
};

// Checks the integer sequence decoding and the unquantization tables against what the specification says of them (every trit and quint code decodes to a
// valid triple and every triple is reachable, the unquantized values are increasing and span 0 to 255 or 0 to 64, and the published weight lists), and a few
// hand-made blocks. check(name, ok) is called for each.
void astc_selftest(const std::function<void(std::string_view, bool)>& check);

}  // namespace ttyd
