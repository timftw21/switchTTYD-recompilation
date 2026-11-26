#pragma once
// LZ4 block decompression (NSO segments).

#include "common/bytes.h"

namespace ttyd {

// Decompresses one LZ4 block into exactly `out.size()` bytes; fails on malformed input.
void lz4_decompress(std::span<const u8> in, std::span<u8> out);

}  // namespace ttyd
