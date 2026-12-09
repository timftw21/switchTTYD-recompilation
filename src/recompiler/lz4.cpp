#include "recompiler/lz4.h"

namespace ttyd {

void lz4_decompress(std::span<const u8> in, std::span<u8> out) {
    size_t ip = 0, op = 0;
    auto length = [&](size_t base) {
        size_t n = base;
        if (base == 15) {
            u8 b;
            do {
                if (ip >= in.size()) fail("LZ4: truncated length");
                b = in[ip++];
                n += b;
            } while (b == 255);
        }
        return n;
    };
    while (ip < in.size()) {
        const u8 token = in[ip++];
        const size_t literals = length(token >> 4);
        if (literals > in.size() - ip || literals > out.size() - op) fail("LZ4: literal run out of range");
        if (literals) std::memcpy(out.data() + op, in.data() + ip, literals);
        ip += literals;
        op += literals;
        if (ip == in.size()) break;  // the last sequence has literals only
        if (in.size() - ip < 2) fail("LZ4: truncated match offset");
        const size_t offset = in[ip] | (size_t{in[ip + 1]} << 8);
        ip += 2;
        if (offset == 0 || offset > op) fail("LZ4: match offset out of range");
        const size_t match = length(token & 15) + 4;
        if (match > out.size() - op) fail("LZ4: match runs past the output");
        for (size_t i = 0; i < match; ++i, ++op) out[op] = out[op - offset];  // overlapping copies are valid
    }
    if (op != out.size()) fail("LZ4: decompressed {} bytes, expected {}", op, out.size());
}

}  // namespace ttyd
