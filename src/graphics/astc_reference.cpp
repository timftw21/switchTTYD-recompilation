// The ASTC LDR reference decoder and its self-test (astc.h). Written from the Khronos Data Format Specification's ASTC chapter.

#include "graphics/astc.h"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <format>
#include <set>
#include <vector>

namespace ttyd {

namespace {

// ---- integer sequence encoding ----------------------------------------------------------------------------------------------------------------

enum class Kind { Bits, Trits, Quints };

// The quantization ranges in increasing order: the number of values, the plain bits each carries, and whether a trit or a quint rides along. Weights use the first 12
// (2 to 32 values); colour endpoints use 6 to 256 values (entries 4 to 20).
struct Range {
    u32 levels, bits;
    Kind kind;
};
constexpr Range kRanges[21] = {
    {2, 1, Kind::Bits},    {3, 0, Kind::Trits},    {4, 2, Kind::Bits},    {5, 0, Kind::Quints},   {6, 1, Kind::Trits},   {8, 3, Kind::Bits},    {10, 1, Kind::Quints},
    {12, 2, Kind::Trits},  {16, 4, Kind::Bits},    {20, 2, Kind::Quints}, {24, 3, Kind::Trits},   {32, 5, Kind::Bits},   {40, 3, Kind::Quints}, {48, 4, Kind::Trits},
    {64, 6, Kind::Bits},   {80, 4, Kind::Quints},  {96, 5, Kind::Trits},  {128, 7, Kind::Bits},   {160, 5, Kind::Quints}, {192, 6, Kind::Trits}, {256, 8, Kind::Bits},
};
constexpr u32 kFirstColorRange = 4;

u32 ise_bits(u32 count, const Range& r) {
    u32 total = count * r.bits;
    if (r.kind == Kind::Trits) total += (8 * count + 4) / 5;
    if (r.kind == Kind::Quints) total += (7 * count + 2) / 3;
    return total;
}

// Five trits from the 8 bits T that carry them.
void trits_of(u32 T, u32 t[5]) {
    u32 C, t4, t3;
    if (((T >> 2) & 7) == 7) {
        C = (((T >> 5) & 7) << 2) | (T & 3);
        t4 = 2;
        t3 = 2;
    } else {
        C = T & 31;
        if (((T >> 5) & 3) == 3) {
            t4 = 2;
            t3 = (T >> 7) & 1;
        } else {
            t4 = (T >> 7) & 1;
            t3 = (T >> 5) & 3;
        }
    }
    u32 t2, t1, t0;
    if ((C & 3) == 3) {
        const u32 c3 = (C >> 3) & 1, c2 = (C >> 2) & 1;
        t2 = 2;
        t1 = (C >> 4) & 1;
        t0 = (c3 << 1) | (c2 & (c3 ^ 1));
    } else if (((C >> 2) & 3) == 3) {
        t2 = 2;
        t1 = 2;
        t0 = C & 3;
    } else {
        t2 = (C >> 4) & 1;
        t1 = (C >> 2) & 3;
        t0 = C & 3;
    }
    t[0] = t0, t[1] = t1, t[2] = t2, t[3] = t3, t[4] = t4;
}

// Three quints from the 7 bits Q that carry them.
void quints_of(u32 Q, u32 q[3]) {
    const u32 low = (Q >> 1) & 3, high = (Q >> 5) & 3;
    u32 q0, q1, q2;
    if (low == 3 && high == 0) {
        const u32 b0 = Q & 1, b3 = (Q >> 3) & 1, b4 = (Q >> 4) & 1;
        q0 = 4;
        q1 = 4;
        q2 = (b0 << 2) | ((b4 & (b0 ^ 1)) << 1) | (b3 & (b0 ^ 1));
    } else {
        u32 C;
        if (low == 3) {
            q2 = 4;
            C = (((Q >> 3) & 3) << 3) | (((~high) & 3) << 1) | (Q & 1);
        } else {
            q2 = high;
            C = Q & 31;
        }
        if ((C & 7) == 5) {
            q1 = 4;
            q0 = (C >> 3) & 3;
        } else {
            q1 = (C >> 3) & 3;
            q0 = C & 7;
        }
    }
    q[0] = q0, q[1] = q1, q[2] = q2;
}

struct Reader {
    const u8* bytes;
    bool reversed;  // the weights are read from the end of the block, backwards
    u32 position;
    u32 bit() {
        const u32 i = reversed ? 127 - position : position;
        ++position;
        return i > 127 ? 0 : (bytes[i >> 3] >> (i & 7)) & 1;
    }
    u32 get(u32 n) {
        u32 v = 0;
        for (u32 k = 0; k < n; ++k) v |= bit() << k;
        return v;
    }
};

struct Item {
    u8 d;  // the trit or quint
    u8 m;  // the plain bits
};

// `count` values of a range, in the order they are stored.
void ise_decode(Reader& r, u32 count, const Range& range, Item* out) {
    if (range.kind == Kind::Bits) {
        for (u32 i = 0; i < count; ++i) out[i] = {0, static_cast<u8>(r.get(range.bits))};
        return;
    }
    const u32 per = range.kind == Kind::Trits ? 5 : 3;
    static constexpr u32 trit_widths[5] = {2, 2, 1, 2, 1}, trit_offsets[5] = {0, 2, 4, 5, 7};
    static constexpr u32 quint_widths[3] = {3, 2, 2}, quint_offsets[3] = {0, 3, 5};
    for (u32 first = 0; first < count; first += per) {
        const u32 here = std::min(per, count - first);
        u32 m[5] = {}, packed = 0;
        for (u32 j = 0; j < here; ++j) {
            m[j] = r.get(range.bits);
            const u32 width = range.kind == Kind::Trits ? trit_widths[j] : quint_widths[j];
            const u32 offset = range.kind == Kind::Trits ? trit_offsets[j] : quint_offsets[j];
            packed |= r.get(width) << offset;
        }
        u32 parts[5] = {};
        if (range.kind == Kind::Trits) trits_of(packed, parts);
        else quints_of(packed, parts);
        for (u32 j = 0; j < here; ++j) out[first + j] = {static_cast<u8>(parts[j]), static_cast<u8>(m[j])};
    }
}

// ---- unquantization ---------------------------------------------------------------------------------------------------------------------------

// A value of n bits replicated up to 8 bits.
u32 replicate8(u32 v, u32 n) {
    u32 result = 0;
    int shift = 8;
    while (shift > 0) {
        shift -= static_cast<int>(n);
        result |= shift >= 0 ? v << shift : v >> -shift;
    }
    return result & 0xFF;
}

// A colour endpoint value (0 to 255).
u32 unquant_color(const Item& it, const Range& r) {
    if (r.kind == Kind::Bits) return replicate8(it.m, r.bits);
    const u32 a = it.m & 1, b = (it.m >> 1) & 1, c = (it.m >> 2) & 1, d = (it.m >> 3) & 1, e = (it.m >> 4) & 1, f = (it.m >> 5) & 1;
    u32 C = 0, B = 0;
    if (r.kind == Kind::Trits) {
        switch (r.bits) {
            case 1: C = 204, B = 0; break;
            case 2: C = 93, B = (b << 8) | (b << 4) | (b << 2) | (b << 1); break;
            case 3: C = 44, B = (c << 8) | (b << 7) | (c << 3) | (b << 2) | (c << 1) | b; break;
            case 4: C = 22, B = (d << 8) | (c << 7) | (b << 6) | (d << 2) | (c << 1) | b; break;
            case 5: C = 11, B = (e << 8) | (d << 7) | (c << 6) | (b << 5) | (e << 1) | d; break;
            default: C = 5, B = (f << 8) | (e << 7) | (d << 6) | (c << 5) | (b << 4) | f; break;
        }
    } else {
        switch (r.bits) {
            case 1: C = 113, B = 0; break;
            case 2: C = 54, B = (b << 8) | (b << 3) | (b << 2); break;
            case 3: C = 26, B = (c << 8) | (b << 7) | (c << 2) | (b << 1) | c; break;
            case 4: C = 13, B = (d << 8) | (c << 7) | (b << 6) | (d << 1) | c; break;
            default: C = 6, B = (e << 8) | (d << 7) | (c << 6) | (b << 5) | e; break;
        }
    }
    const u32 A = a ? 0x1FF : 0;
    u32 T = it.d * C + B;
    T ^= A;
    return (A & 0x80) | (T >> 2);
}

// A weight (0 to 64).
u32 unquant_weight(const Item& it, const Range& r) {
    u32 w;
    if (r.kind == Kind::Bits) {
        switch (r.bits) {
            case 1: w = it.m ? 63 : 0; break;
            case 2: w = it.m * 21; break;
            case 3: w = it.m * 9; break;
            case 4: w = (it.m << 2) | (it.m >> 2); break;
            default: w = (it.m << 1) | (it.m >> 4); break;
        }
    } else if (r.bits == 0) {
        return r.kind == Kind::Trits ? it.d * 32u : it.d * 16u;  // 0, 32, 64 and 0, 16, 32, 48, 64: already in the final scale
    } else {
        const u32 a = it.m & 1, b = (it.m >> 1) & 1, c = (it.m >> 2) & 1;
        u32 C = 0, B = 0;
        if (r.kind == Kind::Trits) {
            switch (r.bits) {
                case 1: C = 50, B = 0; break;
                case 2: C = 23, B = (b << 6) | (b << 2) | b; break;
                default: C = 11, B = (c << 6) | (b << 5) | (c << 1) | b; break;
            }
        } else {
            switch (r.bits) {
                case 1: C = 28, B = 0; break;
                default: C = 13, B = (b << 6) | (b << 1); break;
            }
        }
        const u32 A = a ? 0x7F : 0;
        u32 T = it.d * C + B;
        T ^= A;
        w = (A & 0x20) | (T >> 2);
    }
    return w > 32 ? w + 1 : w;
}

// ---- block mode ---------------------------------------------------------------------------------------------------------------------------------

struct Mode {
    u32 grid_x, grid_y;
    bool dual;
    u32 range;  // index in kRanges
    u32 count;  // weights stored
    u32 bits;   // the weight stream's length
};

bool decode_mode(u32 mode, Mode& out) {
    u32 h = (mode >> 9) & 1, d = (mode >> 10) & 1;
    const u32 a = (mode >> 5) & 3;
    u32 r = (mode >> 4) & 1, x, y;
    if ((mode & 3) != 0) {
        r |= (mode & 3) << 1;
        const u32 b = (mode >> 7) & 3;
        switch ((mode >> 2) & 3) {
            case 0: x = b + 4, y = a + 2; break;
            case 1: x = b + 8, y = a + 2; break;
            case 2: x = a + 2, y = b + 8; break;
            default: {
                const u32 b1 = (mode >> 7) & 1;
                if (mode & 0x100) x = b1 + 2, y = a + 2;
                else x = a + 2, y = b1 + 6;
                break;
            }
        }
    } else {
        r |= ((mode >> 2) & 3) << 1;
        if (((mode >> 2) & 3) == 0) return false;
        const u32 b = (mode >> 9) & 3;
        switch ((mode >> 7) & 3) {
            case 0: x = 12, y = a + 2; break;
            case 1: x = a + 2, y = 12; break;
            case 2: x = a + 6, y = b + 6, d = 0, h = 0; break;
            default:
                if (a == 0) x = 6, y = 10;
                else if (a == 1) x = 10, y = 6;
                else return false;
                break;
        }
    }
    out.grid_x = x;
    out.grid_y = y;
    out.dual = d != 0;
    out.range = (r - 2) + 6 * h;
    out.count = x * y * (d + 1);
    out.bits = ise_bits(out.count, kRanges[out.range]);
    return out.count <= 64 && out.bits >= 24 && out.bits <= 96;
}

// ---- partitions -----------------------------------------------------------------------------------------------------------------------------------

u32 hash52(u32 p) {
    p ^= p >> 15;
    p -= p << 17;
    p += p << 7;
    p += p << 4;
    p ^= p >> 5;
    p += p << 16;
    p ^= p >> 7;
    p ^= p >> 3;
    p ^= p << 6;
    p ^= p >> 17;
    return p;
}

u32 select_partition(u32 seed, u32 x, u32 y, u32 z, u32 count, bool small_block) {
    if (small_block) x <<= 1, y <<= 1, z <<= 1;
    seed += (count - 1) * 1024;
    const u32 rnum = hash52(seed);
    u32 s[12];
    s[0] = rnum & 0xF;
    s[1] = (rnum >> 4) & 0xF;
    s[2] = (rnum >> 8) & 0xF;
    s[3] = (rnum >> 12) & 0xF;
    s[4] = (rnum >> 16) & 0xF;
    s[5] = (rnum >> 20) & 0xF;
    s[6] = (rnum >> 24) & 0xF;
    s[7] = (rnum >> 28) & 0xF;
    s[8] = (rnum >> 18) & 0xF;
    s[9] = (rnum >> 22) & 0xF;
    s[10] = (rnum >> 26) & 0xF;
    s[11] = ((rnum >> 30) | (rnum << 2)) & 0xF;
    for (u32& v : s) v *= v;
    u32 sh1, sh2;
    if (seed & 1) {
        sh1 = (seed & 2) ? 4 : 5;
        sh2 = count == 3 ? 6 : 5;
    } else {
        sh1 = count == 3 ? 6 : 5;
        sh2 = (seed & 2) ? 4 : 5;
    }
    const u32 sh3 = (seed & 0x10) ? sh1 : sh2;
    s[0] >>= sh1, s[1] >>= sh2, s[2] >>= sh1, s[3] >>= sh2, s[4] >>= sh1, s[5] >>= sh2, s[6] >>= sh1, s[7] >>= sh2;
    s[8] >>= sh3, s[9] >>= sh3, s[10] >>= sh3, s[11] >>= sh3;
    u32 a = (s[0] * x + s[1] * y + s[10] * z + (rnum >> 14)) & 0x3F;
    u32 b = (s[2] * x + s[3] * y + s[11] * z + (rnum >> 10)) & 0x3F;
    u32 c = (s[4] * x + s[5] * y + s[8] * z + (rnum >> 6)) & 0x3F;
    u32 d = (s[6] * x + s[7] * y + s[9] * z + (rnum >> 2)) & 0x3F;
    if (count < 4) d = 0;
    if (count < 3) c = 0;
    if (a >= b && a >= c && a >= d) return 0;
    if (b >= c && b >= d) return 1;
    if (c >= d) return 2;
    return 3;
}

// ---- colour endpoint modes ------------------------------------------------------------------------------------------------------------------------

struct Color {
    s32 c[4];
};

s32 clamp8(s32 v) { return std::clamp(v, 0, 255); }

Color blue_contract(Color v) {
    v.c[0] = (v.c[0] + v.c[2]) >> 1;
    v.c[1] = (v.c[1] + v.c[2]) >> 1;
    return v;
}

// The base gets the offset's top bit; the offset becomes a signed 6-bit number.
void bit_transfer_signed(s32& a, s32& b) {
    b >>= 1;
    b |= a & 0x80;
    a >>= 1;
    a &= 0x3F;
    if (a & 0x20) a -= 0x40;
}

// The two endpoints of a partition from its unquantized values; false for the high dynamic range modes.
bool decode_endpoints(u32 mode, const s32* v, Color& e0, Color& e1) {
    switch (mode) {
        case 0: e0 = {{v[0], v[0], v[0], 255}}, e1 = {{v[1], v[1], v[1], 255}}; return true;
        case 1: {
            const s32 l0 = (v[0] >> 2) | (v[1] & 0xC0), l1 = std::min(l0 + (v[1] & 0x3F), 255);
            e0 = {{l0, l0, l0, 255}}, e1 = {{l1, l1, l1, 255}};
            return true;
        }
        case 4: e0 = {{v[0], v[0], v[0], v[2]}}, e1 = {{v[1], v[1], v[1], v[3]}}; return true;
        case 5: {
            s32 l0 = v[0], l1 = v[1], a0 = v[2], a1 = v[3];
            bit_transfer_signed(l1, l0);
            bit_transfer_signed(a1, a0);
            e0 = {{l0, l0, l0, a0}};
            e1 = {{clamp8(l0 + l1), clamp8(l0 + l1), clamp8(l0 + l1), clamp8(a0 + a1)}};
            return true;
        }
        case 6: e0 = {{(v[0] * v[3]) >> 8, (v[1] * v[3]) >> 8, (v[2] * v[3]) >> 8, 255}}, e1 = {{v[0], v[1], v[2], 255}}; return true;
        case 8:
        case 12: {
            const bool alpha = mode == 12;
            const Color lo = {{v[0], v[2], v[4], alpha ? v[6] : 255}}, hi = {{v[1], v[3], v[5], alpha ? v[7] : 255}};
            if (v[1] + v[3] + v[5] >= v[0] + v[2] + v[4]) e0 = lo, e1 = hi;
            else e0 = blue_contract(hi), e1 = blue_contract(lo);
            return true;
        }
        case 9:
        case 13: {
            const bool alpha = mode == 13;
            s32 r0 = v[0], r1 = v[1], g0 = v[2], g1 = v[3], b0 = v[4], b1 = v[5], a0 = alpha ? v[6] : 255, a1 = alpha ? v[7] : 0;
            bit_transfer_signed(r1, r0);
            bit_transfer_signed(g1, g0);
            bit_transfer_signed(b1, b0);
            if (alpha) bit_transfer_signed(a1, a0);
            const Color base = {{r0, g0, b0, a0}}, sum = {{r0 + r1, g0 + g1, b0 + b1, alpha ? a0 + a1 : 255}};
            if (r1 + g1 + b1 >= 0) e0 = base, e1 = sum;
            else e0 = blue_contract(sum), e1 = blue_contract(base);
            for (s32& c : e0.c) c = clamp8(c);
            for (s32& c : e1.c) c = clamp8(c);
            return true;
        }
        case 10: e0 = {{(v[0] * v[3]) >> 8, (v[1] * v[3]) >> 8, (v[2] * v[3]) >> 8, v[4]}}, e1 = {{v[0], v[1], v[2], v[5]}}; return true;
        default: return false;  // 2, 3, 7, 11, 14, 15: high dynamic range
    }
}

void fill_error(u8* rgba, u32 texels) {
    for (u32 i = 0; i < texels; ++i) rgba[i * 4 + 0] = 255, rgba[i * 4 + 1] = 0, rgba[i * 4 + 2] = 255, rgba[i * 4 + 3] = 255;
}

u32 bits_at(const u8* block, u32 position, u32 n) {
    u32 v = 0;
    for (u32 k = 0; k < n; ++k) v |= ((block[(position + k) >> 3] >> ((position + k) & 7)) & 1u) << k;
    return v;
}

}  // namespace

bool astc_footprint_valid(u32 w, u32 h) {
    static constexpr u32 table[][2] = {{4, 4}, {5, 4}, {5, 5}, {6, 5}, {6, 6}, {8, 5}, {8, 6}, {8, 8}, {10, 5}, {10, 6}, {10, 8}, {10, 10}, {12, 10}, {12, 12}};
    for (const auto& e : table)
        if (e[0] == w && e[1] == h) return true;
    return false;
}

bool astc_block_mode(u32 mode, u32* grid_x, u32* grid_y, bool* dual_plane, u32* weight_levels, u32* weight_bits) {
    Mode m;
    if (!decode_mode(mode, m)) return false;
    *grid_x = m.grid_x, *grid_y = m.grid_y, *dual_plane = m.dual, *weight_levels = kRanges[m.range].levels, *weight_bits = m.bits;
    return true;
}

bool astc_decode_block(const u8* block, u32 bw, u32 bh, bool srgb, u8* rgba, AstcBlockInfo* info) {
    AstcBlockInfo local;
    AstcBlockInfo& in = info ? *info : local;
    in = AstcBlockInfo{};
    const u32 texels = bw * bh;
    auto fail = [&](const char* why, bool hdr = false) {
        in.valid = false;
        in.hdr = hdr;
        in.why = why;
        fill_error(rgba, texels);
        return false;
    };
    const u32 mode = bits_at(block, 0, 11);
    in.block_mode = mode;
    // A void extent: one colour for the whole block.
    if ((mode & 0x1FF) == 0x1FC) {
        in.void_extent = true;
        if (mode & 0x200) return fail("a high dynamic range void extent", true);
        const u32 x0 = bits_at(block, 12, 13), x1 = bits_at(block, 25, 13);
        const u32 y0 = bits_at(block, 38, 13), y1 = bits_at(block, 51, 13);
        if (bits_at(block, 10, 2) != 3 || ((x0 & x1 & y0 & y1) != 8191 && (x0 >= x1 || y0 >= y1))) return fail("invalid void extent");
        u32 c16[4];
        for (u32 i = 0; i < 4; ++i) c16[i] = bits_at(block, 64 + 16 * i, 16);
        u8 c8[4];
        for (u32 i = 0; i < 4; ++i) c8[i] = static_cast<u8>(srgb ? c16[i] >> 8 : (c16[i] + 128) / 257);
        for (u32 t = 0; t < texels; ++t) std::memcpy(rgba + t * 4, c8, 4);
        in.valid = true;
        return true;
    }
    Mode m;
    if (!decode_mode(mode, m)) return fail("a reserved block mode or a weight grid outside the limits");
    in.dual_plane = m.dual;
    in.grid_x = m.grid_x;
    in.grid_y = m.grid_y;
    in.weight_levels = kRanges[m.range].levels;
    if (m.grid_x > bw || m.grid_y > bh) return fail("a weight grid larger than the block");
    const u32 partitions = bits_at(block, 11, 2) + 1;
    in.partitions = partitions;
    if (m.dual && partitions == 4) return fail("a dual plane with four partitions");

    // where things are: the weights fill the end of the block, the endpoint mode bits that did not fit follow below them, then the dual plane's channel
    u32 end = 128 - m.bits;
    u32 cem[4] = {};
    u32 color_start;
    u32 seed = 0;
    if (partitions == 1) {
        cem[0] = bits_at(block, 13, 4);
        color_start = 17;
    } else {
        seed = bits_at(block, 13, 10);
        color_start = 29;
        if (bits_at(block, 23, 2) == 0) {
            const u32 shared = bits_at(block, 25, 4);
            for (u32 i = 0; i < partitions; ++i) cem[i] = shared;
        } else {
            const u32 extra = 3 * partitions - 4;
            if (end < color_start + extra) return fail("no room for the endpoint modes");
            end -= extra;
            const u32 packed = bits_at(block, 23, 6) | (bits_at(block, end, extra) << 6);
            const u32 base = (packed & 3) - 1;
            u32 at = 2;
            for (u32 i = 0; i < partitions; ++i) cem[i] = (base + ((packed >> at++) & 1)) << 2;
            for (u32 i = 0; i < partitions; ++i, at += 2) cem[i] |= (packed >> at) & 3;
        }
    }
    u32 plane2 = 0;
    if (m.dual) {
        if (end < color_start + 2) return fail("no room for the dual plane's channel");
        end -= 2;
        plane2 = bits_at(block, end, 2);
    }
    for (u32 i = 0; i < partitions; ++i) in.cem[i] = cem[i];
    u32 values = 0;
    for (u32 i = 0; i < partitions; ++i) values += 2 * ((cem[i] >> 2) + 1);
    if (values > 18) return fail("more than 18 endpoint values");
    const u32 color_bits = end > color_start ? end - color_start : 0;
    u32 range = ~0u;
    for (int candidate = 20; candidate >= static_cast<int>(kFirstColorRange); --candidate) {
        if (ise_bits(values, kRanges[candidate]) <= color_bits) {
            range = static_cast<u32>(candidate);
            break;
        }
    }
    if (range == ~0u) return fail("too few bits for the endpoint values");
    in.color_levels = kRanges[range].levels;

    // the endpoints
    Item items[18];
    Reader colors{block, false, color_start};
    ise_decode(colors, values, kRanges[range], items);
    Color e0[4], e1[4];
    {
        u32 at = 0;
        for (u32 i = 0; i < partitions; ++i) {
            const u32 n = 2 * ((cem[i] >> 2) + 1);
            s32 v[8];
            for (u32 k = 0; k < n; ++k) v[k] = static_cast<s32>(unquant_color(items[at + k], kRanges[range]));
            at += n;
            if (!decode_endpoints(cem[i], v, e0[i], e1[i])) return fail("a high dynamic range endpoint mode", true);
        }
    }

    // the weights
    Item wi[128];
    Reader stream{block, true, 0};
    ise_decode(stream, m.count, kRanges[m.range], wi);
    u32 weights[128];
    for (u32 i = 0; i < m.count; ++i) weights[i] = unquant_weight(wi[i], kRanges[m.range]);

    // every texel: its partition, its weights (infilled from the grid), the interpolation
    const u32 planes = m.dual ? 2 : 1;
    const u32 ds = (1024 + bw / 2) / (bw - 1), dt = (1024 + bh / 2) / (bh - 1);
    const bool small_block = texels < 31;
    for (u32 t = 0; t < bh; ++t) {
        for (u32 s = 0; s < bw; ++s) {
            const u32 part = partitions == 1 ? 0 : select_partition(seed, s, t, 0, partitions, small_block);
            const u32 gs = (ds * s * (m.grid_x - 1) + 32) >> 6, gt = (dt * t * (m.grid_y - 1) + 32) >> 6;
            const u32 js = gs >> 4, jt = gt >> 4, fs = gs & 15, ft = gt & 15;
            const u32 js1 = std::min(js + 1, m.grid_x - 1), jt1 = std::min(jt + 1, m.grid_y - 1);
            const u32 w11 = (fs * ft + 8) >> 4, w10 = ft - w11, w01 = fs - w11, w00 = 16 - fs - ft + w11;
            u32 plane_weight[2] = {};
            for (u32 p = 0; p < planes; ++p) {
                const u32 p00 = weights[(js + jt * m.grid_x) * planes + p], p01 = weights[(js1 + jt * m.grid_x) * planes + p];
                const u32 p10 = weights[(js + jt1 * m.grid_x) * planes + p], p11 = weights[(js1 + jt1 * m.grid_x) * planes + p];
                plane_weight[p] = (p00 * w00 + p01 * w01 + p10 * w10 + p11 * w11 + 8) >> 4;
            }
            u8* out = rgba + (t * bw + s) * 4;
            for (u32 ch = 0; ch < 4; ++ch) {
                const u32 w = m.dual && ch == plane2 ? plane_weight[1] : plane_weight[0];
                const bool linear_rgb = srgb && ch < 3;
                const u32 c0 = linear_rgb ? (static_cast<u32>(e0[part].c[ch]) << 8) | 0x80 : static_cast<u32>(e0[part].c[ch]) * 257;
                const u32 c1 = linear_rgb ? (static_cast<u32>(e1[part].c[ch]) << 8) | 0x80 : static_cast<u32>(e1[part].c[ch]) * 257;
                const u32 v = (c0 * (64 - w) + c1 * w + 32) >> 6;
                out[ch] = static_cast<u8>(srgb ? v >> 8 : (v + 128) / 257);
            }
        }
    }
    in.valid = true;
    return true;
}

// ---- synthetic blocks -------------------------------------------------------------------------------------------------------------------------------

namespace {

// Sets n bits at a position of a block.
void put_bits(u8* block, u32 position, u32 n, u64 value) {
    for (u32 k = 0; k < n; ++k) {
        const u32 at = position + k;
        block[at >> 3] = static_cast<u8>((block[at >> 3] & ~(1u << (at & 7))) | (((value >> k) & 1u) << (at & 7)));
    }
}

constexpr u32 kLdrModes[10] = {0, 1, 4, 5, 6, 8, 9, 10, 12, 13};

}  // namespace

AstcSynthetic::AstcSynthetic(u32 block_width, u32 block_height, u64 seed) : block_width_(block_width), block_height_(block_height), state_(seed * 0x9E3779B97F4A7C15ull + 0x1234567ull) {
    for (u32 mode = 0; mode < 2048; ++mode) {
        u32 gx, gy, levels, bits;
        bool dual;
        if (astc_block_mode(mode, &gx, &gy, &dual, &levels, &bits) && gx <= block_width && gy <= block_height) modes_.push_back(mode);
    }
}

u64 AstcSynthetic::random() {
    state_ ^= state_ << 13;
    state_ ^= state_ >> 7;
    state_ ^= state_ << 17;
    return state_ >> 11;
}

AstcBlockInfo AstcSynthetic::next(u8* out) {
    const u64 index = index_++;
    u8 texels[12 * 12 * 4];
    AstcBlockInfo info;
    auto fill = [&] {
        for (u32 i = 0; i < 16; ++i) out[i] = static_cast<u8>(random());
    };
    const u32 kind = static_cast<u32>(random() % 32);
    if (kind == 0) {  // a void extent, one in eight of them high dynamic range
        fill();
        put_bits(out, 0, 9, 0x1FC);
        put_bits(out, 9, 1, random() % 8 == 0);
        put_bits(out, 10, 54, ~u64{0});
        if (index % 8 == 1) put_bits(out, 10, 1, 0);
        if (index % 8 == 2) put_bits(out, 12, 26, 0);
        astc_decode_block(out, block_width_, block_height_, false, texels, &info);
        return info;
    }
    if (kind == 1) {  // random bits: mostly a reserved or impossible block
        fill();
        astc_decode_block(out, block_width_, block_height_, false, texels, &info);
        return info;
    }
    const u32 mode = modes_[index % modes_.size()];
    for (u32 attempt = 0; attempt < 16; ++attempt) {
        fill();
        put_bits(out, 0, 11, mode);
        const u32 partitions = static_cast<u32>(((out[1] >> 3) & 3) + 1);
        if (partitions == 1) {
            if (random() % 4 != 0) put_bits(out, 13, 4, kLdrModes[random() % 10]);
        } else if (random() % 2 == 0) {  // one endpoint mode for all partitions, a low dynamic range one
            put_bits(out, 23, 2, 0);
            put_bits(out, 25, 4, kLdrModes[random() % 10]);
        }
        if (astc_decode_block(out, block_width_, block_height_, false, texels, &info)) return info;
    }
    put_bits(out, 11, 2, 0);  // the last resort: one partition, endpoint mode 0
    put_bits(out, 13, 4, 0);
    astc_decode_block(out, block_width_, block_height_, false, texels, &info);
    return info;
}

void AstcCoverage::add(const AstcBlockInfo& info) {
    ++blocks;
    if (!info.valid) {
        ++invalid;
        if (info.hdr) ++hdr;
        return;
    }
    ++valid;
    if (info.void_extent) {
        ++void_extents;
        return;
    }
    ++partitions[info.partitions];
    if (info.dual_plane) ++dual;
    ++weight_levels[info.weight_levels];
    ++color_levels[info.color_levels];
    for (u32 i = 0; i < info.partitions; ++i) ++cem[info.cem[i]];
    ++mode_valid[info.block_mode];
}

std::string AstcCoverage::problems(const std::vector<u32>& modes) const {
    std::string text;
    u32 modes_short = 0;
    for (const u32 mode : modes)
        if (mode_valid[mode] < 8) ++modes_short;
    if (modes_short) text += std::format(" {} block modes decoded fewer than 8 times;", modes_short);
    for (u32 p = 1; p <= 4; ++p)
        if (partitions[p] < 100) text += std::format(" {} partition(s) in {} blocks;", p, partitions[p]);
    if (dual < 100) text += std::format(" a dual plane in {} blocks;", dual);
    for (const u32 levels : {2u, 3u, 4u, 5u, 6u, 8u, 10u, 12u, 16u, 20u, 24u, 32u})
        if (weight_levels[levels] < 20) text += std::format(" {} weight levels in {} blocks;", levels, weight_levels[levels]);
    for (const u32 levels : {6u, 8u, 10u, 12u, 16u, 20u, 24u, 32u, 40u, 48u, 64u, 80u, 96u, 128u, 160u, 192u, 256u})
        if (color_levels[levels] < 5) text += std::format(" {} colour levels in {} blocks;", levels, color_levels[levels]);
    for (const u32 mode : kLdrModes)
        if (cem[mode] < 20) text += std::format(" endpoint mode {} in {} blocks;", mode, cem[mode]);
    if (hdr < 20) text += std::format(" {} high dynamic range blocks;", hdr);
    if (void_extents < 20) text += std::format(" {} void extents;", void_extents);
    if (invalid < 20) text += std::format(" {} invalid blocks;", invalid);
    return text;
}

std::string AstcCoverage::summary() const {
    std::string cems;
    for (const u32 mode : kLdrModes) cems += std::format("{}{}:{}", cems.empty() ? "" : " ", mode, cem[mode]);
    return std::format("{} blocks: {} valid ({} void extents, {} dual plane), {} invalid ({} high dynamic range); partitions 1/2/3/4: {}/{}/{}/{}; endpoint modes {}", blocks, valid, void_extents, dual, invalid, hdr, partitions[1],
                       partitions[2], partitions[3], partitions[4], cems);
}

// ---- self-test --------------------------------------------------------------------------------------------------------------------------------------

namespace {

struct Writer {
    u8 bytes[16] = {};
    void put(u32 position, u32 n, u64 value) { put_bits(bytes, position, n, value); }
};

}  // namespace

void astc_selftest(const std::function<void(std::string_view, bool)>& check) {
    // every trit code decodes to five trits of 0 to 2 and the 243 combinations are all reachable; the same for the 128 quint codes and the 125 combinations
    {
        std::set<std::array<u32, 5>> seen;
        bool in_range = true;
        for (u32 code = 0; code < 256; ++code) {
            u32 t[5];
            trits_of(code, t);
            for (u32 v : t) in_range &= v <= 2;
            seen.insert({t[0], t[1], t[2], t[3], t[4]});
        }
        check("astc: the 256 trit codes decode to 243 distinct sets of five trits", in_range && seen.size() == 243);
        std::set<std::array<u32, 3>> quints;
        in_range = true;
        for (u32 code = 0; code < 128; ++code) {
            u32 q[3];
            quints_of(code, q);
            for (u32 v : q) in_range &= v <= 4;
            quints.insert({q[0], q[1], q[2]});
        }
        check("astc: the 128 quint codes decode to 125 distinct sets of three quints", in_range && quints.size() == 125);
    }
    // the unquantized colour values of every range: all distinct, from 0 to 255, each within 2 of an even spacing
    {
        std::string problem;
        for (u32 index = kFirstColorRange; index < 21 && problem.empty(); ++index) {
            const Range& r = kRanges[index];
            std::set<u32> values;
            for (u32 d = 0; d < (r.kind == Kind::Bits ? 1u : r.kind == Kind::Trits ? 3u : 5u); ++d)
                for (u32 m = 0; m < (1u << r.bits); ++m) values.insert(unquant_color({static_cast<u8>(d), static_cast<u8>(m)}, r));
            if (values.size() != r.levels) problem = std::format("range {}: {} distinct values", r.levels, values.size());
            else if (*values.begin() != 0 || *values.rbegin() != 255) problem = std::format("range {} spans {} to {}", r.levels, *values.begin(), *values.rbegin());
            else {
                u32 i = 0;
                for (u32 v : values) {
                    const s32 ideal = static_cast<s32>((i * 255 + (r.levels - 1) / 2) / (r.levels - 1));
                    if (std::abs(static_cast<s32>(v) - ideal) > 2) problem = std::format("range {}: value {} is {}, an even spacing gives {}", r.levels, i, v, ideal);
                    ++i;
                }
            }
        }
        check("astc: the colour endpoint unquantization of every range is distinct, spans 0 to 255 and is evenly spaced" + (problem.empty() ? std::string() : " (" + problem + ")"), problem.empty());
    }
    // the weights: 0 to 64, and the lists the specification prints for a few ranges
    {
        std::string problem;
        std::vector<std::vector<u32>> lists(12);
        for (u32 index = 0; index < 12 && problem.empty(); ++index) {
            const Range& r = kRanges[index];
            std::set<u32> values;
            for (u32 d = 0; d < (r.kind == Kind::Bits ? 1u : r.kind == Kind::Trits ? 3u : 5u); ++d)
                for (u32 m = 0; m < (1u << r.bits); ++m) values.insert(unquant_weight({static_cast<u8>(d), static_cast<u8>(m)}, r));
            lists[index].assign(values.begin(), values.end());
            if (values.size() != r.levels) problem = std::format("range {}: {} distinct values", r.levels, values.size());
            else if (*values.begin() != 0 || *values.rbegin() != 64) problem = std::format("range {} spans {} to {}", r.levels, *values.begin(), *values.rbegin());
        }
        const std::vector<u32> six = {0, 12, 25, 39, 52, 64}, ten = {0, 7, 14, 21, 28, 36, 43, 50, 57, 64}, twelve = {0, 5, 11, 17, 23, 28, 36, 41, 47, 53, 59, 64};
        const std::vector<u32> twenty = {0, 3, 6, 9, 13, 16, 19, 23, 26, 29, 35, 38, 41, 45, 48, 51, 55, 58, 61, 64}, three = {0, 32, 64}, four = {0, 21, 43, 64};
        if (problem.empty() && (lists[4] != six || lists[6] != ten || lists[7] != twelve || lists[9] != twenty || lists[1] != three || lists[2] != four)) problem = "a weight list differs from the specification's";
        check("astc: the weights of every range span 0 to 64 and the 3, 4, 6, 10, 12 and 20 level lists are the specification's" + (problem.empty() ? std::string() : " (" + problem + ")"), problem.empty());
    }
    // a void extent
    {
        Writer w;
        w.put(0, 9, 0x1FC);
        w.put(10, 54, ~u64{0});
        w.put(64, 16, 0x1234), w.put(80, 16, 0xFFFF), w.put(96, 16, 0x0000), w.put(112, 16, 0x8000);
        u8 out[6 * 6 * 4];
        AstcBlockInfo info;
        const bool ok = astc_decode_block(w.bytes, 6, 6, false, out, &info);
        bool same = true;
        for (u32 t = 0; t < 36; ++t) same &= out[t * 4] == (0x1234 + 128) / 257 && out[t * 4 + 1] == 255 && out[t * 4 + 2] == 0 && out[t * 4 + 3] == (0x8000 + 128) / 257;
        check("astc: a void extent is one colour, 16 bits rounded to 8", ok && info.void_extent && same);
        w.put(112, 16, 0x00FF);
        check("astc: an sRGB void extent uses the high byte of alpha", astc_decode_block(w.bytes, 6, 6, true, out, &info) && out[3] == 0);
        w.put(10, 1, 0);
        check("astc: reserved void-extent bits give the error colour", !astc_decode_block(w.bytes, 6, 6, false, out, &info) && out[0] == 255 && out[1] == 0 && out[2] == 255);
        w.put(10, 1, 1);
        w.put(12, 26, 0);
        check("astc: equal horizontal void-extent bounds are invalid", !astc_decode_block(w.bytes, 6, 6, false, out, &info));
        w.put(25, 13, 1);
        w.put(38, 13, 0);
        check("astc: ordered finite void-extent bounds are valid", astc_decode_block(w.bytes, 6, 6, false, out, &info));
    }
    // a one-partition RGB block with a 5x5 weight grid of one bit each: all weights 0 gives the first endpoint, all 1 the second
    {
        const s32 v[6] = {10, 200, 20, 150, 30, 100};
        bool ok = true;
        for (const bool ones : {false, true}) {
            Writer w;
            w.put(0, 11, 0xE1);  // a 5x5 grid, two weight levels
            w.put(13, 4, 8);     // RGB direct
            for (u32 i = 0; i < 6; ++i) w.put(17 + 8 * i, 8, static_cast<u64>(v[i]));
            if (ones)
                for (u32 b = 103; b < 128; ++b) w.put(b, 1, 1);
            u8 out[8 * 8 * 4];
            AstcBlockInfo info;
            ok &= astc_decode_block(w.bytes, 8, 8, false, out, &info) && info.partitions == 1 && info.grid_x == 5 && info.grid_y == 5 && info.color_levels == 256;
            const s32 want[4] = {ones ? v[1] : v[0], ones ? v[3] : v[2], ones ? v[5] : v[4], 255};
            for (u32 t = 0; t < 64; ++t)
                for (u32 c = 0; c < 4; ++c) ok &= out[t * 4 + c] == want[c];
        }
        check("astc: a hand-made RGB block decodes to its two endpoints at weight 0 and weight 64", ok);
    }
    // a reserved block mode and a high dynamic range endpoint mode decode to the error colour
    {
        Writer w;  // mode 0: bits 3:2 and 1:0 both zero is reserved
        u8 out[6 * 6 * 4];
        AstcBlockInfo info;
        const bool bad = !astc_decode_block(w.bytes, 6, 6, false, out, &info) && out[0] == 255 && out[1] == 0 && out[2] == 255 && out[3] == 255;
        Writer h;
        h.put(0, 11, 0xE1);
        h.put(13, 4, 7);  // RGB high dynamic range
        const bool hdr = !astc_decode_block(h.bytes, 8, 8, false, out, &info) && info.hdr;
        check("astc: a reserved block mode and a high dynamic range endpoint mode decode to the error colour", bad && hdr);
    }
    // the synthetic blocks of the footprints the game uses cover every block mode and every path of the decoder
    {
        std::string problem;
        for (const auto& footprint : {std::pair<u32, u32>{6, 6}, {8, 8}, {8, 6}}) {
            AstcSynthetic synthetic(footprint.first, footprint.second, 1);
            AstcCoverage coverage;
            const u64 count = std::max<u64>(synthetic.modes().size() * 40, 40000);
            for (u64 i = 0; i < count; ++i) {
                u8 block[16];
                coverage.add(synthetic.next(block));
            }
            if (const std::string missing = coverage.problems(synthetic.modes()); !missing.empty()) problem += std::format(" [{}x{}:{}]", footprint.first, footprint.second, missing);
        }
        check("astc: the synthetic blocks of 6x6, 8x8 and 8x6 cover every valid block mode and every path of the decoder" + problem, problem.empty());
    }
}

}  // namespace ttyd
