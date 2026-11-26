// AES, SHA-1, SHA-256 and polynomial multiply instructions of the guest CPU (the ARMv8 crypto extensions).
//
// AES uses AES-NI when the host has it and a portable implementation (tables computed at startup from the
// field arithmetic) otherwise; PMULL uses PCLMULQDQ the same way. SHA-1 and SHA-256 are portable, written from
// the Arm ARM pseudo-code (SHA1C/SHA1P/SHA1M, SHA256H/SHA256H2 and the message schedule steps).

#include <array>

#include "common/cpu.h"
#include "cpu/guest.h"

#ifdef _WIN32
#include <intrin.h>
#else
#include <cpuid.h>
#endif

namespace ttyd {

namespace {

bool host_has_pclmul() {
    static const bool has = [] {
#ifdef _WIN32
        int regs[4];
        __cpuid(regs, 1);
        return ((regs[2] >> 1) & 1) != 0;
#else
        unsigned a, b, c, d;
        if (!__get_cpuid(1, &a, &b, &c, &d)) return false;
        return ((c >> 1) & 1) != 0;
#endif
    }();
    return has;
}

bool host_has_aes() {
    static const bool has = cpu_has_aes();
    return has;
}

// ---- AES tables, from GF(2^8) arithmetic ----------------------------------------------------------------

struct AesTables {
    std::array<u8, 256> sbox{}, inv{};
    AesTables() {
        // Multiplicative inverse by exponentiation in GF(2^8) with the AES polynomial 0x11B.
        auto mul = [](u8 a, u8 b) {
            u8 r = 0;
            for (int i = 0; i < 8; ++i) {
                if (b & 1) r ^= a;
                const bool hi = (a & 0x80) != 0;
                a = static_cast<u8>(a << 1);
                if (hi) a ^= 0x1B;
                b >>= 1;
            }
            return r;
        };
        for (int x = 0; x < 256; ++x) {
            u8 inverse = 0;
            if (x != 0) {
                inverse = 1;
                for (int i = 0; i < 254; ++i) inverse = mul(inverse, static_cast<u8>(x));  // x^254 = x^-1
            }
            u8 s = inverse;
            u8 t = inverse;
            for (int i = 0; i < 4; ++i) {
                t = static_cast<u8>((t << 1) | (t >> 7));
                s ^= t;
            }
            s ^= 0x63;
            sbox[static_cast<size_t>(x)] = s;
            inv[s] = static_cast<u8>(x);
        }
    }
};
const AesTables& aes_tables() {
    static const AesTables tables;
    return tables;
}

u8 xtime(u8 x) { return static_cast<u8>((x << 1) ^ ((x & 0x80) ? 0x1B : 0)); }
u8 gmul(u8 a, u8 b) {
    u8 r = 0;
    for (; b; b >>= 1) {
        if (b & 1) r ^= a;
        a = xtime(a);
    }
    return r;
}

using Block = std::array<u8, 16>;
Block to_block(V128 v) { return __builtin_bit_cast(Block, v); }
V128 from_block(const Block& b) { return __builtin_bit_cast(V128, b); }

Block shift_rows(const Block& s) {
    Block r{};
    for (int row = 0; row < 4; ++row)
        for (int col = 0; col < 4; ++col) r[static_cast<size_t>(row + 4 * col)] = s[static_cast<size_t>(row + 4 * ((col + row) % 4))];
    return r;
}
Block inv_shift_rows(const Block& s) {
    Block r{};
    for (int row = 0; row < 4; ++row)
        for (int col = 0; col < 4; ++col) r[static_cast<size_t>(row + 4 * ((col + row) % 4))] = s[static_cast<size_t>(row + 4 * col)];
    return r;
}
Block mix_columns(const Block& s, bool inverse) {
    Block r{};
    for (int c = 0; c < 4; ++c) {
        const u8* a = &s[static_cast<size_t>(4 * c)];
        u8* o = &r[static_cast<size_t>(4 * c)];
        if (!inverse) {
            o[0] = static_cast<u8>(gmul(a[0], 2) ^ gmul(a[1], 3) ^ a[2] ^ a[3]);
            o[1] = static_cast<u8>(a[0] ^ gmul(a[1], 2) ^ gmul(a[2], 3) ^ a[3]);
            o[2] = static_cast<u8>(a[0] ^ a[1] ^ gmul(a[2], 2) ^ gmul(a[3], 3));
            o[3] = static_cast<u8>(gmul(a[0], 3) ^ a[1] ^ a[2] ^ gmul(a[3], 2));
        } else {
            o[0] = static_cast<u8>(gmul(a[0], 14) ^ gmul(a[1], 11) ^ gmul(a[2], 13) ^ gmul(a[3], 9));
            o[1] = static_cast<u8>(gmul(a[0], 9) ^ gmul(a[1], 14) ^ gmul(a[2], 11) ^ gmul(a[3], 13));
            o[2] = static_cast<u8>(gmul(a[0], 13) ^ gmul(a[1], 9) ^ gmul(a[2], 14) ^ gmul(a[3], 11));
            o[3] = static_cast<u8>(gmul(a[0], 11) ^ gmul(a[1], 13) ^ gmul(a[2], 9) ^ gmul(a[3], 14));
        }
    }
    return r;
}

__attribute__((target("aes"))) V128 aese_ni(V128 d, V128 n) {
    const __m128i x = __builtin_bit_cast(__m128i, d ^ n);
    return __builtin_bit_cast(V128, _mm_aesenclast_si128(x, _mm_setzero_si128()));
}
__attribute__((target("aes"))) V128 aesd_ni(V128 d, V128 n) {
    const __m128i x = __builtin_bit_cast(__m128i, d ^ n);
    return __builtin_bit_cast(V128, _mm_aesdeclast_si128(x, _mm_setzero_si128()));
}
__attribute__((target("aes"))) V128 aesmc_ni(V128 a) {
    const __m128i x = _mm_aesdeclast_si128(__builtin_bit_cast(__m128i, a), _mm_setzero_si128());
    return __builtin_bit_cast(V128, _mm_aesenc_si128(x, _mm_setzero_si128()));
}
__attribute__((target("aes"))) V128 aesimc_ni(V128 a) { return __builtin_bit_cast(V128, _mm_aesimc_si128(__builtin_bit_cast(__m128i, a))); }

__attribute__((target("pclmul"))) V128 pmull_ni(V128 a, V128 b) {
    return __builtin_bit_cast(V128, _mm_clmulepi64_si128(__builtin_bit_cast(__m128i, a), __builtin_bit_cast(__m128i, b), 0x00));
}

u32 rol32(u32 x, int n) { return (x << n) | (x >> (32 - n)); }
u32 ror32c(u32 x, int n) { return (x >> n) | (x << (32 - n)); }

}  // namespace

V128 guest_aese(V128 d, V128 n) {
    if (host_has_aes()) return aese_ni(d, n);
    const AesTables& t = aes_tables();
    Block s = to_block(d ^ n);
    s = shift_rows(s);
    for (u8& b : s) b = t.sbox[b];
    return from_block(s);
}
V128 guest_aesd(V128 d, V128 n) {
    if (host_has_aes()) return aesd_ni(d, n);
    const AesTables& t = aes_tables();
    Block s = to_block(d ^ n);
    s = inv_shift_rows(s);
    for (u8& b : s) b = t.inv[b];
    return from_block(s);
}
V128 guest_aesmc(V128 a) { return host_has_aes() ? aesmc_ni(a) : from_block(mix_columns(to_block(a), false)); }
V128 guest_aesimc(V128 a) { return host_has_aes() ? aesimc_ni(a) : from_block(mix_columns(to_block(a), true)); }

V128 guest_pmull64(V128 a, V128 b) {
    if (host_has_pclmul()) return pmull_ni(a, b);
    const u64 x = a[0], y = b[0];
    u64 lo = 0, hi = 0;
    for (int i = 0; i < 64; ++i) {
        if ((y >> i) & 1) {
            lo ^= x << i;
            if (i) hi ^= x >> (64 - i);
        }
    }
    return V128{lo, hi};
}

// ---- SHA-1 --------------------------------------------------------------------------------------------------

namespace {

using Words = std::array<u32, 4>;
Words words(V128 v) { return __builtin_bit_cast(Words, v); }
V128 from_words(const Words& w) { return __builtin_bit_cast(V128, w); }

u32 sha_choose(u32 x, u32 y, u32 z) { return ((y ^ z) & x) ^ z; }
u32 sha_majority(u32 x, u32 y, u32 z) { return (x & y) | ((x | y) & z); }
u32 sha_parity(u32 x, u32 y, u32 z) { return x ^ y ^ z; }

template <u32 (*F)(u32, u32, u32)>
V128 sha1_hash(V128 d, u32 e, V128 m) {
    Words x = words(d);
    const Words w = words(m);
    u32 y = e;
    for (int i = 0; i < 4; ++i) {
        const u32 t = F(x[1], x[2], x[3]);
        y = y + rol32(x[0], 5) + t + w[static_cast<size_t>(i)];
        x[1] = rol32(x[1], 30);
        const u32 top = x[3];  // <Y, X> = ROL(Y:X, 32)
        x = {y, x[0], x[1], x[2]};
        y = top;
    }
    return from_words(x);
}

}  // namespace

V128 guest_sha1c(V128 d, u32 e, V128 m) { return sha1_hash<sha_choose>(d, e, m); }
V128 guest_sha1p(V128 d, u32 e, V128 m) { return sha1_hash<sha_parity>(d, e, m); }
V128 guest_sha1m(V128 d, u32 e, V128 m) { return sha1_hash<sha_majority>(d, e, m); }
u32 guest_sha1h(u32 a) { return rol32(a, 30); }
V128 guest_sha1su0(V128 d, V128 n, V128 m) {
    const V128 t = V128{d[1], n[0]};  // op2<63:0> : op1<127:64>
    return d ^ t ^ m;
}
V128 guest_sha1su1(V128 d, V128 n) {
    const Words x = words(d), y = words(n);
    const Words t = {x[0] ^ y[1], x[1] ^ y[2], x[2] ^ y[3], x[3]};  // X EOR (Y LSR 32)
    return from_words({rol32(t[0], 1), rol32(t[1], 1), rol32(t[2], 1), rol32(t[3], 1) ^ rol32(t[0], 2)});
}

// ---- SHA-256 ----------------------------------------------------------------------------------------------------

namespace {

u32 sigma0(u32 x) { return ror32c(x, 2) ^ ror32c(x, 13) ^ ror32c(x, 22); }
u32 sigma1(u32 x) { return ror32c(x, 6) ^ ror32c(x, 11) ^ ror32c(x, 25); }

// SHA256hash: x = abcd, y = efgh (word 0 lowest). Returns X for SHA256H, Y for SHA256H2.
V128 sha256_hash(Words x, Words y, const Words& w, bool part1) {
    for (int i = 0; i < 4; ++i) {
        const u32 chs = sha_choose(y[0], y[1], y[2]);
        const u32 maj = sha_majority(x[0], x[1], x[2]);
        const u32 t = y[3] + sigma1(y[0]) + chs + w[static_cast<size_t>(i)];
        x[3] = t + x[3];
        y[3] = t + sigma0(x[0]) + maj;
        // <Y, X> = ROL(Y:X, 32): the 256-bit value moves up one word, the top word wraps to the bottom.
        const u32 top = y[3];
        y = {x[3], y[0], y[1], y[2]};
        x = {top, x[0], x[1], x[2]};
    }
    return from_words(part1 ? x : y);
}

}  // namespace

V128 guest_sha256h(V128 d, V128 n, V128 m) { return sha256_hash(words(d), words(n), words(m), true); }
V128 guest_sha256h2(V128 d, V128 n, V128 m) { return sha256_hash(words(n), words(d), words(m), false); }
V128 guest_sha256su0(V128 d, V128 n) {
    const Words x = words(d), y = words(n);
    const Words t = {x[1], x[2], x[3], y[0]};  // Y<31:0> : X<127:32>
    Words r{};
    for (size_t i = 0; i < 4; ++i) r[i] = (ror32c(t[i], 7) ^ ror32c(t[i], 18) ^ (t[i] >> 3)) + x[i];
    return from_words(r);
}
V128 guest_sha256su1(V128 d, V128 n, V128 m) {
    const Words x = words(d), y = words(n), z = words(m);
    const Words t0 = {y[1], y[2], y[3], z[0]};  // Z<31:0> : Y<127:32>
    Words r{};
    const auto s1 = [](u32 e) { return ror32c(e, 17) ^ ror32c(e, 19) ^ (e >> 10); };
    r[0] = s1(z[2]) + x[0] + t0[0];
    r[1] = s1(z[3]) + x[1] + t0[1];
    r[2] = s1(r[0]) + x[2] + t0[2];
    r[3] = s1(r[1]) + x[3] + t0[3];
    return from_words(r);
}

}  // namespace ttyd
