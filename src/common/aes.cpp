#include "common/aes.h"

#include <immintrin.h>

#include "common/cpu.h"

namespace ttyd {

namespace {

[[gnu::target("aes")]] inline __m128i expand_step(__m128i key, __m128i assist) {
    assist = _mm_shuffle_epi32(assist, 0xFF);
    key = _mm_xor_si128(key, _mm_slli_si128(key, 4));
    key = _mm_xor_si128(key, _mm_slli_si128(key, 4));
    key = _mm_xor_si128(key, _mm_slli_si128(key, 4));
    return _mm_xor_si128(key, assist);
}

inline __m128i load_key(const u8 (&k)[16]) { return _mm_load_si128(reinterpret_cast<const __m128i*>(k)); }

}  // namespace

[[gnu::target("aes")]] Aes128::Aes128(std::span<const u8> key) {
    if (key.size() != 16) fail("AES-128 key must be 16 bytes, got {}", key.size());
    if (!cpu_has_aes()) fail("this CPU lacks AES-NI, which ttyd-tool requires");
    __m128i rk[11];
    rk[0] = _mm_loadu_si128(reinterpret_cast<const __m128i*>(key.data()));
#define TTYD_STEP(i, rcon) rk[i] = expand_step(rk[i - 1], _mm_aeskeygenassist_si128(rk[i - 1], rcon))
    TTYD_STEP(1, 0x01);
    TTYD_STEP(2, 0x02);
    TTYD_STEP(3, 0x04);
    TTYD_STEP(4, 0x08);
    TTYD_STEP(5, 0x10);
    TTYD_STEP(6, 0x20);
    TTYD_STEP(7, 0x40);
    TTYD_STEP(8, 0x80);
    TTYD_STEP(9, 0x1B);
    TTYD_STEP(10, 0x36);
#undef TTYD_STEP
    for (int i = 0; i < 11; ++i) _mm_store_si128(reinterpret_cast<__m128i*>(encrypt_keys_[i]), rk[i]);
    _mm_store_si128(reinterpret_cast<__m128i*>(decrypt_keys_[0]), rk[10]);
    for (int i = 1; i < 10; ++i)
        _mm_store_si128(reinterpret_cast<__m128i*>(decrypt_keys_[i]), _mm_aesimc_si128(rk[10 - i]));
    _mm_store_si128(reinterpret_cast<__m128i*>(decrypt_keys_[10]), rk[0]);
}

[[gnu::target("aes")]] void Aes128::encrypt_block(const u8* in, u8* out) const {
    __m128i b = _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(in)), load_key(encrypt_keys_[0]));
    for (int r = 1; r < 10; ++r) b = _mm_aesenc_si128(b, load_key(encrypt_keys_[r]));
    b = _mm_aesenclast_si128(b, load_key(encrypt_keys_[10]));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(out), b);
}

[[gnu::target("aes")]] void Aes128::decrypt_block(const u8* in, u8* out) const {
    __m128i b = _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(in)), load_key(decrypt_keys_[0]));
    for (int r = 1; r < 10; ++r) b = _mm_aesdec_si128(b, load_key(decrypt_keys_[r]));
    b = _mm_aesdeclast_si128(b, load_key(decrypt_keys_[10]));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(out), b);
}

void Aes128::ecb_decrypt(std::span<u8> data) const {
    if (data.size() % 16) fail("ECB data must be a multiple of 16 bytes");
    for (size_t i = 0; i < data.size(); i += 16) decrypt_block(data.data() + i, data.data() + i);
}

[[gnu::target("aes")]] void Aes128::ctr_xor(u64 counter_high, u64 block, std::span<u8> data) const {
    __m128i k[11];
    for (int i = 0; i < 11; ++i) k[i] = load_key(encrypt_keys_[i]);
    const auto high = static_cast<long long>(std::byteswap(counter_high));
    u8* p = data.data();
    size_t n = data.size();
    while (n >= 128) {
        __m128i b[8];
        for (int j = 0; j < 8; ++j)
            b[j] = _mm_xor_si128(_mm_set_epi64x(static_cast<long long>(std::byteswap(block + j)), high), k[0]);
        for (int r = 1; r < 10; ++r)
            for (int j = 0; j < 8; ++j) b[j] = _mm_aesenc_si128(b[j], k[r]);
        for (int j = 0; j < 8; ++j) {
            b[j] = _mm_aesenclast_si128(b[j], k[10]);
            __m128i* q = reinterpret_cast<__m128i*>(p + 16 * j);
            _mm_storeu_si128(q, _mm_xor_si128(_mm_loadu_si128(q), b[j]));
        }
        p += 128;
        n -= 128;
        block += 8;
    }
    while (n) {
        __m128i b = _mm_xor_si128(_mm_set_epi64x(static_cast<long long>(std::byteswap(block)), high), k[0]);
        for (int r = 1; r < 10; ++r) b = _mm_aesenc_si128(b, k[r]);
        b = _mm_aesenclast_si128(b, k[10]);
        alignas(16) u8 stream[16];
        _mm_store_si128(reinterpret_cast<__m128i*>(stream), b);
        const size_t take = std::min<size_t>(n, 16);
        for (size_t i = 0; i < take; ++i) p[i] ^= stream[i];
        p += take;
        n -= take;
        ++block;
    }
}

void xts_decrypt_nintendo(const Aes128& data_key, const Aes128& tweak_key, u64 sector, std::span<u8> data) {
    if (data.empty() || data.size() % 16) fail("XTS sector must contain one or more complete 16-byte blocks");
    u8 tweak[16] = {};
    store_be64(tweak + 8, sector);
    tweak_key.encrypt_block(tweak, tweak);
    for (size_t offset = 0; offset < data.size(); offset += 16) {
        u8 block[16];
        for (int i = 0; i < 16; ++i) block[i] = data[offset + i] ^ tweak[i];
        data_key.decrypt_block(block, block);
        for (int i = 0; i < 16; ++i) data[offset + i] = block[i] ^ tweak[i];
        // Multiply the tweak by x in GF(2^128), little-endian byte order.
        const u8 carry = tweak[15] >> 7;
        for (int i = 15; i > 0; --i) tweak[i] = static_cast<u8>((tweak[i] << 1) | (tweak[i - 1] >> 7));
        tweak[0] = static_cast<u8>(tweak[0] << 1);
        if (carry) tweak[0] ^= 0x87;
    }
}

}  // namespace ttyd
