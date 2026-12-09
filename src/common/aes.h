#pragma once
// AES-128 (AES-NI) with the modes Switch content uses: ECB, CTR and
// Nintendo's big-endian-tweak XTS.

#include "common/bytes.h"

namespace ttyd {

class Aes128 {
public:
    explicit Aes128(std::span<const u8> key);  // 16 bytes

    void encrypt_block(const u8* in, u8* out) const;
    void decrypt_block(const u8* in, u8* out) const;
    void ecb_decrypt(std::span<u8> data) const;  // in place, multiple of 16 bytes

    // XORs the CTR keystream into data. Counter block = BE64(counter_high) || BE64(first_block + i).
    void ctr_xor(u64 counter_high, u64 first_block, std::span<u8> data) const;

private:
    alignas(16) u8 encrypt_keys_[11][16];
    alignas(16) u8 decrypt_keys_[11][16];
};

// XTS with a 16-byte big-endian sector number as the tweak (NCA headers). Each sector contains one or more full blocks.
void xts_decrypt_nintendo(const Aes128& data_key, const Aes128& tweak_key, u64 sector, std::span<u8> sector_data);

}  // namespace ttyd
