#pragma once
// SHA-256 with a SHA-NI fast path and a portable fallback.

#include "common/bytes.h"

namespace ttyd {

class Sha256 {
public:
    using Digest = std::array<u8, 32>;

    Sha256();
    void update(std::span<const u8> data);
    Digest finish() const;  // digest of the bytes supplied so far
    static Digest of(std::span<const u8> data);

private:
    u32 state_[8];
    u8 buffer_[64];
    size_t buffered_ = 0;
    u64 length_ = 0;
};

bool sha256_uses_hardware();
void sha256_set_hardware(bool enabled);  // self-tests compare both paths

}  // namespace ttyd
