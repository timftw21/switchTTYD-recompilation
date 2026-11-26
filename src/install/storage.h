#pragma once
// Random-access byte storages that stack like the Switch file system does:
// file -> sub-range -> AES-CTR / AES-CTR-EX decryption -> indirect (patch) mapping.

#include <memory>

#include "common/aes.h"
#include "common/file.h"

namespace ttyd {

class Storage {
public:
    virtual ~Storage() = default;
    virtual u64 size() const = 0;
    virtual void read(u64 offset, std::span<u8> out) const = 0;  // fails outside [0, size)

    std::vector<u8> read_vector(u64 offset, u64 size) const;
};

using StoragePtr = std::shared_ptr<const Storage>;

StoragePtr file_storage(std::shared_ptr<const InputFile> file, u64 offset, u64 size);
StoragePtr sub_storage(StoragePtr base, u64 offset, u64 size);

// counter_high gives counter bytes 0-7 (big-endian). base_offset is the position of
// byte 0 of `raw` inside the NCA, which sets the low counter half.
StoragePtr aes_ctr_storage(StoragePtr raw, const Aes128& key, u64 counter_high, u64 base_offset);

struct AesCtrExEntry {
    u64 offset;  // physical offset inside the patch section
    bool encrypted;
    u32 generation;  // replaces counter bytes 4-7
};
StoragePtr aes_ctr_ex_storage(StoragePtr raw, const Aes128& key, u64 counter_high, u64 base_offset,
                              std::vector<AesCtrExEntry> entries, u64 end_offset);

struct IndirectEntry {
    u64 virtual_offset;
    u64 physical_offset;
    u32 storage_index;  // 0 = base game section, 1 = update patch data
};
StoragePtr indirect_storage(std::vector<IndirectEntry> entries, u64 virtual_size, std::array<StoragePtr, 2> storages);

}  // namespace ttyd
