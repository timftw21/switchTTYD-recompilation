#pragma once
// NCA content archives: header decryption, section keys, BKTR patch storage
// and the two integrity schemes (hierarchical SHA-256 and IVFC).

#include <map>

#include "install/keys.h"
#include "install/storage.h"

namespace ttyd {

enum class ContentType : u8 { Program = 0, Meta = 1, Control = 2, Manual = 3, Data = 4, PublicData = 5 };
const char* content_type_name(u8 type);

// Encrypted title key blocks from the tickets inside an NSP, by rights ID (hex).
using TicketKeys = std::map<std::string, std::array<u8, 16>, std::less<>>;

struct NcaSection {
    u32 index = 0;
    u64 offset = 0;  // inside the NCA
    u64 size = 0;
    std::array<u8, 0x200> fs_header{};
    u8 fs_type = 0;          // 0 RomFS, 1 PFS0
    u8 hash_type = 0;        // 2 hierarchical SHA-256, 3 IVFC
    u8 encryption_type = 0;  // 1 none, 2 XTS, 3 CTR, 4 CTR-EX (patch)
    u64 counter_high = 0;    // upper counter half (generation and secure value)

    const char* fs_type_name() const { return fs_type == 0 ? "RomFS" : fs_type == 1 ? "PFS0" : "unknown"; }
};

class Nca {
public:
    Nca(std::shared_ptr<const InputFile> file, u64 offset, u64 size, std::string name, const KeySet& keys,
        const TicketKeys& tickets);

    const std::string& name() const { return name_; }
    u64 size() const { return size_; }
    u8 content_type() const { return content_type_; }
    u8 key_generation() const { return key_generation_; }
    u8 master_key_revision() const { return key_generation_ > 0 ? key_generation_ - 1 : 0; }
    u64 program_id() const { return program_id_; }
    u32 sdk_version() const { return sdk_version_; }
    std::string sdk_version_text() const;
    bool has_rights_id() const { return has_rights_id_; }
    std::string rights_id() const { return hex(rights_id_); }
    const std::vector<NcaSection>& sections() const { return sections_; }
    const NcaSection& section(u32 index) const;

    bool has_key() const { return key_.has_value(); }
    const std::string& key_description() const { return key_description_; }  // key names only
    const Aes128& key() const;
    // Whether the key is the right one, not only there: decrypts the first hashes of each encrypted section (a patch section's tables) and compares them with the
    // header. Empty when they agree, else the first section that does not decrypt ("section 0"). For an NCA that has a key.
    std::string key_problem() const;

    StoragePtr raw() const { return raw_; }
    StoragePtr section_raw(const NcaSection& s) const;
    StoragePtr section_storage(const NcaSection& s) const;  // decrypted; not for patch sections

private:
    std::string name_;
    u64 size_;
    StoragePtr raw_;
    u8 content_type_ = 0, key_generation_ = 0, key_area_index_ = 0;
    u64 program_id_ = 0;
    u32 sdk_version_ = 0;
    std::array<u8, 16> rights_id_{};
    bool has_rights_id_ = false;
    std::vector<NcaSection> sections_;
    std::optional<Aes128> key_;
    std::string key_description_;
};

// The update's patched RomFS: base section data overlaid with update patch data.
struct PatchedSection {
    StoragePtr storage;
    std::vector<IndirectEntry> relocations;
    u64 patch_bytes = 0;  // virtual bytes served by the update
};
PatchedSection open_patched_section(const Nca& base, const NcaSection& base_section, const Nca& patch,
                                    const NcaSection& patch_section);

// Hierarchical SHA-256 (PFS0 sections): verifies the whole region, returns the PFS0 storage.
StoragePtr verify_pfs0_region(const StoragePtr& section, const NcaSection& s);

// IVFC (RomFS sections).
struct IvfcLevel {
    u64 offset, size;
    u32 block_order;
};
struct Ivfc {
    std::array<IvfcLevel, 6> levels;  // levels[5] is the RomFS itself
    std::vector<u8> master_hash;
};
Ivfc parse_ivfc(const NcaSection& s);
// Verifies hash levels 0-4 and returns the hashes of the RomFS data blocks.
std::vector<u8> verify_ivfc_hash_levels(const Storage& section, const Ivfc& ivfc);

}  // namespace ttyd
