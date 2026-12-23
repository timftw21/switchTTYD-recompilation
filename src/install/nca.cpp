#include "install/nca.h"

#include "common/sha256.h"

namespace ttyd {

const char* content_type_name(u8 type) {
    switch (type) {
        case 0: return "Program";
        case 1: return "Meta";
        case 2: return "Control";
        case 3: return "Manual";
        case 4: return "Data";
        case 5: return "PublicData";
        default: return "unknown";
    }
}

Nca::Nca(std::shared_ptr<const InputFile> file, u64 offset, u64 size, std::string name, const KeySet& keys,
         const TicketKeys& tickets)
    : name_(std::move(name)), size_(size), raw_(file_storage(std::move(file), offset, size)) {
    if (size < 0xC00) fail("{} is too small to be an NCA", name_);

    const auto header_key = keys.find("header_key");
    if (!header_key || header_key->size() != 32) fail("prod.keys lacks header_key");
    const Aes128 data_key(header_key->first(16));
    const Aes128 tweak_key(header_key->subspan(16, 16));
    std::array<u8, 0xC00> header;
    raw_->read(0, header);
    for (u64 sector = 0; sector < 6; ++sector)
        xts_decrypt_nintendo(data_key, tweak_key, sector, std::span(header).subspan(sector * 0x200, 0x200));
    if (c_string(std::span(header).subspan(0x200, 4)) != "NCA3")
        fail("{}: the header did not decrypt to an NCA3 header (wrong header_key, or not NCA3)", name_);

    content_type_ = header[0x205];
    key_area_index_ = header[0x207];
    key_generation_ = std::max(header[0x206], header[0x220]);
    program_id_ = load<u64>(header.data() + 0x210);
    sdk_version_ = load<u32>(header.data() + 0x21C);
    std::copy_n(header.begin() + 0x230, 16, rights_id_.begin());
    has_rights_id_ = std::any_of(rights_id_.begin(), rights_id_.end(), [](u8 b) { return b != 0; });
    if (load<u64>(header.data() + 0x208) != size) fail("{}: header size does not match the file size", name_);

    for (u32 i = 0; i < 4; ++i) {
        const u32 start = load<u32>(header.data() + 0x240 + i * 0x10);
        const u32 end = load<u32>(header.data() + 0x244 + i * 0x10);
        if (end == 0) continue;
        NcaSection s;
        s.index = i;
        s.offset = u64{start} * 0x200;
        s.size = (u64{end} - start) * 0x200;
        if (end < start || s.offset + s.size > size) fail("{}: section {} is out of range", name_, i);
        std::copy_n(header.begin() + 0x400 + i * 0x200, 0x200, s.fs_header.begin());
        const auto digest = Sha256::of(s.fs_header);
        if (!std::equal(digest.begin(), digest.end(), header.begin() + 0x280 + i * 0x20))
            fail("{}: section {} header hash mismatch", name_, i);
        s.fs_type = s.fs_header[2];
        s.hash_type = s.fs_header[3];
        s.encryption_type = s.fs_header[4];
        s.counter_high = load<u64>(s.fs_header.data() + 0x140);
        sections_.push_back(s);
    }

    const std::string rev = std::format("{:02x}", master_key_revision());
    if (has_rights_id_) {
        const std::string rid = rights_id();
        std::optional<std::array<u8, 16>> encrypted;
        if (const auto it = tickets.find(rid); it != tickets.end()) {
            encrypted = it->second;
            key_description_ = "title key from the NSP ticket";
        } else if ((encrypted = keys.title_key(rid))) {
            key_description_ = "title key from title.keys";
        }
        const std::string kek_name = "titlekek_" + rev;
        const auto kek = keys.find(kek_name);
        if (!encrypted) key_description_ = std::format("missing: no ticket or title.keys entry for rights ID {}", rid);
        else if (!kek) key_description_ = "missing: prod.keys lacks " + kek_name;
        else {
            std::array<u8, 16> title_key = *encrypted;
            Aes128(*kek).ecb_decrypt(title_key);
            key_.emplace(title_key);
            key_description_ += ", " + kek_name;
        }
    } else {
        static constexpr const char* areas[] = {"application", "ocean", "system"};
        if (key_area_index_ > 2) fail("{}: unknown key area index {}", name_, key_area_index_);
        const std::string kak_name = std::format("key_area_key_{}_{}", areas[key_area_index_], rev);
        if (const auto kak = keys.find(kak_name)) {
            std::array<u8, 16> ctr_key;
            std::copy_n(header.begin() + 0x320, 16, ctr_key.begin());  // key area slot 2: AES-CTR
            Aes128(*kak).ecb_decrypt(ctr_key);
            key_.emplace(ctr_key);
            key_description_ = "key area, " + kak_name;
        } else {
            key_description_ = "missing: prod.keys lacks " + kak_name;
        }
    }
}

std::string Nca::sdk_version_text() const {
    return std::format("{}.{}.{}.{}", sdk_version_ >> 24, (sdk_version_ >> 16) & 0xFF, (sdk_version_ >> 8) & 0xFF,
                       sdk_version_ & 0xFF);
}

const NcaSection& Nca::section(u32 index) const {
    for (const auto& s : sections_)
        if (s.index == index) return s;
    fail("{} has no section {}", name_, index);
}

const Aes128& Nca::key() const {
    if (!key_) fail("{}: cannot decrypt ({})", name_, key_description_);
    return *key_;
}

StoragePtr Nca::section_raw(const NcaSection& s) const { return sub_storage(raw_, s.offset, s.size); }

StoragePtr Nca::section_storage(const NcaSection& s) const {
    switch (s.encryption_type) {
        case 1: return section_raw(s);
        case 3: return aes_ctr_storage(section_raw(s), key(), s.counter_high, s.offset);
        default: fail("{}: section {} uses encryption type {}, which needs a dedicated reader", name_, s.index, s.encryption_type);
    }
}

namespace {

struct BucketTable {
    u64 end_offset = 0;
    std::vector<u8> entries;  // entry_count * entry_size bytes
    u32 entry_count = 0;
};

// BucketTree with 16 KiB nodes: one header node, then the entry-set nodes.
BucketTable read_bucket_tree(const Storage& storage, u64 offset, u64 size, std::span<const u8> header, size_t entry_size) {
    if (c_string(header.first(4)) != "BKTR") fail("patch table header is not BKTR");
    const s32 entry_count = load<s32>(header, 8);
    constexpr u64 node = 0x4000;
    const u64 per_set = (node - 0x10) / entry_size;
    if (entry_count <= 0) fail("patch table is empty");
    const u64 set_count = (u64(entry_count) + per_set - 1) / per_set;
    if (set_count > (node - 0x10) / 8) fail("patch table needs second-level nodes, which are not supported");
    if (size < node * (1 + set_count)) fail("patch table is smaller than its entries");

    const std::vector<u8> table = storage.read_vector(offset, node * (1 + set_count));
    if (u64(load<s32>(table, 4)) != set_count) fail("patch table entry-set count mismatch");
    BucketTable out;
    out.end_offset = static_cast<u64>(load<s64>(table, 8));
    out.entry_count = static_cast<u32>(entry_count);
    out.entries.reserve(u64(entry_count) * entry_size);
    for (u64 i = 0; i < set_count; ++i) {
        const u64 base = node * (1 + i);
        const s32 n = load<s32>(table, base + 4);
        if (n <= 0 || u64(n) > per_set) fail("patch table entry set {} is malformed", i);
        const auto bytes = slice(table, base + 0x10, u64(n) * entry_size);
        out.entries.insert(out.entries.end(), bytes.begin(), bytes.end());
    }
    if (out.entries.size() != u64(entry_count) * entry_size) fail("patch table entry count mismatch");
    return out;
}

bool any_nonzero(std::span<const u8> bytes) {
    return std::any_of(bytes.begin(), bytes.end(), [](u8 b) { return b != 0; });
}

}  // namespace

PatchedSection open_patched_section(const Nca& base, const NcaSection& base_section, const Nca& patch,
                                    const NcaSection& patch_section) {
    const auto& fh = patch_section.fs_header;
    if (patch_section.encryption_type != 4) fail("{}: section {} is not a patch section", patch.name(), patch_section.index);
    if (any_nonzero(std::span(fh).subspan(0x148, 0x30))) fail("{}: sparse storage is not supported", patch.name());
    if (any_nonzero(std::span(fh).subspan(0x178, 0x28))) fail("{}: compressed storage is not supported", patch.name());

    const StoragePtr patch_raw = patch.section_raw(patch_section);
    const StoragePtr tables = aes_ctr_storage(patch_raw, patch.key(), patch_section.counter_high, patch_section.offset);

    const BucketTable relocation = read_bucket_tree(*tables, load<u64>(fh.data() + 0x100), load<u64>(fh.data() + 0x108),
                                                    std::span(fh).subspan(0x110, 0x10), 0x14);
    const BucketTable subsection = read_bucket_tree(*tables, load<u64>(fh.data() + 0x120), load<u64>(fh.data() + 0x128),
                                                    std::span(fh).subspan(0x130, 0x10), 0x10);

    PatchedSection out;
    for (u32 i = 0; i < relocation.entry_count; ++i) {
        const u8* e = relocation.entries.data() + i * 0x14;
        out.relocations.push_back({static_cast<u64>(load<s64>(e)), static_cast<u64>(load<s64>(e + 8)), load<u32>(e + 0x10)});
    }
    std::vector<AesCtrExEntry> ex;
    for (u32 i = 0; i < subsection.entry_count; ++i) {
        const u8* e = subsection.entries.data() + i * 0x10;
        ex.push_back({static_cast<u64>(load<s64>(e)), e[8] == 0, load<u32>(e + 0xC)});
    }
    for (size_t i = 0; i < out.relocations.size(); ++i) {
        if (out.relocations[i].storage_index != 1) continue;
        const u64 end = i + 1 < out.relocations.size() ? out.relocations[i + 1].virtual_offset : relocation.end_offset;
        out.patch_bytes += end - out.relocations[i].virtual_offset;
    }

    const StoragePtr patch_data = aes_ctr_ex_storage(patch_raw, patch.key(), patch_section.counter_high,
                                                     patch_section.offset, std::move(ex), subsection.end_offset);
    out.storage = indirect_storage(out.relocations, relocation.end_offset,
                                   {base.section_storage(base_section), patch_data});
    return out;
}

// The table of block hashes of a section protected by hierarchical SHA-256, checked against the header's master hash.
static std::vector<u8> read_pfs0_hash_table(const Storage& section, const NcaSection& s) {
    if (s.hash_type != 2) fail("section {} is not protected by hierarchical SHA-256", s.index);
    const u8* h = s.fs_header.data() + 8;
    if (load<u32>(h + 0x24) != 2 || load<u32>(h + 0x20) == 0) fail("section {}: unexpected hash layout", s.index);
    std::vector<u8> table = section.read_vector(load<u64>(h + 0x28), load<u64>(h + 0x30));
    const auto master = Sha256::of(table);
    if (!std::equal(master.begin(), master.end(), h)) fail("section {}: hash table does not match its master hash", s.index);
    return table;
}

StoragePtr verify_pfs0_region(const StoragePtr& section, const NcaSection& s) {
    const std::vector<u8> table = read_pfs0_hash_table(*section, s);
    const u8* h = s.fs_header.data() + 8;
    const u32 block_size = load<u32>(h + 0x20);
    const u64 data_offset = load<u64>(h + 0x38), data_size = load<u64>(h + 0x40);
    const StoragePtr data = sub_storage(section, data_offset, data_size);
    const u64 blocks = data_size / block_size + (data_size % block_size != 0);
    if (blocks > table.size() / 32) fail("section {}: hash table is too small", s.index);

    std::vector<u8> buffer;
    for (u64 b = 0; b < blocks; ++b) {
        const u64 at = b * block_size;
        buffer.resize(std::min<u64>(block_size, data_size - at));
        data->read(at, buffer);
        const auto digest = Sha256::of(buffer);
        if (!std::equal(digest.begin(), digest.end(), table.begin() + b * 32))
            fail("section {}: data block {} fails its SHA-256 check", s.index, b);
    }
    return data;
}

Ivfc parse_ivfc(const NcaSection& s) {
    if (s.hash_type != 3) fail("section {} is not protected by IVFC", s.index);
    const auto h = std::span<const u8>(s.fs_header).subspan(8);
    if (c_string(h.first(4)) != "IVFC") fail("section {}: missing IVFC header", s.index);
    Ivfc ivfc;
    for (int i = 0; i < 6; ++i) {
        ivfc.levels[i] = {load<u64>(h, 0x10 + i * 0x18), load<u64>(h, 0x18 + i * 0x18), load<u32>(h, 0x20 + i * 0x18)};
        if (ivfc.levels[i].block_order >= 32) fail("section {}: invalid IVFC block order", s.index);
    }
    const u32 master_size = load<u32>(h, 8);
    if (master_size == 0 || master_size > 0x20 || load<u32>(h, 12) != 7) fail("section {}: unexpected IVFC layout", s.index);
    const auto master = slice(h, 0xC0, master_size);
    ivfc.master_hash.assign(master.begin(), master.end());
    return ivfc;
}

namespace {

// IVFC hashes cover full blocks; a short last block is zero-padded.
void verify_blocks(std::span<const u8> data, u32 block_order, std::span<const u8> hashes, int level) {
    const u64 block = u64{1} << block_order;
    const u64 count = (data.size() + block - 1) / block;
    if (count > hashes.size() / 32) fail("IVFC level {} has more blocks than hashes", level);
    std::vector<u8> padded;
    for (u64 b = 0; b < count; ++b) {
        auto part = data.subspan(b * block, std::min<u64>(block, data.size() - b * block));
        Sha256 sha;
        sha.update(part);
        if (part.size() < block) {
            padded.assign(block - part.size(), 0);
            sha.update(padded);
        }
        const auto digest = sha.finish();
        if (!std::equal(digest.begin(), digest.end(), hashes.begin() + b * 32))
            fail("IVFC level {} block {} fails its SHA-256 check", level, b);
    }
}

}  // namespace

std::vector<u8> verify_ivfc_hash_levels(const Storage& section, const Ivfc& ivfc) {
    std::vector<u8> hashes = ivfc.master_hash;
    for (int level = 0; level < 5; ++level) {
        const IvfcLevel& l = ivfc.levels[level];
        std::vector<u8> data = section.read_vector(l.offset, l.size);
        verify_blocks(data, l.block_order, hashes, level);
        hashes = std::move(data);
    }
    return hashes;
}

std::string Nca::key_problem() const {
    for (const NcaSection& s : sections_) {
        if (s.encryption_type != 3 && s.encryption_type != 4) continue;
        try {
            const StoragePtr plain = aes_ctr_storage(section_raw(s), key(), s.counter_high, s.offset);
            if (s.encryption_type == 4) {
                // The two tables of a patch are encrypted with the section's own counter; their node counts must agree with the header's entry counts.
                const auto fh = std::span<const u8>(s.fs_header);
                read_bucket_tree(*plain, load<u64>(fh, 0x100), load<u64>(fh, 0x108), fh.subspan(0x110, 0x10), 0x14);
                read_bucket_tree(*plain, load<u64>(fh, 0x120), load<u64>(fh, 0x128), fh.subspan(0x130, 0x10), 0x10);
            } else if (s.hash_type == 2) {
                read_pfs0_hash_table(*plain, s);
            } else if (s.hash_type == 3) {
                const Ivfc ivfc = parse_ivfc(s);
                verify_blocks(plain->read_vector(ivfc.levels[0].offset, ivfc.levels[0].size), ivfc.levels[0].block_order, ivfc.master_hash, 0);
            }
        } catch (const Failure&) {
            return std::format("section {}", s.index);
        }
    }
    return {};
}

}  // namespace ttyd
