#include "install/storage.h"

namespace ttyd {

namespace {

void check_range(u64 offset, u64 length, u64 size, const char* what) {
    if (offset > size || size - offset < length)
        fail("{} read of 0x{:x} bytes at 0x{:x} is outside its 0x{:x} bytes", what, length, offset, size);
}

class FileStorage final : public Storage {
public:
    FileStorage(std::shared_ptr<const InputFile> file, u64 offset, u64 size)
        : file_(std::move(file)), offset_(offset), size_(size) {
        check_range(offset, size, file_->size(), "file");
    }
    u64 size() const override { return size_; }
    void read(u64 offset, std::span<u8> out) const override {
        check_range(offset, out.size(), size_, "file");
        file_->read(offset_ + offset, out);
    }

private:
    std::shared_ptr<const InputFile> file_;
    u64 offset_, size_;
};

class SubStorage final : public Storage {
public:
    SubStorage(StoragePtr base, u64 offset, u64 size) : base_(std::move(base)), offset_(offset), size_(size) {
        check_range(offset, size, base_->size(), "sub-storage");
    }
    u64 size() const override { return size_; }
    void read(u64 offset, std::span<u8> out) const override {
        check_range(offset, out.size(), size_, "sub-storage");
        base_->read(offset_ + offset, out);
    }

private:
    StoragePtr base_;
    u64 offset_, size_;
};

// Reads raw bytes covering [offset, offset + out.size()) on 16-byte boundaries,
// decrypts them with the given counter and copies the requested part out.
void read_ctr(const Storage& raw, const Aes128& key, u64 counter_high, u64 base_offset, u64 offset, std::span<u8> out) {
    if (out.empty()) return;
    const u64 start = offset & ~u64{15};
    const u64 end = std::min((offset + out.size() + 15) & ~u64{15}, raw.size());
    thread_local std::vector<u8> buffer;
    buffer.resize(end - start);
    raw.read(start, buffer);
    if ((base_offset & 15) != 0) fail("AES-CTR section is not 16-byte aligned");
    key.ctr_xor(counter_high, (base_offset + start) >> 4, buffer);
    std::memcpy(out.data(), buffer.data() + (offset - start), out.size());
}

class AesCtrStorage final : public Storage {
public:
    AesCtrStorage(StoragePtr raw, const Aes128& key, u64 counter_high, u64 base_offset)
        : raw_(std::move(raw)), key_(key), counter_high_(counter_high), base_offset_(base_offset) {}
    u64 size() const override { return raw_->size(); }
    void read(u64 offset, std::span<u8> out) const override {
        check_range(offset, out.size(), raw_->size(), "AES-CTR");
        read_ctr(*raw_, key_, counter_high_, base_offset_, offset, out);
    }

private:
    StoragePtr raw_;
    Aes128 key_;
    u64 counter_high_, base_offset_;
};

class AesCtrExStorage final : public Storage {
public:
    AesCtrExStorage(StoragePtr raw, const Aes128& key, u64 counter_high, u64 base_offset,
                    std::vector<AesCtrExEntry> entries, u64 end)
        : raw_(std::move(raw)), key_(key), counter_high_(counter_high), base_offset_(base_offset),
          entries_(std::move(entries)), end_(end) {
        if (entries_.empty() || entries_.front().offset != 0) fail("AES-CTR-EX table does not start at offset 0");
        if (end_ > raw_->size()) fail("AES-CTR-EX table extends past its section");
        for (size_t i = 0; i < entries_.size(); ++i) {
            const u64 next = i + 1 < entries_.size() ? entries_[i + 1].offset : end_;
            if (entries_[i].offset >= next) fail("AES-CTR-EX offsets are out of order");
        }
    }
    u64 size() const override { return end_; }
    void read(u64 offset, std::span<u8> out) const override {
        check_range(offset, out.size(), end_, "AES-CTR-EX");
        auto it = std::upper_bound(entries_.begin(), entries_.end(), offset,
                                   [](u64 v, const AesCtrExEntry& e) { return v < e.offset; });
        --it;
        while (!out.empty()) {
            const u64 piece_end = (it + 1 == entries_.end()) ? end_ : (it + 1)->offset;
            const size_t take = static_cast<size_t>(std::min<u64>(out.size(), piece_end - offset));
            const std::span<u8> piece = out.first(take);
            if (it->encrypted) {
                const u64 counter = (counter_high_ & 0xFFFFFFFF00000000ull) | it->generation;
                read_ctr(*raw_, key_, counter, base_offset_, offset, piece);
            } else {
                raw_->read(offset, piece);
            }
            offset += take;
            out = out.subspan(take);
            ++it;
        }
    }

private:
    StoragePtr raw_;
    Aes128 key_;
    u64 counter_high_, base_offset_;
    std::vector<AesCtrExEntry> entries_;
    u64 end_;
};

class IndirectStorage final : public Storage {
public:
    IndirectStorage(std::vector<IndirectEntry> entries, u64 size, std::array<StoragePtr, 2> storages)
        : entries_(std::move(entries)), size_(size), storages_(std::move(storages)) {
        if (entries_.empty() || entries_.front().virtual_offset != 0) fail("patch relocation table does not start at 0");
        for (size_t i = 0; i < entries_.size(); ++i) {
            const auto& e = entries_[i];
            if (e.storage_index >= storages_.size()) fail("patch relocation uses unknown storage {}", e.storage_index);
            const u64 next = i + 1 < entries_.size() ? entries_[i + 1].virtual_offset : size_;
            if (e.virtual_offset >= next) fail("patch relocation offsets are out of order");
            check_range(e.physical_offset, next - e.virtual_offset, storages_[e.storage_index]->size(), "patch relocation");
        }
    }
    u64 size() const override { return size_; }
    void read(u64 offset, std::span<u8> out) const override {
        check_range(offset, out.size(), size_, "patched");
        auto it = std::upper_bound(entries_.begin(), entries_.end(), offset,
                                   [](u64 v, const IndirectEntry& e) { return v < e.virtual_offset; });
        --it;
        while (!out.empty()) {
            const u64 piece_end = (it + 1 == entries_.end()) ? size_ : (it + 1)->virtual_offset;
            const size_t take = static_cast<size_t>(std::min<u64>(out.size(), piece_end - offset));
            storages_[it->storage_index]->read(it->physical_offset + (offset - it->virtual_offset), out.first(take));
            offset += take;
            out = out.subspan(take);
            ++it;
        }
    }

private:
    std::vector<IndirectEntry> entries_;
    u64 size_;
    std::array<StoragePtr, 2> storages_;
};

}  // namespace

std::vector<u8> Storage::read_vector(u64 offset, u64 length) const {
    check_range(offset, length, size(), "storage");
    std::vector<u8> bytes(length);
    read(offset, bytes);
    return bytes;
}

StoragePtr file_storage(std::shared_ptr<const InputFile> file, u64 offset, u64 size) {
    return std::make_shared<FileStorage>(std::move(file), offset, size);
}

StoragePtr sub_storage(StoragePtr base, u64 offset, u64 size) {
    return std::make_shared<SubStorage>(std::move(base), offset, size);
}

StoragePtr aes_ctr_storage(StoragePtr raw, const Aes128& key, u64 counter_high, u64 base_offset) {
    return std::make_shared<AesCtrStorage>(std::move(raw), key, counter_high, base_offset);
}

StoragePtr aes_ctr_ex_storage(StoragePtr raw, const Aes128& key, u64 counter_high, u64 base_offset,
                              std::vector<AesCtrExEntry> entries, u64 end_offset) {
    return std::make_shared<AesCtrExStorage>(std::move(raw), key, counter_high, base_offset, std::move(entries), end_offset);
}

StoragePtr indirect_storage(std::vector<IndirectEntry> entries, u64 virtual_size, std::array<StoragePtr, 2> storages) {
    return std::make_shared<IndirectStorage>(std::move(entries), virtual_size, std::move(storages));
}

}  // namespace ttyd
