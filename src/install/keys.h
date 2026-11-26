#pragma once
// The player's console keys: prod.keys (required) and title.keys (optional).
// Key values never appear in messages or reports; only key names do.

#include <map>

#include "common/file.h"

namespace ttyd {

class KeySet {
public:
    static KeySet load(const fs::path& directory);

    std::optional<std::span<const u8>> find(std::string_view name) const;
    // Title keys from title.keys are stored encrypted with titlekek, like ticket title key blocks.
    std::optional<std::array<u8, 16>> title_key(std::string_view rights_id_hex) const;

    size_t prod_key_count() const { return keys_.size(); }
    size_t title_key_count() const { return title_keys_.size(); }
    std::string highest_revision(std::string_view family) const;  // e.g. "master_key" -> "12"

private:
    std::map<std::string, std::vector<u8>, std::less<>> keys_;
    std::map<std::string, std::array<u8, 16>, std::less<>> title_keys_;
};

}  // namespace ttyd
