#include "install/keys.h"

namespace ttyd {

namespace {

std::string_view trim(std::string_view s) {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t' || s.front() == '\r')) s.remove_prefix(1);
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r')) s.remove_suffix(1);
    return s;
}

// Calls visit(name, value_text) for each "name = value" line.
template <class Visit>
void parse_key_file(const fs::path& path, Visit&& visit) {
    const std::vector<u8> bytes = read_file(path);
    std::string_view text(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    while (!text.empty()) {
        const size_t end = text.find('\n');
        std::string_view line = trim(text.substr(0, end));
        text = end == std::string_view::npos ? std::string_view{} : text.substr(end + 1);
        if (line.empty() || line.front() == '#' || line.front() == ';') continue;
        const size_t eq = line.find('=');
        if (eq == std::string_view::npos) continue;
        visit(lower(trim(line.substr(0, eq))), trim(line.substr(eq + 1)));
    }
}

}  // namespace

KeySet KeySet::load(const fs::path& directory) {
    KeySet set;
    const fs::path prod = directory / "prod.keys";
    if (!fs::exists(prod)) fail("prod.keys was not found in {}", display(directory));
    parse_key_file(prod, [&](std::string name, std::string_view value) {
        if (auto bytes = parse_hex(value)) set.keys_[std::move(name)] = std::move(*bytes);
    });
    const fs::path title = directory / "title.keys";
    if (fs::exists(title)) {
        parse_key_file(title, [&](std::string rights_id, std::string_view value) {
            auto bytes = parse_hex(value);
            if (rights_id.size() != 32 || !bytes || bytes->size() != 16) return;
            std::array<u8, 16> key;
            std::copy(bytes->begin(), bytes->end(), key.begin());
            set.title_keys_[std::move(rights_id)] = key;
        });
    }
    return set;
}

std::optional<std::span<const u8>> KeySet::find(std::string_view name) const {
    const auto it = keys_.find(name);
    if (it == keys_.end()) return std::nullopt;
    return std::span<const u8>(it->second);
}

std::optional<std::array<u8, 16>> KeySet::title_key(std::string_view rights_id_hex) const {
    const auto it = title_keys_.find(lower(rights_id_hex));
    if (it == title_keys_.end()) return std::nullopt;
    return it->second;
}

std::string KeySet::highest_revision(std::string_view family) const {
    std::string best;
    for (const auto& [name, value] : keys_) {
        if (name.size() != family.size() + 3 || !name.starts_with(family) || name[family.size()] != '_') continue;
        const std::string rev = name.substr(family.size() + 1);
        if (rev > best) best = rev;
    }
    return best;
}

}  // namespace ttyd
