// The records of modules that passed (shader_record.h).

#include "graphics/shader_record.h"

#include <fstream>

#include "common/file.h"
#include "common/sha256.h"

namespace ttyd {

std::string shader_module_hash(const std::vector<u32>& spirv) {
    return hex(Sha256::of({reinterpret_cast<const u8*>(spirv.data()), spirv.size() * sizeof(u32)}));
}

ShaderRecord::ShaderRecord(const std::filesystem::path& file, std::string key, bool ignore) : file_(file), key_(std::move(key)) {
    if (ignore) {
        changed_ = true;  // the old file is replaced
        return;
    }
    std::ifstream in(file_);
    std::string line;
    if (!std::getline(in, line) || line != "# " + key_) {
        changed_ = in.good() || std::filesystem::exists(file_);  // a record of another key is dropped
        return;
    }
    while (std::getline(in, line))
        if (line.size() == 64) hashes_.insert(line);
}

bool ShaderRecord::sampled(const std::string& hash) {
    // the first two hex digits are a byte: a multiple of 32 is one in 32 of the hashes
    return hash.size() >= 2 && (std::stoul(hash.substr(0, 2), nullptr, 16) % 32) == 0;
}

void ShaderRecord::save() {
    if (!changed_) return;
    std::string text = "# " + key_ + "\n";
    for (const std::string& h : hashes_) text += h + "\n";
    std::error_code ignored;
    std::filesystem::create_directories(file_.parent_path(), ignored);
    write_text(file_, text);
    changed_ = false;
}

}  // namespace ttyd
