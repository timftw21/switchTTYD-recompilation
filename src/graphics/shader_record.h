#pragma once
// The records of work that does not need doing again (ttyd-tool shader --translate --create and --check-flow, DESIGN.txt step 4 M3b).
//
// Validating a module with spirv-val, handing it to the driver, and running a flow test on the GPU each cost time in proportion to the module (the whole game's set is 1.6 GB of
// SPIR-V and takes the driver 27 minutes cold). The answer for a module depends only on the module's content, on the version of what answers (the translator, SPIRV-Tools, the
// driver), so a record keeps the SHA-256 of every module that passed under one such key, in a file of data/local/shaders:
//   validated.tsv   modules spirv-val accepted             key: SPIRV-Tools version
//   created.tsv     modules the driver created             key: translator version, device, driver version and pipeline cache UUID
//   flow.tsv        flow tests that passed                 key: translator version, device, driver version and pipeline cache UUID
// A run sends only the modules the record does not hold, and also repeats a fixed one in 32 of the ones it does hold (the same ones every run: the hash's first byte is a multiple of
// 32), to show that the record still tells the truth. `--full` ignores the records and rewrites them. A record whose key is not the current one is empty. Local data, never committed.

#include <filesystem>
#include <set>
#include <string>
#include <vector>

#include "common/bytes.h"

namespace ttyd {

// The SHA-256 of a module's words (little endian), as 64 hex digits.
std::string shader_module_hash(const std::vector<u32>& spirv);

class ShaderRecord {
public:
    // `ignore` (--full): the file is not read, so every module counts as new; it is written again at save().
    ShaderRecord(const std::filesystem::path& file, std::string key, bool ignore);
    bool has(const std::string& hash) const { return hashes_.contains(hash); }
    void add(const std::string& hash) { changed_ |= hashes_.insert(hash).second; }
    void remove(const std::string& hash) { changed_ |= hashes_.erase(hash) > 0; }  // a recorded module that failed when it was sampled again: the record no longer holds it
    // The fixed sample of the recorded ones that is repeated in every run: one in 32.
    static bool sampled(const std::string& hash);
    // Writes the file when it changed (sorted, so the same set gives the same bytes).
    void save();
    u64 size() const { return hashes_.size(); }
    const std::string& key() const { return key_; }

private:
    std::filesystem::path file_;
    std::string key_;
    std::set<std::string> hashes_;
    bool changed_ = false;
};

// What every record of the compile and flow checks counts, for the report.
struct RecordCounts {
    u64 total = 0;        // the modules of the run
    u64 from_record = 0;  // taken on the record's word
    u64 sampled = 0;      // recorded and repeated anyway (the fixed sample)
    u64 done = 0;         // new modules done now
    u64 failed = 0;
};

}  // namespace ttyd
