// NVN programs: a program is a set of precompiled Maxwell shader stages the game points at; nothing is translated here (that is step 4).
//
// nvnProgramSetShaders gets, for each stage, a 16-byte NVNshaderData: the GPU address of the stage's code and the guest address of its
// control section (nvnProgramSetShadersExt has 24 bytes per stage, the same pair first; sdk 0x458800 and 0x458c90). The control section
// opens with {u32 magic 0x98761234, u32 version 1, u32 stage type 5..16, u32 size = 0x120, ...} (sdk 0x458230 reads the version and the type,
// the BNSH files hold the rest): in this game it is the same 288 bytes for every stage of a type, so it does not tell shaders apart.
//
// Identity: the control section's hash and the hash of the first 128 bytes of the code (the shader program header, 0x50 bytes, and the first
// instructions). The code's own length is not in the control section (it is the same 288 bytes for every stage here), and the driver never
// needs it (the GPU runs from the address), so the identity the game's calls give does not use one. nvn_shader_matches_report matches the
// identities against the BNSH files of knowledge/shader_files.tsv by looking for the same 128 bytes in the unpacked files, once, when the run
// ends; the BNSH's own record of each code blob gives its size, which tells apart a head that several variations share with different code.

#include <algorithm>
#include <cstring>
#include <map>
#include <set>
#include <string>
#include <unordered_map>
#include <unordered_set>

#define ZSTD_STATIC_LINKING_ONLY  // zstd is linked statically, as in the census (src/install/assets.cpp)
#include <zstd.h>

#include "graphics/capture.h"
#include "graphics/nvn_internal.h"
#include "graphics/nvn_objects.h"
#include "graphics/nvn_programs.h"
#include "graphics/vk_shaders.h"

namespace ttyd {

namespace {

constexpr u64 kIdentityBytes = 128;  // how much of the code names a shader
constexpr u64 kPrefixBytes = 32;     // the part of it the file search keys on
constexpr size_t kProgramListCap = 256;

std::mutex g_program_lock;
std::set<NvnProgram*> g_programs;  // live programs

// A shader the game set, kept for the match against the BNSH files.
struct SeenStage {
    NvnShaderStage meta;
    u8 identity[kIdentityBytes] = {};  // the code's first 128 bytes
};
std::vector<SeenStage> g_seen;                 // distinct (control, code head) pairs, in the order first set
std::unordered_set<u64> g_seen_keys;           // control hash mixed with code head hash

// A 64-bit FNV-1a hash: a shader's identity in the reports.
u64 fnv1a(const void* data, u64 size) {
    const u8* bytes = static_cast<const u8*>(data);
    u64 hash = 0xcbf29ce484222325ull;
    for (u64 i = 0; i < size; ++i) hash = (hash ^ bytes[i]) * 0x100000001b3ull;
    return hash;
}

NvnShaderStage describe_stage(Context& c, u64 code_address, u64 control) {
    NvnShaderStage stage;
    stage.code_address = code_address;
    stage.control = control;
    const u32* words = reinterpret_cast<const u32*>(control);
    if (words[0] != 0x98761234 || words[1] != 1) nvn_unsupported(c, "nvnProgramSetShaders", "a control section with another magic or version than the driver knows (0x98761234, 1)");
    stage.stage = words[2];
    stage.control_size = words[3];
    stage.control_hash = fnv1a(words, stage.control_size);
    stage.code_size = kIdentityBytes;
    const u8* code = static_cast<const u8*>(nvn_gpu_memory(code_address, kIdentityBytes));
    stage.code_hash = code ? fnv1a(code, kIdentityBytes) : 0;
    if (code && vk_shaders_loaded()) stage.row = vk_shader_identify(code_address, stage.code_hash);  // the stage of the translated shader files (step 4 M4)
    if (code) {
        std::lock_guard lock(g_program_lock);
        if (g_seen_keys.insert(stage.control_hash * 0x9E3779B97F4A7C15ull ^ stage.code_hash).second) {
            SeenStage seen;
            seen.meta = stage;
            std::memcpy(seen.identity, code, kIdentityBytes);
            g_seen.push_back(seen);
        }
    }
    return stage;
}

// Decompresses one RomFS shader file (a zstd frame) the way step 1's census did.
std::vector<u8> unpack_shader_file(const fs::path& path) {
    const std::vector<u8> packed = read_file(path);
    const unsigned long long size = ZSTD_findDecompressedSize(packed.data(), packed.size());
    if (size == ZSTD_CONTENTSIZE_ERROR || size == ZSTD_CONTENTSIZE_UNKNOWN) fail("{}: not a zstd frame with a known size", display(path));
    std::vector<u8> out(size);
    const size_t got = ZSTD_decompress(out.data(), out.size(), packed.data(), packed.size());
    if (ZSTD_isError(got) || got != size) fail("{}: zstd error", display(path));
    return out;
}

constexpr u32 kControlMagic = 0x98761234;
constexpr size_t kOccurrenceCap = 16;  // occurrences kept for the report of one stage (all of them are counted)

// The BNSH's own record of a stage's code, found in the data of every variation: {u64 control section offset, u64 code offset, u32 code
// size}, 8-byte aligned, all offsets in the BNSH. The control offset names a section that opens with kControlMagic; the code offset is
// where the code's blob begins (16-byte aligned) and the size is the blob's whole size. Evidence: every head the game's stages matched
// had one such record (the report counts those that have not).
struct BnshRecord {
    u64 control = 0;
    u32 code_size = 0;
};

std::unordered_map<u64, BnshRecord> find_records(const u8* begin, u64 size, u64& conflicts) {
    std::unordered_map<u64, BnshRecord> records;
    for (u64 at = 8; at + 12 <= size; at += 8) {
        u64 control, code;
        u32 code_size;
        std::memcpy(&control, begin + at - 8, 8);
        std::memcpy(&code, begin + at, 8);
        std::memcpy(&code_size, begin + at + 8, 4);
        if (code_size < kIdentityBytes || (code & 15) != 0 || code > size || code_size > size - code) continue;
        if (control > size || size - control < 16) continue;
        u32 magic;
        std::memcpy(&magic, begin + control, 4);
        if (magic != kControlMagic) continue;
        const auto [entry, added] = records.emplace(code, BnshRecord{control, code_size});
        if (!added && entry->second.code_size != code_size) ++conflicts;
    }
    return records;
}

// Where the head of a stage was found: the code blob of one variation of a BNSH.
struct Occurrence {
    std::string file;
    u64 bnsh_offset = 0, code_offset = 0;  // the BNSH in the file, and the code's first byte in the file
    u32 code_size = 0;                     // from the BNSH's record of this code; 0 when no record names it
    u64 code_hash = 0;                     // FNV-1a of the whole code (code_size bytes); 0 when the size is unknown
    bool control_found = false;            // the control section the record names is the one the game passed
};

// What the BNSH files say about one stage the game set.
struct Match {
    std::vector<Occurrence> occurrences;  // the first kOccurrenceCap
    u64 occurrence_count = 0;
    u64 unsized = 0;                      // occurrences without a record
    std::set<std::pair<u32, u64>> codes;  // the distinct (size, hash) of the occurrences with a size
    // The game's own memory settles which code is the stage's: the whole code at the address the game gave, as long as the record's size,
    // equals the BNSH's bytes. The first such occurrence is kept; equal_count counts all of them (variations that share the same code).
    bool resolved = false;
    Occurrence settled;
    u64 equal_count = 0;
    bool found() const { return occurrence_count != 0; }
    bool ambiguous() const { return codes.size() > 1; }  // the same head, different code after it
    const Occurrence& best() const { return resolved ? settled : occurrences.front(); }
};

}  // namespace

void nvn_programs_report(JsonWriter& json, u64 after_id) {
    std::lock_guard lock(g_program_lock);
    std::vector<const NvnProgram*> sorted;
    for (const NvnProgram* program : g_programs)
        if (program->id > after_id) sorted.push_back(program);
    std::sort(sorted.begin(), sorted.end(), [](const NvnProgram* a, const NvnProgram* b) { return a->id < b->id; });
    // The list is the first of the new programs; their number and the distinct shaders are in the match report (a game makes tens of thousands).
    for (size_t i = 0; i < sorted.size() && i < kProgramListCap; ++i) {
        const NvnProgram* program = sorted[i];
        json.begin_object().field("id", program->id).key("stages").begin_array();
        for (const NvnShaderStage& stage : program->stages) {
            json.begin_object().field("type", stage.stage).field("code_address", std::format("0x{:016x}", stage.code_address));
            json.field("control_hash", std::format("{:016x}", stage.control_hash)).field("code_head_hash", std::format("{:016x}", stage.code_hash)).end_object();
        }
        json.end_array().end_object();
    }
}

u64 nvn_programs_live() {
    std::lock_guard lock(g_program_lock);
    return g_programs.size();
}

// Looks for each shader the game set in the BNSH files of knowledge/shader_files.tsv, where step 1 found them: the first 128 bytes of the
// code must appear in a BNSH of the file (16-byte aligned: the search keys on the first 32 bytes, then compares all 128). Every place the
// head is found counts (an occurrence: one variation's code blob). The BNSH's own record of the blob gives its size, so the whole code is
// hashed, and the record's control section must be the 288 bytes the game passed. A head that occurs where the code after it differs is
// ambiguous: the game's memory (the whole code at the address it set) then says which occurrence is the stage's. The full list goes to
// data/local/captures/latest/shader-matches.json; the report keeps the counts and the first few.
void nvn_shader_matches_report(JsonWriter& json) {
    std::vector<SeenStage> seen;
    {
        std::lock_guard lock(g_program_lock);
        seen = g_seen;
    }
    std::vector<Match> matches(seen.size());
    u64 files_read = 0, bnsh_regions = 0, records_seen = 0, records_conflicting = 0;
    std::string error;
    const NvnOptions& options = nvn_options();
    if (!seen.empty() && fs::exists(options.shader_files)) {
        try {
            const std::vector<u8> table = read_file(options.shader_files);
            const std::string_view text(reinterpret_cast<const char*>(table.data()), table.size());
            std::map<std::string, std::vector<std::pair<u64, u64>>> regions;  // path -> (offset, size) of each BNSH
            size_t line_start = text.find('\n') + 1;
            while (line_start < text.size()) {
                size_t end = text.find('\n', line_start);
                if (end == std::string_view::npos) end = text.size();
                const std::string_view line = text.substr(line_start, end - line_start);
                line_start = end + 1;
                std::string_view column[3];
                size_t from = 0;
                for (std::string_view& field : column) {
                    const size_t tab = line.find('\t', from);
                    field = line.substr(from, tab == std::string_view::npos ? std::string_view::npos : tab - from);
                    from = tab == std::string_view::npos ? line.size() : tab + 1;
                }
                if (column[0].empty()) continue;
                regions[std::string(column[0])].emplace_back(std::strtoull(std::string(column[1]).c_str(), nullptr, 0), std::strtoull(std::string(column[2]).c_str(), nullptr, 0));
            }
            // The shaders by the hash of their first 32 code bytes; several can share one (the program header is alike).
            std::unordered_map<u64, std::vector<u32>> by_prefix;
            for (u32 i = 0; i < seen.size(); ++i) by_prefix[fnv1a(seen[i].identity, kPrefixBytes)].push_back(i);
            for (const auto& [path, list] : regions) {
                const std::vector<u8> data = unpack_shader_file(options.romfs_root / utf8_path(path));
                ++files_read;
                for (const auto& [offset, size] : list) {
                    ++bnsh_regions;
                    if (offset + size > data.size()) continue;
                    const u8* begin = data.data() + offset;
                    const std::unordered_map<u64, BnshRecord> records = find_records(begin, size, records_conflicting);
                    records_seen += records.size();
                    for (u64 at = 0; at + kIdentityBytes <= size; at += 16) {
                        const auto candidates = by_prefix.find(fnv1a(begin + at, kPrefixBytes));
                        if (candidates == by_prefix.end()) continue;
                        for (const u32 index : candidates->second) {
                            if (std::memcmp(begin + at, seen[index].identity, kIdentityBytes) != 0) continue;
                            Occurrence found;
                            found.file = path;
                            found.bnsh_offset = offset;
                            found.code_offset = offset + at;
                            Match& match = matches[index];
                            ++match.occurrence_count;
                            if (const auto record = records.find(at); record != records.end()) {
                                found.code_size = record->second.code_size;
                                found.code_hash = fnv1a(begin + at, found.code_size);
                                match.codes.emplace(found.code_size, found.code_hash);
                                // The control section the record names: the 288 bytes (its own size word, +12) the game passed.
                                u32 control_size;
                                std::memcpy(&control_size, begin + record->second.control + 12, 4);
                                found.control_found = control_size >= 24 && control_size <= 0x1000 && record->second.control + control_size <= size &&
                                                      fnv1a(begin + record->second.control, control_size) == seen[index].meta.control_hash;
                                // The game's memory: the whole code at the address it set, for this occurrence's size.
                                const void* game = nvn_gpu_memory(seen[index].meta.code_address, found.code_size);
                                if (game && std::memcmp(game, begin + at, found.code_size) == 0) {
                                    ++match.equal_count;
                                    if (!match.resolved) {
                                        match.settled = found;
                                        match.resolved = true;
                                    }
                                }
                            } else {
                                ++match.unsized;
                            }
                            if (match.occurrences.size() < kOccurrenceCap) match.occurrences.push_back(std::move(found));
                        }
                    }
                }
            }
        } catch (const std::exception& e) {
            error = e.what();
        }
    }
    // A head that occurs with different code after it is ambiguous; the whole code of the game's memory settles it (see Match).
    std::vector<size_t> ambiguous;
    u64 ambiguous_resolved = 0, whole_code_matched = 0, shared_code = 0;
    u64 code_matched = 0, both = 0, several = 0, unsized_heads = 0;
    std::set<std::string> files;
    for (size_t i = 0; i < seen.size(); ++i) {
        const Match& m = matches[i];
        if (m.ambiguous()) {
            ambiguous.push_back(i);
            ambiguous_resolved += m.resolved;
        }
        if (!m.found()) continue;
        ++code_matched;
        both += m.best().control_found;
        several += m.occurrence_count > 1;
        unsized_heads += m.unsized != 0;
        whole_code_matched += m.resolved;
        shared_code += m.equal_count > 1;
        files.insert(m.best().file);
    }

    // The full list: its own file.
    JsonWriter list;
    list.begin_object().field("shaders_set", seen.size()).field("code_matched", code_matched).field("code_and_control_matched", both);
    list.field("ambiguous", ambiguous.size()).key("shaders").begin_array();
    for (size_t i = 0; i < seen.size(); ++i) {
        const NvnShaderStage& s = seen[i].meta;
        const Match& m = matches[i];
        list.begin_object().field("type", s.stage).field("control_hash", std::format("{:016x}", s.control_hash)).field("code_head_hash", std::format("{:016x}", s.code_hash));
        if (m.found()) {
            const Occurrence& o = m.best();
            list.key("bnsh").begin_object().field("file", o.file).field("bnsh_offset", o.bnsh_offset).field("code_offset", o.code_offset).field("code_size", o.code_size);
            list.field("control_in_bnsh", o.control_found).field("occurrences", m.occurrence_count).field("distinct_codes", m.codes.size()).field("ambiguous", m.ambiguous());
            list.field("whole_code_equal", m.equal_count).end_object();
        } else {
            list.key("bnsh").null();
        }
        list.end_object();
    }
    list.end_array().end_object();
    const fs::path list_path = options.capture_dir / "shader-matches.json";
    try {
        write_text(list_path, list.text());
    } catch (...) {
    }

    json.key("shader_matches").begin_object();
    json.field("programs_created", nvn_registry().created[static_cast<size_t>(NvnKind::Program)]).field("distinct_shader_stages", seen.size());
    json.field("matched_by_code_head", code_matched).field("matched_and_control_found", both).field("unmatched", seen.size() - code_matched);
    json.field("files_with_matches", files.size()).field("shader_files_read", files_read).field("bnsh_regions_searched", bnsh_regions);
    json.field("bnsh_code_records", records_seen).field("records_with_two_sizes", records_conflicting).field("stages_whose_head_has_no_record", unsized_heads);
    json.field("stages_found_in_several_places", several).field("ambiguous", ambiguous.size()).field("ambiguous_settled_by_whole_code", ambiguous_resolved);
    json.field("stages_whose_whole_code_equals_a_bnsh_code", whole_code_matched).field("stages_whose_code_is_in_several_variations", shared_code);
    json.field("identity", "FNV-1a of the first 128 bytes of the code and of the 288-byte control section; the whole code (the BNSH record's size) tells apart a head that repeats").field("full_list", display(list_path));
    if (!error.empty()) json.field("error", error);
    json.key("ambiguous_first").begin_array();  // a head with several different codes after it
    for (size_t k = 0; k < ambiguous.size() && k < 5; ++k) {
        const size_t i = ambiguous[k];
        json.begin_object().field("type", seen[i].meta.stage).field("code_head_hash", std::format("{:016x}", seen[i].meta.code_hash)).field("occurrences", matches[i].occurrence_count);
        json.field("distinct_codes", matches[i].codes.size()).field("settled_by_whole_code", matches[i].resolved).field("variations_with_that_code", matches[i].equal_count).key("places").begin_array();
        for (size_t p = 0; p < matches[i].occurrences.size() && p < 4; ++p) {
            const Occurrence& o = matches[i].occurrences[p];
            json.begin_object().field("file", o.file).field("code_offset", o.code_offset).field("code_size", o.code_size).field("code_hash", std::format("{:016x}", o.code_hash)).end_object();
        }
        json.end_array();
        if (matches[i].resolved) {
            const Occurrence& o = matches[i].settled;
            json.key("settled_place").begin_object().field("file", o.file).field("code_offset", o.code_offset).field("code_size", o.code_size).field("code_hash", std::format("{:016x}", o.code_hash)).end_object();
        }
        json.end_object();
    }
    json.end_array();
    json.key("first").begin_array();
    for (size_t i = 0; i < seen.size() && i < 12; ++i) {
        json.begin_object().field("type", seen[i].meta.stage).field("code_head_hash", std::format("{:016x}", seen[i].meta.code_hash));
        if (matches[i].found()) json.field("file", matches[i].best().file).field("code_offset", matches[i].best().code_offset);
        else json.key("file").null();
        json.end_object();
    }
    json.end_array().end_object();
}

}  // namespace ttyd

using namespace ttyd;

// bool nvnProgramInitialize(NVNprogram*, NVNdevice*)
NVN_FN(ProgramInitialize) {
    const u64 storage = arg(c, 0);
    auto* program = new NvnProgram();
    nvn_register_object(*program, storage);
    std::memset(reinterpret_cast<void*>(storage), 0, 16);
    nvn_set_object(storage, program);
    {
        std::lock_guard lock(g_program_lock);
        g_programs.insert(program);
    }
    set_result(c, 1);
}

NVN_FN(ProgramFinalize) {
    const u64 storage = arg(c, 0);
    NvnProgram* program = nvn_object_at<NvnProgram>(storage);
    {
        std::lock_guard lock(g_program_lock);
        g_programs.erase(program);
    }
    nvn_unregister_object(*program);
    nvn_set_object<NvnProgram>(storage, nullptr);
    delete program;
}

// bool nvnProgramSetShaders(NVNprogram*, int count, const NVNshaderData* shaders): NVNshaderData is { NVNbufferAddress data; const void* control; }
NVN_FN(ProgramSetShaders) {
    NvnProgram* program = nvn_object_at<NvnProgram>(arg(c, 0));
    const s32 count = static_cast<s32>(arg32(c, 1));
    const u64* shaders = arg_ptr<const u64>(c, 2);
    program->stages.clear();
    for (s32 i = 0; i < count; ++i) program->stages.push_back(describe_stage(c, shaders[2 * i], shaders[2 * i + 1]));
    set_result(c, 1);
}

// bool nvnProgramSetShadersExt(NVNprogram*, int count, const NVNshaderDataExt* shaders): NVNshaderDataExt is 24 bytes, the NVNshaderData
// pair followed by one more 64-bit value per stage (the driver splits them: sdk 0x458c90). The extra value is kept as it came.
NVN_FN(ProgramSetShadersExt) {
    NvnProgram* program = nvn_object_at<NvnProgram>(arg(c, 0));
    const s32 count = static_cast<s32>(arg32(c, 1));
    const u64* shaders = arg_ptr<const u64>(c, 2);
    program->stages.clear();
    for (s32 i = 0; i < count; ++i) {
        NvnShaderStage stage = describe_stage(c, shaders[3 * i], shaders[3 * i + 1]);
        stage.extra = shaders[3 * i + 2];
        program->stages.push_back(stage);
    }
    set_result(c, 1);
}

// int nvnProgramGetSubtileSize(const NVNprogram*): the driver returns the first byte of the program (sdk 0x459020). Its own SetShaders
// (0x458620) clears that byte (0x458798) and the function it ends with (0x4792b0) stores it again (0x479aac): the high byte of the device
// record's word at +6728 held to 24 when the stage's flag byte +168 is set, 6 when +169 is set, and nothing (so 0) when neither is. The flags
// come from the driver's analysis of the shader stage objects (virtual calls at 0x45891c and 0x458930) and the record word is a hardware field
// like the ones nvn_texture.cpp lists as assumed, so no value is established here. Zero is not returned for it: the call stops the run.
NVN_FN(ProgramGetSubtileSize) {
    nvn_unsupported(c, __func__, "the subtile size is the driver's per-program analysis of its shader stages (sdk 0x479aac) and a GPU record word that no source here gives");
}

namespace ttyd {
void nvn_link_program() {}
}  // namespace ttyd
