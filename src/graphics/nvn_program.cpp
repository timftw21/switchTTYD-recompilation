// NVN programs: a program is a set of precompiled Maxwell shader stages the game points at; nothing is translated here (that is step 4).
//
// nvnProgramSetShaders gets, for each stage, a 16-byte NVNshaderData: the GPU address of the stage's code and the guest address of its
// control section (nvnProgramSetShadersExt has 24 bytes per stage, the same pair first; sdk 0x458800 and 0x458c90). The control section
// opens with {u32 magic 0x98761234, u32 version 1, u32 stage type 5..16, u32 size = 0x120, ...} (sdk 0x458230 reads the version and the type,
// the BNSH files hold the rest): in this game it is the same 288 bytes for every stage of a type, so it does not tell shaders apart.
//
// Identity: the control section's hash and the hash of the first 128 bytes of the code (the shader program header, 0x50 bytes, and the first
// instructions). The code's own length is not in the control section, and the driver never needs it (the GPU runs from the address), so the
// identity does not use one. nvn_shader_matches_report matches the identities against the BNSH files of knowledge/shader_files.tsv by
// looking for the same 128 bytes in the unpacked files, once, when the run ends.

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

}  // namespace

void nvn_programs_report(JsonWriter& json) {
    std::lock_guard lock(g_program_lock);
    std::vector<const NvnProgram*> sorted(g_programs.begin(), g_programs.end());
    std::sort(sorted.begin(), sorted.end(), [](const NvnProgram* a, const NvnProgram* b) { return a->id < b->id; });
    // The list is the first programs; their number and the distinct shaders are in the match report (a game makes tens of thousands).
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
// code must appear in a BNSH of the file (16-byte aligned: the search keys on the first 32 bytes, then compares all 128), and the stage's
// control section must be the one of the same BNSH: the 288 bytes, found 4-byte aligned. The full list goes to
// data/local/captures/latest/shader-matches.json; the report keeps the counts and the first few.
void nvn_shader_matches_report(JsonWriter& json) {
    std::vector<SeenStage> seen;
    {
        std::lock_guard lock(g_program_lock);
        seen = g_seen;
    }
    struct Match {
        std::string file;
        u64 bnsh_offset = 0, code_offset = 0;
        bool code_found = false, control_found = false;
    };
    std::vector<Match> matches(seen.size());
    u64 files_read = 0, bnsh_regions = 0;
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
                    for (u64 at = 0; at + kIdentityBytes <= size; at += 16) {
                        const auto candidates = by_prefix.find(fnv1a(begin + at, kPrefixBytes));
                        if (candidates == by_prefix.end()) continue;
                        for (const u32 index : candidates->second) {
                            if (matches[index].code_found || std::memcmp(begin + at, seen[index].identity, kIdentityBytes) != 0) continue;
                            matches[index].file = path;
                            matches[index].bnsh_offset = offset;
                            matches[index].code_offset = offset + at;
                            matches[index].code_found = true;
                        }
                    }
                    // The control section: the stage's 288 bytes in the same BNSH.
                    for (u64 at = 0; at + 16 <= size; at += 4) {
                        u32 magic;
                        std::memcpy(&magic, begin + at, 4);
                        if (magic != 0x98761234) continue;
                        u32 control_size;
                        std::memcpy(&control_size, begin + at + 12, 4);
                        if (control_size < 24 || control_size > 0x1000 || at + control_size > size) continue;
                        const u64 hash = fnv1a(begin + at, control_size);
                        for (size_t i = 0; i < seen.size(); ++i)
                            if (matches[i].code_found && matches[i].bnsh_offset == offset && matches[i].file == path && seen[i].meta.control_hash == hash) matches[i].control_found = true;
                    }
                }
            }
        } catch (const std::exception& e) {
            error = e.what();
        }
    }
    u64 code_matched = 0, both = 0;
    std::set<std::string> files;
    for (const Match& m : matches) {
        code_matched += m.code_found;
        both += m.code_found && m.control_found;
        if (m.code_found) files.insert(m.file);
    }

    // The full list: its own file.
    JsonWriter list;
    list.begin_object().field("shaders_set", seen.size()).field("code_matched", code_matched).field("code_and_control_matched", both).key("shaders").begin_array();
    for (size_t i = 0; i < seen.size(); ++i) {
        const NvnShaderStage& s = seen[i].meta;
        list.begin_object().field("type", s.stage).field("control_hash", std::format("{:016x}", s.control_hash)).field("code_head_hash", std::format("{:016x}", s.code_hash));
        if (matches[i].code_found)
            list.key("bnsh").begin_object().field("file", matches[i].file).field("bnsh_offset", matches[i].bnsh_offset).field("code_offset", matches[i].code_offset).field("control_in_bnsh", matches[i].control_found).end_object();
        else
            list.key("bnsh").null();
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
    json.field("identity", "FNV-1a of the first 128 bytes of the code and of the 288-byte control section").field("full_list", display(list_path));
    if (!error.empty()) json.field("error", error);
    json.key("first").begin_array();
    for (size_t i = 0; i < seen.size() && i < 12; ++i) {
        json.begin_object().field("type", seen[i].meta.stage).field("code_head_hash", std::format("{:016x}", seen[i].meta.code_hash));
        if (matches[i].code_found) json.field("file", matches[i].file).field("code_offset", matches[i].code_offset);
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

// int nvnProgramGetSubtileSize(const NVNprogram*): the driver returns the first byte of the program, which nothing sets here
NVN_FN(ProgramGetSubtileSize) { set_result(c, 0); }

namespace ttyd {
void nvn_link_program() {}
}  // namespace ttyd
