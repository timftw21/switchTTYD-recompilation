// ttyd-tool shader --survey and --translate (shader_census.h): the translator run over the game's distinct stages.

#include <algorithm>
#include <chrono>
#include <cstring>
#include <map>
#include <print>
#include <set>
#include <unordered_map>

#include "common/memory.h"
#include <memory>

#include "graphics/shader_census.h"
#include "graphics/shader_create.h"
#include "graphics/shader_translate.h"
#include "graphics/spirv_tools.h"
#include "graphics/vk_device.h"

namespace ttyd {

// ---- --survey: which bits of each instruction form the game's shaders use -------------------------------------------------------------------

int command_shader_survey(const InstallPaths& paths, const ShaderOptions& options, JsonWriter& result) {
    struct Use {
        u64 count = 0, any = 0, all = ~u64{0};
        std::map<u64, u64> by_value;  // bits 44..58 (the modifier area): value -> count (capped)
        u64 bit_count[64] = {};
        std::string example;  // hash and blob offset of the first instruction of the form
        std::map<u64, u64> combos;  // --only: bits 35..38 and 48..57 together (what the modifiers of the form are)
    };
    std::map<std::string, Use> uses;
    shader_blobs_for_each(paths, [&](const ShaderBlob& blob) {
        ShaderStage stage;
        std::string problem;
        if (!shader_blob_to_stage(blob, stage, problem)) return;
        for (const MxInst& inst : stage.code.insts) {
            if (!inst.known()) continue;
            Use& u = uses[std::format("{}.{}", mx_name(inst.op), mx_form_name(inst.form))];
            if (u.count++ == 0) u.example = std::format("{}@0x{:x}", blob.hash.substr(0, 12), inst.offset + stage.code_start);
            u.any |= inst.word;
            u.all &= inst.word;
            for (u32 b = 0; b < 64; ++b) u.bit_count[b] += (inst.word >> b) & 1;
            if (!options.only.empty()) ++u.combos[mx_bits(inst.word, 35, 4) | (mx_bits(inst.word, 48, 11) << 4)];
            if (u.by_value.size() < 64 || u.by_value.contains(mx_bits(inst.word, 44, 15))) ++u.by_value[mx_bits(inst.word, 44, 15)];
        }
    });
    result.field("mode", "survey").field("ok", true);
    result.key("forms").begin_array();
    for (const auto& [name, u] : uses) {
        if (!options.only.empty()) {  // --only a,b: the forms whose name contains any of the texts
            bool wanted = false;
            for (size_t from = 0; from <= options.only.size() && !wanted;) {
                const size_t comma = std::min(options.only.find(',', from), options.only.size());
                wanted = name.find(options.only.substr(from, comma - from)) != std::string::npos;
                from = comma + 1;
            }
            if (!wanted) continue;
        }
        result.begin_object().field("form", name).field("count", u.count).field("example", u.example).field("bits_ever_set", std::format("0x{:016x}", u.any)).field("bits_always_set", std::format("0x{:016x}", u.all));
        result.key("bit_counts_from_bit_0").begin_array();  // how many of the form's words have each bit set
        for (u32 b = 0; b < 64; ++b) result.value(u.bit_count[b]);
        result.end_array();
        if (!options.only.empty()) {
            result.key("combos_bits_35_38_and_48_58").begin_array();
            std::vector<std::pair<u64, u64>> c(u.combos.begin(), u.combos.end());
            std::sort(c.begin(), c.end(), [](const auto& a, const auto& b) { return a.second > b.second; });
            for (size_t i = 0; i < c.size() && i < 30; ++i) result.value(std::format("{:x}:{}", c[i].first, c[i].second));
            result.end_array();
        }
        result.key("bits_44_to_58").begin_array();
        std::vector<std::pair<u64, u64>> rows(u.by_value.begin(), u.by_value.end());
        std::sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) { return a.second > b.second; });
        for (size_t i = 0; i < rows.size() && i < 12; ++i) result.value(std::format("0x{:04x}:{}", rows[i].first, rows[i].second));
        result.end_array().end_object();
    }
    result.end_array();
    return 0;
}

// ---- --translate ------------------------------------------------------------------------------------------------------------------------------------

namespace {

std::string interface_text(const std::vector<ShaderAttribute>& list) {
    std::string out;
    for (const ShaderAttribute& a : list) out += std::format("{}{}:{:x}:{}", out.empty() ? "" : ",", a.location, a.component_mask, a.interpolation);
    return out.empty() ? "-" : out;
}

// Writes `bytes` to `path` unless the file already holds exactly them; true when the file changed.
bool write_if_changed(const fs::path& path, const std::vector<u8>& bytes) {
    std::error_code ignored;
    if (fs::exists(path, ignored)) {
        try {
            if (read_file(path) == bytes) return false;
        } catch (...) {
        }
    }
    write_file(path, bytes);
    return true;
}

struct Queue {
    u32 stages = 0;
    std::string example_hash;
    u32 example_offset = 0;
    u64 instances = 0;
};

}  // namespace

int command_shader_translate(const InstallPaths& paths, const ShaderOptions& options, JsonWriter& result) {
    using Clock = std::chrono::steady_clock;
    const fs::path directory = paths.local / "shaders";
    std::error_code ignored;
    fs::create_directories(directory, ignored);

    struct Row {
        std::string hash;
        ShaderKind kind;
        bool ok;
        FlowTier tier;
        std::string tier_reason;
        u32 blocks, instructions;
        u64 spirv_bytes;
        ShaderInterface iface;
        std::string error;
    };
    std::vector<Row> rows;
    std::map<std::string, Queue> queue;
    u64 stages = 0, translated = 0, blocked = 0, malformed = 0, invalid = 0, files_changed = 0, files_unchanged = 0, files_removed = 0;
    u64 tier_counts[3] = {}, by_kind[kShaderKindCount] = {}, translated_by_kind[kShaderKindCount] = {};
    std::vector<std::string> invalid_messages, malformed_messages;
    double translate_seconds = 0, validate_seconds = 0;
    bool validator_available = true;
    std::string validator_why;
    std::set<std::string> kept;
    u64 spirv_total = 0, instructions_total = 0;
    const auto started = Clock::now();
    std::unique_ptr<ShaderObjectCreator> creator;
    if (options.create) creator = std::make_unique<ShaderObjectCreator>();
    std::vector<std::string> create_failures;

    shader_blobs_for_each(paths, [&](const ShaderBlob& blob) {
        if (!options.only.empty() && !blob.hash.starts_with(options.only)) return;
        ++stages;
        ShaderStage stage;
        std::string problem;
        Row row{blob.hash, static_cast<ShaderKind>(blob.slot), false, FlowTier::Straight, {}, 0, 0, 0, {}, {}};
        ++by_kind[blob.slot];
        if (!shader_blob_to_stage(blob, stage, problem)) {
            ++malformed;
            row.error = problem;
            if (malformed_messages.size() < 10) malformed_messages.push_back(blob.hash.substr(0, 12) + ": " + problem);
            rows.push_back(std::move(row));
            return;
        }
        const auto t0 = Clock::now();
        TranslateResult r = translate_shader(stage);
        translate_seconds += std::chrono::duration<double>(Clock::now() - t0).count();
        row.iface = r.iface;
        row.tier = r.iface.tier;
        row.tier_reason = r.iface.tier_reason;
        row.blocks = r.iface.blocks;
        row.instructions = r.iface.instructions;
        row.error = r.error;
        instructions_total += r.iface.instructions;
        if (!r.error.empty() && r.spirv.empty()) {
            ++malformed;
            if (malformed_messages.size() < 10) malformed_messages.push_back(blob.hash.substr(0, 12) + ": " + r.error);
        }
        for (const Unsupported& u : r.iface.unsupported) {
            Queue& q = queue[u.what];
            if (q.stages++ == 0) {
                q.example_hash = blob.hash;
                q.example_offset = u.offset;
            }
            q.instances += u.count;
        }
        if (!r.iface.unsupported.empty()) ++blocked;
        if (r.ok) {
            const auto v0 = Clock::now();
            std::string message;
            bool available = true;
            const bool valid = spirv_validate(r.spirv, message, available);
            validate_seconds += std::chrono::duration<double>(Clock::now() - v0).count();
            if (!available) {
                validator_available = false;
                validator_why = message;
            } else if (!valid) {
                ++invalid;
                if (invalid_messages.size() < 10) invalid_messages.push_back(blob.hash.substr(0, 12) + ": " + message);
            } else {
                if (creator) {
                    std::string why;
                    if (!creator->add(blob.hash, row.kind, r.spirv, why) && create_failures.size() < 10) create_failures.push_back(blob.hash.substr(0, 12) + ": " + why);
                }
                row.ok = true;
                ++translated;
                ++translated_by_kind[blob.slot];
                ++tier_counts[static_cast<u32>(r.iface.tier)];
                std::vector<u8> bytes(r.spirv.size() * 4);
                std::memcpy(bytes.data(), r.spirv.data(), bytes.size());
                row.spirv_bytes = bytes.size();
                spirv_total += bytes.size();
                const fs::path file = directory / (blob.hash + ".spv");
                kept.insert(blob.hash + ".spv");
                (write_if_changed(file, bytes) ? files_changed : files_unchanged) += 1;
            }
        }
        rows.push_back(std::move(row));
    });

    // the index, and the files of stages that no longer translate
    std::string index = "hash\tkind\ttranslated\ttier\ttier_reason\tblocks\tinstructions\tspirv_bytes\tbanks\treads_c1\tindirect_c1\tinputs\toutputs\tcolor_targets\tflags\tunsupported\n";
    for (const Row& r : rows) {
        std::string flags;
        auto flag = [&](bool on, const char* name) {
            if (on) flags += std::string(flags.empty() ? "" : ",") + name;
        };
        flag(r.iface.writes_depth, "writes_depth");
        flag(r.iface.writes_sample_mask, "writes_sample_mask");
        flag(r.iface.kills, "kills");
        flag(r.iface.reads_frag_coord, "reads_frag_coord");
        flag(r.iface.reads_front_facing, "reads_front_facing");
        flag(r.iface.reads_point_coord, "reads_point_coord");
        flag(r.iface.writes_position, "writes_position");
        flag(r.iface.writes_point_size, "writes_point_size");
        flag(r.iface.writes_layer, "writes_layer");
        flag(r.iface.writes_viewport, "writes_viewport");
        flag(r.iface.reads_vertex_id, "reads_vertex_id");
        flag(r.iface.reads_instance_id, "reads_instance_id");
        if (r.iface.clip_distances) flags += std::format("{}clip_distances=0x{:x}", flags.empty() ? "" : ",", r.iface.clip_distances);
        std::string unsupported;
        for (const Unsupported& u : r.iface.unsupported) unsupported += (unsupported.empty() ? "" : "; ") + u.what;
        index += std::format("{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t0x{:x}\t{}\t{}\t{}\t{}\t0x{:x}\t{}\t{}\n", r.hash, shader_kind_name(r.kind), r.ok ? 1 : 0, flow_tier_name(r.tier), r.tier_reason.empty() ? "-" : r.tier_reason,
                             r.blocks, r.instructions, r.spirv_bytes, r.iface.banks_used, r.iface.reads_c1 ? 1 : 0, r.iface.indirect_c1 ? 1 : 0, interface_text(r.iface.inputs), interface_text(r.iface.outputs),
                             r.iface.color_targets, flags.empty() ? "-" : flags, unsupported.empty() ? "-" : unsupported);
    }
    if (options.only.empty()) {
        std::vector<u8> bytes(index.begin(), index.end());
        (write_if_changed(directory / "index.tsv", bytes) ? files_changed : files_unchanged) += 1;
        for (const auto& entry : fs::directory_iterator(directory, ignored)) {
            if (entry.path().extension() != ".spv") continue;
            if (!kept.contains(entry.path().filename().string())) {
                fs::remove(entry.path(), ignored);
                ++files_removed;
            }
        }
    }

    std::vector<std::pair<std::string, Queue>> ranked(queue.begin(), queue.end());
    std::sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) { return a.second.stages != b.second.stages ? a.second.stages > b.second.stages : a.first < b.first; });
    const double total_seconds = std::chrono::duration<double>(Clock::now() - started).count();
    const bool ok = validator_available && invalid == 0 && malformed == 0;
    result.field("mode", "translate").field("ok", ok);
    result.key("stages").begin_object().field("distinct", stages).field("translated_and_valid", translated).field("blocked_by_unsupported_instructions", blocked).field("malformed", malformed);
    result.field("invalid_spirv", invalid).field("spirv_validator_available", validator_available);
    if (!validator_available) result.field("spirv_validator_problem", validator_why);
    result.key("by_kind").begin_object();
    for (u32 k = 0; k < kShaderKindCount; ++k) result.key(shader_kind_name(static_cast<ShaderKind>(k))).begin_object().field("distinct", by_kind[k]).field("translated", translated_by_kind[k]).end_object();
    result.end_object().end_object();
    result.key("control_flow").begin_object().field("straight", tier_counts[0]).field("structured", tier_counts[1]).field("dispatcher", tier_counts[2]);
    result.field("note", "straight is a single block; structured counts straight too in the brief's sense (structured or straight vs dispatcher): see structured_or_straight").field("structured_or_straight", tier_counts[0] + tier_counts[1]).end_object();
    result.key("timing").begin_object().field("translate_seconds", translate_seconds).field("validate_seconds", validate_seconds).field("total_seconds", total_seconds).field("instructions_translated_or_attempted", instructions_total);
    result.field("spirv_bytes", spirv_total).end_object();
    result.key("files").begin_object().field("directory", display(directory)).field("written_changed", files_changed).field("unchanged", files_unchanged).field("removed", files_removed).end_object();
    result.key("m3b_queue").begin_array();
    for (const auto& [what, q] : ranked)
        result.begin_object().field("blocker", what).field("stages_blocked", q.stages).field("instances", q.instances).field("example_stage", q.example_hash).field("example_offset", std::format("0x{:x}", q.example_offset)).end_object();
    result.end_array();
    result.key("first_invalid").begin_array();
    for (const std::string& m : invalid_messages) result.value(m);
    result.end_array().key("first_malformed").begin_array();
    for (const std::string& m : malformed_messages) result.value(m);
    result.end_array();
    std::println(stderr, "shader translate: {} stages, {} translated and valid, {} blocked, {} invalid, {} malformed; structured/straight {} dispatcher {}; translate {:.1f} s, validate {:.1f} s", stages, translated, blocked, invalid, malformed,
                 tier_counts[0] + tier_counts[1], tier_counts[2], translate_seconds, validate_seconds);
    bool create_ok = true;
    if (creator) {
        create_ok = creator->failed() == 0;
        result.key("create").begin_object().field("shader_objects_created", creator->created()).field("failed", creator->failed()).field("driver_compile_seconds", creator->seconds());
        result.field("device", std::string(vk().properties.deviceName)).key("first_failures").begin_array();
        for (const std::string& m : create_failures) result.value(m);
        result.end_array().end_object();
        std::println(stderr, "shader create: {} shader objects, {} failed, {:.1f} s in the driver", creator->created(), creator->failed(), creator->seconds());
    }
    return ok && create_ok ? 0 : 1;
}

}  // namespace ttyd
