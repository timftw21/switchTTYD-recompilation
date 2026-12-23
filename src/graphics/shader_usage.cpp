// The static facts of how a stage uses textures, images and memory (shader_usage.h).

#include "graphics/shader_usage.h"

#include <algorithm>
#include <format>
#include <map>
#include <set>

#include "common/file.h"
#include "common/json_read.h"
#include "graphics/shader_census.h"

namespace ttyd {

namespace {

u32 field(const MxInst& i, unsigned lo, unsigned n) { return static_cast<u32>(mx_bits(i.word, lo, n)); }
bool flag(const MxInst& i, unsigned n) { return mx_bits(i.word, n, 1) != 0; }

const char* dimension_name(u32 code) {
    switch (code) {
        case 0: return "1D";
        case 2: return "2D";
        case 3: return "2D array";
        case 4: return "3D";
        case 6: return "cube";
        case 7: return "cube array";
        default: return "dimension ?";
    }
}

const char* texs_mode(u32 mode) {
    static const char* const names[] = {"1D level 0", "2D", "2D level 0", "2D level", "2D compare", "2D compare level", "2D compare level 0", "2D array", "2D array level 0", "2D array compare level 0", "3D", "3D level 0", "cube", "cube level"};
    return mode < std::size(names) ? names[mode] : "mode ?";
}

const char* tlds_mode(u32 mode) {
    switch (mode) {
        case 0: return "1D level 0";
        case 1: return "1D level";
        case 2: return "2D level 0";
        case 4: return "2D level 0 with offset";
        case 5: return "2D level";
        case 6: return "2D multisample";
        case 7: return "3D level 0";
        case 8: return "2D array level 0";
        case 12: return "2D level with offset";
        default: return "mode ?";
    }
}

// The slot a bank 2 byte offset names: textures 0x20 + 8 slot below 0x120, images 0x120 + 8 slot below 0x320.
void slot_of_offset(u32 offset, bool& image, s32& slot) {
    if (offset >= 0x120 && offset < 0x320 && (offset - 0x120) % 8 == 0) {
        image = true;
        slot = static_cast<s32>((offset - 0x120) / 8);
    } else if (offset >= 0x20 && offset < 0x120 && (offset - 0x20) % 8 == 0) {
        image = false;
        slot = static_cast<s32>((offset - 0x20) / 8);
    } else {
        image = false;
        slot = -1;
    }
}

}  // namespace

ShaderUsage shader_usage_of(const std::string& hash, const ShaderStage& stage) {
    ShaderUsage u;
    u.hash = hash;
    u.kind = stage.kind;
    const std::vector<MxInst>& insts = stage.code.insts;
    u.instructions = static_cast<u32>(insts.size());
    std::map<std::string, ShaderUsageOp> ops;
    std::map<std::string, u32> memory;
    std::map<u32, u32> special;
    auto note = [&](const MxInst& i, const char* name, const char* cls, std::string detail, u32 offset, bool bindless, bool texel_offset) {
        ShaderUsageOp op;
        op.op = name;
        op.cls = cls;
        op.detail = std::move(detail);
        op.predicated = i.predicated();
        op.texel_offset = texel_offset;
        if (!bindless) slot_of_offset(offset, op.image, op.slot);
        const std::string key = std::format("{}|{}|{}|{}|{}|{}|{}|{}", op.op, op.cls, op.detail, op.image, op.slot, op.texel_offset, op.predicated, bindless ? "register" : "imm");
        ShaderUsageOp& entry = ops.try_emplace(key, op).first->second;
        ++entry.count;
    };
    for (size_t at = 0; at < insts.size(); ++at) {
        const MxInst& i = insts[at];
        switch (i.op) {
            case MxOp::TEXS: note(i, "TEXS", "sample", texs_mode(field(i, 53, 4)), field(i, 36, 13) * 4, false, false); break;
            case MxOp::TLDS: {
                const u32 mode = field(i, 53, 4);
                note(i, "TLDS", "fetch", tlds_mode(mode), field(i, 36, 13) * 4, false, mode == 4 || mode == 12);
                break;
            }
            case MxOp::TEX: {
                const bool bindless = i.form == MxForm::Bindless;
                const u32 level_bit = bindless ? 37 : 55;
                static const char* const levels[] = {"implicit level", "level 0", "bias", "level", "level 4", "level 5", "level 6", "level 7"};
                note(i, bindless ? "TEXB" : "TEX", "sample", std::format("{} {}{}", dimension_name(field(i, 28, 3)), levels[field(i, level_bit, 3)], flag(i, 50) ? " compare" : ""), field(i, 36, 13) * 4, bindless,
                     flag(i, bindless ? 36 : 54));
                break;
            }
            case MxOp::TLD: {
                const bool bindless = i.form == MxForm::Bindless;
                note(i, bindless ? "TLDB" : "TLD", "fetch", std::format("{}{}{}", dimension_name(field(i, 28, 3)), flag(i, 55) ? " level" : " level 0", flag(i, 50) ? " multisample" : ""), field(i, 36, 13) * 4, bindless, flag(i, 35));
                break;
            }
            case MxOp::TLD4: {
                const bool bindless = i.form != MxForm::None;
                note(i, "TLD4", "gather", std::format("{} component {}", dimension_name(field(i, 28, 3)), field(i, 56, 2)), field(i, 36, 13) * 4, bindless, field(i, 54, 2) != 0);
                break;
            }
            case MxOp::TLD4S: note(i, "TLD4S", "gather", std::format("2D component {}", field(i, 52, 2)), field(i, 36, 13) * 4, false, flag(i, 51)); break;
            case MxOp::TXQ: {
                const bool bindless = i.form == MxForm::Bindless;
                note(i, bindless ? "TXQB" : "TXQ", "size", std::format("query {}", field(i, 22, 6)), field(i, 36, 13) * 4, bindless, false);
                break;
            }
            case MxOp::TMML: {
                const bool bindless = i.form == MxForm::Bindless;
                note(i, bindless ? "TMMLB" : "TMML", "lod", dimension_name(field(i, 28, 3)), field(i, 36, 13) * 4, bindless, false);
                break;
            }
            case MxOp::TXD: case MxOp::TXA: note(i, mx_name(i.op), "sample", "not built by the translator", 0, true, false); break;
            case MxOp::SULD: case MxOp::SUST: case MxOp::SURED: case MxOp::SUATOM_CAS: {
                const char* name = mx_name(i.op);
                const char* cls = i.op == MxOp::SULD ? "load" : i.op == MxOp::SUST ? "store" : "atomic";
                std::string detail = std::format("dimension {}", field(i, 33, 3));
                u32 offset = 0;
                bool followed = false;
                if (flag(i, 51)) {
                    offset = field(i, 36, 13) * 4;  // the handle is the bank 2 word at the immediate index
                    followed = true;
                } else {
                    // the register form: the handle is in Rc (39..46), loaded from bank 2 by an LDC or a MOV from the constant bank before it. Walk back for the instruction that wrote the register.
                    const u32 rc = field(i, 39, 8);
                    for (size_t back = at, steps = 0; back > 0 && steps < 600; --back, ++steps) {
                        const MxInst& p = insts[back - 1];
                        if (p.op != MxOp::LDC && p.op != MxOp::MOV) continue;  // (the other instructions' first field is not always a destination)
                        if (p.rd() != rc) continue;
                        if (p.op == MxOp::LDC && field(p, 36, 5) == 2 && p.ra() == kMxRZ) {
                            offset = static_cast<u32>(mx_sbits(p.word, 20, 16));
                            followed = true;
                        } else if (p.op == MxOp::MOV && p.form == MxForm::Cbuf && p.cbuf_bank() == 2) {
                            offset = p.cbuf_offset();
                            followed = true;
                        }
                        break;
                    }
                }
                if (!followed) ++u.surface_handles_unresolved;
                note(i, name, cls, detail, offset, !followed, false);
                ++memory[name];
                break;
            }
            case MxOp::STG: case MxOp::LDG: case MxOp::ATOM: case MxOp::ATOM_CAS: case MxOp::RED: case MxOp::ATOMS: case MxOp::ATOMS_CAS: case MxOp::STS: case MxOp::LDS: case MxOp::STL: case MxOp::LDL:
                ++memory[mx_name(i.op)];
                break;
            case MxOp::S2R: ++special[field(i, 20, 8)]; break;
            case MxOp::IPA: {
                const u32 address = field(i, 28, 10);
                if (address >= 0x70 && address < 0x80) ++u.frag_coord[(address - 0x70) / 4];
                break;
            }
            default: break;
        }
    }
    for (auto& [key, op] : ops) u.ops.push_back(op);
    for (const auto& [name, n] : memory) u.memory.push_back({name, n});
    for (const auto& [reg, n] : special) u.special_registers.push_back({reg, n});
    return u;
}

void shader_usage_write(JsonWriter& json, const ShaderUsage& u) {
    json.begin_object().field("hash", u.hash).field("kind", shader_kind_name(u.kind)).field("instructions", u.instructions);
    json.key("ops").begin_array();
    for (const ShaderUsageOp& op : u.ops) {
        json.begin_object().field("op", op.op).field("class", op.cls).field("detail", op.detail).field("handle", op.slot < 0 ? "register" : op.image ? "image" : "texture");
        if (op.slot >= 0) json.field("slot", op.slot);
        json.field("texel_offset", op.texel_offset).field("predicated", op.predicated).field("count", op.count).end_object();
    }
    json.end_array();
    if (u.kind == ShaderKind::Pixel) json.key("frag_coord").begin_object().field("x", u.frag_coord[0]).field("y", u.frag_coord[1]).field("z", u.frag_coord[2]).field("w", u.frag_coord[3]).end_object();
    json.key("memory").begin_object();
    for (const auto& [name, n] : u.memory) json.field(name, n);
    json.end_object();
    json.key("special_registers").begin_object();
    for (const auto& [reg, n] : u.special_registers) json.field(std::format("0x{:02x}", reg), n);
    json.end_object();
    json.field("surface_handles_unresolved", u.surface_handles_unresolved).end_object();
}

namespace {

// The classes of a texture's reads that a command makes, by what the stage's code does with the slot the texture is bound at.
struct TextureKinds {
    u64 sample = 0, sample_offset = 0, fetch = 0, fetch_offset = 0, gather = 0, size = 0, lod = 0, store = 0, load = 0, atomic = 0;
    u64 bound_not_read_by_slot = 0;  // bound in a slot no instruction of the stage's code names (an indirect stage lists every bound handle)
    u64 in_indirect_stage = 0;       // read through a stage that reads bank 2 with a register offset: any of its handles may be the one
    u64 in_bindless_stage = 0;       // the command's stage has register-handle texture instructions (it can read any texture of the pools; this texture is also bound by slot)
};

}  // namespace

int command_shader_usage(const InstallPaths& paths, const std::string& only, JsonWriter& result) {
    JsonValue survey;
    std::set<std::string> prefixes;
    bool from_survey = false;
    if (!only.empty() && only[0] == '@') {
        const std::vector<u8> bytes = read_file(utf8_path(only.substr(1)));
        std::string error;
        if (!json_parse(std::string_view(reinterpret_cast<const char*>(bytes.data()), bytes.size()), survey, error)) fail("{}: {}", only.substr(1), error);
        from_survey = true;
    } else if (!only.empty()) {
        for (size_t at = 0; at < only.size();) {
            size_t end = only.find(',', at);
            if (end == std::string::npos) end = only.size();
            if (end == at || end + 1 == only.size()) fail("empty shader hash prefix");
            prefixes.insert(only.substr(at, end - at));
            at = end + 1;
        }
    } else {
        fail("shader --usage needs --only <hash prefixes, comma separated> or --only @<texture-survey.json>");
    }
    std::set<std::string> wanted;  // full hashes the survey names
    if (from_survey)
        if (const JsonValue* windows = survey.find("window_data"))
            for (const JsonValue& w : windows->array)
                if (const JsonValue* commands = w.find("commands"))
                    for (const JsonValue& c : commands->array)
                        if (const JsonValue* stages = c.find("stages"))
                            for (const JsonValue& s : stages->array) wanted.insert(s.string_or("hash"));
    std::map<std::string, ShaderUsage> usages;
    shader_blobs_for_each(paths, [&](const ShaderBlob& blob) {
        bool take = wanted.contains(blob.hash);
        for (const std::string& p : prefixes) take |= blob.hash.starts_with(p);
        if (!take || usages.contains(blob.hash)) return;
        ShaderStage stage;
        std::string problem;
        if (!shader_blob_to_stage(blob, stage, problem)) return;
        usages[blob.hash] = shader_usage_of(blob.hash, stage);
    });
    JsonWriter report;
    report.begin_object().field("format", "ttyd shader usage 1");
    report.key("stages").begin_array();
    for (const auto& [hash, u] : usages) shader_usage_write(report, u);
    report.end_array();
    u64 missing = 0;
    for (const std::string& h : wanted) missing += !usages.contains(h);
    for (const auto& prefix : prefixes) {
        const auto it = usages.lower_bound(prefix);
        if (it == usages.end() || !it->first.starts_with(prefix)) ++missing;
    }
    report.field("stages_not_found", missing);
    // the join: for each window, each texture by the kinds of reads the commands that bound it make (weighted by how often each command ran)
    if (from_survey) {
        report.key("windows").begin_array();
        if (const JsonValue* windows = survey.find("window_data"))
            for (const JsonValue& w : windows->array) {
                std::map<u32, TextureKinds> kinds;
                std::map<std::string, u64> bindless_commands;  // stage hash -> commands (weighted)
                u64 commands = 0, draws = 0, dispatches = 0;
                if (const JsonValue* list = w.find("commands"))
                    for (const JsonValue& c : list->array) {
                        const u64 count = static_cast<u64>(c.number_or("count", 0));
                        const bool dispatch = c.string_or("kind") == "dispatch";
                        commands += count;
                        (dispatch ? dispatches : draws) += count;
                        const JsonValue* stages = c.find("stages");
                        const JsonValue* bindings = c.find("bindings");
                        std::map<std::string, const ShaderUsage*> usage_of_kind;
                        std::map<std::string, bool> indirect_of_kind, bindless_of_kind;
                        if (stages)
                            for (const JsonValue& s : stages->array) {
                                const auto it = usages.find(s.string_or("hash"));
                                usage_of_kind[s.string_or("kind")] = it == usages.end() ? nullptr : &it->second;
                                indirect_of_kind[s.string_or("kind")] = s.bool_or("c2_indirect", false);
                                bindless_of_kind[s.string_or("kind")] = s.bool_or("bindless", false);
                                if (s.bool_or("bindless", false)) bindless_commands[s.string_or("hash")] += count;
                            }
                        if (!bindings) continue;
                        for (const JsonValue& b : bindings->array) {
                            const u32 texture = static_cast<u32>(b.number_or("texture", 0));
                            const std::string stage = b.string_or("stage");
                            const s32 slot = static_cast<s32>(b.number_or("slot", -1));
                            const bool image = b.bool_or("image", false);
                            TextureKinds& k = kinds[texture];
                            const ShaderUsage* usage = usage_of_kind[stage];
                            if (indirect_of_kind[stage]) k.in_indirect_stage += count;
                            if (bindless_of_kind[stage]) k.in_bindless_stage += count;
                            bool matched = false;
                            std::set<std::string> done;  // each class once per binding
                            if (usage)
                                for (const ShaderUsageOp& op : usage->ops) {
                                    if (op.slot != slot || op.image != image) continue;
                                    matched = true;
                                    const std::string key = op.cls + (op.texel_offset ? "+offset" : "");
                                    if (!done.insert(key).second) continue;
                                    if (op.cls == "sample") (op.texel_offset ? k.sample_offset : k.sample) += count;
                                    else if (op.cls == "fetch") (op.texel_offset ? k.fetch_offset : k.fetch) += count;
                                    else if (op.cls == "gather") k.gather += count;
                                    else if (op.cls == "size") k.size += count;
                                    else if (op.cls == "lod") k.lod += count;
                                    else if (op.cls == "store") k.store += count;
                                    else if (op.cls == "load") k.load += count;
                                    else if (op.cls == "atomic") k.atomic += count;
                                }
                            if (!matched) k.bound_not_read_by_slot += count;
                        }
                    }
                report.begin_object().field("from", w.number_or("from", 0)).field("to", w.number_or("to", 0)).field("commands", commands).field("draws", draws).field("dispatches", dispatches);
                report.key("stages_with_register_handles").begin_object();
                for (const auto& [hash, n] : bindless_commands) report.field(hash, n);
                report.end_object();
                report.key("textures").begin_array();
                for (const auto& [id, k] : kinds) {
                    report.begin_object().field("id", id);
                    auto put = [&](const char* name, u64 v) {
                        if (v) report.field(name, v);
                    };
                    put("sample", k.sample);
                    put("sample_with_offset", k.sample_offset);
                    put("fetch", k.fetch);
                    put("fetch_with_offset", k.fetch_offset);
                    put("gather", k.gather);
                    put("size_query", k.size);
                    put("lod_query", k.lod);
                    put("store", k.store);
                    put("load", k.load);
                    put("atomic", k.atomic);
                    put("bound_not_read_by_slot", k.bound_not_read_by_slot);
                    put("in_indirect_stage", k.in_indirect_stage);
                    put("in_stage_with_register_handles", k.in_bindless_stage);
                    report.end_object();
                }
                report.end_array().end_object();
            }
        report.end_array();
    }
    report.end_object();
    const fs::path out = paths.local / "runs" / "latest" / "shader-usage.json";
    write_text(out, report.text());
    const bool ok = missing == 0 && !usages.empty();
    result.field("mode", "usage").field("ok", ok).field("stages", static_cast<u64>(usages.size())).field("stages_not_found", missing).field("file", display(out));
    return ok ? 0 : 1;
}

}  // namespace ttyd
