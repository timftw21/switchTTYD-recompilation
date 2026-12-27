// ttyd-tool shader --survey and --translate (shader_census.h): the translator run over the game's distinct stages.

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstring>
#include <deque>
#include <map>
#include <memory>
#include <print>
#include <set>
#include <unordered_map>

#include "common/memory.h"
#include "graphics/shader_census.h"
#include "graphics/shader_create.h"
#include "graphics/shader_record.h"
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
    // --only "A,B@53-56,50-52": the forms whose name contains A or B; after the '@', bit ranges (low-high) whose values are counted per form
    std::string name_filter = options.only;
    std::vector<std::pair<unsigned, unsigned>> ranges;
    if (const size_t at = options.only.find('@'); at != std::string::npos) {
        name_filter = options.only.substr(0, at);
        if (at + 1 == options.only.size() || options.only.ends_with(',')) fail("expected a range of shader bits");
        auto bit = [](std::string_view text) {
            unsigned value;
            const auto end = text.data() + text.size();
            const auto r = std::from_chars(text.data(), end, value);
            if (r.ec != std::errc{} || r.ptr != end || value >= 64) fail("shader bit index must be from 0 to 63");
            return value;
        };
        for (size_t from = at + 1; from < options.only.size();) {
            const size_t comma = std::min(options.only.find(',', from), options.only.size());
            const std::string range = options.only.substr(from, comma - from);
            const size_t dash = range.find('-');
            if (dash == std::string::npos) fail("expected low-high for the shader bit range");
            const unsigned lo = bit(range.substr(0, dash)), hi = bit(range.substr(dash + 1));
            if (hi < lo) fail("shader bit range is reversed");
            ranges.emplace_back(lo, hi);
            from = comma + 1;
        }
    }
    std::map<std::string, std::vector<std::map<u64, u64>>> field_values;
    std::vector<std::string> tess_dump, reflect_dump, compute_shared_lines;
    std::map<std::string, u64> compute_sizes, barrier_counts;
    u32 reflect_seen[2] = {};
    std::map<std::string, u64> control_words;  // "slot:word index:value" -> stages (the control sections' words, to see which differ between stages)
    auto wanted_form = [&](const std::string& name) {
        if (name_filter.empty()) return true;
        for (size_t from = 0; from <= name_filter.size();) {
            const size_t comma = std::min(name_filter.find(',', from), name_filter.size());
            if (name.find(name_filter.substr(from, comma - from)) != std::string::npos) return true;
            from = comma + 1;
        }
        return false;
    };
    shader_blobs_for_each(paths, [&](const ShaderBlob& blob) {
        for (u32 w = 0; w < 72 && blob.control.size() >= 288; ++w)
            ++control_words[std::format("slot {} word {:02} = 0x{:08x}", blob.slot, w, load<u32>(blob.control.data() + 4 * w))];
        for (u32 w = 0; w < 64 && blob.record.size() >= 256; ++w) {  // the stage record's small words (sizes and counts; not the offsets, which differ everywhere)
            const u32 value = load<u32>(blob.record.data() + 4 * w);
            if (value < 0x10000) ++control_words[std::format("record slot {} word {:02} = 0x{:08x}", blob.slot, w, value)];
        }
        ShaderStage stage;
        std::string problem;
        if (!shader_blob_to_stage(blob, stage, problem)) fail("invalid shader stage: {}", problem);
        if (name_filter == "compute" && blob.slot == 5 && blob.bnsh && blob.record.size() >= 256) {  // --only compute: the reflection struct behind a compute record (workgroup size, shared memory)
            const u64 p = load<u64>(blob.record.data() + 0x68);
            if (p < 0x100 || p > blob.bnsh_size || blob.bnsh_size - p < 0x100) {
                ++compute_sizes["reflection pointer outside the file"];
            } else {
                const u32 sx = load<u32>(blob.bnsh + p + 0x40), sy = load<u32>(blob.bnsh + p + 0x44), sz = load<u32>(blob.bnsh + p + 0x48);
                const u8* group = blob.record.data() + 4 * 48;
                const bool present = load<u32>(group) != 0;
                const bool matches = load<u32>(group) == sx && load<u32>(group + 4) == sy && load<u32>(group + 8) == sz;
                ++compute_sizes[std::format("group size {}x{}x{} (record words 48 to 50 {})", sx, sy, sz, !present ? "absent" : matches ? "agree" : "disagree")];
                bool reads_y = false, reads_z = false, dynamic = false, uses_shared = false;
                s64 static_end = 0;
                for (const MxInst& inst : stage.code.insts) {
                    if (!inst.known()) continue;
                    if (inst.op == MxOp::S2R) {
                        reads_y |= mx_bits(inst.word, 20, 8) == 0x22;
                        reads_z |= mx_bits(inst.word, 20, 8) == 0x23;
                    }
                    if (inst.op == MxOp::LDS || inst.op == MxOp::STS) {
                        uses_shared = true;
                        const u64 size_code = mx_bits(inst.word, 48, 3);
                        const s64 bytes = size_code == 4 ? 4 : (size_code == 5 ? 8 : (size_code == 6 ? 16 : 4));
                        if (inst.ra() != kMxRZ) dynamic = true;
                        static_end = std::max<s64>(static_end, mx_sbits(inst.word, 20, 24) + bytes);
                    } else if (inst.op == MxOp::ATOMS) {
                        uses_shared = true;
                        if (inst.ra() != kMxRZ) dynamic = true;
                        static_end = std::max<s64>(static_end, mx_sbits(inst.word, 30, 22) * 4 + 4);
                    }
                }
                ++compute_sizes[std::format("reads tid.y {} and the size's y is {}; reads tid.z {} and the size's z is {}", reads_y, sy > 1 ? ">1" : "1", reads_z, sz > 1 ? ">1" : "1")];
                const u32 allocation = load<u32>(blob.control.data() + 0x754);
                ++compute_sizes[std::format("NVN shared bytes {}, used {}, fixed end exceeds size {}", allocation, uses_shared, static_end > allocation)];
                ++compute_sizes[std::format("shared memory {}, static end {} bytes{}; P word 19 = {}", uses_shared ? "used" : "unused", static_end, dynamic ? " and a register offset" : "", load<u32>(blob.bnsh + p + 4 * 19))];
            }
        }
        if (name_filter == "reflect" && blob.slot == 5 && blob.bnsh && blob.record.size() >= 256) {  // --only reflect: the words behind a compute stage's record, two stages with the size in words 48 to 50 and two without
            const bool with_size = load<u32>(blob.record.data() + 4 * 48) != 0;
            u32& seen_of_kind = reflect_seen[with_size ? 1 : 0];
            if (seen_of_kind < 2) {
                ++seen_of_kind;
                std::string head = std::format("{} compute, size words {}: record", blob.hash.substr(0, 12), with_size ? "present" : "absent");
                for (u32 w = 0; w < 64; ++w)
                    if (const u32 v = load<u32>(blob.record.data() + 4 * w)) head += std::format(" {}:{:x}", w, v);
                reflect_dump.push_back(head);
                {  // the program the stage belongs to (the variation's program struct) and what it points at
                    const u64 grsc = load<u16>(blob.bnsh + 0x16), variations = load<u64>(blob.bnsh + grsc + 0x20);
                    const u64 program = load<u64>(blob.bnsh + variations + u64{blob.variation} * 0x40 + 0x10);
                    std::string line = std::format("  program 0x{:x}:", program);
                    for (u32 w = 0; w < 32; ++w) line += std::format(" {:x}", load<u32>(blob.bnsh + program + 4 * w));
                    reflect_dump.push_back(line);
                    std::string variation_line = "  variation:";
                    for (u32 w = 0; w < 16; ++w) variation_line += std::format(" {:x}", load<u32>(blob.bnsh + variations + u64{blob.variation} * 0x40 + 4 * w));
                    reflect_dump.push_back(variation_line);
                    const u64 p = load<u64>(blob.record.data() + 0x68);
                    if (p >= 0x100 && p <= blob.bnsh_size && blob.bnsh_size - p >= 0x100) {
                        std::string pline = "  reflection struct words 32 to 63:";
                        for (u32 w = 32; w < 64; ++w) pline += std::format(" {:x}", load<u32>(blob.bnsh + p + 4 * w));
                        reflect_dump.push_back(pline);
                    }
                }
                for (u32 s = 0; s < 32; ++s) {
                    const u64 target = load<u64>(blob.record.data() + 8 * s);
                    if (target < 0x100 || target > blob.bnsh_size || blob.bnsh_size - target < 0x80 || target == blob.record_offset) continue;
                    std::string line = std::format("  u64 slot {} (word {}) -> 0x{:x}:", s, 2 * s, target);
                    for (u32 w = 0; w < 24; ++w) line += std::format(" {:x}", load<u32>(blob.bnsh + target + 4 * w));
                    reflect_dump.push_back(line);
                }
            }
        }
        if (name_filter == "barrier" && blob.slot == 5) {  // --only barrier: do the game's own compute stages end invocations before a workgroup barrier (the case a tripped guard makes)?
            const auto& insts = stage.code.insts;
            size_t last_bar = insts.size();
            for (size_t k = 0; k < insts.size(); ++k)
                if (insts[k].known() && insts[k].op == MxOp::BAR) last_bar = k;
            ++barrier_counts["compute stages"];
            if (last_bar != insts.size()) {
                ++barrier_counts["compute stages with BAR"];
                bool conditional_exit = false, unconditional_exit = false, guarded_bar = false;
                for (size_t k = 0; k < insts.size(); ++k) {
                    const MxInst& inst = insts[k];
                    if (!inst.known()) continue;
                    if (inst.op == MxOp::BAR && inst.predicated()) guarded_bar = true;
                    if (inst.op != MxOp::EXIT || k >= last_bar) continue;
                    if (inst.predicated() || (inst.word & 0x1F) != 0xF) conditional_exit = true;
                    else unconditional_exit = true;
                }
                if (conditional_exit) ++barrier_counts["with a conditional EXIT in the code before the last BAR (some invocations leave, the rest reach the barrier)"];
                if (unconditional_exit) ++barrier_counts["with an unconditional EXIT in the code before the last BAR (a path that ends before it)"];
                if (guarded_bar) ++barrier_counts["with a BAR under a predicate"];
            }
        }
        if (name_filter == "tess" && (blob.slot == 1 || blob.slot == 2)) {  // --only tess: the words of a tessellation stage that are not code (local survey; where are the domain and the spacing?)
            std::string line = std::format("{} {}: sph", blob.hash.substr(0, 12), blob.slot == 1 ? "tess_control" : "tess_eval");
            for (u32 w = 0; w < 20; ++w) line += std::format(" {:08x}", stage.sph.words[w]);
            line += " | control (nonzero words)";
            for (u32 w = 0; w < 72 && blob.control.size() >= 288; ++w)
                if (const u32 v = load<u32>(blob.control.data() + 4 * w)) line += std::format(" {}:{:x}", w, v);
            line += " | record (nonzero words)";
            for (u32 w = 0; w < 64 && blob.record.size() >= 256; ++w)
                if (const u32 v = load<u32>(blob.record.data() + 4 * w)) line += std::format(" {}:{:x}", w, v);
            line += std::format(" | NVN tessellation parameters: triangle, spacing {}, {}, point mode {}",
                stage.tess_spacing == TessSpacing::FractionalOdd ? "fractional odd" : stage.tess_spacing == TessSpacing::FractionalEven ? "fractional even" : "equal",
                stage.tess_clockwise ? "clockwise" : "counter-clockwise", stage.tess_point_mode);
            tess_dump.push_back(line);
            if (blob.bnsh) {  // the program struct the variation points at and what the record's u64 slots point at (where might the domain be?)
                const u64 grsc = load<u16>(blob.bnsh + 0x16), variations = load<u64>(blob.bnsh + grsc + 0x20);
                const u64 program = load<u64>(blob.bnsh + variations + u64{blob.variation} * 0x40 + 0x10);
                std::string program_line = std::format("  program 0x{:x}:", program);
                for (u32 w = 0; w < 32; ++w) program_line += std::format(" {:x}", load<u32>(blob.bnsh + program + 4 * w));
                tess_dump.push_back(program_line);
                for (u32 s = 0; s < 32; ++s) {
                    const u64 target = load<u64>(blob.record.data() + 8 * s);
                    if (target < 0x100 || target > blob.bnsh_size || blob.bnsh_size - target < 0x80 || target == blob.record_offset) continue;
                    std::string target_line = std::format("  u64 slot {} (word {}) -> 0x{:x}:", s, 2 * s, target);
                    for (u32 w = 0; w < 24; ++w) target_line += std::format(" {:x}", load<u32>(blob.bnsh + target + 4 * w));
                    tess_dump.push_back(target_line);
                }
            }
        }
        if (blob.slot == 5 && blob.record.size() >= 256) {  // the compute stages: the record's words 48 to 50 against the thread ids the code reads (is it the workgroup size?)
            bool uses_y = false, uses_z = false, uses_barrier = false, uses_shared = false;
            for (const MxInst& inst : stage.code.insts) {
                if (!inst.known()) continue;
                if (inst.op == MxOp::S2R) {
                    const u64 sr = mx_bits(inst.word, 20, 8);
                    uses_y |= sr == 0x22;
                    uses_z |= sr == 0x23;
                }
                uses_barrier |= inst.op == MxOp::BAR;
                uses_shared |= inst.op == MxOp::LDS || inst.op == MxOp::STS || inst.op == MxOp::ATOMS;
            }
            ++control_words[std::format("compute crosstab = record words 48 to 50: {}x{}x{}; reads tid.y {}, tid.z {}; BAR {}, shared memory {}", load<u32>(blob.record.data() + 4 * 48), load<u32>(blob.record.data() + 4 * 49),
                                        load<u32>(blob.record.data() + 4 * 50), uses_y, uses_z, uses_barrier, uses_shared)];
        }
        for (const MxInst& inst : stage.code.insts) {
            if (!inst.known()) continue;
            const std::string form_name = std::format("{}.{}", mx_name(inst.op), mx_form_name(inst.form));
            if (!ranges.empty() && wanted_form(form_name)) {
                auto& histograms = field_values[form_name];
                histograms.resize(ranges.size());
                for (size_t r = 0; r < ranges.size(); ++r) ++histograms[r][mx_bits(inst.word, ranges[r].first, ranges[r].second - ranges[r].first + 1)];
            }
            Use& u = uses[form_name];
            if (u.count++ == 0) u.example = std::format("{}@0x{:x}", blob.hash.substr(0, 12), inst.offset + stage.code_start);
            u.any |= inst.word;
            u.all &= inst.word;
            for (u32 b = 0; b < 64; ++b) u.bit_count[b] += (inst.word >> b) & 1;
            if (!options.only.empty()) ++u.combos[mx_bits(inst.word, 35, 4) | (mx_bits(inst.word, 48, 11) << 4)];
            if (u.by_value.size() < 64 || u.by_value.contains(mx_bits(inst.word, 44, 15))) ++u.by_value[mx_bits(inst.word, 44, 15)];
        }
    });
    result.field("mode", "survey").field("ok", true);
    if (name_filter == "imap") {  // --only imap: where in the pixel SPH is the generic input map? Score every start bit by how well it agrees with the IPA modes of the stage
        std::vector<u64> agree(400), total(400);
        std::map<std::string, u64> crosstab;
        shader_blobs_for_each(paths, [&](const ShaderBlob& blob) {
            ShaderStage stage;
            std::string problem;
            if (blob.slot != 4 || !shader_blob_to_stage(blob, stage, problem) || !stage.has_sph) return;
            auto bits = [&](u32 at, u32 n) { u32 v = 0; for (u32 k = 0; k < n; ++k) v |= ((stage.sph.words[(at + k) / 32] >> ((at + k) % 32)) & 1u) << k; return v; };
            std::map<u32, u32> classes_of_location;  // location -> bit mask of the imap values its used components have
            for (const MxInst& inst : stage.code.insts) {
                if (inst.op != MxOp::IPA || !inst.known()) continue;
                const u32 address = static_cast<u32>(mx_bits(inst.word, 28, 10)), mode = static_cast<u32>(mx_bits(inst.word, 54, 2));
                if (address < 0x80 || address >= 0x280) continue;
                const u32 loc = (address - 0x80) / 16, comp = ((address - 0x80) / 4) % 4;
                classes_of_location[loc] |= 1u << bits(192 + 8 * loc + 2 * comp, 2);
                ++crosstab[std::format("IPA mode {} (sample {}) with imap value {}", mode, mx_bits(inst.word, 52, 2), bits(192 + 8 * loc + 2 * comp, 2))];
                for (u32 base = 0; base + 256 <= 640 && base < 400; ++base) {
                    const u32 v = bits(base + 8 * loc + 2 * comp, 2);
                    const bool constant = mode == 2;
                    ++total[base];
                    if (constant ? v == 1 : (v == 2 || v == 3)) ++agree[base];
                }
            }
            for (const auto& [loc, mask] : classes_of_location) ++crosstab[std::format("locations whose used components have imap classes mask 0x{:x}", mask)];
        });
        result.key("imap_base_scores").begin_array();
        std::vector<std::pair<double, u32>> scores;
        for (u32 b = 0; b < 400; ++b) if (total[b]) scores.emplace_back(static_cast<double>(agree[b]) / static_cast<double>(total[b]), b);
        std::sort(scores.rbegin(), scores.rend());
        for (size_t i = 0; i < 6 && i < scores.size(); ++i) result.value(std::format("base bit {}: {:.4f} of {} IPAs agree", scores[i].second, scores[i].first, total[scores[i].second]));
        result.end_array();
        result.key("ipa_mode_against_imap").begin_array();
        for (const auto& [k, n] : crosstab) result.value(std::format("{}: {}", k, n));
        result.end_array();
        return 0;
    }
    if (name_filter == "epilogue") {
        // --only epilogue (M4f): stages whose constant data (constant bank 1, as the translator takes it) starts with the program's epilogue group (a scheduling word, then BRA to itself and
        // NOPs) instead of constants. The census put the constants at the first 0x100 boundary at or after the code's last group; when the last EXIT's group ends exactly there, the
        // epilogue group lies behind the boundary, inside what was taken for the constants. `shader --translate` then gave such a stage a bank 1 shifted by that group: c1[0] was a
        // scheduling word, not the constant the code reads.
        struct Count {
            u64 stages = 0, wrong = 0, wrong_reading_c1 = 0;
        };
        std::map<std::string, Count> by_kind;
        std::vector<std::string> list;
        shader_blobs_for_each(paths, [&](const ShaderBlob& blob) {
            ShaderStage stage;
            std::string problem;
            if (!shader_blob_to_stage(blob, stage, problem)) return;
            Count& c = by_kind[stage.kind == ShaderKind::Vertex ? "vertex" : stage.kind == ShaderKind::Pixel ? "pixel" : stage.kind == ShaderKind::Compute ? "compute" : "other"];
            ++c.stages;
            if (stage.constants.size() < 32) return;
            const u64 sched = load<u64>(stage.constants.data());
            bool epilogue = (sched >> 63) == 0 && sched != 0, branch_to_itself = false;
            for (u32 k = 1; k < 4 && epilogue; ++k) {
                const u64 word = load<u64>(stage.constants.data() + 8 * k);
                const MxInst inst = mx_decode(word, 8 * k);
                const bool self = inst.known() && inst.op == MxOp::BRA && mx_branch_target(inst) == static_cast<s64>(8 * k);
                branch_to_itself |= self;
                epilogue = word == 0 || (inst.known() && (inst.op == MxOp::NOP || self));
            }
            if (!epilogue || !branch_to_itself) return;
            ++c.wrong;
            bool reads_c1 = false;
            for (const MxInst& inst : stage.code.insts) {
                if (!inst.known()) continue;
                if ((inst.form == MxForm::Cbuf || inst.form == MxForm::RegCbuf || inst.form == MxForm::CbufReg) && inst.cbuf_bank() == 1) reads_c1 = true;
                if (inst.op == MxOp::LDC && mx_bits(inst.word, 36, 5) == 1) reads_c1 = true;
            }
            c.wrong_reading_c1 += reads_c1;
            list.push_back(blob.hash.substr(0, 12) + (reads_c1 ? " reads c1" : ""));
        });
        result.key("constant_data_starting_with_the_epilogue").begin_object();
        for (const auto& [kind, c] : by_kind) result.key(kind).begin_object().field("stages", c.stages).field("starting_with_the_epilogue", c.wrong).field("of_them_reading_c1", c.wrong_reading_c1).end_object();
        result.key("stages").begin_array();  // local report only: 12-character hashes
        for (const std::string& h : list) result.value(h);
        result.end_array().end_object();
        return 0;
    }
    if (name_filter == "overlap") {
        // --only overlap (M4e): the instructions whose destination registers overlap their source registers. An instruction reads all its sources before it writes any destination;
        // a translator that writes word w before it computes word w + 1 from the same registers (LDG, LDL, LDS, LDC and ALD did) reads a loaded value as an address. "overlap" is any
        // destination register that is also a source; "hazard" is the part the sequential translation got wrong: a destination written BEFORE a later word reads the source (a
        // destination among the first n - 1 words). The texture forms are two-phase in the translator (coordinates are read first), so their count is an upper bound for information.
        struct Kind {
            u64 instructions = 0, words = 0, overlapping = 0, hazard = 0, hazard_words = 0;
            std::set<std::string> stages_overlap, stages_hazard;
        };
        std::map<std::string, Kind> kinds;
        std::set<std::string> hazard_stages, all_stages;
        std::vector<std::string> hazard_list;
        shader_blobs_for_each(paths, [&](const ShaderBlob& blob) {
            ShaderStage stage;
            std::string problem;
            if (!shader_blob_to_stage(blob, stage, problem)) return;
            const std::string hash = blob.hash.substr(0, 12);
            all_stages.insert(hash);
            auto note = [&](const char* name, u32 rd, u32 words, std::initializer_list<u32> sources, bool two_phase = false) {
                Kind& k = kinds[name];
                ++k.instructions;
                k.words += words;
                bool any = false, hazard = false;
                u32 hazard_count = 0;
                for (u32 w = 0; w < words && rd != kMxRZ; ++w)
                    for (const u32 s : sources)
                        if (s != kMxRZ && rd + w == s) {
                            any = true;
                            if (!two_phase && w + 1 < words) {  // a later word still has to read the source
                                hazard = true;
                                ++hazard_count;
                            }
                        }
                if (any) {
                    ++k.overlapping;
                    k.stages_overlap.insert(hash);
                }
                if (hazard) {
                    ++k.hazard;
                    k.hazard_words += hazard_count;
                    k.stages_hazard.insert(hash);
                    hazard_stages.insert(hash);
                }
            };
            auto words_of = [](u32 size) { return size == 4 ? 1u : (size == 5 ? 2u : 4u); };
            for (const MxInst& inst : stage.code.insts) {
                if (!inst.known()) continue;
                const u32 rd = inst.rd(), ra = inst.ra();
                const u32 size = static_cast<u32>(mx_bits(inst.word, 48, 3));
                switch (inst.op) {
                    case MxOp::LDG: {
                        if (size < 4) break;
                        const bool extended = mx_bits(inst.word, 45, 1) != 0;
                        note("LDG", rd, words_of(size), {ra, ra == kMxRZ || !extended ? kMxRZ : ra + 1});
                        break;
                    }
                    case MxOp::LDL:
                    case MxOp::LDS:
                        if (size >= 4) note(inst.op == MxOp::LDL ? "LDL" : "LDS", rd, words_of(size), {ra});
                        break;
                    case MxOp::LDC:
                        if (size >= 4 && ra != kMxRZ) note("LDC (register base)", rd, words_of(size), {ra});
                        break;
                    case MxOp::ALD:
                        if (stage.kind == ShaderKind::TessEval) note("ALD (tessellation evaluation, vertex register)", rd, static_cast<u32>(mx_bits(inst.word, 47, 2)) + 1, {static_cast<u32>(mx_bits(inst.word, 39, 8))});
                        break;
                    case MxOp::TEXS:
                    case MxOp::TLDS:
                    case MxOp::TEX:
                    case MxOp::TLD:
                    case MxOp::TLD4:
                    case MxOp::TLD4S:
                    case MxOp::TXQ:
                    case MxOp::TMML: {
                        const u32 rb = inst.rb();
                        note("texture forms (upper bound: four destination and source registers each)", rd, 4,
                             {ra, ra == kMxRZ ? kMxRZ : ra + 1, ra == kMxRZ ? kMxRZ : ra + 2, ra == kMxRZ ? kMxRZ : ra + 3, rb, rb == kMxRZ ? kMxRZ : rb + 1, rb == kMxRZ ? kMxRZ : rb + 2, rb == kMxRZ ? kMxRZ : rb + 3}, true);
                        break;
                    }
                    default: break;
                }
            }
        });
        result.key("destination_source_overlap").begin_object().field("stages", static_cast<u64>(all_stages.size())).field("stages_with_a_hazard_in_any_form", static_cast<u64>(hazard_stages.size()));
        result.key("by_form").begin_array();
        for (const auto& [name, k] : kinds)
            result.begin_object().field("form", name).field("instructions", k.instructions).field("destination_words", k.words).field("instructions_with_any_overlap", k.overlapping)
                .field("stages_with_any_overlap", static_cast<u64>(k.stages_overlap.size())).field("instructions_with_a_hazard", k.hazard).field("hazard_words", k.hazard_words)
                .field("stages_with_a_hazard", static_cast<u64>(k.stages_hazard.size())).end_object();
        result.end_array();
        result.key("stages_with_a_hazard").begin_array();  // local report only: the 12-character hashes
        for (const std::string& h : hazard_stages) result.value(h);
        result.end_array().end_object();
        return 0;
    }
    if (name_filter == "warp") {  // --only warp: the stages with SHFL, VOTE or FSWZADD, and how many of those instructions can run with only some of a warp's lanes active
        u64 stages_with_ops = 0, stages_with_divergent = 0, ops = 0, divergent = 0, unresolved = 0, stages_with_divergent_pixel = 0, stages_with_divergent_compute = 0, resolved_stages = 0, resolved_divergent_stages = 0;
        std::map<std::string, u64> by_op;
        u64 order_stages = 0, order_unbounded = 0, order_below_arm_stages = 0, order_warp_after_stages = 0, order_tokens = 0, order_below_arm_tokens = 0, order_max_states = 0;
        std::vector<std::string> order_examples;
        shader_blobs_for_each(paths, [&](const ShaderBlob& blob) {
            ShaderStage stage;
            std::string problem;
            if (!shader_blob_to_stage(blob, stage, problem)) return;
            const WarpUse use = shader_warp_use(stage);
            if (!use.ops) return;
            {
                const WarpOrder order = shader_warp_order(stage);
                ++order_stages;
                order_tokens += order.tokens;
                order_below_arm_tokens += order.below_arm;
                order_max_states = std::max<u64>(order_max_states, order.states);
                if (!order.bounded) ++order_unbounded;
                if (order.below_arm) ++order_below_arm_stages;
                if (order.warp_after) {
                    ++order_warp_after_stages;
                    if (order_examples.size() < 10) order_examples.push_back(std::format("{}: {} of {} tokens", blob.hash.substr(0, 12), order.warp_after, order.tokens));
                }
            }
            ++stages_with_ops;
            ops += use.ops;
            divergent += use.divergent;
            if (!use.resolved) ++unresolved;
            else ++resolved_stages;
            if (use.resolved && use.divergent) ++resolved_divergent_stages;
            if (use.divergent) {
                ++stages_with_divergent;
                if (blob.slot == 4) ++stages_with_divergent_pixel;
                if (blob.slot == 5) ++stages_with_divergent_compute;
            }
            for (const MxInst& inst : stage.code.insts)
                if (inst.known() && (inst.op == MxOp::SHFL || inst.op == MxOp::VOTE || inst.op == MxOp::FSWZADD)) ++by_op[std::string(mx_name(inst.op)) + (inst.predicated() ? " (guarded)" : "")];
        });
        result.key("warp_operations").begin_object().field("stages_with_warp_operations", stages_with_ops).field("instructions", ops).field("stages_with_an_instruction_in_divergent_code", stages_with_divergent);
        result.field("divergent_instructions", divergent).field("stages_whose_reconvergence_stack_does_not_resolve_statically", unresolved);
        result.field("stages_with_a_statically_resolved_stack", resolved_stages).field("of_them_with_an_instruction_in_divergent_code", resolved_divergent_stages);
        result.field("divergent_stages_pixel", stages_with_divergent_pixel).field("divergent_stages_compute", stages_with_divergent_compute).end_object();
        result.key("lockstep_order").begin_object().field("stages_walked", order_stages).field("stages_whose_walk_hit_the_state_limit", order_unbounded).field("reconvergence_tokens_seen", order_tokens);
        result.field("tokens_carried_through_a_block_above_their_target", order_below_arm_tokens).field("stages_with_such_a_token", order_below_arm_stages);
        result.field("of_them_with_a_warp_operation_in_an_arm_or_at_or_after_the_target", order_warp_after_stages).field("largest_walk_in_states", order_max_states);
        result.key("examples").begin_array();
        for (const std::string& e : order_examples) result.value(e);
        result.end_array().end_object();
        result.key("by_instruction").begin_array();
        for (const auto& [k, n] : by_op) result.value(std::format("{}: {}", k, n));
        result.end_array();
        return 0;
    }
    if (name_filter == "tess") {
        result.key("tessellation_stage_words").begin_array();
        for (const std::string& line : tess_dump) result.value(line);
        result.end_array();
        return 0;
    }
    if (name_filter == "barrier") {
        result.key("compute_stages_and_barriers").begin_array();
        for (const auto& [k, n] : barrier_counts) result.value(std::format("{}: {}", k, n));
        result.end_array();
        return 0;
    }
    if (name_filter == "compute") {
        result.key("compute_stage_reflection").begin_array();
        for (const auto& [k, n] : compute_sizes) result.value(std::format("{}: {}", k, n));
        for (const std::string& line : compute_shared_lines) result.value(line);
        result.end_array();
        return 0;
    }
    if (name_filter == "reflect") {
        result.key("compute_record_followed").begin_array();
        for (const std::string& line : reflect_dump) result.value(line);
        result.end_array();
        return 0;
    }
    if (name_filter == "control") {  // --only control: which control-section words differ between the distinct code blobs, per stage slot
        result.key("control_section_words").begin_array();
        std::map<std::string, std::vector<std::pair<std::string, u64>>> by_word;
        for (const auto& [key, n] : control_words) by_word[key.substr(0, key.find(" =") )].emplace_back(key.substr(key.find("= ") + 2), n);
        for (const auto& [word, values] : by_word)
            if (values.size() > 1) {
                std::string text = word + ":";
                for (const auto& [v, n] : values) text += std::format(" {}={}", v, n);
                result.value(text);
            }
        result.end_array();
        return 0;
    }
    if (std::none_of(uses.begin(), uses.end(), [&](const auto& item) { return wanted_form(item.first); }))
        fail("no shader instruction form matched the filter");
    result.key("forms").begin_array();
    for (const auto& [name, u] : uses) {
        if (!wanted_form(name)) continue;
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
        if (const auto it = field_values.find(name); it != field_values.end()) {
            result.key("fields").begin_array();
            for (size_t r = 0; r < it->second.size(); ++r) {
                std::vector<std::pair<u64, u64>> values(it->second[r].begin(), it->second[r].end());
                std::sort(values.begin(), values.end(), [](const auto& a, const auto& b) { return a.second > b.second; });
                std::string text = std::format("bits {}-{}:", ranges[r].first, ranges[r].second);
                for (size_t k = 0; k < values.size() && k < 24; ++k) text += std::format(" {:x}={}", values[k].first, values[k].second);
                result.value(text);
            }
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

// BNSH indexes the names in each stage's reflection dictionary into one
// shared array of binding locations (attributes first, uniform blocks fourth).
int reflected_binding(const ShaderBlob& blob, u32 group, std::string_view name) {
    const auto fits = [&](u64 at, u64 size) { return at <= blob.bnsh_size && size <= blob.bnsh_size - at; };
    const auto ptr = [&](u64 at) { return load<u64>(blob.bnsh + at); };
    if (!blob.bnsh || !fits(blob.program_offset, 0x80)) return -1;
    const u64 stages = ptr(blob.program_offset + 0x78);
    if (!stages || !fits(stages, 8 * (blob.slot + 1))) return -1;
    const u64 stage = ptr(stages + 8 * blob.slot);
    if (!stage || !fits(stage, 0x50)) return -1;
    const u64 dict = ptr(stage + 8 * group), slots = ptr(stage + 0x38);
    if (!dict || !slots || !fits(dict, 24) || load<u32>(blob.bnsh + dict) != 0x4349445f) return -1;
    const u32 count = load<u32>(blob.bnsh + dict + 4);
    const u64 first = group ? load<u32>(blob.bnsh + stage + 0x24 + group * 4) : 0;
    if (!fits(dict + 24, u64{count} * 16) || !fits(slots, (first + count) * 4)) return -1;
    for (u32 i = 0; i < count; ++i) {
        const u64 string = ptr(dict + 32 + u64{i} * 16);
        if (fits(string, 2 + name.size()) && load<u16>(blob.bnsh + string) == name.size() &&
            !std::memcmp(blob.bnsh + string + 2, name.data(), name.size()))
            return load<s32>(blob.bnsh + slots + (first + i) * 4);
    }
    return -1;
}

}  // namespace

int command_shader_translate(const InstallPaths& paths, const ShaderOptions& options, JsonWriter& result) {
    using Clock = std::chrono::steady_clock;
    const fs::path directory = paths.local / (options.hang_guard ? "shaders-guard" : "shaders");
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
        // What the runtime needs to find the stage in the game's memory and to make its shader object (the index's last columns): the blob's size and the FNV-1a hash of its
        // first 128 bytes. Compute dimensions also go in the index for native dispatch and diagnostics.
        u64 blob_bytes = 0;
        std::string head{};
        std::string group = "-";
        std::string module_hash{};
        std::string alpha_always_hash = "-", sampling_hash = "-";
        bool bindless = false;
        bool vertex_animation = false;
        ParticleShaderInputs particle{};
        bool shadow_block = false;
    };
    std::vector<Row> rows;
    std::map<std::string, Queue> queue;
    u64 stages = 0, translated = 0, blocked = 0, malformed = 0, invalid = 0, files_changed = 0, files_unchanged = 0, files_removed = 0;
    u64 tier_counts[3] = {}, by_kind[kShaderKindCount] = {}, translated_by_kind[kShaderKindCount] = {};
    u64 subgroup_stages = 0, lockstep_stages = 0;  // stages with SHFL or VOTE; of them the ones whose dispatcher holds the lanes together (they need maximal reconvergence)
    // bounds hardening (M4d): the sites the modules clamp, by kind, and the stages that have any (their modules differ from the unhardened ones)
    u64 sites_texture = 0, sites_local = 0, sites_shared = 0, stages_texture = 0, stages_local = 0, stages_shared = 0, stages_hardened = 0;
    u64 exit_barrier_sites = 0, exit_barrier_unbalanced = 0, exit_barriers_added = 0, exit_barrier_stages = 0, exit_sites_kept_alive = 0;  // conditional EXITs followed by barriers (Tx::exit_barriers)
    u64 image_size_query_sites = 0, image_size_query_stages = 0;                                          // TXQs of image handles (op_txq, M4l)
    std::vector<std::string> invalid_messages, malformed_messages;
    std::map<std::string, std::pair<u64, std::string>> invalid_kinds;  // the first line of a validator message with its numbers replaced -> stages, the first one's hash
    double translate_seconds = 0, validate_seconds = 0;
    bool validator_available = true;
    std::string validator_why;
    std::set<std::string> kept;
    u64 spirv_total = 0, instructions_total = 0;
    const auto started = Clock::now();
    std::unique_ptr<ShaderObjectCreator> creator;
    if (options.create) creator = std::make_unique<ShaderObjectCreator>();
    std::vector<std::string> create_failures;
    u64 flush_stages = 0, flush_bytes_tracked = 0, flush_bytes_plain = 0, flush_objects_plain = 0, flush_failed_plain = 0;
    double flush_seconds_tracked = 0, flush_seconds_plain = 0;
    u64 integer_variants_valid = 0, integer_variants_invalid = 0;  // a targeted run (--only): the integer-texture variants
    std::vector<std::string> integer_variant_messages;

    // The records (shader_record.h): validated modules, and created ones. A salted run is a measurement of cold work: it reads and writes no record.
    // (`--full` with `--only` would replace the record by the few stages of the run: it neither reads nor writes one then)
    const bool records_on = options.salt == 0 && !(options.full && !options.only.empty());
    const bool ignore_records = options.full || !records_on;
    ShaderRecord validated(directory / "validated.tsv", "SPIRV-Tools " + spirv_tools_version(), ignore_records);
    ShaderRecord created(directory / "created.tsv", std::format("translator {}; {}; {}", kShaderTranslatorVersion, kShaderSetLayoutTag, creator ? vk_driver_key() : "no driver"), ignore_records || !creator);
    RecordCounts validation, creation;
    // The compile threads and what is waiting for them, settled in submission order.
    std::unique_ptr<CompileQueue> compiler;
    if (creator)
        compiler = std::make_unique<CompileQueue>(
            [&](ShaderKind kind, const std::vector<u32>& spirv, VkShaderEXT& shader, std::string& error) {
                VkShaderEXT made = VK_NULL_HANDLE;
                const bool ok = creator->compile(kind, spirv, made, error);
                if (made) vkDestroyShaderEXT(vk().device, made, nullptr);
                shader = VK_NULL_HANDLE;
                return ok;
            },
            options.threads, 12);
    struct Pending {
        u64 ticket;
        std::string hash, name;
        bool plain;  // the module without the flush tracking (--flush-compare)
    };
    std::deque<Pending> pending;
    auto settle_front = [&] {
        const Pending p = pending.front();
        pending.pop_front();
        const CompileQueue::Result res = compiler->wait(p.ticket);
        creator->note(res.ok, res.seconds);
        if (p.plain) {
            ++(res.ok ? flush_objects_plain : flush_failed_plain);
            flush_seconds_plain += res.seconds;
            return;
        }
        if (options.flush_compare) flush_seconds_tracked += res.seconds;
        if (res.ok) {
            created.add(p.hash);
        } else {
            created.remove(p.hash);
            ++creation.failed;
            if (create_failures.size() < 10) create_failures.push_back(p.name + ": " + res.error);
        }
    };

    // Every producer can be paired with any downstream program set by the guest.
    // Collect consumer locations once so each installed module exposes the outputs its consumers can read.
    u32 consumer_locations = 0;
    shader_blobs_for_each(paths, [&](const ShaderBlob& blob) {
        if (blob.slot != static_cast<u32>(ShaderKind::Pixel) && blob.slot != static_cast<u32>(ShaderKind::TessEval)) return;
        ShaderStage stage;
        std::string error;
        if (!shader_blob_to_stage(blob, stage, error)) return;  // diagnosed by the translation pass
        if (stage.kind == ShaderKind::Pixel) {
            for (u32 loc = 0; loc < 32; ++loc)
                if ((stage.sph.words[6 + loc / 4] >> ((loc % 4) * 8)) & 0xff) consumer_locations |= 1u << loc;
        } else {
            for (const ShaderAttribute& input : translate_shader(stage).iface.inputs) consumer_locations |= 1u << input.location;
        }
    });
    shader_blobs_for_each(paths, [&](const ShaderBlob& blob) {
        if (!options.only.empty() && !blob.hash.starts_with(options.only)) return;
        ++stages;
        ShaderStage stage;
        std::string problem;
        Row row{blob.hash, static_cast<ShaderKind>(blob.slot), false, FlowTier::Straight, {}, 0, 0, 0, {}, {}};
        row.blob_bytes = blob.bytes.size();
        {
            u64 fnv = 0xcbf29ce484222325ull;
            for (size_t i = 0; i < 128 && i < blob.bytes.size(); ++i) fnv = (fnv ^ blob.bytes[i]) * 0x100000001b3ull;
            row.head = std::format("{:016x}", fnv);
        }
        ++by_kind[blob.slot];
        if (!shader_blob_to_stage(blob, stage, problem)) {
            ++malformed;
            row.error = problem;
            if (malformed_messages.size() < 10) malformed_messages.push_back(blob.hash.substr(0, 12) + ": " + problem);
            rows.push_back(std::move(row));
            return;
        }
        if (stage.kind == ShaderKind::Compute) row.group = std::format("{}x{}x{}", stage.group[0], stage.group[1], stage.group[2]);
        const auto t0 = Clock::now();
        TranslateOptions topt;
        row.bindless = std::any_of(stage.code.insts.begin(), stage.code.insts.end(), [](const MxInst& i) { return i.form == MxForm::Bindless; });
        topt.draw_formats = true;
        topt.vertex_animation = row.vertex_animation = stage.kind == ShaderKind::Vertex && blob.file == "shaders/vat.bfsha.zst";
        if (stage.kind == ShaderKind::Vertex && blob.file.ends_with(".ptcl.zst")) {
            const int pos = reflected_binding(blob, 0, "sysLocalPosAttr");
            const int delta = reflected_binding(blob, 0, "sysLocalDiffAttr");
            const int block = reflected_binding(blob, 3, "sysEmitterDynamicUniformBlock");
            if (block >= 0 && block < 15) {
                const int velocity = reflected_binding(blob, 0, "sysLocalVecAttr");
                if (pos >= 0 && pos < 32 && ((delta >= 0 && delta < 32) || (velocity >= 0 && velocity < 32))) {
                    row.particle.position = static_cast<u32>(pos);
                    if (delta >= 0 && delta < 32) row.particle.delta = static_cast<u32>(delta);
                    if (velocity >= 0 && velocity < 32) row.particle.velocity = static_cast<u32>(velocity);
                    row.particle.bank = static_cast<u32>(block + 3);
                } else if (reflected_binding(blob, 0, "sysEmitterPluginAttr0") == 0) {
                    row.particle.bank = static_cast<u32>(block + 3);
                }
                topt.particle = row.particle;
            }
        }
        row.shadow_block = reflected_binding(blob, 3, "Shadow") == 1;
        topt.consumer_locations = consumer_locations;
        topt.cache_salt = options.salt;
        topt.hang_guard = options.hang_guard;
        topt.hang_guard_tag = static_cast<u32>(std::strtoul(blob.hash.substr(0, 8).c_str(), nullptr, 16));
        TranslateResult r = translate_shader(stage, topt);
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
            // The record of validated modules: a module spirv-val accepted before (same SPIRV-Tools) is not validated again, except the fixed sample of one in 32.
            const std::string module_hash = row.module_hash = shader_module_hash(r.spirv);
            const bool recorded_valid = validated.has(module_hash), sampled_valid = recorded_valid && ShaderRecord::sampled(module_hash);
            ++validation.total;
            std::string message;
            bool available = true, valid = true;
            if (recorded_valid && !sampled_valid) {
                ++validation.from_record;
            } else {
                (sampled_valid ? validation.sampled : validation.done) += 1;
                const auto v0 = Clock::now();
                valid = spirv_validate(r.spirv, message, available);
                validate_seconds += std::chrono::duration<double>(Clock::now() - v0).count();
                if (available) {
                    if (valid) validated.add(module_hash);
                    else validated.remove(module_hash);  // one the record held that fails when it is sampled again: the record no longer tells the truth
                }
            }
            if (!available) {
                validator_available = false;
                validator_why = message;
            } else if (!valid) {
                ++invalid;
                if (invalid_messages.size() < 10) invalid_messages.push_back(blob.hash.substr(0, 12) + ": " + message);
                {  // the kinds of message: the first line with every number replaced, counted, with one example stage each
                    std::string kind = message.substr(0, message.find('\n')), normalized;
                    for (const char c : kind)
                        if (!(c >= '0' && c <= '9') || normalized.empty() || !(normalized.back() == '#')) normalized += (c >= '0' && c <= '9') ? '#' : c;
                    auto& entry = invalid_kinds[normalized];
                    if (entry.first++ == 0) entry.second = blob.hash;
                }
            } else {
                if (creator) {
                    // The record of created modules: one the driver took before (same translator, device and driver) is not sent again, except the fixed sample of one in 32. The
                    // object is destroyed at once by the compile threads: the run only shows that the driver accepts it (10,673 of them kept would hold about 4 GB of driver memory).
                    ++creation.total;
                    const bool recorded = created.has(module_hash), sampled = recorded && ShaderRecord::sampled(module_hash);
                    if (recorded && !sampled) {
                        ++creation.from_record;
                    } else {
                        (sampled ? creation.sampled : creation.done) += 1;
                        pending.push_back({compiler->submit(row.kind, r.spirv), module_hash, blob.hash.substr(0, 12), false});
                    }
                }
                if (options.flush_compare) {
                    // the same stage without the .FTZ flush tracking: every flush written out
                    TranslateOptions plain = topt;
                    plain.no_flush_tracking = true;
                    TranslateResult u = translate_shader(stage, plain);
                    if (u.ok) {
                        ++flush_stages;
                        flush_bytes_tracked += r.spirv.size() * 4;
                        flush_bytes_plain += u.spirv.size() * 4;
                        if (creator) pending.push_back({compiler->submit(row.kind, std::move(u.spirv)), module_hash, blob.hash.substr(0, 12), true});
                    }
                }
                if (!options.only.empty()) {
                    // A targeted run also checks the translator with fixed integer texture types (TranslateOptions::unsigned_textures): every texture slot the stage reads at
                    // a constant offset of bank 2, read as unsigned and then as signed integers, validated like the module itself.
                    u32 slots = 0;
                    for (const u32 offset : r.iface.c2_offsets)
                        if (offset >= 0x20 && offset < 0x120 && (offset - 0x20) % 8 == 0) slots |= 1u << ((offset - 0x20) / 8);
                    for (int sign = 0; slots && sign < 2; ++sign) {
                        TranslateOptions variant = topt;
                        variant.draw_formats = false;
                        (sign ? variant.signed_textures : variant.unsigned_textures) = slots;
                        TranslateResult v = translate_shader(stage, variant);
                        std::string vmessage;
                        bool vavailable = true;
                        const bool vvalid = v.ok && spirv_validate(v.spirv, vmessage, vavailable);
                        ++(vvalid ? integer_variants_valid : integer_variants_invalid);
                        if (!vvalid && integer_variant_messages.size() < 10) integer_variant_messages.push_back(std::format("{} {}: {}", blob.hash.substr(0, 12), sign ? "signed" : "unsigned", v.ok ? vmessage : v.error));
                    }
                }
                while (pending.size() > 24) settle_front();
                row.ok = true;
                ++translated;
                ++translated_by_kind[blob.slot];
                ++tier_counts[static_cast<u32>(r.iface.tier)];
                subgroup_stages += r.iface.subgroup_ops;
                lockstep_stages += r.iface.requires_maximal_reconvergence;
                sites_texture += r.iface.untrusted_texture_sites;
                sites_local += r.iface.dynamic_local_sites;
                sites_shared += r.iface.dynamic_shared_sites;
                stages_texture += r.iface.untrusted_texture_sites != 0;
                stages_local += r.iface.dynamic_local_sites != 0;
                stages_shared += r.iface.dynamic_shared_sites != 0;
                stages_hardened += (r.iface.untrusted_texture_sites | r.iface.dynamic_local_sites | r.iface.dynamic_shared_sites) != 0;
                exit_barrier_sites += r.iface.exit_barrier_sites;
                exit_barrier_unbalanced += r.iface.exit_barrier_sites_unbalanced;
                exit_barriers_added += r.iface.exit_barriers_added;
                exit_sites_kept_alive += r.iface.exit_sites_kept_alive;
                exit_barrier_stages += r.iface.exit_barrier_sites != 0;
                image_size_query_sites += r.iface.image_size_query_sites;
                image_size_query_stages += r.iface.image_size_query_sites != 0;
                std::vector<u8> bytes(r.spirv.size() * 4);
                std::memcpy(bytes.data(), r.spirv.data(), bytes.size());
                row.spirv_bytes = bytes.size();
                spirv_total += bytes.size();
                if (options.salt == 0) {  // a salted run is a measurement: its modules (a different generator word) are not the files
                    const fs::path file = directory / (blob.hash + ".spv");
                    kept.insert(blob.hash + ".spv");
                    (write_if_changed(file, bytes) ? files_changed : files_unchanged) += 1;
                    auto make_variant = [&](TranslateOptions variant_options, std::string_view suffix) {
                        const auto variant = translate_shader(stage, variant_options);
                        if (!variant.ok || !spirv_validate(variant.spirv, message, available))
                            fail("{} variant of {}: {}", suffix, blob.hash, variant.ok ? message : variant.error);
                        const auto name = std::format("{}.{}.spv", blob.hash, suffix);
                        kept.insert(name);
                        const auto* code = reinterpret_cast<const u8*>(variant.spirv.data());
                        bytes.assign(code, code + variant.spirv.size() * sizeof(u32));
                        (write_if_changed(directory / name, bytes) ? files_changed : files_unchanged) += 1;
                        return shader_module_hash(variant.spirv);
                    };
                    // The extended module keeps the general alpha test. No
                    // combination of the two specializations is required.
                    if (r.iface.uses_sampling) {
                        auto sampling = topt;
                        sampling.extended_sampling = true;
                        row.sampling_hash = make_variant(sampling, "sampling");
                    }
                    // Screen passes often shade the whole viewport through a small stencil mask.
                    // Even a uniform branch around a possible discard can force late stencil tests.
                    // Limit the extra modules to single-target filters with at most one varying,
                    // no other reason for late tests and an actual alpha output.
                    if (stage.kind == ShaderKind::Pixel && (stage.sph.ps_omap_targets & 8) && r.iface.color_targets == 1 &&
                        r.iface.inputs.size() <= 1 && !r.iface.kills && !r.iface.writes_depth && !r.iface.writes_sample_mask && !r.iface.writes_global) {
                        topt.alpha_always = true;
                        row.alpha_always_hash = make_variant(topt, "always");
                    }
                }
            }
        }
        rows.push_back(std::move(row));
    });

    while (!pending.empty()) settle_front();
    if (records_on) {
        validated.save();
        if (creator) created.save();
    }

    // the index, and the files of stages that no longer translate
    std::string index = "hash\tkind\ttranslated\ttier\ttier_reason\tblocks\tinstructions\tspirv_bytes\tbanks\treads_c1\tindirect_c1\tinputs\toutputs\tcolor_targets\tflags\tunsupported\tblob_bytes\thead\tgroup\tc0\tc2\tspirv_sha256\tshader_abi\tinterpolation_lanes\talpha_always_sha256\tbindless_banks\tbindless_if_zero\tsampling_sha256\n";
    for (const Row& r : rows) {
        std::string flags;
        auto flag = [&](bool on, const char* name) {
            if (on) flags += std::string(flags.empty() ? "" : ",") + name;
        };
        if (r.iface.depth_compare_slots) flags = std::format("depth_compare={:x}", r.iface.depth_compare_slots);
        if (r.iface.sampler_slots) flags += std::format("{}samplers={:x}", flags.empty() ? "" : ",", r.iface.sampler_slots);
        flag(r.iface.writes_global, "writes_global");
        flag(r.bindless, "bindless");
        flag(r.vertex_animation, "vertex_animation");
        if (r.particle.bank) flags += std::format("{}particle={}:{}:{}:{}", flags.empty() ? "" : ",", r.particle.position, r.particle.delta, r.particle.bank, r.particle.velocity);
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
        // the byte offsets the stage reads of the driver's banks c0 and c2, sorted, comma separated in hex; a trailing * says it also reads with a register offset
        auto bank_text = [](std::vector<u32> offsets, bool indirect) {
            std::sort(offsets.begin(), offsets.end());
            std::string text;
            for (const u32 o : offsets) text += std::format("{}{:x}", text.empty() ? "" : ",", o);
            if (indirect) text += "*";
            return text.empty() ? std::string("-") : text;
        };
        auto words = r.iface.uniform_float_words;
        auto opaque = r.iface.uniform_opaque_words;
        if (r.particle.bank) {
            opaque.push_back((r.particle.bank << 14) + kParticleTimeWord);
            opaque.push_back((r.particle.bank << 14) + kParticleStepWord);
        }
        if (r.shadow_block) {
            for (u32 matrix : kShadowProjections)
                for (u32 i = 0; i < 16; ++i) opaque.push_back((4u << 14) + matrix + i);
        }
        if (r.vertex_animation) {
            opaque.push_back((kVatBank << 14) + kVatCountWord);
            opaque.push_back((kVatBank << 14) + kVatFrameWord);
        }
        std::sort(words.begin(), words.end());
        words.erase(std::unique(words.begin(), words.end()), words.end());
        std::sort(opaque.begin(), opaque.end());
        opaque.erase(std::unique(opaque.begin(), opaque.end()), opaque.end());
        const auto in_lanes = [](const std::array<u32, 4>& lanes, u32 word) { return (lanes[word & 3] & (1u << (word >> 14))) != 0; };
        // A dynamic opaque use blocks all of its possible word residues. Retain
        // other verified static words and exclude known opaque words in float lanes.
        std::erase_if(words, [&](u32 word) {
            return in_lanes(r.iface.uniform_indexed_opaque, word) || in_lanes(r.iface.uniform_indexed_float, word) ||
                   std::binary_search(opaque.begin(), opaque.end(), word);
        });
        std::erase_if(opaque, [&](u32 word) { return !in_lanes(r.iface.uniform_indexed_float, word); });
        const auto& lane = r.iface.uniform_indexed_float;
        const std::string uniform_reads = std::format("{:x},{:x},{:x},{:x}|{}|{}", lane[0], lane[1], lane[2], lane[3], bank_text(std::move(words), false), bank_text(std::move(opaque), false));
        index += std::format("{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t0x{:x}\t{}\t{}\t{}\t{}\t0x{:x}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\n", r.hash, shader_kind_name(r.kind), r.ok ? 1 : 0, flow_tier_name(r.tier), r.tier_reason.empty() ? "-" : r.tier_reason,
                             r.blocks, r.instructions, r.spirv_bytes, r.iface.banks_used, r.iface.reads_c1 ? 1 : 0, r.iface.indirect_c1 ? 1 : 0, interface_text(r.iface.inputs), interface_text(r.iface.outputs),
                             r.iface.color_targets, flags.empty() ? "-" : flags, unsupported.empty() ? "-" : unsupported, r.blob_bytes, r.head, r.group, bank_text(r.iface.c0_offsets, r.iface.c0_indirect),
                             bank_text(r.iface.c2_offsets, r.iface.c2_indirect), r.module_hash, options.hang_guard ? std::format("{}-guard-{}", kShaderTranslatorVersion, options.hang_guard) : kShaderTranslatorVersion,
                             std::format("{}\t{}\t{:x}\t{}\t{}", uniform_reads, r.alpha_always_hash, r.iface.bindless_zero_word ? 0u : r.iface.bindless_banks,
                                         r.iface.bindless_zero_word ? std::format("{:x}:{:x}", r.iface.bindless_zero_word, r.iface.bindless_banks) : "-", r.sampling_hash));
    }
    // The pass-through control stage is made by the runtime and in no file, so the loop above never sees it: a few patch sizes and location masks of it are validated here.
    for (const u32 patch : {1u, 3u, 32u})
        for (const u32 mask : {0u, 0x1Fu, 0xFFFFu}) {
            std::string message;
            bool available = false;
            if (!spirv_validate(shader_passthrough_tess_control(patch, mask), message, available) && available) {
                ++invalid;
                if (invalid_messages.size() < 10) invalid_messages.push_back(std::format("pass-through control stage, {} vertices, locations 0x{:x}: {}", patch, mask, message));
            }
        }
    const bool ok = stages != 0 && translated == stages && validator_available && invalid == 0 && malformed == 0 && blocked == 0 &&
                    integer_variants_invalid == 0 && creation.failed == 0 && flush_failed_plain == 0 && (!options.flush_compare || flush_stages == stages);
    if (ok && options.only.empty() && options.salt == 0) {
        std::vector<u8> bytes(index.begin(), index.end());
        (write_if_changed(directory / "index.tsv", bytes) ? files_changed : files_unchanged) += 1;
        for (const auto& entry : fs::directory_iterator(directory, ignored)) {
            if (entry.path().extension() != ".spv") continue;
            if (!kept.contains(display(entry.path().filename())) && fs::remove(entry.path(), ignored)) {
                ++files_removed;
            }
        }
    }

    std::vector<std::pair<std::string, Queue>> ranked(queue.begin(), queue.end());
    std::sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) { return a.second.stages != b.second.stages ? a.second.stages > b.second.stages : a.first < b.first; });
    const double total_seconds = std::chrono::duration<double>(Clock::now() - started).count();
    result.field("mode", "translate").field("ok", ok);
    result.key("stages").begin_object().field("distinct", stages).field("translated_and_valid", translated).field("blocked_by_unsupported_instructions", blocked).field("malformed", malformed);
    result.field("invalid_spirv", invalid).field("spirv_validator_available", validator_available);
    if (!validator_available) result.field("spirv_validator_problem", validator_why);
    result.key("by_kind").begin_object();
    for (u32 k = 0; k < kShaderKindCount; ++k) result.key(shader_kind_name(static_cast<ShaderKind>(k))).begin_object().field("distinct", by_kind[k]).field("translated", translated_by_kind[k]).end_object();
    result.end_object().end_object();
    result.key("control_flow").begin_object().field("straight", tier_counts[0]).field("structured", tier_counts[1]).field("dispatcher", tier_counts[2]);
    result.field("note", "straight is a single block; structured counts straight too in the brief's sense (structured or straight vs dispatcher): see structured_or_straight").field("structured_or_straight", tier_counts[0] + tier_counts[1]).end_object();
    result.key("bounds_hardening").begin_object().field("translator_version", kShaderTranslatorVersion).field("stages_with_any_site", stages_hardened);
    result.key("texture_index_sites_clamped").begin_object().field("sites", sites_texture).field("stages", stages_texture).end_object();
    result.key("dynamic_local_memory_sites").begin_object().field("sites", sites_local).field("stages", stages_local).end_object();
    result.key("dynamic_shared_memory_sites").begin_object().field("sites", sites_shared).field("stages", stages_shared).end_object();
    result.field("sampler_index_sites", 0).field("sampler_note", "a sampler index is the handle's top 12 bits: never past the 4,096 samplers");
    result.field("image_note", "SUST takes its image handle from a register (all 1,665 of the game's SUSTs): those sites are counted and clamped with the texture index sites").end_object();
    result.key("exits_before_barriers").begin_object().field("stages", exit_barrier_stages).field("sites", exit_barrier_sites).field("sites_kept_alive", exit_sites_kept_alive).field("barriers_added_in_the_dispatcher_form", exit_barriers_added).field("sites_whose_way_branches_left_as_they_were", exit_barrier_unbalanced).end_object();
    result.key("image_size_queries").begin_object().field("stages", image_size_query_stages).field("sites", image_size_query_sites).end_object();
    result.key("subgroup_operations").begin_object().field("stages_with_shfl_or_vote", subgroup_stages).field("of_them_dispatcher_stages_that_hold_the_lanes_together_and_need_maximal_reconvergence", lockstep_stages).end_object();
    result.key("timing").begin_object().field("translate_seconds", translate_seconds).field("validate_seconds", validate_seconds).field("total_seconds", total_seconds).field("instructions_translated_or_attempted", instructions_total);
    result.field("spirv_bytes", spirv_total).end_object();
    result.key("files").begin_object().field("directory", display(directory)).field("written_changed", files_changed).field("unchanged", files_unchanged).field("removed", files_removed).end_object();
    if (!options.only.empty()) {
        result.key("integer_texture_variants").begin_object().field("valid", integer_variants_valid).field("invalid", integer_variants_invalid).key("messages").begin_array();
        for (const std::string& m : integer_variant_messages) result.value(m);
        result.end_array().end_object();
    }
    result.key("m3b_queue").begin_array();
    for (const auto& [what, q] : ranked)
        result.begin_object().field("blocker", what).field("stages_blocked", q.stages).field("instances", q.instances).field("example_stage", q.example_hash).field("example_offset", std::format("0x{:x}", q.example_offset)).end_object();
    result.end_array();
    result.key("invalid_kinds").begin_array();
    for (const auto& [kind, entry] : invalid_kinds) result.value(std::format("{} x {} (stage {})", entry.first, kind, entry.second.substr(0, 12)));
    result.end_array();
    result.key("first_invalid").begin_array();
    for (const std::string& m : invalid_messages) result.value(m);
    result.end_array().key("first_malformed").begin_array();
    for (const std::string& m : malformed_messages) result.value(m);
    result.end_array();
    std::println(stderr, "shader translate: {} stages, {} translated and valid, {} blocked, {} invalid, {} malformed; structured/straight {} dispatcher {}; translate {:.1f} s, validate {:.1f} s", stages, translated, blocked, invalid, malformed,
                 tier_counts[0] + tier_counts[1], tier_counts[2], translate_seconds, validate_seconds);
    if (options.flush_compare) {
        result.key("flush_tracking_comparison").begin_object().field("stages", flush_stages);
        result.field("spirv_bytes_with_tracking", flush_bytes_tracked).field("spirv_bytes_without_tracking", flush_bytes_plain);
        result.field("bytes_saved_percent", flush_bytes_plain ? 100.0 * (static_cast<double>(flush_bytes_plain) - static_cast<double>(flush_bytes_tracked)) / static_cast<double>(flush_bytes_plain) : 0.0);
        if (creator) {
            result.field("driver_seconds_with_tracking", flush_seconds_tracked).field("driver_seconds_without_tracking", flush_seconds_plain);
            result.field("cold", options.salt != 0).field("salt", options.salt);
        }
        result.end_object();
        std::println(stderr, "flush tracking: {} stages, {} bytes with, {} without ({:.1f} % saved); driver {:.1f} s with, {:.1f} s without{}", flush_stages, flush_bytes_tracked, flush_bytes_plain,
                     flush_bytes_plain ? 100.0 * (static_cast<double>(flush_bytes_plain) - static_cast<double>(flush_bytes_tracked)) / static_cast<double>(flush_bytes_plain) : 0.0, flush_seconds_tracked, flush_seconds_plain,
                     options.salt ? " (salted: cold)" : "");
    }
    result.key("validation").begin_object().field("modules", validation.total).field("from_record", validation.from_record).field("sampled_again", validation.sampled).field("validated_now", validation.done);
    result.field("seconds", validate_seconds).field("spirv_tools", spirv_tools_version()).field("record", records_on ? (options.full ? "ignored (--full)" : "used") : "not used (salted run, or --full with --only)").end_object();
    if (creator) {
        // the modules without the flush tracking (--flush-compare) are made by the same creator: they are not counted here
        const u64 accepted = creation.total - creation.failed;  // recorded, sampled again and new
        result.key("create").begin_object().field("shader_objects_created", accepted).field("failed", creation.failed).field("from_record", creation.from_record).field("sampled_again", creation.sampled);
        result.field("compiled_now", creation.done).field("driver_compile_seconds", creator->seconds() - flush_seconds_plain).field("threads", compiler->threads()).field("salt", options.salt);
        result.field("record", records_on ? (options.full ? "ignored (--full)" : "used") : "not used (salted run, or --full with --only)").field("driver", vk_driver_key());
        result.field("device", std::string(vk().properties.deviceName)).key("first_failures").begin_array();
        for (const std::string& m : create_failures) result.value(m);
        result.end_array().end_object();
        std::println(stderr, "shader create: {} shader objects ({} from the record, {} sampled again, {} compiled now), {} failed, {:.1f} s in the driver ({} threads)", accepted, creation.from_record, creation.sampled, creation.done,
                     creation.failed, creator->seconds() - flush_seconds_plain, compiler->threads());
    }
    result.key("memory").begin_object().field("peak_private_bytes", memory_use().peak_private_bytes).field("peak_working_set_bytes", memory_use().peak_working_set).end_object();
    std::println(stderr, "shader validation: {} modules, {} from the record, {} sampled again, {} validated now, {:.1f} s", validation.total, validation.from_record, validation.sampled, validation.done, validate_seconds);
    return ok ? 0 : 1;
}

}  // namespace ttyd
