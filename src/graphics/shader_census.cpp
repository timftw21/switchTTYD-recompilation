// The shader census and shader inspection (shader_census.h).

#include "graphics/shader_census.h"
#include "graphics/shader_usage.h"
#include "graphics/vk_shaders.h"
#include "graphics/shader_check_enc.h"

#include <algorithm>
#include <bit>
#include <charconv>
#include <chrono>
#include <cmath>
#include <map>
#include <print>
#include <set>
#include <tuple>
#include <unordered_map>

#define ZSTD_STATIC_LINKING_ONLY  // zstd is linked statically, as in the asset census (src/install/assets.cpp)
#include <zstd.h>

#include "common/memory.h"
#include "common/sha256.h"
#include "graphics/bnsh.h"
#include "graphics/maxwell_decode.h"

namespace ttyd {

// knowledge/shader_files.tsv: path, offset, size, ... one row per BNSH, sorted by path then offset.
std::vector<ShaderFileRef> read_shader_file_list(const fs::path& tsv) {
    if (!fs::exists(tsv)) fail("{} does not exist; run ttyd-tool census first", display(tsv));
    const std::vector<u8> bytes = read_file(tsv);
    const std::string_view text(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    std::vector<ShaderFileRef> files;
    size_t line_start = text.find('\n');
    line_start = line_start == std::string_view::npos ? text.size() : line_start + 1;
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
        if (line.empty()) continue;
        if (column[0].empty()) fail("missing path in shader file list");
        auto read_number = [](std::string_view field) {
            const bool hex = field.starts_with("0x") || field.starts_with("0X");
            if (hex) field.remove_prefix(2);
            u64 value;
            const auto end = field.data() + field.size();
            const auto r = std::from_chars(field.data(), end, value, hex ? 16 : 10);
            if (r.ec != std::errc{} || r.ptr != end) fail("invalid region in shader file list");
            return value;
        };
        const u64 offset = read_number(column[1]), size = read_number(column[2]);
        if (size == 0 || size > UINT64_MAX - offset) fail("invalid shader file region");
        if (files.empty() || files.back().path != column[0]) files.push_back({std::string(column[0]), {}});
        files.back().regions.emplace_back(offset, size);
    }
    if (files.empty()) fail("empty shader file list");
    return files;
}

std::vector<u8> unpack_shader_file(const fs::path& path) {
    std::vector<u8> packed = read_file(path);
    if (packed.size() < 4 || load<u32>(packed.data()) != 0xFD2FB528) return packed;
    const unsigned long long size = ZSTD_findDecompressedSize(packed.data(), packed.size());
    if (size == ZSTD_CONTENTSIZE_ERROR || size == ZSTD_CONTENTSIZE_UNKNOWN) fail("{}: not a zstd frame with a known size", display(path));
    std::vector<u8> out(size);
    const size_t got = ZSTD_decompress(out.data(), out.size(), packed.data(), packed.size());
    if (ZSTD_isError(got) || got != size) fail("{}: zstd error", display(path));
    return out;
}

namespace {

constexpr u32 kPreambleBytes = 0x30, kSphBytes = kMxSphBytes, kGraphicsCodeStart = kPreambleBytes + kSphBytes;
constexpr u32 kGraphicsMagic = 0x12345678, kComputeMagic = 0x12345679;
constexpr u32 kComputeSlot = 5;
constexpr size_t kUnknownExampleCap = 5, kProblemCap = 24;

std::string hash_hex(const u8* data, u64 size) { return hex(Sha256::of({data, size})); }

struct ScanTotals {
    u64 files = 0, regions = 0, variations_header = 0, variations_with_program = 0, stage_records = 0;
    u64 stage_records_by_slot[kBnshStageSlots] = {};
    u64 bnsh_with_problems = 0;
    std::vector<std::string> problems;  // the first few, with their file
    u64 unpacked_bytes = 0;
};

struct StageVisit {
    const std::string& file;
    u64 bnsh_offset;
    const u8* bnsh;
    u64 bnsh_size;
    const BnshStage& stage;
};

// Walks every stage record of every BNSH, in file and variation order. `visit` returns false to stop (inspect).
template <class Visit>
ScanTotals scan_stages(const InstallPaths& paths, Visit&& visit) {
    ScanTotals totals;
    const std::vector<ShaderFileRef> files = read_shader_file_list(paths.knowledge / "shader_files.tsv");
    const fs::path romfs = paths.local / "romfs";
    for (const ShaderFileRef& ref : files) {
        const std::vector<u8> data = unpack_shader_file(romfs / utf8_path(ref.path));
        ++totals.files;
        totals.unpacked_bytes += data.size();
        for (const auto& [offset, size] : ref.regions) {
            ++totals.regions;
            if (offset > data.size() || data.size() - offset < size) {
                ++totals.bnsh_with_problems;
                if (totals.problems.size() < kProblemCap) totals.problems.push_back(std::format("{} 0x{:x}: the region is outside the unpacked file", ref.path, offset));
                continue;
            }
            const BnshInfo info = bnsh_parse(data.data() + offset, size);
            totals.variations_header += info.variation_count;
            totals.variations_with_program += info.variations_with_program;
            if (!info.problems.empty()) {
                ++totals.bnsh_with_problems;
                for (const std::string& p : info.problems)
                    if (totals.problems.size() < kProblemCap) totals.problems.push_back(std::format("{} 0x{:x}: {}", ref.path, offset, p));
            }
            for (const BnshStage& stage : info.stages) {
                ++totals.stage_records;
                ++totals.stage_records_by_slot[stage.slot];
                if (!visit(StageVisit{ref.path, offset, data.data() + offset, size, stage})) return totals;
            }
        }
    }
    return totals;
}

// ---- one stage's blob ---------------------------------------------------------------------------------------------------------------

struct BlobLayout {
    u32 magic = 0;
    u32 code_start = 0;        // where the first scheduling group is in the blob
    bool preamble_ok = false;  // graphics: the 0x30 bytes are the magic and zeros; compute: everything before the code is
    bool size_ok = false;      // the code is a whole number of 32-byte groups
    bool sph_ok = false;
    MxSph sph;
    u32 code_bytes = 0;        // whole groups from code_start to the end of the blob
};

BlobLayout lay_out(const u8* blob, u32 size, u32 slot) {
    BlobLayout out;
    if (size < 8) return out;
    out.magic = load<u32>(blob);
    const bool graphics = slot != kComputeSlot;
    if (graphics) {
        out.code_start = kGraphicsCodeStart;
        out.preamble_ok = out.magic == kGraphicsMagic;
        for (u32 i = 4; i < kPreambleBytes && out.preamble_ok; ++i) out.preamble_ok &= blob[i] == 0;
        if (size >= kGraphicsCodeStart) {
            out.sph = mx_parse_sph({blob + kPreambleBytes, kSphBytes});
            out.sph_ok = (out.sph.type == 1 || out.sph.type == 2) && out.sph.version == 3;
        }
    } else {
        // A compute stage has no SPH: its code follows zeros, at the first 32-byte group that is not all zero (the first 0x20 bytes hold the magic).
        out.code_start = size;
        for (u32 at = 0x20; at + 32 <= size; at += 32) {
            bool zero = true;
            for (u32 i = 0; i < 32; ++i) zero &= blob[at + i] == 0;
            if (!zero) {
                out.code_start = at;
                break;
            }
        }
        out.preamble_ok = out.magic == kComputeMagic;
        for (u32 i = 4; i < std::min(out.code_start, size) && out.preamble_ok; ++i) out.preamble_ok &= blob[i] == 0;
    }
    if (out.code_start <= size) {
        out.size_ok = (size - out.code_start) % 32 == 0;
        out.code_bytes = (size - out.code_start) / 32 * 32;
    }
    return out;
}

// ---- the census --------------------------------------------------------------------------------------------------------------------

struct UnknownAgg {
    u64 count = 0;
    u32 stages = 0;
    std::string last_stage;
    struct Example {
        std::string hash;
        u32 offset;  // in the blob
        u64 word;
    };
    std::vector<Example> examples;
};

struct DistinctStage {
    u32 slot_mask = 0;
    u32 size = 0;
    u64 instances = 0;          // stage records with this code
    u64 instruction_count = 0;  // decoded instructions in it
};

struct BankUse {
    u64 uses = 0;
    std::map<u32, u64> offsets;  // byte offset -> uses
};

struct OpAgg {
    u64 count = 0;
    u32 stages = 0;
    u64 count_by_slot[kBnshStageSlots] = {};
    u32 stages_by_slot[kBnshStageSlots] = {};
    bool has_example = false;
    UnknownAgg::Example example;  // the first instruction found (local report only)
};

// A stage's code with the constant data after it taken off. The blob is the code (from its first scheduling group), then padding to the next
// 0x100 boundary, then the stage's constant data up to the blob's end (constant bank 1: shaders read it with c[1][offset]; established by the
// census, which checks that no shader reads past it). The code ends after its last EXIT and the epilogue behind it (mx_code_extent).
struct StageCode {
    MxCode code;               // the code only
    u32 code_end = 0;          // blob offset after the code's last scheduling group
    u32 tail_start = 0;        // blob offset where the constant data starts (code_end rounded up to 0x100)
    u32 tail_bytes = 0;        // the blob's bytes from there
    bool padding_ok = true;    // nothing but padding between the code and the constant data
};

StageCode decode_stage(const u8* blob, u32 size, const BlobLayout& layout) {
    StageCode out;
    out.code = mx_decode_code({blob + layout.code_start, layout.code_bytes});
    const MxExtent found = mx_code_extent(out.code, (0x100 - (layout.code_start & 0xFF)) & 0xFF);
    const size_t extent = found.instructions;
    out.code.insts.resize(extent);
    // Words of zero are padding (the groups at the end of a code are all zeros), not encodings the decoder is missing.
    out.code.unknown = 0;
    for (const MxInst& inst : out.code.insts) out.code.unknown += !inst.known() && inst.word != 0;
    // The scheduling words of the code's own groups (decoding counted the constant data's too).
    out.code.sched_slots = static_cast<u32>(extent / 3);
    out.code.sched_bad = 0;
    for (size_t g = 0; g < extent / 3; ++g) out.code.sched_bad += (load<u64>(blob + layout.code_start + g * 32) >> 63) != 0;
    out.code_end = layout.code_start + static_cast<u32>(extent / 3 * 32);
    out.tail_start = (out.code_end + 0xFF) & ~0xFFu;
    out.tail_bytes = size > out.tail_start ? size - out.tail_start : 0;
    out.padding_ok = found.padding_ok;  // between the last EXIT (or what a branch reaches) and the constant data: only NOPs, a branch to itself, zeros
    return out;
}

struct Census {
    ScanTotals totals;
    std::unordered_map<std::string, DistinctStage> stages;  // by code hash
    u64 distinct_by_slot[kBnshStageSlots] = {};
    u64 hash_in_several_slots = 0;
    std::set<std::string> control_hashes;
    u64 control_sections = 0;
    std::vector<OpAgg> ops;
    std::map<u32, UnknownAgg> unknown;  // by the top 16 bits of the word
    u64 instructions = 0, instructions_by_slot[kBnshStageSlots] = {}, instructions_all_instances = 0, sched_words = 0, padding_groups = 0;  // all_instances: summed over stage records
    u64 code_bytes_distinct = 0, blob_bytes_distinct = 0;

    // checks (stages that fail)
    u64 fail_size = 0, fail_alignment = 0, fail_preamble = 0, fail_sph = 0, fail_sched = 0, fail_targets = 0, fail_exit = 0, fail_unknown = 0, fail_padding = 0, fail_c1_range = 0;
    u64 tail_bytes_distinct = 0, stages_using_c1 = 0;
    u64 reconvergence_points = 0, reconvergence_on_an_instruction = 0, reconvergence_after_a_block_end = 0;  // SSY and PBK targets (see analyse)
    std::map<std::string, u64> tail_sizes;
    u64 sph_shader_type_mismatch = 0, compute_hidden_header = 0;
    // control flow
    u64 stages_with[8] = {};  // by MxFlow: stages containing at least one
    u64 indirect_stages_not_analysed = 0;
    std::map<std::string, u64> magics, compute_code_starts, sph_types, sph_versions, sph_shader_types, local_memory_sizes, sass_versions;
    u64 sph_kills = 0, sph_global_store = 0, sph_fp64 = 0, sph_load_store = 0, sph_mrt = 0, sph_sample_mask = 0, sph_depth = 0;
    std::map<u32, std::map<u32, BankUse>> cbuf;  // slot -> bank -> use (constant-buffer operands of ALU ops)
    std::map<u32, std::map<u32, BankUse>> ldc;   // slot -> bank -> use (LDC; offset is the immediate, a register index may add to it)
    u64 ldc_indexed = 0, ldc_total = 0;
    std::map<std::string, std::map<u32, u64>> handle_fields;  // op -> value of bits 36..48 -> uses (texture and image handle fields)
    double seconds = 0;
    u64 peak_private = 0;

    Census() : ops(mx_encodings().size()) {}

    void analyse(const std::string& hash, const StageVisit& visit);
};

void Census::analyse(const std::string& hash, const StageVisit& visit) {
    const BnshStage& stage = visit.stage;
    const u8* blob = visit.bnsh + stage.code_offset;
    const BlobLayout layout = lay_out(blob, stage.code_size, stage.slot);
    DistinctStage& distinct = stages[hash];
    distinct.slot_mask |= 1u << stage.slot;
    distinct.size = stage.code_size;
    distinct.instances = 1;
    ++distinct_by_slot[stage.slot];
    blob_bytes_distinct += stage.code_size;

    ++magics[std::format("0x{:08x}", layout.magic)];
    if (stage.slot == kComputeSlot) ++compute_code_starts[std::format("0x{:x}", layout.code_start)];
    if (!layout.preamble_ok) ++fail_preamble;
    if (!layout.size_ok) ++fail_size;
    if (stage.code_offset % 0x100 != 0) ++fail_alignment;
    if (stage.slot != kComputeSlot) {
        if (!layout.sph_ok) ++fail_sph;
        const MxSph& s = layout.sph;
        ++sph_types[std::format("{}", s.type)];
        ++sph_versions[std::format("{}", s.version)];
        ++sph_shader_types[std::format("{}", s.shader_type)];
        ++sass_versions[std::format("{}", s.sass_version)];
        // slot 0 vertex .. 4 pixel against the SPH's shader type (1 vertex, 2 tessellation control, 3 evaluation, 4 geometry, 5 pixel)
        if (s.shader_type != stage.slot + 1) ++sph_shader_type_mismatch;
        sph_kills += s.kills_pixels;
        sph_global_store += s.does_global_store;
        sph_fp64 += s.does_fp64;
        sph_load_store += s.does_load_or_store;
        sph_mrt += s.mrt_enable;
        sph_sample_mask += s.ps_sample_mask;
        sph_depth += s.ps_depth;
        ++local_memory_sizes[std::format("{}", s.local_memory_low)];
    } else if (layout.code_start > 0x30) {
        // anything in a compute blob between its magic and its code
        for (u32 i = 4; i < layout.code_start; ++i)
            if (blob[i] != 0) {
                ++compute_hidden_header;
                break;
            }
    }
    if (layout.code_start > stage.code_size) {
        ++fail_size;
        return;
    }

    const StageCode decoded = decode_stage(blob, stage.code_size, layout);
    const MxCode& code = decoded.code;
    const MxFlowFacts flow = mx_flow_facts(code);
    sched_words += code.sched_slots;
    padding_groups += code.padding_groups;
    code_bytes_distinct += decoded.code_end - layout.code_start;
    tail_bytes_distinct += decoded.tail_bytes;
    ++tail_sizes[std::format("{}", decoded.tail_bytes)];
    if (!decoded.padding_ok) ++fail_padding;
    u32 max_c1 = 0;
    bool uses_c1 = false;
    if (code.sched_bad) ++fail_sched;
    if (flow.bad_targets) ++fail_targets;
    if (!flow.exit_reachable && flow.analysed) ++fail_exit;
    if (!flow.analysed) ++indirect_stages_not_analysed;
    if (code.unknown) ++fail_unknown;
    for (const MxFlow kind : {MxFlow::Branch, MxFlow::Push, MxFlow::Pop, MxFlow::Call, MxFlow::Return, MxFlow::Exit, MxFlow::Indirect}) {
        const u32 n = kind == MxFlow::Branch ? flow.branches : kind == MxFlow::Push ? flow.pushes : kind == MxFlow::Pop ? flow.pops : kind == MxFlow::Call ? flow.calls
                    : kind == MxFlow::Return ? flow.returns : kind == MxFlow::Exit ? flow.exits : flow.indirect;
        stages_with[static_cast<size_t>(kind)] += n != 0;
    }

    // A check of the reading of the relative branch field (mx_branch_target): a reconvergence point (an SSY or PBK target) comes right after a block's
    // last instruction (SYNC, BRK, an unconditional branch, EXIT, RET), so the right reading puts the target after one. When the code was read three
    // ways (the offset from the instruction, from the next instruction, counted in instructions), only the one the decoder uses did that for all targets.
    {
        const auto terminator = [&](const MxInst& p) {
            return p.known() && (p.flow == MxFlow::Pop || p.flow == MxFlow::Exit || p.flow == MxFlow::Return || (p.flow == MxFlow::Branch && !p.predicated()));
        };
        const s64 n = static_cast<s64>(code.insts.size());
        for (s64 i = 0; i < n; ++i) {
            const MxInst& inst = code.insts[static_cast<size_t>(i)];
            if (!inst.known() || inst.flow != MxFlow::Push || inst.op == MxOp::PEXIT || inst.op == MxOp::PRET) continue;
            const s64 target = mx_branch_target(inst);
            const s64 index = target >= 8 && target % 8 == 0 && target % 32 != 0 ? (target / 32) * 3 + (target % 32) / 8 - 1 : -1;
            ++reconvergence_points;
            if (index > 0 && index < n) {
                ++reconvergence_on_an_instruction;
                reconvergence_after_a_block_end += terminator(code.insts[static_cast<size_t>(index - 1)]);
            }
        }
    }

    std::vector<u32> counts(ops.size(), 0);
    for (const MxInst& inst : code.insts) {
        const u32 abs_offset = layout.code_start + inst.offset;
        if (!inst.known()) {
            if (inst.word == 0) continue;  // padding
            const u32 key = static_cast<u32>(inst.word >> 48);
            UnknownAgg& agg = unknown[key];
            ++agg.count;
            if (agg.last_stage != hash) {
                agg.last_stage = hash;
                ++agg.stages;
            }
            if (agg.examples.size() < kUnknownExampleCap) agg.examples.push_back({hash, abs_offset, inst.word});
            continue;
        }
        ++counts[inst.encoding];
        if (OpAgg& agg = ops[inst.encoding]; !agg.has_example) {
            agg.has_example = true;
            agg.example = {hash, abs_offset, inst.word};
        }
        const MxOp op = inst.op;
        if (inst.form == MxForm::Cbuf || inst.form == MxForm::RegCbuf || inst.form == MxForm::CbufReg) {
            BankUse& use = cbuf[stage.slot][inst.cbuf_bank()];
            ++use.uses;
            ++use.offsets[inst.cbuf_offset()];
            if (inst.cbuf_bank() == 1) {
                uses_c1 = true;
                max_c1 = std::max(max_c1, inst.cbuf_offset());
            }
        } else if (op == MxOp::LDC) {
            // LDC rd, c[bank][ra + imm16]: the bank is bits 36..40, the offset the signed 16-bit immediate at 20..35
            const u32 bank = static_cast<u32>(mx_bits(inst.word, 36, 5));
            const s32 offset = static_cast<s32>(mx_sbits(inst.word, 20, 16));
            BankUse& use = ldc[stage.slot][bank];
            ++use.uses;
            ++use.offsets[static_cast<u32>(offset)];
            ++ldc_total;
            ldc_indexed += inst.ra() != kMxRZ;
            if (bank == 1 && inst.ra() == kMxRZ) {
                uses_c1 = true;
                max_c1 = std::max(max_c1, static_cast<u32>(offset));
            }
        }
        switch (op) {
            case MxOp::TEX: case MxOp::TEXS: case MxOp::TLD: case MxOp::TLDS: case MxOp::TLD4: case MxOp::TLD4S: case MxOp::TXQ: case MxOp::TMML: case MxOp::TXD: case MxOp::TXA:
            case MxOp::SULD: case MxOp::SUST: case MxOp::SURED: {
                std::string name = mx_name(op);
                if (inst.form == MxForm::Bindless) name += ".b";
                // the surface instructions' register form (bit 51 clear, envytools gm107.c): the handle is in register Rc (39..46), not at an offset of bank 2
                const bool surface_register = (op == MxOp::SULD || op == MxOp::SUST || op == MxOp::SURED) && mx_bits(inst.word, 51, 1) == 0;
                if (surface_register) name += ".reg";
                ++handle_fields[name][static_cast<u32>(surface_register ? mx_bits(inst.word, 39, 8) : mx_bits(inst.word, 36, 13))];
                break;
            }
            default: break;
        }
    }
    // Constant bank 1 is the stage's constant data after its code (see decode_stage): what the code reads has to fit in it.
    if (uses_c1) {
        ++stages_using_c1;
        if (max_c1 + 4 > decoded.tail_bytes) ++fail_c1_range;
    }
    for (size_t i = 0; i < counts.size(); ++i) {
        if (!counts[i]) continue;
        OpAgg& agg = ops[i];
        agg.count += counts[i];
        ++agg.stages;
        agg.count_by_slot[stage.slot] += counts[i];
        ++agg.stages_by_slot[stage.slot];
    }
    const u64 n = code.insts.size();
    instructions += n;
    instructions_by_slot[stage.slot] += n;
    distinct.instruction_count = n;
}

void run_census(const InstallPaths& paths, Census& census) {
    const auto started = std::chrono::steady_clock::now();
    std::set<std::string> controls;
    census.totals = scan_stages(paths, [&](const StageVisit& v) {
        const u8* blob = v.bnsh + v.stage.code_offset;
        const std::string hash = hash_hex(blob, v.stage.code_size);
        ++census.control_sections;
        census.control_hashes.insert(hash_hex(v.bnsh + v.stage.control_offset, v.stage.control_size));
        const auto found = census.stages.find(hash);
        if (found != census.stages.end()) {
            DistinctStage& d = found->second;
            ++d.instances;
            if (!(d.slot_mask & (1u << v.stage.slot))) {
                if (d.slot_mask != 0) ++census.hash_in_several_slots;
                d.slot_mask |= 1u << v.stage.slot;
            }
            return true;
        }
        census.analyse(hash, v);
        return true;
    });
    census.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    census.peak_private = memory_use().peak_private_bytes;
    // The instruction total over every stage record: each distinct stage's count times the records that hold it.
    for (const auto& [hash, stage] : census.stages) census.instructions_all_instances += stage.instruction_count * stage.instances;
}

// ---- reports -------------------------------------------------------------------------------------------------------------------------

const char* type_name(u32 slot) { return bnsh_slot_name(slot); }

struct OpRow {
    std::string name, form, cls;
    const OpAgg* agg;
};

std::vector<OpRow> op_rows(const Census& census) {
    std::vector<OpRow> rows;
    const auto encodings = mx_encodings();
    for (size_t i = 0; i < encodings.size(); ++i) {
        if (census.ops[i].count == 0) continue;
        rows.push_back({mx_name(encodings[i].op), mx_form_name(encodings[i].form), mx_class_name(encodings[i].cls), &census.ops[i]});
    }
    // One row per (mnemonic, form): several encodings can share them (the same mnemonic in two patterns); merge by summing is not needed
    // because the key below keeps them apart by their index order, which is the table's.
    std::stable_sort(rows.begin(), rows.end(), [](const OpRow& a, const OpRow& b) { return std::tie(a.name, a.form) < std::tie(b.name, b.form); });
    return rows;
}

void write_tsv(const fs::path& path, const Census& census) {
    std::string out = "opcode\tform\tclass\tcount\tstages\n";
    // Merge rows with the same mnemonic and form (a mnemonic can have two patterns for one form).
    std::map<std::pair<std::string, std::string>, std::tuple<std::string, u64, u64>> merged;
    const auto encodings = mx_encodings();
    for (size_t i = 0; i < encodings.size(); ++i) {
        const OpAgg& agg = census.ops[i];
        if (!agg.count) continue;
        auto& [cls, count, stages] = merged[{mx_name(encodings[i].op), mx_form_name(encodings[i].form)}];
        cls = mx_class_name(encodings[i].cls);
        count += agg.count;
        stages += agg.stages;  // an upper bound when one stage has both patterns; the patterns are rarely in one stage
    }
    for (const auto& [key, value] : merged) out += std::format("{}\t{}\t{}\t{}\t{}\n", key.first, key.second, std::get<0>(value), std::get<1>(value), std::get<2>(value));
    for (const auto& [top, agg] : census.unknown) out += std::format("unknown\t0x{:04x}\t-\t{}\t{}\n", top, agg.count, agg.stages);
    write_text(path, out);
}

void write_bank_table(JsonWriter& json, const char* key, const std::map<u32, std::map<u32, BankUse>>& table, bool detail_all_banks) {
    json.key(key).begin_object();
    for (const auto& [slot, banks] : table) {
        json.key(type_name(slot)).begin_object();
        for (const auto& [bank, use] : banks) {
            json.key(std::format("c{}", bank)).begin_object().field("uses", use.uses).field("distinct_offsets", use.offsets.size());
            if (!use.offsets.empty()) json.field("first_offset", use.offsets.begin()->first).field("last_offset", use.offsets.rbegin()->first);
            if (detail_all_banks || bank < 3) {
                json.key("offsets").begin_array();
                size_t listed = 0;
                for (const auto& [offset, uses] : use.offsets) {
                    if (listed++ >= 256) break;
                    json.begin_object().field("offset", offset).field("uses", uses).end_object();
                }
                json.end_array();
            }
            json.end_object();
        }
        json.end_object();
    }
    json.end_object();
}

void write_summary(const Census& census, JsonWriter& json) {
    const ScanTotals& t = census.totals;
    json.key("files").begin_object();
    json.field("shader_files_read", t.files).field("bnsh_files", t.regions).field("unpacked_bytes", t.unpacked_bytes).field("variations_in_headers", t.variations_header);
    json.field("variations_with_a_program", t.variations_with_program).field("stage_records", t.stage_records).field("bnsh_with_structure_problems", t.bnsh_with_problems);
    json.key("stage_records_by_type").begin_object();
    for (u32 s = 0; s < kBnshStageSlots; ++s) json.field(type_name(s), t.stage_records_by_slot[s]);
    json.end_object();
    json.key("structure_problems").begin_array();
    for (const std::string& p : t.problems) json.value(p);
    json.end_array().end_object();

    json.key("stages").begin_object();
    json.field("distinct_stages", census.stages.size()).field("stage_records_per_distinct_stage", census.stages.empty() ? 0.0 : static_cast<double>(t.stage_records) / static_cast<double>(census.stages.size()));
    json.key("distinct_by_type").begin_object();
    for (u32 s = 0; s < kBnshStageSlots; ++s) json.field(type_name(s), census.distinct_by_slot[s]);
    json.end_object();
    json.field("code_in_more_than_one_stage_slot", census.hash_in_several_slots);
    json.field("distinct_control_sections", census.control_hashes.size()).field("control_sections_seen", census.control_sections);
    json.field("blob_bytes_distinct", census.blob_bytes_distinct).field("code_bytes_distinct", census.code_bytes_distinct).field("constant_data_bytes_distinct", census.tail_bytes_distinct);
    json.field("stages_reading_constant_bank_1", census.stages_using_c1);
    json.key("constant_data_sizes").begin_object();
    for (const auto& [k, n] : census.tail_sizes) json.field(k, n);
    json.end_object();
    json.key("blob_magics").begin_object();
    for (const auto& [k, n] : census.magics) json.field(k, n);
    json.end_object().key("compute_code_start_offsets").begin_object();
    for (const auto& [k, n] : census.compute_code_starts) json.field(k, n);
    json.end_object().field("compute_blobs_with_data_before_the_code", census.compute_hidden_header).end_object();

    json.key("instructions").begin_object().field("total_distinct_stages", census.instructions).field("total_over_all_stage_records", census.instructions_all_instances);
    json.key("by_type").begin_object();
    for (u32 s = 0; s < kBnshStageSlots; ++s) json.field(type_name(s), census.instructions_by_slot[s]);
    json.end_object().field("scheduling_words", census.sched_words).field("padding_groups_left_out", census.padding_groups);
    json.field("unknown", [&] { u64 n = 0; for (const auto& [k, a] : census.unknown) n += a.count; return n; }()).end_object();

    json.key("opcodes").begin_array();
    for (const OpRow& row : op_rows(census)) {
        json.begin_object().field("op", row.name).field("form", row.form).field("class", row.cls).field("count", row.agg->count).field("stages", row.agg->stages);
        json.key("example").begin_object().field("stage_hash", row.agg->example.hash).field("offset", std::format("0x{:x}", row.agg->example.offset));
        json.field("word", std::format("0x{:016x}", row.agg->example.word)).end_object();
        json.key("by_type").begin_object();
        for (u32 s = 0; s < kBnshStageSlots; ++s)
            if (row.agg->count_by_slot[s]) json.key(type_name(s)).begin_object().field("count", row.agg->count_by_slot[s]).field("stages", row.agg->stages_by_slot[s]).end_object();
        json.end_object().end_object();
    }
    json.end_array();

    json.key("control_flow").begin_object();
    json.key("stages_containing").begin_object();
    for (const MxFlow kind : {MxFlow::Branch, MxFlow::Push, MxFlow::Pop, MxFlow::Call, MxFlow::Return, MxFlow::Exit, MxFlow::Indirect})
        json.field(mx_flow_name(kind), census.stages_with[static_cast<size_t>(kind)]);
    json.end_object().field("stages_with_an_indirect_branch_or_absolute_jump", census.stages_with[static_cast<size_t>(MxFlow::Indirect)]);
    json.field("stages_not_fully_analysed", census.indirect_stages_not_analysed).end_object();

    json.key("branch_field_check").begin_object().field("ssy_and_pbk", census.reconvergence_points).field("targets_on_an_instruction", census.reconvergence_on_an_instruction);
    json.field("targets_right_after_a_block_end", census.reconvergence_after_a_block_end).end_object();

    json.key("sph").begin_object();
    const auto histogram = [&](const char* name, const std::map<std::string, u64>& h) {
        json.key(name).begin_object();
        for (const auto& [k, n] : h) json.field(k, n);
        json.end_object();
    };
    histogram("type", census.sph_types);
    histogram("version", census.sph_versions);
    histogram("shader_type", census.sph_shader_types);
    histogram("sass_version", census.sass_versions);
    histogram("local_memory_low_bytes", census.local_memory_sizes);
    json.field("kills_pixels", census.sph_kills).field("does_global_store", census.sph_global_store).field("does_fp64", census.sph_fp64).field("does_load_or_store", census.sph_load_store);
    json.field("mrt_enable", census.sph_mrt).field("pixel_writes_sample_mask", census.sph_sample_mask).field("pixel_writes_depth", census.sph_depth);
    json.field("shader_type_differs_from_the_bnsh_slot", census.sph_shader_type_mismatch).end_object();

    write_bank_table(json, "constant_buffer_operands", census.cbuf, false);
    write_bank_table(json, "ldc", census.ldc, false);
    json.field("ldc_total", census.ldc_total).field("ldc_with_a_register_index", census.ldc_indexed);
    json.key("handle_fields").begin_object();
    for (const auto& [op, values] : census.handle_fields) {
        u64 total = 0;
        for (const auto& [v, n] : values) total += n;
        json.key(op).begin_object().field("uses", total).field("distinct_values", values.size()).key("values").begin_array();
        size_t listed = 0;
        for (const auto& [v, n] : values) {
            if (listed++ >= 200) break;
            json.begin_object().field("value", v).field("uses", n).end_object();
        }
        json.end_array().end_object();
    }
    json.end_object();

    // Words that match no encoding, ranked by the stages they block.
    std::vector<std::pair<u32, const UnknownAgg*>> ranked;
    for (const auto& [top, agg] : census.unknown) ranked.push_back({top, &agg});
    std::stable_sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) { return a.second->stages != b.second->stages ? a.second->stages > b.second->stages : a.second->count > b.second->count; });
    json.key("unknown_encodings").begin_object().field("distinct_opcode_fields", ranked.size());
    json.key("ranked").begin_array();
    for (const auto& [top, agg] : ranked) {
        json.begin_object().field("opcode_field_bits_63_48", std::format("0x{:04x}", top)).field("instructions", agg->count).field("stages_blocked", agg->stages).key("examples").begin_array();
        for (const auto& e : agg->examples)
            json.begin_object().field("stage_hash", e.hash).field("offset", std::format("0x{:x}", e.offset)).field("word", std::format("0x{:016x}", e.word)).end_object();
        json.end_array().end_object();
    }
    json.end_array().end_object();

    json.key("checks").begin_object();
    json.field("stages_checked", census.stages.size());
    json.field("code_size_not_whole_groups", census.fail_size).field("code_offset_not_256_aligned", census.fail_alignment).field("preamble_not_the_expected_magic_and_zeros", census.fail_preamble);
    json.field("graphics_sph_not_type_1_or_2_version_3", census.fail_sph).field("stages_with_a_scheduling_word_with_bit_63_set", census.fail_sched);
    json.field("stages_with_a_branch_target_off_the_code_or_on_a_scheduling_slot", census.fail_targets).field("stages_where_no_exit_is_reachable", census.fail_exit);
    json.field("stages_with_unknown_encodings", census.fail_unknown).field("stages_with_code_between_the_epilogue_and_the_constant_data", census.fail_padding);
    json.field("stages_reading_constant_bank_1_past_their_constant_data", census.fail_c1_range).end_object();

    const MemoryUse memory = memory_use();
    json.key("memory").begin_object().field("peak_private_bytes", memory.peak_private_bytes).field("peak_working_set_bytes", memory.peak_working_set).end_object();
    json.field("census_seconds", census.seconds);
}

bool census_ok(const Census& c) {
    return !c.stages.empty() && c.totals.bnsh_with_problems == 0 && c.fail_size + c.fail_alignment + c.fail_preamble + c.fail_sph + c.fail_sched + c.fail_targets + c.fail_exit + c.fail_unknown + c.fail_padding + c.fail_c1_range == 0 &&
           c.unknown.empty() && c.sph_shader_type_mismatch == 0;
}

}  // namespace

std::vector<std::string> shader_file_sampling_pixel_stages(const fs::path& shader_files, const fs::path& romfs, std::string_view file) {
    std::vector<std::string> hashes;
    for (const ShaderFileRef& ref : read_shader_file_list(shader_files)) {
        if (ref.path != file) continue;
        const std::vector<u8> data = unpack_shader_file(romfs / utf8_path(ref.path));
        for (const auto& [offset, size] : ref.regions) {
            if (offset > data.size() || data.size() - offset < size) fail("shader region outside its file");
            const BnshInfo info = bnsh_parse(data.data() + offset, size);
            for (const BnshStage& stage : info.stages) {
                if (stage.slot != 4) continue;
                const u8* blob = data.data() + offset + stage.code_offset;
                const BlobLayout layout = lay_out(blob, stage.code_size, stage.slot);
                if (!layout.preamble_ok || !layout.size_ok || !layout.sph_ok) continue;
                const StageCode code = decode_stage(blob, stage.code_size, layout);
                const bool samples = std::any_of(code.code.insts.begin(), code.code.insts.end(), [](const MxInst& i) {
                    return i.op == MxOp::TEX || i.op == MxOp::TEXS || i.op == MxOp::TLD || i.op == MxOp::TLDS || i.op == MxOp::TLD4 || i.op == MxOp::TLD4S || i.op == MxOp::TXD;
                });
                if (!samples) continue;
                std::string hash = hash_hex(blob, stage.code_size);
                if (std::find(hashes.begin(), hashes.end(), hash) == hashes.end()) hashes.push_back(std::move(hash));
            }
        }
    }
    return hashes;
}

void shader_blobs_for_each(const InstallPaths& paths, const std::function<void(const ShaderBlob&)>& visit) {
    std::set<std::string> seen;
    std::map<std::string, std::array<u32, 8>> parameters;
    const auto totals = scan_stages(paths, [&](const StageVisit& v) {
        const u8* blob = v.bnsh + v.stage.code_offset;
        const std::string hash = hash_hex(blob, v.stage.code_size);
        const u8* control = v.bnsh + v.stage.control_offset;
        // The code hash is the runtime key. Never collapse two occurrences that need different execution modes.
        const auto kind = static_cast<ShaderKind>(v.stage.slot);
        if (kind == ShaderKind::TessEval || kind == ShaderKind::Compute) {
            const bool tess = kind == ShaderKind::TessEval;
            if (load<u32>(control + 4) != 1 || load<u32>(control + 8) != 16 || v.stage.control_size < (tess ? 0x878u : 0x758u))
                fail("unknown or truncated NVN shader control record in {}", v.file);
            std::array<u32, 8> settings{};
            std::memcpy(settings.data(), control + (tess ? 0x738 : 0x748), 16);
            if (tess) {
                std::memcpy(settings.data() + 4, control + 0x868, 16);
            } else {
                const u64 reflection = load<u64>(v.bnsh + v.stage.stage_offset + 0x68);
                if (reflection > v.bnsh_size || v.bnsh_size - reflection < 0x4c || std::memcmp(settings.data(), v.bnsh + reflection + 0x40, 12) != 0)
                    fail("compute group dimensions disagree with reflection in {}", v.file);
            }
            const auto [it, first] = parameters.emplace(hash, settings);
            if (!first && it->second != settings) fail("conflicting shader execution settings for the same code in {}", v.file);
        }
        if (!seen.insert(hash).second) return true;
        ShaderBlob b;
        b.hash = hash;
        b.slot = v.stage.slot;
        b.file = v.file;
        b.bnsh_offset = v.bnsh_offset;
        b.bytes.assign(blob, blob + v.stage.code_size);
        b.control.assign(control, control + v.stage.control_size);
        b.record.assign(v.bnsh + v.stage.stage_offset, v.bnsh + v.stage.stage_offset + 0x100);
        b.bnsh = v.bnsh;
        b.bnsh_size = v.bnsh_size;
        b.record_offset = v.stage.stage_offset;
        b.program_offset = v.stage.program_offset;
        b.variation = v.stage.variation;
        visit(b);
        return true;
    });
    if (totals.bnsh_with_problems) fail("invalid shader input: {}", totals.problems.front());
    if (seen.empty()) fail("no shader stages found");
}

bool shader_blob_to_stage(const ShaderBlob& b, ShaderStage& out, std::string& problem) {
    const u32 size = static_cast<u32>(b.bytes.size());
    const BlobLayout layout = lay_out(b.bytes.data(), size, b.slot);
    if (!layout.preamble_ok || !layout.size_ok) {
        problem = "the blob's preamble or size does not check out";
        return false;
    }
    if (b.slot != kComputeSlot && !layout.sph_ok) {
        problem = "the program header does not check out";
        return false;
    }
    StageCode sc = decode_stage(b.bytes.data(), size, layout);
    out = ShaderStage{};
    out.kind = static_cast<ShaderKind>(b.slot);
    out.sph = layout.sph;
    out.has_sph = b.slot != kComputeSlot;
    out.code_start = layout.code_start;
    if (out.kind == ShaderKind::Compute) {
        // The driver's type-16 callbacks read the three dimensions at +0x748 and the shared byte count at +0x754.
        // All occurrences were checked against reflection and against other uses of the same code before deduplication.
        if (b.control.size() < 0x758) {
            problem = "missing compute control data";
            return false;
        }
        std::memcpy(out.group.data(), b.control.data() + 0x748, 12);
        out.shared_bytes = load<u32>(b.control.data() + 0x754);
        if (!out.group[0] || !out.group[1] || !out.group[2] || out.shared_bytes % sizeof(u32)) {
            problem = "invalid compute workgroup dimensions or shared allocation";
            return false;
        }
    }
    if (out.kind == ShaderKind::TessEval) {
        // NVN control v1/type 16. The driver reads domain, spacing, point mode and order at +0x738
        // and their presence flags at +0x868 (sdk 0x4592c4, 0x4597cc, 0x459d38 and 0x4795dc).
        // An absent spacing/order uses the SDK's equal-spacing, counter-clockwise defaults.
        if (b.control.size() < 0x878) {
            problem = "missing tessellation control data";
            return false;
        }
        const auto field = [&](u32 i, u32 fallback) {
            return load<u32>(b.control.data() + 0x868 + 4 * i) ? load<u32>(b.control.data() + 0x738 + 4 * i) : fallback;
        };
        const u32 domain = field(0, 0), spacing = field(1, 0x202), order = field(3, 0x901);
        if (domain != 4 || (spacing != 0x202 && spacing != 0x8e7b && spacing != 0x8e7c) || (order != 0x900 && order != 0x901)) {
            problem = "unsupported tessellation domain, spacing or winding";
            return false;
        }
        out.tess_spacing = spacing == 0x8e7b ? TessSpacing::FractionalOdd : spacing == 0x8e7c ? TessSpacing::FractionalEven : TessSpacing::Equal;
        out.tess_point_mode = field(2, 0) != 0;
        out.tess_clockwise = order == 0x900;
    }
    // Code that only a BRX reaches can lie behind the last EXIT, where the census's extent rule (direct branches only) takes it for constant data. The constants then
    // start later: the first 0x100 boundary at which every jump table, read from the data behind it, names instruction slots inside the code before it.
    u32 tail = sc.tail_start;
    bool has_brx = false;
    for (const MxInst& i : sc.code.insts) has_brx |= i.op == MxOp::BRX;
    if (has_brx) {
        const MxCode full = mx_decode_code({b.bytes.data() + layout.code_start, layout.code_bytes});
        ShaderStage probe = out;
        for (u32 candidate = tail; candidate < size; candidate += 0x100) {
            const size_t groups = (candidate - layout.code_start) / 32;
            if (groups * 3 > full.insts.size()) break;
            probe.code.insts.assign(full.insts.begin(), full.insts.begin() + static_cast<std::ptrdiff_t>(groups * 3));
            probe.constants.assign(b.bytes.begin() + candidate, b.bytes.end());
            if (shader_flow_builds(probe)) {
                if (candidate != tail) {
                    sc.code.insts = probe.code.insts;
                    tail = candidate;
                }
                break;
            }
        }
    }
    out.code = std::move(sc.code);
    if (tail < size) out.constants.assign(b.bytes.begin() + tail, b.bytes.end());
    return true;
}

int command_shader(const InstallPaths& paths, const ShaderOptions& options, JsonWriter& result) {
    if (options.prepare) {
        if (options.translate) {
            result.key("translation").begin_object();
            const int code = command_shader_translate(paths, options, result);
            result.end_object();
            if (code) { result.field("ok", false); return code; }
        }
        std::string why;
        const bool ok = vk_shaders_load(paths.local / (options.hang_guard ? "shaders-guard" : "shaders"), options.hang_guard, why);
        result.field("mode", "prepare").field("ok", ok);
        if (!ok) { result.field("error", why); std::println(stderr, "shader prepare: {}", why); }
        vk_shaders_report(result);
        return ok ? 0 : 1;
    }
    if (options.translate) return command_shader_translate(paths, options, result);
    if (options.survey) return command_shader_survey(paths, options, result);
    if (options.usage) return command_shader_usage(paths, options.only, result);
    if (options.check_alu) return command_shader_check_alu(paths, options, result);
    if (options.check_flow) return command_shader_check_flow(paths, options, result);
    if (options.check_mem) return command_shader_check_mem(paths, options, result);
    if (options.check_tex) return command_shader_check_tex(paths, options, result);
    if (options.check_enc) return command_shader_check_enc(paths, options, result);
    if (!options.census) fail("shader needs a mode: --census, --translate, --check-alu, --check-flow, --check-mem, --check-tex, --check-enc, --survey or --usage");
    std::println(stderr, "shader census: reading the shader files");
    Census census;
    run_census(paths, census);
    const bool ok = census_ok(census);
    result.field("mode", "census").field("ok", ok);
    write_summary(census, result);
    std::println(stderr, "shader census: {} stage records, {} distinct stages, {} instructions, {} unknown, {:.1f} s", census.totals.stage_records, census.stages.size(), census.instructions,
                 [&] { u64 n = 0; for (const auto& [k, a] : census.unknown) n += a.count; return n; }(), census.seconds);
    return ok ? 0 : 1;
}

bool write_shader_instruction_census(const InstallPaths& paths, JsonWriter& summary) {
    Census census;
    run_census(paths, census);
    write_tsv(paths.knowledge / "shader_instructions.tsv", census);
    u64 unknown = 0;
    for (const auto& [k, a] : census.unknown) unknown += a.count;
    const bool ok = census_ok(census);
    summary.begin_object();
    summary.field("bnsh_files", census.totals.regions).field("stage_records", census.totals.stage_records).field("distinct_stages", census.stages.size());
    summary.field("instructions", census.instructions).field("unknown_instructions", unknown).field("checks_passed", ok);
    summary.key("distinct_stages_by_type").begin_object();
    for (u32 s = 0; s < kBnshStageSlots; ++s) summary.field(type_name(s), census.distinct_by_slot[s]);
    summary.end_object().field("files_written", "shader_instructions.tsv").end_object();
    return ok;
}

int command_inspect_shader(const InstallPaths& paths, const std::string& hash_prefix, JsonWriter& result) {
    const std::string wanted = lower(hash_prefix);
    if (wanted.size() < 6 || wanted.find_first_not_of("0123456789abcdef") != std::string::npos) fail("--shader needs at least 6 hexadecimal digits of a stage's SHA-256 (shader.json lists them)");
    bool found = false;
    std::vector<std::string> disassembly;
    scan_stages(paths, [&](const StageVisit& v) {
        const u8* blob = v.bnsh + v.stage.code_offset;
        const std::string hash = hash_hex(blob, v.stage.code_size);
        if (!hash.starts_with(wanted)) return true;
        found = true;
        const BlobLayout layout = lay_out(blob, v.stage.code_size, v.stage.slot);
        result.field("ok", true).field("shader", hash);
        result.key("where").begin_object().field("file", v.file).field("bnsh_offset", std::format("0x{:x}", v.bnsh_offset)).field("variation", v.stage.variation).field("type", bnsh_slot_name(v.stage.slot));
        result.field("stage_record", std::format("0x{:x}", v.stage.stage_offset)).field("control_offset", std::format("0x{:x}", v.stage.control_offset)).field("control_size", v.stage.control_size);
        result.field("code_offset", std::format("0x{:x}", v.stage.code_offset)).field("code_size", v.stage.code_size).end_object();
        result.key("layout").begin_object().field("magic", std::format("0x{:08x}", layout.magic)).field("code_start", std::format("0x{:x}", layout.code_start)).field("preamble_ok", layout.preamble_ok);
        result.field("whole_groups", layout.size_ok).end_object();
        if (v.stage.slot != kComputeSlot && v.stage.code_size >= kGraphicsCodeStart) {
            const MxSph& s = layout.sph;
            result.key("sph").begin_object().field("type", s.type).field("version", s.version).field("shader_type", s.shader_type).field("sass_version", s.sass_version);
            result.field("mrt_enable", s.mrt_enable).field("kills_pixels", s.kills_pixels).field("does_global_store", s.does_global_store).field("does_load_or_store", s.does_load_or_store);
            result.field("does_fp64", s.does_fp64).field("stream_out_mask", s.stream_out_mask).field("local_memory_low", s.local_memory_low).field("local_memory_high", s.local_memory_high);
            result.field("local_memory_crs", s.local_memory_crs).field("per_patch_attributes", s.per_patch_attributes).field("output_topology", s.output_topology);
            result.field("max_output_vertices", s.max_output_vertices).field("threads_per_input_primitive", s.threads_per_input_primitive);
            result.field("store_req_start", s.store_req_start).field("store_req_end", s.store_req_end).field("ps_omap_targets", std::format("0x{:08x}", s.ps_omap_targets));
            result.field("ps_sample_mask", s.ps_sample_mask).field("ps_depth", s.ps_depth);
            result.key("words").begin_array();
            for (const u32 w : s.words) result.value(std::format("0x{:08x}", w));
            result.end_array().end_object();
        }
        if (layout.code_start <= v.stage.code_size) {
            const StageCode decoded = decode_stage(blob, v.stage.code_size, layout);
            const MxCode& code = decoded.code;
            const MxFlowFacts flow = mx_flow_facts(code);
            result.key("flow").begin_object().field("instructions", code.insts.size()).field("unknown", code.unknown).field("branches", flow.branches).field("pushes", flow.pushes).field("pops", flow.pops);
            result.field("calls", flow.calls).field("returns", flow.returns).field("exits", flow.exits).field("indirect", flow.indirect).field("bad_targets", flow.bad_targets);
            result.field("exit_reachable", flow.exit_reachable).field("code_end", std::format("0x{:x}", decoded.code_end));
            result.field("constant_data_start", std::format("0x{:x}", decoded.tail_start)).field("constant_data_bytes", decoded.tail_bytes);
            result.key("constant_data_words").begin_array();  // constant bank 1 as the translator reads it: each word as hex and as the float it would be (a local report)
            for (u32 w = 0; w < std::min<u32>(decoded.tail_bytes / 4, 64); ++w) {
                const u32 word = load<u32>(blob + decoded.tail_start + 4 * w);
                const float f = std::bit_cast<float>(word);
                result.value(std::isfinite(f) && std::fabs(f) > 1e-30f && std::fabs(f) < 1e30f ? std::format("c1[0x{:x}] {:08x} = {:.7g}", 4 * w, word, f) : std::format("c1[0x{:x}] {:08x}", 4 * w, word));
            }
            result.end_array().end_object();
            size_t at = 0;
            for (u32 g = 0; g * 32 + 32 <= decoded.code_end - layout.code_start && disassembly.size() < 60000; ++g) {
                disassembly.push_back(std::format("{:05x}  sched {:016x}", layout.code_start + g * 32, load<u64>(blob + layout.code_start + g * 32)));
                for (int k = 0; k < 3 && at < code.insts.size(); ++k, ++at) {
                    const MxInst& inst = code.insts[at];
                    if (inst.offset / 32 != g) break;
                    disassembly.push_back(std::format("{:05x}  {}", layout.code_start + inst.offset, mx_text(inst)));
                }
            }
        }
        return false;
    });
    if (!found) fail("no stage in the shader files has a hash starting with {}", wanted);
    result.key("disassembly").begin_array();
    for (const std::string& line : disassembly) result.value(line);
    result.end_array();
    return 0;
}

}  // namespace ttyd
