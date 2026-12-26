// The BNSH structure walk (bnsh.h).

#include "graphics/bnsh.h"

#include <format>

namespace ttyd {

const char* bnsh_slot_name(u32 slot) {
    static const char* const names[kBnshStageSlots] = {"vertex", "tess_control", "tess_eval", "geometry", "pixel", "compute"};
    return slot < kBnshStageSlots ? names[slot] : "?";
}

BnshInfo bnsh_parse(const u8* bnsh, u64 size) {
    BnshInfo info;
    const auto problem = [&](std::string text) {
        if (info.problems.size() < 16) info.problems.push_back(std::move(text));
    };
    const auto have = [&](u64 offset, u64 bytes) { return offset <= size && size - offset >= bytes; };
    if (!have(0, 0x20) || load<u32>(bnsh) != 0x48534E42 || load<u32>(bnsh + 4) != 0) {
        problem("not a BNSH");
        return info;
    }
    info.version = load<u32>(bnsh + 8);
    const u64 grsc = load<u16>(bnsh + 0x16);
    if (!have(grsc, 0x30) || load<u32>(bnsh + grsc) != 0x63737267) {
        problem("no grsc block at the first block offset");
        return info;
    }
    info.api = load<u16>(bnsh + grsc + 0x10);
    info.api_version = load<u16>(bnsh + grsc + 0x12);
    info.code_type = load<u8>(bnsh + grsc + 0x14);
    info.compiler_version = load<u32>(bnsh + grsc + 0x18);
    info.variation_count = load<u32>(bnsh + grsc + 0x1C);
    const u64 variations = load<u64>(bnsh + grsc + 0x20);
    if (info.variation_count != 0 && !have(variations, u64{info.variation_count} * 0x40)) {
        problem(std::format("the variation array (0x{:x}, {} entries) is outside the file", variations, info.variation_count));
        return info;
    }
    for (u32 v = 0; v < info.variation_count; ++v) {
        const u64 variation = variations + u64{v} * 0x40;
        const u64 program = load<u64>(bnsh + variation + 0x10);
        if (program == 0) {
            problem(std::format("variation {} has no program", v));
            continue;
        }
        if (!have(program, 0x80)) {  // reflection reads through the pointer at +0x78
            problem(std::format("variation {}: the program (0x{:x}) is outside the file", v, program));
            continue;
        }
        ++info.variations_with_program;
        for (u32 slot = 0; slot < kBnshStageSlots; ++slot) {
            const u64 stage = load<u64>(bnsh + program + 8 + 8 * slot);
            if (stage == 0) continue;
            if (!have(stage, 0x100)) {  // shader_blobs_for_each copies the entire record
                problem(std::format("variation {} {}: the stage record (0x{:x}) is outside the file", v, bnsh_slot_name(slot), stage));
                continue;
            }
            BnshStage s;
            s.variation = v;
            s.slot = slot;
            s.program_offset = program;
            s.stage_offset = stage;
            s.control_offset = load<u64>(bnsh + stage + 8);
            s.code_offset = load<u64>(bnsh + stage + 0x10);
            s.code_size = load<u32>(bnsh + stage + 0x18);
            s.control_size = load<u32>(bnsh + stage + 0x1C);
            if (s.control_size < 0x120 || !have(s.control_offset, s.control_size) || load<u32>(bnsh + s.control_offset) != 0x98761234) {
                problem(std::format("variation {} {}: no control section at 0x{:x}", v, bnsh_slot_name(slot), s.control_offset));
                continue;
            }
            if (s.code_size == 0 || !have(s.code_offset, s.code_size)) {
                problem(std::format("variation {} {}: the code (0x{:x}+0x{:x}) is outside the file", v, bnsh_slot_name(slot), s.code_offset, s.code_size));
                continue;
            }
            info.stages.push_back(s);
        }
    }
    return info;
}

}  // namespace ttyd
