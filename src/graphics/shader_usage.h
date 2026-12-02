#pragma once
// What a stage's code does with textures, images and memory, as static facts (`ttyd-tool shader --usage`): the survey of how a stage reads or writes the textures bound to it, for
// the design of anything that stores a texture differently from the NVN texture it stands for (an internal resolution: shader_translate.h's type table and the instructions that
// depend on texel units).
//
// For each texture or surface instruction: the operation, the bank 2 byte offset its handle is read from (an immediate form: 0x20 + 8 slot is a texture handle, 0x120 + 8 slot an
// image handle; the register form of a surface instruction is followed back to the bank 2 load that filled it) or "register" (the bindless forms: the handle is data), whether it
// takes a texel offset, and how many there are. The fragment coordinate components a pixel stage reads (IPA of the position attributes 0x70 to 0x7c), the special registers read
// (thread and workgroup ids), and the memory operations that are not register work: global stores, loads and atomics, shared memory and local memory, surface atomics.
//
// `shader --usage --only <hash prefixes, comma separated>` writes it for those stages; `--only @<texture-survey.json>` for every stage the survey (graphics/vk_survey.h) saw, and
// joins it with the survey's commands: for each texture, the commands (draws and dispatches, weighted by how often each ran in the window) that read it by each kind of instruction.
// The report is written to data/local/runs/latest/shader-usage.json (the tool's own report file, data/local/reports/shader.json, is the shorter summary).

#include <string>
#include <vector>

#include "common/json.h"
#include "graphics/maxwell_decode.h"
#include "graphics/shader_translate.h"
#include "install/install.h"

namespace ttyd {

struct ShaderUsageOp {
    std::string op;      // TEXS, TLDS, TEX, TLD, TLD4, TLD4S, TXQ, TMML, SUST, ...
    std::string cls;     // sample (normalized coordinates), fetch (texel coordinates), gather, size, lod, store, load, atomic
    std::string detail;  // dimension and mode as the instruction says them
    bool image = false;  // the handle is in the image region of bank 2 (0x120 and up)
    s32 slot = -1;       // texture slot (offset 0x20 + 8 slot) or image slot (0x120 + 8 slot); -1: a register handle (bindless) or one that could not be followed
    bool texel_offset = false;  // takes constant or register texel offsets
    bool predicated = false;
    u32 count = 0;
};

struct ShaderUsage {
    std::string hash;
    ShaderKind kind = ShaderKind::Vertex;
    u32 instructions = 0;
    std::vector<ShaderUsageOp> ops;
    u32 frag_coord[4] = {};  // pixel: IPAs of position x, y, z, w
    std::vector<std::pair<std::string, u32>> memory;  // mnemonic and count of STG, LDG, ATOM, ATOM_CAS, RED, ATOMS, ATOMS_CAS, STS, LDS, STL, LDL, SULD, SUST, SURED, SUATOM_CAS
    std::vector<std::pair<u32, u32>> special_registers;  // S2R index and count
    u32 surface_handles_unresolved = 0;
};

ShaderUsage shader_usage_of(const std::string& hash, const ShaderStage& stage);
void shader_usage_write(JsonWriter& json, const ShaderUsage& usage);

// `shader --usage`: see above.
int command_shader_usage(const InstallPaths& paths, const std::string& only, JsonWriter& result);

}  // namespace ttyd
