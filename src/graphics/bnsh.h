#pragma once
// The structure of an nn::gfx shader file (BNSH), as far as the shader census and the translator need it: which variations it holds and where
// each stage's code and control section are. Established from the game's own files (knowledge/shader_files.tsv lists the 289 files):
//
//   file header   +0x00 "BNSH", +0x08 u32 version (0x20201), +0x16 u16 offset of the first block, +0x1C u32 file size
//   grsc block    at the first block: "grsc", then +0x10 u16 api (4 = NVN), u16 api version, u8 code type, +0x18 u32 compiler version,
//                 +0x1C u32 variation count, +0x20 u64 offset of the variation array
//   variation     0x40 bytes each; +0x10 is the u64 offset of its program
//   program       +0x08 six u64 offsets, one per stage in the order vertex, tessellation control, tessellation evaluation, geometry,
//                 pixel, compute (0 for a stage the program does not have)
//   stage         +0x08 u64 offset of the control section, +0x10 u64 offset of the code blob, +0x18 u32 size of the blob, +0x1C u32 control size
//   control       magic 0x98761234, with a common 288-byte header. Driver parameters follow the header.
//   code blob     a graphics stage: 0x30 bytes (the word 0x12345678 and zeros), the 0x50-byte SPH, then the code. A compute stage: the word
//                 0x12345679, zeros up to its code, then the code
// All offsets are relative to the start of the BNSH. Variations that differ only in what the game binds share code blobs.

#include <string>
#include <vector>

#include "common/bytes.h"

namespace ttyd {

inline constexpr u32 kBnshStageSlots = 6;  // vertex, tessellation control, tessellation evaluation, geometry, pixel, compute
const char* bnsh_slot_name(u32 slot);       // "vertex", "tess_control", "tess_eval", "geometry", "pixel", "compute"

struct BnshStage {
    u32 variation = 0;
    u32 slot = 0;
    u64 program_offset = 0;
    u64 stage_offset = 0;    // the stage record itself
    u64 control_offset = 0;
    u32 control_size = 0;
    u64 code_offset = 0;
    u32 code_size = 0;
};

struct BnshInfo {
    u32 version = 0;
    u16 api = 0, api_version = 0;
    u8 code_type = 0;
    u32 compiler_version = 0;
    u32 variation_count = 0;        // what the grsc block says
    u32 variations_with_program = 0;
    std::vector<BnshStage> stages;  // every stage of every variation, in variation order
    std::vector<std::string> problems;  // structure that did not check out (the parse goes on past what it can)
};

// Parses the BNSH at `bnsh` (bnsh_size bytes: the file's own size from the header must fit in it).
BnshInfo bnsh_parse(const u8* bnsh, u64 bnsh_size);

}  // namespace ttyd
