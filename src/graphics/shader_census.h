#pragma once
// The shader census (ttyd-tool shader --census, DESIGN.txt sections 4 and 8): every Maxwell stage in the game's 289 nn::gfx shader files, decoded.
//
// For each BNSH of knowledge/shader_files.tsv it walks the variations (bnsh.h), takes each stage's code blob, identifies it by the SHA-256 of
// its bytes (a hash of the whole blob, so stages that several variations share count once), and for each distinct stage parses the SPH of a
// graphics stage and decodes every instruction (maxwell_decode.h). It reports what the translator has to handle: the instructions by opcode
// and form, the stage types, the control flow, the constant banks the shaders read, the texture and image handle fields, and every word that
// matches no encoding, ranked by the stages it blocks. It also checks every stage's structure (the code size and alignment, the branch
// targets, the scheduling words, that an EXIT is reachable).
//
// The report goes to data/local/reports/shader.json (it may hold stage hashes, offsets and instruction words, local only). The census command
// also writes knowledge/shader_instructions.tsv: opcode, form, counts, nothing from the shaders themselves.

#include <functional>
#include <string>
#include <vector>

#include "common/file.h"
#include "common/json.h"
#include "graphics/shader_translate.h"
#include "install/install.h"

namespace ttyd {

struct ShaderFileRef {
    std::string path;
    std::vector<std::pair<u64, u64>> regions;  // BNSH (offset, size) in the unpacked file
};

std::vector<ShaderFileRef> read_shader_file_list(const fs::path& tsv);
std::vector<u8> unpack_shader_file(const fs::path& path);

struct ShaderOptions {
    bool prepare = false;    // prepare the native device shader pack from installed SPIR-V
    bool census = false;     // shader --census
    bool translate = false;  // shader --translate: every distinct stage to SPIR-V (shader_tool.cpp)
    bool create = false;     // shader --translate --create: also a VkShaderEXT per valid stage on the real driver
    bool check_alu = false;  // shader --check-alu: the differential ALU test on the GPU (shader_alu_check.cpp)
    bool check_flow = false; // shader --check-flow: every translated stage with more than one block, structured against the forced dispatcher, on the GPU (shader_check_flow.cpp)
    bool check_mem = false;  // shader --check-mem: memory, shared memory, atomics and warp operations against a C++ evaluator (shader_check_mem.cpp)
    bool check_tex = false;  // shader --check-tex: the texture instructions on a synthetic texture (shader_check_tex.cpp)
    bool check_enc = false;  // shader --check-enc: instruction words built from envytools' bit positions against models of the instruction's intent, and the barrier-after-exit programs (shader_check_enc.cpp)
    bool survey = false;     // shader --survey: which instruction bits the game's shaders use (a development report, local only)
    bool usage = false;      // shader --usage: how stages use textures, images and memory, joined with a texture survey's commands (shader_usage.h)
    bool every_stage = false;  // shader --check-flow --every-stage: every stage, not one per control-flow shape
    bool full = false;         // --full: ignore the records of modules already validated, created or flow-tested (shader_record.h), and write them again
    u32 threads = 3;           // --threads <n> (1 to 3): the threads that compile modules in --create and --check-flow (translation, validation and everything else stay on one)
    bool flush_compare = false;  // shader --translate --flush-compare: also the modules without the .FTZ flush tracking (SPIR-V bytes, and with --create the driver's time on each)
    u32 salt = 0;            // --salt <n>: every module of the run gets n in its header's generator word, so that the driver's shader cache misses (a cold compile time)
    bool legacy_writes = false;  // shader --check-mem --legacy-writes: the translation before M4e (a load writes word w before it reads its address for word w + 1): a diagnostic, expected to fail
    u32 hang_guard = 0;     // shader --translate --hang-guard <n>: the modules of `run --shader-guard`, written to data/local/shaders-guard with a budget of n blocks per invocation (shader_translate.h)
    std::string only;        // --only <text>: with --translate, stages whose hash starts with it; with --check-alu, opcodes whose name contains it
};

int command_shader(const InstallPaths& paths, const ShaderOptions& options, JsonWriter& result);

// The distinct stages of the game's shader files (one per code hash, first occurrence, in file order) for the translator tools.
struct ShaderBlob {
    std::string hash;      // SHA-256 of the blob
    u32 slot = 0;          // vertex 0, tessellation control 1, tessellation evaluation 2, geometry 3, pixel 4, compute 5
    std::string file;
    u64 bnsh_offset = 0;
    std::vector<u8> bytes;
    std::vector<u8> control;  // the 288-byte control section of the stage's record (the first record that has this code)
    std::vector<u8> record;   // the stage record itself (0x100 bytes from its start: offsets, sizes and whatever else it holds)
    // The BNSH the stage was found in, valid only during the visit (for surveys that follow the record's offsets), and the record's and the program's offsets in it.
    const u8* bnsh = nullptr;
    u64 bnsh_size = 0;
    u64 record_offset = 0, program_offset = 0;
    u32 variation = 0;
};
void shader_blobs_for_each(const InstallPaths& paths, const std::function<void(const ShaderBlob&)>& visit);
// The pixel stages of one shader file (its path as knowledge/shader_files.tsv names it, e.g. "shaders/aa.bfsha.zst") that sample a texture, by the SHA-256 of their blobs: the
// anti-aliasing enhancement finds the game's own FXAA by them (graphics/anti_aliasing.h). Reads only that file; throws as the census does when the list or the file is missing.
std::vector<std::string> shader_file_sampling_pixel_stages(const fs::path& shader_files, const fs::path& romfs, std::string_view file);
// Decodes a blob into the translator's input; false (with the problem) when the blob's structure does not check out.
bool shader_blob_to_stage(const ShaderBlob& blob, ShaderStage& out, std::string& problem);

// The tool commands of shader_tool.cpp and shader_alu_check.cpp.
int command_shader_translate(const InstallPaths& paths, const ShaderOptions& options, JsonWriter& result);
int command_shader_survey(const InstallPaths& paths, const ShaderOptions& options, JsonWriter& result);
int command_shader_check_alu(const InstallPaths& paths, const ShaderOptions& options, JsonWriter& result);
int command_shader_check_flow(const InstallPaths& paths, const ShaderOptions& options, JsonWriter& result);
int command_shader_check_mem(const InstallPaths& paths, const ShaderOptions& options, JsonWriter& result);
int command_shader_check_tex(const InstallPaths& paths, const ShaderOptions& options, JsonWriter& result);

// inspect --shader <hash>: one stage's SPH fields and disassembly, found by a prefix of its SHA-256 (as shader.json lists them).
int command_inspect_shader(const InstallPaths& paths, const std::string& hash_prefix, JsonWriter& result);

// For ttyd-tool census: runs the shader census, writes knowledge/shader_instructions.tsv and adds a summary object (a value) to `summary`.
// Returns false when the census found a structure problem or an undecodable word (the summary says which).
bool write_shader_instruction_census(const InstallPaths& paths, JsonWriter& summary);

}  // namespace ttyd
