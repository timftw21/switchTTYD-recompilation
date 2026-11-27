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

#include <string>

#include "common/file.h"
#include "common/json.h"
#include "install/install.h"

namespace ttyd {

struct ShaderOptions {
    bool census = false;  // shader --census
};

int command_shader(const InstallPaths& paths, const ShaderOptions& options, JsonWriter& result);

// inspect --shader <hash>: one stage's SPH fields and disassembly, found by a prefix of its SHA-256 (as shader.json lists them).
int command_inspect_shader(const InstallPaths& paths, const std::string& hash_prefix, JsonWriter& result);

// For ttyd-tool census: runs the shader census, writes knowledge/shader_instructions.tsv and adds a summary object (a value) to `summary`.
// Returns false when the census found a structure problem or an undecodable word (the summary says which).
bool write_shader_instruction_census(const InstallPaths& paths, JsonWriter& summary);

}  // namespace ttyd
