#pragma once
// The game's shader stages as Vulkan shader objects (DESIGN.txt section 4, step 4 M4).
//
// `ttyd-tool shader --translate` writes data/local/shaders/<sha256 of the blob>.spv for each of the game's distinct stages and index.tsv, one row per stage: its kind, the
// interface the translator found, the size of the blob and the FNV-1a hash of its first 128 bytes (the identity nvn_program.cpp gives a stage the game sets), the compute
// workgroup size from the BNSH reflection, and the bytes of the driver's banks c0 and c2 it reads.
//
// A stage the game sets (nvnProgramSetShaders: the GPU address of its code) is identified by the head hash and, where several stages share one, by the SHA-256 of the whole blob
// at that address. A shader object is made the first time a draw needs it, on one of up to three worker threads (the same limit as the CompileQueue), from the driver's own
// binary when the cache directory has one for this driver (vkGetShaderBinaryDataEXT) and from the SPIR-V otherwise; the game's thread waits for the result only in a headless
// run, and the report says how often and how long.

#include <atomic>
#include <condition_variable>
#include <deque>
#include <map>
#include <memory>
#include <thread>

#include "common/file.h"
#include "graphics/shader_create.h"
#include "graphics/shader_translate.h"
#include "graphics/vk_device.h"

namespace ttyd {

struct ShaderRow {
    std::string hash;  // SHA-256 of the blob, 64 hex digits
    ShaderKind kind = ShaderKind::Vertex;
    bool translated = false;
    std::string unsupported;  // why it did not translate
    u64 blob_bytes = 0;
    u64 head = 0;              // FNV-1a of the blob's first 128 bytes
    u32 group[3] = {0, 0, 0};  // compute: the workgroup size (BNSH reflection)
    u32 banks = 0;             // bit b: constant bank b is read
    std::vector<u32> c0, c2;   // the byte offsets of the driver's banks the stage reads (a register offset too when `*_indirect`)
    bool c0_indirect = false, c2_indirect = false;
    u32 input_locations = 0;   // vertex: bit n is generic attribute n read by the stage
    u32 output_locations = 0;
    u32 color_targets = 0;
    // The shader object, once made: 0 not asked for, 1 queued, 2 ready, 3 failed.
    std::atomic<u32> state{0};
    VkShaderEXT object = VK_NULL_HANDLE;
    std::string error;
    u64 draws = 0;  // times a draw bound it
};

// Loads index.tsv of `directory` (once). False, with the reason, when it is missing or empty.
bool vk_shaders_load(const fs::path& directory, std::string& why);
bool vk_shaders_loaded();
// The stage whose code the game set at `code_address` (the head hash is already known to the caller), or null. Identification looks the head up and, where several stages share it,
// hashes the whole blob at the address.
const ShaderRow* vk_shader_identify(u64 code_address, u64 head_hash);
// The stage whose SHA-256 begins with the 32 bits `tag` (the hang guard's tag of a stage), or null.
const ShaderRow* vk_shader_with_tag(u32 tag);
// The shader object of a stage: asks for it to be made and, when `wait`, waits until it is. Null when it is not ready (and not waited for) or failed (the run stops naming it).
VkShaderEXT vk_shader_object(const ShaderRow& row, bool wait);
// The one creator (its layouts are every draw's pipeline layout).
ShaderObjectCreator& vk_shader_creator();
void vk_shaders_report(JsonWriter& json);
// Ends the workers (the run's end): waits for what is queued.
void vk_shaders_stop();

}  // namespace ttyd
