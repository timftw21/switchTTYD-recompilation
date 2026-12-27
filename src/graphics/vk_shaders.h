#pragma once
// The game's shader stages as Vulkan shader objects (DESIGN.txt section 4, step 4 M4).
//
// `ttyd-tool shader --translate` writes data/local/shaders/<sha256 of the blob>.spv for each of the game's distinct stages and index.tsv, one row per stage: its kind, the
// interface the translator found, the size of the blob and the FNV-1a hash of its first 128 bytes (the identity nvn_program.cpp gives a stage the game sets), the compute
// workgroup size checked against BNSH reflection, and the bytes of the driver's banks c0 and c2 it reads.
//
// A stage the game sets (nvnProgramSetShaders: the GPU address of its code) uses the head hash to find candidate sizes and verifies the whole blob's SHA-256 at every registration.
// The device-specific pack is prepared before the guest runs. Draws can only load native binaries.
#include <atomic>
#include <map>
#include <memory>
#include "common/file.h"
#include "common/sha256.h"
#include "graphics/shader_create.h"
#include "graphics/shader_translate.h"
#include "graphics/vk_device.h"

namespace ttyd {

struct ShaderRow {
    std::string hash;  // SHA-256 of the blob, 64 hex digits
    ShaderKind kind = ShaderKind::Vertex;
    u64 blob_bytes = 0;
    u64 head = 0;              // FNV-1a of the blob's first 128 bytes
    u32 group[3] = {0, 0, 0};  // compute: the workgroup size (NVN control record)
    u32 banks = 0;             // bit b: constant bank b is read
    std::vector<u32> c0, c2;   // the byte offsets of the driver's banks the stage reads (a register offset too when `*_indirect`)
    bool c0_indirect = false, c2_indirect = false;
    std::vector<u32> uniform_words, uniform_excluded_words;
    std::array<u32, 4> uniform_indexed_lanes{};
    // The stage names a texture by a handle in a register (the bindless forms of TEX, TLD, TLD4, TXD, TXQ and TMML): a handle from the game's own data, not from bank 2, so a draw
    // with it makes the global arrays hold the whole texture and sampler pools (vk_draw.cpp bind_pools). Recorded during offline translation.
    bool bindless = false;
    u32 bindless_banks = 0;  // only when every register handle comes from a known uniform bank
    u32 bindless_zero_word = 0;  // optional condition on an unmodified uniform
    bool vertex_animation = false;
    ParticleShaderInputs particle;
    u32 input_locations = 0;   // vertex: bit n is generic attribute n read by the stage
    bool writes_global = false;
    u32 sampler_slots = 0;
    u32 depth_compare_slots = 0;
    std::string module_hash;
    u64 binary_offset = 0;
    u32 compressed_bytes = 0, native_bytes = 0;
    Sha256::Digest binary_digest{};
    mutable std::string load_error;
    mutable std::atomic<bool> queued{false}, ready{false};
    mutable VkShaderEXT object = VK_NULL_HANDLE;
    const ShaderRow* alpha_always = nullptr;  // optional precompiled fragment variant
    const ShaderRow* sampling = nullptr;      // optional precompiled legacy coordinate and mip filtering variant
    bool sampling_variant = false;
    mutable std::atomic<u64> draws{0};
    mutable std::atomic<u8> game_anti_aliasing{0};  // vk_smaa.cpp: 0 not looked at yet, 1 one of the game's FXAA stages (shaders/aa.bfsha), 2 any other
    mutable const void* draw_plan = nullptr;  // vk_draw.cpp's StagePlan of the stage: the words of the driver banks it reads (made at its first draw, by the recording thread)
    u32 patch_size = 0;  // generated tessellation control stage
};

// Prepares the complete installed stage set for this device before the guest starts.
bool vk_shaders_load(const fs::path& directory, u32 guard_budget, std::string& why);
bool vk_shaders_loaded();
// The head hash narrows the candidate sizes. The full SHA-256 identifies the stage, or the lookup returns null.
const ShaderRow* vk_shader_identify(u64 code_address, u64 head_hash);
// The stage whose SHA-256 begins with the 32 bits `tag` (the hang guard's tag of a stage), or null.
const ShaderRow* vk_shader_with_tag(u32 tag);
void vk_shader_prefetch(const ShaderRow& row);
VkShaderEXT vk_shader_object(const ShaderRow& row, bool alpha_always = false, bool extended_sampling = false);
VkShaderEXT vk_tess_control_object(u32 patch_size, u32 input_locations);
// The one creator (its layouts are every draw's pipeline layout).
ShaderObjectCreator& vk_shader_creator();
void vk_shaders_report(JsonWriter& json);
}  // namespace ttyd
