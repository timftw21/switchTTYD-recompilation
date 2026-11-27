#pragma once
// The Maxwell to SPIR-V shader translator (DESIGN.txt section 4, step 4 M3a: ALU, control flow, constant banks, vertex and pixel I/O; M3b adds
// textures, memory, surfaces, warp operations, compute and tessellation). One call translates one stage: the decoded code, its constant bank 1 data and,
// for a graphics stage, its program header.
//
// THE RESOURCE INTERFACE (fixed here so that M4 binds against it; the translator, the shader-object creation in ttyd-tool and the check tool all use it)
//
//   Set 0, shared by every stage, bound once per frame (descriptor indexing: PARTIALLY_BOUND, UPDATE_AFTER_BIND, VARIABLE_DESCRIPTOR_COUNT on the last
//   binding of each array):
//       binding 0  sampled images, 1D          binding 6  samplers, indexed by the NVN sampler id
//       binding 1  sampled images, 2D          binding 7  storage images, 1D           (indexed by the NVN image id)
//       binding 2  sampled images, 2D array    binding 8  storage images, 2D
//       binding 3  sampled images, 3D          binding 9  storage images, 2D array
//       binding 4  sampled images, cube        binding 10 storage images, 3D
//       binding 5  sampled images, cube array  binding 11 storage images, cube (as 2D array)
//     The sampled image arrays are indexed by the NVN texture id (the id in the texture pool); float sampled type; `Unknown` format storage images
//     (shaderStorageImage{Read,Write}WithoutFormat). Nothing in M3a uses set 0: a module declares a binding only when an instruction reads it.
//   Set 1 + stage index (vertex 0, tessellation control 1, tessellation evaluation 2, geometry 3, pixel 4, compute 5): the stage's constant banks as
//       uniform buffers, binding = the bank number: 0 and 2 to 17 (c1 is the stage's own constant data, baked into the code). Each is one block with a
//       single member `uint data[16384]` (64 KiB, scalar block layout), so c[b][R+imm] indexes words. Banks the stage reads are declared; a bank that is
//       not bound (null descriptor) or an offset past 64 KiB reads 0, as Maxwell does (VK_EXT_robustness2: robustBufferAccess2, nullDescriptor).
//   Push constants (RenderParameters, 128 bytes, visible to every stage): offset 0 alpha test function (0 never, 1 less, 2 equal, 3 lequal, 4 greater,
//       5 notequal, 6 gequal, 7 always: NVN's compare enum minus 1 is what M4 writes), 4 alpha reference (float bits), 8 render target height (float
//       bits), 12 y flip (float bits, 1.0 or -1.0), 16 to 127 free for M4 (the draw's base vertex and base instance are the first of them: see below).
//   Vertex inputs: location = NVN generic attribute index, declared vec4 float (assumption recorded per stage; M4 handles integer attribute formats when
//       the game binds any). Outputs: location = generic slot, vec4 float. Fragment inputs and outputs the same way; outputs location = render target.
//
// Vertex id and instance id. Maxwell's ALD of attribute 0x2fc (the vertex id) and 0x2f8 (the instance id) are the values the hardware counts from the draw's
// first vertex and first instance. The translator reads Vulkan's VertexIndex and InstanceIndex for them, which agree with Maxwell for a draw without a base
// vertex and a base instance of 0. What a base vertex or base instance does to Maxwell's values is not settled here (the translator does not subtract
// anything): M4 decides it from the draws the game makes (a base value of 0 everywhere makes the question moot).

#include <span>
#include <string>
#include <vector>

#include "common/bytes.h"
#include "graphics/maxwell_decode.h"

namespace ttyd {

enum class ShaderKind : u8 { Vertex, TessControl, TessEval, Geometry, Pixel, Compute };
inline constexpr u32 kShaderKindCount = 6;
const char* shader_kind_name(ShaderKind kind);

enum class FlowTier : u8 { Straight, Structured, Dispatcher };  // Straight: one block, no branches (counted with Structured in reports)
const char* flow_tier_name(FlowTier tier);

// A stage as the translator takes it: the decoded code (offsets count the scheduling words, from the first group of the code), the stage's constant
// bank 1 data, and for a graphics stage the SPH.
struct ShaderStage {
    ShaderKind kind = ShaderKind::Vertex;
    MxCode code;
    std::vector<u8> constants;  // bank 1: the blob's bytes after the code and its padding
    MxSph sph;
    bool has_sph = false;
    u32 code_start = 0;         // the code's offset in the blob (what reports add to an instruction offset to name it in the blob)
};

// What a stage needs from the draw and where each thing is (the interface of the index file ttyd-tool writes).
struct ShaderAttribute {
    u32 location = 0;
    u32 component_mask = 0;  // which of x, y, z, w are read (inputs) or written (outputs)
    u32 interpolation = 0;   // pixel inputs: 0 perspective, 1 linear, 2 flat; bit 4 centroid, bit 5 sample
};
struct Unsupported {
    std::string what;        // an opcode and form, or a feature
    u32 offset = 0;          // blob offset of the first instruction found
    u64 word = 0;
    u32 count = 0;
};
struct ShaderInterface {
    std::vector<ShaderAttribute> inputs, outputs;
    u32 banks_used = 0;      // bit b: constant bank b is read (other than bank 1)
    bool reads_c1 = false, indirect_c1 = false;
    bool writes_depth = false, writes_sample_mask = false, kills = false, reads_frag_coord = false, reads_front_facing = false, reads_point_coord = false;
    bool writes_position = false, writes_point_size = false, writes_layer = false, writes_viewport = false, reads_vertex_id = false, reads_instance_id = false;
    u32 clip_distances = 0;  // bit i: clip distance i is written
    u32 color_targets = 0;   // pixel: bit i: render target i is written
    FlowTier tier = FlowTier::Straight;
    std::string tier_reason; // why the structurizer did not take it (empty when it did)
    u32 blocks = 0, instructions = 0;
    std::vector<std::string> assumptions;  // per stage, for M4 (attribute types)
    std::vector<Unsupported> unsupported;  // empty when the stage translated
};

struct TranslateOptions {
    bool force_dispatcher = false;  // for tests: use the universal fallback even where the structurizer would do
    bool alu_test = false;          // the check tool's mode: see shader_alu_check.cpp
    u32 test_register_count = 0;    // alu_test: registers R0 to R(n-1) are loaded from and stored to the test buffer (set 0, binding 0), then the predicates and flags
};

struct TranslateResult {
    bool ok = false;               // a module was produced
    std::vector<u32> spirv;
    ShaderInterface iface;
    std::string error;             // a stage that is malformed (not an unsupported instruction)
};

TranslateResult translate_shader(const ShaderStage& stage, const TranslateOptions& options = {});

// True when the control-flow graph of the stage can be built (every branch lands in the code and every BRX's jump table, read from the stage's constants, names
// instruction slots). shader_blob_to_stage uses it to find where a stage's constant data starts when code that only a BRX reaches lies behind the last EXIT.
bool shader_flow_builds(const ShaderStage& stage);

// The mnemonic and form of an instruction as the queue names it ("FADD.reg").
std::string shader_op_name(const MxInst& inst);

}  // namespace ttyd
