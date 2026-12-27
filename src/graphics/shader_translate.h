#pragma once
// The Maxwell to SPIR-V shader translator (DESIGN.txt section 4, step 4 M3a: ALU, control flow, constant banks, vertex and pixel I/O; M3b adds
// textures, memory, surfaces, warp operations, compute and tessellation). One call translates one stage: the decoded code, its constant bank 1 data and,
// for a graphics stage, its program header.
//
// THE RESOURCE INTERFACE (fixed here so that M4 binds against it; the translator, the shader-object creation in ttyd-tool and the check tool all use it)
//
//   ONE PIPELINE LAYOUT FOR EVERY STAGE. Every shader object is made with the same seven descriptor set layouts, in this order, and the same push constant range
//   (shader_create.cpp makes them; ShaderObjectCreator::global_layout, bank_layout and push_range hand them out): set 0 the global arrays, then sets 1 to 6 the constant banks
//   of the vertex, tessellation control, tessellation evaluation, geometry, pixel and compute stage (a module reads the set of its own stage), and 128 bytes of push constants
//   visible to all stages. M4 binds with this one pipeline layout (a vertex and a pixel stage drawn together always have compatible layouts, set by set).
//
//   Set 0, shared by every stage, bound once per frame (descriptor indexing: every binding PARTIALLY_BOUND and UPDATE_AFTER_BIND; fixed counts: 65,536 per sampled image
//   array, 4,096 samplers, 65,536 per storage image array: NVN registers an image in the texture pool, so an image id is a texture id, M4g):
//       binding 0  sampled images, 1D          binding 6  samplers, indexed by the NVN sampler id
//       binding 1  sampled images, 2D          binding 7  storage images, 1D           (indexed by the NVN image id)
//       binding 2  sampled images, 2D array    binding 8  storage images, 2D
//       binding 3  sampled images, 3D          binding 9  storage images, 2D array
//       binding 4  sampled images, cube        binding 10 storage images, 3D
//       binding 5  sampled images, cube array  binding 11 storage images, cube (as 2D array)
//                                              binding 12 the type table: a storage buffer of one u32 per NVN texture id, the id's view type (0 1D, 1 2D, 2 2D array, 3 3D,
//                                                         4 cube, 5 cube array); TXQ has no dimension field of its own and reads the table to say which array holds the image.
//                                                         Then one u32 per image id (at kSampledArrayCount + id): the storage array (0 to 4) its image view is in, for
//                                                         the TXQ of an image handle (M4l).
//                                                         Bit 8 (0x100) of either kind of word says the id's image is SCALED (see RESOLUTION SCALING below); the low byte is the type: every use of a word
//                                                         that switches on the type masks it with 0xFF first
//     A texture or surface instruction names its object by a handle word: for an immediate form the word at byte (13-bit index) * 4 of constant bank 2, for a bindless form a
//     register. Bits 0 to 19 are the NVN texture id (the image array of the instruction's dimension, indexed non-uniformly), bits 20 and up the sampler id (binding 6); a
//     surface instruction uses the low 20 bits as the NVN image id in storage arrays 7 to 11. The sampled image arrays have a float sampled type and are declared with the
//     image depth "no indication", so that one declaration serves plain and depth-compare sampling of the same descriptor (the sampler says which: M4 pairs a depth texture
//     with a compare sampler). An integer-format texture (SINT or UINT views) cannot be read through them: M4 binds none (the game's textures are float or depth formats).
//     Storage images have the `Unknown` format (shaderStorageImage{Read,Write}WithoutFormat). A module declares a binding only when an instruction reads it.
//     Sampling away from a fragment stage: there are no derivatives, so an implicit-level sample reads level 0 and a bias is the level. A texture offset must be a constant
//     of the translation (a register holding a MOV32I immediate of the same block); a gather takes a dynamic one. Cube maps and cube arrays are declared (SampledCubeArray).
//   Set 1 + stage index (vertex 0, tessellation control 1, tessellation evaluation 2, geometry 3, pixel 4, compute 5): the stage's constant banks as
//       uniform buffers, binding = the bank number: 0 and 2 to 17 (c1 is the stage's own constant data, baked into the code). Each is one block with a
//       single member `uint data[16384]` (64 KiB, scalar block layout), so c[b][R+imm] indexes words. Banks the stage reads are declared; a bank that is
//       not bound (null descriptor) or an offset past 64 KiB reads 0, as Maxwell does (VK_EXT_robustness2: robustBufferAccess2, nullDescriptor).
//   Push constants (RenderParameters, 128 bytes, visible to every stage): offset 0 alpha test function (0 never, 1 less, 2 equal, 3 lequal, 4 greater,
//       5 notequal, 6 gequal, 7 always: NVN's compare enum minus 1 is what M4 writes), 4 alpha reference (float bits), 8 render target height (float
//       bits), 12 y flip (float bits, 1.0 or -1.0), then word 6 (byte 24) the resolution scale of the run N, word 7 (byte 28) the scale of the current pass, word 10 (byte 40) the sub-texel
//       offset of a compute sub-dispatch (all three: RESOLUTION SCALING below), words 8 and 9 the hang guard's buffer address, words 16 to 20 the tessellation levels; the rest is free for M4
//       (the draw's base vertex and base instance, words 4 and 5, are the first of them: see below).
//   Vertex inputs: location = NVN generic attribute index, declared vec4 float (assumption recorded per stage; M4 handles integer attribute formats when
//       the game binds any). Outputs: location = generic slot, vec4 float. Fragment inputs and outputs the same way; outputs location = render target. A fragment
//       input's interpolation is the program header's own word (the SPH's imap: perspective, screen-linear or constant per component; the IPA modes of the code agree).
//
//   Compute stages. The NVN control record holds x, y and z at +0x748, after its common 288-byte header.
//   Shared storage is the byte count at +0x754. Each shader gets those dimensions and that allocation.
//   The offline reader checks every size against BNSH reflection. Subgroup size 32 is required for
//   Maxwell's SHFL, VOTE, FSWZADD and the lane masks of S2R (set on the shader object by ShaderObjectCreator).
//   Which lanes are active. A warp operation is run by the lanes that reach it with their guard true, and by no others (a guarded SHFL or VOTE sits in a branch of its own); a
//   shuffle from a lane that is not running gives an unspecified value, as on the hardware. The lanes that diverged at a branch must be one subgroup again where the paths meet,
//   as Maxwell's reconvergence stack makes them: a module that uses SHFL or VOTE asks for SPV_KHR_maximal_reconvergence (`TranslateOptions::maximal_reconvergence`, on by default;
//   the device has VK_KHR_shader_maximal_reconvergence, and vk_device.cpp enables it when it is there), and the structurizer's structured control flow then keeps them together.
//   The dispatcher of such a stage (every BRX stage, 800 of the game's compute stages) lets only the lanes at the lowest block number run a turn and the others wait, with a
//   subgroup minimum (hence the arithmetic subgroup operation among the device requirements): without that a merge block would run twice, each time for some of the lanes (`shader
//   --check-mem` shows it: [dispatcher, lanes not held together]). Such a module requires the device's maximal reconvergence (`ShaderInterface::requires_maximal_reconvergence`). Local memory (LDL, STL) is a private
//   array sized from the program header (a graphics stage) or from the highest static offset of the code, at least 64 bytes; shared memory (LDS, STS, ATOMS) is workgroup memory.
//
//   Global memory. LDG and STG take the 64-bit address of their register pair and read or write it through a PhysicalStorageBuffer64 pointer: the address in the register must
//   be a Vulkan buffer device address. The NVN addresses the game holds today are our own bump-allocated GPU addresses (nvn_memory.cpp: nvnMemoryPoolGetBufferAddress,
//   nvnBufferGetAddress and nvnTextureGetTextureAddress are native, and the pool's gpu_base comes from the allocator, not from Vulkan). M4 makes them equal: a pool's GPU
//   address is the device address of the buffer that holds the pool (vk_pool_create already gets it), taken before the pool is entered in the address map.
//
// RESOLUTION SCALING. The game addresses textures and viewports in guest pixels. Eligible
// render targets have a larger Vulkan image. RenderScale expresses the ratio in sixths.
//   Binding 12 records the view class, the scaled flag (bit 8), and the view's first mip
//   at kTypeTableLevelShift. Its second section records each scaled image's original
//   width and height. TXQ uses those dimensions so rounding a physical mip loses no information.
//   Push words 6 and 7 hold the run and render-pass factors in sixths. Word 10 holds
//   the x and y offsets of a compute sub-dispatch in its low and high 16 bits.
//   TLD, TLDS, TLDB and SUST map the edges of each guest texel to physical pixel centres.
//   The last block includes the far edge of the actual mip. Fetches clamp the sub-texel
//   offset to the selected block. Compute stores skip offsets beyond the block.
//   In a scaled pass, FragCoord is converted back to guest units. The raw pixel position
//   selects the sub-texel for a fragment fetch from a texture of the same scale.
//   TLD4.PTP scales the gather offsets to image texels. The game's offsets span -4 to 4.
//   Normalized TEX/TEXS samples retain the hardware derivatives and constant offsets in
//   image texels. Native-resolution runs use the original coordinates.
//
// Maxwell ALD 0x2fc reads the vertex id. ALD 0x2f8 reads the zero-based instance within the draw, so remove
// firstInstance from Vulkan's InstanceIndex. Reads of c0[0x644] get the base separately from BaseInstance.

#include <array>
#include <span>
#include <string>
#include <vector>

#include "common/bytes.h"
#include "graphics/maxwell_decode.h"

namespace ttyd {

// The translator's version, in the key of the records of work done on its modules (shader_record.h) and in the key of the runtime's cache of driver binaries (vk_shaders.cpp
// cache_key). That cache names a binary by the game's stage hash, not by the module's content, so change the version with EVERY change of what a module contains, not only
// with a change of meaning no module shows: under an old version a run keeps using the binaries of the old modules (M4l's fix ran in no game run until m4m.1 for that reason).
inline constexpr const char* kShaderTranslatorVersion = "aot.16";  // aot.16: separate precompiled sampler variants and point size. aot.15: NVN sampler coordinates and GPU draw parameters. aot.14: recover NVN stage parameters, sampler use, base instance and surviving SYNC arms. aot.13: TLD4 with four offsets takes texel i0j0 at each, TMML's mask names its levels, FSWZADD's two subtractions were swapped, a pixel stage's BRX is structured (the quads meet again at its merge); and encodings no stage of the game has: TEXS mode 5's operand order, .PO, .X with a negation, .SAT of a negated operand, BFE.S32 past bit 31, LOP's false predicate, immediate RRO and SHF, partial colour masks, IPA's offset. aot.12: sample GPU particle positions and both bracketing vertex animation frames. aot.11: sample emitter clocks without a displacement attribute. aot.10: decode and re-encode vertex rotations. aot.9: sample particle direction using the previous GPU streams and match birth ticks. aot.7: separate particle position and clock intervals. aot.6: fractional texel mapping and logical view sizes. aot.5: particle vertices sample position and emitter time with push word 13. aot.4: the vertex-animation stages blend sampled poses using push words 11 and 12. aot.3: internal resolution scaling (RESOLUTION SCALING in the header comment): texel fetches, size queries, surface stores, gather offsets and FragCoord convert between the game's units and the images of a scaled run through the type table's bit 8 and push constant words 6, 7 and 10, which every module's push constant block now declares (11 words); a constant texel offset of TLD, TLDS and TLDB is folded into the coordinate, no longer an operand; the results are the same at a scale of 1. aot.2: initialize vertex output components to (0, 0, 0, 1). aot.1: draw formats are data in the installed modules. m4n.3: Maxwell ALU and surface instruction encodings; m4n.2: predicate texture accesses as well as their results; m4n.1: preserve loop exit arms and post-loop joins in structured control flow; m4m.1: (M4m) an invocation that leaves through a conditional EXIT with barriers ahead stays, marked dead, and executes the stage's own barriers with the others in uniform control flow (structured form; no barrier copies in divergent control flow); (M4l) a TXQ of an image handle (bank 2 at 0x120 + 8 i) queries the storage image through the image half of the type table, not the sampled arrays, which hold nothing under an image id (every such size was 0); m4j.1: SHF.L gives the high word of the funnel (Mesa NAK SM50, PTX shf.l): all 1,357 of the game's SHF.L Rx, RZ, 7, Rx were 0, now Rx << 7; the 32-bit funnel clamps at 32; m4i.1: a conditional EXIT in a stage with barriers executes the barriers the rest of the workgroup still has ahead before it returns (Maxwell counts an exited invocation as arrived; Vulkan waits for it: the GPU hang in the curtain scene's reduction stage 01f7b49eaaee); m4h.1: SUST takes its image handle from register Rc (39..46) when bit 51 is clear, as all the game's SUSTs do (envytools gm107.c), not from bank 2 at the register number's offset; m4f.2: FADD's and FMNMX's negations of A and B (bits 48 and 45) were swapped, FFMA32I's sat, neg product and neg C bits were misplaced (envytools gm107.c); m4f.1: constant bank 1 starts behind the epilogue group when the last EXIT's group ends at a boundary (395 stages); m4e.1: every source is read before any destination is written (LDG, LDS, LDL, LDC, ALD); m4d.1: bounds hardening of untrusted texture indices and of dynamic local and shared memory accesses

// The size of the descriptor arrays of set 0 (shader_create.cpp, vk_draw.cpp): the last element of each is reserved, never written by the runtime and kept a null descriptor, and
// an untrusted index at or past it is sent there (Tx::clamp_index). The runtime stops a run that binds a texture under the reserved id.
inline constexpr u32 kSampledArrayCount = 65536, kSamplerArrayCount = 4096, kStorageArrayCount = 65536;  // M4g: storage images 4096 -> 65536 (the game binds an image under texture-pool id 4504)
// Bit 8 of a word of the type table (set 0 binding 12): the id's image is scaled by the run's internal resolution factor (RESOLUTION SCALING above). The low byte is the view type.
inline constexpr u32 kTypeTableScaled = 0x100;
inline constexpr u32 kTypeTableLevelShift = 16;  // the view's first mip level in its type word
inline constexpr u32 kTypeTableViewSizes = kSampledArrayCount + kStorageArrayCount;  // base of the packed guest width/height words
inline constexpr u32 kTypeTableRectangle = 0x200;  // pixel coordinates, no normalization by the game
inline constexpr u32 kSamplerParams = 2 * kTypeTableViewSizes;  // four words per sampler: modes, bias, trilinear slope, packed LOD clamps
inline constexpr u32 kSampledViewExtents = kSamplerParams + 4 * kSamplerArrayCount;  // physical width/height and depth at the view's first level
inline constexpr u32 kTypeTableWords = kSampledViewExtents + 2 * kSampledArrayCount;
inline constexpr u32 kPointSizePush = 25;
// The layouts of the descriptor sets the shader objects are made with (shader_create.cpp), in the keys of the binary cache (vk_shaders.cpp) and of the records of creation and flow tests
// (shader_tool.cpp, shader_check_flow.cpp): change it with any change of those layouts, so that nothing made under the old ones is taken for current.
inline constexpr const char* kShaderSetLayoutTag = "set layouts 2";  // 2: 65,536 storage images per array (M4g)

enum class ShaderKind : u8 { Vertex, TessControl, TessEval, Geometry, Pixel, Compute };
inline constexpr u32 kShaderKindCount = 6;
const char* shader_kind_name(ShaderKind kind);

enum class TessSpacing : u8 { Equal, FractionalOdd, FractionalEven };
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
    std::array<u32, 3> group{};
    u32 shared_bytes = 0;
    TessSpacing tess_spacing = TessSpacing::Equal;
    bool tess_point_mode = false, tess_clockwise = false;
    u32 code_start = 0;         // the code's offset in the blob (what reports add to an instruction offset to name it in the blob)
};

// What a stage needs from the draw and where each thing is (the interface of the index file ttyd-tool writes).
struct ShaderAttribute {
    u32 location = 0;
    u32 component_mask = 0;  // which of x, y, z, w are read (inputs) or written (outputs)
    u32 interpolation = 0;   // pixel inputs: 0 perspective, 1 linear, 2 flat; bit 4 centroid
};
struct Unsupported {
    std::string what;        // an opcode and form, or a feature
    u32 offset = 0;          // blob offset of the first instruction found
    u64 word = 0;
    u32 count = 0;
};
struct ShaderInterface {
    bool writes_global = false;
    u32 sampler_slots = 0;  // direct c2 texture slots whose shader instructions actually read a sampler
    bool uses_sampling = false;  // needs the additional sampler variant when the draw uses extended addressing
    u32 depth_compare_slots = 0;  // statically bound sampled slots used with a comparison reference
    std::vector<ShaderAttribute> inputs, outputs;
    u32 banks_used = 0;      // bit b: constant bank b is read (other than bank 1)
    u32 bindless_banks = 0;  // sources of unmodified register handles, zero when unproven
    u32 bindless_zero_word = 0;  // optional (bank << 14) | word that must be zero for this mask
    // The two banks the runtime fills (the driver's own): c0 holds the storage buffer descriptors, c2 the bound texture and image handles (knowledge/README.md). The byte offsets a
    // stage reads statically, in the order it reads them; `indirect`: it also reads with a register offset (any word of the bank).
    std::vector<u32> c0_offsets, c2_offsets;
    bool c0_indirect = false, c2_indirect = false;
    std::vector<u32> uniform_float_words, uniform_opaque_words;  // (bank << 14) | word index for each direct uniform read
    u32 uniform_indirect = 0;       // bit b: the stage also indexes bank b dynamically
    std::array<u32, 4> uniform_indexed_float{}, uniform_indexed_opaque{};  // indexed bank masks by word offset modulo four
    bool reads_c1 = false, indirect_c1 = false;
    bool writes_depth = false, writes_sample_mask = false, kills = false, reads_frag_coord = false, reads_front_facing = false, reads_point_coord = false;
    bool subgroup_ops = false;  // the stage ballots, votes or shuffles (SHFL, VOTE): what it computes depends on which lanes are active there (TranslateOptions::maximal_reconvergence)
    bool requires_maximal_reconvergence = false;  // the module needs VK_KHR_shader_maximal_reconvergence (the dispatcher's lockstep does): a device without it cannot take the module
    bool writes_position = false, writes_point_size = false, writes_layer = false, writes_viewport = false, reads_vertex_id = false, reads_instance_id = false;
    u32 clip_distances = 0;  // bit i: clip distance i is written
    u32 color_targets = 0;   // pixel: bit i: render target i is written
    FlowTier tier = FlowTier::Straight;
    std::string tier_reason; // why the structurizer did not take it (empty when it did)
    u32 blocks = 0, instructions = 0;
    // Bounds hardening (M4d): the sites of the stage whose index the runtime does not check, and so the module clamps. A texture or sampler handle that is not a constant offset
    // of bank 2 (a register, a bank-2 word read with a register offset, memory) is untrusted: its index is clamped to the descriptor array's reserved null element. A local or shared
    // memory access with a register base is dynamic: an index past the array reads 0 and a store or atomic is not made. Surface (SUST) handles are always constant offsets of bank 2.
    u32 untrusted_texture_sites = 0, dynamic_local_sites = 0, dynamic_shared_sites = 0;
    u32 exit_barrier_sites = 0, exit_barrier_sites_unbalanced = 0, exit_barriers_added = 0;  // conditional EXITs with barriers after them (Tx::exit_barriers)
    u32 exit_sites_kept_alive = 0;  // of those, the ones whose invocations stay, marked dead, to execute the barriers with the others (Tx::leave_alive, M4m)
    u32 image_size_query_sites = 0;  // TXQs of an image handle (bank 2 at 0x120 + 8 i): size queries of a storage image (op_txq)
    std::vector<std::string> assumptions;  // per stage, for M4 (attribute types)
    std::vector<Unsupported> unsupported;  // empty when the stage translated
};

// The tessellation control stage the runtime puts before a tessellation evaluation stage when the game's program has none: `patch_vertices` vertices in and out, every generic
// per-vertex location of `location_mask` copied, the levels from push constant bytes 64 to 87 (outer 0 to 3, inner 0 and 1). The module is the stage itself: shader_translate_tess.cpp.
std::vector<u32> shader_passthrough_tess_control(u32 patch_vertices, u32 location_mask);

// The draw writes these per-stage words after the last NVN handle in bank 2.
inline constexpr u32 kVertexFormatWords = 0x320;
inline constexpr u32 kUnsignedTextureMask = 0x3a0, kSignedTextureMask = 0x3a4;
inline constexpr u32 kExpiredUniformMask = 0x3a8;  // --shader-guard, one bit per constant bank

// vat.bfsha's vertex stages share this material layout and sampler assignment.
inline constexpr u32 kVatBank = 6, kVatCountWord = 5, kVatFrameWord = 6;
inline constexpr u32 kVatPositionSlot = 5, kVatRotationSlot = 6;
inline constexpr u32 kVatPhasePush = 11, kVatWeightPush = 12, kVatFramePush = 13;  // word 13 is shared with particle programs

// All reflected emitters share the clock. Some supply displacement per tick,
// others upload snapshots or build strips. Location 32 denotes an absent input.
struct ParticleShaderInputs {
    u32 position = 32, delta = 32, bank = 0;
    u32 velocity = 32;  // xyz velocity, w birth tick
    bool snapshots() const { return bank && delta == 32; }
};
inline constexpr u32 kParticleTimeWord = 8, kParticleStepWord = 10;
// The emitter's static block (the archive's sysEmitterStaticUniformBlock: the emitter's name and settings, in the effect resource) is bank 9 of every particle program in the game's
// archives (in the captures, Turf_* of win.ptcl and WindBreath and Spiral_Smoke of NPC.ptcl). Its address names the emitter while the effect is loaded (vk_interp_particle_rewind).
inline constexpr u32 kParticleStaticBank = 9;
inline constexpr u32 kParticlePositionRewindPush = 13, kParticleClockRewindPush = 14;
// Words 16–21 are reserved for tessellation. The history address occupies two words.
inline constexpr u32 kParticleWeightPush = 15, kParticleHistoryPush = 22, kParticleCountPush = 24;
// Projection matrices in the native Shadow uniform, in words.
inline constexpr u32 kShadowProjections[] = {4, 20, 212, 228};

struct TranslateOptions {
    ParticleShaderInputs particle;
    bool draw_formats = false;  // installed shader ABI: select vertex and texture numeric types using draw data
    bool extended_sampling = false;  // legacy wrapping, trilinear optimization and rectangle coordinates
    bool alpha_always = false;  // the draw's alpha comparison cannot discard a fragment
    bool vertex_animation = false;  // blend complete atlas samples on intermediate presentations
    bool force_dispatcher = false;  // for tests: use the universal fallback even where the structurizer would do
    // The check tools' mode: a compute module of 32 invocations per workgroup over a test buffer (set 7, binding 0): invocation g = GlobalInvocationId.x owns the words from
    // g * stride (stride = test_register_count + 14): registers R0 to R(test_register_count - 1), then P0 to P6 (0 or 1), the flags Z S C O, then (flow_test) the sink word, the
    // timeout flag and the path hash (a hash of the numbers of the blocks the invocation executed, in order). An invocation that runs out of its block budget stores only those
    // three words (a loop that never ends is a stage the random inputs cannot end).
    // The module loads them first and stores them last; the stage's banks and the global descriptor set are the real interface (banks at set 6).
    bool alu_test = false;
    u32 test_register_count = 0;
    // For whole game stages (shader --check-flow): every instruction that reads or writes anything outside the registers (attributes, textures, memory, warp operations) is
    // replaced by a hash of its operands (reads) or an update of the sink word (writes), so that two translations of one stage can be compared on the GPU; KIL sets a flag. The
    // hash takes each register with every NaN as one NaN and -0 as +0 (the payload of a NaN and the sign of a zero are the compiler's choice and would be amplified by a hash).
    // A stage that has not ended after test_budget block executions ends there (0: 4096), in the structurizer and the dispatcher alike.
    bool flow_test = false;
    u32 test_budget = 0;
    bool no_flush_tracking = false;  // emit every .FTZ flush instead of skipping the inputs already known to be flushed (the check compares the two)
    // The hang guard (a diagnostic of `run --shader-guard`, never in accuracy runs; 0 is off and changes nothing in the module): every block start spends one unit of the
    // invocation's budget of `hang_guard` blocks; when it is spent the invocation stores 1, `hang_guard_tag` (the first 32 bits of the stage's SHA-256) and the block number plus one
    // into the first three words of the host-visible buffer whose device address the push constants carry in words 8 (low) and 9 (high), and returns. A loop that never ends is
    // then a stage the host can name, not a GPU the operating system resets.
    u32 hang_guard = 0;
    u32 hang_guard_tag = 0;
    // A module that uses SHFL or VOTE asks for maximal reconvergence (SPV_KHR_maximal_reconvergence: the lanes that diverged at a branch are one subgroup again at its merge,
    // as Maxwell's reconvergence stack makes them): the device must offer VK_KHR_shader_maximal_reconvergence (this one does; vk_device.cpp enables it when it is there).
    bool maximal_reconvergence = true;
    // The dispatcher of a stage with SHFL or VOTE runs the lanes at the lowest block number together and the others wait (see emit_dispatcher); false is the plain switch, which runs
    // a merge block in pieces (kept to show what that does: `shader --check-mem`).
    bool dispatcher_lockstep = true;
    u32 cache_salt = 0;            // the generator word of the module header: a nonzero value makes the module differ from the same module without it (a driver's shader cache misses)
    // M4e: an instruction reads all its sources before it writes any destination (LDG, LDS, LDL, LDC and ALD with several words: the destination may be the address or vertex
    // register). `sequential_writes` is the translation before M4e, which wrote word w before it read the sources for word w + 1: a diagnostic that `shader --check-mem
    // --legacy-writes` uses to show what the overlap cases see (wild addresses). Never on in a run.
    bool sequential_writes = false;
    // run --probe (a diagnostic, never in an accuracy run): after the instruction at code offset `probe_offset` (-1: none) the four registers from `probe_register` are kept and a pixel
    // stage's colour output 0 is those values, so that a value in the middle of a shader can be looked at.
    s32 probe_offset = -1;
    u32 probe_register = 0;
    // A vertex stage's generic inputs are vec4 float unless the draw's attribute for that location has an integer format (UINT or SINT): the hardware then delivers the raw
    // integer as the word the shader reads, and Vulkan needs the input declared uvec4 (ivec4 for SINT) to match the format. Bit n of `unsigned_inputs` / `signed_inputs` is
    // location n declared so in a fixed-format diagnostic module. Installed modules use draw_formats.
    u32 unsigned_inputs = 0;
    u32 signed_inputs = 0;
    // Declare these generic output locations even if the producer has no stores to them, so downstream stages can read their defaults.
    u32 consumer_locations = 0;
    // The sampled arrays are declared with a float sampled type, and Vulkan wants the type to match the format's numeric type: on the console the texture's format decides, so
    // one stage can read float and integer textures. Bit i of `unsigned_textures` / `signed_textures` says the texture the draw binds at handle slot i (bank 2 byte 0x20 + 8 i)
    // has a UINT / SINT format: the samples and fetches through that slot's handle read it through an image of that sampled type, declared on the same binding (aliasing a
    // binding with another sampled type is allowed), and the results are the integers' bits, as the hardware delivers them. These fixed-format options are for diagnostics. Installed modules select the type from the draw's bank.
    u32 unsigned_textures = 0;
    u32 signed_textures = 0;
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

// The control-flow shape of a stage: every token of its block graph that either control-flow emitter reads (blocks, terminators, guards and condition-code fields, SSY, PBK and
// PCNT pushes, BRX tables), not the instructions inside the blocks. Two stages with equal shapes get the same control structure from the structurizer or the dispatcher; the
// bodies go through the same instruction translation in both. Empty when the graph cannot be built.
std::vector<u32> shader_flow_shape(const ShaderStage& stage);

// The warp operations of a stage (SHFL, VOTE, FSWZADD) and how many of them can run with only some of a warp's lanes active (see shader_warp_use in the translator).
struct WarpUse {
    u32 ops = 0, divergent = 0;
    bool resolved = true;
};
WarpUse shader_warp_use(const ShaderStage& stage);

// The dispatcher's lockstep runs the lanes at the lowest block number first (blocks are numbered in address order), which is what Maxwell's reconvergence stack does when every
// reconvergence point (the target of an SSY, PBK or PCNT) lies after the blocks that lead to it. This follows every path a lane can take with its stack of tokens (a BRX goes to
// every entry of its table, a pop to the nearest token of its kind) and counts the tokens that a lane carries through a block numbered above the token's target ("a merge at a
// lower address than one of its arms"): there the lanes at the merge would run before the lanes still in the arm. `warp_after`: such a token has a warp operation (SHFL, VOTE,
// FSWZADD) in one of its arms or at or after its target. `bounded` is false when the exploration hit its limit of states.
struct WarpOrder {
    u32 tokens = 0, below_arm = 0, warp_after = 0, states = 0;
    bool bounded = true;
};
WarpOrder shader_warp_order(const ShaderStage& stage);

// The mnemonic and form of an instruction as the queue names it ("FADD.reg").
std::string shader_op_name(const MxInst& inst);

}  // namespace ttyd
