#pragma once
// The inside of the translator (shader_translate.cpp: the module, the control flow, the I/O; shader_translate_alu.cpp: the arithmetic). Not used outside
// src/graphics.

#include <map>
#include <memory>
#include <set>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "graphics/shader_translate.h"
#include "graphics/spirv_builder.h"

namespace ttyd {

// The 32-bit value ids an instruction's operands are made of. A "u32" here is a SPIR-V id of type uint; floats are bitcasts of it.
struct Tx {
    const ShaderStage& stage;
    const TranslateOptions& options;
    TranslateResult& result;
    SpvModule m;

    // types and common constants
    u32 t_void = 0, t_bool = 0, t_u32 = 0, t_s32 = 0, t_f32 = 0, t_f64 = 0, t_v2u32 = 0, t_v2f32 = 0, t_v4f32 = 0, t_v4u32 = 0, t_u64 = 0;
    u32 p_func_u32 = 0, p_func_bool = 0;
    u32 glsl = 0;  // GLSL.std.450
    u32 c0 = 0, c1 = 0, c2 = 0, c31 = 0, c0xFFFF = 0, c0xFFFF0000 = 0, c0x80000000 = 0, c0x7FFFFFFF = 0, cffff_ffff = 0;
    u32 f_zero = 0, f_one = 0, f_half = 0, c_true = 0, c_false = 0;

    // the register file
    u32 reg_var[255] = {};
    u32 probe_var[4] = {};  // run --probe: the registers kept at the probed instruction (shader_translate_flow.cpp)
    u32 pred_var[7] = {};
    u32 cc_var[4] = {};  // Z, S, C, O

    // the current instruction
    const MxInst* inst = nullptr;
    u32 guard_value = 0;  // the instruction's guard as a bool id (0: not computed yet or always true)
    bool guard_done = false;

    // bookkeeping for the report
    std::map<std::string, Unsupported> unsupported;  // by what

    Tx(const ShaderStage& s, const TranslateOptions& o, TranslateResult& r) : stage(s), options(o), result(r) {}

    void init_types();
    void note_unsupported(const std::string& what);  // for the instruction being translated

    // ---- id helpers (shader_translate.cpp) --------------------------------------------------------------------------------------------
    u32 cu(u32 v) {
        const u32 id = m.constant_u32(v);
        const_value.emplace(id, v);
        return id;
    }
    u32 cf(float v);
    u32 cb(bool v) { return v ? c_true : c_false; }
    u32 bits_to_f(u32 u);  // OpBitcast; one of a constant remembers its bits (float_const) and a normal or zero one is known flushed
    u32 f_to_bits(u32 f) { return m.op(spv::Op::OpBitcast, t_u32, {f}); }
    u32 iadd(u32 a, u32 b) { return m.op(spv::Op::OpIAdd, t_u32, {a, b}); }
    u32 isub(u32 a, u32 b) { return m.op(spv::Op::OpISub, t_u32, {a, b}); }
    u32 imul(u32 a, u32 b) { return m.op(spv::Op::OpIMul, t_u32, {a, b}); }
    u32 and_(u32 a, u32 b) { return m.op(spv::Op::OpBitwiseAnd, t_u32, {a, b}); }
    u32 or_(u32 a, u32 b) { return m.op(spv::Op::OpBitwiseOr, t_u32, {a, b}); }
    u32 xor_(u32 a, u32 b) { return m.op(spv::Op::OpBitwiseXor, t_u32, {a, b}); }
    u32 not_(u32 a) { return m.op(spv::Op::OpNot, t_u32, {a}); }
    u32 neg(u32 a) { return isub(c0, a); }
    u32 shl(u32 a, u32 n) { return m.op(spv::Op::OpShiftLeftLogical, t_u32, {a, n}); }  // n in 0..31
    u32 shr(u32 a, u32 n) { return m.op(spv::Op::OpShiftRightLogical, t_u32, {a, n}); }
    u32 sar(u32 a, u32 n) { return as_u(m.op(spv::Op::OpShiftRightArithmetic, t_s32, {as_s(a), n})); }
    u32 as_s(u32 a) { return m.op(spv::Op::OpBitcast, t_s32, {a}); }
    u32 as_u(u32 a) { return m.op(spv::Op::OpBitcast, t_u32, {a}); }
    u32 sel(u32 cond, u32 a, u32 b) { return m.op(spv::Op::OpSelect, t_u32, {cond, a, b}); }
    u32 selb(u32 cond, u32 a, u32 b) { return m.op(spv::Op::OpSelect, t_bool, {cond, a, b}); }
    u32 selb_f(u32 cond, u32 a, u32 b) { return m.op(spv::Op::OpSelect, t_f32, {cond, a, b}); }
    u32 ieq(u32 a, u32 b) { return m.op(spv::Op::OpIEqual, t_bool, {a, b}); }
    u32 ine(u32 a, u32 b) { return m.op(spv::Op::OpINotEqual, t_bool, {a, b}); }
    u32 ult(u32 a, u32 b) { return m.op(spv::Op::OpULessThan, t_bool, {a, b}); }
    u32 slt(u32 a, u32 b) { return m.op(spv::Op::OpSLessThan, t_bool, {a, b}); }
    u32 bnot(u32 a) { return m.op(spv::Op::OpLogicalNot, t_bool, {a}); }
    u32 band(u32 a, u32 b) { return m.op(spv::Op::OpLogicalAnd, t_bool, {a, b}); }
    u32 bor(u32 a, u32 b) { return m.op(spv::Op::OpLogicalOr, t_bool, {a, b}); }
    u32 bxor(u32 a, u32 b) { return m.op(spv::Op::OpLogicalNotEqual, t_bool, {a, b}); }
    u32 ext(u32 instruction, u32 type, std::initializer_list<u32> ops) { return m.ext(glsl, instruction, type, ops); }
    // NoContraction on the float add, sub and multiply so the driver cannot fuse them into an FMA.
    u32 fadd(u32 a, u32 b);
    u32 fsub(u32 a, u32 b);
    u32 fmul(u32 a, u32 b);
    u32 ffma(u32 a, u32 b, u32 c) { return ext(50, t_f32, {a, b, c}); }  // Fma
    u32 fneg(u32 a) { return m.op(spv::Op::OpFNegate, t_f32, {a}); }
    u32 fabs_(u32 a) { return ext(4, t_f32, {a}); }  // FAbs
    u32 bit_extract(u32 value, u32 offset, u32 count) { return m.op(spv::Op::OpBitFieldUExtract, t_u32, {value, offset, count}); }
    u32 bit_extract_s(u32 value, u32 offset, u32 count) { return as_u(m.op(spv::Op::OpBitFieldSExtract, t_s32, {as_s(value), offset, count})); }

    // ---- registers, predicates, flags ---------------------------------------------------------------------------------------------------
    u32 reg_ptr(u32 r);   // the variable of R0..R254 (made on first use)
    u32 pred_ptr(u32 p);  // P0..P6
    u32 cc_ptr(u32 which);
    u32 ld_reg(u32 r);                  // RZ reads 0
    u32 ld_reg_f(u32 r) { return bits_to_f(ld_reg(r)); }
    u32 ld_pred(u32 p, bool negated);   // PT reads true
    // Writes go through the instruction's guard: a false guard keeps the old value.
    void st_reg(u32 r, u32 value);
    void st_reg_f(u32 r, u32 value) { st_reg(r, f_to_bits(value)); }
    void st_pred(u32 p, u32 value);     // PT: discarded
    void st_cc(u32 z, u32 s, u32 c, u32 o);
    u32 guard();                         // the guard as a bool (true constant when the instruction has none)
    u32 ld_cc(u32 which) { return m.op(spv::Op::OpLoad, t_bool, {cc_ptr(which)}); }

    // ---- constant banks ---------------------------------------------------------------------------------------------------------------
    u32 cbuf_word(u32 bank, u32 byte_offset);       // c[bank][offset], offset known
    u32 cbuf_word_dynamic(u32 bank, u32 byte_offset_id);  // c[bank][R + imm]: the offset is a runtime byte offset
    u32 bank_load(u32 bank, u32 byte_offset_id);         // the load itself (banks other than 1)
    struct DirectUniformLoad {
        u32 value, word;  // SPIR-V load result and (bank << 14) | word index
    };
    struct IndexedUniformLoad {
        u32 value, bank, byte_address;  // SPIR-V load result, NVN bank, and SPIR-V byte address
    };
    std::vector<DirectUniformLoad> direct_uniform_loads;
    std::vector<IndexedUniformLoad> indexed_uniform_loads;
    std::vector<u32> ftz_operations;  // ordered result IDs of the compare and signed-zero multiply emitted by ftz()
    std::map<u32, u32> bank_var;                    // bank -> the uniform variable
    u32 bank_block = 0;                             // the block type of a bank (made once)
    u32 bank_variable(u32 bank);
    u32 c1_array = 0;                                // the baked c1 as a constant array (indirect reads)
    u32 c1_word(u32 index_id);

    // ---- operands of the instruction (by form) ----------------------------------------------------------------------------------------
    u32 src_a() { return ld_reg(inst->ra()); }
    u32 src_b_u32();    // B of the form as 32 bits: register, constant word, sign-extended 20-bit immediate, or the 32-bit immediate
    u32 src_b_f32();    // the same as a float: the 20-bit immediate is a float with its low 12 bits zero
    u32 src_c_u32();    // the third operand of three-source forms (register at 39, or the constant word of the "rc" form)
    u32 src_b_alt_u32(); // for forms where B is the register at 39 (rc) or a constant (cr)

    // ---- float helpers (shader_translate_alu.cpp) ---------------------------------------------------------------------------------------
    u32 ftz(u32 f);     // flush denormals to zero, keep the sign
    u32 fsat(u32 f);    // clamp to [0, 1], NaN to 0
    u32 fmod_ab(u32 f, bool neg_, bool abs_);  // |x| then -x
    u32 round_fadd(u32 a, u32 b, u32 mode);    // mode 0 RN, 1 RM (toward -inf), 2 RP, 3 RZ
    u32 round_fmul(u32 a, u32 b, u32 mode, u32 finite_inputs = 0);  // finite_inputs: a bool id saying the operands the caller started from are finite (0: a and b)
    u32 round_ffma(u32 a, u32 b, u32 c, u32 mode);

    // ---- the translation of one instruction (alu: shader_translate_alu.cpp; io and control flow: shader_translate.cpp) -------------------
    // Returns false when the instruction is not an M3a one (and records why).
    bool translate_alu(const MxInst& i);
    bool translate_io(const MxInst& i);

    // ---- tessellation evaluation stages (shader_translate_tess.cpp) --------------------------------------------------------------------
    // A tessellation evaluation invocation is one point of the domain. Its input vertex v of the patch is `gl_in[v]`; the SASS reaches it through a handle: ISBERD turns the
    // vertex number (the invocation info's patch slot times its vertex count, plus v; the slot is 0 here, one patch per invocation) into the address of the vertex in the stage's
    // input storage, and the ALD that reads it names that register. Here a handle is the vertex number itself, 0x80000000 where the code marks a vertex past the patch's size, and
    // an ALD with a handle reads 0 for a number at or past gl_PatchVerticesIn. ISBERD is accepted only where its result is read as an ALD's vertex register: any other read of a
    // register that holds a handle declines the stage.
    u32 tess_input_component(u32 byte_address, u32 vertex_register, bool patch, bool output);
    u32 tess_in_var(u32 location);                  // the per-vertex input of a generic location: vec4[32] (gl_MaxPatchVertices)
    u32 patch_vertices_value();                     // gl_PatchVerticesIn
    bool op_isberd(const MxInst& i);
    u32 infer_tess_domain();                        // 1 triangles, 2 quads, 3 isolines, 0 when the code does not say (see the definition)
    std::map<u32, u32> tess_in;                     // location -> variable
    u32 tess_coord_in = 0, patch_vertices_in = 0;
    bool handle_regs[255] = {}, next_write_is_handle = false, reading_handle = false;

    // ---- stage I/O (shader_translate.cpp) --------------------------------------------------------------------------------------------------
    u32 input_component(u32 byte_address);     // ALD [a]: the value of one 32-bit attribute word
    u32 native_input_component(u32 byte_address);
    void output_component(u32 byte_address, u32 value_f_bits);
    u32 interpolated(u32 byte_address, u32 mode, u32 sample_mode, u32 rb_bits);
    u32 imap_value(u32 location, u32 component) const;  // the pixel program header's map of generic inputs: 0 none, 1 constant, 2 perspective, 3 screen-linear
    u32 frag_coord_component(u32 component);            // FragCoord x, y (window origin as the render parameters say), z or w (1/w)
    u32 frag_coord_raw(u32 component);                  // Vulkan's FragCoord x, y, z or w as the hardware gives it: no resolution division, no y flip
    u32 vertex_output_default = 0;                      // initializer for position and generic output vectors
    u32 clip_count = 0;                                 // the clip distances a vertex stage writes: the highest index + 1 (prepare_outputs)
    void prepare_outputs();                             // sizes and zeroes the clip distance output before the code runs
    // the I/O variables, made on first use
    struct Io {
        u32 var = 0;
        u32 type = 0;     // the pointee type
        u32 components = 4;
    };
    std::map<u32, u32> integer_inputs;  // paired float/uint input variables, assigned locations after collecting the interface
    int active_texture_kind = 0;
    std::map<u32, Io> generic_in, generic_out;  // location -> variable
    std::map<u32, u32> pixel_in_decoration;      // location -> interpolation (see ShaderAttribute)
    u32 position_out = 0, point_size_out = 0, clip_out = 0, layer_out = 0, viewport_out = 0, frag_coord_in = 0, front_facing_in = 0, point_coord_in = 0, vertex_index_in = 0, instance_index_in = 0;
    u32 base_vertex_in = 0, base_instance_in = 0, depth_out = 0, sample_mask_out = 0;
    std::vector<u32> interface_ids;
    u32 render_params = 0;  // the push constant block
    u32 render_param(u32 index);  // RenderParameters word `index` as a uint (0 alpha function, 1 alpha reference, 2 height, 3 y flip, 6 the run's resolution scale, 7 the pass scale, 10 the sub-dispatch offset)
    std::map<u32, u32> color_out;  // render target -> variable
    u32 io_var(std::map<u32, Io>& table, u32 location, bool input, bool flat, bool noperspective, bool centroid);
    bool pixel_stage() const { return stage.kind == ShaderKind::Pixel; }
    // an ALD/AST address classification
    struct Attr {
        enum Kind { Generic, Position, PointSize, ClipDistance, Layer, ViewportIndex, VertexId, InstanceId, FragCoord, FrontFacing, PointCoord, PrimitiveId, TessCoord, Unknown } kind = Unknown;
        u32 location = 0, component = 0;
    };
    static Attr classify_attribute(u32 byte_address);

    // the pixel epilogue at EXIT (in the check tool's test mode: the register file goes back to the test buffer instead)
    void emit_pixel_epilogue();
    // A conditional EXIT in a stage with barriers: Maxwell counts an invocation that has exited as arrived at the barriers its workgroup executes afterwards; a Vulkan barrier
    // waits for every invocation. The leaving invocation therefore executes the barriers the others still have ahead before it returns. exit_barriers takes the count
    // Cfg::barriers_to_end found (~0: the way branches, nothing is added and the site is counted as unbalanced) and returns how many to emit.
    u32 exit_barriers(u32 count_to_end);
    void emit_barriers(u32 count);
    // M4m, the structured form: an invocation that leaves through such an EXIT does not return there. It is marked dead (alive_var, a function-local bool that starts true)
    // and goes on along the straight way to the end with the others; every instruction after the first such EXIT runs only `if (alive)`, except BAR, which every
    // invocation executes in uniform control flow. Before M4m the leaving invocation executed copies of the barriers in its own branch: barriers in divergent control flow,
    // which SPIR-V leaves undefined (a GPU hang in the curtain scene's mip-chain stage 01f7b49eaaee, 1 run in 6). The dispatcher form still adds the copies.
    u32 alive_var = 0;
    void leave_alive(u32 condition);  // alive = alive && !condition
    u32 alive_value();                 // the current alive flag (true when no such EXIT was translated)
    u32 test_buffer = 0, test_base = 0;
    u32 alu_test_prologue();   // declares the test buffer, loads the registers, predicates and flags of this invocation
    void alu_test_epilogue();  // stores them back
    void finish_pixel_inputs();  // the interpolation decorations, once every use has been seen

    // A conditional region for an instruction with a guard: begin_guarded() opens `if (guard) {` (nothing when the instruction has no guard), end_guarded() closes it.
    u32 guarded_merge = 0;
    void begin_guarded();
    void end_guarded();
    // CC condition (the 5-bit test of BRA, EXIT and friends): true when the flags satisfy it.
    u32 cc_test(u32 code);
    // True when the bits of the instruction word outside the opcode, the guard, the register fields and `modeled` are all zero; otherwise records the instruction as
    // unsupported ("modifiers") and returns false.
    bool bits_ok(const MxInst& i, u64 modeled);

    // ---- memory, textures, surfaces, warp operations, compute and video instructions (shader_translate_mem.cpp) ------------------------------------------
    bool translate_mem(const MxInst& i);
    bool flow_external(const MxInst& i);       // flow_test: an instruction that reads or writes anything outside the registers becomes a hash of its operands
    void flow_block_start(u32 block);          // flow_test: the block counter and the path hash (a stage that does not end within its budget ends there, in both emitters alike)
    void alu_test_timeout_exit();              // flow_test: the short epilogue of a stage that ran out of budget (the sink, the timeout flag and the path hash)
    void guard_block_start(u32 block);         // options.hang_guard: spends one unit of the invocation's block budget; at zero, flags the stage in the host's buffer and returns
    u32 guard_var = 0;                         // the invocation's remaining budget (0: the guard is off)
    u32 guard_word_pointer(u32 byte_offset_id);  // a word of the guard's host-visible buffer (its address is in the push constants)
    // The global memory guard: a bool, true when the 64-bit address range [address, address + bytes) is in one of the stage's storage ranges or in a live pool; false after it has
    // reported the access (kind 1 load, 2 store) in the buffer. `instruction_offset` is the instruction's offset in the blob.
    u32 guard_global_ok(u32 address64, u32 bytes, u32 kind, u32 instruction_offset);
    // Bounds hardening (M4d). A texture handle that does not come from a constant offset of bank 2 (a register, a bank-2 word read with a register offset, memory) names an
    // index the runtime never checked: `clamp_index` sends an index at or past `last` (the reserved element of the array, never written, a null descriptor) to `last`, which Maxwell
    // reads as an invalid header (zeros) and Vulkan as a null descriptor, and in guard mode also flags 3 in the guard buffer. `bounds_note` is that flag alone: if `condition`, words 16
    // to 20 of the buffer (byte 64 on) get the stage's tag, the instruction's offset in the blob, the kind, the offending value and the limit, and word 0 becomes 3.
    // Kinds: 1 texture index, 4 local load, 5 local store, 6 shared load, 7 shared store, 8 shared atomic.
    std::set<u32> c2_static_ids;                                // the words read from bank 2 at a constant offset: handles the runtime wrote and checked
    u32 clamp_index(u32 index, u32 last, u32 kind);
    void bounds_note(u32 condition, u32 kind, u32 value, u32 limit);
    void guard_store_word(u32 byte_offset, u32 value);
    u32 t_v2s32 = 0, t_v3s32 = 0, t_v3f32 = 0;
    u32 p_phys_u32 = 0, p_func_arr = 0;
    u32 sampled_var[6] = {}, sampler_var = 0, storage_var[5] = {}, type_table_var = 0;
    std::map<u32, u32> c2_static_offsets;                    // the same words by id: the bank-2 byte offset each was read at
    u32 sampled_int_var[2][6] = {};                          // the sampled arrays again with an unsigned [0] and a signed [1] sampled type (TranslateOptions::unsigned_textures)
    int texture_kind(u32 handle);                            // 0 float, 1 unsigned, 2 signed: what the options say of the slot the handle was read from (a handle from anywhere else: float)
    u32 image_type(u32 dim, int kind = 0);                   // the sampled image type of descriptor array `dim` (1D, 2D, 2D array, 3D, cube, cube array), float or of an integer kind
    u32 sampled_image_of(u32 dim, u32 handle);               // OpSampledImage from set 0: image `handle & 0xFFFFF` of array `dim`, sampler `handle >> 20`
    u32 image_of(u32 dim, u32 handle);                       // the image alone (fetch, size queries)
    // Internal resolution scaling (shader_translate.h, RESOLUTION SCALING; shader_translate_tex.cpp). type_table_word: the word of set 0 binding 12 at `index` (a texture id, or kSampledArrayCount + an
    // image id): bits 0 to 7 the view type, bit 8 says the id's image is scaled. scale_from_word: the scale s of an id whose word is `word`: the run's N when bit 8 is set and N is above 1, else 1 (no
    // memory read). texture_scale: s for a texture (image false) or an image handle, read from the table only when N is above 1 (at 1x the code before the branch is all that runs), and the
    // sub-texel offset of the invocation within the scaled texel block (zero unless the stage is a pixel stage drawing into a pass of that scale or a compute stage of a sub-dispatch, and
    // always zero when `want_sub` is false). All three are u32 ids.
    struct TexScale {
        u32 scale = 0, sub_x = 0, sub_y = 0;
    };
    u32 type_table_word(u32 index);
    u32 scale_from_word(u32 word);
    TexScale texture_scale(u32 handle, bool image, bool want_sub);
    u32 storage_image_of(u32 dim, u32 handle);               // set 0 storage image arrays 7..11 (the id is the handle's low 20 bits; untrusted ids are clamped)
    u32 global_pointer(u32 address64);                       // OpConvertUToPtr to PhysicalStorageBuffer u32
    u32 local_ptr(u32 byte_address);                         // the word of the per-invocation local memory
    u32 shared_ptr(u32 byte_address);                        // the word of the workgroup's shared memory
    u32 local_var = 0, local_words = 0, shared_var = 0, shared_words = 0;
    u32 builtin_uvec3(spv::BuiltIn which, u32& cache);       // LocalInvocationId, WorkgroupId, GlobalInvocationId
    u32 builtin_u32(spv::BuiltIn which, u32& cache);         // SubgroupLocalInvocationId
    u32 lane_id();
    u32 local_id_var = 0, workgroup_id_var = 0, global_id_var = 0, lane_var = 0, lt_mask_var = 0, workgroup_size_id = 0;
    void subgroup_capabilities(bool vote, bool shuffle);
    // flow_test state
    u32 test_sink_var = 0, test_budget_var = 0, test_timeout_var = 0, test_path_var = 0;
    u32 mix(u32 a, u32 b);                                   // a small integer hash of two words
    // .FTZ tracking (shader_translate_alu.cpp): a flush is skipped where the value is known to be flushed already: the result of a flushing instruction earlier in the same
    // block (reg_flushed, cleared at every block start and after every guarded region), and a constant (const_value, float_const: folded at translation time).
    bool tracking() const { return !options.no_flush_tracking; }
    bool reg_flushed[255] = {};
    bool previous_flushed = false;                            // reg_flushed of the register the last st_reg wrote, before that write
    std::unordered_set<u32> flushed_f;                        // float ids that cannot be denormal
    std::unordered_map<u32, u32> const_value;                 // u32 constant id -> its value
    std::unordered_map<u32, u32> float_const;                 // float id made from a constant -> the constant's bits
    // The registers of the current block whose value is a known constant (a MOV of an immediate): a texture offset must be a constant in Vulkan (ConstOffset), and the game
    // builds its offsets as immediates. Cleared with reg_flushed.
    bool reg_known[255] = {};
    u32 reg_known_value[255] = {};
    void set_known(u32 r, u32 value) {
        if (r < kMxRZ && !(inst && inst->predicated())) {
            reg_known[r] = true;
            reg_known_value[r] = value;
        }
    }
    bool known_value(u32 r, u32& value) const {
        if (r == kMxRZ) {
            value = 0;
            return true;
        }
        if (r < kMxRZ && reg_known[r]) value = reg_known_value[r];
        return r < kMxRZ && reg_known[r];
    }
    void forget_registers() {
        std::fill(std::begin(reg_flushed), std::end(reg_flushed), false);
        std::fill(std::begin(reg_known), std::end(reg_known), false);
    }
    void set_flushed(u32 r);                                  // the register just written holds a flushed value (a guarded write: only if it did before)
};

// One instruction of a block (control flow aside): the arithmetic, then the I/O; an instruction no handler takes is recorded as unsupported.
void translate_instruction(Tx& tx, const MxInst& inst);

}  // namespace ttyd
