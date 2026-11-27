#pragma once
// The inside of the translator (shader_translate.cpp: the module, the control flow, the I/O; shader_translate_alu.cpp: the arithmetic). Not used outside
// src/graphics.

#include <map>
#include <memory>
#include <string>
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
    u32 cu(u32 v) { return m.constant_u32(v); }
    u32 cf(float v);
    u32 cb(bool v) { return v ? c_true : c_false; }
    u32 bits_to_f(u32 u) { return m.op(spv::Op::OpBitcast, t_f32, {u}); }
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

    // ---- stage I/O (shader_translate.cpp) --------------------------------------------------------------------------------------------------
    u32 input_component(u32 byte_address);     // ALD [a]: the value of one 32-bit attribute word
    void output_component(u32 byte_address, u32 value_f_bits);
    u32 interpolated(u32 byte_address, u32 mode, u32 sample_mode, u32 rb_bits);
    // the I/O variables, made on first use
    struct Io {
        u32 var = 0;
        u32 type = 0;     // the pointee type
        u32 components = 4;
    };
    std::map<u32, Io> generic_in, generic_out;  // location -> variable
    std::map<u32, u32> pixel_in_decoration;      // location -> interpolation (see ShaderAttribute)
    u32 position_out = 0, point_size_out = 0, clip_out = 0, layer_out = 0, viewport_out = 0, frag_coord_in = 0, front_facing_in = 0, point_coord_in = 0, vertex_index_in = 0, instance_index_in = 0;
    u32 base_vertex_in = 0, base_instance_in = 0, depth_out = 0, sample_mask_out = 0;
    std::vector<u32> interface_ids;
    u32 render_params = 0;  // the push constant block
    u32 render_param(u32 index);  // RenderParameters word `index` as a uint (0 alpha function, 1 alpha reference, 2 height, 3 y flip)
    std::map<u32, u32> color_out;  // render target -> variable
    u32 io_var(std::map<u32, Io>& table, u32 location, bool input, bool flat, bool noperspective, bool centroid);
    bool pixel_stage() const { return stage.kind == ShaderKind::Pixel; }
    // an ALD/AST address classification
    struct Attr {
        enum Kind { Generic, Position, PointSize, ClipDistance, Layer, ViewportIndex, VertexId, InstanceId, FragCoord, FrontFacing, PointCoord, PrimitiveId, Unknown } kind = Unknown;
        u32 location = 0, component = 0;
    };
    static Attr classify_attribute(u32 byte_address);

    // the pixel epilogue at EXIT (in the check tool's test mode: the register file goes back to the test buffer instead)
    void emit_pixel_epilogue();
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
};

// One instruction of a block (control flow aside): the arithmetic, then the I/O; an instruction no handler takes is recorded as unsupported.
void translate_instruction(Tx& tx, const MxInst& inst);

}  // namespace ttyd
