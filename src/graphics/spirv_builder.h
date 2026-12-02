#pragma once
// A small SPIR-V module builder of our own (DESIGN.txt section 4, step 4 M3a): ids, deduplicated types and constants, decorations, global variables,
// functions with their blocks. It writes SPIR-V 1.6 (Vulkan 1.3). Nothing here knows Maxwell; shader_translate*.cpp drives it.
//
// Determinism: ids are handed out in the order things are first asked for and every table is an ordered map, so the same sequence of calls gives the
// same words.
//
// Functions are built one at a time: begin_function, then label / op calls for the blocks, then end_function. OpVariable of Function storage goes
// through local_variable(), which places it at the top of the function's first block as SPIR-V requires, whenever it is asked for.

#include <initializer_list>
#include <map>
#include <string>
#include <tuple>
#include <vector>

#include <spirv.hpp11>

#include "common/bytes.h"

namespace ttyd {

class SpvModule {
public:
    SpvModule();

    u32 new_id() { return next_id_++; }
    // The generator word of the header (0: none). The check tools set it to make two otherwise identical modules differ, so that a driver's shader cache does not know the second.
    void set_generator(u32 value) { generator_ = value; }

    // ---- module-level declarations ---------------------------------------------------------------------------------------------------
    void capability(spv::Capability c);
    void extension(const std::string& name);
    u32 ext_inst_import(const std::string& name);  // "GLSL.std.450": the id is made once
    void memory_model(spv::AddressingModel a, spv::MemoryModel m);
    void entry_point(spv::ExecutionModel model, u32 function, const std::string& name, const std::vector<u32>& interface_ids);
    void execution_mode(u32 function, spv::ExecutionMode mode, std::initializer_list<u32> operands = {});
    void decorate(u32 target, spv::Decoration d, std::initializer_list<u32> operands = {});
    void member_decorate(u32 structure, u32 member, spv::Decoration d, std::initializer_list<u32> operands = {});

    // ---- types and constants (deduplicated) -------------------------------------------------------------------------------------------
    u32 type_void();
    u32 type_bool();
    u32 type_int(u32 width, bool is_signed);
    u32 type_float(u32 width);
    u32 type_vector(u32 element, u32 count);
    u32 type_array(u32 element, u32 length_constant_id);
    u32 type_runtime_array(u32 element);
    u32 type_struct(const std::vector<u32>& members);  // not deduplicated by name: two structs with the same members are one type, decorate it once
    u32 type_pointer(spv::StorageClass storage, u32 pointee);
    u32 type_function(u32 result, const std::vector<u32>& params);
    u32 type_image(u32 sampled_type, spv::Dim dim, u32 depth, u32 arrayed, u32 multisampled, u32 sampled, spv::ImageFormat format);
    u32 type_sampled_image(u32 image);
    u32 type_sampler();
    u32 u32_type() { return type_int(32, false); }
    u32 s32_type() { return type_int(32, true); }
    u32 f32_type() { return type_float(32); }

    u32 constant_bool(bool v);
    u32 constant_u32(u32 v);
    u32 constant_s32(s32 v) { return constant_u32_typed(s32_type(), static_cast<u32>(v)); }
    u32 constant_f32_bits(u32 bits);
    u32 constant_composite(u32 type, const std::vector<u32>& members);
    u32 spec_constant_u32(u32 value, u32 spec_id);                          // OpSpecConstant (not deduplicated)
    u32 spec_constant_composite(u32 type, const std::vector<u32>& members);  // OpSpecConstantComposite
    u32 constant_null(u32 type);

    u32 global_variable(u32 pointer_type, spv::StorageClass storage, u32 initializer = 0);

    // ---- functions --------------------------------------------------------------------------------------------------------------------
    // Starts a function; its first block is opened (the label id is returned through `entry_label`). Parameter ids go in `params`.
    u32 begin_function(u32 result_type, u32 function_type, std::vector<u32>* params = nullptr, u32* entry_label = nullptr);
    void end_function();
    u32 local_variable(u32 pointer_type, u32 initializer = 0);  // an OpVariable Function in the current function
    void label(u32 id);                                         // starts a block
    // One instruction in the current block. `op` with a result: the result id is made and returned.
    u32 op(spv::Op opcode, u32 result_type, std::initializer_list<u32> operands);
    u32 op(spv::Op opcode, u32 result_type, const std::vector<u32>& operands);
    void op_void(spv::Op opcode, std::initializer_list<u32> operands);
    void op_void(spv::Op opcode, const std::vector<u32>& operands);
    u32 ext(u32 import_id, u32 instruction, u32 result_type, std::initializer_list<u32> operands);  // OpExtInst
    // Structured control flow helpers.
    void selection_merge(u32 merge_label) { op_void(spv::Op::OpSelectionMerge, {merge_label, 0}); }
    void loop_merge(u32 merge_label, u32 continue_label) { op_void(spv::Op::OpLoopMerge, {merge_label, continue_label, 0}); }
    void branch(u32 target) { op_void(spv::Op::OpBranch, {target}); }
    void branch_conditional(u32 condition, u32 true_label, u32 false_label) { op_void(spv::Op::OpBranchConditional, {condition, true_label, false_label}); }
    void ret() { op_void(spv::Op::OpReturn, {}); }
    void unreachable() { op_void(spv::Op::OpUnreachable, {}); }
    bool in_block() const { return block_open_; }
    // The label of the block being built (what an OpPhi names as the incoming block when the code before it ended in a branch to the merge).
    u32 current_label() const { return current_label_; }

    // The finished module: header, then capabilities, extensions, imports, memory model, entry points, execution modes, annotations, types and
    // globals, function bodies.
    std::vector<u32> finish();

private:
    u32 constant_u32_typed(u32 type, u32 bits);
    void emit_to(std::vector<u32>& out, spv::Op opcode, const std::vector<u32>& words);
    u32 type_key(u32 kind, std::initializer_list<u32> key);

    u32 next_id_ = 1;
    u32 generator_ = 0;
    std::vector<u32> capabilities_, extensions_, imports_, memory_model_, entry_points_, execution_modes_, annotations_, globals_, functions_;
    std::map<std::string, u32> import_ids_;
    std::map<std::vector<u32>, u32> types_;       // key: kind then operands
    std::map<std::pair<u32, u32>, u32> constants_;  // (type, bits)
    std::map<std::vector<u32>, u32> composites_;    // type then members
    u32 sampler_type_ = 0;
    // The function being built.
    std::vector<u32> fn_head_, fn_vars_, fn_body_;
    bool in_function_ = false, block_open_ = false;
    u32 current_label_ = 0;
};

}  // namespace ttyd
