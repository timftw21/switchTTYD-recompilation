// The SPIR-V module builder (spirv_builder.h).

#include "graphics/spirv_builder.h"

#include <algorithm>
#include <cstring>

namespace ttyd {

namespace {

void put_string(std::vector<u32>& out, const std::string& text) {
    std::vector<u8> bytes(text.begin(), text.end());
    bytes.push_back(0);
    while (bytes.size() % 4) bytes.push_back(0);
    for (size_t i = 0; i < bytes.size(); i += 4) out.push_back(bytes[i] | (u32{bytes[i + 1]} << 8) | (u32{bytes[i + 2]} << 16) | (u32{bytes[i + 3]} << 24));
}

constexpr u32 op_word(spv::Op op, size_t words) { return (static_cast<u32>(words) << 16) | static_cast<u32>(op); }

}  // namespace

SpvModule::SpvModule() = default;

void SpvModule::emit_to(std::vector<u32>& out, spv::Op opcode, const std::vector<u32>& words) {
    out.push_back(op_word(opcode, words.size() + 1));
    out.insert(out.end(), words.begin(), words.end());
}

void SpvModule::capability(spv::Capability c) {
    const u32 value = static_cast<u32>(c);
    for (size_t i = 0; i + 1 < capabilities_.size(); i += 2)
        if (capabilities_[i + 1] == value) return;
    emit_to(capabilities_, spv::Op::OpCapability, {value});
}

void SpvModule::extension(const std::string& name) {
    std::vector<u32> words;
    put_string(words, name);
    for (size_t at = 0; at < extensions_.size();) {  // already declared?
        const size_t n = extensions_[at] >> 16;
        if (n == words.size() + 1 && std::equal(words.begin(), words.end(), extensions_.begin() + static_cast<std::ptrdiff_t>(at) + 1)) return;
        at += n;
    }
    emit_to(extensions_, spv::Op::OpExtension, words);
}

u32 SpvModule::ext_inst_import(const std::string& name) {
    if (const auto it = import_ids_.find(name); it != import_ids_.end()) return it->second;
    const u32 id = new_id();
    std::vector<u32> words{id};
    put_string(words, name);
    emit_to(imports_, spv::Op::OpExtInstImport, words);
    import_ids_[name] = id;
    return id;
}

void SpvModule::memory_model(spv::AddressingModel a, spv::MemoryModel m) {
    memory_model_.clear();
    emit_to(memory_model_, spv::Op::OpMemoryModel, {static_cast<u32>(a), static_cast<u32>(m)});
}

void SpvModule::entry_point(spv::ExecutionModel model, u32 function, const std::string& name, const std::vector<u32>& interface_ids) {
    std::vector<u32> words{static_cast<u32>(model), function};
    put_string(words, name);
    words.insert(words.end(), interface_ids.begin(), interface_ids.end());
    emit_to(entry_points_, spv::Op::OpEntryPoint, words);
}

void SpvModule::execution_mode(u32 function, spv::ExecutionMode mode, std::initializer_list<u32> operands) {
    std::vector<u32> words{function, static_cast<u32>(mode)};
    words.insert(words.end(), operands.begin(), operands.end());
    emit_to(execution_modes_, spv::Op::OpExecutionMode, words);
}

void SpvModule::decorate(u32 target, spv::Decoration d, std::initializer_list<u32> operands) {
    std::vector<u32> words{target, static_cast<u32>(d)};
    words.insert(words.end(), operands.begin(), operands.end());
    emit_to(annotations_, spv::Op::OpDecorate, words);
}

void SpvModule::member_decorate(u32 structure, u32 member, spv::Decoration d, std::initializer_list<u32> operands) {
    std::vector<u32> words{structure, member, static_cast<u32>(d)};
    words.insert(words.end(), operands.begin(), operands.end());
    emit_to(annotations_, spv::Op::OpMemberDecorate, words);
}

// ---- types -------------------------------------------------------------------------------------------------------------------------------

u32 SpvModule::type_void() {
    const std::vector<u32> key{0};
    if (const auto it = types_.find(key); it != types_.end()) return it->second;
    const u32 id = new_id();
    emit_to(globals_, spv::Op::OpTypeVoid, {id});
    return types_[key] = id;
}

u32 SpvModule::type_bool() {
    const std::vector<u32> key{1};
    if (const auto it = types_.find(key); it != types_.end()) return it->second;
    const u32 id = new_id();
    emit_to(globals_, spv::Op::OpTypeBool, {id});
    return types_[key] = id;
}

u32 SpvModule::type_int(u32 width, bool is_signed) {
    const std::vector<u32> key{2, width, is_signed ? 1u : 0u};
    if (const auto it = types_.find(key); it != types_.end()) return it->second;
    const u32 id = new_id();
    emit_to(globals_, spv::Op::OpTypeInt, {id, width, is_signed ? 1u : 0u});
    return types_[key] = id;
}

u32 SpvModule::type_float(u32 width) {
    const std::vector<u32> key{3, width};
    if (const auto it = types_.find(key); it != types_.end()) return it->second;
    const u32 id = new_id();
    emit_to(globals_, spv::Op::OpTypeFloat, {id, width});
    return types_[key] = id;
}

u32 SpvModule::type_vector(u32 element, u32 count) {
    const std::vector<u32> key{4, element, count};
    if (const auto it = types_.find(key); it != types_.end()) return it->second;
    const u32 id = new_id();
    emit_to(globals_, spv::Op::OpTypeVector, {id, element, count});
    return types_[key] = id;
}

u32 SpvModule::type_array(u32 element, u32 length_constant_id) {
    const std::vector<u32> key{5, element, length_constant_id};
    if (const auto it = types_.find(key); it != types_.end()) return it->second;
    const u32 id = new_id();
    emit_to(globals_, spv::Op::OpTypeArray, {id, element, length_constant_id});
    return types_[key] = id;
}

u32 SpvModule::type_runtime_array(u32 element) {
    const std::vector<u32> key{6, element};
    if (const auto it = types_.find(key); it != types_.end()) return it->second;
    const u32 id = new_id();
    emit_to(globals_, spv::Op::OpTypeRuntimeArray, {id, element});
    return types_[key] = id;
}

u32 SpvModule::type_struct(const std::vector<u32>& members) {
    std::vector<u32> key{7};
    key.insert(key.end(), members.begin(), members.end());
    if (const auto it = types_.find(key); it != types_.end()) return it->second;
    const u32 id = new_id();
    std::vector<u32> words{id};
    words.insert(words.end(), members.begin(), members.end());
    emit_to(globals_, spv::Op::OpTypeStruct, words);
    return types_[key] = id;
}

u32 SpvModule::type_pointer(spv::StorageClass storage, u32 pointee) {
    const std::vector<u32> key{8, static_cast<u32>(storage), pointee};
    if (const auto it = types_.find(key); it != types_.end()) return it->second;
    const u32 id = new_id();
    emit_to(globals_, spv::Op::OpTypePointer, {id, static_cast<u32>(storage), pointee});
    return types_[key] = id;
}

u32 SpvModule::type_function(u32 result, const std::vector<u32>& params) {
    std::vector<u32> key{9, result};
    key.insert(key.end(), params.begin(), params.end());
    if (const auto it = types_.find(key); it != types_.end()) return it->second;
    const u32 id = new_id();
    std::vector<u32> words{id, result};
    words.insert(words.end(), params.begin(), params.end());
    emit_to(globals_, spv::Op::OpTypeFunction, words);
    return types_[key] = id;
}

u32 SpvModule::type_image(u32 sampled_type, spv::Dim dim, u32 depth, u32 arrayed, u32 multisampled, u32 sampled, spv::ImageFormat format) {
    const std::vector<u32> key{10, sampled_type, static_cast<u32>(dim), depth, arrayed, multisampled, sampled, static_cast<u32>(format)};
    if (const auto it = types_.find(key); it != types_.end()) return it->second;
    const u32 id = new_id();
    emit_to(globals_, spv::Op::OpTypeImage, {id, sampled_type, static_cast<u32>(dim), depth, arrayed, multisampled, sampled, static_cast<u32>(format)});
    return types_[key] = id;
}

u32 SpvModule::type_sampled_image(u32 image) {
    const std::vector<u32> key{11, image};
    if (const auto it = types_.find(key); it != types_.end()) return it->second;
    const u32 id = new_id();
    emit_to(globals_, spv::Op::OpTypeSampledImage, {id, image});
    return types_[key] = id;
}

u32 SpvModule::type_sampler() {
    const std::vector<u32> key{12};
    if (const auto it = types_.find(key); it != types_.end()) return it->second;
    const u32 id = new_id();
    emit_to(globals_, spv::Op::OpTypeSampler, {id});
    return types_[key] = id;
}

// ---- constants -----------------------------------------------------------------------------------------------------------------------------

u32 SpvModule::constant_bool(bool v) {
    const u32 type = type_bool();
    const auto key = std::make_pair(type, v ? 1u : 0u);
    if (const auto it = constants_.find(key); it != constants_.end()) return it->second;
    const u32 id = new_id();
    emit_to(globals_, v ? spv::Op::OpConstantTrue : spv::Op::OpConstantFalse, {type, id});
    return constants_[key] = id;
}

u32 SpvModule::constant_u32_typed(u32 type, u32 bits) {
    const auto key = std::make_pair(type, bits);
    if (const auto it = constants_.find(key); it != constants_.end()) return it->second;
    const u32 id = new_id();
    emit_to(globals_, spv::Op::OpConstant, {type, id, bits});
    return constants_[key] = id;
}

u32 SpvModule::constant_u32(u32 v) { return constant_u32_typed(u32_type(), v); }
u32 SpvModule::constant_f32_bits(u32 bits) { return constant_u32_typed(f32_type(), bits); }

u32 SpvModule::constant_composite(u32 type, const std::vector<u32>& members) {
    std::vector<u32> key{type};
    key.insert(key.end(), members.begin(), members.end());
    if (const auto it = composites_.find(key); it != composites_.end()) return it->second;
    const u32 id = new_id();
    std::vector<u32> words{type, id};
    words.insert(words.end(), members.begin(), members.end());
    emit_to(globals_, spv::Op::OpConstantComposite, words);
    return composites_[key] = id;
}

// A 32-bit unsigned specialization constant (default `value`, specialization id `spec_id`): not deduplicated, never folded with a plain constant.
u32 SpvModule::spec_constant_u32(u32 value, u32 spec_id) {
    const u32 id = new_id();
    emit_to(globals_, spv::Op::OpSpecConstant, {u32_type(), id, value});
    decorate(id, spv::Decoration::SpecId, {spec_id});
    return id;
}

u32 SpvModule::spec_constant_composite(u32 type, const std::vector<u32>& members) {
    const u32 id = new_id();
    std::vector<u32> words{type, id};
    words.insert(words.end(), members.begin(), members.end());
    emit_to(globals_, spv::Op::OpSpecConstantComposite, words);
    return id;
}

u32 SpvModule::constant_null(u32 type) {
    std::vector<u32> key{0xFFFFFFFFu, type};
    if (const auto it = composites_.find(key); it != composites_.end()) return it->second;
    const u32 id = new_id();
    emit_to(globals_, spv::Op::OpConstantNull, {type, id});
    return composites_[key] = id;
}

u32 SpvModule::global_variable(u32 pointer_type, spv::StorageClass storage, u32 initializer) {
    const u32 id = new_id();
    std::vector<u32> words{pointer_type, id, static_cast<u32>(storage)};
    if (initializer) words.push_back(initializer);
    emit_to(globals_, spv::Op::OpVariable, words);
    return id;
}

// ---- functions -------------------------------------------------------------------------------------------------------------------------------

u32 SpvModule::begin_function(u32 result_type, u32 function_type, std::vector<u32>* params, u32* entry_label) {
    const u32 id = new_id();
    fn_head_.clear();
    fn_vars_.clear();
    fn_body_.clear();
    emit_to(fn_head_, spv::Op::OpFunction, {result_type, id, 0, function_type});
    // The parameters: the function type's own list is not kept here, so the caller passes how many through `params` (pre-sized with their types).
    if (params) {
        for (u32& p : *params) {
            const u32 type = p;
            p = new_id();
            emit_to(fn_head_, spv::Op::OpFunctionParameter, {type, p});
        }
    }
    const u32 label_id = new_id();
    emit_to(fn_head_, spv::Op::OpLabel, {label_id});
    if (entry_label) *entry_label = label_id;
    current_label_ = label_id;
    in_function_ = true;
    block_open_ = true;
    return id;
}

void SpvModule::end_function() {
    emit_to(fn_body_, spv::Op::OpFunctionEnd, {});
    functions_.insert(functions_.end(), fn_head_.begin(), fn_head_.end());
    functions_.insert(functions_.end(), fn_vars_.begin(), fn_vars_.end());
    functions_.insert(functions_.end(), fn_body_.begin(), fn_body_.end());
    in_function_ = false;
    block_open_ = false;
}

u32 SpvModule::local_variable(u32 pointer_type, u32 initializer) {
    const u32 id = new_id();
    std::vector<u32> words{pointer_type, id, static_cast<u32>(spv::StorageClass::Function)};
    if (initializer) words.push_back(initializer);
    emit_to(fn_vars_, spv::Op::OpVariable, words);
    return id;
}

void SpvModule::label(u32 id) {
    emit_to(fn_body_, spv::Op::OpLabel, {id});
    block_open_ = true;
    current_label_ = id;
}

u32 SpvModule::op(spv::Op opcode, u32 result_type, std::initializer_list<u32> operands) { return op(opcode, result_type, std::vector<u32>(operands)); }

u32 SpvModule::op(spv::Op opcode, u32 result_type, const std::vector<u32>& operands) {
    const u32 id = new_id();
    std::vector<u32> words{result_type, id};
    words.insert(words.end(), operands.begin(), operands.end());
    emit_to(fn_body_, opcode, words);
    return id;
}

void SpvModule::op_void(spv::Op opcode, std::initializer_list<u32> operands) { op_void(opcode, std::vector<u32>(operands)); }

void SpvModule::op_void(spv::Op opcode, const std::vector<u32>& operands) {
    emit_to(fn_body_, opcode, operands);
    switch (opcode) {  // a terminator closes the block
        case spv::Op::OpBranch:
        case spv::Op::OpBranchConditional:
        case spv::Op::OpSwitch:
        case spv::Op::OpReturn:
        case spv::Op::OpReturnValue:
        case spv::Op::OpUnreachable:
        case spv::Op::OpKill: block_open_ = false; break;
        default: break;
    }
}

u32 SpvModule::ext(u32 import_id, u32 instruction, u32 result_type, std::initializer_list<u32> operands) {
    std::vector<u32> words{import_id, instruction};
    words.insert(words.end(), operands.begin(), operands.end());
    return op(spv::Op::OpExtInst, result_type, words);
}

std::vector<u32> SpvModule::finish() {
    std::vector<u32> out;
    out.push_back(spv::MagicNumber);
    out.push_back(0x00010600);  // SPIR-V 1.6
    out.push_back(generator_);  // generator: none (or the check tools' salt)
    out.push_back(next_id_);    // the bound
    out.push_back(0);
    auto append = [&](const std::vector<u32>& part) { out.insert(out.end(), part.begin(), part.end()); };
    append(capabilities_);
    append(extensions_);
    append(imports_);
    append(memory_model_);
    append(entry_points_);
    append(execution_modes_);
    append(annotations_);
    append(globals_);
    append(functions_);
    return out;
}

}  // namespace ttyd
