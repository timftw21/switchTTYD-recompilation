// The Maxwell to SPIR-V translator: the module, constant banks, stage I/O and the control flow (shader_translate.h). The arithmetic is in
// shader_translate_alu.cpp.

#include "graphics/shader_translate.h"

#include <algorithm>
#include <bit>
#include <cstring>
#include <format>
#include <functional>
#include <set>
#include <unordered_map>

#include "graphics/shader_translate_internal.h"

namespace ttyd {

const char* shader_kind_name(ShaderKind kind) {
    static const char* const names[] = {"vertex", "tess_control", "tess_eval", "geometry", "pixel", "compute"};
    return names[static_cast<u32>(kind)];
}

const char* flow_tier_name(FlowTier tier) {
    switch (tier) {
        case FlowTier::Straight: return "straight";
        case FlowTier::Structured: return "structured";
        case FlowTier::Dispatcher: return "dispatcher";
    }
    return "?";
}

std::string shader_op_name(const MxInst& inst) { return std::format("{}.{}", mx_name(inst.op), mx_form_name(inst.form)); }

// ---- Tx: types, constants, registers ----------------------------------------------------------------------------------------------------------

void Tx::init_types() {
    t_void = m.type_void();
    t_bool = m.type_bool();
    t_u32 = m.type_int(32, false);
    t_s32 = m.type_int(32, true);
    t_f32 = m.type_float(32);
    t_v2u32 = m.type_vector(t_u32, 2);
    t_v2f32 = m.type_vector(t_f32, 2);
    t_v4f32 = m.type_vector(t_f32, 4);
    t_v4u32 = m.type_vector(t_u32, 4);
    t_v2s32 = m.type_vector(t_s32, 2);
    t_v3s32 = m.type_vector(t_s32, 3);
    t_v3f32 = m.type_vector(t_f32, 3);
    p_func_u32 = m.type_pointer(spv::StorageClass::Function, t_u32);
    p_func_bool = m.type_pointer(spv::StorageClass::Function, t_bool);
    glsl = m.ext_inst_import("GLSL.std.450");
    c0 = cu(0);
    c1 = cu(1);
    c2 = cu(2);
    c31 = cu(31);
    c0xFFFF = cu(0xFFFF);
    c0xFFFF0000 = cu(0xFFFF0000u);
    c0x80000000 = cu(0x80000000u);
    c0x7FFFFFFF = cu(0x7FFFFFFFu);
    cffff_ffff = cu(0xFFFFFFFFu);
    f_zero = cf(0.0f);
    f_one = cf(1.0f);
    f_half = cf(0.5f);
    c_true = m.constant_bool(true);
    c_false = m.constant_bool(false);
}

u32 Tx::bits_to_f(u32 u) {
    const u32 id = m.op(spv::Op::OpBitcast, t_f32, {u});
    if (const auto it = const_value.find(u); it != const_value.end()) {
        float_const[id] = it->second;
        if ((it->second & 0x7F800000u) != 0 || (it->second & 0x7FFFFFFFu) == 0) flushed_f.insert(id);  // normal, infinity, NaN or a zero: flushing changes nothing
    }
    return id;
}

void Tx::set_flushed(u32 r) {
    if (r >= kMxRZ) return;
    reg_flushed[r] = inst && inst->predicated() ? previous_flushed : true;
}

u32 Tx::cf(float v) {
    u32 bits;
    std::memcpy(&bits, &v, 4);
    return m.constant_f32_bits(bits);
}

void Tx::note_unsupported(const std::string& what) {
    Unsupported& u = unsupported[what];
    if (u.count++ == 0) {
        u.what = what;
        u.offset = inst ? inst->offset + stage.code_start : 0;
        u.word = inst ? inst->word : 0;
    }
}

u32 Tx::fadd(u32 a, u32 b) {
    const u32 r = m.op(spv::Op::OpFAdd, t_f32, {a, b});
    m.decorate(r, spv::Decoration::NoContraction);
    return r;
}
u32 Tx::fsub(u32 a, u32 b) {
    const u32 r = m.op(spv::Op::OpFSub, t_f32, {a, b});
    m.decorate(r, spv::Decoration::NoContraction);
    return r;
}
u32 Tx::fmul(u32 a, u32 b) {
    const u32 r = m.op(spv::Op::OpFMul, t_f32, {a, b});
    m.decorate(r, spv::Decoration::NoContraction);
    return r;
}

u32 Tx::reg_ptr(u32 r) {
    if (!reg_var[r]) reg_var[r] = m.local_variable(p_func_u32, c0);
    return reg_var[r];
}
u32 Tx::pred_ptr(u32 p) {
    if (!pred_var[p]) pred_var[p] = m.local_variable(p_func_bool, c_false);
    return pred_var[p];
}
u32 Tx::cc_ptr(u32 which) {
    if (!cc_var[which]) cc_var[which] = m.local_variable(p_func_bool, c_false);
    return cc_var[which];
}
u32 Tx::ld_reg(u32 r) {
    if (r >= kMxRZ) return c0;
    if (handle_regs[r] && !reading_handle) note_unsupported("the result of ISBERD read other than as the vertex register of an ALD");
    return m.op(spv::Op::OpLoad, t_u32, {reg_ptr(r)});
}
u32 Tx::ld_texture_handle(u32 r) {
    const u32 value = ld_reg(r);
    texture_handles.push_back(value);
    return value;
}
u32 Tx::ld_pred(u32 p, bool negated) {
    u32 v = p >= kMxPT ? c_true : m.op(spv::Op::OpLoad, t_bool, {pred_ptr(p)});
    return negated ? bnot(v) : v;
}
u32 Tx::guard() {
    if (!guard_done) {
        guard_done = true;
        guard_value = inst->predicated() ? ld_pred(inst->pred(), inst->pred_neg()) : c_true;
    }
    return guard_value;
}
void Tx::st_reg(u32 r, u32 value) {
    if (r >= kMxRZ) return;
    // A register holds an ISBERD handle after ISBERD and after the move of the "no such vertex" marker over a handle; any other write replaces it.
    handle_regs[r] = next_write_is_handle || (handle_regs[r] && inst->op == MxOp::MOV32I && inst->imm32() == 0x80000000u);
    next_write_is_handle = false;
    previous_flushed = reg_flushed[r];
    reg_flushed[r] = false;  // set_flushed says otherwise right after, for the writers that know
    reg_known[r] = false;    // and set_known
    const u32 var = reg_ptr(r);
    if (inst->predicated()) value = sel(guard(), value, m.op(spv::Op::OpLoad, t_u32, {var}));
    m.op_void(spv::Op::OpStore, {var, value});
}
void Tx::st_pred(u32 p, u32 value) {
    if (p >= kMxPT) return;
    const u32 var = pred_ptr(p);
    if (inst->predicated()) value = selb(guard(), value, m.op(spv::Op::OpLoad, t_bool, {var}));
    m.op_void(spv::Op::OpStore, {var, value});
}
void Tx::st_cc(u32 z, u32 s, u32 c, u32 o) {
    const u32 values[4] = {z, s, c, o};
    for (u32 i = 0; i < 4; ++i) {
        const u32 var = cc_ptr(i);
        u32 v = values[i];
        if (inst->predicated()) v = selb(guard(), v, m.op(spv::Op::OpLoad, t_bool, {var}));
        m.op_void(spv::Op::OpStore, {var, v});
    }
}

// ---- constant banks ---------------------------------------------------------------------------------------------------------------------------------

u32 Tx::bank_variable(u32 bank) {
    if (const auto it = bank_var.find(bank); it != bank_var.end()) return it->second;
    if (!bank_block) {  // one block type for every bank: decorated once
        const u32 words = m.constant_u32(16384);
        const u32 array = m.type_array(t_u32, words);
        m.decorate(array, spv::Decoration::ArrayStride, {4});
        bank_block = m.type_struct({array});
        m.decorate(bank_block, spv::Decoration::Block);
        m.member_decorate(bank_block, 0, spv::Decoration::Offset, {0});
    }
    const u32 var = m.global_variable(m.type_pointer(spv::StorageClass::Uniform, bank_block), spv::StorageClass::Uniform);
    // CheckGpu always binds the test banks at set 6. A branch test preserves the source kind for the
    // control flow decision, but like every other test it executes with a compute entry point.
    const u32 set = 1 + static_cast<u32>(options.alu_test ? ShaderKind::Compute : stage.kind);
    m.decorate(var, spv::Decoration::DescriptorSet, {set});
    m.decorate(var, spv::Decoration::Binding, {bank});
    bank_var[bank] = var;
    result.iface.banks_used |= 1u << bank;
    return var;
}

// The device reads firstInstance from each indirect record. The CPU need
// not read any of those records, even when a compute shader produced them.
u32 Tx::base_instance() {
    if (options.alu_test) return render_param(5);
    if (!base_instance_in) {
        m.capability(spv::Capability::DrawParameters);
        base_instance_in = m.global_variable(m.type_pointer(spv::StorageClass::Input, t_u32), spv::StorageClass::Input);
        m.decorate(base_instance_in, spv::Decoration::BuiltIn, {static_cast<u32>(spv::BuiltIn::BaseInstance)});
        interface_ids.push_back(base_instance_in);
    }
    return m.op(spv::Op::OpLoad, t_u32, {base_instance_in});
}

u32 Tx::cbuf_word(u32 bank, u32 byte_offset) {
    // sdk 0x46dab0 and 0x46db50 set c0[0x644] to the base instance.
    if (stage.kind == ShaderKind::Vertex && bank == 0 && byte_offset == 0x644 && !options.alu_test) return base_instance();
    // Group counts can come directly from device memory. The same built-in
    // supplies the linear workgroup index calculation for direct dispatches.
    if (stage.kind == ShaderKind::Compute && bank == 0 && !options.alu_test && byte_offset >= 0x200 && byte_offset < 0x20c && !(byte_offset & 3)) {
        const u32 type = m.type_vector(t_u32, 3);
        if (!workgroup_count_var) {
            workgroup_count_var = m.global_variable(m.type_pointer(spv::StorageClass::Input, type), spv::StorageClass::Input);
            m.decorate(workgroup_count_var, spv::Decoration::BuiltIn, {static_cast<u32>(spv::BuiltIn::NumWorkgroups)});
            interface_ids.push_back(workgroup_count_var);
        }
        return m.op(spv::Op::OpCompositeExtract, t_u32, {m.op(spv::Op::OpLoad, type, {workgroup_count_var}), (byte_offset - 0x200) / 4});
    }
    if (bank == 1) {
        result.iface.reads_c1 = true;
        u32 v = 0;
        if (byte_offset + 4 <= stage.constants.size()) std::memcpy(&v, stage.constants.data() + byte_offset, 4);
        return cu(v);  // past the data: Maxwell reads 0
    }
    // what the runtime has to put in the driver's own banks (c0 and c2): the offsets a stage reads, for the index and the draw (shader_translate.h)
    std::vector<u32>* seen = bank == 0 ? &result.iface.c0_offsets : (bank == 2 ? &result.iface.c2_offsets : nullptr);
    if (seen && std::find(seen->begin(), seen->end(), byte_offset) == seen->end()) seen->push_back(byte_offset);
    const u32 word = bank_load(bank, cu(byte_offset));
    if (bank >= 3 && bank < 18 && byte_offset < 65536 && options.draw_formats)
        direct_uniform_loads.push_back({word, (bank << 14) | (byte_offset / 4)});
    if (bank == 2) {
        c2_static_ids.insert(word);  // a handle the runtime wrote at this offset and checked (the bounds hardening trusts it)
        c2_static_offsets[word] = byte_offset;  // where it was read (TranslateOptions::unsigned_textures names slots by offset)
    }
    if (options.vertex_animation && bank == kVatBank && byte_offset == 4 * kVatFrameWord)
        return sel(ine(render_param(kVatWeightPush), c0), render_param(kVatFramePush), word);
    if (options.particle.bank && bank == options.particle.bank && byte_offset == 4 * kParticleTimeWord) {
        const u32 rewind = render_param(kParticleClockRewindPush);
        return sel(ine(rewind, c0), f_to_bits(fsub(bits_to_f(word), bits_to_f(rewind))), word);
    }
    return word;
}

u32 Tx::cbuf_word_dynamic(u32 bank, u32 byte_offset_id) {
    if (bank == 1) return c1_word(shr(byte_offset_id, c2));
    if (bank == 0) result.iface.c0_indirect = true;
    if (bank == 2) result.iface.c2_indirect = true;
    if (bank >= 3) result.iface.uniform_indirect |= 1u << bank;
    const u32 word = bank_load(bank, byte_offset_id);
    if (bank >= 3 && bank < 18 && options.draw_formats) indexed_uniform_loads.push_back({word, bank, byte_offset_id});
    return word;
}

u32 Tx::bank_load(u32 bank, u32 byte_offset_id) {
    // A declared bank need not be read. Check the first executed load per bank in this block.
    if (options.hang_guard && bank >= 3 && bank < 18 && !(checked_uniform_banks & (1u << bank))) {
        const u32 expired = bank_load(2, cu(kExpiredUniformMask));
        const u32 removed = ine(and_(expired, cu(1u << bank)), c0);
        bounds_note(band(removed, guard()), 9, cu(bank), byte_offset_id);
        if (!inst->predicated()) checked_uniform_banks |= 1u << bank;
    }
    const u32 var = bank_variable(bank);
    const u32 index = shr(byte_offset_id, c2);
    const u32 ptr = m.op(spv::Op::OpAccessChain, m.type_pointer(spv::StorageClass::Uniform, t_u32), {var, c0, index});
    return m.op(spv::Op::OpLoad, t_u32, {ptr});  // robustBufferAccess2: out of range reads 0
}

u32 Tx::c1_word(u32 index_id) {
    result.iface.reads_c1 = true;
    result.iface.indirect_c1 = true;
    const u32 words = static_cast<u32>(stage.constants.size() / 4);
    if (words == 0) return c0;
    if (!c1_array) {
        std::vector<u32> members;
        for (u32 i = 0; i < words; ++i) {
            u32 v;
            std::memcpy(&v, stage.constants.data() + i * 4, 4);
            members.push_back(cu(v));
        }
        const u32 array_type = m.type_array(t_u32, m.constant_u32(words));
        const u32 init = m.constant_composite(array_type, members);
        c1_array = m.global_variable(m.type_pointer(spv::StorageClass::Private, array_type), spv::StorageClass::Private, init);
    }
    const u32 in_range = ult(index_id, cu(words));
    const u32 safe = sel(in_range, index_id, c0);
    const u32 ptr = m.op(spv::Op::OpAccessChain, m.type_pointer(spv::StorageClass::Private, t_u32), {c1_array, safe});
    return sel(in_range, m.op(spv::Op::OpLoad, t_u32, {ptr}), c0);
}

// ---- operands by form --------------------------------------------------------------------------------------------------------------------------------

u32 Tx::src_b_u32() {
    switch (inst->form) {
        case MxForm::Reg: return ld_reg(inst->rb());
        case MxForm::RegCbuf: return ld_reg(inst->rc());  // "rc": B is the register at 39
        case MxForm::Cbuf:
        case MxForm::CbufReg: return cbuf_word(inst->cbuf_bank(), inst->cbuf_offset());
        case MxForm::Imm: return cu(static_cast<u32>(inst->imm20()));
        case MxForm::Imm32: return cu(inst->imm32());
        default: note_unsupported(shader_op_name(*inst) + ": operand form"); return c0;
    }
}

u32 Tx::src_b_f32() {
    if (inst->form == MxForm::Imm) return bits_to_f(cu(inst->imm20_float_bits()));
    return bits_to_f(src_b_u32());
}

u32 Tx::src_c_u32() {
    switch (inst->form) {
        case MxForm::RegCbuf: return cbuf_word(inst->cbuf_bank(), inst->cbuf_offset());  // "rc": C is the constant
        default: return ld_reg(inst->rc());
    }
}

// For the three-source forms: the second source. Reg: B register at 20; Imm: the immediate; Cbuf ("cr"): the constant; RegCbuf ("rc"): B register at 39.
u32 Tx::src_b_alt_u32() {
    if (inst->form == MxForm::RegCbuf) return ld_reg(inst->rc());
    return src_b_u32();
}

// ---- attribute classification ---------------------------------------------------------------------------------------------------------------------

Tx::Attr Tx::classify_attribute(u32 a) {
    Attr r;
    if (a >= 0x80 && a < 0x280) {
        r.kind = Attr::Generic;
        r.location = (a - 0x80) / 16;
        r.component = ((a - 0x80) / 4) % 4;
    } else if (a >= 0x70 && a < 0x80) {
        r.kind = Attr::Position;
        r.component = (a - 0x70) / 4;
    } else if (a == 0x6c) {
        r.kind = Attr::PointSize;
    } else if (a == 0x64) {
        r.kind = Attr::Layer;
    } else if (a == 0x68) {
        r.kind = Attr::ViewportIndex;
    } else if (a == 0x60) {
        r.kind = Attr::PrimitiveId;
    } else if (a >= 0x2c0 && a < 0x2e0) {
        r.kind = Attr::ClipDistance;
        r.component = (a - 0x2c0) / 4;
    } else if (a == 0x3fc) {
        r.kind = Attr::FrontFacing;
    } else if (a == 0x2e0 || a == 0x2e4) {
        r.kind = Attr::PointCoord;
        r.component = (a - 0x2e0) / 4;
    } else if (a == 0x2f0 || a == 0x2f4) {  // gl_TessCoord x and y (a tessellation evaluation stage reads them with the output flag of ALD set)
        r.kind = Attr::TessCoord;
        r.component = (a - 0x2f0) / 4;
    } else if (a == 0x2f8 || a == 0x2fc) {  // the instance id and the vertex id: the last two system values (the game reads both in its vertex stages)
        r.kind = a == 0x2fc ? Attr::VertexId : Attr::InstanceId;
    }
    return r;
}

// A variable of a generic location (vec4 float), made on first use, with the interpolation of a pixel input.
u32 Tx::io_var(std::map<u32, Io>& table, u32 location, bool input, bool flat, bool noperspective, bool centroid) {
    if (const auto it = table.find(location); it != table.end()) return it->second.var;
    const u32 pointer = m.type_pointer(input ? spv::StorageClass::Input : spv::StorageClass::Output, t_v4f32);
    const u32 var = m.global_variable(pointer, input ? spv::StorageClass::Input : spv::StorageClass::Output, input ? 0 : vertex_output_default);
    if (!(options.draw_formats && stage.kind == ShaderKind::Vertex && input)) m.decorate(var, spv::Decoration::Location, {location});
    if (flat) m.decorate(var, spv::Decoration::Flat);
    if (noperspective) m.decorate(var, spv::Decoration::NoPerspective);
    if (centroid) m.decorate(var, spv::Decoration::Centroid);
    interface_ids.push_back(var);
    table[location] = Io{var, t_v4f32, 4};
    return var;
}

// GPU history stores velocities (including birth ticks), then either
// displacements or positions, according to the emitter's reflected inputs.
u32 Tx::particle_sample(u32 current, u32 component, bool velocity) {
    const u32 instance = native_input_component(0x2f8);
    const u32 count = render_param(kParticleCountPush);
    const u32 value = m.local_variable(p_func_u32, c0);
    m.op_void(spv::Op::OpStore, {value, current});
    // A zero count disables the fetch, including at native endpoints. Both
    // arrays have exactly count vec4s, including any inactive instance slots.
    const u32 in_range = ult(instance, count);
    const u32 read = m.new_id(), merge = m.new_id();
    m.selection_merge(merge);
    m.branch_conditional(in_range, read, merge);
    m.label(read);
    m.capability(spv::Capability::Int64);
    if (!t_u64) t_u64 = m.type_int(64, false);
    const u32 pair = m.op(spv::Op::OpCompositeConstruct, t_v2u32, {render_param(kParticleHistoryPush), render_param(kParticleHistoryPush + 1)});
    const u32 address = m.op(spv::Op::OpBitcast, t_u64, {pair});
    const auto load = [&](u32 index, u32 lane) {
        const u32 offset = iadd(imul(index, cu(16)), cu(4 * lane));
        const u32 pointer = global_pointer(m.op(spv::Op::OpIAdd, t_u64, {address, m.op(spv::Op::OpUConvert, t_u64, {offset})}));
        return m.op(spv::Op::OpLoad, t_u32, {pointer, static_cast<u32>(spv::MemoryAccessMask::Aligned), 4});
    };
    // The velocity stream's fourth word is the birth tick. A particle
    // reusing a slot must not inherit its former occupant's motion.
    const u32 birth = native_input_component(0x80 + 16 * options.particle.velocity + 12);
    const u32 previous = load(velocity ? instance : iadd(count, instance), component);
    const u32 weight = bits_to_f(render_param(kParticleWeightPush));
    const u32 sampled = fadd(bits_to_f(current), fmul(fsub(bits_to_f(previous), bits_to_f(current)), weight));
    m.op_void(spv::Op::OpStore, {value, sel(ieq(birth, load(instance, 3)), f_to_bits(sampled), current)});
    m.branch(merge);
    m.label(merge);
    return m.op(spv::Op::OpLoad, t_u32, {value});
}

// ALD [address]: one 32-bit word of an attribute (vertex stage inputs, and the system values both stages read).
u32 Tx::input_component(u32 address) {
    const u32 current = native_input_component(address);
    // Maxwell counts instances within a draw. Vulkan's InstanceIndex already includes firstInstance.
    if (stage.kind == ShaderKind::Vertex && address == 0x2f8) return isub(current, base_instance());
    const auto& particle = options.particle;
    const u32 position = 0x80 + 16 * particle.position;
    if (particle.bank && particle.position < 32 && address >= position && address < position + 12) {
        if (particle.snapshots()) return particle_sample(current, (address - position) / 4, false);
        // Reconstruct positions with the full displacement. Direct reads
        // below use the interpolated displacement to orient the particle.
        const u32 delta = native_input_component(0x80 + 16 * particle.delta + address - position);
        const u32 rewind = render_param(kParticlePositionRewindPush);
        const u32 sampled = fsub(bits_to_f(current), fmul(bits_to_f(delta), bits_to_f(rewind)));
        return sel(ine(rewind, c0), f_to_bits(sampled), current);
    }
    const u32 direction = 0x80 + 16 * particle.delta;
    if (particle.bank && particle.delta < 32 && particle.velocity < 32 && address >= direction && address < direction + 12)
        return particle_sample(current, (address - direction) / 4, false);
    const u32 velocity = 0x80 + 16 * particle.velocity;
    if (particle.snapshots() && particle.velocity < 32 && address >= velocity && address < velocity + 12)
        return particle_sample(current, (address - velocity) / 4, true);
    return current;
}

u32 Tx::native_input_component(u32 address) {
    const Attr a = classify_attribute(address);
    ShaderInterface& iface = result.iface;
    switch (a.kind) {
        case Attr::Generic: {
            if (!stage.has_sph || stage.kind != ShaderKind::Vertex) {
                note_unsupported(std::format("ALD of a generic attribute in a {} stage", shader_kind_name(stage.kind)));
                return c0;
            }
            auto it = std::find_if(iface.inputs.begin(), iface.inputs.end(), [&](const ShaderAttribute& x) { return x.location == a.location; });
            if (it == iface.inputs.end()) iface.inputs.push_back({a.location, 0, 0});
            std::find_if(iface.inputs.begin(), iface.inputs.end(), [&](const ShaderAttribute& x) { return x.location == a.location; })->component_mask |= 1u << a.component;
            if (a.location < 32 && (((options.unsigned_inputs | options.signed_inputs) >> a.location) & 1)) {
                // an integer attribute (TranslateOptions::unsigned_inputs / signed_inputs): the input is declared as the integer vector the format needs and the word is the integer itself
                const bool as_signed = (options.signed_inputs >> a.location) & 1;
                const u32 element = as_signed ? t_s32 : t_u32;
                u32 var;
                if (const auto found = generic_in.find(a.location); found != generic_in.end()) {
                    var = found->second.var;
                } else {
                    const u32 vec = m.type_vector(element, 4);
                    var = m.global_variable(m.type_pointer(spv::StorageClass::Input, vec), spv::StorageClass::Input);
                    m.decorate(var, spv::Decoration::Location, {a.location});
                    interface_ids.push_back(var);
                    generic_in[a.location] = Io{var, vec, 4};
                }
                const u32 ptr = m.op(spv::Op::OpAccessChain, m.type_pointer(spv::StorageClass::Input, element), {var, cu(a.component)});
                const u32 value = m.op(spv::Op::OpLoad, element, {ptr});
                return as_signed ? as_u(value) : value;
            }
            const u32 var = io_var(generic_in, a.location, true, false, false, false);
            const u32 ptr = m.op(spv::Op::OpAccessChain, m.type_pointer(spv::StorageClass::Input, t_f32), {var, cu(a.component)});
            const u32 float_bits = f_to_bits(m.op(spv::Op::OpLoad, t_f32, {ptr}));
            if (!options.draw_formats) return float_bits;
            u32& integer = integer_inputs[a.location];
            if (!integer) {
                integer = m.global_variable(m.type_pointer(spv::StorageClass::Input, t_v4u32), spv::StorageClass::Input);
                interface_ids.push_back(integer);
            }
            const u32 ip = m.op(spv::Op::OpAccessChain, m.type_pointer(spv::StorageClass::Input, t_u32), {integer, cu(a.component)});
            const u32 raw = m.op(spv::Op::OpLoad, t_u32, {ip});
            const u32 format = bank_load(2, cu(kVertexFormatWords + 4 * a.location));
            // Each byte is the sign-extension width. UINT uses 32, including missing channels supplied by Vulkan.
            const u32 width = bit_extract(format, cu(a.component * 8), cu(8));
            return sel(ine(width, c0), bit_extract_s(raw, c0, width), float_bits);
        }
        case Attr::VertexId:
        case Attr::InstanceId: {
            if (stage.kind != ShaderKind::Vertex) break;
            const bool vertex = a.kind == Attr::VertexId;
            (vertex ? iface.reads_vertex_id : iface.reads_instance_id) = true;
            u32& var = vertex ? vertex_index_in : instance_index_in;
            if (!var) {
                var = m.global_variable(m.type_pointer(spv::StorageClass::Input, t_u32), spv::StorageClass::Input);
                m.decorate(var, spv::Decoration::BuiltIn, {static_cast<u32>(vertex ? spv::BuiltIn::VertexIndex : spv::BuiltIn::InstanceIndex)});
                interface_ids.push_back(var);
            }
            return m.op(spv::Op::OpLoad, t_u32, {var});
        }
        default: break;  // a pixel stage reads its position and its inputs with IPA, never with ALD
    }
    note_unsupported(std::format("ALD [0x{:x}] in a {} stage", address, shader_kind_name(stage.kind)));
    return c0;
}

// The pixel program header's map of generic inputs: 2 bits per component, 8 bits per vector, from bit 192 of the header (found by scoring every start bit against the IPA
// words of all 7,219 pixel stages: only 192 agrees with all 99,134 generic IPAs). 0 the component is not an input, 1 constant, 2 perspective, 3 screen-linear.
u32 Tx::imap_value(u32 location, u32 component) const {
    const u32 at = 192 + 8 * location + 2 * component;
    if (location >= 32) return 0;
    return (stage.sph.words[at / 32] >> (at % 32)) & 3u;
}

// Vulkan's FragCoord component, as it is: the pixel's centre in the render target's own texels (the target of a scaled pass is N times larger than the game's), y counted as Vulkan does.
u32 Tx::frag_coord_raw(u32 component) {
    if (!frag_coord_in) {
        frag_coord_in = m.global_variable(m.type_pointer(spv::StorageClass::Input, t_v4f32), spv::StorageClass::Input);
        m.decorate(frag_coord_in, spv::Decoration::BuiltIn, {static_cast<u32>(spv::BuiltIn::FragCoord)});
        interface_ids.push_back(frag_coord_in);
    }
    const u32 ptr = m.op(spv::Op::OpAccessChain, m.type_pointer(spv::StorageClass::Input, t_f32), {frag_coord_in, cu(component)});
    return m.op(spv::Op::OpLoad, t_f32, {ptr});
}

// Convert the physical pixel centre to guest units before applying the guest window origin.
u32 Tx::frag_coord_component(u32 component) {
    result.iface.reads_frag_coord = true;
    u32 value = frag_coord_raw(component);
    if (component < 2) {
        const u32 pass = render_param(7);
        const u32 factor = m.op(spv::Op::OpFDiv, t_f32, {m.op(spv::Op::OpConvertUToF, t_f32, {pass}), cf(RenderScale::unit)});
        value = selb_f(ult(cu(RenderScale::unit), pass), m.op(spv::Op::OpFDiv, t_f32, {value, factor}), value);
    }
    if (component == 1) {
        // y origin: the window's origin may be the upper left (Vulkan's) or the lower left; the render parameters say which (y flip -1 means lower left).
        const u32 height = bits_to_f(render_param(2)), flip = bits_to_f(render_param(3));
        value = selb_f(m.op(spv::Op::OpFOrdLessThan, t_bool, {flip, f_zero}), fsub(height, value), value);
    }
    return value;
}

// Before the code runs: the clip distance output is sized to the highest index any AST of the stage writes plus one (an element a Vulkan stage does not write is undefined, and
// an undefined element can clip), and every element is set to 0.0 so that one written on only some paths is defined on all.
void Tx::prepare_outputs() {
    if (stage.kind != ShaderKind::Vertex && stage.kind != ShaderKind::TessEval) return;
    // NVN's fixed point diameter applies until the vertex program writes
    // the point-size attribute. Keep the interface flag for guest writes.
    if (stage.kind == ShaderKind::Vertex) {
        output_component(0x6c, render_param(kPointSizePush));
        result.iface.writes_point_size = false;
    }
    // Maxwell supplies (0, 0, 0, 1) for unwritten components of position and generic outputs.
    // A full-screen triangle can export just X and Y even when the pixel shader divides them by W.
    vertex_output_default = m.constant_composite(t_v4f32, {f_zero, f_zero, f_zero, f_one});
    for (u32 location = 0; location < 32; ++location) {
        if ((options.consumer_locations >> location) & 1) io_var(generic_out, location, false, false, false, false);
    }
    for (const MxInst& i : stage.code.insts) {
        if (i.op != MxOp::AST || !i.known()) continue;
        const u32 words = static_cast<u32>(mx_bits(i.word, 47, 2)) + 1, address = static_cast<u32>(mx_bits(i.word, 20, 10));
        for (u32 w = 0; w < words; ++w) {
            const u32 at = address + 4 * w;
            if (at >= 0x2c0 && at < 0x2e0) clip_count = std::max(clip_count, (at - 0x2c0) / 4 + 1);
        }
    }
    if (!clip_count) return;
    m.capability(spv::Capability::ClipDistance);
    const u32 array = m.type_array(t_f32, cu(clip_count));
    clip_out = m.global_variable(m.type_pointer(spv::StorageClass::Output, array), spv::StorageClass::Output);
    m.decorate(clip_out, spv::Decoration::BuiltIn, {static_cast<u32>(spv::BuiltIn::ClipDistance)});
    interface_ids.push_back(clip_out);
    for (u32 k = 0; k < clip_count; ++k) m.op_void(spv::Op::OpStore, {m.op(spv::Op::OpAccessChain, m.type_pointer(spv::StorageClass::Output, t_f32), {clip_out, cu(k)}), f_zero});
}

void Tx::output_component(u32 address, u32 value_bits) {
    const Attr a = classify_attribute(address);
    ShaderInterface& iface = result.iface;
    auto store_component = [&](u32 var, u32 component) {
        const u32 ptr = m.op(spv::Op::OpAccessChain, m.type_pointer(spv::StorageClass::Output, t_f32), {var, cu(component)});
        m.op_void(spv::Op::OpStore, {ptr, bits_to_f(value_bits)});
    };
    if (stage.kind != ShaderKind::Vertex && stage.kind != ShaderKind::TessEval) {  // a tessellation evaluation stage writes its outputs as a vertex stage does
        note_unsupported(std::format("AST in a {} stage", shader_kind_name(stage.kind)));
        return;
    }
    switch (a.kind) {
        case Attr::Generic: {
            auto it = std::find_if(iface.outputs.begin(), iface.outputs.end(), [&](const ShaderAttribute& x) { return x.location == a.location; });
            if (it == iface.outputs.end()) {
                iface.outputs.push_back({a.location, 0, 0});
                it = iface.outputs.end() - 1;
            }
            it->component_mask |= 1u << a.component;
            store_component(io_var(generic_out, a.location, false, false, false, false), a.component);
            return;
        }
        case Attr::Position: {
            iface.writes_position = true;
            if (!position_out) {
                position_out = m.global_variable(m.type_pointer(spv::StorageClass::Output, t_v4f32), spv::StorageClass::Output, vertex_output_default);
                m.decorate(position_out, spv::Decoration::BuiltIn, {static_cast<u32>(spv::BuiltIn::Position)});
                interface_ids.push_back(position_out);
            }
            store_component(position_out, a.component);
            return;
        }
        case Attr::PointSize: {
            iface.writes_point_size = true;
            if (!point_size_out) {
                point_size_out = m.global_variable(m.type_pointer(spv::StorageClass::Output, t_f32), spv::StorageClass::Output);
                m.decorate(point_size_out, spv::Decoration::BuiltIn, {static_cast<u32>(spv::BuiltIn::PointSize)});
                interface_ids.push_back(point_size_out);
            }
            m.op_void(spv::Op::OpStore, {point_size_out, bits_to_f(value_bits)});
            return;
        }
        case Attr::ClipDistance: {
            iface.clip_distances |= 1u << a.component;
            if (!clip_out || a.component >= clip_count) {  // prepare_outputs sized the array from every AST of the stage
                note_unsupported("a clip distance written outside the prepared array");
                return;
            }
            const u32 ptr = m.op(spv::Op::OpAccessChain, m.type_pointer(spv::StorageClass::Output, t_f32), {clip_out, cu(a.component)});
            m.op_void(spv::Op::OpStore, {ptr, bits_to_f(value_bits)});
            return;
        }
        case Attr::Layer:
        case Attr::ViewportIndex: {
            const bool layer = a.kind == Attr::Layer;
            (layer ? iface.writes_layer : iface.writes_viewport) = true;
            u32& var = layer ? layer_out : viewport_out;
            if (!var) {
                m.capability(spv::Capability::ShaderViewportIndexLayerEXT);
                m.extension("SPV_EXT_shader_viewport_index_layer");
                var = m.global_variable(m.type_pointer(spv::StorageClass::Output, t_s32), spv::StorageClass::Output);
                m.decorate(var, spv::Decoration::BuiltIn, {static_cast<u32>(layer ? spv::BuiltIn::Layer : spv::BuiltIn::ViewportIndex)});
                interface_ids.push_back(var);
            }
            m.op_void(spv::Op::OpStore, {var, as_s(value_bits)});
            return;
        }
        default: break;
    }
    note_unsupported(std::format("AST [0x{:x}]", address));
}

// IPA Rd, [attribute], Rb: the value of a pixel input. Modes: 0 pass, 1 multiply by Rb (perspective attributes: the varying already is the corrected value, Rb is
// the interpolated w), 2 constant, 3 screen-linear. Position (0x70 to 0x7c) is the fragment coordinate: y follows the window origin through the render
// parameters.
u32 Tx::interpolated(u32 address, u32 mode, u32 sample_mode, u32 rb_bits) {
    const Attr a = classify_attribute(address);
    ShaderInterface& iface = result.iface;
    if (stage.kind != ShaderKind::Pixel) {
        note_unsupported("IPA outside a pixel stage");
        return c0;
    }
    // Mode 1 is the centroid, 2 the pixel centre moved by the offset register (which this translation does not take), 3 no mode. The game's words all have 0.
    if (sample_mode > 1) {
        note_unsupported(std::format("IPA sample mode {}{}", sample_mode, sample_mode == 2 ? " (an offset)" : ""));
        return c0;
    }
    if (a.kind == Attr::Position) return f_to_bits(frag_coord_component(a.component));
    if (a.kind == Attr::FrontFacing) {
        iface.reads_front_facing = true;
        if (!front_facing_in) {
            front_facing_in = m.global_variable(m.type_pointer(spv::StorageClass::Input, t_bool), spv::StorageClass::Input);
            m.decorate(front_facing_in, spv::Decoration::BuiltIn, {static_cast<u32>(spv::BuiltIn::FrontFacing)});
            interface_ids.push_back(front_facing_in);
        }
        return sel(m.op(spv::Op::OpLoad, t_bool, {front_facing_in}), cffff_ffff, c0);  // the hardware's boolean: all ones when front facing
    }
    if (a.kind == Attr::PointCoord) {
        iface.reads_point_coord = true;
        if (!point_coord_in) {
            point_coord_in = m.global_variable(m.type_pointer(spv::StorageClass::Input, t_v2f32), spv::StorageClass::Input);
            m.decorate(point_coord_in, spv::Decoration::BuiltIn, {static_cast<u32>(spv::BuiltIn::PointCoord)});
            interface_ids.push_back(point_coord_in);
        }
        const u32 ptr = m.op(spv::Op::OpAccessChain, m.type_pointer(spv::StorageClass::Input, t_f32), {point_coord_in, cu(a.component)});
        return f_to_bits(m.op(spv::Op::OpLoad, t_f32, {ptr}));
    }
    if (a.kind != Attr::Generic) {
        note_unsupported(std::format("IPA [0x{:x}]", address));
        return c0;
    }
    // The interpolation of a generic input comes from the program header's input map (imap_value: authoritative), not from the IPA word: 1 constant (flat), 2 perspective, 3
    // screen-linear (noperspective). The IPA mode then says what the word asks for: PASS the interpolated attribute as the hardware has it, MUL that times Rb, CONSTANT the
    // constant. For a perspective input the hardware interpolates attribute/w across the primitive (that is PASS); Vulkan's varying is the perspective-correct attribute, which
    // is PASS divided by the interpolated 1/w, so PASS = varying * FragCoord.w and MUL = PASS * Rb (the game's Rb is w: the product is the varying itself, up to rounding).
    const u32 imap = imap_value(a.location, a.component);
    if (imap == 0) {
        note_unsupported(std::format("IPA of a component the program header does not list as an input (location {})", a.location));
        return c0;
    }
    const u32 klass = imap == 1 ? 2u : (imap == 2 ? 0u : 1u);
    u32& seen = pixel_in_decoration[a.location];
    if (!(seen & 0x80)) seen = 0x80 | klass | (sample_mode == 1 ? 0x10u : 0u);
    auto it = std::find_if(iface.inputs.begin(), iface.inputs.end(), [&](const ShaderAttribute& x) { return x.location == a.location; });
    if (it == iface.inputs.end()) {
        iface.inputs.push_back({a.location, 0, 0});
        it = iface.inputs.end() - 1;
    }
    it->component_mask |= 1u << a.component;
    const u32 var = io_var(generic_in, a.location, true, false, false, false);  // decorated when the module is finished (finish_pixel_inputs)
    const u32 ptr = m.op(spv::Op::OpAccessChain, m.type_pointer(spv::StorageClass::Input, t_f32), {var, cu(a.component)});
    const u32 varying = m.op(spv::Op::OpLoad, t_f32, {ptr});
    if (imap == 1) {
        if (mode != 2) note_unsupported(std::format("IPA mode {} of a constant input", mode));
        return f_to_bits(varying);
    }
    if (mode == 2 || (imap == 3 && mode == 1)) {
        note_unsupported(std::format("IPA mode {} of a {} input", mode, imap == 2 ? "perspective" : "screen-linear"));
        return f_to_bits(varying);
    }
    if (imap == 3) return f_to_bits(varying);  // PASS or SC of a screen-linear input: the value as interpolated
    const u32 pass = fmul(varying, frag_coord_component(3));
    if (mode == 1) return f_to_bits(fmul(pass, bits_to_f(rb_bits)));
    return f_to_bits(pass);
}

// ---- the push constant block (render parameters) -----------------------------------------------------------------------------------------------

// RenderParameters word `index` (0 alpha function, 1 alpha reference bits, 2 render target height bits, 3 y flip bits, 4 base vertex, 5 base instance, 6 the run's resolution scale, 7 the pass scale, 10 the sub-dispatch offset) as a uint.
u32 Tx::render_param(u32 index) {
    if (!render_params) {
        const u32 words = kPointSizePush + 1;
        const u32 block = m.type_struct(std::vector<u32>(words, t_u32));
        m.decorate(block, spv::Decoration::Block);
        for (u32 i = 0; i < words; ++i) m.member_decorate(block, i, spv::Decoration::Offset, {i * 4});
        render_params = m.global_variable(m.type_pointer(spv::StorageClass::PushConstant, block), spv::StorageClass::PushConstant);
    }
    const u32 ptr = m.op(spv::Op::OpAccessChain, m.type_pointer(spv::StorageClass::PushConstant, t_u32), {render_params, cu(index)});
    return m.op(spv::Op::OpLoad, t_u32, {ptr});
}

// At EXIT of a pixel stage: the colour registers as the SPH's output map lays them out (from R0, four registers for each target the map names, one per component whether or not
// the map enables it: Mesa NAK's from_nir.rs "the actual output space is per-output vec4s", Ryujinx's and yuzu's exits; every target of the game's stages has all four enabled),
// the sample mask in the register after them and depth in the one after that, then the alpha test.
void Tx::emit_pixel_epilogue() {
    if (options.alu_test) {
        alu_test_epilogue();
        return;
    }
    if (!pixel_stage()) return;
    const MxSph& sph = stage.sph;
    u32 src = 0;  // the first register of the target, then of what follows the targets
    u32 alpha_value = 0;
    for (u32 target = 0; target < 8; ++target) {
        const u32 mask = (sph.ps_omap_targets >> (4 * target)) & 0xF;
        if (!mask) continue;
        result.iface.color_targets |= 1u << target;
        auto it = color_out.find(target);
        if (it == color_out.end()) {
            const u32 var = m.global_variable(m.type_pointer(spv::StorageClass::Output, t_v4f32), spv::StorageClass::Output);
            m.decorate(var, spv::Decoration::Location, {target});
            interface_ids.push_back(var);
            it = color_out.emplace(target, var).first;
        }
        for (u32 component = 0; component < 4; ++component) {
            if (!(mask & (1u << component))) continue;
            const u32 ptr = m.op(spv::Op::OpAccessChain, m.type_pointer(spv::StorageClass::Output, t_f32), {it->second, cu(component)});
            u32 value = ld_reg_f(src + component);
            if (target == 0 && probe_var[component]) value = bits_to_f(m.op(spv::Op::OpLoad, t_u32, {probe_var[component]}));  // run --probe
            m.op_void(spv::Op::OpStore, {ptr, value});
            if (target == 0 && component == 3) alpha_value = value;
        }
        src += 4;
    }
    if (sph.ps_sample_mask) {
        result.iface.writes_sample_mask = true;
        if (!sample_mask_out) {
            sample_mask_out = m.global_variable(m.type_pointer(spv::StorageClass::Output, m.type_array(t_u32, c1)), spv::StorageClass::Output);
            m.decorate(sample_mask_out, spv::Decoration::BuiltIn, {static_cast<u32>(spv::BuiltIn::SampleMask)});
            interface_ids.push_back(sample_mask_out);
        }
        const u32 ptr = m.op(spv::Op::OpAccessChain, m.type_pointer(spv::StorageClass::Output, t_u32), {sample_mask_out, c0});
        m.op_void(spv::Op::OpStore, {ptr, ld_reg(src)});
    }
    if (sph.ps_depth) {
        result.iface.writes_depth = true;
        if (!depth_out) {
            depth_out = m.global_variable(m.type_pointer(spv::StorageClass::Output, t_f32), spv::StorageClass::Output);
            m.decorate(depth_out, spv::Decoration::BuiltIn, {static_cast<u32>(spv::BuiltIn::FragDepth)});
            interface_ids.push_back(depth_out);
        }
        m.op_void(spv::Op::OpStore, {depth_out, ld_reg_f(src + 1)});
    }
    if (alpha_value && !options.alpha_always) {
        // The alpha test: function from NVN's compare enum minus one (0 never .. 7 always).
        const u32 function = render_param(0);
        const u32 reference = bits_to_f(render_param(1));
        const u32 test_label = m.new_id(), merge_label = m.new_id(), not_always = ine(function, cu(7));
        m.selection_merge(merge_label);
        m.branch_conditional(not_always, test_label, merge_label);
        m.label(test_label);
        auto cmp = [&](spv::Op op) { return m.op(op, t_bool, {alpha_value, reference}); };
        u32 pass = c_false;  // function 0: never
        pass = selb(ieq(function, cu(1)), cmp(spv::Op::OpFOrdLessThan), pass);
        pass = selb(ieq(function, cu(2)), cmp(spv::Op::OpFOrdEqual), pass);
        pass = selb(ieq(function, cu(3)), cmp(spv::Op::OpFOrdLessThanEqual), pass);
        pass = selb(ieq(function, cu(4)), cmp(spv::Op::OpFOrdGreaterThan), pass);
        pass = selb(ieq(function, cu(5)), cmp(spv::Op::OpFUnordNotEqual), pass);
        pass = selb(ieq(function, cu(6)), cmp(spv::Op::OpFOrdGreaterThanEqual), pass);
        const u32 kill_label = m.new_id(), inner_merge = m.new_id();
        m.selection_merge(inner_merge);
        m.branch_conditional(pass, inner_merge, kill_label);
        m.label(kill_label);
        m.op_void(spv::Op::OpDemoteToHelperInvocation, {});
        m.branch(inner_merge);
        m.label(inner_merge);
        m.branch(merge_label);
        m.label(merge_label);
        m.capability(spv::Capability::DemoteToHelperInvocation);
    }
}

}  // namespace ttyd
