// Tessellation: the translation of a tessellation evaluation stage's own instructions (ISBERD, the invocation info, ALD of an input vertex and of the domain location) and the
// pass-through tessellation control stage the runtime puts before it (shader_translate.h, DESIGN.txt section 4 step 4 M4).
//
// What Maxwell does: a tessellation evaluation invocation is one point of the patch's domain. Its program reads gl_TessCoord with ALD [0x2f0, 0x2f4] and the output flag, the
// lane as the vertex; it reads input vertex v of the patch with an ALD whose vertex register holds a handle, which ISBERD makes from a vertex number, the vertex number being
// the invocation info's (S2R 0x1d) patch slot times its vertex count plus v. The facts (the register, its bytes, the ISBERD and ALD flags) are from Mesa's NAK (MIT: sm50.rs,
// nak_nir_lower_vtg_io.c) and from the game's own two stages. Nothing is copied from either: this is the translation of that behaviour into Vulkan's.

#include <GLSL.std.450.h>

#include <algorithm>
#include <bit>
#include <format>
#include <set>

#include "graphics/shader_translate.h"
#include "graphics/shader_translate_internal.h"

namespace ttyd {

u32 Tx::patch_vertices_value() { return builtin_u32(spv::BuiltIn::PatchVertices, patch_vertices_in); }

// The per-vertex input of a generic location: vec4 [32] (gl_MaxPatchVertices, the largest patch).
u32 Tx::tess_in_var(u32 location) {
    if (const auto it = tess_in.find(location); it != tess_in.end()) return it->second;
    const u32 array = m.type_array(t_v4f32, cu(32));
    const u32 var = m.global_variable(m.type_pointer(spv::StorageClass::Input, array), spv::StorageClass::Input);
    m.decorate(var, spv::Decoration::Location, {location});
    interface_ids.push_back(var);
    tess_in[location] = var;
    return var;
}

// ALD of a tessellation evaluation stage: one 32-bit word. `vertex_register` is the register in bits 39..46 of the instruction (RZ: none); `patch` and `output` are the flags in
// bits 31 and 32.
u32 Tx::tess_input_component(u32 address, u32 vertex_register, bool patch, bool output) {
    if (patch) {
        note_unsupported("ALD of a per-patch attribute (tessellation levels, patch outputs of the control stage) in a tessellation evaluation stage");
        return c0;
    }
    const Attr a = classify_attribute(address);
    if (output) {
        // the location in the domain: x and y (z of a triangle is the code's own 1 - x - y)
        if (a.kind != Attr::TessCoord) {
            note_unsupported(std::format("ALD [0x{:x}] with the output flag in a tessellation evaluation stage", address));
            return c0;
        }
        if (!tess_coord_in) {
            if (!t_v3f32) t_v3f32 = m.type_vector(t_f32, 3);
            tess_coord_in = m.global_variable(m.type_pointer(spv::StorageClass::Input, t_v3f32), spv::StorageClass::Input);
            m.decorate(tess_coord_in, spv::Decoration::BuiltIn, {static_cast<u32>(spv::BuiltIn::TessCoord)});
            interface_ids.push_back(tess_coord_in);
        }
        const u32 ptr = m.op(spv::Op::OpAccessChain, m.type_pointer(spv::StorageClass::Input, t_f32), {tess_coord_in, cu(a.component)});
        return f_to_bits(m.op(spv::Op::OpLoad, t_f32, {ptr}));
    }
    if (a.kind != Attr::Generic || vertex_register >= kMxRZ) {
        note_unsupported(std::format("ALD [0x{:x}] of an input vertex that is not a generic attribute read through a vertex register", address));
        return c0;
    }
    if (!handle_regs[vertex_register]) {
        note_unsupported("ALD with a vertex register that no ISBERD wrote");
        return c0;
    }
    ShaderInterface& iface = result.iface;
    auto it = std::find_if(iface.inputs.begin(), iface.inputs.end(), [&](const ShaderAttribute& x) { return x.location == a.location; });
    if (it == iface.inputs.end()) {
        iface.inputs.push_back({a.location, 0, 0});
        it = iface.inputs.end() - 1;
    }
    it->component_mask |= 1u << a.component;
    reading_handle = true;
    const u32 vertex = ld_reg(vertex_register);
    reading_handle = false;
    // A vertex number at or past gl_PatchVerticesIn (0x80000000 is the code's "no such vertex") reads 0; the array index is kept inside the declared 32.
    const u32 valid = ult(vertex, patch_vertices_value());
    const u32 index = m.ext(glsl, GLSLstd450UMin, t_u32, {vertex, cu(31)});
    const u32 ptr = m.op(spv::Op::OpAccessChain, m.type_pointer(spv::StorageClass::Input, t_f32), {tess_in_var(a.location), index, cu(a.component)});
    return sel(valid, f_to_bits(m.op(spv::Op::OpLoad, t_f32, {ptr})), c0);
}

// ISBERD Rd, Ra: the handle of input vertex Ra (here the vertex number itself; see shader_translate_internal.h).
bool Tx::op_isberd(const MxInst& i) {
    if (stage.kind != ShaderKind::TessEval) {
        note_unsupported("ISBERD outside a tessellation evaluation stage");
        return true;
    }
    if (!bits_ok(i, 0)) return true;
    const u32 number = ld_reg(i.ra());
    next_write_is_handle = true;
    st_reg(i.rd(), number);
    next_write_is_handle = false;
    return true;
}

// The domain. The files carry no tessellation state: the domain, the spacing and the winding of a draw come from the method words the driver sets when a program is bound, and
// the two stages the game has say nothing of them in their program headers. What the code does show: a triangle's third coordinate is not an input of the hardware, the stage
// computes it as 1 - x - y of the two it reads (the sum of the two registers an ALD of 0x2f0 and 0x2f4 loaded, then a FADD of 1.0 to it). A stage that does that is a triangle
// domain; any other stage is declined (0), not guessed at. The spacing (equal) and the winding (counter-clockwise) are GLSL's defaults.
u32 Tx::infer_tess_domain() {
    std::set<u32> x_regs, y_regs, sums;
    for (const MxInst& i : stage.code.insts) {
        if (!i.known() || i.op != MxOp::ALD || mx_bits(i.word, 31, 1) != 0 || mx_bits(i.word, 32, 1) == 0) continue;
        const u32 words = static_cast<u32>(mx_bits(i.word, 47, 2)) + 1, address = static_cast<u32>(mx_bits(i.word, 20, 10));
        for (u32 w = 0; w < words; ++w) {
            if (address + 4 * w == 0x2f0) x_regs.insert(i.rd() + w);
            if (address + 4 * w == 0x2f4) y_regs.insert(i.rd() + w);
        }
    }
    for (const MxInst& i : stage.code.insts)
        if (i.known() && i.op == MxOp::FADD && i.form == MxForm::Reg && ((x_regs.count(i.ra()) && y_regs.count(i.rb())) || (y_regs.count(i.ra()) && x_regs.count(i.rb())))) sums.insert(i.rd());
    for (const MxInst& i : stage.code.insts)
        if (i.known() && i.op == MxOp::FADD && i.form == MxForm::Imm && sums.count(i.ra()) && (i.imm20_float_bits() & 0x7FFFFFFFu) == 0x3F800000u) return 1;
    return 0;
}

// ---- the pass-through tessellation control stage ------------------------------------------------------------------------------------------------------------

// A control stage for a draw whose program has only a tessellation evaluation stage (the NVN draw of a patch list with no control stage in the program): the patch goes through as it
// is, every generic per-vertex location in `location_mask`, and the tessellation levels, which the missing stage would have set, come from the push constants (bytes 64 to 87: outer
// levels 0 to 3, then inner levels 0 and 1; the draw fills them from the NVN state, whose defaults a draw that never sets them uses).
std::vector<u32> shader_passthrough_tess_control(u32 patch_vertices, u32 location_mask) {
    SpvModule m;
    m.capability(spv::Capability::Shader);
    m.capability(spv::Capability::Tessellation);
    m.memory_model(spv::AddressingModel::Logical, spv::MemoryModel::GLSL450);
    const u32 t_void = m.type_void(), t_u32 = m.u32_type(), t_f32 = m.f32_type(), t_v4 = m.type_vector(t_f32, 4);
    auto cu = [&](u32 v) { return m.constant_u32(v); };
    std::vector<u32> interface_ids;
    const u32 invocation = m.global_variable(m.type_pointer(spv::StorageClass::Input, t_u32), spv::StorageClass::Input);
    m.decorate(invocation, spv::Decoration::BuiltIn, {static_cast<u32>(spv::BuiltIn::InvocationId)});
    interface_ids.push_back(invocation);
    const u32 outer_array = m.type_array(t_f32, cu(4)), inner_array = m.type_array(t_f32, cu(2));
    const u32 outer = m.global_variable(m.type_pointer(spv::StorageClass::Output, outer_array), spv::StorageClass::Output);
    const u32 inner = m.global_variable(m.type_pointer(spv::StorageClass::Output, inner_array), spv::StorageClass::Output);
    m.decorate(outer, spv::Decoration::BuiltIn, {static_cast<u32>(spv::BuiltIn::TessLevelOuter)});
    m.decorate(outer, spv::Decoration::Patch);
    m.decorate(inner, spv::Decoration::BuiltIn, {static_cast<u32>(spv::BuiltIn::TessLevelInner)});
    m.decorate(inner, spv::Decoration::Patch);
    interface_ids.push_back(outer);
    interface_ids.push_back(inner);
    const u32 levels = m.type_struct({t_f32, t_f32, t_f32, t_f32, t_f32, t_f32});
    m.decorate(levels, spv::Decoration::Block);
    for (u32 i = 0; i < 6; ++i) m.member_decorate(levels, i, spv::Decoration::Offset, {64 + 4 * i});
    const u32 push = m.global_variable(m.type_pointer(spv::StorageClass::PushConstant, levels), spv::StorageClass::PushConstant);
    interface_ids.push_back(push);
    struct Pair {
        u32 in, out;
    };
    std::vector<Pair> pairs;
    for (u32 location = 0; location < 32; ++location) {
        if (!(location_mask & (1u << location))) continue;
        const u32 in_array = m.type_array(t_v4, cu(32)), out_array = m.type_array(t_v4, cu(patch_vertices));
        Pair p;
        p.in = m.global_variable(m.type_pointer(spv::StorageClass::Input, in_array), spv::StorageClass::Input);
        p.out = m.global_variable(m.type_pointer(spv::StorageClass::Output, out_array), spv::StorageClass::Output);
        m.decorate(p.in, spv::Decoration::Location, {location});
        m.decorate(p.out, spv::Decoration::Location, {location});
        interface_ids.push_back(p.in);
        interface_ids.push_back(p.out);
        pairs.push_back(p);
    }
    const u32 void_fn = m.type_function(t_void, {});
    const u32 main_fn = m.begin_function(t_void, void_fn);
    const u32 id = m.op(spv::Op::OpLoad, t_u32, {invocation});
    for (const Pair& p : pairs) {
        const u32 from = m.op(spv::Op::OpAccessChain, m.type_pointer(spv::StorageClass::Input, t_v4), {p.in, id});
        const u32 to = m.op(spv::Op::OpAccessChain, m.type_pointer(spv::StorageClass::Output, t_v4), {p.out, id});
        m.op_void(spv::Op::OpStore, {to, m.op(spv::Op::OpLoad, t_v4, {from})});
    }
    // the patch's levels are set by its first invocation
    const u32 is_first = m.op(spv::Op::OpIEqual, m.type_bool(), {id, cu(0)});
    const u32 then_label = m.new_id(), merge = m.new_id();
    m.selection_merge(merge);
    m.branch_conditional(is_first, then_label, merge);
    m.label(then_label);
    for (u32 i = 0; i < 6; ++i) {
        const u32 value = m.op(spv::Op::OpLoad, t_f32, {m.op(spv::Op::OpAccessChain, m.type_pointer(spv::StorageClass::PushConstant, t_f32), {push, cu(i)})});
        const u32 target = m.op(spv::Op::OpAccessChain, m.type_pointer(spv::StorageClass::Output, t_f32), {i < 4 ? outer : inner, cu(i < 4 ? i : i - 4)});
        m.op_void(spv::Op::OpStore, {target, value});
    }
    m.branch(merge);
    m.label(merge);
    m.ret();
    m.end_function();
    m.entry_point(spv::ExecutionModel::TessellationControl, main_fn, "main", interface_ids);
    m.execution_mode(main_fn, spv::ExecutionMode::OutputVertices, {patch_vertices});
    return m.finish();
}

}  // namespace ttyd
