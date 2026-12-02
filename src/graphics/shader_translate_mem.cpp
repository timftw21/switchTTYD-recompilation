// The translator's memory, texture, surface, warp, compute and video instructions (shader_translate.h, DESIGN.txt section 4 step 4 M3b): everything that is not arithmetic
// (shader_translate_alu.cpp) and not control flow or stage I/O (shader_translate.cpp, shader_translate_flow.cpp).
//
// The bit layouts are those of the public Maxwell instruction tables (envytools' gm107 disassembler, MIT) and of Ryujinx's shader decoder (MIT), checked against the game's own
// words with `shader --survey` (which bits and values the 10,675 stages use); an instruction with a bit set that its handler does not model is recorded as unsupported
// (Tx::bits_ok), never translated as if the bit were clear. Each handler's comment says what it takes from where and which of its forms the game uses.

#include <GLSL.std.450.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <format>

#include "graphics/shader_translate_internal.h"

namespace ttyd {

namespace {

constexpr u64 bit(unsigned n) { return n >= 64 ? 0 : u64{1} << n; }
constexpr u64 span(unsigned lo, unsigned n) { return ((u64{1} << n) - 1) << lo; }
bool flag(const MxInst& i, unsigned n) { return n < 64 && mx_bits(i.word, n, 1) != 0; }
u32 field(const MxInst& i, unsigned lo, unsigned n) { return static_cast<u32>(mx_bits(i.word, lo, n)); }

// The descriptor arrays of set 0 by dimension index.
enum Dim : u32 { D1, D2, D2A, D3, DC, DCA };

}  // namespace

// ---- types ------------------------------------------------------------------------------------------------------------------------------------------

u32 Tx::mix(u32 a, u32 b) {
    u32 x = xor_(a, imul(b, cu(0x85EBCA6Bu)));
    x = xor_(x, shr(x, cu(15)));
    x = imul(x, cu(0xC2B2AE35u));
    return xor_(x, shr(x, cu(13)));
}

u32 Tx::builtin_uvec3(spv::BuiltIn which, u32& cache) {
    const u32 v3 = m.type_vector(t_u32, 3);
    if (!cache) {
        cache = m.global_variable(m.type_pointer(spv::StorageClass::Input, v3), spv::StorageClass::Input);
        m.decorate(cache, spv::Decoration::BuiltIn, {static_cast<u32>(which)});
        interface_ids.push_back(cache);
    }
    return m.op(spv::Op::OpLoad, v3, {cache});
}

u32 Tx::builtin_u32(spv::BuiltIn which, u32& cache) {
    if (!cache) {
        cache = m.global_variable(m.type_pointer(spv::StorageClass::Input, t_u32), spv::StorageClass::Input);
        m.decorate(cache, spv::Decoration::BuiltIn, {static_cast<u32>(which)});
        if (stage.kind == ShaderKind::Pixel) m.decorate(cache, spv::Decoration::Flat);  // an integer input of a fragment stage must be flat
        interface_ids.push_back(cache);
    }
    return m.op(spv::Op::OpLoad, t_u32, {cache});
}

void Tx::subgroup_capabilities(bool vote, bool shuffle) {
    m.capability(spv::Capability::GroupNonUniform);
    m.capability(spv::Capability::GroupNonUniformBallot);
    if (vote) m.capability(spv::Capability::GroupNonUniformVote);
    if (shuffle) m.capability(spv::Capability::GroupNonUniformShuffle);
}

u32 Tx::lane_id() {
    subgroup_capabilities(false, false);
    return builtin_u32(spv::BuiltIn::SubgroupLocalInvocationId, lane_var);
}

u32 Tx::image_type(u32 dim, int kind) {
    static const spv::Dim dims[6] = {spv::Dim::Dim1D, spv::Dim::Dim2D, spv::Dim::Dim2D, spv::Dim::Dim3D, spv::Dim::Cube, spv::Dim::Cube};
    static const u32 arrayed[6] = {0, 0, 1, 0, 0, 1};
    // Depth 2 (no indication): one declaration serves plain sampling and depth-compare sampling of the same descriptor. An integer texture is never a depth texture.
    if (kind != 0) return m.type_image(kind == 1 ? t_u32 : t_s32, dims[dim], 0, arrayed[dim], 0, 1, spv::ImageFormat::Unknown);
    return m.type_image(t_f32, dims[dim], 2, arrayed[dim], 0, 1, spv::ImageFormat::Unknown);
}

int Tx::texture_kind(u32 handle) {
    if (options.draw_formats) return active_texture_kind;
    if (!options.unsigned_textures && !options.signed_textures) return 0;
    const auto it = c2_static_offsets.find(handle);
    if (it == c2_static_offsets.end() || it->second < 0x20 || it->second >= 0x120 || (it->second - 0x20) % 8 != 0) return 0;
    const u32 slot = (it->second - 0x20) / 8;
    if ((options.unsigned_textures >> slot) & 1) return 1;
    if ((options.signed_textures >> slot) & 1) return 2;
    return 0;
}

// A texture handle's image of descriptor array `dim`: the index is the handle's texture id (low 20 bits), non-uniform (it differs between invocations). The image's sampled type
// is the texture's (texture_kind): an integer texture is read through a second variable on the same binding.
u32 Tx::image_of(u32 dim, u32 handle) {
    const int kind = texture_kind(handle);
    u32& var = kind == 0 ? sampled_var[dim] : sampled_int_var[kind - 1][dim];
    if (!var) {
        const u32 array = m.type_runtime_array(image_type(dim, kind));
        var = m.global_variable(m.type_pointer(spv::StorageClass::UniformConstant, array), spv::StorageClass::UniformConstant);
        m.decorate(var, spv::Decoration::DescriptorSet, {0});
        m.decorate(var, spv::Decoration::Binding, {dim});
        interface_ids.push_back(var);
        m.capability(spv::Capability::RuntimeDescriptorArray);
        m.capability(spv::Capability::ShaderNonUniform);
        m.capability(spv::Capability::SampledImageArrayDynamicIndexing);
        m.capability(spv::Capability::SampledImageArrayNonUniformIndexing);
        if (dim == D1) m.capability(spv::Capability::Sampled1D);
        if (dim == DCA) m.capability(spv::Capability::SampledCubeArray);
    }
    u32 index = and_(handle, cu(0xFFFFF));
    if (!c2_static_ids.contains(handle)) {  // a handle from a register, from memory or from bank 2 at a register offset: the runtime never checked it
        ++result.iface.untrusted_texture_sites;
        index = clamp_index(index, kSampledArrayCount - 1, 1);
    }
    m.decorate(index, spv::Decoration::NonUniform);
    const u32 image = image_type(dim, kind);
    const u32 chain = m.op(spv::Op::OpAccessChain, m.type_pointer(spv::StorageClass::UniformConstant, image), {var, index});
    m.decorate(chain, spv::Decoration::NonUniform);
    const u32 loaded = m.op(spv::Op::OpLoad, image, {chain});
    m.decorate(loaded, spv::Decoration::NonUniform);
    return loaded;
}

u32 Tx::sampled_image_of(u32 dim, u32 handle) {
    const u32 image = image_of(dim, handle);
    if (!sampler_var) {
        const u32 array = m.type_runtime_array(m.type_sampler());
        sampler_var = m.global_variable(m.type_pointer(spv::StorageClass::UniformConstant, array), spv::StorageClass::UniformConstant);
        m.decorate(sampler_var, spv::Decoration::DescriptorSet, {0});
        m.decorate(sampler_var, spv::Decoration::Binding, {6});
        interface_ids.push_back(sampler_var);
    }
    const u32 index = shr(handle, cu(20));
    m.decorate(index, spv::Decoration::NonUniform);
    const u32 chain = m.op(spv::Op::OpAccessChain, m.type_pointer(spv::StorageClass::UniformConstant, m.type_sampler()), {sampler_var, index});
    m.decorate(chain, spv::Decoration::NonUniform);
    const u32 sampler = m.op(spv::Op::OpLoad, m.type_sampler(), {chain});
    m.decorate(sampler, spv::Decoration::NonUniform);
    const u32 combined = m.op(spv::Op::OpSampledImage, m.type_sampled_image(image_type(dim, texture_kind(handle))), {image, sampler});
    m.decorate(combined, spv::Decoration::NonUniform);
    return combined;
}

// An image handle's storage image of array `dim`: the index is the handle's image id (low 20 bits). A handle that is not a bank-2 word the runtime wrote at a constant offset (a register:
// SUST's register form) is untrusted, and an id at or past the array's reserved last element is sent there (a null descriptor: the write goes nowhere).
u32 Tx::storage_image_of(u32 dim, u32 handle) {
    u32 image_id = and_(handle, cu(0xFFFFF));
    if (!c2_static_ids.contains(handle)) {
        ++result.iface.untrusted_texture_sites;
        image_id = clamp_index(image_id, kStorageArrayCount - 1, 2);
    }
    static const spv::Dim dims[5] = {spv::Dim::Dim1D, spv::Dim::Dim2D, spv::Dim::Dim2D, spv::Dim::Dim3D, spv::Dim::Dim2D};
    static const u32 arrayed[5] = {0, 0, 1, 0, 1};
    const u32 image = m.type_image(t_f32, dims[dim], 0, arrayed[dim], 0, 2, spv::ImageFormat::Unknown);
    if (!storage_var[dim]) {
        const u32 array = m.type_runtime_array(image);
        storage_var[dim] = m.global_variable(m.type_pointer(spv::StorageClass::UniformConstant, array), spv::StorageClass::UniformConstant);
        m.decorate(storage_var[dim], spv::Decoration::DescriptorSet, {0});
        m.decorate(storage_var[dim], spv::Decoration::Binding, {7 + dim});
        interface_ids.push_back(storage_var[dim]);
        m.capability(spv::Capability::RuntimeDescriptorArray);
        m.capability(spv::Capability::ShaderNonUniform);
        m.capability(spv::Capability::StorageImageArrayDynamicIndexing);
        m.capability(spv::Capability::StorageImageArrayNonUniformIndexing);
        m.capability(spv::Capability::StorageImageWriteWithoutFormat);
        m.capability(spv::Capability::StorageImageReadWithoutFormat);
        if (dim == D1) m.capability(spv::Capability::Image1D);
    }
    m.decorate(image_id, spv::Decoration::NonUniform);
    const u32 chain = m.op(spv::Op::OpAccessChain, m.type_pointer(spv::StorageClass::UniformConstant, image), {storage_var[dim], image_id});
    m.decorate(chain, spv::Decoration::NonUniform);
    const u32 loaded = m.op(spv::Op::OpLoad, image, {chain});
    m.decorate(loaded, spv::Decoration::NonUniform);
    return loaded;
}

// A 64-bit device address (the 64-bit register pair of an LDG or STG, plus a signed offset) as a pointer to a word of physical storage buffer memory.
u32 Tx::global_pointer(u32 address64) {
    m.capability(spv::Capability::PhysicalStorageBufferAddresses);
    m.memory_model(spv::AddressingModel::PhysicalStorageBuffer64, spv::MemoryModel::GLSL450);
    if (!p_phys_u32) p_phys_u32 = m.type_pointer(spv::StorageClass::PhysicalStorageBuffer, t_u32);
    return m.op(spv::Op::OpConvertUToPtr, p_phys_u32, {address64});
}

// ---- local and shared memory ----------------------------------------------------------------------------------------------------------------------

namespace {

// The byte size of the local memory a stage needs: the program header's own figure for a graphics stage; for a compute stage (no header) the highest static offset of its
// LDL and STL words, rounded up, plus room for register-indexed accesses (a clamp keeps those inside).
u32 local_bytes(const ShaderStage& stage) {
    u32 bytes = stage.has_sph ? stage.sph.local_memory_low + stage.sph.local_memory_high : 0;
    u32 highest = 0;
    for (const MxInst& i : stage.code.insts)
        if (i.known() && (i.op == MxOp::LDL || i.op == MxOp::STL)) highest = std::max(highest, static_cast<u32>(mx_bits(i.word, 20, 24)) + 16);
    return std::max({bytes, highest, 64u});
}

}  // namespace

u32 Tx::local_ptr(u32 byte_address) {
    if (!local_var) {
        local_words = (local_bytes(stage) + 3) / 4;
        const u32 array = m.type_array(t_u32, cu(local_words));
        local_var = m.local_variable(m.type_pointer(spv::StorageClass::Function, array));
    }
    const u32 index = m.ext(glsl, GLSLstd450UMin, t_u32, {shr(byte_address, c2), cu(local_words - 1)});
    return m.op(spv::Op::OpAccessChain, p_func_u32, {local_var, index});
}

u32 Tx::shared_ptr(u32 byte_address) {
    if (!shared_var) {
        // The size of the workgroup's shared memory is not in the program (the control sections are all alike and a compute blob has no header): a specialization constant,
        // id 3, in bytes divided by four; 8192 words (32 KiB, what Vulkan guarantees) by default. The check tools use a fixed 1024.
        shared_words = options.alu_test ? cu(1024) : m.spec_constant_u32(8192, 3);
        const u32 array = m.type_array(t_u32, shared_words);
        shared_var = m.global_variable(m.type_pointer(spv::StorageClass::Workgroup, array), spv::StorageClass::Workgroup);
        interface_ids.push_back(shared_var);
    }
    const u32 last = isub(shared_words, c1);
    const u32 index = m.ext(glsl, GLSLstd450UMin, t_u32, {shr(byte_address, c2), last});
    return m.op(spv::Op::OpAccessChain, m.type_pointer(spv::StorageClass::Workgroup, t_u32), {shared_var, index});
}

namespace {

u32 as64(Tx& t, u32 v32) {
    t.m.capability(spv::Capability::Int64);
    if (!t.t_u64) t.t_u64 = t.m.type_int(64, false);
    return t.m.op(spv::Op::OpUConvert, t.t_u64, {v32});
}

// The address of an LDG or STG: the register pair at Ra (a 64-bit address when E is set, else a 32-bit one) plus the signed 24-bit offset and `extra` bytes.
u32 global_address(Tx& t, const MxInst& i, u32 extra) {
    const bool extended = flag(i, 45);
    const u32 ra = i.ra();
    u32 lo = t.ld_reg(ra), hi = extended && ra != kMxRZ ? t.ld_reg(ra + 1) : t.c0;
    u32 address = t.m.op(spv::Op::OpBitwiseOr, t.t_u64, {as64(t, lo), t.m.op(spv::Op::OpShiftLeftLogical, t.t_u64, {as64(t, hi), t.cu(32)})});
    const s32 offset = static_cast<s32>(mx_sbits(i.word, 20, 24)) + static_cast<s32>(extra);
    const u32 wide_offset = t.m.op(spv::Op::OpSConvert, t.t_u64, {t.m.constant_s32(offset)});
    address = t.m.op(spv::Op::OpIAdd, t.t_u64, {address, wide_offset});
    return address;
}

// Words of a load or store by its size field (48..50): 4 b32, 5 b64, 6 and 7 b128. Anything narrower is a partial word and is not built (the game has none).
u32 size_words(Tx& t, const MxInst& i) {
    switch (field(i, 48, 3)) {
        case 4: return 1;
        case 5: return 2;
        case 6:
        case 7: return 4;
        default: t.note_unsupported(std::format("{} of a size below 32 bits", shader_op_name(i))); return 0;
    }
}

}  // namespace

// ---- the instructions -----------------------------------------------------------------------------------------------------------------------------

namespace {

// ---- global memory: LDG, STG -----------------------------------------------------------------------------------------------------------------------

// A load that must not run when the instruction's guard is false (the address may be invalid then): through a local variable and a guarded region.
template <class Load>
u32 guarded_value(Tx& t, Load load) {
    if (!t.inst->predicated()) return load();
    const u32 var = t.m.local_variable(t.p_func_u32, t.c0);
    t.begin_guarded();
    t.m.op_void(spv::Op::OpStore, {var, load()});
    t.end_guarded();
    return t.m.op(spv::Op::OpLoad, t.t_u32, {var});
}

void op_ldg(Tx& t, const MxInst& i) {
    // LDG.E.<size> Rd, [Ra + imm24]: cache op 46..47, E 45 (64-bit address), size 48..50. The game's words all have E set and sizes 32, 64 and 128 bits.
    if (!t.bits_ok(i, span(20, 24) | span(45, 6))) return;
    const u32 words = size_words(t, i);
    if (!words) return;
    if (t.options.hang_guard) {  // the global memory guard (Tx::guard_global_ok): the check and the loads in one region, for the invocations whose guard holds
        u32 vars[4];
        for (u32 w = 0; w < words; ++w) vars[w] = t.m.local_variable(t.p_func_u32, t.c0);
        t.begin_guarded();
        const u32 ok = t.guard_global_ok(global_address(t, i, 0), 4 * words, 1, static_cast<u32>(i.offset) + t.stage.code_start);
        const u32 load_label = t.m.new_id(), merge = t.m.new_id();
        t.m.selection_merge(merge);
        t.m.branch_conditional(ok, load_label, merge);
        t.m.label(load_label);
        for (u32 w = 0; w < words; ++w)
            t.m.op_void(spv::Op::OpStore, {vars[w], t.m.op(spv::Op::OpLoad, t.t_u32, {t.global_pointer(global_address(t, i, 4 * w)), static_cast<u32>(spv::MemoryAccessMask::Aligned), 4})});
        t.m.branch(merge);
        t.m.label(merge);
        t.end_guarded();
        for (u32 w = 0; w < words; ++w) t.st_reg(i.rd() == kMxRZ ? kMxRZ : i.rd() + w, t.m.op(spv::Op::OpLoad, t.t_u32, {vars[w]}));
        return;
    }
    // Every word is loaded before any destination register is written: the destination may be the address pair (LDG.E.64 R2, [R2]), and a word written first would be read back as the
    // address of the next (the plain translation of M3b and M4 wrote word w before it computed word w + 1: a wild address, found by the 248 fault). The guarded path above has always
    // loaded into temporaries first.
    u32 values[4];
    for (u32 w = 0; w < words; ++w) {
        values[w] = guarded_value(t, [&] {
            const u32 pointer = t.global_pointer(global_address(t, i, 4 * w));
            return t.m.op(spv::Op::OpLoad, t.t_u32, {pointer, static_cast<u32>(spv::MemoryAccessMask::Aligned), 4});
        });
        if (t.options.sequential_writes) t.st_reg(i.rd() == kMxRZ ? kMxRZ : i.rd() + w, values[w]);  // the translation before M4e (a diagnostic)
    }
    if (!t.options.sequential_writes)
        for (u32 w = 0; w < words; ++w) t.st_reg(i.rd() == kMxRZ ? kMxRZ : i.rd() + w, values[w]);
}

void op_stg(Tx& t, const MxInst& i) {
    // STG.E.<size> [Ra + imm24], Rd: the data registers start at Rd (bits 0..7).
    if (!t.bits_ok(i, span(20, 24) | span(45, 6))) return;
    const u32 words = size_words(t, i);
    if (!words) return;
    t.begin_guarded();
    if (t.options.hang_guard) {  // the global memory guard: a store whose address is in no pool is not made
        const u32 ok = t.guard_global_ok(global_address(t, i, 0), 4 * words, 2, static_cast<u32>(i.offset) + t.stage.code_start);
        const u32 store_label = t.m.new_id(), merge = t.m.new_id();
        t.m.selection_merge(merge);
        t.m.branch_conditional(ok, store_label, merge);
        t.m.label(store_label);
        for (u32 w = 0; w < words; ++w)
            t.m.op_void(spv::Op::OpStore, {t.global_pointer(global_address(t, i, 4 * w)), t.ld_reg(i.rd() == kMxRZ ? kMxRZ : i.rd() + w), static_cast<u32>(spv::MemoryAccessMask::Aligned), 4});
        t.m.branch(merge);
        t.m.label(merge);
        t.end_guarded();
        return;
    }
    for (u32 w = 0; w < words; ++w) {
        const u32 pointer = t.global_pointer(global_address(t, i, 4 * w));
        t.m.op_void(spv::Op::OpStore, {pointer, t.ld_reg(i.rd() == kMxRZ ? kMxRZ : i.rd() + w), static_cast<u32>(spv::MemoryAccessMask::Aligned), 4});
    }
    t.end_guarded();
}

// ---- local, shared memory ---------------------------------------------------------------------------------------------------------------------------

u32 byte_address_of(Tx& t, const MxInst& i, u32 extra) {
    const s32 offset = static_cast<s32>(mx_sbits(i.word, 20, 24)) + static_cast<s32>(extra);
    return t.iadd(t.ld_reg(i.ra()), t.cu(static_cast<u32>(offset)));
}

void op_local_or_shared(Tx& t, const MxInst& i) {
    // LDL/STL (local, cache op 44..45) and LDS/STS (shared; LDS has U at 44): Rd, [Ra + imm24], size 48..50 (32, 64 and 128 bits).
    const bool load = i.op == MxOp::LDL || i.op == MxOp::LDS;
    const bool shared = i.op == MxOp::LDS || i.op == MxOp::STS;
    if (!t.bits_ok(i, span(20, 24) | span(44, 2) | span(48, 3))) return;
    const u32 words = size_words(t, i);
    if (!words) return;
    if (shared && t.stage.kind != ShaderKind::Compute && !t.options.alu_test) {
        t.note_unsupported(std::format("{} outside a compute stage", shader_op_name(i)));
        return;
    }
    // A register base makes the access dynamic (the offset alone, from RZ, is a constant the stage's local size covers): an index past the array reads 0, and a store past it is not
    // made. (Before M4d the index was clamped to the last word, which could not fault and could overwrite that word.)
    const bool dynamic = i.ra() != kMxRZ;
    if (dynamic) ++(shared ? t.result.iface.dynamic_shared_sites : t.result.iface.dynamic_local_sites);
    if (!load) t.begin_guarded();
    u32 loaded[4] = {};  // a load reads every word before any destination register is written (the destination may be the address register)
    for (u32 w = 0; w < words; ++w) {
        const u32 address = byte_address_of(t, i, 4 * w);
        const u32 pointer = shared ? t.shared_ptr(address) : t.local_ptr(address);
        u32 ok = 0, word_index = 0, limit = 0;
        if (dynamic) {
            word_index = t.shr(address, t.c2);
            limit = shared ? t.shared_words : t.cu(t.local_words);
            ok = t.ult(word_index, limit);
            t.bounds_note(t.band(t.bnot(ok), t.guard()), load ? (shared ? 6 : 4) : (shared ? 7 : 5), word_index, limit);
        }
        if (load) {
            const u32 value = t.m.op(spv::Op::OpLoad, t.t_u32, {pointer});
            loaded[w] = dynamic ? t.sel(ok, value, t.c0) : value;
            if (t.options.sequential_writes) t.st_reg(i.rd() == kMxRZ ? kMxRZ : i.rd() + w, loaded[w]);  // the translation before M4e (a diagnostic)
        } else if (dynamic) {
            const u32 store_label = t.m.new_id(), merge = t.m.new_id();
            t.m.selection_merge(merge);
            t.m.branch_conditional(ok, store_label, merge);
            t.m.label(store_label);
            t.m.op_void(spv::Op::OpStore, {pointer, t.ld_reg(i.rd() == kMxRZ ? kMxRZ : i.rd() + w)});
            t.m.branch(merge);
            t.m.label(merge);
        } else {
            t.m.op_void(spv::Op::OpStore, {pointer, t.ld_reg(i.rd() == kMxRZ ? kMxRZ : i.rd() + w)});
        }
    }
    if (load && !t.options.sequential_writes)
        for (u32 w = 0; w < words; ++w) t.st_reg(i.rd() == kMxRZ ? kMxRZ : i.rd() + w, loaded[w]);
    if (!load) t.end_guarded();
}

void op_atoms(Tx& t, const MxInst& i) {
    // ATOMS.<op> Rd, [Ra + imm22 * 4], Rb: size 28..29 (0 u32, 1 s32), the byte offset is the signed 22-bit field at 30..51 times four, op 52..55 (0 add, 1 min, 2 max, 5 and,
    // 6 or, 7 xor, 8 exchange). Rd gets the old value. The game's words are u32 add, min and max.
    if (!t.bits_ok(i, span(20, 8) | span(28, 2) | span(30, 22) | span(52, 4))) return;
    if (t.stage.kind != ShaderKind::Compute && !t.options.alu_test) {
        t.note_unsupported("ATOMS outside a compute stage");
        return;
    }
    const u32 size = field(i, 28, 2), op = field(i, 52, 4);
    if (size > 1) {
        t.note_unsupported("ATOMS of 64 bits");
        return;
    }
    const s32 offset = static_cast<s32>(mx_sbits(i.word, 30, 22)) * 4;
    const u32 address = t.iadd(t.ld_reg(i.ra()), t.cu(static_cast<u32>(offset)));
    const u32 pointer = t.shared_ptr(address);
    const u32 value = t.ld_reg(i.rb());
    const u32 scope = t.cu(2), semantics = t.c0;  // Workgroup, relaxed
    spv::Op code;
    switch (op) {
        case 0: code = spv::Op::OpAtomicIAdd; break;
        case 1: code = size ? spv::Op::OpAtomicSMin : spv::Op::OpAtomicUMin; break;
        case 2: code = size ? spv::Op::OpAtomicSMax : spv::Op::OpAtomicUMax; break;
        case 5: code = spv::Op::OpAtomicAnd; break;
        case 6: code = spv::Op::OpAtomicOr; break;
        case 7: code = spv::Op::OpAtomicXor; break;
        case 8: code = spv::Op::OpAtomicExchange; break;
        default: t.note_unsupported(std::format("ATOMS operation {}", op)); return;
    }
    if (i.ra() != kMxRZ) {
        // a register base: an index past the shared array makes no atomic and the old value is 0 (bounds hardening); the atomic itself runs only for the invocations whose guard holds
        ++t.result.iface.dynamic_shared_sites;
        const u32 word_index = t.shr(address, t.c2), ok = t.ult(word_index, t.shared_words);
        t.bounds_note(t.band(t.bnot(ok), t.guard()), 8, word_index, t.shared_words);
        const u32 var = t.m.local_variable(t.p_func_u32, t.c0);
        t.begin_guarded();
        const u32 run_label = t.m.new_id(), merge = t.m.new_id();
        t.m.selection_merge(merge);
        t.m.branch_conditional(ok, run_label, merge);
        t.m.label(run_label);
        t.m.op_void(spv::Op::OpStore, {var, t.m.op(code, t.t_u32, {pointer, scope, semantics, value})});
        t.m.branch(merge);
        t.m.label(merge);
        t.end_guarded();
        t.st_reg(i.rd(), t.m.op(spv::Op::OpLoad, t.t_u32, {var}));
        return;
    }
    // A guarded atomic runs only for the invocations whose guard holds (the others must not touch the word); its result comes out of the guarded region through a variable.
    t.st_reg(i.rd(), guarded_value(t, [&] { return t.m.op(code, t.t_u32, {pointer, scope, semantics, value}); }));
}

// ---- barrier, system registers ----------------------------------------------------------------------------------------------------------------------

void op_bar(Tx& t, const MxInst& i) {
    // BAR.SYNC id: the id occupies bits 8..15 and the thread count occupies bits 20..31; bits 43 and 44 select immediate operands; bits 32 to 36 select the mode and the reduction,
    // 39..42 the predicate. The game's 2,074 words are all BAR.SYNC 0 with the predicate PT.
    if (!t.bits_ok(i, span(20, 12) | span(32, 5) | span(39, 6))) return;
    if (field(i, 32, 5) != 0 || field(i, 43, 2) != 3 || field(i, 39, 4) != kMxPT || field(i, 8, 8) != 0 || field(i, 20, 12) != 0) {
        t.note_unsupported("BAR other than BAR.SYNC 0 with an immediate id and no predicate");
        return;
    }
    if (t.stage.kind != ShaderKind::Compute && !t.options.alu_test) {
        t.note_unsupported("BAR outside a compute stage");
        return;
    }
    t.m.op_void(spv::Op::OpControlBarrier, {t.cu(2), t.cu(2), t.cu(0x108)});  // Workgroup scope, acquire and release of workgroup memory
}

}  // namespace

u32 Tx::exit_barriers(u32 count_to_end) {
    if (count_to_end == 0) return 0;
    ++result.iface.exit_barrier_sites;
    if (count_to_end == ~0u) {
        ++result.iface.exit_barrier_sites_unbalanced;
        return 0;
    }
    result.iface.exit_barriers_added += count_to_end;
    return count_to_end;
}

void Tx::emit_barriers(u32 count) {
    for (u32 k = 0; k < count; ++k) m.op_void(spv::Op::OpControlBarrier, {cu(2), cu(2), cu(0x108)});  // as op_bar
}

void Tx::leave_alive(u32 condition) {
    if (!alive_var) alive_var = m.local_variable(m.type_pointer(spv::StorageClass::Function, t_bool), c_true);
    ++result.iface.exit_barrier_sites;
    ++result.iface.exit_sites_kept_alive;
    m.op_void(spv::Op::OpStore, {alive_var, band(alive_value(), bnot(condition))});
}

u32 Tx::alive_value() { return alive_var ? m.op(spv::Op::OpLoad, t_bool, {alive_var}) : c_true; }

namespace {

void op_s2r(Tx& t, const MxInst& i) {
    // S2R Rd, SR: the register number in bits 20..27 (the names are those of the public tables): 0 lane id, 0x12 the y direction, 0x21 to 0x23 thread id x, y, z, 0x25 to
    // 0x27 workgroup id x, y, z, 0x39 the mask of the lanes below this one. 0x1d (invocation info) is the tessellation evaluation stage's.
    if (!t.bits_ok(i, span(20, 8))) return;
    const u32 sr = field(i, 20, 8);
    const bool compute = t.stage.kind == ShaderKind::Compute || t.options.alu_test;
    auto component = [&](spv::BuiltIn which, u32& cache, u32 c) { return t.m.op(spv::Op::OpCompositeExtract, t.t_u32, {t.builtin_uvec3(which, cache), c}); };
    u32 value = 0;
    if (sr == 0x12) {
        value = t.render_param(3);
    } else if (sr == 0x00) {
        value = t.lane_id();
    } else if (sr == 0x39) {
        t.subgroup_capabilities(false, false);
        const u32 v4 = t.m.type_vector(t.t_u32, 4);
        if (!t.lt_mask_var) {
            t.lt_mask_var = t.m.global_variable(t.m.type_pointer(spv::StorageClass::Input, v4), spv::StorageClass::Input);
            t.m.decorate(t.lt_mask_var, spv::Decoration::BuiltIn, {static_cast<u32>(spv::BuiltIn::SubgroupLtMask)});
            if (t.stage.kind == ShaderKind::Pixel) t.m.decorate(t.lt_mask_var, spv::Decoration::Flat);
            t.interface_ids.push_back(t.lt_mask_var);
        }
        value = t.m.op(spv::Op::OpCompositeExtract, t.t_u32, {t.m.op(spv::Op::OpLoad, v4, {t.lt_mask_var}), 0});
    } else if (sr == 0x1d && t.stage.kind == ShaderKind::TessEval) {
        // The invocation info: byte 0 is the patch slot of the invocation in its warp (0: here one invocation is one point of one patch), byte 2 is gl_PatchVerticesIn.
        value = t.shl(t.patch_vertices_value(), t.cu(16));
    } else if (compute && sr >= 0x21 && sr <= 0x23) {
        value = component(spv::BuiltIn::LocalInvocationId, t.local_id_var, sr - 0x21);
    } else if (compute && sr >= 0x25 && sr <= 0x27) {
        value = component(spv::BuiltIn::WorkgroupId, t.workgroup_id_var, sr - 0x25);
    } else {
        t.note_unsupported(std::format("S2R SR 0x{:02x}", sr));
        return;
    }
    t.st_reg(i.rd(), value);
}

// ---- warp operations: SHFL, VOTE, FSWZADD -----------------------------------------------------------------------------------------------------------------

void op_shfl(Tx& t, const MxInst& i) {
    // SHFL.<mode> Pd, Rd, Ra, b, c: mode 30..31 (0 idx, 1 up, 2 down, 3 bfly); b is the lane or delta, an immediate (5 bits at 20) when bit 28 is set, else Rb; c packs the clamp
    // (bits 0..4) and the segment mask (bits 8..12), an immediate (13 bits at 34) when bit 29 is set, else Rc (39..46); Pd 48..50 says the source lane was inside the window.
    // As in the public definition of the operation: j = the source lane by the mode, valid when j <= maxLane (j >= maxLane for up), and an invalid lane gives the own value.
    if (!t.bits_ok(i, span(20, 8) | span(28, 4) | span(34, 13) | span(48, 3))) return;
    const u32 mode = field(i, 30, 2);
    u32 b = flag(i, 28) ? t.cu(field(i, 20, 5)) : t.ld_reg(i.rb());
    u32 c = flag(i, 29) ? t.cu(field(i, 34, 13)) : t.ld_reg(i.rc());
    if (flag(i, 28) && (field(i, 25, 3) != 0)) {  // bits 25..27 are not part of a 5-bit immediate
        t.note_unsupported("SHFL with bits set above its 5-bit lane immediate");
        return;
    }
    t.subgroup_capabilities(false, true);
    t.result.iface.subgroup_ops = true;
    // A guarded SHFL is executed by the lanes whose guard holds, and only they are active in it (Maxwell's predicated-off lanes are not part of the instruction): the operation
    // sits in a real branch, so the subgroup operation sees just those lanes. A source lane outside the active set gives an undefined value, as the architecture says.
    t.begin_guarded();
    const u32 lane = t.lane_id();
    const u32 bval = t.and_(b, t.cu(31)), cval = t.and_(c, t.cu(31)), segmask = t.and_(t.shr(c, t.cu(8)), t.cu(31));
    const u32 not_seg = t.and_(t.not_(segmask), t.cu(31));
    const u32 max_lane = t.or_(t.and_(lane, segmask), t.and_(cval, not_seg)), min_lane = t.and_(lane, segmask);
    u32 j, valid;
    switch (mode) {
        case 0: j = t.or_(min_lane, t.and_(bval, not_seg)); valid = t.m.op(spv::Op::OpSLessThanEqual, t.t_bool, {t.as_s(j), t.as_s(max_lane)}); break;
        case 1: j = t.isub(lane, bval); valid = t.m.op(spv::Op::OpSGreaterThanEqual, t.t_bool, {t.as_s(j), t.as_s(max_lane)}); break;
        case 2: j = t.iadd(lane, bval); valid = t.m.op(spv::Op::OpSLessThanEqual, t.t_bool, {t.as_s(j), t.as_s(max_lane)}); break;
        default: j = t.xor_(lane, bval); valid = t.m.op(spv::Op::OpSLessThanEqual, t.t_bool, {t.as_s(j), t.as_s(max_lane)}); break;
    }
    const u32 source = t.sel(valid, t.and_(j, t.cu(31)), lane);
    const u32 shuffled = t.m.op(spv::Op::OpGroupNonUniformShuffle, t.t_u32, {t.cu(3), t.ld_reg(i.ra()), source});  // Subgroup scope
    t.st_reg(i.rd(), shuffled);
    t.st_pred(field(i, 48, 3), valid);
    t.end_guarded();
}

void op_vote(Tx& t, const MxInst& i) {
    // VOTE.<all|any|eq> Pd, Rd, Ps: the source predicate 39..41 (negate 42), the mode 48..49, the predicate result 45..47; Rd gets the ballot of the source predicate (the mask
    // of the lanes where it holds). The game's words are all VOTE.ALL with the source PT: Rd is the mask of the active lanes.
    if (!t.bits_ok(i, span(39, 4) | span(45, 5))) return;
    const u32 mode = field(i, 48, 2);
    if (mode > 2) {
        t.note_unsupported("VOTE mode 3");
        return;
    }
    t.subgroup_capabilities(true, false);
    t.result.iface.subgroup_ops = true;
    t.begin_guarded();  // only the lanes whose guard holds are in the vote (see op_shfl)
    const u32 source = t.ld_pred(field(i, 39, 3), flag(i, 42));
    const u32 scope = t.cu(3);
    const u32 ballot = t.m.op(spv::Op::OpCompositeExtract, t.t_u32, {t.m.op(spv::Op::OpGroupNonUniformBallot, t.t_v4u32, {scope, source}), 0});
    if (i.rd() != kMxRZ) t.st_reg(i.rd(), ballot);
    const u32 result = t.m.op(mode == 0 ? spv::Op::OpGroupNonUniformAll : (mode == 1 ? spv::Op::OpGroupNonUniformAny : spv::Op::OpGroupNonUniformAllEqual), t.t_bool, {scope, source});
    t.st_pred(field(i, 45, 3), result);
    t.end_guarded();
}

void op_fswzadd(Tx& t, const MxInst& i) {
    // FSWZADD Rd, Ra, Rb, mask: the quad swizzle add (derivative maths): the 8-bit mask at 28 holds two bits for each lane of a quad, 0 a + b, 1 b - a, 2 a - b, 3 b; the lane
    // is the invocation's position in its quad (lane id & 3). ndv 38, rounding 39..40, ftz 44 and cc 47 are not built (the game's 10 words have none).
    if (!t.bits_ok(i, span(20, 8) | span(28, 8))) return;
    const u32 mask = t.cu(field(i, 28, 8));
    const u32 quad_lane = t.and_(t.lane_id(), t.cu(3));
    const u32 code = t.and_(t.shr(mask, t.shl(quad_lane, t.c1)), t.cu(3));
    const u32 a = t.ld_reg_f(i.ra()), b = t.ld_reg_f(i.rb());
    const u32 sum = t.fadd(a, b), reversed = t.fsub(b, a), difference = t.fsub(a, b);
    u32 r = b;
    r = t.selb_f(t.ieq(code, t.c0), sum, r);
    r = t.selb_f(t.ieq(code, t.c1), reversed, r);
    r = t.selb_f(t.ieq(code, t.c2), difference, r);
    t.st_reg_f(i.rd(), r);
}

// ---- surfaces: SUST --------------------------------------------------------------------------------------------------------------------------------

void op_sust(Tx& t, const MxInst& i) {
    // SUST.P.<dim> [coordinates at Ra], Rd..Rd+3: dim 33..35 (0 1D, 1 buffer, 3 2D, 4 2D array, 5 3D); the component mask 20..23 (all four built), cache op 24..25, clamp mode 49..50,
    // bit 52 selects the raw (unformatted) form (not built). The image handle (envytools gm107.c, the surface instructions' last operand): bit 51 set, the handle in bank 2 at
    // (13-bit index at 36) * 4; bit 51 clear, the handle in register Rc (39..46). All 1,665 SUST words of the game are the register form (Rc R0 to R11, loaded from the image
    // handles of bank 2 at 0x120 + 8 i); before m4h.1 the translator read bank 2 at the register number's offset. The image is a float storage image of unknown format: an image
    // of an integer format cannot be written through it (M4 refuses to bind one: shader_translate.h).
    if (!t.bits_ok(i, span(20, 6) | span(33, 19) | bit(52))) return;
    const u32 dim_code = field(i, 33, 3);
    if (field(i, 20, 4) != 0xF || flag(i, 52) || field(i, 49, 2) != 0 || (dim_code != 0 && dim_code != 3 && dim_code != 4 && dim_code != 5)) {
        t.note_unsupported(std::format("SUST of mask {:x}, dimension {}, clamp {}, bit 52 {}", field(i, 20, 4), dim_code, field(i, 49, 2), flag(i, 52)));
        return;
    }
    if (t.stage.kind != ShaderKind::Compute && t.stage.kind != ShaderKind::Pixel && !t.options.alu_test) {
        t.note_unsupported("SUST outside a pixel or compute stage");
        return;
    }
    const u32 dim = dim_code == 0 ? D1 : dim_code == 3 ? D2 : dim_code == 4 ? D2A : D3;
    const u32 count = dim == D1 ? 1 : (dim == D2 ? 2 : 3);
    u32 handle;
    if (flag(i, 51)) {
        handle = t.cbuf_word(2, field(i, 36, 13) * 4);
    } else {
        if (field(i, 36, 3) != 0 || field(i, 47, 2) != 0) {
            t.note_unsupported(std::format("SUST register form with bits 36..38 = {} and 47..48 = {}", field(i, 36, 3), field(i, 47, 2)));
            return;
        }
        handle = t.ld_reg(field(i, 39, 8));
    }
    const u32 image = t.storage_image_of(dim, handle);
    std::vector<u32> parts;
    for (u32 k = 0; k < count; ++k) parts.push_back(t.as_s(t.ld_reg(i.ra() == kMxRZ ? kMxRZ : i.ra() + k)));
    if (dim == D2 || dim == D2A) {
        // A scaled image (internal resolution, shader_translate.h) has N by N texels where the game's has one. The store goes to the texel the invocation covers: (game coordinate * N + the
        // sub-texel offset), which is the sub-dispatch's offset in a compute stage (the dispatch runs N * N times) and the pixel's own position inside its game texel in a pixel stage. The scale
        // is the image half of the type table's, by image id (1 and offset 0 at 1x: the coordinate as before).
        const Tx::TexScale s = t.texture_scale(handle, true, true);
        parts[0] = t.as_s(t.iadd(t.imul(t.as_u(parts[0]), s.scale), s.sub_x));
        parts[1] = t.as_s(t.iadd(t.imul(t.as_u(parts[1]), s.scale), s.sub_y));
    }
    const u32 coord = count == 1 ? parts[0] : t.m.op(spv::Op::OpCompositeConstruct, count == 2 ? t.t_v2s32 : t.t_v3s32, parts);
    const u32 texel = t.m.op(spv::Op::OpCompositeConstruct, t.t_v4f32,
                             {t.ld_reg_f(i.rd()), t.ld_reg_f(i.rd() == kMxRZ ? kMxRZ : i.rd() + 1), t.ld_reg_f(i.rd() == kMxRZ ? kMxRZ : i.rd() + 2), t.ld_reg_f(i.rd() == kMxRZ ? kMxRZ : i.rd() + 3)});
    t.begin_guarded();
    t.m.op_void(spv::Op::OpImageWrite, {image, coord, texel});
    t.end_guarded();
}

// ---- video instructions: VMNMX, VMAD, VSETP -----------------------------------------------------------------------------------------------------------

// The sub-word of a register a video instruction's operand selects: the 3-bit selector (0 to 3 the byte b0 to b3, 4 the low half, 5 the high half, 6 the whole word) and
// the sign flag (the sub-word is sign-extended, else zero-extended). 7 is not a selector the public tables name.
u32 video_extend(Tx& t, u32 v, u32 selector, bool is_signed) {
    switch (selector) {
        case 0: case 1: case 2: case 3: return is_signed ? t.bit_extract_s(v, t.cu(8 * selector), t.cu(8)) : t.bit_extract(v, t.cu(8 * selector), t.cu(8));
        case 4: return is_signed ? t.bit_extract_s(v, t.c0, t.cu(16)) : t.bit_extract(v, t.c0, t.cu(16));
        case 5: return is_signed ? t.bit_extract_s(v, t.cu(16), t.cu(16)) : t.bit_extract(v, t.cu(16), t.cu(16));
        case 6: return v;
        default: t.note_unsupported("video operand selector 7"); return v;
    }
}

// The operands A and B of the video forms: A = Ra with its selector at 36..38 and sign at 48; B = Rb at 20 with its selector at 28..30 and sign at 49, or (bit 50 clear) the
// 16-bit immediate at 20..35, sign-extended when B is signed.
struct VideoOperands {
    u32 a, b;
    bool a_signed, b_signed;
};
VideoOperands video_operands(Tx& t, const MxInst& i) {
    VideoOperands o{};
    o.a_signed = flag(i, 48);
    o.b_signed = flag(i, 49);
    o.a = video_extend(t, t.ld_reg(i.ra()), field(i, 36, 3), o.a_signed);
    if (flag(i, 50)) o.b = video_extend(t, t.ld_reg(i.rb()), field(i, 28, 3), o.b_signed);
    else o.b = t.cu(o.b_signed ? static_cast<u32>(static_cast<s32>(mx_sbits(i.word, 20, 16))) : field(i, 20, 16));
    return o;
}

void op_vmnmx(Tx& t, const MxInst& i) {
    // VMNMX.<types>.<mn> Rd, Ra, Rb, Rc: the minimum (bit 56 clear) or maximum of the selected operands, then combined with Rc by the operation at 51..53 (0 to 3 merge into
    // Rc at the bit field 16h, 16l, 8b0, 8b2; 4 add; 5 min; 6 max; 7 pass); the second operation is signed when bit 54 is set. The game's 1,034 words are the full-word
    // unsigned forms (selector 6, no signs) with min then min (1,029) or max then max (5): a three-way minimum or maximum of the operands' bit patterns. Saturation (55) and
    // the condition flags (47) are not built.
    if (!t.bits_ok(i, span(20, 16) | span(36, 3) | span(39, 8) | span(48, 3) | span(51, 3) | span(54, 3))) return;
    if (flag(i, 55) || flag(i, 47)) {
        t.note_unsupported("VMNMX with saturation or flags");
        return;
    }
    const VideoOperands o = video_operands(t, i);
    if (o.a_signed != o.b_signed) {
        t.note_unsupported("VMNMX of mixed signedness");
        return;
    }
    const bool maximum = flag(i, 56), signed_second = flag(i, 54);
    auto pick = [&](bool max, bool is_signed, u32 x, u32 y) {
        return t.m.ext(t.glsl, max ? (is_signed ? GLSLstd450SMax : GLSLstd450UMax) : (is_signed ? GLSLstd450SMin : GLSLstd450UMin), t.t_u32, {x, y});
    };
    // GLSL.std.450's SMin and SMax take signed operands: the bit patterns are the same words, so the u32 ids are used as they are by the validator's rules for the extended set
    // (it checks the width and the integer-ness only).
    const u32 first = pick(maximum, o.a_signed, o.a, o.b);
    const u32 c = t.ld_reg(i.rc());
    u32 result;
    switch (field(i, 51, 3)) {
        case 0: result = t.m.op(spv::Op::OpBitFieldInsert, t.t_u32, {c, first, t.cu(16), t.cu(16)}); break;
        case 1: result = t.m.op(spv::Op::OpBitFieldInsert, t.t_u32, {c, first, t.c0, t.cu(16)}); break;
        case 2: result = t.m.op(spv::Op::OpBitFieldInsert, t.t_u32, {c, first, t.c0, t.cu(8)}); break;
        case 3: result = t.m.op(spv::Op::OpBitFieldInsert, t.t_u32, {c, first, t.cu(16), t.cu(8)}); break;
        case 4: result = t.iadd(first, c); break;
        case 5: result = pick(false, signed_second, first, c); break;
        case 6: result = pick(true, signed_second, first, c); break;
        default: result = first; break;
    }
    t.st_reg(i.rd(), result);
}

void op_vmad(Tx& t, const MxInst& i) {
    // VMAD.<types> Rd, Ra, Rb, Rc: the product of the selected operands plus Rc, in 64 bits, then shifted right by the scale at 51..52 (0 none, 1 by 7, 2 by 15); the average
    // mode at 53..54 (0 none, 1 negate Rc, 2 negate the product, 3 add one). The result is signed when either operand is, or when a negation is asked for. Saturation (55) and
    // the flags (47) are not built. The game's 6 words are an unsigned byte times a byte plus Rc.
    if (!t.bits_ok(i, span(20, 16) | span(36, 3) | span(39, 8) | span(47, 9))) return;
    if (flag(i, 55) || flag(i, 47)) {
        t.note_unsupported("VMAD with saturation or flags");
        return;
    }
    const VideoOperands o = video_operands(t, i);
    const u32 avg = field(i, 53, 2), scale = field(i, 51, 2);
    if (scale == 3) {
        t.note_unsupported("VMAD with scale 3");
        return;
    }
    const bool is_signed = (o.a_signed && field(i, 36, 3) == 6) || (o.b_signed && flag(i, 50) && field(i, 28, 3) == 6) || avg == 1 || avg == 2;
    t.m.capability(spv::Capability::Int64);
    if (!t.t_u64) t.t_u64 = t.m.type_int(64, false);
    auto widen = [&](u32 v, bool v_signed) { return t.m.op(v_signed ? spv::Op::OpSConvert : spv::Op::OpUConvert, t.t_u64, {v}); };
    u32 product = t.m.op(spv::Op::OpIMul, t.t_u64, {widen(o.a, o.a_signed), widen(o.b, o.b_signed)});
    u32 c = t.ld_reg(i.rc());
    if (avg == 1) c = t.neg(c);
    if (avg == 2) product = t.m.op(spv::Op::OpISub, t.t_u64, {t.m.constant_null(t.t_u64), product});
    u32 sum = t.m.op(spv::Op::OpIAdd, t.t_u64, {product, widen(c, false)});
    if (avg == 3) sum = t.m.op(spv::Op::OpIAdd, t.t_u64, {sum, widen(t.c1, false)});
    if (scale) sum = t.m.op(is_signed ? spv::Op::OpShiftRightArithmetic : spv::Op::OpShiftRightLogical, t.t_u64, {sum, t.cu(scale == 1 ? 7 : 15)});
    t.st_reg(i.rd(), t.m.op(spv::Op::OpUConvert, t.t_u32, {sum}));
}

void op_vsetp(Tx& t, const MxInst& i) {
    // VSETP.<cmp>.<types>.<bop> Pd, Pd2, Ra, Rb, Pc: the comparison code is bit 43 + 2 * bit 44 + 4 * bit 47 (1 LT, 2 EQ, 3 LE, 4 GT, 5 NE, 6 GE, 7 T, 0 F); the operands as in
    // VMNMX; Pc 39..41 (negate 42), the combine at 45..46 (and, or, xor); Pd 3..5 and Pd2 0..2 get the result and its complement.
    if (!t.bits_ok(i, span(20, 16) | span(36, 3) | span(39, 11) | span(48, 3) | span(0, 6))) return;
    const VideoOperands o = video_operands(t, i);
    if (o.a_signed != o.b_signed) {
        t.note_unsupported("VSETP of mixed signedness");
        return;
    }
    const u32 code = field(i, 43, 2) | (flag(i, 47) ? 4u : 0u);
    const bool s = o.a_signed;
    auto cmp = [&](spv::Op sg, spv::Op un) { return t.m.op(s ? sg : un, t.t_bool, {o.a, o.b}); };
    u32 c;
    switch (code) {
        case 0: c = t.c_false; break;
        case 1: c = cmp(spv::Op::OpSLessThan, spv::Op::OpULessThan); break;
        case 2: c = t.ieq(o.a, o.b); break;
        case 3: c = cmp(spv::Op::OpSLessThanEqual, spv::Op::OpULessThanEqual); break;
        case 4: c = cmp(spv::Op::OpSGreaterThan, spv::Op::OpUGreaterThan); break;
        case 5: c = t.ine(o.a, o.b); break;
        case 6: c = cmp(spv::Op::OpSGreaterThanEqual, spv::Op::OpUGreaterThanEqual); break;
        default: c = t.c_true; break;
    }
    const u32 pc = t.ld_pred(field(i, 39, 3), flag(i, 42));
    const u32 op = field(i, 45, 2);
    auto combine = [&](u32 x) { return op == 0 ? t.band(x, pc) : (op == 1 ? t.bor(x, pc) : t.bxor(x, pc)); };
    t.st_pred(field(i, 3, 3), combine(c));
    t.st_pred(field(i, 0, 3), combine(t.bnot(c)));
}

}  // namespace

bool translate_texture(Tx& t, const MxInst& i);  // shader_translate_tex.cpp

bool Tx::translate_mem(const MxInst& i) {
    switch (i.op) {
        case MxOp::LDG: op_ldg(*this, i); return true;
        case MxOp::STG: op_stg(*this, i); return true;
        case MxOp::LDL:
        case MxOp::STL:
        case MxOp::LDS:
        case MxOp::STS: op_local_or_shared(*this, i); return true;
        case MxOp::ATOMS: op_atoms(*this, i); return true;
        case MxOp::BAR: op_bar(*this, i); return true;
        case MxOp::S2R: op_s2r(*this, i); return true;
        case MxOp::SHFL: op_shfl(*this, i); return true;
        case MxOp::VOTE: op_vote(*this, i); return true;
        case MxOp::FSWZADD: op_fswzadd(*this, i); return true;
        case MxOp::SUST: op_sust(*this, i); return true;
        case MxOp::VMNMX: op_vmnmx(*this, i); return true;
        case MxOp::ISBERD: return op_isberd(i);
        case MxOp::VMAD: op_vmad(*this, i); return true;
        case MxOp::VSETP: op_vsetp(*this, i); return true;
        default: return translate_texture(*this, i);
    }
}

// ---- the flow test mode (TranslateOptions::flow_test) ------------------------------------------------------------------------------------------------------

// An instruction that reads or writes anything outside the registers, predicates and flags is replaced, in flow_test mode, by a function of its operands: a read puts hash
// values in its destination registers, a write folds the hash into the sink word, KIL folds a mark in. The hash covers the instruction's own word (without the guard) and the
// registers around Ra, Rb and Rc (and the data registers of a write), so two translations of one stage that do not compute the same registers in the same order disagree.
bool Tx::flow_external(const MxInst& i) {
    u32 reads = 0, writes = 0;
    switch (i.op) {
        case MxOp::ALD: reads = field(i, 47, 2) + 1; break;
        case MxOp::AST: writes = field(i, 47, 2) + 1; break;
        case MxOp::IPA:
        case MxOp::S2R:
        case MxOp::VOTE:
        case MxOp::SHFL:
        case MxOp::FSWZADD:
        case MxOp::ISBERD: reads = 1; break;
        case MxOp::MUFU: reads = 1; break;  // the transcendentals are the driver's own and not bit-identical between two compilations of the same module (1 ulp: found by this check)
        case MxOp::TEXS:
        case MxOp::TLDS:
        case MxOp::TEX:
        case MxOp::TLD:
        case MxOp::TLD4:
        case MxOp::TLD4S:
        case MxOp::TXQ:
        case MxOp::TMML: reads = 4; break;
        case MxOp::LDG:
        case MxOp::LDL:
        case MxOp::LDS: reads = field(i, 48, 3) == 4 ? 1 : (field(i, 48, 3) == 5 ? 2 : 4); break;
        case MxOp::STG:
        case MxOp::STL:
        case MxOp::STS: writes = field(i, 48, 3) == 4 ? 1 : (field(i, 48, 3) == 5 ? 2 : 4); break;
        case MxOp::ATOMS: reads = 1; writes = 1; break;
        case MxOp::SUST: writes = 4; break;
        case MxOp::BAR: return true;  // no effect on one workgroup of independent invocations
        case MxOp::KIL: {
            u32 condition = inst->predicated() ? guard() : c_true;
            if ((i.word & 0x1F) != 0xF) condition = band(condition, cc_test(static_cast<u32>(i.word & 0x1F)));
            const u32 sink = m.op(spv::Op::OpLoad, t_u32, {test_sink_var});
            m.op_void(spv::Op::OpStore, {test_sink_var, sel(condition, mix(sink, cu(0x4B494C21u)), sink)});
            return true;
        }
        default: return false;
    }
    // A register enters the hash with its NaNs and zeros made canonical (every NaN one NaN, -0 as +0): which payload a NaN keeps and which sign a zero has is the compiler's
    // choice (the maximum of -0 and +0, a multiply that is dropped), and a hash would turn that one bit into a different value everywhere downstream.
    auto canonical = [&](u32 v) {
        const u32 magnitude = and_(v, cu(0x7FFFFFFFu));
        return sel(ieq(magnitude, c0), c0, sel(m.op(spv::Op::OpUGreaterThan, t_bool, {magnitude, cu(0x7F800000u)}), cu(0x7FC00000u), v));
    };
    u32 h = cu(static_cast<u32>((i.word >> 16) ^ (i.word >> 40)) ^ 0x1234567u);
    for (u32 r : {i.ra(), i.ra() == kMxRZ ? kMxRZ : i.ra() + 1, i.rb(), i.rc()}) h = mix(h, canonical(ld_reg(r)));
    for (u32 w = 0; w < writes; ++w) h = mix(h, canonical(ld_reg(i.rd() == kMxRZ ? kMxRZ : i.rd() + w)));
    if (writes) {
        const u32 sink = m.op(spv::Op::OpLoad, t_u32, {test_sink_var});
        m.op_void(spv::Op::OpStore, {test_sink_var, i.predicated() ? sel(guard(), mix(sink, h), sink) : mix(sink, h)});
    }
    for (u32 w = 0; w < reads; ++w)
        if (i.rd() != kMxRZ) st_reg(i.rd() + w, mix(h, cu(w + 1)));
    return true;
}

// The block counter and the path: a stage that has not ended after its budget of block executions ends at the next block start with the timeout flag set (the sink, the flag and
// the path hash stored: alu_test_timeout_exit). The path hash folds in the number of every block as it starts, so that two emitters agree on it exactly when they execute the
// same blocks in the same order.
void Tx::guard_block_start(u32 block) {
    const u32 left = m.op(spv::Op::OpLoad, t_u32, {guard_var});
    const u32 trip_label = m.new_id(), merge = m.new_id();
    const u32 out_of_budget = ieq(left, c0);
    m.selection_merge(merge);
    m.branch_conditional(out_of_budget, trip_label, merge);
    m.label(trip_label);
    const u32 base = m.op(spv::Op::OpBitwiseOr, t_u64, {as64(*this, render_param(8)), m.op(spv::Op::OpShiftLeftLogical, t_u64, {as64(*this, render_param(9)), cu(32)})});
    const u32 values[3] = {c1, cu(options.hang_guard_tag), cu(block + 1)};
    for (u32 k = 0; k < 3; ++k) {
        const u32 address = m.op(spv::Op::OpIAdd, t_u64, {base, as64(*this, cu(4 * k))});
        m.op_void(spv::Op::OpStore, {global_pointer(address), values[k], static_cast<u32>(spv::MemoryAccessMask::Aligned), 4});
    }
    m.ret();
    m.label(merge);
    m.op_void(spv::Op::OpStore, {guard_var, isub(left, c1)});
}

// ---- the global memory guard (options.hang_guard) --------------------------------------------------------------------------------------------------------------
//
// No robustness feature covers LDG and STG: they go through a buffer device address, and an address outside every allocation is a page fault and a lost device. A stage built with
// the guard checks each global access first. Its address range [a, a + bytes) is looked for among the storage ranges the stage has in the driver's bank c0 (the {address, size}
// descriptors at (base + i) * 16 for its 16 slots, read without being counted as c0 reads); failing that, among the live memory pools, a table the host keeps in the guard's buffer
// (words 62 and from byte 256: a count, then a base and an end per pool; vk_diag.cpp). Not in a pool: the access is skipped (a load reads 0) and the buffer's word 0 becomes 2, with the
// stage's tag, the instruction's offset in the blob, the address and the kind of access, which the host names at its next submit. In a pool but not in the stage's own ranges: the
// access goes ahead and the first such one is noted in words 8 to 13 (an overrun of a buffer into the memory beside it does not fault, so it is a note and not a stop).
// The game has no global atomics (ATOM and RED are not in any of its 10,675 stages: LDG and STG are the whole of it).
u32 Tx::guard_word_pointer(u32 byte_offset_id) {
    const u32 base = m.op(spv::Op::OpBitwiseOr, t_u64, {as64(*this, render_param(8)), m.op(spv::Op::OpShiftLeftLogical, t_u64, {as64(*this, render_param(9)), cu(32)})});
    return global_pointer(m.op(spv::Op::OpIAdd, t_u64, {base, as64(*this, byte_offset_id)}));
}

u32 Tx::guard_global_ok(u32 address, u32 bytes, u32 kind, u32 instruction_offset) {
    constexpr u32 storage_base[6] = {0x11, 0x21, 0x31, 0x41, 0x51, 0x31};  // c0's first storage descriptor (16-byte units) by ShaderKind: vertex, control, evaluation, geometry, pixel, compute
    auto u64_of = [&](u32 lo, u32 hi) { return m.op(spv::Op::OpBitwiseOr, t_u64, {as64(*this, lo), m.op(spv::Op::OpShiftLeftLogical, t_u64, {as64(*this, hi), cu(32)})}); };
    auto at_least = [&](u32 a, u32 b) { return m.op(spv::Op::OpUGreaterThanEqual, t_bool, {a, b}); };
    auto at_most = [&](u32 a, u32 b) { return m.op(spv::Op::OpULessThanEqual, t_bool, {a, b}); };
    auto store_word = [&](u32 byte_offset, u32 value) { m.op_void(spv::Op::OpStore, {guard_word_pointer(cu(byte_offset)), value, static_cast<u32>(spv::MemoryAccessMask::Aligned), 4}); };
    auto low32 = [&](u32 v64) { return m.op(spv::Op::OpUConvert, t_u32, {v64}); };
    const u32 end = m.op(spv::Op::OpIAdd, t_u64, {address, as64(*this, cu(bytes))});
    // the stage's own storage ranges
    u32 in_own = c_false;
    const u32 first_slot = storage_base[static_cast<u32>(stage.kind)];
    for (u32 slot = 0; slot < 16; ++slot) {
        const u32 at = (first_slot + slot) * 16;
        const u32 size = bank_load(0, cu(at + 8));
        const u32 start = u64_of(bank_load(0, cu(at)), bank_load(0, cu(at + 4)));
        const u32 limit = m.op(spv::Op::OpIAdd, t_u64, {start, as64(*this, size)});
        in_own = bor(in_own, band(ine(size, c0), band(at_least(address, start), at_most(end, limit))));
    }
    const u32 ok_var = m.local_variable(p_func_bool, c_false);
    m.op_void(spv::Op::OpStore, {ok_var, in_own});
    const u32 outside_own = bnot(in_own), search_label = m.new_id(), done_label = m.new_id();
    m.selection_merge(done_label);
    m.branch_conditional(outside_own, search_label, done_label);
    m.label(search_label);
    // the pools
    const u32 count = m.op(spv::Op::OpLoad, t_u32, {guard_word_pointer(cu(248)), static_cast<u32>(spv::MemoryAccessMask::Aligned), 4});
    const u32 index_var = m.local_variable(p_func_u32, c0);
    const u32 header = m.new_id(), check = m.new_id(), body = m.new_id(), cont = m.new_id(), loop_done = m.new_id();
    m.branch(header);
    m.label(header);
    m.loop_merge(loop_done, cont);
    m.branch(check);
    m.label(check);
    const u32 index = m.op(spv::Op::OpLoad, t_u32, {index_var});
    const u32 more = ult(index, count);
    m.branch_conditional(more, body, loop_done);
    m.label(body);
    const u32 entry = iadd(cu(256), shl(index, cu(4)));
    auto entry_word = [&](u32 k) { return m.op(spv::Op::OpLoad, t_u32, {guard_word_pointer(iadd(entry, cu(4 * k))), static_cast<u32>(spv::MemoryAccessMask::Aligned), 4}); };
    const u32 pool_start = u64_of(entry_word(0), entry_word(1)), pool_end = u64_of(entry_word(2), entry_word(3));
    const u32 inside = band(m.op(spv::Op::OpUGreaterThan, t_bool, {pool_end, pool_start}), band(at_least(address, pool_start), at_most(end, pool_end)));
    m.op_void(spv::Op::OpStore, {ok_var, bor(m.op(spv::Op::OpLoad, t_bool, {ok_var}), inside)});
    m.branch(cont);
    m.label(cont);
    m.op_void(spv::Op::OpStore, {index_var, iadd(index, c1)});
    m.branch(header);
    m.label(loop_done);
    // what the search found: in a pool (a note) or in none (the stop)
    const u32 in_pool = m.op(spv::Op::OpLoad, t_bool, {ok_var}), fatal_label = m.new_id(), note_label = m.new_id(), report_done = m.new_id();
    m.selection_merge(report_done);
    m.branch_conditional(in_pool, note_label, fatal_label);
    m.label(fatal_label);
    store_word(12, cu(options.hang_guard_tag));
    store_word(16, cu(instruction_offset));
    store_word(20, low32(address));
    store_word(24, low32(m.op(spv::Op::OpShiftRightLogical, t_u64, {address, as64(*this, cu(32))})));
    store_word(28, cu(kind | (bytes << 8)));
    store_word(0, cu(2));
    m.branch(report_done);
    m.label(note_label);
    store_word(36, cu(options.hang_guard_tag));
    store_word(40, cu(instruction_offset));
    store_word(44, low32(address));
    store_word(48, low32(m.op(spv::Op::OpShiftRightLogical, t_u64, {address, as64(*this, cu(32))})));
    store_word(52, cu(kind | (bytes << 8)));
    store_word(32, c1);
    m.branch(report_done);
    m.label(report_done);
    m.branch(done_label);
    m.label(done_label);
    return m.op(spv::Op::OpLoad, t_bool, {ok_var});
}

// ---- bounds hardening (M4d) -------------------------------------------------------------------------------------------------------------------------------
//
// The guard buffer's words 16 to 20 (bytes 64 to 83): the tag of the stage, the instruction's offset in the blob, the kind (see shader_translate_internal.h), the offending value and
// the limit it was held to; word 0 becomes 3, and vk_diag_guard_check names it at the next submit. Only a module built with the hang guard writes them.
void Tx::guard_store_word(u32 byte_offset, u32 value) {
    m.op_void(spv::Op::OpStore, {guard_word_pointer(cu(byte_offset)), value, static_cast<u32>(spv::MemoryAccessMask::Aligned), 4});
}

void Tx::bounds_note(u32 condition, u32 kind, u32 value, u32 limit) {
    if (!options.hang_guard) return;
    const u32 note_label = m.new_id(), merge = m.new_id();
    m.selection_merge(merge);
    m.branch_conditional(condition, note_label, merge);
    m.label(note_label);
    guard_store_word(64, cu(options.hang_guard_tag));
    guard_store_word(68, cu(static_cast<u32>(inst->offset) + stage.code_start));
    guard_store_word(72, cu(kind));
    guard_store_word(76, value);
    guard_store_word(80, limit);
    guard_store_word(0, cu(3));
    m.branch(merge);
    m.label(merge);
}

u32 Tx::clamp_index(u32 index, u32 last, u32 kind) {
    const u32 over = m.op(spv::Op::OpUGreaterThanEqual, t_bool, {index, cu(last)});  // the reserved element or beyond
    bounds_note(band(over, guard()), kind, index, cu(last));
    return sel(over, cu(last), index);
}

void Tx::flow_block_start(u32 block) {
    if (guard_var) guard_block_start(block);
    if (!options.flow_test) return;
    const u32 left = m.op(spv::Op::OpLoad, t_u32, {test_budget_var});
    const u32 stop_label = m.new_id(), merge = m.new_id();
    const u32 out_of_budget = ieq(left, c0);
    m.selection_merge(merge);
    m.branch_conditional(out_of_budget, stop_label, merge);
    m.label(stop_label);
    alu_test_timeout_exit();
    m.ret();
    m.label(merge);
    // An invocation marked dead (Tx::leave_alive) walks the rest of the way only to meet the barriers: its path and budget stay as they were when it left, as when it returns.
    const u32 alive = alive_value(), path = m.op(spv::Op::OpLoad, t_u32, {test_path_var});
    m.op_void(spv::Op::OpStore, {test_budget_var, sel(alive, isub(left, c1), left)});
    m.op_void(spv::Op::OpStore, {test_path_var, sel(alive, mix(path, cu(block + 1)), path)});
}

}  // namespace ttyd

