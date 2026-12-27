// The translator's texture instructions (shader_translate_mem.cpp's dispatcher calls translate_texture): TEXS and TLDS (the compact forms, 8,495 and 1,074 stages of the
// game), TEX and TLD with an immediate or a bindless handle, TLD4S, TXQ and TMML. Layouts and operand orders are those of the public Maxwell tables (envytools' gm107
// disassembler) and of Ryujinx's translator (both MIT), checked against the game's words with `shader --survey`.
//
// The handle. A texture instruction names its texture and sampler by a handle word: for an immediate form the word at byte (13-bit index at bit 36) * 4 of constant bank 2, for
// a bindless form a register. The handle is `texture id | sampler id << 20` (knowledge/README.md). The texture id indexes the descriptor array of the instruction's dimension
// in set 0, the sampler id the sampler array (shader_translate.h).

#include <GLSL.std.450.h>

#include <algorithm>
#include <format>
#include <vector>

#include "graphics/shader_translate_internal.h"

namespace ttyd {

namespace {

constexpr u64 bit(unsigned n) { return n >= 64 ? 0 : u64{1} << n; }
constexpr u64 span(unsigned lo, unsigned n) { return ((u64{1} << n) - 1) << lo; }
bool flag(const MxInst& i, unsigned n) { return n < 64 && mx_bits(i.word, n, 1) != 0; }
u32 field(const MxInst& i, unsigned lo, unsigned n) { return static_cast<u32>(mx_bits(i.word, lo, n)); }

enum : u32 { D1, D2, D2A, D3, DC, DCA };  // the descriptor arrays of set 0, by binding

// Registers are read in sequence from a base: R(base), R(base + 1), ... ; the zero register stays the zero register.
struct Seq {
    u32 reg;
    u32 take() {
        const u32 r = reg;
        if (reg != kMxRZ) ++reg;
        return r;
    }
};

enum class Lod { Implicit, Zero, Level, Bias };

struct Request {
    u32 dim = D2;
    bool fetch = false;
    u32 handle = 0;                    // the handle word (id)
    std::vector<u32> coords;           // float ids for a sample, uint ids for a fetch (the array layer included, last)
    u32 dref = 0;                      // a float id (depth compare)
    Lod lod_mode = Lod::Implicit;
    u32 lod = 0;                       // float id for a sample's level or bias, uint id for a fetch's level
    u32 dx = 0, dy = 0;                // gradients before a legacy address mode folds the coordinate
    std::vector<u32> offsets;          // int ids, one per coordinate (not the layer): offsets from a register that is not a known constant (a gather only; Vulkan wants a constant)
    std::vector<s32> const_offsets;    // the same, known at translation time (the register came from an immediate in this block)
    bool gather = false;
    u32 component = 0;                 // the gather component (0 to 3)
};

// The float or int vector of the coordinate list.
u32 make_coord(Tx& t, const Request& r) {
    const u32 count = static_cast<u32>(r.coords.size());
    std::vector<u32> parts;
    for (u32 k = 0; k < count; ++k) {
        const u32 v = r.coords[k];
        // a fetch's integers are the registers' words; a sample's are floats already (the array layer is an integer register: converted by the caller)
        parts.push_back(r.fetch ? t.as_s(v) : v);
    }
    if (count == 1) return parts[0];
    const u32 type = r.fetch ? (count == 2 ? t.t_v2s32 : t.m.type_vector(t.t_s32, count)) : (count == 2 ? t.t_v2f32 : (count == 3 ? t.t_v3f32 : t.t_v4f32));
    return t.m.op(spv::Op::OpCompositeConstruct, type, parts);
}

// The constant offset operand (ConstOffset, a constant expression: what Vulkan allows for every image instruction), or 0 when there is none.
u32 make_const_offset(Tx& t, const Request& r) {
    if (r.const_offsets.empty()) return 0;
    std::vector<u32> parts;
    for (const s32 v : r.const_offsets) parts.push_back(t.m.constant_s32(v));
    if (parts.size() == 1) return parts[0];
    return t.m.constant_composite(parts.size() == 2 ? t.t_v2s32 : t.t_v3s32, parts);
}

// The dynamic offset operand (Offset: Vulkan allows it for the gather instructions only), or 0.
u32 make_offset(Tx& t, const Request& r) {
    if (r.offsets.empty()) return 0;
    t.m.capability(spv::Capability::ImageGatherExtended);
    if (r.offsets.size() == 1) return r.offsets[0];
    return t.m.op(spv::Op::OpCompositeConstruct, r.offsets.size() == 2 ? t.t_v2s32 : t.t_v3s32, r.offsets);
}

// The numeric type of a bound view is draw data. Emit all three typed accesses offline.
// Only the matching descriptor is accessed, under a condition uniform across the draw.
template <typename Access>
u32 typed_access(Tx& t, u32 handle, u32 type, Access access) {
    const auto offset = t.c2_static_offsets.find(handle);
    if (!t.options.draw_formats || offset == t.c2_static_offsets.end() || offset->second < 0x20 || offset->second >= 0x120 || (offset->second - 0x20) % 8)
        return access();
    const u32 bit = t.cu(1u << ((offset->second - 0x20) / 8));
    const u32 is_uint = t.ine(t.and_(t.bank_load(2, t.cu(kUnsignedTextureMask)), bit), t.c0);
    const u32 is_sint = t.ine(t.and_(t.bank_load(2, t.cu(kSignedTextureMask)), bit), t.c0);
    const u32 kind = t.sel(is_uint, t.c1, t.sel(is_sint, t.c2, t.c0));
    const u32 merge = t.m.new_id(), labels[] = {t.m.new_id(), t.m.new_id(), t.m.new_id()};
    t.m.selection_merge(merge);
    t.m.op_void(spv::Op::OpSwitch, {kind, labels[0], 1, labels[1], 2, labels[2]});
    std::vector<u32> incoming;
    for (int k = 0; k < 3; ++k) {
        t.m.label(labels[k]);
        t.active_texture_kind = k;
        incoming.push_back(access());
        incoming.push_back(t.m.current_label());
        t.m.branch(merge);
    }
    t.active_texture_kind = 0;
    t.m.label(merge);
    return t.m.op(spv::Op::OpPhi, type, incoming);
}

u32 emit_typed(Tx& t, const Request& r) {
    const u32 coord = make_coord(t, r);
    const u32 const_offset = make_const_offset(t, r);
    const u32 offset = r.gather ? make_offset(t, r) : 0;
    if (!r.offsets.empty() && !r.gather) {
        // Only a gather takes an offset that is not a constant: the offset came from a register whose value this translator does not know.
        t.note_unsupported(std::format("{}: a texture offset from a register that is not a known constant", shader_op_name(*t.inst)));
        return t.m.constant_composite(t.t_v4f32, {t.f_zero, t.f_zero, t.f_zero, t.f_zero});
    }
    // An integer texture (TranslateOptions::unsigned_textures): the instruction returns a vector of its sampled type, made a vec4 of floats with the same bits (the registers hold
    // the bits; st_reg_f stores them unchanged).
    const int kind = t.texture_kind(r.handle);
    const u32 result_type = kind == 0 ? t.t_v4f32 : t.m.type_vector(kind == 1 ? t.t_u32 : t.t_s32, 4);
    auto as_float_bits = [&](u32 value) { return kind == 0 ? value : t.m.op(spv::Op::OpBitcast, t.t_v4f32, {value}); };
    if (kind != 0 && r.dref) {
        t.note_unsupported(std::format("{}: a depth compare on an integer texture", shader_op_name(*t.inst)));
        return t.m.constant_composite(t.t_v4f32, {t.f_zero, t.f_zero, t.f_zero, t.f_zero});
    }
    if (r.fetch) {
        const u32 image = t.image_of(r.dim, r.handle);
        std::vector<u32> ops{image, coord, 0x2u | (const_offset ? 0x8u : 0u), r.lod ? r.lod : t.c0};
        if (const_offset) ops.push_back(const_offset);
        return as_float_bits(t.m.op(spv::Op::OpImageFetch, result_type, ops));
    }
    const u32 combined = t.sampled_image_of(r.dim, r.handle);
    if (r.gather) {
        std::vector<u32> ops{combined, coord};
        if (r.dref) ops.push_back(r.dref);
        else ops.push_back(t.cu(r.component));
        if (const_offset || offset) {
            ops.push_back(const_offset ? 0x8u : 0x10u);
            ops.push_back(const_offset ? const_offset : offset);
        }
        return as_float_bits(t.m.op(r.dref ? spv::Op::OpImageDrefGather : spv::Op::OpImageGather, result_type, ops));
    }
    const bool fragment = t.stage.kind == ShaderKind::Pixel;
    Lod mode = r.lod_mode;
    u32 lod = r.lod;
    // Implicit levels and bias need derivatives, which only a fragment stage has (SPIR-V allows no implicit-lod sample elsewhere): the other stages sample level 0, or the bias
    // as the level.
    if (!fragment && (mode == Lod::Implicit || mode == Lod::Bias)) {
        lod = mode == Lod::Bias ? r.lod : t.f_zero;
        mode = Lod::Level;
    }
    if (mode == Lod::Zero) {
        lod = t.f_zero;
        mode = Lod::Level;
    }
    std::vector<u32> ops{combined, coord};
    if (r.dref) ops.push_back(r.dref);
    const bool explicit_lod = r.dx || mode == Lod::Level;
    u32 mask = (r.dx ? 0x4u : mode == Lod::Bias ? 0x1u : explicit_lod ? 0x2u : 0u) | (const_offset ? 0x8u : 0u);
    if (mask) ops.push_back(mask);
    if (r.dx) {
        ops.push_back(r.dx);
        ops.push_back(r.dy);
    } else if (mode == Lod::Bias || explicit_lod) ops.push_back(lod);
    if (const_offset) ops.push_back(const_offset);
    const spv::Op op = r.dref ? (explicit_lod ? spv::Op::OpImageSampleDrefExplicitLod : spv::Op::OpImageSampleDrefImplicitLod)
                              : (explicit_lod ? spv::Op::OpImageSampleExplicitLod : spv::Op::OpImageSampleImplicitLod);
    const u32 result = t.m.op(op, r.dref ? t.t_f32 : result_type, ops);
    if (!r.dref) return as_float_bits(result);
    return t.m.op(spv::Op::OpCompositeConstruct, t.t_v4f32, {result, result, result, result});
}

u32 descriptor_index(Tx& t, u32 handle) {
    return t.ext(GLSLstd450UMin, t.t_u32, {t.and_(handle, t.cu(0xfffff)), t.cu(kSampledArrayCount - 1)});
}

void normalize_rectangle(Tx& t, Request& r) {
    if (r.dim != D2) return;
    const u32 index = descriptor_index(t, r.handle);
    const u32 rect = t.ine(t.and_(t.type_table_word(index), t.cu(kTypeTableRectangle)), t.c0);
    const u32 original = t.type_table_word(t.iadd(t.cu(kTypeTableViewSizes), index));
    for (u32 k = 0; k < 2; ++k) {
        const u32 pixels = t.bit_extract(original, t.cu(16 * k), t.cu(16));
        const u32 size = t.m.op(spv::Op::OpConvertUToF, t.t_f32, {t.ext(GLSLstd450UMax, t.t_u32, {pixels, t.c1})});
        r.coords[k] = t.selb_f(rect, t.m.op(spv::Op::OpFDiv, t.t_f32, {r.coords[k], size}), r.coords[k]);
    }
}

// NVN has a trilinear slope in addition to the sampler's (already compensated)
// bias. It only changes the fractional part of the level. Keep the footprint
// of implicit samples, including anisotropy, when folding the coordinates.
Request sampler_coordinates(Tx& t, Request r, u32 params) {
    t.m.capability(spv::Capability::ImageQuery);
    const u32 modes = t.type_table_word(params);
    const bool cube = r.dim == DC || r.dim == DCA;
    const u32 axes = r.dim == D1 ? 1 : (r.dim == D2 || r.dim == D2A) ? 2 : 3;
    const auto as_float = [&](u32 v) { return t.m.op(spv::Op::OpConvertUToF, t.t_f32, {v}); };
    const auto divide = [&](u32 a, u32 b) { return t.m.op(spv::Op::OpFDiv, t.t_f32, {a, b}); };
    const auto clamp = [&](u32 x, u32 a, u32 b) { return t.ext(GLSLstd450FClamp, t.t_f32, {x, a, b}); };
    u32 sizes[3]{};
    if (!cube) {
        // The view already knows its extent. Read it once without another
        // float/uint/sint descriptor switch at every sample in a loop.
        const u32 offset = t.iadd(t.cu(kSampledViewExtents), t.shl(descriptor_index(t, r.handle), t.c1));
        const u32 wh = t.type_table_word(offset);
        sizes[0] = t.and_(wh, t.cu(65535));
        if (axes > 1) sizes[1] = t.shr(wh, t.cu(16));
        if (axes > 2) sizes[2] = t.type_table_word(t.iadd(offset, t.c1));
        normalize_rectangle(t, r);
    }
    u32 level = t.c0, linear = t.ieq(t.c0, t.c0);
    if (!r.gather) {
        const u32 bias = t.bits_to_f(t.type_table_word(t.iadd(params, t.c1)));
        const u32 slope = t.bits_to_f(t.type_table_word(t.iadd(params, t.c2)));
        const u32 limits = t.type_table_word(t.iadd(params, t.cu(3)));
        const bool implicit = t.stage.kind == ShaderKind::Pixel && (r.lod_mode == Lod::Implicit || r.lod_mode == Lod::Bias);
        const u32 input = r.lod ? r.lod : t.f_zero;
        const u32 vec = axes == 1 ? t.t_f32 : axes == 2 ? t.t_v2f32 : t.t_v3f32;
        u32 coord = 0, raw = t.fadd(input, bias), adjustment = input;
        if (implicit) {
            Request spatial = r;
            spatial.coords.resize(axes);  // layers do not participate in the derivatives
            coord = make_coord(t, spatial);
            const auto query = [&] { return t.m.op(spv::Op::OpImageQueryLod, t.t_v2f32, {t.sampled_image_of(r.dim, r.handle), coord}); };
            const u32 levels = r.dref ? query() : typed_access(t, r.handle, t.t_v2f32, query);
            if (r.lod_mode == Lod::Bias) adjustment = t.fsub(clamp(raw, t.cf(-15.0f), t.cf(15.0f)), bias);
            raw = t.fadd(t.m.op(spv::Op::OpCompositeExtract, t.t_f32, {levels, 1}), adjustment);
        }
        const u32 fraction = t.ext(GLSLstd450Fract, t.t_f32, {clamp(raw, t.f_zero, t.cf(15.0f))});
        const u32 delta = t.fsub(t.ext(GLSLstd450FMin, t.t_f32, {t.fmul(fraction, slope), t.f_one}), fraction);
        if (implicit) {
            const u32 scale = t.ext(GLSLstd450Exp2, t.t_f32, {t.fadd(adjustment, delta)});
            const auto gradient = [&](spv::Op op) {
                const u32 d = t.m.op(op, vec, {coord});
                return axes == 1 ? t.fmul(d, scale) : t.m.op(spv::Op::OpVectorTimesScalar, vec, {d, scale});
            };
            r.dx = gradient(spv::Op::OpDPdx);
            r.dy = gradient(spv::Op::OpDPdy);
        } else {
            r.lod_mode = Lod::Level;
            r.lod = t.fadd(input, delta);
        }
        const auto limit = [&](u32 shift) { return t.fmul(as_float(t.bit_extract(limits, t.cu(shift), t.cu(12))), t.cf(1.0f / 256)); };
        const u32 lod = clamp(t.fadd(raw, delta), limit(0), limit(16));
        const u32 min = t.bit_extract(modes, t.cu(16), t.cu(4)), mag = t.bit_extract(modes, t.cu(20), t.c1);
        const u32 minifying = t.m.op(spv::Op::OpFOrdGreaterThan, t.t_bool, {lod, t.f_zero});
        linear = t.ine(t.sel(minifying, t.and_(min, t.c1), mag), t.c0);
        const u32 nearest = t.ext(GLSLstd450Ceil, t.t_f32, {t.fsub(lod, t.cf(0.5f))});
        level = t.m.op(spv::Op::OpConvertFToU, t.t_u32, {t.selb_f(t.ult(min, t.cu(4)), nearest, lod)});
    }
    // EXT_texture_mirror_clamp. The mirrored seam touches the first texel
    // centre. The far edge can still interpolate against the border.
    if (!cube) for (u32 k = 0; k < axes; ++k) {
        const u32 mode = t.bit_extract(modes, t.cu(4 * k), t.cu(4));
        const u32 size = t.ext(GLSLstd450UMax, t.t_u32, {t.shr(sizes[k], level), t.c1});
        const u32 half = divide(t.cf(0.5f), as_float(size));
        const u32 edge = t.selb_f(linear, t.f_one, t.fsub(t.f_one, half));
        const u32 x = r.coords[k], folded = t.fabs_(x);
        const u32 high = t.selb_f(t.ieq(mode, t.cu(4)), t.fadd(t.f_one, half), edge);
        const u32 mirror = t.bor(t.ieq(mode, t.c2), t.ieq(mode, t.cu(4)));
        r.coords[k] = t.selb_f(t.ieq(mode, t.c0), clamp(x, t.f_zero, edge), t.selb_f(mirror, clamp(folded, half, high), x));
    }
    return r;
}

// Keep a single texture operation for each guest instruction. A dynamic
// choice between two full sampling paths inside the game's texture loops
// can stall the GPU. The renderer selects the precompiled module using
// the bound sampler and texture view state, just as it selects alpha test.
template <typename Sample>
u32 sample_request(Tx& t, const Request& r, Sample sample) {
    if (r.fetch) return sample(r);
    t.result.iface.uses_sampling = true;
    if (!t.options.extended_sampling) return sample(r);
    const u32 params = t.iadd(t.cu(kSamplerParams), t.shl(t.shr(r.handle, t.cu(20)), t.c2));
    return sample(sampler_coordinates(t, r, params));
}


u32 sample_texture(Tx& t, const Request& r) {
    return sample_request(t, r, [&](const Request& req) {
        const auto access = [&] { return emit_typed(t, req); };
        return req.dref ? access() : typed_access(t, req.handle, t.t_v4f32, access);
    });
}

// Apply offsets in guest texels before finding the physical pixels belonging to that texel.
Request scaled_fetch(Tx& t, const Request& r) {
    Request out = r;
    for (u32 k = 0; k < 2; ++k) {
        u32 coordinate = out.coords[k];
        if (k < out.const_offsets.size() && out.const_offsets[k] != 0) coordinate = t.iadd(coordinate, t.cu(static_cast<u32>(out.const_offsets[k])));
        out.coords[k] = coordinate;
    }
    t.scale_coordinates(r.handle, false, out.coords[0], out.coords[1], r.lod);
    out.const_offsets.clear();
    return out;
}

// An animation frame can occupy several rows. Keep the vertex's own atlas UV
// (generic attribute 8) in both lookups, and blend the decoded samples.
u32 blend_vertex_animation(Tx& t, const Request& r, u32 current, bool rotation) {
    const u32 weight_bits = t.render_param(kVatWeightPush);
    const u32 start = t.m.current_label(), sample = t.m.new_id(), merge = t.m.new_id();
    const u32 active = t.ine(weight_bits, t.c0);
    t.m.selection_merge(merge);
    t.m.branch_conditional(active, sample, merge);
    t.m.label(sample);
    Request prior = r;
    prior.coords[1] = t.fadd(t.bits_to_f(t.input_component(0x104)), t.bits_to_f(t.render_param(kVatPhasePush)));
    const u32 previous = sample_texture(t, prior);
    u32 start_pose = current, endpoint = previous;
    if (rotation) {
        // The rotation atlas stores (q.xyz / q.w, q.w). The first three
        // channels can be much larger than one near a half-turn.
        const auto decode = [&](u32 packed) {
            const u32 w = t.m.op(spv::Op::OpCompositeExtract, t.t_f32, {packed, 3});
            const u32 scaled = t.m.op(spv::Op::OpVectorTimesScalar, t.t_v4f32, {packed, w});
            return t.m.op(spv::Op::OpCompositeInsert, t.t_v4f32, {w, scaled, 3});
        };
        start_pose = decode(current);
        endpoint = decode(previous);
        // q and -q describe the same rotation. Keep the short arc between them.
        const u32 dot = t.m.op(spv::Op::OpDot, t.t_f32, {start_pose, endpoint});
        const u32 opposite = t.m.op(spv::Op::OpFOrdLessThan, t.t_bool, {dot, t.f_zero});
        endpoint = t.m.op(spv::Op::OpSelect, t.t_v4f32, {opposite, t.m.op(spv::Op::OpFNegate, t.t_v4f32, {endpoint}), endpoint});
    }
    const u32 weight = t.bits_to_f(weight_bits);
    const u32 delta = t.m.op(spv::Op::OpFSub, t.t_v4f32, {endpoint, start_pose});
    u32 blended = t.m.op(spv::Op::OpFAdd, t.t_v4f32, {start_pose, t.m.op(spv::Op::OpVectorTimesScalar, t.t_v4f32, {delta, weight})});
    if (rotation) {
        // Normalization cancels in xyz/w. Only w needs the inverse length.
        // An exact half-turn has no finite encoding in this representation.
        const u32 w = t.m.op(spv::Op::OpCompositeExtract, t.t_f32, {blended, 3});
        const u32 valid = t.m.op(spv::Op::OpFOrdNotEqual, t.t_bool, {w, t.f_zero});
        const u32 length2 = t.m.op(spv::Op::OpDot, t.t_f32, {blended, blended});
        const u32 inverse = t.m.op(spv::Op::OpFDiv, t.t_f32, {t.f_one, t.selb_f(valid, w, t.f_one)});
        const u32 unit_w = t.fmul(w, t.ext(GLSLstd450InverseSqrt, t.t_f32, {t.selb_f(valid, length2, t.f_one)}));
        const u32 ratio = t.m.op(spv::Op::OpVectorTimesScalar, t.t_v4f32, {blended, inverse});
        const u32 packed = t.m.op(spv::Op::OpCompositeInsert, t.t_v4f32, {unit_w, ratio, 3});
        blended = t.m.op(spv::Op::OpSelect, t.t_v4f32, {valid, packed, current});
    }
    const u32 at_previous = t.m.op(spv::Op::OpFOrdEqual, t.t_bool, {weight, t.f_one});
    blended = t.m.op(spv::Op::OpSelect, t.t_v4f32, {at_previous, previous, blended});
    const u32 end = t.m.current_label();
    t.m.branch(merge);
    t.m.label(merge);
    return t.m.op(spv::Op::OpPhi, t.t_v4f32, {current, start, blended, end});
}

u32 emit(Tx& t, const Request& r) {
    if (r.fetch && (r.dim == D2 || r.dim == D2A) && r.offsets.empty()) {
        const Request scaled = scaled_fetch(t, r);  // once, before the typed variants: the scale does not depend on the numeric type of the view
        return typed_access(t, r.handle, t.t_v4f32, [&] { return emit_typed(t, scaled); });
    }
    if (r.dref) {
        const auto at = t.c2_static_offsets.find(r.handle);
        if (at != t.c2_static_offsets.end() && at->second >= 0x20 && at->second < 0x120 && (at->second - 0x20) % 8 == 0)
            t.result.iface.depth_compare_slots |= 1u << ((at->second - 0x20) / 8);
        return sample_texture(t, r);  // depth comparisons always sample a floating-point depth aspect
    }
    const u32 current = sample_texture(t, r);
    if (t.options.vertex_animation && !r.fetch && !r.gather && r.dim == D2) {
        const auto at = t.c2_static_offsets.find(r.handle);
        if (at != t.c2_static_offsets.end() && (at->second == 0x20 + 8 * kVatPositionSlot || at->second == 0x20 + 8 * kVatRotationSlot))
            return blend_vertex_animation(t, r, current, at->second == 0x20 + 8 * kVatRotationSlot);
    }
    return current;
}

// Packed offsets: 4-bit signed fields, one per coordinate, from one register (bit 0 x, bit 4 y, bit 8 z): constants when the register holds a known immediate (the usual case),
// else computed (usable by a gather only).
void take_offsets(Tx& t, Request& r, u32 reg, u32 count) {
    u32 known = 0;
    if (t.known_value(reg, known)) {
        for (u32 k = 0; k < count; ++k) r.const_offsets.push_back(static_cast<s32>((known >> (4 * k)) & 0xF) - (((known >> (4 * k)) & 8) ? 16 : 0));
        return;
    }
    const u32 packed = t.ld_reg(reg);
    for (u32 k = 0; k < count; ++k) r.offsets.push_back(t.as_s(t.bit_extract_s(packed, t.cu(4 * k), t.cu(4))));
}

u32 layer_to_float(Tx& t, u32 layer_bits) { return t.m.op(spv::Op::OpConvertUToF, t.t_f32, {layer_bits}); }

void write_components(Tx& t, u32 rd, u32 mask, u32 vec4) {
    for (u32 k = 0; k < 4; ++k) {
        if (!(mask & (1u << k))) continue;
        if (rd == kMxRZ) break;
        t.st_reg_f(rd++, t.m.op(spv::Op::OpCompositeExtract, t.t_f32, {vec4, k}));
    }
}

// TEXS and TLDS name their channels in a 3-bit field with the second destination register (Rd2 at 28..35): with Rd2 = RZ one or two channels go to Rd and Rd+1 (r, g, b, a, rg, ra,
// ga, ba); otherwise three or four, the first two to Rd and Rd+1 and the rest to Rd2 and Rd2+1 (rgb, rga, rba, gba, rgba).
bool write_compact(Tx& t, const MxInst& i, u32 vec4) {
    static const std::vector<u32> one[8] = {{0}, {1}, {2}, {3}, {0, 1}, {0, 3}, {1, 3}, {2, 3}};
    static const std::vector<u32> many[5] = {{0, 1, 2}, {0, 1, 3}, {0, 2, 3}, {1, 2, 3}, {0, 1, 2, 3}};
    const u32 select = field(i, 50, 3), rd2 = field(i, 28, 8);
    std::vector<u32> channels;
    if (rd2 == kMxRZ) {
        channels = one[select];
    } else {
        if (select > 4) {
            t.note_unsupported(std::format("{} channel selection {} with a second destination", shader_op_name(i), select));
            return false;
        }
        channels = many[select];
    }
    for (u32 k = 0; k < channels.size(); ++k) {
        const u32 reg = k < 2 ? (i.rd() == kMxRZ ? kMxRZ : i.rd() + k) : (rd2 == kMxRZ ? kMxRZ : rd2 + (k - 2));
        if (reg != kMxRZ) t.st_reg_f(reg, t.m.op(spv::Op::OpCompositeExtract, t.t_f32, {vec4, channels[k]}));
    }
    return true;
}

// ---- TEXS: the compact sample --------------------------------------------------------------------------------------------------------------------------

void op_texs(Tx& t, const MxInst& i) {
    // TEXS.<mode> Rd, Rd2, Ra, Rb: the texture handle at constant bank 2 byte (13-bit index at 36) * 4; the mode 53..56 names the dimension and what Ra and Rb hold; the
    // channels 50..52 and Rd2 28..35 say where the results go; bit 59 clear is the half-float variant (results packed in pairs), not built (every word of the game has it set,
    // so its results are 32-bit floats). Registers are read in sequence (Ra, Ra+1, ...; Rb, Rb+1, ...).
    if (!t.bits_ok(i, span(20, 8) | span(28, 8) | span(36, 13) | span(49, 4) | span(53, 4) | bit(59))) return;
    if (!flag(i, 59)) {
        t.note_unsupported("TEXS with half-float results");
        return;
    }
    Request r;
    r.handle = t.cbuf_word(2, field(i, 36, 13) * 4);
    Seq a{i.ra()}, b{i.rb()};
    auto fa = [&] { return t.ld_reg_f(a.take()); };
    auto fb = [&] { return t.ld_reg_f(b.take()); };
    auto layer = [&] { return layer_to_float(t, t.ld_reg(a.take())); };
    switch (field(i, 53, 4)) {
        case 0: r.dim = D1; r.coords = {fa()}; r.lod_mode = Lod::Zero; break;
        case 1: r.dim = D2; r.coords = {fa(), fb()}; break;
        case 2: r.dim = D2; r.coords = {fa(), fb()}; r.lod_mode = Lod::Zero; break;
        case 3: { r.dim = D2; const u32 x = fa(), y = fa(); r.coords = {x, y}; r.lod_mode = Lod::Level; r.lod = fb(); break; }
        case 4: { r.dim = D2; const u32 x = fa(), y = fa(); r.coords = {x, y}; r.dref = fb(); break; }
        case 5: { r.dim = D2; const u32 x = fa(), y = fa(); r.coords = {x, y}; r.lod_mode = Lod::Level; r.lod = fb(); r.dref = fb(); break; }  // the level, then the reference, as in TEX
        case 6: { r.dim = D2; const u32 x = fa(), y = fa(); r.coords = {x, y}; r.dref = fb(); r.lod_mode = Lod::Zero; break; }
        case 7: { r.dim = D2A; const u32 l = layer(); const u32 x = fa(); const u32 y = fb(); r.coords = {x, y, l}; break; }
        case 8: { r.dim = D2A; const u32 l = layer(); const u32 x = fa(); const u32 y = fb(); r.coords = {x, y, l}; r.lod_mode = Lod::Zero; break; }
        case 9: { r.dim = D2A; const u32 l = layer(); const u32 x = fa(); const u32 y = fb(); r.coords = {x, y, l}; r.dref = fb(); r.lod_mode = Lod::Zero; break; }
        case 10: { r.dim = D3; const u32 x = fa(), y = fa(); r.coords = {x, y, fb()}; break; }
        case 11: { r.dim = D3; const u32 x = fa(), y = fa(); r.coords = {x, y, fb()}; r.lod_mode = Lod::Zero; break; }
        case 12: { r.dim = DC; const u32 x = fa(), y = fa(); r.coords = {x, y, fb()}; break; }
        case 13: { r.dim = DC; const u32 x = fa(), y = fa(); r.coords = {x, y, fb()}; r.lod_mode = Lod::Level; r.lod = fb(); break; }
        default: t.note_unsupported(std::format("TEXS target {}", field(i, 53, 4))); return;
    }
    // The sample is made for every invocation (it needs the quad's derivatives); the registers keep their values where the guard is false (st_reg's select).
    write_compact(t, i, emit(t, r));
}

// ---- TLDS: the compact fetch -----------------------------------------------------------------------------------------------------------------------

void op_tlds(Tx& t, const MxInst& i) {
    // TLDS.<mode> Rd, Rd2, Ra, Rb: like TEXS with integer coordinates and an explicit level; mode 53..56: 0 1D level 0, 1 1D with a level, 2 2D level 0, 4 2D level 0 with an
    // offset, 5 2D with a level, 6 2D multisample, 7 3D level 0, 8 2D array level 0, 12 2D with a level and an offset. Bit 59 as in TEXS.
    if (!t.bits_ok(i, span(20, 8) | span(28, 8) | span(36, 13) | span(49, 4) | span(53, 4) | bit(59))) return;
    if (!flag(i, 59)) {
        t.note_unsupported("TLDS with half-float results");
        return;
    }
    Request r;
    r.fetch = true;
    r.handle = t.cbuf_word(2, field(i, 36, 13) * 4);
    Seq a{i.ra()}, b{i.rb()};
    auto ra = [&] { return t.ld_reg(a.take()); };
    auto rb = [&] { return t.ld_reg(b.take()); };
    switch (field(i, 53, 4)) {
        case 0: r.dim = D1; r.coords = {ra()}; break;
        case 1: r.dim = D1; r.coords = {ra()}; r.lod = rb(); break;
        case 2: r.dim = D2; r.coords = {ra(), rb()}; break;
        case 4: { r.dim = D2; const u32 x = ra(), y = ra(); r.coords = {x, y}; take_offsets(t, r, b.take(), 2); break; }
        case 5: { r.dim = D2; const u32 x = ra(), y = ra(); r.coords = {x, y}; r.lod = rb(); break; }
        case 7: { r.dim = D3; const u32 x = ra(), y = ra(); r.coords = {x, y, rb()}; break; }
        case 8: { r.dim = D2A; const u32 y = rb(), z = rb(); const u32 l = ra(); r.coords = {y, z, l}; break; }
        case 12: { r.dim = D2; const u32 x = ra(), y = ra(); r.coords = {x, y}; r.lod = rb(); take_offsets(t, r, b.take(), 2); break; }
        default: t.note_unsupported(std::format("TLDS target {}", field(i, 53, 4))); return;
    }
    write_compact(t, i, emit(t, r));
}

// ---- TEX, TLD with their bindless forms ----------------------------------------------------------------------------------------------------------------

bool dimension_of(Tx& t, const MxInst& i, u32 code, Request& r) {
    switch (code) {
        case 0: r.dim = D1; return true;
        case 2: r.dim = D2; return true;
        case 3: r.dim = D2A; return true;
        case 4: r.dim = D3; return true;
        case 6: r.dim = DC; return true;
        case 7: r.dim = DCA; return true;
        default: t.note_unsupported(std::format("{} of dimension {}", shader_op_name(i), code)); return false;
    }
}

void op_tex(Tx& t, const MxInst& i) {
    // TEX.<lod> Rd, Ra, Rb (immediate handle: 13-bit index at 36) and TEXB (bindless: the handle is the first of the Rb registers). dim 28..30 (0 1D, 2 2D, 3 2D array, 4 3D, 6
    // cube, 7 cube array), channels 31..34 (one destination register per set bit, from Rd), dc 50 (depth compare), predicate result 51..53 (not built), offsets (aoffi: 54
    // for TEX, 36 for TEXB), the level mode (TEX: 55..57, TEXB: 37..39): 0 implicit, 1 level 0, 2 bias, 3 level, 6 and 7 not built. Ra holds the array index (first) and the
    // coordinates; Rb the level or bias, then the packed offsets, then the compare reference. The game's words: 2D and cube, implicit, bias, level, level 0, with offsets.
    const bool bindless = i.form == MxForm::Bindless;
    if (!t.bits_ok(i, bindless ? (span(20, 21) | span(49, 5)) : (span(20, 39)))) return;
    const unsigned lod_bit = bindless ? 37 : 55, offset_bit = bindless ? 36 : 54;
    if (flag(i, 35) || field(i, 51, 3) != kMxPT || flag(i, bindless ? 40 : 58)) {
        t.note_unsupported(std::format("{} with ndv, a predicate result or a level clamp", shader_op_name(i)));
        return;
    }
    Request r;
    if (!dimension_of(t, i, field(i, 28, 3), r)) return;
    const u32 mode = field(i, lod_bit, 3);
    Seq a{i.ra()}, b{i.rb()};
    r.handle = bindless ? t.ld_texture_handle(b.take()) : t.cbuf_word(2, field(i, 36, 13) * 4);
    u32 layer = 0;
    if (r.dim == D2A || r.dim == DCA) layer = layer_to_float(t, t.ld_reg(a.take()));
    const u32 count = r.dim == D1 ? 1 : (r.dim == D2 || r.dim == D2A ? 2 : 3);
    for (u32 k = 0; k < count; ++k) r.coords.push_back(t.ld_reg_f(a.take()));
    if (layer) r.coords.push_back(layer);
    switch (mode) {
        case 0: break;
        case 1: r.lod_mode = Lod::Zero; break;
        case 2: r.lod_mode = Lod::Bias; r.lod = t.ld_reg_f(b.take()); break;
        case 3: r.lod_mode = Lod::Level; r.lod = t.ld_reg_f(b.take()); break;
        default: t.note_unsupported(std::format("{} level mode {}", shader_op_name(i), mode)); return;
    }
    if (flag(i, offset_bit)) {
        if (r.dim == DC || r.dim == DCA) {
            t.note_unsupported("a texture offset on a cube");
            return;
        }
        take_offsets(t, r, b.take(), count);
    }
    if (flag(i, 50)) r.dref = t.ld_reg_f(b.take());
    write_components(t, i.rd(), field(i, 31, 4), emit(t, r));
}

void op_tld(Tx& t, const MxInst& i) {
    // TLD.<lod> Rd, Ra, Rb (immediate handle) and TLDB (bindless): integer coordinates; dim 28..30 and channels 31..34 as TEX; toff 35 (packed offsets), ms 50 (a sample index:
    // not built, set 0 has no multisampled images), cl 54 (a level clamp: not built), the level bit 55 (set: the level is in Rb). Ra is the array index (first) and the
    // coordinates, Rb the (bindless handle first), the level, then the offsets.
    const bool bindless = i.form == MxForm::Bindless;
    if (!t.bits_ok(i, bindless ? (span(20, 16) | span(35, 1) | span(49, 7)) : span(20, 36))) return;
    if (flag(i, 50) || flag(i, 54) || field(i, 51, 3) != kMxPT) {
        t.note_unsupported(std::format("{} with a multisample index, a level clamp or a predicate result", shader_op_name(i)));
        return;
    }
    Request r;
    r.fetch = true;
    if (!dimension_of(t, i, field(i, 28, 3), r)) return;
    if (r.dim == DC || r.dim == DCA) {
        t.note_unsupported("TLD of a cube");
        return;
    }
    Seq a{i.ra()}, b{i.rb()};
    r.handle = bindless ? t.ld_texture_handle(b.take()) : t.cbuf_word(2, field(i, 36, 13) * 4);
    u32 layer = 0;
    if (r.dim == D2A) layer = t.ld_reg(a.take());
    const u32 count = r.dim == D1 ? 1 : (r.dim == D2 || r.dim == D2A ? 2 : 3);
    for (u32 k = 0; k < count; ++k) r.coords.push_back(t.ld_reg(a.take()));
    if (r.dim == D2A) r.coords.push_back(layer);  // the layer is the last coordinate
    if (flag(i, 55)) r.lod = t.ld_reg(b.take());
    if (flag(i, 35)) take_offsets(t, r, b.take(), count);
    write_components(t, i.rd(), field(i, 31, 4), emit(t, r));
}

// ---- TLD4: the gather ---------------------------------------------------------------------------------------------------------------------------------

void op_tld4(Tx& t, const MxInst& i) {
    // TLD4.<R|G|B|A>[.PTP] Rd, Ra, Rb: the immediate-handle form (the handle at bank 2, index at 36), a 2D gather of one component (56..57) of the four texels around the
    // coordinates (Ra, Ra+1), the channels 31..34 written to registers from Rd in order. The offset mode at 54..55 is 0 none, 1 AOFFI, 2 PTP: per-texel offsets, four (x, y)
    // pairs in the two registers Rb and Rb+1, one signed byte each, in the order x0 y0 x1 y1, x2 y2 x3 y3 (read so, the game's offsets form a cross of four texels at
    // distance 4; read as nibbles they are noise). Result j is texel i0j0 of the footprint (the gather's fourth component) moved by offset j, never corner j: GLSL's textureGatherOffsets and
    // Vulkan's ConstOffsets say so, and Mesa NAK gives their offsets to this mode unchanged. Not built, because the game has none: AOFFI (the
    // packing of its single register is not settled), a depth compare, arrays, other dimensions, the bindless form (its fields are elsewhere), ndv.
    if (i.form != MxForm::None) {
        t.note_unsupported(std::format("{} (the bindless form)", shader_op_name(i)));
        return;
    }
    if (!t.bits_ok(i, span(20, 8) | span(28, 8) | span(36, 13) | span(49, 2) | span(51, 7))) return;
    const u32 offset_mode = field(i, 54, 2);
    if (field(i, 28, 3) != 2 || flag(i, 35) || flag(i, 50) || field(i, 51, 3) != kMxPT || (offset_mode != 0 && offset_mode != 2)) {
        t.note_unsupported(std::format("TLD4 of dimension {}, with ndv {}, a depth compare {} or offset mode {}", field(i, 28, 3), flag(i, 35), flag(i, 50), offset_mode));
        return;
    }
    Request r;
    r.dim = D2;
    r.handle = t.cbuf_word(2, field(i, 36, 13) * 4);
    const u32 component = field(i, 56, 2);
    const u32 x = t.ld_reg_f(i.ra()), y = t.ld_reg_f(i.ra() == kMxRZ ? kMxRZ : i.ra() + 1);
    r.coords = {x, y};
    r.gather = true;
    u32 offset_scale = 0;
    if (offset_mode != 0) {
        const u32 index = t.ext(38, t.t_u32, {t.and_(r.handle, t.cu(0xfffff)), t.cu(kSampledArrayCount - 1)});
        const u32 scaled = t.ine(t.and_(t.scale_word(index), t.cu(kTypeTableScaled)), t.c0);
        offset_scale = t.sel(scaled, t.render_param(6), t.cu(RenderScale::unit));
    }
    const u32 bits = sample_request(t, r, [&](const Request& req) {
        const u32 coord = make_coord(t, req);
        return typed_access(t, r.handle, t.t_v4f32, [&] {
            const u32 combined = t.sampled_image_of(D2, r.handle);
            // an integer texture (TranslateOptions::unsigned_textures): gathered as its sampled type, kept as the same bits
            const int kind = t.texture_kind(r.handle);
            const u32 gather_type = kind == 0 ? t.t_v4f32 : t.m.type_vector(kind == 1 ? t.t_u32 : t.t_s32, 4);
            auto gather = [&](std::vector<u32> ops) {
                const u32 value = t.m.op(spv::Op::OpImageGather, gather_type, ops);
                return kind == 0 ? value : t.m.op(spv::Op::OpBitcast, t.t_v4f32, {value});
            };
            u32 result;
            if (offset_mode == 0) {
                result = gather({combined, coord, t.cu(component)});
            } else {
                t.m.capability(spv::Capability::ImageGatherExtended);
                u32 texel[4];
                for (u32 j = 0; j < 4; ++j) {
                    // the signed byte of the offset (x for even, y for odd entries 2j and 2j + 1), six bits wide
                    const u32 packed = t.ld_reg(i.rb() == kMxRZ ? kMxRZ : i.rb() + (j >> 1));
                    const u32 ox = t.as_s(t.scaled_edge(t.bit_extract_s(packed, t.cu((j & 1) * 16), t.cu(6)), offset_scale)), oy = t.as_s(t.scaled_edge(t.bit_extract_s(packed, t.cu((j & 1) * 16 + 8), t.cu(6)), offset_scale));
                    const u32 offset = t.m.op(spv::Op::OpCompositeConstruct, t.t_v2s32, {ox, oy});
                    const u32 gathered = gather({combined, coord, t.cu(component), 0x10u, offset});
                    texel[j] = t.m.op(spv::Op::OpCompositeExtract, t.t_f32, {gathered, 3});
                }
                result = t.m.op(spv::Op::OpCompositeConstruct, t.t_v4f32, {texel[0], texel[1], texel[2], texel[3]});
            }
            return result;
        });
    });
    write_components(t, i.rd(), field(i, 31, 4), bits);
}

// ---- TLD4S: the compact gather ----------------------------------------------------------------------------------------------------------------------

void op_tld4s(Tx& t, const MxInst& i) {
    // TLD4S Rd, Rd2, Ra, Rb: a 2D gather of one component (52..53) with the handle at (13-bit index at 36) * 4; dc 50 (compare reference in Rb), aoffi 51 (not built), results
    // for the four texels in Rd, Rd+1 and (when Rd2 at 28 is not RZ) Rd2, Rd2+1, as 32-bit floats. Bit 55 set is the half-float variant of newer chips (envytools: "f16", SM60 only;
    // not built): the game's words have it clear, and the code after them uses the four results as separate 32-bit floats.
    if (!t.bits_ok(i, span(20, 8) | span(28, 8) | span(36, 13) | span(49, 5) | bit(55))) return;
    if (flag(i, 55) || flag(i, 51)) {
        t.note_unsupported("TLD4S with half-float results or offsets");
        return;
    }
    Request r;
    r.gather = true;
    r.dim = D2;
    r.handle = t.cbuf_word(2, field(i, 36, 13) * 4);
    r.component = field(i, 52, 2);
    Seq a{i.ra()}, b{i.rb()};
    if (flag(i, 50)) {
        const u32 x = t.ld_reg_f(a.take()), y = t.ld_reg_f(a.take());
        r.coords = {x, y};
        r.dref = t.ld_reg_f(b.take());
    } else {
        const u32 x = t.ld_reg_f(a.take()), y = t.ld_reg_f(b.take());
        r.coords = {x, y};
    }
    const u32 result = emit(t, r);
    const u32 rd2 = field(i, 28, 8);
    auto put = [&](u32 reg, u32 channel) {
        if (reg != kMxRZ) t.st_reg_f(reg, t.m.op(spv::Op::OpCompositeExtract, t.t_f32, {result, channel}));
    };
    put(i.rd(), 0);
    if (i.rd() != kMxRZ) put(i.rd() + 1, 1);
    if (rd2 != kMxRZ) {
        put(rd2, 2);
        put(rd2 + 1, 3);
    }
}

// ---- TXQ and TMML ---------------------------------------------------------------------------------------------------------------------------------

// The view type of every texture id (0 1D, 1 2D, 2 2D array, 3 3D, 4 cube, 5 cube array) as set 0 binding 12 holds it: a size query has no dimension field, and the descriptor
// arrays are by dimension.
// (Tx::type_table_word reads the word; its bit 8 is the scaled flag of internal resolution scaling, so the view type is the low byte: every switch on the word masks it with 0xFF.)

// Physical mip extents lose rounding information. Return the dimensions of the original guest level.
void guest_view_size(Tx& t, const u32 (&outputs)[4], u32 index, u32 type_word, u32 lod) {
    const u32 fix = t.m.new_id(), merge = t.m.new_id();
    const u32 scaled = t.band(t.ult(t.cu(RenderScale::unit), t.render_param(6)), t.ine(t.and_(type_word, t.cu(kTypeTableScaled)), t.c0));
    t.m.selection_merge(merge);
    t.m.branch_conditional(scaled, fix, merge);
    t.m.label(fix);
    const u32 size = t.type_table_word(t.iadd(t.cu(kTypeTableViewSizes), index));
    const u32 level = t.ext(38, t.t_u32, {t.iadd(t.shr(type_word, t.cu(kTypeTableLevelShift)), lod), t.cu(31)});
    for (u32 axis = 0; axis < 2; ++axis) {
        const u32 base = axis == 0 ? t.and_(size, t.cu(0xffff)) : t.shr(size, t.cu(16));
        const u32 dimension = t.ext(41, t.t_u32, {t.shr(base, level), t.c1});
        t.m.op_void(spv::Op::OpStore, {outputs[axis], dimension});
    }
    t.m.branch(merge);
    t.m.label(merge);
}

void op_txq(Tx& t, const MxInst& i) {
    // TXQ.<DIMENSION> Rd, [Ra]: the query at 22..27 (1: the size), the channels at 31..34 (x width, y height, z depth or layers, w the number of levels); the handle is at bank 2
    // (13-bit index at 36) or, bindless, in Ra, then the level in Ra (the next register for a bindless handle). The texture's dimension comes from the type table.
    const bool bindless = i.form == MxForm::Bindless;
    if (!t.bits_ok(i, span(22, 6) | span(31, 4) | (bindless ? 0 : span(36, 13)) | bit(49))) return;
    if (field(i, 22, 6) != 1) {
        t.note_unsupported(std::format("TXQ query {}", field(i, 22, 6)));
        return;
    }
    t.m.capability(spv::Capability::ImageQuery);
    Seq a{i.ra()};
    const u32 offset = bindless ? 0 : field(i, 36, 13) * 4;
    const u32 handle = bindless ? t.ld_texture_handle(a.take()) : t.cbuf_word(2, offset);
    const u32 lod = t.ld_reg(a.take());
    const u32 mask = field(i, 31, 4);
    u32 outputs[4];
    for (u32& o : outputs) o = t.m.local_variable(t.p_func_u32, t.c0);
    // An image handle (bank 2 at 0x120 + 8 i, where the runtime writes them: vk_draw.cpp handles_used) names a storage image: GLSLC's imageSize is a TXQ of it. Its size is the
    // storage image's (OpImageQuerySize: an image view of one level, the NVN image's), at the level in Ra relative to it, and its levels are 1; the array that holds it is the
    // image half of the type table. Before M4l the query went to the sampled arrays, which hold nothing under an image id: every size was 0 (the curtain scene's mip-chain
    // stage 01f7b49eaaee then wrote none of its levels).
    if (!bindless && offset >= 0x120 && offset < 0x320 && (offset - 0x120) % 8 == 0) {
        ++t.result.iface.image_size_query_sites;
        const u32 id = t.ext(38, t.t_u32, {t.and_(handle, t.cu(0xFFFFF)), t.cu(kStorageArrayCount - 1)});
        const u32 index = t.iadd(id, t.cu(kSampledArrayCount)), image_word = t.type_table_word(index);
        const u32 image_type = t.and_(image_word, t.cu(0xFF));
        const u32 merge = t.m.new_id(), fallback = t.m.new_id();
        u32 labels[5];
        for (u32& l : labels) l = t.m.new_id();
        t.m.selection_merge(merge);
        std::vector<u32> switch_ops{image_type, fallback};
        for (u32 k = 0; k < 5; ++k) {
            switch_ops.push_back(k);
            switch_ops.push_back(labels[k]);
        }
        t.m.op_void(spv::Op::OpSwitch, switch_ops);
        for (u32 k = 0; k < 5; ++k) {  // storage arrays 0 1D, 1 2D, 2 2D array, 3 3D, 4 cube as 2D array (shader_translate_mem.cpp storage_image_of)
            t.m.label(labels[k]);
            const u32 parts = k == 0 ? 1 : k == 1 ? 2 : 3;
            const u32 scaled = k == 0 ? 1 : k == 3 ? 3 : 2;  // the components a level halves (not the layers of an array)
            const u32 size = t.m.op(spv::Op::OpImageQuerySize, parts == 1 ? t.t_s32 : parts == 2 ? t.t_v2s32 : t.t_v3s32, {t.storage_image_of(k, handle)});
            const u32 width = t.as_u(parts == 1 ? size : t.m.op(spv::Op::OpCompositeExtract, t.t_s32, {size, 0u}));
            const u32 bound = t.ine(width, t.c0);  // a null descriptor (nothing bound under the id) has size 0 and no levels, as an unbound image has
            for (u32 c = 0; c < 3; ++c) {
                u32 v = c < parts ? t.as_u(parts == 1 ? size : t.m.op(spv::Op::OpCompositeExtract, t.t_s32, {size, c})) : (c == 2 && parts == 2 ? t.c1 : t.c0);
                if (c < scaled) v = t.sel(bound, t.ext(41, t.t_u32, {t.shr(v, lod), t.c1}), t.c0);  // UMax: a level is at least one texel across
                else if (c >= parts) v = t.sel(bound, v, t.c0);
                t.m.op_void(spv::Op::OpStore, {outputs[c], v});
            }
            t.m.op_void(spv::Op::OpStore, {outputs[3], t.sel(bound, t.c1, t.c0)});
            t.m.branch(merge);
        }
        t.m.label(fallback);
        t.m.branch(merge);
        t.m.label(merge);
        guest_view_size(t, outputs, index, image_word, lod);
        u32 rd = i.rd();
        for (u32 k = 0; k < 4; ++k) {
            if (!(mask & (1u << k))) continue;
            if (rd == kMxRZ) break;
            t.st_reg(rd++, t.m.op(spv::Op::OpLoad, t.t_u32, {outputs[k]}));
        }
        return;
    }
    const u32 index = t.ext(38, t.t_u32, {t.and_(handle, t.cu(0xFFFFF)), t.cu(kSampledArrayCount - 1)});
    const u32 word = t.type_table_word(index);
    const u32 type = t.and_(word, t.cu(0xFF));
    const u32 merge = t.m.new_id();
    std::vector<u32> labels(6);
    for (u32& l : labels) l = t.m.new_id();
    const u32 fallback = t.m.new_id();
    t.m.selection_merge(merge);
    std::vector<u32> switch_ops{type, fallback};
    for (u32 k = 0; k < 6; ++k) {
        switch_ops.push_back(k);
        switch_ops.push_back(labels[k]);
    }
    t.m.op_void(spv::Op::OpSwitch, switch_ops);
    for (u32 k = 0; k < 6; ++k) {
        t.m.label(labels[k]);
        typed_access(t, handle, t.t_u32, [&] {
            const u32 image = t.image_of(k, handle);
            const u32 size = t.m.op(spv::Op::OpImageQuerySizeLod, k == D1 ? t.t_s32 : ((k == D2 || k == DC) ? t.t_v2s32 : t.t_v3s32), {image, t.as_s(lod)});
            const u32 parts = k == D1 ? 1 : ((k == D2 || k == DC) ? 2 : 3);
            for (u32 c = 0; c < 3; ++c) {
                u32 v = t.c0;
                if (c < parts) v = t.as_u(parts == 1 ? size : t.m.op(spv::Op::OpCompositeExtract, t.t_s32, {size, c}));
                else if (c == 2 && parts == 2) v = t.c1;
                t.m.op_void(spv::Op::OpStore, {outputs[c], v});
            }
            t.m.op_void(spv::Op::OpStore, {outputs[3], t.m.op(spv::Op::OpImageQueryLevels, t.t_u32, {image})});
            return t.c0;
        });
        t.m.branch(merge);
    }
    t.m.label(fallback);
    t.m.branch(merge);
    t.m.label(merge);
    guest_view_size(t, outputs, index, word, lod);
    u32 rd = i.rd();
    for (u32 k = 0; k < 4; ++k) {
        if (!(mask & (1u << k))) continue;
        if (rd == kMxRZ) break;
        t.st_reg(rd++, t.m.op(spv::Op::OpLoad, t.t_u32, {outputs[k]}));
    }
}

void op_tmml(Tx& t, const MxInst& i) {
    // TMML.LOD Rd, Ra, [Rb]: the level of detail a sample at the coordinates would use (a fragment stage's derivatives): the channels 31..34, dim 28..30 as TEX, the handle at bank
    // 2 (13-bit index at 36) or bindless (the first of the Rb registers); Ra holds the coordinates. The channels are the two levels in fixed point with
    // eight fractional bits: x the unclamped one (signed), y the clamped one (unsigned). The mask names channels, not positions: mask 2 writes the clamped level to Rd (nouveau's
    // handleTXLQ; the game converts it as unsigned, so the negative unclamped level of a magnified texture would become a huge one).
    const bool bindless = i.form == MxForm::Bindless;
    if (!t.bits_ok(i, span(20, 8) | span(28, 8) | (bindless ? 0 : span(36, 13)) | bit(35) | bit(49))) return;
    if (t.stage.kind != ShaderKind::Pixel) {
        t.note_unsupported("TMML outside a pixel stage");
        return;
    }
    if (flag(i, 35)) {
        t.note_unsupported("TMML with ndv");
        return;
    }
    Request r;
    if (!dimension_of(t, i, field(i, 28, 3), r)) return;
    if (r.dim == D2A || r.dim == DCA) {
        t.note_unsupported("TMML of an array");
        return;
    }
    Seq a{i.ra()}, b{i.rb()};
    r.handle = bindless ? t.ld_texture_handle(b.take()) : t.cbuf_word(2, field(i, 36, 13) * 4);
    const u32 count = r.dim == D1 ? 1 : (r.dim == D2 ? 2 : 3);
    for (u32 k = 0; k < count; ++k) r.coords.push_back(t.ld_reg_f(a.take()));
    t.m.capability(spv::Capability::ImageQuery);
    t.result.iface.uses_sampling = true;
    if (t.options.extended_sampling) normalize_rectangle(t, r);
    const u32 lod = typed_access(t, r.handle, t.t_v2f32, [&] { return t.m.op(spv::Op::OpImageQueryLod, t.t_v2f32, {t.sampled_image_of(r.dim, r.handle), make_coord(t, r)}); });
    const u32 x = t.m.op(spv::Op::OpCompositeExtract, t.t_f32, {lod, 0}), y = t.m.op(spv::Op::OpCompositeExtract, t.t_f32, {lod, 1});
    const u32 scale = t.cf(256.0f);
    const u32 unclamped = t.as_u(t.m.op(spv::Op::OpConvertFToS, t.t_s32, {t.fmul(y, scale)})), clamped = t.as_u(t.m.op(spv::Op::OpConvertFToS, t.t_s32, {t.fmul(x, scale)}));
    u32 rd = i.rd();
    const u32 mask = field(i, 31, 4);
    for (u32 k = 0; k < 4; ++k) {
        if (!(mask & (1u << k))) continue;
        if (rd == kMxRZ) break;
        t.st_reg(rd++, k == 0 ? unclamped : (k == 1 ? clamped : t.c0));
    }
}

}  // namespace

// ---- internal resolution scaling (shader_translate.h, RESOLUTION SCALING) ------------------------------------------------------------------------------------

u32 Tx::type_table_word(u32 index) {
    if (!type_table_var) {
        const u32 array = m.type_runtime_array(t_u32);
        m.decorate(array, spv::Decoration::ArrayStride, {4});
        const u32 block = m.type_struct({array});
        m.decorate(block, spv::Decoration::Block);
        m.member_decorate(block, 0, spv::Decoration::Offset, {0});
        m.member_decorate(block, 0, spv::Decoration::NonWritable);
        type_table_var = m.global_variable(m.type_pointer(spv::StorageClass::StorageBuffer, block), spv::StorageClass::StorageBuffer);
        m.decorate(type_table_var, spv::Decoration::DescriptorSet, {0});
        m.decorate(type_table_var, spv::Decoration::Binding, {12});
        interface_ids.push_back(type_table_var);
    }
    const u32 chain = m.op(spv::Op::OpAccessChain, m.type_pointer(spv::StorageClass::StorageBuffer, t_u32), {type_table_var, c0, index});
    return m.op(spv::Op::OpLoad, t_u32, {chain});
}

// Native-resolution runs bypass the descriptor lookup.
u32 Tx::scale_word(u32 table_index) {
    const u32 header = m.current_label(), lookup = m.new_id(), merge = m.new_id();
    const u32 enabled = ult(cu(RenderScale::unit), render_param(6));
    m.selection_merge(merge);
    m.branch_conditional(enabled, lookup, merge);
    m.label(lookup);
    const u32 word = type_table_word(table_index);
    m.branch(merge);
    m.label(merge);
    return m.op(spv::Op::OpPhi, t_u32, {word, lookup, c0, header});
}

// Same pixel-centre rule as RenderScale::edge, including negative fetch and gather offsets.
u32 Tx::scaled_edge(u32 coordinate, u32 sixths) {
    const u32 bias = sel(slt(as_s(coordinate), as_s(c0)), cu(static_cast<u32>(-3)), cu(2));
    const u32 biased = iadd(imul(coordinate, sixths), bias);
    return as_u(m.op(spv::Op::OpSDiv, t_s32, {as_s(biased), as_s(cu(RenderScale::unit))}));
}

u32 Tx::scale_coordinates(u32 handle, bool image, u32& x, u32& y, u32 lod) {
    const u32 id = ext(38, t_u32, {and_(handle, cu(0xfffff)), cu((image ? kStorageArrayCount : kSampledArrayCount) - 1)});
    const u32 index = image ? iadd(cu(kSampledArrayCount), id) : id;
    const u32 word = scale_word(index), n = render_param(6), unit = cu(RenderScale::unit);
    const u32 before = m.current_label(), convert = m.new_id(), merge = m.new_id(), scaled = ine(and_(word, cu(kTypeTableScaled)), c0);
    m.selection_merge(merge);
    m.branch_conditional(scaled, convert, merge);
    m.label(convert);
    const u32 pass_matches = stage.kind == ShaderKind::Pixel ? ieq(render_param(7), n) : c_false;
    const u32 dispatch = stage.kind == ShaderKind::Compute ? render_param(10) : c0;
    const u32 guest_coord[] = {x, y};
    u32 start[2], end[2];
    for (u32 axis = 0; axis < 2; ++axis) {
        start[axis] = scaled_edge(guest_coord[axis], n);
        end[axis] = scaled_edge(iadd(guest_coord[axis], c1), n);
    }
    // Vulkan halves the allocated base image at each level. Correct the last block
    // to the actual mip edge, as for transfers in VkImageRec::scaled_offset.
    const u32 level = ext(38, t_u32, {iadd(shr(word, cu(kTypeTableLevelShift)), lod ? lod : c0), cu(31)});
    const u32 mip = m.new_id(), ready = m.new_id(), needs_mip = ine(level, c0);
    m.selection_merge(ready);
    m.branch_conditional(needs_mip, mip, ready);
    m.label(mip);
    const u32 size = type_table_word(iadd(cu(kTypeTableViewSizes), index));
    u32 mip_start[2], mip_end[2];
    for (u32 axis = 0; axis < 2; ++axis) {
        const u32 base = axis == 0 ? and_(size, cu(0xffff)) : shr(size, cu(16));
        const u32 logical = ext(41, t_u32, {shr(base, level), c1});
        const u32 physical = ext(41, t_u32, {shr(scaled_edge(base, n), level), c1});
        const u32 delta = isub(physical, scaled_edge(logical, n));
        const u32 coord = as_s(guest_coord[axis]);
        mip_start[axis] = iadd(start[axis], sel(slt(coord, as_s(logical)), c0, delta));
        mip_end[axis] = iadd(end[axis], sel(slt(coord, as_s(isub(logical, c1))), c0, delta));
    }
    m.branch(ready);
    m.label(ready);
    for (u32 axis = 0; axis < 2; ++axis) {
        start[axis] = m.op(spv::Op::OpPhi, t_u32, {mip_start[axis], mip, start[axis], convert});
        end[axis] = m.op(spv::Op::OpPhi, t_u32, {mip_end[axis], mip, end[axis], convert});
    }
    u32 mapped[2], valid = c_true;
    for (u32 axis = 0; axis < 2; ++axis) {
        const u32 count = isub(end[axis], start[axis]);
        u32 sub = c0;
        if (stage.kind == ShaderKind::Pixel) {
            const u32 pixel = m.op(spv::Op::OpConvertFToU, t_u32, {frag_coord_raw(axis)});
            const u32 owner = m.op(spv::Op::OpUDiv, t_u32, {iadd(imul(pixel, unit), cu(RenderScale::unit / 2)), n});
            sub = sel(pass_matches, isub(pixel, scaled_edge(owner, n)), c0);
        } else if (stage.kind == ShaderKind::Compute) {
            sub = axis == 0 ? and_(dispatch, cu(0xffff)) : shr(dispatch, cu(16));
        }
        // Fractional scales alternate narrow and wide texels. A neighbour fetch stays in
        // its own block. An extra compute lane must skip the store, not overwrite a neighbour.
        if (image && stage.kind == ShaderKind::Compute) valid = band(valid, ult(sub, count));
        mapped[axis] = iadd(start[axis], ext(38, t_u32, {sub, isub(count, c1)}));
    }
    m.branch(merge);
    m.label(merge);
    x = m.op(spv::Op::OpPhi, t_u32, {mapped[0], ready, x, before});
    y = m.op(spv::Op::OpPhi, t_u32, {mapped[1], ready, y, before});
    if (image && stage.kind == ShaderKind::Compute) return m.op(spv::Op::OpPhi, t_bool, {valid, ready, c_true, before});
    return 0;
}

bool translate_texture(Tx& t, const MxInst& i) {
    // The handle register may hold unrelated data in lanes where the predicate is false.
    // Guard the descriptor lookup and the texture operation along with the destination writes.
    auto guarded = [&](auto emit_instruction) {
        t.begin_guarded();
        emit_instruction(t, i);
        t.end_guarded();
        return true;
    };
    switch (i.op) {
        case MxOp::TEXS: return guarded(op_texs);
        case MxOp::TLDS: return guarded(op_tlds);
        case MxOp::TEX: return guarded(op_tex);
        case MxOp::TLD: return guarded(op_tld);
        case MxOp::TLD4: return guarded(op_tld4);
        case MxOp::TLD4S: return guarded(op_tld4s);
        case MxOp::TXQ: return guarded(op_txq);
        case MxOp::TMML: return guarded(op_tmml);
        default: return false;
    }
}

}  // namespace ttyd
