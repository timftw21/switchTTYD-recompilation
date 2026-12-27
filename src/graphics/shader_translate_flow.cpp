// The translator's control flow and driver (shader_translate.h): the control-flow graph of a stage, its two emitters (a structurizer for the reducible shapes
// the compiler writes, and a dispatcher loop that is valid for any graph), the I/O instructions, and translate_shader itself.

#include <algorithm>
#include <bit>
#include <format>
#include <functional>
#include <map>
#include <set>
#include <unordered_map>

#include <GLSL.std.450.h>

#include "graphics/shader_translate_internal.h"

namespace ttyd {

namespace {

bool uniform_float_glsl_op(u32 op) {
    switch (op) {
        case GLSLstd450Fma: case GLSLstd450FClamp: case GLSLstd450NMin: case GLSLstd450NMax:
        case GLSLstd450Sin: case GLSLstd450Cos: case GLSLstd450Exp2: case GLSLstd450Log2:
        case GLSLstd450Sqrt: case GLSLstd450InverseSqrt:
            return true;
        default:
            return false;
    }
}

// The possible low four bits of an integer address. The powers-of-two modulus
// makes low bits independent of carries from the unknown upper bits.
constexpr u16 kAnyAddress = 0xffff;
u16 address_arithmetic(spv::Op op, u16 left, u16 right) {
    if (!left || !right) return 0;
    if ((op == spv::Op::OpIAdd || op == spv::Op::OpISub) && (left == kAnyAddress || right == kAnyAddress)) return kAnyAddress;
    if (left == kAnyAddress && right == kAnyAddress) return kAnyAddress;
    u16 result = 0;
    for (u32 a = left; a; a &= a - 1) {
        const u32 x = std::countr_zero(a);
        for (u32 b = right; b; b &= b - 1) {
            const u32 y = std::countr_zero(b);
            u32 value = 0;
            switch (op) {
                case spv::Op::OpIAdd: value = x + y; break;
                case spv::Op::OpISub: value = x - y; break;
                case spv::Op::OpIMul: value = x * y; break;
                case spv::Op::OpBitwiseAnd: value = x & y; break;
                case spv::Op::OpBitwiseOr: value = x | y; break;
                case spv::Op::OpBitwiseXor: value = x ^ y; break;
                default: break;
            }
            result |= static_cast<u16>(1u << (value & 15));
        }
    }
    return result;
}

// Follow the raw values of uniform loads through the translated shader. Register
// variables, bitcasts and value selection retain the original bits. Floating operations
// interpret them as a number. Any other use is opaque for the words it can read.
void uniform_types(std::span<const u32> module, Tx& tx, ShaderInterface& iface) {
    auto& direct_loads = tx.direct_uniform_loads;
    const auto& indexed_loads = tx.indexed_uniform_loads;
    const auto& ftz_operations = tx.ftz_operations;
    const auto& handles = tx.texture_handles;
    const u32 float_type = tx.t_f32, glsl = tx.glsl;
    iface.uniform_indexed_opaque.fill(iface.uniform_indirect);
    for (const auto& load : direct_loads) iface.uniform_opaque_words.push_back(load.word);
    if (direct_loads.empty() && indexed_loads.empty() && handles.empty()) return;
    constexpr u32 missing = ~0u;
    constexpr u32 tracked_banks = 15;  // c3 to c17 in each of four word-offset classes
    struct Block {
        size_t begin, end;
        std::vector<u32> successors;
        std::vector<u16> addresses;
        std::vector<u64> registers;
        bool reachable = false;
    };
    const u32 bound = module[3];
    std::vector<u32> labels(bound, missing), locals(bound, missing), constants(bound, missing);
    std::vector<u16> address_values(bound, kAnyAddress);
    std::vector<u64> values(bound, 0);
    std::vector<Block> blocks;
    u32 local_count = 0;
    for (size_t at = 5; at < module.size();) {
        const u32 count = module[at] >> 16;
        const auto op = static_cast<spv::Op>(module[at] & 0xffffu);
        if (op == spv::Op::OpLabel) {
            if (!blocks.empty() && blocks.back().end == 0) blocks.back().end = at;
            labels[module[at + 1]] = static_cast<u32>(blocks.size());
            blocks.push_back({at + count, 0, {}, {}, {}});
        } else if (op == spv::Op::OpFunctionEnd) {
            blocks.back().end = at;
        } else if (op == spv::Op::OpVariable && module[at + 3] == static_cast<u32>(spv::StorageClass::Function)) {
            locals[module[at + 2]] = local_count++;
        } else if (op == spv::Op::OpConstant || op == spv::Op::OpConstantNull) {
            const u32 id = module[at + 2];
            constants[id] = op == spv::Op::OpConstant ? module[at + 3] : 0;
            address_values[id] = static_cast<u16>(1u << (constants[id] & 15));
        } else if (op == spv::Op::OpBranch) {
            blocks.back().successors.push_back(module[at + 1]);
        } else if (op == spv::Op::OpBranchConditional) {
            blocks.back().successors.push_back(module[at + 2]);
            blocks.back().successors.push_back(module[at + 3]);
        } else if (op == spv::Op::OpSwitch) {
            blocks.back().successors.push_back(module[at + 2]);
            for (u32 i = 4; i < count; i += 2) blocks.back().successors.push_back(module[at + i]);
        }
        at += count;
    }
    std::vector<bool> escaped(local_count);
    for (Block& block : blocks) {
        for (u32& label : block.successors) {
            if (label >= bound) return;
            label = labels[label];
            if (label == missing) return;
        }
        block.registers.resize(local_count);
        if (!indexed_loads.empty()) block.addresses.resize(local_count);
        for (size_t at = block.begin; at < block.end;) {
            const u32 count = module[at] >> 16;
            const auto op = static_cast<spv::Op>(module[at] & 0xffffu);
            const u32* const in = module.data() + at;
            at += count;
            switch (op) {
                case spv::Op::OpLoad: case spv::Op::OpCopyObject: case spv::Op::OpBitcast:
                case spv::Op::OpUConvert: case spv::Op::OpSConvert: case spv::Op::OpSelect: case spv::Op::OpPhi:
                case spv::Op::OpIAdd: case spv::Op::OpISub: case spv::Op::OpIMul:
                case spv::Op::OpBitwiseAnd: case spv::Op::OpBitwiseOr: case spv::Op::OpBitwiseXor:
                case spv::Op::OpShiftLeftLogical:
                    address_values[in[2]] = 0;
                    break;
                default:
                    break;
            }
            // Only scalar cells confined to direct loads and stores can be
            // modeled as registers. An address passed, copied, or indexed escapes.
            if (op == spv::Op::OpVariable || op == spv::Op::OpLoad) continue;
            const u32 first = op == spv::Op::OpStore ? 2 : 1;
            for (u32 i = first; i < count; ++i) {
                const u32 id = in[i];
                if (id < bound && locals[id] != missing) escaped[locals[id]] = true;
            }
        }
    }
    std::vector<u16> addresses(local_count);
    bool addresses_complete = false;
    for (u32 iteration = 0; !indexed_loads.empty() && iteration < 64; ++iteration) {
        bool changed = false;
        const auto merge = [&](u16& into, u16 from) {
            changed |= (from & ~into) != 0;
            into |= from;
        };
        const auto known = [&](u32 id) { return address_values[id]; };
        for (const Block& block : blocks) {
            addresses = block.addresses;
            for (size_t at = block.begin; at < block.end;) {
                const u32 count = module[at] >> 16;
                const auto op = static_cast<spv::Op>(module[at] & 0xffffu);
                const u32* const in = module.data() + at;
                at += count;
                switch (op) {
                    case spv::Op::OpVariable:
                        addresses[locals[in[2]]] = count > 4 ? known(in[4]) : kAnyAddress;
                        break;
                    case spv::Op::OpLoad:
                        merge(address_values[in[2]], locals[in[3]] == missing || escaped[locals[in[3]]] ? kAnyAddress : addresses[locals[in[3]]]);
                        break;
                    case spv::Op::OpStore:
                        if (locals[in[1]] != missing && !escaped[locals[in[1]]]) addresses[locals[in[1]]] = known(in[2]);
                        break;
                    case spv::Op::OpCopyObject: case spv::Op::OpBitcast:
                    case spv::Op::OpUConvert: case spv::Op::OpSConvert:
                        merge(address_values[in[2]], known(in[3]));
                        break;
                    case spv::Op::OpSelect:
                        merge(address_values[in[2]], known(in[4]) | known(in[5]));
                        break;
                    case spv::Op::OpPhi:
                        for (u32 i = 3; i < count; i += 2) merge(address_values[in[2]], known(in[i]));
                        break;
                    case spv::Op::OpIAdd: case spv::Op::OpISub: case spv::Op::OpIMul:
                    case spv::Op::OpBitwiseAnd: case spv::Op::OpBitwiseOr: case spv::Op::OpBitwiseXor:
                        merge(address_values[in[2]], address_arithmetic(op, known(in[3]), known(in[4])));
                        break;
                    case spv::Op::OpShiftLeftLogical: {
                        const u32 shift = constants[in[4]];
                        u16 residues = shift == missing ? kAnyAddress : 0;
                        if (shift != missing) {
                            for (u32 set = known(in[3]); set; set &= set - 1) {
                                const u32 low = shift >= 4 ? 0 : (std::countr_zero(set) << shift) & 15;
                                residues |= static_cast<u16>(1u << low);
                            }
                        }
                        merge(address_values[in[2]], residues);
                        break;
                    }
                    default:
                        break;
                }
            }
            for (u32 successor : block.successors)
                for (u32 local = 0; local < local_count; ++local) merge(blocks[successor].addresses[local], addresses[local]);
        }
        if (!changed) {
            addresses_complete = true;
            break;
        }
    }
    std::vector<u64> registers(local_count);
    // The handle pass uses bits above the bank mask for exact constants.
    // The null texture is already included by bindless_ids.
    constexpr u64 null_handle = u64{1} << 32, always_true = u64{1} << 33;
    struct UniformUses {
        u64 numeric, opaque;
        bool complete = true;
    };
    const auto classify = [&](bool tracking_handles = false) -> UniformUses {
        for (Block& block : blocks) {
            std::ranges::fill(block.registers, 0);
            block.reachable = !tracking_handles || &block == &blocks.front();
        }
        UniformUses uses{};
        // A write replaces a register on that path. The sets grow monotonically
        // where control-flow paths rejoin and where SSA values merge.
        for (u32 iteration = 0; iteration < 64; ++iteration) {
            bool changed = false;
            const auto merge = [&](u64& into, u64 from) {
                changed |= (from & ~into) != 0;
                into |= from;
            };
            const auto bits = [&](u32 id) { return id < bound ? values[id] : u64{0}; };
            for (const Block& block : blocks) {
                if (!block.reachable) continue;
                bool only_true_edge = false;
                registers = block.registers;
                for (size_t at = block.begin; at < block.end;) {
                    const u32 count = module[at] >> 16;
                    const auto op = static_cast<spv::Op>(module[at] & 0xffffu);
                    const u32* const in = module.data() + at;
                    at += count;
                    switch (op) {
                        case spv::Op::OpLoad:
                            if (locals[in[3]] != missing && !escaped[locals[in[3]]]) merge(values[in[2]], registers[locals[in[3]]]);
                            else uses.opaque |= bits(in[3]);
                            break;
                        case spv::Op::OpStore:
                            if (locals[in[1]] != missing && !escaped[locals[in[1]]]) registers[locals[in[1]]] = bits(in[2]);
                            else uses.opaque |= bits(in[1]) | bits(in[2]);
                            break;
                        case spv::Op::OpCopyObject:
                        case spv::Op::OpBitcast:
                        case spv::Op::OpFNegate:
                            merge(values[in[2]], bits(in[3]));
                            break;
                        case spv::Op::OpSelect:
                            uses.opaque |= bits(in[3]);
                            merge(values[in[2]], bits(in[4]) | bits(in[5]));
                            break;
                        case spv::Op::OpLogicalAnd:
                            if (tracking_handles && in[4] == tx.c_true) merge(values[in[2]], bits(in[3]));
                            else uses.opaque |= bits(in[3]) | bits(in[4]);
                            break;
                        case spv::Op::OpPhi:
                            for (u32 i = 3; i < count; i += 2) merge(values[in[2]], bits(in[i]));
                            break;
                        case spv::Op::OpFMul:
                            if (std::binary_search(ftz_operations.begin(), ftz_operations.end(), in[2])) {
                                merge(values[in[2]], bits(in[3]));
                                break;
                            }
                            [[fallthrough]];
                        case spv::Op::OpFAdd: case spv::Op::OpFSub: case spv::Op::OpFDiv:
                        case spv::Op::OpFRem: case spv::Op::OpFMod:
                            for (u32 i = 3; i < count; ++i) uses.numeric |= bits(in[i]);
                            break;
                        case spv::Op::OpFOrdLessThan:
                            // Only the translator's denormal check preserves the data's
                            // use. The game's comparisons can select a mode or branch.
                            if (!std::binary_search(ftz_operations.begin(), ftz_operations.end(), in[2])) uses.opaque |= bits(in[3]) | bits(in[4]);
                            break;
                        case spv::Op::OpExtInst:
                            if (in[1] == float_type && in[3] == glsl && in[4] == GLSLstd450FAbs) {
                                merge(values[in[2]], bits(in[5]));
                            } else if (in[1] == float_type && in[3] == glsl && uniform_float_glsl_op(in[4])) {
                                for (u32 i = 5; i < count; ++i) uses.numeric |= bits(in[i]);
                            } else {
                                for (u32 i = 5; i < count; ++i) uses.opaque |= bits(in[i]);
                            }
                            break;
                        case spv::Op::OpBranchConditional:
                            only_true_edge = tracking_handles && bits(in[1]) == always_true;
                            [[fallthrough]];
                        case spv::Op::OpSwitch:
                            uses.opaque |= bits(in[1]);
                            break;
                        case spv::Op::OpVariable:
                            if (tracking_handles) registers[locals[in[2]]] = count > 4 ? bits(in[4]) : 1;
                            break;
                        case spv::Op::OpBranch:
                        case spv::Op::OpSelectionMerge:
                        case spv::Op::OpLoopMerge:
                        case spv::Op::OpReturn:
                            break;
                        default:
                            // An apparent ID in an unclassified operation can only
                            // exclude a source, even if the operand was a literal.
                            for (u32 i = 1; i < count; ++i) uses.opaque |= bits(in[i]);
                            break;
                    }
                }
                for (u32 successor : block.successors) {
                    if (!blocks[successor].reachable) changed = blocks[successor].reachable = true;
                    for (u32 local = 0; local < local_count; ++local) merge(blocks[successor].registers[local], registers[local]);
                    if (only_true_edge) break;  // OpBranchConditional lists its true successor first
                }
            }
            if (!changed) return uses;
        }
        return {0, ~u64{0}, false};  // unresolved provenance stays on the game clock
    };

    if (!handles.empty()) {
        // A zero-valued uniform can bypass a path which fetches handles
        // from arbitrary GPU memory. Keep the ordinary proof unconditional.
        // If that fails, try each direct zero test independently.
        std::map<u32, std::vector<u32>> zero_tests;
        std::vector<u32> direct_word(bound);
        for (const auto& load : direct_loads) direct_word[load.value] = load.word;
        std::ranges::fill(values, 1);  // bit zero means an unknown origin
        values[tx.c0] = null_handle;
        for (const Block& block : blocks) {
            for (size_t at = block.begin; at < block.end; at += module[at] >> 16) {
                const auto op = static_cast<spv::Op>(module[at] & 0xffffu);
                const u32* in = module.data() + at;
                if (op == spv::Op::OpIEqual && (in[3] == tx.c0 || in[4] == tx.c0)) {
                    const u32 word = direct_word[in[3] == tx.c0 ? in[4] : in[3]];
                    if (word) zero_tests[word].push_back(in[2]);
                }
                if (op == spv::Op::OpCopyObject || op == spv::Op::OpBitcast || op == spv::Op::OpSelect || op == spv::Op::OpPhi ||
                    (op == spv::Op::OpLogicalAnd && in[4] == tx.c_true) ||
                    (op == spv::Op::OpLoad && locals[in[3]] != missing && !escaped[locals[in[3]]])) values[in[2]] = 0;
            }
        }
        for (const auto& load : direct_loads) values[load.value] = 1u << (load.word >> 14);
        for (const auto& load : indexed_loads) values[load.value] = 1u << load.bank;
        // A texture slot read at a fixed c2 offset is also known to
        // bind_handles, even when a later instruction uses it via a register.
        for (const auto& [value, offset] : tx.c2_static_offsets)
            if (offset >= 0x20 && offset < 0x120 && offset % 8 == 0) values[value] = 1u << 2;
        const auto handle_banks = [&]() -> u32 {
            if (!classify(true).complete) return 0;
            u64 banks = 0;
            for (const u32 id : handles) {
                if (!values[id] || (values[id] & 1)) return 0;
                banks |= values[id];
            }
            return static_cast<u32>(banks);
        };
        const auto initial = values;
        iface.bindless_banks = handle_banks();
        for (const auto& [word, tests] : zero_tests) {
            if (iface.bindless_banks) break;
            values = initial;
            for (const u32 id : tests) values[id] = always_true;
            if (const u32 banks = handle_banks()) {
                iface.bindless_banks = banks;
                iface.bindless_zero_word = word;
            }
        }
        std::ranges::fill(values, 0);
    }

    if (!indexed_loads.empty()) {
        u64 touched = 0;
        for (const auto& [id, bank, address] : indexed_loads) {
            const u16 residues = addresses_complete && address_values[address] ? address_values[address] : kAnyAddress;
            for (u32 word = 0; word < 4; ++word)
                if (residues & (15u << (word * 4))) values[id] |= u64{1} << (word * tracked_banks + bank - 3);
            touched |= values[id];
        }
        const UniformUses uses = classify();
        for (u32 word = 0; word < 4; ++word) {
            constexpr u64 mask = (u64{1} << tracked_banks) - 1;
            iface.uniform_indexed_float[word] = static_cast<u32>(((uses.numeric & ~uses.opaque) >> (word * tracked_banks)) & mask) << 3;
            iface.uniform_indexed_opaque[word] = static_cast<u32>(((uses.opaque & touched) >> (word * tracked_banks)) & mask) << 3;
        }
    }

    // Track exact offsets in batches of 64 so each load carries the identity of
    // its word even when it first moves through a raw Maxwell register.
    iface.uniform_opaque_words.clear();
    std::ranges::sort(direct_loads, {}, &Tx::DirectUniformLoad::word);
    for (size_t next = 0; next < direct_loads.size();) {
        std::ranges::fill(values, 0);
        std::array<u32, 64> words;
        u32 count = 0;
        while (next < direct_loads.size() && count < words.size()) {
            const u32 word = direct_loads[next].word;
            words[count] = word;
            const u64 bit = u64{1} << count++;
            do {
                values[direct_loads[next].value] |= bit;
                ++next;
            } while (next < direct_loads.size() && direct_loads[next].word == word);
        }
        const UniformUses uses = classify();
        for (u32 i = 0; i < count; ++i) {
            auto& out = ((uses.numeric & ~uses.opaque) & (u64{1} << i)) ? iface.uniform_float_words : iface.uniform_opaque_words;
            out.push_back(words[i]);
        }
    }
}

}  // namespace

// ---- small Tx members -------------------------------------------------------------------------------------------------------------------------------

void Tx::begin_guarded(u32 condition) {
    guarded_merge = 0;
    if (!inst->predicated() && !condition) return;
    const u32 then_label = m.new_id(), g = condition ? band(guard(), condition) : guard();
    guarded_merge = m.new_id();
    m.selection_merge(guarded_merge);
    m.branch_conditional(g, then_label, guarded_merge);
    m.label(then_label);
}

void Tx::end_guarded() {
    if (!guarded_merge) return;
    m.branch(guarded_merge);
    m.label(guarded_merge);
    guarded_merge = 0;
    forget_registers();  // what the region wrote is known only on the path through it
}

// The condition code field of BRA, EXIT, KIL, SYNC and CSETP is five bits. Codes 0 to 15 are the comparison family (F, LT, EQ, LE, GT, NE, GE, NUM, NAN, then the
// unordered LTU, EQU, LEU, GTU, NEU, GEU, and T); 16 and above are the flag family (OFF, LO, SFF, LS, HI, SFT, HS, OFT, ...). The game uses only 15 (T) and 13 (NEU).
//
// Where the flags come from: the setters this translator models write Z (result is zero), S (sign), C (carry) and O (overflow). The setters it accepts all leave an integer
// (IADD, ISCADD, LOP, SHL, SHR and the others with .CC, ISET, FSET, F2I): an integer is never a NaN, so there is no NaN state to keep and the ordered and the unordered codes
// read the same flags (EQ and EQU are Z, NE and NEU are "Z clear", LT and LTU are S != O, and so on); NUM is true and NAN is false. NEU, the game's code (478 BRA words and
// all 2,848 CSETP words), is therefore "Z is clear". After FSET.CC, the float compare has already been made when the flag is set (the result is all ones when it held, and
// 0 when it did not or when a NaN operand made it false), so NEU there is "the compare held". A float arithmetic .CC (FADD, FMUL, FFMA, FMNMX, F2F, I2F) would leave a
// float result that can be NaN, and Z and S do not tell a NaN from a number: those setters are unsupported (the game has none), so no flag can come from one.
// The flag-family codes that this model can state (OFF, SFF, SFT, OFT: the overflow and sign flags; LO, LS, HI, HS: carry-based, with C set by a + ~b + 1 as in the
// extended compares) are modelled; the CSM and RLE and RGT codes are not (note_unsupported).
u32 Tx::cc_test(u32 code) {
    const u32 z = ld_cc(0), s = ld_cc(1), c = ld_cc(2), o = ld_cc(3);
    const u32 lt = bxor(s, o);
    switch (code & 31) {
        case 0: return c_false;
        case 1: case 9: return lt;
        case 2: case 10: return z;
        case 3: case 11: return bor(lt, z);
        case 4: case 12: return bnot(bor(lt, z));
        case 5: case 13: return bnot(z);
        case 6: case 14: return bnot(lt);
        case 7: return c_true;     // NUM: no NaN is ever left in the flags
        case 8: return c_false;    // NAN
        case 15: return c_true;
        case 16: return bnot(o);                     // OFF
        case 17: return bnot(c);                     // LO: a carry out says no borrow, so lower is "no carry"
        case 18: return bnot(s);                     // SFF
        case 19: return bor(bnot(c), z);             // LS
        case 20: return band(c, bnot(z));            // HI
        case 21: return s;                           // SFT
        case 22: return c;                           // HS
        case 23: return o;                           // OFT
        default:
            note_unsupported(std::format("condition code {}", code & 31));
            return c_false;
    }
}

bool Tx::bits_ok(const MxInst& i, u64 modeled) {
    const u64 opcode = i.encoding == 0xFFFF ? 0 : static_cast<u64>(mx_encodings()[i.encoding].mask) << 48;
    const u64 common = 0xFFFFull;                // destination and first source registers (and the 16..19 guard below)
    const u64 guard = u64{0xF} << 16;
    const u64 extra = i.word & ~(opcode | common | guard | modeled);
    if (extra == 0) return true;
    note_unsupported(std::format("{} (unmodelled bits 0x{:x})", shader_op_name(i), extra));
    return false;
}

void Tx::finish_pixel_inputs() {
    for (const auto& [location, klass] : pixel_in_decoration) {
        const auto it = generic_in.find(location);
        if (it == generic_in.end()) continue;
        const u32 var = it->second.var;
        if ((klass & 3) == 2) m.decorate(var, spv::Decoration::Flat);
        else if ((klass & 3) == 1) m.decorate(var, spv::Decoration::NoPerspective);
        if (klass & 0x10) m.decorate(var, spv::Decoration::Centroid);
        for (ShaderAttribute& a : result.iface.inputs)
            if (a.location == location) a.interpolation = (klass & 3) == 2 ? 2u : ((klass & 3) == 1 ? 1u : 0u) | (klass & 0x10);
    }
}

// ---- the I/O instructions -----------------------------------------------------------------------------------------------------------------------------

namespace {

bool translate_io_inner(Tx& t, const MxInst& i) {
    switch (i.op) {
        case MxOp::ALD: {
            // ALD.<n> Rd, [imm]: address bits 20..29, size 47..48 (words minus one), the vertex index (39..46) and the indirect register (8..15) are RZ.
            // A tessellation evaluation stage also has the patch flag (bit 31: a per-patch attribute) and the output flag (bit 32: the domain location, gl_TessCoord, which the
            // stage reads with its invocation's lane as the vertex register), and names the input vertex in bits 39..46 (a handle from ISBERD).
            const bool tess = t.stage.kind == ShaderKind::TessEval;
            if (!t.bits_ok(i, (u64{0x3FF} << 20) | (u64{3} << 47) | (u64{0xFF} << 39) | (tess ? u64{3} << 31 : 0))) return true;
            const u32 vertex = static_cast<u32>(mx_bits(i.word, 39, 8));
            if (i.ra() != kMxRZ || (vertex != kMxRZ && !tess)) {
                t.note_unsupported("ALD with an indirect address or a vertex index");
                return true;
            }
            const u32 words = static_cast<u32>(mx_bits(i.word, 47, 2)) + 1;
            const u32 address = static_cast<u32>(mx_bits(i.word, 20, 10));
            const bool patch = mx_bits(i.word, 31, 1) != 0, output = mx_bits(i.word, 32, 1) != 0;
            // every word is read before any destination register is written: the vertex register of a tessellation evaluation stage is read again for each word, and the destination
            // may be that register
            u32 values[4];
            for (u32 w = 0; w < words; ++w) {
                values[w] = tess ? t.tess_input_component(address + 4 * w, vertex, patch, output) : t.input_component(address + 4 * w);
                if (t.options.sequential_writes) t.st_reg(i.rd() == kMxRZ ? kMxRZ : i.rd() + w, values[w]);  // the translation before M4e (a diagnostic)
            }
            if (!t.options.sequential_writes)
                for (u32 w = 0; w < words; ++w) t.st_reg(i.rd() == kMxRZ ? kMxRZ : i.rd() + w, values[w]);
            return true;
        }
        case MxOp::AST: {
            if (!t.bits_ok(i, (u64{0x3FF} << 20) | (u64{3} << 47) | (u64{0xFF} << 39))) return true;
            if (i.ra() != kMxRZ || mx_bits(i.word, 39, 8) != kMxRZ) {
                t.note_unsupported("AST with an indirect address or a vertex index");
                return true;
            }
            const u32 words = static_cast<u32>(mx_bits(i.word, 47, 2)) + 1;
            const u32 address = static_cast<u32>(mx_bits(i.word, 20, 10));
            t.begin_guarded();
            for (u32 w = 0; w < words; ++w) t.output_component(address + 4 * w, t.ld_reg(i.rd() == kMxRZ ? kMxRZ : i.rd() + w));
            t.end_guarded();
            return true;
        }
        case MxOp::IPA: {
            // IPA.<mode> Rd, [addr], Rb: address 28..37, Rb 20..27, saturate 51, sample mode 52..53, interpolation mode 54..55.
            if (!t.bits_ok(i, (u64{0xFF} << 20) | (u64{0x3FF} << 28) | (u64{0x7FF} << 39) | (u64{1} << 51) | (u64{3} << 52) | (u64{3} << 54))) return true;
            // bits 39..49 are all set in every IPA of the game (no indexing register, no offset): any other value is a form not built
            if (i.ra() != kMxRZ || mx_bits(i.word, 39, 11) != 0x7FF) {
                t.note_unsupported("IPA with an indirect address or an offset");
                return true;
            }
            const u32 address = static_cast<u32>(mx_bits(i.word, 28, 10));
            u32 v = t.interpolated(address, static_cast<u32>(mx_bits(i.word, 54, 2)), static_cast<u32>(mx_bits(i.word, 52, 2)), t.ld_reg(i.rb()));
            if (mx_bits(i.word, 51, 1)) v = t.f_to_bits(t.fsat(t.bits_to_f(v)));
            t.st_reg(i.rd(), v);
            return true;
        }
        case MxOp::LDC: {
            // LDC.<size> Rd, c[bank][Ra + imm]: imm 20..35 (signed), bank 36..40, mode 44..45 (0 only), size 48..50.
            if (!t.bits_ok(i, (u64{0xFFFF} << 20) | (u64{0x1F} << 36) | (u64{3} << 44) | (u64{7} << 48))) return true;
            if (mx_bits(i.word, 44, 2) != 0) {
                t.note_unsupported("LDC with an indexed-segment mode");
                return true;
            }
            const u32 bank = static_cast<u32>(mx_bits(i.word, 36, 5));
            const s32 imm = static_cast<s32>(mx_sbits(i.word, 20, 16));
            const u32 size = static_cast<u32>(mx_bits(i.word, 48, 3));
            const bool direct = i.ra() == kMxRZ;
            auto word_at = [&](u32 extra) {
                if (direct) return t.cbuf_word(bank, static_cast<u32>(imm) + extra);
                return t.cbuf_word_dynamic(bank, t.iadd(t.iadd(t.ld_reg(i.ra()), t.cu(static_cast<u32>(imm))), t.cu(extra)));
            };
            if (size >= 4) {
                const u32 words = size == 4 ? 1 : (size == 5 ? 2 : 4);
                u32 values[4];  // every word is read before any destination register is written (the base register Ra may be a destination)
                for (u32 w = 0; w < words; ++w) {
                    values[w] = word_at(4 * w);
                    if (t.options.sequential_writes) t.st_reg(i.rd() == kMxRZ ? kMxRZ : i.rd() + w, values[w]);  // the translation before M4e (a diagnostic)
                }
                if (!t.options.sequential_writes)
                    for (u32 w = 0; w < words; ++w) t.st_reg(i.rd() == kMxRZ ? kMxRZ : i.rd() + w, values[w]);
            } else {
                // 8 and 16 bit loads: the word holding the byte or half, shifted down and (for S8, S16) sign-extended
                const u32 byte_address = direct ? t.cu(static_cast<u32>(imm)) : t.iadd(t.ld_reg(i.ra()), t.cu(static_cast<u32>(imm)));
                const u32 word = direct ? t.cbuf_word(bank, static_cast<u32>(imm) & ~3u) : t.cbuf_word_dynamic(bank, t.and_(byte_address, t.cu(~3u)));
                const u32 shift = t.shl(t.and_(byte_address, t.cu(3)), t.cu(3));
                const u32 shifted = t.shr(word, shift);
                u32 v;
                if (size == 0) v = t.and_(shifted, t.cu(0xFF));
                else if (size == 1) v = t.bit_extract_s(shifted, t.c0, t.cu(8));
                else if (size == 2) v = t.and_(shifted, t.c0xFFFF);
                else v = t.bit_extract_s(shifted, t.c0, t.cu(16));
                t.st_reg(i.rd(), v);
            }
            return true;
        }
        case MxOp::KIL: {
            if (!t.bits_ok(i, 0x1F)) return true;  // the condition-code test in bits 0..4
            t.result.iface.kills = true;
            t.m.capability(spv::Capability::DemoteToHelperInvocation);
            const u32 then_label = t.m.new_id(), merge = t.m.new_id();
            u32 condition = i.predicated() ? t.guard() : t.c_true;
            if ((i.word & 0x1F) != 0xF) condition = t.band(condition, t.cc_test(static_cast<u32>(i.word & 0x1F)));
            t.m.selection_merge(merge);
            t.m.branch_conditional(condition, then_label, merge);
            t.m.label(then_label);
            t.m.op_void(spv::Op::OpDemoteToHelperInvocation, {});
            t.m.branch(merge);
            t.m.label(merge);
            return true;
        }
        case MxOp::NOP:
        case MxOp::DEPBAR: return true;  // pipeline scheduling: no semantics
        default: return false;
    }
}

}  // namespace

bool Tx::translate_io(const MxInst& i) { return translate_io_inner(*this, i); }

namespace {

void translate_instruction_inner(Tx& tx, const MxInst& inst) {
    tx.inst = &inst;
    tx.guard_done = false;
    if (!inst.known()) {
        tx.note_unsupported("an undecodable word");
        return;
    }
    if (tx.options.flow_test && tx.flow_external(inst)) return;
    if (tx.translate_alu(inst)) return;
    if (tx.translate_io(inst)) return;
    if (tx.translate_mem(inst)) return;
    tx.note_unsupported(shader_op_name(inst));
}

}  // namespace

void translate_instruction(Tx& tx, const MxInst& inst) {
    translate_instruction_inner(tx, inst);
    // run --probe (a diagnostic): the four registers from `probe_register` as they are after this instruction are kept, and the pixel stage's colour output 0 is those values instead
    // of the real ones (Tx::emit_pixel_epilogue), so that a value in the middle of a shader can be read.
    if (tx.options.probe_offset >= 0 && inst.offset == static_cast<u32>(tx.options.probe_offset)) {
        for (u32 c = 0; c < 4; ++c) {
            if (!tx.probe_var[c]) tx.probe_var[c] = tx.m.local_variable(tx.p_func_u32, tx.c0);
            const u32 r = tx.options.probe_register + c;
            tx.m.op_void(spv::Op::OpStore, {tx.probe_var[c], r < 255 ? tx.ld_reg(r) : tx.c0});
        }
    }
}

// ---- the control-flow graph -----------------------------------------------------------------------------------------------------------------------

namespace {

enum class Term : u8 { None, Bra, Exit, Pop, Brx };

struct Block {
    u32 first = 0, last = 0;
    Term term = Term::None;
    u32 taken = ~0u;                // BRA: the target block
    u32 fall = ~0u;                 // the block that follows when the block can fall through
    std::vector<u32> brx_targets;   // BRX: the blocks of the table's entries
    std::vector<u32> brx_offsets;   // and their code offsets (the switch literals)
    u32 brx_base = 0;               // BRX: next instruction's offset + the immediate
};

Term term_of(const MxInst& i) {
    switch (i.op) {
        case MxOp::BRA: return Term::Bra;
        case MxOp::EXIT: return Term::Exit;
        case MxOp::SYNC:
        case MxOp::BRK:
        case MxOp::CONT: return Term::Pop;
        case MxOp::BRX: return Term::Brx;
        default: return Term::None;
    }
}

bool is_push(const MxInst& i) { return i.op == MxOp::SSY || i.op == MxOp::PBK || i.op == MxOp::PCNT; }
u32 pop_kind(const MxInst& i) { return i.op == MxOp::SYNC ? 0u : (i.op == MxOp::BRK ? 1u : 2u); }
u32 push_kind(const MxInst& i) { return i.op == MxOp::SSY ? 0u : (i.op == MxOp::PBK ? 1u : 2u); }

struct Cfg {
    const ShaderStage& st;
    // The barriers (BAR) the invocations that stay execute from block `b` to the end of the code, when every block on the way ends plainly or in a conditional EXIT (so all of
    // them take the same way); ~0 when the way branches, pops or loops (the count could differ between invocations).
    u32 barriers_to_end(u32 b) const {
        if (has_bar < 0) has_bar = std::any_of(st.code.insts.begin(), st.code.insts.end(), [](const MxInst& i) { return i.op == MxOp::BAR; }) ? 1 : 0;
        if (!has_bar) return 0;
        u32 count = 0;
        for (u32 steps = 0; b != ~0u; ++steps) {
            if (steps > blocks.size()) return ~0u;
            const Block& blk = blocks[b];
            for (u32 i = blk.first; i <= blk.last; ++i)
                if (st.code.insts[i].op == MxOp::BAR) ++count;
            if (blk.term == Term::None) {
                b = blk.fall;
                continue;
            }
            if (blk.term == Term::Exit) {
                const MxInst& last = st.code.insts[blk.last];
                if (!last.predicated() && (last.word & 0x1F) == 0xF) return count;  // the code ends here for everyone left
                b = blk.fall;
                continue;
            }
            // the way branches: only a barrier still ahead in the code makes the count uncertain (a loop back to an earlier one is not looked for)
            for (u32 i = blk.first; i < st.code.insts.size(); ++i)
                if (st.code.insts[i].op == MxOp::BAR) return ~0u;
            return count;
        }
        return count;
    }
    std::vector<Block> blocks;
    std::vector<u32> block_of;               // instruction -> block (~0 when unreachable)
    std::unordered_map<u32, u32> index_of;   // code offset -> instruction index
    std::string error;
    bool has_brx = false;
    u32 pushes = 0;
    mutable u64 debug_value = 0;  // for the message of a BRX table that does not check out
    mutable int has_bar = -1;     // the stage has a BAR (-1: not looked yet)
    explicit Cfg(const ShaderStage& s) : st(s) {}

    const std::vector<MxInst>& insts() const { return st.code.insts; }
    // The instruction a relative target names: a target on a scheduling word is the first instruction of the group.
    s64 target_index(s64 offset) const {
        if (offset < 0) return -1;
        if (offset % 32 == 0) offset += 8;
        const auto it = index_of.find(static_cast<u32>(offset));
        return it == index_of.end() ? -1 : static_cast<s64>(it->second);
    }

    // The table of a BRX: the `LDC Rx, c[1][Ry + imm]` before it fills Rx; the entries are code offsets and the branch goes to (next offset + the immediate + Rx).
    bool brx_table(u32 at, std::vector<u32>& offsets, u32& base, u32& error_code) const {
        const MxInst& b = insts()[at];
        base = static_cast<u32>(b.offset + 8 + static_cast<u32>(mx_sbits(b.word, 20, 24)));
        const u32 reg = b.ra();
        if (reg == kMxRZ) {
            error_code = 1;
            return false;
        }
        // walk back in the straight line before the BRX for the LDC that defines the register, and the IMNMX that bounds the index
        s64 ldc = -1;
        for (s64 k = static_cast<s64>(at) - 1, n = 0; k >= 0 && n < 160; --k, ++n) {  // the load can be many instructions before (the index is scaled and bounded first)
            const MxInst& p = insts()[static_cast<size_t>(k)];
            if (p.op == MxOp::LDC && p.rd() == reg) {
                ldc = k;
                break;
            }
        }
        if (ldc < 0) {
            error_code = 2;
            return false;
        }
        const MxInst& l = insts()[static_cast<size_t>(ldc)];
        if (mx_bits(l.word, 36, 5) != 1) {
            error_code = 3;
            return false;
        }
        const s32 table_base = static_cast<s32>(mx_sbits(l.word, 20, 16));
        // the entry count: IMNMX.imm with a true predicate (min) on the index, else scan while the entries are instruction slots
        u32 count = 0;
        for (s64 k = ldc - 1, n = 0; k >= 0 && n < 40; --k, ++n) {
            const MxInst& p = insts()[static_cast<size_t>(k)];
            if (p.op == MxOp::IMNMX && p.form == MxForm::Imm && mx_bits(p.word, 39, 3) == kMxPT && mx_bits(p.word, 42, 1) == 0 && mx_bits(p.word, 48, 1) == 0) {
                count = static_cast<u32>(p.imm20()) + 1;
                break;
            }
            if (term_of(p) != Term::None) break;
        }
        const u32 limit = count ? count : 256;
        for (u32 e = 0; e < limit; ++e) {
            const u32 at_byte = static_cast<u32>(table_base) + 4 * e;
            if (at_byte + 4 > st.constants.size()) {
                if (count && offsets.empty()) {
                    error_code = 4;
                    return false;
                }
                break;
            }
            u32 value;
            std::memcpy(&value, st.constants.data() + at_byte, 4);
            const s64 target = static_cast<s64>(base) + static_cast<s64>(value);
            if (target_index(target) < 0) {  // a target on a scheduling word is the first instruction of its group, as for a branch
                // the table ends here: the entries so far are the cases (a bound from an IMNMX can be one past the table)
                if (offsets.empty()) {
                    error_code = 5;
                    debug_value = (u64{value} << 32) | base;
                    return false;
                }
                break;
            }
            offsets.push_back(static_cast<u32>(target));
        }
        if (offsets.empty()) {
            error_code = 6;
            return false;
        }
        return true;
    }

    bool build() {
        const auto& in = insts();
        if (in.empty()) {
            error = "the stage has no code";
            return false;
        }
        for (u32 i = 0; i < in.size(); ++i) index_of[in[i].offset] = i;
        std::vector<char> reach(in.size(), 0);
        std::vector<u32> work{0};
        std::set<u32> leaders{0};
        std::map<u32, std::vector<u32>> brx_offsets;
        std::map<u32, u32> brx_base;
        while (!work.empty()) {
            const u32 i = work.back();
            work.pop_back();
            if (i >= in.size() || reach[i]) continue;
            reach[i] = 1;
            const MxInst& x = in[i];
            auto push = [&](s64 t) {
                if (t < 0 || t >= static_cast<s64>(in.size())) return;
                work.push_back(static_cast<u32>(t));
            };
            const bool predicated = x.predicated() || (term_of(x) != Term::None && (x.word & 0x1F) != 0xF && x.op != MxOp::BRX && x.op != MxOp::SYNC && x.op != MxOp::BRK && x.op != MxOp::CONT && x.op != MxOp::EXIT ? true : false);
            switch (x.op) {
                case MxOp::BRA: {
                    const s64 t = target_index(mx_branch_target(x));
                    if (t < 0) {
                        error = std::format("a branch at 0x{:x} goes outside the code", x.offset);
                        return false;
                    }
                    leaders.insert(static_cast<u32>(t));
                    push(t);
                    if (x.predicated() || (x.word & 0x1F) != 0xF) {
                        push(i + 1);
                        leaders.insert(i + 1);
                    }
                    continue;
                }
                case MxOp::EXIT:
                    if (x.predicated() || (x.word & 0x1F) != 0xF) {
                        push(i + 1);
                        leaders.insert(i + 1);
                    }
                    continue;
                case MxOp::SSY:
                case MxOp::PBK:
                case MxOp::PCNT: {
                    const s64 t = target_index(mx_branch_target(x));
                    if (t < 0) {
                        error = std::format("a reconvergence target at 0x{:x} goes outside the code", x.offset);
                        return false;
                    }
                    ++pushes;
                    leaders.insert(static_cast<u32>(t));
                    push(t);
                    push(i + 1);
                    continue;
                }
                case MxOp::SYNC:
                case MxOp::BRK:
                case MxOp::CONT:
                    if (x.predicated()) {
                        push(i + 1);
                        leaders.insert(i + 1);
                    }
                    continue;
                case MxOp::BRX: {
                    has_brx = true;
                    std::vector<u32> offsets;
                    u32 base = 0, code = 0;
                    if (!brx_table(i, offsets, base, code)) {
                        error = std::format("the jump table of the BRX at 0x{:x} was not found ({}, value 0x{:x}, base 0x{:x})", x.offset, code, debug_value >> 32, debug_value & 0xFFFFFFFF);
                        return false;
                    }
                    brx_offsets[i] = offsets;
                    brx_base[i] = base;
                    for (u32 o : offsets) {
                        const s64 t = target_index(o);
                        leaders.insert(static_cast<u32>(t));
                        push(t);
                    }
                    if (x.predicated()) {
                        push(i + 1);
                        leaders.insert(i + 1);
                    }
                    continue;
                }
                default: break;
            }
            (void)predicated;
            push(i + 1);
        }
        // blocks: from each leader to the next leader or the first terminator
        block_of.assign(in.size(), ~0u);
        std::vector<u32> starts;
        for (u32 l : leaders)
            if (l < in.size() && reach[l]) starts.push_back(l);
        std::sort(starts.begin(), starts.end());
        for (u32 s : starts) {
            Block b;
            b.first = s;
            u32 k = s;
            for (;; ++k) {
                if (term_of(in[k]) != Term::None) {
                    b.term = term_of(in[k]);
                    break;
                }
                if (k + 1 >= in.size() || leaders.count(k + 1) || !reach[k + 1]) break;
            }
            b.last = k;
            for (u32 j = b.first; j <= b.last; ++j) block_of[j] = static_cast<u32>(blocks.size());
            blocks.push_back(b);
        }
        for (Block& b : blocks) {
            const MxInst& last = in[b.last];
            const bool can_fall = b.last + 1 < in.size() && block_of[b.last + 1] != ~0u && (b.term == Term::None || last.predicated() || (b.term == Term::Bra && (last.word & 0x1F) != 0xF) ||
                                                                                          (b.term == Term::Exit && (last.word & 0x1F) != 0xF));
            if (can_fall) b.fall = block_of[b.last + 1];
            else if (b.term == Term::None) {
                error = std::format("the code runs off its end at 0x{:x}", last.offset);
                return false;
            }
            if (b.term == Term::Bra) b.taken = block_of[static_cast<size_t>(target_index(mx_branch_target(last)))];
            if (b.term == Term::Brx) {
                b.brx_base = brx_base[b.last];
                b.brx_offsets = brx_offsets[b.last];
                for (u32 o : b.brx_offsets) b.brx_targets.push_back(block_of[static_cast<size_t>(target_index(o))]);
            }
        }
        return true;
    }
};

// ---- static resolution of SSY, PBK and PCNT ----------------------------------------------------------------------------------------------------------

struct Resolved {
    std::map<u32, u32> pop_target;  // pop instruction -> the instruction it jumps to
};

// `follow_brx`: a BRX goes to every entry of its table with the same stack; without it a BRX ends the resolution.
bool resolve_stack(const Cfg& cfg, Resolved& out, std::string& why, bool follow_brx = false) {
    struct Tok {
        u8 kind;
        u32 target;
        bool operator==(const Tok&) const = default;
    };
    const auto& in = cfg.insts();
    std::map<u32, std::vector<Tok>> state;
    std::vector<std::pair<u32, std::vector<Tok>>> work{{0, {}}};
    while (!work.empty()) {
        auto [i, stack] = std::move(work.back());
        work.pop_back();
        for (;;) {
            if (i >= in.size() || cfg.block_of[i] == ~0u) break;
            if (const auto it = state.find(i); it != state.end()) {
                if (it->second != stack) {
                    why = std::format("the reconvergence stack differs between two paths to 0x{:x}", in[i].offset);
                    return false;
                }
                break;
            }
            state[i] = stack;
            const MxInst& x = in[i];
            if (x.op == MxOp::BRX) {
                if (!follow_brx) {
                    why = "BRX";
                    return false;
                }
                for (const u32 b : cfg.blocks[cfg.block_of[i]].brx_targets) work.emplace_back(cfg.blocks[b].first, stack);
                break;
            }
            if (is_push(x)) {
                stack.push_back({static_cast<u8>(push_kind(x)), static_cast<u32>(cfg.target_index(mx_branch_target(x)))});
                ++i;
                continue;
            }
            if (term_of(x) == Term::Pop) {
                std::vector<Tok> rest = stack;
                const u32 kind = pop_kind(x);
                while (!rest.empty() && rest.back().kind != kind) rest.pop_back();
                if (rest.empty()) {
                    why = std::format("a pop at 0x{:x} finds no matching push", x.offset);
                    return false;
                }
                out.pop_target[i] = rest.back().target;
                rest.pop_back();
                work.emplace_back(out.pop_target[i], rest);
                if (x.predicated()) {
                    ++i;
                    continue;
                }
                break;
            }
            if (x.op == MxOp::BRA) {
                work.emplace_back(static_cast<u32>(cfg.target_index(mx_branch_target(x))), stack);
                if (x.predicated() || (x.word & 0x1F) != 0xF) {
                    ++i;
                    continue;
                }
                break;
            }
            if (x.op == MxOp::EXIT) {
                if (x.predicated() || (x.word & 0x1F) != 0xF) {
                    ++i;
                    continue;
                }
                break;
            }
            ++i;
        }
    }
    return true;
}

// ---- the structurizer ------------------------------------------------------------------------------------------------------------------------------------

struct SNode {
    u32 block = ~0u;      // the CFG block (~0: a synthetic exit stub)
    u32 exit_barriers = 0; // a return: the barriers the invocation executes before it returns (the ones the rest of its workgroup still has ahead: Tx::exit_barriers)
    int uncond = -1;      // unconditional successor
    int t = -1, f = -1;   // conditional: successors when the guard holds and when it does not
    std::vector<std::pair<u32, int>> cases;  // a BRX: each code offset of its table once, and the node it leads to
    bool conditional = false;
    bool is_return = false;
    bool alive_exit = false;  // a conditional EXIT with barriers after it: the leaving invocations are marked dead and go on to `uncond` (Tx::leave_alive)
    u32 guard_inst = ~0u; // the instruction whose predicate (and condition code) decides
    std::vector<int> preds;
    std::vector<int> succs() const {
        std::vector<int> s;
        if (conditional) {
            s.push_back(t);
            s.push_back(f);
        } else if (!cases.empty()) {
            for (const auto& [offset, node] : cases)
                if (std::find(s.begin(), s.end(), node) == s.end()) s.push_back(node);
        } else if (uncond >= 0) {
            s.push_back(uncond);
        }
        return s;
    }
};

class Structurizer {
public:
    Structurizer(Tx& tx, const Cfg& cfg, const Resolved& resolved, const std::function<void(u32)>& body) : tx_(tx), cfg_(cfg), resolved_(resolved), body_(body) {}
    bool run(std::string& why);

private:
    Tx& tx_;
    const Cfg& cfg_;
    const Resolved& resolved_;
    const std::function<void(u32)>& body_;
    std::vector<SNode> nodes_;
    std::vector<int> idom_, ipdom_, rpo_index_, pdom_index_;  // pdom_index_: the order of the reversed graph the post-dominators are found in
    std::vector<std::vector<int>> preds_fwd_;
    std::vector<bool> is_header_, emitted_;
    std::vector<std::set<int>> loop_nodes_;
    std::vector<int> loop_exit_, innermost_;
    std::vector<u32> label_, header_label_, merge_label_x_, continue_label_;
    struct Ctx {
        bool is_loop;
        u32 merge_label;
        int real_target;
        u32 continue_label;
        int header;
    };
    std::vector<Ctx> ctx_;
    std::string why_;

    bool fail(const std::string& w) {
        if (why_.empty()) why_ = w;
        return false;
    }
    bool build_nodes();
    bool analyse();
    bool emit_node(int n);
    bool emit_terminator(int n);
    bool emit_switch(int n);
    bool exit_arm(int n, int x) const;
    bool direct_arm(int n, int x, int merge) const;
    int common_postdominator(int a, int b) const;
    bool branch_to(int target, bool relaxed);
    bool is_back_edge(int from, int to) const { return is_header_[static_cast<size_t>(to)] && dominates(to, from); }
    bool dominates(int a, int b) const {
        while (b != a) {
            if (b == idom_[static_cast<size_t>(b)]) return false;
            b = idom_[static_cast<size_t>(b)];
        }
        return true;
    }
    u32 entry_label(int n) const { return is_header_[static_cast<size_t>(n)] ? header_label_[static_cast<size_t>(n)] : label_[static_cast<size_t>(n)]; }
};

bool Structurizer::build_nodes() {
    const auto& in = cfg_.insts();
    nodes_.resize(cfg_.blocks.size());
    for (u32 b = 0; b < cfg_.blocks.size(); ++b) {
        const Block& blk = cfg_.blocks[b];
        SNode& n = nodes_[b];
        n.block = b;
        const MxInst& last = in[blk.last];
        const bool cond = last.predicated() || ((blk.term == Term::Bra || blk.term == Term::Exit) && (last.word & 0x1F) != 0xF);
        switch (blk.term) {
            case Term::None: n.uncond = static_cast<int>(blk.fall); break;
            case Term::Bra:
                if (cond && blk.fall != ~0u && blk.fall != blk.taken) {
                    n.conditional = true;
                    n.t = static_cast<int>(blk.taken);
                    n.f = static_cast<int>(blk.fall);
                    n.guard_inst = blk.last;
                } else {
                    n.uncond = static_cast<int>(blk.taken);
                }
                break;
            case Term::Pop: {
                const u32 target_inst = resolved_.pop_target.at(blk.last);
                const int target = static_cast<int>(cfg_.block_of[target_inst]);
                if (cfg_.block_of[target_inst] == ~0u) return fail("a pop targets unreachable code");
                if (cond || last.predicated()) {
                    if (blk.fall == ~0u) return fail("a guarded pop without a fall-through");
                    n.conditional = true;
                    n.t = target;
                    n.f = static_cast<int>(blk.fall);
                    n.guard_inst = blk.last;
                } else {
                    n.uncond = target;
                }
                break;
            }
            case Term::Exit:
                if (const u32 ahead = cond && blk.fall != ~0u ? cfg_.barriers_to_end(blk.fall) : 0; ahead != 0 && ahead != ~0u) {
                    n.alive_exit = true;
                    n.uncond = static_cast<int>(blk.fall);
                    n.guard_inst = blk.last;
                } else if (cond && blk.fall != ~0u) {
                    SNode stub;
                    stub.is_return = true;
                    stub.block = ~0u;
                    stub.exit_barriers = tx_.exit_barriers(cfg_.barriers_to_end(blk.fall));
                    const int stub_index = static_cast<int>(nodes_.size());
                    n.conditional = true;
                    n.t = stub_index;
                    n.f = static_cast<int>(blk.fall);
                    n.guard_inst = blk.last;
                    nodes_.push_back(stub);
                } else {
                    n.is_return = true;
                }
                break;
            case Term::Brx:
                if (last.predicated()) return fail("a guarded BRX");
                for (size_t k = 0; k < blk.brx_offsets.size(); ++k)
                    if (std::none_of(n.cases.begin(), n.cases.end(), [&](const auto& c) { return c.first == blk.brx_offsets[k]; })) n.cases.emplace_back(blk.brx_offsets[k], static_cast<int>(blk.brx_targets[k]));
                break;
        }
    }
    for (u32 b = 0; b < nodes_.size(); ++b)
        for (int s : nodes_[b].succs()) nodes_[static_cast<size_t>(s)].preds.push_back(static_cast<int>(b));
    return true;
}

bool Structurizer::analyse() {
    const size_t n = nodes_.size();
    // reverse post-order by DFS from node 0
    std::vector<int> order, state(n, 0);
    std::function<void(int)> dfs = [&](int v) {
        state[static_cast<size_t>(v)] = 1;
        for (int s : nodes_[static_cast<size_t>(v)].succs())
            if (!state[static_cast<size_t>(s)]) dfs(s);
        order.push_back(v);
    };
    dfs(0);
    std::reverse(order.begin(), order.end());
    if (order.size() != n) return fail("a node is not reachable");
    rpo_index_.assign(n, -1);
    for (size_t i = 0; i < n; ++i) rpo_index_[static_cast<size_t>(order[i])] = static_cast<int>(i);
    // dominators (Cooper, Harvey, Kennedy)
    idom_.assign(n, -1);
    idom_[0] = 0;
    auto intersect = [&](int a, int b) {
        while (a != b) {
            while (rpo_index_[static_cast<size_t>(a)] > rpo_index_[static_cast<size_t>(b)]) a = idom_[static_cast<size_t>(a)];
            while (rpo_index_[static_cast<size_t>(b)] > rpo_index_[static_cast<size_t>(a)]) b = idom_[static_cast<size_t>(b)];
        }
        return a;
    };
    for (bool changed = true; changed;) {
        changed = false;
        for (size_t i = 1; i < n; ++i) {
            const int v = order[i];
            int d = -1;
            for (int p : nodes_[static_cast<size_t>(v)].preds) {
                if (idom_[static_cast<size_t>(p)] < 0) continue;
                d = d < 0 ? p : intersect(p, d);
            }
            if (d != idom_[static_cast<size_t>(v)]) {
                idom_[static_cast<size_t>(v)] = d;
                changed = true;
            }
        }
    }
    // back edges and reducibility: every edge to a node that is earlier in the order (a retreating edge) must go to a dominator
    is_header_.assign(n, false);
    loop_nodes_.assign(n, {});
    std::vector<std::vector<int>> latches(n);
    for (size_t v = 0; v < n; ++v)
        for (int s : nodes_[v].succs())
            if (rpo_index_[static_cast<size_t>(s)] <= rpo_index_[v]) {
                if (!dominates(s, static_cast<int>(v))) return fail("an irreducible loop");
                is_header_[static_cast<size_t>(s)] = true;
                latches[static_cast<size_t>(s)].push_back(static_cast<int>(v));
            }
    for (size_t h = 0; h < n; ++h) {
        if (!is_header_[h]) continue;
        std::set<int>& body = loop_nodes_[h];
        body.insert(static_cast<int>(h));
        std::vector<int> work(latches[h].begin(), latches[h].end());
        while (!work.empty()) {
            const int v = work.back();
            work.pop_back();
            if (!body.insert(v).second) continue;
            for (int p : nodes_[static_cast<size_t>(v)].preds) work.push_back(p);
        }
    }
    // Post-dominators follow the whole control-flow graph. Treating a break
    // or continue as a return loses joins after a loop, including the join
    // of a branch that skips the loop entirely.
    const int virtual_exit = static_cast<int>(n);
    std::vector<std::vector<int>> succ_g(n + 1), pred_g(n + 1);
    for (size_t v = 0; v < n; ++v) {
        succ_g[v] = nodes_[v].succs();
        if (succ_g[v].empty()) succ_g[v].push_back(virtual_exit);
    }
    for (size_t v = 0; v <= n; ++v)
        for (int s : succ_g[v])
            if (static_cast<size_t>(s) <= n) pred_g[static_cast<size_t>(s)].push_back(static_cast<int>(v));
    // reverse post-order on the reversed graph from the virtual exit
    std::vector<int> rorder, rstate(n + 1, 0);
    std::function<void(int)> rdfs = [&](int v) {
        rstate[static_cast<size_t>(v)] = 1;
        for (int p : pred_g[static_cast<size_t>(v)])
            if (!rstate[static_cast<size_t>(p)]) rdfs(p);
        rorder.push_back(v);
    };
    rdfs(virtual_exit);
    std::reverse(rorder.begin(), rorder.end());
    pdom_index_.assign(n + 1, -1);
    for (size_t i = 0; i < rorder.size(); ++i) pdom_index_[static_cast<size_t>(rorder[i])] = static_cast<int>(i);
    ipdom_.assign(n + 1, -1);
    ipdom_[static_cast<size_t>(virtual_exit)] = virtual_exit;
    for (bool changed = true; changed;) {
        changed = false;
        for (size_t i = 1; i < rorder.size(); ++i) {
            const int v = rorder[i];
            int d = -1;
            for (int s : succ_g[static_cast<size_t>(v)]) {
                if (ipdom_[static_cast<size_t>(s)] < 0) continue;
                d = d < 0 ? s : common_postdominator(s, d);
            }
            if (d != ipdom_[static_cast<size_t>(v)]) {
                ipdom_[static_cast<size_t>(v)] = d;
                changed = true;
            }
        }
    }
    // Find the merge of each loop. A return with one predecessor can stay inside as an arm.
    loop_exit_.assign(n, -1);
    for (size_t h = 0; h < n; ++h) {
        if (!is_header_[h]) continue;
        std::set<int> exits;
        for (int v : loop_nodes_[h])
            for (int s : nodes_[static_cast<size_t>(v)].succs()) {
                if (loop_nodes_[h].count(s)) continue;
                const SNode& target = nodes_[static_cast<size_t>(s)];
                if (target.is_return && target.preds.size() == 1) continue;
                exits.insert(s);
            }
        // A break can do more work on its way to the common merge. The natural loop
        // contains only blocks that can return to its header, so these arms appear
        // to be separate exits. Keep their private arms inside the SPIR-V loop,
        // then reconverge at the first block all the arms must reach.
        if (exits.size() > 1) {
            int merge = *exits.begin();
            for (int v : exits) {
                if (ipdom_[static_cast<size_t>(v)] < 0) return fail("a loop exit has no path to a return");
                merge = common_postdominator(merge, v);
            }
            if (loop_nodes_[h].contains(merge)) return fail("a loop's exits re-enter its body");
            std::vector<int> work(exits.begin(), exits.end());
            while (!work.empty()) {
                const int v = work.back();
                work.pop_back();
                if (v == merge || !loop_nodes_[h].insert(v).second) continue;
                if (!dominates(static_cast<int>(h), v)) return fail("a loop exit arm has another entry");
                for (int s : nodes_[static_cast<size_t>(v)].succs()) work.push_back(s);
            }
            if (merge != virtual_exit) loop_exit_[h] = merge;
        } else if (!exits.empty()) loop_exit_[h] = *exits.begin();
    }
    // The innermost loop includes its break arms.
    innermost_.assign(n, -1);
    for (size_t v = 0; v < n; ++v)
        for (size_t h = 0; h < n; ++h)
            if (is_header_[h] && loop_nodes_[h].count(static_cast<int>(v)) && (innermost_[v] < 0 || loop_nodes_[h].size() < loop_nodes_[static_cast<size_t>(innermost_[v])].size())) innermost_[v] = static_cast<int>(h);
    // forward predecessors (back edges removed)
    preds_fwd_.assign(n, {});
    for (size_t v = 0; v < n; ++v)
        for (int s : nodes_[v].succs())
            if (!is_back_edge(static_cast<int>(v), s)) preds_fwd_[static_cast<size_t>(s)].push_back(static_cast<int>(v));
    // labels
    label_.resize(n);
    header_label_.assign(n, 0);
    merge_label_x_.assign(n, 0);
    continue_label_.assign(n, 0);
    for (size_t v = 0; v < n; ++v) {
        label_[v] = tx_.m.new_id();
        if (is_header_[v]) {
            header_label_[v] = tx_.m.new_id();
            merge_label_x_[v] = tx_.m.new_id();
            continue_label_[v] = tx_.m.new_id();
        }
    }
    emitted_.assign(n, false);
    return true;
}

int Structurizer::common_postdominator(int a, int b) const {
    while (a != b) {
        while (pdom_index_[static_cast<size_t>(a)] > pdom_index_[static_cast<size_t>(b)]) a = ipdom_[static_cast<size_t>(a)];
        while (pdom_index_[static_cast<size_t>(b)] > pdom_index_[static_cast<size_t>(a)]) b = ipdom_[static_cast<size_t>(b)];
    }
    return a;
}

bool Structurizer::branch_to(int target, bool relaxed) {
    Tx& t = tx_;
    // a back edge: the continue of the innermost loop
    for (int i = static_cast<int>(ctx_.size()) - 1; i >= 0; --i) {
        const Ctx& c = ctx_[static_cast<size_t>(i)];
        if (c.is_loop && c.header == target) {
            for (int j = i + 1; j < static_cast<int>(ctx_.size()); ++j)
                if (ctx_[static_cast<size_t>(j)].is_loop) return fail("a continue out of a nested loop");
            t.m.branch(c.continue_label);
            return true;
        }
    }
    if (!ctx_.empty()) {
        const Ctx& top = ctx_.back();
        if (top.real_target == target) {
            t.m.branch(top.merge_label);
            return true;
        }
        for (int i = static_cast<int>(ctx_.size()) - 1; i >= 0; --i)
            if (ctx_[static_cast<size_t>(i)].is_loop) {
                if (ctx_[static_cast<size_t>(i)].real_target == target) {
                    t.m.branch(ctx_[static_cast<size_t>(i)].merge_label);
                    return true;
                }
                break;
            }
    }
    if (!emitted_[static_cast<size_t>(target)] && (relaxed || preds_fwd_[static_cast<size_t>(target)].size() == 1)) {
        t.m.branch(entry_label(target));
        return emit_node(target);
    }
    return fail(std::format("a branch to a node that is neither a merge nor a single-entry successor (node {})", target));
}

bool Structurizer::emit_node(int n) {
    Tx& t = tx_;
    if (emitted_[static_cast<size_t>(n)]) return fail("a node reached twice");
    emitted_[static_cast<size_t>(n)] = true;
    if (is_header_[static_cast<size_t>(n)]) {
        const u32 header = header_label_[static_cast<size_t>(n)], merge = merge_label_x_[static_cast<size_t>(n)], cont = continue_label_[static_cast<size_t>(n)];
        t.m.label(header);
        t.m.loop_merge(merge, cont);
        t.m.branch(label_[static_cast<size_t>(n)]);
        ctx_.push_back({true, merge, loop_exit_[static_cast<size_t>(n)], cont, n});
        t.m.label(label_[static_cast<size_t>(n)]);
        if (!emit_terminator(n)) return false;
        ctx_.pop_back();
        t.m.label(cont);
        t.m.branch(header);
        t.m.label(merge);
        if (loop_exit_[static_cast<size_t>(n)] >= 0) return branch_to(loop_exit_[static_cast<size_t>(n)], true);
        t.m.unreachable();
        return true;
    }
    t.m.label(label_[static_cast<size_t>(n)]);
    return emit_terminator(n);
}

// An arm that leaves the construct (a continue, a break, a return stub).
bool Structurizer::exit_arm(int n, int x) const {
    if (is_back_edge(n, x)) return true;
    const int inner = innermost_[static_cast<size_t>(n)];
    if (inner >= 0 && !loop_nodes_[static_cast<size_t>(inner)].count(x)) return true;
    return nodes_[static_cast<size_t>(x)].is_return && nodes_[static_cast<size_t>(x)].preds.size() == 1;
}

// An arm whose node can be emitted right here; the others get a stub that branches on.
bool Structurizer::direct_arm(int n, int x, int merge) const {
    return x != merge && !emitted_[static_cast<size_t>(x)] && preds_fwd_[static_cast<size_t>(x)].size() == 1 && !is_back_edge(n, x) && !exit_arm(n, x);
}

// A BRX as an OpSwitch on the offset it branches to, with an arm for each node of its table. The merge is the first block that every arm which stays must reach, so the lanes that took
// different entries are together again there, as the SYNC or BRK at the end of each arm makes them on the hardware. (The dispatcher runs a block when a lane gets to it: the lanes of a quad
// that come by ways of different lengths run the merge block in different turns, and the derivatives of a sample in it are then undefined.) An offset outside the table ends the thread,
// as in the dispatcher.
bool Structurizer::emit_switch(int n) {
    Tx& t = tx_;
    const SNode& node = nodes_[static_cast<size_t>(n)];
    const Block& blk = cfg_.blocks[node.block];
    t.inst = &cfg_.insts()[blk.last];
    t.guard_done = false;
    const std::vector<int> arms = node.succs();
    int merge = -1;
    for (const int x : arms) {
        if (exit_arm(n, x)) continue;
        if (pdom_index_[static_cast<size_t>(x)] < 0) return fail("a BRX arm has no path to a return");
        merge = merge < 0 ? x : common_postdominator(merge, x);
    }
    if (merge == static_cast<int>(nodes_.size())) merge = -1;  // the arms meet only at the end
    const u32 target = t.iadd(t.ld_reg(t.inst->ra()), t.cu(blk.brx_base)), merge_label = t.m.new_id(), default_label = t.m.new_id();
    std::vector<u32> labels;
    std::vector<bool> direct;
    for (const int x : arms) {
        direct.push_back(direct_arm(n, x, merge));
        labels.push_back(direct.back() ? entry_label(x) : t.m.new_id());
    }
    std::vector<u32> ops{target, default_label};
    for (const auto& [offset, x] : node.cases) {
        ops.push_back(offset);
        ops.push_back(labels[static_cast<size_t>(std::find(arms.begin(), arms.end(), x) - arms.begin())]);
    }
    t.m.selection_merge(merge_label);
    t.m.op_void(spv::Op::OpSwitch, ops);
    ctx_.push_back({false, merge_label, merge, 0, -1});
    for (size_t k = 0; k < arms.size(); ++k) {
        if (direct[k]) {
            if (!emit_node(arms[k])) return false;
        } else {
            t.m.label(labels[k]);
            if (!branch_to(arms[k], false)) return false;
        }
    }
    ctx_.pop_back();
    t.m.label(default_label);
    t.m.ret();
    t.m.label(merge_label);
    if (merge >= 0) return branch_to(merge, true);
    t.m.unreachable();
    return true;
}

bool Structurizer::emit_terminator(int n) {
    Tx& t = tx_;
    const SNode& node = nodes_[static_cast<size_t>(n)];
    const auto& in = cfg_.insts();
    if (node.block != ~0u) body_(node.block);
    if (node.is_return) {
        t.emit_barriers(node.exit_barriers);
        t.emit_pixel_epilogue();
        t.m.ret();
        return true;
    }
    if (node.alive_exit) {  // the leaving invocations are marked dead and go on with the others (Tx::leave_alive)
        const MxInst& g = in[node.guard_inst];
        t.inst = &g;
        t.guard_done = false;
        u32 condition = g.predicated() ? t.guard() : t.c_true;
        if ((g.word & 0x1F) != 0xF) condition = t.band(condition, t.cc_test(static_cast<u32>(g.word & 0x1F)));
        t.leave_alive(condition);
        return branch_to(node.uncond, false);
    }
    if (!node.cases.empty()) return emit_switch(n);
    if (!node.conditional) return branch_to(node.uncond, false);
    // the guard
    const MxInst& g = in[node.guard_inst];
    t.inst = &g;
    t.guard_done = false;
    u32 condition = g.predicated() ? t.guard() : t.c_true;
    if ((g.word & 0x1F) != 0xF && (g.op == MxOp::BRA || g.op == MxOp::EXIT)) condition = t.band(condition, t.cc_test(static_cast<u32>(g.word & 0x1F)));
    // arms: when one leaves the construct (exit_arm) the other is the merge
    const bool et = exit_arm(n, node.t), ef = exit_arm(n, node.f);
    int merge = -1;
    if (et && ef) merge = -1;
    else if (et) merge = node.f;
    else if (ef) merge = node.t;
    else merge = ipdom_[static_cast<size_t>(n)] >= 0 && ipdom_[static_cast<size_t>(n)] < static_cast<int>(nodes_.size()) ? ipdom_[static_cast<size_t>(n)] : -1;
    // A guarded SYNC can join several surviving paths even when another arm exits the shader before the join.
    // The exit prevents an ordinary postdominator. Use the resolved SSY target if this selection owns the join,
    // so neighboring pixels reach its implicit-LOD samples together. Nested selections still get their own labels.
    if (merge < 0 && !et && !ef && g.op == MxOp::SYNC && preds_fwd_[static_cast<size_t>(node.t)].size() > 1 && dominates(n, node.t))
        merge = node.t;
    const u32 merge_label = t.m.new_id();
    const bool dt = direct_arm(n, node.t, merge), df = direct_arm(n, node.f, merge);
    const u32 lt = dt ? entry_label(node.t) : t.m.new_id(), lf = df ? entry_label(node.f) : t.m.new_id();
    t.m.selection_merge(merge_label);
    t.m.branch_conditional(condition, lt, lf);
    ctx_.push_back({false, merge_label, merge, 0, -1});
    const int arms[2] = {node.t, node.f};
    const bool is_direct[2] = {dt, df};
    const u32 labels[2] = {lt, lf};
    for (int k = 0; k < 2; ++k) {
        if (is_direct[k]) {
            if (!emit_node(arms[k])) return false;
        } else {
            t.m.label(labels[k]);
            if (!branch_to(arms[k], false)) return false;
        }
    }
    ctx_.pop_back();
    t.m.label(merge_label);
    if (merge >= 0) return branch_to(merge, true);
    t.m.unreachable();
    return true;
}

bool Structurizer::run(std::string& why) {
    if (!build_nodes() || !analyse()) {
        why = why_;
        return false;
    }
    Tx& t = tx_;
    t.m.branch(entry_label(0));
    if (!emit_node(0)) {
        why = why_;
        return false;
    }
    for (size_t v = 0; v < nodes_.size(); ++v)
        if (!emitted_[v]) {
            why = "a node was never emitted";
            return false;
        }
    return true;
}

// ---- the dispatcher -----------------------------------------------------------------------------------------------------------------------------------------

// loop { switch (current) { case k: block k; current = its successor } }: any graph, with the reconvergence stack in local variables.
bool emit_dispatcher(Tx& t, const Cfg& cfg, std::string& why) {
    constexpr u32 kStackDepth = 32;
    const auto& in = cfg.insts();
    const u32 blocks = static_cast<u32>(cfg.blocks.size());
    const u32 p_func_u32 = t.p_func_u32;
    const u32 cur = t.m.local_variable(p_func_u32, t.c0);
    const u32 sp = t.m.local_variable(p_func_u32, t.c0);
    const u32 stack_type = t.m.type_array(t.t_u32, t.cu(kStackDepth));
    const u32 stack = t.m.local_variable(t.m.type_pointer(spv::StorageClass::Function, stack_type));
    const u32 popped = t.m.local_variable(p_func_u32, t.c0);
    auto store = [&](u32 var, u32 value) { t.m.op_void(spv::Op::OpStore, {var, value}); };
    auto load = [&](u32 var) { return t.m.op(spv::Op::OpLoad, t.t_u32, {var}); };
    auto stack_slot = [&](u32 index) { return t.m.op(spv::Op::OpAccessChain, p_func_u32, {stack, index}); };

    const u32 header = t.m.new_id(), switch_label = t.m.new_id(), merge = t.m.new_id(), cont = t.m.new_id(), switch_merge = t.m.new_id(), default_label = t.m.new_id();
    std::vector<u32> case_labels(blocks);
    for (u32& l : case_labels) l = t.m.new_id();
    t.m.branch(header);
    t.m.label(header);
    t.m.loop_merge(merge, cont);
    t.m.branch(switch_label);
    t.m.label(switch_label);
    u32 selector = load(cur);
    // Lockstep. Maxwell keeps the lanes of a warp together: lanes that took different paths meet again where the paths do (the reconvergence stack), so a block that several paths
    // lead to is run once by all the lanes that are in it. Here every lane has its own block number in `cur`, and a plain switch would run a merge block twice (once for the lanes
    // that came by the short way, once for the lanes that took the arm), each time with only some of the lanes active: a ballot or a shuffle in it would see the wrong lanes. A stage
    // with SHFL or VOTE therefore lets only the lanes at the lowest block number of the active ones run a turn, and the others wait (code order puts a merge after the arms that lead
    // to it, and a loop's body before its exit); this needs the lanes to be one subgroup again at the top of the loop, which SPV_KHR_maximal_reconvergence guarantees: the module asks
    // for it (ShaderInterface::requires_maximal_reconvergence). The flow test replaces the warp operations, so it keeps the plain switch.
    bool lockstep = false;
    if (t.options.dispatcher_lockstep && !t.options.flow_test)
        for (const MxInst& x : in) lockstep |= x.known() && (x.op == MxOp::SHFL || x.op == MxOp::VOTE);
    const u32 wait_label = lockstep ? t.m.new_id() : 0;
    if (lockstep) {
        t.subgroup_capabilities(false, false);
        t.m.capability(spv::Capability::GroupNonUniformArithmetic);
        const u32 lowest = t.m.op(spv::Op::OpGroupNonUniformUMin, t.t_u32, {t.cu(3), 0, selector});  // Subgroup scope, Reduce (the group operation is a literal)
        selector = t.sel(t.ieq(selector, lowest), selector, t.cu(blocks));
        t.result.iface.subgroup_ops = true;
        t.result.iface.requires_maximal_reconvergence = true;
    }
    t.m.selection_merge(switch_merge);
    {
        std::vector<u32> ops{selector, default_label};
        for (u32 b = 0; b < blocks; ++b) {
            ops.push_back(b);
            ops.push_back(case_labels[b]);
        }
        if (lockstep) {
            ops.push_back(blocks);
            ops.push_back(wait_label);
        }
        t.m.op_void(spv::Op::OpSwitch, ops);
    }
    auto set_next = [&](u32 block_index) { store(cur, t.cu(block_index)); };
    // pop the nearest token of `kind` into `popped` (leaves it unchanged when the stack has none)
    auto emit_pop = [&](u32 kind) {
        const u32 lh = t.m.new_id(), lc = t.m.new_id(), lb = t.m.new_id(), lm = t.m.new_id(), lcont = t.m.new_id();
        t.m.branch(lh);
        t.m.label(lh);
        t.m.loop_merge(lm, lcont);
        t.m.branch(lc);
        t.m.label(lc);
        const u32 depth = load(sp);
        t.m.branch_conditional(t.ine(depth, t.c0), lb, lm);
        t.m.label(lb);
        const u32 lower = t.isub(depth, t.c1);
        store(sp, lower);
        const u32 entry = load(stack_slot(lower));
        store(popped, t.and_(entry, t.cu(0x3FFFFFFF)));
        t.m.branch_conditional(t.ieq(t.shr(entry, t.cu(30)), t.cu(kind)), lm, lcont);
        t.m.label(lcont);
        t.m.branch(lh);
        t.m.label(lm);
    };
    for (u32 b = 0; b < blocks; ++b) {
        const Block& blk = cfg.blocks[b];
        t.m.label(case_labels[b]);
        t.forget_registers();
        t.flow_block_start(b);
        for (u32 i = blk.first; i <= blk.last; ++i) {
            const MxInst& x = in[i];
            if (i == blk.last && blk.term != Term::None) break;
            if (!is_push(x)) {
                translate_instruction(t, x);
                continue;
            }
            // SSY, PBK, PCNT: push (kind, target block), always: these instructions have no guard (the bits where the guard of other instructions sits are zero in every one of the
            // game's SSY and PBK words, 18,349 and 1,865 of them, which a decoder reads as "@P0": they are not a predicate, and the structurizer, which resolves the stack at
            // translation time, does not read them either)
            const s64 target_inst = cfg.target_index(mx_branch_target(x));
            const u32 entry = t.cu((push_kind(x) << 30) | cfg.block_of[static_cast<size_t>(target_inst)]);
            const u32 depth = load(sp);
            const u32 index = t.sel(t.ult(depth, t.cu(kStackDepth)), depth, t.cu(kStackDepth - 1));
            store(stack_slot(index), entry);
            store(sp, t.iadd(depth, t.c1));
        }
        const MxInst& last = in[blk.last];
        t.inst = &last;
        t.guard_done = false;
        auto fallthrough = [&]() {
            if (blk.fall == ~0u) {
                why = "a block falls off its end";
                return;
            }
            set_next(blk.fall);
        };
        switch (blk.term) {
            case Term::None: fallthrough(); break;
            case Term::Bra: {
                const bool cond = last.predicated() || (last.word & 0x1F) != 0xF;
                if (!cond) {
                    set_next(blk.taken);
                } else {
                    u32 condition = last.predicated() ? t.guard() : t.c_true;
                    if ((last.word & 0x1F) != 0xF) condition = t.band(condition, t.cc_test(static_cast<u32>(last.word & 0x1F)));
                    store(cur, t.sel(condition, t.cu(blk.taken), t.cu(blk.fall)));
                }
                break;
            }
            case Term::Exit: {
                const bool cond = last.predicated() || (last.word & 0x1F) != 0xF;
                if (!cond) {
                    t.emit_pixel_epilogue();
                    t.m.ret();
                    continue;  // the block is closed: no branch to the switch merge
                }
                u32 condition = last.predicated() ? t.guard() : t.c_true;
                if ((last.word & 0x1F) != 0xF) condition = t.band(condition, t.cc_test(static_cast<u32>(last.word & 0x1F)));
                const u32 then_label = t.m.new_id(), m2 = t.m.new_id();
                t.m.selection_merge(m2);
                t.m.branch_conditional(condition, then_label, m2);
                t.m.label(then_label);
                t.emit_barriers(t.exit_barriers(cfg.barriers_to_end(blk.fall)));
                t.emit_pixel_epilogue();
                t.m.ret();
                t.m.label(m2);
                fallthrough();
                break;
            }
            case Term::Pop: {
                // SYNC, BRK, CONT: pop the nearest token of the kind and go there (when the guard holds)
                const u32 kind = pop_kind(last);
                if (!last.predicated()) {
                    emit_pop(kind);
                    store(cur, load(popped));
                } else {
                    fallthrough();  // the guard false: the next block; true: the popped target replaces it
                    const u32 then_label = t.m.new_id(), m2 = t.m.new_id(), g = t.guard();
                    t.m.selection_merge(m2);
                    t.m.branch_conditional(g, then_label, m2);
                    t.m.label(then_label);
                    emit_pop(kind);
                    store(cur, load(popped));
                    t.m.branch(m2);
                    t.m.label(m2);
                }
                break;
            }
            case Term::Brx: {
                // the target is the base plus the register; an inner switch maps the offsets to blocks
                const u32 target = t.iadd(t.ld_reg(last.ra()), t.cu(blk.brx_base));
                const u32 inner_merge = t.m.new_id(), inner_default = t.m.new_id();
                std::vector<u32> inner_labels;
                std::vector<std::pair<u32, u32>> unique;  // offset -> block
                for (size_t k = 0; k < blk.brx_offsets.size(); ++k)
                    if (std::none_of(unique.begin(), unique.end(), [&](const auto& u) { return u.first == blk.brx_offsets[k]; })) unique.emplace_back(blk.brx_offsets[k], blk.brx_targets[k]);
                t.m.selection_merge(inner_merge);
                std::vector<u32> ops{target, inner_default};
                for (const auto& [offset, block] : unique) {
                    inner_labels.push_back(t.m.new_id());
                    ops.push_back(offset);
                    ops.push_back(inner_labels.back());
                }
                t.m.op_void(spv::Op::OpSwitch, ops);
                for (size_t k = 0; k < unique.size(); ++k) {
                    t.m.label(inner_labels[k]);
                    set_next(unique[k].second);
                    t.m.branch(inner_merge);
                }
                t.m.label(inner_default);
                t.m.ret();  // a target outside the table: the thread ends
                t.m.label(inner_merge);
                break;
            }
        }
        t.m.branch(switch_merge);
    }
    if (lockstep) {  // a lane that is not at the lowest block waits for its turn
        t.m.label(wait_label);
        t.m.branch(switch_merge);
    }
    t.m.label(default_label);
    t.m.ret();
    t.m.label(switch_merge);
    t.m.branch(cont);
    t.m.label(cont);
    t.m.branch(header);
    t.m.label(merge);
    t.m.unreachable();
    return why.empty();
}

}  // namespace

// ---- translate_shader ----------------------------------------------------------------------------------------------------------------------------------------

namespace {

// Pixel stages with a BRX go to the structurizer (Structurizer::emit_switch), and to the dispatcher only when it cannot take them: their derivatives need the quad to stay together. Off: every BRX
// stage uses the dispatcher, as before aot.13. The structurizer takes most vertex stages too, but they have no derivatives, and their interpolation data (uniform_types) would change with the module's
// shape. Compute BRX stages have warp operations, which the dispatcher's lockstep serves and `shader --check-mem` tests.
constexpr bool kStructuredBrx = true;
bool structures_brx(ShaderKind kind) { return kStructuredBrx && kind == ShaderKind::Pixel; }

bool translate_once(const ShaderStage& stage, const TranslateOptions& options, bool structured, TranslateResult& result, std::string& why) {
    result = TranslateResult{};
    Tx t(stage, options, result);
    t.init_types();
    SpvModule& m = t.m;
    m.set_generator(options.cache_salt);
    m.capability(spv::Capability::Shader);
    m.memory_model(spv::AddressingModel::Logical, spv::MemoryModel::GLSL450);

    Cfg cfg(stage);
    if (!cfg.build()) {
        result.error = cfg.error;
        return false;
    }
    result.iface.blocks = static_cast<u32>(cfg.blocks.size());
    result.iface.instructions = static_cast<u32>(stage.code.insts.size());
    // SYNC, BRK, CONT and BRX have the condition field BRA has (envytools gm107.c), and neither emitter reads it from them, nor the guard of a BRX: declined, not translated as if unset.
    for (u32 i = 0; i < stage.code.insts.size(); ++i) {
        const MxInst& x = stage.code.insts[i];
        const Term term = term_of(x);
        if (cfg.block_of[i] == ~0u || (term != Term::Pop && term != Term::Brx)) continue;
        t.inst = &x;
        if ((x.word & 0x1F) != 0xF) t.note_unsupported(std::format("{} with condition code {}", shader_op_name(x), x.word & 0x1F));
        if (term == Term::Brx && x.predicated()) t.note_unsupported("a guarded BRX");
    }

    std::vector<u32> params;
    const u32 void_fn = m.type_function(t.t_void, {});
    u32 entry_label = 0;
    const u32 main_fn = m.begin_function(t.t_void, void_fn, &params, &entry_label);
    (void)entry_label;

    // test mode (the check tool): the registers come from the buffer and go back at the end
    const u32 test_state = options.alu_test ? t.alu_test_prologue() : 0;
    if (options.hang_guard && !options.alu_test) {
        if (!t.t_u64) t.t_u64 = m.type_int(64, false);
        m.capability(spv::Capability::Int64);
        t.guard_var = m.local_variable(t.p_func_u32, t.cu(options.hang_guard));
    }
    if (!options.alu_test) t.prepare_outputs();

    if (structured) {
        Resolved resolved;
        std::string reason;
        if (cfg.has_brx && !structures_brx(stage.kind)) {
            why = "BRX";
            return false;
        }
        if (!resolve_stack(cfg, resolved, reason, true)) {
            why = reason;
            return false;
        }
        // the instructions of a block, pushes dropped (the stack is resolved statically)
        // After a conditional EXIT with barriers ahead (Tx::leave_alive), the instructions run in `if (alive)` regions and the barriers between them for every invocation.
        std::function<void(u32)> body = [&](u32 b) {
            const Block& blk = cfg.blocks[b];
            t.forget_registers();
            t.flow_block_start(b);
            u32 region_merge = 0;
            auto close_region = [&] {
                if (!region_merge) return;
                t.m.branch(region_merge);
                t.m.label(region_merge);
                region_merge = 0;
                t.forget_registers();  // what the region wrote is known only on the path through it
            };
            for (u32 i = blk.first; i <= blk.last; ++i) {
                const MxInst& x = stage.code.insts[i];
                if (i == blk.last && blk.term != Term::None) break;
                if (is_push(x)) continue;
                if (t.alive_var && x.op != MxOp::BAR && !region_merge) {
                    const u32 alive = t.alive_value(), then_label = t.m.new_id();
                    region_merge = t.m.new_id();
                    t.m.selection_merge(region_merge);
                    t.m.branch_conditional(alive, then_label, region_merge);
                    t.m.label(then_label);
                } else if (x.op == MxOp::BAR) {
                    close_region();
                }
                translate_instruction(t, x);
            }
            close_region();
        };
        Structurizer s(t, cfg, resolved, body);
        if (!s.run(reason)) {
            why = reason;
            return false;  // the caller retries with the dispatcher
        }
        result.iface.tier = cfg.blocks.size() == 1 ? FlowTier::Straight : FlowTier::Structured;
    } else {
        std::string reason;
        if (!emit_dispatcher(t, cfg, reason)) {
            why = reason;
            return false;
        }
    }
    m.end_function();
    (void)test_state;
    t.finish_pixel_inputs();
    u32 location = 0;
    for (const auto& [guest, integer] : t.integer_inputs) {
        m.decorate(t.generic_in.at(guest).var, spv::Decoration::Location, {location++});
        m.decorate(integer, spv::Decoration::Location, {location++});
    }
    // entry point
    std::vector<u32> iface = t.interface_ids;
    // SPIR-V 1.4 and later: every global variable the entry point uses is part of its interface
    if (t.render_params) iface.push_back(t.render_params);
    for (const auto& [bank, var] : t.bank_var) iface.push_back(var);
    if (t.c1_array) iface.push_back(t.c1_array);
    if (t.test_buffer) iface.push_back(t.test_buffer);
    const bool pixel = stage.kind == ShaderKind::Pixel;
    if (options.alu_test) {
        m.entry_point(spv::ExecutionModel::GLCompute, main_fn, "main", iface);
        m.execution_mode(main_fn, spv::ExecutionMode::LocalSize, {32, 1, 1});
    } else if (stage.kind == ShaderKind::Compute) {
        m.execution_mode(main_fn, spv::ExecutionMode::LocalSize, {stage.group[0], stage.group[1], stage.group[2]});
        m.entry_point(spv::ExecutionModel::GLCompute, main_fn, "main", iface);
    } else if (stage.kind == ShaderKind::TessEval) {
        // shader_blob_to_stage checked the domain and decoded the driver parameters.
        m.capability(spv::Capability::Tessellation);
        m.entry_point(spv::ExecutionModel::TessellationEvaluation, main_fn, "main", iface);
        m.execution_mode(main_fn, spv::ExecutionMode::Triangles);
        m.execution_mode(main_fn, stage.tess_spacing == TessSpacing::FractionalOdd ? spv::ExecutionMode::SpacingFractionalOdd :
                                  stage.tess_spacing == TessSpacing::FractionalEven ? spv::ExecutionMode::SpacingFractionalEven : spv::ExecutionMode::SpacingEqual);
        m.execution_mode(main_fn, stage.tess_clockwise ? spv::ExecutionMode::VertexOrderCw : spv::ExecutionMode::VertexOrderCcw);
        if (stage.tess_point_mode) m.execution_mode(main_fn, spv::ExecutionMode::PointMode);
    } else {
        m.entry_point(pixel ? spv::ExecutionModel::Fragment : spv::ExecutionModel::Vertex, main_fn, "main", iface);
        if (pixel) {
            m.execution_mode(main_fn, spv::ExecutionMode::OriginUpperLeft);
            if (result.iface.writes_depth) m.execution_mode(main_fn, spv::ExecutionMode::DepthReplacing);
        }
    }
    // Signed zeros, infinities and NaNs kept as Maxwell does (vk_device.cpp requires shaderSignedZeroInfNanPreserveFloat32). Denormals are not controlled by a mode: the
    // device offers neither flush nor preserve for 32-bit floats, so .FTZ is written out where an instruction has it (Tx::ftz).
    m.capability(spv::Capability::SignedZeroInfNanPreserve);
    m.execution_mode(main_fn, spv::ExecutionMode::SignedZeroInfNanPreserve, {32});
    if ((options.maximal_reconvergence && result.iface.subgroup_ops) || result.iface.requires_maximal_reconvergence) {
        m.extension("SPV_KHR_maximal_reconvergence");
        m.execution_mode(main_fn, spv::ExecutionMode::MaximallyReconvergesKHR);
    }
    result.spirv = m.finish();
    uniform_types(result.spirv, t, result.iface);
    result.ok = t.unsupported.empty();
    for (auto& [what, u] : t.unsupported) result.iface.unsupported.push_back(u);
    return true;
}

}  // namespace

bool shader_flow_builds(const ShaderStage& stage) {
    Cfg cfg(stage);
    return cfg.build();
}

// The shape: every token the two emitters read from the graph. Per block: the kind of its terminator, the blocks it can go to (taken, fall-through), the terminator's opcode, its
// guard (predicate number and sense) and condition-code field, the SSY, PBK and PCNT pushes the block holds (kind and target block, in order), and for a BRX the table's base,
// offsets and target blocks. The bodies are not part of it: both emitters send every body instruction through the same translate_instruction, and the structurizer drops the pushes
// (it resolves the stack statically) where the dispatcher executes them, which the push tokens cover.
std::vector<u32> shader_flow_shape(const ShaderStage& stage) {
    Cfg cfg(stage);
    if (!cfg.build()) return {};
    const auto& in = cfg.insts();
    std::vector<u32> t;
    t.push_back(static_cast<u32>(cfg.blocks.size()));
    for (const Block& b : cfg.blocks) {
        const MxInst& last = in[b.last];
        t.push_back(static_cast<u32>(b.term));
        t.push_back(b.taken);
        t.push_back(b.fall);
        if (b.term != Term::None) {
            t.push_back(static_cast<u32>(last.op));
            t.push_back(static_cast<u32>(mx_bits(last.word, 16, 4)));
            t.push_back(static_cast<u32>(last.word & 0x1F));
        }
        std::vector<u32> pushes;
        for (u32 i = b.first; i <= b.last; ++i) {
            if (!is_push(in[i])) continue;
            pushes.push_back(push_kind(in[i]));
            pushes.push_back(cfg.block_of[static_cast<size_t>(cfg.target_index(mx_branch_target(in[i])))]);
        }
        t.push_back(static_cast<u32>(pushes.size()));
        t.insert(t.end(), pushes.begin(), pushes.end());
        if (b.term == Term::Brx) {
            t.push_back(b.brx_base);
            t.push_back(static_cast<u32>(b.brx_offsets.size()));
            t.insert(t.end(), b.brx_offsets.begin(), b.brx_offsets.end());
            t.insert(t.end(), b.brx_targets.begin(), b.brx_targets.end());
        }
    }
    return t;
}

// Where a stage's warp operations are: SHFL, VOTE and FSWZADD instructions, and how many of them run in code that only some of the lanes of a warp reach. An instruction is
// divergent when it has a guard (a predicated-off lane is not part of it), or when its block does not lie on every path from the entry to an exit (a branch, or a conditional
// EXIT, sends some lanes around it). The paths follow the reconvergence stack where it resolves statically; `resolved` is false when it does not (BRX, or a stack that differs
// between paths) and the stage's operations are then counted as divergent.
WarpUse shader_warp_use(const ShaderStage& stage) {
    WarpUse use;
    Cfg cfg(stage);
    if (!cfg.build()) return use;
    const auto& in = cfg.insts();
    std::vector<u32> sites;  // instruction indices
    for (u32 i = 0; i < in.size(); ++i)
        if (in[i].known() && cfg.block_of[i] != ~0u && (in[i].op == MxOp::SHFL || in[i].op == MxOp::VOTE || in[i].op == MxOp::FSWZADD)) sites.push_back(i);
    use.ops = static_cast<u32>(sites.size());
    if (sites.empty()) return use;
    Resolved resolved;
    std::string why;
    use.resolved = !cfg.has_brx && resolve_stack(cfg, resolved, why);
    const u32 n = static_cast<u32>(cfg.blocks.size()), exit_node = n;
    std::vector<std::vector<u32>> successors(n);
    if (use.resolved) {
        for (u32 b = 0; b < n; ++b) {
            const Block& blk = cfg.blocks[b];
            const MxInst& last = in[blk.last];
            auto add = [&](u32 target) {
                if (target != ~0u) successors[b].push_back(target);
            };
            switch (blk.term) {
                case Term::None: add(blk.fall); break;
                case Term::Bra: add(blk.taken); add(blk.fall); break;
                case Term::Exit: successors[b].push_back(exit_node); add(blk.fall); break;
                case Term::Pop: add(cfg.block_of[resolved.pop_target.at(blk.last)]); add(blk.fall); break;
                case Term::Brx: break;
            }
            (void)last;
        }
    }
    for (const u32 site : sites) {
        const u32 block = cfg.block_of[site];
        bool divergent = in[site].predicated() || !use.resolved;
        if (!divergent && block != 0) {
            // is the exit reachable from the entry without passing through this block?
            std::vector<char> seen(n + 1, 0);
            std::vector<u32> work{0};
            seen[0] = 1;
            while (!work.empty() && !divergent) {
                const u32 b = work.back();
                work.pop_back();
                if (b == exit_node) {
                    divergent = true;
                    break;
                }
                for (const u32 s : successors[b]) {
                    if (s != block && s <= exit_node && !seen[s]) {
                        seen[s] = 1;
                        work.push_back(s);
                    }
                }
            }
        }
        if (divergent) ++use.divergent;
    }
    return use;
}

// The lockstep order against the reconvergence stack (shader_translate.h: WarpOrder). A state is a block with the stack of pushes (instruction indices) a lane carries into it; the
// walk follows every edge, with a BRX going to every entry of its table and a pop to the nearest token of its kind, so paths that leave different stacks are different states and
// nothing is rejected for that.
WarpOrder shader_warp_order(const ShaderStage& stage) {
    WarpOrder out;
    Cfg cfg(stage);
    if (!cfg.build()) return out;
    const auto& in = cfg.insts();
    const u32 n = static_cast<u32>(cfg.blocks.size());
    std::vector<char> warp_block(n, 0);
    for (u32 i = 0; i < in.size(); ++i)
        if (in[i].known() && cfg.block_of[i] != ~0u && (in[i].op == MxOp::SHFL || in[i].op == MxOp::VOTE || in[i].op == MxOp::FSWZADD)) warp_block[cfg.block_of[i]] = 1;
    auto target_block = [&](u32 push) { return cfg.block_of[static_cast<size_t>(cfg.target_index(mx_branch_target(in[push])))]; };
    using Stack = std::vector<u32>;
    std::set<std::pair<u32, Stack>> seen;
    std::vector<std::pair<u32, Stack>> work{{0, {}}};
    std::map<u32, std::pair<bool, bool>> tokens;  // push -> (a lane carried it through a block above its target, a warp operation lies in one of its arms)
    std::vector<std::set<u32>> edges(n);
    constexpr u32 kStateLimit = 400000, kDepthLimit = 24;
    while (!work.empty()) {
        auto [b, stack] = std::move(work.back());
        work.pop_back();
        if (!seen.emplace(b, stack).second) continue;
        if (seen.size() > kStateLimit) {
            out.bounded = false;
            break;
        }
        const Block& blk = cfg.blocks[b];
        Stack after = stack;
        for (u32 i = blk.first; i <= blk.last; ++i)
            if (is_push(in[i]) && !(i == blk.last && blk.term != Term::None) && after.size() < kDepthLimit) after.push_back(i);
        for (const Stack* s : {&stack, &after})
            for (const u32 push : *s) {
                auto& token = tokens[push];
                if (b > target_block(push)) token.first = true;
                if (warp_block[b]) token.second = true;
            }
        auto go = [&](u32 to, const Stack& with) {
            if (to == ~0u) return;
            edges[b].insert(to);
            work.emplace_back(to, with);
        };
        const MxInst& last = in[blk.last];
        switch (blk.term) {
            case Term::None: go(blk.fall, after); break;
            case Term::Bra: go(blk.taken, after); go(blk.fall, after); break;
            case Term::Exit: go(blk.fall, after); break;
            case Term::Brx:
                for (const u32 t : blk.brx_targets) go(t, after);
                go(blk.fall, after);
                break;
            case Term::Pop: {
                const u32 kind = pop_kind(last);
                Stack rest = after;
                while (!rest.empty() && push_kind(in[rest.back()]) != kind) rest.pop_back();
                if (!rest.empty()) {
                    const u32 target = target_block(rest.back());
                    rest.pop_back();
                    go(target, rest);
                }
                go(blk.fall, after);
                break;
            }
        }
    }
    out.states = static_cast<u32>(seen.size());
    // the blocks from which a warp operation can be reached (over the edges the walk found)
    std::vector<char> reaches_warp(warp_block);
    for (bool changed = true; changed;) {
        changed = false;
        for (u32 b = 0; b < n; ++b)
            if (!reaches_warp[b])
                for (const u32 s : edges[b])
                    if (reaches_warp[s]) {
                        reaches_warp[b] = 1;
                        changed = true;
                        break;
                    }
    }
    out.tokens = static_cast<u32>(tokens.size());
    for (const auto& [push, flags] : tokens) {
        if (!flags.first) continue;
        ++out.below_arm;
        if (flags.second || reaches_warp[target_block(push)]) ++out.warp_after;
    }
    return out;
}

TranslateResult translate_shader(const ShaderStage& stage, const TranslateOptions& options) {
    TranslateResult result;
    std::string why;
    if (!options.alu_test && stage.kind != ShaderKind::Vertex && stage.kind != ShaderKind::Pixel && stage.kind != ShaderKind::Compute && stage.kind != ShaderKind::TessEval) {
        // Not a stage that is translated (tessellation control and geometry: the game has none, and the runtime makes a pass-through control stage): the stage itself is the first
        // blocker, and a scan of its instructions names the instructions it needs too (control flow is not followed: every instruction is looked at once).
        TranslateOptions scan = options;
        scan.alu_test = false;
        Tx t(stage, scan, result);
        t.init_types();
        const u32 void_fn = t.m.type_function(t.t_void, {});
        t.m.begin_function(t.t_void, void_fn);
        for (const MxInst& i : stage.code.insts) {
            if (!i.known() || term_of(i) != Term::None || is_push(i) || i.op == MxOp::EXIT || i.op == MxOp::BRA) continue;
            translate_instruction(t, i);
        }
        Unsupported self{std::format("{} stage", shader_kind_name(stage.kind)), stage.code_start, 0, 1};
        result.iface.unsupported.push_back(self);
        for (auto& [what, u] : t.unsupported) result.iface.unsupported.push_back(u);
        result.iface.instructions = static_cast<u32>(stage.code.insts.size());
        return result;
    }
    if (!options.force_dispatcher && translate_once(stage, options, true, result, why)) {
        result.ok = result.iface.unsupported.empty();
        return result;
    }
    const std::string reason = why;
    if (translate_once(stage, options, false, result, why)) {
        result.iface.tier = FlowTier::Dispatcher;
        result.iface.tier_reason = options.force_dispatcher ? "requested" : reason;
        result.ok = result.iface.unsupported.empty();
        return result;
    }
    if (result.error.empty()) result.error = why;
    return result;
}

}  // namespace ttyd
