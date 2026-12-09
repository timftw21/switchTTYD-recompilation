#pragma once
// A small symbolic evaluator over A64 instructions: enough to follow the value of a register through
// address arithmetic, loads and extensions. Used by the indirect-branch recognisers and by the
// constant-propagation pass.

#include <array>
#include <optional>

#include "recompiler/analysis_internal.h"

namespace ttyd::analysis {

inline u64 apply_extend(u64 v, a64::Extend e) {
    switch (e) {
        case a64::Extend::Uxtb: return v & 0xFF;
        case a64::Extend::Uxth: return v & 0xFFFF;
        case a64::Extend::Uxtw: return v & 0xFFFFFFFFull;
        case a64::Extend::Uxtx: case a64::Extend::Sxtx: return v;
        case a64::Extend::Sxtb: return static_cast<u64>(static_cast<s64>(static_cast<s8>(v)));
        case a64::Extend::Sxth: return static_cast<u64>(static_cast<s64>(static_cast<s16>(v)));
        case a64::Extend::Sxtw: return static_cast<u64>(static_cast<s64>(static_cast<s32>(v)));
    }
    return v;
}

inline const char* node_kind_name(Node::Kind k) {
    switch (k) {
        case Node::Unknown: return "unknown";
        case Node::Const: return "constant";
        case Node::Arg: return "register";
        case Node::Zx32: return "32-bit value";
        case Node::Mask: return "masked value";
        case Node::Load: return "load";
        case Node::Add: return "sum";
    }
    return "?";
}

// ---------------------------------------------------------------------------------------
// Symbolic evaluation
// ---------------------------------------------------------------------------------------

struct Eval {
    std::vector<Node> pool;
    std::array<int, 32> reg{};  // x0..x30, and the stack pointer at 31
    int unknown = 0;
    bool flags_valid = false;
    int flag_lhs = -1, flag_rhs = -1;
    u64 flag_site = 0;
    std::string flag_text;

    // `known` gives registers whose values are already known constants (module offsets or plain numbers).
    explicit Eval(const std::array<std::optional<u64>, 31>* known = nullptr) {
        pool.reserve(256);
        unknown = make({});
        for (unsigned r = 0; r < 32; ++r) reg[r] = (known && r < 31 && (*known)[r]) ? constant(*(*known)[r]) : arg(r, 0);
    }

    int make(const Node& n) {
        pool.push_back(n);
        return static_cast<int>(pool.size()) - 1;
    }
    const Node& node(int n) const { return pool[static_cast<size_t>(n)]; }
    int constant(u64 c, u64 site = 0) {
        Node n;
        n.kind = Node::Const;
        n.c = c;
        n.site = site;
        return make(n);
    }
    int arg(unsigned r, u64 offset) {
        Node n;
        n.kind = Node::Arg;
        n.reg = static_cast<u8>(r);
        n.c = offset;
        return make(n);
    }
    int zx32(int a) {
        const Node& n = node(a);
        if (n.kind == Node::Const) return constant(n.c & 0xFFFFFFFFull, n.site);
        if (n.kind == Node::Zx32 || (n.kind == Node::Mask && n.c <= 0xFFFFFFFFull) || (n.kind == Node::Load && !n.sign && n.size <= 4)) return a;
        Node z;
        z.kind = Node::Zx32;
        z.a = a;
        return make(z);
    }
    int mask(int a, u64 m) {
        const Node& n = node(a);
        if (n.kind == Node::Const) return constant(n.c & m, n.site);
        // A mask of 32 bits or fewer ignores a 32-bit zero extension below it, and masks combine.
        if (n.kind == Node::Zx32 && m <= 0xFFFFFFFFull) return mask(n.a, m);
        if (n.kind == Node::Mask) return mask(n.a, n.c & m);
        Node z;
        z.kind = Node::Mask;
        z.c = m;
        z.a = a;
        return make(z);
    }
    int load(int address, u8 size, bool sign) {
        Node n;
        n.kind = Node::Load;
        n.a = address;
        n.size = size;
        n.sign = sign;
        return make(n);
    }
    int add_imm(int a, u64 imm, u64 site = 0) {
        const Node& n = node(a);
        if (n.kind == Node::Const) return constant(n.c + imm, site ? site : n.site);
        if (n.kind == Node::Arg) return arg(n.reg, n.c + imm);
        Node s;
        s.kind = Node::Add;
        s.a = a;
        s.b = constant(imm);
        return make(s);
    }
    // a + (extend(b) << shift)
    // With `fold` false a constant second operand is kept as an operand even when `a` is constant too, so that a
    // table address stays visible as base plus index.
    int add(int a, int b, a64::Extend ext, unsigned shift, u64 site = 0, bool fold = true) {
        const Node& nb = node(b);
        if (nb.kind == Node::Const && (fold || node(a).kind != Node::Const)) return add_imm(a, apply_extend(nb.c, ext) << shift, site);
        Node s;
        s.kind = Node::Add;
        s.a = a;
        s.b = b;
        s.ext = ext;
        s.shift = static_cast<u8>(shift);
        return make(s);
    }

    int read(const a64::Reg& r) {
        if (!r.is_gpr()) return unknown;
        if (r.is_zero()) return constant(0);
        const int v = reg[r.num];
        return r.wide() ? v : zx32(v);
    }
    void write(const a64::Reg& r, int v) {
        if (!r.is_gpr() || r.is_zero()) return;
        if (v == unknown) v = make({});
        reg[r.num] = r.wide() ? v : zx32(v);
    }
    void clobber(u32 mask_bits) {
        for (unsigned r = 0; r < 31; ++r)
            if ((mask_bits >> r) & 1) reg[r] = make({});
    }

    int address_of(const Insn& i) {
        const int base = read(i.rn);
        switch (i.addr) {
            case a64::AddrMode::Offset: case a64::AddrMode::Unscaled: case a64::AddrMode::PreIndex:
                return add_imm(base, static_cast<u64>(i.imm));
            case a64::AddrMode::PostIndex: case a64::AddrMode::PostIndexReg:
                return base;
            case a64::AddrMode::RegOffset:
                return add(base, read(i.rm), i.extend, i.extend_amount, 0, /*fold=*/false);
            default:
                return unknown;
        }
    }

    void step(const Insn& i, u64 pc) {
        switch (i.op) {
            case Op::Adr:
                write(i.rd, constant(pc + static_cast<u64>(i.imm), pc));
                return;
            case Op::Adrp:
                write(i.rd, constant((pc & ~u64{0xFFF}) + static_cast<u64>(i.imm), pc));
                return;
            case Op::Add: case Op::Sub: {
                const int a = read(i.rn);
                int b = unknown;
                bool plain = false;  // operand 2 is a value we can use unchanged
                if (i.form == a64::Form::Imm) {
                    b = constant(static_cast<u64>(i.imm));
                    plain = true;
                } else if (i.form == a64::Form::Shifted && i.shift == a64::Shift::Lsl) {
                    b = read(i.rm);
                    plain = i.shift_amount == 0;
                } else if (i.form == a64::Form::Extended) {
                    b = read(i.rm);
                }
                int result = unknown;
                if (i.op == Op::Add) {
                    if (i.form == a64::Form::Imm) result = add_imm(a, static_cast<u64>(i.imm), pc);
                    else if (i.form == a64::Form::Shifted && i.shift == a64::Shift::Lsl) result = add(a, b, a64::Extend::Uxtx, i.shift_amount, pc);
                    else if (i.form == a64::Form::Extended) result = add(a, b, i.extend, i.extend_amount, pc);
                } else if (i.form == a64::Form::Imm) {
                    result = add_imm(a, ~static_cast<u64>(i.imm) + 1, pc);
                }
                if (i.setflags) {
                    flags_valid = i.op == Op::Sub && (plain || i.form == a64::Form::Extended);
                    flag_lhs = a;
                    flag_rhs = plain ? b : unknown;
                    flag_site = pc;
                    flag_text = a64::to_string(i);
                }
                write(i.rd, result);
                return;
            }
            case Op::Movz:
                write(i.rd, constant(static_cast<u64>(i.imm) << i.shift_amount, pc));
                return;
            case Op::Movn:
                write(i.rd, constant(~(static_cast<u64>(i.imm) << i.shift_amount), pc));
                return;
            case Op::Movk: {
                const Node& old = node(read(i.rd));
                if (old.kind != Node::Const) {
                    write(i.rd, unknown);
                    return;
                }
                const u64 hole = u64{0xFFFF} << i.shift_amount;
                write(i.rd, constant((old.c & ~hole) | (static_cast<u64>(i.imm) << i.shift_amount), pc));
                return;
            }
            case Op::Orr:
                if (i.form == a64::Form::Shifted && i.rn.is_zero() && i.shift == a64::Shift::Lsl && i.shift_amount == 0) write(i.rd, read(i.rm));
                else if (i.form == a64::Form::Imm && i.rn.is_zero()) write(i.rd, constant(i.bits, pc));
                else write(i.rd, unknown);
                return;
            case Op::And:
                if (i.setflags) flags_valid = false;
                if (i.form == a64::Form::Imm && i.bits != 0 && (i.bits & (i.bits + 1)) == 0) write(i.rd, mask(read(i.rn), i.bits));
                else write(i.rd, unknown);
                return;
            case Op::Ubfm: {
                const u64 lsb = static_cast<u64>(i.imm), msb = i.imm2;
                if (lsb == 0 && (msb == 31 || msb == 7 || msb == 15)) {
                    // UXTW, UXTB, UXTH
                    write(i.rd, msb == 31 ? zx32(read(i.rn)) : mask(read(i.rn), (u64{1} << (msb + 1)) - 1));
                } else if (msb >= lsb && msb - lsb + 1 < 64) {
                    // UBFX: the field is msb-lsb+1 bits wide, so the result is below 2^width whatever the operand holds
                    const u64 width_mask = (u64{1} << (msb - lsb + 1)) - 1;
                    const Node& operand = node(read(i.rn));
                    write(i.rd, operand.kind == Node::Const ? constant((operand.c >> lsb) & width_mask, pc) : mask(make({}), width_mask));
                } else {
                    write(i.rd, unknown);
                }
                return;
            }
            case Op::Ldr: {
                if (i.addr == a64::AddrMode::Literal) {
                    write(i.rt, unknown);
                    return;
                }
                const int ea = address_of(i);
                if (i.rt.is_gpr()) write(i.rt, load(ea, i.access, i.sign_extend));
                if (i.addr == a64::AddrMode::PreIndex || i.addr == a64::AddrMode::PostIndex) write(i.rn, add_imm(read(i.rn), static_cast<u64>(i.imm)));
                return;
            }
            case Op::Ldp: {
                const int ea = address_of(i);
                const u8 bytes = i.access ? i.access : static_cast<u8>(i.size / 8);
                const bool wide = i.rt.is_gpr();
                if (wide) write(i.rt, load(ea, bytes, i.sign_extend));
                if (i.rt2.is_gpr()) write(i.rt2, load(add_imm(ea, bytes), bytes, i.sign_extend));
                if (i.addr == a64::AddrMode::PreIndex || i.addr == a64::AddrMode::PostIndex) write(i.rn, add_imm(read(i.rn), static_cast<u64>(i.imm)));
                return;
            }
            case Op::Str: case Op::Stp:
                if (i.addr == a64::AddrMode::PreIndex || i.addr == a64::AddrMode::PostIndex) write(i.rn, add_imm(read(i.rn), static_cast<u64>(i.imm)));
                return;
            case Op::Bl: case Op::Blr: case Op::Svc:
                clobber(0x7FFFFu | (1u << 30));
                flags_valid = false;
                return;
            case Op::B: case Op::BCond: case Op::Cbz: case Op::Cbnz: case Op::Tbz: case Op::Tbnz: case Op::Br:
                return;
            default:
                if (i.setflags || i.op == Op::Ccmp || i.op == Op::Ccmn || i.op == Op::Fcmp || i.op == Op::Fcmpe ||
                    i.op == Op::Fccmp || i.op == Op::Fccmpe || (i.op == Op::Msr && i.sysreg == 0x5A10)) flags_valid = false;
                clobber(gpr_writes(i));
                if (i.rd.is_sp() || (i.rn.is_sp() && (i.addr == a64::AddrMode::PostIndex || i.addr == a64::AddrMode::PreIndex ||
                                                      i.addr == a64::AddrMode::PostIndexReg))) reg[31] = make({});
                return;
        }
    }
};

inline bool same(const std::vector<Node>& p, int a, int b) {
    if (a == b) return true;
    if (a < 0 || b < 0) return false;
    const Node &x = p[static_cast<size_t>(a)], &y = p[static_cast<size_t>(b)];
    if (x.kind != y.kind) return false;
    switch (x.kind) {
        case Node::Unknown: return false;
        case Node::Const: return x.c == y.c;
        case Node::Arg: return x.reg == y.reg && x.c == y.c;
        case Node::Zx32: return same(p, x.a, y.a);
        case Node::Mask: return x.c == y.c && same(p, x.a, y.a);
        case Node::Load: return false;  // two loads from the same address may read different values
        case Node::Add: return x.shift == y.shift && x.ext == y.ext && same(p, x.a, y.a) && same(p, x.b, y.b);
    }
    return false;
}

// A value with 32-bit zero extensions removed: the compare and the table index may differ only there.
inline int core(const std::vector<Node>& p, int n) {
    while (n >= 0 && p[static_cast<size_t>(n)].kind == Node::Zx32) n = p[static_cast<size_t>(n)].a;
    return n;
}

}  // namespace ttyd::analysis
