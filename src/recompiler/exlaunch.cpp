#include "recompiler/exlaunch.h"

#include <algorithm>
#include <array>
#include <bit>
#include <optional>
#include <print>
#include <set>

#include "recompiler/eval.h"
#include "system/bindings.h"

namespace ttyd {
namespace {
using namespace a64;
using Addresses = std::set<u64>;

bool conditional(Op op) {
    return op == Op::BCond || op == Op::Cbz || op == Op::Cbnz || op == Op::Tbz || op == Op::Tbnz;
}

bool mod_store(Op op) {
    switch (op) {
        case Op::Str: case Op::Stp: case Op::Stlr: case Op::Stxr: case Op::Stxp: case Op::St1: case Op::St2: case Op::St3: case Op::St4:
        case Op::Swp: case Op::Cas: case Op::Casp: case Op::Ldadd: case Op::Ldclr: case Op::Ldeor: case Op::Ldset:
        case Op::Ldsmax: case Op::Ldsmin: case Op::Ldumax: case Op::Ldumin: return true;
        default: return false;
    }
}

// Bytes an instruction loads or stores. 0: it accesses no memory.
u64 mod_access(const Insn& i) {
    switch (i.op) {
        case Op::Ldr: case Op::Ldar: case Op::Ldxr: return i.access;
        case Op::Ldp: case Op::Ldxp: case Op::Stp: case Op::Stxp: case Op::Casp: return u64{2} * i.access;
        case Op::Ld1: case Op::Ld2: case Op::Ld3: case Op::Ld4: case Op::St1: case Op::St2: case Op::St3: case Op::St4:
            return u64{i.nregs} * (i.rt.idx < 0 ? arr_bits(i.rt.arr) / 8 : i.access);
        case Op::Ld1r: case Op::Ld2r: case Op::Ld3r: case Op::Ld4r: return u64{i.nregs} * i.access;
        default: return mod_store(i.op) ? i.access : 0;
    }
}

// Preserve the origin of a value loaded through the module list. For example, after
// ldr x0,[list,#field]; add x0,x0,#delta, the installer receives {field, delta}.
struct Value {
    enum Kind { Unknown, Constant, Loaded, Original } kind = Unknown;
    u64 value = 0, slot = 0;
    bool given = false;  // derived from an argument of the routine being followed
    static Value constant(u64 n) { return {Constant, n}; }
    Value plus(u64 n) const { return kind == Constant || kind == Loaded ? Value{kind, value + n, slot, given} : Value{}; }
    friend bool operator==(const Value&, const Value&) = default;
};
struct Registers {
    std::array<Value, 32> x{};
    Value get(Reg r) const { return !r.is_gpr() ? Value{} : r.is_zero() ? Value::constant(0) : x[r.num]; }
    void set(Reg r, Value v) {
        if (!r.is_gpr() || r.num == 31) return;
        if (!r.wide()) v = v.kind == Value::Constant ? Value::constant(static_cast<u32>(v.value)) : Value{};
        x[r.num] = v;
    }
    void call(Value result = {}) {
        std::fill_n(x.begin(), 19, Value{});
        x[0] = result;
        x[30] = {};
    }
    // Where paths join, only what they agree on is known. True when that changed something.
    bool meet(const Registers& other) {
        bool changed = false;
        for (size_t k = 0; k < x.size(); ++k)
            if (x[k].kind != Value::Unknown && x[k] != other.x[k]) { x[k] = {}; changed = true; }
        return changed;
    }
};
struct Access {
    Value address;
    u64 size = 0;
};
// Module data by byte, and the calls already followed for it with the addresses they were given.
struct Reach {
    Addresses bytes;
    std::set<std::pair<u64, std::array<u64, 8>>> calls;
};

struct Discovery {
    const LinkedModule& m;
    const LinkedProgram& game;
    ExlaunchPlan plan;
    std::map<u64, std::string> symbols;
    std::map<u64, std::string> unresolved;
    Addresses inline_entries, entry_points, starts, followed;
    Reach globals;
    std::map<u64, u64> heap;  // newlib's heap bounds, as the module's start-up sets them
    const bool newlib;        // the callbacks use the module's own C heap (see discover_exlaunch)
    LinkedProgram relocated;
    ProgramAnalysis analyzed;  // of `relocated`, for the jump tables of one routine
    u64 analyzed_for = ~u64{0};
    std::map<u64, HookKind> installers;
    std::map<u64, std::string> libraries;
    u64 main_field = 0;
    size_t work = 0;

    Discovery(const LinkedModule& mod, const LinkedProgram& linked, bool own_heap) : m(mod), game(linked), newlib(own_heap) {}
    bool text(u64 off) const { return off < m.text_size() && off % 4 == 0; }
    bool data(u64 off) const { return off >= m.nso.data.memory_offset && off < m.memory_size(); }
    Insn instruction(u64 pc) {
        if (!text(pc)) fail("exlaunch: invalid code target 0x{:x}", pc);
        if (++work > 50000000) fail("exlaunch: static analysis budget exceeded");
        return decode(load<u32>(m.nso.image, pc));
    }
    [[noreturn]] void error(u64 pc, std::string_view reason) const {
        fail("exlaunch + 0x{:x} (0x{:08x}): {}", pc, load<u32>(m.nso.image, pc), reason);
    }
    u64 tag(const char* name) const {
        auto it = m.info.dynamic_tags.find(name);
        return it != m.info.dynamic_tags.end() ? it->second : 0;
    }
    void write(u64 at, u64 value) {
        if (!data(at) || at % 8 || m.memory_size() - at < 8) fail("exlaunch: invalid data slot 0x{:x}", at);
        auto [it, inserted] = plan.writes.emplace(at, value);
        if (!inserted && it->second != value) fail("exlaunch: conflicting data slot 0x{:x}", at);
    }
    void link() {
        for (const auto& s : m.info.symbols) {
            if (!s.defined()) continue;
            if (s.name == "exl_inline_hook_impl" || s.name == "exl_inline_float_hook_impl") inline_entries.insert(s.value);
            if (!s.name.empty()) symbols.emplace(s.value, s.name);
        }
        for (const auto& r : m.info.relocation_table) {
            if (r.type == R_AARCH64_NONE) continue;
            u64 value = m.base;
            if (r.type != R_AARCH64_RELATIVE) {
                if (r.type != R_AARCH64_ABS64 && r.type != R_AARCH64_GLOB_DAT && r.type != R_AARCH64_JUMP_SLOT)
                    fail("exlaunch: unsupported relocation {} at 0x{:x}", r.type, r.offset);
                if (!r.symbol || r.symbol > m.info.symbols.size()) fail("exlaunch: invalid symbol index");
                const auto& s = m.info.symbols[r.symbol - 1];
                if (s.defined()) value += s.value;
                else {
                    value = 0;
                    for (const auto& lm : game.modules) {
                        auto it = std::ranges::find_if(lm.info.symbols, [&](const auto& e) { return e.has_image_offset() && e.bind && e.name == s.name; });
                        if (it != lm.info.symbols.end()) { value = lm.base + it->value; break; }
                    }
                    // The Switch loader's private imports can occur in the unused exlaunch
                    // bootstrap. Diagnose them if a translated routine actually references them.
                    if (!value && s.bind != 2) {
                        if (r.type != R_AARCH64_GLOB_DAT) fail("exlaunch: unresolved import {}", s.name);
                        unresolved.emplace(r.offset, s.name);
                        continue;
                    }
                }
            }
            write(r.offset, value + static_cast<u64>(r.addend));
        }
    }

    // What a load from a known address gives: a relocated pointer, a constant, or the field it came from.
    Value loaded(const Value& address, u64 size) const {
        if (address.kind != Value::Constant || size != 8) return {};
        const u64 off = address.value - m.base;
        if (const auto it = plan.writes.find(off); it != plan.writes.end()) return Value::constant(it->second);
        if (data(off)) return {Value::Loaded, 0, off};
        return off < m.image_size() && m.image_size() - off >= 8 ? Value::constant(load<u64>(m.nso.image, off)) : Value{};
    }

    // Fold only address materialization and literal arithmetic. Unknown values stay
    // unknown, including mutable memory, spilled arguments and call-clobbered registers.
    Access step(Registers& regs, u64 pc, const Insn& i) const {
        const Value n = regs.get(i.rn), b = regs.get(i.rm), old = regs.get(i.rd);
        const auto imm = static_cast<u64>(i.imm);
        Access access{{}, mod_access(i)};
        if (access.size) {
            if (i.addr == AddrMode::Literal) access.address = Value::constant(m.base + pc + imm);
            else if (i.addr == AddrMode::Offset || i.addr == AddrMode::Unscaled || i.addr == AddrMode::PreIndex) access.address = n.plus(imm);
            else if (i.addr != AddrMode::RegOffset) access.address = n;
            else if (b.kind == Value::Constant) access.address = n.plus(analysis::apply_extend(b.value, i.extend) << i.extend_amount);
        }
        // Whatever the instruction writes is unknown unless a case below says otherwise.
        for (u32 written = analysis::gpr_writes(i); written; written &= written - 1) regs.x[static_cast<size_t>(std::countr_zero(written))] = {};
        switch (i.op) {
            case Op::Adr: regs.set(i.rd, Value::constant(m.base + pc + imm)); break;
            case Op::Adrp: regs.set(i.rd, Value::constant(((m.base + pc) & ~u64{4095}) + imm)); break;
            case Op::Movz: regs.set(i.rd, Value::constant(imm << i.shift_amount)); break;
            case Op::Movn: regs.set(i.rd, Value::constant(~(imm << i.shift_amount))); break;
            case Op::Movk:
                if (old.kind == Value::Constant)
                    regs.set(i.rd, Value::constant((old.value & ~(u64{0xffff} << i.shift_amount)) | (imm << i.shift_amount)));
                break;
            case Op::Orr:
                if (i.form == Form::Imm && n.kind == Value::Constant) regs.set(i.rd, Value::constant(n.value | i.bits));
                else if (i.form == Form::Shifted && i.rn.is_zero() && !i.shift_amount) regs.set(i.rd, b);
                break;
            case Op::Add: case Op::Sub:
                if (i.form == Form::Imm) regs.set(i.rd, n.plus(i.op == Op::Add ? imm : -imm));
                else if (i.form == Form::Shifted && i.shift == Shift::Lsl && b.kind == Value::Constant)
                    regs.set(i.rd, n.plus((i.op == Op::Add ? b.value : -b.value) << i.shift_amount));
                else if (i.form == Form::Shifted && i.op == Op::Add && !i.shift_amount && n.kind == Value::Constant) regs.set(i.rd, b.plus(n.value));
                break;
            case Op::Ldr: regs.set(i.rt, loaded(access.address, i.access)); break;
            case Op::Ldp:
                regs.set(i.rt, loaded(access.address, i.access));
                regs.set(i.rt2, loaded(access.address.plus(i.access), i.access));
                break;
            case Op::Bl: case Op::Blr: regs.call(); break;
            default: break;
        }
        if (i.addr == AddrMode::PostIndex || i.addr == AddrMode::PreIndex) regs.set(i.rn, n.plus(imm));
        return access;
    }

    // Visits every instruction a routine can reach, with the values it finds and leaves. `visit` returns where control goes next.
    // An instruction is visited again when another path brings different values, until they settle.
    template <class Visit> std::map<u64, Registers> walk(u64 start, const Registers& entry, Visit&& visit) {
        std::map<u64, Registers> reached{{start, entry}};
        Addresses remaining{start};
        while (!remaining.empty()) {
            const u64 pc = *remaining.begin();
            remaining.erase(remaining.begin());
            const Registers before = reached.at(pc);
            Registers after = before;
            const auto i = instruction(pc);
            const Access access = step(after, pc, i);
            const std::vector<u64> next = visit(pc, i, before, after, access);
            for (u64 to : next) {
                const auto [it, fresh] = reached.emplace(to, after);
                if (fresh || it->second.meet(after)) remaining.insert(to);
            }
        }
        return reached;
    }

    // Adds the module data one instruction names or accesses. Relocated slots stay out: two routines that load the same GOT entry are not related.
    void note(Reach& reach, const Insn& i, const Registers& after, const Access& access, bool given_only) const {
        const auto add = [&](const Value& v, u64 size) {
            if (v.kind != Value::Constant || (given_only && !v.given)) return;
            for (u64 at = v.value - m.base; size; ++at, --size)
                if (data(at)) reach.bytes.insert(at);
        };
        const u64 at = access.address.value - m.base;
        if (access.size && (mod_store(i.op) || !plan.writes.contains(at & ~u64{7}))) add(access.address, access.size);
        if (i.op == Op::Adrp) return;
        for (u32 written = analysis::gpr_writes(i); written; written &= written - 1)
            if (const Value& v = after.x[static_cast<size_t>(std::countr_zero(written))]; !plan.writes.contains(v.value - m.base)) add(v, 1);
    }

    // A forward branch past the start of another routine leaves this one.
    bool leaves(u64 start, u64 to) const {
        const auto next = starts.upper_bound(start);
        return to < start || (next != starts.end() && *next <= to);
    }

    // Adds the data a routine sets up or uses. Constructors are often calls that only see their object as an argument, so
    // follow calls with the addresses they are given. In those, count only what the arguments lead to: the runtime's own
    // state (the atexit list) would otherwise tie every initializer to every other.
    void touch(Reach& reach, u64 start, const Registers& entry, unsigned depth = 0) {
        walk(start, entry, [&](u64 pc, const Insn& i, const Registers& before, const Registers& after, const Access& access) -> std::vector<u64> {
            note(reach, i, after, access, depth != 0);
            if (!i.valid() || i.op == Op::Udf || i.op == Op::Ret || i.op == Op::Br || i.op == Op::Brk) return {};
            std::vector<u64> next;
            if (i.op != Op::B && text(pc + 4)) next.push_back(pc + 4);
            if (i.op == Op::B || i.op == Op::Bl || conditional(i.op)) {
                const u64 to = pc + static_cast<u64>(i.imm);
                if (!text(to)) return {};
                if (i.op != Op::Bl && !leaves(start, to)) next.push_back(to);
                else if (library(to) == "exl_abort") return {};
                else pass(reach, to, before, depth);
            }
            return next;
        });
    }
    void pass(Reach& reach, u64 to, const Registers& caller, unsigned depth) {
        Registers arguments;
        std::array<u64, 8> key{};
        for (size_t k = 0; k < key.size(); ++k) {
            const Value& v = caller.x[k];
            if (v.kind != Value::Constant || !data(v.value - m.base) || (depth && !v.given)) continue;
            arguments.x[k] = v;
            arguments.x[k].given = true;
            key[k] = v.value;
        }
        if (depth < 8 && std::ranges::any_of(key, [](u64 v) { return v != 0; }) && library(to).empty() && reach.calls.emplace(to, key).second)
            touch(reach, to, arguments, depth + 1);
    }

    // Inline installation takes the address
    // of the register-saving stub. The A64 detour writer builds a B instruction from a
    // signed 26-bit displacement and updates the target with an exclusive store.
    std::optional<HookKind> installer(u64 target) {
        if (auto it = installers.find(target); it != installers.end()) return it->second;
        const auto& name = symbols[target];
        if (name.contains("HookInline") || name.contains("InlineHookImpl")) return HookKind::Inline;
        if (name.contains("HookFuncImpl") || name.contains("4nx644HookE")) return HookKind::Trampoline;
        Registers r;
        bool branch = false, mask = false, exclusive = false;
        for (u64 at = target; at < target + 512 && text(at); at += 4) {
            const auto i = instruction(at);
            if (!i.valid() || i.op == Op::Ret || i.op == Op::Udf || i.op == Op::Br) break;
            step(r, at, i);
            if (i.op == Op::Ldr || i.op == Op::Adr || i.op == Op::Add) {
                auto v = r.get(i.op == Op::Ldr ? i.rt : i.rd);
                if (v.kind == Value::Constant && inline_entries.contains(v.value - m.base))
                    return installers[target] = HookKind::Inline;
            }
            if (i.op == Op::And && i.bits == 0x3ffffff) mask = true;
            if (i.op == Op::Stxr) exclusive = true;
            if (i.rd.is_gpr() && r.get(i.rd).kind == Value::Constant && r.get(i.rd).value == 0x14000000) branch = true;
            if (exclusive && mask && branch) return installers[target] = HookKind::Trampoline;
            if (i.op == Op::B) break;
        }
        return {};
    }

    u64 module_flag = 0;
    bool guard(const Registers& r, const Insn& i, u64 pc) {
        if ((i.op != Op::Tbz && i.op != Op::Tbnz) || i.imm2 != 1) return false;
        const auto flag = r.get(i.rt);
        if (flag.kind != Value::Loaded || (module_flag && module_flag != flag.slot)) return false;
        // Only take the "module is present" path if the alternative is a fatal
        // assertion. A user setting with the same bit number must stay unresolved.
        const u64 failure = i.op == Op::Tbz ? pc + i.imm : pc + 4;
        for (u64 at = failure; text(at) && at < failure + 96; at += 4) {
            auto op = instruction(at);
            if (op.op == Op::Brk || ((op.op == Op::Bl || op.op == Op::B) && text(at + op.imm) && library(at + op.imm) == "exl_abort")) {
                module_flag = flag.slot;
                return true;
            }
            if (op.op == Op::B || op.op == Op::Bl || op.op == Op::Ret || conditional(op.op)) break;
        }
        return false;
    }

    // hook::Initialize provisions the trampoline and inline code pools. Follow the
    // second allocation's tail call and verify both use the same allocator.
    bool initializes_pools(u64 pc) {
        Registers r;
        u64 allocate = 0;
        for (int count = 0; count < 40 && text(pc); ++count, pc += 4) {
            const auto i = instruction(pc);
            if (i.op == Op::Ret || conditional(i.op)) break;
            if (i.op == Op::Bl || i.op == Op::B) {
                const auto dst = pc + i.imm;
                if (r.x[2].kind == Value::Constant && r.x[2].value && r.x[2].value % 4096 == 0 &&
                    r.x[0].kind == Value::Constant && data(r.x[0].value - m.base)) {
                    if (allocate) return allocate == dst;
                    allocate = dst;
                }
                if (i.op == Op::B) {
                    if (!allocate) break;
                    pc = dst - 4;
                    continue;
                }
            }
            step(r, pc, i);
        }
        return false;
    }

    // A non-inlined GetMainModuleBase returns the same load expression as an inlined access.
    Value registration(u64 start, Registers r, unsigned depth = 0) {
        if (depth > 8) error(start, "recursive hook installation");
        Addresses seen;
        for (u64 pc = start; ; pc += 4) {
            if (!seen.insert(pc).second || seen.size() > 4096) error(start, "dynamic hook installation loop");
            const auto i = instruction(pc);
            if (i.op == Op::Ret) return r.x[0];
            if (guard(r, i, pc)) {
                if (i.op == Op::Tbnz) pc += i.imm - 4;
                continue;
            }
            if (conditional(i.op) || i.op == Op::Blr || i.op == Op::Br)
                error(pc, "dynamic installer control flow");
            if (i.op == Op::Bl || i.op == Op::B) {
                const u64 target = pc + i.imm;
                if (!text(target)) error(pc, "invalid installer call");
                const auto site = r.x[0], callback = r.x[1], option = r.x[2];
                const auto kind = installer(target);
                Value result;
                if (kind) {
                    if (site.kind != Value::Loaded || callback.kind != Value::Constant || !text(callback.value - m.base) ||
                        option.kind != Value::Constant || option.value > 1 || site.value % 4 || site.value >= game.find("main")->text_size())
                        error(pc, "unresolved hook arguments");
                    if (main_field && site.slot != main_field) error(pc, "multiple target modules");
                    main_field = site.slot;
                    auto type = *kind;
                    if (type == HookKind::Trampoline && !option.value) type = HookKind::Replace;
                    if (type == HookKind::Trampoline) result = {Value::Original, site.value};
                    plan.hooks.push_back({type, site.value, callback.value - m.base, type == HookKind::Inline && option.value != 0});
                } else if (!initializes_pools(target)) {
                    result = registration(target, r, depth + 1);
                }
                if (i.op == Op::B) return result;
                r.call(result);
                continue;
            }
            const auto stored = r.get(i.rt), second = r.get(i.rt2);
            const auto address = step(r, pc, i).address;
            if (mod_store(i.op) && !i.rn.is_sp()) {
                if ((i.op != Op::Str && i.op != Op::Stp) || stored.kind != Value::Original || address.kind != Value::Constant || i.access != 8)
                    error(pc, "unresolved installer write");
                write(address.value - m.base, (game.find("main")->base + stored.value) | kOriginalAlias);
                if (i.op == Op::Stp) {
                    if (second.kind != Value::Original) error(pc, "unresolved paired installer write");
                    write(address.value - m.base + 8, (game.find("main")->base + second.value) | kOriginalAlias);
                }
            }
            if (!i.valid() || i.unpredictable || i.op == Op::Udf || i.op == Op::Svc || i.op == Op::Brk)
                error(pc, "unsupported installer operation");
        }
    }

    // exl_module_init points newlib at an array in the module's .bss before it calls the framework. The bounds are two
    // constant stores there, or in a small routine of its own.
    void start_up() {
        std::map<u64, u64> found;
        const auto run = [&](auto&& self, u64 pc, bool leaf) -> bool {
            Registers r;
            for (const u64 end = pc + 512; pc < end && text(pc); pc += 4) {
                const auto i = instruction(pc);
                if (i.op == Op::Ret) return true;
                if (!i.valid() || i.op == Op::Udf || i.op == Op::B || i.op == Op::Br || i.op == Op::Blr || conditional(i.op)) return false;
                if (i.op == Op::Bl) {
                    const u64 to = pc + static_cast<u64>(i.imm);
                    const auto before = found;
                    if (leaf || !text(to)) return false;
                    if (!self(self, to, true)) { found = before; return false; }
                    r.call();
                    continue;
                }
                const std::array values{r.get(i.rt), r.get(i.rt2)};
                const Access access = step(r, pc, i);
                if ((i.op != Op::Str && i.op != Op::Stp) || i.access != 8 || access.address.kind != Value::Constant) continue;
                for (u64 k = 0; k < (i.op == Op::Stp ? 2u : 1u); ++k) {
                    const u64 at = access.address.value - m.base + 8 * k, value = values[k].value - m.base;
                    if (values[k].kind == Value::Constant && data(at) && (data(value) || value == m.memory_size())) found[at] = values[k].value;
                }
            }
            return false;
        };
        run(run, tag("DT_INIT"), false);
        if (found.size() >= 2) heap = found;
        else if (!newlib) std::println(stderr, "exlaunch: the module's start-up code sets up no C heap that can be followed");
    }

    // Every address the module calls, exports or relocates a pointer to.
    void find_starts() {
        for (const auto& [off, name] : symbols) if (text(off)) starts.insert(off);
        for (const auto& [at, value] : plan.writes) if (text(value - m.base)) starts.insert(value - m.base);
        for (u64 pc = 0; text(pc); pc += 4)
            if (const auto i = decode(load<u32>(m.nso.image, pc)); i.op == Op::Bl && text(pc + static_cast<u64>(i.imm))) starts.insert(pc + static_cast<u64>(i.imm));
    }

    u64 root() {
        for (const auto& [off, name] : symbols) if (name == "exl_main") return off;
        // The standard crt calls the framework, walks the init array and transfers
        // control to the user entry point. The last transfer can be a tail call.
        const auto init = tag("DT_INIT");
        if (!init) fail("exlaunch: missing DT_INIT and exl_main");
        u64 last = 0;
        for (u64 pc = init; text(pc) && pc < init + 4096; pc += 4) {
            auto i = instruction(pc);
            if (i.op == Op::B) return pc + i.imm;
            if (i.op == Op::Bl) last = pc + i.imm;
            if (i.op == Op::Ret && last) return last;
            if (i.op == Op::Ret || !i.valid() || i.op == Op::Udf) break;
        }
        error(init, "cannot locate exl_main");
    }

    // Ordinary leaf routines are translated like any other callee. For stripped
    // devkitA64 builds, recognize the runtime boundaries that require a host heap,
    // exception stop, or a variadic SDK call. All matching is relative to a call target.
    // With newlib's own heap, its allocator is ordinary code too.
    std::string library(u64 at) {
        if (const auto it = libraries.find(at); it != libraries.end()) return it->second;
        auto& result = libraries[at];
        const auto& name = symbols[at];
        if (!newlib && (name == "_Znwm" || name == "_Znam" || name == "malloc")) return result = "exl_new";
        if (!newlib && (name == "_ZdlPv" || name == "_ZdaPv" || name == "free")) return result = "exl_delete";
        if (name == "snprintf") return result = name;
        if (name == "abort" || name.starts_with("_ZSt20__throw_")) return result = "exl_abort";
        if (at + 64 > m.text_size()) return {};
        auto op = [&](u64 n) { return instruction(at + n * 4); };
        if (op(0).op != Op::Stp && op(0).op != Op::Sub) return {};
        if (op(0).op == Op::Sub && op(0).rn.is_sp()) {
            // exlaunch's fatal handler reports the abort through its logger.
            Registers regs;
            for (u64 pc = at; pc < at + 64; pc += 4) {
                auto i = instruction(pc);
                if (i.op == Op::Bl || i.op == Op::Ret) break;
                step(regs, pc, i);
                const auto arg = regs.x[2];
                if (arg.kind == Value::Constant && arg.value - m.base < m.image_size() &&
                    c_string(std::span(m.nso.image).subspan(arg.value - m.base, std::min<u64>(16, m.image_size() - (arg.value - m.base)))).starts_with("Abort Called"))
                    return result = "exl_abort";
            }
        }
        // operator new: promote zero to one, call malloc, retry via the new-handler on failure.
        // GCC puts the comparison first or second, depending on the CPU it tunes for.
        const auto compares_zero = [&](u64 n) { return op(n).op == Op::Sub && op(n).setflags && op(n).form == Form::Imm && op(n).rn.num == 0 && op(n).imm == 0; };
        if ((compares_zero(1) || compares_zero(2)) && op(4).op == Op::Csinc &&
            op(6).op == Op::Bl && op(7).op == Op::Cbz && op(10).op == Op::Ret && op(11).op == Op::Bl &&
            op(13).op == Op::Blr && op(14).op == Op::B && op(14).imm == -36) {
            if (!newlib) return result = "exl_new";
            // A failed allocation throws. Stop at __cxa_allocate_exception, as for the other throws.
            if (at + 68 <= m.text_size() && op(15).op == Op::Movz && op(16).op == Op::Bl) libraries[at + 64 + static_cast<u64>(op(16).imm)] = "exl_abort";
            return {};
        }
        // newlib free(p): preserve p across __getreent(), then tail-call _free_r(reent, p).
        if (!newlib && op(0).op == Op::Stp && op(3).op == Op::Orr && op(3).rm.num == 0 && op(4).op == Op::Bl &&
            op(5).op == Op::Orr && op(5).rd.num == 1 && op(5).rm == op(3).rd &&
            op(6).op == Op::Ldr && op(7).op == Op::Ldp && op(8).op == Op::B) {
            const auto release = at + 32 + op(8).imm;
            if (text(release) && text(release + 32)) {
                const auto check = instruction(release), header = instruction(release + 28);
                if (check.op == Op::Cbz && check.rt.num == 1 && header.op == Op::Ldr && header.imm == -8)
                    return result = "exl_delete";
            }
        }
        // std::__throw_* allocates an exception, constructs it, then calls __cxa_throw.
        if (op(4).op == Op::Movz && op(4).imm == 16 && op(5).op == Op::Bl && op(8).op == Op::Bl &&
            op(9).op == Op::Adrp && op(9).rd.num == 2 && op(10).op == Op::Ldr &&
            op(12).op == Op::Adrp && op(12).rd.num == 1 && op(13).op == Op::Ldr && op(14).op == Op::Bl)
            return result = "exl_abort";
        // newlib snprintf: save varargs beginning at x3, check length against INT_MAX,
        // then open a bounded string stream (__SWR | __SSTR).
        if (at + 88 <= m.text_size() && op(8).op == Op::Stp && op(11).op == Op::Stp &&
            op(11).rt.num == 3 && op(12).rt.num == 5 && op(13).rt.num == 7 && op(14).op == Op::Bl &&
            op(15).bits == 0x7fffffff && op(19).op == Op::Movz && op(19).imm == 520 && op(21).access == 2)
            return result = "snprintf";
        return {};
    }

    // A code address a callback can hold may be called through a pointer: a comparator, a thread entry, a virtual function.
    // Queue the routine it names, or those the relocated slots at a data address name, through other tables if need be.
    void pointer(u64 value, Addresses& pending) {
        const u64 off = value - m.base;
        if (text(off)) {
            // The module's first words are its header. Zero and undecodable words are data kept in .text (the hook pools).
            if (off >= 8 && instruction(off).valid() && instruction(off).op != Op::Udf) pending.insert(off);
            return;
        }
        for (u64 at = off; at != tag("DT_INIT_ARRAY") && plan.writes.contains(at) && followed.insert(at).second; at += 8) pointer(plan.writes.at(at), pending);
    }

    // The jump table behind a BR of the routine at `start`, from the recognizers main and sdk go through (branch.cpp). They
    // work on an analyzed module and rely on unwind records for a routine's extent. Mods are built without those, so give it one.
    const JumpTable& jump_table(u64 start, u64 pc) {
        if (analyzed_for != start) {
            analyzed_for = start;
            relocated = {};
            auto& copy = relocated.modules.emplace_back(m);
            auto& image = copy.nso.image;
            const auto stored = [&](u64 at) { return at < image.size() && image.size() - at >= 8; };
            for (const auto& [at, value] : plan.writes) if (stored(at)) std::memcpy(image.data() + at, &value, 8);
            std::erase_if(copy.info.relocation_table, [&](const Relocation& r) { return !stored(r.offset); });
            u64 end = m.text_size() & ~u64{3};
            for (const auto* known : {&starts, &entry_points})
                if (const auto it = known->upper_bound(pc); it != known->end()) end = std::min(end, *it);
            if (copy.info.unwind.fdes.empty()) copy.info.unwind.fdes.push_back({start, end - start, 0});
            Hints hints;
            auto& hint = hints.rows.emplace_back();
            hint.kind = "function";
            hint.module = m.nso.name;
            hint.address = start;
            hint.has_address = true;
            analyzed = analyze_program(relocated, hints);
        }
        const auto& result = analyzed.modules[0];
        const auto site = std::ranges::find(result.sites, pc, &IndirectSite::address);
        if (site == result.sites.end() || site->table < 0) error(pc, std::format("unresolved jump table ({})", site == result.sites.end() ? "not reached" : site->detail));
        const auto& table = result.jump_tables[static_cast<size_t>(site->table)];
        if (table.inferred_extent) error(pc, "unresolved jump table (no bounds check on its index)");
        return table;
    }

    // Where a BR in a callback leads inside it. A BR through a loaded or passed pointer is a tail call, dispatched at run time.
    std::vector<u64> jump(u64 start, u64 pc, const Insn& br, const std::map<u64, u64>& indexed, const std::set<std::pair<u64, u64>>& pointers, Addresses& labels) {
        unsigned reg = br.rn.num;
        u64 at = pc;
        Insn i;
        for (;;) {  // the instruction that made the target, looking back over moves
            if (at == start || pc - at > 256) return {};
            i = instruction(at -= 4);
            if (i.op == Op::B || i.op == Op::Br || i.op == Op::Ret) return {};
            if (!((analysis::gpr_writes(i) >> reg) & 1)) continue;
            if (i.op != Op::Orr || i.form != Form::Shifted || !i.rn.is_zero() || i.shift_amount || i.rm.is_zero() || !i.rm.wide()) break;
            reg = i.rm.num;
        }
        switch (i.op) {
            case Op::Ldr:
                // Entries of a constant table could be labels of this routine as well as other routines.
                if (const auto it = indexed.find(at); it != indexed.end() && plan.writes.contains(it->second)) error(pc, "indexed jump through a table of code addresses");
                return {};
            case Op::Ldp: case Op::Ldar: case Op::Csel: case Op::Bl: case Op::Blr: case Op::Adr: return {};
            case Op::Add:
                if (const auto it = pointers.lower_bound({at, 0}); it != pointers.end() && it->first == at) return {};
                break;
            default: break;
        }
        const JumpTable& table = jump_table(start, pc);
        labels.insert(table.base);
        plan.jump_tables.emplace(pc, table);
        // A hole points at the end of the routine (see table_target in branch.cpp).
        const Function* f = analyzed.modules[0].function_at(pc);
        std::vector<u64> targets;
        for (u64 to : table.targets)
            if (!f || !f->has_fde || to != f->fde_end) targets.push_back(to);
        return targets;
    }

    // Traverse just the reachable instructions, with one block per instruction so
    // internal branch targets and shared epilogues need no guessed function lengths.
    void translate(u64 root) {
        Addresses pending{root};
        while (!pending.empty()) {
            const u64 start = *pending.begin();
            pending.erase(start);
            if (!entry_points.insert(start).second) continue;
            if (!text(start)) fail("exlaunch: invalid function 0x{:x}", start);
            auto& f = plan.functions.emplace_back();
            f.start = start;
            Addresses terminal, labels;
            std::map<u64, u64> indexed;                 // loads indexed from a known address -> that address
            std::set<std::pair<u64, u64>> pointers;     // instruction, address it makes or loads
            const auto visited = walk(start, {}, [&](u64 pc, const Insn& i, const Registers& before, const Registers& after, const Access& access) -> std::vector<u64> {
                if (!i.valid() || i.unpredictable || i.op == Op::Udf) error(pc, "unresolved instruction");
                if (i.op == Op::Svc && i.imm != 0x27) error(pc, "unsupported supervisor call");
                note(globals, i, after, access, false);
                if (i.op != Op::Adrp)
                    for (u32 written = analysis::gpr_writes(i); written; written &= written - 1)
                        if (const Value& v = after.x[static_cast<size_t>(std::countr_zero(written))]; v.kind == Value::Constant) pointers.emplace(pc, v.value);
                if (access.address.kind == Value::Constant && !mod_store(i.op))  // several pointers at once, as in a vector load
                    for (u64 at = access.address.value - m.base, end = at + access.size; at < end; at += 8)
                        if (const auto it = plan.writes.find(at); it != plan.writes.end()) pointers.emplace(pc, it->second);
                if (i.op == Op::Ldr && i.addr == AddrMode::RegOffset && before.get(i.rn).kind == Value::Constant) indexed[pc] = before.get(i.rn).value - m.base;
                std::vector<u64> next;
                if (i.op == Op::Bl || i.op == Op::B || conditional(i.op)) {
                    const u64 to = pc + static_cast<u64>(i.imm);
                    if (!text(to)) error(pc, "invalid direct branch target");
                    if (i.op == Op::Bl || (i.op == Op::B && (to < start || pending.contains(to) || entry_points.contains(to) || !library(to).empty()))) {
                        if (auto service = library(to); !service.empty()) {
                            plan.bindings.emplace(to, service);
                            if (service == "exl_abort") { terminal.insert(pc); return {}; }
                        } else {
                            pending.insert(to);
                            pass(globals, to, before, 0);
                        }
                    } else next.push_back(to);
                }
                if (i.op == Op::Br) return jump(start, pc, i, indexed, pointers, labels);
                if (i.op != Op::B && i.op != Op::Ret && i.op != Op::Brk) next.push_back(pc + 4);
                return next;
            });
            if (visited.begin()->first != start) error(start, "branch before the function entry");
            for (const auto& [at, values] : visited) f.blocks.push_back({at, at + 4, terminal.contains(at) ? Term::NoReturnCall : Term::Fall});
            f.end = visited.rbegin()->first + 4;
            for (const auto& [at, value] : pointers) {
                if (labels.contains(value - m.base)) continue;  // the base of a jump table
                Addresses named;
                pointer(value, named);
                for (u64 to : named) {
                    if (auto service = library(to); !service.empty()) plan.bindings.emplace(to, service);
                    else pending.insert(to);
                }
            }
        }
    }

    void constructors() {
        const u64 table = tag("DT_INIT_ARRAY"), size = tag("DT_INIT_ARRAYSZ");
        if (size == 0) return;
        if (size % 8 || size > 65536) fail("exlaunch: invalid initializer table");
        slice(m.nso.image, table, size);
        std::vector<std::pair<u64, Reach>> candidates;
        for (u64 off = table; off < table + size; off += 8) {
            const auto it = plan.writes.find(off);
            const u64 start = it == plan.writes.end() ? load<u64>(m.nso.image, off) : it->second - m.base;
            if (!start) continue;
            if (!text(start)) fail("exlaunch: invalid initializer 0x{:x}", start);
            touch(candidates.emplace_back(start, Reach{}).second, start, {});
        }
        // Only run constructors for data used by the callbacks, in original init-array
        // order. Do not initialize the Switch hook pools, process loader or unused C++ runtime.
        Addresses selected;
        size_t old;
        do {
            old = selected.size();
            for (const auto& [entry, reach] : candidates) {
                if (selected.contains(entry) || !std::ranges::any_of(reach.bytes, [&](u64 at) { return globals.bytes.contains(at); })) continue;
                selected.insert(entry);
                translate(entry);
            }
        } while (selected.size() != old);
        for (const auto& candidate : candidates) {
            if (selected.contains(candidate.first)) plan.constructors.push_back(candidate.first);
            else std::println(stderr, "exlaunch: skipped the initializer at module+0x{:x}: no callback uses the data it sets up", candidate.first);
        }
    }

    ExlaunchPlan run() {
        link();
        start_up();
        if (newlib) for (const auto& [at, value] : heap) write(at, value);
        find_starts();
        const auto entry = root();
        if (!text(entry)) fail("exlaunch: invalid entry point");
        registration(entry, {});
        if (plan.hooks.empty()) error(entry, "no static exlaunch registrations");
        if (module_flag) write(module_flag, 2);
        write(main_field, game.find("main")->base);
        for (const auto& h : plan.hooks) translate(h.callback);
        constructors();
        for (const auto& [slot, name] : unresolved)
            if (globals.bytes.contains(slot)) fail("exlaunch: unresolved import {} at 0x{:x}", name, slot);
        std::ranges::sort(plan.functions, {}, &Function::start);
        return std::move(plan);
    }

    // Only newlib's _sbrk_r reads its heap bounds.
    bool allocates() const {
        return std::ranges::any_of(heap, [&](const auto& bound) { return globals.bytes.contains(bound.first); });
    }
};

ExlaunchPlan discover(const LinkedModule& module, const LinkedProgram& game) {
    Discovery discovery(module, game, false);
    auto plan = discovery.run();
    if (!discovery.allocates()) return plan;
    // new and delete alone run on a native heap. A callback that gets to newlib's allocator another way (calloc, realloc)
    // needs all of it, or one heap would free the other's blocks: translate it, over the array the module sets aside.
    std::println(stderr, "exlaunch: the callbacks use the C allocator, so memory comes from the module's own heap");
    return Discovery(module, game, true).run();
}

}  // namespace

ExlaunchPlan discover_exlaunch(LinkedModule& module, const LinkedProgram& game) {
    module.info = analyze_module(module.nso);
    return discover(module, game);
}

void exlaunch_selftest(const std::function<void(std::string_view, bool)>& check) {
    // Hand-assembled routines. Text is at 0, a jump table at 0x1000, the init array at 0x2000 and .bss at 0x2100.
    struct Routine { u32 at; std::initializer_list<u32> words; };
    static constexpr Routine routines[] = {
        {0x10, {0xd65f03c0}},                                                             // Hook(site, callback, trampoline)
        {0x20, {0x10010708, 0xf9400100, 0x91010000, 0, 0x2a1f03e2, 0x17fffff7}},          // exl_main: Hook([0x2100] + 0x40, <callback>, false)
        {0x40, {0x10010688, 0x52800029, 0x089ffd09, 0x17fffff5}},                         // stlrb 1, [0x2110]; b exl_main
        {0x60, {0x10010600, 0x100106e1, 0xf9000001, 0x91010021, 0xf9000401, 0xd65f03c0}}, // DT_INIT: [0x2120] = 0x2140; [0x2128] = 0x2180
        {0x80, {0x10010580, 0x14000007}},                                                 // initializer: x0 = 0x2130; b 0xa0
        {0xa0, {0x528000e1, 0xb9000401, 0xd65f03c0}},                                     // constructor: str 7, [x0, #4]
        {0xc0, {0xb9400000, 0xd65f03c0}},                                                 // a routine only its address leads to
        {0x100, {0x71000c1f, 0x54000128, 0x100077c1, 0x38604821, 0x10000062, 0x8b218841, 0xd61f0020,  // switch (w0) over 4 cases
                 0x52800140, 0xd65f03c0, 0x52800280, 0xd65f03c0}},
        {0x140, {0x10fffc00, 0xd65f03c0}},                                                // x0 = 0xc0; ret
        {0x150, {0x1000ff28, 0xb9400100, 0xd65f03c0}},                                    // ldr w0, [0x2134]
        {0x160, {0x1000fe08, 0xf9400100, 0xd65f03c0}},                                    // ldr x0, [0x2120]
    };
    LinkedProgram game;
    game.modules.emplace_back().nso.name = "main";
    game.modules[0].base = layout::kArenaBase;
    game.modules[0].nso.text.size = 0x1000;
    LinkedModule module;
    module.base = layout::kArenaBase + layout::kModuleAlignment;
    module.nso.name = "exlaunch";
    module.nso.text.size = 0x200;
    module.nso.rodata.memory_offset = 0x1000;
    module.nso.rodata.size = 4;
    module.nso.data.memory_offset = 0x2000;
    module.nso.data.size = 0x100;
    module.nso.bss_size = 0x100;
    module.nso.image.resize(0x2100);
    for (const auto& [at, words] : routines) std::memcpy(module.nso.image.data() + at, std::data(words), words.size() * 4);
    module.nso.image[0x1001] = module.nso.image[0x1003] = 2;
    module.nso.image[0x2000] = 0x80;
    module.info.dynamic_tags = {{"DT_INIT", 0x60}, {"DT_INIT_ARRAY", 0x2000}, {"DT_INIT_ARRAYSZ", 8}};
    const auto symbol = [&](const char* name, u64 value) {
        auto& s = module.info.symbols.emplace_back();
        s.name = name;
        s.value = value;
        s.section = s.bind = 1;
        s.type = 2;
    };
    symbol("_ZN3exl4hook4nx644HookEmmb", 0x10);
    const auto plan = [&](u32 callback, u32 entry = 0x20) -> std::optional<ExlaunchPlan> {
        const u32 adr = 0x10000001 | (((callback - 0x2c) >> 2) << 5);
        std::memcpy(module.nso.image.data() + 0x2c, &adr, 4);
        symbol("exl_main", entry);
        std::optional<ExlaunchPlan> out;
        try { out = discover(module, game); } catch (const Failure&) {}
        module.info.symbols.pop_back();
        return out;
    };
    const auto translates = [](const std::optional<ExlaunchPlan>& p, u64 at) {
        return p && std::ranges::any_of(p->functions, [&](const Function& f) { return std::ranges::any_of(f.blocks, [&](const Block& b) { return b.start == at; }); });
    };
    const auto table = plan(0x100), pointer = plan(0x140), field = plan(0x150), heap = plan(0x160);
    check("exlaunch: the cases of a callback's switch are translated", translates(table, 0x124) && table->jump_tables.contains(0x118) && table->jump_tables.at(0x118).count == 4);
    check("exlaunch: a routine whose address a callback takes is translated", translates(pointer, 0xc0));
    check("exlaunch: an initializer runs when a callback reads a field its constructor sets", field && field->constructors == std::vector<u64>{0x80});
    check("exlaunch: an initializer of data no callback uses is skipped", pointer && pointer->constructors.empty());
    check("exlaunch: newlib gets the heap the module's start-up sets", heap && heap->writes.contains(0x2120) && heap->writes.at(0x2120) == module.base + 0x2140 && pointer && !pointer->writes.contains(0x2120));
    check("exlaunch: a store in exl_main that cannot be followed is rejected", !plan(0x140, 0x40));
}
}  // namespace ttyd
