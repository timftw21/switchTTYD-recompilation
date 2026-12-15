#include "recompiler/exlaunch.h"

#include <algorithm>
#include <array>
#include <optional>
#include <set>

#include "system/bindings.h"

namespace ttyd {
namespace {
using namespace a64;
using Addresses = std::set<u64>;

bool conditional(Op op) {
    return op == Op::BCond || op == Op::Cbz || op == Op::Cbnz || op == Op::Tbz || op == Op::Tbnz;
}

// Preserve the origin of a value loaded through the module list. For example, after
// ldr x0,[list,#field]; add x0,x0,#delta, the installer receives {field, delta}.
struct Value {
    enum Kind { Unknown, Constant, Loaded, Original } kind = Unknown;
    u64 value = 0, slot = 0;
    static Value constant(u64 n) { return {Constant, n}; }
    Value plus(u64 n) const { return kind == Constant || kind == Loaded ? Value{kind, value + n, slot} : Value{}; }
};
struct Registers {
    std::array<Value, 32> x{};
    Value get(Reg r) const { return r.is_zero() ? Value::constant(0) : x[r.num]; }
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
};

struct Discovery {
    const LinkedModule& m;
    const LinkedProgram& game;
    ExlaunchPlan plan;
    std::map<u64, std::string> symbols;
    std::map<u64, std::string> unresolved;
    Addresses inline_entries, globals, entry_points;
    std::map<u64, HookKind> installers;
    std::map<u64, std::string> libraries;
    u64 main_field = 0;
    size_t work = 0;

    Discovery(const LinkedModule& mod, const LinkedProgram& linked) : m(mod), game(linked) {}
    bool text(u64 off) const { return off < m.text_size() && off % 4 == 0; }
    bool data(u64 off) const { return off >= m.nso.data.memory_offset && off < m.memory_size(); }
    Insn instruction(u64 pc) {
        if (!text(pc)) fail("exlaunch: invalid code target 0x{:x}", pc);
        if (++work > 2000000) fail("exlaunch: static analysis budget exceeded");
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

    // Fold only address materialization and literal arithmetic. Unknown values stay
    // unknown, including mutable memory, spilled arguments and call-clobbered registers.
    Value step(Registers& regs, u64 pc, const Insn& i, Addresses* refs = nullptr) const {
        const Value n = regs.get(i.rn), b = regs.get(i.rm);
        Value v, address;
        const auto imm = static_cast<u64>(i.imm);
        if (i.addr == AddrMode::Literal) address = Value::constant(m.base + pc + imm);
        else if (i.addr == AddrMode::Offset || i.addr == AddrMode::Unscaled) address = n.plus(imm);
        auto note = [&](Value p) {
            if (refs && p.kind == Value::Constant && data(p.value - m.base) && !plan.writes.contains(p.value - m.base))
                refs->insert(p.value - m.base);
        };
        note(address);
        switch (i.op) {
            case Op::Adr: v = Value::constant(m.base + pc + imm); break;
            case Op::Adrp: v = Value::constant(((m.base + pc) & ~u64{4095}) + imm); break;
            case Op::Movz: v = Value::constant(imm << i.shift_amount); break;
            case Op::Movn: v = Value::constant(~(imm << i.shift_amount)); break;
            case Op::Movk:
                if (auto old = regs.get(i.rd); old.kind == Value::Constant)
                    v = Value::constant((old.value & ~(u64{0xffff} << i.shift_amount)) | (imm << i.shift_amount));
                break;
            case Op::Orr:
                if (i.form == Form::Imm && n.kind == Value::Constant) v = Value::constant(n.value | i.bits);
                else if (i.rn.is_zero() && !i.shift_amount) v = b;
                break;
            case Op::Add: case Op::Sub:
                if (i.form == Form::Imm) v = n.plus(i.op == Op::Add ? imm : -imm);
                else if (i.form == Form::Shifted && i.shift == Shift::Lsl && b.kind == Value::Constant)
                    v = n.plus((i.op == Op::Add ? b.value : -b.value) << i.shift_amount);
                else if (i.op == Op::Add && !i.shift_amount && n.kind == Value::Constant) v = b.plus(n.value);
                break;
            case Op::Ldr:
                if (address.kind == Value::Constant) {
                    const u64 off = address.value - m.base;
                    auto it = plan.writes.find(off);
                    if (it != plan.writes.end() && i.access == 8) v = Value::constant(it->second);
                    else if (data(off)) v = {Value::Loaded, 0, off};
                    else if (off < m.image_size() && i.access == 8 && m.image_size() - off >= 8)
                        v = Value::constant(load<u64>(m.nso.image, off));
                }
                regs.set(i.rt, v);
                break;
            case Op::Ldp: regs.set(i.rt, {}); regs.set(i.rt2, {}); break;
            case Op::Bl: case Op::Blr: regs.call(); break;
            default: break;
        }
        if (i.addr == AddrMode::PostIndex || i.addr == AddrMode::PreIndex) regs.set(i.rn, {});
        regs.set(i.rd, v);
        if (i.op != Op::Adrp) note(v);
        return address;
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
            const auto address = step(r, pc, i);
            if ((i.op == Op::Str || i.op == Op::Stp) && !i.rn.is_sp()) {
                if (stored.kind != Value::Original || address.kind != Value::Constant || i.access != 8)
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
    std::string library(u64 at) {
        if (const auto it = libraries.find(at); it != libraries.end()) return it->second;
        auto& result = libraries[at];
        const auto& name = symbols[at];
        if (name == "_Znwm" || name == "_Znam" || name == "malloc") return result = "exl_new";
        if (name == "_ZdlPv" || name == "_ZdaPv" || name == "free") return result = "exl_delete";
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
        if (op(1).op == Op::Sub && op(1).rn.num == 0 && op(1).imm == 0 && op(4).op == Op::Csinc &&
            op(6).op == Op::Bl && op(7).op == Op::Cbz && op(10).op == Op::Ret && op(11).op == Op::Bl &&
            op(13).op == Op::Blr && op(14).op == Op::B && op(14).imm == -36)
            return result = "exl_new";
        // newlib free(p): preserve p across __getreent(), then tail-call _free_r(reent, p).
        if (op(0).op == Op::Stp && op(3).op == Op::Orr && op(3).rm.num == 0 && op(4).op == Op::Bl &&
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
            Addresses remaining{start}, visited, terminal;
            while (!remaining.empty()) {
                const u64 pc = *remaining.begin();
                remaining.erase(remaining.begin());
                if (!visited.insert(pc).second) continue;
                const auto i = instruction(pc);
                if (!i.valid() || i.unpredictable || i.op == Op::Udf) error(pc, "unresolved instruction");
                if (i.op == Op::Svc && i.imm != 0x27) error(pc, "unsupported supervisor call");
                if (i.op == Op::Bl || i.op == Op::B || conditional(i.op)) {
                    const u64 to = pc + i.imm;
                    if (!text(to)) error(pc, "invalid direct branch target");
                    if (i.op == Op::Bl || (i.op == Op::B && (to < start || pending.contains(to) || entry_points.contains(to) || !library(to).empty()))) {
                        if (auto service = library(to); !service.empty()) {
                            plan.bindings.emplace(to, service);
                            if (service == "exl_abort") { terminal.insert(pc); continue; }
                        } else pending.insert(to);
                    } else remaining.insert(to);
                }
                if (i.op != Op::B && i.op != Op::Ret && i.op != Op::Br && i.op != Op::Brk) remaining.insert(pc + 4);
            }
            Registers r;
            if (*visited.begin() != start) error(start, "branch before the function entry");
            for (u64 at : visited) {
                const auto i = instruction(at);
                step(r, at, i, &globals);
                f.blocks.push_back({at, at + 4, terminal.contains(at) ? Term::NoReturnCall : Term::Fall});
            }
            f.end = *visited.rbegin() + 4;
        }
    }

    void constructors() {
        const u64 table = tag("DT_INIT_ARRAY"), size = tag("DT_INIT_ARRAYSZ");
        if (size == 0) return;
        if (size % 8 || size > 65536) fail("exlaunch: invalid initializer table");
        slice(m.nso.image, table, size);
        std::vector<std::pair<u64, Addresses>> candidates;
        for (u64 off = table; off < table + size; off += 8) {
            const auto it = plan.writes.find(off);
            const u64 start = it == plan.writes.end() ? load<u64>(m.nso.image, off) : it->second - m.base;
            if (!start) continue;
            if (!text(start)) fail("exlaunch: invalid initializer 0x{:x}", start);
            auto& refs = candidates.emplace_back(start, Addresses{}).second;
            Registers r;
            for (u64 pc = start; text(pc) && pc < start + 4096; pc += 4) {
                auto i = instruction(pc);
                step(r, pc, i, &refs);
                if (i.op == Op::Ret || i.op == Op::B || i.op == Op::Br || i.op == Op::Udf) break;
            }
        }
        // Only run constructors for data used by the callbacks, in original init-array
        // order. Do not initialize the Switch hook pools, process loader or unused C++ runtime.
        Addresses selected;
        size_t old;
        do {
            old = selected.size();
            for (const auto& [entry, refs] : candidates) {
                if (selected.contains(entry) || !std::ranges::any_of(refs, [&](u64 at) { return globals.contains(at); })) continue;
                selected.insert(entry);
                translate(entry);
            }
        } while (selected.size() != old);
        for (const auto& candidate : candidates)
            if (selected.contains(candidate.first)) plan.constructors.push_back(candidate.first);
    }

    ExlaunchPlan run() {
        link();
        const auto entry = root();
        if (!text(entry)) fail("exlaunch: invalid entry point");
        registration(entry, {});
        if (plan.hooks.empty()) error(entry, "no static exlaunch registrations");
        if (module_flag) write(module_flag, 2);
        write(main_field, game.find("main")->base);
        for (const auto& h : plan.hooks) translate(h.callback);
        constructors();
        for (const auto& [slot, name] : unresolved)
            if (globals.contains(slot)) fail("exlaunch: unresolved import {} at 0x{:x}", name, slot);
        std::ranges::sort(plan.functions, {}, &Function::start);
        return std::move(plan);
    }
};

}  // namespace

ExlaunchPlan discover_exlaunch(LinkedModule& module, const LinkedProgram& game) {
    module.info = analyze_module(module.nso);
    return Discovery(module, game).run();
}
}  // namespace ttyd
