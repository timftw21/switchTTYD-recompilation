// Indirect branches and calls: a backward walk over the straight-line path into the instruction,
// a small symbolic evaluation of the target register, and the recognisers for Clang's AArch64 jump
// tables, PLT/GOT loads and vtable calls.

#include <algorithm>
#include <array>

#include "recompiler/analysis_internal.h"
#include "recompiler/eval.h"

namespace ttyd::analysis {

namespace {

// No switch in the game has more cases than this; anything larger is a misread bound, not a table.
constexpr u64 kMaxTableEntries = 65536;

// Whether the condition of a guard whose operands are both constants agrees with the edge the path takes. A path
// that disagrees (a constant index that the bounds check would have rejected) can never run.
bool guard_infeasible(const std::vector<Node>& pool, const Guard& g) {
    if (!g.valid || g.lhs < 0 || g.rhs < 0) return false;
    const Node &l = pool[static_cast<size_t>(g.lhs)], &r = pool[static_cast<size_t>(g.rhs)];
    if (l.kind != Node::Const || r.kind != Node::Const) return false;
    bool holds = false;
    switch (g.cond) {
        case a64::Cond::Eq: holds = l.c == r.c; break;
        case a64::Cond::Ne: holds = l.c != r.c; break;
        case a64::Cond::Hs: holds = l.c >= r.c; break;
        case a64::Cond::Lo: holds = l.c < r.c; break;
        case a64::Cond::Hi: holds = l.c > r.c; break;
        case a64::Cond::Ls: holds = l.c <= r.c; break;
        default: return false;  // signed conditions need the operand width; leave those paths in
    }
    return holds != g.taken;
}

std::string guard_text(const Guard& g) {
    return std::format("{}; b.{} 0x{:x}", g.text, a64::cond_name(g.cond), g.branch);
}


// What the path-and-evaluate step learned about one path into an indirect branch or call.
struct PathClass {
    enum Kind : u8 { Table, TableFailed, Const, Got, Memory, Argument, Unknown } kind = Unknown;
    TableShape shape;
    std::string why;      // TableFailed and Unknown: what was missing
    u64 constant = 0;     // Const: module offset; Got: GOT slot offset
    bool vtable = false;  // Memory: a load through a loaded pointer plus an offset
    bool global = false;  // Memory: a load from a constant address that is not a relocated slot
    bool epilogue = false;  // Memory: not followed to its source; the branch comes after the frame is torn down
};

// A table in the shape Clang emits: base + (entry << shift) with a table of 1, 2 or 4 byte entries, or a
// table of 8-byte pointers. The entry count comes from a mask on the index or the nearest bounds check.
bool table_shape(const TraceResult& t, TableShape& out, std::string& why) {
    const auto& pool = t.pool;
    auto node = [&](int n) -> const Node& { return pool[static_cast<size_t>(n)]; };
    const Node& top = node(t.value);
    int entry = -1;
    int base_node = -1;
    a64::Extend entry_ext = a64::Extend::Uxtx;
    unsigned entry_shift = 0;
    if (top.kind == Node::Load) {
        entry = t.value;
    } else if (top.kind == Node::Add) {
        base_node = top.a;
        entry = top.b;
        entry_ext = top.ext;
        entry_shift = top.shift;
        if (node(entry).kind != Node::Load && node(base_node).kind == Node::Load && top.ext == a64::Extend::Uxtx && top.shift == 0) std::swap(base_node, entry);
        if (node(entry).kind != Node::Load) {
            why = "target is a sum that contains no table load";
            return false;
        }
        if (node(base_node).kind != Node::Const) {
            why = "table base is not a constant address";
            return false;
        }
    } else {
        why = std::format("target is a {} with no table load", node_kind_name(top.kind));
        return false;
    }
    const Node& load = node(entry);
    if (load.size != 1 && load.size != 2 && load.size != 4 && load.size != 8) {
        why = "table entries are not 1, 2, 4 or 8 bytes";
        return false;
    }
    if (base_node < 0 && load.size != 8) {
        why = "absolute table entries are not 8 bytes";
        return false;
    }
    const Node& address = node(load.a);
    out = TableShape{};
    out.absolute = base_node < 0;
    out.entry_size = load.size;
    out.sign = load.sign;
    out.ext = entry_ext;
    out.shift = static_cast<u8>(entry_shift);
    out.base = base_node >= 0 ? node(base_node).c : 0;
    out.base_site = base_node >= 0 ? node(base_node).site : 0;
    if (address.kind == Node::Const) {
        // The index is a constant on this path: one entry, wherever the table starts.
        out.fixed = true;
        out.table = address.c;
        out.count = 1;
        out.base_kind = base_node < 0 ? "absolute" : "label";
        out.bound = "constant index";
        return true;
    }
    if (address.kind != Node::Add) {
        why = "table load has no index";
        return false;
    }
    const Node& table_node = node(address.a);
    if (table_node.kind != Node::Const) {
        why = "table address is not a constant";
        return false;
    }
    if ((u64{1} << address.shift) != load.size) {
        why = "table index scale does not match the entry size";
        return false;
    }
    const int index = address.b;
    const int effective = address.ext == a64::Extend::Uxtw ? core(pool, index) : index;
    out.table = table_node.c;
    out.base_kind = base_node < 0 ? "absolute" : out.base == out.table ? "table" : "label";

    // The nearest bounds check on the index wins over a mask on it.
    for (auto it = t.guards.rbegin(); it != t.guards.rend(); ++it) {
        const Guard& g = *it;
        if (!g.valid || g.rhs < 0 || node(g.rhs).kind != Node::Const) continue;
        const bool word_index = address.ext == a64::Extend::Uxtw || address.ext == a64::Extend::Sxtw;
        if (!same(pool, g.lhs, index) && !(word_index && same(pool, core(pool, g.lhs), core(pool, index)))) continue;
        const u64 limit = node(g.rhs).c;
        u64 count = 0;
        switch (g.cond) {
            case a64::Cond::Hi: if (!g.taken) count = limit + 1; break;
            case a64::Cond::Hs: if (!g.taken) count = limit; break;
            case a64::Cond::Ls: if (g.taken) count = limit + 1; break;
            case a64::Cond::Lo: if (g.taken) count = limit; break;
            default: break;
        }
        if (count) {
            out.count = count;
            out.guard = g.branch;
            out.bound = guard_text(g);
            if (count > kMaxTableEntries) {
                why = std::format("bound of {} entries is implausible", count);
                return false;
            }
            return true;
        }
    }
    if (node(core(pool, effective)).kind == Node::Mask && node(core(pool, effective)).c < kMaxTableEntries) {
        out.count = node(core(pool, effective)).c + 1;
        out.from_mask = true;
        out.bound = std::format("index masked to {} entries", out.count);
        return true;
    }
    if (node(core(pool, effective)).kind == Node::Const) {
        // The index is a constant that no bounds check on the path mentions: one entry of the table.
        out.fixed = true;
        out.table = out.table + (apply_extend(node(core(pool, effective)).c, address.ext) << address.shift);
        out.count = 1;
        out.bound = "constant index";
        return true;
    }
    out.unbounded = true;
    out.count = 0;
    out.bound = t.reached_merge ? "no bounds check on the path (path ends at a join)" : "no bounds check on the path";
    return true;
}

PathClass classify_path(const TraceResult& t) {
    PathClass pc;
    auto node = [&](int n) -> const Node& { return t.pool[static_cast<size_t>(n)]; };
    const Node& top = node(t.value);
    const bool table_like = top.kind == Node::Add || (top.kind == Node::Load && node(top.a).kind == Node::Add && node(node(top.a).a).kind == Node::Const);
    if (table_like) {
        std::string why;
        if (table_shape(t, pc.shape, why)) pc.kind = PathClass::Table;
        else {
            pc.kind = PathClass::TableFailed;
            pc.why = why;
        }
        return pc;
    }
    if (top.kind == Node::Const) {
        pc.kind = PathClass::Const;
        pc.constant = top.c;
    } else if (top.kind == Node::Load && node(top.a).kind == Node::Const && top.size == 8) {
        pc.kind = PathClass::Got;
        pc.constant = node(top.a).c;
    } else if (top.kind == Node::Load) {
        pc.kind = PathClass::Memory;
        pc.vtable = node(top.a).kind == Node::Add && node(node(top.a).a).kind == Node::Load;
        pc.global = node(top.a).kind == Node::Const;
    } else if (top.kind == Node::Arg && t.reached_entry) {
        pc.kind = PathClass::Argument;
    } else if (top.kind == Node::Arg) {
        pc.why = "target register was set before a join the path-trace cannot cross";
    } else {
        pc.why = std::format("target is a {} the evaluator cannot follow", node_kind_name(top.kind));
    }
    // After the epilogue the frame is gone: a BR there leaves the function, so it is a tail call through a register.
    if (t.after_epilogue && (pc.kind == PathClass::Unknown || pc.kind == PathClass::TableFailed)) {
        pc.kind = PathClass::Memory;
        pc.why.clear();
        pc.epilogue = true;
    }
    return pc;
}

}  // namespace

// ---------------------------------------------------------------------------------------
// The paths into an instruction
// ---------------------------------------------------------------------------------------

// Walks backwards from `site` one instruction at a time. Where several branches join, it follows each of them
// (up to `max_paths` paths in all) so that every way into the instruction is examined. A path ends at the
// function's entry, at an entry point reached from elsewhere, or when it grows too long.
std::vector<ModuleAnalyzer::Path> ModuleAnalyzer::paths_into(size_t fi, u64 site, size_t max_steps, size_t max_paths) {
    Work& w = work_[fi];
    const u32 me = static_cast<u32>(fi) + 1;
    std::unordered_multimap<u64, u64> incoming;
    bool incoming_built = false;
    std::vector<Path> open{Path{{site}, false, false}};
    std::vector<Path> done;
    while (!open.empty()) {
        Path p = std::move(open.back());
        open.pop_back();
        for (;;) {
            const u64 cursor = p.addrs.back();
            if (p.addrs.size() >= max_steps) {
                p.merge = true;
                break;
            }
            if (cursor == w.start) {
                p.entry = true;
                break;
            }
            if (w.external.contains(cursor) || cursor < 4) {
                p.merge = true;
                break;
            }
            std::vector<u64> preds;
            bool table_target = false;
            if (!w.leaders.contains(cursor)) {
                preds.push_back(cursor - 4);
            } else {
                if (!incoming_built) {
                    for (const auto& [from, f] : w.flows)
                        if (f.term == Term::Jump || f.term == Term::Branch) incoming.emplace(f.target, from);
                    incoming_built = true;
                }
                if (owner_[(cursor - 4) / 4] == me) {
                    const auto it = w.flows.find(cursor - 4);
                    if (it == w.flows.end() || it->second.term == Term::Branch || it->second.term == Term::CondTailCall) preds.push_back(cursor - 4);
                }
                const auto range = incoming.equal_range(cursor);
                for (auto it = range.first; it != range.second; ++it) preds.push_back(it->second);
                std::sort(preds.begin(), preds.end());
                preds.erase(std::unique(preds.begin(), preds.end()), preds.end());
                for (const s32 t : w.tables)
                    for (const u64 target : out_.jump_tables[static_cast<size_t>(t)].targets) table_target |= target == cursor;
            }
            // Predecessors already on this path are loop back edges: they carry nothing new into the loop head.
            std::erase_if(preds, [&](u64 q) { return owner_[q / 4] != me || std::find(p.addrs.begin(), p.addrs.end(), q) != p.addrs.end(); });
            if (preds.empty() || table_target) {
                p.merge = true;
                break;
            }
            if (preds.size() > 1) {
                if (done.size() + open.size() + preds.size() > max_paths) {
                    p.merge = true;
                    break;
                }
                for (size_t k = 1; k < preds.size(); ++k) {
                    Path q = p;
                    q.addrs.push_back(preds[k]);
                    open.push_back(std::move(q));
                }
            }
            p.addrs.push_back(preds[0]);
        }
        done.push_back(std::move(p));
    }
    return done;
}

TraceResult ModuleAnalyzer::evaluate(size_t fi, const Path& path, bool want_guards) {
    std::vector<u64> addrs(path.addrs.rbegin(), path.addrs.rend());  // oldest first
    TraceResult tr;
    tr.reached_entry = path.entry;
    tr.reached_merge = path.merge;
    // A path cut short starts from what constant propagation knows at its first instruction (a table
    // address built before a loop, say).
    std::array<std::optional<u64>, 31> known{};
    if (!path.entry) {
        known = known_registers_at(fi, addrs.front());
        tr.dormant = !flow_reaches(fi, addrs.front());
    }
    Eval e(&known);
    for (size_t k = 0; k + 1 < addrs.size(); ++k) {
        const u64 at = addrs[k];
        const Insn insn = decode_at(at);
        if ((insn.op == Op::Ldr || insn.op == Op::Ldp) && ((gpr_writes(insn) >> 30) & 1)) tr.after_epilogue = true;
        if (want_guards && insn.op == Op::BCond) {
            Guard g;
            g.branch = at;
            g.cond = insn.cond;
            g.taken = addrs[k + 1] == at + static_cast<u64>(insn.imm) && at + static_cast<u64>(insn.imm) != at + 4;
            g.valid = e.flags_valid && insn.imm != 4;
            g.lhs = e.flag_lhs;
            g.rhs = e.flag_rhs;
            g.compare = e.flag_site;
            g.text = e.flag_text;
            tr.guards.push_back(g);
        }
        e.step(insn, at);
    }
    tr.value = e.read(decode_at(addrs.back()).rn);
    tr.pool = std::move(e.pool);
    for (const Guard& g : tr.guards) tr.infeasible |= guard_infeasible(tr.pool, g);
    return tr;
}

// ---------------------------------------------------------------------------------------
// Jump tables
// ---------------------------------------------------------------------------------------

// The code address that the table entry at `addr` leads to, when it is a plausible case label of the function.
bool ModuleAnalyzer::table_target(const Work& w, const TableShape& shape, u64 addr, u64& target, std::string& why) const {
    const LinkedModule& m = module();
    target = ~u64{0};
    if (addr > m.nso.image.size() || shape.entry_size > m.nso.image.size() - addr) {
        why = "table extends past the image";
        return false;
    }
    u64 raw = 0;
    std::memcpy(&raw, m.nso.image.data() + addr, shape.entry_size);
    u64 v = raw;
    if (shape.sign && shape.entry_size < 8) v = apply_extend(raw, shape.entry_size == 1 ? a64::Extend::Sxtb : shape.entry_size == 2 ? a64::Extend::Sxth : a64::Extend::Sxtw);
    if (!shape.absolute) target = shape.base + (apply_extend(v, shape.ext) << shape.shift);
    else if (v >= m.base) target = v - m.base;
    auto bad = [&](const char* reason) {
        why = std::format("entry at 0x{:x} (0x{:x}) {}", addr, target, reason);
        return false;
    };
    // An unused slot of a switch whose default is `unreachable` points at the end of the function, where the
    // compiler placed an empty label. It is a hole, not a case.
    if (w.has_fde && target == w.fde_end) return true;
    if (target % 4 != 0 || target >= text_size_) return bad("is not an instruction address in .text");
    const bool inside = w.has_fde ? (target >= w.fde_start && target < w.fde_end) : (target == w.start || (target >= w.start && !known_function_start(target)));
    if (!inside) return bad("is outside the function");
    if (!decode_at(target).valid()) return bad("is not an instruction");
    return true;
}

// Reads and checks the entries of a table and registers it. `entries` lists entry addresses when they are not
// the `shape.count` consecutive entries from `shape.table`.
bool ModuleAnalyzer::commit_table(size_t fi, u64 site, const TableShape& shape, const std::vector<u64>& entries, std::string& why) {
    Work& w = work_[fi];
    if (entries.empty() ? shape.count > kMaxTableEntries : entries.size() > kMaxTableEntries) {
        why = std::format("table of {} entries is implausible", entries.empty() ? shape.count : entries.size());
        return false;
    }
    if (entries.empty() && (!shape.count || shape.table > module().nso.image.size() || shape.count * shape.entry_size > module().nso.image.size() - shape.table)) {
        why = "table extends past the image";
        return false;
    }
    std::vector<u64> addrs = entries;
    if (addrs.empty())
        for (u64 k = 0; k < shape.count; ++k) addrs.push_back(shape.table + k * shape.entry_size);
    JumpTable jt;
    jt.branch = site;
    jt.function = w.start;
    jt.table = addrs.front();
    jt.entry_size = shape.entry_size;
    jt.entry_signed = shape.sign;
    jt.shift = shape.absolute ? 0 : shape.shift;
    jt.base = shape.base;
    jt.base_kind = shape.base_kind;
    jt.base_site = shape.base_site;
    jt.count = static_cast<u32>(addrs.size());
    jt.guard = shape.guard;
    jt.bound = shape.bound;
    static const char* const size_names[] = {"", "ldrb", "ldrh", "", "ldr w", "", "", "", "ldr x"};
    jt.pattern = std::format("{}{}{}", size_names[shape.entry_size], shape.sign ? " (signed)" : "", entries.empty() ? "" : "; entries reached with a constant index");
    for (const u64 addr : addrs) {
        u64 target = 0;
        if (!table_target(w, shape, addr, target, why)) {
            // A mask only limits the index from above; the entries after the last case label are not part of the table.
            if (shape.from_mask && entries.empty() && !jt.targets.empty()) {
                jt.count = static_cast<u32>(jt.targets.size());
                jt.bound = std::format("index masked to {} entries; the first {} lead to case labels", addrs.size(), jt.count);
                break;
            }
            return false;
        }
        jt.targets.push_back(target);
    }
    register_table(fi, site, std::move(jt), entries.empty());
    IndirectSite s;
    s.address = site;
    s.function = w.start;
    s.cls = static_cast<u8>(BrClass::JumpTable);
    s.reg = decode_at(site).rn.num;
    s.table = w.tables.back();
    s.detail = std::format("{} entries; {}", addrs.size(), shape.bound);
    out_.sites.push_back(std::move(s));
    return true;
}

// Stores a recovered table, makes its targets entries of the function and marks entries embedded in .text.
void ModuleAnalyzer::register_table(size_t fi, u64 site, JumpTable jt, bool contiguous) {
    Work& w = work_[fi];
    w.flow_valid = false;
    const s32 id = static_cast<s32>(out_.jump_tables.size());
    const u64 table = jt.table;
    const u64 bytes = u64{jt.count} * jt.entry_size;
    out_.jump_tables.push_back(std::move(jt));
    w.tables.push_back(id);
    w.flows[site] = {Term::Table, 0, id};
    for (const u64 target : out_.jump_tables.back().targets)
        if (!(w.has_fde && target == w.fde_end) && w.roots.insert(target).second) {
            w.leaders.insert(target);
            fresh_.push_back(target);
        }
    // A table whose extent was inferred from the layout ends where a table found later begins.
    for (size_t k = 0; k + 1 < out_.jump_tables.size(); ++k) {
        JumpTable& d = out_.jump_tables[k];
        const u64 added_start = out_.jump_tables.back().table;
        if (!d.inferred_extent || d.entry_size == 0 || added_start <= d.table || added_start >= d.table + u64{d.count} * d.entry_size) continue;
        const u64 keep = (added_start - d.table) / d.entry_size;
        if (keep == 0) continue;
        d.count = static_cast<u32>(keep);
        d.targets.resize(keep);
        d.bound += std::format("; trimmed to the table found at 0x{:x}", added_start);
    }
    if (contiguous && table < text_size_)
        for (u64 at = table; at < table + bytes && at < text_size_; at += 4) table_word_[at / 4] = 1;
}

// ---------------------------------------------------------------------------------------
// BR
// ---------------------------------------------------------------------------------------

bool ModuleAnalyzer::apply_hint_br(size_t fi, u64 site) {
    Work& w = work_[fi];
    for (size_t k = 0; k < hints_.rows.size(); ++k) {
        const Hint& h = hints_.rows[k];
        if (h.module != module().nso.name || !h.has_address || h.address != site) continue;
        if (h.kind != "jump_table" && h.kind != "br_targets" && h.kind != "indirect_tail") continue;
        IndirectSite s;
        s.address = site;
        s.function = w.start;
        s.reg = decode_at(site).rn.num;
        s.hinted = true;
        if (h.kind == "indirect_tail") {
            s.cls = static_cast<u8>(BrClass::IndirectTail);
            s.detail = "hint: " + h.evidence;
            w.flows[site] = {Term::IndirectTail, 0, -1};
            ++w.indirect_jumps;
        } else {
            JumpTable jt;
            jt.branch = site;
            jt.function = w.start;
            jt.hinted = true;
            jt.base_kind = "hint";
            if (h.kind == "br_targets") {
                const std::string list = h.get("targets");
                size_t pos = 0;
                while (pos < list.size()) {
                    size_t comma = list.find(',', pos);
                    if (comma == std::string::npos) comma = list.size();
                    const auto target = parse_hint_number(std::string_view(list).substr(pos, comma - pos));
                    if (!target) fail("hint at line {}: invalid branch target", h.line);
                    jt.targets.push_back(*target);
                    pos = comma + 1;
                }
                if (jt.targets.empty() || list.back() == ',' || jt.targets.size() > kMaxTableEntries) fail("hint at line {}: invalid target list", h.line);
                jt.count = static_cast<u32>(jt.targets.size());
                jt.pattern = "hint: explicit targets";
            } else {
                const auto table = h.number("table");
                const u64 entry = h.number("entry").value_or(4), shift = h.number("shift").value_or(0), sign = h.number("signed").value_or(0);
                if (!table || (entry != 1 && entry != 2 && entry != 4 && entry != 8) || shift >= 64 || sign > 1)
                    fail("hint at line {}: invalid jump-table description", h.line);
                jt.table = *table;
                jt.entry_size = static_cast<u8>(entry);
                jt.entry_signed = sign != 0;
                jt.shift = static_cast<u8>(shift);
                const std::string base = h.get("base");
                if (base == "table") jt.base = jt.table;
                else if (base != "abs") {
                    const auto address = parse_hint_number(base);
                    if (!address) fail("hint at line {}: invalid table base", h.line);
                    jt.base = *address;
                }
                jt.count = static_cast<u32>(std::min<u64>(h.number("count").value_or(0), kMaxTableEntries + 1));
                if (!jt.count || jt.count > kMaxTableEntries) fail("hint at line {}: invalid table entry count", h.line);
                jt.pattern = "hint: table description";
                const LinkedModule& m = module();
                const auto contents = slice(m.nso.image, jt.table, u64{jt.count} * jt.entry_size);
                for (u32 n = 0; n < jt.count; ++n) {
                    u64 raw = 0;
                    std::memcpy(&raw, contents.data() + u64{n} * jt.entry_size, jt.entry_size);
                    if (jt.entry_signed && jt.entry_size < 8) raw = apply_extend(raw, jt.entry_size == 1 ? a64::Extend::Sxtb : jt.entry_size == 2 ? a64::Extend::Sxth : a64::Extend::Sxtw);
                    jt.targets.push_back(base == "abs" ? raw - m.base : jt.base + (raw << jt.shift));
                }
            }
            jt.bound = "hint: " + h.evidence;
            for (const u64 target : jt.targets)
                if (target % 4 != 0 || target >= text_size_ || !decode_at(target).valid())
                    fail("hint at line {}: target 0x{:x} is not an instruction", h.line, target);
            register_table(fi, site, std::move(jt), true);
            s.cls = static_cast<u8>(BrClass::JumpTable);
            s.table = w.tables.back();
            s.detail = std::format("hint: {} entries", out_.jump_tables.back().count);
        }
        out_.sites.push_back(std::move(s));
        ++out_.hinted_sites;
        program_.hints_used.push_back({k, std::format("{}: BR at 0x{:x} is {}", h.module, site, h.kind)});
        return true;
    }
    return false;
}

// Tables with no bounds check in the code. Clang places the jump tables of a module one after the other in
// .rodata, so a table ends where the next one starts. The entries are taken up to that point, as long as each
// one leads to a plausible case label of the function; the table's own bound is recorded as inferred.
bool ModuleAnalyzer::resolve_deferred_tables() {
    std::vector<DeferredTable> pending;
    pending.swap(deferred_);
    std::sort(pending.begin(), pending.end(), [](const DeferredTable& a, const DeferredTable& b) { return std::tie(a.shape.table, a.site) < std::tie(b.shape.table, b.site); });
    std::set<u64> starts;
    for (const JumpTable& jt : out_.jump_tables) starts.insert(jt.table);
    for (const DeferredTable& d : pending) starts.insert(d.shape.table);
    const NsoModule& nso = module().nso;
    const u64 rodata_end = u64{nso.rodata.memory_offset} + nso.rodata.size;
    bool progress = false;
    auto give_up = [&](const DeferredTable& d, const std::string& reason) {
        Work& w = work_[d.fi];
        ++w.indirect_jumps;
        IndirectSite s;
        s.address = d.site;
        s.function = w.start;
        s.reg = decode_at(d.site).rn.num;
        if (d.shape.absolute) {
            // No bound and the first pointer is not a label of this function: a table of functions, dispatched at run time.
            s.cls = static_cast<u8>(BrClass::IndirectTail);
            s.detail = std::format("function-pointer table at 0x{:x}", d.shape.table);
            w.flows[d.site] = {Term::IndirectTail, 0, -1};
        } else {
            s.cls = static_cast<u8>(BrClass::Unresolved);
            s.detail = reason;
            w.flows[d.site] = {Term::Unresolved, 0, -1};
            program_.unresolved_br.add(reason, index_, d.site, std::format("function 0x{:x}; table 0x{:x}", w.start, d.shape.table));
        }
        out_.sites.push_back(std::move(s));
    };
    for (DeferredTable& d : pending) {
        Work& w = work_[d.fi];
        TableShape shape = d.shape;
        u64 limit = shape.table < text_size_ ? text_size_ : rodata_end;
        if (const auto it = starts.upper_bound(shape.table); it != starts.end()) limit = std::min(limit, *it);
        u64 count = 0, target = 0;
        std::string why;
        while (count < kMaxTableEntries && shape.table <= limit && (count + 1) * shape.entry_size <= limit - shape.table && table_target(w, shape, shape.table + count * shape.entry_size, target, why)) ++count;
        if (count < std::max<u64>(shape.count, 1)) {
            give_up(d, count == 0 && !why.empty() ? "no bounds check, and the first entry is not a case label: " + why : "no bounds check, and the table is shorter than the paths require");
            continue;
        }
        bool outside = false;
        for (const u64 addr : d.fixed_entries) {
            if (addr < shape.table || (addr - shape.table) / shape.entry_size >= std::min<u64>(kMaxTableEntries, (limit - shape.table) / shape.entry_size)) outside = true;
            else count = std::max(count, (addr - shape.table) / shape.entry_size + 1);
        }
        if (outside) {
            give_up(d, "a constant index leads outside the table's extent");
            continue;
        }
        shape.count = count;
        shape.bound = std::format("no bounds check in the code; the table runs to the next table at 0x{:x}, {} entries", limit, count);
        if (!commit_table(d.fi, d.site, shape, {}, why)) {
            give_up(d, why);
            continue;
        }
        out_.jump_tables.back().inferred_extent = true;
        progress = true;
        std::vector<u64> roots;
        roots.swap(fresh_);
        explore(d.fi, std::move(roots));
        settle(d.fi);
    }
    return progress;
}

// A table found while the control-flow graph was still incomplete used constants from that incomplete graph.
// Now that every function is explored, re-derive each table's address and shape and report any that differ.
void ModuleAnalyzer::validate_tables() {
    for (size_t t = 0; t < out_.jump_tables.size(); ++t) {
        const JumpTable& jt = out_.jump_tables[t];
        if (jt.hinted) continue;
        const size_t fi = function_index(jt.function);
        if (fi == ~size_t{0}) continue;
        Work& w = work_[fi];
        w.flow_valid = false;
        const std::vector<Path> paths = paths_into(fi, jt.branch, 256, 16);
        bool any = false, differs = false;
        for (const Path& p : paths) {
            const TraceResult tr = evaluate(fi, p, true);
            if (tr.infeasible || tr.dormant) continue;
            const PathClass pc = classify_path(tr);
            if (pc.kind != PathClass::Table || pc.shape.fixed) continue;
            any = true;
            const TableShape& o = pc.shape;
            if (o.table != jt.table || o.entry_size != jt.entry_size || o.absolute != (std::string_view(jt.base_kind) == "absolute") || (!o.unbounded && !o.from_mask && o.count > jt.count))
                differs = true;
        }
        if (any && differs)
            program_.unresolved_br.add("a recovered jump table differs when re-derived from the final control-flow graph", index_, jt.branch,
                               std::format("table 0x{:x}, {} entries, {}", jt.table, jt.count, jt.bound));
    }
}

// Sites whose only known paths had constant indices are classified again once everything else is explored.
bool ModuleAnalyzer::resolve_provisional() {
    std::vector<std::pair<size_t, u64>> pending;
    pending.swap(provisional_);
    std::sort(pending.begin(), pending.end(), [&](const auto& a, const auto& b) { return work_[a.first].start != work_[b.first].start ? work_[a.first].start < work_[b.first].start : a.second < b.second; });
    final_pass_ = true;
    for (const auto& [fi, site] : pending) {
        classify_br(fi, site);
        std::vector<u64> roots;
        roots.swap(fresh_);
        final_pass_ = false;
        if (!roots.empty()) {
            explore(fi, std::move(roots));
            settle(fi);
        }
        final_pass_ = true;
    }
    final_pass_ = false;
    return !pending.empty();
}

void ModuleAnalyzer::classify_br(size_t fi, u64 site) {
    Work& w = work_[fi];
    if (apply_hint_br(fi, site)) return;
    const std::vector<Path> paths = paths_into(fi, site, 256, 16);
    std::vector<PathClass> classes;
    std::vector<PathClass> unlikely;  // impossible for the constants they compute, or in code nothing known reaches yet
    for (const Path& p : paths) {
        const TraceResult t = evaluate(fi, p, true);
        (t.infeasible || t.dormant ? unlikely : classes).push_back(classify_path(t));
    }
    if (classes.empty()) classes = std::move(unlikely);  // nothing else to go on

    IndirectSite s;
    s.address = site;
    s.function = w.start;
    s.reg = decode_at(site).rn.num;
    auto unresolved = [&](const std::string& why, const std::string& detail = {}) {
        s.cls = static_cast<u8>(BrClass::Unresolved);
        s.detail = why;
        w.flows[site] = {Term::Unresolved, 0, -1};
        ++w.indirect_jumps;
        program_.unresolved_br.add(why, index_, site, std::format("function 0x{:x}{}{}", w.start, detail.empty() ? "" : "; ", detail));
        out_.sites.push_back(s);
    };
    auto indirect = [&](const std::string& why) {
        s.cls = static_cast<u8>(BrClass::IndirectTail);
        s.detail = why;
        w.flows[site] = {Term::IndirectTail, 0, -1};
        ++w.indirect_jumps;
        out_.sites.push_back(s);
    };

    const auto first_of = [&](auto pred) -> const PathClass* {
        for (const PathClass& c : classes)
            if (pred(c)) return &c;
        return nullptr;
    };
    const auto all_of = [&](auto pred) {
        return std::all_of(classes.begin(), classes.end(), pred);
    };
    if (const PathClass* bad = first_of([](const PathClass& c) { return c.kind == PathClass::TableFailed || c.kind == PathClass::Unknown; })) {
        unresolved(bad->why);
        return;
    }

    // Tables: every path must reach the same table. Each indexed path needs its own bound and the largest wins;
    // a path with a constant index adds one entry that must belong to the table.
    if (all_of([](const PathClass& c) { return c.kind == PathClass::Table; })) {
        const TableShape& first = classes[0].shape;
        bool have_main = false;
        TableShape best;
        std::vector<u64> fixed;
        bool unbounded = false;
        for (const PathClass& c : classes) {
            const TableShape& o = c.shape;
            if (o.absolute != first.absolute || o.base != first.base || o.entry_size != first.entry_size || o.sign != first.sign || o.shift != first.shift || o.ext != first.ext) {
                unresolved("the paths into the branch reach tables of different shapes");
                return;
            }
            if (o.fixed) {
                fixed.push_back(o.table);
                continue;
            }
            if (have_main && o.table != best.table) {
                unresolved("the paths into the branch reach different tables");
                return;
            }
            unbounded |= o.unbounded;
            if (!have_main || (!o.unbounded && o.count > best.count)) best = o;
            have_main = true;
        }
        std::sort(fixed.begin(), fixed.end());
        fixed.erase(std::unique(fixed.begin(), fixed.end()), fixed.end());
        // A constant index that leads outside the function cannot be real (Clang's tables never leave it): that path
        // computed its constant from an incomplete picture of the loop, so drop the entry.
        std::string dropped_reason;
        size_t dropped = 0;
        std::erase_if(fixed, [&](u64 addr) {
            u64 target = 0;
            std::string reason;
            const bool bad = !table_target(w, first, addr, target, reason);
            if (bad && dropped++ == 0) dropped_reason = reason;
            return bad;
        });
        std::string why;
        if (!have_main && !final_pass_) {
            // Only constant indices lead here so far; a path with a variable index may still appear when other
            // tables of the function are explored. Decide once the function is as complete as it will get.
            provisional_.push_back({fi, site});
            return;
        }
        if (!have_main && fixed.empty()) {
            unresolved("every path reaches the table with a constant index that is not a case label", dropped_reason);
            return;
        }
        if (!have_main) {
            TableShape shape = first;
            shape.bound = "constant index on every path";
            if (commit_table(fi, site, shape, fixed, why)) return;
            unresolved(why, std::format("entries at 0x{:x}...", shape.table));
            return;
        }
        for (const u64 addr : fixed) {
            if (addr < best.table || (addr - best.table) % best.entry_size != 0 || (addr - best.table) / best.entry_size >= kMaxTableEntries) {
                unresolved("a constant index leads outside the table", std::format("entry 0x{:x}, table 0x{:x} with {} entries of {} bytes", addr, best.table, best.count, best.entry_size));
                return;
            }
            if (!unbounded) best.count = std::max(best.count, (addr - best.table) / best.entry_size + 1);
        }
        if (unbounded) {
            // Nothing in the code bounds the index: take the extent from the table layout once all functions are known.
            deferred_.push_back({fi, site, best, fixed, {}});
            return;
        }
        if (commit_table(fi, site, best, {}, why)) return;
        // An indexed table of absolute pointers whose entries leave the function is a table of functions: a tail
        // call through it is runtime dispatch, like a call through a vtable.
        if (best.absolute && (why.find("outside the function") != std::string::npos || why.find("not an instruction address") != std::string::npos)) {
            indirect(std::format("function-pointer table at 0x{:x}", best.table));
            return;
        }
        unresolved(why, std::format("table 0x{:x}, {} entries of {} bytes; {}", best.table, best.count, best.entry_size, best.bound));
        return;
    }
    if (first_of([](const PathClass& c) { return c.kind == PathClass::Table; })) {
        unresolved("the paths into the branch disagree: some reach a table, some do not");
        return;
    }
    // A known target.
    if (all_of([&](const PathClass& c) { return c.kind == PathClass::Const && c.constant == classes[0].constant; })) {
        const u64 target = classes[0].constant;
        if (target >= text_size_ || target % 4 != 0) {
            unresolved("constant target is not an instruction address in .text");
            return;
        }
        s.cls = static_cast<u8>(BrClass::TailCall);
        s.target = module().base + target;
        const bool inside = w.has_fde ? (target >= w.fde_start && target < w.fde_end) : false;
        if (inside) {
            s.detail = "constant target inside the function";
            w.flows[site] = {Term::Jump, target, -1};
            w.leaders.insert(target);
            if (w.roots.insert(target).second) fresh_.push_back(target);
        } else {
            s.detail = "constant target (adrp + add)";
            w.flows[site] = {Term::TailCall, target, -1};
            ++w.tail_calls;
            note_target(target, site, SeedTailCall);
        }
        out_.sites.push_back(s);
        return;
    }
    // A load through a relocated GOT slot: the target is known.
    if (all_of([&](const PathClass& c) { return c.kind == PathClass::Got && c.constant == classes[0].constant; })) {
        const u64 slot = classes[0].constant;
        if (const Relocation* r = relocation_at(slot)) {
            const u64 guest = load<u64>(module().nso.image.data() + slot);
            const bool stub = is_plt_stub(w.start, site);
            s.target = guest;
            s.cls = static_cast<u8>(stub ? BrClass::PltStub : BrClass::TailCallGot);
            s.detail = std::format("GOT slot 0x{:x} {}", slot,
                                   r->symbol && r->symbol <= module().info.symbols.size() ? module().info.symbols[r->symbol - 1].name : std::string("(relative)"));
            const bool own = guest >= module().base && guest < module().base + text_size_;
            w.flows[site] = {Term::TailCall, own ? guest - module().base : 0, -1};
            ++w.tail_calls;
            if (stub) w.plt_stub = true;
            if (own) note_target(guest - module().base, site, SeedTailCall);
            out_.sites.push_back(s);
            return;
        }
    }
    // A tail call to one of several targets that are all known: addresses built with adrp+add, or GOT slots.
    const auto known_target = [&](const PathClass& c) { return c.kind == PathClass::Const || (c.kind == PathClass::Got && relocation_at(c.constant) && c.constant + 8 <= module().nso.image.size()); };
    if (all_of(known_target) && classes.size() > 1) {
        std::set<u64> targets;
        for (const PathClass& c : classes) {
            if (c.kind == PathClass::Const) {
                targets.insert(module().base + c.constant);
                if (c.constant < text_size_ && c.constant % 4 == 0) note_target(c.constant, site, SeedTailCall);
            } else {
                const u64 guest = load<u64>(module().nso.image.data() + c.constant);
                targets.insert(guest);
                if (guest >= module().base && guest < module().base + text_size_) note_target(guest - module().base, site, SeedTailCall);
            }
        }
        indirect(std::format("tail call to one of {} known targets", targets.size()));
        return;
    }
    // Everything else the paths found was loaded at run time or came in as an argument.
    if (all_of([](const PathClass& c) { return c.kind == PathClass::Memory || c.kind == PathClass::Got || c.kind == PathClass::Argument; })) {
        const PathClass& c = classes[0];
        std::string why = c.kind == PathClass::Argument ? "incoming argument" : c.kind == PathClass::Got ? "load from a GOT slot without a relocation" : c.global ? "load from a global variable" : c.vtable ? "vtable entry" : "loaded from memory";
        indirect(why);
        return;
    }
    std::string kinds;
    for (const PathClass& c : classes) {
        static constexpr const char* names[] = {"table", "failed table", "constant", "GOT slot", "memory", "argument", "unknown"};
        const std::string name = names[c.kind];
        if (kinds.find(name) == std::string::npos) kinds += (kinds.empty() ? "" : ", ") + name;
    }
    unresolved("the paths into the branch disagree about its target", "path kinds: " + kinds);
}

// ---------------------------------------------------------------------------------------
// BLR
// ---------------------------------------------------------------------------------------

void ModuleAnalyzer::classify_blr(size_t fi, u64 site) {
    Work& w = work_[fi];
    const std::vector<Path> paths = paths_into(fi, site, 24, 8);
    std::vector<PathClass> classes;
    for (const Path& p : paths) classes.push_back(classify_path(evaluate(fi, p, false)));
    IndirectSite s;
    s.address = site;
    s.function = w.start;
    s.is_blr = true;
    s.reg = decode_at(site).rn.num;
    BlrClass cls = BlrClass::Other;
    const PathClass& c0 = classes[0];
    const bool same_kind = std::all_of(classes.begin(), classes.end(), [&](const PathClass& c) { return c.kind == c0.kind; });
    const bool all_loads = std::all_of(classes.begin(), classes.end(), [](const PathClass& c) { return c.kind == PathClass::Memory || c.kind == PathClass::Got; });
    if (same_kind && c0.kind == PathClass::Const && std::all_of(classes.begin(), classes.end(), [&](const PathClass& c) { return c.constant == c0.constant; })) {
        cls = BlrClass::Const;
        s.target = module().base + c0.constant;
        s.detail = "address built with adrp/add or adr";
    } else if (same_kind && c0.kind == PathClass::Got && std::all_of(classes.begin(), classes.end(), [&](const PathClass& c) { return c.constant == c0.constant; })) {
        const Relocation* r = relocation_at(c0.constant);
        if (r) {
            cls = BlrClass::Got;
            s.target = load<u64>(module().nso.image.data() + c0.constant);
            s.detail = std::format("GOT slot 0x{:x}{}", c0.constant, r->symbol && r->symbol <= module().info.symbols.size() ? " " + module().info.symbols[r->symbol - 1].name : std::string());
        } else {
            cls = BlrClass::Memory;
            s.detail = "GOT-shaped load without a relocation";
        }
    } else if (all_loads) {
        const bool all_vtable = std::all_of(classes.begin(), classes.end(), [](const PathClass& c) { return c.kind == PathClass::Memory && c.vtable; });
        cls = all_vtable ? BlrClass::Vtable : BlrClass::Memory;
        s.detail = all_vtable ? "load of a load plus offset" : "loaded from memory";
    } else if (same_kind && c0.kind == PathClass::Argument) {
        cls = BlrClass::Argument;
        s.detail = "incoming argument";
    } else {
        s.detail = "the paths into the call disagree or cannot be followed";
    }
    s.cls = static_cast<u8>(cls);
    out_.sites.push_back(std::move(s));
}

}  // namespace ttyd::analysis
