// Constant propagation over the blocks of one function. A table address is often built once, in the
// prologue or before a loop, and used many blocks later. The backward path walk cannot cross every join, so a
// path that is cut short asks this pass which registers hold known data addresses at its first instruction.
//
// Only data addresses are handed out (values inside .rodata, .data or .bss): small constants such as state
// variables and loop counters depend on control flow that may still be incomplete while jump tables are
// unresolved, and they would hide the indexed path of a dispatch. validate_tables() re-checks every recovered
// table against the final control-flow graph.

#include <algorithm>

#include "recompiler/eval.h"

namespace ttyd::analysis {

namespace {

enum : u8 { kTop = 0, kConst = 1, kBottom = 2 };

// The state after a block, given the state before it.
ConstState transfer_block(const std::vector<Insn>& insns, const std::vector<u64>& addrs, const ConstState& in) {
    std::array<std::optional<u64>, 31> known{};
    for (unsigned r = 0; r < 31; ++r)
        if (in.kind[r] == kConst) known[r] = in.value[r];
    Eval e(&known);
    for (size_t k = 0; k < insns.size(); ++k) e.step(insns[k], addrs[k]);
    ConstState out;
    for (unsigned r = 0; r < 31; ++r) {
        const Node& n = e.node(e.reg[r]);
        if (n.kind == Node::Const) {
            out.kind[r] = kConst;
            out.value[r] = n.c;
        } else if (n.kind == Node::Arg && n.reg == r && n.c == 0) {
            out.kind[r] = in.kind[r];  // untouched: whatever it was
            out.value[r] = in.value[r];
        } else {
            out.kind[r] = kBottom;
        }
    }
    return out;
}

}  // namespace

void ModuleAnalyzer::compute_const_flow(Work& w) {
    w.flow_blocks = build_blocks(w);
    const size_t n = w.flow_blocks.size();
    w.flow_in.assign(n, ConstState{});
    w.flow_seen.assign(n, 0);
    auto index_of = [&](u64 start) -> long {
        const auto it = std::lower_bound(w.flow_blocks.begin(), w.flow_blocks.end(), start, [](const Block& b, u64 v) { return b.start < v; });
        return it != w.flow_blocks.end() && it->start == start ? it - w.flow_blocks.begin() : -1;
    };
    std::set<size_t> pending;
    for (const u64 root : w.external) {
        const long b = index_of(root);
        if (b < 0) continue;
        ConstState bottom;
        bottom.kind.fill(kBottom);
        w.flow_in[static_cast<size_t>(b)] = bottom;
        w.flow_seen[static_cast<size_t>(b)] = 1;
        pending.insert(static_cast<size_t>(b));
    }
    while (!pending.empty()) {
        const size_t b = *pending.begin();
        pending.erase(pending.begin());
        const Block& block = w.flow_blocks[b];
        std::vector<Insn> insns;
        std::vector<u64> addrs;
        for (u64 at = block.start; at < block.end; at += 4) {
            insns.push_back(decode_at(at));
            addrs.push_back(at);
        }
        const ConstState out = transfer_block(insns, addrs, w.flow_in[b]);
        std::vector<u64> succ;
        switch (block.term) {
            case Term::Fall: case Term::CondTailCall: succ.push_back(block.end); break;
            case Term::Jump: succ.push_back(block.target); break;
            case Term::Branch: succ.push_back(block.target); succ.push_back(block.end); break;
            case Term::Table:
                if (block.table >= 0) succ = out_.jump_tables[static_cast<size_t>(block.table)].targets;
                break;
            default: break;
        }
        for (const u64 target : succ) {
            const long s = index_of(target);
            if (s < 0) continue;
            ConstState& in = w.flow_in[static_cast<size_t>(s)];
            bool changed = false;
            if (!w.flow_seen[static_cast<size_t>(s)]) {
                in = out;
                w.flow_seen[static_cast<size_t>(s)] = 1;
                changed = true;
            } else {
                for (unsigned r = 0; r < 31; ++r) {
                    u8 kind = in.kind[r];
                    u64 value = in.value[r];
                    if (kind == kTop) {
                        kind = out.kind[r];
                        value = out.value[r];
                    } else if (out.kind[r] == kTop || (kind == kConst && out.kind[r] == kConst && value == out.value[r])) {
                        // nothing new
                    } else {
                        kind = kBottom;
                    }
                    if (kind != in.kind[r] || (kind == kConst && value != in.value[r])) {
                        in.kind[r] = kind;
                        in.value[r] = value;
                        changed = true;
                    }
                }
            }
            if (changed) pending.insert(static_cast<size_t>(s));
        }
    }
    w.flow_valid = true;
}

// Whether the flow from the function's external entries reaches the block holding `addr` through the control flow
// known so far. Code that only an unresolved indirect branch could reach is not reached yet.
bool ModuleAnalyzer::flow_reaches(size_t fi, u64 addr) {
    Work& w = work_[fi];
    if (!w.flow_valid) compute_const_flow(w);
    auto it = std::upper_bound(w.flow_blocks.begin(), w.flow_blocks.end(), addr, [](u64 v, const Block& b) { return v < b.start; });
    if (it == w.flow_blocks.begin()) return false;
    --it;
    return addr < it->end && w.flow_seen[static_cast<size_t>(it - w.flow_blocks.begin())];
}

// The registers known to hold data addresses just before `addr`.
std::array<std::optional<u64>, 31> ModuleAnalyzer::known_registers_at(size_t fi, u64 addr) {
    Work& w = work_[fi];
    std::array<std::optional<u64>, 31> result{};
    if (!w.flow_valid) compute_const_flow(w);
    auto it = std::upper_bound(w.flow_blocks.begin(), w.flow_blocks.end(), addr, [](u64 v, const Block& b) { return v < b.start; });
    if (it == w.flow_blocks.begin()) return result;
    --it;
    if (addr >= it->end) return result;
    const size_t b = static_cast<size_t>(it - w.flow_blocks.begin());
    if (!w.flow_seen[b]) return result;
    const ConstState& in = w.flow_in[b];
    std::array<std::optional<u64>, 31> known{};
    for (unsigned r = 0; r < 31; ++r)
        if (in.kind[r] == kConst) known[r] = in.value[r];
    Eval e(&known);
    for (u64 at = it->start; at < addr; at += 4) e.step(decode_at(at), at);
    const u64 data_start = module().nso.rodata.memory_offset, data_end = module().nso.image_end();
    for (unsigned r = 0; r < 31; ++r) {
        const Node& n = e.node(e.reg[r]);
        std::optional<u64> value;
        if (n.kind == Node::Const) value = n.c;
        else if (n.kind == Node::Arg && n.reg == r && n.c == 0) value = known[r];
        if (value && *value >= data_start && *value < data_end) result[r] = value;
    }
    return result;
}

}  // namespace ttyd::analysis
