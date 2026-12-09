#include <algorithm>
#include <array>
#include <numeric>

#include "common/memory.h"
#include "recompiler/analysis_internal.h"

namespace ttyd::analysis {

namespace {

// Registers holding addresses the descent has materialised with ADRP, ADR and ADD along one straight run.
struct AddressRegs {
    std::array<u64, 31> value{};
    u32 known = 0;
    void set(unsigned reg, u64 v) {
        value[reg] = v;
        known |= 1u << reg;
    }
    bool has(unsigned reg) const { return (known >> reg) & 1; }
};

constexpr u32 kCallerSaved = 0x7FFFFu | (1u << 30);  // x0..x18 and x30 do not survive a call

}  // namespace

u32 gpr_writes(const Insn& i) {
    u32 m = 0;
    auto add = [&](const a64::Reg& r) {
        if (r.is_gpr() && r.num < 31) m |= 1u << r.num;
    };
    switch (i.op) {
        case Op::Str: case Op::Stp: case Op::Stlr: case Op::St1: case Op::St2: case Op::St3: case Op::St4:
        case Op::Prfm: case Op::B: case Op::BCond: case Op::Cbz: case Op::Cbnz: case Op::Tbz: case Op::Tbnz:
        case Op::Br: case Op::Ret: case Op::Hvc: case Op::Smc: case Op::Brk: case Op::Hlt:
        case Op::Hint: case Op::Dmb: case Op::Dsb: case Op::Isb: case Op::Clrex: case Op::Msr: case Op::MsrImm:
        case Op::Udf: case Op::Fcmp: case Op::Fcmpe: case Op::Ccmp: case Op::Ccmn:
            break;
        case Op::Bl: case Op::Blr:
        case Op::Svc:
            m |= kCallerSaved;
            break;
        case Op::Ldr: case Op::Ldp: case Op::Ldxr: case Op::Ldxp: case Op::Ldar: case Op::Mrs: case Op::Sysl: case Op::Ldadd:
        case Op::Ldclr: case Op::Ldeor: case Op::Ldset: case Op::Ldsmax: case Op::Ldsmin: case Op::Ldumax:
        case Op::Ldumin: case Op::Swp:
            add(i.rt);
            add(i.rt2);
            break;
        case Op::Cas: case Op::Casp:
            add(i.rs);
            if (i.op == Op::Casp && i.rs.is_gpr() && i.rs.num < 30) m |= 1u << (i.rs.num + 1);
            break;
        case Op::Stxr: case Op::Stxp:
            add(i.rs);
            break;
        default:
            add(i.rd);
            break;
    }
    if (i.addr == a64::AddrMode::PreIndex || i.addr == a64::AddrMode::PostIndex || i.addr == a64::AddrMode::PostIndexReg) add(i.rn);
    return m;
}

void ModuleAnalyzer::report_issue(Queue& queue, const std::string& key, u64 offset, std::string note) {
    queue.add(key, index_, offset, std::move(note));
}

const Fde* ModuleAnalyzer::fde_containing(u64 offset) const {
    auto it = std::upper_bound(fdes_.begin(), fdes_.end(), offset, [](u64 v, const Fde& f) { return v < f.start; });
    if (it == fdes_.begin()) return nullptr;
    --it;
    return offset < it->start + it->size ? &*it : nullptr;
}

size_t ModuleAnalyzer::function_index(u64 start) const {
    const auto it = by_start_.find(start);
    return it == by_start_.end() ? ~size_t{0} : it->second;
}

bool ModuleAnalyzer::known_function_start(u64 offset) const { return seeds_.contains(offset) || by_start_.contains(offset); }

// ---------------------------------------------------------------------------------------
// Seeds
// ---------------------------------------------------------------------------------------

void ModuleAnalyzer::index_unwind() {
    std::vector<Fde> all = module().info.unwind.fdes;
    std::stable_sort(all.begin(), all.end(), [](const Fde& a, const Fde& b) { return a.start < b.start; });
    for (const Fde& f : all) {
        if (f.start % 4 != 0 || f.size % 4 != 0 || f.size == 0 || f.start > text_size_ || f.size > text_size_ - f.start) {
            report_issue(program_.fde_disagreements, "FDE range is not a whole number of instructions inside .text", f.start,
                         std::format("size 0x{:x}", f.size));
            continue;
        }
        if (!fdes_.empty() && f.start == fdes_.back().start) {
            report_issue(program_.fde_disagreements, "two FDEs start at the same address", f.start,
                         std::format("sizes 0x{:x} and 0x{:x}", fdes_.back().size, f.size));
            continue;
        }
        if (!fdes_.empty() && f.start < fdes_.back().start + fdes_.back().size)
            report_issue(program_.fde_disagreements, "FDE ranges overlap", f.start,
                         std::format("previous FDE 0x{:x} + 0x{:x}", fdes_.back().start, fdes_.back().size));
        fdes_.push_back(f);
    }
}

void ModuleAnalyzer::add_seed(u64 target, u32 source) {
    if (target >= text_size_ || target % 4) fail("{}: invalid function entry 0x{:x} ({})", module().nso.name, target, seed_names(source));
    seeds_[target] |= source;
    if (!by_start_.contains(target)) pending_.insert(target);
}

void ModuleAnalyzer::add_inner(u64 function_start, u64 target, bool external) {
    inner_[function_start].insert(target);
    if (external) inner_external_.insert(target);
    if (const size_t fi = function_index(function_start); fi != ~size_t{0}) {
        const Work& w = work_[fi];
        if (w.explored && (!w.roots.contains(target) || (external && !w.external.contains(target)))) dirty_.insert(function_start);
    }
}

// An address some instruction or data word points at. A function start becomes a seed; an address inside a
// function becomes an extra entry of it and is listed as a non-function target.
void ModuleAnalyzer::note_target(u64 target, u64 site, u32 source) {
    if (target >= text_size_ || target % 4 != 0) {
        report_issue(program_.other, "code address outside .text or not 4-byte aligned", site, std::format("target 0x{:x}", target));
        return;
    }
    AddressTaken rec;
    rec.target = target;
    rec.site = site;
    rec.source = source;
    // A pointer to the NSO header or to a zero word is a marker (a base or a section boundary), not code.
    if (!fde_containing(target) && owner_[target / 4] == 0) {
        const u64 mod0 = module().info.mod0_offset;
        const char* marker = target < 8 || (target >= mod0 && target < mod0 + 28) ? "points into the NSO header" : word_at(target) == 0 ? "points at a zero word" : nullptr;
        if (marker) {
            rec.note = std::string("not code: ") + marker;
            candidates_.push_back(std::move(rec));
            return;
        }
    }
    u64 owner_start = 0;
    bool owned = false;
    if (const Fde* fde = fde_containing(target)) {
        owner_start = fde->start;
        owned = true;
    } else if (const u32 o = owner_[target / 4]; o != 0) {
        owner_start = work_[o - 1].start;
        owned = true;
    }
    rec.function = owned ? owner_start : 0;
    rec.function_start = !owned || owner_start == target;
    if (rec.function_start) {
        add_seed(target, source);
    } else {
        seeds_[target] |= source;
        add_inner(owner_start, target, source != SeedAddrAdr);  // an ADR label is reached by the function's own flow
        if (source == SeedBl || source == SeedTailCall) rec.note = "inside a function, not at its start";
    }
    if (source == SeedAddrData || source == SeedAddrAdr || source == SeedLandingPad || !rec.function_start) candidates_.push_back(std::move(rec));
}

void ModuleAnalyzer::seed_relocation_targets() {
    const LinkedModule& m = module();
    for (const Relocation& r : m.info.relocation_table) {
        if (r.type == R_AARCH64_NONE) continue;
        const u64 value = load<u64>(m.nso.image.data() + r.offset);
        if (value < m.base || value >= m.base + text_size_) continue;
        if ((value - m.base) % 4 != 0) {
            const char* type = r.type == R_AARCH64_RELATIVE ? "RELATIVE" : r.type == R_AARCH64_ABS64 ? "ABS64" : r.type == R_AARCH64_GLOB_DAT ? "GLOB_DAT" : "JUMP_SLOT";
            report_issue(program_.other, "relocated pointer into .text is not 4-byte aligned", r.offset,
                         std::format("{} symbol {} addend {} gives 0x{:x}", type, r.symbol, r.addend, value - m.base));
            continue;
        }
        note_target(value - m.base, r.offset, SeedAddrData);
    }
}

void ModuleAnalyzer::seed_hints() {
    for (size_t k = 0; k < hints_.rows.size(); ++k) {
        const Hint& h = hints_.rows[k];
        if (h.kind == "trap_word" && (h.module == "-" || h.module == module().nso.name)) {
            const auto word = h.number("word");
            if (!word || *word > 0xFFFFFFFFull) fail("hint at line {}: trap_word needs word=<32-bit number>", h.line);
            if (a64::decode(static_cast<u32>(*word)).valid()) fail("hint at line {}: 0x{:08x} is an instruction, not a trap word", h.line, *word);
            trap_words_[static_cast<u32>(*word)] = k;
            continue;
        }
        if (h.module != module().nso.name || !h.has_address) continue;
        if (h.address % 4 || h.address >= text_size_) fail("hint at line {}: invalid instruction address", h.line);
        if (h.kind == "function") {
            add_seed(h.address, SeedHint);
            program_.hints_used.push_back({k, std::format("{}: seeded a function at 0x{:x}", h.module, h.address)});
        } else if (h.kind == "noreturn") {
            noreturn_.insert(h.address);
            add_seed(h.address, SeedHint);
            program_.hints_used.push_back({k, std::format("{}: calls to 0x{:x} end the flow", h.module, h.address)});
        } else if (h.kind == "data") {
            const u64 size = h.number("size").value_or(4);
            if (size == 0 || size % 4 || size > text_size_ - h.address) fail("hint at line {}: invalid data extent", h.line);
            for (u64 at = h.address; at < h.address + size && at < text_size_; at += 4) hinted_data_[at] = h.get("reason");
        }
    }
}

void ModuleAnalyzer::collect_seeds() {
    const LinkedModule& m = module();
    const ModuleInfo& info = m.info;
    for (const Fde& f : fdes_) add_seed(f.start, SeedFde);
    for (const ElfSymbol& s : info.symbols) {
        if (!s.has_image_offset() || s.name.empty() || s.value >= text_size_ || s.bind == 0) continue;
        if (s.type == 1 || s.type == 3 || s.type == 4 || s.type == 6) continue;  // object, section, file, tls
        if (s.value % 4 != 0) {
            report_issue(program_.other, "exported function address is not 4-byte aligned", s.value, s.name);
            continue;
        }
        add_seed(s.value, SeedExport);
    }
    if (const auto it = info.dynamic_tags.find("DT_INIT"); it != info.dynamic_tags.end() && it->second < text_size_) add_seed(it->second, SeedDtInit);
    if (const auto it = info.dynamic_tags.find("DT_FINI"); it != info.dynamic_tags.end() && it->second < text_size_) add_seed(it->second, SeedDtFini);
    const std::tuple<const char*, const char*, u32> arrays[] = {
        {"DT_INIT_ARRAY", "DT_INIT_ARRAYSZ", SeedInitArray}, {"DT_FINI_ARRAY", "DT_FINI_ARRAYSZ", SeedFiniArray}};
    for (const auto& [array, size, source] : arrays) {
        const auto a = info.dynamic_tags.find(array), n = info.dynamic_tags.find(size);
        if (a == info.dynamic_tags.end() && n == info.dynamic_tags.end()) continue;
        if (a == info.dynamic_tags.end() || n == info.dynamic_tags.end() || n->second % 8)
            fail("{}: invalid {} or {}", m.nso.name, array, size);
        slice(m.nso.image, a->second, n->second);
        for (u64 at = a->second; at < a->second + n->second; at += 8) {
            const u64 value = load<u64>(m.nso.image.data() + at);
            if (value >= m.base && value < m.base + text_size_) add_seed(value - m.base, source);
            else report_issue(program_.other, "init/fini array entry does not point into .text", at, std::format("0x{:x}", value));
        }
    }
    // The module entry is text offset 0 when it holds a branch. NSO modules other than rtld start with
    // the header words {0, MOD0 offset} instead, so main and sdk have none.
    if (const Insn first = decode_at(0); first.op == Op::B) add_seed(static_cast<u64>(first.imm), SeedEntry);
    seed_relocation_targets();
    seed_hints();
    scan_plt_stubs();

    // Exception handlers are entered by the unwinder only.
    for (const u64 pad : info.unwind.landing_pads) {
        const Fde* fde = fde_containing(pad);
        if (!fde || pad % 4 != 0) {
            report_issue(program_.other, "exception handler outside every FDE or misaligned", pad);
            continue;
        }
        if (pad == fde->start) {
            add_seed(pad, SeedLandingPad);
            continue;
        }
        AddressTaken rec;
        rec.target = pad;
        rec.site = fde->start;
        rec.source = SeedLandingPad;
        rec.function = fde->start;
        rec.note = "exception handler";
        candidates_.push_back(std::move(rec));
        seeds_[pad] |= SeedLandingPad;
        add_inner(fde->start, pad, true);
    }
}

// ---------------------------------------------------------------------------------------
// Descent
// ---------------------------------------------------------------------------------------

void ModuleAnalyzer::descend() {
    // Seeds are taken in address order, so the result does not depend on the order they were found in.
    size_t steps = 0;
    while (!pending_.empty() || !dirty_.empty()) {
        if (++steps % 256 == 0) check_memory();
        const u64 next_pending = pending_.empty() ? ~u64{0} : *pending_.begin();
        const u64 next_dirty = dirty_.empty() ? ~u64{0} : *dirty_.begin();
        if (next_dirty <= next_pending) {
            dirty_.erase(dirty_.begin());
            process_function(next_dirty);
        } else {
            pending_.erase(pending_.begin());
            if (!by_start_.contains(next_pending)) process_function(next_pending);
        }
    }
}

void ModuleAnalyzer::process_function(u64 start) {
    size_t fi = function_index(start);
    if (fi == ~size_t{0}) {
        fi = work_.size();
        by_start_[start] = fi;
        Work w;
        w.start = start;
        if (const Fde* fde = fde_containing(start); fde && fde->start == start) {
            w.has_fde = true;
            w.fde_start = fde->start;
            w.fde_end = fde->start + fde->size;
        }
        w.roots.insert(start);
        w.external.insert(start);
        w.leaders.insert(start);
        work_.push_back(std::move(w));
    }
    for (;;) {
        std::vector<u64> stack;
        Work& w = work_[fi];
        for (const u64 r : inner_[start]) {
            if (w.roots.insert(r).second) {
                w.leaders.insert(r);
                stack.push_back(r);
            }
            if (inner_external_.contains(r) && w.external.insert(r).second) w.flow_valid = false;
        }
        if (!w.explored) {
            stack.push_back(start);
            w.explored = true;
        }
        if (stack.empty()) break;
        explore(fi, std::move(stack));
        settle(fi);
    }
}

void ModuleAnalyzer::settle(size_t fi) {
    for (;;) {
        std::vector<u64> sites;
        sites.swap(work_[fi].br_sites);
        for (const u64 site : sites)
            if (work_[fi].done_br.insert(site).second) classify_br(fi, site);
        if (fresh_.empty()) break;
        std::vector<u64> roots;
        roots.swap(fresh_);
        explore(fi, std::move(roots));
    }
    for (const u64 site : work_[fi].blr_sites)
        if (work_[fi].done_blr.insert(site).second) classify_blr(fi, site);
    // The propagation tables are only needed while indirect sites are classified.
    Work& w = work_[fi];
    w.flow_valid = false;
    std::vector<Block>().swap(w.flow_blocks);
    std::vector<ConstState>().swap(w.flow_in);
    std::vector<u8>().swap(w.flow_seen);
}

void ModuleAnalyzer::check_memory() const {
    const MemoryUse use = memory_use();
    if (use.private_bytes > kMemoryHardLimit)
        fail("the analysis of {} passed the memory limit: {} private bytes in use (budget {}, hard limit {})", module().nso.name,
             format_size(use.private_bytes), format_size(kMemoryBudget), format_size(kMemoryHardLimit));
}

void ModuleAnalyzer::explore(size_t fi, std::vector<u64> stack) {
    work_[fi].flow_valid = false;
    std::sort(stack.begin(), stack.end(), std::greater<>());  // the lowest address comes off first
    while (!stack.empty()) {
        const u64 at = stack.back();
        stack.pop_back();
        follow(fi, at, stack);
    }
}

// One straight run of instructions starting at `at`, ending at a branch, a return or a join with code already visited.
void ModuleAnalyzer::follow(size_t fi, u64 at, std::vector<u64>& stack) {
    Work& w = work_[fi];
    const u32 me = static_cast<u32>(fi) + 1;
    AddressRegs regs;
    bool after_call = false;
    const u64 run_start = at;
    auto flow = [&](u64 where, Term term, u64 target = 0) { w.flows[where] = {term, target, -1}; };
    // The run stops before `at` for a reason that belongs to the instruction preceding it, if this run has one.
    auto stop_before = [&](Term term) {
        if (at != run_start) flow(at - 4, term);
    };
    // Is a direct branch target part of this function?
    auto internal = [&](u64 target) {
        if (w.has_fde) return target >= w.fde_start && target < w.fde_end;
        if (target >= text_size_ || target < w.start) return false;
        if (w.roots.contains(target)) return true;
        if (known_function_start(target)) return false;
        const u32 other = owner_[target / 4];
        return other == 0 || other == me;
    };
    // A direct branch out of the function: the target becomes a seed (or an inner entry of another function).
    auto leave = [&](u64 site, u64 target, u32 source) {
        if (target >= text_size_) {
            report_issue(program_.other, "branch target outside .text", site, std::format("target 0x{:x}", target));
            return;
        }
        note_target(target, site, source);
        if (source == SeedTailCall) {
            if (const Fde* fde = fde_containing(target); fde && fde->start != target)
                report_issue(program_.fde_disagreements, "branch into the middle of another function", site,
                             std::format("from function 0x{:x} to 0x{:x} inside function 0x{:x}", w.start, target, fde->start));
        }
    };
    auto jump = [&](u64 site, u64 target) {
        if (internal(target)) {
            flow(site, Term::Jump, target);
            w.leaders.insert(target);
            stack.push_back(target);
        } else {
            flow(site, Term::TailCall, target);
            ++w.tail_calls;
            leave(site, target, SeedTailCall);
        }
    };

    for (;; at += 4) {
        if (at >= text_size_) {
            report_issue(program_.fde_disagreements, "reachable code runs off the end of .text", at - 4);
            return;
        }
        if (w.has_fde && at >= w.fde_end) {
            if (after_call) {
                stop_before(Term::NoReturnCall);
            } else if (at != run_start) {
                report_issue(program_.fde_disagreements, "reachable code falls through the end of its FDE range", at - 4,
                             std::format("function 0x{:x}, range ends 0x{:x}", w.start, w.fde_end));
                stop_before(Term::Boundary);
            }
            return;
        }
        const u32 owner = owner_[at / 4];
        if (owner == me) {
            w.leaders.insert(at);
            return;
        }
        if (owner != 0) {
            const Work& other = work_[owner - 1];
            if (other.start != at)
                report_issue(program_.fde_disagreements, "control runs into the middle of another function", at,
                             std::format("function 0x{:x} enters function 0x{:x}", w.start, other.start));
            stop_before(after_call ? Term::NoReturnCall : Term::Boundary);
            return;
        }
        if (!w.has_fde && at != w.start && !w.roots.contains(at) && known_function_start(at)) {
            stop_before(after_call ? Term::NoReturnCall : Term::Boundary);  // the next function begins here
            return;
        }
        const u32 word = word_at(at);
        const Insn insn = a64::decode(word);
        if (!insn.valid()) {
            if (trap_words_.contains(word)) {  // a hinted trap word: reached code that raises an undefined-instruction exception
                owner_[at / 4] = me;
                w.visited.push_back(at);
                trap_sites_.push_back(at);
                flow(at, Term::Trap);
                return;
            }
            report_issue(program_.reachable_undecodable, after_call ? "reached after a call" : "reached by flow", at,
                         std::format("function 0x{:x}", w.start));
            stop_before(Term::Boundary);
            return;
        }
        owner_[at / 4] = me;
        w.visited.push_back(at);
        after_call = false;
        if (insn.unpredictable) report_issue(program_.reachable_unpredictable, std::string(a64::mnemonic(insn)), at);
        if (insn.feature == a64::Feature::Lse) {
            report_issue(program_.reachable_lse, std::string(a64::mnemonic(insn)), at);
            lse_sites_.push_back(at);
        }

        // Literals read from .text, and addresses of .text built with ADR or ADRP + ADD.
        if ((insn.op == Op::Ldr || insn.op == Op::Prfm) && insn.addr == a64::AddrMode::Literal) {
            const u64 target = at + static_cast<u64>(insn.imm);
            if (target < text_size_) text_refs_.push_back({target, insn.op == Op::Prfm ? 4u : std::max<u32>(insn.access, 4)});
        }
        if (insn.op == Op::Adr || insn.op == Op::Adrp) {
            const u64 target = insn.op == Op::Adrp ? (at & ~u64{0xFFF}) + static_cast<u64>(insn.imm) : at + static_cast<u64>(insn.imm);
            if (insn.rd.is_gpr() && insn.rd.num < 31) regs.set(insn.rd.num, target);
            if (insn.op == Op::Adr && target < text_size_) {
                note_target(target, at, SeedAddrAdr);
            }
        } else if (insn.op == Op::Add && insn.form == a64::Form::Imm && !insn.setflags && insn.rn.wide() && insn.rd.wide() &&
                   insn.rn.num < 31 && insn.rd.num < 31 && regs.has(insn.rn.num)) {
            const u64 target = regs.value[insn.rn.num] + static_cast<u64>(insn.imm);
            if (target < text_size_) {
                note_target(target, at, SeedAddrAdr);
            }
            regs.set(insn.rd.num, target);
        } else {
            regs.known &= ~gpr_writes(insn);
        }

        const u64 target = at + static_cast<u64>(insn.imm);
        switch (insn.op) {
            case Op::B:
                jump(at, target);
                return;
            case Op::BCond:
                if (insn.cond == a64::Cond::Al || insn.cond == a64::Cond::Nv) {
                    jump(at, target);
                    return;
                }
                [[fallthrough]];
            case Op::Cbz: case Op::Cbnz: case Op::Tbz: case Op::Tbnz:
                if (internal(target)) {
                    flow(at, Term::Branch, target);
                    w.leaders.insert(target);
                    stack.push_back(target);
                } else {
                    flow(at, Term::CondTailCall, target);
                    ++w.tail_calls;
                    leave(at, target, SeedTailCall);
                }
                w.leaders.insert(at + 4);
                break;
            case Op::Bl:
                if (insn.imm == 8 && at + 8 < text_size_ && !decode_at(at + 4).valid()) {
                    // `bl .+8` followed by a data word: the get-pc idiom. x30 points at the word, which the code
                    // at at+8 reads; control continues there inside this function.
                    text_refs_.push_back({at + 4, 4});
                    getpc_words_.insert(at + 4);
                    flow(at, Term::Jump, at + 8);
                    w.leaders.insert(at + 8);
                    at += 4;
                    break;
                }
                ++w.calls;
                leave(at, target, SeedBl);
                if (noreturn_.contains(target)) {
                    flow(at, Term::NoReturnCall);
                    return;
                }
                after_call = true;
                regs.known &= ~kCallerSaved;
                break;
            case Op::Blr:
                ++w.indirect_calls;
                w.blr_sites.push_back(at);
                after_call = true;
                regs.known &= ~kCallerSaved;
                break;
            case Op::Br:
                w.br_sites.push_back(at);
                flow(at, Term::Unresolved);
                return;
            case Op::Ret: case Op::Eret: case Op::Drps:
                flow(at, Term::Return);
                return;
            case Op::Brk: case Op::Hlt: case Op::Udf: case Op::Dcps1: case Op::Dcps2: case Op::Dcps3:
                flow(at, Term::Trap);
                return;
            default:
                break;
        }
    }
}

// ---------------------------------------------------------------------------------------
// Functions and blocks
// ---------------------------------------------------------------------------------------

// The blocks of the code found so far: a block ends at an instruction that transfers control, before a block
// leader, and where the reached instructions are not contiguous.
std::vector<Block> ModuleAnalyzer::build_blocks(Work& w) const {
    if (!std::is_sorted(w.visited.begin(), w.visited.end())) std::sort(w.visited.begin(), w.visited.end());
    std::vector<Block> blocks;
    Block block;
    bool open = false;
    auto close = [&](u64 last, Term term, u64 target, s32 table) {
        block.end = last + 4;
        block.term = term;
        block.target = target;
        block.table = table;
        blocks.push_back(block);
        open = false;
    };
    for (size_t k = 0; k < w.visited.size(); ++k) {
        const u64 at = w.visited[k];
        if (open && (at != w.visited[k - 1] + 4 || w.leaders.contains(at))) close(w.visited[k - 1], Term::Fall, 0, -1);
        if (!open) {
            block = Block{};
            block.start = at;
            open = true;
        }
        if (const auto it = w.flows.find(at); it != w.flows.end()) close(at, it->second.term, it->second.target, it->second.table);
    }
    if (open) close(w.visited.back(), Term::Fall, 0, -1);
    return blocks;
}

void ModuleAnalyzer::finalize_functions() {
    // Jump tables and indirect sites in address order. Flows and blocks name tables by index, so remap them.
    {
        std::vector<size_t> order(out_.jump_tables.size());
        std::iota(order.begin(), order.end(), size_t{0});
        std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return out_.jump_tables[a].branch < out_.jump_tables[b].branch; });
        std::vector<s32> remap(order.size());
        std::vector<JumpTable> sorted;
        sorted.reserve(order.size());
        for (size_t k = 0; k < order.size(); ++k) {
            remap[order[k]] = static_cast<s32>(k);
            sorted.push_back(std::move(out_.jump_tables[order[k]]));
        }
        out_.jump_tables = std::move(sorted);
        for (Work& w : work_) {
            for (auto& entry : w.flows)
                if (entry.second.table >= 0) entry.second.table = remap[static_cast<size_t>(entry.second.table)];
            for (s32& t : w.tables) t = remap[static_cast<size_t>(t)];
        }
        for (IndirectSite& site : out_.sites)
            if (site.table >= 0) site.table = remap[static_cast<size_t>(site.table)];
        std::stable_sort(out_.sites.begin(), out_.sites.end(), [](const IndirectSite& a, const IndirectSite& b) { return a.address < b.address; });
    }
    out_.functions.reserve(work_.size());
    for (const auto& [start, fi] : by_start_) {
        Work& w = work_[fi];
        Function f;
        f.start = w.start;
        f.has_fde = w.has_fde;
        f.fde_start = w.fde_start;
        f.fde_end = w.fde_end;
        f.sources = seeds_[start];
        if (w.has_fde) f.sources |= SeedFde;
        f.plt_stub = w.plt_stub;
        f.calls = w.calls;
        f.tail_calls = w.tail_calls;
        f.indirect_calls = w.indirect_calls;
        f.indirect_jumps = w.indirect_jumps;
        f.jump_tables = static_cast<u32>(w.tables.size());
        f.code_words = w.visited.size();
        f.end = w.has_fde ? w.fde_end : (w.visited.empty() ? start : *std::max_element(w.visited.begin(), w.visited.end()) + 4);
        f.blocks = build_blocks(w);
        out_.functions.push_back(std::move(f));
    }
    work_.clear();
    work_.shrink_to_fit();
}

}  // namespace ttyd::analysis
