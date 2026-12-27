// The function frame of the C++ emitter: decoding the blocks, flag liveness, labels, calls, branches, the
// switch for jump tables, and the assembly of the final text with its register save and load macros.

#include <algorithm>
#include <bit>

#include "recompiler/disasm.h"
#include "recompiler/emit_internal.h"
#include "cpu/patch_points.h"

namespace ttyd::emit {

using a64::Cond;
using a64::Form;

// ---------------------------------------------------------------------------------------------------------
// Stats and Program
// ---------------------------------------------------------------------------------------------------------

void Stats::add_stop(const std::string& reason, const std::string& where) {
    ++stops[reason];
    auto& ex = stop_examples[reason];
    if (ex.size() < 5) ex.push_back(where);
}

void Stats::add_unsupported(const std::string& key, const std::string& where) {
    ++unsupported[key];
    if (unsupported_examples.size() < 40) unsupported_examples.push_back(where);
}

Program::Program(const ProgramAnalysis& a, std::set<u32> trap_words, const std::set<std::string>& native) : analysis(a), trap_words_(std::move(trap_words)) {
    symbols_.resize(a.modules.size());
    native_.resize(a.modules.size());
    for (size_t m = 0; m < a.modules.size(); ++m) {
        if (!a.modules[m].analyzed) continue;
        const LinkedModule& lm = *a.modules[m].module;
        for (const ElfSymbol& s : lm.info.symbols) {
            if (!s.has_image_offset() || s.name.empty() || s.value >= lm.text_size() || s.bind == 0) continue;
            if (s.type == 1 || s.type == 3 || s.type == 4 || s.type == 6) continue;
            symbols_[m][s.value].push_back(s.name);  // the first name in table order labels the function; all of them are kept
        }
    }
    // Registered natives: the first module (in load order) that defines the symbol holds the replaced function, as in rtld's lookup.
    std::set<std::string> found;
    for (size_t m = 0; m < a.modules.size(); ++m)
        for (const auto& [offset, names] : symbols_[m])
            for (const std::string& name : names)
                if (native.contains(name) && !found.contains(name)) {
                    found.insert(name);
                    native_[m].emplace(offset, name);
                }
    // Each import slot for a registered symbol must call its native implementation.
    std::set<std::string> imports;
    for (const Binding& b : a.program->bindings) imports.insert(b.symbol);
    for (const std::string& name : native) {
        if (imports.contains(name)) native_imports_.insert(name);
        else if (!found.contains(name)) fail("the native binding {} matches no function exported by main or sdk and no import of the program", name);
    }
}

const std::string& Program::native_function(size_t module, u64 offset) const {
    static const std::string none;
    const auto it = native_[module].find(offset);
    return it == native_[module].end() ? none : it->second;
}

std::string Program::fn_name(size_t module, u64 offset) const { return std::format("{}_{:08x}", module_name(module), offset); }
std::string Program::binding_name(u64 index) { return std::format("bnd_{:04d}", index); }

const std::string& Program::symbol(size_t module, u64 offset) const {
    const auto it = symbols_[module].find(offset);
    return it == symbols_[module].end() ? empty_ : it->second.front();
}

const std::vector<std::string>& Program::symbol_names(size_t module, u64 offset) const {
    static const std::vector<std::string> none;
    const auto it = symbols_[module].find(offset);
    return it == symbols_[module].end() ? none : it->second;
}

const IndirectSite* Program::site(size_t module, u64 address) const {
    const auto& sites = analysis.modules[module].sites;
    const auto it = std::lower_bound(sites.begin(), sites.end(), address, [](const IndirectSite& s, u64 v) { return s.address < v; });
    return it != sites.end() && it->address == address ? &*it : nullptr;
}

const PltStub* Program::stub(size_t module, u64 offset) const {
    const auto& stubs = analysis.modules[module].plt_stubs;
    const auto it = std::lower_bound(stubs.begin(), stubs.end(), offset, [](const PltStub& s, u64 v) { return s.address < v; });
    return it != stubs.end() && it->address == offset ? &*it : nullptr;
}

u32 Program::word(size_t module, u64 offset) const { return load<u32>(analysis.modules[module].module->nso.image.data() + offset); }

Target Program::resolve(u64 address) const {
    if (auto it = redirects.find(address); it != redirects.end()) return it->second;
    Target t;
    u64 at = address;
    std::set<u64> visited_stubs;
    for (;;) {
        t.address = at;
        if (at == 0) {
            t.kind = Target::Kind::Null;
            return t;
        }
        if (const Binding* b = analysis.program->binding_at(at)) {
            t.kind = Target::Kind::Binding;
            t.name = native_import(b->symbol) ? native_name(b->symbol) : binding_name(b->index);
            t.text = b->symbol;
            return t;
        }
        for (size_t m = 0; m < analysis.modules.size(); ++m) {
            if (!analysis.modules[m].analyzed) continue;
            const LinkedModule& lm = *analysis.modules[m].module;
            if (at < lm.base || at >= lm.base + lm.text_size()) continue;
            const u64 off = at - lm.base;
            const Function* f = analysis.modules[m].function_starting(off);
            if (!f) {
                t.kind = Target::Kind::NotAnEntry;
                t.text = std::format("{} 0x{:08x} is not a function entry", module_name(m), off);
                return t;
            }
            if (f->plt_stub) {
                const PltStub* s = stub(m, off);
                if (!s || !visited_stubs.insert(at).second) {
                    t.text = s ? "PLT stub cycle" : "missing PLT stub";
                    return t;
                }
                t.via_stub = true;
                t.stub_slot = lm.base + s->got_slot;
                t.stub_target = s->target;
                if (s->target_kind == PltStub::Target::Null) {
                    t.kind = Target::Kind::Null;
                    t.address = 0;
                    t.text = s->symbol;
                    return t;
                }
                if (s->target_kind == PltStub::Target::Other) {
                    t.kind = Target::Kind::NotAnEntry;
                    t.address = s->target;
                    t.text = std::format("PLT stub {} 0x{:08x} points at 0x{:x}, which is neither a function nor a binding", module_name(m), off, s->target);
                    return t;
                }
                at = s->target;  // follow the stub to its function or binding
                goto next;
            }
            if (const std::string& native = native_function(m, off); !native.empty()) {
                t.module = static_cast<int>(m);
                t.offset = off;
                t.kind = Target::Kind::Binding;  // native code stands in for the function
                t.name = native_name(native);
                t.text = native;
                return t;
            }
            t.kind = Target::Kind::Function;
            t.name = fn_name(m, off);
            t.module = static_cast<int>(m);
            t.offset = off;
            return t;
        }
        t.kind = Target::Kind::NotAnEntry;
        t.text = std::format("0x{:x} is outside translated code", at);
        return t;
    next:;
    }
}

// ---------------------------------------------------------------------------------------------------------
// FunctionEmitter: frame
// ---------------------------------------------------------------------------------------------------------

FunctionEmitter::FunctionEmitter(const Program& program, size_t module, const Function& function, Stats& stats, bool compact)
    : program_(program), module_(module), function_(function), stats_(stats), compact_(compact), base_(program.base(module)), name_(program.fn_name(module, function.start)) {}

void FunctionEmitter::line(const std::string& text) {
    body_ += "    ";
    body_ += text;
    body_ += '\n';
}

namespace {

u8 cond_mask(Cond c) {
    switch (c) {
        case Cond::Eq: case Cond::Ne: return kZ;
        case Cond::Hs: case Cond::Lo: return kC;
        case Cond::Mi: case Cond::Pl: return kN;
        case Cond::Vs: case Cond::Vc: return kV;
        case Cond::Hi: case Cond::Ls: return kC | kZ;
        case Cond::Ge: case Cond::Lt: return kN | kV;
        case Cond::Gt: case Cond::Le: return kN | kZ | kV;
        case Cond::Al: case Cond::Nv: return 0;
    }
    return 0;
}

constexpr u16 kSysNzcv = (1u << 14) | (3u << 11) | (4u << 7) | (2u << 3) | 0;


}  // namespace

void FunctionEmitter::decode_blocks() {
    for (const Block& b : function_.blocks) {
        Blk blk;
        blk.first = insts_.size();
        blk.start = b.start;
        blk.end = b.end;
        blk.term = b.term;
        for (u64 off = b.start; off < b.end; off += 4) {
            Inst in;
            in.off = off;
            if (!test_mode_)
                for (u32 p = 0; p < kPatchPointCount; ++p)
                    if (kPatchPoints[p].offset == off && program_.module_name(module_) == kPatchPoints[p].module) in.patch = static_cast<int>(p);
            const u32 word = program_.word(module_, off);
            in.insn = a64::decode(word);
            if (!in.insn.valid()) {
                if (!program_.is_trap_word(word))
                    fail("{} 0x{:08x}: the analysis reached the undecodable word 0x{:08x}", program_.module_name(module_), off, word);
                in.trap_word = true;
            }
            insts_.push_back(in);
        }
        blk.count = insts_.size() - blk.first;
        block_of_[blk.start] = blocks_.size();
        blocks_.push_back(std::move(blk));
    }
}

// Flow of one instruction: where it can go inside the function, whether it falls through, and whether it
// saves registers to leave or to call.
void FunctionEmitter::classify_flow() {
    for (Blk& blk : blocks_) {
        for (size_t k = 0; k < blk.count; ++k) {
            Inst& in = insts_[blk.first + k];
            const Insn& i = in.insn;
            const bool last = k + 1 == blk.count;
            std::vector<u64> targets;
            bool falls = true;
            auto internal_target = [&](u64 t) {
                if (is_block_start(t)) {
                    targets.push_back(t);
                    labels_.insert(t);
                } else {
                    blk.exits = true;
                }
            };
            if (in.trap_word) {
                in.exit = true;
                falls = false;
            } else {
                switch (i.op) {
                    case Op::B:
                        internal_target(in.off + static_cast<u64>(i.imm));
                        in.exit = !targets.empty() ? false : true;
                        falls = false;
                        break;
                    case Op::BCond:
                    case Op::Cbz: case Op::Cbnz: case Op::Tbz: case Op::Tbnz: {
                        const u64 t = in.off + static_cast<u64>(i.imm);
                        if (i.op == Op::BCond && (i.cond == Cond::Al || i.cond == Cond::Nv)) {
                            internal_target(t);
                            in.exit = targets.empty();
                            falls = false;
                        } else {
                            internal_target(t);
                            // A conditional exit saves only on the taken path; the flags are read there too.
                            in.exit = false;
                            if (targets.empty()) blk.exits = true;
                        }
                        break;
                    }
                    case Op::Bl:
                        if (is_getpc(in)) {
                            internal_target(in.off + 8);  // the get-pc idiom: x30 points at the data word
                            falls = false;
                        } else {
                            in.call = true;
                        }
                        break;
                    case Op::Blr: case Op::Svc:
                        in.call = true;
                        break;
                    case Op::Br:
                        in.exit = true;
                        falls = false;
                        if (const IndirectSite* s = program_.site(module_, in.off); s && s->cls == static_cast<u8>(BrClass::TailCall) && is_block_start(s->target - base_))
                            internal_target(s->target - base_);
                        if (const IndirectSite* s = program_.site(module_, in.off); s && s->cls == static_cast<u8>(BrClass::JumpTable) && s->table >= 0) {
                            const JumpTable& jt = program_.analysis.modules[module_].jump_tables[static_cast<size_t>(s->table)];
                            for (const u64 t : jt.targets) {
                                if (is_block_start(t)) {
                                    targets.push_back(t);
                                    labels_.insert(t);
                                }
                            }
                        }
                        break;
                    case Op::Ret: case Op::Eret: case Op::Drps: case Op::Brk: case Op::Hlt: case Op::Udf: case Op::Dcps1: case Op::Dcps2:
                    case Op::Dcps3: case Op::Hvc: case Op::Smc:
                        in.exit = true;
                        falls = false;
                        break;
                    default:
                        break;
                }
            }
            if (in.patch >= 0) {
                const auto& point = kPatchPoints[in.patch];
                if (point.branch_target) {
                    if (point.replace_function || point.branch_target <= in.off || !is_block_start(point.branch_target))
                        fail("patch point {} needs a forward target block in the same function", point.name);
                    internal_target(point.branch_target);
                }
            }
            // flag use and definition
            switch (i.op) {
                case Op::BCond: case Op::Csel: case Op::Csinc: case Op::Csinv: case Op::Csneg: case Op::Fcsel:
                    in.flag_use = cond_mask(i.cond);
                    break;
                case Op::Ccmp: case Op::Ccmn: case Op::Fccmp: case Op::Fccmpe:
                    in.flag_use = cond_mask(i.cond);
                    in.flag_def = kAllFlags;
                    break;
                case Op::Adc: case Op::Sbc:
                    if (i.rd.is_gpr()) in.flag_use = kC;
                    if (i.setflags) in.flag_def = kAllFlags;
                    break;
                case Op::Add: case Op::Sub: case Op::And: case Op::Bic:
                    if (i.setflags && i.rd.is_gpr()) in.flag_def = kAllFlags;
                    break;
                case Op::Fcmp: case Op::Fcmpe:
                    in.flag_def = kAllFlags;
                    break;
                case Op::Mrs:
                    if (i.sysreg == kSysNzcv) in.flag_use = kAllFlags;
                    break;
                case Op::Msr:
                    if (i.sysreg == kSysNzcv) in.flag_def = kAllFlags;
                    break;
                default:
                    break;
            }
            if (in.flag_def) has_flag_defs_ = true;
            if (in.flag_use) flags_read_ |= in.flag_use;
            // successors
            if (last) {
                for (const u64 t : targets) blk.succ.push_back(block_of_.at(t));
                if (falls) {
                    const size_t self = static_cast<size_t>(&blk - blocks_.data());
                    if (self + 1 < blocks_.size() && blocks_[self + 1].start == blk.end) blk.succ.push_back(self + 1);
                    else blk.exits = true;  // runs into the next function or off the known code
                }
                if (in.exit || (i.op == Op::Br)) blk.exits = true;
            } else if (!targets.empty()) {
                // A branch in the middle of a block cannot happen (a block ends at every transfer), except the
                // get-pc idiom handled above.
                for (const u64 t : targets) blk.succ.push_back(block_of_.at(t));
            }
        }
    }
}

// Backward liveness of the four flag bits over the function. A flag a later instruction never reads is not
// computed. Exits (return, tail call, stop, indirect jump) and calls save the flags, so they read all four when the
// function defines flags at all.
void FunctionEmitter::compute_liveness() {
    const u8 exit_mask = has_flag_defs_ ? kAllFlags : 0;
    std::vector<u8> live_in(blocks_.size(), 0);
    bool changed = true;
    while (changed) {
        changed = false;
        for (size_t b = blocks_.size(); b-- > 0;) {
            Blk& blk = blocks_[b];
            u8 live = 0;
            for (const size_t s : blk.succ) live |= live_in[s];
            if (blk.exits) live |= exit_mask;
            for (size_t k = blk.count; k-- > 0;) {
                Inst& in = insts_[blk.first + k];
                in.need = live;
                if (in.exit || in.call) live = static_cast<u8>(exit_mask | in.flag_use);
                else live = static_cast<u8>((live & ~in.flag_def) | in.flag_use);
                if (!in.exit && !in.call) {
                    // A conditional branch that leaves the function saves on the taken path.
                    const Op op = in.insn.op;
                    const bool conditional_branch = op == Op::BCond || op == Op::Cbz || op == Op::Cbnz || op == Op::Tbz || op == Op::Tbnz;
                    if (conditional_branch && !is_block_start(in.off + static_cast<u64>(in.insn.imm))) live |= exit_mask;
                }
                if (in.patch >= 0 || in.insn.unpredictable) live |= exit_mask;
                if (!inline_hooks_.empty() && inline_hooks_.contains(in.off)) live |= exit_mask;
            }
            if (live != blk.live_in) {
                blk.live_in = live;
                live_in[b] = live;
                changed = true;
            }
        }
    }
}

// `bl .+8` followed by a data word: the get-pc idiom (x30 points at the word, control continues after it).
bool FunctionEmitter::is_getpc(const Inst& in) const {
    return in.insn.op == Op::Bl && in.insn.imm == 8 && is_block_start(in.off + 8) && !a64::decode(program_.word(module_, in.off + 4)).valid();
}

// Only handlers with access to the guest registers need the save and reload around the call.
void FunctionEmitter::emit_patch_point(const Inst& in) {
    if (in.patch >= 0) {
        const u32 i = static_cast<u32>(in.patch);
        if (kPatchPoints[i].branch_target) {
            // The predicate cannot access guest state, so all registers stay live.
            emit_goto(in, kPatchPoints[i].branch_target, std::format("guest_try_patch_point(c, {}u)", i));
        } else if (kPatchPoints[i].replace_function) {
            if (in.off != function_.start) fail("patch point {} must be at a function entry", kPatchPoints[i].name);
            line(std::format("G_SAVE; if (guest_try_patch_point(c, {}u)) return; G_LOAD;  // {}", i, kPatchPoints[i].name));
        } else {
            line(std::format("G_SAVE; guest_patch_point(c, {}u); G_LOAD;  // patch point {}", i, kPatchPoints[i].name));
        }
        patch_points_.push_back(i);
    }
}

void FunctionEmitter::emit_blocks() {
    for (size_t b = 0; b < blocks_.size(); ++b) {
        const Blk& blk = blocks_[b];
        if (labels_.contains(blk.start)) body_ += std::format("{}:;\n", lbl(blk.start));
        for (size_t k = 0; k < blk.count; ++k) {
            cur_index_ = blk.first + k;
            const Inst& in = insts_[cur_index_];
            if (program_.annotate) {
                const std::string text = in.trap_word ? std::format(".word 0x{:08x} (trap)", in.insn.word) : a64::to_string(in.insn);
                body_ += std::format("    // {:08x} {}\n", in.off, text);
            }
            emit_patch_point(in);
            if (!inline_hooks_.empty()) {
                if (auto it = inline_hooks_.find(in.off); it != inline_hooks_.end()) {
                    // The trampoline saves LR in the last GPR slot. InlineFloatCtx
                    // additionally places q0..q31 immediately below InlineCtx.
                    const auto& hook = it->second;
                    externs_.insert(hook.callback);
                    line("G_SAVE; { Context hook = c; hook.sp -= 256; auto* gpr = reinterpret_cast<void*>(hook.sp);");
                    line("std::memcpy(gpr, c.x, sizeof(c.x));");
                    if (hook.floats) line("hook.sp -= sizeof(c.v); auto* fp = reinterpret_cast<void*>(hook.sp); std::memcpy(fp, c.v, sizeof(c.v));");
                    line("hook.x[0] = hook.sp; " + hook.callback + "(hook);");
                    if (hook.floats) line("std::memcpy(c.v, fp, sizeof(c.v));");
                    line("std::memcpy(c.x, gpr, sizeof(c.x)); } G_LOAD;");
                    inline_hooks_.erase(it);
                }
            }
            emit_insn(in);
        }
        emit_block_end(b);
    }
}

void FunctionEmitter::emit_block_end(size_t b) {
    if (test_mode_) return;  // a test function is one instruction; it saves and returns after it
    const Blk& blk = blocks_[b];
    const Inst& last = insts_[blk.first + blk.count - 1];
    if (ends_flow_) return;
    cur_ = &last;
    const bool noreturn_call = last.insn.op == Op::Bl && blk.term == Term::NoReturnCall;
    if (noreturn_call) {
        emit_stop(last, "NoReturnReturned", pc_lit(last), "0", "a callee treated as noreturn returned");
        return;
    }
    if (b + 1 < blocks_.size() && blocks_[b + 1].start == blk.end) return;  // falls into the next block
    // Runs off the end of the known code: into the next function, or nowhere.
    const Target t = program_.resolve(abs(blk.end));
    if ((t.kind == Target::Kind::Function || t.kind == Target::Kind::Binding) && function_.end == blk.end) {
        emit_tail(last, abs(blk.end), "");
    } else {
        emit_stop(last, "FlowOffEnd", pc_lit(last), "0", "execution ran off the end of the known code");
    }
}


// The statements that leave in the context what a PLT stub on the way would have left in x16 and x17 (after G_SAVE, so
// they win over a stale local; a function that uses the registers itself reloads them after the call).
std::string FunctionEmitter::stub_marks(const Target& t) const {
    return t.via_stub ? std::format("c.x[16] = 0x{:x}ull; c.x[17] = 0x{:x}ull; ", t.stub_slot, t.stub_target) : std::string();
}

void FunctionEmitter::emit_stop(const Inst& in, const char* reason, const std::string& address, const std::string& arg, const std::string& text, bool save) {
    (void)in;
    std::string quoted;
    for (const char ch : text) {
        if (ch == '"' || ch == '\\') quoted += '\\';
        quoted += ch;
    }
    line(std::format("{{ {}guest_stop(c, StopReason::{}, {}, {}{}); }}", save ? "G_SAVE; " : "", reason, address, arg, text.empty() ? "" : std::format(", \"{}\"", quoted)));
    stats_.add_stop(reason, std::format("{} 0x{:08x}", program_.module_name(module_), cur_ ? cur_->off : 0));
    ends_flow_ = true;
}

void FunctionEmitter::emit_goto(const Inst& in, u64 target_off, const std::string& cond) {
    const bool back = target_off <= in.off;
    if (cond.empty()) line(std::format("{}goto {};", back ? "cbar(); " : "", lbl(target_off)));
    else if (back) line(std::format("if ({}) {{ cbar(); goto {}; }}", cond, lbl(target_off)));
    else line(std::format("if ({}) goto {};", cond, lbl(target_off)));
}

// A tail call to guest address `target_abs`, under `cond` when it is not empty.
void FunctionEmitter::emit_tail(const Inst& in, u64 target_abs, const std::string& cond) {
    const Target t = program_.resolve(target_abs);
    const std::string head = cond.empty() ? "" : std::format("if ({}) ", cond);
    switch (t.kind) {
        case Target::Kind::Function:
        case Target::Kind::Binding:
            externs_.insert(t.name);
            line(std::format("{}{{ G_SAVE; {}[[clang::musttail]] return {}(c); }}", head, stub_marks(t), t.name));
            ++stats_.tail_calls;
            if (t.kind == Target::Kind::Binding) ++stats_.binding_calls;
            break;
        case Target::Kind::Null:
            line(std::format("{}{{ G_SAVE; {}guest_stop(c, StopReason::NullCall, {}, 0, \"{}\"); }}", head, stub_marks(t), pc_lit(in), t.text));
            stats_.add_stop("NullCall", std::format("{} 0x{:08x}", program_.module_name(module_), in.off));
            break;
        case Target::Kind::NotAnEntry:
            line(std::format("{}{{ G_SAVE; {}guest_stop(c, StopReason::NotAnEntry, {}, 0x{:x}ull, \"{}\"); }}", head, stub_marks(t), pc_lit(in), t.address, t.text));
            stats_.add_stop("NotAnEntry", std::format("{} 0x{:08x}", program_.module_name(module_), in.off));
            break;
    }
    if (cond.empty()) ends_flow_ = true;
}

void FunctionEmitter::emit_call(const Inst& in, const Target& t) {
    const std::string ret = pc_lit(in, 4);
    x_written_ |= 1u << 30;
    switch (t.kind) {
        case Target::Kind::Function:
        case Target::Kind::Binding:
            externs_.insert(t.name);
            x_read_ |= 1u << 30;  // loaded on entry like every register that is written
            line(std::format("{} = {}; G_SAVE; {}{}(c); G_LOAD;", xreg(30), ret, stub_marks(t), t.name));
            if (t.kind == Target::Kind::Function) ++stats_.direct_calls;
            else ++stats_.binding_calls;
            break;
        case Target::Kind::Null:
            line(std::format("{} = {}; G_SAVE; {}", xreg(30), ret, stub_marks(t)));
            emit_stop(in, "NullCall", pc_lit(in), "0", t.text, false);
            break;
        case Target::Kind::NotAnEntry:
            line(std::format("{} = {}; G_SAVE; {}", xreg(30), ret, stub_marks(t)));
            emit_stop(in, "NotAnEntry", pc_lit(in), std::format("0x{:x}ull", t.address), t.text, false);
            break;
    }
}

void FunctionEmitter::emit_jump_table(const Inst& in, const JumpTable& jt) {
    const std::string target = rd_gpr64(in.insn.rn);
    std::set<u64> distinct(jt.targets.begin(), jt.targets.end());
    std::string text = std::format("switch ({}) {{ ", target);
    for (const u64 t : distinct) {
        if (is_block_start(t)) {
            text += std::format("case 0x{:x}ull: goto {}; ", abs(t), lbl(t));
        } else {
            const Target tt = program_.resolve(abs(t));
            if (tt.kind == Target::Kind::Function || tt.kind == Target::Kind::Binding) {
                externs_.insert(tt.name);
                text += std::format("case 0x{:x}ull: G_SAVE; {}[[clang::musttail]] return {}(c); ", abs(t), stub_marks(tt), tt.name);
            }
        }
    }
    text += std::format("default: G_SAVE; guest_stop(c, StopReason::JumpTableRange, {}, {}); }}", pc_lit(in), target);
    line(text);
    stats_.add_stop("JumpTableRange", std::format("{} 0x{:08x}", program_.module_name(module_), in.off));
    ++stats_.jump_table_switches;
    ends_flow_ = true;
}

void FunctionEmitter::emit_indirect(const Inst& in) {
    const Insn& i = in.insn;
    const IndirectSite* s = program_.site(module_, in.off);
    if (s && s->cls == static_cast<u8>(BrClass::JumpTable) && s->table >= 0) {
        emit_jump_table(in, program_.analysis.modules[module_].jump_tables[static_cast<size_t>(s->table)]);
        return;
    }
    if (s && (s->cls == static_cast<u8>(BrClass::TailCall) || s->cls == static_cast<u8>(BrClass::TailCallGot) || s->cls == static_cast<u8>(BrClass::PltStub)) && s->target != 0) {
        const std::string matches = std::format("{} == 0x{:x}ull", rd_gpr64(i.rn), s->target);
        if (s->cls == static_cast<u8>(BrClass::TailCall) && is_block_start(s->target - base_)) emit_goto(in, s->target - base_, matches);
        else emit_tail(in, s->target, matches);
    }
    // A target loaded at run time: through the dispatch table, as a tail call that does not grow the host stack.
    const std::string target = rd_gpr64(i.rn);
    if (i.op == Op::Ret || i.rn.num == 30) {
        // RET can name any register. A native return is correct only for the original link address.
        // Hand-written routines can also return with BR X30.
        if (!keeps_entry_x30_) ++stats_.checked_return_functions[program_.module_name(module_)];
        keeps_entry_x30_ = true;
        ++stats_.checked_return_sites[program_.module_name(module_)];
        if (stats_.checked_return_examples.size() < 20) stats_.checked_return_examples.push_back(std::format("{} 0x{:08x}", program_.module_name(module_), in.off));
        line(std::format("if ({} == x30_entry) {{ G_SAVE; return; }}", target));
    }
    line(std::format("c.jump_target = {}; c.jump_site = {}; G_SAVE; [[clang::musttail]] return dispatch_jump(c);", target, pc_lit(in)));
    ++stats_.indirect_tail_calls;
    ends_flow_ = true;
}

void FunctionEmitter::emit_branch(const Inst& in) {
    const Insn& i = in.insn;
    const u64 target = in.off + static_cast<u64>(i.imm);
    if (test_mode_) {
        emit_test_branch(in);
        return;
    }
    switch (i.op) {
        case Op::B:
            if (is_block_start(target)) emit_goto(in, target, "");
            else emit_tail(in, abs(target), "");
            ends_flow_ = true;
            break;
        case Op::BCond: case Op::Cbz: case Op::Cbnz: case Op::Tbz: case Op::Tbnz: {
            std::string cond;
            if (i.op == Op::BCond) {
                use_flags(cond_mask(i.cond));
                if (i.cond != Cond::Al && i.cond != Cond::Nv) cond = cond_expr(i.cond);
            } else if (i.op == Op::Cbz || i.op == Op::Cbnz) {
                cond = std::format("{} {} 0", rd_gpr(i.rt), i.op == Op::Cbz ? "==" : "!=");
            } else {
                cond = std::format("(({} >> {}) & 1) {} 0", rd_gpr64(i.rt), i.imm2, i.op == Op::Tbz ? "==" : "!=");
            }
            if (is_block_start(target)) emit_goto(in, target, cond);
            else emit_tail(in, abs(target), cond);
            if (cond.empty()) ends_flow_ = true;
            break;
        }
        case Op::Bl: {
            if (is_getpc(in)) {
                x_written_ |= 1u << 30;
                x_read_ |= 1u << 30;
                line(std::format("{} = {};", xreg(30), pc_lit(in, 4)));
                emit_goto(in, in.off + 8, "");
                ends_flow_ = true;
                ++stats_.getpc_idioms;
                break;
            }
            emit_call(in, program_.resolve(abs(target)));
            break;
        }
        case Op::Blr: {
            x_written_ |= 1u << 30;
            x_read_ |= 1u << 30;
            const std::string t = rd_gpr64(i.rn);
            line(std::format("{{ u64 t = {}; {} = {}; G_SAVE; dispatch_call(c, t, {}); G_LOAD; }}", t, xreg(30), pc_lit(in, 4), pc_lit(in)));
            ++stats_.indirect_calls;
            break;
        }
        case Op::Br: emit_indirect(in); break;
        case Op::Ret:
            emit_indirect(in);
            break;
        default: break;
    }
}

// A branch in a test function (see emit_insn_test): no transfer happens. The address control would continue at goes to
// c.jump_target, and BL and BLR set x30 like the real thing. The conditions are the real emitter's.
void FunctionEmitter::emit_test_branch(const Inst& in) {
    const Insn& i = in.insn;
    const std::string target = std::format("0x{:x}ull", abs(in.off + static_cast<u64>(i.imm)));
    auto set_x30 = [&] {
        x_written_ |= 1u << 30;
        x_read_ |= 1u << 30;
        line(std::format("{} = {};", xreg(30), pc_lit(in, 4)));
    };
    switch (i.op) {
        case Op::B: line(std::format("c.jump_target = {};", target)); break;
        case Op::Bl:
            set_x30();
            line(std::format("c.jump_target = {};", target));
            break;
        case Op::BCond: case Op::Cbz: case Op::Cbnz: case Op::Tbz: case Op::Tbnz: {
            std::string cond = "true";
            if (i.op == Op::BCond) {
                use_flags(cond_mask(i.cond));
                if (i.cond != Cond::Al && i.cond != Cond::Nv) cond = cond_expr(i.cond);
            } else if (i.op == Op::Cbz || i.op == Op::Cbnz) {
                cond = std::format("{} {} 0", rd_gpr(i.rt), i.op == Op::Cbz ? "==" : "!=");
            } else {
                cond = std::format("(({} >> {}) & 1) {} 0", rd_gpr64(i.rt), i.imm2, i.op == Op::Tbz ? "==" : "!=");
            }
            line(std::format("if ({}) c.jump_target = {};", cond, target));
            break;
        }
        case Op::Blr: {
            const std::string t = rd_gpr64(i.rn);
            line(std::format("{{ u64 t = {};", t));
            set_x30();
            line("  c.jump_target = t; }");
            break;
        }
        default:  // Br, Ret
            line(std::format("c.jump_target = {};", rd_gpr64(i.rn)));
            break;
    }
}

// ---------------------------------------------------------------------------------------------------------
// Assembly
// ---------------------------------------------------------------------------------------------------------

std::string FunctionEmitter::assemble() {
    const u32 x_used = x_read_ | x_written_, v_used = v_read_ | v_written_;
    const bool sp_used = sp_read_ || sp_written_;
    const bool flags_used = has_flag_defs_ || flags_read_ != 0;
    std::string out;
    const std::string& sym = program_.symbol(module_, function_.start);
    out += std::format("// {} 0x{:08x}{}{}\n", program_.module_name(module_), function_.start, sym.empty() ? "" : " ", sym);
    out += std::format("void {}([[maybe_unused]] Context& c) {{\n", name_);
    if (compact_) {
        if (keeps_entry_x30_) out += "    const u64 x30_entry = c.x[30];\n";
        if (flags_used) out += "    auto& [nf, zf, cf, vf] = c.nzcv;\n";
        out += body_;
        out += "}\n\n";
        return out;
    }
    auto declare = [&](const char* type, const std::vector<std::string>& items) {
        for (size_t k = 0; k < items.size(); k += 6) {
            out += std::format("    {} ", type);
            for (size_t j = k; j < std::min(items.size(), k + 6); ++j) out += (j > k ? ", " : "") + items[j];
            out += ";\n";
        }
    };
    // For call-heavy functions, spilling every integer register written anywhere in the
    // function at every call can cost more stores than there are guest instructions.
    // Refer to the context directly in those functions so each call only needs the changes.
    const u64 calls = function_.calls + function_.indirect_calls;
    const bool in_place = calls * std::popcount(x_written_) > insts_.size();
    std::vector<std::string> items;
    for (u32 n = 0; n < 31; ++n)
        if ((x_used >> n) & 1) items.push_back(std::format("{}x{} = c.x[{}]", in_place ? "&" : "", n, n));
    if (sp_used) items.push_back("sp = c.sp");
    if (keeps_entry_x30_) items.push_back("x30_entry = c.x[30]");
    declare("u64", items);
    items.clear();
    for (u32 n = 0; n < 32; ++n)
        if ((v_used >> n) & 1) items.push_back(std::format("v{} = c.v[{}]", n, n));
    declare("V128", items);
    if (flags_used) out += "    auto [nf, zf, cf, vf] = c.nzcv;\n";

    std::string save = "#define G_SAVE ", load = "#define G_LOAD ";
    for (u32 n = 0; !in_place && n < 31; ++n) {
        if ((x_written_ >> n) & 1) save += std::format("c.x[{}] = x{}; ", n, n);
        if ((x_used >> n) & 1) load += std::format("x{} = c.x[{}]; ", n, n);
    }
    if (sp_written_) save += "c.sp = sp; ";
    if (sp_used) load += "sp = c.sp; ";
    for (u32 n = 0; n < 32; ++n) {
        if ((v_written_ >> n) & 1) save += std::format("c.v[{}] = v{}; ", n, n);
        if ((v_used >> n) & 1) load += std::format("v{} = c.v[{}]; ", n, n);
    }
    if (has_flag_defs_) save += "c.nzcv = {nf, zf, cf, vf}; ";
    if (flags_used) load += "nf = c.nzcv.n; zf = c.nzcv.z; cf = c.nzcv.c; vf = c.nzcv.v; ";
    out += save + "\n" + load + "\n";
    out += body_;
    out += "#undef G_SAVE\n#undef G_LOAD\n}\n\n";
    return out;
}

FunctionOut FunctionEmitter::run(std::string_view suffix, std::string_view entry) {
    name_ += suffix;
    body_ += entry;
    decode_blocks();
    classify_flow();
    compute_liveness();
    emit_blocks();
    if (!inline_hooks_.empty()) fail("No instruction at inline hook site 0x{:x}", inline_hooks_.begin()->first);
    FunctionOut out;
    out.text = assemble();
    out.externs = std::move(externs_);
    out.instructions = insts_.size();
    out.patch_points = std::move(patch_points_);
    ++stats_.functions;
    return out;
}

FunctionOut FunctionEmitter::run_test(const std::string& name) {
    test_mode_ = true;
    name_ = name;
    decode_blocks();
    classify_flow();
    labels_.clear();  // a branch to itself would leave an unused label behind
    compute_liveness();
    const Inst& in = insts_.front();
    line(std::format("c.jump_target = {};", pc_lit(in, 4)));  // the next instruction, unless it is a branch that says otherwise
    emit_blocks();
    line("G_SAVE;");
    FunctionOut out;
    out.text = std::format("// {} 0x{:08x} {:08x} {}\n", program_.module_name(module_), in.off, in.insn.word, a64::to_string(in.insn)) + assemble();
    out.instructions = 1;
    ++stats_.functions;
    return out;
}

FunctionOut emit_insn_test(const Program& program, size_t module, u64 offset, const std::string& name, Stats& stats) {
    Function function;
    function.start = offset;
    function.end = offset + 4;
    function.code_words = 1;
    Block block;
    block.start = offset;
    block.end = offset + 4;
    block.term = Term::Return;
    function.blocks.push_back(block);
    return FunctionEmitter(program, module, function, stats).run_test(name);
}

FunctionOut emit_plt_stub(const Program& program, size_t module, const Function& function, const PltStub& stub, Stats& stats) {
    // adrp x16, page; ldr x17, [x16, #off]; add x16, x16, #off; br x17: x16 is the GOT slot's address, x17 its
    // value, then a tail call to the resolved target.
    FunctionOut out;
    const u64 base = program.base(module);
    const std::string name = program.fn_name(module, function.start);
    out.text += std::format("// {} 0x{:08x} PLT stub for {}\n", program.module_name(module), function.start, stub.symbol.empty() ? "?" : stub.symbol);
    out.text += std::format("void {}([[maybe_unused]] Context& c) {{\n", name);
    const u64 site = base + function.start + 12;
    const Target t = program.resolve(base + function.start);
    out.text += std::format("    c.x[16] = 0x{:x}ull; c.x[17] = 0x{:x}ull;\n", t.stub_slot, t.stub_target);
    switch (t.kind) {
        case Target::Kind::Function:
        case Target::Kind::Binding:
            out.externs.insert(t.name);
            out.text += std::format("    [[clang::musttail]] return {}(c);\n", t.name);
            ++stats.tail_calls;
            break;
        case Target::Kind::Null:
            out.text += std::format("    guest_stop(c, StopReason::NullCall, 0x{:x}ull, 0, \"{}\");\n", site, t.text);
            stats.add_stop("NullCall", std::format("{} 0x{:08x}", program.module_name(module), function.start));
            break;
        case Target::Kind::NotAnEntry:
            out.text += std::format("    guest_stop(c, StopReason::NotAnEntry, 0x{:x}ull, 0x{:x}ull, \"{}\");\n", site, t.address, t.text);
            stats.add_stop("NotAnEntry", std::format("{} 0x{:08x}", program.module_name(module), function.start));
            break;
    }
    out.text += "}\n\n";
    out.instructions = function.code_words;
    stats.instructions += function.code_words;
    stats.ops["adrp"] += 1;
    stats.ops["ldr"] += 1;
    stats.ops["add"] += 1;
    stats.ops["br"] += 1;
    ++stats.functions;
    return out;
}

}  // namespace ttyd::emit
