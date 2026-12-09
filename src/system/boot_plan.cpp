// ttyd-tool boot --plan (DESIGN.txt sections 3 and 8): what the boot path reaches, statically, and which nn:: functions lead to IPC.
//
// The roots are what the loader calls: nn::init::Start (rtld's callee) and the init arrays of main and sdk (rtld's initializer
// callback runs them). From there the plan follows what the generated code follows: direct calls, tail calls, resolved jump
// tables and PLT stubs. A BLR or an indirect tail call has no target the analysis knows, so the plan lists those sites and does
// not follow them; the dynamic run finds what they reach.
//
// An IPC frontier function is an nn:: (or NVN) function that the boot path reaches, that can reach an IPC supervisor call, and
// that belongs to a family the kernel layer does not already cover. Walking down from the roots and stopping at the first such
// function on every path gives the outermost functions to bind: the ones the game calls, or the shared SDK function that both
// the game's and the SDK's own paths go through.

#include <algorithm>
#include <chrono>
#include <map>
#include <print>
#include <set>
#include <unordered_map>

#include "common/memory.h"
#include "recompiler/analysis.h"
#include "recompiler/disasm.h"
#include "recompiler/emit_internal.h"
#include "recompiler/recompile.h"
#include "system/bindings.h"
#include "system/boot.h"
#include "system/kernel.h"

namespace ttyd {

namespace {

using a64::Op;

bool is_ipc_svc(u32 n) { return n >= 0x1F && n <= 0x23; }

// Families whose code stays translated: the SDK's runtime layers that sit on kernel calls the kernel layer implements.
bool is_pass_through_family(const std::string& family) {
    static const std::set<std::string> families = {"nn::os", "nn::init", "nn::util", "nn::diag", "nn::lmem", "nn::mem", "nn::nlib", "nne::nlib", "nn::crypto",
                                                   "nn::settings::detail", "nn::TargetConfigs", "c", "c++", "nn(c)", "root", "main"};
    return families.contains(family);
}

struct Node {
    u32 module = 0;
    u64 offset = 0;
    std::string symbol;  // first exported name, or empty
    std::string family;  // from the symbol, empty when unnamed
    std::vector<u32> callees;
    std::vector<u64> call_sites;  // module offsets of the call or branch instruction, parallel to `callees`
    std::set<u32> svcs;
    u32 blr_sites = 0, indirect_tails = 0;
    bool reached = false, ipc_leaf = false, tainted = false;
    u32 depth = ~0u;
    u32 ipc_mask = 0;  // bit (svc - 0x1F) of every IPC svc this function reaches
};

struct Plan {
    const ProgramAnalysis& analysis;
    emit::Program program;
    std::vector<u32> base;  // per module: index of its first function in `nodes`
    std::vector<Node> nodes;
    std::map<std::string, u64> bindings_reached;  // binding symbol -> call sites
    std::map<std::string, u64> natives_reached;   // registered native -> call sites
    u64 unresolved_targets = 0;

    Plan(const ProgramAnalysis& a, std::set<u32> trap_words, const std::set<std::string>& native) : analysis(a), program(a, std::move(trap_words), native) {}

    u32 id_of(size_t module, u64 offset) const {
        const ModuleAnalysis& ma = analysis.modules[module];
        const Function* f = ma.function_starting(offset);
        return f ? base[module] + static_cast<u32>(f - ma.functions.data()) : ~0u;
    }
};

// The edges and facts of one function, from the blocks the analysis found.
void scan(Plan& plan, u32 id) {
    Node& node = plan.nodes[id];
    const size_t m = node.module;
    const ModuleAnalysis& ma = plan.analysis.modules[m];
    const Function& f = ma.functions[id - plan.base[m]];
    const u64 base = plan.program.base(m);
    auto add_target = [&](u64 guest_target, u64 site) {
        const emit::Target t = plan.program.resolve(guest_target);
        if (t.kind == emit::Target::Kind::Function || (t.kind == emit::Target::Kind::Binding && t.module >= 0)) {
            const u32 callee = plan.id_of(static_cast<size_t>(t.module), t.offset);
            if (callee == ~0u) return;
            if (t.kind == emit::Target::Kind::Binding) {
                ++plan.natives_reached[t.text];
                return;
            }
            node.callees.push_back(callee);
            node.call_sites.push_back(site);
        } else if (t.kind == emit::Target::Kind::Binding) {
            // An import that native code serves counts as a bound native; any other is a stop waiting to be reached.
            if (plan.program.native_import(t.text)) ++plan.natives_reached[t.text];
            else ++plan.bindings_reached[t.text];
        } else {
            ++plan.unresolved_targets;
        }
    };
    for (const Block& b : f.blocks) {
        for (u64 off = b.start; off < b.end; off += 4) {
            const a64::Insn insn = a64::decode(plan.program.word(m, off));
            switch (insn.op) {
                case Op::Bl:
                    if (insn.imm != 8) add_target(base + off + static_cast<u64>(insn.imm), off);  // bl .+8 is the get-pc idiom
                    break;
                case Op::Blr: ++node.blr_sites; break;
                case Op::Svc: node.svcs.insert(static_cast<u32>(insn.imm)); break;
                case Op::Br: {
                    const IndirectSite* s = plan.program.site(m, off);
                    if (s && (s->cls == static_cast<u8>(BrClass::TailCall) || s->cls == static_cast<u8>(BrClass::TailCallGot) || s->cls == static_cast<u8>(BrClass::PltStub)) && s->target != 0)
                        add_target(s->target, off);
                    else if (!s || s->cls != static_cast<u8>(BrClass::JumpTable)) ++node.indirect_tails;
                    break;
                }
                default: break;
            }
        }
        if ((b.term == Term::TailCall || b.term == Term::CondTailCall) && b.target) add_target(base + b.target, b.end - 4);
        if (b.term == Term::Table && b.table >= 0)
            for (const u64 t : ma.jump_tables[static_cast<size_t>(b.table)].targets)
                if (t < f.start || t >= f.end) add_target(base + t, b.end - 4);
    }
}

std::string hex(u64 v) { return std::format("0x{:x}", v); }

}  // namespace

int command_boot(const InstallPaths& paths, const BootOptions& options, JsonWriter& result) {
    if (!options.plan) fail("boot needs --plan");
    const auto start = std::chrono::steady_clock::now();
    auto seconds = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count(); };
    const Hints hints = load_hints(hints_path(paths));
    std::println(stderr, "boot: loading and linking main and sdk");
    const LinkedProgram linked = load_linked_program(paths, hints);
    std::println(stderr, "boot: analysing ({:.1f} s)", seconds());
    const ProgramAnalysis analysis = analyze_program(linked, hints);
    std::println(stderr, "boot: following the calls ({:.1f} s)", seconds());

    std::set<u32> trap_words;
    for (const Hint& h : hints.rows)
        if (h.kind == "trap_word")
            if (const auto word = h.number("word")) trap_words.insert(static_cast<u32>(*word));
    const std::set<std::string> native = native_binding_symbols();
    Plan plan(analysis, trap_words, native);

    // Nodes: every function of every module.
    for (size_t m = 0; m < analysis.modules.size(); ++m) {
        plan.base.push_back(static_cast<u32>(plan.nodes.size()));
        for (const Function& f : analysis.modules[m].functions) {
            Node n;
            n.module = static_cast<u32>(m);
            n.offset = f.start;
            const std::string& symbol = plan.program.symbol(m, f.start);
            n.symbol = symbol;
            n.family = symbol.empty() ? std::string() : symbol_family(symbol);
            plan.nodes.push_back(std::move(n));
        }
    }

    // Roots: nn::init::Start, and the init arrays and DT_INIT of main and sdk (rtld's initializer callback runs them).
    std::vector<u32> roots;
    std::vector<std::string> root_names;
    auto add_root = [&](size_t module, u64 offset, std::string name) {
        const u32 id = plan.id_of(module, offset);
        if (id == ~0u) return;
        roots.push_back(id);
        root_names.push_back(std::move(name));
    };
    for (size_t m = 0; m < analysis.modules.size(); ++m) {
        const LinkedModule& lm = *analysis.modules[m].module;
        for (const ElfSymbol& s : lm.info.symbols)
            if (s.defined() && s.name == "_ZN2nn4init5StartEmmPFvvES2_S2_") add_root(m, s.value, "nn::init::Start (called by rtld)");
        if (const auto it = lm.info.dynamic_tags.find("DT_INIT"); it != lm.info.dynamic_tags.end()) add_root(m, it->second, lm.nso.name + " DT_INIT (rtld's initializer callback)");
        for (const Function& f : analysis.modules[m].functions)
            if (f.sources & SeedInitArray) add_root(m, f.start, lm.nso.name + " init_array entry");
    }

    // Scan only what is reached: breadth first from the roots.
    std::vector<u32> queue = roots;
    for (const u32 r : roots) {
        plan.nodes[r].reached = true;
        plan.nodes[r].depth = 0;
    }
    for (size_t head = 0; head < queue.size(); ++head) {
        const u32 id = queue[head];
        scan(plan, id);
        Node& n = plan.nodes[id];
        for (const u32 callee : n.callees) {
            Node& c = plan.nodes[callee];
            if (c.reached) continue;
            c.reached = true;
            c.depth = n.depth + 1;
            queue.push_back(callee);
        }
    }

    // IPC taint: functions with an IPC svc, and everything above them in the reached graph.
    std::vector<std::vector<u32>> callers(plan.nodes.size());
    for (const u32 id : queue)
        for (const u32 callee : plan.nodes[id].callees) callers[callee].push_back(id);
    for (const u32 id : queue) {
        Node& n = plan.nodes[id];
        for (const u32 svc : n.svcs)
            if (is_ipc_svc(svc)) {
                n.ipc_leaf = true;
                n.ipc_mask |= 1u << (svc - 0x1F);
            }
    }
    for (u32 bit = 0; bit < 5; ++bit) {
        std::vector<u32> work;
        std::vector<bool> seen(plan.nodes.size(), false);
        for (const u32 id : queue)
            if (plan.nodes[id].ipc_mask & (1u << bit)) {
                work.push_back(id);
                seen[id] = true;
            }
        for (size_t head = 0; head < work.size(); ++head)
            for (const u32 caller : callers[work[head]])
                if (!seen[caller]) {
                    seen[caller] = true;
                    plan.nodes[caller].ipc_mask |= 1u << bit;
                    work.push_back(caller);
                }
    }
    u64 tainted_count = 0;
    for (const u32 id : queue) {
        Node& n = plan.nodes[id];
        n.tainted = n.ipc_mask != 0;
        tainted_count += n.tainted;
    }

    // The frontier: walk down from the roots through tainted functions, and stop at the first function of a family that needs a binding.
    struct Frontier {
        u32 id = 0;
        std::string family;
        u64 call_sites = 0, from_main = 0, from_sdk = 0;
        std::set<u32> callers;
        u32 depth = ~0u;
    };
    std::map<u32, Frontier> frontier;
    std::vector<std::string> inherited(plan.nodes.size());
    std::vector<bool> walked(plan.nodes.size(), false);
    std::vector<u32> walk;
    for (const u32 r : roots) {
        inherited[r] = "root";
        walked[r] = true;
        walk.push_back(r);
    }
    const u32 main_module = 0;
    for (size_t head = 0; head < walk.size(); ++head) {
        const u32 id = walk[head];
        const Node& n = plan.nodes[id];
        const std::string& here = n.family.empty() ? inherited[id] : n.family;
        for (size_t k = 0; k < n.callees.size(); ++k) {
            const u32 callee = n.callees[k];
            const Node& c = plan.nodes[callee];
            if (!c.tainted) continue;
            const std::string family = c.family.empty() ? here : c.family;
            if (!is_pass_through_family(family) && !c.family.empty()) {
                Frontier& fr = frontier[callee];
                fr.id = callee;
                fr.family = family;
                ++fr.call_sites;
                (n.module == main_module ? fr.from_main : fr.from_sdk)++;
                fr.callers.insert(id);
                fr.depth = std::min(fr.depth, n.depth + 1);
            } else if (!walked[callee]) {
                walked[callee] = true;
                inherited[callee] = family;
                walk.push_back(callee);
            }
        }
    }

    // The game's own imports: which of them reach an IPC call, whether or not the boot path calls them. The boot path only shows
    // what start-up needs; the game calls the rest later, and every one of those that reaches IPC needs a binding too. The walk
    // starts at each sdk function main imports and follows the same edges.
    struct ImportOut {
        std::string name;
        u32 id = 0, mask = 0;
        std::vector<std::string> via;   // named functions it calls that reach IPC (where the IPC call comes from)
        std::vector<std::string> path;  // the shortest chain of calls from it to an IPC svc: "module offset symbol"
    };
    std::vector<ImportOut> imports_ipc;
    u64 import_names = 0, import_functions = 0, import_reached = 0;
    {
        std::set<std::string> imported;
        for (const ElfSymbol& s : analysis.modules[0].module->info.symbols)
            if (!s.defined() && !s.name.empty()) imported.insert(s.name);
        import_names = imported.size();
        std::vector<std::pair<std::string, u32>> import_roots;  // (symbol, function)
        for (size_t m = 1; m < analysis.modules.size(); ++m)
            for (const ElfSymbol& s : analysis.modules[m].module->info.symbols)
                if (s.defined() && s.type == 2 && imported.contains(s.name))
                    if (const u32 id = plan.id_of(m, s.value); id != ~0u) import_roots.emplace_back(s.name, id);
        import_functions = import_roots.size();

        std::vector<bool> scanned(plan.nodes.size(), false), member(plan.nodes.size(), false);
        for (const u32 id : queue) scanned[id] = true;  // the boot walk already followed these
        std::vector<u32> set;
        for (const auto& [name, id] : import_roots)
            if (!member[id]) {
                member[id] = true;
                set.push_back(id);
            }
        for (size_t head = 0; head < set.size(); ++head) {
            const u32 id = set[head];
            if (!scanned[id]) {
                scan(plan, id);
                scanned[id] = true;
            }
            for (const u32 callee : plan.nodes[id].callees)
                if (!member[callee]) {
                    member[callee] = true;
                    set.push_back(callee);
                }
        }
        import_reached = set.size();
        std::vector<std::vector<u32>> up(plan.nodes.size());
        for (const u32 id : set)
            for (const u32 callee : plan.nodes[id].callees) up[callee].push_back(id);
        std::vector<u32> mask(plan.nodes.size(), 0);
        for (u32 bit = 0; bit < 5; ++bit) {
            std::vector<u32> work;
            for (const u32 id : set)
                for (const u32 svc : plan.nodes[id].svcs)
                    if (svc == 0x1F + bit && !(mask[id] & (1u << bit))) {
                        mask[id] |= 1u << bit;
                        work.push_back(id);
                    }
            for (size_t head = 0; head < work.size(); ++head)
                for (const u32 caller : up[work[head]])
                    if (!(mask[caller] & (1u << bit))) {
                        mask[caller] |= 1u << bit;
                        work.push_back(caller);
                    }
        }
        // Calls to the nearest IPC svc, for the shortest chain from each import.
        std::vector<u32> distance(plan.nodes.size(), ~0u);
        {
            std::vector<u32> work;
            for (const u32 id : set)
                for (const u32 svc : plan.nodes[id].svcs)
                    if (is_ipc_svc(svc) && distance[id] == ~0u) {
                        distance[id] = 0;
                        work.push_back(id);
                    }
            for (size_t head = 0; head < work.size(); ++head)
                for (const u32 caller : up[work[head]])
                    if (distance[caller] == ~0u) {
                        distance[caller] = distance[work[head]] + 1;
                        work.push_back(caller);
                    }
        }
        std::set<std::string> listed;
        for (const auto& [name, id] : import_roots) {
            if (!mask[id] || !listed.insert(name).second) continue;
            ImportOut out;
            out.name = name;
            out.id = id;
            out.mask = mask[id];
            for (const u32 callee : plan.nodes[id].callees)
                if (mask[callee] && !plan.nodes[callee].symbol.empty() && out.via.size() < 8) out.via.push_back(plan.nodes[callee].symbol);
            for (u32 at = id; at != ~0u && out.path.size() < 24;) {
                const Node& n = plan.nodes[at];
                out.path.push_back(std::format("{} {}{}{}", analysis.modules[n.module].module->nso.name, hex(n.offset), n.symbol.empty() ? "" : " ", n.symbol));
                u32 next = ~0u;
                if (distance[at] != 0 && distance[at] != ~0u)
                    for (const u32 callee : n.callees)
                        if (distance[callee] == distance[at] - 1) {
                            next = callee;
                            break;
                        }
                at = next;
            }
            imports_ipc.push_back(std::move(out));
        }
        std::sort(imports_ipc.begin(), imports_ipc.end(), [](const ImportOut& a, const ImportOut& b) {
            const std::string fa = symbol_family(a.name), fb = symbol_family(b.name);
            return fa != fb ? fa < fb : a.name < b.name;
        });
    }

    // ---- the result --------------------------------------------------------------------------------------------------------------
    result.field("stage", "boot-plan");
    result.key("entry_contract").begin_object();
    result.field("rtld_entry", "b +8; x0 == 0: normal start (x0 != 0 is the user exception path); w19 = w1");
    result.field("x0", "0");
    result.field("x1", "the main thread's handle");
    result.field("sp", "top of the main thread's stack (NPDM main_thread_stack_size)");
    result.field("tpidrro_el0", "the main thread's TLS block, zero-filled; the ThreadType* the SDK stores lives at +0x1F8");
    result.field("tpidr_el0", "0").field("fpcr", "0").field("other_registers", "0");
    result.key("nn_init_Start").begin_object();
    result.field("x0", "main thread handle (zero-extended w19)");
    result.field("x1", "main module base: rtld's GOT slot at +0x31b8 holds rtld + 0x4000, its image size, where main is mapped");
    result.field("x2", "rtld + 0x13b0: stores 1 at rtld + 0x3000, enabling the user exception handler path at rtld's entry");
    result.field("x3", "rtld + 0x860: runs every module's DT_INIT (module list order: sdk, subsdk0, main, rtld)");
    result.field("x4", "rtld + 0x8b0: runs every module's DT_FINI (reverse order)");
    result.end_object();
    result.field("evidence", "ttyd-tool inspect rtld 0x0 / 0x860 / 0x8b0 / 0x13b0 / 0x31b8; rtld 0x4f0 builds the module list by pushing each module found at the front").end_object();

    result.key("roots").begin_array();
    for (size_t i = 0; i < roots.size(); ++i)
        result.begin_object().field("name", root_names[i]).field("module", analysis.modules[plan.nodes[roots[i]].module].module->nso.name).field("offset", hex(plan.nodes[roots[i]].offset)).end_object();
    result.end_array();

    // Reachable code by module.
    result.key("reachable").begin_object();
    result.field("functions", queue.size());
    std::vector<u64> per_module(analysis.modules.size(), 0), words(analysis.modules.size(), 0);
    u64 blr_sites = 0, indirect_tails = 0;
    for (const u32 id : queue) {
        const Node& n = plan.nodes[id];
        ++per_module[n.module];
        words[n.module] += analysis.modules[n.module].functions[id - plan.base[n.module]].code_words;
        blr_sites += n.blr_sites;
        indirect_tails += n.indirect_tails;
    }
    result.key("by_module").begin_array();
    for (size_t m = 0; m < analysis.modules.size(); ++m)
        result.begin_object().field("module", analysis.modules[m].module->nso.name).field("functions", per_module[m]).field("of_functions", analysis.modules[m].functions.size()).field("instructions", words[m]).end_object();
    result.end_array();
    result.field("blr_sites", blr_sites).field("indirect_tail_sites", indirect_tails);
    result.field("note", "BLR and indirect tail calls have no static target: the dynamic run finds what they reach");
    result.end_object();

    // Supervisor calls.
    std::map<u32, std::pair<u64, std::set<u32>>> svcs;  // number -> sites, functions
    for (const u32 id : queue)
        for (const u32 svc : plan.nodes[id].svcs) {
            svcs[svc].first += 1;
            svcs[svc].second.insert(id);
        }
    result.key("svcs").begin_array();
    for (const auto& [number, info] : svcs) {
        std::string via;
        for (const u32 f : info.second) {
            if (!via.empty()) via += ", ";
            via += std::format("{}_{:08x}", analysis.modules[plan.nodes[f].module].module->nso.name, plan.nodes[f].offset);
            if (via.size() > 80) break;
        }
        result.begin_object().field("number", number).field("hex", std::format("0x{:02x}", number)).field("name", svc_name(number)).field("ipc", is_ipc_svc(number)).field("reaching_functions", info.second.size()).field("functions", via).end_object();
    }
    result.end_array();

    // Frontier by family.
    struct FamilyOut {
        std::string name;
        u64 call_sites = 0, functions = 0;
        std::vector<const Frontier*> list;
    };
    std::map<std::string, FamilyOut> families;
    for (const auto& [id, fr] : frontier) {
        FamilyOut& out = families[fr.family];
        out.name = fr.family;
        out.call_sites += fr.call_sites;
        ++out.functions;
        out.list.push_back(&fr);
    }
    std::vector<const FamilyOut*> ranked;
    for (const auto& [name, f] : families) ranked.push_back(&f);
    std::sort(ranked.begin(), ranked.end(), [](const FamilyOut* a, const FamilyOut* b) { return a->call_sites != b->call_sites ? a->call_sites > b->call_sites : a->name < b->name; });

    result.key("ipc_frontier").begin_object();
    result.field("tainted_reachable_functions", tainted_count).field("frontier_functions", frontier.size()).field("families", ranked.size());
    result.field("rule", "walk from the roots through functions that can reach an IPC svc; stop at the first function with an exported name in a family the kernel layer does not cover (nn::os, nn::init, nn::util, nn::diag, nn::lmem, nn::mem, C library)");
    result.key("families").begin_array();
    for (const FamilyOut* f : ranked) {
        result.begin_object().field("family", f->name).field("frontier_functions", f->functions).field("call_sites", f->call_sites);
        std::vector<const Frontier*> list = f->list;
        std::sort(list.begin(), list.end(), [](const Frontier* a, const Frontier* b) { return a->call_sites != b->call_sites ? a->call_sites > b->call_sites : a->id < b->id; });
        result.key("functions").begin_array();
        for (const Frontier* fr : list) {
            const Node& n = plan.nodes[fr->id];
            std::string ipc;
            for (u32 bit = 0; bit < 5; ++bit)
                if (n.ipc_mask & (1u << bit)) ipc += std::format("{}0x{:x}", ipc.empty() ? "" : ",", 0x1F + bit);
            result.begin_object().field("symbol", n.symbol).field("readable", symbol_readable(n.symbol));
            result.field("address", hex(plan.program.base(n.module) + n.offset)).field("module", analysis.modules[n.module].module->nso.name);
            result.field("call_sites", fr->call_sites).field("callers", fr->callers.size()).field("from_main", fr->from_main).field("from_sdk", fr->from_sdk);
            result.field("depth", fr->depth).field("ipc_svcs", ipc).field("bound", native.contains(n.symbol));
            result.field("bind_point", fr->from_main && fr->from_sdk ? "shared: the game and the SDK both call it" : fr->from_main ? "the game calls it (an nn:: export main imports)" : "the SDK calls it during startup");
            result.end_object();
        }
        result.end_array().end_object();
    }
    result.end_array().end_object();

    result.key("main_imports").begin_object();
    result.field("imported_names", import_names).field("defined_in_translated_modules", import_functions).field("functions_reached_from_them", import_reached);
    result.field("reaching_ipc", imports_ipc.size());
    u64 import_unbound = 0;
    for (const ImportOut& i : imports_ipc) import_unbound += !native.contains(i.name);
    result.field("reaching_ipc_unbound", import_unbound);
    result.field("rule", "every sdk function main imports, walked through direct calls like the boot walk; listed when it can reach an IPC svc. via names the exported functions it calls that reach IPC");
    result.key("list").begin_array();
    for (const ImportOut& i : imports_ipc) {
        const Node& n = plan.nodes[i.id];
        std::string ipc;
        for (u32 bit = 0; bit < 5; ++bit)
            if (i.mask & (1u << bit)) ipc += std::format("{}0x{:x}", ipc.empty() ? "" : ",", 0x1F + bit);
        result.begin_object().field("symbol", i.name).field("readable", symbol_readable(i.name)).field("family", symbol_family(i.name));
        result.field("address", hex(plan.program.base(n.module) + n.offset)).field("ipc_svcs", ipc).field("bound", native.contains(i.name));
        result.key("via").begin_array();
        for (const std::string& v : i.via) result.value(v);
        result.end_array().key("path").begin_array();
        for (const std::string& p : i.path) result.value(p);
        result.end_array().end_object();
    }
    result.end_array().end_object();

    // Coverage on the boot path.
    u64 bound_functions = 0;
    bound_functions = plan.natives_reached.size();
    u64 unbound_frontier = 0;
    for (const auto& [id, fr] : frontier)
        if (!native.contains(plan.nodes[fr.id].symbol)) ++unbound_frontier;
    result.key("coverage").begin_object();
    result.field("reachable_functions", queue.size());
    result.field("translated", queue.size());
    result.field("bound_natives_reached", bound_functions);
    result.field("registered_natives", native.size());
    result.key("unbound_bindings_reached").begin_array();
    for (const auto& [symbol, sites] : plan.bindings_reached) result.begin_object().field("symbol", symbol).field("call_sites", sites).end_object();
    result.end_array();
    result.field("ipc_frontier_functions", frontier.size()).field("ipc_frontier_unbound", unbound_frontier);
    result.field("unresolved_call_targets", plan.unresolved_targets);
    result.field("note", "translated counts reachable functions that have a body; a function native code replaces is counted under bound").end_object();

    // The hottest unresolved indirect sites by function, for the dynamic run to confirm.
    // System registers read by reachable code.
    std::map<std::string, std::set<u32>> sysregs;
    for (const u32 id : queue) {
        const Node& n = plan.nodes[id];
        const ModuleAnalysis& ma = analysis.modules[n.module];
        const Function& f = ma.functions[id - plan.base[n.module]];
        for (const Block& b : f.blocks)
            for (u64 off = b.start; off < b.end; off += 4) {
                const a64::Insn insn = a64::decode(plan.program.word(n.module, off));
                if (insn.op == Op::Mrs || insn.op == Op::Msr) {
                    const u32 reg = insn.sysreg;
                    const char* name = reg == emit::sysreg(3, 3, 13, 0, 3) ? "tpidrro_el0" : reg == emit::sysreg(3, 3, 13, 0, 2) ? "tpidr_el0"
                                       : reg == emit::sysreg(3, 3, 14, 0, 1) ? "cntpct_el0" : reg == emit::sysreg(3, 3, 14, 0, 0) ? "cntfrq_el0"
                                       : reg == emit::sysreg(3, 3, 0, 0, 1) ? "ctr_el0" : reg == emit::sysreg(3, 3, 4, 4, 0) ? "fpcr"
                                       : reg == emit::sysreg(3, 3, 4, 4, 1) ? "fpsr" : reg == emit::sysreg(3, 3, 4, 2, 0) ? "nzcv" : "other";
                    sysregs[std::string(insn.op == Op::Mrs ? "mrs " : "msr ") + name].insert(id);
                }
            }
    }
    result.key("system_registers").begin_array();
    for (const auto& [name, ids] : sysregs) result.begin_object().field("access", name).field("functions", ids.size()).end_object();
    result.end_array();

    // The reachable list, for reading and for later diffs.
    {
        std::string text = "module\toffset\tdepth\ttainted\tsymbol\n";
        for (const u32 id : queue) {
            const Node& n = plan.nodes[id];
            text += std::format("{}\t0x{:08x}\t{}\t{}\t{}\n", analysis.modules[n.module].module->nso.name, n.offset, n.depth, n.tainted ? 1 : 0, n.symbol);
        }
        write_text(paths.local / "reports" / "boot-reachable.tsv", text);
        result.field("reachable_list", display(paths.local / "reports" / "boot-reachable.tsv"));
    }

    const MemoryUse use = memory_use();
    result.key("memory").begin_object().field("peak_private_bytes", use.peak_private_bytes).field("budget_bytes", kMemoryBudget);
    result.field("peak_working_set_bytes", use.peak_working_set).field("within_budget", use.within_budget(kMemoryBudget)).end_object();
    result.field("seconds", seconds());
    const bool ok = use.within_budget(kMemoryBudget) && !roots.empty();
    result.field("ok", ok);
    return ok ? 0 : 1;
}

}  // namespace ttyd
