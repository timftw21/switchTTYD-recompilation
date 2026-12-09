// PLT stubs: adrp x16, page; ldr x17, [x16, #off]; add x16, x16, #off; br x17. Each stub jumps through a
// GOT slot, and the slot's relocation names the symbol the stub stands for.

#include "recompiler/analysis_internal.h"

namespace ttyd::analysis {

const Relocation* ModuleAnalyzer::relocation_at(u64 offset) const {
    const auto it = reloc_by_place_.find(offset);
    return it == reloc_by_place_.end() ? nullptr : it->second;
}

bool ModuleAnalyzer::is_plt_stub(u64 function_start, u64 br_site) const {
    return plt_stub_starts_.contains(function_start) && br_site == function_start + 12;
}

void ModuleAnalyzer::scan_plt_stubs() {
    const LinkedModule& m = module();
    for (u64 at = 0; at + 16 <= text_size_; at += 4) {
        if ((word_at(at) & 0x9F00001Fu) != 0x90000010u) continue;  // adrp x16
        const Insn adrp = decode_at(at), ldr = decode_at(at + 4), add = decode_at(at + 8), br = decode_at(at + 12);
        if (adrp.op != Op::Adrp || ldr.op != Op::Ldr || ldr.addr != a64::AddrMode::Offset || ldr.access != 8 || !ldr.rt.wide() ||
            ldr.rt.num != 17 || ldr.rn.num != 16 || add.op != Op::Add || add.form != a64::Form::Imm || add.setflags || add.rd.num != 16 ||
            add.rn.num != 16 || !add.rd.wide() || add.imm != ldr.imm || br.op != Op::Br || br.rn.num != 17)
            continue;
        // PLT0, the first entry, is the same four instructions after `stp x16, x30, [sp, #-16]!`.
        if (at >= 4) {
            const Insn prev = decode_at(at - 4);
            if (prev.op == Op::Stp && prev.rt.wide() && prev.rt.num == 16 && prev.rt2.num == 30 && prev.addr == a64::AddrMode::PreIndex && prev.rn.is_sp() && prev.imm == -16) {
                plt0_.push_back(at - 4);
                continue;
            }
        }
        const u64 slot = (at & ~u64{0xFFF}) + static_cast<u64>(adrp.imm) + static_cast<u64>(ldr.imm);
        const Relocation* r = relocation_at(slot);
        if (!r) {
            report_issue(program_.other, "PLT-shaped stub whose GOT slot has no relocation", at, std::format("slot 0x{:x}", slot));
            continue;
        }
        PltStub stub;
        stub.address = at;
        stub.got_slot = slot;
        stub.reloc_type = r->type;
        if (r->symbol != 0 && r->symbol <= m.info.symbols.size()) stub.symbol = m.info.symbols[r->symbol - 1].name;
        out_.plt_stubs.push_back(std::move(stub));
        plt_stub_starts_.insert(at);
        add_seed(at, SeedPltStub);
    }
}

// Fills in what each stub reaches, now that every module has been analysed.
void resolve_plt_targets(ProgramAnalysis& program) {
    const LinkedProgram& linked = *program.program;
    for (ModuleAnalysis& ma : program.modules) {
        if (!ma.analyzed) continue;
        const LinkedModule& m = *ma.module;
        for (PltStub& stub : ma.plt_stubs) {
            const u64 value = load<u64>(m.nso.image.data() + stub.got_slot);
            stub.target = value;
            if (value == 0) {
                stub.target_kind = PltStub::Target::Null;
            } else if (const Binding* b = linked.binding_at(value)) {
                stub.target_kind = PltStub::Target::Binding;
                stub.binding_symbol = b->symbol;
            } else {
                stub.target_kind = PltStub::Target::Other;
                for (const ModuleAnalysis& other : program.modules) {
                    const LinkedModule& om = *other.module;
                    if (value < om.base || value >= om.base + om.text_size()) continue;
                    stub.target_kind = PltStub::Target::Function;
                    stub.target_module = om.nso.name;
                    stub.target_is_function_start = other.function_starting(value - om.base) != nullptr;
                    break;
                }
            }
        }
    }
}

}  // namespace ttyd::analysis
