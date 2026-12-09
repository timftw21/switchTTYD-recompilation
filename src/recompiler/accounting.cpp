// What every word of .text is, the runtime check behind the LSE atomics, and the module totals.

#include <algorithm>
#include <array>

#include "recompiler/analysis_internal.h"

namespace ttyd::analysis {

namespace {

bool is_filler_word(u32 word) { return word == 0 || word == 0xE7FFDEFEu || word == 0xD503201Fu; }  // zero, the A32 UDF the toolchain pads with, nop

const char* filler_reason(u32 word) {
    if (word == 0) return "zero word";
    if (word == 0xE7FFDEFEu) return "A32 UDF marker 0xe7ffdefe between functions";
    return "nop";
}

const char* source_name(u32 source) {
    switch (source) {
        case SeedAddrData: return "relocated pointer in rodata or data";
        case SeedAddrAdr: return "ADR or ADRP+ADD";
        case SeedBl: return "BL";
        case SeedTailCall: return "direct branch out of a function";
        case SeedLandingPad: return "exception handler (landing pad)";
        default: return "other";
    }
}

}  // namespace

void ModuleAnalyzer::finish_address_taken() {
    std::set<u64> consumed;  // ADR sites that only feed a jump table's base
    for (const JumpTable& jt : out_.jump_tables)
        if (jt.base_site) consumed.insert(jt.base_site);
    for (AddressTaken& rec : candidates_) {
        if (rec.source == SeedAddrAdr && consumed.contains(rec.site)) continue;
        const Function* owner = out_.function_at(rec.target);
        rec.function = owner ? owner->start : 0;
        rec.function_start = owner && owner->start == rec.target;
        out_.address_taken.push_back(rec);
    }
    std::sort(out_.address_taken.begin(), out_.address_taken.end(), [](const AddressTaken& a, const AddressTaken& b) {
        return std::tie(a.target, a.site, a.source) < std::tie(b.target, b.site, b.source);
    });
    out_.address_taken.erase(std::unique(out_.address_taken.begin(), out_.address_taken.end(), [](const AddressTaken& a, const AddressTaken& b) {
                                 return a.target == b.target && a.site == b.site && a.source == b.source;
                             }),
                             out_.address_taken.end());
    for (const AddressTaken& rec : out_.address_taken)
        if (!rec.function_start)
            program_.non_function_targets.add(std::string(source_name(rec.source)) + (rec.function ? "" : " (in no function)"), index_, rec.target,
                                              rec.function ? std::format("inside function 0x{:x}; taken at 0x{:x}", rec.function, rec.site)
                                                           : std::format("in no function; taken at 0x{:x}", rec.site));
}

void ModuleAnalyzer::classify_words() {
    const LinkedModule& m = module();
    const u64 n = text_size_ / 4;
    std::vector<u8>& cls = out_.word_class;
    cls.assign(n, static_cast<u8>(Word::Unknown));
    // Reasons are interned: a 16-bit id per word instead of a string.
    std::vector<u16> reason(n, 0);
    std::vector<std::string> reason_text{std::string()};
    std::map<std::string, u16> reason_id;
    auto mark = [&](u64 word_index, Word kind, const char* why) {
        if (word_index >= n || cls[word_index] != static_cast<u8>(Word::Unknown)) return;
        cls[word_index] = static_cast<u8>(kind);
        auto it = reason_id.find(why);
        if (it == reason_id.end()) {
            it = reason_id.emplace(why, static_cast<u16>(reason_text.size())).first;
            reason_text.emplace_back(why);
        }
        reason[word_index] = it->second;
    };

    for (u64 i = 0; i < n; ++i)
        if (owner_[i] != 0) cls[i] = static_cast<u8>(Word::Code);
    for (const u64 at : plt0_)
        for (u64 k = 0; k < 5; ++k) mark(at / 4 + k, Word::Plt0, "PLT0 trampoline: calls the lazy-binding resolver, which nothing uses because every slot is bound at load");

    // NSO header words at the start of .text: {0, MOD0 offset}, then the MOD0 block {magic, six offsets}.
    mark(0, Word::Header, "NSO header: reserved word");
    mark(1, Word::Header, "NSO header: MOD0 offset");
    const u64 mod0 = m.info.mod0_offset;
    for (u64 at = mod0; at < mod0 + 28 && at < text_size_; at += 4) mark(at / 4, Word::Header, "MOD0 header");

    for (const TextRef& ref : text_refs_)
        for (u64 at = ref.target; at < ref.target + ref.size; at += 4) mark(at / 4, Word::Literal, "PC-relative literal loaded by an instruction");
    for (u64 i = 0; i < n; ++i)
        if (table_word_[i]) mark(i, Word::EmbeddedTable, "jump table entries");
    for (const auto& [at, why] : hinted_data_) mark(at / 4, Word::HintedData, why.c_str());
    for (size_t k = 0; k < hints_.rows.size(); ++k) {
        const Hint& h = hints_.rows[k];
        if (h.kind != "data" || h.module != m.nso.name || !h.has_address) continue;
        const u64 size = h.number("size").value_or(4);
        u64 marked = 0;
        for (u64 at = h.address; at < h.address + size && at < text_size_; at += 4) marked += cls[at / 4] == static_cast<u8>(Word::HintedData);
        const auto refs = raw_references(h.address, h.address + size);
        program_.hints_used.push_back({k, std::format("{}: {} of {} words at 0x{:x} are data; raw words elsewhere in the module that refer into the range: {} as module offsets, {} as place-relative offsets, {} as guest pointers",
                                                      m.nso.name, marked, size / 4, h.address, refs[0], refs[1], refs[2])});
    }

    std::vector<u8> in_extent(n, 0);
    for (const Function& f : out_.functions)
        for (u64 at = f.start; at < f.end && at < text_size_; at += 4) in_extent[at / 4] = 1;
    std::vector<u8> in_fde(n, 0);
    for (const Fde& f : fdes_)
        for (u64 at = f.start; at < f.start + f.size; at += 4) in_fde[at / 4] = 1;

    for (u64 i = 0; i < n; ++i) {
        if (cls[i] != static_cast<u8>(Word::Unknown)) continue;
        const u32 word = word_at(i * 4);
        if (is_filler_word(word)) mark(i, Word::Padding, filler_reason(word));
        else if (!a64::decode(word).valid()) mark(i, Word::DataUndecodable, "not an A64 instruction, referenced by nothing");
        else if (in_extent[i]) mark(i, Word::DeadCode, "decodable, inside a function but unreachable from its entries");
        else mark(i, Word::Unreferenced, "decodable, outside every function and reached from no seed");
    }

    // Contiguous runs with the same class and reason become data ranges.
    for (u64 i = 0; i < n;) {
        const Word kind = static_cast<Word>(cls[i]);
        if (kind == Word::Code) {
            ++i;
            continue;
        }
        u64 j = i + 1;
        while (j < n && cls[j] == cls[i] && reason[j] == reason[i]) ++j;
        out_.data.push_back({i * 4, j * 4, kind, reason_text[reason[i]]});
        if (kind == Word::DeadCode && in_fde[i]) {
            const Function* f = out_.function_at(i * 4);
            program_.fde_disagreements.add("decodable code in an FDE range that the function's entries do not reach", index_, i * 4,
                                           std::format("{} words{}", j - i, f ? std::format(", function 0x{:x}", f->start) : std::string()));
        }
        if (kind == Word::Unreferenced)
            program_.unaccounted.add("decodable words outside every function, reached from no seed", index_, i * 4, std::format("{} words", j - i));
        i = j;
    }
}

// ---------------------------------------------------------------------------------------
// LSE atomics
// ---------------------------------------------------------------------------------------

void ModuleAnalyzer::scan_lse() {
    if (lse_sites_.empty()) return;
    std::sort(lse_sites_.begin(), lse_sites_.end());
    const LinkedModule& m = module();
    std::map<u64, LseGuard> by_function;
    for (const u64 site : lse_sites_) {
        const Function* f = out_.function_at(site);
        const u64 start = f ? f->start : site;
        LseGuard& g = by_function[start];
        if (g.sites++ == 0) {
            g.module = index_;
            g.function = start;
            g.first_site = site;
        }
    }
    // The selecting check: near the function's entry, a byte (or word) is loaded from a global through ADRP
    // and tested with CBZ/CBNZ/TBZ/TBNZ or CMP + B.cond.
    for (auto& [start, g] : by_function) {
        std::array<u64, 31> value{};
        u32 known = 0;
        u32 loaded_from = 31;     // register still holding the flag, or 31 if none
        u64 flag = 0, load_at = 0;
        bool compared = false;
        const Function* function = out_.function_at(start);
        if (!function) continue;
        const auto entry = std::find_if(function->blocks.begin(), function->blocks.end(), [start](const Block& b) { return b.start == start; });
        if (entry == function->blocks.end()) continue;
        for (u64 at = start; at < std::min(entry->end, start + 4 * 24); at += 4) {
            const Insn i = decode_at(at);
            if (!i.valid() || i.feature == a64::Feature::Lse || i.op == Op::Bl || i.op == Op::Blr || i.op == Op::Svc) break;
            const u32 before = known, writes = gpr_writes(i);
            known &= ~writes;
            const bool reads_flag = loaded_from < 31 && i.rn.is_gpr() && i.rn.num == loaded_from;
            if ((writes >> loaded_from) & 1) loaded_from = 31;
            if (compared && i.op != Op::BCond) compared = false;  // recognise CMP followed by its branch
            if (i.op == Op::Adrp && i.rd.num < 31) {
                value[i.rd.num] = (at & ~u64{0xFFF}) + static_cast<u64>(i.imm);
                known |= 1u << i.rd.num;
                continue;
            }
            if (i.op == Op::Add && i.form == a64::Form::Imm && i.rn.num < 31 && i.rd.num < 31 && ((before >> i.rn.num) & 1) && i.rn.wide()) {
                value[i.rd.num] = value[i.rn.num] + static_cast<u64>(i.imm);
                known |= 1u << i.rd.num;
                continue;
            }
            if (i.op == Op::Ldr && i.addr == a64::AddrMode::Offset && i.rn.num < 31 && ((before >> i.rn.num) & 1) && i.rt.is_gpr() && !i.rt.is_zero()) {
                flag = value[i.rn.num] + static_cast<u64>(i.imm);
                load_at = at;
                loaded_from = i.rt.num;
                g.form = std::format("{}; ", a64::to_string(i));
                continue;
            }
            if (loaded_from < 31 && (i.op == Op::Cbz || i.op == Op::Cbnz || i.op == Op::Tbz || i.op == Op::Tbnz) && i.rt.num == loaded_from) {
                g.check = at;
                g.form += a64::to_string(i);
                break;
            }
            if (reads_flag && i.op == Op::Sub && i.setflags && i.form == a64::Form::Imm && i.imm == 0) {
                compared = true;
                g.form += a64::to_string(i) + "; ";
                continue;
            }
            if (compared && i.op == Op::BCond && (i.cond == a64::Cond::Eq || i.cond == a64::Cond::Ne)) {
                g.check = at;
                g.form += a64::to_string(i);
                break;
            }
            if (i.op == Op::B || i.op == Op::Ret || i.op == Op::Br) break;
        }
        if (g.check) {
            g.load = load_at;
            g.flag = flag;
            for (const ElfSymbol& s : m.info.symbols)
                if (s.has_image_offset() && s.type == 1 && flag >= s.value && flag - s.value < std::max<u64>(s.size, 1)) g.flag_symbol = s.name;
        }
    }
    // Everything that reads or writes the flag.
    std::set<u64> flags;
    for (const auto& [start, g] : by_function)
        if (g.check) flags.insert(g.flag);
    std::map<u64, std::pair<std::vector<u64>, u64>> access;  // flag -> (writers, reader count)
    if (!flags.empty()) {
        for (const Function& f : out_.functions)
            for (const Block& b : f.blocks) {
                std::array<u64, 31> value{};
                u32 known = 0;
                for (u64 at = b.start; at < b.end; at += 4) {
                    const Insn i = decode_at(at);
                    if (i.op == Op::Adrp && i.rd.num < 31) {
                        value[i.rd.num] = (at & ~u64{0xFFF}) + static_cast<u64>(i.imm);
                        known |= 1u << i.rd.num;
                        continue;
                    }
                    if (i.op == Op::Add && i.form == a64::Form::Imm && i.rn.num < 31 && i.rd.num < 31 && ((known >> i.rn.num) & 1) && i.rn.wide()) {
                        value[i.rd.num] = value[i.rn.num] + static_cast<u64>(i.imm);
                        known |= 1u << i.rd.num;
                        continue;
                    }
                    if ((i.op == Op::Str || i.op == Op::Ldr) && i.addr == a64::AddrMode::Offset && i.rn.num < 31 && ((known >> i.rn.num) & 1)) {
                        const u64 ea = value[i.rn.num] + static_cast<u64>(i.imm);
                        if (flags.contains(ea)) {
                            auto& entry = access[ea];
                            if (i.op == Op::Str) entry.first.push_back(at);
                            else ++entry.second;
                        }
                        if (i.op == Op::Ldr) known &= ~gpr_writes(i);
                        continue;
                    }
                    known &= ~gpr_writes(i);
                }
            }
    }
    for (auto& [start, g] : by_function) {
        if (g.check) {
            g.writers = access[g.flag].first;
            g.readers = access[g.flag].second;
        }
        out_.lse.push_back(std::move(g));
    }
}

// Raw words of the module image that would refer to [start, end): as 32-bit module offsets, as 32-bit
// place-relative offsets and as 64-bit guest pointers. Relocated pointers are also counted here. The unwind
// tables (.eh_frame_hdr and .eh_frame) are skipped.
std::array<u64, 3> ModuleAnalyzer::raw_references(u64 start, u64 end) const {
    const LinkedModule& m = module();
    const std::vector<u8>& image = m.nso.image;
    std::array<u64, 3> counts{};
    const ModuleInfo& info = m.info;
    for (u64 p = 0; p + 4 <= image.size(); p += 4) {
        if (p >= start && p < end) continue;
        // The unwind search table holds header-relative offsets and .eh_frame holds pc-relative ones; neither is a
        // place-relative reference, and a range with no FDE cannot appear in them.
        if ((p >= info.eh_frame_hdr && p < info.eh_frame_hdr_end) || (p >= info.unwind.eh_frame_start && p < info.unwind.eh_frame_end)) continue;
        const u32 v = load<u32>(image.data() + p);
        if (v >= start && v < end) ++counts[0];
        const u64 relative = p + static_cast<u64>(static_cast<s64>(static_cast<s32>(v)));
        if (relative >= start && relative < end) ++counts[1];
        if (p % 8 == 0 && p + 8 <= image.size()) {
            const u64 v64 = load<u64>(image.data() + p);
            if (v64 >= m.base + start && v64 < m.base + end) ++counts[2];
        }
    }
    return counts;
}

void ModuleAnalyzer::totals() {
    out_.text_words = text_size_ / 4;
    out_.getpc_idioms = getpc_words_.size();
    out_.plt0_entries = plt0_.size();
    out_.trap_words = trap_sites_.size();
    for (const auto& [word, row] : trap_words_) {
        u64 sites = 0;
        for (const u64 at : trap_sites_) sites += word_at(at) == word;
        if (sites) program_.hints_used.push_back({row, std::format("{}: {} reachable words are 0x{:08x} and end the flow as traps", module().nso.name, sites, word)});
    }
    for (const u8 c : out_.word_class) out_.words_by_class[static_cast<Word>(c)]++;
    for (const Function& f : out_.functions) (f.has_fde ? out_.fde_functions : out_.non_fde_functions)++;
    out_.fde_covered_bytes = module().info.unwind.covered_bytes;
    out_.unaccounted_words = out_.words_by_class[Word::Unreferenced];
    for (const IndirectSite& s : out_.sites) {
        if (s.is_blr) out_.blr_by_class[blr_class_name(static_cast<BlrClass>(s.cls))]++;
        else out_.br_by_class[br_class_name(static_cast<BrClass>(s.cls))]++;
    }
    for (const Function& f : out_.functions)
        if (!f.has_fde) program_.non_fde_functions.add(seed_names(f.sources), index_, f.start, std::format("{} bytes", f.end - f.start));
}

}  // namespace ttyd::analysis
