// ttyd-tool cpu --unicorn: every instruction form of reachable code, run by the translated test functions and by
// Unicorn at the same guest address, on the same random states (cpu_cases.h). Registers, flags, the pc, FPCR, FPSR
// and the scratch memory are compared; the cumulative FPSR exception flags are a class of their own.

#include <immintrin.h>

#include <chrono>
#include <map>

#include "common/memory.h"
#include "cpu/arena.h"
#include "cpu/cpu_cases.h"
#include "cpu/cpu_checks.h"
#include "cpu/guest.h"

namespace ttyd {

namespace {

constexpr u64 kWindowSize = 0x2'0000;              // scratch memory both sides see, 128 KiB
// A page only Unicorn has, holding CLREX and the load-exclusives that arm the monitor before a store-exclusive case:
//   +0 CLREX, +4 + 4*size LDXR{B,H,W,X} w1/x1, [x0], +20 LDXP w1, w2, [x0], +24 LDXP x1, x2, [x0].
// It sits at an address the random inputs never produce (a power of two, say), because a pointer into it would read fine
// under Unicorn and fault the host.
constexpr u64 kCodePage = 0x0000'3C5A'9D00'0000;
constexpr u32 kCodeWords[] = {0xD5033F5F, 0x085F7C01, 0x485F7C01, 0x885F7C01, 0xC85F7C01, 0x887F0801, 0xC87F0801};
constexpr u64 kNever = ~u64{0};                    // a pc no instruction test reaches
constexpr size_t kExamplesPerForm = 3;

std::string g_progress;

struct Example {
    u64 address = 0;
    u32 word = 0;
    std::string kind;  // "result", "flags", "memory" or "oracle"
    std::string input;
    std::vector<std::string> differences;
};

struct FormStats {
    std::string name;
    u32 encodings = 0;
    u64 cases = 0, result_mismatches = 0, flag_mismatches = 0, rejected = 0, skipped = 0;
    std::vector<Example> examples;
    std::vector<Example> flag_examples;
    std::map<std::string, u64> flag_classes;  // cases by differing flag bit and direction
};

u64 seed_for(const InsnTest& t) {
    u64 seed = 0x9E3779B97F4A7C15ull ^ (t.address * 0xBF58476D1CE4E5B9ull) ^ (u64{t.word} * 0x94D049BB133111EBull);
    seed ^= seed >> 31;
    return seed ? seed : 1;
}

// The exclusive monitor as a load-exclusive of `bytes` at `address` (8 for a 32-bit pair, 16 for a 64-bit pair) leaves it.
void arm_monitor(Context& c, u64 address, u32 bytes, bool pair) {
    c.excl_addr = address;
    c.excl_size = bytes;
    c.excl_valid = 1;
    c.excl_lo = c.excl_hi = 0;
    std::memcpy(&c.excl_lo, reinterpret_cast<const void*>(address), pair ? std::min(bytes, 8u) : bytes);
    if (pair && bytes == 16) std::memcpy(&c.excl_hi, reinterpret_cast<const void*>(address + 8), 8);
}

// Runs the translated instruction like a guest thread would: the host MXCSR from FPCR, exception flags from FPSR.
void run_translated(const InsnTest& test, const Context& in, Context& out, u64 armed_address, u32 armed_bytes, bool armed_pair) {
    out = in;
    if (armed_bytes != 0) arm_monitor(out, armed_address, armed_bytes, armed_pair);
    cpu_thread_init(out);
    guest_fpsr_write(out, in.fpsr);
    stop_set_current_context(&out);
    test.run(out);
    out.fpsr = guest_fpsr_read(out);
    _mm_setcsr(0x1F80);  // back to the host defaults for the harness itself
}

bool arms_exclusive_monitor(a64::Op op) { return op == a64::Op::Ldxr || op == a64::Op::Stxr || op == a64::Op::Ldxp || op == a64::Op::Stxp; }

// Unicorn fetches the instruction after a taken branch before it stops (count 1), and the target is usually unmapped. The
// registers and the pc are right by then, so that error is how a branch ends here.
bool is_branch(a64::Op op) {
    switch (op) {
        case a64::Op::B: case a64::Op::Bl: case a64::Op::BCond: case a64::Op::Cbz: case a64::Op::Cbnz: case a64::Op::Tbz: case a64::Op::Tbnz:
        case a64::Op::Br: case a64::Op::Blr: case a64::Op::Ret:
            return true;
        default:
            return false;
    }
}

void write_example(JsonWriter& json, const Example& e) {
    json.begin_object().field("kind", e.kind);
    if (const GuestModuleInfo* m = module_at(e.address)) json.field("module", m->name).field("offset", std::format("0x{:08x}", e.address - m->base));
    json.field("address", hex64(e.address)).field("word", std::format("0x{:08x}", e.word));
    json.field("disassembly", a64::to_string(a64::decode(e.word))).field("input", e.input);
    json.key("differences").begin_array();
    for (const std::string& d : e.differences) json.value(d);
    json.end_array().end_object();
}

}  // namespace

void check_progress_set(std::string text) { g_progress = std::move(text); }
const std::string& check_progress() { return g_progress; }

bool run_instruction_checks(Oracle& oracle, const GuestTestTables& tests, const CheckFilter& filter, JsonWriter& result) {
    const auto start = std::chrono::steady_clock::now();
    const u64 window = arena_carve(kWindowSize);
    oracle.map_host(window, kWindowSize, uc::kProtRead | uc::kProtWrite);
    oracle.map_own(kCodePage, 0x1000, uc::kProtRead | uc::kProtExec);
    oracle.write_own(kCodePage, kCodeWords, sizeof kCodeWords);
    u8* const memory = reinterpret_cast<u8*>(window);
    std::vector<u8> saved(kWindowSize), after(kWindowSize);

    std::vector<FormStats> forms(tests.form_count);
    for (size_t k = 0; k < tests.form_count; ++k) forms[k].name = tests.forms[k];
    std::map<std::string, u64> skipped_by, flag_classes;
    std::vector<u64> rule_hits(flag_rules().size(), 0);
    u64 cases = 0, result_mismatches = 0, flag_mismatches = 0, known_flag_cases = 0, rejected = 0, skipped = 0;

    for (size_t t = 0; t < tests.insn_count; ++t) {
        const InsnTest& test = tests.insns[t];
        FormStats& stats = forms[test.form];
        if (!filter.only.empty() && !stats.name.contains(filter.only)) continue;
        ++stats.encodings;
        const a64::Insn insn = a64::decode(test.word);
        CaseProfile profile = profile_of(insn);
        if (filter.cases != 0) profile.cases = filter.cases;
        g_progress = std::format("instruction {} of {}: {} at {} ({})", t + 1, tests.insn_count, hex64(test.word), hex64(test.address), stats.name);
        Rng rng;
        rng.state = seed_for(test);
        if (profile.memory) {
            for (u64 k = 0; k < kWindowSize; k += 8) {
                const u64 value = rng.next();
                std::memcpy(memory + k, &value, 8);
            }
            std::memcpy(saved.data(), memory, kWindowSize);
        }
        for (u32 n = 0; n < profile.cases; ++n) {
            Context in;
            make_input(rng, profile, window, kWindowSize, in);
            if (arms_exclusive_monitor(insn.op)) oracle.run(kCodePage, kCodePage + 4, 1);  // CLREX: no stale monitor from the last case
            // Most store-exclusive cases follow a load-exclusive of the same address, so that the store can succeed.
            u64 armed_address = 0;
            u32 armed_bytes = 0;
            const bool pair = insn.op == a64::Op::Stxp;
            if ((insn.op == a64::Op::Stxr || pair) && rng.chance(70)) {
                armed_address = profile.base == 31 ? in.sp : in.x[profile.base];
                armed_bytes = pair ? (insn.rt.wide() ? 16 : 8) : insn.access;
                Context load{};
                load.x[0] = armed_address;
                oracle.write_state(load);
                const u64 load_at = kCodePage + (pair ? (insn.rt.wide() ? 24u : 20u) : 4u + 4u * static_cast<u32>(std::countr_zero(static_cast<u32>(insn.access))));
                oracle.run(load_at, kNever, 1);
            }
            oracle.write_state(in);
            int error = oracle.run(test.address, kNever, 1);
            if (is_branch(insn.op) && (error == uc::kErrFetchUnmapped || error == uc::kErrFetchProt)) error = uc::kErrOk;
            if (error != uc::kErrOk) {
                if (profile.memory) std::memcpy(memory, saved.data(), kWindowSize);
                if (error == uc::kErrInsnInvalid || error == uc::kErrException) {
                    ++rejected, ++stats.rejected;
                    if (stats.examples.size() < kExamplesPerForm) stats.examples.push_back({test.address, test.word, "oracle", describe_input(profile, in), {"Unicorn raised " + oracle.error_text(error)}});
                } else {
                    ++skipped, ++stats.skipped;
                    ++skipped_by[oracle.error_text(error)];
                }
                continue;
            }
            Context reference;
            oracle.read_state(reference);
            if (profile.memory) {
                std::memcpy(after.data(), memory, kWindowSize);
                std::memcpy(memory, saved.data(), kWindowSize);
            }
            Context translated;
            run_translated(test, in, translated, armed_address, armed_bytes, pair);
            ++cases, ++stats.cases;
            StateDiff diff;
            compare_states(reference, translated, diff);
            if (profile.memory) {
                if (std::memcmp(memory, after.data(), kWindowSize) != 0) {
                    u64 at = 0;
                    while (memory[at] == after[at]) ++at;
                    diff.results.push_back(std::format("memory at window+0x{:x}: unicorn 0x{:02x} translated 0x{:02x}", at, after[at], memory[at]));
                }
                std::memcpy(memory, saved.data(), kWindowSize);
            }
            if (!diff.results.empty()) {
                ++result_mismatches, ++stats.result_mismatches;
                if (stats.examples.size() < kExamplesPerForm) stats.examples.push_back({test.address, test.word, "result", describe_input(profile, in), diff.results});
            }
            if (!diff.flags.empty()) {
                if (flag_differences_known(&insn, in, diff, rule_hits)) {
                    ++known_flag_cases;
                } else {
                    ++flag_mismatches, ++stats.flag_mismatches;
                    for (const std::string& name : flag_difference_names(diff)) {
                        ++flag_classes[name];
                        ++stats.flag_classes[name];
                    }
                    if (stats.flag_examples.size() < kExamplesPerForm) stats.flag_examples.push_back({test.address, test.word, "flags", describe_input(profile, in), diff.flags});
                }
            }
        }
    }

    u64 forms_without_cases = 0, forms_run = 0, encodings_run = 0;
    for (const FormStats& f : forms) {
        forms_run += f.encodings != 0;
        encodings_run += f.encodings;
        forms_without_cases += f.encodings != 0 && f.cases == 0;
    }
    const bool ok = result_mismatches == 0 && flag_mismatches == 0 && rejected == 0 && forms_without_cases == 0 && cases > 0;
    result.key("instructions").begin_object();
    result.field("narrowed", filter.narrowed()).field("forms_run", forms_run).field("forms_without_cases", forms_without_cases);
    result.field("forms", forms.size()).field("encodings", tests.insn_count).field("cases", cases);
    result.field("encodings_run", encodings_run);
    result.field("result_mismatches", result_mismatches).field("flag_mismatches", flag_mismatches).field("oracle_rejected", rejected).field("skipped", skipped);
    result.field("flag_cases_accepted", known_flag_cases);
    result.key("accepted_flag_differences").begin_array();
    for (size_t k = 0; k < flag_rules().size(); ++k) {
        const FlagRule& rule = flag_rules()[k];
        result.begin_object().field("difference", rule.difference).field("when", rule.when).field("reason", rule.reason).field("cases", k < rule_hits.size() ? rule_hits[k] : 0).end_object();
    }
    result.end_array();
    result.key("skipped_by").begin_object();
    for (const auto& [why, n] : skipped_by) result.field(why, n);
    result.end_object();
    u64 failing = 0;
    for (const FormStats& f : forms) failing += f.result_mismatches != 0 || f.flag_mismatches != 0 || f.rejected != 0;
    result.key("flag_classes").begin_object();
    for (const auto& [name, n] : flag_classes) result.field(name, n);
    result.end_object();
    result.field("failing_forms", failing);
    result.key("failing").begin_array();
    for (const FormStats& f : forms) {
        if (f.result_mismatches == 0 && f.flag_mismatches == 0 && f.rejected == 0) continue;
        result.begin_object().field("form", f.name).field("encodings", f.encodings).field("cases", f.cases);
        result.field("result_mismatches", f.result_mismatches).field("flag_mismatches", f.flag_mismatches).field("oracle_rejected", f.rejected);
        result.key("flag_classes").begin_object();
        for (const auto& [name, n] : f.flag_classes) result.field(name, n);
        result.end_object();
        result.key("examples").begin_array();
        for (const Example& e : f.examples) write_example(result, e);
        for (const Example& e : f.flag_examples) write_example(result, e);
        result.end_array().end_object();
    }
    result.end_array();
    result.key("per_form").begin_array();
    for (const FormStats& f : forms)
        if (f.encodings != 0)
            result.begin_object().field("form", f.name).field("encodings", f.encodings).field("cases", f.cases).field("result_mismatches", f.result_mismatches)
                .field("flag_mismatches", f.flag_mismatches).end_object();
    result.end_array();
    result.field("seconds", std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
    result.field("ok", ok);
    result.end_object();
    return ok;
}

}  // namespace ttyd
