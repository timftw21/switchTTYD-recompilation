// ttyd-tool cpu --unicorn-functions: whole functions, run by the translated code and by Unicorn executing the original
// instructions from the mapped image, on the same random arguments. The functions are those the generator found to have
// a pure static call closure (insn_tests.h); a sample of them (always including the C-library routines the smoke test
// calls and the functions with a folded instruction sequence) runs. Registers, SP, FPCR, FPSR and every byte of the argument buffers, the stack and the TLS block are
// compared, and so are the stores a function makes into its modules' data and bss.

#include <immintrin.h>

#include <algorithm>
#include <chrono>
#include <map>
#include <set>

#include "common/memory.h"
#include "cpu/arena.h"
#include "cpu/cpu_cases.h"
#include "cpu/cpu_checks.h"
#include "cpu/guest.h"
#include "system/bindings.h"

namespace ttyd {

namespace {

constexpr u64 kBufferSize = 0x1'0000;                      // one argument buffer, 64 KiB
// Memory around the buffers is part of the tracked (saved, compared and restored) regions: a function that reads or
// writes a little below a buffer, or above the stack pointer, must find the same bytes on both runs.
constexpr u64 kMargin = 0x1000;
constexpr u64 kHeapSize = 3 * kBufferSize + 2 * kMargin;   // margin, three buffers, margin
constexpr u64 kStackSize = 0x1'0000 + kMargin;              // the stack, and a margin above its top
constexpr u64 kTlsSize = 0x1000;
constexpr u64 kSentinelPage = 0x0000'3C5A'9D10'0000;       // a page only Unicorn has (at an address random inputs do not produce, and not the instruction checks' page); every function returns to it
constexpr u64 kInstructionLimit = 2'000'000;               // per call under Unicorn
constexpr size_t kFunctionSample = 4000;
constexpr u32 kCasesPerFunction = 12;
constexpr u32 kLinkedCases = 12;  // more inputs, of linked objects (fill_linked), for a function whose ordinary inputs all ended in unmapped memory
// The functions a full run must complete a comparison for, of those it selects. It reaches 94 % (3,760 of 3,982, December 2026; the rest need module data the game
// sets up or run past the limit). Inputs are deterministic, so that moves only with the sample: 90 % leaves room for another sample, not for a broken harness.
constexpr u64 kComparedFloorPercent = 90;
constexpr size_t kExamplesPerFunction = 3;
constexpr size_t kFailingFunctionsListed = 200;

// The routines cpu --smoke calls by name; the function-level run always includes those that qualify.
constexpr const char* kSmokeFunctions[] = {
    "strlen", "strnlen", "strcmp", "strncmp", "strchr", "strrchr", "memchr", "memcmp", "memcpy", "memmove", "memset", "strcpy", "strncpy", "stpcpy",
    "strcat", "strstr", "strspn", "strcspn", "strpbrk", "bcmp", "atoi", "memrchr", "sqrt", "fabs", "floor", "ceil", "trunc", "round", "sin", "cos",
    "tan", "exp", "log", "cbrt", "atan", "asin", "acos", "sinh", "cosh", "sqrtf", "floorf", "ceilf", "sinf", "cosf", "expf", "logf", "tanf", "atanf",
    "fmod", "fmin", "fmax", "copysign", "pow", "atan2", "hypot", "nnmem_nlib_strlen_simd", "nnmem_nlib_strnlen_simd", "nnmem_nlib_strchr_simd",
    "nnmem_nlib_strrchr_simd", "nnmem_nlib_memchr_simd", "nnmem_nlib_memrchr_simd", "nnmem_nlib_memcmp_simd",
    "_ZN2nn6crypto14GenerateSha256EPvmPKvm", "_ZN2nn6crypto12GenerateSha1EPvmPKvm", "_ZN2nn6crypto16EncryptAes128CtrEPvmPKvmS3_mS3_m",
    "_ZN2nn6crypto16EncryptAes128CbcEPvmPKvmS3_mS3_m", "_ZN2nn6crypto16DecryptAes128CbcEPvmPKvmS3_mS3_m",
    "_ZN2nn6crypto16EncryptAes128GcmEPvmS1_mPKvmS3_mS3_mS3_m", "nndetailImagePng_png_read_filter_row_sub3_neon",
    "nndetailImagePng_png_read_filter_row_sub4_neon", "nndetailImagePng_png_read_filter_row_up_neon", "nndetailImagePng_png_read_filter_row_avg3_neon",
    "nndetailImagePng_png_read_filter_row_avg4_neon", "nndetailImagePng_png_read_filter_row_paeth3_neon",
    "nndetailImagePng_png_read_filter_row_paeth4_neon", "nnaudiodetail_ne10_fft_c2c_1d_float32_neon",
    "nnaudiodetail_ne10_fft_sizeof_c2c_float32_neon", "nnaudiodetail_ne10_fft_init_c2c_float32_neon"};

u64 page_up(u64 v) { return (v + 0xFFF) & ~u64{0xFFF}; }

u8* host(u64 address) { return reinterpret_cast<u8*>(address); }

struct Example {
    u32 case_number = 0;
    std::string kind;  // "result", "flags" or "oracle"
    std::string input;
    std::vector<std::string> differences;
};

struct FailingFunction {
    u64 address = 0;
    u64 cases = 0, result_mismatches = 0, flag_mismatches = 0;
    std::vector<Example> examples;
};

// A module's writable memory (data and bss) as it was before any function ran.
struct Writable {
    u64 begin = 0, size = 0;
    std::vector<u8> pristine;
};

// One argument: a pointer into a buffer or the stack, a small count, or a hard integer.
u64 pick_argument(Rng& rng, u64 heap, u64 stack) {
    const u32 pick = rng.below(100);
    // Pointers are mostly aligned (an atomic access through a misaligned pointer is an alignment fault on the real CPU).
    if (pick < 35) return heap + kMargin + kBufferSize * rng.below(3) + (rng.chance(60) ? 0 : rng.chance(80) ? rng.below(32) * 8 : rng.below(256));
    if (pick < 40) return stack + kStackSize / 2 + rng.below(1024) * 8;
    if (pick < 80) return rng.below(65);
    if (pick < 88) return rng.below(4097);
    return random_integer(rng);
}

// Fills memory with random words, some with a zero byte (so string routines end).
void fill_random(Rng& rng, u8* p, u64 size) {
    for (u64 k = 0; k < size; k += 8) {
        u64 value = rng.next();
        if (rng.below(16) == 0) value &= ~(0xFFull << (8 * rng.below(8)));
        std::memcpy(p + k, &value, 8);
    }
}

// Fills memory with what looks like linked objects: mostly pointers to other places in the argument buffers, small numbers and nulls. A function
// that follows the pointers of its arguments finds mapped memory there, which random words almost never give it.
u64 buffer_pointer(Rng& rng, u64 heap) { return heap + kMargin + 16 * rng.below(3 * kBufferSize / 16 - 64); }
void fill_linked(Rng& rng, u64 heap) {
    for (u64 k = 0; k < kHeapSize; k += 8) {
        const u32 pick = rng.below(100);
        const u64 value = pick < 60 ? buffer_pointer(rng, heap) : pick < 80 ? rng.below(65) : pick < 90 ? 0 : rng.next();
        std::memcpy(host(heap + k), &value, 8);
    }
}

u64 symbol_address(const GuestTables& tables, const char* name) {
    for (size_t i = 0; i < tables.symbol_count; ++i)
        if (std::strcmp(tables.symbols[i].name, name) == 0) return tables.symbols[i].address;
    return 0;
}

std::string function_name(u64 address) {
    u64 offset = 0;
    const char* symbol = symbol_at(address, &offset);
    const GuestModuleInfo* m = module_at(address);
    std::string text = m ? std::format("{} 0x{:08x}", m->name, address - m->base) : hex64(address);
    if (symbol) text += std::format(" {}", symbol);
    return text;
}

// The smoke-test functions that qualify and the folded ones, then an even sample of the others, in address order. With a filter: the
// functions whose text matches, up to the sample size.
std::vector<u64> choose_functions(const GuestTables& tables, const GuestTestTables& tests, const CheckFilter& filter) {
    std::set<u64> chosen;
    const u64* begin = tests.functions;
    const u64* end = tests.functions + tests.function_count;
    if (!filter.only.empty()) {
        for (const u64* a = begin; a != end && chosen.size() < kFunctionSample; ++a)
            if (function_name(*a).contains(filter.only)) chosen.insert(*a);
        return std::vector<u64>(chosen.begin(), chosen.end());
    }
    for (const char* name : kSmokeFunctions)
        if (const u64 a = symbol_address(tables, name); a != 0 && std::binary_search(begin, end, a)) chosen.insert(a);
    chosen.insert(tests.folded_functions, tests.folded_functions + tests.folded_function_count);
    const size_t n = tests.function_count;
    const size_t want = kFunctionSample > chosen.size() ? kFunctionSample - chosen.size() : 0;
    if (n <= want) {
        chosen.insert(begin, end);
    } else {
        for (size_t k = 0; k < want; ++k) chosen.insert(tests.functions[k * n / want]);
    }
    return std::vector<u64>(chosen.begin(), chosen.end());
}

void write_function(JsonWriter& json, const FailingFunction& f) {
    json.begin_object().field("function", function_name(f.address)).field("address", hex64(f.address));
    json.field("cases", f.cases).field("result_mismatches", f.result_mismatches).field("flag_mismatches", f.flag_mismatches);
    json.key("examples").begin_array();
    for (const Example& e : f.examples) {
        json.begin_object().field("kind", e.kind).field("case", e.case_number).field("input", e.input);
        json.key("differences").begin_array();
        for (const std::string& d : e.differences) json.value(d);
        json.end_array().end_object();
    }
    json.end_array().end_object();
}

}  // namespace

bool run_function_checks(Oracle& oracle, const GuestTables& tables, const GuestTestTables& tests, const CheckFilter& filter, JsonWriter& result) {
    const auto start = std::chrono::steady_clock::now();
    if (tests.function_count == 0) fail("the generated tests list no function fit for the function-level run; run ttyd-tool recompile --stage tests");
    const u64 heap = arena_carve(kHeapSize), stack = arena_carve(kStackSize), tls = arena_carve(kTlsSize);
    for (const auto& [address, size] : {std::pair{heap, kHeapSize}, std::pair{stack, kStackSize}, std::pair{tls, kTlsSize}})
        oracle.map_host(address, size, uc::kProtRead | uc::kProtWrite);
    oracle.map_own(kSentinelPage, 0x1000, uc::kProtRead | uc::kProtExec);
    const u64 stack_top = stack + kStackSize - kMargin - 0x100;

    // The writable memory of every module: Unicorn records the stores into it, and a snapshot catches any other write.
    std::vector<Writable> writable;

    for (size_t i = 0; i < tables.module_count; ++i) {
        const GuestModuleInfo& m = tables.modules[i];
        Writable w;
        w.begin = m.base + m.data_offset;
        w.size = page_up(m.data_size + m.bss_size);
        if (!w.size) continue;
        w.pristine.assign(host(w.begin), host(w.begin) + w.size);
        oracle.watch_stores(w.begin, w.begin + w.size - 1);
        writable.push_back(std::move(w));
    }

    const std::vector<u64> chosen = choose_functions(tables, tests, filter);
    const u32 cases_per_function = filter.cases != 0 ? filter.cases : kCasesPerFunction;
    std::vector<u8> saved_heap(kHeapSize), saved_stack(kStackSize), saved_tls(kTlsSize);
    std::vector<u8> after_heap(kHeapSize), after_stack(kStackSize), after_tls(kTlsSize);
    std::vector<FailingFunction> failing;
    std::map<std::string, u64> skipped_by;
    std::vector<u64> limit_functions, never_compared;
    u64 functions_run = 0, linked_recovered = 0, cases = 0, result_mismatches = 0, flag_mismatches = 0, stray_writes = 0, rejected = 0, skipped = 0, limit_hits = 0, stores_checked = 0;
    CaseProfile report_profile;  // for describe_input: the argument registers and the first vector registers
    report_profile.x_used = 0xFF;
    report_profile.v_used = 0x3;

    // A function that native code replaces is not translated code: its dispatch entry runs the native function, which does what the platform
    // needs and not what the original instructions did, so comparing the two (with random registers) tests nothing and a native that writes
    // through its argument would fault on a random one. The list of functions stays the generated one, so the even sample of it does not move
    // when a binding is added.
    std::set<GuestFn> native_entries;
    for (const NativeBinding& binding : native_bindings()) native_entries.insert(binding.fn);
    u64 native_skipped = 0;
    for (size_t f = 0; f < chosen.size(); ++f) {
        const u64 address = chosen[f];
        const GuestFn fn = dispatch_find(address);
        if (!fn) fail("function-level run: {} has no translated entry", hex64(address));
        if (native_entries.contains(fn)) {
            ++native_skipped;
            continue;
        }
        Rng rng;
        rng.state = 0x9E3779B97F4A7C15ull ^ (address * 0xBF58476D1CE4E5B9ull);
        rng.next();
        FailingFunction record;
        record.address = address;
        u64 compared = 0, ordinary = 0;
        for (u32 n = 0; n < cases_per_function || (ordinary == 0 && n < cases_per_function + kLinkedCases); ++n) {
            check_progress_set(std::format("function {} of {}: {} case {}", f + 1, chosen.size(), function_name(address), n));
            const bool linked = n >= cases_per_function;
            if (linked) fill_linked(rng, heap);
            else fill_random(rng, host(heap), kHeapSize);
            fill_random(rng, host(stack + kStackSize - 0x2000), 0x2000);
            fill_random(rng, host(tls), kTlsSize);
            std::memcpy(saved_heap.data(), host(heap), kHeapSize);
            std::memcpy(saved_stack.data(), host(stack), kStackSize);
            std::memcpy(saved_tls.data(), host(tls), kTlsSize);

            Context in{};
            for (int k = 0; k < 8; ++k) in.x[k] = pick_argument(rng, heap, stack);
            for (int k = 8; k < 31; ++k) in.x[k] = random_integer(rng);
            if (linked)
                for (int k = 0; k <= 8; ++k) in.x[k] = k == 8 || rng.chance(70) ? buffer_pointer(rng, heap) : rng.below(65);  // x8: where a structure is returned
            in.x[30] = kSentinelPage;
            in.sp = stack_top;
            in.nzcv = rng.below(16) << 28;
            in.fpcr = rng.chance(70) ? 0 : random_fpcr(rng);
            const int fp_width = rng.chance(50) ? 32 : 64;
            for (V128& v : in.v) v = random_vector(rng, fp_width);
            in.tpidr_el0 = tls;
            in.tpidrro_el0 = tls;

            // The reference first: it works on the shared memory, so everything it did is undone before the translated run.
            oracle.stores().clear();
            oracle.write_state(in);
            const int error = oracle.run(address, kSentinelPage, kInstructionLimit);
            Context reference;
            bool usable = error == uc::kErrOk;
            if (usable) {
                oracle.read_state(reference);
                if (reference.jump_target != kSentinelPage) {
                    usable = false;
                    ++limit_hits;
                    limit_functions.push_back(address);
                }
            }
            auto undo_globals = [&] {
                std::vector<StoreRecord>& stores = oracle.stores();
                for (size_t k = stores.size(); k-- > 0;) std::memcpy(host(stores[k].address), stores[k].before, stores[k].size);
            };
            auto restore_buffers = [&] {
                std::memcpy(host(heap), saved_heap.data(), kHeapSize);
                std::memcpy(host(stack), saved_stack.data(), kStackSize);
                std::memcpy(host(tls), saved_tls.data(), kTlsSize);
            };
            if (!usable) {
                undo_globals();
                restore_buffers();
                if (error == uc::kErrInsnInvalid) {  // an exception (alignment, a trap on a path the arguments reach) is a bad input, not a finding
                    ++rejected;
                    if (record.examples.size() < kExamplesPerFunction) record.examples.push_back({n, "oracle", describe_input(report_profile, in), {"Unicorn raised " + oracle.error_text(error)}});
                } else if (error != uc::kErrOk) {
                    ++skipped;
                    ++skipped_by[oracle.error_text(error)];
                }
                continue;
            }
            std::memcpy(after_heap.data(), host(heap), kHeapSize);
            std::memcpy(after_stack.data(), host(stack), kStackSize);
            std::memcpy(after_tls.data(), host(tls), kTlsSize);
            std::vector<StoreRecord> finals = oracle.stores();  // the stores, with what the reference left there
            for (StoreRecord& s : finals) std::memcpy(s.before, host(s.address), s.size);
            undo_globals();
            restore_buffers();

            Context translated = in;
            cpu_thread_init(translated);
            guest_fpsr_write(translated, in.fpsr);
            run_with_context(fn, translated);
            translated.fpsr = guest_fpsr_read(translated);
            _mm_setcsr(0x1F80);
            translated.jump_target = reference.jump_target;  // the pc is the sentinel on both sides; a translated function leaves other data there

            ++cases, ++compared;
            ordinary += !linked;
            StateDiff diff;
            compare_states(reference, translated, diff);
            auto compare_region = [&](const char* name, const u8* now, const std::vector<u8>& want, u64 size) {
                if (std::memcmp(now, want.data(), size) == 0) return;
                // The first differing bytes (at most four) and how many differ.
                std::string text;
                u64 count = 0;
                for (u64 at = 0; at < size; ++at) {
                    if (now[at] == want[at]) continue;
                    if (++count <= 4) text += std::format("{}+0x{:x}: unicorn 0x{:02x} translated 0x{:02x}", count == 1 ? "" : "; ", at, want[at], now[at]);
                }
                diff.results.push_back(std::format("{} {} ({} bytes differ)", name, text, count));
            };
            compare_region("argument buffers", host(heap), after_heap, kHeapSize);
            compare_region("stack", host(stack), after_stack, kStackSize);
            compare_region("tls", host(tls), after_tls, kTlsSize);
            for (const StoreRecord& s : finals) {
                ++stores_checked;
                if (std::memcmp(host(s.address), s.before, s.size) != 0)
                    diff.results.push_back(std::format("global memory at {}: unicorn 0x{:02x} translated 0x{:02x} (first byte)", hex64(s.address), s.before[0], *host(s.address)));
            }
            undo_globals();
            restore_buffers();
            // Anything that changed outside the stores Unicorn saw is a write the translated code made on its own.
            u64 stray_pages = 0, first_stray = 0;
            for (Writable& w : writable) {
                if (std::memcmp(host(w.begin), w.pristine.data(), w.size) == 0) continue;
                for (u64 page = 0; page < w.size; page += 0x1000) {
                    if (std::memcmp(host(w.begin + page), w.pristine.data() + page, 0x1000) == 0) continue;
                    if (stray_pages++ == 0) first_stray = w.begin + page;
                    std::memcpy(host(w.begin + page), w.pristine.data() + page, 0x1000);
                }
            }
            if (stray_pages) {
                stray_writes += stray_pages;
                diff.results.push_back(std::format("translated-only writes in {} module pages, first at {}", stray_pages, hex64(first_stray)));
            }
            if (!diff.results.empty()) {
                ++result_mismatches, ++record.result_mismatches;
                if (record.examples.size() < kExamplesPerFunction) record.examples.push_back({n, "result", describe_input(report_profile, in), diff.results});
            }
            if (!diff.flags.empty()) {
                ++flag_mismatches, ++record.flag_mismatches;
                if (record.examples.size() < kExamplesPerFunction) record.examples.push_back({n, "flags", describe_input(report_profile, in), diff.flags});
            }
        }
        record.cases = compared;
        functions_run += compared != 0;
        linked_recovered += compared != 0 && ordinary == 0;
        if (compared == 0) never_compared.push_back(address);
        if (record.result_mismatches != 0 || record.flag_mismatches != 0 || !record.examples.empty()) failing.push_back(std::move(record));
    }

    // A narrowed run looks at what it was asked for; the full one must have compared most of what it selected.
    const u64 comparable = chosen.size() - native_skipped;
    const bool enough = functions_run > 0 && (filter.narrowed() || functions_run * 100 >= comparable * kComparedFloorPercent);
    const bool ok = result_mismatches == 0 && flag_mismatches == 0 && stray_writes == 0 && rejected == 0 && enough;
    result.key("functions").begin_object();
    result.field("narrowed", filter.narrowed());
    result.field("qualified", tests.function_count).field("selected", chosen.size()).field("ran", functions_run).field("cases", cases);
    result.field("cases_per_function", cases_per_function).field("instruction_limit", kInstructionLimit);
    result.field("result_mismatches", result_mismatches).field("flag_mismatches", flag_mismatches).field("stray_writes", stray_writes);
    result.field("oracle_rejected", rejected).field("skipped", skipped).field("instruction_limit_hits", limit_hits).field("global_stores_compared", stores_checked);
    result.field("flag_cases_accepted", u64{0}).field("functions_replaced_by_native_code", native_skipped).field("folded_functions", tests.folded_function_count);
    result.field("compared_on_linked_inputs_only", linked_recovered).field("never_compared", never_compared.size());
    result.field("compared_percent_required", kComparedFloorPercent).field("compared_enough", enough);
    result.key("never_compared_functions").begin_array();
    for (const u64 a : never_compared) result.value(function_name(a));
    result.end_array();
    result.key("accepted_flag_differences").begin_array().end_array();
    result.key("skipped_by").begin_object();
    for (const auto& [why, n] : skipped_by) result.field(why, n);
    result.end_object();
    result.key("instruction_limit_functions").begin_array();
    std::set<u64> distinct(limit_functions.begin(), limit_functions.end());
    for (const u64 a : distinct) result.value(function_name(a));
    result.end_array();
    result.field("failing_functions", failing.size());
    result.key("failing").begin_array();
    for (size_t k = 0; k < failing.size() && k < kFailingFunctionsListed; ++k) write_function(result, failing[k]);
    result.end_array();
    result.field("seconds", std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
    result.field("ok", ok);
    result.end_object();
    return ok;
}

}  // namespace ttyd
