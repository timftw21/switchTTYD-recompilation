// ttyd-tool shader --check-flow: the two control-flow emitters of the translator against each other, on the GPU, over the game's own stages (shader_census.h, DESIGN.txt step 4
// M3b).
//
// A stage with more than one block is translated twice in the translator's flow test mode (shader_translate.h: TranslateOptions::flow_test, a compute module of 32 invocations
// per workgroup over a test buffer): once as the structurizer builds it, once forced through the dispatcher loop that is valid for any graph. Every instruction that reads or
// writes anything outside the registers, predicates and flags (attributes, interpolation, textures, memory, warp operations, system registers) is replaced by a function of its
// operands in both modules (a read puts hash values in its destination registers, a write folds a hash into a sink word, KIL folds a mark in), so that the two modules compute
// the same thing exactly when they take the same paths through the blocks and compute the same registers in the same order. The stage's constant banks are filled with random
// words (the same for both), the registers, predicates and condition flags of 128 invocations with random values; a stage that has not ended after its block budget ends there,
// in both emitters alike, with a timeout word set. The two final states (every register, predicate, flag, the sink, the timeout word and a hash of the path of blocks of every
// invocation) are compared.
//
// Which stages. By default one stage per distinct control-flow shape (shader_flow_shape: everything either emitter reads from the block graph; the bodies go through the same
// instruction translation in both): the representative is the first stage of the shape in file order, and the report says how many stages each shape covers. `--every-stage` runs
// every stage instead (the baseline the shape run is measured against). A stage the structurizer cannot take (a compute stage with a BRX, an irregular merge) has only the
// dispatcher: with `--every-stage` it is run once (it must compile and end), by default it is counted and not run (its module is made and accepted by the driver by
// `shader --translate --create`).
//
// What is not done again. A test (both modules of a stage, the inputs) that passed is recorded by the hash of its content, with the translator version and the driver (shader_record.h):
// a run repeats only the tests the record lacks and a fixed one in 32 of those it has, and `--full` repeats everything. The driver's compile of the modules runs on up to three
// threads (`--threads`, default 3) fed from one queue by the thread that translates; their results are taken in the order the stages are, so the counts, the report and the first
// problems are the same whatever the timing. Translating, validating, running on the GPU and comparing are one thread.
//
// How a disagreement is judged. The registers are compared bit for bit, except that two NaNs (whatever their payloads) and two zeros (whatever their signs) count apart, and they
// are the compiler's: the hash of an external takes its operands with NaNs and zeros made canonical, and MUFU is an external (the driver's transcendentals are not bit-identical
// between two compilations of one module). The first version of this check, which hashed raw bits and ran MUFU, found 6 stages "disagreeing" that way and 1 that really cascaded
// from a 1-ulp MUFU difference. Debugging aids, for finding where two forms part: TTYD_FLOW_DUMP=<folder> writes both modules of every stage run; TTYD_FLOW_STOP=<n> cuts
// the stage before its instruction n (an EXIT there), so that the first n for which a stage disagrees names the instruction.
//
// What it proves: the structurizer and the dispatcher agree on the stages it runs, that is, the structured control flow is the flow of the program. It cannot say that the flow of
// the program is right (that is the decoder's and the block builder's reading of the branch instructions: the structurizer and the dispatcher share it), and it cannot say anything
// about operations whose result depends on which lanes are active (they are replaced by hashes here; `shader --check-mem` tests those).

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <format>
#include <map>
#include <memory>
#include <print>
#include <set>

#include "common/memory.h"
#include "common/sha256.h"
#include "graphics/shader_census.h"
#include "graphics/shader_check_gpu.h"
#include "graphics/shader_create.h"
#include "graphics/shader_record.h"
#include "graphics/shader_translate.h"
#include "graphics/spirv_tools.h"

namespace ttyd {

namespace {

constexpr u32 kGroups = 4;
constexpr u32 kLanes = 32;

struct Rng {
    u64 state;
    explicit Rng(u64 seed) : state(seed) {}
    u64 next() {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        return state * 0x2545F4914F6CDD1Dull;
    }
    u32 below(u32 n) { return static_cast<u32>(next() % n); }
};

u32 random_value(Rng& r) {
    static const u32 special[] = {0, 1, 0xFFFFFFFFu, 0x7FFFFFFFu, 0x80000000u, 0x3F800000u, 0xBF800000u, 0x40000000u, 0x7F800000u, 0x7FC00000u, 0x00000001u, 0x3F000000u, 0x41200000u, 0x437F0000u};
    switch (r.below(8)) {
        case 0: return r.below(8);
        case 1: return r.below(64);
        case 2: return (r.below(2) << 31) | ((127 - 6 + r.below(14)) << 23) | (static_cast<u32>(r.next()) & 0x7FFFFF);
        case 3: return special[r.below(sizeof special / sizeof special[0])];
        case 4: return static_cast<u32>(r.next());
        case 5: return 0u - r.below(16);
        case 6: return r.below(1024) * 4;
        default: return r.below(2) ? 0u : 1u;
    }
}

// The highest register an instruction of the stage names (with room for the vector forms), so the test buffer holds every register the stage uses.
u32 register_count(const ShaderStage& stage) {
    u32 highest = 0;
    for (const MxInst& i : stage.code.insts) {
        if (!i.known()) continue;
        for (u32 r : {i.rd(), i.ra(), i.rb(), i.rc()})
            if (r < kMxRZ) highest = std::max(highest, r);
    }
    return std::min<u32>(kMxRZ, highest + 9);
}

struct Totals {
    u64 compared = 0, dispatcher_only_run = 0, declined = 0, refused = 0, mismatches = 0, invalid = 0, nan_payload_only_stages = 0, zero_sign_only_stages = 0;
    u64 compared_with_budget_hits = 0, dispatcher_only_with_budget_hits = 0;
    u64 lanes_timed_out_in_both = 0, lanes_timed_out_in_one_form_only = 0;
    u64 by_kind_compared[kShaderKindCount] = {};
    u64 module_bytes = 0, modules_run = 0;
    double translate_seconds = 0, run_seconds = 0, compile_seconds = 0, validate_seconds = 0, shape_pass_seconds = 0;
    std::vector<std::string> problems;
};

// One stage's test, from its translation to its comparison: the two modules go to the compile threads, and the thread that translates takes the results in stage order.
struct Test {
    std::string hash;  // the stage's
    u32 slot = 0;
    u32 n = 0, stride = 0, banks_used = 0;
    u64 seed = 0;
    bool dispatcher_only = false;
    TranslateResult a, b;
    u64 ticket_a = 0, ticket_b = 0;
    std::string key;  // the record's: the content of both modules and of the inputs
    bool recorded = false;
};

}  // namespace

int command_shader_check_flow(const InstallPaths& paths, const ShaderOptions& options, JsonWriter& result) {
    using Clock = std::chrono::steady_clock;
    const auto started = Clock::now();
    CheckGpu gpu;
    Totals t;
    u64 distinct = 0, single_block = 0, not_translated = 0, malformed = 0;
    // the record of flow tests that passed (a salted run, which measures cold work, neither reads nor writes it; nor does `--full` with `--only`, which would replace it by a few stages)
    const bool records_on = options.salt == 0 && !(options.full && !options.only.empty());
    const fs::path directory = paths.local / "shaders";
    const fs::path dump = environment_path("TTYD_FLOW_DUMP");
    ShaderRecord flow_record(directory / "flow.tsv", std::format("translator {}; {}; {}", kShaderTranslatorVersion, kShaderSetLayoutTag, vk_driver_key()), options.full || !records_on);
    RecordCounts tests;  // the tests of the run: from the record, sampled again, done now
    CompileQueue compiler([&](ShaderKind, const std::vector<u32>& spirv, VkShaderEXT& shader, std::string& error) { return gpu.compile(spirv, shader, error); }, options.threads, 8);
    std::deque<Test> pending;

    // Translates one multi-block stage into its two test modules, decides from the record whether they need running, and sends them to the compile threads.
    auto prepare = [&](const ShaderBlob& blob, const ShaderStage& stage, const TranslateResult& base) {
        // alu_test supplies a compute entry point. Keep the original stage kind for control flow, including pixel BRX switches.
        ShaderStage module_stage = stage;
        if (const char* stop = std::getenv("TTYD_FLOW_STOP")) {  // a debugging aid: the stage cut off before instruction number `stop` (an EXIT put there), to find where two forms part
            const size_t at = std::strtoul(stop, nullptr, 0);
            if (at < module_stage.code.insts.size()) {
                module_stage.code.insts.resize(at + 1);
                module_stage.code.insts[at] = mx_decode(0xE30000000007000Full, module_stage.code.insts[at].offset);
            }
        }
        Test test;
        test.hash = blob.hash;
        test.slot = blob.slot;
        test.n = register_count(stage);
        test.stride = test.n + 14;
        test.banks_used = base.iface.banks_used;
        TranslateOptions structured, dispatcher;
        structured.alu_test = dispatcher.alu_test = true;
        structured.flow_test = dispatcher.flow_test = true;
        structured.test_register_count = dispatcher.test_register_count = test.n;
        dispatcher.force_dispatcher = true;
        structured.no_flush_tracking = dispatcher.no_flush_tracking = options.flush_compare;  // --flush-compare: both forms with every flush written out
        structured.cache_salt = dispatcher.cache_salt = options.salt;  // a salted run is new to the driver's shader cache too (a cold compile time)
        const auto t0 = Clock::now();
        test.a = translate_shader(module_stage, structured);
        test.dispatcher_only = test.a.ok && test.a.iface.tier == FlowTier::Dispatcher;
        if (test.a.ok && test.a.iface.tier != base.iface.tier && !std::getenv("TTYD_FLOW_STOP")) {
            ++t.declined;
            if (t.problems.size() < 20) t.problems.push_back(std::format("{}: the flow test selected a different control flow tier from the game", blob.hash.substr(0, 12)));
            return;
        }
        if (!test.dispatcher_only) test.b = translate_shader(module_stage, dispatcher);
        t.translate_seconds += std::chrono::duration<double>(Clock::now() - t0).count();
        if (!test.a.ok || (!test.dispatcher_only && !test.b.ok)) {
            ++t.declined;
            if (t.problems.size() < 20)
                t.problems.push_back(std::format("{}: the flow test module was declined: {}", blob.hash.substr(0, 12),
                                                 !test.a.ok ? (test.a.iface.unsupported.empty() ? test.a.error : test.a.iface.unsupported[0].what) : (test.b.iface.unsupported.empty() ? test.b.error : test.b.iface.unsupported[0].what)));
            return;
        }
        // The inputs are a function of the stage's hash (and `--salt`), not of the order the stages are run in: a stage that disagrees disagrees again when it is run alone, and a
        // representative of a shape gets the inputs it would have in a run of every stage.
        test.seed = std::stoull(blob.hash.substr(0, 16), nullptr, 16) ^ (u64{options.salt} * 0x9E3779B97F4A7C15ull) ^ 0xF10B7E57ull;
        // The record's key: both modules, and everything else the outcome depends on (the seed makes the inputs, the banks the stage reads are filled from it).
        {
            Sha256 sha;
            auto feed = [&](const void* data, size_t bytes) { sha.update({static_cast<const u8*>(data), bytes}); };
            feed(test.a.spirv.data(), test.a.spirv.size() * 4);
            feed(test.b.spirv.data(), test.b.spirv.size() * 4);
            const u64 extra[4] = {test.seed, test.n, test.banks_used, (u64{kGroups} << 32) | kLanes};
            feed(extra, sizeof extra);
            test.key = hex(sha.finish());
        }
        test.recorded = flow_record.has(test.key);
        ++tests.total;
        if (test.recorded && !ShaderRecord::sampled(test.key)) {
            ++tests.from_record;
            // the record answers for the pair: it counts as compared (or as a dispatcher-only run) without being run
            if (test.dispatcher_only) ++t.dispatcher_only_run;
            else {
                ++t.compared;
                ++t.by_kind_compared[blob.slot];
            }
            return;
        }
        (test.recorded ? tests.sampled : tests.done) += 1;
        // the validator first, here: a module it rejects is never handed to the driver
        for (const TranslateResult* module : {&test.a, &test.b}) {
            if (module->spirv.empty()) continue;
            std::string message;
            bool available = true;
            const auto v0 = Clock::now();
            const bool valid = spirv_validate(module->spirv, message, available);
            t.validate_seconds += std::chrono::duration<double>(Clock::now() - v0).count();
            if (!valid && available) {
                ++t.invalid;
                if (test.recorded) flow_record.remove(test.key);
                if (t.problems.size() < 20) t.problems.push_back(std::format("{}: the flow test module is not valid SPIR-V: {}", blob.hash.substr(0, 12), message.substr(0, message.find('\n'))));
                return;
            }
        }
        if (!dump.empty()) {  // a debugging aid: the two modules of the stage written to a folder (local, temporary)
            for (const auto& [name, module] : {std::pair<const char*, const TranslateResult*>{"structured", &test.a}, {"dispatcher", &test.b}}) {
                if (module->spirv.empty()) continue;
                const std::span<const u32> words(module->spirv);
                write_file(dump / (blob.hash.substr(0, 12) + "-" + name + ".spv"), {reinterpret_cast<const u8*>(words.data()), words.size_bytes()});
            }
        }
        test.ticket_a = compiler.submit(ShaderKind::Compute, test.a.spirv);
        if (!test.dispatcher_only) test.ticket_b = compiler.submit(ShaderKind::Compute, test.b.spirv);
        pending.push_back(std::move(test));
    };

    // Takes the oldest test's modules from the compile threads, runs them on the inputs and compares the two final states.
    auto finish = [&]() {
        Test test = std::move(pending.front());
        pending.pop_front();
        const u32 n = test.n, stride = test.stride;
        const std::string name = test.hash.substr(0, 12);
        CompileQueue::Result ra = compiler.wait(test.ticket_a), rb;
        if (!test.dispatcher_only) rb = compiler.wait(test.ticket_b);
        t.compile_seconds += ra.seconds + rb.seconds;
        auto refused = [&](const CompileQueue::Result& r) {
            if (r.ok) return false;
            ++t.refused;
            if (t.problems.size() < 20) t.problems.push_back(std::format("{}: the driver refused the module: {}", name, r.error));
            return true;
        };
        const bool bad_a = refused(ra), bad_b = !test.dispatcher_only && refused(rb);
        auto release_both = [&] {
            if (ra.ok) gpu.release(ra.shader);
            if (rb.ok) gpu.release(rb.shader);
        };
        // a test the record held that fails when it is sampled again is dropped from the record: it no longer tells the truth
        auto forget = [&] {
            if (test.recorded) flow_record.remove(test.key);
        };
        if (bad_a || bad_b) {
            release_both();
            forget();
            return;
        }
        // the inputs: a function of the seed alone
        Rng rng(test.seed);
        std::vector<u32> input(u64{kGroups} * kLanes * stride);
        for (u32 lane = 0; lane < kGroups * kLanes; ++lane) {
            u32* at = input.data() + u64{lane} * stride;
            for (u32 i = 0; i < n; ++i) at[i] = random_value(rng);
            for (u32 i = 0; i < 11; ++i) at[n + i] = rng.below(2);
            at[n + 11] = at[n + 12] = at[n + 13] = 0;
        }
        for (u32 bank = 0; bank < 18; ++bank) {
            if (bank == 1 || !(test.banks_used & (1u << bank))) continue;
            u32* words = gpu.bank_words(bank);
            for (u32 w = 0; w < 16384; ++w) words[w] = random_value(rng);
        }
        auto run = [&](VkShaderEXT shader, const TranslateResult& module, std::vector<u32>& output) -> bool {
            std::memcpy(gpu.test_words(), input.data(), input.size() * 4);
            t.module_bytes += module.spirv.size() * 4;
            ++t.modules_run;
            const auto r0 = Clock::now();
            std::string error;
            const bool ok = gpu.dispatch(shader, kGroups, error);
            t.run_seconds += std::chrono::duration<double>(Clock::now() - r0).count();
            if (!ok) {
                ++t.refused;
                if (t.problems.size() < 20) t.problems.push_back(std::format("{}: the module did not run: {}", name, error));
                return false;
            }
            output.assign(gpu.test_words(), gpu.test_words() + input.size());
            return true;
        };
        std::vector<u32> out_a, out_b;
        const bool ran_a = run(ra.shader, test.a, out_a);
        const bool ran_b = ran_a && !test.dispatcher_only && run(rb.shader, test.b, out_b);
        release_both();
        if (!ran_a || (!test.dispatcher_only && !ran_b)) {
            forget();
            return;
        }
        bool any_timeout = false;
        for (u32 lane = 0; lane < kGroups * kLanes; ++lane) any_timeout |= out_a[u64{lane} * stride + n + 12] != 0;
        if (test.dispatcher_only) {
            ++t.dispatcher_only_run;
            if (any_timeout) ++t.dispatcher_only_with_budget_hits;
            if (records_on) flow_record.add(test.key);
            return;
        }
        ++t.compared;  // (a test the record answered for was counted when it was taken; this one was run)
        ++t.by_kind_compared[test.slot];
        if (any_timeout) ++t.compared_with_budget_hits;
        // the budget: whether an invocation ran out of it is a word of the state that is compared; the lanes are counted here
        u64 one_form_here = 0;
        for (u32 lane = 0; lane < kGroups * kLanes; ++lane) {
            const bool in_a = out_a[u64{lane} * stride + n + 12] != 0, in_b = out_b[u64{lane} * stride + n + 12] != 0;
            if (in_a && in_b) ++t.lanes_timed_out_in_both;
            else if (in_a != in_b) ++one_form_here;
        }
        t.lanes_timed_out_in_one_form_only += one_form_here;
        // The first difference that is not two NaNs or two zeros: which payload a NaN keeps and which sign a zero has are the compiler's (a multiply by one dropped, an add that
        // returns the canonical NaN, the maximum of -0 and +0), as `--check-alu` also treats any NaN as any NaN. They are counted apart (the stages, and the first one is listed).
        bool nan_only = false, zero_only = false, strict = false;
        for (size_t k = 0; k < out_a.size(); ++k) {
            if (out_a[k] == out_b[k]) continue;
            const u64 lane = k / stride, word = k % stride;
            auto is_nan = [](u32 v) { return (v & 0x7F800000u) == 0x7F800000u && (v & 0x007FFFFFu) != 0; };
            auto is_zero = [](u32 v) { return (v & 0x7FFFFFFFu) == 0; };
            if (word < n && is_zero(out_a[k]) && is_zero(out_b[k])) {
                if (!zero_only && t.problems.size() < 20) t.problems.push_back(std::format("{}: lane {} R{}: two zeros, structured 0x{:08x}, dispatcher 0x{:08x} (input 0x{:08x})", name, lane, word, out_a[k], out_b[k], input[k]));
                zero_only = true;
                continue;
            }
            if (word < n && is_nan(out_a[k]) && is_nan(out_b[k])) {
                if (!nan_only && t.problems.size() < 20) t.problems.push_back(std::format("{}: lane {} R{}: two NaNs, structured 0x{:08x}, dispatcher 0x{:08x} (input 0x{:08x})", name, lane, word, out_a[k], out_b[k], input[k]));
                nan_only = true;
                continue;
            }
            ++t.mismatches;
            strict = true;
            if (t.problems.size() < 20) {
                const u64 base_word = lane * stride;
                std::string registers;  // every register of that lane the stage changed in either form: input, structured, dispatcher
                for (u32 r = 0; r < n && registers.size() < 900; ++r) {
                    const u32 in_v = input[base_word + r], a_v = out_a[base_word + r], b_v = out_b[base_word + r];
                    if (in_v != a_v || in_v != b_v) registers += std::format(" R{}={:08x}/{:08x}/{:08x}", r, in_v, a_v, b_v);
                }
                t.problems.push_back(std::format("{}: lane {}: registers (input/structured/dispatcher):{}", name, lane, registers));
                t.problems.push_back(std::format("{}: lane {} word {} ({}): structured 0x{:08x}, dispatcher 0x{:08x}, the register's input 0x{:08x}; path hash 0x{:08x} against 0x{:08x}, timeout {} against {}", name, lane, word,
                                                 word < n ? "register" : (word < n + 7 ? "predicate" : (word < n + 11 ? "flag" : (word == n + 11 ? "sink" : (word == n + 12 ? "timeout" : "path")))), out_a[k], out_b[k], word < n ? input[k] : 0u,
                                                 out_a[base_word + n + 13], out_b[base_word + n + 13], out_a[base_word + n + 12], out_b[base_word + n + 12]));
            }
            break;
        }
        if (strict || one_form_here) {
            nan_only = zero_only = false;
            forget();
        } else if (records_on) {
            flow_record.add(test.key);  // it passed
        }
        if (nan_only) ++t.nan_payload_only_stages;
        if (zero_only) ++t.zero_sign_only_stages;
    };
    auto test_stage = [&](const ShaderBlob& blob, const ShaderStage& stage, const TranslateResult& base) {
        prepare(blob, stage, base);
        while (pending.size() > 3) finish();
    };

    struct Shape {
        std::string representative;  // the hash of the first stage with this shape
        u64 stages = 0;
        FlowTier tier = FlowTier::Structured;
        bool tier_differs = false;   // two stages of the shape took different forms (the shape would not say which emitter runs)
    };
    std::map<std::vector<u32>, Shape> shapes;
    u64 dispatcher_stages = 0, shape_conflicts = 0;
    std::set<std::vector<u32>> dispatcher_shapes;
    if (options.every_stage) {
        shader_blobs_for_each(paths, [&](const ShaderBlob& blob) {
            if (!options.only.empty() && !blob.hash.starts_with(options.only)) return;
            ++distinct;
            ShaderStage stage;
            std::string problem;
            if (!shader_blob_to_stage(blob, stage, problem)) {
                ++malformed;
                return;
            }
            const TranslateResult base = translate_shader(stage);
            if (!base.ok) {
                ++not_translated;
                return;
            }
            if (base.iface.blocks <= 1) {
                ++single_block;
                return;
            }
            test_stage(blob, stage, base);
        });
    } else {
        // pass 1: every stage's shape (no GPU), pass 2: the representatives
        std::set<std::string> representatives;
        const auto pass_started = Clock::now();
        shader_blobs_for_each(paths, [&](const ShaderBlob& blob) {
            if (!options.only.empty() && !blob.hash.starts_with(options.only)) return;
            ++distinct;
            ShaderStage stage;
            std::string problem;
            if (!shader_blob_to_stage(blob, stage, problem)) {
                ++malformed;
                return;
            }
            const TranslateResult base = translate_shader(stage);
            if (!base.ok) {
                ++not_translated;
                return;
            }
            if (base.iface.blocks <= 1) {
                ++single_block;
                return;
            }
            std::vector<u32> shape = shader_flow_shape(stage);
            if (shape.empty()) {
                ++malformed;
                return;
            }
            if (base.iface.tier == FlowTier::Dispatcher) {
                ++dispatcher_stages;
                dispatcher_shapes.insert(shape);
                return;
            }
            auto [it, inserted] = shapes.try_emplace(shape);
            Shape& s = it->second;
            if (inserted) {
                s.representative = blob.hash;
                s.tier = base.iface.tier;
                representatives.insert(blob.hash);
            } else if (s.tier != base.iface.tier) {
                s.tier_differs = true;
                ++shape_conflicts;
            }
            ++s.stages;
        });
        t.shape_pass_seconds = std::chrono::duration<double>(Clock::now() - pass_started).count();
        shader_blobs_for_each(paths, [&](const ShaderBlob& blob) {
            if (!representatives.contains(blob.hash)) return;
            ShaderStage stage;
            std::string problem;
            if (!shader_blob_to_stage(blob, stage, problem)) return;
            const TranslateResult base = translate_shader(stage);
            if (base.ok) test_stage(blob, stage, base);
        });
    }
    while (!pending.empty()) finish();
    if (records_on) flow_record.save();
    const bool ok = tests.total != 0 && not_translated == 0 && t.mismatches == 0 && t.declined == 0 && t.refused == 0 && malformed == 0 && t.invalid == 0 && shape_conflicts == 0 && t.lanes_timed_out_in_one_form_only == 0;
    const double total_seconds = std::chrono::duration<double>(Clock::now() - started).count();
    result.field("mode", "check_flow").field("ok", ok).field("which", options.every_stage ? "every stage" : "one stage per control-flow shape");
    result.key("stages").begin_object().field("distinct", distinct).field("not_translated", not_translated).field("single_block", single_block).field("malformed", malformed);
    result.field("compared_structured_against_dispatcher", t.compared).field("dispatcher_only_run_once", t.dispatcher_only_run).end_object();
    result.key("tests").begin_object().field("total", tests.total).field("from_record", tests.from_record).field("sampled_again", tests.sampled).field("run_now", tests.done);
    result.field("record", records_on ? (options.full ? "ignored (--full)" : "used") : "not used (salted run, or --full with --only)").field("compile_threads", compiler.threads());
    result.field("note", "the counts of budget hits and by_kind below are of the tests run now; the record does not keep them").end_object();
    if (!options.every_stage) {
        u64 covered = 0, largest = 0;
        for (const auto& [shape, s] : shapes) {
            covered += s.stages;
            largest = std::max(largest, s.stages);
        }
        result.key("shapes").begin_object().field("distinct_shapes_the_structurizer_takes", shapes.size()).field("stages_they_cover", covered).field("stages_in_the_largest_shape", largest);
        result.field("shapes_compared", t.compared).field("shapes_whose_stages_took_different_forms", shape_conflicts);
        result.field("stages_only_the_dispatcher_takes_not_run", dispatcher_stages).field("their_distinct_shapes", dispatcher_shapes.size()).end_object();
    }
    result.field("mismatching_stages", t.mismatches).field("stages_that_differ_only_in_the_payload_of_a_nan", t.nan_payload_only_stages).field("stages_that_differ_only_in_the_sign_of_a_zero", t.zero_sign_only_stages);
    result.field("test_modules_declined", t.declined).field("test_modules_invalid", t.invalid).field("test_modules_refused_by_the_driver", t.refused);
    result.key("block_budget").begin_object().field("stages_compared_where_an_invocation_reached_it", t.compared_with_budget_hits).field("dispatcher_only_stages_where_an_invocation_reached_it", t.dispatcher_only_with_budget_hits);
    result.field("invocations_that_reached_it_in_both_forms", t.lanes_timed_out_in_both).field("invocations_that_reached_it_in_one_form_only", t.lanes_timed_out_in_one_form_only).end_object();
    result.key("compared_by_kind").begin_object();
    for (u32 k = 0; k < kShaderKindCount; ++k) result.field(shader_kind_name(static_cast<ShaderKind>(k)), t.by_kind_compared[k]);
    result.end_object();
    result.key("timing").begin_object().field("translate_test_modules_seconds", t.translate_seconds).field("validate_test_modules_seconds", t.validate_seconds).field("shape_pass_seconds", t.shape_pass_seconds);
    result.field("gpu_dispatch_seconds", t.run_seconds).field("driver_compile_seconds_summed_over_threads", t.compile_seconds).field("test_modules_run", t.modules_run);
    result.field("test_module_bytes", t.module_bytes).field("total_seconds", total_seconds).end_object();
    result.key("memory").begin_object().field("peak_private_bytes", memory_use().peak_private_bytes).field("peak_working_set_bytes", memory_use().peak_working_set).end_object();
    result.key("first_problems").begin_array();
    for (const std::string& p : t.problems) result.value(p);
    result.end_array();
    std::println(stderr, "shader check-flow ({}): {} stages, {} compared (structured against dispatcher), {} dispatcher only run, {} single block, {} not translated, {} mismatches, {} declined, {} refused; {:.1f} s",
                 options.every_stage ? "every stage" : "one per shape", distinct, t.compared, t.dispatcher_only_run, single_block, not_translated, t.mismatches, t.declined, t.refused, total_seconds);
    std::println(stderr, "tests: {} ({} from the record, {} sampled again, {} run now), {} compile threads", tests.total, tests.from_record, tests.sampled, tests.done, compiler.threads());
    if (!options.every_stage) std::println(stderr, "shapes: {} distinct (structurizer), {} dispatcher-only stages in {} shapes", shapes.size(), dispatcher_stages, dispatcher_shapes.size());
    return ok ? 0 : 1;
}

}  // namespace ttyd
