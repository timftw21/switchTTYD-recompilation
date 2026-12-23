#include "recompiler/recompile.h"

#include <chrono>
#include <fstream>
#include <print>

#include "common/memory.h"
#include "install/supported.h"
#include "recompiler/analysis.h"
#include "recompiler/analysis_report.h"
#include "recompiler/emit.h"
#include "recompiler/hints.h"
#include "recompiler/link.h"
#include "system/bindings.h"

namespace ttyd {

namespace {

double seconds_since(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

}  // namespace

LinkedProgram load_linked_program(const InstallPaths& paths, const Hints& hints) {
    // Load order: main, subsdk0, sdk (rtld is replaced by this loader). subsdk0 is never placed; its
    // exports turn main's movie:: imports into native bindings.
    std::vector<LinkInput> inputs;
    const std::pair<const char*, std::string_view> modules[] = {
        {"main", supported::main_module_id}, {"subsdk0", supported::subsdk0_module_id}, {"sdk", supported::sdk_module_id}};
    for (const auto& [name, expected_id] : modules) {
        const fs::path path = paths.local / "exefs" / name;
        if (!fs::exists(path)) fail("{} not found; run ttyd-tool extract first", display(path));
        LinkInput in;
        in.nso = load_nso(read_file(path), name);
        if (in.nso.module_id_text() != expected_id)
            fail("{} has module ID {}, the supported build has {}", name, in.nso.module_id_text(), expected_id);
        in.info = analyze_module(in.nso);
        in.translated = std::string_view(name) != "subsdk0";
        inputs.push_back(std::move(in));
    }
    return link_program(std::move(inputs), hints.native_exports());
}

fs::path hints_path(const InstallPaths& paths) { return paths.knowledge / "hints" / "recompiler_hints.tsv"; }

int command_recompile(const InstallPaths& paths, std::string_view stage, std::string_view only_module, JsonWriter& result, const GenerateSettings& settings) {
    if (stage != "link" && stage != "analysis" && stage != "generate" && stage != "tests" && stage != "all")
        fail("unknown stage '{}': use link, analysis, generate, tests or all", stage);
    const bool generate = stage == "generate" || stage == "all";
    // The CPU tests hold the emitter's output too: written once (--stage tests), they follow every later generation, or cpu --unicorn would pass on
    // the code of an older emitter. An installation never writes them, so players do not build them, and a mod build leaves them alone.
    const bool tests = stage == "tests" || (stage == "all" && settings.mods.empty() && fs::exists(paths.local / "generated_tests" / "sources.cmake"));
    if (!generate && !settings.mods.empty()) fail("--mod requires --stage all or generate");
    if ((generate || tests) && !only_module.empty()) fail("{} needs both modules: leave --module out", stage);
    const auto start = std::chrono::steady_clock::now();
    const Hints hints = load_hints(hints_path(paths));

    std::println(stderr, "recompile: loading and linking main and sdk");
    const LinkedProgram program = load_linked_program(paths, hints);
    if (!only_module.empty() && !program.find(only_module)) fail("unknown module '{}'", only_module);
    const fs::path out = paths.local / "recompiler";
    write_linked_images(program, out);
    JsonWriter layout;
    describe_layout(program, layout);
    write_text(out / "layout.json", layout.text());
    std::println(stderr, "recompile: linked in {:.1f} s", seconds_since(start));

    result.field("stage", std::string(stage));
    result.key("layout").begin_object();
    result.field("file", display(out / "layout.json"));
    result.key("modules").begin_array();
    for (size_t i = 0; i < program.modules.size(); ++i) {
        const LinkedModule& m = program.modules[i];
        result.begin_object().field("name", m.nso.name).field("base", std::format("0x{:016x}", m.base));
        result.field("size", program.layout.modules[i].size).field("image", display(out / (m.nso.name + ".image"))).end_object();
    }
    result.end_array();
    result.field("bindings_base", std::format("0x{:016x}", program.layout.bindings_base));
    result.field("bindings_end", std::format("0x{:016x}", program.layout.bindings_end));
    result.field("bindings", program.bindings.size());
    result.end_object();
    if (stage == "link") {
        result.field("ok", true);
        return 0;
    }

    std::println(stderr, "recompile: analysing main and sdk");
    const ProgramAnalysis analysis = analyze_program(program, hints, only_module);
    std::println(stderr, "recompile: analysed in {:.1f} s; writing results", seconds_since(start));
    write_analysis_files(analysis, out / "analysis");
    describe_analysis(analysis, hints, result);
    bool generated_ok = true;
    if (generate && analysis.ok()) {
        std::println(stderr, "recompile: generating C++ in {:.1f} s", seconds_since(start));
        GenerateOptions options;
        options.out_dir = paths.local / "generated";
        options.mods = settings.mods;
        options.shard_window = settings.shard_window;
        options.annotate = settings.annotate;
        options.native = native_binding_symbols();
        options.native_wrapping = native_binding_wrappers();
        std::ifstream profile(paths.knowledge / "hints" / "hot_functions.txt");
        for (std::string name; profile >> name;) options.hot.insert(name);
        generated_ok = generate_program(analysis, hints, options, result);
        std::println(stderr, "recompile: generated in {:.1f} s", seconds_since(start));
    }
    if (tests && analysis.ok()) {
        std::println(stderr, "recompile: generating the CPU test sources in {:.1f} s", seconds_since(start));
        GenerateOptions options;
        options.out_dir = paths.local / "generated_tests";
        options.native = native_binding_symbols();
        generated_ok &= generate_tests(analysis, hints, options, result);
        std::println(stderr, "recompile: generated in {:.1f} s", seconds_since(start));
    }
    // Peak memory of the whole run, last in the result: it is the one part that differs between runs.
    const MemoryUse use = memory_use();
    const bool within_budget = use.within_budget(kMemoryBudget);
    result.key("memory").begin_object();
    result.field("peak_private_bytes", use.peak_private_bytes).field("peak_working_set_bytes", use.peak_working_set);
    result.field("budget_bytes", kMemoryBudget).field("within_budget", within_budget).end_object();
    const bool ok = analysis.ok() && within_budget && generated_ok;
    result.field("ok", ok);
    return ok ? 0 : 1;
}

}  // namespace ttyd
