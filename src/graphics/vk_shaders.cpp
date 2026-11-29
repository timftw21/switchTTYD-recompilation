// The game's shader stages as Vulkan shader objects (vk_shaders.h).

#include "graphics/vk_shaders.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <format>
#include <tuple>
#include <unordered_map>

#include "common/sha256.h"
#include "diagnostics/perf.h"
#include "graphics/nvn_internal.h"
#include "graphics/shader_census.h"
#include "graphics/nvn_objects.h"
#include "graphics/vk_diag.h"

namespace ttyd {

namespace {

constexpr u32 kWorkers = 3;       // the limit the CompileQueue has: the driver's compile on at most three threads
constexpr u32 kSharedWords = 8192;  // the shared memory of a compute stage, in words: Maxwell's limit for a block is 48 KiB, and no word of the game's files says what a stage needs
                                    // (the BNSH reflection has the workgroup size and no shared memory size), so a stage gets 32 KiB, which Vulkan guarantees and the game's
                                    // static offsets (at most 4 KiB) fit in

struct Shaders {
    fs::path directory, cache_directory;
    bool loaded = false;
    std::vector<std::unique_ptr<ShaderRow>> rows;
    std::unordered_map<u64, std::vector<ShaderRow*>> by_head;
    std::mutex identify_lock;
    struct Resolved {
        u64 head;
        const ShaderRow* row;
    };
    std::unordered_map<u64, Resolved> by_address;
    std::map<std::tuple<const ShaderRow*, u32, u32, u32, u32, u32>, std::unique_ptr<ShaderRow>> variants;  // stages with integer vertex inputs or integer textures (under `lock`)
    u64 variant_count = 0;
    // the workers
    std::mutex lock;
    std::condition_variable work_ready, result_ready;
    std::deque<ShaderRow*> jobs;
    std::vector<std::thread> workers;
    bool stop = false;
    std::unique_ptr<ShaderObjectCreator> creator;
    // counters (under `lock`)
    u64 requested = 0, from_binary = 0, from_spirv = 0, failed = 0, binaries_written = 0, binary_bytes_written = 0, binary_bytes_read = 0;
    double spirv_seconds = 0, binary_seconds = 0;
    u64 waits = 0;
    double wait_seconds = 0;
    u64 identify_calls = 0, identified = 0, identified_by_blob_hash = 0, not_found = 0, bindless_stages = 0;
};

Shaders& shaders() {
    static Shaders* s = new Shaders();  // never destroyed: the process ends with the device still up, and the objects go with it
    return *s;
}

std::vector<std::string_view> split_tabs(std::string_view line) {
    std::vector<std::string_view> out;
    size_t from = 0;
    for (;;) {
        const size_t tab = line.find('\t', from);
        out.push_back(line.substr(from, tab == std::string_view::npos ? std::string_view::npos : tab - from));
        if (tab == std::string_view::npos) break;
        from = tab + 1;
    }
    return out;
}

u32 location_mask(std::string_view text) {  // "5:f:0,4:f:0": generic attribute locations
    u32 mask = 0;
    size_t from = 0;
    while (from < text.size()) {
        const size_t comma = std::min(text.find(',', from), text.size());
        const std::string_view item = text.substr(from, comma - from);
        const size_t colon = item.find(':');
        if (colon != std::string_view::npos && colon > 0) {
            const u32 location = static_cast<u32>(std::strtoul(std::string(item.substr(0, colon)).c_str(), nullptr, 10));
            if (location < 32) mask |= 1u << location;
        }
        from = comma + 1;
    }
    return mask;
}

std::vector<u32> offsets_of(std::string_view text, bool& indirect) {  // "20,28,30*" (hex byte offsets, a trailing * for a register offset), "-" for none
    std::vector<u32> out;
    indirect = false;
    if (text == "-") return out;
    size_t from = 0;
    while (from < text.size()) {
        const size_t comma = std::min(text.find(',', from), text.size());
        std::string item(text.substr(from, comma - from));
        if (!item.empty() && item.back() == '*') {
            indirect = true;
            item.pop_back();
        }
        if (!item.empty()) out.push_back(static_cast<u32>(std::strtoul(item.c_str(), nullptr, 16)));
        from = comma + 1;
    }
    return out;
}

std::string cache_key(const Shaders& s) {
    Sha256 sha;
    auto feed = [&](std::string_view text) { sha.update({reinterpret_cast<const u8*>(text.data()), text.size()}); };
    // The module set (shaders or shaders-guard) and the guard's budget: a guarded stage has the same hash as the plain one, and its binary must never stand in for it (a
    // guard that trips with no flag buffer would store to address 0).
    feed(s.directory.filename().string());
    const u32 budget = vk_diag_guard_budget();
    sha.update({reinterpret_cast<const u8*>(&budget), 4});
    feed(vk_driver_key());
    feed(std::string_view(reinterpret_cast<const char*>(vk().shader_binary_uuid), VK_UUID_SIZE));
    const u32 version = vk().shader_binary_version;
    sha.update({reinterpret_cast<const u8*>(&version), 4});
    feed(kShaderTranslatorVersion);
    feed(kShaderSetLayoutTag);  // the layouts the objects are made with (shader_create.cpp): shader_translate.h
    return hex(sha.finish()).substr(0, 16);
}

fs::path binary_path(const Shaders& s, const ShaderRow& row) {
    std::string name = row.hash;
    if (row.kind == ShaderKind::Compute) name += std::format("-{}x{}x{}-{}", row.group[0], row.group[1], row.group[2], kSharedWords);
    return s.cache_directory / (name + ".bin");
}

// A vertex stage with integer inputs: translated again from the blob the game set (still in its GPU memory), with the options of the run's module set (the guard's budget and tag when
// `run --shader-guard` is on). Runs on a worker thread, like the driver's compile after it.
bool translate_variant(const ShaderRow& row, std::vector<u32>& spirv, std::string& error, bool probe = false) {
    const void* code = nvn_gpu_memory(row.code_address, row.blob_bytes);
    if (!code || row.blob_bytes == 0) {
        error = "the stage's code is no longer in the game's memory";
        return false;
    }
    ShaderBlob blob;
    const std::string& base_hash = row.base_hash.empty() ? row.hash : row.base_hash;
    blob.hash = base_hash;
    blob.slot = static_cast<u32>(row.kind);
    blob.bytes.assign(static_cast<const u8*>(code), static_cast<const u8*>(code) + row.blob_bytes);
    ShaderStage stage;
    std::string problem;
    if (!shader_blob_to_stage(blob, stage, problem)) {
        error = "the blob does not decode: " + problem;
        return false;
    }
    TranslateOptions options;
    options.hang_guard = vk_diag_guard_budget();
    options.hang_guard_tag = static_cast<u32>(std::strtoul(base_hash.substr(0, 8).c_str(), nullptr, 16));
    options.unsigned_inputs = row.variant_unsigned;
    options.signed_inputs = row.variant_signed;
    options.zero_outputs = row.variant_zero_outputs;
    options.unsigned_textures = row.variant_unsigned_textures;
    options.signed_textures = row.variant_signed_textures;
    if (probe) {  // run --probe: the offset is the address the disassembly prints less the code's start
        options.probe_offset = static_cast<s32>(nvn_options().probe_address) - static_cast<s32>(stage.code_start);
        options.probe_register = nvn_options().probe_register;
    }
    TranslateResult result = translate_shader(stage, options);
    if (!result.ok || result.spirv.empty() || !result.iface.unsupported.empty()) {
        error = "the variant did not translate: " + (result.error.empty() ? std::string("an unsupported instruction") : result.error);
        return false;
    }
    spirv = std::move(result.spirv);
    return true;
}

// One stage's shader object, made on a worker thread.
void make_object(Shaders& s, ShaderRow& row) {
    const auto started = std::chrono::steady_clock::now();
    VkShaderEXT object = VK_NULL_HANDLE;
    std::string error;
    bool ok = false, from_binary = false;
    u64 binary_read = 0;
    const fs::path bin = binary_path(s, row);
    std::error_code ignored;
    // run --probe: never from or into the cache. run --vk-validation gpu-av: GPU-assisted validation instruments the SPIR-V of a shader object and skips the ones made from a driver
    // binary (and every shader made from SPIR-V once one binary is seen), so every object is made from SPIR-V; and the binary of an instrumented object must never be kept as the
    // stage's cache file, so none is written either.
    const bool probe = !nvn_options().probe_stage.empty() && row.base_hash.empty() && row.hash.starts_with(nvn_options().probe_stage);
    const bool no_cache = probe || vk().validation_mode == "gpu-av";
    if (!no_cache && fs::exists(bin, ignored)) {
        try {
            const std::vector<u8> data = read_file(bin);
            // The file is a 16-byte header and then the driver's binary: vkCreateShadersEXT wants a binary's pointer aligned to 16 bytes (VUID-VkShaderCreateInfoEXT-pCode-08492), and a
            // vector's storage is (the allocator gives 16), so the binary is at 16. Files of the earlier format ("TTYDSBN1", an 8-byte header) are not read: the stage is made from its
            // SPIR-V once more and the file is written again in this one.
            if (data.size() > 16 && std::memcmp(data.data(), "TTYDSBN2", 8) == 0 && reinterpret_cast<std::uintptr_t>(data.data()) % 16 == 0) {
                ok = s.creator->compile_binary(row.kind, data.data() + 16, data.size() - 16, object, error);
                from_binary = ok;
                binary_read = data.size();
            }
        } catch (...) {
        }
    }
    if (!ok) {
        std::vector<u32> spirv;
        if (probe) {
            translate_variant(row, spirv, error, true);
        } else if (row.variant_unsigned || row.variant_signed || row.variant_zero_outputs || row.variant_unsigned_textures || row.variant_signed_textures) {
            translate_variant(row, spirv, error);
        } else {
            try {
                const std::vector<u8> data = read_file(s.directory / (row.hash + ".spv"));
                spirv.resize(data.size() / 4);
                std::memcpy(spirv.data(), data.data(), spirv.size() * 4);
            } catch (const std::exception& e) {
                error = std::format("the SPIR-V file of the stage is missing or unreadable: {}", e.what());
            }
        }
        if (!spirv.empty()) {
            ShaderSpecialization spec;
            for (u32 i = 0; i < 3; ++i) spec.group[i] = std::max(row.group[i], 1u);
            spec.shared_words = kSharedWords;
            ok = s.creator->compile(row.kind, spirv, object, error, &spec);
        }
    }
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    u64 written = 0;
    if (ok && !from_binary && !no_cache) {  // keep the driver's binary for the next run
        std::vector<u8> binary;
        if (s.creator->binary_of(object, binary)) {
            try {
                std::vector<u8> file(16 + binary.size(), 0);
                std::memcpy(file.data(), "TTYDSBN2", 8);
                std::memcpy(file.data() + 16, binary.data(), binary.size());
                const fs::path temporary = bin.string() + ".tmp";
                write_file(temporary, file);
                fs::rename(temporary, bin, ignored);
                written = file.size();
            } catch (...) {
            }
        }
    }
    std::lock_guard guard(s.lock);
    row.object = ok ? object : VK_NULL_HANDLE;
    row.error = ok ? "" : error;
    row.state.store(ok ? 2 : 3, std::memory_order_release);
    if (!ok) ++s.failed;
    else if (from_binary) {
        ++s.from_binary;
        s.binary_seconds += seconds;
        s.binary_bytes_read += binary_read;
    } else {
        ++s.from_spirv;
        s.spirv_seconds += seconds;
        if (written) {
            ++s.binaries_written;
            s.binary_bytes_written += written;
        }
    }
    s.result_ready.notify_all();
}

void worker_loop(Shaders* s) {
    perf_thread_register("shader worker");
    std::unique_lock guard(s->lock);
    for (;;) {
        s->work_ready.wait(guard, [&] { return s->stop || !s->jobs.empty(); });
        if (s->jobs.empty()) return;
        ShaderRow* row = s->jobs.front();
        s->jobs.pop_front();
        guard.unlock();
        {
            PerfScope zone(PerfZone::ShaderCompile);
            make_object(*s, *row);
        }
        perf_count(PerfCounter::ShaderObjectsMade);
        guard.lock();
    }
}

}  // namespace

bool vk_shaders_loaded() { return shaders().loaded; }

const ShaderRow* vk_shader_with_tag(u32 tag) {
    Shaders& s = shaders();
    for (const auto& row : s.rows)
        if (row->hash.size() >= 8 && static_cast<u32>(std::strtoul(row->hash.substr(0, 8).c_str(), nullptr, 16)) == tag) return row.get();
    return nullptr;
}

ShaderObjectCreator& vk_shader_creator() {
    Shaders& s = shaders();
    if (!s.creator) s.creator = std::make_unique<ShaderObjectCreator>();
    return *s.creator;
}

bool vk_shaders_load(const fs::path& directory, std::string& why) {
    Shaders& s = shaders();
    if (s.loaded) return true;
    s.directory = directory;
    std::vector<u8> bytes;
    try {
        bytes = read_file(directory / "index.tsv");
    } catch (const std::exception& e) {
        why = std::format("{}: {} (run `ttyd-tool shader --translate` first)", display(directory / "index.tsv"), e.what());
        return false;
    }
    const std::string_view text(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    size_t at = text.find('\n');
    if (at == std::string_view::npos) {
        why = "index.tsv is empty";
        return false;
    }
    const std::vector<std::string_view> header = split_tabs(text.substr(0, at));
    auto column = [&](std::string_view name) {
        for (size_t i = 0; i < header.size(); ++i)
            if (header[i] == name) return static_cast<int>(i);
        return -1;
    };
    const int c_hash = column("hash"), c_kind = column("kind"), c_translated = column("translated"), c_banks = column("banks"), c_inputs = column("inputs"), c_outputs = column("outputs"),
              c_targets = column("color_targets"), c_unsupported = column("unsupported"), c_blob = column("blob_bytes"), c_head = column("head"), c_group = column("group"), c_c0 = column("c0"), c_c2 = column("c2");
    if (c_hash < 0 || c_kind < 0 || c_blob < 0 || c_head < 0 || c_group < 0 || c_c0 < 0 || c_c2 < 0) {
        why = "index.tsv has no blob_bytes, head, group, c0 and c2 columns (written by an older `ttyd-tool shader --translate`: run it again)";
        return false;
    }
    ++at;
    while (at < text.size()) {
        size_t end = text.find('\n', at);
        if (end == std::string_view::npos) end = text.size();
        const std::vector<std::string_view> f = split_tabs(text.substr(at, end - at));
        at = end + 1;
        if (f.size() < header.size()) continue;
        auto row = std::make_unique<ShaderRow>();
        row->hash = std::string(f[c_hash]);
        const std::string_view kind = f[c_kind];
        row->kind = kind == "vertex" ? ShaderKind::Vertex : kind == "tess_control" ? ShaderKind::TessControl : kind == "tess_eval" ? ShaderKind::TessEval : kind == "geometry" ? ShaderKind::Geometry : kind == "pixel" ? ShaderKind::Pixel : ShaderKind::Compute;
        row->translated = f[c_translated] == "1";
        row->unsupported = c_unsupported >= 0 ? std::string(f[c_unsupported]) : "";
        row->blob_bytes = std::strtoull(std::string(f[c_blob]).c_str(), nullptr, 10);
        row->head = std::strtoull(std::string(f[c_head]).c_str(), nullptr, 16);
        if (f[c_group] != "-") {
            const std::string g(f[c_group]);
            std::sscanf(g.c_str(), "%ux%ux%u", &row->group[0], &row->group[1], &row->group[2]);
        }
        row->banks = static_cast<u32>(std::strtoull(std::string(f[c_banks]).c_str(), nullptr, 16));
        row->input_locations = location_mask(f[c_inputs]);
        row->output_locations = location_mask(f[c_outputs]);
        row->color_targets = static_cast<u32>(std::strtoull(std::string(f[c_targets]).c_str(), nullptr, 16));
        row->c0 = offsets_of(f[c_c0], row->c0_indirect);
        row->c2 = offsets_of(f[c_c2], row->c2_indirect);
        s.by_head[row->head].push_back(row.get());
        s.rows.push_back(std::move(row));
    }
    s.loaded = !s.rows.empty();
    if (!s.loaded) why = "index.tsv has no rows";
    return s.loaded;
}

const ShaderRow* vk_shader_identify(u64 code_address, u64 head_hash) {
    Shaders& s = shaders();
    if (!s.loaded) return nullptr;
    std::lock_guard guard(s.identify_lock);
    ++s.identify_calls;
    if (const auto it = s.by_address.find(code_address); it != s.by_address.end() && it->second.head == head_hash) return it->second.row;
    const auto candidates = s.by_head.find(head_hash);
    if (candidates == s.by_head.end()) {
        ++s.not_found;
        return nullptr;
    }
    const ShaderRow* found = nullptr;
    if (candidates->second.size() == 1) {
        found = candidates->second[0];
    } else {
        for (const ShaderRow* row : candidates->second) {  // the same head, other code behind it: the blob's own hash says which
            const void* code = nvn_gpu_memory(code_address, row->blob_bytes);
            if (!code) continue;
            if (hex(Sha256::of({static_cast<const u8*>(code), row->blob_bytes})) == row->hash) {
                found = row;
                ++s.identified_by_blob_hash;
                break;
            }
        }
    }
    if (!found) {
        ++s.not_found;
        return nullptr;
    }
    ++s.identified;
    s.by_address[code_address] = {head_hash, found};
    ShaderRow& row = *const_cast<ShaderRow*>(found);
    row.code_address = code_address;  // where a variant of the stage is translated from
    if (!row.bindless_checked) {  // ShaderRow::bindless: a texture instruction in a bindless form (the handle in a register)
        row.bindless_checked = true;
        if (const void* code = nvn_gpu_memory(code_address, row.blob_bytes); code && row.blob_bytes) {
            ShaderBlob blob;
            blob.hash = row.hash;
            blob.slot = static_cast<u32>(row.kind);
            blob.bytes.assign(static_cast<const u8*>(code), static_cast<const u8*>(code) + row.blob_bytes);
            ShaderStage stage;
            std::string problem;
            if (shader_blob_to_stage(blob, stage, problem))
                row.bindless = std::any_of(stage.code.insts.begin(), stage.code.insts.end(), [](const MxInst& i) { return i.form == MxForm::Bindless; });
            if (row.bindless) ++s.bindless_stages;
        }
    }
    return found;
}

VkShaderEXT vk_shader_object(const ShaderRow& const_row, bool wait) {
    Shaders& s = shaders();
    ShaderRow& row = const_cast<ShaderRow&>(const_row);
    u32 state = row.state.load(std::memory_order_acquire);
    if (state == 2) return row.object;
    if (state == 3) vk_stop("shader", std::format("the shader object of stage {} ({}) could not be made: {}", row.hash.substr(0, 12), shader_kind_name(row.kind), row.error));
    std::unique_lock guard(s.lock);
    if (row.state.load() == 0) {
        if (!row.translated) vk_stop("shader", std::format("stage {} ({}) is not translated: {}", row.hash.substr(0, 12), shader_kind_name(row.kind), row.unsupported));
        if (s.workers.empty()) {
            if (s.cache_directory.empty()) {
                s.cache_directory = s.directory.parent_path() / "shaderbin" / cache_key(s);
                std::error_code ignored;
                fs::create_directories(s.cache_directory, ignored);
            }
            if (!s.creator) s.creator = std::make_unique<ShaderObjectCreator>();
            for (u32 i = 0; i < kWorkers; ++i) s.workers.emplace_back(worker_loop, &s);
        }
        row.state.store(1);
        perf_count(PerfCounter::ShaderObjectsQueued);
        s.jobs.push_back(&row);
        ++s.requested;
        s.work_ready.notify_one();
    }
    if (!wait) return VK_NULL_HANDLE;
    if (row.state.load() < 2) {
        PerfScope zone(PerfZone::VkShaderWait);
        perf_count(PerfCounter::ShaderWaits);
        const auto started = std::chrono::steady_clock::now();
        const bool done = s.result_ready.wait_for(guard, std::chrono::seconds(180), [&] { return row.state.load() >= 2; });
        ++s.waits;
        s.wait_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        if (!done) {
            const std::string text = std::format("waited 180 s for the shader object of stage {} ({}): {} jobs queued, {} workers, {} made so far", row.hash.substr(0, 12), shader_kind_name(row.kind), s.jobs.size(), s.workers.size(), s.from_binary + s.from_spirv);
            guard.unlock();
            vk_stop("shader", text);
        }
    }
    guard.unlock();
    state = row.state.load(std::memory_order_acquire);
    if (state == 3) vk_stop("shader", std::format("the shader object of stage {} ({}) could not be made: {}", row.hash.substr(0, 12), shader_kind_name(row.kind), row.error));
    return row.object;
}

const ShaderRow& vk_shader_vertex_variant(const ShaderRow& base, u32 unsigned_mask, u32 signed_mask, u32 zero_outputs, u32 unsigned_textures, u32 signed_textures) {
    if (unsigned_mask == 0 && signed_mask == 0 && zero_outputs == 0 && unsigned_textures == 0 && signed_textures == 0) return base;
    Shaders& s = shaders();
    std::lock_guard guard(s.lock);
    const auto key = std::make_tuple(&base, unsigned_mask, signed_mask, zero_outputs, unsigned_textures, signed_textures);
    if (const auto it = s.variants.find(key); it != s.variants.end()) return *it->second;
    auto row = std::make_unique<ShaderRow>();
    row->base_hash = base.hash;
    // the name of the binary cache file: a vertex variant's as before; integer textures add their slots
    row->hash = std::format("{}-u{:x}s{:x}z{:x}", base.hash, unsigned_mask, signed_mask, zero_outputs);
    if (unsigned_textures || signed_textures) row->hash += std::format("-tu{:x}ts{:x}", unsigned_textures, signed_textures);
    row->kind = base.kind;
    row->translated = base.translated;
    row->blob_bytes = base.blob_bytes;
    row->head = base.head;
    row->banks = base.banks;
    row->c0 = base.c0;
    row->c2 = base.c2;
    row->c0_indirect = base.c0_indirect;
    row->c2_indirect = base.c2_indirect;
    row->bindless = base.bindless;
    row->bindless_checked = true;
    row->input_locations = base.input_locations;
    row->output_locations = base.output_locations;
    row->color_targets = base.color_targets;
    row->code_address = base.code_address;
    row->variant_unsigned = unsigned_mask;
    row->variant_signed = signed_mask;
    row->variant_zero_outputs = zero_outputs;
    row->variant_unsigned_textures = unsigned_textures;
    row->variant_signed_textures = signed_textures;
    for (u32 i = 0; i < 3; ++i) row->group[i] = base.group[i];  // a compute stage's workgroup size (its specialization constants, and its binary's name)
    ++s.variant_count;
    return *s.variants.emplace(key, std::move(row)).first->second;
}

void vk_shaders_stop() {
    Shaders& s = shaders();
    {
        std::lock_guard guard(s.lock);
        s.stop = true;
    }
    s.work_ready.notify_all();
    for (std::thread& t : s.workers) t.join();
    s.workers.clear();
}

void vk_shaders_report(JsonWriter& json) {
    Shaders& s = shaders();
    std::lock_guard guard(s.lock);
    json.key("shaders").begin_object().field("index_rows", s.rows.size()).field("directory", display(s.directory)).field("binary_cache", display(s.cache_directory));
    json.field("stages_identified", s.identified).field("identified_by_blob_hash", s.identified_by_blob_hash).field("stages_not_in_the_index", s.not_found).field("bindless_stages", s.bindless_stages);
    u64 used = 0, draws = 0;
    for (const auto& r : s.rows) {
        used += r->state.load() != 0;
        draws += r->draws;
    }
    json.field("shader_objects_asked_for", s.requested).field("objects_in_use", used).field("draw_binds", draws);
    json.field("made_from_the_driver_binary", s.from_binary).field("made_from_spirv", s.from_spirv).field("failed", s.failed);
    json.field("seconds_in_spirv_compiles_summed", s.spirv_seconds).field("seconds_in_binary_loads_summed", s.binary_seconds);
    json.field("binaries_written", s.binaries_written).field("binary_bytes_written", s.binary_bytes_written).field("binary_bytes_read", s.binary_bytes_read);
    json.field("render_thread_waits", s.waits).field("render_thread_wait_seconds", s.wait_seconds);
    json.key("integer_input_variants").begin_array();
    for (const auto& [key, row] : s.variants)
        json.begin_object().field("stage", row->base_hash.substr(0, 12)).field("unsigned_inputs", std::format("0x{:x}", row->variant_unsigned)).field("signed_inputs", std::format("0x{:x}", row->variant_signed)).field("zero_outputs", std::format("0x{:x}", row->variant_zero_outputs)).field("state", row->state.load()).field("draws", row->draws).end_object();
    json.end_array();
    json.field("worker_threads", s.workers.size());
    json.end_object();
}

}  // namespace ttyd
