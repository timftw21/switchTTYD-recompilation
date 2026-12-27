// The game's shader stages as Vulkan shader objects (vk_shaders.h).

#include "graphics/vk_shaders.h"

#include <algorithm>
#include <bit>
#include <chrono>
#include <climits>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <format>
#include <fstream>
#include <mutex>
#include <print>
#include <random>
#include <set>
#include <thread>
#include <unordered_map>
#include <stb_image.h>

// The deflate encoder provided by the project's stb_image_write implementation in vk_png.cpp.
extern "C" unsigned char* stbi_zlib_compress(unsigned char*, int, int*, int);

#include "common/sha256.h"
#include "diagnostics/perf.h"
#include "graphics/frame_rate.h"
#include "graphics/nvn_internal.h"
#include "graphics/shader_census.h"
#include "graphics/nvn_objects.h"

namespace ttyd {

namespace {


struct Shaders {
    fs::path directory;
    bool loaded = false;
    std::vector<std::unique_ptr<ShaderRow>> rows;
    std::unique_ptr<Shaders> alpha_always;
    std::unique_ptr<Shaders> sampling;
    // Increasing sizes let candidates with the same head share one pass over the code.
    std::unordered_map<u64, std::map<u64, std::map<Sha256::Digest, ShaderRow*>>> by_head;
    std::mutex identify_lock;
    std::map<std::pair<u32, u32>, ShaderRow*> controls;
    fs::path pack;
    std::unique_ptr<InputFile> pack_file;
    std::mutex job_lock;
    std::condition_variable job_ready, object_ready;
    std::deque<const ShaderRow*> jobs;
    std::atomic<u64> draw_loads{0}, draw_load_ns{0};
    u64 compiled = 0, binary_bytes = 0;
    std::atomic<u64> prewarmed{0}, binary_loads{0}, binary_ns{0}, diagnostic_compiles{0};
    double prepare_seconds = 0;
    u64 identify_calls = 0, identified = 0, not_found = 0;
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

std::string cache_key(const Shaders& s, std::span<const u8> index, u32 budget, const Shaders* alternate = nullptr) {
    Sha256 sha;
    auto feed = [&](std::string_view text) { sha.update({reinterpret_cast<const u8*>(text.data()), text.size()}); };
    // The module set (shaders or shaders-guard) and the guard's budget: a guarded stage has the same hash as the plain one, and its binary must never stand in for it (a
    // guard that trips with no flag buffer would store to address 0).
    feed("device-pack-deflate-1");
    const std::string_view index_text(reinterpret_cast<const char*>(index.data()), index.size());
    const std::string_view header = index_text.substr(0, index_text.find('\n'));
    const size_t metadata = header.find("\tinterpolation_lanes");
    if (metadata != std::string_view::npos) {
        // The CPU metadata after the shader ABI and the separate alpha pack do not change the base modules.
        const auto columns = std::count(header.begin() + metadata, header.end(), '\t');
        for (size_t start = 0; start < index_text.size();) {
            const size_t end = index_text.find('\n', start);
            const std::string_view line = index_text.substr(start, end == std::string_view::npos ? end : end - start);
            auto base = line;
            for (auto n = columns; n; --n) base = base.substr(0, base.rfind('\t'));
            feed(base);
            if (end == std::string_view::npos) break;
            feed("\n");
            start = end + 1;
        }
    } else {
        sha.update(index);
    }
    for (const auto& [key, row] : s.controls) feed(row->module_hash);
    if (alternate) {
        feed("variants");
        for (const auto& row : alternate->rows) {
            feed(row->hash);
            feed(row->module_hash);
        }
    }
    feed(display(s.directory.filename()));
    sha.update({reinterpret_cast<const u8*>(&budget), 4});
    if (!vk().robust_images) feed("robust-images-off");
    if (vk().nv_diagnostics) feed("nv-diagnostics-on");
    feed(vk_driver_key());
    feed(std::string_view(reinterpret_cast<const char*>(vk().shader_binary_uuid), VK_UUID_SIZE));
    const u32 version = vk().shader_binary_version;
    sha.update({reinterpret_cast<const u8*>(&version), 4});
    feed(kShaderTranslatorVersion);
    feed(kShaderSetLayoutTag);  // the layouts the objects are made with (shader_create.cpp): shader_translate.h
    return hex(sha.finish()).substr(0, 16);
}

std::vector<u32> module_for(const Shaders& s, const ShaderRow& row) {
    if (row.patch_size) return shader_passthrough_tess_control(row.patch_size, row.input_locations);
    const auto bytes = read_file(s.directory / (row.hash + ".spv"));
    if (bytes.empty() || bytes.size() % 4 || hex(Sha256::of(bytes)) != row.module_hash)
        fail("installed SPIR-V for {} does not match the index; run ttyd-tool shader --translate", row.hash);
    std::vector<u32> words(bytes.size() / 4);
    std::memcpy(words.data(), bytes.data(), bytes.size());
    return words;
}

VkShaderEXT compile_module(const ShaderRow& row, const std::vector<u32>& words) {
    VkShaderEXT object{};
    std::string why;
    if (!vk_shader_creator().compile(row.kind, words, object, why)) fail("compiling {}: {}", row.hash, why);
    return object;
}

VkShaderEXT load_native_binary(const ShaderRow& row, std::span<const u8> payload) {
    std::vector<u8> native(row.native_bytes);
    const int size = stbi_zlib_decode_buffer(reinterpret_cast<char*>(native.data()), static_cast<int>(native.size()),
                                            reinterpret_cast<const char*>(payload.data()), static_cast<int>(payload.size()));
    if (size != static_cast<int>(native.size())) fail("decompressing device binary for {}", row.hash);
    std::string why;
    VkShaderEXT object{};
    if (!vk_shader_creator().compile_binary(row.kind, native.data(), native.size(), object, why)) fail("loading device binary {}: {}", row.hash, why);
    return object;
}

// Save the lengths and individual payload digests from a full pack verification. The index
// belongs to that exact pack and ordering. The loader still verifies every binary it uses.
struct PackRecord {
    u32 compressed, native;
    Sha256::Digest digest;
};
static_assert(sizeof(PackRecord) == 40);

void read_pack(Shaders& s, std::string_view key) {
    auto source = std::make_unique<InputFile>(s.pack);
    const InputFile& file = *source;
    std::array<u8, 16> header{};
    Sha256::Digest expected{};
    if (file.size() < header.size() + expected.size()) fail("truncated device shader pack");
    file.read(0, header);
    if (std::string_view(reinterpret_cast<const char*>(header.data()), header.size()) != key) fail("wrong device shader pack");
    const u64 end = file.size() - expected.size();
    file.read(end, expected);

    const auto index = fs::path(s.pack).concat(".index");
    std::error_code ec;
    const auto stamp = fs::last_write_time(s.pack, ec).time_since_epoch().count();
    std::vector<PackRecord> records(s.rows.size());
    std::span index_bytes(reinterpret_cast<u8*>(records.data()), records.size() * sizeof(PackRecord));
    auto index_digest = [&] {
        Sha256 hash;
        hash.update(header);
        hash.update(expected);
        hash.update({reinterpret_cast<const u8*>(&stamp), sizeof stamp});
        hash.update({reinterpret_cast<const u8*>(&end), sizeof end});
        hash.update(index_bytes);
        return hash.finish();
    };
    bool indexed = false;
    if (!ec && !nvn_options().shader_dir.empty()) {  // shader --prepare always checks the entire pack
        try {
            InputFile saved(index);
            Sha256::Digest digest;
            if (saved.size() == index_bytes.size() + digest.size()) {
                saved.read(0, index_bytes);
                saved.read(index_bytes.size(), digest);
                indexed = digest == index_digest();
            }
        } catch (const Failure&) {}  // first use, or an unreadable index
    }

    std::array<u8, 64 * 1024> chunk;
    u64 pos = header.size();
    Sha256 checksum;
    checksum.update(header);
    auto read = [&](std::span<u8> bytes) {
        file.read(pos, bytes);
        pos += bytes.size();
        checksum.update(bytes);
    };
    for (size_t i = 0; i < s.rows.size(); ++i) {
        auto& row = s.rows[i];
        auto& record = records[i];
        constexpr size_t lengths = sizeof(record.compressed) + sizeof(record.native);
        if (end - pos < lengths) fail("truncated shader pack record for {}", row->hash);
        if (indexed) pos += lengths;
        else read({reinterpret_cast<u8*>(&record), lengths});
        if (!record.compressed || record.compressed > INT_MAX || !record.native || record.native > INT_MAX || record.compressed > end - pos)
            fail("invalid shader pack record for {}", row->hash);
        row->binary_offset = pos;
        row->compressed_bytes = record.compressed;
        row->native_bytes = record.native;
        if (indexed) {
            pos += record.compressed;
        } else {
            Sha256 payload;
            for (size_t left = record.compressed; left;) {
                auto part = std::span(chunk).first(std::min(left, chunk.size()));
                read(part);
                payload.update(part);
                left -= part.size();
            }
            record.digest = payload.finish();
        }
        row->binary_digest = record.digest;
    }
    if (pos != end || (!indexed && checksum.finish() != expected)) fail("shader pack checksum mismatch");
    if (!indexed && !ec) {
        const auto tmp = fs::path(index).concat(std::format(".{:x}.tmp", std::random_device{}()));
        try {
            OutputFile out(tmp);
            out.write(index_bytes);
            out.write(index_digest());
            out.close();
            fs::rename(tmp, index);
        } catch (const std::exception&) { fs::remove(tmp, ec); }  // a read-only installation can still play
    }
    s.pack_file = std::move(source);
}

void write_pack(const Shaders& s, std::string_view key, std::span<const std::vector<u8>> generated) {
    const auto temporary = fs::path(s.pack).concat(std::format(".{:x}.tmp", std::random_device{}()));
    try {
        OutputFile file(temporary);
        Sha256 checksum;
        auto write = [&](std::span<const u8> bytes) {
            file.write(bytes);
            checksum.update(bytes);
        };
        write({reinterpret_cast<const u8*>(key.data()), key.size()});
        for (size_t i = 0; i < s.rows.size(); ++i) {
            const u64 n = generated[i].size() | (u64{s.rows[i]->native_bytes} << 32);
            write({reinterpret_cast<const u8*>(&n), sizeof n});
            write(generated[i]);
        }
        file.write(checksum.finish());
        file.close();
        fs::rename(temporary, s.pack);
    } catch (...) {
        std::error_code ignored;
        fs::remove(temporary, ignored);
        throw;
    }
}

void prepare_pack(Shaders& s, std::string_view key) {
    s.pack = s.directory.parent_path() / "shaderbin" / (std::string(key) + ".pack");
    try {
        read_pack(s, key);
        return;
    } catch (const Failure& e) {
        std::println(stderr, "Preparing {} device shaders before play ({})", s.rows.size(), e.what());
    }
    std::vector<std::vector<u8>> generated(s.rows.size());
    std::atomic<size_t> next{0};
    std::atomic<u32> completed{0}, running{3};
    std::condition_variable finished;
    std::mutex error_lock;
    std::string error;
    auto worker = [&] {
        try {
            for (;;) {
                const size_t i = next.fetch_add(1);
                if (i >= s.rows.size()) break;
                auto& row = *s.rows[i];
                const auto object = compile_module(row, module_for(s, row));
                std::vector<u8> native;
                const bool saved = vk_shader_creator().binary_of(object, native);
                vkDestroyShaderEXT(vk().device, object, nullptr);
                if (!saved) fail("the driver did not export the binary for {}", row.hash);
                if (native.size() > INT_MAX) fail("device binary {} exceeds the pack format", row.hash);
                row.native_bytes = static_cast<u32>(native.size());
                int size = 0;
                std::unique_ptr<u8, decltype(&std::free)> compressed(stbi_zlib_compress(native.data(), static_cast<int>(native.size()), &size, 5), &std::free);
                if (!compressed || size <= 0) fail("compressing device binary {}", row.hash);
                generated[i].assign(compressed.get(), compressed.get() + size);
                vkDestroyShaderEXT(vk().device, load_native_binary(row, generated[i]), nullptr);  // verify the exact payload that play will load
                ++completed;
            }
        } catch (const std::exception& e) {
            next.store(s.rows.size());
            std::lock_guard guard(error_lock);
            if (error.empty()) error = e.what();
        }
        {
            std::lock_guard guard(error_lock);
            --running;
        }
        finished.notify_one();
    };
    {
        const auto& progress = nvn_options().shader_progress;
        std::jthread a(worker), b(worker), c(worker);
        const u32 total = static_cast<u32>(s.rows.size());
        u32 next_percent = 10;
        std::unique_lock guard(error_lock);
        while (running.load()) {
            const u32 done = completed.load();
            if (progress && error.empty() && !progress(done, total)) {
                next.store(total);
                error = "shader preparation cancelled";
            }
            if (100ull * done >= u64{next_percent} * total) {
                std::fprintf(stderr, "Prepared %u of %u device shaders\n", done, total);
                next_percent += 10;
            }
            finished.wait_for(guard, std::chrono::milliseconds(150), [&] { return !running.load(); });
        }
    }
    if (!error.empty()) fail("preparing shader pack: {}", error);
    try {
        write_pack(s, key, generated);
    } catch (const fs::filesystem_error&) {
        if (!fs::exists(s.pack)) throw;  // another installer may have published it first
    }
    generated.clear();
    read_pack(s, key);
    s.compiled = s.rows.size();
}

void load_object(const ShaderRow& row);

}  // namespace

bool vk_shaders_loaded() { return shaders().loaded; }

const ShaderRow* vk_shader_with_tag(u32 tag) {
    Shaders& s = shaders();
    for (const auto& row : s.rows)
        if (row->hash.size() >= 8 && static_cast<u32>(std::strtoul(row->hash.substr(0, 8).c_str(), nullptr, 16)) == tag) return row.get();
    return nullptr;
}

ShaderObjectCreator& vk_shader_creator() {
    static auto* creator = new ShaderObjectCreator();
    return *creator;
}

bool vk_shaders_load(const fs::path& directory, u32 budget, std::string& why) {
    Shaders& s = shaders();
    if (s.loaded) return true;
    s.directory = directory;
    const auto translate = budget ? std::format("ttyd-tool shader --translate --hang-guard {}", budget) : "ttyd-tool shader --translate";
    std::vector<u8> bytes;
    try {
        bytes = read_file(directory / "index.tsv");
    } catch (const std::exception& e) {
        why = std::format("{}: {} (run {} first)", display(directory / "index.tsv"), e.what(), translate);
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
    const int c_always = column("alpha_always_sha256");
    const int c_sampling = column("sampling_sha256");
    const int c_handle_banks = column("bindless_banks");
    const int c_if_zero = column("bindless_if_zero");
    const int c_hash = column("hash"), c_kind = column("kind"), c_translated = column("translated"), c_banks = column("banks"), c_inputs = column("inputs"),
              c_blob = column("blob_bytes"), c_head = column("head"), c_group = column("group"), c_c0 = column("c0"), c_c2 = column("c2"),
              c_module = column("spirv_sha256"), c_abi = column("shader_abi"), c_flags = column("flags"), c_uniform_reads = column("interpolation_lanes");
    if (std::min({c_hash, c_kind, c_blob, c_head, c_group, c_c0, c_c2, c_banks, c_translated, c_inputs, c_module, c_abi, c_flags, c_sampling}) < 0) {
        why = std::format("the installed shader index is out of date; run {}", translate);
        return false;
    }
    if (frame_rate_supports_interpolation() && c_uniform_reads < 0) {
        why = std::format("the installed shader index needs uniform read offsets for frame interpolation; run {}", translate);
        return false;
    }
    const std::string abi = budget ? std::format("{}-guard-{}", kShaderTranslatorVersion, budget) : kShaderTranslatorVersion;
    ++at;
    while (at < text.size()) {
        size_t end = text.find('\n', at);
        if (end == std::string_view::npos) end = text.size();
        const std::vector<std::string_view> f = split_tabs(text.substr(at, end - at));
        at = end + 1;
        if (f.size() != header.size() || f[c_abi] != abi || f[c_hash].size() != 64 || f[c_module].size() != 64 || f[c_hash].find_first_not_of("0123456789abcdef") != std::string_view::npos || f[c_translated] != "1") {
            why = std::format("incomplete or incompatible shader index; run {}", translate);
            return false;
        }
        auto row = std::make_unique<ShaderRow>();
        row->hash = std::string(f[c_hash]);
        row->module_hash = f[c_module];
        if (const size_t pos = f[c_flags].find("samplers="); pos != std::string_view::npos)
            row->sampler_slots = static_cast<u32>(std::strtoul(std::string(f[c_flags].substr(pos + 9)).c_str(), nullptr, 16));
        row->writes_global = f[c_flags].find("writes_global") != std::string_view::npos;
        row->bindless = f[c_flags].find("bindless") != std::string_view::npos;
        row->vertex_animation = f[c_flags].find("vertex_animation") != std::string_view::npos;
        if (const size_t at = f[c_flags].find("particle="); at != std::string_view::npos) {
            auto& p = row->particle;
            if (std::sscanf(std::string(f[c_flags].substr(at + 9)).c_str(), "%u:%u:%u:%u", &p.position, &p.delta, &p.bank, &p.velocity) != 4 ||
                p.position > 32 || p.delta > 32 || p.bank < 3 || p.bank >= 18 || p.velocity > 32 ||
                (p.position == 32 && p.delta != 32) || (p.position < 32 && p.delta == 32 && p.velocity == 32)) {
                why = std::format("invalid particle inputs for shader {}; run {}", f[c_hash], translate);
                return false;
            }
        }
        if (f[c_flags].starts_with("depth_compare="))
            row->depth_compare_slots = static_cast<u32>(std::strtoul(std::string(f[c_flags].substr(14)).c_str(), nullptr, 16));
        const std::string_view kind = f[c_kind];
        row->kind = kind == "vertex" ? ShaderKind::Vertex : kind == "tess_control" ? ShaderKind::TessControl : kind == "tess_eval" ? ShaderKind::TessEval : kind == "geometry" ? ShaderKind::Geometry : kind == "pixel" ? ShaderKind::Pixel : ShaderKind::Compute;
        row->blob_bytes = std::strtoull(std::string(f[c_blob]).c_str(), nullptr, 10);
        row->head = std::strtoull(std::string(f[c_head]).c_str(), nullptr, 16);
        if (f[c_group] != "-") {
            const std::string g(f[c_group]);
            std::sscanf(g.c_str(), "%ux%ux%u", &row->group[0], &row->group[1], &row->group[2]);
        }
        row->banks = static_cast<u32>(std::strtoull(std::string(f[c_banks]).c_str(), nullptr, 16));
        if (row->bindless && c_handle_banks >= 0) {
            const u32 mask = static_cast<u32>(std::strtoul(std::string(f[c_handle_banks]).c_str(), nullptr, 16));
            if (!(mask & ~row->banks) && !(mask & 3u)) row->bindless_banks = mask;
            if (!row->bindless_banks && c_if_zero >= 0 && f[c_if_zero] != "-") {
                u32 word = 0, banks = 0;
                char extra = 0;
                if (std::sscanf(std::string(f[c_if_zero]).c_str(), "%x:%x%c", &word, &banks, &extra) == 2 &&
                    (word >> 14) >= 3 && (word >> 14) < 18 && (row->banks & (1u << (word >> 14))) && banks && !(banks & (~row->banks | 3u))) {
                    row->bindless_zero_word = word;
                    row->bindless_banks = banks;
                }
            }
        }
        row->input_locations = location_mask(f[c_inputs]);
        row->c0 = offsets_of(f[c_c0], row->c0_indirect);
        row->c2 = offsets_of(f[c_c2], row->c2_indirect);
        if (c_uniform_reads >= 0 && frame_rate_supports_interpolation()) {
            const std::string_view field = f[c_uniform_reads];
            const size_t first = field.find('|'), second = first == std::string_view::npos ? first : field.find('|', first + 1);
            bool unused;
            const std::vector<u32> lanes = offsets_of(field.substr(0, first), unused);
            if (lanes.size() != 4 || second == std::string_view::npos) {
                why = std::format("invalid uniform read offsets for shader {}; run {}", f[c_hash], translate);
                return false;
            }
            std::copy(lanes.begin(), lanes.end(), row->uniform_indexed_lanes.begin());
            row->uniform_words = offsets_of(field.substr(first + 1, second - first - 1), unused);
            row->uniform_excluded_words = offsets_of(field.substr(second + 1), unused);
            const auto valid_words = [](const std::vector<u32>& words) {
                return std::is_sorted(words.begin(), words.end()) && std::adjacent_find(words.begin(), words.end()) == words.end();
            };
            if (!valid_words(row->uniform_words) || !valid_words(row->uniform_excluded_words)) {
                why = std::format("invalid uniform read offsets for shader {}; run {}", f[c_hash], translate);
                return false;
            }
        }
        const auto add_variant = [&](std::unique_ptr<Shaders>& pack, int column, bool sampling) {
            if (!pack) {
                pack = std::make_unique<Shaders>();
                pack->directory = directory;
            }
            auto variant = std::make_unique<ShaderRow>();
            variant->kind = row->kind;
            variant->hash = row->hash + (sampling ? ".sampling" : ".always");
            variant->module_hash = f[column];
            variant->sampling_variant = sampling;
            auto* result = variant.get();
            pack->rows.push_back(std::move(variant));
            return result;
        };
        if (c_always >= 0 && f[c_always] != "-" && vk().validation_mode != "gpu-av" && nvn_options().probe_stage.empty()) {
            if (row->kind != ShaderKind::Pixel || f[c_always].size() != 64) {
                why = std::format("invalid alpha variant for shader {}; run {}", row->hash, translate);
                return false;
            }
            row->alpha_always = add_variant(s.alpha_always, c_always, false);
        }
        if (f[c_sampling] != "-") {
            if (f[c_sampling].size() != 64) {
                why = std::format("invalid sampling variant for shader {}; run {}", row->hash, translate);
                return false;
            }
            row->sampling = add_variant(s.sampling, c_sampling, true);
        }
        Sha256::Digest digest;
        const auto parsed = parse_hex(row->hash);  // already validated above
        std::copy(parsed->begin(), parsed->end(), digest.begin());
        s.by_head[row->head][row->blob_bytes].emplace(digest, row.get());
        s.rows.push_back(std::move(row));
    }
    if (s.rows.empty()) { why = "index.tsv has no rows"; return false; }
    try {
        const auto start = std::chrono::steady_clock::now();
        vk_shader_creator();
        std::set<u32> interfaces;
        for (const auto& row : s.rows) {
            if (row->kind == ShaderKind::Vertex && 2u * std::popcount(row->input_locations) > vk().properties.limits.maxVertexInputAttributes)
                fail("stage {} requires more vertex input locations than the device supports", row->hash);
            if (row->kind == ShaderKind::TessEval) interfaces.insert(row->input_locations);
        }
        for (u32 mask : interfaces) {
            for (u32 patch = 1; patch <= 32; ++patch) {
                auto row = std::make_unique<ShaderRow>();
                row->kind = ShaderKind::TessControl;
                row->hash = std::format("tcs-{}-{:x}", patch, mask);
                row->patch_size = patch;
                row->input_locations = mask;
                const auto words = shader_passthrough_tess_control(patch, mask);
                row->module_hash = hex(Sha256::of({reinterpret_cast<const u8*>(words.data()), words.size() * sizeof(u32)}));
                s.controls[{patch, mask}] = row.get();
                s.rows.push_back(std::move(row));
            }
        }
        if (vk().validation_mode != "gpu-av") {
            prepare_pack(s, cache_key(s, bytes, budget));
            for (auto* pack : {s.alpha_always.get(), s.sampling.get()}) {
                if (!pack) continue;
                prepare_pack(*pack, cache_key(s, bytes, budget, pack));
                s.compiled += pack->compiled;
                for (const auto& variant : pack->rows) s.binary_bytes += variant->compressed_bytes;
            }
            for (const auto& row : s.rows) s.binary_bytes += row->compressed_bytes;
        }
        const auto& options = nvn_options();
        if (!options.probe_stage.empty()) {
            InstallPaths paths{.local = options.romfs_root.parent_path(), .knowledge = options.shader_files.parent_path()};
            shader_blobs_for_each(paths, [&](const ShaderBlob& blob) {
                if (!blob.hash.starts_with(options.probe_stage)) return;
                const auto it = std::find_if(s.rows.begin(), s.rows.end(), [&](const auto& row) { return row->hash == blob.hash; });
                if (it == s.rows.end()) fail("probe stage {} missing from index", blob.hash);
                ShaderStage stage;
                std::string error;
                if (!shader_blob_to_stage(blob, stage, error)) fail("probe stage {}: {}", blob.hash, error);
                TranslateOptions opt;
                opt.draw_formats = true;
                opt.vertex_animation = (*it)->vertex_animation;
                opt.particle = (*it)->particle;
                for (const auto& row : s.rows)
                    if (row->kind == ShaderKind::Pixel || row->kind == ShaderKind::TessEval) opt.consumer_locations |= row->input_locations;
                opt.hang_guard = options.shader_guard;
                opt.hang_guard_tag = static_cast<u32>(std::strtoul(blob.hash.substr(0, 8).c_str(), nullptr, 16));
                opt.probe_offset = static_cast<s32>(options.probe_address) - static_cast<s32>(stage.code_start);
                opt.probe_register = options.probe_register;
                auto result = translate_shader(stage, opt);
                if (!result.ok) fail("translating probe stage {}: {}", blob.hash, result.error);
                (*it)->object = compile_module(**it, result.spirv);
                if (const auto* sampling = (*it)->sampling) {
                    opt.extended_sampling = true;
                    result = translate_shader(stage, opt);
                    if (!result.ok) fail("translating sampling probe stage {}: {}", blob.hash, result.error);
                    sampling->object = compile_module(*sampling, result.spirv);
                }
            });
        }
        std::deque<const ShaderRow*> preload;
        if (!options.shader_dir.empty() && vk().validation_mode != "gpu-av") {
            // Only materialize the last session's working set; keeping every VkShaderEXT would exhaust the host budget.
            std::ifstream recent(fs::path(s.pack).concat(".used"));
            std::set<std::string> used;
            std::string line;
            for (u32 i = 0; i < 512 && std::getline(recent, line); ++i)
                if (line.size() <= 73) used.insert(line);
            for (auto* pack : {&s, s.sampling.get()}) {
                if (!pack) continue;
                for (const auto& row : pack->rows)
                    if (used.contains(row->hash)) preload.push_back(row.get());
            }
        }
        if (!options.shader_dir.empty()) {
            // Overlap last session's preloads with game initialization. A current bind takes
            // priority and can promote a pending preload without creating the object twice.
            std::thread([&s, preload = std::move(preload)]() mutable {
                perf_thread_register("shader loader");
                for (;;) {
                    std::unique_lock guard(s.job_lock);
                    s.job_ready.wait(guard, [&] { return !s.jobs.empty() || !preload.empty(); });
                    const bool warming = s.jobs.empty();
                    auto& queue = warming ? preload : s.jobs;
                    const auto* row = queue.front();
                    queue.pop_front();
                    if (warming && row->queued.exchange(true)) continue;
                    guard.unlock();
                    try {
                        load_object(*row);
                        if (warming) ++s.prewarmed;
                    } catch (const std::exception& e) {
                        row->load_error = e.what();
                    }
                    {
                        std::lock_guard done(s.job_lock);
                        row->ready.store(true, std::memory_order_release);
                    }
                    perf_count(PerfCounter::ShaderObjectsMade);
                    s.object_ready.notify_all();
                }
            }).detach();  // shaders and VkDevice have process lifetime
        }
        s.prepare_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        s.loaded = true;
    } catch (const std::exception& e) { why = e.what(); }
    return s.loaded;
}

const ShaderRow* vk_shader_identify(u64 code_address, u64 head_hash) {
    Shaders& s = shaders();
    if (!s.loaded) return nullptr;
    std::lock_guard guard(s.identify_lock);
    ++s.identify_calls;
    const auto candidates = s.by_head.find(head_hash);
    ShaderRow* found = nullptr;
    if (candidates != s.by_head.end()) {
        Sha256 sha;
        u64 hashed = 0;
        for (const auto& [size, hashes] : candidates->second) {
            const auto* code = static_cast<const u8*>(nvn_gpu_memory(code_address, size));
            if (!code) break;
            sha.update({code + hashed, size - hashed});
            hashed = size;
            // finish() leaves the running hash intact. Keep the longest complete match.
            const auto match = hashes.find(sha.finish());
            if (match != hashes.end()) found = match->second;
        }
    }
    if (found) ++s.identified;
    else ++s.not_found;
    return found;
}

void vk_shader_prefetch(const ShaderRow& row) {
    if (row.ready.load(std::memory_order_acquire) || row.queued.exchange(true)) return;
    auto& s = shaders();
    {
        std::lock_guard guard(s.job_lock);
        s.jobs.push_back(&row);
    }
    perf_count(PerfCounter::ShaderObjectsQueued);
    s.job_ready.notify_one();
}

namespace {
void load_object(const ShaderRow& row) {
    Shaders& s = shaders();
    if (row.object) return;  // an explicit shader probe was prepared before starting the guest
    if (vk().validation_mode == "gpu-av") {
        row.object = compile_module(row, module_for(s, row));  // the validation layer can only instrument SPIR-V
        ++s.diagnostic_compiles;
        return;
    }
    const auto start = std::chrono::steady_clock::now();
    auto load = [&](const Shaders& pack, const ShaderRow& stage) {
        std::vector<u8> payload(stage.compressed_bytes);
        pack.pack_file->read(stage.binary_offset, payload);
        if (Sha256::of(payload) != stage.binary_digest) fail("device shader pack changed after verification for {}", stage.hash);
        stage.object = load_native_binary(stage, payload);
        ++s.binary_loads;
    };
    if (row.alpha_always) load(*s.alpha_always, *row.alpha_always);
    load(row.sampling_variant ? *s.sampling : s, row);
    s.binary_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start).count();
}

}  // namespace

VkShaderEXT vk_shader_object(const ShaderRow& base, bool alpha_always, bool extended_sampling) {
    // Only materialize the larger variant if an actual binding calls for it.
    // It performs the full alpha comparison. The base module and its
    // alpha-always specialization share the original ready flag.
    const ShaderRow& row = extended_sampling && base.sampling ? *base.sampling : base;
    if (row.sampling_variant) ++row.draws;
    const ShaderRow& selected = alpha_always && row.alpha_always ? *row.alpha_always : row;
    if (row.ready.load(std::memory_order_acquire) && row.object) return selected.object;
    PerfScope zone(PerfZone::VkShaderWait);
    const auto start = std::chrono::steady_clock::now();
    vk_shader_prefetch(row);
    perf_count(PerfCounter::ShaderWaits);
    auto& s = shaders();
    {
        std::unique_lock guard(s.job_lock);
        if (!s.object_ready.wait_for(guard, std::chrono::seconds(180), [&] { return row.ready.load(std::memory_order_acquire); })) {
            guard.unlock();
            vk_stop("shader", "timed out loading " + row.hash);
        }
    }
    if (!row.object) vk_stop("shader", row.load_error);
    ++shaders().draw_loads;
    shaders().draw_load_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start).count();
    return selected.object;
}

VkShaderEXT vk_tess_control_object(u32 patch_size, u32 input_locations) {
    const auto& row = *shaders().controls.at({patch_size, input_locations});
    ++row.draws;
    return vk_shader_object(row);
}

void vk_shaders_report(JsonWriter& json) {
    Shaders& s = shaders();
    std::lock_guard guard(s.identify_lock);
    u64 draws = 0, used = 0;
    for (const auto& row : s.rows) {
        draws += row->draws.load();
        used += row->draws.load() != 0;
    }
    u64 sampling_binds = 0;
    if (s.sampling) {
        for (const auto& row : s.sampling->rows) sampling_binds += row->draws.load();
    }
    if (used && !s.pack.empty()) {
        std::vector<std::pair<u64, std::string>> hot;
        for (const auto& row : s.rows)
            if (auto count = row->draws.load()) hot.emplace_back(count, row->hash);
        if (s.sampling) {
            for (const auto& row : s.sampling->rows)
                if (auto count = row->draws.load()) hot.emplace_back(count, row->hash);
        }
        std::sort(hot.begin(), hot.end(), std::greater<>());
        const auto path = fs::path(s.pack).concat(".used");
        const auto tmp = fs::path(path).concat(std::format(".{:x}.tmp", std::random_device{}()));
        try {
            std::string list;
            for (size_t i = 0; i < std::min<size_t>(hot.size(), 512); ++i) list += hot[i].second + "\n";
            write_text(tmp, list);
            fs::rename(tmp, path);
        } catch (const std::exception&) { std::error_code ignored; fs::remove(tmp, ignored); }
    }
    json.key("shaders").begin_object().field("index_rows", s.rows.size() - s.controls.size()).field("generated_control_stages", s.controls.size());
    json.field("alpha_always_variants", s.alpha_always ? s.alpha_always->rows.size() : 0);
    json.field("sampling_variants", s.sampling ? s.sampling->rows.size() : 0).field("sampling_variant_binds", sampling_binds);
    json.field("binary_pack", display(s.pack)).field("compressed_binary_bytes", s.binary_bytes).field("startup_compiles", s.compiled).field("preloaded_objects", s.prewarmed.load()).field("startup_seconds", s.prepare_seconds);
    json.field("stages_identified", s.identified).field("stages_not_in_the_index", s.not_found).field("objects_in_use", used).field("draw_binds", draws);
    json.field("render_thread_waits", s.draw_loads.load()).field("render_thread_wait_seconds", s.draw_load_ns.load() / 1e9);
    json.field("made_from_the_driver_binary", s.binary_loads.load()).field("binary_load_seconds", s.binary_ns.load() / 1e9).field("gameplay_spirv_compiles", s.diagnostic_compiles.load()).end_object();
}

}  // namespace ttyd
