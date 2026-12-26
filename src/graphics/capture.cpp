// The capture back end's frame summaries (capture.h): one JSON file per presented frame, and with --capture full a binary stream file beside it.

#include "graphics/capture.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <format>
#include <mutex>
#include <set>
#include <tuple>

#include "graphics/nvn_commands.h"
#include "graphics/nvn_internal.h"
#include "graphics/nvn_objects.h"
#include "graphics/nvn_programs.h"
#include "graphics/nvn_window.h"
#include "graphics/vk_queue.h"

namespace ttyd {

namespace {

constexpr u64 kMemoryBudgetPerFrame = 16u << 20;
constexpr u64 kRunBudget = 200u << 20;
constexpr size_t kListCap = 8192;  // entries per list in a frame file (the totals are always complete)

struct CaptureState {
    NvnOptions options;
    std::mutex lock;
    FrameStats stats;
    std::atomic<u64> frames{0};  // the presents seen (read by other threads); counted in every mode
    u64 bytes_written = 0;
    u64 frames_written = 0, frames_omitted = 0;
    std::atomic<u64> signals{0};
    bool exhausted = false;
    std::string error;
    u64 created_at_last_frame[static_cast<size_t>(NvnKind::Count)] = {};
    std::chrono::steady_clock::time_point started;
    // Full capture, per frame.
    std::vector<u8> cap_streams;                     // chunks, already formatted
    std::set<std::pair<u64, u64>> referenced;        // (gpu address, size)
    std::set<std::tuple<u64, u32, u32, bool>> descriptors;
    std::set<std::tuple<NvnKind, u32, u64>> pools;
    std::set<u32> saved_pools, saved_textures;
    struct PendingWrite {
        VkQueueData* queue;
        u64 value, address, size;
    };
    std::vector<PendingWrite> pending;
    u64 chunk_count = 0;
} g_capture;

void put32(std::vector<u8>& out, u32 v) { out.insert(out.end(), reinterpret_cast<u8*>(&v), reinterpret_cast<u8*>(&v) + 4); }
void put64(std::vector<u8>& out, u64 v) { out.insert(out.end(), reinterpret_cast<u8*>(&v), reinterpret_cast<u8*>(&v) + 8); }

void chunk(std::vector<u8>& out, u32 kind, u64 arg0, u64 arg1, const void* data, u32 size) {
    const u64 padded = (u64{size} + 7) & ~u64{7};
    if (g_capture.bytes_written + out.size() + 24 + padded > kRunBudget) {
        g_capture.exhausted = true;
        return;
    }
    put32(out, kind);
    put32(out, size);
    put64(out, arg0);
    put64(out, arg1);
    const u8* bytes = static_cast<const u8*>(data);
    if (size) out.insert(out.end(), bytes, bytes + size);
    out.insert(out.end(), (8 - size % 8) % 8, 0);
    ++g_capture.chunk_count;
}

// A texture may be finalized and its storage reused before present. Record each live object
// once per frame, while the commands that first name it still own it.
void capture_objects() {
    nvn_pools_for_each([&](const NvnPool& pool) {
        if (!g_capture.saved_pools.emplace(pool.id).second) return;
        u8 data[16];
        std::memcpy(data, &pool.memory, 8);
        std::memcpy(data + 8, &pool.flags, 4);
        std::memcpy(data + 12, &pool.id, 4);
        chunk(g_capture.cap_streams, 1, pool.gpu_base, pool.size, data, 16);
    });
    nvn_textures_for_each([&](const NvnTexture& t) {
        if (!g_capture.saved_textures.emplace(t.id).second) return;
        u8 data[40];
        const u32 fields[8] = {t.target, t.format, t.width, t.height, t.depth, t.levels, t.samples, t.flags};
        std::memcpy(data, fields, 32);
        std::memcpy(data + 32, &t.size, 8);
        chunk(g_capture.cap_streams, 4, t.gpu_address, t.id, data, 40);
        const u32 layout[] = {t.stride, t.block_shape, t.depth_stencil_mode, t.swizzle[0], t.swizzle[1], t.swizzle[2], t.swizzle[3]};
        chunk(g_capture.cap_streams, 9, t.storage, t.id, layout, sizeof layout);
    });
}

std::string hex(u64 v) { return std::format("0x{:016x}", v); }

const char* pool_flag_name(u32 bit) {
    switch (bit) {
        case 0x1: return "cpu_no_access";
        case 0x2: return "cpu_uncached";
        case 0x4: return "cpu_cached";
        case 0x8: return "gpu_no_access";
        case 0x10: return "gpu_uncached";
        case 0x20: return "gpu_cached";
        case 0x40: return "shader_code";
        case 0x80: return "compressible";
        case 0x100: return "physical";
        case 0x200: return "virtual";
        default: return "?";
    }
}

void write_flags(JsonWriter& json, u32 flags) {
    json.key("flag_names").begin_array();
    for (u32 bit = 1; bit <= 0x200; bit <<= 1)
        if (flags & bit) json.value(pool_flag_name(bit));
    json.end_array();
}

}  // namespace

void capture_start(const NvnOptions& options) {
    g_capture.options = options;
    g_capture.started = std::chrono::steady_clock::now();
    if (options.capture == CaptureMode::Off) return;
    std::error_code error;
    fs::remove_all(options.capture_dir, error);
    if (!error) fs::create_directories(options.capture_dir, error);
    if (error) g_capture.error = std::format("Could not prepare the capture directory: {}", error.message());
}

FrameStats& capture_stats() { return g_capture.stats; }
bool capture_full() { return g_capture.options.capture == CaptureMode::Full; }
bool capture_counting() { return g_capture.options.capture != CaptureMode::Off; }
u64 capture_frames() { return g_capture.frames.load(std::memory_order_relaxed); }

void capture_submit(u64 queue_id) {
    std::lock_guard lock(g_capture.lock);
    const u64 index = g_capture.stats.submits++;
    if (!capture_full() || g_capture.exhausted || !g_capture.error.empty()) return;
    g_capture.referenced.clear();
    g_capture.descriptors.clear();
    g_capture.pools.clear();
    // Queue slots and their timeline semaphores outlive individual NVN queues.
    u64 completed[kMaxVkQueues] = {};
    for (const auto& write : g_capture.pending) {
        u64& at = completed[write.queue->index];
        if (!at) at = vk_queue_completed(*write.queue);
    }
    std::erase_if(g_capture.pending, [&](const auto& write) { return write.value <= completed[write.queue->index]; });
    chunk(g_capture.cap_streams, 6, index, queue_id, nullptr, 0);
    capture_objects();
}

void capture_signal() { g_capture.signals.fetch_add(1, std::memory_order_relaxed); }

void capture_stream(u64 queue_id, const u32* words, u64 count) {
    std::lock_guard lock(g_capture.lock);
    if (g_capture.exhausted || !g_capture.error.empty()) return;
    if (!g_capture.stats.submits) {
        g_capture.error = "A command stream has no submission";
        return;
    }
    if (count > UINT32_MAX / 4) {
        g_capture.error = "A command stream exceeds the capture chunk size";
        return;
    }
    chunk(g_capture.cap_streams, 2, g_capture.stats.submits - 1, queue_id, words, static_cast<u32>(count * 4));
}

bool capture_pool_needed(const NvnDescriptorPool& pool, u64 generation) {
    std::lock_guard lock(g_capture.lock);
    return !g_capture.exhausted && g_capture.error.empty() && g_capture.pools.emplace(pool.kind, pool.id, generation).second;
}

void capture_program(u64 storage, u32 stage, std::string_view hash) {
    std::lock_guard lock(g_capture.lock);
    if (g_capture.exhausted || !g_capture.error.empty()) return;
    chunk(g_capture.cap_streams, 10, storage, stage, hash.data(), static_cast<u32>(hash.size()));
}

void capture_gpu_write(VkQueueData& q, u64 address, u64 size) {
    std::lock_guard lock(g_capture.lock);
    if (!g_capture.exhausted && g_capture.error.empty()) g_capture.pending.push_back({&q, q.open_value, address, size});
}

void capture_descriptor(const NvnDescriptorPool& pool, u32 index, bool sampler) {
    std::lock_guard lock(g_capture.lock);
    if (g_capture.exhausted || !g_capture.error.empty()) return;
    const auto entry = nvn_descriptor_read(pool, index);
    if (!g_capture.descriptors.emplace(pool.storage, index, entry.sequence, sampler).second) return;
    static_assert(offsetof(NvnDescriptorPool::Entry, state) == 16);
    chunk(g_capture.cap_streams, sampler ? 8 : 7, pool.storage, index, &entry, 16 + sizeof entry.state);
}

void capture_reference(u64 address, u64 size) {
    if (!address || !size) return;
    std::lock_guard lock(g_capture.lock);
    if (g_capture.exhausted || !g_capture.error.empty() || !g_capture.referenced.emplace(address, size).second) return;
    FrameStats& stats = g_capture.stats;
    // Snapshot while the submit still owns these bytes. The CPU may recycle them before present.
    const void* host = size <= kMemoryBudgetPerFrame - stats.referenced_bytes ? nvn_gpu_to_host(address, size) : nullptr;
    // A buffer may also be a previous GPU command's destination. Its host bytes need not be ready yet.
    if (host && std::any_of(g_capture.pending.begin(), g_capture.pending.end(), [&](const auto& write) {
            return write.address < address + size && address < write.address + write.size;
        })) host = nullptr;
    if (host) {
        chunk(g_capture.cap_streams, 3, address, reinterpret_cast<u64>(host), host, static_cast<u32>(size));
        stats.referenced_bytes += size;
    } else {
        chunk(g_capture.cap_streams, 5, address, size, nullptr, 0);
        stats.skipped_bytes += size;
    }
}

namespace {

// Writes frame-NNNNNN.json (and the .cap in full mode) for `frame`. `presented` is false for the snapshot taken when a run ends before any
// present (frame 0): the same summary of everything the game did so far, without a present.
u64 write_frame(u64 frame, bool presented, u64 window_storage, u32 texture_index, u32 interval, u64 texture_id) {
    if (g_capture.exhausted || !g_capture.error.empty()) {
        ++g_capture.frames_omitted;
        g_capture.stats = {};
        g_capture.cap_streams.clear();
        g_capture.pending.clear();
        return frame;
    }
    FrameStats& stats = g_capture.stats;
    NvnRegistry& registry = nvn_registry();

    JsonWriter json;
    json.begin_object().field("frame", frame);
    json.field("wall_ms", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - g_capture.started).count());
    json.field("virtual_gpu_ns", nvn_gpu_time_ns());
    if (presented) {
        json.key("present").begin_object().field("window", hex(window_storage)).field("texture_index", texture_index).field("interval", interval).field("texture_id", texture_id);
        json.field("flips_so_far", nvn_display_flips()).end_object();
    } else {
        json.field("note", "the run ended before the game presented a frame: this is everything it did until then");
    }

    // Pools, textures and programs are listed when they are new: the ids of the kind count up from 1 in creation order, so the ones this frame
    // created are those above the count at the last frame. (The full lists of every frame came to 700 KB each, and the same objects repeated.)
    const u64 pools_before = g_capture.created_at_last_frame[static_cast<size_t>(NvnKind::MemoryPool)];
    const u64 textures_before = g_capture.created_at_last_frame[static_cast<size_t>(NvnKind::Texture)];
    const u64 programs_before = g_capture.created_at_last_frame[static_cast<size_t>(NvnKind::Program)];
    json.key("objects").begin_object();
    {
        std::lock_guard registry_lock(registry.lock);
        for (size_t k = 0; k < static_cast<size_t>(NvnKind::Count); ++k) {
            json.key(nvn_kind_name(static_cast<NvnKind>(k))).begin_object();
            json.field("created_this_frame", registry.created[k] - g_capture.created_at_last_frame[k]).field("created_total", registry.created[k]);
            json.field("finalized_total", registry.finalized[k]).field("alive", registry.created[k] - registry.finalized[k]).end_object();
            g_capture.created_at_last_frame[k] = registry.created[k];
        }
    }
    json.end_object();

    // Memory pools created this frame.
    json.key("memory_pools").begin_array();
    size_t listed = 0;
    nvn_pools_for_each([&](const NvnPool& pool) {
        if (pool.id <= pools_before || listed++ >= kListCap) return;
        json.begin_object().field("id", pool.id).field("guest_address", hex(pool.memory)).field("size", pool.size).field("flags", pool.flags);
        write_flags(json, pool.flags);
        json.field("gpu_base", hex(pool.gpu_base)).field("gpu_end", hex(pool.gpu_base + pool.size)).field("cpu_visible", pool.cpu_visible).field("virtual", pool.virtual_pool).end_object();
    });
    json.end_array();

    // Textures and programs created this frame, by id.
    json.key("textures").begin_array();
    listed = 0;
    nvn_textures_for_each([&](const NvnTexture& t) {
        if (t.id <= textures_before || listed++ >= kListCap) return;
        json.begin_object().field("id", t.id).field("format", t.format).field("target", t.target).field("width", t.width).field("height", t.height).field("depth", t.depth);
        json.field("levels", t.levels).field("samples", t.samples).field("flags", t.flags).field("storage_size", t.size).field("alignment", t.alignment);
        json.field("pool", t.pool ? t.pool->id : 0).field("offset", t.offset).field("gpu_address", hex(t.gpu_address)).end_object();
    });
    json.end_array();

    json.field("programs_alive", nvn_programs_live());
    json.key("programs").begin_array();
    nvn_programs_report(json, programs_before);
    json.end_array();

    json.key("commands").begin_object().field("submits", stats.submits).field("command_buffers", stats.command_buffers).field("command_words", stats.command_words);
    json.field("draws", stats.draws).field("clears", stats.clears).field("dispatches", stats.dispatches).field("copies", stats.copies);
    json.key("by_kind").begin_object();
    for (u32 op = 0; op < stats.by_opcode.size(); ++op)
        if (stats.by_opcode[op]) json.field(nvn_command_name(op), stats.by_opcode[op]);
    json.end_object();
    json.key("passes").begin_array();
    for (const CapturePass& pass : stats.passes) {
        json.begin_object().key("color_textures").begin_array();
        for (const u32 id : pass.color_textures) json.value(id);
        json.end_array().field("depth_texture", pass.depth_texture).field("draws", pass.draws).field("clears", pass.clears);
        json.field("dispatches", pass.dispatches).field("copies", pass.copies).end_object();
    }
    json.end_array().end_object();

    json.key("syncs").begin_object().field("fences", stats.fences).field("waits", stats.waits).field("signalled", g_capture.signals.exchange(0, std::memory_order_relaxed)).end_object();
    if (capture_full()) json.key("inputs").begin_object().field("bytes_saved", stats.referenced_bytes).field("bytes_skipped", stats.skipped_bytes)
        .field("scope", "CPU-visible inputs at submission. GPU-produced data requires earlier commands.").end_object();
    if (vk_ready()) vk_frame_report(json);  // what the Vulkan back end executed since the last frame (including draw and dispatch counts)
    json.end_object();

    const std::string text = json.text();
    const fs::path path = g_capture.options.capture_dir / std::format("frame-{:06}.json", frame);
    std::vector<u8> file;
    if (capture_full() && !g_capture.exhausted && g_capture.error.empty()) {
        const char magic[8] = {'T', 'T', 'Y', 'D', 'C', 'A', 'P', '1'};
        file.insert(file.end(), magic, magic + 8);
        put32(file, 1);
        put32(file, 0);
        put64(file, frame);
        put64(file, 0);  // chunk count, patched below (the frame's STREAM chunks were counted as they arrived)
        if (!stats.submits) capture_objects();
        if (file.size() + g_capture.cap_streams.size() + text.size() > kRunBudget - g_capture.bytes_written) g_capture.exhausted = true;
        if (!g_capture.exhausted) {
            file.insert(file.end(), g_capture.cap_streams.begin(), g_capture.cap_streams.end());
            std::memcpy(file.data() + 24, &g_capture.chunk_count, 8);
        }
    }
    if (text.size() + file.size() > kRunBudget - g_capture.bytes_written) g_capture.exhausted = true;
    if (!g_capture.exhausted && g_capture.error.empty()) {
        try {
            if (capture_full()) {
                write_file(g_capture.options.capture_dir / std::format("frame-{:06}.cap", frame), file);
                g_capture.bytes_written += file.size();
            }
            write_text(path, text);
            g_capture.bytes_written += text.size();
            ++g_capture.frames_written;
        } catch (const std::exception& e) {
            g_capture.error = std::format("Writing frame {} failed: {}", frame, e.what());
        }
    }
    if (g_capture.exhausted || !g_capture.error.empty()) ++g_capture.frames_omitted;

    g_capture.stats = FrameStats();
    g_capture.cap_streams.clear();
    g_capture.referenced.clear();
    g_capture.descriptors.clear();
    g_capture.saved_pools.clear();
    g_capture.saved_textures.clear();
    g_capture.chunk_count = 0;
    return frame;
}

}  // namespace

u64 capture_present(u64 window_storage, u32 texture_index, u32 interval, u64 texture_id) {
    if (!capture_counting()) return g_capture.frames.fetch_add(1, std::memory_order_relaxed) + 1;  // off: only the count (the present's number is what the other layers key on)
    std::lock_guard submit(nvn_submit_lock());
    std::lock_guard lock(g_capture.lock);
    return write_frame(g_capture.frames.fetch_add(1, std::memory_order_relaxed) + 1, true, window_storage, texture_index, interval, texture_id);
}

void capture_snapshot() {
    if (!capture_counting()) return;
    std::lock_guard lock(g_capture.lock);
    if (g_capture.frames.load() == 0) write_frame(0, false, 0, 0, 0, 0);
}

std::string capture_error() {
    std::lock_guard lock(g_capture.lock);
    return g_capture.error;
}

void capture_report(JsonWriter& json) {
    std::lock_guard lock(g_capture.lock);
    json.key("capture").begin_object().field("mode", capture_full() ? "full" : capture_counting() ? "summary" : "off").field("directory", display(g_capture.options.capture_dir));
    json.field("frames_presented", g_capture.frames.load()).field("frames_written", g_capture.frames_written).field("bytes_written", g_capture.bytes_written);
    json.field("budget_exhausted", g_capture.exhausted).field("frames_omitted", g_capture.frames_omitted);
    if (!g_capture.error.empty()) json.field("error", g_capture.error);
    json.end_object();
}

}  // namespace ttyd
